//! The two tables a parse of the n-gram model builds, precompiled (docs/spec/models.md §2.4): `<model>.sjli` beside the model (the shipped
//! one is `bigram.sjli`), magic `SJLI0001`, format version 1, little-endian. It holds the word-offset table (`voff`: where each word's record
//! starts in the model file, then where the unigram counts start) and the contexts' back-off weights (`ctx_back`), so the engine's main
//! model validates them through a temporary mapping and then reads them on demand through `BlockFile` + `BlockCache` instead of building
//! them on the heap.
//!
//! The file carries no trust and no content hash: the parse of the model walks every word and every context as it always did
//! (`Lm::parse_staged_idx`) and compares each element of the file with the value it computes (the offsets as numbers, the weights by their
//! bits), so every byte that can change an answer is checked at every load, against the model itself. The header's model hash is compared
//! first, so a file built for another model is named as that. Only `Lm::load_indexed` and `Lm::load_indexed_for_profile` read the file (the engine's `load_lm`, and the
//! evaluation tools' `--lmidx-bin`); a file that fails anything is an error, never the heap tables instead. R2: errors carry a kind only.

use crate::lm::{Lm, LmIdxFrom};
use crate::storage::backing::{AssetMode, MapError, StagedBytes};
use crate::{le32, le64};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"SJLI0001";
pub const VERSION: u32 = 1;
/// The file's extension: the model's file name with this one (`bigram.sjlm` has `bigram.sjli`).
pub const EXT: &str = "sjli";

pub(super) const SHA_AT: usize = 16;
pub(super) const V_AT: usize = 48;
pub(super) const C_AT: usize = 56;
/// (offset, length in bytes) of the word offsets, then of the back-off weights.
pub(super) const VOFF_AT: usize = 64;
pub(super) const BACK_AT: usize = 80;
pub(crate) const HEADER_LEN: usize = 96;

/// Why a file was refused: one kind per check of docs/spec/models.md §2.4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmIdxError {
    /// The file cannot be opened (a dangling link too), is not a regular file, or the mapping failed.
    Io,
    /// Empty, shorter than the header, or longer than any index of this model can be (`max_len`).
    Size,
    Magic,
    Version,
    /// A reserved header byte that is not zero.
    Header,
    /// Built from another model: the header's SHA-256 is not the model file's.
    ModelHash,
    /// The header's vocabulary size is not the model's.
    Vocab,
    /// The word-offset section does not start where the header ends, is not 4 bytes per word and one more, or runs past the file.
    VoffLayout,
    /// A word offset is not where the model's record of that word starts (the last one: where the unigram counts start).
    Voff,
    /// The header's context count is not the model's.
    Contexts,
    /// The back-off section does not start where the word offsets end (rounded up to 8), is not 8 bytes per context, a padding byte before
    /// it is not zero, or the file does not end where it ends.
    BackLayout,
    /// A back-off weight is not the one computed from the model (compared by their bits).
    CtxBack,
    /// The model format (e.g. `SJLM0002`) embeds its index tables and does not use a `.sjli` file.
    UnsupportedModel,
}

impl std::fmt::Display for LmIdxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bad model index (.{EXT}) ({self:?})")
    }
}
impl std::error::Error for LmIdxError {}

type R<T> = Result<T, LmIdxError>;

/// The largest index a model file of `model_len` bytes can have: a word takes at least 10 bytes of the model (a 2-byte length and an 8-byte
/// unigram count) and 4 here, a context at least 16 (its id, its total, its offset) and 8 here, so the two sections are under 0.9 times the
/// model's length; the header, the one offset more and the padding are 107 bytes at most.
pub(crate) fn max_len(model_len: u64) -> u64 {
    model_len.saturating_add(128)
}

/// The image of the two tables for the model whose SHA-256 is `model_sha`: `voff` has one element per word and one more, `back` one per context.
pub(crate) fn encode(
    model_sha: &[u8; 32],
    voff: impl ExactSizeIterator<Item = u32>,
    back: impl ExactSizeIterator<Item = f64>,
) -> Vec<u8> {
    let (voff_len, c) = (voff.len() * 4, back.len());
    let back_at = (HEADER_LEN + voff_len).next_multiple_of(8);
    let mut out = Vec::with_capacity(back_at + c * 8);
    out.resize(HEADER_LEN, 0);
    out[..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&VERSION.to_le_bytes());
    out[SHA_AT..SHA_AT + 32].copy_from_slice(model_sha);
    let field = |out: &mut Vec<u8>, at: usize, x: usize| out[at..at + 8].copy_from_slice(&(x as u64).to_le_bytes());
    field(&mut out, V_AT, voff.len().saturating_sub(1));
    field(&mut out, C_AT, c);
    field(&mut out, VOFF_AT, HEADER_LEN);
    field(&mut out, VOFF_AT + 8, voff_len);
    field(&mut out, BACK_AT, back_at);
    field(&mut out, BACK_AT + 8, c * 8);
    voff.for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    out.resize(back_at, 0);
    back.for_each(|x| out.extend_from_slice(&x.to_bits().to_le_bytes()));
    out
}

/// The first checks, with the model's hash and its vocabulary size `v` in hand (both known before the model's words are walked): the
/// length, the magic and version, the reserved bytes, the model hash, V, and the word-offset section (at the header's end, exactly
/// 4 x (V + 1) bytes, inside the file). Where the word offsets start.
pub(crate) fn check_head(b: &[u8], model_sha: &[u8; 32], v: usize) -> R<usize> {
    use LmIdxError as E;
    // The magic and the version before the header's length: a file of another version is `Version` however long its header is.
    if b.len() < 12 {
        return Err(E::Size);
    }
    if &b[..8] != MAGIC {
        return Err(E::Magic);
    }
    if le32(b, 8) != VERSION {
        return Err(E::Version);
    }
    if b.len() < HEADER_LEN {
        return Err(E::Size);
    }
    if le32(b, 12) != 0 {
        return Err(E::Header);
    }
    if b[SHA_AT..SHA_AT + 32] != model_sha[..] {
        return Err(E::ModelHash);
    }
    if le64(b, V_AT) != v as u64 {
        return Err(E::Vocab);
    }
    let want_len = (v as u64).checked_add(1).and_then(|n| n.checked_mul(4)).ok_or(E::VoffLayout)?;
    let (off, len) = (le64(b, VOFF_AT), le64(b, VOFF_AT + 8));
    if off != HEADER_LEN as u64
        || len != want_len
        || (HEADER_LEN as u64).checked_add(len).is_none_or(|end| end > b.len() as u64)
    {
        return Err(E::VoffLayout);
    }
    Ok(HEADER_LEN)
}

/// The checks that need the model's context count `c` (read after its words; `check_head` passed for `v`): C, and the back-off section
/// (right after the word offsets rounded up to 8, the padding zeros, exactly 8 x C bytes, ending the file). Where the weights start.
pub(crate) fn check_back(b: &[u8], v: usize, c: usize) -> R<usize> {
    use LmIdxError as E;
    if le64(b, C_AT) != c as u64 {
        return Err(E::Contexts);
    }
    // `check_head` held 4 x (V + 1) bytes after the header to the file's length, so these two fit.
    let voff_end = HEADER_LEN + 4 * (v + 1);
    let want_off = voff_end.next_multiple_of(8);
    let want_len = (c as u64).checked_mul(8).ok_or(E::BackLayout)?;
    let (off, len) = (le64(b, BACK_AT), le64(b, BACK_AT + 8));
    if off != want_off as u64
        || len != want_len
        || (want_off as u64).checked_add(want_len) != Some(b.len() as u64)
        || b[voff_end..want_off].iter().any(|&x| x != 0)
    {
        return Err(E::BackLayout);
    }
    Ok(want_off)
}

/// The file at `path` opened once and temporarily mapped read-only (`TempMapped`), for a model file of `model_len` bytes (`max_len` is the cap).
/// Nothing of it is checked here: `Lm::parse_staged_idx` checks all of it against the model and calls `into_cached()` afterwards to unmap and
/// hand the same open `File` to `BlockFile` (speed first, `mode`: the whole file mapped, the mapping kept as `BlockFile`'s backing).
pub(crate) fn open(path: &Path, model_len: u64, mode: AssetMode) -> R<StagedBytes> {
    // SAFETY: as for `lexbin::open`: the file must not be rewritten in place or truncated while `TempMapped` is alive. The App's copy is replaced
    // with the whole bundle, by rename, and `lexbin::write_atomic` (the only writer here) renames a new file over it; a file given to
    // `--lmidx-bin` is the operator's promise. After `into_cached()` drops `TempMapped`, every `BlockFile` read is bounds-checked and fails closed
    // with a static pathless panic on unexpected EOF or I/O error. Every element is compared with the model before `into_cached()`.
    unsafe { StagedBytes::open_staged_mode(path, Some(max_len(model_len)), mode) }.map_err(|e| match e {
        MapError::Io => LmIdxError::Io,
        MapError::Empty | MapError::TooLarge => LmIdxError::Size,
    })
}

/// The image of the index of the model at `lm_path`: the model parsed without reading any `.sjli` (one beside it, stale or not, plays no
/// part), its two tables written out, and the image checked the way a load checks it (the model parsed once more against the image).
pub fn build_image(lm_path: &Path) -> Result<Vec<u8>, String> {
    let fail = |e: crate::lm::LmError| format!("cannot load the model: {e}");
    let Some(image) = Lm::load_opts(lm_path, false, false, &[]).map_err(fail)?.index_image() else {
        return Err(format!("cannot build model index (.{EXT}): {}", LmIdxError::UnsupportedModel));
    };
    Lm::load_plain_indexed(lm_path, LmIdxFrom::Image(image.clone()))
        .map_err(|e| format!("the built image fails its own checks: {e}"))?;
    Ok(image)
}

/// Whether a load of the model at `lm_path` accepts the index file at `path` (what `lmidx build` asks of the file it just wrote).
pub fn check_file(lm_path: &Path, path: &Path) -> Result<(), String> {
    Lm::load_plain_indexed(lm_path, LmIdxFrom::File(path))
        .map(|_| ())
        .map_err(|e| format!("the index file fails its checks: {e}"))
}
