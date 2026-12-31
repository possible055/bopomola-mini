mod decode;
pub(crate) mod derived;
pub(crate) mod digits;
mod encode;
pub mod packimg;
mod sharded_words;
#[cfg(test)]
mod tests;
mod validate;

pub use decode::check_image;
#[cfg(test)]
pub(crate) use decode::parse;
pub(crate) use decode::{decode, open};
pub use encode::build_image;
#[cfg(test)]
pub(crate) use encode::encode;
pub(crate) use encode::encode_unhashed;
#[cfg(test)]
pub(crate) use validate::container;
pub(crate) use validate::content_hash;

use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"SJLX0001";
/// 3: curated bits, refill prediction exclusions, and base multi-character masses joined the file.
pub const VERSION: u32 = 3;
/// The builder's version string in the header (no date or host: two builds of one commit are the same bytes).
pub const TOOL: &str = concat!("shanjie lexbin ", env!("CARGO_PKG_VERSION"));
/// Invariant 1: the largest file accepted, 64 MiB: 2.6 times the shipped file (25,345,848 bytes when this format was made; docs/spec/lexicon-binary.md §4).
pub const MAX_FILE: u64 = 64 << 20;
/// The source files whose size and SHA-256 the header records, in this order: five the lexicon needs, then the optional ones.
pub const SOURCES: [&str; 6] =
    ["mcbpmf-data.txt", "overlay-add.tsv", "sandhi-add.tsv", "names-add.tsv", "variant-order.tsv", DIGITS_FILE];
/// The first `REQUIRED_SOURCES` of `SOURCES` must be there to build or load; each one after has a bit in the header (`SRC_PRESENT_AT`; bit
/// `i - REQUIRED_SOURCES` for source `i`) saying whether the file was there when the image was built.
pub const REQUIRED_SOURCES: usize = 5;
/// The digit table's text (docs/spec/english-mixed.md §7.2): optional, as in a data folder without a `lexicon-core.sjlx`.
pub const DIGITS_FILE: &str = "digits.tsv";
pub(crate) const SRC_DIGITS: usize = 5;
/// The bits of `SRC_PRESENT_AT` this version uses.
pub(crate) const SRC_PRESENT_MASK: u64 = 1;
/// Invariants 25-27: the most `overlay_extra` words, variant rows and manual rows accepted (the shipped data had 0, 35 and 38 when this format was made).
pub const MAX_OVERLAY_EXTRA: usize = 4096;
pub const MAX_VARIANTS: usize = 4096;
pub const MAX_MANUAL: usize = 4096;
/// Invariants 5, 9: the longest syllable name (bytes) and reading key (syllables).
pub const MAX_SYL_BYTES: usize = 32;
pub const MAX_KEY_LEN: usize = 64;
/// Invariants 5-7: the most syllable names, `syl_names` and the colloquial ones together (the shipped data had 1,417 + 2 when this cap was set).
/// Counted while decoding, so neither the names nor the maps built from them (nor the fuzzy tables built from those) grow past it.
pub const MAX_SYLS: usize = 8192;
/// Invariant 26: the longest `less` or `more` word string of a variant row, `MAX_KEY_LEN` characters of 4 bytes (256 bytes; the shipped data's
/// longest was 21). Checked while decoding. A manual word is held to `MAX_KEY_LEN` characters (`chars().count()`), a manual or variant reading
/// to `MAX_KEY_LEN` syllables (`syls_of`), both before the string is split; neither needs a byte cap, since a string is at most its section.
pub const MAX_WORD_BYTES: usize = MAX_KEY_LEN * 4;

pub(crate) const HEADER_LEN: usize = 768;
pub(crate) const TOOL_AT: usize = 16;
pub(crate) const TOOL_MAX: usize = 64;
pub(crate) const SOURCES_AT: usize = 80;
pub(crate) const SRC_PRESENT_AT: usize = 320;
pub(crate) const NAMES_AT: usize = 328;
pub(crate) const DELTA_AT: usize = 336;
pub(crate) const BASE_POOL_AT: usize = 344;
pub(crate) const SEGS_AT: usize = 352;
pub(crate) const HASH_AT: usize = 736;
// The source table ends where the optional-source bits start, the section table where the hash field starts, and the hash field ends the header.
const _: () = assert!(
    SOURCES_AT + SOURCES.len() * 40 == SRC_PRESENT_AT && SEGS_AT + NSEG * 16 == HASH_AT && HASH_AT + 32 == HEADER_LEN
);

/// The sections, in their fixed order, with the size of one element (1 for a byte string or a list of length-prefixed strings).
pub(crate) const SEG_SYL_NAMES: usize = 0;
pub(crate) const SEG_COLLOQ_NAMES: usize = 1;
pub(crate) const SEG_KEY_POOL: usize = 2;
pub(crate) const SEG_READINGS: usize = 3;
pub(crate) const SEG_ENTS: usize = 4;
pub(crate) const SEG_WORDS: usize = 5;
pub(crate) const SEG_BY_WORD: usize = 6;
pub(crate) const SEG_MANUAL: usize = 7;
pub(crate) const SEG_VARIANTS: usize = 8;
pub(crate) const SEG_COLLOQ: usize = 9;
pub(crate) const SEG_MAIN_ENTS: usize = 10;
pub(crate) const SEG_OVERLAY_BITS: usize = 11;
pub(crate) const SEG_OVERLAY_EXTRA: usize = 12;
/// The digit table's eight sections (`digits::ELEM`: meta, arena, `d`, `w`, `q`, `p_outer`, `p_inner`, `c`), all empty for no table.
pub(crate) const SEG_DIGITS: usize = 13;
pub(crate) const SEG_CURATED_BITS: usize = SEG_DIGITS + digits::NSEC;
pub(crate) const SEG_PRED_EXCL: usize = SEG_CURATED_BITS + 1;
pub(crate) const SEG_BASE_MASS: usize = SEG_PRED_EXCL + 1;
pub(crate) const NSEG: usize = SEG_BASE_MASS + 1;
pub(crate) const ELEM: [usize; NSEG] = {
    let mut e = [1; NSEG];
    let lex = [1, 1, 4, 12, 16, 1, 4, 1, 1, 12, 8, 8, 1];
    let derived = [8, 8, 32];
    let mut i = 0;
    while i < NSEG {
        e[i] = if i < SEG_DIGITS {
            lex[i]
        } else if i < SEG_CURATED_BITS {
            digits::ELEM[i - SEG_DIGITS]
        } else {
            derived[i - SEG_CURATED_BITS]
        };
        i += 1;
    }
    e
};

/// The header fields that are not tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Meta {
    pub(crate) tool: String,
    /// (size in bytes, SHA-256) of each of `SOURCES`; zeros for an image built in memory from text, and for an optional source that was not there.
    pub(crate) sources: [(u64, [u8; 32]); 6],
    /// The optional-source bits: bit 0 set when `digits.tsv` was there when the image was built.
    pub(crate) src_present: u64,
    /// Whether `names-add.tsv` is in the core.
    pub(crate) names: bool,
    /// The bits of the third-tone colloquial rows' neutral delta (`tone3::neutral_delta`) the core was built with.
    pub(crate) neutral_delta_bits: u64,
}

impl Default for Meta {
    fn default() -> Meta {
        Meta {
            tool: TOOL.to_string(),
            sources: [(0, [0; 32]); 6],
            src_present: 0,
            names: true,
            neutral_delta_bits: crate::tone3::DELTA_NEUTRAL.to_bits(),
        }
    }
}

/// Why an image or its file was refused: one kind per check of docs/spec/lexicon-binary.md §4 (the invariant numbers in the comments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LexbinError {
    /// The file cannot be opened, is not a regular file, or the mapping failed.
    Io,
    /// 1: shorter than the header or longer than `MAX_FILE`.
    Size,
    /// 1
    Magic,
    /// 1
    Version,
    /// 2: the tool string, the names flag, the neutral delta, or a reserved byte.
    Header,
    /// 3: a section not where the fixed layout puts it, a length that is no whole number of elements, a nonzero padding byte, bytes after the last section.
    Layout,
    /// 4
    Hash,
    /// 5
    SylNames,
    /// 6
    ColloqSyls,
    /// 7
    SylCount,
    /// 8
    KeyIds,
    /// 9
    KeyLen,
    /// 10
    KeyPool,
    /// 11
    KeyOrder,
    /// 13 (and the `main_ents` section: one value)
    Readings,
    /// 14
    Colloq,
    /// 15
    PoolUtf8,
    /// 16
    Entry,
    /// 17
    ScoreOrder,
    /// 18
    WordLen,
    /// 19
    BasePool,
    /// 20
    ByWordRange,
    /// 21
    ByWordOrder,
    /// 22
    ByWordMissing,
    /// 23
    ByWordWinner,
    /// 24
    OverlayBits,
    /// 25
    OverlayExtra,
    /// 26
    Variants,
    /// 27
    Manual,
    /// 28: an optional-source bit this version does not use, or an optional source marked absent with a size or a hash.
    SrcPresent,
    /// 29: a digit meta section that is neither empty nor 13 values, another digit section with bytes when it is empty, or a table in a
    /// file whose `digits.tsv` is marked absent.
    DigitPresence,
    /// 30: the digit arena is not UTF-8.
    DigitArena,
    /// 31: a digit key past the arena, off a character boundary at either end, or longer than 65,535 bytes; or the keys' lengths adding up
    /// to more than the arena.
    DigitSpan,
    /// 32: a digit key or `C` character with a tab or a line feed (the text cannot hold one).
    DigitKey,
    /// 33: `d`, `w`, `q` or `p_outer` not strictly ascending by key.
    DigitOrder,
    /// 34: the runs of `p_outer` do not tile `p_inner` in order (an overlap, a gap, an empty run, a run past the end, rows left over).
    DigitRuns,
    /// 35: a run of `p_inner` not strictly ascending by key.
    DigitRunOrder,
    /// 36: a `C` value that is no Unicode scalar value, or the values not strictly ascending.
    DigitChar,
    /// 37: `t`, `nd` or the sum of the `C` counts is 0, or the `L` count of length 0 is not.
    DigitCounts,
    /// 38: the `W`, `L`, `C` or `P` counts do not sum within 64 bits.
    DigitOverflow,
    CuratedBits,
    PredExcl,
    BaseMass,
    /// Loading: the size of this data file differs from the header's, or the file is there and the header says it was not, or the other way
    /// round (the file is stale).
    Stale(&'static str),
    /// `--lexicon-bin`: the SHA-256 of this data file differs from the header's.
    SourceHash(&'static str),
    /// Loading: the header's build settings (names, neutral delta) differ from this run's.
    Settings,
}

impl std::fmt::Display for LexbinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LexbinError::Stale(file) => write!(
                f,
                "lexicon-core.sjlx is stale: {file} is not the file it was built from (its size, or whether it is there)"
            ),
            LexbinError::SourceHash(file) => {
                write!(f, "lexicon-core.sjlx was not built from this {file} (SHA-256 differs)")
            }
            LexbinError::Settings => {
                write!(f, "lexicon-core.sjlx was built with other settings (names layer or neutral delta)")
            }
            e => write!(f, "bad lexicon-core.sjlx ({e:?})"),
        }
    }
}
impl std::error::Error for LexbinError {}

pub(crate) type R<T> = Result<T, LexbinError>;

pub fn prediction_inputs<'a>(dir: &'a Path, lm: Option<&'a Path>) -> impl Iterator<Item = PathBuf> + 'a {
    SOURCES
        .into_iter()
        .chain([crate::assets::LEXICON_BIN_FILE, "demote.tsv"])
        .map(|name| dir.join(name))
        .chain(lm.map(Path::to_path_buf))
        .chain(lm.into_iter().flat_map(|path| {
            ["classes.sjc", "kn.sjkn", "trigram.sjt3", "trigram-chat.sjt3"].map(|name| path.with_file_name(name))
        }))
}

pub fn check_output(out: &Path, inputs: impl IntoIterator<Item = PathBuf>) -> Result<(), String> {
    let resolve = |path: &Path| match path.canonicalize() {
        Ok(p) => Ok(Some(p)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot resolve {}: {e}", path.display())),
    };
    let Some(dest) = resolve(out)? else { return Ok(()) };
    for input in inputs {
        if resolve(&input)?.as_ref() == Some(&dest) {
            return Err(format!("--out must not overwrite an input: {}", input.display()));
        }
    }
    Ok(())
}

/// Writes `image` to `out` by writing a new file in the same folder, running `check(&tmp)` after `sync_all`, and only then renaming it over
/// `out`: `out` itself is never opened for writing (another process may have it mapped). The new file is removed when anything after creating
/// it fails (leaving any pre-existing `out` untouched); a file already at the temporary name (`create_new` refuses it) is not this call's and
/// is left alone.
pub fn write_atomic_checked<F: FnOnce(&Path) -> Result<(), String>>(
    out: &Path,
    image: &[u8],
    check: F,
) -> Result<(), String> {
    use std::io::Write;
    let dir = out.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = out.file_name().ok_or("the output path has no file name")?.to_string_lossy().into_owned();
    let tmp = dir.join(format!(".{name}.tmp{}", std::process::id()));
    let fail = |e: std::io::Error| format!("cannot write {name} ({:?})", e.kind());
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(fail)?;
    let res = (|| -> Result<(), String> {
        f.write_all(image).map_err(fail)?;
        f.sync_all().map_err(fail)?;
        drop(f);
        check(&tmp)?;
        std::fs::rename(&tmp, out).map_err(fail)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Writes `image` to `out` atomically via [`write_atomic_checked`] with no extra post-write check.
pub fn write_atomic(out: &Path, image: &[u8]) -> Result<(), String> {
    write_atomic_checked(out, image, |_| Ok(()))
}
