use super::order;
use crate::lm::{CAPPED_ENT_BYTES, CappedCore, CappedEnts, Demote, Lm, capped_ent_from_le};
use crate::predict::{
    ENT_BYTES, Ent, Ents, EntsView, IndexCore, Prefixes, PrefixesView, Syl, SylTables, U32View, U32s, ent_order,
};
use crate::storage::sha256::{sha256, sha256_zeroed};
use crate::{Lexicon, le32, le64};
use std::cmp::Ordering;
use std::path::Path;
use std::sync::Arc;

pub const MAGIC: &[u8; 8] = b"SJPI0001";
/// Mini keeps prefix buckets alongside the reading order; upstream format 5 does not.
pub const VERSION: u32 = 6;
/// The file's name in the lexicon's data folder, beside `lexicon-core.sjlx`.
pub const FILE: &str = "predidx-core.sjpi";
/// The builder's version string in the header (no date or host: two builds of one commit are the same bytes).
pub const TOOL: &str = concat!("shanjie predidx ", env!("CARGO_PKG_VERSION"));
/// Bump when changing capping, entry order, syllable parsing, packed lookups or prefix sums.
pub const DERIVE_VERSION: u32 = 7;
pub const MAX_FILE: u64 = 192 << 20;
// An entry position is a `u32` and `u32::MAX` is `LpzCore`'s "no entry": a file within the cap holds fewer entries than that.
const _: () = assert!(MAX_FILE / (ENT_BYTES as u64) < u32::MAX as u64);
/// The longest prefix key, in characters: a prefix of a syllable name, which the lexicon file holds to this many bytes.
pub const MAX_KEY_CHARS: usize = crate::lexbin::MAX_SYL_BYTES;
/// `LpzCore::build` numbers the prefixes in 15 bits.
pub const MAX_KEYS: usize = 0x7FFF;

pub(super) const TOOL_AT: usize = 16;
pub(super) const TOOL_MAX: usize = 64;
pub(super) const DERIVE_AT: usize = 80;
pub(super) const CEIL_AT: usize = 84;
pub(super) const LEX_HASH_AT: usize = 88;
pub(super) const LM_HASH_AT: usize = 120;
pub(super) const CAP_HASH_AT: usize = 152;
pub(super) const KN_HASH_AT: usize = 184;
pub(super) const CLASS_HASH_AT: usize = 216;
pub(super) const PARAMS_AT: usize = 248;
pub(super) const SEGS_AT: usize = 280;
pub(crate) const HASH_AT: usize = SEGS_AT + NSEG * 16;
pub(crate) const HEADER_LEN: usize = HASH_AT + 32;
// The section table ends where the hash field starts, and the hash field ends the header.
const _: () = assert!(SEGS_AT + NSEG * 16 == HASH_AT && HASH_AT + 32 == HEADER_LEN);

/// The sections, in their fixed order, with the size of one element.
pub(crate) const SEG_ENTS: usize = 0;
pub(crate) const SEG_RD_TO_LEX: usize = 1;
pub(crate) const SEG_KEY_CHARS: usize = 2;
pub(crate) const SEG_KEY_TAB: usize = 3;
pub(crate) const SEG_BUCKETS: usize = 4;
/// The capped entries of the lexicon's core (`CappedCore`), one per entry position of the core.
pub(crate) const SEG_CAPPED_ENTS: usize = 5;
/// The capped core's overlay bits, one bit per entry position, in 64-bit words.
pub(crate) const SEG_CAP_BITS: usize = 6;
pub(super) const SEG_ORDER: usize = 7;
pub(crate) const NSEG: usize = SEG_ORDER + order::COUNT;
pub(crate) const ELEM: [usize; NSEG] = {
    let mut widths = [0; NSEG];
    let first = [ENT_BYTES, 4, 4, 16, 4, CAPPED_ENT_BYTES, 8];
    let mut i = 0;
    while i < NSEG {
        widths[i] = if i < SEG_ORDER { first[i] } else { order::WIDTHS[i - SEG_ORDER] };
        i += 1;
    }
    widths
};

/// Why an image or its file was refused: one kind per check of docs/spec/prediction-index-binary.md §4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredidxError {
    /// The file cannot be opened (a dangling link too), is not a regular file, or the mapping failed.
    Io,
    /// Shorter than the header or longer than `MAX_FILE`.
    Size,
    Magic,
    Version,
    /// The tool string or the unseen-ceiling field has a value no builder writes.
    Header,
    /// A section not where the fixed layout puts it, a length that is no whole number of elements, a nonzero padding byte, bytes after the
    /// last section.
    Layout,
    /// The content hash.
    Hash,
    /// Built by another version of the derivation.
    DeriveVersion,
    /// The header says the file was built with an unseen ceiling.
    UnseenCeil,
    /// The header's lexicon hash is all zeros.
    ZeroLexHash,
    /// This run's always-on lexicon was built from the text, not mapped from a `lexicon-core.sjlx`: nothing to hold the file against.
    LexiconNotMapped,
    /// Built from another `lexicon-core.sjlx`.
    LexHash,
    /// Built with another n-gram model.
    LmHash,
    KnHash,
    ClassHash,
    Params,
    ReadingOrder,
    Lookup,
    WordChain,
    Sums,
    /// `rd_to_lex`: an index that is no main reading.
    RdRange,
    /// `rd_to_lex`: a reading with a syllable that has no zhuyin character.
    RdSyllable,
    /// `rd_to_lex`: not strictly ascending in the readings' text order.
    RdOrder,
    /// `rd_to_lex`: not every reading the index lists.
    RdCount,
    /// An entry's reading number is not in `rd_to_lex`.
    EntReading,
    /// An entry's word number is not a word of the lexicon.
    EntWord,
    /// An entry's score is not finite.
    EntScore,
    /// An entry's word length is 0 or not its reading's syllable count.
    EntWordLen,
    /// The entries are not in index order.
    EntOrder,
    /// An entry's model id is not the model's id of its word.
    EntModelId,
    /// A reading's entries are not the words the lexicon lists under it, each as often.
    EntWords,
    /// `MAX_KEYS` prefixes or more.
    PrefixCount,
    /// The keys' characters or the buckets do not tile their pools in order.
    PrefixLayout,
    /// A key that is empty or longer than `MAX_KEY_CHARS`.
    PrefixKeyLen,
    /// A key character that is no Unicode scalar value.
    PrefixKeyChar,
    /// The keys are not strictly ascending.
    PrefixOrder,
    BucketEmpty,
    /// A bucket position past the entries.
    BucketRange,
    /// A bucket's positions are not strictly ascending.
    BucketOrder,
    /// A bucket holds an entry whose first syllable does not start with the key.
    BucketMember,
    /// The buckets together do not hold every entry once per prefix of its first syllable.
    BucketTotal,
    /// The capped entries are not one per entry position of the lexicon's core.
    CappedLen,
    /// The overlay bits are not one 64-bit word per 64 entry positions (the last one partly used).
    CapBitsLen,
    /// An overlay bit past the last entry position is set.
    CapBitsSpare,
    /// A capped score is not finite.
    CappedScore,
    /// A reading's capped scores ascend somewhere (the decoder reads each reading best first).
    CappedOrder,
    /// A reading's capped entries are not the strings the lexicon lists under it, each as often.
    CappedEntry,
}

impl std::fmt::Display for PredidxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bad {FILE} ({self:?})")
    }
}
impl std::error::Error for PredidxError {}

pub(super) type R<T> = Result<T, PredidxError>;

/// The bytes a loaded index reads: `BlockFile` backed by the shared 4 KiB `BlockCache`, or an image in memory
/// (the builder's own check, the tests).
pub(crate) enum Image {
    Owned(Vec<u8>),
    Cached(crate::block_cache::BlockFile),
}

impl Image {
    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        matches!(self, Image::Cached(_))
    }

    #[cfg(test)]
    pub(crate) fn whole_mapped(&self) -> Option<bool> {
        match self {
            Image::Cached(bf) => Some(bf.is_mapped()),
            Image::Owned(_) => None,
        }
    }

    #[inline]
    pub(crate) fn read_exact_at(&self, off: usize, dst: &mut [u8]) {
        match self {
            Image::Owned(b) => dst.copy_from_slice(&b[off..off + dst.len()]),
            Image::Cached(bf) => bf.read_exact_at(off, dst),
        }
    }

    #[inline]
    pub(crate) fn read_array<const N: usize>(&self, off: usize) -> [u8; N] {
        match self {
            Image::Owned(b) => b[off..off + N].try_into().unwrap(),
            Image::Cached(bf) => bf.read_array::<N>(off),
        }
    }

    pub(crate) fn temp_map(&self) -> Option<crate::mmap::TempMapped> {
        match self {
            Image::Owned(_) => None,
            Image::Cached(bf) => bf.temp_map(),
        }
    }

    #[inline]
    pub(crate) fn owned_bytes(&self) -> Option<&[u8]> {
        match self {
            Image::Owned(b) => Some(b),
            Image::Cached(_) => None,
        }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> Option<&[u8]> {
        match self {
            Image::Owned(b) => Some(b),
            Image::Cached(bf) => bf.mapped_slice(),
        }
    }
}

/// What a file is bound to (docs/spec/prediction-index-binary.md §2), taken from what this run loaded. The capped core is not among it: it
/// is read from the file itself, never given to the loader, so a file's index cannot be put on another capped core; and a file is never
/// built with an unseen ceiling nor loaded into a run that has one (the header's field is written 0 and checked).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bind {
    /// The content hash in the header of the mapped `lexicon-core.sjlx`; `None` for a lexicon built from the text.
    pub(crate) lex_hash: Option<[u8; 32]>,
    /// SHA-256 of the n-gram model file.
    pub(crate) lm_hash: [u8; 32],
    kn_hash: [u8; 32],
    class_hash: [u8; 32],
    params: [u64; 4],
}

impl Bind {
    pub(crate) fn of(base: &Lexicon, lm: &Lm) -> Bind {
        let mut lm_hash = [0u8; 32];
        // `Lm::sha256` is 64 hex digits, taken when the model was parsed; anything else leaves zeros, which no file's field equals by accident
        // of this code (the builder writes the same value).
        for (i, pair) in lm.sha256().as_bytes().chunks_exact(2).take(32).enumerate() {
            lm_hash[i] = std::str::from_utf8(pair).ok().and_then(|h| u8::from_str_radix(h, 16).ok()).unwrap_or(0);
        }
        Bind {
            lex_hash: base.core_image_hash(),
            lm_hash,
            kn_hash: lm.kn_sha256().unwrap_or([0; 32]),
            class_hash: lm.class_sha256().unwrap_or([0; 32]),
            params: lm.scoring_bits(),
        }
    }
}

fn align8(x: u64) -> Option<u64> {
    x.checked_add(7).map(|v| v & !7)
}

/// The content hash: SHA-256 of the whole image with its hash field read as zeros.
pub(crate) fn content_hash(b: &[u8]) -> [u8; 32] {
    sha256_zeroed(b, HASH_AT..HASH_AT + 32)
}

/// The image of the three large tables of `idx` and the two tables of `capped` (the capped core `idx` was built from) with the binding `bind`
/// and the tool string `tool`, its content hash filled in. The same tables, binding and tool give the same bytes.
pub(crate) fn encode(capped: &CappedCore, idx: &IndexCore, bind: &Bind, tool: &str) -> Vec<u8> {
    let (ents, rd_to_lex, prefixes) = idx.tables();
    let (capped_ents, overlay_bits) = capped.tables();
    encode_tables(ents, rd_to_lex, prefixes, (capped_ents, overlay_bits), &idx.sections(), bind, tool)
}

/// `encode` of the tables given. The header's field of the capping bits' hash (these overlay bits, no pack
/// bits, no ceiling bits) is written for whoever inspects a file; loading does not compare it (the bits are in the file, under its content hash).
pub(crate) fn encode_tables(
    ents: &Ents,
    rd_to_lex: &U32s,
    prefixes: &Prefixes,
    capped: (&CappedEnts, &[u64]),
    order: &order::Sections,
    bind: &Bind,
    tool: &str,
) -> Vec<u8> {
    let (capped_ents, overlay_bits) = capped;
    let mut lens = [0; NSEG];
    lens[..SEG_ORDER].copy_from_slice(&[
        ents.len() * ENT_BYTES,
        rd_to_lex.len() * 4,
        prefixes.chars.len() * 4,
        prefixes.tab.len() * 4,
        prefixes.pos.len() * 4,
        capped_ents.len() * CAPPED_ENT_BYTES,
        overlay_bits.len() * 8,
    ]);
    for (len, section) in lens[SEG_ORDER..].iter_mut().zip(order) {
        *len = section.len();
    }
    let total = lens.iter().fold(HEADER_LEN, |at, len| at.next_multiple_of(8) + len);
    let mut out = Vec::with_capacity(total);
    out.resize(HEADER_LEN, 0);
    out[..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&VERSION.to_le_bytes());
    let tool = &tool.as_bytes()[..tool.len().min(TOOL_MAX)];
    out[12..16].copy_from_slice(&(tool.len() as u32).to_le_bytes());
    out[TOOL_AT..TOOL_AT + tool.len()].copy_from_slice(tool);
    out[DERIVE_AT..DERIVE_AT + 4].copy_from_slice(&DERIVE_VERSION.to_le_bytes());
    // The unseen-ceiling field (`CEIL_AT`) stays 0: only a capped core without one is written (`CappedCore::tables`).
    out[LEX_HASH_AT..LEX_HASH_AT + 32].copy_from_slice(&bind.lex_hash.unwrap_or([0; 32]));
    out[LM_HASH_AT..LM_HASH_AT + 32].copy_from_slice(&bind.lm_hash);
    out[CAP_HASH_AT..CAP_HASH_AT + 32].copy_from_slice(&sha256(&crate::lm::cap_bits_bytes(overlay_bits, &[], &[])));
    out[KN_HASH_AT..KN_HASH_AT + 32].copy_from_slice(&bind.kn_hash);
    out[CLASS_HASH_AT..CLASS_HASH_AT + 32].copy_from_slice(&bind.class_hash);
    for (i, value) in bind.params.iter().enumerate() {
        let off = PARAMS_AT + i * 8;
        out[off..off + 8].copy_from_slice(&value.to_le_bytes());
    }
    let begin = |out: &mut Vec<u8>, i: usize| {
        let off = out.len().next_multiple_of(8);
        out.resize(off, 0);
        out[SEGS_AT + i * 16..SEGS_AT + i * 16 + 8].copy_from_slice(&(off as u64).to_le_bytes());
        out[SEGS_AT + i * 16 + 8..SEGS_AT + i * 16 + 16].copy_from_slice(&(lens[i] as u64).to_le_bytes());
    };
    begin(&mut out, SEG_ENTS);
    ents.iter().for_each(|e| out.extend_from_slice(&e.to_le()));
    for (i, t) in [
        (SEG_RD_TO_LEX, rd_to_lex),
        (SEG_KEY_CHARS, &prefixes.chars),
        (SEG_KEY_TAB, &prefixes.tab),
        (SEG_BUCKETS, &prefixes.pos),
    ] {
        begin(&mut out, i);
        t.all().iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    }
    begin(&mut out, SEG_CAPPED_ENTS);
    for e in (0..capped_ents.len()).map(|p| capped_ents.get(p)) {
        out.extend_from_slice(&e.off.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
        out.extend_from_slice(&e.score.to_bits().to_le_bytes());
    }
    begin(&mut out, SEG_CAP_BITS);
    overlay_bits.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    for (i, section) in order.iter().enumerate() {
        begin(&mut out, SEG_ORDER + i);
        out.extend_from_slice(section);
    }
    debug_assert_eq!(out.len(), total, "the image is exactly the length computed up front");
    let hash = content_hash(&out);
    out[HASH_AT..HASH_AT + 32].copy_from_slice(&hash);
    out
}

/// The header's bounds on an image: the length, the magic and version, the header fields, and the fixed layout (each section starts where the
/// one before ends, rounded up to 8, the padding is zeros, the last section ends the file). The sections as (offset, length). Every offset and
/// length is added in 64 bits with overflow checked before it becomes a `usize`.
pub(crate) fn container(b: &[u8]) -> R<[(usize, usize); NSEG]> {
    use PredidxError as E;
    // The magic and the version are read before the header's length is asked for: a file of version 1, whose header is shorter, is
    // `Version` however small it is.
    if b.len() < 12 || b.len() as u64 > MAX_FILE {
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
    let tool_len = le32(b, 12) as usize;
    if tool_len > TOOL_MAX
        || !b[TOOL_AT..TOOL_AT + tool_len].iter().all(|c| c.is_ascii_graphic() || *c == b' ')
        || b[TOOL_AT + tool_len..TOOL_AT + TOOL_MAX].iter().any(|&c| c != 0)
        || le32(b, CEIL_AT) > 1
    {
        return Err(E::Header);
    }
    let bad = E::Layout;
    let mut segs = [(0usize, 0usize); NSEG];
    let mut expect = align8(HEADER_LEN as u64).ok_or(bad)?;
    for (i, seg) in segs.iter_mut().enumerate() {
        let (off, len) = (le64(b, SEGS_AT + i * 16), le64(b, SEGS_AT + i * 16 + 8));
        if off != expect || len % ELEM[i] as u64 != 0 {
            return Err(bad);
        }
        let end = off.checked_add(len).ok_or(bad)?;
        let next = if i + 1 == NSEG { end } else { align8(end).ok_or(bad)? };
        if next > b.len() as u64 {
            return Err(bad);
        }
        let (off, len, end, next) = (
            usize::try_from(off).map_err(|_| bad)?,
            usize::try_from(len).map_err(|_| bad)?,
            usize::try_from(end).map_err(|_| bad)?,
            usize::try_from(next).map_err(|_| bad)?,
        );
        if b[end..next].iter().any(|&c| c != 0) {
            return Err(bad);
        }
        *seg = (off, len);
        expect = next as u64;
    }
    if expect != b.len() as u64 {
        return Err(bad);
    }
    Ok(segs)
}

/// The header's binding fields against this run's (`bind`), one kind per field.
fn check_bind(b: &[u8], bind: &Bind) -> R<()> {
    use PredidxError as E;
    let field = |at: usize| &b[at..at + 32];
    if le32(b, DERIVE_AT) != DERIVE_VERSION {
        return Err(E::DeriveVersion);
    }
    if le32(b, CEIL_AT) != 0 {
        return Err(E::UnseenCeil);
    }
    if field(LEX_HASH_AT).iter().all(|&c| c == 0) {
        return Err(E::ZeroLexHash);
    }
    let Some(lex_hash) = bind.lex_hash else { return Err(E::LexiconNotMapped) };
    if field(LEX_HASH_AT) != lex_hash {
        return Err(E::LexHash);
    }
    if field(LM_HASH_AT) != bind.lm_hash {
        return Err(E::LmHash);
    }
    if field(KN_HASH_AT) != bind.kn_hash {
        return Err(E::KnHash);
    }
    if field(CLASS_HASH_AT) != bind.class_hash {
        return Err(E::ClassHash);
    }
    if bind.params.iter().enumerate().any(|(i, &v)| le64(b, PARAMS_AT + i * 8) != v) {
        return Err(E::Params);
    }
    Ok(())
}

/// `rd_to_lex` is exactly the main readings the index lists, in the order the build numbers them (`SylTables::reading_cmp`, the one comparison
/// the build sorts with): every index a main reading, every syllable of it with a zhuyin character, strictly ascending (so none twice), and
/// as many as the lexicon has of that kind. O(the keys' total length); nothing allocated.
fn check_rd_to_lex(rd: U32View<'_>, base: &crate::LexStartupView<'_>, t: &SylTables) -> R<()> {
    use PredidxError as E;
    let n_readings = base.reading_count();
    let mut prev = None;
    for r in rd.iter() {
        if r as usize >= n_readings {
            return Err(E::RdRange);
        }
        if !t.listed_view(base, r) {
            return Err(E::RdSyllable);
        }
        if prev.is_some_and(|p| t.reading_cmp_view(base, p, r) != Ordering::Less) {
            return Err(E::RdOrder);
        }
        prev = Some(r);
    }
    if rd.len() != (0..n_readings as u32).filter(|&r| t.listed_view(base, r)).count() {
        return Err(E::RdCount);
    }
    Ok(())
}

/// The entries against the lexicon and the model (`rd_to_lex` checked before): the fields' ranges, the index order (not strict: two rows of one
/// word under one reading may tie), each model id the model's own for the word, and per reading the words the lexicon lists under it, each as
/// often (so a word has exactly the entries the build gives it, which bounds the chains `LpzCore::build` walks). The sum of the first
/// syllables' character counts over the entries is returned for the buckets' check. O(N + W + V) but for the readings with several entries,
/// whose words are sorted; the allocations are sized by the sections' lengths and the lexicon's word count.
fn check_ents(
    ents: EntsView<'_>,
    rd: U32View<'_>,
    base: &crate::LexStartupView<'_>,
    sv: &crate::lm::LmStartupView<'_>,
    t: &SylTables,
) -> R<u64> {
    use crate::predict::PagedU32;
    use PredidxError as E;
    let (n_rd, n_words) = (rd.len(), base.core_word_count());
    // The model's id of every word of the lexicon, by word number: one walk of the two sorted vocabularies (`LmStartupView::word_ids_iter`)
    // instead of a search of the model's per entry. Stored in 1 MiB pages (`PagedU32`) so transient startup allocations stay below macOS `Malloc Large`.
    let wids = PagedU32::from_iter_len(n_words, sv.word_ids_iter((0..n_words as u32).map(|w| base.word_by_wix(w))));
    let mut ends = PagedU32::new(n_rd, 0);
    let (mut first_total, mut prev) = (0u64, None::<Ent>);
    for e in ents.iter() {
        if e.rd as usize >= n_rd {
            return Err(E::EntReading);
        }
        if e.wix as usize >= n_words {
            return Err(E::EntWord);
        }
        if !e.lp.is_finite() {
            return Err(E::EntScore);
        }
        let r = rd.at(e.rd as usize);
        if e.wlen == 0 || e.wlen as usize != base.reading_syl_ids(r as usize).len() {
            return Err(E::EntWordLen);
        }
        if prev.is_some_and(|p| ent_order(&p, &e) == Ordering::Greater) {
            return Err(E::EntOrder);
        }
        if e.wid != wids.get(e.wix as usize) {
            return Err(E::EntModelId);
        }
        ends.add_assign(e.rd as usize, 1);
        first_total += t.first_chars_view(base, r).ok_or(E::RdSyllable)?.len() as u64;
        prev = Some(e);
    }
    drop(wids);
    // A counting sort of the words by reading: `ends[rd]` becomes where the group of `rd` starts, then (as it is filled) where it ends.
    let mut at = 0u32;
    for i in 0..n_rd {
        let c = ends.get(i);
        ends.set(i, at);
        at += c;
    }
    let mut wixs = PagedU32::new(ents.len(), 0);
    for e in ents.iter() {
        let pos = ends.get(e.rd as usize);
        wixs.set(pos as usize, e.wix);
        ends.set(e.rd as usize, pos + 1);
    }
    // Per reading, the entries' words against the lexicon's rows of it, as multisets of the words themselves: a word number is its word
    // (`word_by_wix`, read in place) and `find_wix` is the inverse of that, so this is the multiset of `find_wix` of the rows without a search
    // per row. A row whose word has no number equals no entry's word.
    let (mut start, mut got, mut want) = (0usize, Vec::<crate::WordBuf<'_>>::new(), Vec::<crate::WordBuf<'_>>::new());
    for k in 0..n_rd {
        let end = ends.get(k) as usize;
        let rows = base.range(rd.at(k) as usize);
        let glen = end - start;
        if glen != rows.len() {
            return Err(E::EntWords);
        }
        if glen == 1 {
            if base.word_by_wix(wixs.get(start)) != base.entry(rows.start).0 {
                return Err(E::EntWords);
            }
            start = end;
            continue;
        }
        got.clear();
        want.clear();
        got.extend((start..end).map(|i| base.word_by_wix(wixs.get(i))));
        want.extend(rows.map(|p| base.entry(p).0));
        start = end;
        got.sort_unstable();
        want.sort_unstable();
        if got != want {
            return Err(E::EntWords);
        }
    }
    Ok(first_total)
}

/// The prefix table (the entries and `rd_to_lex` checked before): the keys and the buckets tile their pools in order; fewer than `MAX_KEYS`
/// keys, each 1 to `MAX_KEY_CHARS` Unicode scalar values, strictly ascending; every bucket non-empty, its positions strictly ascending and
/// entries, each with a first syllable that starts with the key; and the buckets' lengths sum to `first_total`. A bucket that passes holds only
/// entries of its key, each once, so the sum being that of the whole says every prefix of every entry's first syllable has its key and every
/// bucket is complete: what loading and every key rely on (`LpzCore::build`'s `parent`, `LayerLpz::build`). O(the buckets' total length);
/// one key's characters are the only allocation.
fn check_prefixes(
    p: PrefixesView<'_>,
    ents: EntsView<'_>,
    rd: U32View<'_>,
    base: &crate::LexStartupView<'_>,
    t: &SylTables,
    first_total: u64,
) -> R<()> {
    use PredidxError as E;
    let k = p.len();
    if k >= MAX_KEYS {
        return Err(E::PrefixCount);
    }
    let (mut c_at, mut b_at) = (0u64, 0u64);
    for i in 0..k {
        let row = p.tab.slice(i * 4, 4);
        if row.at(0) as u64 != c_at || row.at(2) as u64 != b_at {
            return Err(E::PrefixLayout);
        }
        (c_at, b_at) = (c_at + row.at(1) as u64, b_at + row.at(3) as u64);
        if c_at > p.chars.len() as u64 || b_at > p.pos.len() as u64 {
            return Err(E::PrefixLayout);
        }
    }
    if c_at != p.chars.len() as u64 || b_at != p.pos.len() as u64 {
        return Err(E::PrefixLayout);
    }
    let mut key: Vec<char> = Vec::with_capacity(MAX_KEY_CHARS);
    for i in 0..k {
        let kv = p.key(i);
        if kv.len() == 0 || kv.len() > MAX_KEY_CHARS {
            return Err(E::PrefixKeyLen);
        }
        key.clear();
        for c in kv.iter() {
            key.push(char::from_u32(c).ok_or(E::PrefixKeyChar)?);
        }
        // Numbers against numbers, as the lookup compares them.
        if i > 0 && p.key(i - 1).iter().cmp(kv.iter()) != Ordering::Less {
            return Err(E::PrefixOrder);
        }
        let bucket = p.bucket(i);
        if bucket.len() == 0 {
            return Err(E::BucketEmpty);
        }
        let mut last = None;
        for pos in bucket.iter() {
            if pos as usize >= ents.len() {
                return Err(E::BucketRange);
            }
            if last.is_some_and(|l| l >= pos) {
                return Err(E::BucketOrder);
            }
            let e = ents.get(pos as usize);
            if !t.first_chars_view(base, rd.at(e.rd as usize)).is_some_and(|c| c.starts_with(&key)) {
                return Err(E::BucketMember);
            }
            last = Some(pos);
        }
    }
    if b_at != first_total {
        return Err(E::BucketTotal);
    }
    Ok(())
}

/// The capped entries (`ents`, the section's elements) and the overlay bits (`bits`, the section's bytes) against the lexicon core `base`
/// (a mapped one: `check_bind` came first, so every entry of `base` is a string of its pool with a finite score and its readings' ranges tile
/// the entry positions, `lexbin::Core::validate`). One entry per position and one bit per position, no bit set past the last; then per
/// reading (the main readings and the colloquial ones, the ranges the cap walks): every score finite, the scores never ascending (the decoder
/// takes a reading best first), and the entries' (`off`, `len`) the lexicon's own under that reading, each as often: the cap only re-sorts
/// within a reading, so every string read through a capped entry is one the lexicon file was checked for. O(N) but for the readings the cap
/// re-ordered, whose pairs are sorted; the two buffers are sized by a reading's entry count.
fn check_capped(ents: &[[u8; CAPPED_ENT_BYTES]], bits: &[u8], base: &crate::LexStartupView<'_>) -> R<()> {
    use PredidxError as E;
    assert!(!base.lex().has_layer(), "the file is held against the lexicon's core view");
    let n = base.core_ents();
    if ents.len() != n {
        return Err(E::CappedLen);
    }
    if bits.len() / 8 != n.div_ceil(64) {
        return Err(E::CapBitsLen);
    }
    // With a multiple of 64 positions the last word has no spare bit (and with none there is no word).
    if !n.is_multiple_of(64) && le64(bits, bits.len() - 8) >> (n % 64) != 0 {
        return Err(E::CapBitsSpare);
    }
    let (mut got, mut want) = (Vec::<(u32, u32)>::new(), Vec::<(u32, u32)>::new());
    for range in (0..base.reading_count()).map(|r| base.range(r)).chain(base.colloq_ranges()) {
        let (mut prev, mut same) = (f64::INFINITY, true);
        for p in range.clone() {
            let (e, f) = (capped_ent_from_le(&ents[p]), base.core_ent(p));
            if !e.score.is_finite() {
                return Err(E::CappedScore);
            }
            if e.score > prev {
                return Err(E::CappedOrder);
            }
            prev = e.score;
            same &= (e.off, e.len) == (f.off, f.len);
        }
        if same {
            continue;
        }
        got.clear();
        want.clear();
        got.extend(range.clone().map(|p| capped_ent_from_le(&ents[p])).map(|e| (e.off, e.len)));
        want.extend(range.map(|p| base.core_ent(p)).map(|f| (f.off, f.len)));
        got.sort_unstable();
        want.sort_unstable();
        if got != want {
            return Err(E::CappedEntry);
        }
    }
    Ok(())
}

/// All checked layout offsets and heap tables computed over borrowed `&[u8]` strictly before unmapping `TempMapped` into `BlockFile`.
struct ValidatedPredidx {
    segs: [(usize, usize); NSEG],
    syls: Vec<Option<Syl>>,
    overlay_bits: Vec<u64>,
    deltas: Vec<(usize, f64)>,
    found: Vec<bool>,
    order: order::Checked,
}

/// Runs container, content hash, binding, all structural checks, overlay-bit extraction, `demote` resolution, and lookup validation
/// purely over borrowed `&[u8]`, shared by both `load` (in-memory `Image::Owned`) and `open` (`&TempMapped` before unmapping into `BlockFile`).
fn validate_and_precompute(b: &[u8], base: &Lexicon, lm: &Lm, demote: Option<&Demote>) -> R<ValidatedPredidx> {
    let segs = container(b)?;
    if b[HASH_AT..HASH_AT + 32] != content_hash(b) {
        return Err(PredidxError::Hash);
    }
    check_bind(b, &Bind::of(base, lm))?;
    let section = |i: usize| &b[segs[i].0..segs[i].0 + segs[i].1];
    let u32_view = |i: usize| U32View::Le(section(i).as_chunks::<4>().0);
    let ents = EntsView::Le(section(SEG_ENTS).as_chunks::<ENT_BYTES>().0);
    let rd_to_lex = u32_view(SEG_RD_TO_LEX);
    let prefixes =
        PrefixesView { chars: u32_view(SEG_KEY_CHARS), tab: u32_view(SEG_KEY_TAB), pos: u32_view(SEG_BUCKETS) };
    let lv = base.startup_view();
    let sv = lm.startup_view();
    let t = SylTables::new(base);
    check_rd_to_lex(rd_to_lex, &lv, &t)?;
    let first_total = check_ents(ents, rd_to_lex, &lv, &sv, &t)?;
    check_prefixes(prefixes, ents, rd_to_lex, &lv, &t, first_total)?;
    let capped_slice = section(SEG_CAPPED_ENTS).as_chunks::<CAPPED_ENT_BYTES>().0;
    let bits_slice = section(SEG_CAP_BITS);
    check_capped(capped_slice, bits_slice, &lv)?;
    let overlay_bits: Vec<u64> = bits_slice.as_chunks::<8>().0.iter().map(|w| u64::from_le_bytes(*w)).collect();
    let (deltas, found) = CappedCore::resolve_demote_le(&lv, capped_slice, demote);
    let src = order::Source { ents, readings: rd_to_lex, syls: &t.syls, base: &lv };
    let order = src.check(b, segs[SEG_ORDER..].try_into().unwrap(), prefixes, lm.class_slots())?;
    drop(sv);
    drop(lv);
    Ok(ValidatedPredidx { segs, syls: t.syls, overlay_bits, deltas, found, order })
}

/// Attaches offset-only mapped table handles over `image` without touching any bytes of `image`.
fn finish_load(v: ValidatedPredidx, image: Arc<Image>, base: Arc<Lexicon>, lm: &Lm) -> CappedCore {
    let segs = v.segs;
    let table = |i: usize| U32s::Mapped { image: image.clone(), off: segs[i].0, n: segs[i].1 / 4 };
    let ents = Ents::Mapped { image: image.clone(), off: segs[SEG_ENTS].0, n: segs[SEG_ENTS].1 / ENT_BYTES };
    let rd_to_lex = table(SEG_RD_TO_LEX);
    let prefixes = Prefixes { chars: table(SEG_KEY_CHARS), tab: table(SEG_KEY_TAB), pos: table(SEG_BUCKETS) };
    let (lpz, order) = v.order.attach(&image);
    let capped_ents =
        CappedEnts::Mapped { image, off: segs[SEG_CAPPED_ENTS].0, n: segs[SEG_CAPPED_ENTS].1 / CAPPED_ENT_BYTES };
    let capped = CappedCore::from_mapped_resolved(&base, capped_ents, v.overlay_bits, v.deltas, v.found, lm);
    let mut core = IndexCore::assemble_with_lpz(base, ents, v.syls, rd_to_lex, prefixes, lpz);
    core.order = Some(order);
    let fresh = capped.set_index(core);
    debug_assert!(fresh, "a capped core just made has no index yet");
    capped
}

/// The capped core over `image` (docs/spec/prediction-index-binary.md §4), with its part of the prediction index in it, for the lexicon
/// core `base` (a lexicon without a layer) and the model `lm` that this run loaded: the header's bounds, the content hash, the binding, then
/// every structural check, in this order and every time (a matching hash skips nothing); then the capped core is put together from the two
/// checked sections (`demote`, this run's table, is resolved on them), and the index reads the validated lookups in place. The caller gets the two only together, so a file's index is never on another capped core.
/// Nothing here panics or loops on any bytes.
pub(crate) fn load(image: Arc<Image>, base: Arc<Lexicon>, lm: &Lm, demote: Option<&Demote>) -> R<CappedCore> {
    let Image::Owned(bytes) = &*image else {
        return Err(PredidxError::Io);
    };
    let validated = validate_and_precompute(bytes, &base, lm, demote)?;
    Ok(finish_load(validated, image, base, lm))
}

/// `load` of the file at `path`, opened once and temporarily mapped read-only (`TempMapped`): all checks, `demote` resolution,
/// and lookup validation run on `&TempMapped`, then `TempMapped` drops completely and the exact same open `File` handle is
/// wrapped in `Image::Cached(BlockFile)`.
#[cfg(test)]
pub(crate) fn open(path: &Path, base: Arc<Lexicon>, lm: &Lm, demote: Option<&Demote>) -> R<CappedCore> {
    open_mode(path, base, lm, demote, crate::storage::backing::AssetMode::MemoryFirst)
}

/// `open` in load mode `mode` (docs/spec/c-abi.md §5.6): with `AssetMode::SpeedFirst` the file is mapped whole, checked on that mapping
/// with the same checks, and kept mapped for the core's life (`Image::Cached` over a mapped `BlockFile`; SPEEDFIRST-FULLMAP §1.1).
pub(crate) fn open_mode(
    path: &Path,
    base: Arc<Lexicon>,
    lm: &Lm,
    demote: Option<&Demote>,
    mode: crate::storage::backing::AssetMode,
) -> R<CappedCore> {
    let map_err = |e| match e {
        crate::mmap::MapError::Io => PredidxError::Io,
        crate::mmap::MapError::Empty | crate::mmap::MapError::TooLarge => PredidxError::Size,
    };
    if mode == crate::storage::backing::AssetMode::SpeedFirst {
        // SAFETY: as below, for as long as the core lives: a page past a new end is a SIGBUS, this mode's stated posture (docs/spec/models.md §2.2).
        let staged = unsafe { crate::mmap::StagedMapped::open_bounded(path, Some(MAX_FILE)) }.map_err(map_err)?;
        let validated = validate_and_precompute(&staged, &base, lm, demote)?;
        let image = Arc::new(Image::Cached(crate::block_cache::BlockFile::from_mapped(staged.seal())));
        return Ok(finish_load(validated, image, base, lm));
    }
    let (file, len) = crate::mmap::open_regular_file(path, Some(MAX_FILE)).map_err(|e| match e {
        crate::mmap::MapError::Io => PredidxError::Io,
        crate::mmap::MapError::Empty | crate::mmap::MapError::TooLarge => PredidxError::Size,
    })?;
    // SAFETY: as for `lexbin::open`: the file must not be rewritten in place or truncated while `TempMapped` is alive. The App's copy is
    // replaced with the whole bundle, by rename, and `lexbin::write_atomic` (the only writer here) renames a new file over it; a file given
    // to `--predidx-bin` is the operator's promise. `temp` is declared after `file` so error-path drop unmaps before closing `file`.
    let temp = unsafe { crate::mmap::TempMapped::from_open_file(&file, len) }.map_err(|e| match e {
        crate::mmap::MapError::Io => PredidxError::Io,
        crate::mmap::MapError::Empty | crate::mmap::MapError::TooLarge => PredidxError::Size,
    })?;
    let validated = validate_and_precompute(&temp, &base, lm, demote)?;
    drop(temp);
    let image = Arc::new(Image::Cached(crate::block_cache::BlockFile::from_open_file(Arc::new(file), len)));
    Ok(finish_load(validated, image, base, lm))
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "<dir>".into())
}

/// The image of the core's part of the prediction index of `data_dir` and the model at `lm_path`, built by the engine's own code: the
/// always-on lexicon mapped from `data_dir`'s `lexicon-core.sjlx` as the engine maps it (no such file is an error: the image is bound to that
/// file's hash) and held against the SHA-256 of its five source files in `data_dir` (so the overlay-add.tsv and names-add.tsv the cap reads
/// next are the ones the lexicon file was built from: the binding to that file's hash is a binding to their bytes), capped as
/// `Engine::load_lm` caps a lexicon without this file (`capped_core_streamed`: overlay-add.tsv and names-add.tsv, no pack), `IndexCore::new`;
/// checked by `load` (the same checks as loading) before it is returned.
pub fn build_image(data_dir: &Path, lm_path: &Path) -> Result<Vec<u8>, String> {
    let lm = Lm::load(lm_path).map_err(|e| format!("cannot load the model {}: {e}", file_name(lm_path)))?;
    build_image_with(data_dir, &lm, TOOL)
}

/// `build_image` with the model loaded and the header's tool string given (a test pins the bytes of a fixed input, whatever the crate's version).
pub(crate) fn build_image_with(data_dir: &Path, lm: &Lm, tool: &str) -> Result<Vec<u8>, String> {
    let lex_path = data_dir.join(crate::assets::LEXICON_BIN_FILE);
    if matches!(std::fs::symlink_metadata(&lex_path), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
        return Err(format!(
            "no {} in {}: build it first (shanjie-eval lexbin build)",
            crate::assets::LEXICON_BIN_FILE,
            file_name(data_dir)
        ));
    }
    let core = crate::lexbin::open(
        &lex_path,
        data_dir,
        true,
        crate::tone3::neutral_delta(),
        true,
        crate::storage::backing::AssetMode::MemoryFirst,
    )
    .map_err(|e| format!("{}: {e}", crate::assets::LEXICON_BIN_FILE))?;
    let base = Arc::new(Lexicon::over(Arc::new(core)));
    let demote = std::fs::read_to_string(data_dir.join("demote.tsv"))
        .map_err(|e| format!("cannot read demote.tsv ({:?})", e.kind()))?;
    let demote = crate::lm::Demote::parse(&demote).ok_or("cannot parse demote.tsv")?;
    let capped = crate::assets::capped_core_streamed(&base, data_dir, lm, Some(&demote))
        .map_err(|_| "cannot read overlay-add.tsv or names-add.tsv")?;
    let image = encode(&capped, &capped.index_core(base.clone(), lm), &Bind::of(&base, lm), tool);
    load(Arc::new(Image::Owned(image.clone())), base, lm, Some(&demote))
        .map_err(|e| format!("the built image fails its own checks: {e}"))?;
    Ok(image)
}
