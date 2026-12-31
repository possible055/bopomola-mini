pub mod binary;
mod builder;
mod core;
mod decode;
mod entries;
mod keys;
mod layer;
mod query;
mod startup;
#[cfg(test)]
mod tests;
mod tolerant;

pub use builder::OverlayLayer;
pub(crate) use builder::{Builder, Ent, MANUAL_TAG, Reading, overlay_row};
#[cfg(test)]
pub(crate) use builder::{SRC_BASE, SRC_OVL_PACK};
pub(crate) use core::{Core, CoreBytes, CoreParts, Tab};
pub use decode::{Learner, NoLearning, decode, decode_beam, decode_beam_toneless};
pub(crate) use keys::{
    KeyIds, Keys, be64_prefix, gallop, key_at, key_at_cached, le32, le64, partition, reading_at, reading_at_cached,
    search, search_range,
};
#[cfg(test)]
pub(crate) use layer::ROW_PACK;
pub(crate) use layer::{Layer, ROW_EXEMPT, ROW_FORCED, bit, key_hash};
pub(crate) use startup::{CoreStartupView, LexStartupView};

use crate::{block_cache, flypy, fuzzy, lm, mmap};
use std::fmt;
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadScore {
        token_len: usize,
    },
    EmptyLexicon,
    NoPath {
        len: usize,
    },
    MissingSeparator {
        line_len: usize,
    },
    BadOverlayRow {
        line_len: usize,
    },
    OverlayDuplicate {
        word_len: usize,
    },
    BadVariants {
        line: usize,
    },
    BadForms {
        line: usize,
    },
    BadFormsExtra {
        line: usize,
    },
    BadAccept {
        line: usize,
    },
    AcceptMismatch {
        row: usize,
    },
    BadVariantOrder {
        line: usize,
    },
    /// A row tagged `tone3::COLLOQ_TAG` in the rows of a pack layer (row number from 1, over all the layer's rows): the core holds those rows.
    LayerColloqRow {
        row: usize,
    },
    /// The always-on lexicon built from the text exceeds a cap of its `SJLX0001` image (docs/spec/lexicon-binary.md §4.3: the syllable names,
    /// the manual, variant or `overlay_extra` rows, a manual or variant row's length): the kind of the cap.
    LexiconCap(binary::LexbinError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadScore { token_len } => write!(f, "bad score (token length {token_len})"),
            Error::EmptyLexicon => write!(f, "empty lexicon"),
            Error::NoPath { len } => write!(f, "no decode path (input length {len})"),
            Error::MissingSeparator { line_len } => {
                write!(f, "missing separator (line length {line_len})")
            }
            Error::BadOverlayRow { line_len } => write!(f, "bad overlay row (line length {line_len})"),
            Error::OverlayDuplicate { word_len } => {
                write!(f, "overlay duplicates a base entry (word length {word_len})")
            }
            Error::BadVariants { line } => write!(f, "bad variants table (line {line})"),
            Error::BadForms { line } => write!(f, "bad forms table (line {line})"),
            Error::BadFormsExtra { line } => write!(f, "bad forms-extra table (line {line})"),
            Error::BadAccept { line } => write!(f, "bad accept file (line {line})"),
            Error::AcceptMismatch { row } => write!(f, "accept file does not match the rows (row {row})"),
            Error::BadVariantOrder { line } => write!(f, "bad variant-order table (line {line})"),
            Error::LayerColloqRow { row } => {
                write!(f, "a colloquial row in the pack rows (row {row}): the packs may not hold them")
            }
            Error::LexiconCap(e) => write!(f, "the always-on lexicon exceeds a cap of lexicon-core.sjlx ({e:?})"),
        }
    }
}
impl std::error::Error for Error {}

pub type Syls = Vec<String>;

/// The lexicon as its users see it: the always-on rows (`Core`: the base, the overlay, the sandhi and the names layers), read-only and shared
/// between engines, and over it the rows of the enabled packs (`Layer`), looked up at query time. A lexicon parsed from text alone has no layer.
/// Positions: a reading index below `core.readings.len()` is a core reading, one from there on a reading only the layer has; an entry position
/// below `core.ents.len()` is a core entry, one from there on a layer entry. A core reading the layer replaces (`Layer::over`) keeps its index
/// and answers with the layer's entries.
pub(crate) static NEXT_LEXICON_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct Lexicon {
    pub(crate) id: u64,
    pub max_len: usize,
    pub(crate) core: Arc<Core>,
    pub(crate) layer: Option<Layer>,
    /// The overlay rows tagged `manual` (the core's, then the layer's) and the rerank-protect rows (`with_protected`; docs/spec/decoder.md §7),
    /// shared with every rerank job of an engine built on this lexicon.
    pub(crate) manual: Arc<ManualSet>,
    /// Fuzzy input tables (docs/spec/decoder.md §6.2), built once, at the first lookup that needs them (`tol`): a
    /// lexicon that is only ever read without fuzzy input never builds them.
    pub(crate) tol: OnceLock<fuzzy::Tolerance>,
    /// Lazy scheme-independent toneless Bopomofo index for Double Pinyin (`flypy`), built once on first lookup.
    pub(crate) toneless: OnceLock<flypy::TonelessIndex>,
}

/// The bytes of an in-place core: on the heap (the text route, tests) or the persistent read-only mapping of `lexicon-core.sjlx` that
/// `lexbin::open` keeps in speed-first mode (docs/spec/c-abi.md §5.6). Both read zero-copy as `&[u8]`.
pub(crate) enum OwnedBytes {
    Heap(Box<[u8]>),
    Map(mmap::Mapped),
}

impl std::ops::Deref for OwnedBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            OwnedBytes::Heap(b) => b,
            OwnedBytes::Map(m) => m,
        }
    }
}

impl From<Box<[u8]>> for OwnedBytes {
    fn from(b: Box<[u8]>) -> Self {
        OwnedBytes::Heap(b)
    }
}

/// A word string returned from the lexicon or digit table: borrowed zero-copy when backed by an in-memory buffer or layer,
/// stack-inlined (up to 64 UTF-8 bytes) for common words read through `BlockFile`, or heap-boxed for longer validated words.
#[derive(Clone)]
pub enum WordBuf<'a> {
    Borrowed(&'a str),
    Inline { buf: [u8; 64], len: u8 },
    Owned(Box<str>),
}

impl<'a> WordBuf<'a> {
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            WordBuf::Borrowed(s) => s,
            WordBuf::Inline { buf, len } => {
                let n = *len as usize;
                if n > buf.len() {
                    panic!("{}", block_cache::IO_PANIC_MSG);
                }
                std::str::from_utf8(&buf[..n]).unwrap_or_else(|_| panic!("{}", block_cache::IO_PANIC_MSG))
            }
            WordBuf::Owned(s) => s,
        }
    }

    #[inline]
    pub fn into_string(self) -> String {
        String::from(self)
    }

    /// Copy `s` into an owned `WordBuf<'static>` (stack-inline for `<= 64` bytes, heap-boxed
    /// otherwise; zero heap allocation for virtually all CJK lexicon words).
    #[inline]
    pub(crate) fn from_str_owned(s: &str) -> WordBuf<'static> {
        let bytes = s.as_bytes();
        if bytes.len() <= 64 {
            let mut buf = [0u8; 64];
            buf[..bytes.len()].copy_from_slice(bytes);
            WordBuf::Inline { buf, len: bytes.len() as u8 }
        } else {
            WordBuf::Owned(s.to_owned().into_boxed_str())
        }
    }
}

impl std::ops::Deref for WordBuf<'_> {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for WordBuf<'_> {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for WordBuf<'_> {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for WordBuf<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for WordBuf<'_> {}

impl PartialEq<str> for WordBuf<'_> {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for WordBuf<'_> {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<WordBuf<'_>> for str {
    #[inline]
    fn eq(&self, other: &WordBuf<'_>) -> bool {
        self == other.as_str()
    }
}

impl PartialEq<WordBuf<'_>> for &str {
    #[inline]
    fn eq(&self, other: &WordBuf<'_>) -> bool {
        *self == other.as_str()
    }
}

impl PartialEq<String> for WordBuf<'_> {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<&String> for WordBuf<'_> {
    #[inline]
    fn eq(&self, other: &&String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<WordBuf<'_>> for String {
    #[inline]
    fn eq(&self, other: &WordBuf<'_>) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<WordBuf<'_>> for &String {
    #[inline]
    fn eq(&self, other: &WordBuf<'_>) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialOrd for WordBuf<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WordBuf<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl std::hash::Hash for WordBuf<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl fmt::Display for WordBuf<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for WordBuf<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl<'a> From<&'a str> for WordBuf<'a> {
    #[inline]
    fn from(s: &'a str) -> Self {
        WordBuf::Borrowed(s)
    }
}

impl From<WordBuf<'_>> for String {
    #[inline]
    fn from(w: WordBuf<'_>) -> Self {
        w.as_str().to_owned()
    }
}

/// Reads a UTF-8 word from `bf` within section `[base_off, base_off + sec_len)` enforcing `len <= max_bytes`
/// before any heap allocation, failing closed with `IO_PANIC_MSG` on overflow, out-of-bounds, I/O error, or invalid UTF-8.
pub(crate) fn read_word_buf_from_block_file(
    bf: &block_cache::BlockFile,
    base_off: usize,
    sec_len: usize,
    off: u32,
    len: u32,
    max_bytes: usize,
) -> WordBuf<'static> {
    let off = off as usize;
    let len = len as usize;
    let end = off.checked_add(len).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
    if len > max_bytes || end > sec_len {
        panic!("{}", block_cache::IO_PANIC_MSG);
    }
    let abs = base_off.checked_add(off).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
    if len == 0 {
        return WordBuf::Borrowed("");
    }
    if len <= 64 {
        let mut buf = [0u8; 64];
        bf.read_exact_at(abs, &mut buf[..len]);
        if std::str::from_utf8(&buf[..len]).is_err() {
            panic!("{}", block_cache::IO_PANIC_MSG);
        }
        WordBuf::Inline { buf, len: len as u8 }
    } else {
        let mut buf = vec![0u8; len];
        bf.read_exact_at(abs, &mut buf);
        let s = String::from_utf8(buf).unwrap_or_else(|_| panic!("{}", block_cache::IO_PANIC_MSG));
        WordBuf::Owned(s.into_boxed_str())
    }
}

/// The words added by hand (`manual` rows of overlay-add.tsv) and the rerank-protect words (`Lexicon::with_protected`) as (word, reading):
/// the small model's rerank must not take one out of the n-gram's first choice (`tinylm::manual_mask`). Built where the lexicon is loaded
/// (`Lexicon::parse_with`, then `engine::load_lexicon_extra_mode` adds the protect rows), so the engine and the evaluation CLI share it.
/// A row whose word does not have one character per syllable is not kept (the lexicon guarantees it for the shipped rows).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ManualSet {
    pub(crate) words: Vec<(Vec<char>, Vec<String>)>,
    /// The protect rows marked `whole`: protected only when the word is typed alone.
    whole: Vec<(Vec<char>, Vec<String>)>,
}

impl ManualSet {
    /// A set of (word, reading with `-` between the syllables) pairs; for tests.
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, &'a str)>) -> ManualSet {
        let mut set = ManualSet::default();
        pairs.into_iter().for_each(|(w, r)| set.push(w, r));
        set
    }

    fn pair(word: &str, reading: &str) -> Option<(Vec<char>, Vec<String>)> {
        let chars: Vec<char> = word.chars().collect();
        let syls: Vec<String> = reading.split('-').map(String::from).collect();
        (chars.len() == syls.len()).then_some((chars, syls))
    }

    pub(crate) fn push(&mut self, word: &str, reading: &str) {
        self.words.extend(Self::pair(word, reading));
    }

    pub(crate) fn push_whole(&mut self, word: &str, reading: &str) {
        self.whole.extend(Self::pair(word, reading));
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty() && self.whole.is_empty()
    }

    pub fn len(&self) -> usize {
        self.words.len() + self.whole.len()
    }

    /// Whether `word` under `syls` is protected when it is typed alone.
    pub(crate) fn has_whole(&self, word: &[char], syls: &[String]) -> bool {
        self.whole.iter().any(|(w, r)| w == word && r == syls)
    }

    /// `has_whole` under any reading.
    pub(crate) fn has_whole_word(&self, word: &str) -> bool {
        self.whole.iter().any(|(w, _)| w.iter().copied().eq(word.chars()))
    }

    /// The (word, syllables) pairs protected wherever the first choice holds them.
    pub fn iter(&self) -> impl Iterator<Item = (&[char], &[String])> {
        self.words.iter().map(|(w, r)| (w.as_slice(), r.as_slice()))
    }
}

/// One row of `data/lexicon/variant-order.tsv` (docs/spec/decoder.md §2.3): under `reading`, the lexicon score of `less` (the
/// spelling people type less) is at most that of `more` minus `VARIANT_GAP`. Mirrored by `load_variant_order` in reference/proto/ime.py.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantRow {
    pub reading: Vec<String>,
    pub less: String,
    pub more: String,
}

/// The gap the variant-order rows keep between the two spellings' scores.
pub const VARIANT_GAP: f64 = 0.01;

/// The parsed variant-order table. `parse` is as strict as the Python loader: 4 fields without surrounding whitespace, a (reading, less)
/// key only once, less != more, no `more` that is another row's `less` (no chains). That both spellings exist under the reading is
/// checked where the table meets a lexicon (`Lexicon::parse_with_variants`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VariantOrder {
    pub(crate) rows: Vec<(usize, VariantRow)>,
}

impl VariantOrder {
    /// `Err(BadVariantOrder { line })` names the first bad line (1-based).
    pub fn parse(text: &str) -> Result<VariantOrder, Error> {
        let mut rows: Vec<(usize, VariantRow)> = Vec::new();
        for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.is_empty() && !l.starts_with('#')) {
            let bad = Error::BadVariantOrder { line: i + 1 };
            let f: Vec<&str> = line.split('\t').collect();
            let [reading, less, more, source] = f[..] else { return Err(bad) };
            let edge = |s: &str| s.is_empty() || s.starts_with(lm::DEMOTE_EDGE) || s.ends_with(lm::DEMOTE_EDGE);
            if [reading, less, more, source].into_iter().any(edge)
                || less == more
                || rows.iter().any(|(_, r)| r.reading.join("-") == reading && r.less == less)
            {
                return Err(bad);
            }
            rows.push((
                i + 1,
                VariantRow {
                    reading: reading.split('-').map(String::from).collect(),
                    less: less.to_string(),
                    more: more.to_string(),
                },
            ));
        }
        for (line, r) in &rows {
            if rows.iter().any(|(_, o)| o.less == r.more) {
                return Err(Error::BadVariantOrder { line: *line });
            }
        }
        Ok(VariantOrder { rows })
    }
}
