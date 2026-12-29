use crate::Lexicon;
use crate::predict::index::binary::Image;
use crate::predict::{Syl, parse_syl};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

/// One lexicon entry of the index, 24 bytes with no padding on 32-bit and 64-bit targets (all fields are full `f64`/`u32`, nothing is packed).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Ent {
    pub(crate) lp: f64,
    /// Id in the language model (u32::MAX: not in it).
    pub(crate) wid: u32,
    /// The word's dense id, `Lexicon::find_wix` (equal for equal words): in the core's part also its sort rank, the core's `by_word` being
    /// sorted by the word's bytes. The layer's words are numbered after the core's and are not in byte order across the two parts.
    pub(crate) wix: u32,
    /// Reading number in the entry's part; a part numbers its readings in the order of their `-`-joined text, so it is also the reading's sort
    /// rank inside the part (`rd_to_lex` maps it back).
    pub(crate) rd: u32,
    pub(crate) wlen: u32,
}
const _: () = assert!(std::mem::size_of::<Ent>() == 24 && std::mem::align_of::<Ent>() == 8);
/// An entry's bytes in `predidx-core.sjpi` (docs/spec/prediction-index-binary.md §3): `lp` (f64 bits), `wid`, `wix`, `rd`, `wlen`, little-endian.
pub(crate) const ENT_BYTES: usize = 24;

impl Ent {
    pub(crate) fn to_le(self) -> [u8; ENT_BYTES] {
        let mut b = [0; ENT_BYTES];
        b[..8].copy_from_slice(&self.lp.to_bits().to_le_bytes());
        for (i, v) in [self.wid, self.wix, self.rd, self.wlen].into_iter().enumerate() {
            b[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
    #[inline]
    pub(super) fn from_le(b: &[u8; ENT_BYTES]) -> Ent {
        let u = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        Ent {
            lp: f64::from_bits(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])),
            wid: u(8),
            wix: u(12),
            rd: u(16),
            wlen: u(20),
        }
    }
}

/// The index order of two entries of one part: (-lp, word length, reading, word). Shared by the build (the sort) and by the check of a mapped file.
pub(crate) fn ent_order(a: &Ent, b: &Ent) -> Ordering {
    b.lp.partial_cmp(&a.lp)
        .unwrap_or(Ordering::Equal)
        .then(a.wlen.cmp(&b.wlen))
        .then(a.rd.cmp(&b.rd))
        .then(a.wix.cmp(&b.wix))
}

/// Lock-releasing direct-read chunked iterator over `Ent` entries in a `BlockFile`
/// (bypasses `BlockCache` so full-table sequential sweeps never pollute or fragment the cache).
struct EntsCachedIter<'a> {
    file: &'a crate::block_cache::BlockFile,
    off: usize,
    rem: usize,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
}

impl<'a> EntsCachedIter<'a> {
    const CHUNK_ENTS: usize = 2730; // 65,520 bytes (~64 KiB)

    fn new(file: &'a crate::block_cache::BlockFile, off: usize, n: usize) -> Self {
        Self { file, off, rem: n, buf: Vec::new(), pos: 0, len: 0 }
    }
}

impl Iterator for EntsCachedIter<'_> {
    type Item = Ent;
    fn next(&mut self) -> Option<Ent> {
        if self.pos == self.len {
            if self.rem == 0 {
                return None;
            }
            let take = self.rem.min(Self::CHUNK_ENTS);
            let bytes = take * ENT_BYTES;
            if self.buf.len() < bytes {
                self.buf.resize(bytes, 0);
            }
            self.file.read_direct_exact_at(self.off, &mut self.buf[..bytes]);
            self.off += bytes;
            self.rem -= take;
            self.pos = 0;
            self.len = take;
        }
        let p = self.pos * ENT_BYTES;
        self.pos += 1;
        let chunk: &[u8; ENT_BYTES] = self.buf[p..p + ENT_BYTES].try_into().unwrap();
        Some(Ent::from_le(chunk))
    }
}

/// Iterator over `EntsView`.
enum EntsViewIter<'a> {
    Native(std::slice::Iter<'a, Ent>),
    Le(std::slice::Iter<'a, [u8; ENT_BYTES]>),
    Cached(EntsCachedIter<'a>),
}

impl Iterator for EntsViewIter<'_> {
    type Item = Ent;
    #[inline]
    fn next(&mut self) -> Option<Ent> {
        match self {
            EntsViewIter::Native(it) => it.next().copied(),
            EntsViewIter::Le(it) => it.next().map(Ent::from_le),
            EntsViewIter::Cached(it) => it.next(),
        }
    }
}

/// Lock-releasing copy-out chunked iterator over little-endian `u32` values in a `BlockFile`.
struct U32CachedIter<'a> {
    file: &'a crate::block_cache::BlockFile,
    off: usize,
    rem: usize,
    buf: [u8; 256],
    pos: usize,
    len: usize,
}

impl<'a> U32CachedIter<'a> {
    fn new(file: &'a crate::block_cache::BlockFile, off: usize, n: usize) -> Self {
        Self { file, off, rem: n, buf: [0u8; 256], pos: 0, len: 0 }
    }
}

impl Iterator for U32CachedIter<'_> {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        if self.pos == self.len {
            if self.rem == 0 {
                return None;
            }
            let take = self.rem.min(64);
            let bytes = take * 4;
            self.file.read_exact_at(self.off, &mut self.buf[..bytes]);
            self.off += bytes;
            self.rem -= take;
            self.pos = 0;
            self.len = take;
        }
        let p = self.pos * 4;
        self.pos += 1;
        Some(u32::from_le_bytes([self.buf[p], self.buf[p + 1], self.buf[p + 2], self.buf[p + 3]]))
    }
}

/// Iterator over `U32View`.
#[allow(clippy::large_enum_variant)] // stack-allocated hot-path iterator over prediction index slices
enum U32ViewIter<'a> {
    Native(std::slice::Iter<'a, u32>),
    Le(std::slice::Iter<'a, [u8; 4]>),
    Cached(U32CachedIter<'a>),
}

impl Iterator for U32ViewIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            U32ViewIter::Native(it) => it.next().copied(),
            U32ViewIter::Le(it) => it.next().copied().map(u32::from_le_bytes),
            U32ViewIter::Cached(it) => it.next(),
        }
    }
}

/// The entries of the core's part: built on the heap, or the `ents` section of a loaded `predidx-core.sjpi` (`BlockFile` or `Vec<u8>`),
/// each entry decoded little-endian where it is read (no `unsafe`, no reinterpreted slice).
pub(crate) enum Ents {
    Built(Vec<Ent>),
    Mapped { image: Arc<Image>, off: usize, n: usize },
}

impl Ents {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Ents::Built(v) => v.len(),
            Ents::Mapped { n, .. } => *n,
        }
    }
    /// Entry `i`; panics past the end, like a slice.
    #[inline]
    pub(crate) fn get(&self, i: usize) -> Ent {
        self.view().get(i)
    }
    /// Every entry, with where they are found once (`EntsView`).
    #[inline]
    pub(crate) fn view(&self) -> EntsView<'_> {
        match self {
            Ents::Built(v) => EntsView::Native(v),
            Ents::Mapped { image, off, n } => match image.bytes() {
                Some(b) => EntsView::Le(b[*off..off + n * ENT_BYTES].as_chunks::<ENT_BYTES>().0),
                None => match &**image {
                    Image::Cached(file) => EntsView::Cached { file, off: *off, n: *n },
                    Image::Owned(_) => unreachable!(),
                },
            },
        }
    }
    pub(in crate::predict) fn startup<'a>(&'a self, mapped: Option<&'a [u8]>) -> EntsView<'a> {
        match (self, mapped) {
            (Ents::Mapped { off, n, .. }, Some(b)) => {
                EntsView::Le(b[*off..off + n * ENT_BYTES].as_chunks::<ENT_BYTES>().0)
            }
            _ => self.view(),
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = Ent> + '_ {
        self.view().iter()
    }
    #[inline]
    pub(crate) fn is_mapped(&self) -> bool {
        matches!(self, Ents::Mapped { .. })
    }
}

/// The entries of an `Ents`: native values, little-endian bytes, or a `BlockFile` range.
#[derive(Clone, Copy)]
pub(crate) enum EntsView<'a> {
    Native(&'a [Ent]),
    Le(&'a [[u8; ENT_BYTES]]),
    Cached { file: &'a crate::block_cache::BlockFile, off: usize, n: usize },
}

impl<'a> EntsView<'a> {
    #[inline]
    pub(crate) fn len(self) -> usize {
        match self {
            EntsView::Native(v) => v.len(),
            EntsView::Le(v) => v.len(),
            EntsView::Cached { n, .. } => n,
        }
    }
    /// Entry `i`; panics past the end, like a slice.
    #[inline]
    pub(crate) fn get(self, i: usize) -> Ent {
        match self {
            EntsView::Native(v) => v[i],
            EntsView::Le(v) => Ent::from_le(&v[i]),
            EntsView::Cached { file, off, n } => {
                assert!(i < n, "entry index out of bounds");
                let b = file.read_array::<ENT_BYTES>(off + i * ENT_BYTES);
                Ent::from_le(&b)
            }
        }
    }
    pub(crate) fn iter(self) -> impl Iterator<Item = Ent> + 'a {
        match self {
            EntsView::Native(v) => EntsViewIter::Native(v.iter()),
            EntsView::Le(v) => EntsViewIter::Le(v.iter()),
            EntsView::Cached { file, off, n } => EntsViewIter::Cached(EntsCachedIter::new(file, off, n)),
        }
    }
}

/// A table of `u32`: built on the heap, or a section of a loaded `predidx-core.sjpi` read little-endian on demand (see `Ents`).
pub(crate) enum U32s {
    Built(Vec<u32>),
    Mapped { image: Arc<Image>, off: usize, n: usize },
}

impl U32s {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            U32s::Built(v) => v.len(),
            U32s::Mapped { n, .. } => *n,
        }
    }
    #[inline]
    pub(crate) fn get(&self, i: usize) -> u32 {
        self.view(i, 1).at(0)
    }
    /// The `len` values from `at`; panics past the end, like a slice.
    #[inline]
    pub(crate) fn view(&self, at: usize, len: usize) -> U32View<'_> {
        match self {
            U32s::Built(v) => U32View::Native(&v[at..at + len]),
            U32s::Mapped { image, off, n } => {
                assert!(at.checked_add(len).is_some_and(|e| e <= *n), "a range past the end");
                let byte_off = at.checked_mul(4).and_then(|d| off.checked_add(d)).expect("u32 offset overflow");
                match image.bytes() {
                    Some(b) => {
                        let byte_end =
                            len.checked_mul(4).and_then(|d| byte_off.checked_add(d)).expect("u32 end overflow");
                        U32View::Le(b[byte_off..byte_end].as_chunks::<4>().0)
                    }
                    None => match &**image {
                        Image::Cached(file) => U32View::Cached { file, off: byte_off, n: len },
                        Image::Owned(_) => unreachable!(),
                    },
                }
            }
        }
    }
    pub(crate) fn all(&self) -> U32View<'_> {
        self.view(0, self.len())
    }
    /// One-shot startup/build view over `U32s` that temporarily maps a file-backed `predidx-core.sjpi`
    /// (falling back to `Owned` bytes or `BlockFile`) and unmaps on `Drop` without polluting `BlockCache`.
    pub(crate) fn startup_view(&self) -> U32StartupView<'_> {
        let tmp = match self {
            U32s::Mapped { image, .. } => image.temp_map(),
            U32s::Built(_) => None,
        };
        U32StartupView { src: self, tmp }
    }
}

pub(crate) struct U32StartupView<'a> {
    src: &'a U32s,
    tmp: Option<crate::mmap::TempMapped>,
}

impl U32StartupView<'_> {
    pub(in crate::predict) fn mapping(&self) -> Option<&[u8]> {
        self.tmp.as_deref()
    }

    #[inline]
    pub(crate) fn get(&self, i: usize) -> u32 {
        match (self.src, &self.tmp) {
            (U32s::Built(v), _) => v[i],
            (U32s::Mapped { off, .. }, Some(t)) => {
                let at = off + i * 4;
                u32::from_le_bytes([t[at], t[at + 1], t[at + 2], t[at + 3]])
            }
            (U32s::Mapped { image, off, .. }, None) => {
                if let Some(b) = image.owned_bytes() {
                    let at = off + i * 4;
                    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
                } else {
                    self.src.get(i)
                }
            }
        }
    }
}

/// A run of a `U32s`: native values, little-endian bytes, or a `BlockFile` range. Values compare as numbers (never as bytes).
#[derive(Clone, Copy)]
pub(crate) enum U32View<'a> {
    Native(&'a [u32]),
    Le(&'a [[u8; 4]]),
    Cached { file: &'a crate::block_cache::BlockFile, off: usize, n: usize },
}

impl<'a> U32View<'a> {
    #[inline]
    pub(crate) fn len(self) -> usize {
        match self {
            U32View::Native(v) => v.len(),
            U32View::Le(v) => v.len(),
            U32View::Cached { n, .. } => n,
        }
    }
    #[inline]
    pub(crate) fn at(self, i: usize) -> u32 {
        match self {
            U32View::Native(v) => v[i],
            U32View::Le(v) => u32::from_le_bytes(v[i]),
            U32View::Cached { file, off, n } => {
                assert!(i < n, "u32 index out of bounds");
                file.read_u32_le(off + i * 4)
            }
        }
    }
    #[inline]
    pub(crate) fn slice(self, at: usize, len: usize) -> U32View<'a> {
        match self {
            U32View::Native(v) => U32View::Native(&v[at..at + len]),
            U32View::Le(v) => U32View::Le(&v[at..at + len]),
            U32View::Cached { file, off, n } => {
                assert!(at.checked_add(len).is_some_and(|e| e <= n), "u32 slice out of bounds");
                let byte_off = at.checked_mul(4).and_then(|d| off.checked_add(d)).expect("u32 slice offset overflow");
                U32View::Cached { file, off: byte_off, n: len }
            }
        }
    }
    pub(crate) fn iter(self) -> impl Iterator<Item = u32> + 'a {
        match self {
            U32View::Native(v) => U32ViewIter::Native(v.iter()),
            U32View::Le(v) => U32ViewIter::Le(v.iter()),
            U32View::Cached { file, off, n } => U32ViewIter::Cached(U32CachedIter::new(file, off, n)),
        }
    }
}

/// Borrowed view over a `Prefixes` table (or raw little-endian sections over `TempMapped` before unmapping into `BlockFile`).
#[derive(Clone, Copy)]
pub(crate) struct PrefixesView<'a> {
    pub(crate) chars: U32View<'a>,
    pub(crate) tab: U32View<'a>,
    pub(crate) pos: U32View<'a>,
}

impl<'a> PrefixesView<'a> {
    pub(crate) fn len(self) -> usize {
        self.tab.len() / 4
    }
    pub(crate) fn key(self, i: usize) -> U32View<'a> {
        let t = self.tab.slice(i * 4, 4);
        self.chars.slice(t.at(0) as usize, t.at(1) as usize)
    }
    pub(crate) fn bucket(self, i: usize) -> U32View<'a> {
        let t = self.tab.slice(i * 4, 4);
        self.pos.slice(t.at(2) as usize, t.at(3) as usize)
    }
    pub(in crate::predict) fn keys(self) -> Vec<Vec<char>> {
        (0..self.len())
            .map(|i| self.key(i).iter().map(|c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER)).collect())
            .collect()
    }
}

/// The buckets of the core's part: for every prefix of an entry's first syllable (its zhuyin characters), the positions of the entries that have
/// it, ascending. A flat table sorted by the prefix (its characters as code points), searched by bisection: `chars` holds every key's characters
/// one key after another, `pos` every bucket's positions likewise, and `tab` four numbers per key (where its characters start and how many, where its
/// bucket starts and how long it is). The same three tables are the sections of `predidx-core.sjpi`, so a file's content is unique.
pub(crate) struct Prefixes {
    pub(crate) chars: U32s,
    pub(crate) tab: U32s,
    pub(crate) pos: U32s,
}

impl Prefixes {
    pub(super) fn from_buckets(map: HashMap<Vec<char>, Vec<u32>>) -> Prefixes {
        let mut keys: Vec<(Vec<char>, Vec<u32>)> = map.into_iter().collect();
        keys.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let (mut chars, mut tab, mut pos) =
            (Vec::new(), Vec::with_capacity(keys.len() * 4), Vec::with_capacity(keys.iter().map(|k| k.1.len()).sum()));
        for (k, v) in keys {
            tab.extend([chars.len() as u32, k.len() as u32, pos.len() as u32, v.len() as u32]);
            chars.extend(k.iter().map(|&c| c as u32));
            pos.extend(v);
        }
        chars.shrink_to_fit();
        Prefixes { chars: U32s::Built(chars), tab: U32s::Built(tab), pos: U32s::Built(pos) }
    }
    pub(crate) fn view(&self) -> PrefixesView<'_> {
        PrefixesView { chars: self.chars.all(), tab: self.tab.all(), pos: self.pos.all() }
    }
    pub(crate) fn len(&self) -> usize {
        self.tab.len() / 4
    }
    /// The characters of key `i` (code points).
    pub(crate) fn key(&self, i: usize) -> U32View<'_> {
        let t = self.tab.view(i * 4, 4);
        self.chars.view(t.at(0) as usize, t.at(1) as usize)
    }
    /// The bucket of key `i`.
    pub(crate) fn bucket(&self, i: usize) -> U32View<'_> {
        let t = self.tab.view(i * 4, 4);
        self.pos.view(t.at(2) as usize, t.at(3) as usize)
    }
    /// The number of the key `p`: a bisection over the sorted keys, comparing code points (the order `Vec<char>` sorts in).
    fn find(&self, p: &[char]) -> Option<usize> {
        crate::search(self.len(), |i| self.key(i).iter().cmp(p.iter().map(|&c| c as u32))).ok()
    }
    /// The bucket of the prefix `p`, `None` when no entry has it.
    pub(crate) fn get(&self, p: &[char]) -> Option<U32View<'_>> {
        self.find(p).map(|i| self.bucket(i))
    }
    /// Every key, in order.
    #[allow(dead_code)]
    pub(in crate::predict) fn keys(&self) -> Vec<Vec<char>> {
        self.view().keys()
    }
}

/// The syllable tables the core's part is built from and a mapped file is checked against: each syllable of the lexicon's core parsed
/// (`None`: no zhuyin character), and its rank among the syllable names by their text.
pub(crate) struct SylTables {
    pub(crate) syls: Vec<Option<Syl>>,
    rank: Vec<u32>,
}

impl SylTables {
    pub(crate) fn new(base: &Lexicon) -> SylTables {
        let names = base.syllables();
        let syls: Vec<Option<Syl>> = names.iter().map(|s| parse_syl(s)).collect();
        let mut by_name: Vec<u32> = (0..names.len() as u32).collect();
        by_name.sort_unstable_by_key(|&i| names[i as usize].as_str());
        let mut rank = vec![0u32; names.len()];
        for (k, &i) in by_name.iter().enumerate() {
            rank[i as usize] = k as u32;
        }
        SylTables { syls, rank }
    }
    /// Whether the index lists reading `r`: every syllable of it has a zhuyin character.
    pub(crate) fn listed_view(&self, base: &crate::LexStartupView<'_>, r: u32) -> bool {
        base.reading_syl_ids(r as usize).iter().all(|s| self.syls.get(s as usize).is_some_and(Option::is_some))
    }
    /// The order the readings are numbered in: joined text compares like the syllable sequence because `-` sorts below every syllable
    /// character, so it is the lexicographic order of the syllables' text ranks (not of their ids).
    pub(crate) fn reading_cmp_view(&self, base: &crate::LexStartupView<'_>, a: u32, b: u32) -> Ordering {
        let ka = base.reading_syl_ids(a as usize);
        let kb = base.reading_syl_ids(b as usize);
        ka.iter()
            .map(|s| self.rank.get(s as usize).copied().unwrap_or(u32::MAX))
            .cmp(kb.iter().map(|s| self.rank.get(s as usize).copied().unwrap_or(u32::MAX)))
    }
    /// The characters of the first syllable of reading `r` (`None`: the reading has no syllable, or one the index does not list).
    pub(crate) fn first_chars_view(&self, base: &crate::LexStartupView<'_>, r: u32) -> Option<&[char]> {
        let s = base.reading_syl_ids(r as usize).first()?;
        self.syls.get(s as usize)?.as_ref().map(|y| &y.chars[..])
    }
}

/// Entries sorted by (-lp, word length, reading, word) and bucketed by every prefix of the first syllable's characters (predict.py `Index`).
pub(super) fn buckets<'s>(ents: &[Ent], first: impl Fn(&Ent) -> &'s [char]) -> HashMap<Vec<char>, Vec<u32>> {
    let mut by_prefix: HashMap<Vec<char>, Vec<u32>> = HashMap::new();
    for (i, e) in ents.iter().enumerate() {
        let c0 = first(e);
        for j in 1..=c0.len() {
            match by_prefix.get_mut(&c0[..j]) {
                Some(v) => v.push(i as u32),
                None => {
                    by_prefix.insert(c0[..j].to_vec(), vec![i as u32]);
                }
            }
        }
    }
    by_prefix.values_mut().for_each(Vec::shrink_to_fit);
    by_prefix
}
