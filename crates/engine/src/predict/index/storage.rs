// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use super::binary::Image;
use std::cmp::Ordering;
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
    fn from_le(b: &[u8; ENT_BYTES]) -> Ent {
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
#[allow(clippy::large_enum_variant)]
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
            Ents::Mapped { image, off, n } => {
                if let Some(b) = image.mapped_bytes() {
                    let byte_end =
                        n.checked_mul(ENT_BYTES).and_then(|d| off.checked_add(d)).expect("entry range overflow");
                    assert!(byte_end <= b.len(), "entry range out of bounds");
                    EntsView::Le(b[*off..byte_end].as_chunks::<ENT_BYTES>().0)
                } else {
                    match &**image {
                        Image::Cached(file) => EntsView::Cached { file, off: *off, n: *n },
                        Image::Owned(_) => unreachable!("Image::Owned always returns Some from mapped_bytes"),
                    }
                }
            }
        }
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = Ent> + '_ {
        self.view().iter()
    }
    #[inline]
    pub(crate) fn is_mapped(&self) -> bool {
        matches!(self, Ents::Mapped { .. })
    }
    pub(crate) fn built(&self) -> &[Ent] {
        let Ents::Built(v) = self else { panic!("a table made here") };
        v
    }
    pub(crate) fn startup_view(&self) -> EntsStartupView<'_> {
        let tmp = match self {
            Ents::Mapped { image, .. } => image.temp_map(),
            Ents::Built(_) => None,
        };
        EntsStartupView { src: self, tmp }
    }
}

pub(crate) struct EntsStartupView<'a> {
    src: &'a Ents,
    tmp: Option<crate::mmap::TempMapped>,
}

impl EntsStartupView<'_> {
    pub(crate) fn view(&self) -> EntsView<'_> {
        match (self.src, &self.tmp) {
            (Ents::Mapped { off, n, .. }, Some(t)) => {
                EntsView::Le(t[*off..*off + n * ENT_BYTES].as_chunks::<ENT_BYTES>().0)
            }
            (src, _) => src.view(),
        }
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
    #[cfg(test)]
    pub(crate) fn heap(&self) -> usize {
        if let U32s::Built(v) = self { v.len() * 4 } else { 0 }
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
                if let Some(b) = image.mapped_bytes() {
                    let byte_end = len.checked_mul(4).and_then(|d| byte_off.checked_add(d)).expect("u32 end overflow");
                    assert!(byte_end <= b.len(), "u32 range out of bounds");
                    U32View::Le(b[byte_off..byte_end].as_chunks::<4>().0)
                } else {
                    match &**image {
                        Image::Cached(file) => U32View::Cached { file, off: byte_off, n: len },
                        Image::Owned(_) => unreachable!("Image::Owned always returns Some from mapped_bytes"),
                    }
                }
            }
        }
    }
    pub(crate) fn all(&self) -> U32View<'_> {
        self.view(0, self.len())
    }
    pub(crate) fn built(&self) -> &[u32] {
        let U32s::Built(v) = self else { panic!("a table made here") };
        v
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
    pub(crate) fn iter(self) -> impl Iterator<Item = u32> + 'a {
        match self {
            U32View::Native(v) => U32ViewIter::Native(v.iter()),
            U32View::Le(v) => U32ViewIter::Le(v.iter()),
            U32View::Cached { file, off, n } => U32ViewIter::Cached(U32CachedIter::new(file, off, n)),
        }
    }
}

pub(crate) trait Elem: Copy {
    const BYTES: usize;
    fn of_le(b: &[u8]) -> Self;
}

impl Elem for u16 {
    const BYTES: usize = 2;
    #[inline]
    fn of_le(b: &[u8]) -> u16 {
        u16::from_le_bytes([b[0], b[1]])
    }
}
impl Elem for [u16; 2] {
    const BYTES: usize = 4;
    #[inline]
    fn of_le(b: &[u8]) -> [u16; 2] {
        [u16::of_le(b), u16::of_le(&b[2..])]
    }
}
impl Elem for u32 {
    const BYTES: usize = 4;
    #[inline]
    fn of_le(b: &[u8]) -> u32 {
        crate::le32(b, 0)
    }
}
impl Elem for (u32, u32) {
    const BYTES: usize = 8;
    #[inline]
    fn of_le(b: &[u8]) -> (u32, u32) {
        (crate::le32(b, 0), crate::le32(b, 4))
    }
}
impl Elem for f64 {
    const BYTES: usize = 8;
    #[inline]
    fn of_le(b: &[u8]) -> f64 {
        f64::from_bits(crate::le64(b, 0))
    }
}

pub(crate) enum Table<T> {
    Built(Box<[T]>),
    Mapped { image: Arc<Image>, off: usize, n: usize, stride: usize },
}

impl<T: Elem> Table<T> {
    pub(in crate::predict) fn section(pack: &crate::packimg::PackImage, i: usize) -> Table<T> {
        let (off, n) = pack.tab(i);
        Table::Mapped { image: pack.image.clone(), off, n, stride: T::BYTES }
    }
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Table::Built(v) => v.len(),
            Table::Mapped { n, .. } => *n,
        }
    }
    #[inline]
    pub(crate) fn get(&self, i: usize) -> T {
        self.get_with_map(i, None)
    }
    #[inline]
    fn get_with_map(&self, i: usize, map: Option<&[u8]>) -> T {
        match self {
            Table::Built(v) => v[i],
            Table::Mapped { image, off, n, stride } => {
                assert!(i < *n, "a table index out of bounds");
                let at = off + i * stride;
                match map.or_else(|| image.mapped_bytes()) {
                    Some(b) => T::of_le(&b[at..at + T::BYTES]),
                    None => {
                        let mut b = [0u8; 8];
                        image.read_exact_at(at, &mut b[..T::BYTES]);
                        T::of_le(&b[..T::BYTES])
                    }
                }
            }
        }
    }
    pub(crate) fn built(&self) -> &[T] {
        let Table::Built(v) = self else { panic!("a table made here") };
        v
    }
    #[cfg(test)]
    pub(crate) fn heap(&self) -> usize {
        if let Table::Built(v) = self { std::mem::size_of_val::<[T]>(v) } else { 0 }
    }
    pub(crate) fn startup_view(&self) -> TableView<'_, T> {
        let tmp = match self {
            Table::Built(_) => None,
            Table::Mapped { image, .. } => image.temp_map(),
        };
        TableView { src: self, tmp }
    }
    pub(crate) fn to_vec(&self) -> Vec<T> {
        let v = self.startup_view();
        (0..self.len()).map(|i| v.get(i)).collect()
    }
}

impl<T> From<Vec<T>> for Table<T> {
    fn from(v: Vec<T>) -> Self {
        Table::Built(v.into())
    }
}
impl<T> FromIterator<T> for Table<T> {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        Table::Built(it.into_iter().collect())
    }
}

pub(crate) struct TableView<'a, T> {
    src: &'a Table<T>,
    tmp: Option<crate::mmap::TempMapped>,
}

impl<T: Elem> TableView<'_, T> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.src.len()
    }
    #[inline]
    pub(crate) fn get(&self, i: usize) -> T {
        self.src.get_with_map(i, self.tmp.as_deref())
    }
}

#[inline]
pub(in crate::predict) fn places_of_wix(
    n: usize,
    wix: u32,
    get: impl Fn(usize) -> (u32, u32),
) -> impl Iterator<Item = u32> {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        if get(m).0 < wix { lo = m + 1 } else { hi = m }
    }
    (lo..n).map(get).take_while(move |x| x.0 == wix).map(|x| x.1)
}
