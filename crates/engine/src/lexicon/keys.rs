use super::binary as lexbin;
use super::{CoreBytes, Layer, Reading, Tab};
use crate::block_cache;

/// The key of a reading: its syllable ids, either borrowed from an in-memory/layer pool (`Slice`), stack-inlined up to 16 ids (`Inline`),
/// or heap-boxed up to `lexbin::MAX_KEY_LEN` ids (`Heap`) when read through `BlockFile`. Two keys compare and hash by their logical `u32`
/// syllable id sequence regardless of backing variant.
#[derive(Clone, Debug)]
pub(crate) enum KeyIds<'a> {
    Slice(&'a [[u8; 4]]),
    Inline { buf: [u32; 16], len: u8 },
    Heap(Box<[u32]>),
}

#[derive(Clone)]
pub(crate) struct KeyIdsIter<'a> {
    key: &'a KeyIds<'a>,
    lo: usize,
    hi: usize,
}

impl Iterator for KeyIdsIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.lo >= self.hi {
            return None;
        }
        let i = self.lo;
        self.lo += 1;
        Some(self.key.get_unchecked_idx(i))
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.hi - self.lo;
        (n, Some(n))
    }
}

impl DoubleEndedIterator for KeyIdsIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<u32> {
        if self.lo >= self.hi {
            return None;
        }
        self.hi -= 1;
        Some(self.key.get_unchecked_idx(self.hi))
    }
}

impl ExactSizeIterator for KeyIdsIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.hi - self.lo
    }
}

impl<'a> KeyIds<'a> {
    /// The key in `bytes` (4 per id; a tail shorter than 4 is not read).
    pub(crate) fn of(bytes: &'a [u8]) -> KeyIds<'a> {
        KeyIds::Slice(bytes.as_chunks::<4>().0)
    }
    #[inline]
    fn get_unchecked_idx(&self, i: usize) -> u32 {
        match self {
            KeyIds::Slice(s) => u32::from_le_bytes(s[i]),
            KeyIds::Inline { buf, .. } => buf[i],
            KeyIds::Heap(s) => s[i],
        }
    }
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            KeyIds::Slice(s) => s.len(),
            KeyIds::Inline { len, .. } => (*len as usize).min(16),
            KeyIds::Heap(s) => s.len(),
        }
    }
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline]
    pub(crate) fn first(&self) -> Option<u32> {
        match self {
            KeyIds::Slice(s) => s.first().map(|b| u32::from_le_bytes(*b)),
            KeyIds::Inline { buf, len } => (*len > 0).then(|| buf[0]),
            KeyIds::Heap(s) => s.first().copied(),
        }
    }
    #[inline]
    pub(crate) fn iter(&self) -> KeyIdsIter<'_> {
        KeyIdsIter { key: self, lo: 0, hi: self.len() }
    }
    #[inline]
    pub(crate) fn cmp_ids(&self, ids: &[u32]) -> std::cmp::Ordering {
        self.iter().cmp(ids.iter().copied())
    }
}

impl PartialEq for KeyIds<'_> {
    fn eq(&self, o: &Self) -> bool {
        self.iter().eq(o.iter())
    }
}
impl Eq for KeyIds<'_> {}
impl PartialOrd for KeyIds<'_> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for KeyIds<'_> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.iter().cmp(o.iter())
    }
}
impl std::hash::Hash for KeyIds<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for id in self.iter() {
            id.hash(state);
        }
    }
}

/// `slice::binary_search_by` over the indices `0..n` (a table read in place is no slice). The keys it is used on are unique, so the answer is
/// the one `binary_search_by` gives.
#[inline]
pub(crate) fn search(n: usize, cmp: impl Fn(usize) -> std::cmp::Ordering) -> Result<usize, usize> {
    search_range(0, n, cmp)
}

#[inline]
pub(crate) fn search_range(
    mut lo: usize,
    mut hi: usize,
    cmp: impl Fn(usize) -> std::cmp::Ordering,
) -> Result<usize, usize> {
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        match cmp(m) {
            std::cmp::Ordering::Less => lo = m + 1,
            std::cmp::Ordering::Greater => hi = m,
            std::cmp::Ordering::Equal => return Ok(m),
        }
    }
    Err(lo)
}

/// Big-endian first 8 bytes of `bytes` (zero-padded on the right). Monotonically non-decreasing
/// over lexicographically sorted byte slices that contain no `0u8` byte.
#[inline]
pub(crate) fn be64_prefix(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}

/// `slice::partition_point` over the indices `0..n`.
pub(crate) fn partition(n: usize, pred: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        if pred(m) {
            lo = m + 1
        } else {
            hi = m
        }
    }
    lo
}

/// The first index in `lo..n` where `less` is false (`less` is true on a prefix), found by doubling steps from `lo` and a binary search in
/// the last step: for walking a sorted table alongside sorted lookups, where the next answer is near the last one.
pub(crate) fn gallop(lo: usize, n: usize, less: impl Fn(usize) -> bool) -> usize {
    let (mut a, mut b, mut step) = (lo, lo, 1);
    while b < n && less(b) {
        a = b + 1;
        b += step;
        step *= 2;
    }
    b = b.min(n);
    while a < b {
        let m = (a + b) / 2;
        if less(m) {
            a = m + 1
        } else {
            b = m
        }
    }
    a
}

/// Reading `i` of the table `t` of the image `b`.
#[inline]
pub(crate) fn reading_at(b: &[u8], t: Tab, i: usize) -> Reading {
    let at = t.off + i * 12;
    Reading { key_off: le32(b, at), key_len: le32(b, at + 4), start: le32(b, at + 8) }
}

#[inline]
pub(crate) fn reading_at_cached(bf: &block_cache::BlockFile, t: Tab, i: usize) -> Reading {
    reading_at_with(&mut |o, d| bf.read_exact_at(o, d), t, i)
}

/// `reading_at_cached` with the bytes read by `read` (the shared cache, or a scan's `LocalBlocks`).
#[inline]
pub(crate) fn reading_at_with(read: &mut impl FnMut(usize, &mut [u8]), t: Tab, i: usize) -> Reading {
    if i >= t.n {
        panic!("{}", block_cache::IO_PANIC_MSG);
    }
    let at =
        i.checked_mul(12).and_then(|d| t.off.checked_add(d)).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
    let mut raw = [0u8; 12];
    read(at, &mut raw);
    Reading {
        key_off: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        key_len: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        start: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    }
}

/// The key of `r`, read in place from the key pool of the image `b`; empty for a range outside the pool (a validated image has none).
#[inline]
pub(crate) fn key_at<'a>(b: &'a [u8], key_pool: Tab, r: &Reading) -> KeyIds<'a> {
    let (off, len) = (r.key_off as usize, r.key_len as usize);
    if off.checked_add(len).is_none_or(|end| end > key_pool.n) {
        return KeyIds::Slice(&[]);
    }
    KeyIds::of(b.get(key_pool.off + off * 4..key_pool.off + (off + len) * 4).unwrap_or(&[]))
}

#[inline]
pub(crate) fn key_at_cached(bf: &block_cache::BlockFile, key_pool: Tab, r: &Reading) -> KeyIds<'static> {
    key_at_with(&mut |o, d| bf.read_exact_at(o, d), key_pool, r)
}

/// `key_at_cached` with the bytes read by `read` (the shared cache, or a scan's `LocalBlocks`).
#[inline]
pub(crate) fn key_at_with(read: &mut impl FnMut(usize, &mut [u8]), key_pool: Tab, r: &Reading) -> KeyIds<'static> {
    let (off, len) = (r.key_off as usize, r.key_len as usize);
    let end = off.checked_add(len).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
    if len > lexbin::MAX_KEY_LEN || end > key_pool.n {
        panic!("{}", block_cache::IO_PANIC_MSG);
    }
    let byte_off = off
        .checked_mul(4)
        .and_then(|d| key_pool.off.checked_add(d))
        .unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
    let byte_len = len.checked_mul(4).unwrap_or_else(|| panic!("{}", block_cache::IO_PANIC_MSG));
    if len <= 16 {
        let mut raw = [0u8; 64];
        read(byte_off, &mut raw[..byte_len]);
        let mut buf = [0u32; 16];
        for (i, slot) in buf.iter_mut().enumerate().take(len) {
            let b = i * 4;
            *slot = u32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]]);
        }
        KeyIds::Inline { buf, len: len as u8 }
    } else {
        let mut raw = vec![0u8; byte_len];
        read(byte_off, &mut raw);
        let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        KeyIds::Heap(ids.into_boxed_slice())
    }
}

/// The keys of a lexicon's readings (`Lexicon::keys`), with where they are (the image's backing, the two tables, the layer) found once: a scan
/// that reads a key per entry (`predict::tiered`) pays for the walk from the lexicon to its image once, not at every entry.
#[derive(Clone, Copy)]
pub(crate) struct Keys<'a> {
    pub(crate) bytes: &'a CoreBytes,
    pub(crate) readings: Tab,
    pub(crate) key_pool: Tab,
    pub(crate) layer: Option<&'a Layer>,
}

impl<'a> Keys<'a> {
    /// The key of reading `r` (`Lexicon::key_of`).
    #[inline]
    pub(crate) fn key_of(&self, r: usize) -> KeyIds<'a> {
        if r < self.readings.n {
            match self.bytes {
                CoreBytes::Owned(b) => key_at(b, self.key_pool, &reading_at(b, self.readings, r)),
                CoreBytes::Cached(bf) => key_at_cached(bf, self.key_pool, &reading_at_cached(bf, self.readings, r)),
            }
        } else {
            let l = self.layer.expect("a layer reading index");
            let x = &l.readings[r - self.readings.n];
            KeyIds::Slice(&l.key_pool[x.key_off as usize..(x.key_off + x.key_len) as usize])
        }
    }

    /// `key_of`, a `Cached` image read through `lb` (a scan reading the keys of many readings of a few blocks, PERKEY-LOOKUP-1 §1.2).
    #[inline]
    pub(crate) fn key_of_local(&self, lb: &mut block_cache::LocalBlocks, r: usize) -> KeyIds<'a> {
        match self.bytes {
            CoreBytes::Cached(bf) if r < self.readings.n => {
                let mut read = |o: usize, d: &mut [u8]| lb.read_exact_at(bf, o, d);
                let rd = reading_at_with(&mut read, self.readings, r);
                key_at_with(&mut read, self.key_pool, &rd)
            }
            _ => self.key_of(r),
        }
    }
}

/// Little-endian reads; a range past the end reads as zeros (a validated image never asks for one).
#[inline]
pub(crate) fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b.get(at..at + 4).and_then(|s| s.try_into().ok()).unwrap_or([0; 4]))
}
#[inline]
pub(crate) fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b.get(at..at + 8).and_then(|s| s.try_into().ok()).unwrap_or([0; 8]))
}
