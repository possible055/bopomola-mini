use super::{
    alloc_file_id, global_cache, hash_key_with_file_hash, lock_shard, read_exact_pos, shard_of, splitmix64, BlockCache,
    BlockError, Shard, BLOCK_SHIFT, BLOCK_SIZE, IO_PANIC_MSG,
};
use crate::storage::mmap::{Mapped, TempMapped};
use crate::storage::sha256::Sha256;
use std::cmp::Ordering;
use std::fs::File;
#[cfg(test)]
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::{Arc, Mutex};

/// Where a `BlockFile`'s bytes come from (SPEEDFIRST-FULLMAP §1.1, docs/spec/c-abi.md §5.6).
#[derive(Clone)]
enum Src {
    /// Memory first: the exact open `File` validated at load time, read on demand through the global `BlockCache`.
    File(Arc<File>),
    /// Speed first: the whole file mapped read-only for the handle's life (validated on the staged mapping, then sealed). Reads copy
    /// straight out of the mapping: no `BlockCache` slot, no lock, no hit or miss counted.
    Map(Arc<Mapped>),
}

/// Handle to an immutable regular file: read on demand through the global fixed-capacity 4 KiB `BlockCache` (memory first), or
/// straight out of a whole-file read-only mapping (speed first). Keeps the exact open `File` descriptor/handle validated at load time
/// (anti-TOCTOU), or the mapping made from it.
#[derive(Clone)]
pub(crate) struct BlockFile {
    src: Src,
    len: usize,
    pub(super) file_id: u64,
    file_hash: u64,
}

impl BlockFile {
    pub(crate) fn from_open_file(file: Arc<File>, len: usize) -> BlockFile {
        let file_id = alloc_file_id();
        BlockFile { src: Src::File(file), len, file_id, file_hash: splitmix64(file_id) }
    }

    /// Speed first (SPEEDFIRST-FULLMAP §1.1): a handle over a sealed whole-file mapping. Every read API returns what it returns for the
    /// same bytes behind `from_open_file`, with the same bounds checks and the same `IO_PANIC_MSG`, without touching `BlockCache`.
    pub(crate) fn from_mapped(map: Mapped) -> BlockFile {
        let file_id = alloc_file_id();
        BlockFile { len: map.len(), src: Src::Map(Arc::new(map)), file_id, file_hash: splitmix64(file_id) }
    }

    /// The whole file when it is mapped (speed first), for one-shot startup sweeps that borrow a slice instead of mapping the file again.
    #[inline]
    pub(crate) fn mapped_slice(&self) -> Option<&[u8]> {
        match &self.src {
            Src::Map(m) => Some(m),
            Src::File(_) => None,
        }
    }

    /// The whole-file mapping itself (speed first), for a startup view that keeps it alive (`BlockFile::temp_map`).
    #[inline]
    pub(crate) fn mapped_arc(&self) -> Option<&Arc<Mapped>> {
        match &self.src {
            Src::Map(m) => Some(m),
            Src::File(_) => None,
        }
    }

    /// Transient load/startup-time direct read-only view over this validated `BlockFile`'s open
    /// regular `File` descriptor (unmapped immediately on `Drop`; `!Send + !Sync`).
    /// Mirrors `Lm::startup_view()` so one-shot startup/build sweeps read in-memory without
    /// populating or fragmenting the global `BlockCache`.
    /// A whole-file mapped `BlockFile` (speed first) gives a view into its own mapping, which the view keeps alive; nothing is mapped again.
    pub(crate) fn temp_map(&self) -> Option<TempMapped> {
        if let Some(m) = self.mapped_arc() {
            return Some(TempMapped::from_mapped_arc(m.clone()));
        }
        // SAFETY: `self` holds the exact validated regular immutable file opened at load time under
        // the caller's no-in-place-mutation contract; `TempMapped` is `!Send + !Sync` and drops
        // before the enclosing startup/build function returns.
        unsafe { TempMapped::from_open_file(self.file_ref(), self.len()) }.ok()
    }

    /// Whether the bytes are a whole-file mapping (speed first) rather than read through `BlockCache`.
    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        matches!(self.src, Src::Map(_))
    }

    /// The open file of a memory-first handle. Callers check `mapped_slice()` first: a mapped handle has no file to give (it fails closed).
    #[inline]
    pub(crate) fn file_ref(&self) -> &File {
        match &self.src {
            Src::File(f) => f,
            Src::Map(_) => {
                debug_assert!(false, "file_ref on a mapped BlockFile");
                panic!("{IO_PANIC_MSG}")
            }
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Reads `dst.len()` bytes starting at `off` directly via positioned I/O without touching `BlockCache`.
    /// Intended for large streaming scans that would otherwise evict hot working-set blocks.
    pub(crate) fn try_read_direct_exact_at(&self, off: usize, dst: &mut [u8]) -> Result<(), BlockError> {
        let end = off.checked_add(dst.len()).ok_or(BlockError::Io)?;
        if end > self.len {
            return Err(BlockError::Io);
        }
        if dst.is_empty() {
            return Ok(());
        }
        match &self.src {
            Src::File(f) => read_exact_pos(f, off as u64, dst),
            Src::Map(m) => {
                dst.copy_from_slice(&m[off..end]);
                Ok(())
            }
        }
    }

    #[inline]
    pub(crate) fn read_direct_exact_at(&self, off: usize, dst: &mut [u8]) {
        if self.try_read_direct_exact_at(off, dst).is_err() {
            panic!("{IO_PANIC_MSG}");
        }
    }

    /// Strictly private to `block_cache` (SEC-BC-02): lock nesting depth is guaranteed <= 1.
    #[inline]
    fn with_block<R>(&self, block_idx: u64, f: impl FnOnce(&[u8]) -> R) -> Result<R, BlockError> {
        let block_off = block_idx.checked_mul(BLOCK_SIZE as u64).ok_or(BlockError::Io)?;
        let file_len = self.len as u64;
        if block_off >= file_len {
            return Err(BlockError::Io);
        }
        let expected = (file_len - block_off).min(BLOCK_SIZE as u64) as usize;
        let file = match &self.src {
            Src::File(f) => f,
            Src::Map(m) => {
                let start = block_off as usize;
                return Ok(f(&m[start..start + expected]));
            }
        };
        let key = (self.file_id, block_idx);
        let h = hash_key_with_file_hash(self.file_hash, block_idx);
        let cache = global_cache();
        let shard_mutex = &cache.shards[shard_of(h)].0;

        {
            let mut g = lock_shard(shard_mutex);
            if let Some(slot) = g.ht_find(key, h) {
                let valid = g.valid_len[slot] as usize;
                if valid == expected && g.data.is_some() {
                    g.touch(slot);
                    #[cfg(test)]
                    cache.hits.fetch_add(1, AtomicOrdering::Relaxed);
                    let slab = g.data.as_deref().unwrap();
                    let start = slot * BLOCK_SIZE;
                    return Ok(f(&slab[start..start + valid]));
                }
            }
        }

        self.with_block_miss(file, block_off, expected, key, h, cache, shard_mutex, f)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn with_block_miss<R>(
        &self,
        file: &File,
        block_off: u64,
        expected: usize,
        key: (u64, u64),
        h: u64,
        _cache: &'static BlockCache,
        shard_mutex: &Mutex<Shard>,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R, BlockError> {
        #[cfg(test)]
        _cache.misses.fetch_add(1, AtomicOrdering::Relaxed);

        let mut buf = [0u8; BLOCK_SIZE];
        read_exact_pos(file, block_off, &mut buf[..expected])?;

        let mut g = lock_shard(shard_mutex);
        if let Some(slot) = g.insert_or_evict(key, h, &buf, expected as u16) {
            let valid = g.valid_len[slot] as usize;
            if valid != expected {
                return Err(BlockError::Io);
            }
            let slab = g.data.as_deref().ok_or(BlockError::Io)?;
            let start = slot * BLOCK_SIZE;
            Ok(f(&slab[start..start + valid]))
        } else {
            // Shard allocation failed (e.g. ENOMEM): serve the already-read block directly without
            // panicking or poisoning cache state; subsequent misses will retry shard allocation.
            drop(g);
            Ok(f(&buf[..expected]))
        }
    }

    /// Reads `dst.len()` bytes starting at `off`, failing closed on overflow, out-of-bounds (including
    /// empty reads with `off > self.len`), or underlying I/O / unexpected-EOF error.
    pub(crate) fn try_read_exact_at(&self, off: usize, dst: &mut [u8]) -> Result<(), BlockError> {
        let end = off.checked_add(dst.len()).ok_or(BlockError::Io)?;
        if end > self.len {
            return Err(BlockError::Io);
        }
        if dst.is_empty() {
            return Ok(());
        }
        let mut pos = off;
        let mut written = 0usize;
        while written < dst.len() {
            let block_idx = (pos as u64) >> BLOCK_SHIFT;
            let in_blk = pos & (BLOCK_SIZE - 1);
            let take = (BLOCK_SIZE - in_blk).min(dst.len() - written);
            let out = &mut dst[written..written + take];
            self.with_block(block_idx, |blk| {
                let slice_end = in_blk.checked_add(take).ok_or(BlockError::Io)?;
                if slice_end > blk.len() {
                    return Err(BlockError::Io);
                }
                out.copy_from_slice(&blk[in_blk..slice_end]);
                Ok(())
            })??;
            pos += take;
            written += take;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn read_exact_at(&self, off: usize, dst: &mut [u8]) {
        if self.try_read_exact_at(off, dst).is_err() {
            panic!("{IO_PANIC_MSG}");
        }
    }

    /// Lock-releasing copy-out of up to the remainder of the current 4 KiB block (for sequential iterators).
    #[allow(dead_code)]
    pub(crate) fn read_chunk(&self, off: usize, dst: &mut [u8]) -> usize {
        if off > self.len {
            panic!("{IO_PANIC_MSG}");
        }
        if off == self.len || dst.is_empty() {
            return 0;
        }
        let avail = self.len - off;
        let in_blk = off & (BLOCK_SIZE - 1);
        let take = (BLOCK_SIZE - in_blk).min(avail).min(dst.len());
        let block_idx = (off as u64) >> BLOCK_SHIFT;
        let res = self.with_block(block_idx, |blk| {
            let slice_end = in_blk.checked_add(take).ok_or(BlockError::Io)?;
            if slice_end > blk.len() {
                return Err(BlockError::Io);
            }
            dst[..take].copy_from_slice(&blk[in_blk..slice_end]);
            Ok(take)
        });
        match res {
            Ok(Ok(n)) => n,
            _ => panic!("{IO_PANIC_MSG}"),
        }
    }

    #[inline]
    pub(crate) fn read_array<const N: usize>(&self, off: usize) -> [u8; N] {
        let in_blk = off & (BLOCK_SIZE - 1);
        if in_blk + N <= BLOCK_SIZE && off.checked_add(N).is_some_and(|end| end <= self.len) {
            let block_idx = (off as u64) >> BLOCK_SHIFT;
            let res = self.with_block(block_idx, |blk| {
                let slice_end = in_blk + N;
                if slice_end > blk.len() {
                    return Err(BlockError::Io);
                }
                let mut b = [0u8; N];
                b.copy_from_slice(&blk[in_blk..slice_end]);
                Ok(b)
            });
            match res {
                Ok(Ok(b)) => return b,
                _ => panic!("{IO_PANIC_MSG}"),
            }
        }
        let mut b = [0u8; N];
        self.read_exact_at(off, &mut b);
        b
    }

    #[inline]
    pub(crate) fn read_u8(&self, off: usize) -> u8 {
        self.read_array::<1>(off)[0]
    }

    #[inline]
    pub(crate) fn read_u16_le(&self, off: usize) -> u16 {
        u16::from_le_bytes(self.read_array::<2>(off))
    }

    #[inline]
    pub(crate) fn read_u24_le(&self, off: usize) -> u32 {
        let b = self.read_array::<3>(off);
        u32::from_le_bytes([b[0], b[1], b[2], 0])
    }

    #[inline]
    pub(crate) fn read_u32_le(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.read_array::<4>(off))
    }

    #[inline]
    pub(crate) fn read_u64_le(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.read_array::<8>(off))
    }

    #[inline]
    pub(crate) fn read_f64_le(&self, off: usize) -> f64 {
        f64::from_bits(self.read_u64_le(off))
    }

    /// Lexicographically compares `self[off..off + len]` against `target` without heap allocation or nested locks.
    pub(crate) fn cmp_bytes_at(&self, off: usize, len: usize, target: &[u8]) -> Ordering {
        let end = off.checked_add(len).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
        if end > self.len {
            panic!("{IO_PANIC_MSG}");
        }
        let cmp_len = len.min(target.len());
        let mut done = 0usize;
        while done < cmp_len {
            let pos = off + done;
            let block_idx = (pos as u64) >> BLOCK_SHIFT;
            let in_blk = pos & (BLOCK_SIZE - 1);
            let take = (BLOCK_SIZE - in_blk).min(cmp_len - done);
            let rhs = &target[done..done + take];
            let ord = self
                .with_block(block_idx, |blk| {
                    let slice_end = in_blk.checked_add(take).ok_or(BlockError::Io)?;
                    if slice_end > blk.len() {
                        return Err(BlockError::Io);
                    }
                    Ok(blk[in_blk..slice_end].cmp(rhs))
                })
                .and_then(|r| r)
                .unwrap_or_else(|_| panic!("{IO_PANIC_MSG}"));
            if ord != Ordering::Equal {
                return ord;
            }
            done += take;
        }
        len.cmp(&target.len())
    }

    fn check_table_range(&self, base_off: usize, n: usize, elem: usize) {
        let bytes = n.checked_mul(elem).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
        let end = base_off.checked_add(bytes).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
        if end > self.len {
            panic!("{IO_PANIC_MSG}");
        }
    }

    /// Binary search over `n` sorted little-endian 24-bit unsigned integers at `base_off`.
    /// Enters the single-lock in-block fast path only when the entire remaining `[lo, hi)` byte span
    /// (including the inclusive last byte of `hi - 1`) lies within one 4 KiB block.
    pub(crate) fn binary_search_u24_le(&self, base_off: usize, n: usize, target: u32) -> Result<usize, usize> {
        const ELEM: usize = 3;
        self.check_table_range(base_off, n, ELEM);
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let lo_byte = base_off + lo * ELEM;
            let last_byte = base_off + hi * ELEM - 1;
            if (lo_byte >> BLOCK_SHIFT) == (last_byte >> BLOCK_SHIFT) {
                let block_idx = (lo_byte as u64) >> BLOCK_SHIFT;
                let start_in_blk = lo_byte & (BLOCK_SIZE - 1);
                let end_in_blk = (last_byte & (BLOCK_SIZE - 1)) + 1;
                return self
                    .with_block(block_idx, |blk| {
                        if end_in_blk > blk.len() {
                            return Err(BlockError::Io);
                        }
                        let chunks = blk[start_in_blk..end_in_blk].as_chunks::<3>().0;
                        let r = chunks.binary_search_by_key(&target, |&c| u32::from_le_bytes([c[0], c[1], c[2], 0]));
                        Ok(match r {
                            Ok(i) => Ok(lo + i),
                            Err(i) => Err(lo + i),
                        })
                    })
                    .and_then(|r| r)
                    .unwrap_or_else(|_| panic!("{IO_PANIC_MSG}"));
            }
            let mid = lo + (hi - lo) / 2;
            match self.read_u24_le(base_off + mid * ELEM).cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    /// Binary search over `n` sorted little-endian `u32` values at `base_off`.
    pub(crate) fn binary_search_u32_le(&self, base_off: usize, n: usize, target: u32) -> Result<usize, usize> {
        const ELEM: usize = 4;
        self.check_table_range(base_off, n, ELEM);
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let lo_byte = base_off + lo * ELEM;
            let last_byte = base_off + hi * ELEM - 1;
            if (lo_byte >> BLOCK_SHIFT) == (last_byte >> BLOCK_SHIFT) {
                let block_idx = (lo_byte as u64) >> BLOCK_SHIFT;
                let start_in_blk = lo_byte & (BLOCK_SIZE - 1);
                let end_in_blk = (last_byte & (BLOCK_SIZE - 1)) + 1;
                return self
                    .with_block(block_idx, |blk| {
                        if end_in_blk > blk.len() {
                            return Err(BlockError::Io);
                        }
                        let chunks = blk[start_in_blk..end_in_blk].as_chunks::<4>().0;
                        let r = chunks.binary_search_by_key(&target, |&c| u32::from_le_bytes(c));
                        Ok(match r {
                            Ok(i) => Ok(lo + i),
                            Err(i) => Err(lo + i),
                        })
                    })
                    .and_then(|r| r)
                    .unwrap_or_else(|_| panic!("{IO_PANIC_MSG}"));
            }
            let mid = lo + (hi - lo) / 2;
            match self.read_u32_le(base_off + mid * ELEM).cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    /// Binary search over `n` packed little-endian `u32` entries (`low24 | (high8 << 24)`) at `base_off`,
    /// sorted by their low 24 bits. Safe for arbitrary byte offsets and 4 KiB cross-block straddles; returns
    /// `Ok((index, high8))` on match.
    pub(crate) fn binary_search_u32_low24_le(
        &self,
        base_off: usize,
        n: usize,
        target: u32,
    ) -> Result<(usize, u8), usize> {
        const ELEM: usize = 4;
        self.check_table_range(base_off, n, ELEM);
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let lo_byte = base_off + lo * ELEM;
            let last_byte = base_off + hi * ELEM - 1;
            if (lo_byte >> BLOCK_SHIFT) == (last_byte >> BLOCK_SHIFT) {
                let block_idx = (lo_byte as u64) >> BLOCK_SHIFT;
                let start_in_blk = lo_byte & (BLOCK_SIZE - 1);
                let end_in_blk = (last_byte & (BLOCK_SIZE - 1)) + 1;
                return self
                    .with_block(block_idx, |blk| {
                        if end_in_blk > blk.len() {
                            return Err(BlockError::Io);
                        }
                        let chunks = blk[start_in_blk..end_in_blk].as_chunks::<4>().0;
                        let r = chunks.binary_search_by_key(&target, |&c| u32::from_le_bytes([c[0], c[1], c[2], 0]));
                        Ok(match r {
                            Ok(i) => Ok((lo + i, chunks[i][3])),
                            Err(i) => Err(lo + i),
                        })
                    })
                    .and_then(|r| r)
                    .unwrap_or_else(|_| panic!("{IO_PANIC_MSG}"));
            }
            let mid = lo + (hi - lo) / 2;
            let packed = self.read_u32_le(base_off + mid * ELEM);
            let key = packed & 0x00FF_FFFF;
            match key.cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok((mid, (packed >> 24) as u8)),
            }
        }
        Err(lo)
    }

    /// Binary search over `n` sorted little-endian `u64` values at `base_off`.
    pub(crate) fn binary_search_u64_le(&self, base_off: usize, n: usize, target: u64) -> Result<usize, usize> {
        const ELEM: usize = 8;
        self.check_table_range(base_off, n, ELEM);
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let lo_byte = base_off + lo * ELEM;
            let last_byte = base_off + hi * ELEM - 1;
            if (lo_byte >> BLOCK_SHIFT) == (last_byte >> BLOCK_SHIFT) {
                let block_idx = (lo_byte as u64) >> BLOCK_SHIFT;
                let start_in_blk = lo_byte & (BLOCK_SIZE - 1);
                let end_in_blk = (last_byte & (BLOCK_SIZE - 1)) + 1;
                return self
                    .with_block(block_idx, |blk| {
                        if end_in_blk > blk.len() {
                            return Err(BlockError::Io);
                        }
                        let chunks = blk[start_in_blk..end_in_blk].as_chunks::<8>().0;
                        let r = chunks.binary_search_by_key(&target, |&c| u64::from_le_bytes(c));
                        Ok(match r {
                            Ok(i) => Ok(lo + i),
                            Err(i) => Err(lo + i),
                        })
                    })
                    .and_then(|r| r)
                    .unwrap_or_else(|_| panic!("{IO_PANIC_MSG}"));
            }
            let mid = lo + (hi - lo) / 2;
            match self.read_u64_le(base_off + mid * ELEM).cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    /// Streams `0..self.len` directly from the underlying file using positioned reads into a
    /// heap-allocated 64 KiB buffer, computing SHA-256 without touching `BlockCache`.
    pub(crate) fn stream_sha256_hex(&self) -> Result<String, BlockError> {
        let mut hasher = Sha256::new();
        if let Src::Map(m) = &self.src {
            hasher.update(m);
            return Ok(hasher.finish_hex());
        }
        let mut buf = vec![0u8; 65_536];
        let mut off = 0usize;
        while off < self.len {
            let take = (self.len - off).min(buf.len());
            self.try_read_direct_exact_at(off, &mut buf[..take])?;
            hasher.update(&buf[..take]);
            off += take;
        }
        Ok(hasher.finish_hex())
    }
}

/// Copies of whole 4 KiB blocks kept by one scan or one job (PERKEY-LOOKUP-1 §1.2), so a scan that reads many small values from a few
/// blocks asks the shared cache once per block instead of once per value. Filled only through `try_read_exact_at` (a copy-out; no block
/// borrowed outside this module, `with_block` stays private), any block in any slot (a handful of slots, searched in turn: a few sequential
/// runs read side by side never evict each other), the slot filled longest ago replaced first, dropped with its owner: the bytes are the
/// cache's bytes, so a read here returns exactly what `BlockFile::read_exact_at` returns, and fails closed the same way.
pub(crate) struct LocalBlocks {
    /// (file id, block index) of each slot; `u64::MAX` file id: empty.
    tags: Vec<(u64, u64)>,
    data: Vec<u8>,
    /// The slot the next miss fills.
    next: usize,
    /// The slot of the last hit or fill, tried first.
    last: usize,
}

impl LocalBlocks {
    /// `slots` blocks of 4 KiB each, allocated together on the first fill.
    pub(crate) fn new(slots: usize) -> LocalBlocks {
        assert!(slots > 0);
        LocalBlocks { tags: vec![(u64::MAX, 0); slots], data: Vec::new(), next: 0, last: 0 }
    }

    /// `BlockFile::read_exact_at` through the copies: same bounds, same panic.
    pub(crate) fn read_exact_at(&mut self, f: &BlockFile, off: usize, dst: &mut [u8]) {
        let end = off.checked_add(dst.len()).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
        if end > f.len {
            panic!("{IO_PANIC_MSG}");
        }
        // Speed first: the mapping is already the whole file; a local copy of a block would only add a copy.
        if let Some(m) = f.mapped_slice() {
            dst.copy_from_slice(&m[off..end]);
            return;
        }
        let mut pos = off;
        let mut written = 0usize;
        while written < dst.len() {
            let blk = (pos >> BLOCK_SHIFT) as u64;
            let in_blk = pos & (BLOCK_SIZE - 1);
            let take = (BLOCK_SIZE - in_blk).min(dst.len() - written);
            let s = self.slot(f, blk);
            dst[written..written + take]
                .copy_from_slice(&self.data[s * BLOCK_SIZE + in_blk..s * BLOCK_SIZE + in_blk + take]);
            pos += take;
            written += take;
        }
    }

    #[inline]
    pub(crate) fn read_array<const N: usize>(&mut self, f: &BlockFile, off: usize) -> [u8; N] {
        let mut b = [0u8; N];
        self.read_exact_at(f, off, &mut b);
        b
    }

    #[inline]
    pub(crate) fn read_u32_le(&mut self, f: &BlockFile, off: usize) -> u32 {
        u32::from_le_bytes(self.read_array::<4>(f, off))
    }

    /// The slot holding block `blk` of `f`, filled from the shared cache on a miss (one cache lookup).
    #[inline]
    fn slot(&mut self, f: &BlockFile, blk: u64) -> usize {
        let tag = (f.file_id, blk);
        if self.tags[self.last] == tag {
            return self.last;
        }
        if let Some(s) = self.tags.iter().position(|&t| t == tag) {
            self.last = s;
            return s;
        }
        let n = self.tags.len();
        if self.data.is_empty() {
            self.data = vec![0u8; n * BLOCK_SIZE];
        }
        let s = self.next;
        self.next = (s + 1) % n;
        self.tags[s] = (u64::MAX, 0);
        let block_off = blk as usize * BLOCK_SIZE;
        let valid = (f.len - block_off).min(BLOCK_SIZE);
        if f.try_read_exact_at(block_off, &mut self.data[s * BLOCK_SIZE..s * BLOCK_SIZE + valid]).is_err() {
            panic!("{IO_PANIC_MSG}");
        }
        self.tags[s] = tag;
        self.last = s;
        s
    }
}
