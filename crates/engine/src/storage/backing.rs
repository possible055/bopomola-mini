use crate::storage::block_cache::{BlockFile, Fence, IO_PANIC_MSG};
pub(crate) use crate::storage::mmap::{MapError, TempMapped};
use crate::storage::mmap::{StagedMapped, open_regular_file};
use crate::storage::sha256::sha256_hex;
use std::cmp::Ordering;
use std::fs::File;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::Arc;

/// How an engine reads its ten large bundled files (docs/spec/c-abi.md §5.6, MEM-MODE-SWITCH-1, SPEEDFIRST-FULLMAP): `lexicon-core.sjlx`,
/// `tinylm.sjtl` and the eight read through `BlockFile` (the model, its index, classes, Kneser-Ney side file, both trigram tables, the
/// colloquial table and `predidx-core.sjpi`).
/// Fixed when the engine is built and kept on it (and on its `Shared`): every later `load_*` of that engine uses it, and an engine built
/// with `new_shared` has its source's. Changing the mode therefore means building a whole new engine. Both modes give the same scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum AssetMode {
    /// Read on demand into small reusable buffers (the shipped default of the core; the C ABI's process-wide value starts here).
    #[default]
    MemoryFirst = 0,
    /// Keep the files mapped for the engine's life (checked on that mapping; read without `BlockCache`).
    SpeedFirst = 1,
}

impl AssetMode {
    /// The mode for a C ABI value; `None` outside 0..=1.
    pub fn from_u32(v: u32) -> Option<AssetMode> {
        match v {
            0 => Some(AssetMode::MemoryFirst),
            1 => Some(AssetMode::SpeedFirst),
            _ => None,
        }
    }
}

/// Where a table's bytes live during load-time validation: a temporary read-only file mapping (`TempMapped`)
/// paired with the same open `File` handle, a whole-file mapping kept afterwards (speed first), or memory (`Vec<u8>`).
///
/// Field order (`SEC-BC-01`): `map` is declared strictly before `file` so error-path drop unmaps before closing `file`.
pub(crate) enum StagedBytes {
    Staged {
        map: TempMapped,
        file: Arc<File>,
        len: usize,
    },
    /// Speed first (SPEEDFIRST-FULLMAP §1.1): the whole file mapped read-only; validated on this mapping, then sealed and kept.
    Whole(StagedMapped),
    Mem(Vec<u8>),
}

impl StagedBytes {
    /// Opens `path` once via `open_regular_file` and maps it temporarily for load-time validation.
    ///
    /// # Safety
    /// The file must not be truncated or rewritten in place while `StagedBytes` is alive.
    pub(crate) unsafe fn open_staged(path: &Path, max: Option<u64>) -> Result<StagedBytes, MapError> {
        let (file, len) = open_regular_file(path, max)?;
        // SAFETY: caller's read-only contract passed on; `map` is dropped strictly before `file`.
        let map = unsafe { TempMapped::from_open_file(&file, len)? };
        Ok(StagedBytes::Staged { map, file: Arc::new(file), len })
    }

    /// `open_staged`, or with `AssetMode::SpeedFirst` a whole-file mapping kept for the handle's life (docs/spec/c-abi.md §5.6).
    ///
    /// # Safety
    /// As `open_staged`; in speed first for as long as the handle lives: a page past a new end is a SIGBUS (docs/spec/models.md §2.2).
    pub(crate) unsafe fn open_staged_mode(
        path: &Path,
        max: Option<u64>,
        mode: AssetMode,
    ) -> Result<StagedBytes, MapError> {
        if mode == AssetMode::SpeedFirst {
            // SAFETY: caller's read-only contract passed on, extended to the handle's life.
            return Ok(StagedBytes::Whole(unsafe { StagedMapped::open_bounded(path, max)? }));
        }
        // SAFETY: caller's read-only contract passed on.
        unsafe { StagedBytes::open_staged(path, max) }
    }

    /// Drops the temporary mapping completely and hands the same open `File` handle to `BlockFile`.
    pub(crate) fn into_cached(self) -> MappedBytes {
        match self {
            StagedBytes::Staged { map, file, len } => {
                drop(map);
                MappedBytes::Cached(BlockFile::from_open_file(file, len))
            }
            StagedBytes::Whole(m) => MappedBytes::Cached(BlockFile::from_mapped(m.seal())),
            StagedBytes::Mem(v) => MappedBytes::Mem(v),
        }
    }
}

impl Deref for StagedBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            StagedBytes::Staged { map, .. } => map,
            StagedBytes::Whole(m) => m,
            StagedBytes::Mem(v) => v,
        }
    }
}

/// Where a table's bytes live after validation: `BlockFile` (backed by the shared 4 KiB `BlockCache`, or speed first by a kept mapping),
/// or memory (tests, `Lm::parse`, `Lm::add_kn`, `Lm::add_tri_for`, 0-byte empty).
pub(crate) enum MappedBytes {
    Cached(BlockFile),
    Mem(Vec<u8>),
}

impl MappedBytes {
    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        matches!(self, MappedBytes::Cached(_))
    }

    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        self.is_block_cached()
    }

    /// `Some(true)`: a `BlockFile` over a whole-file mapping (speed first); `Some(false)`: a `BlockFile` read through `BlockCache`; `None`: memory.
    #[cfg(test)]
    pub(crate) fn whole_mapped(&self) -> Option<bool> {
        self.block_file().map(BlockFile::is_mapped)
    }

    #[inline]
    pub(crate) fn block_file(&self) -> Option<&BlockFile> {
        match self {
            MappedBytes::Cached(bf) => Some(bf),
            MappedBytes::Mem(_) => None,
        }
    }

    #[inline]
    pub(crate) fn mem_slice(&self) -> Option<&[u8]> {
        match self {
            MappedBytes::Cached(_) => None,
            MappedBytes::Mem(v) => Some(v),
        }
    }

    #[inline]
    pub(crate) fn bytes(&self) -> Option<&[u8]> {
        match self {
            MappedBytes::Cached(bf) => bf.mapped_slice(),
            MappedBytes::Mem(v) => Some(v),
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        match self {
            MappedBytes::Cached(bf) => bf.len(),
            MappedBytes::Mem(v) => v.len(),
        }
    }

    #[inline]
    pub(crate) fn read_u8(&self, off: usize) -> u8 {
        match self {
            MappedBytes::Cached(bf) => bf.read_u8(off),
            MappedBytes::Mem(v) => v[off],
        }
    }

    #[inline]
    pub(crate) fn read_u16_le(&self, off: usize) -> u16 {
        match self {
            MappedBytes::Cached(bf) => bf.read_u16_le(off),
            MappedBytes::Mem(v) => u16::from_le_bytes(v[off..off + 2].try_into().unwrap()),
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn read_u24_le(&self, off: usize) -> u32 {
        match self {
            MappedBytes::Cached(bf) => bf.read_u24_le(off),
            MappedBytes::Mem(v) => u32::from_le_bytes([v[off], v[off + 1], v[off + 2], 0]),
        }
    }

    #[inline]
    pub(crate) fn read_u32_le(&self, off: usize) -> u32 {
        match self {
            MappedBytes::Cached(bf) => bf.read_u32_le(off),
            MappedBytes::Mem(v) => u32::from_le_bytes(v[off..off + 4].try_into().unwrap()),
        }
    }

    #[inline]
    pub(crate) fn read_u64_le(&self, off: usize) -> u64 {
        match self {
            MappedBytes::Cached(bf) => bf.read_u64_le(off),
            MappedBytes::Mem(v) => u64::from_le_bytes(v[off..off + 8].try_into().unwrap()),
        }
    }

    #[inline]
    pub(crate) fn read_f64_le(&self, off: usize) -> f64 {
        match self {
            MappedBytes::Cached(bf) => bf.read_f64_le(off),
            MappedBytes::Mem(v) => f64::from_le_bytes(v[off..off + 8].try_into().unwrap()),
        }
    }

    #[inline]
    pub(crate) fn read_exact_at(&self, off: usize, dst: &mut [u8]) {
        match self {
            MappedBytes::Cached(bf) => bf.read_exact_at(off, dst),
            MappedBytes::Mem(v) => dst.copy_from_slice(&v[off..off + dst.len()]),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn read_chunk(&self, off: usize, dst: &mut [u8]) -> usize {
        match self {
            MappedBytes::Cached(bf) => bf.read_chunk(off, dst),
            MappedBytes::Mem(v) => {
                assert!(off <= v.len(), "read_chunk offset out of bounds");
                let take = (v.len() - off).min(dst.len());
                dst[..take].copy_from_slice(&v[off..off + take]);
                take
            }
        }
    }

    #[inline]
    pub(crate) fn cmp_bytes_at(&self, off: usize, len: usize, target: &[u8]) -> Ordering {
        match self {
            MappedBytes::Cached(bf) => bf.cmp_bytes_at(off, len, target),
            MappedBytes::Mem(v) => v[off..off + len].cmp(target),
        }
    }

    #[inline]
    pub(crate) fn binary_search_u24_le(&self, base_off: usize, n: usize, target: u32) -> Result<usize, usize> {
        if let Some(v) = self.bytes() {
            let bytes = n.checked_mul(3).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            let end = base_off.checked_add(bytes).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            if end > v.len() {
                panic!("{IO_PANIC_MSG}");
            }
            let (mut lo, mut hi) = (0usize, n);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let p = base_off + 3 * mid;
                let val = u32::from_le_bytes([v[p], v[p + 1], v[p + 2], 0]);
                match val.cmp(&target) {
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                    Ordering::Equal => return Ok(mid),
                }
            }
            return Err(lo);
        }
        match self {
            MappedBytes::Cached(bf) => bf.binary_search_u24_le(base_off, n, target),
            MappedBytes::Mem(_) => unreachable!(),
        }
    }

    #[inline]
    pub(crate) fn binary_search_u32_le(&self, base_off: usize, n: usize, target: u32) -> Result<usize, usize> {
        if let Some(v) = self.bytes() {
            let bytes = n.checked_mul(4).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            let end = base_off.checked_add(bytes).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            if end > v.len() {
                panic!("{IO_PANIC_MSG}");
            }
            let chunks = v[base_off..end].as_chunks::<4>().0;
            return chunks.binary_search_by_key(&target, |&c| u32::from_le_bytes(c));
        }
        match self {
            MappedBytes::Cached(bf) => bf.binary_search_u32_le(base_off, n, target),
            MappedBytes::Mem(_) => unreachable!(),
        }
    }

    #[inline]
    pub(crate) fn binary_search_low24(&self, base_off: usize, n: usize, target: u32) -> Result<(usize, u8), usize> {
        const MASK: u32 = 0x00ff_ffff;
        if let Some(bytes) = self.bytes() {
            let rows = bytes
                .get(base_off..)
                .and_then(|s| s.as_chunks::<4>().0.get(..n))
                .unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            return rows.binary_search_by_key(&target, |&c| u32::from_le_bytes(c) & MASK).map(|i| (i, rows[i][3]));
        }
        self.block_file()
            .unwrap()
            .binary_search_u32_masked::<MASK>(base_off, n, target)
            .map(|(i, word)| (i, (word >> 24) as u8))
    }

    #[inline]
    pub(crate) fn binary_search_u64_le(&self, base_off: usize, n: usize, target: u64) -> Result<usize, usize> {
        if let Some(v) = self.bytes() {
            let bytes = n.checked_mul(8).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            let end = base_off.checked_add(bytes).unwrap_or_else(|| panic!("{IO_PANIC_MSG}"));
            if end > v.len() {
                panic!("{IO_PANIC_MSG}");
            }
            let chunks = v[base_off..end].as_chunks::<8>().0;
            return chunks.binary_search_by_key(&target, |&c| u64::from_le_bytes(c));
        }
        match self {
            MappedBytes::Cached(bf) => bf.binary_search_u64_le(base_off, n, target),
            MappedBytes::Mem(_) => unreachable!(),
        }
    }

    /// The row among the ascending `rows` of the `u32` table at `base_off` that holds `target`, through the table's `fence` when it has one.
    #[inline]
    pub(crate) fn find_u32(
        &self,
        base_off: usize,
        rows: Range<usize>,
        target: u32,
        fence: Option<&Fence>,
    ) -> Option<usize> {
        let rows = fence.map_or(rows.clone(), |f| f.narrow(rows, target));
        self.binary_search_u32_le(base_off + 4 * rows.start, rows.len(), target).ok().map(|i| rows.start + i)
    }

    /// `find_u32` for a table of 24-bit integers.
    #[inline]
    pub(crate) fn find_u24(
        &self,
        base_off: usize,
        rows: Range<usize>,
        target: u32,
        fence: Option<&Fence>,
    ) -> Option<usize> {
        let rows = fence.map_or(rows.clone(), |f| f.narrow(rows, target));
        self.binary_search_u24_le(base_off + 3 * rows.start, rows.len(), target).ok().map(|i| rows.start + i)
    }

    pub(crate) fn stream_sha256_hex(&self) -> String {
        match self {
            MappedBytes::Cached(bf) => bf.stream_sha256_hex().expect("read-only model file I/O failed"),
            MappedBytes::Mem(v) => sha256_hex(v),
        }
    }
}
