//! Fixed-capacity sharded 4 KiB block cache for read-only bundled model and index files
//! (RSS-BLOCK-CACHE-2, docs/spec/decoder.md §3.5, docs/spec/privacy.md §5.2/§10).
//!
//! Pure safe Rust using synchronous stdlib positioned I/O (`FileExt::read_at` on Unix,
//! `FileExt::seek_read` on Windows). Caches immutable static bundled model/index bytes only
//! (zero user input, learner state, or schemes).
//!
//! Lock hierarchy invariants:
//! - `with_block` is strictly private to this module (lock nesting depth <= 1 per thread).
//! - Disk I/O always runs unlocked into a zero-initialized stack `[0u8; 4096]` buffer.
//! - `purge_all()` locks shards `0..SHARDS` one at a time.
//! - Runtime I/O errors fail closed without publishing partial/zero-filled blocks.

mod fence;
mod file;
#[cfg(test)]
mod tests;

pub(crate) use fence::{Fence, StrFence};
pub(crate) use file::{BlockFile, LocalBlocks};

use crate::storage::mmap::AnonBuf;
use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Mutex, MutexGuard, OnceLock};

pub(crate) const BLOCK_SHIFT: usize = 12;
pub(crate) const BLOCK_SIZE: usize = 1 << BLOCK_SHIFT;
pub(crate) const SHARDS: usize = 32;

pub(crate) const SLOTS_PER_SHARD: usize = 64;

const HT_LEN: usize = SLOTS_PER_SHARD * 2;
const HT_MASK: usize = HT_LEN - 1;
const EMPTY: u8 = 0xFF;

pub(crate) const IO_PANIC_MSG: &str = "read-only model file I/O failed";

const _: () = {
    assert!(BLOCK_SIZE == 4096);
    assert!(SHARDS.is_power_of_two());
    assert!(SLOTS_PER_SHARD > 0 && SLOTS_PER_SHARD <= 64);
    assert!(SLOTS_PER_SHARD <= 254);
    assert!(HT_LEN.is_power_of_two());
    assert!(BLOCK_SIZE <= u16::MAX as usize);
};

/// Pathless kind-only I/O error for read-only model/index block reads (Privacy R2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockError {
    Io,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_key_with_file_hash(file_hash: u64, block_idx: u64) -> u64 {
    splitmix64(block_idx ^ file_hash)
}

#[inline]
fn hash_key(file_id: u64, block_idx: u64) -> u64 {
    hash_key_with_file_hash(splitmix64(file_id), block_idx)
}

#[inline]
fn shard_of(h: u64) -> usize {
    (h as usize) & (SHARDS - 1)
}

#[inline]
fn bucket_of(h: u64) -> usize {
    ((h >> 32) as usize) & HT_MASK
}

struct Shard {
    keys: [(u64, u64); SLOTS_PER_SHARD],
    valid_len: [u16; SLOTS_PER_SHARD],
    ht: [u8; HT_LEN],
    /// 2-bit scan-resistant CLOCK counters (`0..=3` per slot): miss inserts at 0, hits saturate up to 3.
    ref_lo: u64,
    ref_hi: u64,
    hand: u8,
    used: u8,
    data: Option<AnonBuf<u8>>,
}

impl Shard {
    fn new() -> Self {
        Self {
            keys: [(0, 0); SLOTS_PER_SHARD],
            valid_len: [0; SLOTS_PER_SHARD],
            ht: [EMPTY; HT_LEN],
            ref_lo: 0,
            ref_hi: 0,
            hand: 0,
            used: 0,
            data: None,
        }
    }

    fn clear(&mut self) {
        self.keys.fill((0, 0));
        self.valid_len.fill(0);
        self.ht.fill(EMPTY);
        self.ref_lo = 0;
        self.ref_hi = 0;
        self.hand = 0;
        self.used = 0;
        self.data = None;
    }

    #[inline]
    fn touch(&mut self, slot: usize) {
        let bit = 1u64 << slot;
        let lo = self.ref_lo & bit;
        let hi = self.ref_hi & bit;
        if hi == 0 {
            if lo == 0 {
                self.ref_lo |= bit;
            } else {
                self.ref_lo &= !bit;
                self.ref_hi |= bit;
            }
        } else if lo == 0 {
            self.ref_lo |= bit;
        }
    }

    #[inline]
    fn ht_find(&self, key: (u64, u64), h: u64) -> Option<usize> {
        let mut b = bucket_of(h);
        loop {
            let s = self.ht[b];
            if s == EMPTY {
                return None;
            }
            let slot = s as usize;
            if self.keys[slot] == key {
                return Some(slot);
            }
            b = (b + 1) & HT_MASK;
        }
    }

    #[inline]
    fn ht_insert(&mut self, slot: usize, h: u64) {
        let mut b = bucket_of(h);
        while self.ht[b] != EMPTY {
            b = (b + 1) & HT_MASK;
        }
        self.ht[b] = slot as u8;
    }

    /// Knuth Algorithm R backward-shift deletion preserving linear-probing chains.
    fn ht_remove(&mut self, slot: usize, old_key: (u64, u64)) {
        let mut i = bucket_of(hash_key(old_key.0, old_key.1));
        loop {
            let s = self.ht[i];
            if s == EMPTY {
                debug_assert!(false, "evicted slot missing from hash table");
                return;
            }
            if s as usize == slot {
                break;
            }
            i = (i + 1) & HT_MASK;
        }
        let mut j = i;
        loop {
            j = (j + 1) & HT_MASK;
            let s = self.ht[j];
            if s == EMPTY {
                self.ht[i] = EMPTY;
                return;
            }
            let k = self.keys[s as usize];
            let r = bucket_of(hash_key(k.0, k.1));
            if (i.wrapping_sub(r) & HT_MASK) < (j.wrapping_sub(r) & HT_MASK) {
                self.ht[i] = s;
                i = j;
            }
        }
    }

    fn insert_or_evict(&mut self, key: (u64, u64), h: u64, buf: &[u8; BLOCK_SIZE], valid: u16) -> Option<usize> {
        // Re-probe in case another thread populated this exact block while we performed disk I/O.
        if let Some(slot) = self.ht_find(key, h) {
            self.touch(slot);
            return Some(slot);
        }

        // Allocate the shard's backing buffer BEFORE mutating `used`, `hand`, or `ht` so an OOM /
        // `mmap` failure leaves the shard untouched and lets the caller serve directly from `buf`
        // while keeping future misses free to retry allocation.
        if self.data.is_none() {
            let mem = AnonBuf::try_new_zeroed(SLOTS_PER_SHARD * BLOCK_SIZE)?;
            self.data = Some(mem);
        }

        let slot = if (self.used as usize) < SLOTS_PER_SHARD {
            let s = self.used as usize;
            self.used += 1;
            s
        } else {
            let mut hand = self.hand as usize;
            let victim = loop {
                let bit = 1u64 << hand;
                let lo = self.ref_lo & bit;
                let hi = self.ref_hi & bit;
                if lo == 0 && hi == 0 {
                    break hand;
                }
                if lo != 0 {
                    self.ref_lo &= !bit;
                } else {
                    self.ref_hi &= !bit;
                    self.ref_lo |= bit;
                }
                hand = (hand + 1) % SLOTS_PER_SHARD;
            };
            self.hand = ((victim + 1) % SLOTS_PER_SHARD) as u8;
            let old_key = self.keys[victim];
            self.ht_remove(victim, old_key);
            victim
        };

        let slab = self.data.as_mut().expect("shard slab allocated above");
        let off = slot * BLOCK_SIZE;
        slab[off..off + BLOCK_SIZE].copy_from_slice(buf);
        self.keys[slot] = key;
        self.valid_len[slot] = valid;
        // Scan-resistant insert at counter 0: survives one full shard sweep to earn a second hit,
        // without displacing hot multi-hit blocks on one-shot leaves.
        let bit = 1u64 << slot;
        self.ref_lo &= !bit;
        self.ref_hi &= !bit;
        self.ht_insert(slot, h);
        Some(slot)
    }
}

#[repr(align(128))]
struct AlignedShard(Mutex<Shard>);

struct BlockCache {
    shards: [AlignedShard; SHARDS],
    #[cfg(test)]
    hits: AtomicU64,
    #[cfg(test)]
    misses: AtomicU64,
}

impl BlockCache {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| AlignedShard(Mutex::new(Shard::new()))),
            #[cfg(test)]
            hits: AtomicU64::new(0),
            #[cfg(test)]
            misses: AtomicU64::new(0),
        }
    }
}

static CACHE: OnceLock<BlockCache> = OnceLock::new();
static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(1);

fn global_cache() -> &'static BlockCache {
    CACHE.get_or_init(BlockCache::new)
}

fn alloc_file_id() -> u64 {
    let id = NEXT_FILE_ID.fetch_add(1, AtomicOrdering::Relaxed);
    assert!(id != 0 && id != u64::MAX, "BlockFile id space exhausted");
    id
}

fn lock_shard(m: &Mutex<Shard>) -> MutexGuard<'_, Shard> {
    match m.lock() {
        Ok(g) => g,
        Err(poison) => {
            let mut g = poison.into_inner();
            g.clear();
            m.clear_poison();
            g
        }
    }
}

/// Drops all cached blocks and releases all shard data slabs, locking shards `0..SHARDS` one at a time.
#[allow(dead_code)]
pub(crate) fn purge_all() {
    if let Some(cache) = CACHE.get() {
        for shard in &cache.shards {
            let mut g = lock_shard(&shard.0);
            g.clear();
        }
    }
}

#[cfg(test)]
pub(crate) fn resident_bytes() -> usize {
    let Some(cache) = CACHE.get() else { return 0 };
    let mut total = 0usize;
    for shard in &cache.shards {
        let g = lock_shard(&shard.0);
        if let Some(slab) = &g.data {
            total += slab.len();
        }
    }
    total
}

#[cfg(test)]
pub(crate) fn cap_bytes() -> usize {
    SHARDS * SLOTS_PER_SHARD * BLOCK_SIZE
}

#[cfg(test)]
pub(crate) fn stats() -> (u64, u64) {
    let Some(cache) = CACHE.get() else { return (0, 0) };
    (cache.hits.load(AtomicOrdering::Relaxed), cache.misses.load(AtomicOrdering::Relaxed))
}

/// Positioned read loop handling `EINTR` and short reads; fails closed on unexpected EOF (`n == 0`),
/// out-of-bounds kernel return (`n > remaining`), or any non-`Interrupted` error.
fn read_exact_loop<F>(offset: u64, dst: &mut [u8], mut read_fn: F) -> Result<(), BlockError>
where
    F: FnMut(&mut [u8], u64) -> std::io::Result<usize>,
{
    let expected = dst.len();
    let mut got = 0usize;
    while got < expected {
        let rem = expected - got;
        let off = offset.checked_add(got as u64).ok_or(BlockError::Io)?;
        match read_fn(&mut dst[got..expected], off) {
            Ok(0) => return Err(BlockError::Io),
            Ok(n) if n > rem => return Err(BlockError::Io),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(BlockError::Io),
        }
    }
    Ok(())
}

fn read_exact_pos(file: &File, offset: u64, dst: &mut [u8]) -> Result<(), BlockError> {
    use std::os::windows::fs::FileExt;
    read_exact_loop(offset, dst, |buf, off| file.seek_read(buf, off))
}
