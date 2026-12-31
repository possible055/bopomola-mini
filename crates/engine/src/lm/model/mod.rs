// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0).
pub mod index;
#[cfg(test)]
mod index_tests;
mod load;
mod parse;
pub(crate) mod trigram;

#[cfg(test)]
use crate::lm::Profile;
use crate::lmidx;
use crate::storage::backing::{AssetMode, MappedBytes};
use crate::storage::block_cache::{Fence, StrFence};
#[cfg(test)]
use crate::storage::sha256::sha256;
use std::sync::{Arc, OnceLock};
use trigram::Tri;

/// Streaming iterator for `Lm::word_ids_iter` with distinct `'s` (`&Lm`) and `'a` (`&str`) lifetimes.
/// Uses a lock-releasing copy-out buffer (`read_chunk`) so sequential vocabulary scans do not acquire
/// a `BlockCache` shard lock per word.
#[cfg(test)]
pub(crate) struct WordIds<'s, I> {
    pub(in crate::lm) lm: &'s Lm,
    pub(in crate::lm) words: I,
    pub(in crate::lm) j: usize,
    pub(in crate::lm) top: Vec<u8>,
    pub(in crate::lm) buf: Vec<u8>,
    pub(in crate::lm) buf_off: usize,
    pub(in crate::lm) buf_len: usize,
}

#[cfg(test)]
impl<'s, I> WordIds<'s, I> {
    fn cmp_word(&mut self, start: usize, end: usize, wb: &[u8]) -> std::cmp::Ordering {
        let len = end - start;
        if start >= self.buf_off && end <= self.buf_off + self.buf_len {
            return self.buf[start - self.buf_off..end - self.buf_off].cmp(wb);
        }
        if len <= 4096 {
            if self.buf.is_empty() {
                self.buf.resize(4096, 0);
            }
            let n = self.lm.raw.read_chunk(start, &mut self.buf);
            self.buf_off = start;
            self.buf_len = n;
            if len <= n {
                return self.buf[..len].cmp(wb);
            }
        }
        self.lm.raw.cmp_bytes_at(start, len, wb)
    }
}

#[cfg(test)]
impl<'s, W: std::borrow::Borrow<str>, I: Iterator<Item = W>> Iterator for WordIds<'s, I> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        let w = self.words.next()?;
        let ws = w.borrow();
        let wb = ws.as_bytes();
        if wb < self.top.as_slice() || ws == "<s>" || ws == "</s>" {
            return Some(self.lm.word_id(ws).unwrap_or(u32::MAX));
        }
        self.top.clear();
        self.top.extend_from_slice(wb);
        if self.j >= self.lm.v {
            return Some(u32::MAX);
        }
        while self.j < self.lm.v {
            let (start, end) = self.lm.word_byte_range(self.j);
            match self.cmp_word(start, end, wb) {
                std::cmp::Ordering::Less => self.j += 1,
                std::cmp::Ordering::Equal => return Some(self.j as u32),
                std::cmp::Ordering::Greater => return Some(u32::MAX),
            }
        }
        Some(u32::MAX)
    }
}

/// One of the two tables a parse of the model builds: on the heap, or read on demand from the model's index file (`lmidx`)
/// through `BlockFile` + `BlockCache`, each element decoded little-endian where it is read (no `unsafe`, no reinterpreted slice).
/// Every element is verified against the model at load time; runtime OOB or I/O failures fail closed with a static pathless panic.
pub(in crate::lm) enum IdxTab<T> {
    Heap(Vec<T>),
    Mapped { img: Arc<MappedBytes>, off: usize },
}

impl IdxTab<u32> {
    #[inline]
    pub(in crate::lm) fn get(&self, i: usize) -> u32 {
        match self {
            IdxTab::Heap(v) => v[i],
            IdxTab::Mapped { img, off } => img.read_u32_le(off + 4 * i),
        }
    }

    #[inline]
    pub(in crate::lm) fn get_pair(&self, i: usize) -> (u32, u32) {
        match self {
            IdxTab::Heap(v) => (v[i], v[i + 1]),
            IdxTab::Mapped { img, off } => {
                let w = img.read_u64_le(off + 4 * i);
                (w as u32, (w >> 32) as u32)
            }
        }
    }
}

impl IdxTab<f64> {
    #[inline]
    pub(in crate::lm) fn get(&self, i: usize) -> f64 {
        match self {
            IdxTab::Heap(v) => v[i],
            IdxTab::Mapped { img, off } => img.read_f64_le(off + 8 * i),
        }
    }
}

pub(super) const MAGIC_V1: &[u8; 8] = b"SJLM0001";
pub(super) const MAGIC_V2: &[u8; 8] = b"SJLM0002";

/// Static pathless fail-closed panic for runtime model corruption or out-of-bounds reads (Privacy R2).
#[cold]
#[inline(never)]
pub(in crate::lm) fn io_panic() -> ! {
    panic!("{}", crate::block_cache::IO_PANIC_MSG);
}

/// Lock-releasing copy-out chunked iterator over little-endian `u32` values in `MappedBytes`.
pub(in crate::lm) struct U32ChunkIter<'a> {
    raw: &'a MappedBytes,
    off: usize,
    rem: usize,
    buf: [u8; 256],
    pos: usize,
    len: usize,
}

impl<'a> U32ChunkIter<'a> {
    pub(in crate::lm) fn new(raw: &'a MappedBytes, off: usize, count: usize) -> Self {
        Self { raw, off, rem: count, buf: [0u8; 256], pos: 0, len: 0 }
    }
}

impl Iterator for U32ChunkIter<'_> {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.pos == self.len {
            if self.rem == 0 {
                return None;
            }
            let take = self.rem.min(64);
            let bytes = take * 4;
            self.raw.read_exact_at(self.off, &mut self.buf[..bytes]);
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

/// Read-only view over a context's sorted little-endian `u32` successor word ids (`Lm::successor_ids`).
#[derive(Clone, Copy)]
pub struct Successors<'a> {
    pub(in crate::lm) raw: &'a MappedBytes,
    pub(in crate::lm) off: usize,
    pub(in crate::lm) len: usize,
    pub(in crate::lm) low24: bool,
}

impl<'a> Successors<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, i: usize) -> Option<u32> {
        (i < self.len).then(|| {
            let x = self.raw.read_u32_le(self.off + 4 * i);
            if self.low24 { x & 0x00ff_ffff } else { x }
        })
    }

    #[inline]
    pub fn binary_search(&self, key: &u32) -> Result<usize, usize> {
        if self.low24 {
            self.raw.binary_search_low24(self.off, self.len, *key).map(|(i, _)| i)
        } else {
            self.raw.binary_search_u32_le(self.off, self.len, *key)
        }
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        U32ChunkIter::new(self.raw, self.off, self.len).map(move |x| if self.low24 { x & 0x00ff_ffff } else { x })
    }
}

pub(in crate::lm) struct LmV2Fences {
    pub(in crate::lm) vocab: StrFence,
    pub(in crate::lm) edges: Fence,
    uni_ov: Fence,
    tot_ov: Fence,
    cnt_ov: Fence,
    pub(in crate::lm) hi_idx: Fence,
}

pub(in crate::lm) struct LmV2Layout {
    pub(in crate::lm) voff_off: usize,
    pub(in crate::lm) vocab_off: usize,
    pub(in crate::lm) vocab_bytes: usize,
    pub(in crate::lm) uni_low_off: usize,
    pub(in crate::lm) uni_ov_idx_off: usize,
    pub(in crate::lm) uni_ov_val_off: usize,
    pub(in crate::lm) n_ov_uni: usize,
    pub(in crate::lm) ctx_off_off: usize,
    pub(in crate::lm) tot_low_off: usize,
    pub(in crate::lm) tot_ov_idx_off: usize,
    pub(in crate::lm) tot_ov_val_off: usize,
    pub(in crate::lm) n_ov_tot: usize,
    pub(in crate::lm) edges_off: usize,
    pub(in crate::lm) cnt_ov_idx_off: usize,
    pub(in crate::lm) cnt_ov_val_off: usize,
    pub(in crate::lm) n_ov_cnt: usize,
    pub(in crate::lm) hi_idx_off: usize,
    pub(in crate::lm) hi_back_off: usize,
    pub(in crate::lm) n_hi_back: usize,
    pub(in crate::lm) fences: Option<Box<LmV2Fences>>,
}

impl LmV2Layout {
    pub(in crate::lm) fn word_range(&self, offsets: u64) -> (usize, usize) {
        let start = offsets as u32 as usize;
        let end = (offsets >> 32) as usize;
        if start > end || end > self.vocab_bytes {
            io_panic();
        }
        (self.vocab_off + start, self.vocab_off + end)
    }

    fn resolve_u64(
        raw: &MappedBytes,
        i: usize,
        low: usize,
        index: usize,
        values: usize,
        len: usize,
        fence: Option<&Fence>,
    ) -> u64 {
        let byte = raw.read_u8(low + i);
        if byte < 255 {
            return byte as u64;
        }
        let pos = raw.find_u32(index, 0..len, i as u32, fence).unwrap_or_else(|| io_panic());
        let value = raw.read_u64_le(values + 8 * pos);
        if value < 255 {
            io_panic();
        }
        value
    }

    pub(in crate::lm) fn uni(&self, raw: &MappedBytes, i: usize) -> u64 {
        Self::resolve_u64(
            raw,
            i,
            self.uni_low_off,
            self.uni_ov_idx_off,
            self.uni_ov_val_off,
            self.n_ov_uni,
            self.fences.as_ref().map(|f| &f.uni_ov),
        )
    }

    pub(in crate::lm) fn total(&self, raw: &MappedBytes, i: usize) -> u64 {
        let total = Self::resolve_u64(
            raw,
            i,
            self.tot_low_off,
            self.tot_ov_idx_off,
            self.tot_ov_val_off,
            self.n_ov_tot,
            self.fences.as_ref().map(|f| &f.tot_ov),
        );
        if total == 0 {
            io_panic();
        }
        total
    }

    fn count_pos(&self, raw: &MappedBytes, j: usize) -> usize {
        let fence = self.fences.as_ref().map(|f| &f.cnt_ov);
        raw.find_u32(self.cnt_ov_idx_off, 0..self.n_ov_cnt, j as u32, fence).unwrap_or_else(|| io_panic())
    }

    #[inline]
    pub(in crate::lm) fn find_edge(
        &self,
        raw: &MappedBytes,
        rows: std::ops::Range<usize>,
        w: u32,
    ) -> Option<(usize, u8)> {
        let rows = self.fences.as_ref().map_or(rows.clone(), |f| f.edges.narrow(rows, w));
        let (i, low) = raw.binary_search_low24(self.edges_off + 4 * rows.start, rows.len(), w).ok()?;
        Some((rows.start + i, low))
    }

    #[inline]
    pub(in crate::lm) fn resolve_count(low: u8, overflow: impl FnOnce() -> u32) -> u32 {
        if low == 0 {
            io_panic();
        }
        if low < 255 {
            return low as u32;
        }
        let count = overflow();
        if count < 255 {
            io_panic();
        }
        count
    }

    pub(in crate::lm) fn count(&self, raw: &MappedBytes, j: usize, low: u8) -> u32 {
        Self::resolve_count(low, || raw.read_u32_le(self.cnt_ov_val_off + 4 * self.count_pos(raw, j)))
    }

    /// For consecutive edges only: validation paired each 255 marker with one overflow in file order.
    #[inline]
    pub(in crate::lm) fn next_count<'a>(
        &self,
        raw: &'a MappedBytes,
        j: usize,
        low: u8,
        overflow: &mut Option<U32ChunkIter<'a>>,
    ) -> u32 {
        Self::resolve_count(low, || {
            let counts = overflow.get_or_insert_with(|| {
                let pos = self.count_pos(raw, j);
                U32ChunkIter::new(raw, self.cnt_ov_val_off + 4 * pos, self.n_ov_cnt - pos)
            });
            counts.next().unwrap_or_else(|| io_panic())
        })
    }
}

pub(in crate::lm) enum LmLayout {
    V1 {
        voff: IdxTab<u32>,
        uni_off: usize,
        ctx_id_off: usize,
        ctx_tot_off: usize,
        off_off: usize,
        nxt_off: usize,
        cnt_off: usize,
        ctx_back: IdxTab<f64>,
        fences: Option<LmFences>,
    },
    V2(LmV2Layout),
}

pub(in crate::lm) struct LmFences {
    pub(in crate::lm) vocab: StrFence,
    pub(in crate::lm) ctx_id: Fence,
    pub(in crate::lm) nxt: Fence,
}

/// The file bytes are kept as `BlockFile` + 4 KiB `BlockCache` (`load*`) or `Vec<u8>` (`parse`), and multi-byte arrays are read in place.
pub struct Lm {
    pub(in crate::lm) raw: MappedBytes,
    pub(in crate::lm) n: u64,
    pub(in crate::lm) d: f64,
    pub(in crate::lm) p_eos: f64,
    pub(in crate::lm) v: usize,
    pub(in crate::lm) c: usize,
    pub(in crate::lm) e: usize,
    pub(in crate::lm) layout: LmLayout,
    /// S2k word-class term (classes.sjc); `None` only for the explicit class-less constructors.
    pub(in crate::lm) classes: Option<Classes>,
    /// SHA-256 (hex) of the model bytes, taken once in `parse`: classes.sjc and kn.sjkn are bound to it.
    pub(in crate::lm) sha: String,
    /// Kneser-Ney side file (`kn.sjkn` beside the model, docs/spec/decoder.md §3.3); `None` is off.
    pub(in crate::lm) kn: Option<Kn>,
    /// Trigram tables beside the model (docs/spec/decoder.md §3.4, §3.6; TRIGRAM-SLIM-2A): `trigram.sjt3` is the formal profile's,
    /// `trigram-chat.sjt3` the chat profile's. Each profile scores with its own (`Lm::scoring`); an inactive profile loaded via
    /// `Lm::load_for_profile` or `Lm::load_indexed_for_profile` stays `Deferred` until `Lm::ensure_tri` is called.
    pub(in crate::lm) tri_formal: TriSlot,
    pub(in crate::lm) tri_chat: TriSlot,
}

/// Per-profile trigram table slot inside `Lm` (shared via `Arc<Lm>` and `Shared`).
pub(in crate::lm) enum TriSlot {
    /// Already resolved: either loaded eagerly (`load_opts` / the active profile of `load_for_profile` or `load_indexed_for_profile` / `add_tri_for`) or off (`None`).
    Loaded(Option<Tri>),
    /// Inactive profile path beside `bigram.sjlm`; opened, mapped and parsed at most once on first `Lm::ensure_tri`.
    Deferred {
        path: std::path::PathBuf,
        /// How the table is read once opened: the load mode of the `Lm` it belongs to.
        mode: AssetMode,
        cell: OnceLock<Result<Option<Tri>, ()>>,
    },
}

/// kn.sjkn (SJKN0002, written by tools/kn_cont.py), indexed by model word id. `total` (sum of N') is computed
/// upstream in Python (lm.kn_total over the variant classes) and only read here.
pub(in crate::lm) struct Kn {
    pub(in crate::lm) beta: f64,
    pub(in crate::lm) theta: u32,
    pub(in crate::lm) total: u64,
    /// The whole file (`BlockFile` + `BlockCache` when loaded from disk, or bytes in tests); N is read little-endian at `KN_N + 4 * id`.
    pub(in crate::lm) raw: MappedBytes,
    /// SHA-256 of `raw` and `<its sha8>`, computed eagerly during `add_kn_staged` over `TempMapped` before unmapping into `BlockFile`.
    pub(in crate::lm) hashed: ([u8; 32], String),
}

pub(in crate::lm) const KN_N: usize = 64;

impl Kn {
    pub(in crate::lm) fn hashed(&self) -> &([u8; 32], String) {
        &self.hashed
    }

    /// N' = N + 1 of word `id`.
    #[inline]
    pub(in crate::lm) fn np1(&self, id: usize) -> u64 {
        self.raw.read_u32_le(KN_N + 4 * id) as u64 + 1
    }
}

/// classes.sjc (format in tools/build_classes.py), indexed by model word id and read on demand from `raw`.
pub(in crate::lm) struct Classes {
    pub(in crate::lm) sha: [u8; 32],
    pub(in crate::lm) raw: MappedBytes,
    pub(in crate::lm) k3: usize,
    pub(in crate::lm) mu: f64,
    pub(in crate::lm) cls_off: usize,
    pub(in crate::lm) emit_off: usize,
    pub(in crate::lm) pc_off: usize,
}

impl Classes {
    #[inline]
    pub(in crate::lm) fn cls(&self, id: usize) -> u16 {
        self.raw.read_u16_le(self.cls_off + 2 * id)
    }
    #[inline]
    pub(in crate::lm) fn emit(&self, id: usize) -> f64 {
        self.raw.read_f64_le(self.emit_off + 8 * id)
    }
    #[inline]
    pub(in crate::lm) fn pc(&self, cv: usize, cw: usize) -> f64 {
        self.raw.read_f64_le(self.pc_off + 8 * (cv * self.k3 + cw))
    }

    pub(in crate::lm) fn pc_row(&self, cv: usize) -> Vec<f64> {
        let mut row = Vec::with_capacity(self.k3);
        let mut buf = [0u8; 4096];
        let base = self.pc_off + 8 * (cv * self.k3);
        while row.len() < self.k3 {
            let take = (self.k3 - row.len()).min(buf.len() / 8);
            self.raw.read_exact_at(base + 8 * row.len(), &mut buf[..take * 8]);
            row.extend(buf[..take * 8].as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes));
        }
        row
    }
}

pub(super) const CLASS_MAGIC: &[u8; 8] = b"SJCL0001";
pub(in crate::lm) const KN_MAGIC: &[u8; 8] = b"SJKN0002";
pub(in crate::lm) const NO_CLASS: u16 = 0xFFFF;

/// classes.sjc bytes bound to the given model digest.
#[cfg(test)]
pub(crate) fn test_classes(model_sha: &[u8; 32], k: u32, mu: f64, cls: &[u16], emit: &[f64], pc: &[f64]) -> Vec<u8> {
    let mut b = CLASS_MAGIC.to_vec();
    b.extend_from_slice(model_sha);
    b.extend(k.to_le_bytes());
    b.extend(mu.to_le_bytes());
    b.extend((cls.len() as u32).to_le_bytes());
    b.extend(cls.iter().flat_map(|c| c.to_le_bytes()));
    b.extend(emit.iter().flat_map(|c| c.to_le_bytes()));
    b.extend(pc.iter().flat_map(|c| c.to_le_bytes()));
    b
}

/// SJT30001 bytes for `model` (tests only; reads V from `model[8..12]`): contexts `((u, v), total before pruning, [(next id, count)])` sorted by (u, v).
#[cfg(test)]
pub(crate) fn test_tri(model: &[u8], d: f64, ctxs: &[((u32, u32), u64, &[(u32, u32)])]) -> Vec<u8> {
    let v = u32::from_le_bytes(model[8..12].try_into().unwrap());
    let mut b = b"SJT30001".to_vec();
    b.extend(v.to_le_bytes());
    b.extend(d.to_le_bytes());
    b.extend(sha256(model));
    b.extend((ctxs.len() as u32).to_le_bytes());
    b.extend((ctxs.iter().map(|c| c.2.len()).sum::<usize>() as u32).to_le_bytes());
    ctxs.iter().for_each(|c| b.extend((c.0.0 as u64 * v as u64 + c.0.1 as u64).to_le_bytes()));
    ctxs.iter().for_each(|c| b.extend(c.1.to_le_bytes()));
    let mut at = 0u32;
    b.extend(0u32.to_le_bytes());
    for c in ctxs {
        at += c.2.len() as u32;
        b.extend(at.to_le_bytes());
    }
    ctxs.iter().flat_map(|c| c.2).for_each(|e| b.extend(e.0.to_le_bytes()));
    ctxs.iter().flat_map(|c| c.2).for_each(|e| b.extend(e.1.to_le_bytes()));
    b
}

impl Lm {
    /// SHA-256 (hex) of the model file this `Lm` was parsed from.
    pub fn sha256(&self) -> &str {
        &self.sha
    }

    /// Cheap fingerprint of the loaded model (sizes of its tables), to tell two models apart.
    pub fn identity(&self) -> (u64, usize, usize) {
        (self.n, self.v + 1, self.e)
    }

    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        self.raw.is_block_cached()
    }

    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        self.raw.is_mapped()
    }

    pub fn index_source(&self) -> &'static str {
        let source = match &self.layout {
            LmLayout::V1 { voff: IdxTab::Mapped { img, .. }, .. } => img.as_ref(),
            LmLayout::V1 { .. } => return "text",
            LmLayout::V2(_) => &self.raw,
        };
        match source {
            MappedBytes::Cached(_) => "mmap",
            MappedBytes::Mem(_) => "text",
        }
    }

    #[cfg(test)]
    pub(crate) fn lmidx_is_block_cached(&self) -> bool {
        match &self.layout {
            LmLayout::V1 { voff: IdxTab::Mapped { img, .. }, .. } => img.is_block_cached(),
            LmLayout::V1 { .. } => false,
            LmLayout::V2(_) => self.raw.is_block_cached(),
        }
    }

    #[cfg(test)]
    pub(crate) fn index_is_view(&self) -> bool {
        matches!(
            &self.layout,
            LmLayout::V2(_) | LmLayout::V1 { voff: IdxTab::Mapped { .. }, ctx_back: IdxTab::Mapped { .. }, .. }
        )
    }

    #[cfg(test)]
    pub(crate) fn index_same_as(&self, o: &Lm) -> Result<(), String> {
        let (LmLayout::V1 { voff: v1, ctx_back: b1, .. }, LmLayout::V1 { voff: v2, ctx_back: b2, .. }) =
            (&self.layout, &o.layout)
        else {
            return Err("expected external index tables".into());
        };
        if (self.v, self.c) != (o.v, o.c) {
            return Err("V or C".into());
        }
        if let Some(i) = (0..=self.v).find(|&i| v1.get(i) != v2.get(i)) {
            return Err(format!("voff[{i}]"));
        }
        if let Some(i) = (0..self.c).find(|&i| b1.get(i).to_bits() != b2.get(i).to_bits()) {
            return Err(format!("ctx_back[{i}]"));
        }
        Ok(())
    }

    /// The image of this model's `.sjli` index file.
    pub(crate) fn index_image(&self) -> Option<Vec<u8>> {
        let LmLayout::V1 { voff, ctx_back, .. } = &self.layout else { return None };
        let mut sha = [0u8; 32];
        // `sha` is 64 hex digits, taken when the model was parsed.
        for (i, pair) in self.sha.as_bytes().chunks_exact(2).take(32).enumerate() {
            sha[i] = std::str::from_utf8(pair).ok().and_then(|h| u8::from_str_radix(h, 16).ok()).unwrap_or(0);
        }
        Some(lmidx::encode(&sha, (0..self.v + 1).map(|i| voff.get(i)), (0..self.c).map(|i| ctx_back.get(i))))
    }

    #[cfg(test)]
    pub(crate) fn classes_is_mapped(&self) -> Option<bool> {
        self.classes.as_ref().map(|c| c.raw.is_mapped())
    }

    #[cfg(test)]
    pub(crate) fn classes_is_block_cached(&self) -> Option<bool> {
        self.classes.as_ref().map(|c| c.raw.is_block_cached())
    }

    #[cfg(test)]
    pub(crate) fn kn_is_mapped(&self) -> Option<bool> {
        self.kn.as_ref().map(|k| k.raw.is_mapped())
    }

    #[cfg(test)]
    pub(crate) fn kn_is_block_cached(&self) -> Option<bool> {
        self.kn.as_ref().map(|k| k.raw.is_block_cached())
    }

    #[cfg(test)]
    pub(crate) fn tri_is_block_cached(&self, profile: Profile) -> Option<bool> {
        self.tri_of_profile(profile).map(Tri::is_block_cached)
    }

    /// Per file this `Lm` reads (SPEEDFIRST-FULLMAP §2.2): `Some(true)` a whole-file mapping, `Some(false)` read through `BlockCache`,
    /// `None` not loaded or in memory.
    #[cfg(test)]
    pub(crate) fn file_backings(&self) -> Vec<(&'static str, Option<bool>)> {
        let idx = match &self.layout {
            LmLayout::V1 { voff: IdxTab::Mapped { img, .. }, .. } => img.whole_mapped(),
            _ => None,
        };
        vec![
            ("bigram.sjlm", self.raw.whole_mapped()),
            ("bigram.sjli", idx),
            ("classes.sjc", self.classes.as_ref().and_then(|c| c.raw.whole_mapped())),
            ("kn.sjkn", self.kn.as_ref().and_then(|k| k.raw.whole_mapped())),
            ("trigram.sjt3", self.tri_of_profile(Profile::Formal).and_then(Tri::whole_mapped)),
            (
                "trigram-chat.sjt3",
                if self.embedded_index() {
                    None
                } else {
                    self.tri_of_profile(Profile::Chat).and_then(Tri::whole_mapped)
                },
            ),
        ]
    }
}
