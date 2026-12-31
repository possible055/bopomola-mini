// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0).
use crate::lm::model::{Lm, LmLayout, LmV2Layout, NO_CLASS, U32ChunkIter, io_panic};
use crate::lm::{Scoring, pow10, word_term};
#[cfg(test)]
use crate::storage::block_cache::BLOCK_SIZE;

/// A previous word as the probability function needs it: its vocabulary id (for the class term),
/// its bigram context row (pre-loaded range, total, back-off bits), and its word class.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Ctx {
    pub(in crate::lm) id: Option<u32>,
    pub(in crate::lm) idx: Option<usize>,
    pub(in crate::lm) lo: usize,
    pub(in crate::lm) hi: usize,
    pub(in crate::lm) tot: u64,
    pub(in crate::lm) back_bits: u64,
    pub(in crate::lm) cv: u16,
}

/// `Lm::plain_ctx`: a context row of the model, split the way `prob_c_kn` reads it with no Kneser-Ney term (`prob_back`):
/// P(w) = (k - d) / tot + back * pb for a successor with count k != 0, else back * B(w), B(w) = `base`.
pub(crate) struct PlainCtx<'a> {
    pub(in crate::lm) lm: &'a Lm,
    pub(in crate::lm) lo: usize,
    pub(in crate::lm) hi: usize,
    /// The context's back-off weight (1 for a context without a row).
    pub back: f64,
    /// The row's total count (0 for a context without a row).
    pub tot: f64,
    /// The class of the context word when the model has classes and the word has one.
    pub cv: Option<usize>,
}

impl PlainCtx<'_> {
    /// The successors with a non-zero count, `(model id, count)`, ascending by id.
    pub fn seen(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.seen_from(self.lm.raw.bytes())
    }

    pub(super) fn seen_from<'a>(&'a self, mapped: Option<&'a [u8]>) -> impl Iterator<Item = (u32, u32)> + 'a {
        let raw = &self.lm.raw;
        let len = self.hi - self.lo;
        let (nxt_off, mut counts) = match &self.lm.layout {
            LmLayout::V1 { nxt_off, cnt_off, .. } => {
                (*nxt_off, Some(U32ChunkIter::new(raw, cnt_off + 4 * self.lo, len)))
            }
            LmLayout::V2(v2) => (v2.edges_off, None),
        };
        let mut edges = U32ChunkIter::new(raw, nxt_off + 4 * self.lo, len);
        let mut overflow = None;
        (self.lo..self.hi).filter_map(move |j| {
            let edge = match mapped {
                Some(bytes) => crate::le32(bytes, nxt_off + 4 * j),
                None => edges.next().unwrap_or_else(|| io_panic()),
            };
            match &self.lm.layout {
                LmLayout::V1 { cnt_off, .. } => {
                    let count = match mapped {
                        Some(bytes) => crate::le32(bytes, cnt_off + 4 * j),
                        None => counts.as_mut().and_then(Iterator::next).unwrap_or_else(|| io_panic()),
                    };
                    (count != 0).then_some((edge, count))
                }
                LmLayout::V2(v2) => {
                    let (wid, low) = (edge & 0x00ff_ffff, (edge >> 24) as u8);
                    if wid as usize >= self.lm.v {
                        io_panic();
                    }
                    let count = match mapped {
                        Some(bytes) => LmV2Layout::resolve_count(low, || {
                            let pos = overflow.get_or_insert_with(|| {
                                bytes[v2.cnt_ov_idx_off..v2.cnt_ov_val_off]
                                    .as_chunks::<4>()
                                    .0
                                    .partition_point(|&b| (u32::from_le_bytes(b) as usize) < j)
                            });
                            if *pos >= v2.n_ov_cnt || crate::le32(bytes, v2.cnt_ov_idx_off + 4 * *pos) as usize != j {
                                io_panic();
                            }
                            let count = crate::le32(bytes, v2.cnt_ov_val_off + 4 * *pos);
                            *pos += 1;
                            count
                        }),
                        None => v2.next_count(raw, j, low, &mut counts),
                    };
                    Some((wid, count))
                }
            }
        })
    }

    #[cfg(test)]
    /// Nonzero successors in ascending, disjoint half-open word ID ranges.
    pub(crate) fn seen_in<'a>(&'a self, mut ranges: &'a [(u32, u32)]) -> impl Iterator<Item = (u32, u32)> + 'a {
        let raw = &self.lm.raw;
        let (base, mask, fence) = match &self.lm.layout {
            LmLayout::V1 { nxt_off, fences, .. } => (*nxt_off, u32::MAX, fences.as_ref().map(|f| &f.nxt)),
            LmLayout::V2(v2) => (v2.edges_off, 0x00ff_ffff, v2.fences.as_ref().map(|f| &f.edges)),
        };
        let mapped = raw.bytes();
        let pages = (self.hi - self.lo) / (BLOCK_SIZE / 4);
        let stream = pages >= 4 && ranges.len() >= pages;
        let mut buf = Vec::new();
        let mut i = self.lo;
        let mut start = i;
        let mut end = if mapped.is_some() { self.hi } else { i };
        std::iter::from_fn(move || {
            while i < self.hi {
                let &(low, high) = ranges.first()?;
                if i == end {
                    if let Some(fence) = fence {
                        i = fence.narrow(i..self.hi, low).start;
                    }
                    let off = base + 4 * i;
                    let take = if stream { 16 * BLOCK_SIZE / 4 } else { (BLOCK_SIZE - off % BLOCK_SIZE).div_ceil(4) };
                    start = i;
                    end = self.hi.min(i + take);
                    buf.resize((end - i) * 4, 0);
                    if stream {
                        raw.block_file().expect("unmapped row").read_direct_exact_at(off, &mut buf);
                    } else {
                        raw.read_exact_at(off, &mut buf);
                    }
                }
                let bytes = mapped.map_or(&buf[..], |b| &b[base + start * 4..base + end * 4]);
                let edge = |j: usize| crate::le32(bytes, (j - start) * 4);
                if edge(i) & mask < low {
                    if edge(end - 1) & mask < low {
                        i = end;
                        continue;
                    }
                    i = crate::gallop(i + 1, end, |j| edge(j) & mask < low);
                }
                let packed = edge(i);
                let wid = packed & mask;
                if wid >= high {
                    ranges = &ranges[1..];
                    continue;
                }
                let count = match &self.lm.layout {
                    LmLayout::V1 { cnt_off, .. } => raw.read_u32_le(cnt_off + 4 * i),
                    LmLayout::V2(v2) => v2.count(raw, i, (packed >> 24) as u8),
                };
                i += 1;
                if count != 0 {
                    return Some((wid, count));
                }
            }
            None
        })
    }

    /// The kept-bigram part (k - d) / tot of a successor with count `k`.
    pub fn kept(&self, k: u32) -> f64 {
        (k as f64 - self.lm.d) / self.tot
    }

    #[inline]
    pub(crate) fn mixed(&self, pb: f64, pc: f64, emit: f64) -> f64 {
        let (m1, mu) = self.mix();
        m1 * pb + mu * pc * emit
    }

    #[inline]
    pub(crate) fn seen_term(&self, k: u32, pb: f64, base: f64) -> f64 {
        self.kept(k) + self.back * (pb - base)
    }

    pub(crate) fn pc_row(&self) -> Option<Vec<f64>> {
        Some(self.lm.classes.as_ref()?.pc_row(self.cv?))
    }

    /// `(1 - mu, mu)` of the class mixing.
    pub fn mix(&self) -> (f64, f64) {
        self.lm.classes.as_ref().map_or((1.0, 0.0), |c| (1.0 - c.mu, c.mu))
    }
}

/// Transient per-query prediction context returned by `Lm::pred_ctx` (dropped at the end of `predict_capped`).
pub(crate) struct PredCtx {
    pub(in crate::lm) ctx: Ctx,
    pub(in crate::lm) succ: Option<(Vec<u32>, Vec<u32>)>,
    pub(in crate::lm) pc_row: Option<Vec<f64>>,
}

impl PredCtx {
    #[inline]
    pub(crate) fn find_succ(&self, lm: &Lm, w: u32) -> Option<(usize, u32)> {
        if self.ctx.lo >= self.ctx.hi {
            return None;
        }
        match &self.succ {
            Some((s, counts)) => s.binary_search(&w).ok().map(|i| (i, counts[i])),
            None => lm.find_successor(self.ctx, w).map(|(row, count)| (row - self.ctx.lo, count)),
        }
    }

    #[inline]
    pub(crate) fn word_by_id_found(
        &self,
        lm: &Lm,
        cfg: Scoring,
        w: Option<u32>,
        found: Option<(usize, u32)>,
        lp: f64,
    ) -> f64 {
        let pb = lm.kn_blend(lm.kn_beta_of(cfg), w, pow10(lp));
        let back = f64::from_bits(self.ctx.back_bits);
        if let Some((_, k)) = found
            && k != 0
        {
            return word_term(cfg.lam, (k as f64 - lm.d) / (self.ctx.tot as f64) + back * pb, lp);
        }
        if self.ctx.cv != NO_CLASS
            && let (Some(c), Some(w)) = (&lm.classes, w)
        {
            let cw = c.cls(w as usize);
            if cw != NO_CLASS {
                let pc = match &self.pc_row {
                    Some(r) => r[cw as usize],
                    None => c.pc(self.ctx.cv as usize, cw as usize),
                };
                return word_term(cfg.lam, back * ((1.0 - c.mu) * pb + c.mu * pc * c.emit(w as usize)), lp);
            }
        }
        word_term(cfg.lam, back * pb, lp)
    }
}
