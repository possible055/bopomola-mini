use crate::lm::model::{io_panic, Lm, LmLayout, NO_CLASS};
use crate::lm::{pow10, word_term, Scoring};
use crate::storage::backing::MappedBytes;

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

/// Lock-releasing copy-out chunked iterator over `(nxt, cnt)` pairs of a context row (`PlainCtx::seen`).
#[allow(clippy::large_enum_variant)] // stack-allocated iterator over block-cached context rows
enum SeenIter<'a> {
    V1 {
        raw: &'a MappedBytes,
        nxt_off: usize,
        cnt_off: usize,
        rem: usize,
        nxt_buf: [u8; 256],
        cnt_buf: [u8; 256],
        pos: usize,
        len: usize,
    },
    V2 {
        raw: &'a MappedBytes,
        v: usize,
        edges_off: usize,
        cnt_ov_idx_off: usize,
        cnt_ov_val_off: usize,
        n_ov_cnt: usize,
        ov_pos: usize,
        edge_idx: usize,
        rem: usize,
        buf: [u8; 256],
        pos: usize,
        len: usize,
    },
}

impl Iterator for SeenIter<'_> {
    type Item = (u32, u32);
    fn next(&mut self) -> Option<(u32, u32)> {
        match self {
            SeenIter::V1 { raw, nxt_off, cnt_off, rem, nxt_buf, cnt_buf, pos, len } => loop {
                if *pos == *len {
                    if *rem == 0 {
                        return None;
                    }
                    let take = (*rem).min(64);
                    let bytes = take * 4;
                    raw.read_exact_at(*nxt_off, &mut nxt_buf[..bytes]);
                    raw.read_exact_at(*cnt_off, &mut cnt_buf[..bytes]);
                    *nxt_off += bytes;
                    *cnt_off += bytes;
                    *rem -= take;
                    *pos = 0;
                    *len = take;
                }
                let p = *pos * 4;
                *pos += 1;
                let k = u32::from_le_bytes([cnt_buf[p], cnt_buf[p + 1], cnt_buf[p + 2], cnt_buf[p + 3]]);
                if k != 0 {
                    let w = u32::from_le_bytes([nxt_buf[p], nxt_buf[p + 1], nxt_buf[p + 2], nxt_buf[p + 3]]);
                    return Some((w, k));
                }
            },
            SeenIter::V2 {
                raw,
                v,
                edges_off,
                cnt_ov_idx_off,
                cnt_ov_val_off,
                n_ov_cnt,
                ov_pos,
                edge_idx,
                rem,
                buf,
                pos,
                len,
            } => {
                if *pos == *len {
                    if *rem == 0 {
                        return None;
                    }
                    let take = (*rem).min(64);
                    let bytes = take * 4;
                    raw.read_exact_at(*edges_off, &mut buf[..bytes]);
                    *edges_off += bytes;
                    *rem -= take;
                    *pos = 0;
                    *len = take;
                }
                let p = *pos * 4;
                *pos += 1;
                let packed = u32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
                let w = packed & 0x00FF_FFFF;
                let c_low = (packed >> 24) as u8;
                if (w as usize) >= *v || c_low == 0 {
                    io_panic();
                }
                let cur_edge = *edge_idx;
                *edge_idx += 1;
                let k = if c_low < 255 {
                    c_low as u32
                } else {
                    if *ov_pos >= *n_ov_cnt || raw.read_u32_le(*cnt_ov_idx_off + 4 * *ov_pos) as usize != cur_edge {
                        io_panic();
                    }
                    let val = raw.read_u32_le(*cnt_ov_val_off + 4 * *ov_pos);
                    if val < 255 {
                        io_panic();
                    }
                    *ov_pos += 1;
                    val
                };
                Some((w, k))
            }
        }
    }
}

impl PlainCtx<'_> {
    /// The successors with a non-zero count, `(model id, count)`, ascending by id.
    pub fn seen(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let lm = self.lm;
        let rem = self.hi - self.lo;
        match &lm.layout {
            LmLayout::V1 { nxt_off, cnt_off, .. } => SeenIter::V1 {
                raw: &lm.raw,
                nxt_off: *nxt_off + 4 * self.lo,
                cnt_off: *cnt_off + 4 * self.lo,
                rem,
                nxt_buf: [0u8; 256],
                cnt_buf: [0u8; 256],
                pos: 0,
                len: 0,
            },
            LmLayout::V2 { edges_off, cnt_ov_idx_off, cnt_ov_val_off, n_ov_cnt, .. } => {
                let ov_pos = if rem > 0 && *n_ov_cnt > 0 {
                    match lm.raw.binary_search_u32_le(*cnt_ov_idx_off, *n_ov_cnt, self.lo as u32) {
                        Ok(p) | Err(p) => p,
                    }
                } else {
                    0
                };
                SeenIter::V2 {
                    raw: &lm.raw,
                    v: lm.v,
                    edges_off: *edges_off + 4 * self.lo,
                    cnt_ov_idx_off: *cnt_ov_idx_off,
                    cnt_ov_val_off: *cnt_ov_val_off,
                    n_ov_cnt: *n_ov_cnt,
                    ov_pos,
                    edge_idx: self.lo,
                    rem,
                    buf: [0u8; 256],
                    pos: 0,
                    len: 0,
                }
            }
        }
    }

    /// The kept-bigram part (k - d) / tot of a successor with count `k`.
    pub fn kept(&self, k: u32) -> f64 {
        (k as f64 - self.lm.d) / self.tot
    }

    /// Kept-bigram (`k != 0`, without trigram or class backoff) coarse pre-ranking score used for top-K prefiltering.
    pub(crate) fn word_kept(&self, cfg: Scoring, wid: u32, k: u32, lp: f64) -> f64 {
        let pb = self.lm.kn_blend(self.lm.kn_beta_of(cfg), Some(wid), pow10(lp));
        word_term(cfg.lam, self.kept(k) + self.back * pb, lp)
    }

    /// B(w): the back-off distribution for the word `w` with single-word term `pb` and no class mixing when either word has no class.
    pub fn base(&self, w: Option<u32>, pb: f64) -> f64 {
        if let (Some(c), Some(cv), Some(w)) = (&self.lm.classes, self.cv, w) {
            let cw = c.cls(w as usize);
            if cw != NO_CLASS {
                return (1.0 - c.mu) * pb + c.mu * c.pc(cv, cw as usize) * c.emit(w as usize);
            }
        }
        pb
    }

    /// `(1 - mu, mu)` of the class mixing.
    pub fn mix(&self) -> (f64, f64) {
        self.lm.classes.as_ref().map_or((1.0, 0.0), |c| (1.0 - c.mu, c.mu))
    }

    /// Pc[cv][cw] of the context's class against the class `cw`, `None` when the context has no class.
    pub fn pc(&self, cw: usize) -> Option<f64> {
        Some(self.lm.classes.as_ref()?.pc(self.cv?, cw))
    }
}

/// Transient per-query prediction context returned by `Lm::pred_ctx` (dropped at the end of `predict_capped`).
pub(crate) struct PredCtx {
    pub(in crate::lm) ctx: Ctx,
    pub(in crate::lm) succ: Option<Vec<u32>>,
    pub(in crate::lm) succ_cnt: Option<Vec<u32>>,
    pub(in crate::lm) pc_row: Option<Vec<f64>>,
}

impl PredCtx {
    #[inline]
    pub(crate) fn find_succ(&self, lm: &Lm, w: u32) -> Option<usize> {
        if self.ctx.lo >= self.ctx.hi {
            return None;
        }
        match &self.succ {
            Some(s) => s.binary_search(&w).ok(),
            None => match &lm.layout {
                LmLayout::V1 { nxt_off, .. } => {
                    lm.raw.binary_search_u32_le(*nxt_off + 4 * self.ctx.lo, self.ctx.hi - self.ctx.lo, w).ok()
                }
                LmLayout::V2 { edges_off, .. } => lm
                    .raw
                    .binary_search_u32_low24_le(*edges_off + 4 * self.ctx.lo, self.ctx.hi - self.ctx.lo, w)
                    .ok()
                    .map(|(j, _)| j),
            },
        }
    }

    #[inline]
    pub(crate) fn word_by_id_found(&self, lm: &Lm, cfg: Scoring, w: Option<u32>, found: Option<usize>, lp: f64) -> f64 {
        let pb = lm.kn_blend(lm.kn_beta_of(cfg), w, pow10(lp));
        let back = f64::from_bits(self.ctx.back_bits);
        if let Some(j) = found {
            let k = match &self.succ_cnt {
                Some(sc) => sc[j],
                None => match &lm.layout {
                    LmLayout::V1 { cnt_off, .. } => lm.raw.read_u32_le(*cnt_off + 4 * (self.ctx.lo + j)),
                    LmLayout::V2 { edges_off, cnt_ov_idx_off, cnt_ov_val_off, n_ov_cnt, .. } => {
                        let edge_idx = self.ctx.lo + j;
                        let c_low = lm.raw.read_u8(*edges_off + 4 * edge_idx + 3);
                        lm.v2_resolve_cnt(*cnt_ov_idx_off, *cnt_ov_val_off, *n_ov_cnt, edge_idx, c_low)
                    }
                },
            };
            if k != 0 {
                return word_term(cfg.lam, (k as f64 - lm.d) / (self.ctx.tot as f64) + back * pb, lp);
            }
        }
        if self.ctx.cv != NO_CLASS {
            if let (Some(c), Some(w)) = (&lm.classes, w) {
                let cw = c.cls(w as usize);
                if cw != NO_CLASS {
                    let pc = match &self.pc_row {
                        Some(r) => r[cw as usize],
                        None => c.pc(self.ctx.cv as usize, cw as usize),
                    };
                    return word_term(cfg.lam, back * ((1.0 - c.mu) * pb + c.mu * pc * c.emit(w as usize)), lp);
                }
            }
        }
        word_term(cfg.lam, back * pb, lp)
    }
}
