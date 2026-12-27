//! trigram.sjt3 / trigram-chat.sjt3 (`SJT30001` and `SJT30002`, docs/spec/models.md §3.4, docs/spec/decoder.md §3.4):
//! the per-profile trigram tables read beside bigram.sjlm.
//!
//! Supported little-endian formats (written by `tools/build_trigram.py`, read by `reference/proto/trigram.py` and here):
//! - `SJT30001` (v1):
//!   magic `SJT30001` | V u32 | D f64 | SHA-256 of the bigram model 32 | C u32 | E u32
//!   | key u64[C] (u * V + v, ascending) | total u64[C] | off u32[C+1] | next u32[E] | count u32[E]
//! - `SJT30002` (v2, TRIGRAM-SLIM-2A):
//!   88-byte header: magic `SJT30002` | V u32 (1..=2^24) | D f64 (0.75) | SHA-256 32 | C u32 | E u32
//!   | flags u32 (bit 0 = dense_u, bits 1..31 = 0) | U u32 | n_ov_tot u32 | n_ov_deg u32 | n_ov_cnt u32
//!   | n_hi_back u32 | reserved u32 (0)
//!   followed by packed sections: u index (sparse u_id[U]+u_off[U+1] or dense u_off[V+1]), v_u24[C],
//!   tot_low[C] + tot_ov_idx[n_ov_tot] + tot_ov_val:u64[n_ov_tot], blk_starts[C/64+1] + deg_low[C] + deg_ov,
//!   next_u24[E] + cnt_low[E] + cnt_ov, hi_idx[n_hi_back] + hi_back:f64[n_hi_back] (deg >= 16).
//!
//! Both formats are kept on disk (nothing is copied into heap arrays) and validated through a temporary read-only mapping (`TempMapped`),
//! then unmapped and read on demand through `BlockFile` + the shared 4 KiB `BlockCache` (docs/spec/decoder.md §3.5), or, speed first
//! (docs/spec/c-abi.md §5.6), validated on a whole-file mapping that is then kept as `BlockFile`'s mapped backing; in tests, a `Vec<u8>`. `parse_staged` checks all invariants the lookups rely on before unmapping; runtime reads fail closed if the file
//! is externally truncated. R2: errors carry no content.

use crate::lm::LmError;
use crate::storage::backing::{MappedBytes, StagedBytes};
use crate::storage::block_cache::Fence;
use std::sync::OnceLock;

const MAGIC_V1: &[u8; 8] = b"SJT30001";
const MAGIC_V2: &[u8; 8] = b"SJT30002";
const HEAD_V1: usize = 60;
const HEAD_V2: usize = 88;
const BLOCK_SIZE: usize = 64;
const HIGH_DEG_THR: u32 = 16;
const MAX_V_V2: usize = 1 << 24;
/// The discount (the format's constant): a table with any other D is refused, so the back-off sums stay exact.
const D: f64 = 0.75;
/// The floor (docs/spec/decoder.md §3.4 slice A2):
/// a stored context never gives a word less than this share of its P2, which caps the penalty for a word the context did not keep.
/// reference/proto/trigram.py has the same value (`TRI_FLOOR`); it is not in the table file.
const TRI_FLOOR: f64 = 0.5;

enum TriLayout {
    V1 {
        /// Section offsets into `raw`: key, total, off, next, count.
        at: [usize; 5],
    },
    V2 {
        dense_u: bool,
        u_len: usize,
        u_id: usize,
        u_off: usize,
        v_u24: usize,
        tot_low: usize,
        tot_ov_idx: usize,
        tot_ov_val: usize,
        n_ov_tot: usize,
        blk_starts: usize,
        deg_low: usize,
        deg_ov_idx: usize,
        deg_ov_val: usize,
        n_ov_deg: usize,
        nxt_u24: usize,
        cnt_low: usize,
        cnt_ov_idx: usize,
        cnt_ov_val: usize,
        n_ov_cnt: usize,
        hi_idx: usize,
        hi_back: usize,
        n_hi_back: usize,
    },
}

struct TriFences {
    u_id: Option<Fence>,
    v: Fence,
    tot_ov: Fence,
    deg_ov: Fence,
    nxt: Fence,
    cnt_ov: Fence,
    hi_idx: Fence,
}

impl TriFences {
    /// `None` for `SJT30001`, which no shipped table uses.
    fn new(r: &[u8], c: usize, layout: &TriLayout) -> Option<TriFences> {
        let &TriLayout::V2 {
            dense_u,
            u_len,
            u_id,
            v_u24,
            tot_ov_idx,
            n_ov_tot,
            deg_ov_idx,
            n_ov_deg,
            nxt_u24,
            cnt_low,
            cnt_ov_idx,
            n_ov_cnt,
            hi_idx,
            n_hi_back,
            ..
        } = layout
        else {
            return None;
        };
        let u24 = |at: usize, n: usize| Fence::new(at, 3, n, |i| read_u24_at(r, at + 3 * i));
        let u32 = |at: usize, n: usize| Fence::new(at, 4, n, |i| read_u32_at(r, at + 4 * i));
        Some(TriFences {
            u_id: (!dense_u).then(|| u32(u_id, u_len)),
            v: u24(v_u24, c),
            tot_ov: u32(tot_ov_idx, n_ov_tot),
            deg_ov: u32(deg_ov_idx, n_ov_deg),
            nxt: u24(nxt_u24, (cnt_low - nxt_u24) / 3),
            cnt_ov: u32(cnt_ov_idx, n_ov_cnt),
            hi_idx: u32(hi_idx, n_hi_back),
        })
    }
}

pub(crate) struct Tri {
    v: u64,
    d: f64,
    c: usize,
    raw: MappedBytes,
    layout: TriLayout,
    /// Built only for a table read through `BlockCache`.
    fences: Option<TriFences>,
    /// `+tri:<sha8 of the file>` (the summary-line tag), hashed on first use.
    tag: OnceLock<String>,
}

/// A stored context (u, v) with what the score needs from it: entry slice `[lo, hi)`, pre-prune total, and back-off weight.
#[derive(Clone, Copy)]
pub(crate) struct TriCtx {
    lo: usize,
    hi: usize,
    tot: f64,
    back: f64,
}

/// The contexts one decode (or one `total_score` pass) has looked up: (u, v) -> what `Tri::context` found. Not kept between calls.
#[derive(Default)]
pub(crate) struct TriMemo(pub(crate) std::collections::HashMap<(u32, u32), Option<TriCtx>>);

#[inline]
fn read_u24_at(r: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([r[p], r[p + 1], r[p + 2], 0])
}

#[inline]
fn read_u32_at(r: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([r[p], r[p + 1], r[p + 2], r[p + 3]])
}

#[inline]
fn read_u64_at(r: &[u8], p: usize) -> u64 {
    u64::from_le_bytes([r[p], r[p + 1], r[p + 2], r[p + 3], r[p + 4], r[p + 5], r[p + 6], r[p + 7]])
}

#[inline]
fn read_f64_at(r: &[u8], p: usize) -> f64 {
    f64::from_le_bytes([r[p], r[p + 1], r[p + 2], r[p + 3], r[p + 4], r[p + 5], r[p + 6], r[p + 7]])
}

impl Tri {
    /// `raw` is the whole file; `v` and `model_sha` (hex) are the bigram model it must be bound to.
    /// Validates every invariant on `&raw` before calling `raw.into_cached()` so the temporary mapping is dropped immediately.
    pub(crate) fn parse_staged(raw: StagedBytes, v: usize, model_sha: &str) -> Result<Tri, LmError> {
        let (v_u64, d, c, layout) = Self::parse_layout(&raw, v, model_sha)?;
        let fences = match &raw {
            StagedBytes::Staged { map, .. } => TriFences::new(map, c, &layout),
            _ => None,
        };
        Ok(Tri { v: v_u64, d, c, raw: raw.into_cached(), layout, fences, tag: OnceLock::new() })
    }

    fn parse_layout(r: &[u8], v: usize, model_sha: &str) -> Result<(u64, f64, usize, TriLayout), LmError> {
        let bad = LmError::TriTable;
        if r.len() < 8 {
            return Err(bad);
        }
        match &r[..8] {
            b if b == MAGIC_V1 => Self::parse_v1_layout(r, v, model_sha),
            b if b == MAGIC_V2 => Self::parse_v2_layout(r, v, model_sha),
            _ => Err(bad),
        }
    }

    fn parse_v1_layout(r: &[u8], v: usize, model_sha: &str) -> Result<(u64, f64, usize, TriLayout), LmError> {
        let bad = LmError::TriTable;
        let u32_at = |p: usize| r.get(p..p + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if r.len() < HEAD_V1 + 4 {
            return Err(bad);
        }
        let (vv, d) = (u32_at(8).ok_or(bad)? as usize, f64::from_le_bytes(r[12..20].try_into().map_err(|_| bad)?));
        let sha: String = r[20..52].iter().map(|b| format!("{b:02x}")).collect();
        let (c, e) = (u32_at(52).ok_or(bad)? as usize, u32_at(56).ok_or(bad)? as usize);
        if vv != v || sha != model_sha || d.to_bits() != D.to_bits() {
            return Err(bad);
        }
        let want = c
            .checked_mul(20)
            .and_then(|x| x.checked_add(e.checked_mul(8)?))
            .and_then(|x| x.checked_add(HEAD_V1 + 4))
            .ok_or(bad)?;
        if r.len() != want {
            return Err(bad);
        }
        let key = HEAD_V1;
        let tot = key + 8 * c;
        let off = tot + 8 * c;
        let nxt = off + 4 * (c + 1);
        let cnt = nxt + 4 * e;
        let vv = (v as u64).checked_mul(v as u64).ok_or(bad)?;
        let v1_key = |i: usize| read_u64_at(r, key + 8 * i);
        let v1_total = |i: usize| read_u64_at(r, tot + 8 * i);
        let v1_off = |i: usize| read_u32_at(r, off + 4 * i);
        let v1_next = |j: usize| read_u32_at(r, nxt + 4 * j);
        let v1_count = |j: usize| read_u32_at(r, cnt + 4 * j);
        if v1_off(0) != 0 || v1_off(c) as usize != e {
            return Err(bad);
        }
        for i in 0..c {
            let (lo, hi) = (v1_off(i) as usize, v1_off(i + 1) as usize);
            if (i > 0 && v1_key(i - 1) >= v1_key(i)) || v1_key(i) >= vv || v1_total(i) == 0 || lo > hi || hi > e {
                return Err(bad);
            }
            let mut sum = 0u64;
            for j in lo..hi {
                if v1_next(j) as usize >= v || (j > lo && v1_next(j - 1) >= v1_next(j)) {
                    return Err(bad);
                }
                sum = sum.checked_add(v1_count(j) as u64).ok_or(bad)?;
            }
            // The total is taken before pruning, so the kept counts cannot exceed it (a correct file always passes);
            // a larger sum would make the back-off weight negative.
            if sum > v1_total(i) {
                return Err(bad);
            }
        }
        Ok((v as u64, d, c, TriLayout::V1 { at: [key, tot, off, nxt, cnt] }))
    }

    fn parse_v2_layout(r: &[u8], v: usize, model_sha: &str) -> Result<(u64, f64, usize, TriLayout), LmError> {
        let bad = LmError::TriTable;
        if r.len() < HEAD_V2 {
            return Err(bad);
        }
        let vv = read_u32_at(r, 8) as usize;
        let d = read_f64_at(r, 12);
        let sha: String = r[20..52].iter().map(|b| format!("{b:02x}")).collect();
        let c = read_u32_at(r, 52) as usize;
        let e = read_u32_at(r, 56) as usize;
        let flags = read_u32_at(r, 60);
        let u_len = read_u32_at(r, 64) as usize;
        let n_ov_tot = read_u32_at(r, 68) as usize;
        let n_ov_deg = read_u32_at(r, 72) as usize;
        let n_ov_cnt = read_u32_at(r, 76) as usize;
        let n_hi_back = read_u32_at(r, 80) as usize;
        let reserved = read_u32_at(r, 84);

        if vv != v || v == 0 || v > MAX_V_V2 || sha != model_sha || d.to_bits() != D.to_bits() {
            return Err(bad);
        }
        let v_u64 = v as u64;
        if (c as u64) > v_u64 * v_u64 {
            return Err(bad);
        }
        if (flags & !1) != 0 || reserved != 0 {
            return Err(bad);
        }
        let dense_u = (flags & 1) != 0;
        if dense_u {
            if u_len != v {
                return Err(bad);
            }
        } else if u_len > v || u_len > c || (c == 0) != (u_len == 0) {
            return Err(bad);
        }
        if n_ov_tot > c || n_ov_deg > c || n_ov_cnt > e || n_hi_back > c {
            return Err(bad);
        }

        // Exact section offset computation with overflow checks.
        let b_blocks = c / BLOCK_SIZE + 1;
        let add = |acc: usize, n: usize, elem: usize| n.checked_mul(elem).and_then(|bytes| acc.checked_add(bytes));
        let mut p = HEAD_V2;
        let u_id = p;
        if !dense_u {
            p = add(p, u_len, 4).ok_or(bad)?;
        }
        let u_off = p;
        let u_off_len = u_len.checked_add(1).ok_or(bad)?;
        p = add(p, u_off_len, 4).ok_or(bad)?;
        let v_u24 = p;
        p = add(p, c, 3).ok_or(bad)?;
        let tot_low = p;
        p = p.checked_add(c).ok_or(bad)?;
        let tot_ov_idx = p;
        p = add(p, n_ov_tot, 4).ok_or(bad)?;
        let tot_ov_val = p;
        p = add(p, n_ov_tot, 8).ok_or(bad)?;
        let blk_starts = p;
        p = add(p, b_blocks, 4).ok_or(bad)?;
        let deg_low = p;
        p = p.checked_add(c).ok_or(bad)?;
        let deg_ov_idx = p;
        p = add(p, n_ov_deg, 4).ok_or(bad)?;
        let deg_ov_val = p;
        p = add(p, n_ov_deg, 4).ok_or(bad)?;
        let nxt_u24 = p;
        p = add(p, e, 3).ok_or(bad)?;
        let cnt_low = p;
        p = p.checked_add(e).ok_or(bad)?;
        let cnt_ov_idx = p;
        p = add(p, n_ov_cnt, 4).ok_or(bad)?;
        let cnt_ov_val = p;
        p = add(p, n_ov_cnt, 4).ok_or(bad)?;
        let hi_idx = p;
        p = add(p, n_hi_back, 4).ok_or(bad)?;
        let hi_back = p;
        p = add(p, n_hi_back, 8).ok_or(bad)?;
        if r.len() != p {
            return Err(bad);
        }

        // Validate u index (u_id, u_off) and v_u24 strictly ascending < V within each u range.
        if read_u32_at(r, u_off) != 0 || read_u32_at(r, u_off + 4 * u_len) as usize != c {
            return Err(bad);
        }
        let mut prev_u_id = 0u32;
        for row in 0..u_len {
            if !dense_u {
                let uid = read_u32_at(r, u_id + 4 * row);
                if uid as usize >= v || (row > 0 && prev_u_id >= uid) {
                    return Err(bad);
                }
                prev_u_id = uid;
            }
            let c_lo = read_u32_at(r, u_off + 4 * row) as usize;
            let c_hi = read_u32_at(r, u_off + 4 * (row + 1)) as usize;
            if dense_u {
                if c_lo > c_hi || c_hi > c {
                    return Err(bad);
                }
            } else if c_lo >= c_hi || c_hi > c {
                return Err(bad);
            }
            let mut prev_v = 0u32;
            for i in c_lo..c_hi {
                let vi = read_u24_at(r, v_u24 + 3 * i);
                if vi as usize >= v || (i > c_lo && prev_v >= vi) {
                    return Err(bad);
                }
                prev_v = vi;
            }
        }

        // Single-pass O(C + E) cursor validation over contexts, entries, overflows, blk_starts, and bit-exact hi_back.
        let mut p_tot = 0usize;
        let mut p_deg = 0usize;
        let mut p_cnt = 0usize;
        let mut p_hi = 0usize;
        let mut cur_e = 0usize;
        for i in 0..c {
            let tl = r[tot_low + i];
            if tl == 0 {
                return Err(bad);
            }
            let tot = if tl == 255 {
                if p_tot >= n_ov_tot || read_u32_at(r, tot_ov_idx + 4 * p_tot) as usize != i {
                    return Err(bad);
                }
                let val = read_u64_at(r, tot_ov_val + 8 * p_tot);
                if val < 255 {
                    return Err(bad);
                }
                p_tot += 1;
                val
            } else {
                tl as u64
            };

            let dl = r[deg_low + i];
            let deg = if dl == 255 {
                if p_deg >= n_ov_deg || read_u32_at(r, deg_ov_idx + 4 * p_deg) as usize != i {
                    return Err(bad);
                }
                let val = read_u32_at(r, deg_ov_val + 4 * p_deg);
                if val < 255 {
                    return Err(bad);
                }
                p_deg += 1;
                val
            } else {
                dl as u32
            };

            if i % BLOCK_SIZE == 0 && read_u32_at(r, blk_starts + 4 * (i / BLOCK_SIZE)) as usize != cur_e {
                return Err(bad);
            }
            let next_e = cur_e.checked_add(deg as usize).ok_or(bad)?;
            if next_e > e {
                return Err(bad);
            }

            let mut sum = 0u64;
            let mut kept = 0.0f64;
            let mut prev_w = 0u32;
            for j in cur_e..next_e {
                let w = read_u24_at(r, nxt_u24 + 3 * j);
                if w as usize >= v || (j > cur_e && prev_w >= w) {
                    return Err(bad);
                }
                prev_w = w;
                let cl = r[cnt_low + j];
                let cnt = if cl == 255 {
                    if p_cnt >= n_ov_cnt || read_u32_at(r, cnt_ov_idx + 4 * p_cnt) as usize != j {
                        return Err(bad);
                    }
                    let val = read_u32_at(r, cnt_ov_val + 4 * p_cnt);
                    if val < 255 {
                        return Err(bad);
                    }
                    p_cnt += 1;
                    val
                } else {
                    cl as u32
                };
                sum = sum.checked_add(cnt as u64).ok_or(bad)?;
                kept += cnt as f64 - d;
            }
            if sum > tot {
                return Err(bad);
            }
            if deg >= HIGH_DEG_THR {
                if p_hi >= n_hi_back || read_u32_at(r, hi_idx + 4 * p_hi) as usize != i {
                    return Err(bad);
                }
                let want_back = 1.0 - kept / (tot as f64);
                let got_back = read_f64_at(r, hi_back + 8 * p_hi);
                if got_back.to_bits() != want_back.to_bits() {
                    return Err(bad);
                }
                p_hi += 1;
            }
            cur_e = next_e;
        }
        if c.is_multiple_of(BLOCK_SIZE) && read_u32_at(r, blk_starts + 4 * (c / BLOCK_SIZE)) as usize != cur_e {
            return Err(bad);
        }
        if cur_e != e || p_tot != n_ov_tot || p_deg != n_ov_deg || p_cnt != n_ov_cnt || p_hi != n_hi_back {
            return Err(bad);
        }

        let layout = TriLayout::V2 {
            dense_u,
            u_len,
            u_id,
            u_off,
            v_u24,
            tot_low,
            tot_ov_idx,
            tot_ov_val,
            n_ov_tot,
            blk_starts,
            deg_low,
            deg_ov_idx,
            deg_ov_val,
            n_ov_deg,
            nxt_u24,
            cnt_low,
            cnt_ov_idx,
            cnt_ov_val,
            n_ov_cnt,
            hi_idx,
            hi_back,
            n_hi_back,
        };
        Ok((v_u64, d, c, layout))
    }

    #[inline]
    fn v1_at(&self) -> &[usize; 5] {
        match &self.layout {
            TriLayout::V1 { at } => at,
            TriLayout::V2 { .. } => unreachable!("v1_at called on SJT30002"),
        }
    }
    #[inline]
    fn v1_total(&self, i: usize) -> u64 {
        self.raw.read_u64_le(self.v1_at()[1] + 8 * i)
    }
    #[inline]
    fn v1_off(&self, i: usize) -> u32 {
        self.raw.read_u32_le(self.v1_at()[2] + 4 * i)
    }
    #[inline]
    fn v1_count(&self, j: usize) -> u32 {
        self.raw.read_u32_le(self.v1_at()[4] + 4 * j)
    }

    /// Whether the bytes are file-backed (`BlockFile` + `BlockCache`).
    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        self.raw.is_block_cached()
    }

    /// Whether the bytes are file-backed (what `Lm::load_opts` must give; the tests look at it).
    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        self.raw.is_mapped()
    }

    #[cfg(test)]
    pub(crate) fn whole_mapped(&self) -> Option<bool> {
        self.raw.whole_mapped()
    }

    /// Format version (`1` for `SJT30001`, `2` for `SJT30002`).
    #[cfg(test)]
    pub(crate) fn format_version(&self) -> u8 {
        match &self.layout {
            TriLayout::V1 { .. } => 1,
            TriLayout::V2 { .. } => 2,
        }
    }

    /// The tag `+tri:<sha8 of the file>` (same text as reference/proto/lm_eval.py), computed by streaming the file without polluting `BlockCache`.
    pub(crate) fn tag(&self) -> &str {
        self.tag.get_or_init(|| {
            let sha = self.raw.stream_sha256_hex();
            format!("+tri:{}", &sha[..8])
        })
    }

    /// The context (u, v) if it is stored. Back-off weight as reference/proto/trigram.py `back`: 1 - sum over the kept entries (c - D) / total,
    /// summed in file order (counts are integers and D is 3/4, so the sum is exact whatever the order and equals numpy's).
    pub(crate) fn context(&self, u: u32, v: u32) -> Option<TriCtx> {
        if u as u64 >= self.v || v as u64 >= self.v {
            return None;
        }
        match &self.layout {
            TriLayout::V1 { at } => {
                let k = u as u64 * self.v + v as u64;
                let mid = self.raw.binary_search_u64_le(at[0], self.c, k).ok()?;
                let e_lo = self.v1_off(mid) as usize;
                let e_hi = self.v1_off(mid + 1) as usize;
                let mut kept = 0.0f64;
                let mut cur = e_lo;
                let mut buf = [0u8; 256];
                while cur < e_hi {
                    let take = (e_hi - cur).min(64);
                    self.raw.read_exact_at(at[4] + 4 * cur, &mut buf[..4 * take]);
                    for chunk in buf[..4 * take].chunks_exact(4) {
                        let cnt = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        kept += cnt as f64 - self.d;
                    }
                    cur += take;
                }
                let tot = self.v1_total(mid) as f64;
                Some(TriCtx { lo: e_lo, hi: e_hi, tot, back: 1.0 - kept / tot })
            }
            TriLayout::V2 {
                dense_u,
                u_len,
                u_id,
                u_off,
                v_u24,
                tot_low,
                tot_ov_idx,
                tot_ov_val,
                n_ov_tot,
                blk_starts,
                deg_low,
                deg_ov_idx,
                deg_ov_val,
                n_ov_deg,
                cnt_low,
                cnt_ov_idx,
                cnt_ov_val,
                n_ov_cnt,
                hi_idx,
                hi_back,
                n_hi_back,
                ..
            } => {
                let fences = self.fences.as_ref();
                let row = if *dense_u {
                    u as usize
                } else {
                    self.raw.find_u32(*u_id, 0..*u_len, u, fences.and_then(|f| f.u_id.as_ref()))?
                };
                let c_lo = self.raw.read_u32_le(*u_off + 4 * row) as usize;
                let c_hi = self.raw.read_u32_le(*u_off + 4 * (row + 1)) as usize;
                let idx = self.raw.find_u24(*v_u24, c_lo..c_hi, v, fences.map(|f| &f.v))?;

                let blk = idx / BLOCK_SIZE;
                let blk_base = blk * BLOCK_SIZE;
                let mut e_lo = self.raw.read_u32_le(*blk_starts + 4 * blk) as usize;
                let run_len = idx - blk_base + 1;
                let mut dls = [0u8; BLOCK_SIZE];
                self.raw.read_exact_at(*deg_low + blk_base, &mut dls[..run_len]);
                let read_deg = |ci: usize, dl: u8| -> usize {
                    if dl < 255 {
                        dl as usize
                    } else {
                        let pos =
                            self.raw.find_u32(*deg_ov_idx, 0..*n_ov_deg, ci as u32, fences.map(|f| &f.deg_ov)).unwrap();
                        self.raw.read_u32_le(*deg_ov_val + 4 * pos) as usize
                    }
                };
                for (offset, &dl) in dls[..run_len - 1].iter().enumerate() {
                    e_lo += read_deg(blk_base + offset, dl);
                }
                let deg = read_deg(idx, dls[run_len - 1]);
                let e_hi = e_lo + deg;

                let tl = self.raw.read_u8(*tot_low + idx);
                let tot = if tl < 255 {
                    tl as f64
                } else {
                    let pos =
                        self.raw.find_u32(*tot_ov_idx, 0..*n_ov_tot, idx as u32, fences.map(|f| &f.tot_ov)).unwrap();
                    self.raw.read_u64_le(*tot_ov_val + 8 * pos) as f64
                };

                let back = if deg >= HIGH_DEG_THR as usize {
                    let pos = self.raw.find_u32(*hi_idx, 0..*n_hi_back, idx as u32, fences.map(|f| &f.hi_idx)).unwrap();
                    self.raw.read_f64_le(*hi_back + 8 * pos)
                } else {
                    let mut cls = [0u8; HIGH_DEG_THR as usize];
                    self.raw.read_exact_at(*cnt_low + e_lo, &mut cls[..deg]);
                    let mut kept = 0.0f64;
                    for (offset, &cl) in cls[..deg].iter().enumerate() {
                        let cnt = if cl < 255 {
                            cl as u32
                        } else {
                            let j = e_lo + offset;
                            let pos = self
                                .raw
                                .find_u32(*cnt_ov_idx, 0..*n_ov_cnt, j as u32, fences.map(|f| &f.cnt_ov))
                                .unwrap();
                            self.raw.read_u32_le(*cnt_ov_val + 4 * pos)
                        };
                        kept += cnt as f64 - self.d;
                    }
                    1.0 - kept / tot
                };
                Some(TriCtx { lo: e_lo, hi: e_hi, tot, back })
            }
        }
    }

    /// P3(w | u, v) given P2 = `p2` (reference/proto/trigram.py `prob`): an entry adds `(c - D) / total`, and every word gets `back * P2`; the result
    /// is never below `TRI_FLOOR * p2`.
    pub(crate) fn prob(&self, ctx: TriCtx, w: Option<u32>, p2: f64) -> f64 {
        let found = w.and_then(|w| match &self.layout {
            TriLayout::V1 { at } => self
                .raw
                .binary_search_u32_le(at[3] + 4 * ctx.lo, ctx.hi - ctx.lo, w)
                .ok()
                .map(|rel| self.v1_count(ctx.lo + rel)),
            TriLayout::V2 { nxt_u24, cnt_low, cnt_ov_idx, cnt_ov_val, n_ov_cnt, .. } => {
                let fences = self.fences.as_ref();
                let mid = self.raw.find_u24(*nxt_u24, ctx.lo..ctx.hi, w, fences.map(|f| &f.nxt))?;
                let cl = self.raw.read_u8(*cnt_low + mid);
                let cnt = if cl < 255 {
                    cl as u32
                } else {
                    let pos =
                        self.raw.find_u32(*cnt_ov_idx, 0..*n_ov_cnt, mid as u32, fences.map(|f| &f.cnt_ov)).unwrap();
                    self.raw.read_u32_le(*cnt_ov_val + 4 * pos)
                };
                Some(cnt)
            }
        });
        let p3 = match found.filter(|&k| k != 0) {
            Some(k) => (k as f64 - self.d) / ctx.tot + ctx.back * p2,
            None => ctx.back * p2,
        };
        p3.max(TRI_FLOOR * p2)
    }
}

/// Test helper: encode a `SJT30002` byte image from `(u, v)` contexts sorted by `(u, v)`.
#[cfg(test)]
pub(crate) fn encode_v2_test(
    v: u32,
    d: f64,
    model_sha: [u8; 32],
    rows: &[((u32, u32), u64, &[(u32, u32)])],
    force_dense_u: Option<bool>,
) -> Vec<u8> {
    let c = rows.len();
    let e: usize = rows.iter().map(|(_, _, es)| es.len()).sum();
    let mut uniq_u: Vec<u32> = Vec::new();
    let mut sparse_u_off: Vec<u32> = Vec::new();
    for (i, ((u, _), _, _)) in rows.iter().enumerate() {
        if uniq_u.last() != Some(u) {
            uniq_u.push(*u);
            sparse_u_off.push(i as u32);
        }
    }
    sparse_u_off.push(c as u32);
    let u_cnt = uniq_u.len();
    let dense_u = force_dense_u.unwrap_or_else(|| 4 * (v as usize + 1) <= 8 * u_cnt + 4);
    let u_len = if dense_u { v as usize } else { u_cnt };

    let mut tot_low = Vec::with_capacity(c);
    let mut tot_ov_idx = Vec::new();
    let mut tot_ov_val = Vec::new();
    let mut deg_low = Vec::with_capacity(c);
    let mut deg_ov_idx = Vec::new();
    let mut deg_ov_val = Vec::new();
    let mut blk_starts = Vec::with_capacity(c / BLOCK_SIZE + 1);
    let mut nxt_u24 = Vec::with_capacity(3 * e);
    let mut cnt_low = Vec::with_capacity(e);
    let mut cnt_ov_idx = Vec::new();
    let mut cnt_ov_val = Vec::new();
    let mut hi_idx = Vec::new();
    let mut hi_back = Vec::new();
    let mut v_u24 = Vec::with_capacity(3 * c);

    let mut cur_e = 0usize;
    for (i, &((_, vv), tot, es)) in rows.iter().enumerate() {
        v_u24.extend_from_slice(&vv.to_le_bytes()[..3]);
        if tot < 255 {
            tot_low.push(tot as u8);
        } else {
            tot_low.push(255);
            tot_ov_idx.push(i as u32);
            tot_ov_val.push(tot);
        }
        if i % BLOCK_SIZE == 0 {
            blk_starts.push(cur_e as u32);
        }
        let deg = es.len() as u32;
        if deg < 255 {
            deg_low.push(deg as u8);
        } else {
            deg_low.push(255);
            deg_ov_idx.push(i as u32);
            deg_ov_val.push(deg);
        }
        let mut kept = 0.0f64;
        for (offset, &(w, cnt)) in es.iter().enumerate() {
            let j = cur_e + offset;
            nxt_u24.extend_from_slice(&w.to_le_bytes()[..3]);
            if cnt < 255 {
                cnt_low.push(cnt as u8);
            } else {
                cnt_low.push(255);
                cnt_ov_idx.push(j as u32);
                cnt_ov_val.push(cnt);
            }
            kept += cnt as f64 - d;
        }
        if deg >= HIGH_DEG_THR {
            hi_idx.push(i as u32);
            hi_back.push(1.0 - kept / (tot as f64));
        }
        cur_e += es.len();
    }
    if c.is_multiple_of(BLOCK_SIZE) {
        blk_starts.push(cur_e as u32);
    }

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC_V2);
    out.extend_from_slice(&v.to_le_bytes());
    out.extend_from_slice(&d.to_le_bytes());
    out.extend_from_slice(&model_sha);
    out.extend_from_slice(&(c as u32).to_le_bytes());
    out.extend_from_slice(&(e as u32).to_le_bytes());
    out.extend_from_slice(&(if dense_u { 1u32 } else { 0u32 }).to_le_bytes());
    out.extend_from_slice(&(u_len as u32).to_le_bytes());
    out.extend_from_slice(&(tot_ov_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&(deg_ov_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cnt_ov_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hi_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    debug_assert_eq!(out.len(), HEAD_V2);

    if dense_u {
        let mut counts = vec![0u32; v as usize];
        for ((u, _), _, _) in rows {
            counts[*u as usize] += 1;
        }
        let mut acc = 0u32;
        out.extend_from_slice(&0u32.to_le_bytes());
        for cnt in counts {
            acc += cnt;
            out.extend_from_slice(&acc.to_le_bytes());
        }
    } else {
        for u in &uniq_u {
            out.extend_from_slice(&u.to_le_bytes());
        }
        for o in &sparse_u_off {
            out.extend_from_slice(&o.to_le_bytes());
        }
    }
    out.extend_from_slice(&v_u24);
    out.extend_from_slice(&tot_low);
    for idx in &tot_ov_idx {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    for val in &tot_ov_val {
        out.extend_from_slice(&val.to_le_bytes());
    }
    for b in &blk_starts {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.extend_from_slice(&deg_low);
    for idx in &deg_ov_idx {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    for val in &deg_ov_val {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out.extend_from_slice(&nxt_u24);
    out.extend_from_slice(&cnt_low);
    for idx in &cnt_ov_idx {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    for val in &cnt_ov_val {
        out.extend_from_slice(&val.to_le_bytes());
    }
    for idx in &hi_idx {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    for val in &hi_back {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}
