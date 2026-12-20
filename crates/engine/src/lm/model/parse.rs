use super::{IdxTab, Lm, LmLayout, TriSlot, HEADER_V2_LEN, HI_BACK_MIN_DEG, MAGIC_V1, MAGIC_V2, MAX_VOCAB_V2};
use crate::lm::{le_f64, le_u32, le_u64, LmError};
use crate::lmidx::{self, LmIdxError};
use crate::storage::backing::StagedBytes;
use crate::storage::sha256::{sha256, sha256_hex};
use std::sync::Arc;

pub(super) struct Rd<'a>(pub(super) &'a [u8]);

impl<'a> Rd<'a> {
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], LmError> {
        if n > self.0.len() {
            return Err(LmError::Format);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    pub(super) fn arr<const K: usize>(&mut self) -> Result<[u8; K], LmError> {
        self.take(K)?.try_into().map_err(|_| LmError::Format)
    }
    pub(super) fn u16(&mut self) -> Result<u16, LmError> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    pub(super) fn u32(&mut self) -> Result<u32, LmError> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    pub(super) fn u64(&mut self) -> Result<u64, LmError> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    pub(super) fn f64(&mut self) -> Result<f64, LmError> {
        Ok(f64::from_le_bytes(self.arr()?))
    }
}

impl Lm {
    /// Format in tools/build_lm.py. Beyond magic, sizes and trailing bytes, the invariants the lookups
    /// rely on (sorted vocab and entries, offsets in range, ids below V) are checked so no index can panic.
    pub fn parse(bytes: &[u8]) -> Result<Lm, LmError> {
        Lm::parse_staged(StagedBytes::Mem(bytes.to_vec()))
    }

    pub(super) fn parse_staged(raw: StagedBytes) -> Result<Lm, LmError> {
        Lm::parse_staged_idx(raw, None)
    }

    /// The model `model` with the index image `idx` (tests: the checks of `parse_staged_idx` without files).
    #[cfg(test)]
    pub(crate) fn parse_indexed(model: &[u8], idx: &[u8]) -> Result<Lm, LmError> {
        Lm::parse_staged_idx(StagedBytes::Mem(model.to_vec()), Some(StagedBytes::Mem(idx.to_vec())))
    }

    /// `parse_staged`, with the word offsets and the back-off weights read from the index bytes `idx` (docs/spec/models.md §2.4) when given,
    /// instead of built. The walk is the same either way: every word's record and every context's entries are read and checked, and the
    /// offset or weight computed for each is pushed (no `idx`) or compared with the file's (`idx`). The order of the file's checks, each
    /// its own `LmIdxError`: (1) with the model's header read and its SHA-256 taken, the file's magic, version, model hash, V and the
    /// word-offset section's place and length (`lmidx::check_head`); (2) each of the V + 1 offsets, all of them before a word is read
    /// through the table; (3) with the model's context count read, C and the back-off section's place, length and padding, and the file's
    /// end (`lmidx::check_back`); (4) each weight, by its bits. All validation and hashing run over `TempMapped` before `raw.into_cached()` and
    /// `idx.into_cached()` unmap the temporary mappings and hand the open handles to `BlockFile`.
    pub(super) fn parse_staged_idx(raw: StagedBytes, idx: Option<StagedBytes>) -> Result<Lm, LmError> {
        if raw.starts_with(MAGIC_V2) {
            if idx.is_some() {
                return Err(LmError::Index(LmIdxError::UnsupportedModel));
            }
            return Lm::parse_staged_v2(raw);
        }
        let total_len = raw.len();
        let (
            v,
            n,
            eos_total,
            d,
            built_voff,
            voff_at,
            uni_off,
            ctx_id_off,
            ctx_tot_off,
            off_off,
            c,
            nxt_off,
            cnt_off,
            e,
            built_back,
            back_at,
            sha,
        ) = {
            let b: &[u8] = &raw;
            let idx_b: Option<&[u8]> = idx.as_deref();
            let mut r = Rd(b);
            if r.take(8)? != MAGIC_V1 {
                return Err(LmError::Format);
            }
            let v = r.u32()? as usize;
            let (n, eos_total, d) = (r.u64()?, r.u64()?, r.f64()?);
            if v < 2 || n == 0 || !d.is_finite() {
                return Err(LmError::Format);
            }
            let v1 = v.checked_add(1).ok_or(LmError::Format)?;
            if v.checked_mul(10).is_none_or(|min| min > r.0.len()) {
                return Err(LmError::Format);
            }
            // The model's SHA-256: taken before the file's first check when there is an index (so a file of another model is named as that), at the end otherwise.
            let mut sha_bytes = None;
            let voff_at = match idx_b {
                Some(x) => {
                    let h = sha256(b);
                    let at = lmidx::check_head(x, &h, v).map_err(LmError::Index)?;
                    sha_bytes = Some(h);
                    Some(at)
                }
                None => None,
            };
            let mut built_voff = Vec::with_capacity(if idx_b.is_some() { 0 } else { v1 });
            // Offset `i` is `pos`: pushed, or compared with the file's.
            let mut offset = |i: usize, pos: usize| -> Result<(), LmError> {
                let pos = u32::try_from(pos).map_err(|_| LmError::Format)?;
                match (idx_b, voff_at) {
                    (Some(x), Some(at)) if crate::le32(x, at + 4 * i) != pos => {
                        return Err(LmError::Index(LmIdxError::Voff))
                    }
                    (Some(_), Some(_)) => {}
                    _ => built_voff.push(pos),
                }
                Ok(())
            };
            for i in 0..v {
                offset(i, total_len - r.0.len())?;
                let len = r.u16()? as usize;
                let w = r.take(len)?;
                std::str::from_utf8(w).map_err(|_| LmError::Format)?;
            }
            let uni_off = total_len - r.0.len();
            offset(v, uni_off)?;
            // All V + 1 offsets are the model's own from here on, whichever table holds them: `word` reads through it.
            let voff_at_i = |i: usize| match (idx_b, voff_at) {
                (Some(x), Some(at)) => crate::le32(x, at + 4 * i),
                _ => built_voff[i],
            };
            let word = |i: usize| &b[voff_at_i(i) as usize + 2..voff_at_i(i + 1) as usize];
            if word(0) != b"<s>" || word(1) != b"</s>" || (3..v).any(|i| word(i - 1) >= word(i)) {
                return Err(LmError::Format);
            }
            r.take(v.checked_mul(8).ok_or(LmError::Format)?)?;
            let c = r.u32()? as usize;
            let back_at = match idx_b {
                Some(x) => Some(lmidx::check_back(x, v, c).map_err(LmError::Index)?),
                None => None,
            };
            let ctx_id_off = total_len - r.0.len();
            r.take(c.checked_mul(4).ok_or(LmError::Format)?)?;
            let ctx_tot_off = total_len - r.0.len();
            r.take(c.checked_mul(8).ok_or(LmError::Format)?)?;
            let off_off = total_len - r.0.len();
            let c1 = c.checked_add(1).ok_or(LmError::Format)?;
            r.take(c1.checked_mul(4).ok_or(LmError::Format)?)?;
            let e = r.u32()? as usize;
            let nxt_off = total_len - r.0.len();
            r.take(e.checked_mul(4).ok_or(LmError::Format)?)?;
            let cnt_off = total_len - r.0.len();
            r.take(e.checked_mul(4).ok_or(LmError::Format)?)?;
            if !r.0.is_empty() {
                return Err(LmError::Format);
            }
            let vmax = v as u32;
            let off_at = |i: usize| le_u32(b, off_off + 4 * i);
            let ctx_id_at = |i: usize| le_u32(b, ctx_id_off + 4 * i);
            let ctx_tot_at = |i: usize| le_u64(b, ctx_tot_off + 8 * i);
            let nxt_at = |j: usize| le_u32(b, nxt_off + 4 * j);
            let cnt_at = |j: usize| le_u32(b, cnt_off + 4 * j);
            if off_at(0) != 0 || off_at(c) as usize != e {
                return Err(LmError::Format);
            }
            let mut built_back = Vec::with_capacity(if back_at.is_some() { 0 } else { c });
            for i in 0..c {
                let cid = ctx_id_at(i);
                let tot = ctx_tot_at(i);
                let lo = off_at(i) as usize;
                let hi = off_at(i + 1) as usize;
                if cid >= vmax || (i > 0 && ctx_id_at(i - 1) >= cid) || tot == 0 || lo > hi || hi > e {
                    return Err(LmError::Format);
                }
                // back(v): sum (count - D) in file order, then divide once.
                let mut kept_sum = 0.0f64;
                for j in lo..hi {
                    let w = nxt_at(j);
                    if w >= vmax || (j > lo && nxt_at(j - 1) >= w) {
                        return Err(LmError::Format);
                    }
                    kept_sum += cnt_at(j) as f64 - d;
                }
                let back = 1.0 - kept_sum / (tot as f64);
                match (idx_b, back_at) {
                    // By the bits: the weight a lookup reads is the one this parse computes, on every platform that builds and reads the file.
                    (Some(x), Some(at)) if crate::le64(x, at + 8 * i) != back.to_bits() => {
                        return Err(LmError::Index(LmIdxError::CtxBack))
                    }
                    (Some(_), Some(_)) => {}
                    _ => built_back.push(back),
                }
            }
            let sha = match sha_bytes {
                Some(h) => h.iter().map(|byte| format!("{byte:02x}")).collect(),
                None => sha256_hex(b),
            };
            (
                v,
                n,
                eos_total,
                d,
                built_voff,
                voff_at,
                uni_off,
                ctx_id_off,
                ctx_tot_off,
                off_off,
                c,
                nxt_off,
                cnt_off,
                e,
                built_back,
                back_at,
                sha,
            )
        };
        let cached_idx = idx.map(|x| Arc::new(x.into_cached()));
        let voff = match (&cached_idx, voff_at) {
            (Some(img), Some(off)) => IdxTab::Mapped { img: img.clone(), off },
            _ => IdxTab::Heap(built_voff),
        };
        let ctx_back = match (cached_idx, back_at) {
            (Some(img), Some(off)) => IdxTab::Mapped { img, off },
            _ => IdxTab::Heap(built_back),
        };
        Ok(Lm {
            raw: raw.into_cached(),
            n,
            d,
            p_eos: eos_total as f64 / n as f64,
            v,
            c,
            e,
            layout: LmLayout::V1 { voff, uni_off, ctx_id_off, ctx_tot_off, off_off, nxt_off, cnt_off, ctx_back },
            classes: None,
            sha,
            kn: None,
            tri_formal: TriSlot::Loaded(None),
            tri_chat: TriSlot::Loaded(None),
        })
    }

    /// Strict zero-allocation parser and validator for Dense `SJLM0002` v2.0 (docs/spec/models.md §3.1).
    /// Validates the 96-byte header, exact EOF length via checked arithmetic, vocabulary, unigram, dense contexts,
    /// packed 4-byte edges, overflow tables, and bit-exact `hi_back` (`deg >= 16`) on `&TempMapped` before hashing
    /// and switching to `BlockFile` + 4 KiB `BlockCache`.
    fn parse_staged_v2(raw: StagedBytes) -> Result<Lm, LmError> {
        let (v, c, e_total, n, eos_total, d, layout, sha) = {
            let b: &[u8] = &raw;
            if b.len() < HEADER_V2_LEN || &b[..8] != MAGIC_V2 {
                return Err(LmError::Format);
            }
            let v_u32 = le_u32(b, 8);
            let c_u32 = le_u32(b, 12);
            let e_u32 = le_u32(b, 16);
            let flags = le_u32(b, 20);
            let n = le_u64(b, 24);
            let eos_total = le_u64(b, 32);
            let d = le_f64(b, 40);
            let vocab_bytes_u32 = le_u32(b, 48);
            let n_ov_uni_u32 = le_u32(b, 52);
            let n_ov_tot_u32 = le_u32(b, 56);
            let n_ov_cnt_u32 = le_u32(b, 60);
            let n_hi_back_u32 = le_u32(b, 64);
            if flags != 0 || b[68..96].iter().any(|&x| x != 0) {
                return Err(LmError::Format);
            }
            if v_u32 < 2 || (v_u32 as usize) > MAX_VOCAB_V2 {
                return Err(LmError::Format);
            }
            if c_u32 > v_u32
                || n_ov_uni_u32 > v_u32
                || n_ov_tot_u32 > c_u32
                || n_ov_cnt_u32 > e_u32
                || n_hi_back_u32 > c_u32
            {
                return Err(LmError::Format);
            }
            if n == 0 || !d.is_finite() || d <= 0.0 {
                return Err(LmError::Format);
            }

            // SEC-SJLM2-06: compute exact expected file length in O(1) with checked arithmetic before scanning body or hashing.
            let add_sec = |acc: u64, count: u64, elem: u64| -> Result<u64, LmError> {
                count.checked_mul(elem).and_then(|bytes| acc.checked_add(bytes)).ok_or(LmError::Format)
            };
            let v64 = v_u32 as u64;
            let e64 = e_u32 as u64;
            let vocab_bytes64 = vocab_bytes_u32 as u64;
            let n_ov_uni64 = n_ov_uni_u32 as u64;
            let n_ov_tot64 = n_ov_tot_u32 as u64;
            let n_ov_cnt64 = n_ov_cnt_u32 as u64;
            let n_hi_back64 = n_hi_back_u32 as u64;

            let mut p = HEADER_V2_LEN as u64;
            let voff_off64 = p;
            p = add_sec(p, v64.checked_add(1).ok_or(LmError::Format)?, 4)?;
            let vocab_off64 = p;
            p = add_sec(p, vocab_bytes64, 1)?;
            let uni_low_off64 = p;
            p = add_sec(p, v64, 1)?;
            let uni_ov_idx_off64 = p;
            p = add_sec(p, n_ov_uni64, 4)?;
            let uni_ov_val_off64 = p;
            p = add_sec(p, n_ov_uni64, 8)?;
            let ctx_off_off64 = p;
            p = add_sec(p, v64.checked_add(1).ok_or(LmError::Format)?, 4)?;
            let tot_low_off64 = p;
            p = add_sec(p, v64, 1)?;
            let tot_ov_idx_off64 = p;
            p = add_sec(p, n_ov_tot64, 4)?;
            let tot_ov_val_off64 = p;
            p = add_sec(p, n_ov_tot64, 8)?;
            let edges_off64 = p;
            p = add_sec(p, e64, 4)?;
            let cnt_ov_idx_off64 = p;
            p = add_sec(p, n_ov_cnt64, 4)?;
            let cnt_ov_val_off64 = p;
            p = add_sec(p, n_ov_cnt64, 4)?;
            let hi_idx_off64 = p;
            p = add_sec(p, n_hi_back64, 4)?;
            let hi_back_off64 = p;
            p = add_sec(p, n_hi_back64, 8)?;

            if p != b.len() as u64 {
                return Err(LmError::Format);
            }
            let to_usize = |x: u64| usize::try_from(x).map_err(|_| LmError::Format);
            let v = to_usize(v64)?;
            let c = to_usize(c_u32 as u64)?;
            let e_total = to_usize(e64)?;
            let vocab_bytes = to_usize(vocab_bytes64)?;
            let n_ov_uni = to_usize(n_ov_uni64)?;
            let n_ov_tot = to_usize(n_ov_tot64)?;
            let n_ov_cnt = to_usize(n_ov_cnt64)?;
            let n_hi_back = to_usize(n_hi_back64)?;
            let voff_off = to_usize(voff_off64)?;
            let vocab_off = to_usize(vocab_off64)?;
            let uni_low_off = to_usize(uni_low_off64)?;
            let uni_ov_idx_off = to_usize(uni_ov_idx_off64)?;
            let uni_ov_val_off = to_usize(uni_ov_val_off64)?;
            let ctx_off_off = to_usize(ctx_off_off64)?;
            let tot_low_off = to_usize(tot_low_off64)?;
            let tot_ov_idx_off = to_usize(tot_ov_idx_off64)?;
            let tot_ov_val_off = to_usize(tot_ov_val_off64)?;
            let edges_off = to_usize(edges_off64)?;
            let cnt_ov_idx_off = to_usize(cnt_ov_idx_off64)?;
            let cnt_ov_val_off = to_usize(cnt_ov_val_off64)?;
            let hi_idx_off = to_usize(hi_idx_off64)?;
            let hi_back_off = to_usize(hi_back_off64)?;

            // 1. Vocabulary: voff[0] == 0, voff[V] == vocab_bytes, monotonic bounds before slicing, UTF-8, sentinels, strict order.
            if le_u32(b, voff_off) != 0 || le_u32(b, voff_off + 4 * v) as usize != vocab_bytes {
                return Err(LmError::Format);
            }
            let mut prev_word: Option<&[u8]> = None;
            for i in 0..v {
                let s = le_u32(b, voff_off + 4 * i) as usize;
                let e = le_u32(b, voff_off + 4 * (i + 1)) as usize;
                // SEC-SJLM2-01: bounds check before slicing vocab_data.
                if s > e || e > vocab_bytes {
                    return Err(LmError::Format);
                }
                let wb = &b[vocab_off + s..vocab_off + e];
                std::str::from_utf8(wb).map_err(|_| LmError::Format)?;
                match i {
                    0 => {
                        if wb != b"<s>" {
                            return Err(LmError::Format);
                        }
                    }
                    1 => {
                        if wb != b"</s>" {
                            return Err(LmError::Format);
                        }
                    }
                    _ => {
                        // SEC-SJLM2-09: reject duplicate sentinel tokens in vocab[2..].
                        if wb == b"<s>" || wb == b"</s>" {
                            return Err(LmError::Format);
                        }
                        if let Some(prev) = prev_word {
                            if wb <= prev {
                                return Err(LmError::Format);
                            }
                        }
                        prev_word = Some(wb);
                    }
                }
            }

            // 2. Unigram: uni_low[0..2] == 0, exact 1:1 cursor match with uni_ov_idx / uni_ov_val >= 255.
            if b[uni_low_off] != 0 || b[uni_low_off + 1] != 0 {
                return Err(LmError::Format);
            }
            let mut p_uni = 0usize;
            for v_id in 0..v {
                if b[uni_low_off + v_id] == 255 {
                    if p_uni >= n_ov_uni || le_u32(b, uni_ov_idx_off + 4 * p_uni) as usize != v_id {
                        return Err(LmError::Format);
                    }
                    if le_u64(b, uni_ov_val_off + 8 * p_uni) < 255 {
                        return Err(LmError::Format);
                    }
                    p_uni += 1;
                }
            }
            if p_uni != n_ov_uni {
                return Err(LmError::Format);
            }

            // 3. Dense contexts, 4-byte packed edges, overflow tables, and bit-exact hi_back (deg >= 16).
            if le_u32(b, ctx_off_off) != 0 || le_u32(b, ctx_off_off + 4 * v) as usize != e_total {
                return Err(LmError::Format);
            }
            if le_u32(b, ctx_off_off + 4) != le_u32(b, ctx_off_off + 8) {
                return Err(LmError::Format);
            }
            let mut seen_c = 0usize;
            let mut p_tot = 0usize;
            let mut p_cnt = 0usize;
            let mut p_hi = 0usize;
            for v_id in 0..v {
                let lo = le_u32(b, ctx_off_off + 4 * v_id) as usize;
                let hi = le_u32(b, ctx_off_off + 4 * (v_id + 1)) as usize;
                // SEC-SJLM2-01: bounds check before indexing edges.
                if lo > hi || hi > e_total {
                    return Err(LmError::Format);
                }
                let deg = hi - lo;
                let tl = b[tot_low_off + v_id];
                if deg == 0 {
                    if tl != 0 {
                        return Err(LmError::Format);
                    }
                    continue;
                }
                seen_c += 1;
                if tl == 0 {
                    return Err(LmError::Format);
                }
                let tot = if tl == 255 {
                    if p_tot >= n_ov_tot || le_u32(b, tot_ov_idx_off + 4 * p_tot) as usize != v_id {
                        return Err(LmError::Format);
                    }
                    let val = le_u64(b, tot_ov_val_off + 8 * p_tot);
                    if val < 255 {
                        return Err(LmError::Format);
                    }
                    p_tot += 1;
                    val
                } else {
                    tl as u64
                };

                let mut prev_w = 0u32;
                let mut cnt_sum = 0u64;
                let mut kept_sum = 0.0f64;
                for e_idx in lo..hi {
                    let packed = le_u32(b, edges_off + 4 * e_idx);
                    let w_id = packed & 0x00FF_FFFF;
                    let c_low = (packed >> 24) as u8;
                    if w_id as usize >= v || (e_idx > lo && w_id <= prev_w) || c_low == 0 {
                        return Err(LmError::Format);
                    }
                    prev_w = w_id;
                    let cnt = if c_low == 255 {
                        if p_cnt >= n_ov_cnt || le_u32(b, cnt_ov_idx_off + 4 * p_cnt) as usize != e_idx {
                            return Err(LmError::Format);
                        }
                        let val = le_u32(b, cnt_ov_val_off + 4 * p_cnt);
                        if val < 255 {
                            return Err(LmError::Format);
                        }
                        p_cnt += 1;
                        val
                    } else {
                        c_low as u32
                    };
                    // SEC-SJLM2-04: checked_add on cnt_sum and strict left-to-right non-FMA summation.
                    cnt_sum = cnt_sum.checked_add(cnt as u64).ok_or(LmError::Format)?;
                    kept_sum += (cnt as f64) - d;
                }
                if cnt_sum > tot {
                    return Err(LmError::Format);
                }
                let back = 1.0 - kept_sum / (tot as f64);
                // SEC-SJLM2-04: require finite backoff for every non-empty context (deg < 16 and deg >= 16).
                if !back.is_finite() {
                    return Err(LmError::Format);
                }
                if deg >= HI_BACK_MIN_DEG {
                    if p_hi >= n_hi_back || le_u32(b, hi_idx_off + 4 * p_hi) as usize != v_id {
                        return Err(LmError::Format);
                    }
                    let got_back = le_f64(b, hi_back_off + 8 * p_hi);
                    if got_back.to_bits() != back.to_bits() {
                        return Err(LmError::Format);
                    }
                    p_hi += 1;
                }
            }
            if seen_c != c || p_tot != n_ov_tot || p_cnt != n_ov_cnt || p_hi != n_hi_back {
                return Err(LmError::Format);
            }

            // SEC-SJLM2-06: compute SHA-256 only after all validations pass.
            let sha = sha256_hex(b);
            let layout = LmLayout::V2 {
                voff_off,
                vocab_off,
                vocab_bytes,
                uni_low_off,
                uni_ov_idx_off,
                uni_ov_val_off,
                n_ov_uni,
                ctx_off_off,
                tot_low_off,
                tot_ov_idx_off,
                tot_ov_val_off,
                n_ov_tot,
                edges_off,
                cnt_ov_idx_off,
                cnt_ov_val_off,
                n_ov_cnt,
                hi_idx_off,
                hi_back_off,
                n_hi_back,
            };
            (v, c, e_total, n, eos_total, d, layout, sha)
        };
        Ok(Lm {
            raw: raw.into_cached(),
            n,
            d,
            p_eos: eos_total as f64 / n as f64,
            v,
            c,
            e: e_total,
            layout,
            classes: None,
            sha,
            kn: None,
            tri_formal: TriSlot::Loaded(None),
            tri_chat: TriSlot::Loaded(None),
        })
    }
}
