use super::context::{Ctx, PlainCtx, PredCtx};
#[cfg(test)]
use crate::lm::model::WordIds;
use crate::lm::model::{io_panic, Lm, LmLayout, Successors, HI_BACK_MIN_DEG, NO_CLASS};
use crate::lm::{pow10, word_term, Profile, Scoring};
use crate::trigram::{TriCtx, TriMemo};

#[cfg(test)]
thread_local! {
    static PRED_CTX_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn take_pred_ctx_calls_for_test() -> usize {
    PRED_CTX_CALLS.with(|c| c.replace(0))
}

impl Lm {
    #[inline]
    pub(in crate::lm) fn v2_word_span(
        &self,
        voff_off: usize,
        vocab_off: usize,
        vocab_bytes: usize,
        i: usize,
    ) -> (usize, usize) {
        let pair = self.raw.read_u64_le(voff_off + 4 * i);
        let v0 = (pair as u32) as usize;
        let v1 = ((pair >> 32) as u32) as usize;
        if v0 > v1 || v1 > vocab_bytes {
            io_panic();
        }
        let start = vocab_off.checked_add(v0).unwrap_or_else(|| io_panic());
        (start, v1 - v0)
    }

    #[inline]
    pub(in crate::lm) fn v2_resolve_cnt(
        &self,
        cnt_ov_idx_off: usize,
        cnt_ov_val_off: usize,
        n_ov_cnt: usize,
        edge_idx: usize,
        c_low: u8,
    ) -> u32 {
        if c_low == 0 {
            io_panic();
        }
        if c_low < 255 {
            c_low as u32
        } else {
            let pos =
                self.raw.binary_search_u32_le(cnt_ov_idx_off, n_ov_cnt, edge_idx as u32).unwrap_or_else(|_| io_panic());
            let val = self.raw.read_u32_le(cnt_ov_val_off + 4 * pos);
            if val < 255 {
                io_panic();
            }
            val
        }
    }

    #[inline]
    pub(in crate::lm) fn uni(&self, i: usize) -> u64 {
        match &self.layout {
            LmLayout::V1 { uni_off, .. } => self.raw.read_u64_le(*uni_off + 8 * i),
            LmLayout::V2 { uni_low_off, uni_ov_idx_off, uni_ov_val_off, n_ov_uni, .. } => {
                if i >= self.v {
                    io_panic();
                }
                let low = self.raw.read_u8(*uni_low_off + i);
                if low < 255 {
                    low as u64
                } else {
                    let pos = self
                        .raw
                        .binary_search_u32_le(*uni_ov_idx_off, *n_ov_uni, i as u32)
                        .unwrap_or_else(|_| io_panic());
                    let val = self.raw.read_u64_le(*uni_ov_val_off + 8 * pos);
                    if val < 255 {
                        io_panic();
                    }
                    val
                }
            }
        }
    }

    #[cfg(test)]
    pub(in crate::lm) fn word_byte_range(&self, i: usize) -> (usize, usize) {
        match &self.layout {
            LmLayout::V1 { voff, .. } => {
                let (v0, v1) = voff.get_pair(i);
                (v0 as usize + 2, v1 as usize)
            }
            LmLayout::V2 { voff_off, vocab_off, vocab_bytes, .. } => {
                let (start, len) = self.v2_word_span(*voff_off, *vocab_off, *vocab_bytes, i);
                (start, start + len)
            }
        }
    }

    /// Vocabulary id; ids 0 and 1 are the sentence markers, the rest are sorted by UTF-8 bytes.
    pub fn word_id(&self, w: &str) -> Option<u32> {
        match w {
            "<s>" => return Some(0),
            "</s>" => return Some(1),
            _ => {}
        }
        let wb = w.as_bytes();
        let (mut lo, mut hi) = (2usize, self.v);
        match &self.layout {
            LmLayout::V1 { voff, .. } => {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let (v0, v1) = voff.get_pair(mid);
                    let start = v0 as usize + 2;
                    let end = v1 as usize;
                    match self.raw.cmp_bytes_at(start, end - start, wb) {
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                        std::cmp::Ordering::Equal => return Some(mid as u32),
                    }
                }
            }
            LmLayout::V2 { voff_off, vocab_off, vocab_bytes, .. } => {
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let (start, len) = self.v2_word_span(*voff_off, *vocab_off, *vocab_bytes, mid);
                    match self.raw.cmp_bytes_at(start, len, wb) {
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                        std::cmp::Ordering::Equal => return Some(mid as u32),
                    }
                }
            }
        }
        None
    }

    /// `word_id` of each of `words` (`u32::MAX`: not in the model), in their order. Words that come ascending by their bytes (a lexicon's
    /// words by number) cost one walk of the vocabulary together: the ids from 2 on are strictly ascending by bytes (`parse` checks it), so a
    /// word at or above every word before it has its id at or after where the walk stands. A word below an earlier one, or a sentence
    /// marker, is looked up by `word_id` itself.
    #[cfg(test)]
    pub(crate) fn word_ids<W: std::borrow::Borrow<str>>(&self, words: impl Iterator<Item = W>) -> Vec<u32> {
        self.word_ids_iter(words).collect()
    }

    #[cfg(test)]
    pub(crate) fn word_ids_iter<'s, W: std::borrow::Borrow<str>, I: Iterator<Item = W>>(
        &'s self,
        words: I,
    ) -> WordIds<'s, I> {
        WordIds { lm: self, words, j: 2, top: Vec::new(), buf: Vec::new(), buf_off: 0, buf_len: 0 }
    }

    pub(in crate::lm) fn ctx_of(&self, id: Option<u32>) -> Ctx {
        // SEC-SJLM2-02: guard against out-of-range word ids before any table indexing.
        let id = id.filter(|&v| (v as usize) < self.v);
        let cv = match (&self.classes, id) {
            (Some(c), Some(v)) => c.cls(v as usize),
            _ => NO_CLASS,
        };
        match &self.layout {
            LmLayout::V1 { ctx_id_off, ctx_tot_off, off_off, ctx_back, .. } => {
                let idx = id.and_then(|id| self.raw.binary_search_u32_le(*ctx_id_off, self.c, id).ok());
                let (lo, hi, tot, back_bits) = match idx {
                    Some(i) => {
                        let pair = self.raw.read_u64_le(*off_off + 4 * i);
                        let (lo, hi) = ((pair as u32) as usize, ((pair >> 32) as u32) as usize);
                        let tot = self.raw.read_u64_le(*ctx_tot_off + 8 * i);
                        let back_bits = ctx_back.get(i).to_bits();
                        (lo, hi, tot, back_bits)
                    }
                    None => (0, 0, 0, 1.0f64.to_bits()),
                };
                Ctx { id, idx, lo, hi, tot, back_bits, cv }
            }
            LmLayout::V2 {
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
                ..
            } => {
                let Some(v) = id else {
                    return Ctx { id: None, idx: None, lo: 0, hi: 0, tot: 0, back_bits: 1.0f64.to_bits(), cv };
                };
                let vi = v as usize;
                let pair = self.raw.read_u64_le(*ctx_off_off + 4 * vi);
                let lo = (pair as u32) as usize;
                let hi = ((pair >> 32) as u32) as usize;
                if lo > hi || hi > self.e {
                    io_panic();
                }
                // SEC-SJLM2-03: empty context returns idx: None and canonical empty Ctx matching V1.
                if lo == hi {
                    return Ctx { id: Some(v), idx: None, lo: 0, hi: 0, tot: 0, back_bits: 1.0f64.to_bits(), cv };
                }
                let tl = self.raw.read_u8(*tot_low_off + vi);
                if tl == 0 {
                    io_panic();
                }
                let tot = if tl < 255 {
                    tl as u64
                } else {
                    let pos =
                        self.raw.binary_search_u32_le(*tot_ov_idx_off, *n_ov_tot, v).unwrap_or_else(|_| io_panic());
                    let val = self.raw.read_u64_le(*tot_ov_val_off + 8 * pos);
                    if val < 255 {
                        io_panic();
                    }
                    val
                };
                let deg = hi - lo;
                let back = if deg < HI_BACK_MIN_DEG {
                    let mut buf = [0u8; (HI_BACK_MIN_DEG - 1) * 4];
                    let bytes = deg * 4;
                    self.raw.read_exact_at(*edges_off + 4 * lo, &mut buf[..bytes]);
                    let mut kept_sum = 0.0f64;
                    for (rel, chunk) in buf[..bytes].chunks_exact(4).enumerate() {
                        let c_low = chunk[3];
                        let cnt = self.v2_resolve_cnt(*cnt_ov_idx_off, *cnt_ov_val_off, *n_ov_cnt, lo + rel, c_low);
                        kept_sum += (cnt as f64) - self.d;
                    }
                    1.0 - kept_sum / (tot as f64)
                } else {
                    let pos = self.raw.binary_search_u32_le(*hi_idx_off, *n_hi_back, v).unwrap_or_else(|_| io_panic());
                    self.raw.read_f64_le(*hi_back_off + 8 * pos)
                };
                if !back.is_finite() {
                    io_panic();
                }
                Ctx { id: Some(v), idx: Some(vi), lo, hi, tot, back_bits: back.to_bits(), cv }
            }
        }
    }

    /// Whether the table keeps the bigram (v, w) with a non-zero count: the branch of `prob_c_kn` that does not back off
    /// (SR-TW-M: the colloquial lc tells a word seen at the sentence start from an unseen one).
    pub fn has_bigram(&self, v: &str, w: &str) -> bool {
        let (ctx, Some(w)) = (self.ctx_of(self.word_id(v)), self.word_id(w)) else { return false };
        if ctx.lo >= ctx.hi {
            return false;
        }
        match &self.layout {
            LmLayout::V1 { nxt_off, cnt_off, .. } => self
                .raw
                .binary_search_u32_le(*nxt_off + 4 * ctx.lo, ctx.hi - ctx.lo, w)
                .is_ok_and(|j| self.raw.read_u32_le(*cnt_off + 4 * (ctx.lo + j)) != 0),
            LmLayout::V2 { edges_off, cnt_ov_idx_off, cnt_ov_val_off, n_ov_cnt, .. } => {
                match self.raw.binary_search_u32_low24_le(*edges_off + 4 * ctx.lo, ctx.hi - ctx.lo, w) {
                    Ok((j, c_low)) => {
                        self.v2_resolve_cnt(*cnt_ov_idx_off, *cnt_ov_val_off, *n_ov_cnt, ctx.lo + j, c_low) != 0
                    }
                    Err(_) => false,
                }
            }
        }
    }

    /// P(w | context) with the backoff distribution value `pb` (lm.py `prob`): the one probability function every
    /// caller goes through. A kept bigram is unchanged; every other pair (also a context without entries,
    /// `back` = 1) gets `back * ((1 - mu) * pb + mu * Pc[c(v), c(w)] * emit(w))` when both words have a class
    /// (docs/spec/decoder.md §3.2; the operation order is the Python one), else `back * pb`.
    ///
    /// Unlike lm.py's `prob`, this includes the Kneser-Ney term below (lm.py applies it in `word()`); decode results are the
    /// same because every word term here goes through this one formula.
    ///
    /// Kneser-Ney (kn.sjkn, docs/spec/decoder.md §3.3): for a vocabulary word (id >= 2) `pb` first becomes
    /// `beta * N' / sum(N') + (1 - beta) * pb`, so all three branches see it. Sentence end (id 1) and words outside
    /// the vocabulary keep `pb`. Done here once because every word term (decode paths, `word`, `eos`) comes through this function.
    /// The one exception (docs/spec/decoder.md §3.3 (the learned-boost exception)): a lexicon entry the learner boosted is scored by `prob_learned`, which skips
    /// this substitution so the boosted `pb` is not thrown away.
    pub(in crate::lm) fn prob_c(&self, ctx: Ctx, w: Option<u32>, pb: f64) -> f64 {
        self.prob_c_kn(ctx, w, pb, self.kn.as_ref().map(|k| k.beta))
    }

    /// `prob_c` for a learned-boosted entry (docs/spec/decoder.md §3.3 (the learned-boost exception)): the same formula as with no side file loaded, `pb` the
    /// boosted value. Without a side file it equals `prob_c`.
    pub(in crate::lm) fn prob_learned(&self, ctx: Ctx, w: Option<u32>, pb: f64) -> f64 {
        self.prob_c_kn(ctx, w, pb, None)
    }

    /// `prob_c` with the Kneser-Ney substitution at `beta` (`None`: skipped), also returning whether `w` is in `ctx`'s successor list.
    #[inline]
    pub(in crate::lm) fn prob_c_kn_seen(&self, ctx: Ctx, w: Option<u32>, pb: f64, beta: Option<f64>) -> (bool, f64) {
        let pb = match (&self.kn, beta, w) {
            (Some(kn), Some(beta), Some(w)) if w >= 2 => {
                beta * kn.np1(w as usize) as f64 / kn.total as f64 + (1.0 - beta) * pb
            }
            _ => pb,
        };
        let back = f64::from_bits(ctx.back_bits);
        let mut seen = false;
        if ctx.lo < ctx.hi {
            if let Some(w) = w {
                match &self.layout {
                    LmLayout::V1 { nxt_off, cnt_off, .. } => {
                        if let Ok(j) = self.raw.binary_search_u32_le(*nxt_off + 4 * ctx.lo, ctx.hi - ctx.lo, w) {
                            seen = true;
                            let k = self.raw.read_u32_le(*cnt_off + 4 * (ctx.lo + j));
                            if k != 0 {
                                return (true, (k as f64 - self.d) / (ctx.tot as f64) + back * pb);
                            }
                        }
                    }
                    LmLayout::V2 { edges_off, cnt_ov_idx_off, cnt_ov_val_off, n_ov_cnt, .. } => {
                        if let Ok((j, c_low)) =
                            self.raw.binary_search_u32_low24_le(*edges_off + 4 * ctx.lo, ctx.hi - ctx.lo, w)
                        {
                            let k = self.v2_resolve_cnt(*cnt_ov_idx_off, *cnt_ov_val_off, *n_ov_cnt, ctx.lo + j, c_low);
                            return (true, (k as f64 - self.d) / (ctx.tot as f64) + back * pb);
                        }
                    }
                }
            }
        }
        if ctx.cv != NO_CLASS {
            if let (Some(c), Some(w)) = (&self.classes, w) {
                let cw = c.cls(w as usize);
                if cw != NO_CLASS {
                    return (
                        seen,
                        back * ((1.0 - c.mu) * pb + c.mu * c.pc(ctx.cv as usize, cw as usize) * c.emit(w as usize)),
                    );
                }
            }
        }
        (seen, back * pb)
    }

    /// `prob_c` with the Kneser-Ney substitution at `beta` (`None`: skipped).
    pub(in crate::lm) fn prob_c_kn(&self, ctx: Ctx, w: Option<u32>, pb: f64, beta: Option<f64>) -> f64 {
        self.prob_c_kn_seen(ctx, w, pb, beta).1
    }

    /// `prob_c` by word strings. Includes the Kneser-Ney term when a side file is loaded; lm.py's `prob` does not (it applies
    /// the term in `word()`), so compare whole word terms (`word`, decode), not this value, across the two.
    pub fn prob(&self, v: &str, w: &str, pb: f64) -> f64 {
        self.prob_c(self.ctx_of(self.word_id(v)), self.word_id(w), pb)
    }

    /// lm.py `unigram_back`: the single-word back-off term of `word` for a word with model id `w` and score `lp`: 10^lp, blended with the
    /// Kneser-Ney side file's continuation probability when the model has one. For callers that need `pb` apart from `prob`
    /// (docs/spec/english-mixed.md §7.2, §7.8: the digit scores sum probabilities over many words, in an order Python fixes).
    /// `cfg` picks the Kneser-Ney beta (`kn_beta`: formal `FORMAL_KN_BETA`; chat and a bare lambda the side file's), as in decoding.
    pub fn unigram_back(&self, cfg: impl Into<Scoring>, w: Option<u32>, lp: f64) -> f64 {
        self.kn_blend(self.kn_beta_of(cfg.into()), w, pow10(lp))
    }

    /// The Kneser-Ney substitution of `unigram_back` and `prob_c_kn` at `beta`, for the single-word term `pb` (`None`: skipped).
    pub(in crate::lm) fn kn_blend(&self, beta: Option<f64>, w: Option<u32>, pb: f64) -> f64 {
        match (&self.kn, beta, w) {
            (Some(kn), Some(beta), Some(w)) if w >= 2 => {
                beta * kn.np1(w as usize) as f64 / kn.total as f64 + (1.0 - beta) * pb
            }
            _ => pb,
        }
    }

    /// `unigram_back` for the two betas a profile can take, `[chat or no profile, formal]`, with one `pow` (each value is the bit pattern
    /// `unigram_back` gives for that scoring). What the per-prefix tables of `lp_z` are summed from (contract slowkey-1 §1.2).
    pub(crate) fn unigram_back_both(&self, w: Option<u32>, lp: f64) -> [f64; 2] {
        let pb = pow10(lp);
        [Profile::Chat, Profile::Formal]
            .map(|p| self.kn_blend(self.kn_beta_of(Scoring { lam: p.lambda(), profile: Some(p) }), w, pb))
    }

    /// The class term of `prob_c_kn` for the word `w`: its class and `emit`, `None` without a class table, without a model id or without a class.
    pub(crate) fn class_emit(&self, w: Option<u32>) -> Option<(usize, f64)> {
        let (c, w) = (self.classes.as_ref()?, w? as usize);
        let cw = c.cls(w);
        (cw != NO_CLASS).then(|| (cw as usize, c.emit(w)))
    }

    /// The number of word classes the class table has (0 without one): `class_emit` gives classes below it.
    pub(crate) fn class_slots(&self) -> usize {
        self.classes.as_ref().map_or(0, |c| c.k3)
    }

    /// What `prob_back` reads of a context, for a caller that adds its value over a word set in pieces (contract slowkey-1 §1.1).
    pub(crate) fn plain_ctx(&self, ctx: Ctx) -> PlainCtx<'_> {
        let cv = (ctx.cv != NO_CLASS).then_some(ctx.cv as usize);
        PlainCtx { lm: self, lo: ctx.lo, hi: ctx.hi, back: f64::from_bits(ctx.back_bits), tot: ctx.tot as f64, cv }
    }

    /// lm.py `prob`: P(w | context) for a `pb` that is already `unigram_back`'s value (the side file is not applied again, unlike `prob`).
    pub fn prob_back(&self, ctx: Ctx, w: Option<u32>, pb: f64) -> f64 {
        self.prob_c_kn(ctx, w, pb, None)
    }

    /// lm.py `word`: lam * log10 P(w|v) + (1 - lam) * lp.
    pub fn word(&self, lam: f64, v: &str, w: &str, lp: f64) -> f64 {
        word_term(lam, self.prob(v, w, pow10(lp)), lp)
    }

    /// `word` for a word the learner boosted (docs/spec/decoder.md §3.3 (the learned-boost exception)): no Kneser-Ney substitution. `Engine::total_score` uses it
    /// for the path words `decode_segment_learned` scored that way, so the total still equals the top decode score.
    pub fn word_learned(&self, lam: f64, v: &str, w: &str, lp: f64) -> f64 {
        self.word_learned_by_id(lam, self.word_id(v), self.word_id(w), lp)
    }

    /// `word_learned` for ids the caller resolved (`CappedLexicon::model_id`: an optional-pack word is `None`).
    pub(crate) fn word_learned_by_id(&self, lam: f64, v: Option<u32>, w: Option<u32>, lp: f64) -> f64 {
        word_term(lam, self.prob_learned(self.ctx_of(v), w, pow10(lp)), lp)
    }

    /// The stored trigram context (u, v), if `cfg` scores with the table. `u` `None` is unknown (a left context supplies one word).
    /// `memo` keeps what was found in this call (a context's back-off weight sums all its entries; the same pair comes back at
    /// many positions), so the answer is the one `Tri::context` gives, computed once.
    pub(in crate::lm) fn tri_of(
        &self,
        cfg: Scoring,
        u: Option<u32>,
        v: Option<u32>,
        memo: &mut TriMemo,
    ) -> Option<TriCtx> {
        let t = self.tri_table(cfg)?;
        let key = (u?, v?);
        *memo.0.entry(key).or_insert_with(|| t.context(key.0, key.1))
    }

    /// P3(w | u, v) (reference/proto/trigram.py `prob`) with the P2 of this model at `cfg`'s Kneser-Ney beta; `tri` is the context `tri_of` found, `None`
    /// is P2 itself, bit for bit what `prob_c` returns with the side file on.
    pub(in crate::lm) fn prob_tri(&self, cfg: Scoring, tri: Option<TriCtx>, ctx: Ctx, w: Option<u32>, pb: f64) -> f64 {
        let p2 = self.prob_c_kn(ctx, w, pb, self.kn_beta_of(cfg));
        match (self.tri_table(cfg), tri) {
            (Some(t), Some(c)) => t.prob(c, w, p2),
            _ => p2,
        }
    }

    /// `word` under `cfg` with two history words (`u` first, `None` unknown): reference/proto/trigram.py `word`. With `cfg` from a plain lambda
    /// it is `word`.
    pub fn word3(&self, cfg: Scoring, u: Option<&str>, v: &str, w: &str, lp: f64) -> f64 {
        let id = |s: &str| self.word_id(s);
        self.word3_in(&mut TriMemo::default(), cfg, u.and_then(id), id(v), id(w), lp)
    }

    /// `eos` under `cfg` with two history words: reference/proto/trigram.py `eos`.
    pub fn eos3(&self, cfg: Scoring, u: Option<&str>, v: &str) -> f64 {
        let id = |s: &str| self.word_id(s);
        self.eos3_in(&mut TriMemo::default(), cfg, u.and_then(id), id(v))
    }

    /// `word3` sharing `memo` with the other terms of one pass (`Engine::total_score`). The words come as ids so the caller can
    /// pass `None` for a word the model must not know (`CappedLexicon::model_id`: an optional-pack word).
    pub(crate) fn word3_in(
        &self,
        memo: &mut TriMemo,
        cfg: Scoring,
        u: Option<u32>,
        vid: Option<u32>,
        wid: Option<u32>,
        lp: f64,
    ) -> f64 {
        let tri = self.tri_of(cfg, u, vid, memo);
        word_term(cfg.lam, self.prob_tri(cfg, tri, self.ctx_of(vid), wid, pow10(lp)), lp)
    }

    /// `eos3` sharing `memo`, with ids like `word3_in`.
    pub(crate) fn eos3_in(&self, memo: &mut TriMemo, cfg: Scoring, u: Option<u32>, vid: Option<u32>) -> f64 {
        let tri = self.tri_of(cfg, u, vid, memo);
        cfg.lam * self.prob_tri(cfg, tri, self.ctx_of(vid), Some(1), self.p_eos).log10()
    }

    /// lm.py `eos`: lam * log10 P(</s>|v).
    pub fn eos(&self, lam: f64, v: &str) -> f64 {
        lam * self.prob(v, "</s>", self.p_eos).log10()
    }

    /// Unigram count (0 for unknown words).
    pub fn count(&self, w: &str) -> u64 {
        self.word_id(w).map_or(0, |i| self.uni(i as usize))
    }

    /// Total unigram count N.
    pub fn total(&self) -> u64 {
        self.n
    }

    /// Ids of the words listed after `v` in the model, ascending; empty when `v` has no context entry.
    pub fn successor_ids(&self, v: &str) -> Successors<'_> {
        let ctx = self.ctx_of(self.word_id(v));
        match &self.layout {
            LmLayout::V1 { nxt_off, .. } => {
                Successors { raw: &self.raw, off: *nxt_off + 4 * ctx.lo, len: ctx.hi - ctx.lo, low24: false }
            }
            LmLayout::V2 { edges_off, .. } => {
                Successors { raw: &self.raw, off: *edges_off + 4 * ctx.lo, len: ctx.hi - ctx.lo, low24: true }
            }
        }
    }

    /// `word` for a caller that looked the ids up once: `ctx` from `context_of(v)`, `w` from `word_id`. `cfg` as in `unigram_back`: the
    /// prediction row of a formal engine scores with `FORMAL_KN_BETA` like its decoding (research CLI `--kn-beta 0.75` and lm.profile_lm
    /// did the same); only `cfg.lam` and its beta count, never its trigram table.
    pub fn word_by_id(&self, cfg: impl Into<Scoring>, ctx: Ctx, w: Option<u32>, lp: f64) -> f64 {
        let cfg = cfg.into();
        word_term(cfg.lam, self.prob_c_kn(ctx, w, pow10(lp), self.kn_beta_of(cfg)), lp)
    }

    /// Single-search equivalent of `(w.is_some_and(|w| succ.binary_search(&w).is_ok()), word_by_id(cfg, ctx, w, lp))`
    /// for `predict_capped` and `predict_english`.
    #[allow(dead_code)]
    pub(crate) fn word_by_id_seen(&self, cfg: impl Into<Scoring>, ctx: Ctx, w: Option<u32>, lp: f64) -> (bool, f64) {
        let cfg = cfg.into();
        let (seen, p) = self.prob_c_kn_seen(ctx, w, pow10(lp), self.kn_beta_of(cfg));
        (seen, word_term(cfg.lam, p, lp))
    }

    /// Pre-materializes a single prediction query's context (`nxt` & `cnt` slices if <= 1 MiB each,
    /// read directly without polluting `BlockCache`, plus `classes.pc[cv, ..]` ~4 KiB) so scanning
    /// a large prediction bucket avoids per-candidate `BlockCache` locks and `cnt` misses.
    pub(crate) fn pred_ctx(&self, v: &str) -> PredCtx {
        #[cfg(test)]
        PRED_CTX_CALLS.with(|c| c.set(c.get() + 1));
        const MAX_SUCC_MAT: usize = 262_144; // 1 MiB per Vec (< macOS 2 MiB Malloc Large)
        let ctx = self.ctx_of(self.word_id(v));
        let deg = ctx.hi - ctx.lo;
        let read_u32_vec = |base_off: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(deg);
            let use_direct = deg > 256 && self.raw.block_file().is_some();
            if use_direct {
                let bf = self.raw.block_file().unwrap();
                let chunk_elems = deg.min(16_384); // <= 64 KiB
                let mut buf = vec![0u8; chunk_elems * 4];
                let mut cur = 0usize;
                while cur < deg {
                    let take = (deg - cur).min(chunk_elems);
                    bf.read_direct_exact_at(base_off + 4 * (ctx.lo + cur), &mut buf[..take * 4]);
                    for c in buf[..take * 4].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    cur += take;
                }
            } else {
                let mut buf = [0u8; 4096];
                let mut cur = 0usize;
                while cur < deg {
                    let take = (deg - cur).min(1024);
                    self.raw.read_exact_at(base_off + 4 * (ctx.lo + cur), &mut buf[..take * 4]);
                    for c in buf[..take * 4].chunks_exact(4) {
                        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    cur += take;
                }
            }
            out
        };
        let (succ, succ_cnt) = if self.raw.bytes().is_none() && deg > 0 && deg <= MAX_SUCC_MAT {
            match &self.layout {
                LmLayout::V1 { nxt_off, cnt_off, .. } => (Some(read_u32_vec(*nxt_off)), Some(read_u32_vec(*cnt_off))),
                LmLayout::V2 { edges_off, cnt_ov_idx_off, cnt_ov_val_off, n_ov_cnt, .. } => {
                    let mut succ = Vec::with_capacity(deg);
                    let mut succ_cnt = Vec::with_capacity(deg);
                    let use_direct = deg > 256 && self.raw.block_file().is_some();
                    // Lazily seed `ov_pos` only when an overflow edge (`c_low == 255`) appears, and refill
                    // 1024-entry (4 KiB) stack chunks via `read_direct_exact_at` when `use_direct` so
                    // `cnt_ov_idx`/`cnt_ov_val` never pollute `BlockCache` or lock per edge.
                    let mut ov_pos: Option<usize> = None;
                    let mut ov_idx_buf = [0u8; 4096];
                    let mut ov_val_buf = [0u8; 4096];
                    let mut ov_buf_pos = 0usize;
                    let mut ov_buf_len = 0usize;
                    let mut decode_chunk = |bytes: &[u8], start_edge: usize| {
                        for (rel, c) in bytes.chunks_exact(4).enumerate() {
                            let packed = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            let w = packed & 0x00FF_FFFF;
                            let c_low = (packed >> 24) as u8;
                            if (w as usize) >= self.v || c_low == 0 {
                                io_panic();
                            }
                            let k = if c_low < 255 {
                                c_low as u32
                            } else {
                                let pos = match ov_pos {
                                    Some(p) => p,
                                    None => {
                                        if *n_ov_cnt == 0 {
                                            io_panic();
                                        }
                                        match self.raw.binary_search_u32_le(
                                            *cnt_ov_idx_off,
                                            *n_ov_cnt,
                                            (start_edge + rel) as u32,
                                        ) {
                                            Ok(p) => p,
                                            Err(_) => io_panic(),
                                        }
                                    }
                                };
                                if pos >= *n_ov_cnt {
                                    io_panic();
                                }
                                if ov_buf_pos == ov_buf_len {
                                    let take = (*n_ov_cnt - pos).min(1024);
                                    if use_direct {
                                        let bf = self.raw.block_file().unwrap();
                                        bf.read_direct_exact_at(*cnt_ov_idx_off + 4 * pos, &mut ov_idx_buf[..take * 4]);
                                        bf.read_direct_exact_at(*cnt_ov_val_off + 4 * pos, &mut ov_val_buf[..take * 4]);
                                    } else {
                                        self.raw.read_exact_at(*cnt_ov_idx_off + 4 * pos, &mut ov_idx_buf[..take * 4]);
                                        self.raw.read_exact_at(*cnt_ov_val_off + 4 * pos, &mut ov_val_buf[..take * 4]);
                                    }
                                    ov_buf_pos = 0;
                                    ov_buf_len = take;
                                }
                                let p4 = ov_buf_pos * 4;
                                let idx_e = u32::from_le_bytes([
                                    ov_idx_buf[p4],
                                    ov_idx_buf[p4 + 1],
                                    ov_idx_buf[p4 + 2],
                                    ov_idx_buf[p4 + 3],
                                ]) as usize;
                                let val = u32::from_le_bytes([
                                    ov_val_buf[p4],
                                    ov_val_buf[p4 + 1],
                                    ov_val_buf[p4 + 2],
                                    ov_val_buf[p4 + 3],
                                ]);
                                if idx_e != start_edge + rel || val < 255 {
                                    io_panic();
                                }
                                ov_buf_pos += 1;
                                ov_pos = Some(pos + 1);
                                val
                            };
                            succ.push(w);
                            succ_cnt.push(k);
                        }
                    };
                    if use_direct {
                        let bf = self.raw.block_file().unwrap();
                        let chunk_elems = deg.min(16_384); // <= 64 KiB
                        let mut buf = vec![0u8; chunk_elems * 4];
                        let mut cur = 0usize;
                        while cur < deg {
                            let take = (deg - cur).min(chunk_elems);
                            bf.read_direct_exact_at(*edges_off + 4 * (ctx.lo + cur), &mut buf[..take * 4]);
                            decode_chunk(&buf[..take * 4], ctx.lo + cur);
                            cur += take;
                        }
                    } else {
                        let mut buf = [0u8; 4096];
                        let mut cur = 0usize;
                        while cur < deg {
                            let take = (deg - cur).min(1024);
                            self.raw.read_exact_at(*edges_off + 4 * (ctx.lo + cur), &mut buf[..take * 4]);
                            decode_chunk(&buf[..take * 4], ctx.lo + cur);
                            cur += take;
                        }
                    }
                    (Some(succ), Some(succ_cnt))
                }
            }
        } else {
            (None, None)
        };
        let pc_row = if ctx.cv != NO_CLASS {
            self.classes.as_ref().filter(|c| c.raw.bytes().is_none()).map(|c| {
                let mut row = Vec::with_capacity(c.k3);
                let mut buf = [0u8; 4096];
                let base = c.pc_off + 8 * (ctx.cv as usize * c.k3);
                let mut cur = 0usize;
                while cur < c.k3 {
                    let take = (c.k3 - cur).min(512);
                    c.raw.read_exact_at(base + 8 * cur, &mut buf[..take * 8]);
                    for ch in buf[..take * 8].chunks_exact(8) {
                        row.push(f64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]));
                    }
                    cur += take;
                }
                row
            })
        } else {
            None
        };
        PredCtx { ctx, succ, succ_cnt, pc_row }
    }

    pub fn context_of(&self, v: &str) -> Ctx {
        self.ctx_of(self.word_id(v))
    }

    /// Tests: up to `per` vocabulary words of each kind of context `prob_back` meets (ids from 2 up, so the same words every time): a word with
    /// no row and no class, a word with no row and a class, a row and no class, a row and a class.
    #[cfg(test)]
    pub(crate) fn test_contexts_by_kind(&self, per: usize) -> [Vec<String>; 4] {
        let mut out: [Vec<String>; 4] = Default::default();
        for id in 2..self.v {
            let pc = self.plain_ctx(self.ctx_of(Some(id as u32)));
            let k = usize::from(pc.tot != 0.0) * 2 + usize::from(pc.cv.is_some());
            if out[k].len() < per {
                let (start, end) = self.word_byte_range(id);
                let mut buf = vec![0u8; end - start];
                self.raw.read_exact_at(start, &mut buf);
                out[k].push(String::from_utf8_lossy(&buf).into_owned());
            }
            if out.iter().all(|v| v.len() == per) {
                break;
            }
        }
        out
    }
}
