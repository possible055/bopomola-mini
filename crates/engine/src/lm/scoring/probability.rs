use super::context::{Ctx, PlainCtx, PredCtx};
#[cfg(test)]
use crate::lm::model::WordIds;
use crate::lm::model::{IdxTab, Lm, LmLayout, NO_CLASS, Successors, io_panic};
use crate::lm::{Profile, Scoring, pow10, word_term};
use crate::storage::block_cache::BLOCK_SIZE;
use crate::trigram::{TriCtx, TriMemo};
use std::cmp::Ordering;
use std::ops::Range;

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
    pub(in crate::lm) fn uni(&self, i: usize) -> u64 {
        match &self.layout {
            LmLayout::V1 { uni_off, .. } => self.raw.read_u64_le(uni_off + 8 * i),
            LmLayout::V2(v2) => v2.uni(&self.raw, i),
        }
    }

    pub(in crate::lm) fn word_byte_range(&self, i: usize) -> (usize, usize) {
        match &self.layout {
            LmLayout::V1 { voff, .. } => {
                let (a, b) = voff.get_pair(i);
                (a as usize + 2, b as usize)
            }
            LmLayout::V2(v2) => v2.word_range(self.raw.read_u64_le(v2.voff_off + 4 * i)),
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
        let mut rows = 2..self.v;
        let fence = match &self.layout {
            LmLayout::V1 { fences, .. } => fences.as_ref().map(|f| &f.vocab),
            LmLayout::V2(v2) => {
                if let Some(raw) = self.raw.bytes() {
                    return Self::search_words(rows, |i| {
                        let (start, end) = v2.word_range(crate::le64(raw, v2.voff_off + 4 * i));
                        raw[start..end].cmp(wb)
                    });
                }
                v2.fences.as_ref().map(|f| &f.vocab)
            }
        };
        if let Some(fence) = fence {
            rows = fence.narrow(rows, wb);
            if let Some(found) = self.word_id_on_page(rows.clone(), wb) {
                return found;
            }
        }
        Self::search_words(rows, |i| {
            let (start, end) = self.word_byte_range(i);
            self.raw.cmp_bytes_at(start, end - start, wb)
        })
    }

    #[inline]
    fn search_words(rows: Range<usize>, cmp: impl Fn(usize) -> Ordering) -> Option<u32> {
        let (mut lo, mut hi) = (rows.start, rows.end);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match cmp(mid) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(mid as u32),
            }
        }
        None
    }

    /// `word_id` among the words `rows` of one page, on copies of the page and its word offsets, so no step takes a `BlockCache` lock.
    /// `None` when the offsets are not in a file or a long last word makes the copies too large: the caller then searches in place.
    fn word_id_on_page(&self, rows: Range<usize>, wb: &[u8]) -> Option<Option<u32>> {
        const MAX_WORDS: usize = BLOCK_SIZE / 3 + 1;
        let (img, off, base, limit, prefix) = match &self.layout {
            LmLayout::V1 { voff: IdxTab::Mapped { img, off }, .. } => (img.as_ref(), *off, 0, self.raw.len(), 2),
            LmLayout::V1 { .. } => return None,
            LmLayout::V2(v2) => (&self.raw, v2.voff_off, v2.vocab_off, v2.vocab_bytes, 0),
        };
        let mut offs = [0u8; 4 * (MAX_WORDS + 1)];
        let offs = offs.get_mut(..4 * (rows.len() + 1))?;
        img.read_exact_at(off + 4 * rows.start, offs);
        let offs = offs.as_chunks::<4>().0;
        let at = |i: usize| u32::from_le_bytes(offs[i]) as usize;
        let (start, end) = (at(0), at(rows.len()));
        if start > end || end > limit {
            io_panic();
        }
        let mut words = [0u8; BLOCK_SIZE + 256];
        let words = words.get_mut(..end - start)?;
        self.raw.read_exact_at(base + start, words);
        let offset = |i| at(i).checked_sub(start).unwrap_or_else(|| io_panic());
        Some(Self::search_words(rows.clone(), |row| {
            let i = row - rows.start;
            let word = words.get(offset(i)..offset(i + 1)).and_then(|w| w.get(prefix..)).unwrap_or_else(|| io_panic());
            word.cmp(wb)
        }))
    }

    /// The absolute row and count of `w` among the successors of `ctx`.
    #[inline]
    pub(in crate::lm) fn find_successor(&self, ctx: Ctx, w: u32) -> Option<(usize, u32)> {
        match &self.layout {
            LmLayout::V1 { nxt_off, cnt_off, fences, .. } => {
                let j = self.raw.find_u32(*nxt_off, ctx.lo..ctx.hi, w, fences.as_ref().map(|f| &f.nxt))?;
                Some((j, self.raw.read_u32_le(cnt_off + 4 * j)))
            }
            LmLayout::V2(v2) => {
                let rows = v2.fences.as_ref().map_or(ctx.lo..ctx.hi, |f| f.edges.narrow(ctx.lo..ctx.hi, w));
                let (i, low) = self.raw.binary_search_low24(v2.edges_off + 4 * rows.start, rows.len(), w).ok()?;
                let j = rows.start + i;
                Some((j, v2.count(&self.raw, j, low)))
            }
        }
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
        // Out-of-range word ids must not reach a table index.
        let id = id.filter(|&v| (v as usize) < self.v);
        let cv = match (&self.classes, id) {
            (Some(c), Some(v)) => c.cls(v as usize),
            _ => NO_CLASS,
        };
        let empty = Ctx { id, idx: None, lo: 0, hi: 0, tot: 0, back_bits: 1.0f64.to_bits(), cv };
        let Some(word) = id else { return empty };
        match &self.layout {
            LmLayout::V1 { ctx_id_off, ctx_tot_off, off_off, ctx_back, fences, .. } => {
                let fence = fences.as_ref().map(|f| &f.ctx_id);
                let Some(i) = self.raw.find_u32(*ctx_id_off, 0..self.c, word, fence) else { return empty };
                let pair = self.raw.read_u64_le(*off_off + 4 * i);
                let lo = pair as u32 as usize;
                let hi = (pair >> 32) as usize;
                let tot = self.raw.read_u64_le(*ctx_tot_off + 8 * i);
                Ctx { id, idx: Some(i), lo, hi, tot, back_bits: ctx_back.get(i).to_bits(), cv }
            }
            LmLayout::V2(v2) => {
                let i = word as usize;
                let pair = self.raw.read_u64_le(v2.ctx_off_off + 4 * i);
                let lo = pair as u32 as usize;
                let hi = (pair >> 32) as usize;
                if lo > hi || hi > self.e {
                    io_panic();
                }
                if lo == hi {
                    return empty;
                }
                let tot = v2.total(&self.raw, i);
                let back = if hi - lo >= 16 {
                    let fence = v2.fences.as_ref().map(|f| &f.hi_idx);
                    let pos =
                        self.raw.find_u32(v2.hi_idx_off, 0..v2.n_hi_back, word, fence).unwrap_or_else(|| io_panic());
                    self.raw.read_f64_le(v2.hi_back_off + 8 * pos)
                } else {
                    let mut bytes = [0; 15 * 4];
                    let edges = &mut bytes[..4 * (hi - lo)];
                    self.raw.read_exact_at(v2.edges_off + 4 * lo, edges);
                    let mut kept = 0.0;
                    for (j, edge) in edges.chunks_exact(4).enumerate() {
                        kept += v2.count(&self.raw, lo + j, edge[3]) as f64 - self.d;
                    }
                    1.0 - kept / tot as f64
                };
                if !back.is_finite() {
                    io_panic();
                }
                Ctx { id, idx: Some(i), lo, hi, tot, back_bits: back.to_bits(), cv }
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
        self.find_successor(ctx, w).is_some_and(|(_, count)| count != 0)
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
        if ctx.lo < ctx.hi
            && let Some(w) = w
            && let Some((_, k)) = self.find_successor(ctx, w)
        {
            seen = true;
            if k != 0 {
                return (true, (k as f64 - self.d) / (ctx.tot as f64) + back * pb);
            }
        }
        if ctx.cv != NO_CLASS
            && let (Some(c), Some(w)) = (&self.classes, w)
        {
            let cw = c.cls(w as usize);
            if cw != NO_CLASS {
                return (
                    seen,
                    back * ((1.0 - c.mu) * pb + c.mu * c.pc(ctx.cv as usize, cw as usize) * c.emit(w as usize)),
                );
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

    pub(in crate::lm) fn decode_word_term(&self, lam: f64, p: f64, lp: f64) -> f64 {
        let score = word_term(lam, p, lp);
        if self.embedded_index() { score - 0.1 } else { score }
    }

    pub(in crate::lm) fn decode_eos_term(&self, lam: f64, p: f64, mixed: bool) -> f64 {
        if !self.embedded_index() {
            return lam * p.log10();
        }
        if mixed { 0.5 * p.max(1e-300).log10() } else { lam * 1.75 * p.log10() }
    }

    pub(crate) fn decode_word_learned_by_id(&self, lam: f64, v: Option<u32>, w: Option<u32>, lp: f64) -> f64 {
        self.decode_word_term(lam, self.prob_learned(self.ctx_of(v), w, pow10(lp)), lp)
    }

    pub(crate) fn decode_word3_in(
        &self,
        memo: &mut TriMemo,
        cfg: Scoring,
        u: Option<u32>,
        vid: Option<u32>,
        wid: Option<u32>,
        lp: f64,
    ) -> f64 {
        let tri = self.tri_of(cfg, u, vid, memo);
        self.decode_word_term(cfg.lam, self.prob_tri(cfg, tri, self.ctx_of(vid), wid, pow10(lp)), lp)
    }

    pub(crate) fn decode_eos3_in(&self, memo: &mut TriMemo, cfg: Scoring, u: Option<u32>, vid: Option<u32>) -> f64 {
        let tri = self.tri_of(cfg, u, vid, memo);
        self.decode_eos_term(cfg.lam, self.prob_tri(cfg, tri, self.ctx_of(vid), Some(1), self.p_eos), false)
    }

    pub(crate) fn decode_eos3_mixed_in(
        &self,
        memo: &mut TriMemo,
        cfg: Scoring,
        u: Option<u32>,
        vid: Option<u32>,
    ) -> f64 {
        let tri = self.tri_of(cfg, u, vid, memo);
        self.decode_eos_term(cfg.lam, self.prob_tri(cfg, tri, self.ctx_of(vid), Some(1), self.p_eos), true)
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

    /// Share one candidate's unmodified term between paths with the same
    /// model history. Without a stored trigram only the last word matters.
    pub(in crate::lm) fn beam_term(
        &self,
        cfg: Scoring,
        w: Option<u32>,
        lp: f64,
        pb: f64,
    ) -> impl FnMut(Option<u32>, Option<TriCtx>, Ctx) -> f64 + '_ {
        let mut recent = [None; 16];
        move |prev, tri, ctx| {
            let prev = tri.and(prev);
            let slot = (ctx.id.unwrap_or(0) ^ prev.unwrap_or(0)) as usize % recent.len();
            if let Some((u, v, term)) = recent[slot]
                && (u, v) == (prev, ctx.id)
            {
                return term;
            }
            let term = self.decode_word_term(cfg.lam, self.prob_tri(cfg, tri, ctx, w, pb), lp);
            recent[slot] = Some((prev, ctx.id, term));
            term
        }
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
        self.successors(ctx)
    }

    fn successors(&self, ctx: Ctx) -> Successors<'_> {
        let (base, low24) = match &self.layout {
            LmLayout::V1 { nxt_off, .. } => (*nxt_off, false),
            LmLayout::V2(v2) => (v2.edges_off, true),
        };
        Successors { raw: &self.raw, off: base + 4 * ctx.lo, len: ctx.hi - ctx.lo, low24 }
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
        let succ = if self.raw.bytes().is_none() && deg > 0 && deg <= MAX_SUCC_MAT {
            match &self.layout {
                LmLayout::V1 { nxt_off, cnt_off, .. } => Some((read_u32_vec(*nxt_off), read_u32_vec(*cnt_off))),
                LmLayout::V2(v2) => {
                    let mut edges = read_u32_vec(v2.edges_off);
                    let mut counts = Vec::with_capacity(deg);
                    let mut overflow = None;
                    for (i, edge) in edges.iter_mut().enumerate() {
                        counts.push(v2.next_count(&self.raw, ctx.lo + i, (*edge >> 24) as u8, &mut overflow));
                        *edge &= 0x00ff_ffff;
                    }
                    Some((edges, counts))
                }
            }
        } else {
            None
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
        PredCtx { ctx, succ, pc_row }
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
