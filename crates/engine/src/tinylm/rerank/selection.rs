use crate::ManualSet;
use crate::learn::SENTINEL;
use crate::tinylm::inference::{PredCache, Scratch, ScratchLoan, WeightScratch, WeightScratchLoan, forget_pred_in};
use crate::tinylm::load::TinyLm;
use crate::tinylm::rerank::learning::{GAMMA_SPLIT, Learning};
use crate::tinylm::{Backend, RerankContext, TOPK, TinyLmError, valid_params};

impl TinyLm {
    /// The S7a rerank of one n-best list, the one rule the CLI measures and the engine will use: the first `TOPK` candidates,
    /// k = `key_for` of the text before the stretch: for versions 1 to 4 the engine's context key (`learn::context_key`; its
    /// `SENTINEL`, no Han character before the cursor, is the empty k as in tinylm.row_key), for a model declaring `left_len` the last
    /// L characters as they are ("^" included; docs/spec/semantic-rerank.md §5.2), the caller's (alpha, tau, delta) (`params` of the profile and level), then `pick`. Returns the chosen index and, when the model ran (two or more
    /// candidates and not a confident span: ng[0] - ng[1] >= tau with no learning bias skips the forward pass and returns (0, None),
    /// docs/spec/semantic-rerank.md §3.3), the LLs. Candidates exceeding the model's rerank budget return `TooLong`.
    /// `masked` (same order as `cands`; empty, or a missing entry, is false) marks the candidates that cannot be chosen: the caller's
    /// `manual_mask`, made once with the decoder's first candidate as the base (docs/spec/decoder.md §7); the threshold and the scores still use the
    /// whole list.
    pub fn rerank(
        &self,
        ng: &[f64],
        cands: &[&str],
        key: &str,
        params: (f64, f64, f64),
        masked: &[bool],
        learn: &Learning,
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_inner(ng, cands, key, params, masked, learn, &[], true, RerankContext::default())
    }

    /// Like [`TinyLm::rerank`], passing precomputed `broken_curated_counts` for anti-split soft margin (`GAMMA_SPLIT`).
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_with_broken(
        &self,
        ng: &[f64],
        cands: &[&str],
        key: &str,
        params: (f64, f64, f64),
        masked: &[bool],
        learn: &Learning,
        broken: &[u16],
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_inner(ng, cands, key, params, masked, learn, broken, true, RerankContext::default())
    }

    /// Like [`TinyLm::rerank`], but never skips the forward pass on confident spans so callers such as `--tinylm-scores` always get `ll`.
    pub fn rerank_with_ll(
        &self,
        ng: &[f64],
        cands: &[&str],
        key: &str,
        params: (f64, f64, f64),
        masked: &[bool],
        learn: &Learning,
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_inner(ng, cands, key, params, masked, learn, &[], false, RerankContext::default())
    }

    /// Like [`TinyLm::rerank_with_ll`], passing precomputed `broken_curated_counts` for anti-split soft margin (`GAMMA_SPLIT`).
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_with_ll_broken(
        &self,
        ng: &[f64],
        cands: &[&str],
        key: &str,
        params: (f64, f64, f64),
        masked: &[bool],
        learn: &Learning,
        broken: &[u16],
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_inner(ng, cands, key, params, masked, learn, broken, false, RerankContext::default())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rerank_inner(
        &self,
        ng: &[f64],
        cands: &[&str],
        key: &str,
        params: (f64, f64, f64),
        masked: &[bool],
        learn: &Learning,
        broken: &[u16],
        skip_confident: bool,
        context: RerankContext,
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        // The header's check, for every caller: a NaN alpha or a negative delta from outside the file must not reach `pick`.
        if !valid_params(params) {
            return Err(TinyLmError::Format);
        }
        let n = cands.len().min(ng.len()).min(TOPK);
        if n < 2 {
            return Ok((0, None));
        }
        if cands[..n].iter().any(|c| c.chars().count() > self.max_rerank_cand_len()) {
            return Err(TinyLmError::TooLong);
        }
        let (alpha, tau, delta) = params;
        if skip_confident && ng[0] - ng[1] >= tau && !learn.b.iter().take(n).any(|&x| x != 0.0) {
            return Ok((0, None));
        }
        let Some(ll) = self.rerank_ll_at(&cands[..n], key, context)? else { return Ok((0, None)) };
        let term = learn.term(&ll);
        Ok((pick_masked_penalized(&ng[..n], &ll, alpha, tau, delta, masked, &term, broken), Some(ll)))
    }

    /// What `rerank` and `rerank_colloquial` share: the LLs of the (already cut to `TOPK`) candidates under the key (`key_for`; for versions
    /// 1 to 4 its `SENTINEL` is the empty k, as in tinylm.row_key, while a declared-length key is used as it is), or `None` when there are
    /// fewer than two and the model does not run.
    pub(in crate::tinylm) fn rerank_ll_at(
        &self,
        cands: &[&str],
        key: &str,
        context: RerankContext,
    ) -> Result<Option<Vec<f64>>, TinyLmError> {
        if cands.len() < 2 {
            return Ok(None);
        }
        let k = if key == SENTINEL && self.left_len.is_none() { "" } else { key };
        self.score_tree(self.logits_backend(), cands, k, context, || {}).map(Some)
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn rerank_ll(&self, cands: &[&str], key: &str) -> Result<Option<Vec<f64>>, TinyLmError> {
        self.rerank_ll_at(cands, key, RerankContext::default())
    }

    /// docs/spec/prediction.md §3.3 step 8: the LLs of any number of candidates under one key, through the rerank jobs' shared-prefix path on the
    /// default backend, but in the prediction row's own scratch (`pred_scratch`, made on first use), so a rerank job never misses its scratch because of
    /// the row. Unlike `rerank_ll` it does not require two candidates or cut to `TOPK`; like it, versions 1 to 4 read the key's `SENTINEL` as the
    /// empty k. `None` when the row's scratch is in use (another row job of an engine sharing this model): the row keeps step 7's order. In the
    /// current epoch (`ll_pred_at`).
    pub fn ll_pred(&self, cands: &[&str], key: &str) -> Option<Result<Vec<f64>, TinyLmError>> {
        self.ll_pred_at(cands, key, self.pred_epoch())
    }

    /// `ll_pred` for a row planned in `epoch` (`pred_epoch` when it was planned): `None` as well when an engine has cleared its left text since
    /// (docs/spec/privacy.md §5.2), so the planned text is neither scored nor kept. The prefix the call computes is kept in the row's scratch
    /// (`PredCache`), and the next call computes only what its prefixes do not share with it (the K/V rows of the shared part are the same numbers,
    /// so the LLs are bit for bit those of a fresh scratch; on Apple Accelerate this holds for `d >= APPLE_PREFIX_KV_MIN_D`, the models it is used
    /// for).
    pub fn ll_pred_at(&self, cands: &[&str], key: &str, epoch: u64) -> Option<Result<Vec<f64>, TinyLmError>> {
        self.ll_pred_at_with_hook(cands, key, epoch, || {})
    }

    /// `ll_pred_at`, calling `locked` right after it takes the row's scratch (a test clears the left text there).
    pub(in crate::tinylm) fn ll_pred_at_with_hook(
        &self,
        cands: &[&str],
        key: &str,
        epoch: u64,
        locked: impl FnOnce(),
    ) -> Option<Result<Vec<f64>, TinyLmError>> {
        // Before anything else, so a stale call is `None` whatever its candidates are.
        let stale = || self.pred_epoch.load(std::sync::atomic::Ordering::SeqCst) != epoch;
        if stale() {
            return None;
        }
        let k = if key == SENTINEL && self.left_len.is_none() { "" } else { key };
        let mut seqs = Vec::with_capacity(cands.len());
        for c in cands {
            match self.sequence_inner(k, c, false) {
                Ok(q) => seqs.push(q),
                Err(e) => return Some(Err(e)),
            }
        }
        if seqs.iter().all(|(q, st)| q.len() <= *st) {
            return Some(Ok(vec![0.0; seqs.len()]));
        }
        let mut g = match self.pred_scratch.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut g = e.into_inner();
                self.pred_scratch.clear_poison();
                // A call that stopped part way may have left the cache half written: it is not reused.
                if let Some(c) = g.as_mut().and_then(|s| s.pred.as_mut()) {
                    c.forget();
                }
                g
            }
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        g.get_or_insert_with(Scratch::default);
        // A loan on the row's slot, so a `trim_memory` that finds it in use drops it on return (SEC-3A-01), and a `forget_pred_prefix` that finds it
        // in use forgets the cache on return; made before the epoch is checked again, so giving up there returns it too.
        let mut loan =
            ScratchLoan::Locked { slot: &self.pred_scratch, guard: Some(g), pred_epoch: Some(&self.pred_epoch) };
        locked();
        if stale() {
            return None;
        }
        let c = loan.as_mut().pred.get_or_insert_with(|| PredCache::new(self.layers.len(), self.d, self.ctx, epoch));
        if c.epoch != epoch {
            c.forget();
            c.epoch = epoch;
        }
        // A row's start offers at most `PREDICT_MAX` words: one chunk. A direct caller's larger set goes in chunks of that size, so the logits of one
        // call stay bounded.
        let mut out = Vec::with_capacity(seqs.len());
        for part in seqs.chunks(crate::predict::PREDICT_MAX) {
            if part.iter().all(|(q, st)| q.len() <= *st) {
                out.resize(out.len() + part.len(), 0.0);
                continue;
            }
            match self.shared_prefix_ll(self.logits_backend(), part, loan.as_mut(), true, || {}) {
                Ok(ll) => out.extend(ll),
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(out))
    }

    /// docs/spec/privacy.md §5.2: the current epoch of the row's cache (a row job is planned in it).
    pub fn pred_epoch(&self) -> u64 {
        self.pred_epoch.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// docs/spec/prediction.md §3.3 step 8: whether a rerank job of any engine sharing this model is planned, waiting or running
    /// (`RerankPending`); the prediction row then leaves the model alone.
    pub fn rerank_pending(&self) -> bool {
        self.rerank_pending.load(std::sync::atomic::Ordering::SeqCst) > 0
    }

    /// docs/spec/privacy.md §5.2: an engine clears its left text (send, Esc, reset, an empty `set_left_context`, …): a new epoch, so a row job planned
    /// before does not run the model, and the row's cache is forgotten (no reuse, every token slot zeroed) now, or, when a row job holds the row's
    /// scratch, by its loan on return. Non-blocking; the scratch itself stays.
    pub fn forget_pred_prefix(&self) {
        self.pred_epoch.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        forget_pred_in(&self.pred_scratch, &self.pred_epoch);
        forget_pred_in(&self.scratch, &self.pred_epoch);
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn rerank_ll_with(
        &self,
        be: Backend,
        cands: &[&str],
        k: &str,
    ) -> Result<Vec<f64>, TinyLmError> {
        self.rerank_ll_with_hook(be, cands, k, || {})
    }

    /// Reclaim cached inference working memory (`Scratch`, `pred_scratch`, and `WeightScratchSlot`;
    /// `docs/spec/semantic-rerank.md` §2.4, `SEC-3A-01`, `SEC-3B-05`). Non-blocking and safe to call
    /// concurrently with reranks.
    /// Speed first on Apple also marks every unpinned slab `VM_PURGABLE_EMPTY` (its pages go back at once and the next use restores it); the
    /// mapping stays (clean file pages the system reclaims itself; the reranks and predictions in flight hold slices of it).
    pub fn trim_memory(&self) {
        self.scratch.drop_or_arm();
        self.pred_scratch.drop_or_arm();
        self.weight_scratch.drop_or_arm();
    }

    #[cfg(test)]
    pub(crate) fn has_scratch(&self) -> bool {
        self.scratch.has()
    }

    /// Test hook: how many tokens of prefix the row's scratch keeps (0 without a scratch).
    #[cfg(test)]
    pub(crate) fn pred_kept_len(&self) -> usize {
        self.pred_scratch.lock().map_or(0, |g| g.as_ref().and_then(|s| s.pred.as_ref()).map_or(0, |c| c.len))
    }

    #[cfg(test)]
    pub(crate) fn has_pred_scratch(&self) -> bool {
        self.pred_scratch.has()
    }

    #[cfg(test)]
    pub(crate) fn has_weight_scratch(&self) -> bool {
        self.weight_scratch.has()
    }

    pub(in crate::tinylm) fn borrow_weight_scratch(&self) -> WeightScratchLoan<'_> {
        let make = || WeightScratch::new(self);
        match self.weight_scratch.cell.try_lock() {
            Ok(mut g) => {
                g.get_or_insert_with(make);
                WeightScratchLoan::Locked { slot: &self.weight_scratch, guard: Some(g) }
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut g = e.into_inner();
                *g = None;
                self.weight_scratch.cell.clear_poison();
                g.get_or_insert_with(make);
                WeightScratchLoan::Locked { slot: &self.weight_scratch, guard: Some(g) }
            }
            Err(std::sync::TryLockError::WouldBlock) => WeightScratchLoan::Temp(make()),
        }
    }

    pub(in crate::tinylm) fn borrow_scratch(&self) -> ScratchLoan<'_> {
        let mut g = match self.scratch.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut g = e.into_inner();
                self.scratch.clear_poison();
                *g = None;
                g
            }
            Err(std::sync::TryLockError::WouldBlock) => return ScratchLoan::Temp(Scratch::default()),
        };
        g.get_or_insert_with(Scratch::default).sync_tree(self.pred_epoch());
        ScratchLoan::Locked { slot: &self.scratch, guard: Some(g), pred_epoch: Some(&self.pred_epoch) }
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn rerank_ll_with_hook(
        &self,
        be: Backend,
        cands: &[&str],
        k: &str,
        between_passes: impl FnOnce(),
    ) -> Result<Vec<f64>, TinyLmError> {
        self.score_tree(be, cands, k, RerankContext::default(), between_passes)
    }

    pub(crate) fn warm_rerank(&self, key: &str, epoch: u64) -> Result<(), TinyLmError> {
        if self.rerank_pending() || epoch != self.pred_epoch() {
            return Ok(());
        }
        let mut loan = self.borrow_scratch();
        if !matches!(loan, ScratchLoan::Locked { .. }) || epoch != self.pred_epoch() {
            return Ok(());
        }
        let (mut tokens, start) = self.sequence(key, "")?;
        // A lookahead target requests the last prefix logit; the target itself is never cached.
        tokens.push(crate::tinylm::BOS);
        let mut seqs = [(tokens, start)];
        let context = RerankContext { epoch: Some(epoch), ..Default::default() };
        let result = self.prefix_tree_ll(self.logits_backend(), &seqs, loan.as_mut(), context, || {});
        seqs[0].0.fill(0);
        std::hint::black_box(&seqs);
        result.map(|_| ())
    }

    pub(in crate::tinylm) fn score_tree(
        &self,
        be: Backend,
        cands: &[&str],
        k: &str,
        context: RerankContext,
        between_passes: impl FnOnce(),
    ) -> Result<Vec<f64>, TinyLmError> {
        let append_eos = self.use_eos && !context.omit_eos;
        let seqs = cands.iter().map(|c| self.sequence_inner(k, c, append_eos)).collect::<Result<Vec<_>, _>>()?;
        if seqs.iter().all(|(q, st)| q.len() <= *st) {
            return Ok(vec![0.0; seqs.len()]);
        }
        let mut loan = self.borrow_scratch();
        let epoch = context.epoch.filter(|&e| e == self.pred_epoch() && matches!(loan, ScratchLoan::Locked { .. }));
        self.prefix_tree_ll(be, &seqs, loan.as_mut(), RerankContext { epoch, ..context }, between_passes)
    }
}

/// Which of `cands` (the n-gram's first candidates of one stretch; `syl` are the readings its first one used, `Lexicon::path_readings`) the rerank must not choose (docs/spec/decoder.md §3.6
/// docs/spec/decoder.md §7): the hand-added words (`ManualSet`) that the first candidate holds on their syllables are protected, and a candidate that does not hold
/// every one of them at the same place is masked. A manual word on other syllables, or that the first candidate does not hold, protects nothing; with nothing
/// protected no candidate is masked. The first candidate holds all it protects, so it is never masked. The one place this is decided: the engine calls it
/// once when it makes a rerank job and the evaluation CLI once per row, always with the decoder's order (its first candidate the base), and hand the result to
/// `rerank` / `rerank_colloquial` (permuted with the pool order of docs/spec/semantic-rerank.md §3.1.1 when that applies).
/// `alone`: no text touches the stretch, so a first candidate that is a word marked `whole` is protected too.
pub fn manual_mask(syl: &[String], cands: &[&str], manual: &ManualSet, alone: bool) -> Vec<bool> {
    let mut masked = vec![false; cands.len()];
    let Some(first) = cands.first().filter(|_| !manual.is_empty()) else { return masked };
    let first: Vec<char> = first.chars().collect();
    let mut protected: Vec<(usize, &[char])> = Vec::new();
    for (w, r) in manual.iter() {
        for i in 0..(syl.len() + 1).saturating_sub(r.len()) {
            if syl[i..i + r.len()] == *r && first.get(i..i + w.len()) == Some(w) {
                protected.push((i, w));
            }
        }
    }
    if alone && manual.has_whole(&first, syl) {
        protected.push((0, &first));
    }
    if protected.is_empty() {
        return masked;
    }
    for (m, c) in masked.iter_mut().zip(cands) {
        let c: Vec<char> = c.chars().collect();
        *m = !protected.iter().all(|&(i, w)| c.get(i..i + w.len()) == Some(w));
    }
    masked
}

/// The S7a fusion with the S7e gate, tools/lib/fusegrid.py `pick` with its `delta`: the index of the chosen
/// candidate. Fewer than two candidates, or an n-gram margin (first minus second) of at least `tau`, keeps the first; otherwise
/// j = the highest s = `ng + alpha * ll` (ties to the better n-gram rank), and j replaces the first only when `s[j] - s[0] >= delta`.
/// Delta 0 is the S7a rule.
pub fn pick(ng: &[f64], ll: &[f64], alpha: f64, tau: f64, delta: f64) -> usize {
    pick_masked(ng, ll, alpha, tau, delta, &[], &[])
}

/// `pick` where the candidates `masked` marks (`manual_mask`; a missing entry is false) cannot be chosen, and with the sentence-start learning
/// term `learn` (docs/spec/learning.md §7.4, §7.5; empty or all equal: none). The threshold `ng[0] - ng[1] >= tau`
/// and every score are those of the whole list; the first candidate is never masked, so there is always one to choose.
///
/// `learn[i]` is the learning term of candidate `i` (`Learning::term`; a missing entry is 0): candidate `i` scores `ng + alpha * ll + (learn[i] - learn[0])`, relative to the
/// first like the colloquial term. When the first minus second n-gram margin is `tau` or more and a candidate that can be chosen has
/// `learn[i] > learn[0]`, only such candidates may replace the first (a taught choice would otherwise be out of reach exactly where the n-gram
/// is sure), and by `delta` like any other; the others are out. Without a learned candidate nothing changes, and with `learn` all 0 every result is the
/// one `pick` always gave.
pub fn pick_masked(ng: &[f64], ll: &[f64], alpha: f64, tau: f64, delta: f64, masked: &[bool], learn: &[f64]) -> usize {
    pick_masked_penalized(ng, ll, alpha, tau, delta, masked, learn, &[])
}

/// Like [`pick_masked`], subtracting `GAMMA_SPLIT * broken[i]` from each non-anchor candidate `i >= 1`
/// (`broken.get(i).copied().unwrap_or(0)`). `s0`, `sure`, `taught(i)`, `usable(i)`, and `best_s - s0 >= delta`
/// are unchanged.
#[allow(clippy::too_many_arguments)]
pub fn pick_masked_penalized(
    ng: &[f64],
    ll: &[f64],
    alpha: f64,
    tau: f64,
    delta: f64,
    masked: &[bool],
    learn: &[f64],
    broken: &[u16],
) -> usize {
    if ng.len() < 2 {
        return 0;
    }
    let l = |i: usize| learn.get(i).copied().unwrap_or(0.0);
    let usable = |i: usize| masked.get(i) != Some(&true);
    let sure = ng[0] - ng[1] >= tau;
    let taught = |i: usize| l(i) > l(0);
    if sure && !(1..ng.len()).any(|i| usable(i) && taught(i)) {
        return 0;
    }
    let s0 = ng[0] + alpha * ll[0];
    let (mut best, mut best_s) = (0, s0);
    for i in 1..ng.len() {
        if !usable(i) || (sure && !taught(i)) {
            continue;
        }
        let bc = broken.get(i).copied().unwrap_or(0) as f64;
        let s = ng[i] + alpha * ll[i] + (l(i) - l(0)) - GAMMA_SPLIT * bc;
        if s > best_s {
            (best, best_s) = (i, s);
        }
    }
    if best_s - s0 >= delta { best } else { 0 }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_scores_and_eligible(
    ng: &[f64],
    ll: &[f64],
    alpha: f64,
    tau: f64,
    masked: &[bool],
    learn: &[f64],
    broken: &[u16],
) -> (Vec<f64>, Vec<bool>) {
    let n = ng.len().min(ll.len());
    let l = |i: usize| learn.get(i).copied().unwrap_or(0.0);
    let usable = |i: usize| masked.get(i) != Some(&true);
    let sure = n >= 2 && ng[0] - ng[1] >= tau;
    let taught = |i: usize| l(i) > l(0);
    let mut scores = Vec::with_capacity(n);
    let mut eligible = Vec::with_capacity(n);
    if n > 0 {
        scores.push(ng[0] + alpha * ll[0]);
        eligible.push(true);
    }
    for i in 1..n {
        let bc = broken.get(i).copied().unwrap_or(0) as f64;
        scores.push(ng[i] + alpha * ll[i] + (l(i) - l(0)) - GAMMA_SPLIT * bc);
        eligible.push(usable(i) && (!sure || taught(i)));
    }
    (scores, eligible)
}
