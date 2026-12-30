use super::pred_job::{PredJob, PredResult};
use super::sinit::Stretch;
use crate::colloquial::{self, Colloquial};
use crate::engine::candidates::Cands;
use crate::engine::composition::PathWord;
use crate::engine::flypy::{FlypyCandMeta, FlypyCandView, FlypyDecodedWord};
use crate::engine::{Engine, EngineError, Key, KeyKind, Layout, MOD_SHIFT, Output, PAGE_SIZE, RerankVocabulary};
use crate::lm::Profile;
use crate::tinylm::trace::{self as tl_trace, TinyLmTraceStats};
use crate::tinylm::{Learning, RerankContext, RerankLevel, TOPK, TinyLm, TinyLmError, fused_scores_and_eligible};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// docs/spec/semantic-rerank.md §6.2: one counter for the whole process, so a job of one engine never matches another engine, nor an engine
/// built later at the same address.
static GENERATION: AtomicU64 = AtomicU64::new(1);

pub(in crate::engine) fn next_generation() -> u64 {
    GENERATION.fetch_add(1, Ordering::Relaxed)
}

/// A word of a job's path as `PathWord` keeps it: (word, lp, demotion delta, syllables, SINIT marker).
pub(in crate::engine) type JobWord = (String, f64, f64, usize, bool, bool);

/// What the small model has to rerank after one change of the composition (docs/spec/semantic-rerank.md §6.1): only owned data and the model, never
/// a borrow of the engine, so it can run on another thread and outlive the engine. Holds input text, so no `Debug`.
pub struct RerankJob {
    pub(in crate::engine) generation: u64,
    pub(in crate::engine) model: Arc<TinyLm>,
    /// The profile's (alpha, tau, delta) at the engine's rerank level when the job was made (docs/spec/semantic-rerank.md §7): an own
    /// Copy value, so a later level or profile change never reaches a job already made (it is stale anyway).
    pub(in crate::engine) params: (f64, f64, f64),
    /// The colloquial term (docs/spec/semantic-rerank.md §4), decided when the job was made: `Some` only for chat (any
    /// strength) and the small model the term was measured with. `None`: the plain `rerank` with `params`.
    pub(in crate::engine) colloquial: Option<Arc<Colloquial>>,
    /// The engine's rerank level when the job was made (docs/spec/semantic-rerank.md §4.4): the colloquial term uses that
    /// level's (alpha, tau, delta), and its fallback the header triple of that level. Copy, like `params`.
    pub(in crate::engine) level: RerankLevel,
    /// 1, or the tests' override (`Engine::set_eps_sinit`) when the job was made: the factor on `EPS_SINIT_FINE`, `EPS_SINIT_MID` and `EPS_SINIT_COARSE`, the sizes of the learning term of the fused score.
    pub(in crate::engine) eps_sinit: f64,
    /// The model's context window can include picked, confirmed or auto-committed text after the external prefix.
    pub(in crate::engine) left: String,
    pub(in crate::engine) external_left_bytes: usize,
    pub(in crate::engine) stretches: Vec<Stretch>,
    /// docs/spec/prediction.md §3.3 step 8: counts this job in `model`'s pending rerank jobs from the moment it is made until it has run (or is
    /// dropped unrun), so the prediction row leaves the model alone meanwhile. Holds no text.
    pub(in crate::engine) pending: crate::tinylm::RerankPending,
}

pub struct RerankWarmup {
    model: Arc<TinyLm>,
    epoch: u64,
    key: String,
}

impl Drop for RerankWarmup {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.key).into_bytes();
        bytes.fill(0);
        std::hint::black_box(bytes);
    }
}

impl RerankWarmup {
    pub fn run_cancellable(self, live: Arc<AtomicU64>, expected: u64) -> Result<(), EngineError> {
        crate::tinylm::cancel::scope(live, expected, || {
            if crate::tinylm::cancel::is_cancelled() {
                return Ok(());
            }
            match self.model.warm_rerank(&self.key, self.epoch) {
                Ok(()) | Err(TinyLmError::Cancelled) => Ok(()),
                Err(_) => Err(EngineError::Internal),
            }
        })
    }
}

/// One stretch's choice: index into the job's paths, and that path when it is not the first.
pub(in crate::engine) struct Choice {
    pub(in crate::engine) at: usize,
    /// The words `path` must still hold at `at..` (the path currently shown in `Engine::path`).
    pub(in crate::engine) expect: Vec<String>,
    pub(in crate::engine) pick: usize,
    /// Index in `paths` currently shown on screen when this job was created.
    pub(in crate::engine) shown: usize,
    pub(in crate::engine) words: Vec<JobWord>,
    /// The context key the stretch was scored with.
    pub(in crate::engine) key: String,
    /// A SINIT learned candidate led the stretch (`b_0 > 0`) and the choice is one with none (`b == 0`): the semantic correction undid the learning.
    pub(in crate::engine) overturned: bool,
    /// Evaluation only: for a stretch with a SINIT learned candidate the small model scored, (`ng[0] - ng[i]`, `alpha * (ll[0] - ll[i])`) of the
    /// best-ranked learned candidate `i` (the anchor itself: (0, 0)); `alpha` is the strength's cell when the colloquial term applies, else the header's.
    pub(in crate::engine) sinit_diag: Option<(f64, f64)>,
}

#[derive(Clone)]
pub struct StretchTrace {
    pub n_cands: usize,
    pub left_chars: usize,
    pub max_cand_chars: usize,
    pub colloquial: bool,
    pub level: u8,
    pub model_ran: bool,
    pub shown: usize,
    pub pick: usize,
    pub changed_pick: bool,
    pub overturned: bool,
    pub stretch_us: u64,
    pub tinylm: Option<TinyLmTraceStats>,
    pub ng: Vec<f64>,
    pub ll: Option<Vec<f64>>,
    pub winner_pos: usize,
    pub delta: f64,
    pub eligible: Vec<bool>,
    pub fused: Option<Vec<f64>>,
}

#[derive(Clone)]
pub struct RerankTrace {
    pub generation: u64,
    pub run_us: u64,
    pub stretches: Vec<StretchTrace>,
}

/// The output of `RerankJob::run`, for `Engine::apply_rerank`. Holds input text, so no `Debug`.
pub struct RerankResult {
    pub(in crate::engine) generation: u64,
    pub(in crate::engine) choices: Vec<Choice>,
    pub(in crate::engine) trace: Option<Box<RerankTrace>>,
}

pub enum RerankOutcome {
    Completed(RerankResult),
    Cancelled(Option<Box<RerankTrace>>),
}

pub struct PreviousCandidates {
    generation: u64,
    path: Vec<PathWord>,
    list: PreviousList,
}

impl PreviousCandidates {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn max_len(&self, ranked_total: u32) -> usize {
        let old = match &self.list {
            PreviousList::Pinyin { len, .. } => *len,
            PreviousList::Flypy(old) => old.cands.list.len(),
        };
        old.max(ranked_total as usize)
    }

    fn wraps(&self) -> bool {
        matches!(&self.list, PreviousList::Flypy(old) if old.cands.vertical && old.cands.ms)
    }

    pub fn uses_page(&self, delta: i8, ranked_total: u32) -> bool {
        (delta > 0 || self.wraps()) && self.max_len(ranked_total) > PAGE_SIZE
    }

    // A rerank can replace only a collapsed list at position zero. A no-op must not undo the new first choice.
    pub fn uses_key(&self, key: Key, ranked_total: u32) -> bool {
        let plain = key.modifiers == 0;
        let flypy = match &self.list {
            PreviousList::Flypy(old) => Some(&old.cands),
            PreviousList::Pinyin { .. } => None,
        };
        let expands = matches!(self.list, PreviousList::Pinyin { expands: true, .. });
        let nav = plain || (key.modifiers == MOD_SHIFT && flypy.is_some());
        let len = self.max_len(ranked_total);
        match key.kind {
            KeyKind::Char | KeyKind::Keypad if plain && matches!(key.ch, '1'..='9') => {
                (key.ch as usize - '1' as usize) < len
            }
            KeyKind::Char if plain && key.ch == '-' => self.uses_page(-1, ranked_total),
            KeyKind::Char if plain && key.ch == '=' => self.uses_page(1, ranked_total),
            KeyKind::Char if plain && key.ch == ']' => expands,
            KeyKind::PageUp if plain => self.uses_page(-1, ranked_total),
            KeyKind::PageDown if plain => self.uses_page(1, ranked_total),
            KeyKind::Left | KeyKind::Up if nav => self.wraps() && len > 1,
            KeyKind::Right if nav => len > 1,
            KeyKind::Down if nav => len > 1 || flypy.is_some_and(|c| !c.vertical),
            KeyKind::Tab if nav => {
                flypy.is_some_and(|c| if c.vertical { c.win_expand && len > PAGE_SIZE } else { len > 1 })
            }
            _ => false,
        }
    }
}

enum PreviousList {
    // Pinyin promotes one sentence in a retained pool; Shuangpin rebuilds the list and its readings.
    Pinyin { pick: usize, len: usize, expands: bool },
    Flypy(Box<PreviousFlypy>),
}

struct PreviousFlypy {
    cands: Cands,
    meta: Vec<FlypyCandMeta>,
    decoded: Vec<FlypyDecodedWord>,
    preedit: String,
    trailing: String,
    promoted: Option<(String, usize)>,
}

impl RerankJob {
    /// Apply the host's model-checked character map only to the retained document prefix.
    pub fn normalize_external_context(&mut self, map: &HashMap<char, char>) -> bool {
        if self.external_left_bytes == 0 || map.is_empty() {
            return false;
        }
        let (external, internal) = self.left.split_at(self.external_left_bytes);
        let mut chars = external.char_indices();
        let Some((start, first)) = chars.find_map(|(i, ch)| map.get(&ch).map(|&mapped| (i, mapped))) else {
            return false;
        };
        let mut left = String::with_capacity(self.left.len());
        left.push_str(&external[..start]);
        left.push(first);
        left.extend(chars.map(|(_, ch)| map.get(&ch).copied().unwrap_or(ch)));
        self.external_left_bytes = left.len();
        left.push_str(internal);
        self.left = left;
        true
    }

    /// docs/spec/semantic-rerank.md §6.3: `TinyLm::rerank` on every stretch in order; a candidate longer than the model's context keeps the first.
    /// A stretch's context key is `context_key` of the left context and the text before it as it will be shown,
    /// i.e. with the earlier stretches' chosen candidates (one stretch: the n-gram text before it, as before). A model declaring a
    /// left-context length L (SJTL0005) gets the last L characters of that same text instead, not through `context_key`
    /// (`TinyLm::key_for_len`, docs/spec/semantic-rerank.md §5.2).
    ///
    /// docs/spec/semantic-rerank.md §3.1.1: with a non-empty `order` the rerank sees the candidates, words, scores `ng + bonus`, `b` and `masked` in that
    /// order (put together here, once per stretch): the gate, the colloquial term, the fusion, delta and the learning term all take the new first
    /// candidate as the anchor, and the chosen position is mapped back to a `paths` index (a position outside `order` is no choice: the new first).
    /// An error of the small model keeps `paths[0]`, the decoder's first, before any mapping. With an empty `order` every list is the stretch's own.
    pub fn run(&self) -> RerankResult {
        self.run_sync(true)
    }

    #[cfg(feature = "bench-isa")]
    pub fn run_uncached(&self) -> RerankResult {
        self.run_sync(false)
    }

    fn run_sync(&self, reuse: bool) -> RerankResult {
        match self.run_inner(reuse) {
            RerankOutcome::Completed(res) => res,
            RerankOutcome::Cancelled(_) => unreachable!("run() executes outside any cancel scope"),
        }
    }

    pub fn run_cancellable(&self, live: Arc<AtomicU64>, expected: u64) -> RerankOutcome {
        crate::tinylm::cancel::scope(live, expected, || self.run_inner(true))
    }

    fn run_inner(&self, reuse: bool) -> RerankOutcome {
        // docs/spec/prediction.md §3.3 step 8: no longer pending once it has run, on every way out (a panic included). A job may run again
        // (`shanjie_rerank_run`); every run counts itself while it runs, so the first run's release does not let the row take the model.
        struct Ran<'a>(&'a crate::tinylm::RerankPending);
        impl Drop for Ran<'_> {
            fn drop(&mut self) {
                self.0.release();
            }
        }
        let _active = crate::tinylm::RerankPending::new(&self.model);
        let _ran = Ran(&self.pending);
        self.run_scoped(reuse.then_some(self.pending.epoch()))
    }

    fn run_scoped(&self, epoch: Option<u64>) -> RerankOutcome {
        let trace_on = tl_trace::is_enabled();
        let t_all = trace_on.then(Instant::now);
        let mut stretch_traces = if trace_on { Vec::with_capacity(self.stretches.len()) } else { Vec::new() };
        let build_trace = |t_all: Option<Instant>, stretches: Vec<StretchTrace>| {
            t_all.map(|t0| {
                Box::new(RerankTrace {
                    generation: self.generation,
                    run_us: t0.elapsed().as_micros() as u64,
                    stretches,
                })
            })
        };
        if crate::tinylm::cancel::is_cancelled() {
            return RerankOutcome::Cancelled(build_trace(t_all, stretch_traces));
        }
        let mut before = self.left.clone();
        let mut choices = Vec::with_capacity(self.stretches.len());
        for (index, s) in self.stretches.iter().enumerate() {
            if crate::tinylm::cancel::is_cancelled() {
                return RerankOutcome::Cancelled(build_trace(t_all, stretch_traces));
            }
            let t_st = trace_on.then(Instant::now);
            before.push_str(&s.gap);
            let surfaces: Vec<String> = s.paths.iter().map(|p| p.iter().map(|w| w.0.as_str()).collect()).collect();
            let view: Vec<usize> = if s.order.is_empty() { (0..s.paths.len()).collect() } else { s.order.clone() };
            let ng: Vec<f64> =
                if s.order.is_empty() { s.ng.clone() } else { view.iter().map(|&i| s.ng[i] + s.bonus[i]).collect() };
            let b: Vec<f64> = view.iter().map(|&i| s.b.get(i).copied().unwrap_or(0.0)).collect();
            let masked: Vec<bool> = view.iter().map(|&i| s.masked.get(i).copied().unwrap_or(false)).collect();
            let mixed_head = |i: usize| s.paths[i].first().is_some_and(|w| w.5);
            let protect_mixed = self.model.use_eos() && view.first().is_some_and(|&i| mixed_head(i));
            let broken: Vec<u16> = view
                .iter()
                .map(|&i| {
                    let extra = u16::from(protect_mixed && !mixed_head(i));
                    s.broken_curated.get(i).copied().unwrap_or(0).saturating_add(extra)
                })
                .collect();
            let cands: Vec<&str> = view.iter().map(|&i| surfaces[i].as_str()).collect();
            let max_cand_chars = cands.iter().take(TOPK).map(|c| c.chars().count()).max().unwrap_or(0);
            let key = self.model.key_for_len(&before, max_cand_chars);
            let learn = Learning { layer: s.layer, b: b.clone(), scale: self.eps_sinit };
            let alpha = if self.colloquial.is_some() { colloquial::cell(self.level).0 } else { self.params.0 };
            let words: Option<Vec<Vec<&str>>> = self
                .colloquial
                .as_ref()
                .map(|_| view.iter().map(|&i| s.paths[i].iter().map(|w| w.0.as_str()).collect()).collect());
            let context = RerankContext { epoch, stretch: Some((index, self.stretches.len())), omit_eos: s.omit_eos };
            let (picked, tl_stats) = tl_trace::scope(|| match (&self.colloquial, &words) {
                (Some(co), Some(words)) => self.model.rerank_colloquial_inner(
                    &ng, &cands, words, &key, co, self.level, &masked, &learn, &broken, true, context,
                ),
                _ => self.model.rerank_inner(&ng, &cands, &key, self.params, &masked, &learn, &broken, true, context),
            });
            let (pick, at, ll) = match picked {
                Ok((p, ll)) => match view.get(p) {
                    Some(&i) => (i, p, ll),
                    None => (view[0], 0, ll),
                },
                Err(TinyLmError::Cancelled) => {
                    return RerankOutcome::Cancelled(build_trace(t_all, stretch_traces));
                }
                Err(_) => (0, 0, None),
            };
            let sinit_diag = ll.as_ref().and_then(|ll| {
                let i = b.iter().position(|&b| b > 0.0)?;
                Some((ng[0] - ng[i], alpha * (ll[0] - ll[i])))
            });
            let pick = if pick < s.paths.len() { pick } else { 0 };
            before.push_str(&surfaces[pick]);
            let pick_words = if pick == s.shown { Vec::new() } else { s.paths[pick].clone() };
            let expect = s.paths[s.shown].iter().map(|w| w.0.clone()).collect();
            let overturned = b.first().is_some_and(|&b0| b0 > 0.0) && b[at] == 0.0;
            if let Some(t0) = t_st {
                let n_top = cands.len().min(TOPK);
                let (delta, eligible, fused) = if let Some(ll_v) = &ll {
                    let n = ll_v.len();
                    let (a, t, d, ll_eff) = match (&self.colloquial, &words) {
                        (Some(co), Some(ws)) => {
                            let col: Vec<f64> = ws[..n].iter().map(|w| co.col(w)).collect();
                            if col.iter().all(|c| c.is_finite()) {
                                let (ca, ct, cd) = colloquial::cell(self.level);
                                (ca, ct, cd, colloquial::fuse(ll_v, &col, ca))
                            } else {
                                let (pa, pt, pd) = self.model.params(Profile::Chat, self.level);
                                (pa, pt, pd, ll_v.clone())
                            }
                        }
                        _ => (self.params.0, self.params.1, self.params.2, ll_v.clone()),
                    };
                    let term = learn.term(ll_v);
                    let (scores, elig) = fused_scores_and_eligible(&ng[..n], &ll_eff, a, t, &masked, &term, &broken);
                    (d, elig, Some(scores))
                } else {
                    (0.0, Vec::new(), None)
                };
                stretch_traces.push(StretchTrace {
                    n_cands: n_top,
                    left_chars: key.chars().count(),
                    max_cand_chars,
                    colloquial: self.colloquial.is_some(),
                    level: self.level as u8,
                    model_ran: ll.is_some(),
                    shown: s.shown,
                    pick,
                    changed_pick: pick != s.shown,
                    overturned,
                    stretch_us: t0.elapsed().as_micros() as u64,
                    tinylm: tl_stats,
                    ng: ng.iter().take(n_top).copied().collect(),
                    ll,
                    winner_pos: at,
                    delta,
                    eligible,
                    fused,
                });
            }
            choices.push(Choice {
                at: s.at,
                expect,
                pick,
                shown: s.shown,
                words: pick_words,
                key,
                overturned,
                sinit_diag,
            });
        }
        let trace = build_trace(t_all, stretch_traces);
        if crate::tinylm::cancel::is_cancelled() {
            return RerankOutcome::Cancelled(trace);
        }
        RerankOutcome::Completed(RerankResult { generation: self.generation, choices, trace })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn stretch_count(&self) -> usize {
        self.stretches.len()
    }

    /// Test hook: every stretch's `lm::pool_order` (indices into the candidates of `candidates()`, the rerank's first candidate first; empty when the
    /// pool is not reordered). Rust only, not in shanjie.h.
    pub fn pool_order(&self) -> Vec<Vec<usize>> {
        self.stretches.iter().map(|s| s.order.clone()).collect()
    }

    /// Test hook: every stretch's context recurrence weight on the pool (`RecurGrams::pool_bonus`), in the candidates' order. Rust only, not in shanjie.h.
    pub fn pool_bonus(&self) -> Vec<Vec<f64>> {
        self.stretches.iter().map(|s| s.bonus.clone()).collect()
    }

    /// Every stretch's candidate texts, in the job's order (the n-gram first, then the rest of the pool): what the small model is asked
    /// to choose among. The tests read it; the job does not change.
    pub fn candidates(&self) -> Vec<Vec<String>> {
        self.stretches
            .iter()
            .map(|s| s.paths.iter().map(|p| p.iter().map(|w| w.0.as_str()).collect()).collect())
            .collect()
    }

    /// Every stretch's SINIT weights `b_i`, in the candidates' order (docs/spec/learning.md §7.4); the tests read them, the job does not change.
    pub fn sinit_weights(&self) -> Vec<Vec<f64>> {
        self.stretches.iter().map(|s| s.b.clone()).collect()
    }

    /// Every stretch's n-gram scores of its candidates, in the candidates' order (what the unlifted pool of docs/spec/learning.md §7.2 is tested against); the tests
    /// read them, the job does not change.
    pub fn ng_scores(&self) -> Vec<Vec<f64>> {
        self.stretches.iter().map(|s| s.ng.clone()).collect()
    }

    /// The most characters any candidate of any stretch has (composition-cap: at most `ctx - 3`, so none ends in `TooLong`).
    pub fn max_candidate_chars(&self) -> usize {
        self.stretches
            .iter()
            .flat_map(|s| &s.paths)
            .map(|p| p.iter().map(|w| w.0.chars().count()).sum())
            .max()
            .unwrap_or(0)
    }
}

impl RerankResult {
    /// The chosen index of each stretch, in composition order (0 = the n-gram first).
    pub fn picks(&self) -> Vec<usize> {
        self.choices.iter().map(|c| c.pick).collect()
    }

    /// How many stretches the semantic correction took a SINIT learned candidate away from (`Choice::overturned`); the evaluation replay counts it.
    pub fn sinit_overturned(&self) -> usize {
        self.choices.iter().filter(|c| c.overturned).count()
    }

    /// Evaluation only (`shanjie-replay --sinit-stretches`): `Choice::sinit_diag` of every stretch that has one, in composition order.
    pub fn sinit_diag(&self) -> Vec<(f64, f64)> {
        self.choices.iter().filter_map(|c| c.sinit_diag).collect()
    }

    /// The context key each stretch was scored with, in composition order (holds input text: never log it).
    pub fn keys(&self) -> Vec<String> {
        self.choices.iter().map(|c| c.key.clone()).collect()
    }

    pub fn trace(&self) -> Option<&RerankTrace> {
        self.trace.as_deref()
    }
}

// docs/spec/semantic-rerank.md §6.3: the thread guarantees come from the types themselves, never from an `unsafe impl`.
const _: () = {
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    #[allow(dead_code)]
    fn assertions() {
        send::<TinyLm>();
        sync::<TinyLm>();
        send::<RerankJob>();
        send::<RerankResult>();
        send::<RerankOutcome>();
        // docs/spec/prediction.md §12.1: the prediction row's job runs on another thread, so it holds only what is `Send`.
        send::<PredJob>();
        send::<PredResult>();
    }
};

impl Engine {
    pub fn rerank_warmup(&self, map: Option<&HashMap<char, char>>) -> Option<RerankWarmup> {
        let model = self.tinylm.as_ref()?;
        if !self.jobs_on() || model.boundary_k().is_none() {
            return None;
        }
        let epoch = model.pred_epoch();
        let normalized;
        let before = if let Some(map) = map.filter(|m| !m.is_empty()) {
            normalized = self.left_full.chars().map(|c| map.get(&c).copied().unwrap_or(c)).collect::<String>();
            &normalized
        } else {
            &self.left_full
        };
        let key = model.key_for_len(before, 2);
        if key.chars().count() < crate::tinylm::PRED_KEY_STEP {
            return None;
        }
        Some(RerankWarmup { model: model.clone(), epoch, key })
    }

    pub fn rerank_vocabulary(&self) -> Option<RerankVocabulary> {
        self.tinylm.clone().map(RerankVocabulary)
    }

    /// A context policy change retires pending work without decoding or changing the current screen.
    pub fn invalidate_rerank(&mut self) {
        if let Some(model) = &self.tinylm {
            model.forget_pred_prefix();
        }
        let generation = next_generation();
        if let Some((held_generation, _)) = &mut self.held.texts
            && *held_generation == self.generation
        {
            *held_generation = generation;
        }
        self.generation = generation;
        self.rerank_job = None;
        if let Some(preview) = &mut self.pred_preview {
            preview.rerank = None;
        }
    }

    pub fn rerank_generation(&self) -> u64 {
        self.generation
    }

    /// The job of the last change, if it has one (none without a model, with rerank or demotion off, or with nothing to rerank).
    pub fn take_rerank_job(&mut self) -> Option<RerankJob> {
        self.rerank_job.take()
    }

    pub fn apply_rerank(&mut self, r: RerankResult) -> Result<Option<Output>, EngineError> {
        self.apply_rerank_inner(r, false).map(|(out, _)| out)
    }

    pub fn apply_polled_rerank(
        &mut self,
        r: RerankResult,
    ) -> Result<(Option<Output>, Option<PreviousCandidates>), EngineError> {
        self.apply_rerank_inner(r, true)
    }

    pub fn current_output(&self) -> Output {
        self.view(true, String::new())
    }

    fn take_previous_candidates(&mut self, pick: usize) -> Option<PreviousCandidates> {
        let list = match self.layout {
            Layout::Pinyin if pick < self.pinyin.rerank_pool.len() => PreviousList::Pinyin {
                pick,
                len: self.pinyin.cands.len(),
                expands: !self.ascii && !self.pinyin.cand_vertical,
            },
            Layout::Flypy => PreviousList::Flypy(Box::new(PreviousFlypy {
                cands: self.cands.take()?,
                meta: std::mem::take(&mut self.flypy.cand_meta),
                decoded: std::mem::take(&mut self.flypy.decoded),
                preedit: std::mem::take(&mut self.flypy.preedit_unconfirmed),
                trailing: self.flypy.trailing_raw.clone(),
                promoted: self.flypy.promoted_mixed.take(),
            })),
            _ => return None,
        };
        Some(PreviousCandidates { generation: self.generation, path: self.path.clone(), list })
    }

    pub fn restore_candidates(&mut self, previous: PreviousCandidates) -> bool {
        if previous.generation != self.generation {
            return false;
        }
        self.path = previous.path;
        match previous.list {
            PreviousList::Pinyin { pick, .. } => {
                self.pinyin.rerank_pool[..=pick].rotate_left(1);
                self.pinyin.rebuild_cands();
            }
            PreviousList::Flypy(old) => {
                self.flypy_restore_last_en_own();
                self.cands = Some(old.cands);
                self.flypy.cand_meta = old.meta;
                self.flypy.decoded = old.decoded;
                self.flypy.preedit_unconfirmed = old.preedit;
                self.flypy.trailing_raw = old.trailing;
                self.flypy.promoted_mixed = old.promoted;
                self.flypy_sync_mixed_casing();
            }
        }
        true
    }

    fn apply_rerank_inner(
        &mut self,
        r: RerankResult,
        keep_previous: bool,
    ) -> Result<(Option<Output>, Option<PreviousCandidates>), EngineError> {
        let cands_ok = self.punct_popup.is_none()
            && match self.layout {
                Layout::Flypy => {
                    self.flypy.en_run.is_empty()
                        && self.cands.as_ref().is_none_or(|c| c.sel == 0 && c.first == 0 && !c.expanded)
                }
                Layout::Pinyin => self.pinyin.sel == 0 && self.pinyin.grid_top.is_none() && self.pinyin.has_cands(),
                _ => self.cands.is_none(),
            };
        if r.generation != self.generation {
            return Ok((None, None));
        }
        if !cands_ok {
            self.held.texts = None;
            return Ok((None, None));
        }
        if let Some(preview) = &mut self.pred_preview {
            preview.rerank = Some(r);
            return Ok((None, None));
        }
        let holds = |c: &Choice| {
            self.path.get(c.at..c.at + c.expect.len()).is_some_and(|ws| ws.iter().map(|w| &w.word).eq(c.expect.iter()))
        };
        let held = self.held.texts.take().is_some();
        if !r.choices.iter().all(holds) {
            return Ok((held.then(|| self.current_output()), None));
        }
        let changes: Vec<Choice> = r.choices.into_iter().filter(|c| c.pick != c.shown).collect();
        if changes.is_empty() {
            return Ok((held.then(|| self.current_output()), None));
        }
        let flypy_pick = self.flypy.rerank_readings.get(changes[0].pick).cloned();
        let pinyin_pick = changes[0].pick;
        // docs/spec/prediction.md §12.4: a row still owed is computed from the path as it is now, before the path changes, so the test below (is there a
        // row to recompute) answers as it does without `set_pred_async`.
        self.catch_up_pred();
        // Renew generation once a change is committed so re-applying the same job (even if re-run via C ABI) is always SHANJIE_NO_CHANGE.
        self.generation = next_generation();
        let view = self.cands.as_ref().map_or(
            FlypyCandView { vertical: self.cand_vertical, ms: self.key_scheme == 1, win_expand: self.vertical_expand },
            |c| FlypyCandView { vertical: c.vertical, ms: c.ms, win_expand: c.win_expand },
        );
        let previous = if keep_previous { self.take_previous_candidates(pinyin_pick) } else { None };
        // Right to left, so the earlier ranges still point at their words.
        for c in changes.into_iter().rev() {
            self.path.splice(
                c.at..c.at + c.expect.len(),
                c.words.into_iter().map(|(word, lp, delta, syllables, sinit, mixed)| PathWord {
                    word,
                    lp,
                    sinit,
                    is_punct: false,
                    delta,
                    syllables,
                    mixed,
                }),
            );
        }
        if self.layout == Layout::Flypy {
            self.flypy_restore_last_en_own();
            let decoded_text: String = self.path.iter().map(|p| p.word.as_str()).collect();
            self.flypy.decoded = match flypy_pick {
                Some(words_with_r) => words_with_r
                    .into_iter()
                    .map(|(word, span_len, reading, is_mixed)| FlypyDecodedWord { word, span_len, reading, is_mixed })
                    .collect(),
                None => self
                    .path
                    .iter()
                    .map(|p| FlypyDecodedWord {
                        word: p.word.clone(),
                        span_len: p.syllables,
                        reading: Vec::new(),
                        is_mixed: p.mixed,
                    })
                    .collect(),
            };
            self.flypy_sync_mixed_casing();
            self.flypy.preedit_unconfirmed = format!("{decoded_text}{}", self.flypy.trailing_raw);
            let segs = crate::flypy::segment_with(&self.shuangpin_scheme, &self.flypy.raw_buf);
            let total_span: usize = self.flypy.decoded.iter().map(|w| w.span_len).sum();
            let decoded_n = total_span.min(crate::flypy::valid_prefix_len(&segs));
            let promo = self.rebuild_flypy_cands(&segs, decoded_n, &decoded_text, None, view);
            if let Some((word, new_consumed)) = self.flypy_apply_cand_promo(promo, segs.len()) {
                if new_consumed == 0 {
                    self.flypy.preedit_unconfirmed = self.flypy.raw_buf.clone();
                } else {
                    self.flypy.trailing_raw.clear();
                    self.flypy.preedit_unconfirmed = word;
                }
            }
        } else if self.layout == Layout::Pinyin {
            if pinyin_pick < self.pinyin.rerank_pool.len() {
                self.pinyin.rerank_pool[..=pinyin_pick].rotate_right(1);
                self.pinyin.rebuild_cands();
            }
        } else {
            self.display = self.path.iter().map(|p| p.word.as_str()).collect();
            self.prev_reranked = true;
            self.mixed_sync();
            if !self.pred.is_empty() {
                self.refresh_pred();
            }
        }
        Ok((Some(self.handled()?), previous))
    }
}
