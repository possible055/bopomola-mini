use super::rerank::next_generation;
use crate::digits::DigitTable;
use crate::engine::composition::{EnWords, LmState, Pred, EN_WORD_KEY};
use crate::engine::zhuyin::DigitCache;
use crate::engine::{Engine, EngineError, Output, PREDICT_LONG_CAP, PREDICT_MAX};
use crate::english_next::EnglishTable;
use crate::learn::EN_PREFIX;
use crate::lm::{PredCtx, Scoring};
use crate::predict::{
    predict_capped_in, predict_digits_capped, predict_english_capped_in, predict_next_word, Mode, Unit,
};
use crate::tinylm::trace::{self as tl_trace, TinyLmTraceStats};
use crate::tinylm::TinyLm;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// Maximum unlearned next-word candidates passed to `TinyLm::ll_pred` in chain mode (`PRED-CHAIN-2`).
pub(in crate::engine) const PREDICT_CHAIN_MODEL_K: usize = 16;
/// Minimum slots reserved for next-word candidates before trailing long extensions (`PRED-CHAIN-2`).
pub(in crate::engine) const PREDICT_CHAIN_NEXT_MIN: usize = 6;
/// Maximum trailing slots reserved for long extensions from the previous word's start (`PRED-CHAIN-2`).
pub(in crate::engine) const PREDICT_CHAIN_EXT_CAP: usize = 3;
/// Blend factor for statistical `Bigram+Trigram` score in chain-mode TinyLM fusion (`PRED-CHAIN-2`).
pub(in crate::engine) const CHAIN_BI_BLEND: f64 = 0.4;

/// Which part of the row a query feeds (docs/spec/prediction.md §3.1, §3.3): the long starts, the cursor start, one cut of the abbreviation composer's
/// cursor start (the cuts are merged, docs/spec/prediction.md §6), or a position inside a word.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::engine) enum PGroup {
    Long,
    Cursor,
    Cut,
    Mid,
    Next,
}

/// docs/spec/prediction.md §3.3 step 8: the items no record weighs keep their places behind the learned ones and are ordered among themselves by the
/// small model's log10 P per character (`scores`, made by the job; stable: equal values keep the order of step 7). A row with an English item
/// (§3.5), fewer than two unlearned items, or an item the job did not score is left as step 7 made it.
pub(in crate::engine) fn order_pred_by_model(all: &mut Vec<Pred>, scores: &HashMap<(usize, String), f64>) {
    let learned = all.iter().take_while(|p| p.weight > 0.0).count();
    if all.len() - learned < 2 || all.iter().any(|p| p.key == EN_WORD_KEY || p.key.starts_with(EN_PREFIX)) {
        return;
    }
    let Some(v) =
        all[learned..].iter().map(|p| scores.get(&(p.start, p.word.clone())).copied()).collect::<Option<Vec<f64>>>()
    else {
        return;
    };
    let mut tail: Vec<(f64, Pred)> = v.into_iter().zip(all.drain(learned..)).collect();
    tail.sort_by(|a, b| b.0.total_cmp(&a.0));
    all.extend(tail.into_iter().map(|(_, p)| p));
}

/// docs/spec/prediction.md §3.3 steps 2 to 7 on what the queries returned, each item weighed by `weight` (0 for a start whose gate is shut): the row
/// before step 8. `finish_pred` weighs with the learner; the job (`PredJob::score_hits`) with the weights the plan copied (`PQuery::weights`), the
/// same numbers, to score only the items that end up in the row.
pub(in crate::engine) fn assemble_row(
    qs: &[PQuery],
    hits: &[Vec<PHit>],
    weight: &dyn Fn(&PQuery, &PHit) -> f64,
) -> Vec<Pred> {
    // Step 2: keep the slice-1 window and anything learned; the index counts before step 3 filters.
    let weigh = |q: &PQuery, i: usize, h: &PHit| -> Option<Pred> {
        let weight = weight(q, h);
        (i < PREDICT_MAX || weight > 0.0).then(|| Pred {
            word: h.word.clone(),
            reading: h.reading.clone(),
            start: q.start,
            key: q.key.clone(),
            weight,
            from_next: false,
        })
    };
    let items = |q: &PQuery, hits: &[PHit]| -> Vec<Pred> {
        hits.iter().enumerate().filter_map(|(i, h)| weigh(q, i, h)).filter(|p| p.word != q.shown).collect()
    };
    let (mut long, mut cursor_items, mut mid_items) = (Vec::new(), Vec::new(), Vec::new());
    let mut cuts: HashMap<String, (Pred, &PHit)> = HashMap::new();
    for (q, hits) in qs.iter().zip(hits) {
        match q.group {
            PGroup::Long => long.extend(items(q, hits)),
            PGroup::Cursor => cursor_items.extend(items(q, hits)),
            PGroup::Mid => mid_items.extend(items(q, hits)),
            PGroup::Next => {}
            // docs/spec/prediction.md §6: the abbreviation's cuts merge, a word kept once, a successor-class hit before a plain one, then by score.
            PGroup::Cut => {
                for (i, h) in hits.iter().enumerate() {
                    if let Some(p) = weigh(q, i, h).filter(|p| !p.word.is_empty()) {
                        if cuts.get(&h.word).is_none_or(|o| cut_better(h, o.1)) {
                            cuts.insert(h.word.clone(), (p, h));
                        }
                    }
                }
            }
        }
    }
    let mut mixed: Vec<(Pred, &PHit)> = cuts.into_values().collect();
    mixed.sort_by(|a, b| cut_order(a.1, b.1));
    cursor_items.extend(mixed.into_iter().map(|(p, _)| p));
    // Step 4: L keeps the first position of a word and the largest weight of its copies.
    let mut best: HashMap<String, f64> = HashMap::new();
    for p in &long {
        let w = best.entry(p.word.clone()).or_insert(0.0);
        *w = w.max(p.weight);
    }
    let mut words = HashSet::new();
    long.retain(|p| words.insert(p.word.clone()));
    long.iter_mut().for_each(|p| p.weight = best[&p.word]);
    // Step 5: learned items are exempt from the cap of 3 positions; the order inside head and tail is L's, and the
    // stable sort below puts the learned ones first, so a partition gives the same row as "learned, then L[0..3]".
    let (head, tail): (Vec<_>, Vec<_>) =
        long.into_iter().enumerate().partition(|(i, p)| p.weight > 0.0 || *i < PREDICT_LONG_CAP);
    let (head, tail) = (head.into_iter().map(|x| x.1), tail.into_iter().map(|x| x.1));
    let mut all: Vec<Pred> = head.chain(cursor_items).chain(tail).chain(mid_items).collect();
    all.sort_by(|a, b| b.weight.total_cmp(&a.weight)); // step 6: stable
    let mut words = HashSet::new();
    all.retain(|p| words.insert(p.word.clone())); // step 7
    all.truncate(PREDICT_MAX);
    all
}

/// PRED-CHAIN-2 (`hybrid_next_first`, docs/spec/prediction.md §3.4): assemble a zero-key continuation row after selecting a Chinese word.
/// Learned items (Next + Long deduplicated by word, max weight wins, ties prefer Next) come first; remaining slots fill with
/// at least `PREDICT_CHAIN_NEXT_MIN` (6) unlearned Next items (ordered by fused TinyLM score when present, else Bigram+Trigram),
/// reserving up to `PREDICT_CHAIN_EXT_CAP` (3) tail slots for unlearned Long extensions from the previous word's start.
pub(in crate::engine) fn assemble_chain_row(
    qs: &[PQuery],
    hits: &[Vec<PHit>],
    model: Option<&HashMap<(usize, String), f64>>,
    weight: &dyn Fn(&PQuery, &PHit) -> f64,
) -> Vec<Pred> {
    let Some((next_q, next_hits)) = qs.iter().zip(hits).find(|(q, _)| q.group == PGroup::Next) else {
        return Vec::new();
    };
    let long_pair = qs.iter().zip(hits).find(|(q, _)| q.group == PGroup::Long);

    let mut next_items: Vec<(Pred, f64)> = Vec::new();
    let mut next_pos: HashMap<String, usize> = HashMap::new();
    for h in next_hits {
        if h.word.is_empty() || h.word == next_q.shown {
            continue;
        }
        let w = weight(next_q, h);
        if let Some(&idx) = next_pos.get(&h.word) {
            if w > next_items[idx].0.weight {
                next_items[idx].0.weight = w;
                next_items[idx].0.reading = h.reading.clone();
            }
            continue;
        }
        let idx = next_items.len();
        next_pos.insert(h.word.clone(), idx);
        next_items.push((
            Pred {
                word: h.word.clone(),
                reading: h.reading.clone(),
                start: next_q.start,
                key: next_q.key.clone(),
                weight: w,
                from_next: true,
            },
            h.score,
        ));
    }
    if let Some(ws) = &next_q.weights {
        for (reading, word, _) in ws {
            if word.is_empty() || word == &next_q.shown {
                continue;
            }
            let probe = PHit { word: word.clone(), score: 0.0, is_succ: true, reading: reading.clone() };
            let w = weight(next_q, &probe);
            if w <= 0.0 {
                continue;
            }
            if let Some(&idx) = next_pos.get(word) {
                if w > next_items[idx].0.weight {
                    next_items[idx].0.weight = w;
                    next_items[idx].0.reading = reading.clone();
                }
            } else {
                let idx = next_items.len();
                next_pos.insert(word.clone(), idx);
                next_items.push((
                    Pred {
                        word: word.clone(),
                        reading: reading.clone(),
                        start: next_q.start,
                        key: next_q.key.clone(),
                        weight: w,
                        from_next: true,
                    },
                    f64::NEG_INFINITY,
                ));
            }
        }
    }

    let mut long_learned: Vec<Pred> = Vec::new();
    let mut unlearned_ext: Vec<Pred> = Vec::new();
    if let Some((long_q, long_hits)) = long_pair {
        for (i, h) in long_hits.iter().enumerate() {
            if h.word.is_empty() || h.word == long_q.shown {
                continue;
            }
            let w = weight(long_q, h);
            if i >= PREDICT_MAX && w <= 0.0 {
                continue;
            }
            let p = Pred {
                word: h.word.clone(),
                reading: h.reading.clone(),
                start: long_q.start,
                key: long_q.key.clone(),
                weight: w,
                from_next: false,
            };
            if w > 0.0 {
                long_learned.push(p);
            } else {
                unlearned_ext.push(p);
            }
        }
    }

    let mut learned: Vec<Pred> = Vec::new();
    let mut learned_pos: HashMap<String, usize> = HashMap::new();
    let mut unlearned_next: Vec<(Pred, f64)> = Vec::new();
    for (p, stat) in next_items {
        if p.weight > 0.0 {
            let idx = learned.len();
            learned_pos.insert(p.word.clone(), idx);
            learned.push(p);
        } else {
            unlearned_next.push((p, stat));
        }
    }
    for p in long_learned {
        if let Some(&idx) = learned_pos.get(&p.word) {
            if p.weight > learned[idx].weight {
                learned[idx] = p;
            }
        } else {
            let idx = learned.len();
            learned_pos.insert(p.word.clone(), idx);
            learned.push(p);
        }
    }
    learned.sort_by(|a, b| b.weight.total_cmp(&a.weight).then_with(|| b.from_next.cmp(&a.from_next)));
    learned.truncate(PREDICT_MAX);

    let mut out: Vec<Pred> = learned;
    let mut seen: HashSet<String> = out.iter().map(|p| p.word.clone()).collect();
    if out.len() >= PREDICT_MAX {
        return out;
    }

    unlearned_next.retain(|(p, _)| !seen.contains(&p.word));
    if let Some(scores) = model {
        unlearned_next.sort_by(|(a, sa), (b, sb)| {
            let fa = scores.get(&(a.start, a.word.clone())).copied();
            let fb = scores.get(&(b.start, b.word.clone())).copied();
            match (fa, fb) {
                (Some(va), Some(vb)) => vb.total_cmp(&va),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => sb.total_cmp(sa),
            }
        });
    }

    unlearned_ext.retain(|p| !seen.contains(&p.word));

    let rem = PREDICT_MAX - out.len();
    let ext_take = unlearned_ext
        .len()
        .min(PREDICT_CHAIN_EXT_CAP)
        .min(rem.saturating_sub(PREDICT_CHAIN_NEXT_MIN.min(unlearned_next.len())));
    let mut next_rem = rem - ext_take;
    let mut leftover_next: Vec<Pred> = Vec::new();
    for (p, _) in unlearned_next {
        if next_rem > 0 && seen.insert(p.word.clone()) {
            out.push(p);
            next_rem -= 1;
        } else {
            leftover_next.push(p);
        }
    }
    let mut ext_added = 0;
    for p in unlearned_ext {
        if ext_added >= ext_take || out.len() >= PREDICT_MAX {
            break;
        }
        if seen.insert(p.word.clone()) {
            out.push(p);
            ext_added += 1;
        }
    }
    for p in leftover_next {
        if out.len() >= PREDICT_MAX {
            break;
        }
        if seen.insert(p.word.clone()) {
            out.push(p);
        }
    }
    out
}

/// docs/spec/prediction.md §6: of two cuts' hits for one word the one kept: a successor-class hit before a plain one, then the higher score.
pub(in crate::engine) fn cut_better(h: &PHit, o: &PHit) -> bool {
    (h.is_succ && !o.is_succ) || (h.is_succ == o.is_succ && h.score > o.score)
}

/// docs/spec/prediction.md §6: the order of the merged cuts: successor-class hits first, then by score, shorter words, reading, word.
pub(in crate::engine) fn cut_order(a: &PHit, b: &PHit) -> std::cmp::Ordering {
    b.is_succ
        .cmp(&a.is_succ)
        .then(b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal))
        .then_with(|| a.word.chars().count().cmp(&b.word.chars().count()))
        .then_with(|| a.reading.join("-").cmp(&b.reading.join("-")))
        .then_with(|| a.word.cmp(&b.word))
}

/// What a query calls: the general `predict_capped` (with the history word), the digit context's `predict_digits_capped` (with its history word), or
/// `predict_english_capped` for the English token `word` (its follower list is found again in the job's table) and the history word.
pub(in crate::engine) enum PCall {
    General(String),
    Digits(String),
    English(String, String),
    NextWord { u: Option<String>, v: String },
}

/// One start's query: everything `recompute_pred` decided about it on the main thread, up to the call of `predict_*_capped`. Owned data only.
pub(in crate::engine) struct PQuery {
    pub(in crate::engine) group: PGroup,
    /// `Pred::start` of its items.
    pub(in crate::engine) start: usize,
    /// The start's context key (`Pred::key`).
    pub(in crate::engine) key: String,
    /// The text the start's span shows now: an item that spells it is no prediction (docs/spec/prediction.md §3.3 step 1). Empty for a cut.
    pub(in crate::engine) shown: String,
    /// The left context and the display before the start: what the small model reads in front of an item (docs/spec/prediction.md §3.3 step 8).
    /// Empty when the plan cannot order the row with the model (the same condition as `need_weights` in `plan_pred`).
    pub(in crate::engine) before: String,
    /// Whether a record of the learner can match this start (`PREDICT_SCAN` instead of `PREDICT_MAX`); decides whether items are weighed.
    pub(in crate::engine) gate: bool,
    /// docs/spec/prediction.md §3.3 step 8: every weight `learned_weight` can give an item of this start, as (reading, word, weight), so the job can
    /// run steps 2 to 7 itself (`assemble_row`). Empty when the gate is shut; `None` when the gate opened without the record scan (`scan_gate` off).
    pub(in crate::engine) weights: Option<Vec<(Vec<String>, String, f64)>>,
    pub(in crate::engine) call: PCall,
    pub(in crate::engine) units: Vec<Unit>,
    pub(in crate::engine) mode: Mode,
    pub(in crate::engine) limit: usize,
    pub(in crate::engine) max_chars: Option<usize>,
}

/// The queries of one plan, in the order `recompute_pred` runs them: long starts, the cursor start, positions inside words.
pub(in crate::engine) struct PredPlan {
    pub(in crate::engine) qs: Vec<PQuery>,
    /// docs/spec/prediction.md §3.3 step 8: the small model when the plan decided the row is ordered by it; `None` otherwise.
    pub(in crate::engine) model: Option<Arc<TinyLm>>,
    /// docs/spec/privacy.md §5.2: the model's `pred_epoch` when the row was planned; an engine clearing its left text after it moves it on.
    pub(in crate::engine) epoch: u64,
}

/// One entry a `predict_*_capped` call returned. `score` and `is_succ` mean something for a general query only: the cuts of the abbreviation composer
/// are merged by them.
pub(in crate::engine) struct PHit {
    pub(in crate::engine) word: String,
    pub(in crate::engine) score: f64,
    pub(in crate::engine) is_succ: bool,
    pub(in crate::engine) reading: Vec<String>,
}

/// What the prediction row needs from a background thread (docs/spec/prediction.md §12.1): only owned data and `Arc`s, never a borrow of the engine,
/// so it can run on another thread and outlive the engine. Holds input text, so no `Debug`.
pub struct PredJob {
    pub(in crate::engine) generation: u64,
    pub(in crate::engine) st: LmState,
    pub(in crate::engine) cfg: Scoring,
    pub(in crate::engine) dtable: Option<Arc<DigitTable>>,
    pub(in crate::engine) dcache: Option<Arc<DigitCache>>,
    pub(in crate::engine) etable: Option<Arc<EnglishTable>>,
    pub(in crate::engine) ecache: Option<Arc<EnWords>>,
    pub(in crate::engine) plan: Arc<PredPlan>,
    /// The engine's current `pred_gen`: a job that is already stale skips the small model (docs/spec/prediction.md §12.3).
    pub(in crate::engine) live: Arc<std::sync::atomic::AtomicU64>,
    pub(in crate::engine) demote: bool,
}

#[derive(Clone)]
pub struct PredTrace {
    pub generation: u64,
    pub run_us: u64,
    pub index_scan_us: u64,
    pub model_score_us: u64,
    pub query_count: usize,
    pub q_digits: usize,
    pub q_english: usize,
    pub q_general: usize,
    pub q_next_word: usize,
    pub total_hits: usize,
    pub model_scored: bool,
    pub model_skip_reason: &'static str,
    pub tinylm: Option<TinyLmTraceStats>,
}

/// The output of `PredJob::run`, for `Engine::apply_pred_job`. Holds input text, so no `Debug`.
pub struct PredResult {
    pub(in crate::engine) generation: u64,
    pub(in crate::engine) plan: Arc<PredPlan>,
    pub(in crate::engine) hits: Vec<Vec<PHit>>,
    /// docs/spec/prediction.md §3.3 step 8: the small model's log10 P per character of every hit, by (start, word); `None` when the plan did not
    /// ask for it, the job was stale before scoring, or the model returned an error.
    pub(in crate::engine) model: Option<HashMap<(usize, String), f64>>,
    pub(in crate::engine) trace: Option<Box<PredTrace>>,
}

impl PredResult {
    /// Test hook (docs/spec/prediction.md §3.3 step 8): whether the job ran the small model on its hits. Reads only.
    pub fn model_scored(&self) -> bool {
        self.model.is_some()
    }

    pub fn trace(&self) -> Option<&PredTrace> {
        self.trace.as_deref()
    }
}

impl PredJob {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn query_count(&self) -> usize {
        self.plan.qs.len()
    }

    /// docs/spec/prediction.md §12.1: every query's `predict_*_capped`, its entries handed back as they came. Touches no engine; the prediction index was
    /// built when the job was planned, so this never builds it.
    pub fn run(&self) -> PredResult {
        self.run_hooked(&mut |_| {})
    }

    #[inline]
    fn is_stale(&self) -> bool {
        self.live.load(std::sync::atomic::Ordering::Acquire) != self.generation
    }

    /// Test hook (docs/spec/prediction.md §3.3 step 8): `run`, calling `before_start(i)` before the small model may score the i-th start (in
    /// `score_hits`, before its checks), so a test can plan a rerank job or a newer row between two starts.
    #[doc(hidden)]
    pub fn run_hooked(&self, before_start: &mut dyn FnMut(usize)) -> PredResult {
        let trace_on = tl_trace::is_enabled();
        let t_all = trace_on.then(Instant::now);
        let (mut q_digits, mut q_english, mut q_general, mut q_next_word) = (0usize, 0usize, 0usize, 0usize);
        let idx = self.st.capped.predict_index(&self.st.lm);
        let lm = &self.st.lm;
        let hit3 = |(word, _, reading): (String, f64, Vec<String>)| PHit { word, score: 0.0, is_succ: false, reading };
        let cancel = Some((&*self.live, self.generation));
        let mut ctx_cache: HashMap<&str, PredCtx> = HashMap::new();
        let mut hits = Vec::with_capacity(self.plan.qs.len());
        let mut cancelled = false;
        let t_scan = trace_on.then(Instant::now);
        for q in &self.plan.qs {
            if self.is_stale() {
                cancelled = true;
                break;
            }
            let h: Vec<PHit> = match &q.call {
                PCall::Digits(dv) => {
                    q_digits += 1;
                    match (self.dtable.as_deref(), self.dcache.as_deref()) {
                        (Some(t), Some(c)) => predict_digits_capped(
                            idx,
                            lm,
                            t,
                            &c.words,
                            self.cfg,
                            dv,
                            &q.units,
                            q.limit,
                            q.max_chars,
                            cancel,
                        )
                        .into_iter()
                        .map(hit3)
                        .collect(),
                        _ => Vec::new(),
                    }
                }
                PCall::English(word, v) => {
                    q_english += 1;
                    match (self.etable.as_deref().and_then(|t| t.get(word)), self.ecache.as_deref()) {
                        (Some(f), Some(c)) => {
                            let (rows, built) = predict_english_capped_in(
                                idx,
                                lm,
                                f,
                                &c.words,
                                self.cfg,
                                v,
                                &q.units,
                                q.mode,
                                q.limit,
                                q.max_chars,
                                ctx_cache.get(v.as_str()),
                                cancel,
                            );
                            if let Some(pctx) = built {
                                ctx_cache.insert(v.as_str(), pctx);
                            }
                            rows.into_iter().map(hit3).collect()
                        }
                        _ => Vec::new(),
                    }
                }
                PCall::General(v) => {
                    q_general += 1;
                    let (rows, built) = predict_capped_in(
                        idx,
                        lm,
                        self.cfg,
                        v,
                        &q.units,
                        q.mode,
                        q.limit,
                        q.max_chars,
                        ctx_cache.get(v.as_str()),
                        cancel,
                    );
                    if let Some(pctx) = built {
                        ctx_cache.insert(v.as_str(), pctx);
                    }
                    rows.into_iter()
                        .map(|(word, score, is_succ, reading)| PHit { word, score, is_succ, reading })
                        .collect()
                }
                PCall::NextWord { u, v } => {
                    q_next_word += 1;
                    predict_next_word(idx, lm, &self.st.capped, self.cfg, self.demote, u.as_deref(), v, q.limit)
                        .into_iter()
                        .map(|(word, score, reading)| PHit { word, score, is_succ: true, reading })
                        .collect()
                }
            };
            if self.is_stale() {
                cancelled = true;
                break;
            }
            hits.push(h);
        }
        let index_scan_us = t_scan.map_or(0, |t0| t0.elapsed().as_micros() as u64);
        let t_model = trace_on.then(Instant::now);
        let mut skip_reason = if cancelled { "stale" } else { "none" };
        let (model, tl_stats) = if cancelled {
            hits.clear();
            (None, None)
        } else {
            tl_trace::scope(|| self.score_hits_traced(&hits, before_start, &mut skip_reason))
        };
        let model_score_us = t_model.map_or(0, |t0| t0.elapsed().as_micros() as u64);
        let trace = t_all.map(|t0| {
            let total_hits: usize = hits.iter().map(Vec::len).sum();
            Box::new(PredTrace {
                generation: self.generation,
                run_us: t0.elapsed().as_micros() as u64,
                index_scan_us,
                model_score_us,
                query_count: self.plan.qs.len(),
                q_digits,
                q_english,
                q_general,
                q_next_word,
                total_hits,
                model_scored: model.is_some(),
                model_skip_reason: if model.is_some() { "scored" } else { skip_reason },
                tinylm: tl_stats,
            })
        });
        PredResult { generation: self.generation, plan: self.plan.clone(), hits, model, trace }
    }

    /// docs/spec/prediction.md §3.3 step 8, on this thread: the words each start can put in the row scored once under that start's text, through the
    /// rerank jobs' shared-prefix path (`TinyLm::ll_pred_at`, keyed with `key_for_pred` for the start's longest word, in the epoch the row was planned
    /// in) on this thread in the row's own scratch. A start offers
    /// at most `PREDICT_MAX` words: its query's first ones (the abbreviation's cuts merged first, as step 3 merges them), without the text it shows.
    /// Checked before every start: once the engine has planned a newer row (the result would be dropped anyway) the rest is skipped, so typing fast
    /// spends no inference on stale rows.
    pub(in crate::engine) fn score_hits_traced(
        &self,
        hits: &[Vec<PHit>],
        before_start: &mut dyn FnMut(usize),
        skip_reason: &mut &'static str,
    ) -> Option<HashMap<(usize, String), f64>> {
        let Some(tl) = self.plan.model.as_ref() else {
            *skip_reason = "no_model";
            return None;
        };
        if let Some((next_q, next_hits)) = self.plan.qs.iter().zip(hits).find(|(q, _)| q.group == PGroup::Next) {
            let mut learned_words: HashSet<&str> = HashSet::new();
            if let Some(ws) = &next_q.weights {
                for (_, w, wt) in ws.iter().take(PREDICT_MAX) {
                    if *wt > 0.0 && !w.is_empty() {
                        learned_words.insert(w.as_str());
                    }
                }
            }
            if let Some((long_q, long_hits)) = self.plan.qs.iter().zip(hits).find(|(q, _)| q.group == PGroup::Long) {
                if let Some(lw) = &long_q.weights {
                    for h in long_hits {
                        if !h.word.is_empty()
                            && h.word != long_q.shown
                            && lw.iter().any(|(r, w, wt)| *wt > 0.0 && *r == h.reading && *w == h.word)
                        {
                            learned_words.insert(h.word.as_str());
                        }
                    }
                }
            }
            let mut unlearned_next: Vec<&PHit> = Vec::new();
            for h in next_hits {
                if h.word.is_empty() || h.word == next_q.shown || learned_words.contains(h.word.as_str()) {
                    continue;
                }
                if !unlearned_next.iter().any(|x| x.word == h.word) {
                    unlearned_next.push(h);
                    if unlearned_next.len() >= PREDICT_CHAIN_MODEL_K {
                        break;
                    }
                }
            }
            if learned_words.len() >= PREDICT_MAX || unlearned_next.len() < 2 {
                *skip_reason = "few_unlearned";
                return None;
            }
            before_start(0);
            if self.live.load(std::sync::atomic::Ordering::Relaxed) != self.generation {
                *skip_reason = "stale";
                return None;
            }
            if tl.rerank_pending() {
                *skip_reason = "rerank_pending";
                return None;
            }
            let words: Vec<&str> = unlearned_next.iter().map(|h| h.word.as_str()).collect();
            let n = words.iter().map(|w| w.chars().count()).max().unwrap_or(1);
            let key = tl.key_for_len(&next_q.before, n);
            let Some(ll_res) = crate::tinylm::rowpool::scope(None, || tl.ll_pred(&words, &key)) else {
                *skip_reason = "scratch_busy";
                return None;
            };
            let Ok(ll) = ll_res else {
                *skip_reason = "model_error";
                return None;
            };
            let mut out = HashMap::with_capacity(words.len());
            for (h, v) in unlearned_next.into_iter().zip(ll) {
                let len = h.word.chars().count().max(1) as f64;
                out.insert((next_q.start, h.word.clone()), (v / len) + CHAIN_BI_BLEND * h.score);
            }
            return Some(out);
        }
        let mut by_start: Vec<(usize, &str, Vec<&str>)> = Vec::new();
        let mut cuts: Vec<&PHit> = Vec::new();
        let mut cut_at: Option<(usize, &str)> = None;
        for (q, h) in self.plan.qs.iter().zip(hits) {
            // Only the first `PREDICT_MAX` hits can be unlearned items of the row (step 2 keeps a later hit only for its weight), and learned items are
            // not reordered, so the rest need no score.
            let first = h.iter().take(PREDICT_MAX).filter(|x| !x.word.is_empty() && x.word != q.shown);
            if q.group == PGroup::Cut {
                cut_at = Some((q.start, q.before.as_str()));
                for x in first {
                    match cuts.iter().position(|o| o.word == x.word) {
                        Some(i) if cut_better(x, cuts[i]) => cuts[i] = x,
                        Some(_) => {}
                        None => cuts.push(x),
                    }
                }
                continue;
            }
            let i = match by_start.iter().position(|(st, ..)| *st == q.start) {
                Some(i) => i,
                None => {
                    by_start.push((q.start, q.before.as_str(), Vec::new()));
                    by_start.len() - 1
                }
            };
            for x in first {
                if !by_start[i].2.contains(&x.word.as_str()) {
                    by_start[i].2.push(x.word.as_str());
                }
            }
        }
        if let Some((st, before)) = cut_at {
            cuts.sort_by(|a, b| cut_order(a, b));
            by_start.push((st, before, cuts.into_iter().take(PREDICT_MAX).map(|x| x.word.as_str()).collect()));
        }
        // Steps 2 to 7 here when every start's weights are known (`PQuery::weights`): only the unlearned items of the row that `finish_pred` will
        // make are scored (each start keeps the key length of every word it offers, so the scores are those of scoring them all), and a row with
        // fewer than two of them, or an English item, runs no model (step 8 would leave it).
        let keep: Option<HashSet<(usize, String)>> = if self.plan.qs.iter().all(|q| q.weights.is_some()) {
            let weight = |q: &PQuery, h: &PHit| {
                q.weights
                    .as_ref()
                    .and_then(|t| t.iter().find(|(r, w, _)| *r == h.reading && *w == h.word))
                    .map_or(0.0, |x| x.2)
            };
            let row = assemble_row(&self.plan.qs, hits, &weight);
            let learned = row.iter().take_while(|p| p.weight > 0.0).count();
            if row.len() - learned < 2 {
                *skip_reason = "few_unlearned";
                return None;
            }
            if row.iter().any(|p| p.key == EN_WORD_KEY || p.key.starts_with(EN_PREFIX)) {
                *skip_reason = "english_item";
                return None;
            }
            Some(row.into_iter().skip(learned).map(|p| (p.start, p.word)).collect())
        } else {
            None
        };
        let mut out = HashMap::new();
        let starts = by_start.into_iter().filter_map(|(st, before, words)| {
            let n = words.iter().map(|w| w.chars().count()).max().unwrap_or(1);
            let words: Vec<&str> = match &keep {
                Some(k) => words.into_iter().filter(|w| k.contains(&(st, w.to_string()))).collect(),
                None => words,
            };
            (!words.is_empty()).then_some((st, before, words, n))
        });
        for (i, (st, before, words, n)) in starts.enumerate() {
            before_start(i);
            // A newer row was planned, or a rerank job is planned, waiting or running (it has the model first): the row keeps step 7's order.
            if self.live.load(std::sync::atomic::Ordering::Relaxed) != self.generation {
                *skip_reason = "stale";
                return None;
            }
            if tl.rerank_pending() {
                *skip_reason = "rerank_pending";
                return None;
            }
            let key = tl.key_for_pred(before, n);
            // On this thread only (no rerank pool) and in the row's own scratch; `None` when another row job holds it, or an engine cleared its left
            // text since the row was planned.
            let Some(ll_res) = crate::tinylm::rowpool::scope(None, || tl.ll_pred_at(&words, &key, self.plan.epoch))
            else {
                *skip_reason = "scratch_busy";
                return None;
            };
            let Ok(ll) = ll_res else {
                *skip_reason = "model_error";
                return None;
            };
            for (w, v) in words.into_iter().zip(ll) {
                out.insert((st, w.to_string()), v / w.chars().count().max(1) as f64);
            }
        }
        Some(out)
    }
}

impl Engine {
    /// The job of the last plan, once. `None` when the last row needed none (it is empty, an English run's, or was computed inside the call) or the job was taken.
    pub fn take_pred_job(&mut self) -> Option<PredJob> {
        self.pred_job.take()
    }

    /// docs/spec/prediction.md §12.3: puts the row `r` computed into the engine and returns the snapshot with it. `None` (nothing changes) when the row is no
    /// longer owed for this plan: something it reads changed, a key or setting computed or cleared it, or this result was applied already.
    pub fn apply_pred_job(&mut self, r: PredResult) -> Result<Option<Output>, EngineError> {
        if r.generation != self.pred_gen || !self.pred_owed {
            return Ok(None);
        }
        self.pred_owed = false;
        self.pred_job = None;
        self.pred_gen = next_generation();
        self.pred_live.store(self.pred_gen, std::sync::atomic::Ordering::Relaxed);
        self.finish_pred(r);
        self.handled().map(Some)
    }
}
