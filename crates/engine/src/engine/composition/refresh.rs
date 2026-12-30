use super::held::{kept_path, syllable_texts};
use super::state::{LmState, PathWord};
use crate::assets::stretch_broken_curated;
use crate::colloquial;
use crate::engine::jobs::{
    RerankJob, Stretch, Swap, pick_tentative_shown, pool_lists, sinit_b, sinit_swap, stretch_is_confident_noop,
    text_of, touches,
};
use crate::engine::user_words::{keeps, placed_of, used};
use crate::engine::{Engine, EngineError, Layout};
use crate::learn::{
    Level, NEWWORD_MIN, PUNCT_PREFIX, SENTINEL, context_key, english_of, fine_key, is_single, mid_key, newword_score,
    record_key,
};
use crate::lm::{
    DecodedWord, End, Learn, Scored, Sinit, SinitLayer, decode_segment_fuzzy, decode_segment_fuzzy_cached, history,
    rerank_pool_among,
};
use crate::tinylm::TOPK;
use crate::{BEAM_S1, NoLearning, decode_beam};
use std::borrow::Cow;

impl Engine {
    /// Recompute the display string: free segments decoded top-1, fixed words in between.
    pub(in crate::engine) fn refresh(&mut self) -> Result<(), EngineError> {
        if self.layout == Layout::Flypy {
            return self.refresh_flypy_inner(true);
        }
        if self.layout == Layout::Pinyin {
            self.pinyin_refresh_current();
            return Ok(());
        }
        self.decodes += 1;
        // docs/spec/semantic-rerank.md §6.2: every decode is a new generation; its job (if any) is made at the end of `refresh_lm`.
        self.invalidate();
        if let Some(st) = self.lm.clone() {
            self.unigram_spans.clear();
            return self.refresh_lm(&st);
        }
        let mut out = String::new();
        let mut spans = Vec::new();
        let mut pos = 0;
        let cut = self.run_cut();
        let seg =
            |from: usize, to: usize, out: &mut String, spans: &mut Vec<(usize, usize)>| -> Result<(), EngineError> {
                // docs/spec/english-mixed.md §4.7: an open run splits a stretch, as a token does.
                let mid = cut.filter(|&c| from < c && c < to).unwrap_or(to);
                for (a, b) in [(from, mid), (mid, to)] {
                    if a < b {
                        let best = decode_beam(&self.lex, &self.syls[a..b], &mut NoLearning, BEAM_S1)
                            .map_err(|_| EngineError::Internal)?;
                        let words = &best.first().ok_or(EngineError::Internal)?.1;
                        let mut p = a;
                        for w in words {
                            out.push_str(w);
                            let len = w.chars().count();
                            spans.push((p, p + len));
                            p += len;
                        }
                    }
                }
                Ok(())
            };
        for f in &self.fixed {
            seg(pos, f.start, &mut out, &mut spans)?;
            out.push_str(&f.word);
            spans.push((f.start, f.end));
            pos = f.end;
        }
        seg(pos, self.syls.len(), &mut out, &mut spans)?;
        self.display = out;
        self.unigram_spans = spans;
        Ok(())
    }

    /// S2c: each blank stretch is decoded with the bigram model. Its left context is the fixed word on
    /// its left (`<s>` if none); it closes with the transition into the fixed word on its right, or with
    /// the sentence end when there is none. Fixed words score with `lp_F`, the capped score under their reading.
    pub(in crate::engine) fn refresh_lm(&mut self, st: &LmState) -> Result<(), EngineError> {
        let cfg = st.lm.scoring(self.profile);
        let fuzzy = self.effective_fuzzy();
        // The clock (a libc time conversion) is read only when a record could use it.
        let today = if self.learning_read && !self.learner.is_empty() { self.today() } else { 0 };
        // docs/spec/learning.md §8.4: a fixed word the lexicon lacks is a new word picked in the window; once its record is
        // gone (forgotten, cleared, or hidden by `set_learning_read(false)`) and it is no word of the user, the span is unfixed and decoded again, never an error.
        if self.fixed.iter().any(|f| f.end - f.start >= NEWWORD_MIN) {
            let (syls, learner, user, lex, colloq) =
                (&self.syls, self.learning_read.then_some(&self.learner), &self.user_words, &self.lex, self.tone3);
            self.fixed.retain(|f| {
                let r = &syls[f.start..f.end];
                syls[f.start].starts_with(PUNCT_PREFIX)
                    || learner.is_some_and(|l| l.new_word_day(r, &f.word).is_some())
                    || user.has(r, &f.word)
                    || lex.has_with(r, &f.word, colloq)
            });
        }
        let mut lp_fixed = Vec::with_capacity(self.fixed.len());
        let mut delta_fixed = Vec::with_capacity(self.fixed.len());
        for f in &self.fixed {
            // Punctuation has no reading in the lexicon; 0.0 only keeps `path` aligned (docs/spec/keys-and-composition.md §8.2).
            let r = &self.syls[f.start..f.end];
            let (lp, delta) = if self.is_punct(f.start) {
                (0.0, 0.0)
            } else if let Some(x) = st.capped.best_lp_delta_with(r, &f.word, self.tone3) {
                x
            } else if let Some(lp) = self.user_lp(r, &f.word, today) {
                (lp, 0.0)
            } else {
                // A fixed new word scores S(w) of its record, below ACTIVE too (docs/spec/learning.md §8.4).
                let w = self
                    .read_learner()
                    .and_then(|l| l.new_word_weight(r, &f.word, today))
                    .ok_or(EngineError::Internal)?;
                (newword_score(w), 0.0)
            };
            lp_fixed.push(lp);
            delta_fixed.push(if self.demote { delta } else { 0.0 });
        }
        let (prev_words, prev_total_syls): (Vec<(usize, usize, String)>, usize) = if self.prev_reranked {
            let mut acc = 0usize;
            let mut v = Vec::with_capacity(self.path.len());
            for p in &self.path {
                let s = acc;
                acc += p.syllables;
                v.push((s, acc, p.word.clone()));
            }
            (v, acc)
        } else {
            (Vec::new(), 0)
        };
        let mut reused_rerank = false;
        let screen = self.screen_texts();
        let mut held = Vec::new();
        let (mut out, mut path) = (String::new(), Vec::new());
        // docs/spec/semantic-rerank.md §6.1: alpha and tau hold only for the scores with the demotion table on.
        let jobs = self.jobs_on();
        // The conditions of docs/spec/semantic-rerank.md §4: a table is loaded, and `colloquial::applies` (chat, the
        // measured small model; any strength, docs/spec/semantic-rerank.md §4.4).
        let rerank_model = self.tinylm.clone().map(|model| {
            let params = model.params(self.profile, self.rerank_level);
            let colloquial = self.colloquial.clone().filter(|_| colloquial::applies(self.profile, &model));
            (model, params, colloquial)
        });
        // docs/spec/decoder.md §7: the manual mask needs the readings of the first path only when the lexicon has `manual` words.
        let manual = self.lex.manual().clone();
        // docs/spec/semantic-rerank.md §3.1.1: the pool weight needs the decoder's term too.
        let pool_recur = self.recur_on && self.pool_recur_on;
        let user = used(&self.user_words);
        let decode_learner = if self.learning_read { &self.learner } else { &self.no_learner };
        let mut stretches = Vec::new();
        // docs/spec/decoder.md §6.6: the position table over the whole composition, sliced per stretch.
        let t3 = self.t3();
        let t3_on = self.tone3.then_some(());
        self.free.clear();
        // Byte offset in `out` after the last stretch put into the job: the text from there on is the next stretch's `gap`.
        let mut job_end = 0;
        // docs/spec/english-mixed.md §4.7: an open English run is a boundary like a token: `cut` is its place among the units, `cut_out` the byte
        // offset in `out` where it sits (the run's letters are not in `out`).
        let (cut, mut cut_out) = (self.run_cut(), None);
        let table = self.mixed.clone();
        let mut stretch_idx = 0usize;
        for gap in 0..=self.fixed.len() {
            let from = if gap == 0 { 0 } else { self.fixed[gap - 1].end };
            let right = self.fixed.get(gap);
            let to = right.map_or(self.syls.len(), |f| f.start);
            if cut == Some(from) {
                cut_out = Some(out.len());
            }
            let mut start = from;
            while start < to {
                // A stretch the run sits inside is decoded in two parts.
                let stop = cut.filter(|&c| start < c && c < to).unwrap_or(to);
                self.free.push((start, stop));
                // The run before the part: what follows is not after a Han character, whatever stands to the left. The run after
                // it: the part ends, and its next neighbour is an English token.
                let (after_run, before_run) = (cut == Some(start), cut == Some(stop));
                // Punctuation is a sentence boundary, as in the counts the model was built from (docs/spec/keys-and-composition.md §8.2).
                // The first stretch (no fixed word on its left) starts from the left context (docs/spec/decoder.md §4.3).
                let prev = match gap.checked_sub(1).map(|g| &self.fixed[g]) {
                    _ if after_run => "<s>",
                    Some(f) if !self.is_punct(f.start) => f.word.as_str(),
                    Some(_) => "<s>",
                    None => history(&self.left, &st.lm),
                };
                let end = match right {
                    _ if before_run => End::Eos,
                    Some(f) if !self.is_punct(f.start) => {
                        End::Next { word: &f.word, lp: lp_fixed[gap], delta: delta_fixed[gap] }
                    }
                    _ => End::Eos,
                };
                let before =
                    format!("{}{out}{}", self.left, if after_run { self.run_shown() } else { Cow::Borrowed("") });
                let run_next = before_run.then(|| format!("{PUNCT_PREFIX}{}", self.run_shown()));
                let after = run_next.as_deref().or(self.syls.get(stop).map(String::as_str));
                // docs/spec/learning.md §7.2 and §7.3: with a job the pool, its n-gram scores, the anchor and the display before the rerank are the decode that
                // ignores rule 10 records (`Sinit::Off`); the lift only finds the learned path below. Without a job a rule 10 record has no effect (docs/spec/learning.md §7.6):
                // the decode is `Sinit::Off` too.
                let learn = (!decode_learner.is_empty() || user.is_some()).then_some(Learn {
                    learner: decode_learner,
                    before: &before,
                    after,
                    today,
                    eps_global: self.eps_global,
                    sinit: Sinit::Off,
                    user,
                });
                let tone3 = t3_on.map(|_| (&t3[start..stop], crate::tone3::DELTA_TONE3));
                // docs/spec/decoder.md §4.7: the mixed words that may start this stretch (none behind an open run: it is no token yet).
                let edges = table
                    .as_deref()
                    .filter(|_| !after_run && start == from)
                    .map_or_else(Vec::new, |t| self.mixed_edges(t, &st.capped, start, stop));
                let mixed = (!edges.is_empty()).then_some((edges.as_slice(), self.mixed_bonus));
                let sidx = stretch_idx;
                stretch_idx += 1;
                let decode = |caches: &mut Vec<crate::lm::ZhuyinDecodeCache>, learning| {
                    if sidx < 16 {
                        if caches.len() <= sidx {
                            caches.resize_with(sidx + 1, Default::default);
                        }
                        decode_segment_fuzzy_cached(
                            &st.capped,
                            &self.syls[start..stop],
                            &st.lm,
                            cfg,
                            prev,
                            end,
                            BEAM_S1,
                            learning,
                            self.demote,
                            fuzzy,
                            crate::fuzzy::DELTA_SOUND,
                            self.recur_on.then_some(&self.recur),
                            self.recur_gen,
                            tone3,
                            mixed,
                            &mut caches[sidx],
                        )
                    } else {
                        decode_segment_fuzzy(
                            &st.capped,
                            &self.syls[start..stop],
                            &st.lm,
                            cfg,
                            prev,
                            end,
                            BEAM_S1,
                            learning,
                            self.demote,
                            fuzzy,
                            crate::fuzzy::DELTA_SOUND,
                            self.recur_on.then_some(&self.recur),
                            tone3,
                            mixed,
                        )
                    }
                    .map_err(|_| EngineError::Internal)
                };
                let mut best = decode(&mut self.zhuyin_caches, learn.as_ref())?;
                let eligible = jobs && best.len() >= 2;
                // docs/spec/decoder.md §6.5: the pool is the first TOPK paths with no fuzzy word; none when the n-gram first has one.
                let own = if eligible && user.is_some() {
                    self.own_words(placed_of(&best[0].1), &self.syls[start..stop])
                } else {
                    Vec::new()
                };
                let pool = if eligible {
                    rerank_pool_among(&best, TOPK, |i| keeps(&own, || placed_of(&best[i].1)))
                } else {
                    None
                };
                self.fuzzy_skips += usize::from(eligible && pool.is_none());
                // A pool of fewer than 2 paths has nothing to choose among: no job, and not the guard's doing, so it is not counted.
                let pool = pool.filter(|p| p.len() >= 2);
                let guarded = pool.is_some() && self.learn_guard && self.boosted(st, start, &best[0].1, &t3, today);
                self.guard_skips += usize::from(guarded);
                let pool = pool.filter(|_| !guarded);
                // docs/spec/learning.md §7.3 and §7.4: the learned sentence-start characters of the stretch, and the pool with a learned path in it.
                let mut pool = pool;
                let (sinit_layer, sinit_chars) = if pool.is_some() {
                    self.sinit_chars(start, stop, &before, after, today)
                } else {
                    (SinitLayer::Coarse, Vec::new())
                };
                if let (Some(pool), Some(ln), false) = (pool.as_mut(), learn.as_ref(), sinit_chars.is_empty()) {
                    self.sinit.stretches += 1;
                    let lift = Learn { sinit: Sinit::Lift, ..*ln };
                    let mut lifted = decode(&mut self.lift_caches, Some(&lift))?;
                    lifted.retain(|p| keeps(&own, || placed_of(&p.1)));
                    match sinit_swap(&mut best, &lifted, pool, &sinit_chars) {
                        Swap::Missing => self.sinit.missing += 1,
                        Swap::In => self.sinit.swaps += 1,
                        Swap::Kept => {}
                    }
                } else if let Some(cache) = self.lift_caches.get_mut(sidx) {
                    *cache = Default::default();
                }
                let in_job = pool.is_some();
                // docs/spec/english-mixed.md §4.4: the token before a path that takes the mixed word shows the table's writing of the English part (the same
                // bytes in another case), so the text the job and the next stretches see is the text shown; `mixed_sync` then sets the token itself.
                let taken = best[0].1.first().filter(|w| w.6).map(|w| (w.0.clone(), w.3));
                if let (Some((_, k)), Some(t), true) = (&taken, &table, start > 0)
                    && let Some(w) = english_of(&self.syls[start - 1])
                        .and_then(|e| Some(&t.get(e, &self.syls[start..start + *k])?[..e.len()]))
                    && let Some(last) =
                        path.last_mut().filter(|p: &&mut PathWord| p.is_punct && out.ends_with(p.word.as_str()))
                {
                    out.truncate(out.len() - last.word.len());
                    out.push_str(w);
                    last.word = w.to_string();
                }
                let mut display_idx = 0usize;
                let mut shown_words: Option<&[crate::lm::DecodedWord<'_>]> = None;
                if let Some(pool) = pool {
                    let top: Vec<&Scored> = pool.iter().map(|&i| &best[i]).collect();
                    if self.prev_reranked {
                        let cand = pick_tentative_shown(&prev_words, start, stop, prev_total_syls, &top);
                        if cand != 0 {
                            display_idx = cand;
                            shown_words = Some(&top[cand].1);
                        }
                    }
                    let mut gap_text = out[job_end..].to_string();
                    if let Some(o) = cut_out.filter(|&o| o >= job_end) {
                        gap_text.insert_str(o - job_end, &self.run_shown()); // the model sees the run between the Chinese on its two sides
                    }
                    // The decoder's order (the pool after `sinit_swap`): the mask with the decoder's first path as the base, each path's pool weight,
                    // and the order they give (docs/spec/decoder.md §7, docs/spec/semantic-rerank.md §3.1.1).
                    let texts: Vec<String> = top.iter().map(|(_, ws)| text_of(ws)).collect();
                    let cands: Vec<&str> = texts.iter().map(String::as_str).collect();
                    let ng: Vec<f64> = top.iter().map(|(score, _)| *score).collect();
                    let used = || {
                        self.lex.path_readings_with_fuzzy(
                            &self.syls[start..stop],
                            best[0].1.iter().map(|w| (w.0.as_str(), w.3)),
                            &t3[start..stop],
                            fuzzy,
                        )
                    };
                    let alone = !after_run
                        && !before_run
                        && !touches(out.trim_end().chars().last())
                        && !self.touched_behind(stop, gap);
                    let (masked, bonus, order) = pool_lists(
                        &cands,
                        &ng,
                        used,
                        (&manual, alone),
                        pool_recur.then_some(&self.recur),
                        taken.as_ref().map(|t| t.0.as_str()),
                    );
                    let word_paths: Vec<Vec<&str>> =
                        top.iter().map(|(_, ws)| ws.iter().map(|w| w.0.as_str()).collect()).collect();
                    let broken_curated = stretch_broken_curated(&word_paths, &order, &st.capped);
                    let mut stretch = Stretch {
                        at: path.len(),
                        paths: top
                            .iter()
                            .map(|(_, ws)| {
                                ws.iter()
                                    .map(|(w, lp, delta, l, _, sinit, mixed)| {
                                        (w.to_string(), *lp, *delta, *l, sinit.is_some(), *mixed)
                                    })
                                    .collect()
                            })
                            .collect(),
                        ng,
                        bonus,
                        order,
                        masked,
                        broken_curated,
                        b: top.iter().map(|(_, ws)| sinit_b(ws, &sinit_chars)).collect(),
                        layer: sinit_layer,
                        shown: 0,
                        gap: gap_text,
                        omit_eos: matches!(end, End::Eos) && !edges.is_empty(),
                    };
                    let mut kept = kept_path(screen.get(start..stop.min(screen.len())).unwrap_or_default(), &top);
                    if (display_idx != 0 || kept != 0)
                        && rerank_model.as_ref().is_some_and(|(model, params, colloquial)| {
                            stretch_is_confident_noop(
                                &stretch,
                                model,
                                *params,
                                colloquial.as_deref(),
                                self.rerank_level,
                            )
                        })
                    {
                        display_idx = 0;
                        shown_words = None;
                        kept = 0;
                    }
                    if kept != display_idx {
                        let texts = top[kept].1.iter().flat_map(|w| syllable_texts(&w.0, w.3)).map(str::to_string);
                        held.push((start, texts.collect()));
                    }
                    stretch.shown = display_idx;
                    reused_rerank |= display_idx != 0;
                    stretches.push(stretch);
                }
                for (w, lp, delta, l, _, sinit, mixed) in shown_words.unwrap_or(&best[0].1) {
                    out.push_str(w);
                    path.push(PathWord {
                        word: w.to_string(),
                        lp: *lp,
                        sinit: sinit.is_some(),
                        is_punct: false,
                        delta: *delta,
                        syllables: *l,
                        mixed: *mixed,
                    });
                }
                if in_job {
                    job_end = out.len();
                }
                if before_run {
                    cut_out = Some(out.len());
                }
                start = stop;
            }
            if let Some(f) = right {
                // A token that shows the table's writing goes in as its own text; the stretch behind it puts the table's writing back when it takes the mixed word.
                let word = f.own.as_ref().unwrap_or(&f.word);
                out.push_str(word);
                path.push(PathWord {
                    word: word.clone(),
                    lp: lp_fixed[gap],
                    sinit: false,
                    is_punct: self.is_punct(f.start),
                    delta: delta_fixed[gap],
                    syllables: f.end - f.start,
                    mixed: false,
                });
            }
        }
        self.zhuyin_caches.truncate(stretch_idx.min(16));
        self.lift_caches.truncate(stretch_idx.min(16));
        self.display = out;
        self.path = path;
        self.prev_reranked = reused_rerank;
        self.held.syls.clone_from(&self.syls);
        self.mixed_sync();
        if let (false, Some((model, params, colloquial))) = (stretches.is_empty(), rerank_model) {
            // `left_full` holds at most this model's L characters: it is cleared whenever the model changes (`set_tinylm`).
            let left = if model.left_len().is_some() { self.left_full.clone() } else { self.left.clone() };
            // PROP-3AB-RERANK-PRED: a job whose every stretch is a confident no-op is not made (no `RerankPending`, the row may use the model).
            if stretches
                .iter()
                .all(|s| stretch_is_confident_noop(s, &model, params, colloquial.as_deref(), self.rerank_level))
            {
                return Ok(());
            }
            let pending = crate::tinylm::RerankPending::new(&model);
            self.rerank_job = Some(RerankJob {
                generation: self.generation,
                model,
                params,
                colloquial,
                level: self.rerank_level,
                eps_sinit: self.eps_sinit,
                external_left_bytes: left.len(),
                left,
                stretches,
                pending,
            });
            self.hold(held);
        }
        Ok(())
    }

    /// Whether the text behind the units up to `to`, the fixed words from `next` on, makes them part of a sentence.
    fn touched_behind(&self, mut to: usize, next: usize) -> bool {
        for f in &self.fixed[next..] {
            if f.start != to {
                return true;
            }
            match f.word.trim_start().chars().next() {
                None => to = f.end,
                first => return touches(first),
            }
        }
        to < self.syls.len()
    }

    /// Whether the English run that just opened changes how the units decode: it stands in front of some, or behind a word that was protected
    /// because it stood alone.
    pub(in crate::engine) fn run_divides(&self) -> bool {
        if self.cursor < self.syls.len() {
            return true;
        }
        let Some(&(from, to)) = self.free.last() else { return false };
        let (mut left, mut words) = (to - from, Vec::new());
        for w in self.path.iter().rev().take_while(|_| to == self.syls.len()) {
            if left == 0 {
                break;
            }
            left = left.saturating_sub(w.syllables);
            words.push(w.word.as_str());
        }
        words.reverse();
        self.lex.manual().has_whole_word(&words.concat())
    }

    /// SINIT (docs/spec/learning.md §7.3, §7.4): the sentence-start single characters the learner holds for the stretch
    /// `start..stop`, each with `b = w / (w + 1)` of its record, and the layer they are from. Only a stretch that starts a sentence (no Han
    /// character before it: the key is `^`) has any, looked up under the first syllable as typed, the keys the decoder reads (`record_key`, `mid_key`, `fine_key`):
    /// the fine key `^>` plus the next three syllables (two and `$` when the composition ends there) when the stretch has three or more syllables, and if it has
    /// any record that is the answer (the fine layer is used for every candidate); else the mid key, the next two syllables; else the coarse key `^>` plus the
    /// syllable after the first one (the next syllable of the stretch, or `after` for a one-syllable stretch). The longest layer that hits is the only one used.
    pub(in crate::engine) fn sinit_chars(
        &self,
        start: usize,
        stop: usize,
        before: &str,
        after: Option<&str>,
        today: i64,
    ) -> (SinitLayer, Vec<(char, f64)>) {
        if !self.learning_read || self.learner.is_empty() || context_key(before) != SENTINEL {
            return (SinitLayer::Coarse, Vec::new());
        }
        let first = std::slice::from_ref(&self.syls[start]);
        let chars_of = |key: &str| -> Vec<(char, f64)> {
            let (level, hits) = self.learner.lookup(key, first, today);
            if level != Level::Exact {
                return Vec::new();
            }
            hits.into_iter()
                .filter(|(w, _)| is_single(w))
                .filter_map(|(w, wt)| Some((w.chars().next()?, wt / (wt + 1.0))))
                .collect()
        };
        if stop - start >= 3 {
            let syl = |i: usize| self.syls.get(start + i).map(String::as_str);
            // The third syllable is the stretch's, or `after` when the stretch ends there: the decoder reads the same one (`decode_segment_fuzzy`).
            let third = if start + 3 < stop { syl(3) } else { after };
            for (layer, key) in
                [(SinitLayer::Fine, fine_key(syl(1), syl(2), third)), (SinitLayer::Mid, mid_key(syl(1), syl(2)))]
            {
                let chars = key.map(|k| chars_of(&k)).unwrap_or_default();
                if !chars.is_empty() {
                    return (layer, chars);
                }
            }
        }
        let next = if stop - start >= 2 { Some(self.syls[start + 1].as_str()) } else { after };
        (SinitLayer::Coarse, chars_of(&record_key(SENTINEL.to_string(), next)))
    }

    /// docs/spec/semantic-rerank.md §6.1, the learning guard: whether a word of a stretch's first path (the stretch starts at syllable `from`)
    /// was scored with a learned boost, i.e. with an lp above the best capped lp of that word under its reading (the decoder
    /// raises lp only that way). Such a stretch is not reranked, so a choice the user taught is never undone by the model.
    /// A rule 10 record (SINIT, docs/spec/learning.md §7.2) is no boost here: with a job the stretch is decoded with `Sinit::Off`, so
    /// the first path is the n-gram's without it and its rule 10 character has the lp of its own entry; the learned candidate comes into the pool
    /// from the lifted decode and the learning term in the fused score. The records of the other rules boost as ever and keep the guard.
    /// A word read through the sandhi source (docs/spec/decoder.md §6.6; `t3` is the composition's position table) is compared under the lexicon reading it was
    /// found under, so it is boosted only when learning lifted it there.
    pub(in crate::engine) fn boosted(
        &self,
        st: &LmState,
        from: usize,
        words: &[DecodedWord],
        t3: &[crate::tone3::Pos],
        today: i64,
    ) -> bool {
        if self.decode_learner().is_empty() && self.user_words.is_empty() {
            return false;
        }
        let mut at = from;
        words.iter().any(|(w, lp, _, n, _, sinit, mixed)| {
            let (lp, n, sinit, mixed) = (*lp, *n, *sinit, *mixed);
            let span = self.syls.get(at..at + n);
            at += n;
            // The Han part of a mixed word (docs/spec/decoder.md §4.7) is the table's, not a taught boost: its lp is the edge's score.
            if mixed {
                return false;
            }
            // A word that matched a rule 10 record (the marker) is not a taught boost, whatever lp it carries: the model may choose against it.
            if sinit.is_some() {
                return false;
            }
            // A span that does not fit cannot happen (one character per syllable); counted as boosted, the safe side.
            // A word read through an adjacent-key syllable (fuzzy input) is not an entry of the typed reading either, but nothing taught
            // it: not boosted, so a stretch with one is reranked whether or not the learner holds a record (the evaluation CLI, which has
            // no learner, reranks it too). (A fuzzy-sound word never gets here: a first path with one is no rerank candidate at all,
            // `rerank_pool`.)
            // A word the capped lexicon lacks under its reading is a learned new word (docs/spec/learning.md §8.4): taught, so boosted.
            let sandhi = |s: &[String]| self.lex.tone3_reading(s, t3.get(at - n..at).unwrap_or(&[]), w.as_str());
            // A word of the user is no more taught than a lexicon word: the pool keeps it without the guard.
            span.is_none_or(|typed| {
                let s = sandhi(typed).unwrap_or_else(|| typed.to_vec());
                let row = st.capped.best_lp_with(&s, w.as_str(), self.tone3);
                !s.iter().any(|x| !self.lex.has_syllable(x))
                    && self.untaught_lp(typed, w.as_str(), row, today).is_none_or(|best| lp > best)
            })
        })
    }
}
