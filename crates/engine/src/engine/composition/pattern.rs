use super::state::PathWord;
use crate::colloquial;
use crate::engine::jobs::text_of;
use crate::engine::{Engine, EngineError, Output, PatternPath, PatternWord};
use crate::learn::{Level, context_key, record_key};
use crate::lm::{End, Learn, PATTERN_READINGS, Profile, Sinit, decode_segment_pattern_flagged, history};
use crate::tinylm::{Learning, TOPK};
use crate::trigram::TriMemo;
use std::collections::HashMap;
use std::sync::Arc;

impl Engine {
    /// Switch the profile (default chat; remembered even before a model is loaded), lazily mapping the target
    /// profile's trigram table if deferred (TRIGRAM-SLIM-2A), recompute the composition and return the snapshot.
    /// If lazy trigram loading fails, returns `EngineError::LoadFailed` and leaves the previous profile and
    /// composition untouched. On a decode failure the engine resets itself.
    pub fn set_profile(&mut self, profile: Profile) -> Result<Output, EngineError> {
        if let Some(st) = &self.lm {
            st.lm.ensure_tri(profile).map_err(|_| EngineError::LoadFailed)?;
        }
        self.setting_changed();
        self.invalidate();
        self.profile = profile;
        self.clear_pred();
        self.close_row_window();
        if let Err(e) = self.refresh() {
            self.clear_all();
            return Err(e);
        }
        self.handled()
    }

    /// The profile the engine scores with (the last one `set_profile` accepted).
    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// Whether the loaded LM currently has `profile`'s trigram table mapped/loaded (`false` if no LM, absent, or still deferred).
    pub fn tri_loaded(&self, profile: Profile) -> bool {
        self.lm.as_ref().is_some_and(|st| st.lm.tri_loaded(profile))
    }

    /// Whether the loaded LM still has `profile`'s trigram table deferred (unopened and unmapped).
    pub fn tri_deferred_pending(&self, profile: Profile) -> bool {
        self.lm.as_ref().is_some_and(|st| st.lm.tri_deferred_pending(profile))
    }

    /// How many times the composition was decoded since the engine was made (a test hook: a key that freezes the head of a long stretch
    /// decodes once more than the same key without the freeze).
    pub fn decodes(&self) -> u64 {
        self.decodes
    }

    /// The frozen fixed words as (first syllable, end, word), in composition order (read-only; docs/spec/keys-and-composition.md §5, §6.3).
    pub fn frozen_words(&self) -> Vec<(usize, usize, String)> {
        self.fixed.iter().filter(|f| f.frozen).map(|f| (f.start, f.end, f.word.clone())).collect()
    }

    /// Where each token of the current best path starts (a word or a punctuation mark), from the composition's start.
    /// `recompute_pred` takes its long starts from it (docs/spec/prediction.md §3.1); public so tests can tell a
    /// decoded word's start from a position inside a word.
    pub fn path_starts(&self) -> Vec<usize> {
        let mut pos = 0;
        self.path
            .iter()
            .map(|pw| {
                let s = pos;
                pos += pw.syllables;
                s
            })
            .collect()
    }

    /// Pattern input (`crate::pattern`, docs/spec/pinyin.md §2): the `PatternIndex` of the lexicon this engine decodes with. Built on first use
    /// and kept; rebuilt when the engine's lexicon changed since (compare the `Arc` by pointer). `None` before a language model is loaded.
    pub fn pattern_index(&mut self) -> Option<Arc<crate::pattern::PatternIndex>> {
        let base = self.lm.as_ref()?.capped.base();
        if let Some((cached_lex, idx)) = &self.pattern_index
            && Arc::ptr_eq(cached_lex, base)
        {
            return Some(idx.clone());
        }
        let idx = Arc::new(crate::pattern::PatternIndex::new(base));
        self.pattern_index = Some((base.clone(), idx.clone()));
        Some(idx)
    }

    /// Decodes pattern input in one pass (`lm::decode_segment_pattern_flagged`) with this engine's lexicon, model, profile scoring,
    /// learning (when `set_learning_read` is on), demotion switch and `BEAM_S1`. Returns up to `nbest` paths as `(text, score)`, best first.
    pub fn decode_pattern(
        &mut self,
        units: &[crate::pattern::Unit],
        nbest: usize,
    ) -> Result<Vec<(String, f64)>, EngineError> {
        Ok(self.decode_pattern_paths(units, nbest)?.into_iter().map(|p| (p.text, p.score)).collect())
    }

    /// `decode_pattern` with each path's word segmentation `(word, lp, delta, unit_count)` and learned-boost flag.
    pub(crate) fn decode_pattern_paths(
        &mut self,
        units: &[crate::pattern::Unit],
        nbest: usize,
    ) -> Result<Vec<PatternPath>, EngineError> {
        self.decode_pattern_paths_impl(units, nbest, None)
    }

    /// `decode_pattern_paths` reusing composition-scoped span & DP cache `cache`.
    pub(crate) fn decode_pattern_paths_cached(
        &mut self,
        units: &[crate::pattern::Unit],
        nbest: usize,
        cache: &mut crate::lm::PatternDecodeCache,
    ) -> Result<Vec<PatternPath>, EngineError> {
        self.decode_pattern_paths_impl(units, nbest, Some(cache))
    }

    pub(in crate::engine) fn decode_pattern_paths_impl(
        &mut self,
        units: &[crate::pattern::Unit],
        nbest: usize,
        cache: Option<&mut crate::lm::PatternDecodeCache>,
    ) -> Result<Vec<PatternPath>, EngineError> {
        let index = self.pattern_index().ok_or(EngineError::LoadFailed)?;
        let st = self.lm.as_ref().ok_or(EngineError::LoadFailed)?;
        let cfg = st.lm.scoring(self.profile);
        let prev = history(&self.left, &st.lm);
        let today = self.today();
        let learn = (self.learning_read && !self.learner.is_empty()).then_some(Learn {
            learner: &self.learner,
            before: &self.left,
            after: None,
            today,
            eps_global: self.eps_global,
            sinit: Sinit::Off,
            user: None,
        });
        let best = match cache {
            Some(c) => crate::lm::decode_segment_pattern_cached(
                &st.capped,
                &index,
                units,
                &st.lm,
                cfg,
                prev,
                crate::BEAM,
                learn.as_ref(),
                self.demote,
                c,
            ),
            None => decode_segment_pattern_flagged(
                &st.capped,
                &index,
                units,
                &st.lm,
                cfg,
                prev,
                End::Eos,
                crate::BEAM,
                learn.as_ref(),
                self.demote,
            ),
        }
        .map_err(|_| EngineError::Internal)?;
        Ok(best
            .into_iter()
            .take(nbest)
            .map(|((score, ws), boosted, readings)| {
                let text = text_of(&ws);
                let words = ws
                    .into_iter()
                    .zip(readings)
                    .map(|((w, lp, delta, syllables, ..), reading)| PatternWord {
                        word: w.to_string(),
                        lp,
                        delta,
                        syllables,
                        reading,
                    })
                    .collect();
                PatternPath { text, score, words, boosted }
            })
            .collect())
    }

    /// Whether the semantic-rerank learning guard is on.
    pub(crate) fn learn_guard_on(&self) -> bool {
        self.learn_guard
    }

    /// The lexicon words of exactly `units`, each once at its best capped score (boosted by learning where the current context hits a record)
    /// minus its reading's `Unit::AnyOf` penalty, best first, at most `max`.
    pub fn pattern_words(&mut self, units: &[crate::pattern::Unit], max: usize) -> Vec<(String, f64)> {
        self.pattern_words_with_readings(units, max).into_iter().map(|(w, sc, _)| (w, sc)).collect()
    }

    /// `pattern_words` also returning the winning toned Bopomofo lexicon reading for each word.
    pub(crate) fn pattern_words_with_readings(
        &mut self,
        units: &[crate::pattern::Unit],
        max: usize,
    ) -> Vec<(String, f64, Vec<String>)> {
        if max == 0 {
            return Vec::new();
        }
        let Some(index) = self.pattern_index() else {
            return Vec::new();
        };
        let Some(st) = self.lm.as_ref() else {
            return Vec::new();
        };
        let base = st.capped.base();
        let base_readings = index.matching_scored(base, units, PATTERN_READINGS);
        let learner = (self.learning_read && !self.learner.is_empty()).then_some(&self.learner);
        let mut learned_extra: Vec<(usize, f64)> = Vec::new();
        if let Some(learner) = learner {
            let keys = index.pattern_keys(units);
            if !keys.is_empty() {
                for (syls, rpen) in learner.matching_readings(&keys, units) {
                    let ids = base.ids(&syls);
                    let Some(r) = base.find(&ids) else { continue };
                    if !base_readings.iter().any(|&(br, _)| br == r) && !learned_extra.iter().any(|&(lr, _)| lr == r) {
                        learned_extra.push((r, rpen));
                    }
                }
            }
        }
        if base_readings.is_empty() && learned_extra.is_empty() {
            return Vec::new();
        }
        let today = self.today();
        let ctx_key = learner.map(|_| record_key(context_key(&self.left), None));
        let syl_names = base.syl_names();
        let span_best_for = |rpen: f64| -> Option<f64> {
            learner?;
            base_readings.iter().filter(|&&(_, p)| p <= rpen).map(|&(r, _)| st.capped.reading_best(r)).reduce(f64::max)
        };
        let mut best: HashMap<crate::WordBuf<'_>, (f64, usize)> = HashMap::new();
        let mut order: Vec<crate::WordBuf<'_>> = Vec::new();
        let mut consider = |r: usize, rpen: f64, learned_only: bool| {
            let (eps, hits) = match (learner, &ctx_key) {
                (Some(l), Some(ck)) => {
                    let key: Vec<String> = base.key_of(r).iter().map(|id| syl_names[id as usize].clone()).collect();
                    if l.has_reading(&key) {
                        let (lv, ws) = l.lookup(ck, &key, today);
                        let eps = if lv == Level::Global { self.eps_global } else { st.capped.learn_eps() };
                        (eps, ws)
                    } else {
                        (0.0, Vec::new())
                    }
                }
                _ => (0.0, Vec::new()),
            };
            if learned_only && (eps <= 0.0 || hits.is_empty()) {
                return;
            }
            let reading_best = st.capped.reading_best(r);
            let boost_base = span_best_for(rpen).map_or(reading_best, |sb| sb.max(reading_best));
            let range = base.range(r);
            let limit = if eps > 0.0 && !hits.is_empty() { range.len() } else { max };
            for p in range.take(limit) {
                let (w, sc0) = st.capped.cent_entry(p);
                let hit = if eps > 0.0 { hits.iter().find(|&&(hw, _)| hw == w).map(|&(_, wt)| wt) } else { None };
                if learned_only && hit.is_none() {
                    continue;
                }
                let lp = match hit {
                    Some(wt) => sc0.max(boost_base + eps * (wt / (wt + 1.0))),
                    None => sc0,
                };
                let sc = lp - rpen;
                match best.get_mut(w.as_str()) {
                    Some(b) => {
                        if sc > b.0 {
                            *b = (sc, r);
                        }
                    }
                    None => {
                        order.push(w.clone());
                        best.insert(w, (sc, r));
                    }
                }
            }
        };
        for &(r, rpen) in &base_readings {
            consider(r, rpen, false);
        }
        for &(r, rpen) in &learned_extra {
            consider(r, rpen, true);
        }
        let mut out: Vec<(crate::WordBuf<'_>, f64, usize)> = order
            .into_iter()
            .map(|w| {
                let (sc, r) = best[w.as_str()];
                (w, sc, r)
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out.truncate(max);
        out.into_iter()
            .map(|(w, sc, r)| {
                let reading = base.key_of(r).iter().map(|id| syl_names[id as usize].clone()).collect();
                (w.to_string(), sc, reading)
            })
            .collect()
    }

    /// Synchronous semantic rerank helper for `Frontend::decode` offline callers (interactive `Layout::Pinyin` uses async `RerankJob`).
    pub fn rerank_pattern(&self, cands: &[(String, f64)]) -> Option<usize> {
        if !self.jobs_on() || cands.len() < 2 {
            return None;
        }
        let model = self.tinylm.as_ref()?;
        let n = cands.len().min(TOPK);
        let top = &cands[..n];
        let texts: Vec<&str> = top.iter().map(|(t, _)| t.as_str()).collect();
        let ng: Vec<f64> = top.iter().map(|(_, sc)| *sc).collect();
        let left = if model.left_len().is_some() { self.left_full.as_str() } else { self.left.as_str() };
        let max_len = texts.iter().map(|c| c.chars().count()).max().unwrap_or(0);
        let key = model.key_for_len(left, max_len);
        let masked: &[bool] = &[];
        let learn = Learning::default();
        let colloquial = self.colloquial.as_deref().filter(|_| colloquial::applies(self.profile, model));
        let lex = self.lm.as_ref().map_or(&self.lex, |st| st.capped.base());
        let owned: Vec<Vec<String>> = texts
            .iter()
            .map(|&c| {
                lex.segment_words(c)
                    .map(|ws| ws.into_iter().map(|(w, _)| w).collect())
                    .unwrap_or_else(|| vec![c.to_string()])
            })
            .collect();
        let words: Vec<Vec<&str>> = owned.iter().map(|ws| ws.iter().map(String::as_str).collect()).collect();
        let broken = self.lm.as_ref().map(|st| st.capped.broken_curated_counts(&words)).unwrap_or_default();
        let picked = match colloquial {
            Some(co) => model.rerank_colloquial_with_broken(
                &ng,
                &texts,
                &words,
                &key,
                co,
                self.rerank_level,
                masked,
                &learn,
                &broken,
            ),
            None => {
                let params = model.params(self.profile, self.rerank_level);
                model.rerank_with_broken(&ng, &texts, &key, params, masked, &learn, &broken)
            }
        };
        let pick = match picked {
            Ok((p, _)) if p < n => p,
            _ => 0,
        };
        Some(pick)
    }

    /// Total score of the current best path as `lm.decode` scores one: every word (fixed words with
    /// their capped `lp_F`) adds `word(λ, previous, w, lp) − δ` (δ: the demotion of the entry, 0 when demotion is off), then `eos` of the last word. Punctuation
    /// splits it into sentences (docs/spec/keys-and-composition.md §8.2): the stretch before it closes with `eos`, the next starts from
    /// `<s>`, and the punctuation itself scores nothing. `None` without a model or without words.
    ///
    /// With the trigram level on (`Lm::scoring`: formal with a table, docs/spec/decoder.md §3.4 (a)-(c)) every term carries two history
    /// words, as the decoder starts and joins its stretches: `before` is the word before `prev`. A sentence start (`<s>` history, after punctuation,
    /// or after an English run) is (`<s>`, `<s>`); the first word after a fixed word is (unknown, that word), so it is scored by the bigram alone;
    /// every other word is (the word before the previous one, the previous one). A learned-boosted word is the exception (the learned-boost exception of docs/spec/decoder.md §3.3):
    /// `word_learned`, no table and no Kneser-Ney, as the decoder scores it; it still becomes the history of the next word. The
    /// open English run (`run_cut`) cuts the composition at the cursor the way `refresh_lm` decodes it: the part on the left closes with `eos`
    /// and the part on the right restarts from (`<s>`, `<s>`), like after punctuation. Only the trigram level does this; without it the run is
    /// not a boundary here (the bigram total has never cut there). `total_score` then equals the top decode score of a single stretch, provided the decoder
    /// adds no reading term (docs/spec/decoder.md §5): it is not in `total_score`, so the equality holds after `set_reading_decode(false)` or with a
    /// capped lexicon built without `with_reading`. The context recurrence gain (docs/spec/decoder.md §4.6) rides in the words'
    /// deltas, so it is in `total_score` and not an exception.
    /// Slice A2 (b'): a stretch that starts from an unknown u (after a fixed word, or from the left context) and holds exactly one word closes
    /// with the bigram: its `eos`, or the transition into the next fixed word, takes u as unknown (`close_u`), as `decode_segment_learned` does.
    pub fn total_score(&self) -> Option<f64> {
        let st = self.lm.as_ref()?;
        let cfg = st.lm.scoring(self.profile);
        let mut memo = TriMemo::default();
        let today = if self.user_words.is_empty() { 0 } else { self.today() };
        // An optional-pack word is unknown to the model here as in the decoder (docs/spec/decoder.md §2.5); `history()` itself is unchanged.
        let id = |s: &str| st.capped.model_id(&st.lm, s);
        let cut = self.run_cut().filter(|_| st.lm.uses_tri(cfg));
        // docs/spec/decoder.md §4.3: the first sentence starts from the history word of the left context; `open` is whether
        // the current sentence has a word (the history word is not one, and its own eos is not scored).
        let mut prev = history(&self.left, &st.lm);
        // The word before `prev` for the trigram level (docs/spec/decoder.md §3.4 (a)-(c)), as the decoder starts a stretch:
        // `<s>` after `<s>`, unknown after a real word (a left context or a fixed word supplies one word only).
        let mut before = (prev == "<s>").then_some("<s>");
        let mut total = 0.0;
        let (mut any, mut open) = (false, false);
        let mut at = 0;
        let mut stretch_start = Some(0);
        let eos_term = |memo: &mut TriMemo, u, v, start: Option<usize>, end: usize| {
            let mixed = start.is_some_and(|a| {
                a < end
                    && end <= self.syls.len()
                    && self.mixed.as_deref().is_some_and(|t| !self.mixed_edges(t, &st.capped, a, end).is_empty())
            });
            if mixed { st.lm.decode_eos3_mixed_in(memo, cfg, u, v) } else { st.lm.decode_eos3_in(memo, cfg, u, v) }
        };
        // (b') whether the stretch started from an unknown u, and how many decoded words it holds so far; a one-word stretch of that kind closes
        // with u unknown.
        let (mut unknown, mut count) = (before.is_none(), 0usize);
        fn close_u(before: Option<&str>, unknown: bool, count: usize) -> Option<&str> {
            if unknown && count == 1 { None } else { before }
        }
        for PathWord { word: w, lp, sinit, is_punct, delta, syllables: n, mixed } in &self.path {
            if cut == Some(at) || *is_punct {
                if open {
                    total +=
                        eos_term(&mut memo, close_u(before, unknown, count).and_then(id), id(prev), stretch_start, at);
                }
                (before, prev, open, unknown, count) = (Some("<s>"), "<s>", false, false, 0);
                if *is_punct {
                    at += 1;
                    stretch_start = Some(at);
                    continue;
                }
                stretch_start = None;
            }
            let n = *n;
            // docs/spec/decoder.md §3.3 (the learned-boost exception): a word the learner boosted (lp above its best capped lp under its reading, the test of
            // `boosted`) was scored by the decoder without the Kneser-Ney substitution; score it the same way here.
            // A word that matched a rule 10 record (`sinit`) is not one of those; its lp is its own entry's (docs/spec/learning.md §7.2, the pool is unlifted).
            // A word of the user is one when its entry in the lexicon was raised, or when it has none and was picked in this context.
            let own = |s: &[String]| st.capped.best_lp_with(s, w, self.tone3).or_else(|| self.user_lp(s, w, today));
            let learned = !sinit && self.syls.get(at..at + n).and_then(own).is_some_and(|best| *lp > best);
            // A learned word is scored by P2 alone (no Kneser-Ney substitution, no table), as in the decoder.
            // A fixed word is the right neighbour that closes the stretch before it (`End::Next`), so (b') applies to its term.
            let fixed_here = self.fixed.iter().any(|f| f.start == at);
            let u = if fixed_here { close_u(before, unknown, count) } else { before };
            total += if *mixed {
                *lp + delta // docs/spec/decoder.md §4.7: the edge's whole score (its delta is 0)
            } else if learned {
                st.lm.decode_word_learned_by_id(cfg.lam, id(prev), id(w), *lp)
            } else {
                st.lm.decode_word3_in(&mut memo, cfg, u.and_then(id), id(prev), id(w), *lp)
            } - delta;
            // The stretch after a fixed word starts from (unknown, that word); inside a stretch the history is the last two words.
            before = if fixed_here { None } else { Some(prev) };
            (unknown, count) = if fixed_here { (true, 0) } else { (unknown, count + 1) };
            at += n;
            if fixed_here {
                stretch_start = Some(at);
            }
            (prev, any, open) = (w, true, true);
        }
        any.then(|| {
            if open {
                total + eos_term(&mut memo, close_u(before, unknown, count).and_then(id), id(prev), stretch_start, at)
            } else {
                total
            }
        })
    }
}
