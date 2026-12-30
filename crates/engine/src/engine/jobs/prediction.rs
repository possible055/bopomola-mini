use super::pred_job::{
    PCall, PGroup, PHit, PQuery, PREDICT_CHAIN_MODEL_K, PredJob, PredPlan, PredResult, assemble_chain_row,
    assemble_row, order_pred_by_model,
};
use super::rerank::next_generation;
use crate::engine::composition::{EN_WORD_KEY, EnWords, Fixed, MixedMark, Pred, PredPreview};
use crate::engine::{
    ABBR_MAX_UNITS, ENGLISH_RECORD_MAX, Engine, EngineError, Layout, MAX_SYLLABLES, Output, PREDICT_BACK, PREDICT_MAX,
    PREDICT_SCAN,
};
use crate::learn::{EN_PREFIX, Level, NEWWORD, context_key, is_han, record_key};
use crate::lm::history;
use crate::predict::{Mode, Unit, abbr_cuts, reading_matches_in, unit_of_syllable};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

impl Engine {
    /// Every place that empties the row comes through here. docs/spec/prediction.md §12.3: it also ends what was owed (the job in the shell's hands goes
    /// stale) and renews `pred_gen`.
    pub(in crate::engine) fn clear_pred(&mut self) {
        self.pred_chain = false;
        self.clear_pred_keep_chain();
    }

    /// Private helper exclusively for `plan_pred` so recomputing/catching-up a chain row preserves `self.pred_chain`.
    pub(in crate::engine) fn clear_pred_keep_chain(&mut self) {
        self.pred.clear();
        self.pred_preview = None;
        self.pred_owed = false;
        self.pred_job = None;
        self.pred_gen = next_generation();
        self.pred_live.store(self.pred_gen, std::sync::atomic::Ordering::Release);
    }

    pub(in crate::engine) fn enter_pred_preview(&mut self, sel: usize) -> Result<Output, EngineError> {
        self.pred_preview = Some(PredPreview { sel, rerank: None });
        self.handled()
    }

    pub(in crate::engine) fn cancel_pred_preview(&mut self) -> Result<(), EngineError> {
        if let Some(result) = self.pred_preview.take().and_then(|p| p.rerank) {
            self.apply_rerank(result)?;
        }
        Ok(())
    }

    pub(in crate::engine) fn accept_pred_preview(&mut self) -> Result<String, EngineError> {
        let Some(preview) = &self.pred_preview else { return Ok(String::new()) };
        Ok(self.choose_pred(preview.sel, false)?.commit)
    }

    /// docs/spec/macos-shell.md §8.6.4: the output value of a prediction row, 2 when the setting is vertical and
    /// there is a row, else 0. Read from the current setting, not fixed at any time: the row has no opening.
    pub(in crate::engine) fn pred_vertical(&self) -> u32 {
        if self.cand_vertical && !self.pred.is_empty() { 2 } else { 0 }
    }

    /// The row as output fields (candidates, selected, total); `columns` and `first` stay 0.
    pub(in crate::engine) fn pred_view(&self) -> (Vec<String>, Option<usize>, u32) {
        let selected = self.pred_preview.as_ref().map(|preview| preview.sel);
        (self.pred.iter().map(|p| p.word.clone()).collect(), selected, self.pred.len() as u32)
    }

    /// The best entry of every word the table names, built once per (lexicon, model); `None` without a table or a model.
    pub(in crate::engine) fn en_cache(&mut self) -> Option<Arc<EnWords>> {
        let (st, table) = (self.lm.clone()?, self.en_table.clone()?);
        let key = (Arc::as_ptr(&st.capped) as usize, st.lm.identity());
        if let Some(c) = self.en_words.clone().filter(|c| c.key == key) {
            return Some(c);
        }
        let c =
            Arc::new(EnWords { key, words: st.capped.predict_index(&st.lm).digit_words_shared(&table.all_words()) });
        self.en_words = Some(c.clone());
        Some(c)
    }

    /// docs/spec/prediction.md §3.1, §3.3: one `predict` per start (decoded word starts, positions inside words,
    /// the cursor), merged and reordered by what was learned. Plan, compute and apply in this call: the way every call site that
    /// stays synchronous gets its row (docs/spec/prediction.md §12.5).
    /// Empty while off, without a model (except open non-ASCII letters-only English runs, which compute `run_row()` without a
    /// model, docs/spec/prediction.md §3.5), when the cursor is not at the end, or when the candidate window is open.
    /// Exact lowercase English word match for the unfinished Zhuyin syllable before a tone key or Space closes it.
    pub(in crate::engine) fn pending_english_exact(&self) -> Option<&str> {
        if !self.shadow_on()
            || self.pend_plain
            || self.pend_tone.is_some()
            || !self.run.is_empty()
            || self.cands.is_some()
            || self.cursor != self.syls.len()
            || self.backtick_leader
            || self.drun.is_some()
            || self.typed.len() < 2
            || self.typed.len() >= ENGLISH_RECORD_MAX
            || !self.typed.bytes().all(|b| b.is_ascii_lowercase())
        {
            return None;
        }
        self.auto_table.as_deref()?.has(&self.typed).then_some(self.typed.as_str())
    }

    pub(in crate::engine) fn prepend_pending_english(&mut self) {
        let Some(word) = self.pending_english_exact().map(str::to_string) else { return };
        self.pred.retain(|p| !(p.key == EN_WORD_KEY && p.word == word));
        self.pred.insert(
            0,
            Pred {
                word,
                reading: Vec::new(),
                start: self.cursor,
                key: EN_WORD_KEY.to_string(),
                weight: 0.0,
                from_next: false,
            },
        );
        self.pred.truncate(PREDICT_MAX);
    }

    pub(in crate::engine) fn recompute_pred(&mut self) {
        if let Some(job) = self.plan_pred(false) {
            let r = job.run();
            self.finish_pred(r);
        } else {
            self.prepend_pending_english();
        }
    }

    /// The call sites that may leave the row to a background thread (docs/spec/prediction.md §12.5: `key`, `pick`, `apply_rerank`): with `set_pred_async`
    /// the row is planned now and owed until `apply_pred_job`, else it is computed now, as `recompute_pred` does.
    pub(in crate::engine) fn refresh_pred(&mut self) {
        if !self.pred_async {
            return self.recompute_pred();
        }
        if let Some(job) = self.plan_pred(true) {
            self.pred_owed = true;
            self.pred_job = Some(job);
        } else {
            self.prepend_pending_english();
        }
    }

    /// docs/spec/prediction.md §12.4: a row that is still owed is computed now, before anything reads it or changes what it reads. `recompute_pred`
    /// clears the owed flag and renews `pred_gen`, so the job in the shell's hands goes stale.
    pub(in crate::engine) fn catch_up_pred(&mut self) {
        if !self.pred_owed {
            return;
        }
        self.pred_catch_ups += 1;
        self.recompute_pred();
    }

    /// Whether fixing `word` under `reading` shows it. A word learned from a pack that is off now would show other characters.
    fn can_type(&self, reading: &[String], word: &str) -> bool {
        self.in_lexicon(reading, word)
            || self.is_user_word(reading, word)
            || self.learner.new_word_day(reading, word).is_some()
    }

    /// O(bucket) learned next-word weights under `key` via `Learner::context_records` (`PRED-CHAIN-2`).
    /// Preserves 2-char `Level::LastChar` matching, deduplicates by `word` keeping max weight, and caps at `PREDICT_MAX`.
    pub(in crate::engine) fn chain_learned_weights(&self, key: &str, today: i64) -> Vec<(Vec<String>, String, f64)> {
        let rk = record_key(key.to_string(), None);
        let mut seen_pairs: HashSet<(&[String], &str)> = HashSet::new();
        let mut best_by_word: HashMap<&str, (&[String], f64)> = HashMap::new();
        for r in self.learner.context_records(&rk) {
            if r.word.is_empty() || !r.word.chars().all(is_han) || r.reading.is_empty() {
                continue;
            }
            if !seen_pairs.insert((r.reading.as_slice(), r.word.as_str())) || !self.can_type(&r.reading, &r.word) {
                continue;
            }
            let w = self.learned_weight(key, None, &r.reading, &r.word, today);
            if w > 0.0 {
                match best_by_word.entry(r.word.as_str()) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert((r.reading.as_slice(), w));
                    }
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        let cur = e.get_mut();
                        if w > cur.1 || (w == cur.1 && r.reading.as_slice() < cur.0) {
                            *cur = (r.reading.as_slice(), w);
                        }
                    }
                }
            }
        }
        let mut out: Vec<(Vec<String>, String, f64)> =
            best_by_word.into_iter().map(|(word, (rd, w))| (rd.to_vec(), word.to_string(), w)).collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        out.truncate(PREDICT_MAX);
        out
    }

    /// docs/spec/prediction.md §12.1, the plan: everything `recompute_pred` does on the main thread, up to the `predict_*_capped` calls. Clears the row
    /// first (as it always did) and returns the queries as a job, or `None` when there is none to run: the row is then final (empty, or an English run's).
    /// `background`: the job goes to another thread (`refresh_pred` with `set_pred_async`), the only case the small model may order the row (§3.3
    /// step 8); a row computed on the key path (`recompute_pred`, `catch_up_pred`) never runs it.
    pub(in crate::engine) fn plan_pred(&mut self, background: bool) -> Option<PredJob> {
        self.clear_pred_keep_chain();
        if self.layout == Layout::Pinyin {
            self.pred_chain = false;
            return None;
        }
        if self.layout == Layout::Flypy {
            self.pred_chain = false;
            if self.punct_popup.is_none() && !self.flypy.en_run.is_empty() {
                self.pred = self.flypy_run_row();
            }
            return None;
        }
        if !self.run.is_empty() {
            self.pred_chain = false;
            self.pred = self.run_row(); // docs/spec/prediction.md §3.5
            return None;
        }
        let n = self.syls.len();
        let (Some(st), true) = (
            self.lm.clone(),
            self.predict_on
                && self.cursor == n
                && self.cands.is_none()
                && self.run.is_empty()
                && self.pend_tone.is_none()
                && !self.backtick_leader,
        ) else {
            self.pred_chain = false;
            return None;
        };
        // Built here, on the key path, as before: the job's thread never builds it.
        let idx = st.capped.predict_index(&st.lm);
        let cfg = st.lm.scoring(self.profile);
        // docs/spec/english-mixed.md §7.6: right behind digits (tokens, or buffered keys that show as digits) the cursor start is read in the digit
        // context (v, D); buffered digits are not syllables, so no start in front of them is queried (choosing one would splice over them).
        let (dv, dcache) = match self.digit_pred_v(&st) {
            Some(v) => (Some(v), self.digit_env().map(|e| e.cache)),
            None => (None, None),
        };
        let dtable = self.digit_table.clone();
        // English before Chinese (docs/spec/english-mixed.md §8): the table and the word cache, only with both, a model, and the prediction on.
        let (etable, ecache) = (self.en_table.clone(), self.en_cache());
        let isolated = self.drun.as_ref().is_some_and(|r| r.m >= 1);
        // The unfinished units in order (one without the abbreviation composer); two or more can only read as an abbreviation.
        let pending: Vec<Vec<char>> = self
            .pend_prev
            .iter()
            .chain([&self.pend])
            .map(|u| u.iter().flatten().copied().collect::<Vec<_>>())
            .filter(|u| !u.is_empty())
            .collect();
        let multi = pending.len() > 1;
        let disp: Vec<char> = self.display.chars().collect();
        let learned = self.learning_read && !self.learner.is_empty();
        let today = self.today();
        let need_weights = background && self.pred_async && self.pred_model && self.jobs_on();
        let model_left = if self.tinylm.as_ref().is_some_and(|m| m.left_len().is_some()) {
            self.left_full.as_str()
        } else {
            self.left.as_str()
        };
        if self.pred_chain {
            let english_here = etable
                .as_deref()
                .zip(ecache.as_deref())
                .filter(|_| dv.is_none())
                .is_some_and(|(t, _)| self.english_before(n).is_some_and(|w| t.get(&w).is_some()));
            let valid_last = matches!(self.layout, Layout::Standard | Layout::Eten)
                && !self.syls.is_empty()
                && pending.is_empty()
                && self.drun.is_none()
                && dv.is_none()
                && !english_here
                && self
                    .path
                    .last()
                    .is_some_and(|last| !last.is_punct && !last.word.is_empty() && last.word.chars().all(is_han));
            if valid_last {
                let last = self.path.last().unwrap();
                let v = last.word.clone();
                let u = self.path.len().checked_sub(2).and_then(|i| {
                    let p = &self.path[i];
                    (!p.is_punct && !p.word.is_empty() && p.word.chars().all(is_han)).then(|| p.word.clone())
                });
                let prev_start = n.saturating_sub(last.syllables);

                let key = context_key(&format!("{}{}", self.left, self.display));
                let next_before = if need_weights { format!("{model_left}{}", self.display) } else { String::new() };
                let next_weights_vec = if learned { self.chain_learned_weights(&key, today) } else { Vec::new() };
                let next_gate = !next_weights_vec.is_empty();
                let next_limit = if need_weights { PREDICT_CHAIN_MODEL_K } else { PREDICT_MAX };
                let mut qs = vec![PQuery {
                    group: PGroup::Next,
                    start: n,
                    key,
                    shown: String::new(),
                    before: next_before,
                    gate: next_gate,
                    weights: Some(next_weights_vec),
                    call: PCall::NextWord { u, v },
                    units: Vec::new(),
                    mode: Mode::P,
                    limit: next_limit,
                    max_chars: None,
                }];

                if prev_start < n && !(prev_start..n).any(|i| self.is_punct(i)) {
                    let units: Vec<Unit> =
                        self.syls[prev_start..n].iter().filter_map(|y| unit_of_syllable(y)).collect();
                    if units.len() == n - prev_start {
                        let off_at = |i: usize| (0..i).map(|j| self.token_width(j)).sum::<usize>().min(disp.len());
                        let before_long: String = disp[..off_at(prev_start)].iter().collect();
                        let long_key = context_key(&format!("{}{before_long}", self.left));
                        let v_prev = history(if long_key == crate::learn::SENTINEL { "" } else { &long_key }, &st.lm)
                            .to_string();
                        let shown: String = disp[off_at(prev_start)..off_at(n)].iter().collect();
                        // O(bucket) gate via `context_records` (never `pred_gate`'s full-table scan).
                        let (long_gate, long_weights) = if !learned {
                            (false, Some(Vec::new()))
                        } else if !self.scan_gate {
                            (true, None)
                        } else {
                            let rk = record_key(long_key.clone(), None);
                            let mut seen_pairs: HashSet<(&[String], &str)> = HashSet::new();
                            let mut table: Vec<(Vec<String>, String, f64)> = Vec::new();
                            for r in self.learner.context_records(&rk) {
                                if r.word.is_empty()
                                    || r.reading.is_empty()
                                    || !reading_matches_in(&units, &r.reading, Mode::P)
                                {
                                    continue;
                                }
                                if !seen_pairs.insert((r.reading.as_slice(), r.word.as_str())) {
                                    continue;
                                }
                                let w = self.learned_weight(&long_key, None, &r.reading, &r.word, today);
                                if w > 0.0 {
                                    table.push((r.reading.clone(), r.word.clone(), w));
                                }
                            }
                            (!table.is_empty(), Some(table))
                        };
                        let long_limit = if long_gate { PREDICT_SCAN } else { PREDICT_MAX };
                        let long_max_chars = self.cand_len_cap.then_some(units.len());
                        qs.push(PQuery {
                            group: PGroup::Long,
                            start: prev_start,
                            key: long_key,
                            shown,
                            before: String::new(),
                            gate: long_gate,
                            weights: long_weights,
                            call: PCall::General(v_prev),
                            units,
                            mode: Mode::P,
                            limit: long_limit,
                            max_chars: long_max_chars,
                        });
                    }
                }

                // In chain mode, only check `PGroup::Next`'s `before` so punctuation/English/digits before `v` do not suppress TinyLM.
                let model = self
                    .tinylm
                    .clone()
                    .filter(|_| need_weights)
                    .filter(|_| qs[0].before.chars().last().is_none_or(is_han));
                self.pred_live.store(self.pred_gen, std::sync::atomic::Ordering::Relaxed);
                return Some(PredJob {
                    generation: self.pred_gen,
                    st,
                    cfg,
                    dtable,
                    dcache,
                    etable,
                    ecache,
                    plan: Arc::new(PredPlan { qs, epoch: model.as_ref().map_or(0, |m| m.pred_epoch()), model }),
                    live: self.pred_live.clone(),
                    demote: self.demote,
                });
            }
            self.pred_chain = false;
        }
        let off = |i: usize| (0..i).map(|j| self.token_width(j)).sum::<usize>().min(disp.len());
        // One unit reads the same in both modes; only two or more can be an abbreviation.
        let mode = if multi { Mode::PA } else { Mode::P };
        // docs/spec/prediction.md §3.1: the last two path tokens' starts, and the start of every earlier one within `PREDICT_BACK`, far to
        // near. Positions inside words within `PREDICT_BACK` come last, except inside a word the user fixed (`frozen == false`):
        // choosing such an item would take the user's choice (and its pending learn) apart. Inside a frozen word a start is
        // fine (docs/spec/prediction.md §3.1): the pick takes the frozen word apart, which is not the user's choice.
        // Two or more units match nothing that holds a complete syllable (docs/spec/prediction.md §6): only the cursor start is queried.
        let starts = if multi || isolated { Vec::new() } else { self.path_starts() };
        let k = starts.len();
        let long_starts: Vec<usize> =
            starts.iter().enumerate().filter(|&(i, &s)| i + 2 >= k || s + PREDICT_BACK >= n).map(|(_, &s)| s).collect();
        let mid: Vec<usize> = (n.saturating_sub(PREDICT_BACK)..if multi || isolated { 0 } else { n })
            .filter(|&p| !long_starts.contains(&p) && !self.fixed.iter().any(|f| !f.frozen && f.start < p && p < f.end))
            .collect();
        // docs/spec/prediction.md §3.3 step 8: the weights are copied into the plan only when the small model may order this row; every other plan
        // (synchronous mode, the hosts without `set_pred_model`, a row computed on the key path) keeps the gate's early exit and copies nothing.
        // docs/spec/semantic-rerank.md §5.2: the text the small model reads in front of an item, as the rerank jobs take it (`left_full` for a model
        // declaring a left length, else `left`).
        // One start's query, made now (the gate reads the learner, which only the main thread changes); `None` where the start gives no row.
        let query = |s: usize, group: PGroup| -> Option<PQuery> {
            if (s..n).any(|i| self.is_punct(i)) {
                return None;
            }
            let mut units: Vec<Unit> = self.syls[s..n].iter().filter_map(|y| unit_of_syllable(y)).collect();
            if units.len() != n - s {
                return None;
            }
            units.extend(pending.iter().map(|chars| Unit { chars: chars.clone(), done: false, tone: None }));
            let digits_here = s == n && dv.is_some() && dcache.is_some() && dtable.is_some();
            // docs/spec/semantic-rerank.md §5.2: the English word before the composition gives no row of its own on an empty composition
            // (today the same start returns nothing below: no units and no English token).
            if s == 0 && units.is_empty() && !digits_here {
                return None;
            }
            // The digit context goes first (docs/spec/english-mixed.md §8).
            let english = etable.as_deref().zip(ecache.as_deref()).filter(|_| !digits_here).and_then(|(t, _)| {
                let w = self.english_before(s)?;
                t.get(&w)?;
                Some(w)
            });
            if units.is_empty() && !digits_here && english.is_none() {
                return None;
            }
            let before: String = disp[..off(s)].iter().collect();
            let key = context_key(&format!("{}{before}", self.left));
            let v = history(if key == crate::learn::SENTINEL { "" } else { &key }, &st.lm).to_string();
            let shown: String = disp[off(s)..off(n)].iter().collect();
            // A start no record can match scans 9 and weighs nothing: its row is the slice-1 one, cheaper.
            // New-word records are no context record (docs/spec/learning.md §8.3): they never open the wider scan.
            let (gate, weights) = self.pred_gate(learned, &key, &units, mode, today, need_weights);
            let limit = if gate { PREDICT_SCAN } else { PREDICT_MAX };
            let max_chars = self.cand_len_cap.then_some(units.len());
            let call = match english {
                _ if digits_here => PCall::Digits(dv.clone().unwrap_or_default()),
                Some(word) => PCall::English(word, v),
                None => PCall::General(v),
            };
            let before = if need_weights { format!("{model_left}{before}") } else { String::new() };
            Some(PQuery { group, start: s, key, shown, before, gate, weights, call, units, mode, limit, max_chars })
        };
        // Path starts are strictly increasing (every token is at least one position wide), so no start repeats.
        let mut qs: Vec<PQuery> = long_starts.into_iter().filter_map(|s| query(s, PGroup::Long)).collect();
        if pending.is_empty() && dv.is_none() && etable.is_none() {
            // no cursor start
        } else if self.abbr && !pending.is_empty() {
            let digits_here = dv.is_some() && dcache.is_some() && dtable.is_some();
            let english_here = !digits_here
                && etable
                    .as_deref()
                    .zip(ecache.as_deref())
                    .and_then(|(t, _)| self.english_before(n).and_then(|w| t.get(&w)))
                    .is_some();
            if digits_here || english_here {
                qs.extend(query(n, PGroup::Cursor));
            } else {
                let symbols: Vec<char> = pending.iter().flatten().copied().collect();
                let (cuts, _) = abbr_cuts(&symbols, n, ABBR_MAX_UNITS, MAX_SYLLABLES, |s| idx.has_toneless_syllable(s));
                if cuts.len() <= 1 {
                    qs.extend(query(n, PGroup::Cursor));
                } else {
                    let before: String = disp[..off(n)].iter().collect();
                    let key = context_key(&format!("{}{before}", self.left));
                    let v = history(if key == crate::learn::SENTINEL { "" } else { &key }, &st.lm).to_string();
                    for cut in &cuts {
                        let units: Vec<Unit> =
                            cut.iter().map(|c| Unit { chars: c.chars().collect(), done: false, tone: None }).collect();
                        let mode_c = if units.len() > 1 { Mode::PA } else { Mode::P };
                        let max_chars = self.cand_len_cap.then_some(units.len());
                        // An abbreviation's cuts (up to `ABBR_MAX_CUTS`) never copy weights: the job scores their items as offered.
                        let (gate, weights) = self.pred_gate(learned, &key, &units, mode_c, today, false);
                        let limit = if gate { PREDICT_SCAN } else { PREDICT_MAX };
                        let before = if need_weights { format!("{model_left}{before}") } else { String::new() };
                        qs.push(PQuery {
                            group: PGroup::Cut,
                            start: n,
                            key: key.clone(),
                            shown: String::new(),
                            before,
                            gate,
                            weights,
                            call: PCall::General(v.clone()),
                            units,
                            mode: mode_c,
                            limit,
                            max_chars,
                        });
                    }
                }
            }
        } else {
            qs.extend(query(n, PGroup::Cursor));
        }
        // docs/spec/prediction.md §3.1: the positions inside words come last, far to near.
        qs.extend(mid.into_iter().filter_map(|s| query(s, PGroup::Mid)));
        if qs.is_empty() {
            return None;
        }
        // docs/spec/prediction.md §3.3 step 8: the small model orders the row only in a job planned for another thread (§12; it must not run on the
        // thread that handles keys) of a shell that turned it on (`set_pred_model`), with the correction on, no query in an English word's or a digit's context, and every start's text empty or ending
        // in Han (after English or a digit the model has no Han context to go on).
        let model = self
            .tinylm
            .clone()
            .filter(|_| background && self.pred_async && self.pred_model && self.jobs_on())
            .filter(|_| !qs.iter().any(|q| matches!(q.call, PCall::English(..) | PCall::Digits(..))))
            .filter(|_| qs.iter().all(|q| q.before.chars().last().is_none_or(is_han)));
        self.pred_live.store(self.pred_gen, std::sync::atomic::Ordering::Relaxed);
        Some(PredJob {
            generation: self.pred_gen,
            st,
            cfg,
            dtable,
            dcache,
            etable,
            ecache,
            plan: Arc::new(PredPlan { qs, epoch: model.as_ref().map_or(0, |m| m.pred_epoch()), model }),
            live: self.pred_live.clone(),
            demote: self.demote,
        })
    }

    /// docs/spec/prediction.md §3.3 steps 2 and 8, one start's gate: whether a record of the learner can match it (a record outside the new-word and
    /// English contexts whose reading matches the units; every record when `scan_gate` is off). Without `need` (the plan's row is not ordered by the
    /// small model, or the start is an abbreviation's cut) this is the gate as it always was, stopping at the first match, and no weights. With it,
    /// the learner's distinct readings are scanned instead (`Learner::by_reading`, each reading tested once), and the weights are the learner's answer
    /// under the start's key for each matching reading: what `learned_weight` gives an item. `None` for the weights when the gate opened without a scan (`scan_gate` off).
    pub(in crate::engine) fn pred_gate(
        &self,
        learned: bool,
        key: &str,
        units: &[Unit],
        mode: Mode,
        today: i64,
        need: bool,
    ) -> (bool, Option<Vec<(Vec<String>, String, f64)>>) {
        let matches = |r: &crate::learn::Record| {
            r.context != NEWWORD && !r.context.starts_with(EN_PREFIX) && reading_matches_in(units, &r.reading, mode)
        };
        if !need {
            return (learned && (!self.scan_gate || self.learner.records().iter().any(matches)), None);
        }
        if !learned {
            return (false, Some(Vec::new()));
        }
        if !self.scan_gate {
            return (true, None);
        }
        // Over the learner's index, each distinct reading once: the same readings as a pass over every record, without testing a reading per record.
        let recs = self.learner.records();
        let readings: Vec<&[String]> = self
            .learner
            .by_reading()
            .filter(|(rd, ix)| reading_matches_in(units, rd, mode) && ix.iter().any(|&i| matches(&recs[i])))
            .map(|(rd, _)| rd)
            .collect();
        if readings.is_empty() {
            return (false, Some(Vec::new()));
        }
        let rk = record_key(key.to_string(), None);
        let mut table = Vec::new();
        for rd in readings {
            let (lv, hits) = self.learner.lookup(&rk, rd, today);
            if lv != Level::Global {
                table.extend(hits.into_iter().map(|(w, x)| (rd.to_vec(), w.to_string(), x)));
            }
        }
        (true, Some(table))
    }

    /// docs/spec/prediction.md §12.1, the apply: steps 2 to 7 of docs/spec/prediction.md §3.3 on what the queries returned, which set `self.pred`.
    /// The row's order is decided here, with the learner (`learned_weight`); the job may have run the same steps on the plan's copy of the weights
    /// (`PQuery::weights`) only to choose what to score.
    pub(in crate::engine) fn finish_pred(&mut self, r: PredResult) {
        let today = self.today();
        let weight = |q: &PQuery, h: &PHit| {
            if q.gate { self.learned_weight(&q.key, None, &h.reading, &h.word, today) } else { 0.0 }
        };
        let all = if r.plan.qs.iter().any(|q| q.group == PGroup::Next) {
            assemble_chain_row(&r.plan.qs, &r.hits, r.model.as_ref(), &weight)
        } else {
            let mut row = assemble_row(&r.plan.qs, &r.hits, &weight);
            if let Some(m) = &r.model {
                order_pred_by_model(&mut row, m);
            }
            row
        };
        self.pred = all;
        self.prepend_pending_english();
    }

    /// Weight of `word` for `reading` under context `key` (sentence-start key: `next` is the syllable after the word, `None` for a
    /// predicted word, which ends at the cursor) at the exact or last-character level; the global level
    /// counts 0 (docs/spec/learning.md §5.3: it never overrides what the model is sure of).
    pub(in crate::engine) fn learned_weight(
        &self,
        key: &str,
        next: Option<&str>,
        reading: &[String],
        word: &str,
        today: i64,
    ) -> f64 {
        if !self.learning_read {
            return 0.0;
        }
        let key = record_key(key.to_string(), next);
        match self.learner.lookup(&key, reading, today) {
            (Level::Global, _) => 0.0,
            (_, hits) => hits.iter().find(|h| h.0 == word).map_or(0.0, |h| h.1),
        }
    }

    /// docs/spec/prediction.md §3.4: replace `syls[start..cursor]` by the item's reading, fix the word over it, move the cursor behind
    /// it. With learning on `pre` is `Some("")` (docs/spec/learning.md §4.3): taught at commit like a re-pick, with nothing displaced.
    pub(in crate::engine) fn choose_pred(&mut self, i: usize, chain: bool) -> Result<Output, EngineError> {
        self.pred_preview = None;
        let p = self.pred.swap_remove(i);
        self.apply_pred(p, chain)
    }

    /// `choose_pred` for an item already taken out of the row (or out of a window that carried the row, docs/spec/prediction.md §5).
    /// Only explicit row picks start a chain. Typing through a preview and window picks do not.
    pub(in crate::engine) fn apply_pred(&mut self, mut p: Pred, chain: bool) -> Result<Output, EngineError> {
        if self.layout == Layout::Flypy {
            return self.flypy_apply_pred(p);
        }
        if p.key == EN_WORD_KEY {
            return self.apply_word_pred(p);
        }
        if p.key.starts_with(EN_PREFIX) {
            return self.apply_mixed_pred(p);
        }
        let digits = self.digit_pre_pick(&mut p)?;
        let mut o = self.apply_pred_at(p, chain)?;
        o.commit.insert_str(0, &digits);
        Ok(o)
    }

    pub(in crate::engine) fn apply_pred_at(&mut self, p: Pred, chain: bool) -> Result<Output, EngineError> {
        let Pred { word, reading, start, key, from_next, .. } = p;
        // Zero-key next-word picks of multi-reading words suppress learning so ambiguous readings are not written without user syllables (PRED-CHAIN-2).
        let suppress_multi = from_next
            && self.lm.as_ref().is_some_and(|st| st.capped.predict_index(&st.lm).word_has_multiple_readings(&word));
        let pre = (self.learning && !suppress_multi).then(String::new);
        self.clear_pred();
        self.clear_pend();
        let (m, end) = (reading.len(), self.cursor);
        // docs/spec/keys-and-composition.md §6.3: a row pick keeps the words outside `[start, end)` as shown, as a window re-pick does.
        // Rows exist only with the cursor at the end, so no index right of it moves.
        let frozen = self.freeze_outside(start, end);
        self.fixed.retain(|f| !(f.start < end && start < f.end));
        self.fixed.extend(frozen);
        self.syls.splice(start..end, reading);
        let key = pre.is_some().then_some(key);
        self.fixed.push(Fixed {
            start,
            end: start + m,
            word,
            pre,
            key,
            pick_keys: Vec::new(),
            zh: None,
            frozen: false,
            split_off: false,
            displaced_new: Vec::new(),
            mixed: MixedMark::default(),
            own: None,
            whole: None,
            from_half_punct: false,
        });
        self.fixed.sort_by_key(|f| f.start);
        self.cursor = start + m;
        self.refresh()?;
        let commit = self.flush_cap()?;
        if chain
            && matches!(self.layout, Layout::Standard | Layout::Eten)
            && !self.syls.is_empty()
            && self.cursor == self.syls.len()
            && self.predict_on
            && self.lm.is_some()
        {
            self.pred_chain = true;
            self.pred_dirty = true;
        }
        Ok(self.view(true, commit))
    }
}
