use crate::engine::Engine;
use crate::engine::jobs::SinitStats;
use crate::learn::{
    EN_PREFIX, Learner, NEWWORD_BREAK, NEWWORD_DIGITS, NEWWORD_MAX, NEWWORD_MIN, NEWWORD_SHADOW, NEXT_PREFIX, Record,
    context_key, english_of, fine_key, is_han, is_single, local_day, mid_key, record_key,
};
use crate::learn_store::{JOURNAL_MAX, LearnStore, Opened, PREV_MIN, StoreError};
use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

impl Engine {
    /// docs/spec/learning.md §3: off by default. Turning it off drops pending learns; a span is learned only if the flag was
    /// on both when it was chosen and at commit. It never makes a rerank job stale (docs/spec/semantic-rerank.md §6.2):
    /// the flag does not change decoding, which reads the learner whenever it is non-empty; it only decides
    /// whether picks are recorded. The shell sends it before every key (docs/spec/learning.md §3).
    /// docs/spec/learning.md §8.1: turning it off while composing, or any key handled while it is off (`key`), marks the
    /// composition, so its commit learns no new word even when learning is back on by then (text typed during the pause
    /// is never stored next to a later re-pick). The mark goes when the composition is empty again.
    pub fn set_learning(&mut self, on: bool) {
        self.learning = on;
        if !on {
            self.fixed.iter_mut().for_each(|f| {
                f.pre = None;
                f.displaced_new.clear();
                f.mixed.picked = 0;
            });
            self.flypy.confirmed.iter_mut().for_each(|c| {
                c.displaced = None;
                c.displaced_new.clear();
                c.en_mixed_learn = None;
            });
            self.pinyin.clear_pending();
            if !self.syls.is_empty()
                || self.pend.iter().any(Option::is_some)
                || !self.flypy.is_empty()
                || !self.pinyin.is_empty()
            {
                self.paused = true;
            }
        }
    }

    /// docs/spec/learning.md §3.2: whether decoding, candidate lists, prediction rows and rerank jobs read `self.learner`
    /// (default true). Calling with the current value is a pure no-op (keeps any pending `RerankJob` and `PredJob`).
    /// Toggling (`true -> false` or `false -> true`) invalidates pending rerank jobs and bumps `pred_gen` / drops any
    /// pending `PredJob` without running `catch_up_pred`. Does not clear `self.learner` or alter write paths.
    pub fn set_learning_read(&mut self, on: bool) {
        if self.learning_read == on {
            return;
        }
        self.learning_read = on;
        self.drop_derived();
    }

    pub(in crate::engine) fn read_learner(&self) -> Option<&Learner> {
        self.learning_read.then_some(&self.learner)
    }

    /// Test hook: whether new-word B learns (default on). Off is S4 alone (docs/spec/learning.md §13.2 baseline).
    pub fn set_newword(&mut self, on: bool) {
        self.newword = on;
    }

    /// Test hook: variant B (`NEWWORD_SUBSPANS`, on by default) on or off.
    pub fn set_newword_subspans(&mut self, on: bool) {
        self.subspans = on;
    }

    /// docs/spec/learning.md §10.2: load `dir/learning.tsv` (memory pruned only; the file is tidied by the first write, which
    /// is always a full rewrite). On error the previous learner and store stay. `must_rewrite` and
    /// bit0 are left as they are: only a successful full rewrite or clear clears them.
    pub fn learning_open(&mut self, dir: &Path) -> Result<Opened, StoreError> {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: replaces the learner, which the row reads and keeps; an owed row is computed first
        self.invalidate();
        let (store, records, opened) = LearnStore::open(dir)?;
        self.learner = Learner::from_records(records);
        self.faded = 0;
        self.prune_learner();
        self.clear_decode_caches();
        self.store = Some(store);
        self.last_full = None;
        self.appended = 0;
        Ok(opened)
    }

    /// docs/spec/learning.md §9.2: forget everything: memory, pending learns, files. Memory and pending learns go even when
    /// deleting the files fails. Without a store (no successful `learning_open`) it is an error: there
    /// is no file it could have deleted, and the shell must not show the clear as done.
    pub fn learning_clear(&mut self) -> Result<(), StoreError> {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: empties the learner, which the row reads and keeps; an owed row is computed first
        self.invalidate();
        if self.store.is_some() {
            self.must_rewrite = true;
            self.forget_owed = true;
        }
        self.learner.clear();
        self.fixed.iter_mut().for_each(|f| {
            f.pre = None;
            f.displaced_new.clear();
            f.mixed.picked = 0;
        });
        self.flypy.confirmed.iter_mut().for_each(|c| {
            c.displaced = None;
            c.displaced_new.clear();
            c.is_new = false;
            c.en_mixed_learn = None;
        });
        self.pinyin.clear_pending();
        self.clear_decode_caches();
        let store = self.store.as_ref().ok_or(StoreError::Io)?;
        store.clear()?;
        // The next write starts a new file from the header by the day rule, not by finding none.
        self.last_full = None;
        self.appended = 0;
        self.faded = 0;
        self.forget_owed = false;
        self.must_rewrite = false;
        self.write_failed = false;
        Ok(())
    }

    /// bit0: the last full rewrite of the learning file failed (docs/spec/learning.md §10.4).
    pub fn learning_status(&self) -> u32 {
        self.write_failed as u32
    }

    pub fn learner(&self) -> &Learner {
        &self.learner
    }

    /// Test hook (docs/spec/prediction.md §3.3 step 1): false turns the "could a record match" gate off.
    pub fn set_scan_gate(&mut self, on: bool) {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: `scan_gate` is read by the row's plan, which keeps the row; an owed row is computed first
        self.scan_gate = on;
    }

    /// Test hook (docs/spec/learning.md §5.4): ε of the global level.
    pub fn set_eps_global(&mut self, eps: f64) {
        self.eps_global = eps;
        self.clear_decode_caches();
    }

    /// Tests only (SINIT): the factor on the three sizes of the learning term in the fused score (`lm::EPS_SINIT_FINE` 4, `lm::EPS_SINIT_MID` 4, `lm::EPS_SINIT_COARSE` 2; 1 is the shipping value), to show that the knob acts and that 0 is no record.
    /// Taken by the jobs made after it; it does not drop the pending one.
    pub fn set_eps_sinit(&mut self, eps: f64) {
        self.eps_sinit = eps;
    }

    /// What SINIT did in the current decode (see `SinitStats`); all 0 after any change that drops the job, until the next decode.
    pub fn sinit_stats(&self) -> SinitStats {
        self.sinit
    }

    /// Test-purpose clock: day number to use instead of the local day.
    pub fn set_today(&mut self, day: Option<i64>) {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: `today` is read by the row's apply, which keeps the row; an owed row is computed first
        self.today = day;
        self.clear_decode_caches();
    }

    pub(in crate::engine) fn today(&self) -> i64 {
        self.today.unwrap_or_else(local_day)
    }

    /// docs/spec/learning.md §10.3 write after a learning commit: append `touched` when allowed, else a full rewrite.
    /// Without a store only memory is pruned (to keep CAPACITY).
    pub(in crate::engine) fn persist(&mut self, touched: &[Record]) {
        let today = self.today();
        let Some(store) = &self.store else {
            self.learner.prune(today);
            return;
        };
        let append_ok =
            !self.must_rewrite && self.last_full == Some(today) && self.appended + touched.len() < JOURNAL_MAX;
        if append_ok && store.append(touched).is_ok() {
            self.appended += touched.len();
            return;
        }
        self.rewrite(false);
    }

    fn prune_learner(&mut self) {
        let before = self.learner.records().len();
        self.learner.prune(self.today());
        self.faded += before - self.learner.records().len();
    }

    /// docs/spec/learning.md §10.3 full rewrite: prune, then replace the file. Success clears `must_rewrite` and bit0; a
    /// failure leaves `must_rewrite` set and sets bit0. No-op without a store. When much has faded, the file is kept as
    /// `learning.tsv.prev` first; if that fails, the file stays as it is.
    pub(in crate::engine) fn rewrite(&mut self, forgetting: bool) {
        let today = self.today();
        if self.store.is_none() {
            return;
        }
        self.must_rewrite = true;
        self.forget_owed |= forgetting;
        self.prune_learner();
        let Some(store) = &self.store else { return };
        let records = self.learner.records();
        let r = if self.forget_owed {
            let copy = store.delete_previous();
            store.save_forgetting(records).and(copy)
        } else if self.faded >= PREV_MIN && self.faded >= records.len() {
            store.keep_previous().and_then(|()| store.save(records))
        } else {
            store.save(records)
        };
        if r.is_ok() {
            self.faded = 0;
            self.forget_owed = false;
            self.must_rewrite = false;
            self.write_failed = false;
            self.last_full = Some(today);
            self.appended = 0;
        } else {
            self.write_failed = true;
        }
    }

    pub(in crate::engine) fn handle_learn_unwind(&mut self, res: std::thread::Result<()>) {
        if res.is_err() && self.store.is_some() {
            self.must_rewrite = true;
            self.write_failed = true;
        }
    }

    /// docs/spec/learning.md §4.1: runs after the commit text is known, inside its own `catch_unwind`: whatever fails here
    /// only costs this learn. `display` is the decoded composition text, without the unfinished symbols that the
    /// commit itself may carry (docs/spec/keys-and-composition.md §4.1 rule 12a): the context keys are offsets into it.
    pub(in crate::engine) fn learn_commit(&mut self, display: &str) {
        if !self.learning {
            return;
        }
        let new_on = self.newword && !self.paused;
        self.mixed_sweep(); // a pick whose syllables the commit's own key changed is not recorded
        if !(new_on && self.learner.has_new_words())
            && self.fixed.iter().all(|f| f.pre.is_none() && f.displaced_new.is_empty() && f.mixed.picked == 0)
        {
            return;
        }
        let res = catch_unwind(AssertUnwindSafe(|| {
            let today = self.today();
            let uses = if new_on { self.new_word_uses(today) } else { Vec::new() };
            // docs/spec/learning.md §4.5: a syllable only bit 5 accepted is never in a record, a key or a reading.
            let unk = self.bit5_unknown();
            let u = |i: usize| unk.get(i).copied().unwrap_or(false);
            let plans: Vec<_> = self
                .fixed
                .iter()
                .flat_map(|f| {
                    let Some(pre) = f.pre.as_ref().filter(|p| **p != f.word && !self.is_punct(f.start)) else {
                        return Vec::new();
                    };
                    if (f.start..f.end).any(u) {
                        return Vec::new();
                    }
                    let off: usize = (0..f.start).map(|i| self.token_width(i)).sum();
                    let before: String = display.chars().take(off).collect();
                    let ctx = f.key.clone().unwrap_or_else(|| context_key(&format!("{}{before}", self.left)));
                    // Sentence-start key: at sentence start the key holds the reading of the syllable after the word; a
                    // prediction pick (`f.key` set) was made at the end of the composition, so it is `^>$`.
                    let next = if f.key.is_some() { None } else { self.syls.get(f.end).map(String::as_str) };
                    let ctx = record_key(ctx, next);
                    let sentence_start = f.key.is_none() && ctx.starts_with(NEXT_PREFIX);
                    if sentence_start && u(f.end) {
                        return Vec::new(); // `^>` + a syllable only bit 5 accepted, or `^>$` made of it: neither key is recorded
                    }
                    let reading = self.syls[f.start..f.end].to_vec();
                    // docs/spec/learning.md §7.1: a sentence-start single character is also learned under the mid key (the next two syllables) and the fine key (the next three, or
                    // two and `$` when the composition ends there). A mid or fine key is not made when a syllable it needs is missing, English, a digit or punctuation
                    // (`mid_key`, `fine_key`), so a layer that is not recorded means no longer layer is; English and digits stop the coarse key too (`single_key_ok`),
                    // punctuation does not (`^>_punct_，` is recorded). The displaced word is halved under them too.
                    let (a, b, c) = (self.syls.get(f.end), self.syls.get(f.end + 1), self.syls.get(f.end + 2));
                    let (a, b, c) = (a.map(String::as_str), b.map(String::as_str), c.map(String::as_str));
                    let deeper: Vec<String> = if is_single(&f.word) && f.key.is_none() && ctx.starts_with(NEXT_PREFIX) {
                        let (mid_ok, fine_ok) = (!u(f.end + 1), !u(f.end + 1) && !u(f.end + 2));
                        [mid_ok.then(|| mid_key(a, b)).flatten(), fine_ok.then(|| fine_key(a, b, c)).flatten()]
                            .into_iter()
                            .flatten()
                            .collect()
                    } else {
                        Vec::new()
                    };
                    // The keys the displaced word was scored under at the pick (the coarse one and, for a single character, the mid and fine ones),
                    // those that are not a key of the commit.
                    let at_pick: Vec<String> =
                        f.pick_keys.iter().filter(|k| **k != ctx && !deeper.contains(k)).cloned().collect();
                    let deeper =
                        deeper.into_iter().map(|k| (k, reading.clone(), f.word.clone(), pre.clone(), Vec::new()));
                    [(ctx, reading.clone(), f.word.clone(), pre.clone(), at_pick)]
                        .into_iter()
                        .chain(deeper)
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut touched = Vec::new();
            for (ctx, reading, word, displaced, at_pick) in &plans {
                touched.extend(self.learner.teach(ctx, reading, word, displaced, today));
                for k in at_pick {
                    touched.extend(self.learner.halve(k, reading, displaced, today));
                }
            }
            // docs/spec/learning.md §4.3: a pick from the row of an open English run, when the text sent over the token and the row's syllables is the row's
            // writing: weight + 1 under `^en:` + the English part.
            let en: Vec<(String, Vec<String>, String)> = self
                .fixed
                .iter()
                .filter(|f| f.mixed.picked > 0)
                .filter_map(|f| {
                    let english = english_of(&self.syls[f.start])?;
                    let reading = self.syls.get(f.end..f.end + f.mixed.picked)?;
                    let word = self.mixed.as_ref()?.get(english, reading)?;
                    // `display` is the text being sent (`self.display` is taken by now): the token's characters, then one per syllable.
                    let off: usize = (0..f.start).map(|i| self.token_width(i)).sum();
                    let sent: String =
                        display.chars().skip(off).take(self.token_width(f.start) + f.mixed.picked).collect();
                    (sent == word).then(|| {
                        (format!("{EN_PREFIX}{}", english.to_ascii_lowercase()), reading.to_vec(), word.to_string())
                    })
                })
                .collect();
            for (key, reading, word) in &en {
                touched.push(self.learner.teach_en(key, reading, word, today));
            }
            // New-word B: learn (docs/spec/learning.md §8.2), halve what re-picks displaced and count the uses (docs/spec/learning.md §8.5, once a day).
            let halves: Vec<(Vec<String>, String)> = if self.newword {
                self.fixed.iter().flat_map(|f| f.displaced_new.clone()).collect()
            } else {
                Vec::new()
            };
            let learns = if new_on { self.new_word_spans() } else { Vec::new() };
            for (reading, word) in &learns {
                touched.push(self.learner.learn_new(reading, word, today));
            }
            for (reading, word) in &halves {
                touched.extend(self.learner.halve_new(reading, word, today));
            }
            for (reading, word) in &uses {
                touched.extend(self.learner.use_new(reading, word, today));
            }
            // Nothing touched (e.g. a single character under a one-character key or at `^>$`, docs/spec/learning.md §5.3, §7.1): no write, unless a full
            // rewrite is pending (a failed forget or rewrite). It is retried only by commits that reach
            // this point: learning on and at least one re-pick or displaced new word, or new-word B learning on
            // (no pause) with any new-word record in the learner (the early return above); other commits leave it
            // pending.
            if !touched.is_empty() || self.must_rewrite {
                self.persist(&touched);
            }
        }));
        self.handle_learn_unwind(res);
    }

    /// Whether the lexicon has `word` under `reading`. The new-word gate's one lexicon (docs/spec/learning.md §8.2 item 2) is
    /// `self.lex`, what `load_lexicon_packs` loaded: the base, overlay-add.tsv, sandhi-add.tsv, names-add.tsv and the
    /// packs this engine was built with, at their file scores (before capping and demotion). The new-word rules (docs/spec/learning.md §8.2 items 2 and 5), the shadow
    /// gate, the decoder's "the lexicon has it" check all use it.
    pub(in crate::engine) fn in_lexicon(&self, reading: &[String], word: &str) -> bool {
        self.lex.has_with(reading, word, self.colloq_on())
    }

    /// docs/spec/learning.md §8.2 item 2: the reading leaves room for a new word, i.e. no lexicon word under it scores above
    /// `NEWWORD_SHADOW` (no word at all also does).
    pub(in crate::engine) fn room_for_new_word(&self, reading: &[String]) -> bool {
        self.lex.entries_with(reading, self.colloq_on()).iter().all(|&(_, score)| score <= NEWWORD_SHADOW)
    }

    /// docs/spec/learning.md §8.2: the runs of single Han characters on the path at commit (split at punctuation, non-Han and
    /// `NEWWORD_BREAK`) that hold a character re-picked in the candidate window, are NEWWORD_MIN..=NEWWORD_MAX long,
    /// are not all `NEWWORD_DIGITS`, are not in the lexicon under their reading and whose reading has no lexicon word above
    /// `NEWWORD_SHADOW`: (reading, word) each, plus variant B's sub-spans (docs/spec/learning.md §8.2 item 5).
    pub(in crate::engine) fn new_word_spans(&self) -> Vec<(Vec<String>, String)> {
        // A re-pick of one character (docs/spec/learning.md §4.2: chosen in the window, text before it differed); a prediction pick
        // (`Some("")`) is no re-pick.
        let picked: HashSet<usize> = self
            .fixed
            .iter()
            .filter(|f| f.end == f.start + 1 && f.word.chars().count() == 1 && !self.is_punct(f.start))
            .filter(|f| f.pre.as_ref().is_some_and(|p| !p.is_empty() && *p != f.word))
            .map(|f| f.start)
            .collect();
        let mut out = Vec::new();
        if picked.is_empty() {
            return out;
        }
        // docs/spec/learning.md §4.5: a syllable only bit 5 accepted breaks the run, so it is no part of a new word's reading.
        let unk = self.bit5_unknown();
        let mut run: Vec<(usize, char)> = Vec::new();
        let mut flush = |run: &mut Vec<(usize, char)>| {
            let take = std::mem::take(run);
            if (NEWWORD_MIN..=NEWWORD_MAX).contains(&take.len())
                && take.iter().any(|(s, _)| picked.contains(s))
                && !take.iter().all(|(_, c)| NEWWORD_DIGITS.contains(*c))
            {
                let reading = self.syls[take[0].0..take[take.len() - 1].0 + 1].to_vec();
                let word: String = take.iter().map(|x| x.1).collect();
                if !self.in_lexicon(&reading, &word) && self.room_for_new_word(&reading) {
                    out.push((reading, word));
                    // Variant B: the run's shorter pieces holding a re-pick, where the lexicon has no word at all.
                    for (a, b) in (0..take.len()).flat_map(|a| (a + NEWWORD_MIN..=take.len()).map(move |b| (a, b))) {
                        let sub = &take[a..b];
                        if !self.subspans
                            || sub.len() == take.len()
                            || !sub.iter().any(|(s, _)| picked.contains(s))
                            || sub.iter().all(|(_, c)| NEWWORD_DIGITS.contains(*c))
                        {
                            continue;
                        }
                        let r = self.syls[sub[0].0..sub[sub.len() - 1].0 + 1].to_vec();
                        if self.lex.entries_with(&r, self.colloq_on()).is_empty() {
                            out.push((r, sub.iter().map(|x| x.1).collect()));
                        }
                    }
                }
            }
        };
        for (p, s) in self.path.iter().zip(self.path_starts()) {
            let mut cs = p.word.chars();
            match (cs.next(), cs.next()) {
                (Some(c), None)
                    if !p.is_punct
                        && is_han(c)
                        && !NEWWORD_BREAK.contains(c)
                        && !unk.get(s).copied().unwrap_or(false) =>
                {
                    run.push((s, c))
                }
                _ => flush(&mut run),
            }
        }
        flush(&mut run);
        // One commit learns a (reading, word) once, however many runs or sub-spans spell it (e.g. 板空板空 → 板空 twice).
        let mut seen = HashSet::new();
        out.retain(|x| !self.is_user_word(&x.0, &x.1) && seen.insert(x.clone()));
        out
    }

    /// docs/spec/learning.md §8.5: the new words on the path (not lexicon words under their reading) whose record is not dated
    /// `today` yet: each is "used" once by this commit.
    pub(in crate::engine) fn new_word_uses(&self, today: i64) -> Vec<(Vec<String>, String)> {
        if !self.learner.has_new_words() {
            return Vec::new();
        }
        self.path_new_words()
            .into_iter()
            .filter(|(_, _, r, w)| self.learner.new_word_day(r, w).is_some_and(|d| d != today))
            .map(|(_, _, r, w)| (r, w))
            .collect()
    }

    /// The path's tokens that are new words: (start, end, reading, word), with a record and neither in the lexicon nor the user's.
    pub(in crate::engine) fn path_new_words(&self) -> Vec<(usize, usize, Vec<String>, String)> {
        if !self.learner.has_new_words() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (p, s) in self.path.iter().zip(self.path_starts()) {
            let (w, n) = (&p.word, p.word.chars().count());
            if p.is_punct || !(NEWWORD_MIN..=NEWWORD_MAX).contains(&n) || s + n > self.syls.len() {
                continue;
            }
            let reading = &self.syls[s..s + n];
            if self.learner.new_word_day(reading, w).is_some()
                && !self.in_lexicon(reading, w)
                && !self.is_user_word(reading, w)
            {
                out.push((s, s + n, reading.to_vec(), w.clone()));
            }
        }
        out
    }
}
