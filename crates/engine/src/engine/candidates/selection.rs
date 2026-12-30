use super::window::Cands;
use crate::engine::composition::{Fixed, MixedMark, PathWord, Pred, UpRun};
use crate::engine::{Engine, EngineError, Output};
use crate::learn::{PUNCT_PREFIX, context_key, english_of, fine_key, is_single, mid_key, next_key};

impl Engine {
    /// Variant order (docs/spec/decoder.md §2.3): under one reading, a less-typed spelling that the window lists before its
    /// more-typed one moves to just behind it, so the prediction row's order cannot put it first. `list[..rows.len()]` stays the row: two row
    /// items reorder in `rows` the same way; a row item over exactly the typed syllables (`choose` takes it as the lexicon's candidate) leaves
    /// `rows` for the move; any other row item stays where it is. A less-typed spelling the user taught (a row item with a learned weight,
    /// the one place learning orders the window) stays where it is too: the table never overrides learning (docs/spec/decoder.md §2.3).
    /// Runs on the exact items only (the fuzzy ones are added after it).
    pub(in crate::engine) fn variant_move_for(
        &self,
        list: &mut Vec<(String, usize)>,
        rows: &mut Vec<Pred>,
        anchor_start: Option<usize>,
    ) {
        let a = self.cursor;
        for v in self.lex.variant_rows() {
            let reading_at = |i: usize, list: &[(String, usize)], rows: &[Pred]| -> Option<Vec<String>> {
                match rows.get(i) {
                    Some(p) => Some(p.reading.clone()),
                    None => {
                        let l = list[i].1;
                        let (from, to) = self.cand_span(anchor_start, l);
                        (to - from == l).then(|| self.syls[from..to].to_vec())
                    }
                }
            };
            let find = |w: &str, list: &[(String, usize)], rows: &[Pred]| {
                (0..list.len()).find(|&i| list[i].0 == w && reading_at(i, list, rows).is_some_and(|r| r == v.reading))
            };
            let (Some(il), Some(im)) = (find(&v.less, list, rows), find(&v.more, list, rows)) else { continue };
            if il < im && !rows.get(il).is_some_and(|p| p.weight > 0.0) && !self.is_user_word(&v.reading, &v.less) {
                if il < rows.len() {
                    if im < rows.len() {
                        let p = rows.remove(il);
                        rows.insert(im, p);
                    } else if rows[il].reading[..] == self.syls[rows[il].start..a] {
                        rows.remove(il);
                    } else {
                        continue;
                    }
                }
                let item = list.remove(il);
                list.insert(im, item);
            }
        }
    }

    /// Key scheme 1, rule 16u (docs/spec/keys-and-composition.md §4.1.1): Up in a composition (no unfinished syllable, no window). The first press of a run takes
    /// the character shown before the cursor and the single characters of that syllable (§6.1, lexicon order) and puts the shown one first; the presses
    /// then choose the third item and the second (as choosing a one-syllable word, `choose`: the rest of the composition freezes, and a re-pick of the
    /// span keeps the first pick's `pre`, so the commit teaches the last character only), and the press after them opens the window with the shown item first
    /// (rule 15d). A list of two skips the third item, a list of one opens the window at once. Rule 16 (nothing changes) when the cursor is at 0, the
    /// syllable before it is punctuation, a space, an English or digit token, its list is empty or the shown character is not in it.
    pub(in crate::engine) fn up_swap(&mut self, old: Vec<Pred>) -> Result<Output, EngineError> {
        let a = self.cursor;
        let shown_now = if a > 0 { self.span_text(a - 1, a) } else { String::new() };
        let run = self.up_run.take().filter(|r| r.syls == self.syls && r.cursor == a && r.shown == shown_now);
        let mut run = match run {
            Some(r) => r,
            None => {
                if a == 0 || self.is_punct(a - 1) {
                    self.nothing(old);
                    return self.handled();
                }
                let mut singles: Vec<String> = Vec::new();
                for (w, _) in self.lex.entries(&self.syls[a - 1..a]) {
                    if !singles.iter().any(|x| x == w) {
                        singles.push(w.to_string());
                    }
                }
                if !singles.contains(&shown_now) {
                    self.nothing(old);
                    return self.handled();
                }
                let mut base = vec![shown_now.clone()];
                base.extend(singles.into_iter().filter(|w| *w != shown_now));
                let steps = [2, 1].into_iter().filter(|&i| i < base.len()).collect();
                UpRun { syls: self.syls.clone(), cursor: a, base, steps, shown: shown_now }
            }
        };
        if run.steps.is_empty() {
            self.open_candidates_with_anchor(Vec::new(), Some(a - 1), Some(1));
            self.shown_first();
            return self.handled();
        }
        let i = run.steps.remove(0);
        self.cands = Some(Cands::new(vec![(run.base[i].clone(), 1)], self.cand_vertical, true, false));
        self.choose(0)?;
        run.syls.clone_from(&self.syls);
        run.cursor = self.cursor;
        run.shown = self.span_text(a - 1, a);
        self.up_run = Some(run);
        self.chosen()
    }

    /// docs/spec/learning.md §4.2: what to remember as the text before this pick, `None` for punctuation. Re-picking the
    /// exact span of an earlier pick keeps that pick's original text.
    pub(in crate::engine) fn pre_pick(&self, start: usize, end: usize) -> Option<String> {
        if self.is_punct(start) {
            return None;
        }
        if let Some(f) = self
            .fixed
            .iter()
            .find(|f| f.start == start && f.end == end && f.pre.as_ref().is_some_and(|p| !p.is_empty()))
        {
            return f.pre.clone();
        }
        Some(self.span_text(start, end))
    }

    /// The text shown now over the syllables [start, end).
    pub(in crate::engine) fn span_text(&self, start: usize, end: usize) -> String {
        let off: usize = (0..start).map(|i| self.token_width(i)).sum();
        let len: usize = (start..end).map(|i| self.token_width(i)).sum();
        self.display.chars().skip(off).take(len).collect()
    }

    /// The sentence-start synthetic keys (`^>` + `syls[end]`, `^>$` at the end) the span [start, end) is shown under now, when
    /// the context key before it is `^`; empty for any other context. For a single character (`single`) also the mid and fine keys
    /// of docs/spec/learning.md §7.1, built from the syllables after it as the commit builds them (`mid_key`, `fine_key`: `$` when the composition ends there).
    pub(in crate::engine) fn pick_keys(&self, start: usize, end: usize, single: bool) -> Vec<String> {
        let off: usize = (0..start).map(|i| self.token_width(i)).sum();
        let before: String = self.display.chars().take(off).collect();
        let ctx = context_key(&format!("{}{before}", self.left));
        if ctx != crate::learn::SENTINEL {
            return Vec::new();
        }
        let syl = |i: usize| self.syls.get(i).map(String::as_str);
        let (a, b, c) = (syl(end), syl(end + 1), syl(end + 2));
        // docs/spec/learning.md §4.5: no key names a syllable only bit 5 accepted.
        let unk = self.bit5_unknown();
        let u = |i: usize| unk.get(i).copied().unwrap_or(false);
        if u(end) {
            return Vec::new();
        }
        let deeper = if single {
            vec![
                (!u(end + 1)).then(|| mid_key(a, b)).flatten(),
                (!u(end + 1) && !u(end + 2)).then(|| fine_key(a, b, c)).flatten(),
            ]
        } else {
            Vec::new()
        };
        std::iter::once(next_key(a)).chain(deeper.into_iter().flatten()).collect()
    }

    /// docs/spec/keys-and-composition.md §6.3: from the path displayed before a pick over `[start, end)`, the words outside it (whole ones that the typed
    /// reading has, and the outside syllables of a word the range cuts, when that syllable has the shown character as a single-character
    /// entry) as frozen fixed words. Without a model there is no path and nothing freezes.
    pub(in crate::engine) fn freeze_outside(&self, start: usize, end: usize) -> Vec<Fixed> {
        let Some(st) = &self.lm else { return Vec::new() };
        if self.path.iter().map(|p| p.syllables).sum::<usize>() != self.syls.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut p = 0;
        for PathWord { word, syllables: len, .. } in &self.path {
            let q = p + len;
            if q <= start || p >= end {
                // A word the typed reading does not have (one read through a tolerant syllable: fuzzy input, docs/spec/decoder.md §6.2) cannot be
                // fixed: `refresh_lm` scores a fixed word under the reading it stands over. As `pieces` and `cap_refreeze` do, it is
                // left to the decoder. (A punctuation token, a learned new word, a word of the user and every lexicon word pass.)
                let held = || {
                    self.is_punct(p)
                        || st.capped.best_lp_delta_with(&self.syls[p..q], word, self.tone3).is_some()
                        || (self.learning_read && self.learner.new_word_day(&self.syls[p..q], word).is_some())
                        || self.is_user_word(&self.syls[p..q], word)
                };
                if !self.fixed.iter().any(|f| f.start == p && f.end == q) && held() {
                    out.push(Fixed::frozen(p, q, word.clone()));
                }
            } else if word.chars().count() == *len {
                // A word with another character count than syllables has no per-syllable characters: left to the decoder.
                for (i, ch) in (p..q).zip(word.chars()).filter(|(i, _)| !(start..end).contains(i)) {
                    let ch = ch.to_string();
                    if st.capped.best_lp_delta(&self.syls[i..=i], &ch).is_some() {
                        out.push(Fixed::frozen(i, i + 1, ch));
                    }
                }
            }
            p = q;
        }
        out
    }

    /// Fix candidate `idx` over its range, close candidates, recompute.
    pub(in crate::engine) fn choose(&mut self, idx: usize) -> Result<(), EngineError> {
        let Some(mut c) = self.cands.take() else { return Ok(()) };
        if let Some(level) = c.symbols {
            return self.choose_symbol(level, idx);
        }
        // docs/spec/english-mixed.md §6: the last two items swap the one syllable they are for for an English token, nothing else.
        if let Some((i, _)) = c.short.take().filter(|_| idx + 2 >= c.list.len()) {
            let word = c.list[idx].0.clone();
            self.cursor = i;
            self.remove_syllable(i)?;
            let commit = self.put_english(format!("{PUNCT_PREFIX}{word}"), word, None)?;
            if !commit.is_empty() {
                self.commit_out = Some(commit);
            }
            return Ok(());
        }
        if let Some(alt) = c.dalt.take().filter(|_| idx + 1 == c.list.len() && idx >= c.rows.len()) {
            let word = c.list[idx].0.clone();
            let commit = self.choose_digit_alt(alt, word)?;
            if !commit.is_empty() {
                self.commit_out = Some(commit);
            }
            return Ok(());
        }
        // docs/spec/prediction.md §5: a row item over exactly the typed syllables before the cursor is
        // the lexicon's candidate for that span and falls through to the re-pick below (`list[idx]` is the same word and
        // length); one whose reading is longer or differs (it completes an unfinished unit or an abbreviation, or runs past the
        // typed syllables) is chosen from the row, and the commit of a unit that reaches `MAX_SYLLABLES` waits in `commit_out` for `chosen`, as an English
        // item's does.
        if c.rows.get(idx).is_some_and(|p| p.reading[..] != self.syls[p.start..self.cursor]) {
            let o = self.apply_pred(c.rows.swap_remove(idx), false)?;
            if !o.commit.is_empty() {
                self.commit_out = Some(o.commit);
            }
            return Ok(());
        }
        let Some((word, l)) = c.list.get(idx).cloned() else { return Ok(()) };
        // docs/spec/english-mixed.md §5.7: the mixed word takes the place of the English token and its syllables as one token of the
        // punctuation kind (reading `PUNCT_PREFIX` + the writing, fixed to the writing): not a re-pick, nothing is learned.
        // docs/spec/english-mixed.md §4.3: the English word the split took apart goes back in as one English token; the table leaves it alone.
        if idx >= c.rows.len()
            && l == 2
            && c.mixed.as_ref() != Some(&(word.clone(), l))
            && self.whole_item() == Some((word.clone(), l))
        {
            let start = self.cursor - l;
            let keys = self
                .fixed
                .iter()
                .find(|f| f.start == start)
                .and_then(|f| f.whole.clone())
                .map_or(word.clone(), |w| w.0);
            for i in (start..self.cursor).rev() {
                self.remove_syllable(i)?;
            }
            self.cursor = start;
            let commit = self.put_english(format!("{PUNCT_PREFIX}{keys}"), word, None)?;
            if self.cursor > 0
                && let Some(f) = self.fixed.iter_mut().find(|f| f.end == self.cursor && f.start + 1 == self.cursor)
            {
                f.mixed.dead = true;
            }
            if !commit.is_empty() {
                self.commit_out = Some(commit);
            }
            return Ok(());
        }
        if idx >= c.rows.len() && c.mixed.as_ref() == Some(&(word.clone(), l)) && l <= self.cursor {
            let start = self.cursor - l;
            for i in (start..self.cursor).rev() {
                self.remove_syllable(i)?;
            }
            self.cursor = start;
            self.pred_dirty = true;
            let commit = self.insert_token(format!("{PUNCT_PREFIX}{word}"), Some(word), None)?.commit;
            if !commit.is_empty() {
                self.commit_out = Some(commit);
            }
            return Ok(());
        }
        let (start, end) = self.cand_span(c.anchor_start, l);
        if start >= end {
            return Ok(());
        }
        // New words of the path as shown, under the readings of their records: read before the span is rewritten below (docs/spec/learning.md §8.5, bookkeeping).
        let path_new = if self.learning { self.path_new_words() } else { Vec::new() };
        // A word found through a tolerant syllable: the span becomes its lexicon reading, as `choose_pred` replaces the span by the
        // item's reading, so refresh, `best_lp_delta` and learning read the lexicon reading (fuzzy input, docs/spec/decoder.md §6.2).
        if let Some(reading) = c.alt.get(&idx) {
            self.syls.splice(start..end, reading.iter().cloned());
        }
        // Choosing again the word a prediction pick fixed over this exact span keeps that pending learn (docs/spec/learning.md §4.3).
        let again = self
            .fixed
            .iter()
            .find(|f| f.start == start && f.end == end && f.word == word && f.pre.as_deref() == Some(""));
        let (mut pre, key) = match again {
            Some(f) if self.learning => (f.pre.clone(), f.key.clone()),
            _ => (self.learning.then(|| self.pre_pick(start, end)).flatten(), None),
        };
        let frozen = self.freeze_outside(start, end);
        // docs/spec/learning.md §8.4: picking a new word is no S4 teach (it is counted as used at the commit, docs/spec/learning.md §8.5).
        let reading = &self.syls[start..end];
        if !self.is_punct(start) && !self.in_lexicon(reading, &word) && !self.is_user_word(reading, &word) {
            pre = None;
        }
        // docs/spec/learning.md §8.5: new words of the path this pick overlaps are halved at the commit. The earlier picks this one replaces
        // (every one it overlaps: the retain below drops them) hand on what they displaced, except the word chosen now
        // over this span (chosen back, not away). A pick that keeps the text shown over the span (S4's pre == word)
        // displaces nothing more.
        let mut displaced_new: Vec<(Vec<String>, String)> = Vec::new();
        if self.learning {
            let reading = &self.syls[start..end];
            for x in self.fixed.iter().filter(|f| f.start < end && start < f.end).flat_map(|f| &f.displaced_new) {
                if !(x.0 == reading && x.1 == word) && !displaced_new.contains(x) {
                    displaced_new.push(x.clone());
                }
            }
            if self.span_text(start, end) != word {
                for (s, e, r, w) in path_new {
                    if s < end && start < e && !displaced_new.contains(&(r.clone(), w.clone())) {
                        displaced_new.push((r, w));
                    }
                }
            }
        }
        // Re-picking the span of an earlier pick keeps that pick's keys along with its displaced text.
        let pick_keys = match self
            .fixed
            .iter()
            .find(|f| f.start == start && f.end == end && f.pre.as_ref().is_some_and(|p| !p.is_empty()))
        {
            Some(f) if self.learning => f.pick_keys.clone(),
            _ if self.learning && pre.is_some() => self.pick_keys(start, end, is_single(&word)),
            _ => Vec::new(),
        };
        // docs/spec/english-mixed.md §3.3, §5.2: another writing of an English token keeps the syllable it remembers; the Chinese item (the
        // last one of a window that has `zh`) turns the token back into that syllable, fixed to the word.
        let (mut zh, mut mixed) = (None, MixedMark::default());
        if end == start + 1 && english_of(&self.syls[start]).is_some() {
            zh = self.fixed.iter().find(|f| f.start == start).and_then(|f| f.zh.clone());
            // docs/spec/english-mixed.md §4.4, §5.7: a writing the user chose for the token stays, whichever it is (the one it had too) and whether or not
            // the table had written the token: no mixed word is a candidate behind this token again.
            mixed = MixedMark { dead: true, picked: 0 };
            if let Some(syl) = c.zh.filter(|_| idx + 1 == c.list.len()) {
                self.syls[start] = syl;
                zh = None;
            }
        }
        let from_half_punct = end == start + 1
            && self.is_punct(start)
            && self.fixed.iter().any(|f| f.start == start && f.end == end && f.from_half_punct);
        self.fixed.retain(|f| !(f.start < end && start < f.end));
        self.fixed.extend(frozen);
        // A candidate pick changes the text before every fixed word to its right: their prediction keys no longer
        // describe what the user sees, so those records fall back to the key at the commit (docs/spec/learning.md §4.3).
        for f in self.fixed.iter_mut().filter(|f| f.start >= end) {
            f.key = None;
        }
        self.fixed.push(Fixed {
            start,
            end,
            word,
            pre,
            key,
            pick_keys,
            zh,
            frozen: false,
            split_off: false,
            displaced_new,
            mixed,
            own: None,
            whole: None,
            from_half_punct,
        });
        self.fixed.sort_by_key(|f| f.start);
        self.refresh()?;
        if c.anchor_start.is_some() {
            self.cursor = end.min(self.syls.len());
        }
        Ok(())
    }
}
