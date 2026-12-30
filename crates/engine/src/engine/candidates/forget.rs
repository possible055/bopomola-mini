use crate::engine::composition::EN_WORD_KEY;
use crate::engine::{Engine, EngineError, Layout};
use crate::learn::{EN_PREFIX, NEWWORD_MIN, context_key, digit_of, english_of};
use std::collections::HashMap;

impl Engine {
    /// docs/spec/learning.md §9.1: drop the highlighted candidate's records for its reading (all keys), then re-decode.
    /// With a store the file is always fully rewritten (docs/spec/learning.md §10.3): a record pruned from memory on load can
    /// still be in the file, so "memory changed" says nothing about the file. `must_rewrite` is set
    /// first, so a panic or failure part way makes the next write a full rewrite too.
    pub(in crate::engine) fn forget_highlighted(&mut self) -> Result<(), EngineError> {
        let Some(c) = self.cands.as_ref().filter(|c| c.symbols.is_none()) else { return Ok(()) };
        let Some((word, l)) = c.list.get(c.sel).cloned() else { return Ok(()) };
        if self.layout == Layout::Flypy {
            let Some(meta) = self.flypy.cand_meta.get(c.sel) else { return Ok(()) };
            if meta.is_whole_sentence || meta.is_single_key || meta.is_english || meta.reading.is_empty() {
                return Ok(());
            }
            let reading = meta.reading.clone();
            for item in &mut self.flypy.confirmed {
                if item.word == word && item.reading == reading {
                    item.displaced = None;
                    item.is_new = false;
                }
            }
            if reading.len() >= NEWWORD_MIN && self.flypy.confirmed.len() >= reading.len() {
                let rlen = reading.len();
                for win_start in 0..=self.flypy.confirmed.len() - rlen {
                    let matches =
                        self.flypy.confirmed[win_start..win_start + rlen].iter().all(|item| item.reading.len() == 1)
                            && self.flypy.confirmed[win_start..win_start + rlen]
                                .iter()
                                .map(|item| item.reading[0].as_str())
                                .eq(reading.iter().map(String::as_str));
                    if matches {
                        for item in &mut self.flypy.confirmed[win_start..win_start + rlen] {
                            item.displaced = None;
                        }
                    }
                }
            }
            self.forget_entry(&reading, &word);
            self.refresh_flypy()?;
            return Ok(());
        }
        if c.short.is_some() && c.sel + 2 >= c.list.len() {
            return Ok(()); // a short word's English item (docs/spec/english-mixed.md §6) has nothing to forget
        }
        if c.sel < c.rows.len() {
            if c.rows[c.sel].key == EN_WORD_KEY {
                return Ok(()); // an English completion has no record: nothing to forget (docs/spec/prediction.md §3.5)
            }
            // docs/spec/prediction.md §5: a row item forgets as in the entered row (docs/spec/prediction.md §4.4): re-decode, recompute the row
            // (its keys and its "not the shown word" filter follow the new decoding), then the window stays open on the
            // rebuilt list, selected on the same word if it is still there.
            let reading = c.rows[c.sel].reading.clone();
            let is_en_mixed = c.rows[c.sel].key.starts_with(EN_PREFIX);
            self.note_forgot(&reading);
            self.forget_entry(&reading, &word);
            self.refresh()?;
            self.cap_freeze()?; // before the rows are built from the decode
            let Some(mut c) = self.cands.take() else { return Ok(()) };
            if is_en_mixed
                && self.cursor > 0
                && let Some(raw) = english_of(&self.syls[self.cursor - 1]).map(str::to_string)
            {
                let touching = self.cursor - 1;
                // Mixed rows come only from an upper-case run, whose one letter the token may show in lower case.
                let new_rows = self.run_row_for(&raw.to_ascii_uppercase(), &raw, touching);
                if let Some((list, zh)) = self.english_run_cand_list(touching, &new_rows) {
                    c.rows = new_rows;
                    c.list = list;
                    c.zh = zh;
                    c.sel = c.list.iter().position(|(w, _)| *w == word).unwrap_or(0);
                    self.cands = Some(c.reclamped());
                }
                return Ok(());
            }
            // docs/spec/english-mixed.md §7.7: the items the window had behind the row that are not the lexicon's (the other reading of the digit keys,
            // and after digit tokens the digit and its full-width form) stay its last items; `dalt` still says what the last one is.
            let after_digit_token =
                self.avail() == 0 && self.cursor > 0 && digit_of(&self.syls[self.cursor - 1]).is_some();
            let kept: Vec<(String, usize)> = match &c.dalt {
                _ if after_digit_token => c.list[c.rows.len()..].to_vec(),
                _ if c.short.is_some() => c.list[c.list.len() - 2..].to_vec(),
                Some(_) => c.list[c.list.len() - 1..].to_vec(),
                None => Vec::new(),
            };
            self.recompute_pred();
            c.rows = std::mem::take(&mut self.pred);
            c.rows.retain(|p| p.word != word);
            if self.pend.iter().all(Option::is_none) && !after_digit_token {
                c.rows.retain(|p| p.start < self.cursor);
            }
            (c.list, c.alt, c.rows, c.mixed) = self.window_list_for(std::mem::take(&mut c.rows), c.anchor_start, None);
            c.list.extend(kept);
            if c.list.is_empty() {
                return Ok(()); // closed, as by Esc
            }
            c.sel = c.list.iter().position(|(w, _)| *w == word).unwrap_or(0);
            self.cands = Some(c.reclamped());
            return Ok(());
        }
        if c.mixed.as_ref() == Some(&(word.clone(), l)) || (l == 2 && self.whole_item() == Some((word.clone(), l))) {
            return Ok(());
        }
        let (start, end) = self.cand_span(c.anchor_start, l);
        if start >= end || self.is_punct(start) {
            return Ok(());
        }
        // A word found through a tolerant syllable is recorded under its lexicon reading (fuzzy input, docs/spec/decoder.md §6.2).
        let reading = c.alt.get(&c.sel).cloned().unwrap_or_else(|| self.syls[start..end].to_vec());
        // docs/spec/keys-and-composition.md §6.5: the frozen words over this span decode again only when the forgotten entry is in
        // effect here (exact or last-character level under this span's context; the global level adds nothing).
        let off: usize = (0..start).map(|i| self.token_width(i)).sum();
        let shown_before: String = self.display.chars().take(off).collect();
        let key = context_key(&format!("{}{shown_before}", self.left));
        // Under the sentence-start key the record also holds the syllable after the word, as in the decoder.
        let in_effect =
            self.learned_weight(&key, self.syls.get(end).map(String::as_str), &reading, &word, self.today()) > 0.0;
        self.forgot.push((start, end));
        self.forget_entry(&reading, &word);
        if in_effect {
            self.fixed.retain(|f| !(f.frozen && f.start < end && start < f.end));
        }
        self.refresh()?;
        // docs/spec/learning.md §8.6: a forgotten new word is no longer a candidate, so it leaves the open window (a lexicon
        // word or one of the user stays: only its learned weight went). The window stays on the item that took its place.
        if self.in_lexicon(&reading, &word) || self.is_user_word(&reading, &word) {
            return Ok(());
        }
        let Some(mut c) = self.cands.take() else { return Ok(()) };
        // `alt` is keyed by list position: the items behind a removed one move up, and so do their readings.
        let mut alt = std::mem::take(&mut c.alt);
        let mut shifted = HashMap::new();
        let mut kept = 0;
        for (i, (w, n)) in std::mem::take(&mut c.list).into_iter().enumerate() {
            let reading = alt.remove(&i);
            if !(w == word && n == l) {
                shifted.extend(reading.map(|r| (kept, r)));
                c.list.push((w, n));
                kept += 1;
            }
        }
        c.alt = shifted;
        if c.list.is_empty() {
            return Ok(()); // closed, as by Esc
        }
        c.sel = c.sel.min(c.list.len() - 1);
        self.cands = Some(c.reclamped());
        Ok(())
    }

    /// docs/spec/keys-and-composition.md §5.3 step 3: every place `reading` stands in the composition, for the head freeze to leave alone this key.
    pub(in crate::engine) fn note_forgot(&mut self, reading: &[String]) {
        let n = reading.len();
        let spots: Vec<(usize, usize)> = (0..(self.syls.len() + 1).saturating_sub(n))
            .filter(|&p| self.syls[p..p + n] == *reading)
            .map(|p| (p, p + n))
            .collect();
        self.forgot.extend(spots);
    }

    /// Forget (reading, word) everywhere: pending learns of it are dropped and its records go, then the file is
    /// rewritten. Shared by the candidate window's and the prediction row's ⌘⌫.
    pub(in crate::engine) fn forget_entry(&mut self, reading: &[String], word: &str) {
        if self.store.is_some() {
            self.must_rewrite = true;
        }
        // A pending learn of the same word would teach it again at the next commit and append it
        // back (docs/spec/learning.md §9.1), as learning_clear's pending-learn drop prevents for clear.
        // docs/spec/learning.md §8.6: forgetting a new word also drops the pending re-pick of every fixed span overlapping any
        // place this reading occurs, or the re-picked character on screen would teach the word again at the Enter.
        let new = self.learner.new_word_day(reading, word).is_some()
            || !(self.in_lexicon(reading, word) || self.is_user_word(reading, word));
        let syls = &self.syls;
        let n = reading.len();
        let spots: Vec<usize> = if new {
            (0..(syls.len() + 1).saturating_sub(n)).filter(|&p| syls[p..p + n] == *reading).collect()
        } else {
            Vec::new()
        };
        let mixed = self.mixed.as_deref();
        for f in self.fixed.iter_mut() {
            if (f.word == word && syls[f.start..f.end] == *reading)
                || spots.iter().any(|&p| f.start < p + n && p < f.end)
            {
                f.pre = None;
            }
            // docs/spec/learning.md §9.1: forgetting a mixed word also clears matching pending `^en:` learns in the same composition.
            if f.mixed.picked > 0
                && syls.get(f.end..f.end + f.mixed.picked) == Some(reading)
                && syls.get(f.start).and_then(|s| english_of(s)).and_then(|e| mixed?.get(e, reading)) == Some(word)
            {
                f.mixed.picked = 0;
            }
        }
        self.learner.forget(reading, word);
        self.rewrite(true);
    }
}
