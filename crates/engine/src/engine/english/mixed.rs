use crate::engine::composition::{Fixed, MixedMark, Pred};
use crate::engine::{Engine, EngineError, Layout, Output};
use crate::language::layout::TONE_KEYS_STANDARD;
use crate::learn::{english_of, is_space_unit, last_chars, PUNCT_PREFIX};
use crate::lm::CappedLexicon;
use crate::mixed::MixedTable;

/// docs/spec/semantic-rerank.md §5.2: `text` ends, after at most one ASCII space, with 2-32 ASCII letters not preceded by an ASCII letter or
/// digit. Returns the character index where the word starts and the text from there (the word and that space). Only ASCII decides.
pub(in crate::engine) fn english_tail(text: &str) -> Option<(usize, String)> {
    let body = text.strip_suffix(' ').unwrap_or(text);
    let n = body.chars().rev().take_while(char::is_ascii_alphabetic).count();
    if !(2..=32).contains(&n) || body.chars().rev().nth(n).is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let at = body.chars().count() - n;
    Some((at, text.chars().skip(at).collect()))
}

impl Engine {
    /// docs/spec/english-mixed.md §4.3 (the split at the closing key): the cursor is at the end, the run is upper-case letters U (1 to 16) and then only
    /// Zhuyin keys typed without Shift, it was not typed in the ASCII state nor opened by a revert, and those keys with the closing key (`tone`: 0 Space, 1 to 4 the tone
    /// keys) replay to exactly one syllable of the lexicon that starts a reading of U in the mixed-word table. Then (U, the syllable).
    pub(in crate::engine) fn mixed_split(&self, tone: usize) -> Option<(String, String)> {
        let table = self
            .mixed
            .as_ref()
            .filter(|_| self.english && !self.run_ascii && !self.run_rev && self.cursor == self.syls.len())?;
        let n = self.run.bytes().take_while(u8::is_ascii_uppercase).count();
        let (u, keys) = self.run.split_at(n);
        if !(1..=16).contains(&n) || keys.is_empty() || !keys.chars().all(|c| Layout::Standard.symbol_of(c).is_some()) {
            return None;
        }
        let syl = match tone {
            0 => self.replay_chinese(keys)?,
            t => {
                let r = self.replay(&format!("{keys}{}", TONE_KEYS_STANDARD[t - 1]))?;
                let [one] = r.done.as_slice() else { return None };
                r.pend.iter().all(Option::is_none).then(|| one.clone())?
            }
        };
        table.starts(u, &syl).then(|| (u.to_string(), syl))
    }

    /// The English part the syllables from `a` on stand behind: the English token right before `a`; at the composition's start, with a small
    /// model that declares a left length loaded (only then does `left_full` keep a lone letter), the 1 to 16 ASCII letters and digits the text before
    /// the composition ends with, unless they may be the cut-off tail of a longer word.
    pub(in crate::engine) fn mixed_english(&self, a: usize) -> Option<String> {
        if a > 0 {
            return english_of(&self.syls[a - 1]).map(str::to_string);
        }
        self.tinylm.as_ref().and_then(|m| m.left_len())?;
        let n = self.left_full.chars().rev().take_while(char::is_ascii_alphanumeric).count();
        let cut = self.left_cut && n == self.left_full.chars().count();
        ((1..=16).contains(&n) && !cut).then(|| last_chars(&self.left_full, n))
    }

    /// docs/spec/decoder.md §4.7, the one rule of the edge: with English mixing on, the stretch `[a, stop)` stands right behind an English part (`mixed_english`;
    /// not behind a token whose mark is dead) and its first syllables are a reading the table has for it: (how many syllables, the row's Han part), one for
    /// every such row. Only a Han part that can stand as a fixed word (a lexicon word under those syllables, or one single-character entry per
    /// syllable) gives an edge, so a later freeze of the path never holds a word the lexicon cannot score.
    pub(in crate::engine) fn mixed_edges<'t>(
        &self,
        table: &'t MixedTable,
        capped: &CappedLexicon,
        a: usize,
        stop: usize,
    ) -> Vec<(usize, &'t str)> {
        let dead = a > 0 && self.fixed.iter().any(|f| f.end == a && f.start + 1 == a && f.mixed.dead);
        let Some(english) = self.mixed_english(a).filter(|_| self.english && !dead) else { return Vec::new() };
        (1..=crate::mixed::MIXED_MAX_SYLLABLES.min(stop - a))
            .filter_map(|k| {
                let r = &self.syls[a..a + k];
                let han = &table.get(&english, r)?[english.len()..];
                let singles = || {
                    han.chars().zip(r).all(|(c, s)| self.lex.has(std::slice::from_ref(s), c.encode_utf8(&mut [0; 4])))
                };
                (capped.best_lp_delta(r, han).is_some() || singles()).then_some((k, han))
            })
            .collect()
    }

    /// docs/spec/english-mixed.md §4.4, after every decode and every applied rerank: an English token shows the table's writing of the English part while the
    /// text shown takes a mixed word behind it, and its own text again when it does not. Taken: the word after the token carries the decoder's marker, or
    /// fixed words stand over exactly a row's syllables and show its Han part (the user chose the same word in the window). `path` and `display` follow.
    pub(in crate::engine) fn mixed_sync(&mut self) {
        let Some(table) = self.mixed.clone() else { return };
        let (mut at, mut changed) = (0, false);
        for i in 0..self.path.len() {
            let n = self.path[i].syllables;
            let token = self
                .fixed
                .iter()
                .position(|f| self.path[i].is_punct && f.start == at && f.end == at + 1 && !f.mixed.dead);
            if let Some((fi, e)) = token.zip(english_of(&self.syls[at])) {
                let row = |k: usize| table.get(e, self.syls.get(at + 1..at + 1 + k)?);
                let marked = self.path.get(i + 1).filter(|w| w.mixed).and_then(|w| row(w.syllables));
                let fixed = || {
                    (1..=crate::mixed::MIXED_MAX_SYLLABLES)
                        .filter(|_| self.english)
                        .filter_map(row)
                        .find(|w| self.fixed_show(at + 1, &w[e.len()..]))
                };
                let writing = marked.or_else(fixed).map(|w| w[..e.len()].to_string());
                let f = &mut self.fixed[fi];
                match writing {
                    Some(w) if w != f.word => {
                        let old = std::mem::replace(&mut f.word, w);
                        f.own.get_or_insert(old);
                    }
                    Some(_) => {}
                    None => {
                        if let Some(own) = f.own.take() {
                            f.word = own;
                        }
                    }
                }
                if self.path[i].word != f.word {
                    self.path[i].word = f.word.clone();
                    changed = true;
                }
            }
            at += n;
        }
        if changed {
            // `refresh_lm` builds the display from exactly the strings of `path`.
            self.display = self.path.iter().map(|p| p.word.as_str()).collect();
        }
    }

    /// Fixed words stand over exactly the syllables from `a` that `han` has characters for, and show `han`.
    pub(in crate::engine) fn fixed_show(&self, a: usize, han: &str) -> bool {
        let (end, mut text, mut pos) = (a + han.chars().count(), String::new(), a);
        for f in self.fixed.iter().filter(|f| f.start >= a && f.end <= end) {
            if f.start != pos {
                return false;
            }
            text.push_str(&f.word);
            pos = f.end;
        }
        pos == end && text == han
    }

    /// After every key and pick. docs/spec/learning.md §4.3: a pick from the run's row is no longer one once the syllables behind the token are not that
    /// row's reading (Backspace took one). docs/spec/english-mixed.md §4.3: the English word a split took apart (`Fixed::whole`) is kept only while its one
    /// syllable stands behind the token with the cursor at the end.
    pub(in crate::engine) fn mixed_sweep(&mut self) {
        let Some(table) = self.mixed.clone() else { return };
        let (n, at_end) = (self.syls.len(), self.cursor == self.syls.len());
        let syls = &self.syls;
        for f in self.fixed.iter_mut() {
            if f.whole.as_ref().is_some_and(|(_, syl)| !(at_end && f.end + 1 == n && syls[f.end] == *syl)) {
                f.whole = None;
            }
            if f.mixed.picked > 0
                && !english_of(&syls[f.start])
                    .zip(syls.get(f.end..f.end + f.mixed.picked))
                    .is_some_and(|(e, r)| table.get(e, r).is_some())
            {
                f.mixed.picked = 0;
            }
        }
    }

    /// docs/spec/prediction.md §3.5, §5: an English completion of the run's row is chosen (either from the row directly or
    /// from the candidate window opened by Down on the open run). The run/token becomes the English token of that word;
    /// nothing is sent, nothing is learned.
    pub(in crate::engine) fn apply_word_pred(&mut self, p: Pred) -> Result<Output, EngineError> {
        if self.run.is_empty() {
            if self.pending_english_exact().is_some_and(|w| w == p.word) {
                self.clear_pred();
                let commit = self.put_english(format!("{PUNCT_PREFIX}{}", p.word), p.word, None)?;
                self.pred_dirty = false;
                return Ok(self.view(true, commit));
            }
            let tok = p.start;
            if !(tok < self.syls.len() && self.cursor == tok + 1 && english_of(&self.syls[tok]).is_some()) {
                return self.handled();
            }
            // CORE-ISSUE445: chosen from the candidate window after Down ended the run as a token at `tok`.
            self.syls[tok] = format!("{PUNCT_PREFIX}{}", p.word);
            self.fixed.retain(|f| !(f.start < tok + 1 && tok < f.end));
            self.fixed.push(Fixed {
                start: tok,
                end: tok + 1,
                word: p.word,
                pre: None,
                key: None,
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
            self.space_english = true;
            self.clear_pend();
            self.clear_pred();
            self.pred_dirty = false;
            self.refresh()?;
            return self.handled();
        }
        self.run.clear();
        self.run_rev = false;
        self.revert_point = None;
        self.clear_pred();
        let commit = self.put_english(format!("{PUNCT_PREFIX}{}", p.word), p.word, None)?;
        self.pred_dirty = false; // as after any row pick: no row until the next key
        Ok(self.view(true, commit))
    }

    /// docs/spec/prediction.md §3.5, §5: an item of the run's row is chosen (either from the row directly or from the
    /// candidate window opened by Down on the open run). The run closes, U becomes an English token, the row's syllables
    /// go in behind it and are decoded as if they had been typed (docs/spec/decoder.md §4.7); nothing is sent. With
    /// learning on the pick is marked for the commit (docs/spec/learning.md §4.3).
    pub(in crate::engine) fn apply_mixed_pred(&mut self, p: Pred) -> Result<Output, EngineError> {
        let mut commit = if self.run.is_empty() {
            let tok = p.start;
            let Some(u) = (tok < self.syls.len() && self.cursor == tok + 1)
                .then(|| english_of(&self.syls[tok]))
                .flatten()
                .map(str::to_string)
            else {
                return self.handled(); // the row is the open run's (or its Down window's): without one there is nothing to choose
            };
            // CORE-ISSUE445: chosen from the candidate window after Down ended the run as a token at `tok`.
            self.fixed.retain(|f| !(f.start < tok + 1 && tok < f.end));
            self.fixed.push(Fixed {
                start: tok,
                end: tok + 1,
                word: u,
                pre: None,
                key: None,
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
            self.space_english = true;
            self.clear_pend();
            self.clear_pred();
            String::new()
        } else {
            let u = std::mem::take(&mut self.run);
            self.run_rev = false;
            self.revert_point = None;
            self.clear_pred();
            self.put_english(format!("{PUNCT_PREFIX}{u}"), u, None)?
        };
        let k = p.reading.len();
        for syl in p.reading {
            // ponytail: a composition that reached `MAX_SYLLABLES` on the way was sent whole; what is left of the word starts the next one unfixed.
            commit.push_str(&self.insert_token(syl, None, None)?.commit);
        }
        let token = self.cursor.checked_sub(k + 1);
        if let Some(f) = self.fixed.iter_mut().find(|f| self.learning && Some(f.start) == token && f.end == f.start + 1)
        {
            f.mixed.picked = k;
        }
        self.pred_dirty = false; // as after any row pick: no row until the next key
        Ok(self.view(true, commit))
    }

    /// docs/spec/english-mixed.md §8: the English token the start `s` follows (one space unit may sit between), lower-cased. The units decide, not the
    /// display: a lexicon word that ends in letters (卡拉OK) is no English token.
    pub(in crate::engine) fn english_before(&self, s: usize) -> Option<String> {
        // docs/spec/semantic-rerank.md §5.2: at the composition's start, the English word the text before it ends with (not one that may be
        // cut, starting at the first character of a cut `left_full`).
        if s == 0 {
            return english_tail(&self.left_full)
                .filter(|&(at, _)| !(self.left_cut && at == 0))
                .map(|(_, kept)| kept.trim_end().to_ascii_lowercase());
        }
        let i = if s > 0 && is_space_unit(&self.syls[s - 1]) { s.checked_sub(2)? } else { s.checked_sub(1)? };
        // docs/spec/decoder.md §6.2: 2-32 letters (a Shift+letter, Space run makes a one-letter token; the table has none).
        english_of(&self.syls[i]).filter(|w| (2..=32).contains(&w.len())).map(str::to_ascii_lowercase)
    }
}
