use super::punctuation::PunctPopup;
use crate::engine::composition::{Fixed, MixedMark, Pred};
use crate::engine::english::truncate_previous_ascii_word;
use crate::engine::{Engine, EngineError, Layout, Output, ENGLISH_SHORT, MAX_SYLLABLES, MS_MAX_SYLLABLES};
use crate::fuzzy::{FUZZY_ADJACENT, FUZZY_ONE_SYM};
use crate::language::layout::{TONE_KEYS_STANDARD, TONE_MARKS};
use crate::learn::{digit_of, english_or_space, is_space_unit, PUNCT_PREFIX};

impl Engine {
    /// docs/spec/keys-and-composition.md §4.3 mouse pick: `index` is a position in the last output's `candidates`: the candidate window's, or, with
    /// the window closed, the V3 prediction row's (entered or not). `Ok(None)` when there is neither or `index` is
    /// outside that output (state unchanged).
    pub fn pick(&mut self, index: usize) -> Result<Option<Output>, EngineError> {
        match &self.punct_popup {
            Some(PunctPopup::Leader { .. }) => return Ok(None),
            Some(PunctPopup::Window { cands, .. }) => {
                let (first, n) = cands.window();
                if index >= n {
                    return Ok(None);
                }
                let chosen = cands.list[first + index].0.clone();
                return Ok(Some(self.commit_punct_popup_choice(&chosen)));
            }
            None => {}
        }
        if self.layout == Layout::Pinyin {
            return Ok(self.pinyin_click(index));
        }
        self.cap_snapshot();
        let Some(c) = &self.cands else {
            // docs/spec/prediction.md §12.4 (catch-up point 2): with the window closed the click reads the row, so an owed row is computed first.
            let owed = self.pred_owed;
            self.catch_up_pred();
            // docs/spec/prediction.md §1.1: a click on the prediction row selects at once, entered or not.
            if index >= self.pred.len() {
                // Nothing to pick; but when the catch-up just made the row, the output the click came from is out of date: send the new one (§12.4).
                return if owed { self.handled().map(Some) } else { Ok(None) };
            }
            self.last_digits = None; // docs/spec/english-mixed.md §7.7: the next state-changing key clears the other reading of the syllable that closed
            self.last_short = None;
            self.last_auto = None;
            self.last_punct_undo = None;
            self.pred_dirty = false;
            let mut r = self.choose_pred(index).and_then(|mut o| self.cap_after(&mut o).map(|()| o));
            self.mixed_sweep();
            if r.is_err() {
                self.clear_all();
            } else if std::mem::take(&mut self.pred_dirty) {
                self.refresh_pred();
                if let Ok(o) = &mut r {
                    (o.candidates, o.selected, o.total) = self.pred_view();
                    o.vertical = self.pred_vertical();
                }
            }
            return r.map(Some);
        };
        let (first, n) = c.window();
        if index >= n {
            return Ok(None);
        }
        if self.layout == Layout::Flypy {
            return self.flypy_choose(first + index).map(Some);
        }
        self.pred_dirty = false;
        // The frozen head (composition-cap) is part of the pick, before the row is recomputed from the path.
        let mut r = self
            .choose(first + index)
            .and_then(|()| self.chosen())
            .and_then(|mut o| self.cap_after(&mut o).map(|()| o));
        self.mixed_sweep();
        if r.is_err() {
            self.clear_all();
        } else if std::mem::take(&mut self.pred_dirty) {
            self.refresh_pred(); // an item that changed the composition without a key: a short word's English token, a row item, a digit alternative
            if let Ok(o) = &mut r {
                (o.candidates, o.selected, o.total) = self.pred_view();
                o.vertical = self.pred_vertical();
            }
        }
        r.map(Some)
    }

    /// docs/spec/keys-and-composition.md §3.1: complete the pending syllable with tone 0..=4 (0 = space = tone 1).
    /// `auto`: the key is rule 10's own closing key (not the digit layer's tail, not the tone moved up), so it may be a decision point of
    /// docs/spec/english-mixed.md §16.
    pub(in crate::engine) fn finish_syllable(
        &mut self,
        tone: usize,
        old: Vec<Pred>,
        mut auto: bool,
    ) -> Result<Output, EngineError> {
        if let Some(l) = self.late_in.take() {
            auto &= !self.late_merge(l, tone)?; // docs/spec/english-mixed.md §7.4; a syllable that took late keys back is the digit layer's
        }
        let mut syl: String = self.pend.iter().flatten().collect();
        // tone index 1..=4 -> marks[1..=4]; space (0) -> unmarked tone 1
        syl.push_str(TONE_MARKS[tone]);
        let missing = self.lex.entries(std::slice::from_ref(&syl)).is_empty();
        // docs/spec/keys-and-composition.md §3.2 (2): an unaccepted syllable (or an unaccepted neutral tail right after a second tone) is accepted as typed
        // and goes on as a syllable of the lexicon, scored as its third tone (`score`) wherever a score is read here.
        let sandhi = if missing { self.tone3_accepts(&syl) } else { None };
        let known = !missing || sandhi.is_some();
        if !known && !self.adjacent_accepts(&syl) && !self.one_sym_accepts(&syl, tone) {
            // docs/spec/english-mixed.md §3.4: the adjacent-key rule above had its turn; what it did not take reverts (c).
            if let Some(o) = self.revert_missing(tone)? {
                return Ok(o);
            }
            if self.key_scheme == 1 && tone > 0 && self.pend_prev.is_empty() {
                self.clear_pred();
                self.pend_tone = Some(tone);
                return self.handled();
            }
            self.nothing(old); // A syllable the lexicon lacks changes nothing
            return self.handled();
        }
        // docs/spec/english-mixed.md §16: a syllable the lexicon has, typed with a replaced key or a key out of column order, is English when the comparison says so.
        let score = sandhi.unwrap_or_else(|| syl.clone());
        if auto && known {
            self.auto_point = self.auto_point_of(&score);
            if let Some(n) = self.auto_point {
                if let Some(o) = self.auto_english(tone, &syl, &score, n)? {
                    return Ok(o);
                }
            }
        }
        // docs/spec/english-mixed.md §6: the keys of a short word (in the lexicon, so no revert), or of a syllable some key of which
        // replaced another (the record is not the shadow), that the candidate list adds the English of.
        let short = (known && self.shadow_on()).then(|| {
            let mut keys = self.typed.clone();
            keys.extend((tone > 0).then(|| TONE_KEYS_STANDARD[tone - 1]));
            (self.typed != self.shadow_text(), keys)
        });
        self.clear_pend();
        self.pred_dirty = true;
        let o = self.insert_token(syl, None, None)?;
        if let Some((_, word)) =
            short.filter(|(over, w)| *over || ENGLISH_SHORT.contains(&w.as_str())).filter(|_| self.cursor > 0)
        {
            self.last_short = Some((self.cursor - 1, word));
        }
        Ok(o)
    }

    /// Sandhi (docs/spec/keys-and-composition.md §3.2 (2), docs/spec/decoder.md §6.6): with the switch on and a model loaded, an unaccepted syllable, or an
    /// unaccepted neutral tail right after a second-tone syllable, is accepted: `Some(Xˇ)`, the reading it is scored as. So is, after any syllable of the
    /// composition, a neutral syllable without a one-syllable entry one of whose four tones has one (K): `Some` of the best-scoring of them. `None`: not this rule's.
    pub(in crate::engine) fn tone3_accepts(&self, syl: &str) -> Option<String> {
        if !self.tone3 || self.lm.is_none() {
            return None;
        }
        let prev_rises = self
            .cursor
            .checked_sub(1)
            .and_then(|i| self.syls.get(i))
            .is_some_and(|p| p.ends_with('ˊ') && !p.starts_with(PUNCT_PREFIX));
        let ok =
            crate::tone3::unaccepted(&self.lex, syl) || (prev_rises && crate::tone3::unaccepted_tail(&self.lex, syl));
        if ok {
            return crate::tone3::third(syl);
        }
        // K (docs/spec/keys-and-composition.md §3.2 (2)): a neutral syllable without a one-syllable entry, after some syllable of the composition (punctuation
        // and English tokens are none), when one of X, Xˊ, Xˇ, Xˋ has an entry: scored as the best of them.
        let after_syllable = self.syls[..self.cursor.min(self.syls.len())].iter().any(|p| !p.starts_with(PUNCT_PREFIX));
        after_syllable.then(|| self.neutral_best(syl)).flatten()
    }

    /// Fuzzy input, bit 4 (docs/spec/decoder.md §6.2): a syllable the lexicon lacks is accepted when it has a lexicon
    /// syllable it may have been mistyped from. Needs a language model (the bigram decoder reads the alternatives; `decode_beam`
    /// does not) and the standard layout (the neighbour table is that layout's keyboard).
    pub(in crate::engine) fn adjacent_accepts(&self, syl: &str) -> bool {
        // An accepted syllable always decodes: the adjacent-key table lists only syllables with a one-syllable entry (`Lexicon::tol`),
        // so a non-empty alternative list always has a reading the decoder can read the syllable alone through.
        self.fuzzy & FUZZY_ADJACENT != 0
            && self.lm.is_some()
            && self.layout == Layout::Standard
            && !self.lex.has_syllable(syl)
            && !self.lex.adjacent_alts(syl).is_empty()
    }

    /// Fuzzy input, bit 5 (docs/spec/keys-and-composition.md §3.3): a syllable the lexicon lacks is accepted when one symbol of some lexicon syllable,
    /// replaced by another of its column, shows it. Needs a language model; both layouts (no keyboard row is read). With English mixing on, Space does not
    /// take a syllable at least one of whose columns was overwritten while typing (`line`, `steam`, `wifi`): that reverts to English (`revert_missing`).
    /// A tone key does, as a syllable the lexicon lacks always did.
    pub(in crate::engine) fn one_sym_accepts(&self, syl: &str, tone: usize) -> bool {
        self.fuzzy & FUZZY_ONE_SYM != 0
            && self.lm.is_some()
            && !self.lex.has_syllable(syl)
            && !self.lex.one_sym_alts(syl).is_empty()
            && !(self.shadow_on() && tone == 0 && self.typed != self.shadow_text())
    }

    /// Insert one token (a syllable, or punctuation with its fixed word) at the cursor, shift the
    /// fixed words on its right, recompute; at MAX_SYLLABLES tokens commit everything (docs/spec/keys-and-composition.md §8.2).
    pub(in crate::engine) fn insert_token(
        &mut self,
        reading: String,
        fixed_word: Option<String>,
        zh: Option<String>,
    ) -> Result<Output, EngineError> {
        self.insert_token_inner(reading, fixed_word, zh, false)
    }

    pub(in crate::engine) fn insert_token_inner(
        &mut self,
        reading: String,
        fixed_word: Option<String>,
        zh: Option<String>,
        from_half_punct: bool,
    ) -> Result<Output, EngineError> {
        // docs/spec/keys-and-composition.md §6.5: a newly typed syllable frees the pieces a deletion split off, before anything decodes.
        // Punctuation, English tokens and spaces are not syllables and leave them.
        if fixed_word.is_none() {
            self.fixed.retain(|f| !f.split_off);
        }
        let c = self.cursor;
        // docs/spec/keys-and-composition.md §6.4: a frozen word the insertion cuts is kept per syllable (shifted below like the rest).
        let pieces = self.split_frozen(|f| f.start < c && c < f.end);
        self.fixed.retain_mut(|f| {
            if f.end <= c {
                true
            } else if f.start >= c {
                f.start += 1;
                f.end += 1;
                f.key = None; // the user changed the text before it: record under the key at the commit (docs/spec/learning.md §4.3)
                true
            } else {
                false
            }
        });
        let excluded: Vec<usize> = pieces.iter().map(|&s| if s >= c { s + 1 } else { s }).collect();
        self.syls.insert(c, reading);
        if let Some(word) = fixed_word {
            self.fixed.push(Fixed {
                start: c,
                end: c + 1,
                word,
                pre: None,
                key: None,
                pick_keys: Vec::new(),
                zh,
                frozen: false,
                split_off: false,
                displaced_new: Vec::new(),
                mixed: MixedMark::default(),
                own: None,
                whole: None,
                from_half_punct,
            });
            self.fixed.sort_by_key(|f| f.start);
        }
        self.cursor += 1;
        self.release_frozen(c, &excluded)?;
        if self.key_scheme == 1 {
            if self.syls.len() > MS_MAX_SYLLABLES {
                let commit = self.commit_leading()?;
                return Ok(self.view(true, commit));
            }
        } else if self.syls.len() >= MAX_SYLLABLES {
            let commit = self.take_commit();
            return Ok(self.view(true, commit));
        }
        self.handled()
    }

    /// docs/spec/keys-and-composition.md §6.4: after a syllable was inserted at `c`, decode (and set `display`/`path`). A
    /// frozen neighbour (left one ending at `c`, right one starting at `c + 1`; not punctuation, not a piece split off
    /// by this insertion, whose post-shift start is in `excluded`) stays fixed unless a word of the decode without it
    /// covers all its syllables plus the new one. docs/spec/keys-and-composition.md §6.4: a released neighbour and the new syllable stay free (a later
    /// syllable can still rewrite them).
    pub(in crate::engine) fn release_frozen(&mut self, c: usize, excluded: &[usize]) -> Result<(), EngineError> {
        let is_cand = |s: &Self, f: &Fixed| {
            f.frozen
                && !s.is_punct(f.start)
                && !s.is_punct(c)
                && !excluded.contains(&f.start)
                && (f.end == c || f.start == c + 1)
        };
        let (cands, rest): (Vec<Fixed>, Vec<Fixed>) =
            std::mem::take(&mut self.fixed).into_iter().partition(|f| is_cand(self, f));
        self.fixed = rest;
        self.refresh()?; // tentative decode (the only one when there is no candidate)
        let (mut released, mut kept): (Vec<Fixed>, Vec<Fixed>) = cands.into_iter().partition(|f| self.merged(f, c));
        // At most two candidates, so at most two more decodes: put back what does not merge, then recheck (7.4).
        for _ in 0..2 {
            if kept.is_empty() {
                break;
            }
            self.fixed.append(&mut kept);
            self.fixed.sort_by_key(|f| f.start);
            self.refresh()?;
            let (still, lost): (Vec<Fixed>, Vec<Fixed>) = released.into_iter().partition(|f| self.merged(f, c));
            released = still;
            kept = lost;
        }
        Ok(())
    }

    /// docs/spec/keys-and-composition.md §6.4: a word of the current path covers all of `f`'s syllables plus the new one at `c`.
    pub(in crate::engine) fn merged(&self, f: &Fixed, c: usize) -> bool {
        let (from, to) = if f.end == c { (f.start, c + 1) } else { (c, f.end) };
        let mut pos = 0;
        self.path.iter().any(|w| {
            let (a, b) = (pos, pos + w.syllables);
            pos = b;
            a <= from && to <= b
        })
    }

    /// docs/spec/keys-and-composition.md §6.4 and §6.5: replace each frozen word `cut` selects by its syllables as single-character frozen words, in
    /// place (before the edit's shift), where the word has one character per syllable and the syllable has that character
    /// as an entry; the rest is left to the decoder. Returns the pieces' starts.
    pub(in crate::engine) fn split_frozen(&mut self, cut: impl Fn(&Fixed) -> bool) -> Vec<usize> {
        let mut starts = Vec::new();
        for f in std::mem::take(&mut self.fixed) {
            if !(f.frozen && cut(&f)) {
                self.fixed.push(f);
                continue;
            }
            for p in self.pieces(f.start, f.end, &f.word) {
                starts.push(p.start);
                self.fixed.push(p);
            }
        }
        self.fixed.sort_by_key(|f| f.start);
        starts
    }

    /// The single-character frozen words of `word` over `[start, end)` (one character per syllable, and the character an
    /// entry for its syllable); the rest of the word is left to the decoder.
    pub(in crate::engine) fn pieces(&self, start: usize, end: usize, word: &str) -> Vec<Fixed> {
        let Some(st) = &self.lm else { return Vec::new() };
        if word.chars().count() != end - start {
            return Vec::new();
        }
        (start..end)
            .zip(word.chars())
            .filter(|&(i, ch)| st.capped.best_lp_delta(&self.syls[i..=i], &ch.to_string()).is_some())
            .map(|(i, ch)| Fixed::frozen(i, i + 1, ch.to_string()))
            .collect()
    }

    pub(in crate::engine) fn delete_previous_word(&mut self) -> Result<Output, EngineError> {
        self.cands = None;
        self.clear_pred();
        self.up_run = None;
        if !self.run.is_empty() {
            truncate_previous_ascii_word(&mut self.run);
            self.run_ascii &= !self.run.is_empty();
            self.run_rev &= !self.run.is_empty();
            self.revert_point = None;
            self.run_closed()?;
            self.pred_dirty = !self.run.is_empty();
        } else if let Some(mut run) = self.drun.take() {
            self.d_reuse.clear();
            self.clear_pend();
            self.d_shown = 0;
            if run.m < run.buf.len() {
                // Drop the unfinished Zhuyin tail and keep any digits visible before it.
                run.buf.truncate(run.m);
                if !run.buf.is_empty() || !run.emitted.is_empty() {
                    self.d_shown = run.emitted.len() + run.m;
                    self.drun = Some(run);
                    self.pred_dirty = true;
                }
            } else if !run.emitted.is_empty() {
                let end = self.cursor;
                // A long digit run may have already sent its oldest tokens to the App.
                self.cursor = end.saturating_sub(run.emitted.len());
                if self.cursor < end {
                    self.remove_syllables(self.cursor, end)?;
                }
            }
        } else if let Some(previous) = self.pend_prev.pop() {
            // Abbreviation mode can have several unfinished units. Keep all but the last one.
            self.pend = previous;
            self.pend_tone = None;
            self.pred_dirty = true; // Multiple remaining units can only be converted through the row.
        } else if !self.pending().is_empty() {
            self.clear_pend();
        } else if self.cursor > 0 {
            let end = self.cursor;
            let start = self.syls[..end]
                .iter()
                .rposition(|reading| !is_space_unit(reading))
                .map_or(0, |target| self.decoded_span_at(target).map_or(target, |(start, _)| start));
            self.cursor = start;
            self.remove_syllables(start, end)?;
        }
        self.handled()
    }

    pub(in crate::engine) fn remove_syllable(&mut self, i: usize) -> Result<(), EngineError> {
        self.remove_syllables(i, i + 1)
    }

    pub(in crate::engine) fn remove_syllables(&mut self, start: usize, end: usize) -> Result<(), EngineError> {
        // §6.5: freeze the surviving pieces of a split word, and discard the pending learn for the original word.
        let mut survivors = Vec::new();
        if self.path.iter().map(|p| p.syllables).sum::<usize>() == self.syls.len() {
            let mut p = 0;
            for w in &self.path {
                let q = p + w.syllables;
                if p < end && start < q && (p < start || end < q) {
                    survivors
                        .extend(self.pieces(p, q, &w.word).into_iter().filter(|f| f.start < start || f.start >= end));
                }
                p = q;
            }
        }
        self.syls.drain(start..end);
        let removed = end - start;
        self.fixed.retain_mut(|f| {
            if f.end <= start {
                true
            } else if f.start >= end {
                f.start -= removed;
                f.end -= removed;
                f.key = None; // the user changed the text before it (docs/spec/learning.md §4.3)
                true
            } else {
                false
            }
        });
        for mut piece in survivors {
            piece.split_off = true;
            if piece.start >= end {
                piece.start -= removed;
                piece.end -= removed;
            }
            self.fixed.push(piece);
        }
        self.fixed.sort_by_key(|f| f.start);
        self.refresh()
    }

    /// docs/spec/english-mixed.md §5.4: whether unit `i` is an English token or a space unit, the two a Space after it types a space for.
    /// docs/spec/english-mixed.md §7.4 adds the digit-string token (and a space unit), when the digit feature is on.
    pub(in crate::engine) fn breaks_with_space(&self, i: usize) -> bool {
        (self.shadow_on() && english_or_space(&self.syls[i]))
            || (self.digits_active() && (digit_of(&self.syls[i]).is_some() || is_space_unit(&self.syls[i])))
    }

    /// Shift-toggle: whether unit `i` is one a Space types a space after in the ASCII state: an English token, a space unit, a digit
    /// token, or a half-width ASCII mark that branch made (not the full-width marks of the Shift keys).
    pub(in crate::engine) fn is_ascii_token(&self, i: usize) -> bool {
        let r = &self.syls[i];
        english_or_space(r)
            || digit_of(r).is_some()
            || r.strip_prefix(PUNCT_PREFIX).is_some_and(|t| t.len() == 1 && t.as_bytes()[0].is_ascii_graphic())
    }

    pub(in crate::engine) fn is_punct(&self, i: usize) -> bool {
        self.syls[i].starts_with(PUNCT_PREFIX)
    }
}
