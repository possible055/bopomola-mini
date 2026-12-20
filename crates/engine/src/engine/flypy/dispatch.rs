use super::state::FlypyConfirmed;
use crate::engine::composition::{Pred, EN_WORD_KEY};
use crate::engine::english::{english_table, english_writing, truncate_previous_ascii_word};
use crate::engine::zhuyin::{
    ms_ctrl_punct_of, option_char, PunctPopup, PLAIN_PUNCT, PLAIN_PUNCT_1, PLAIN_PUNCT_3, SHIFT_PUNCT, SHIFT_PUNCT_1,
    SHIFT_PUNCT_3,
};
use crate::engine::{
    Engine, EngineError, Key, KeyKind, Layout, Output, MAX_SYLLABLES, MOD_CAPSLOCK, MOD_COMMAND, MOD_CONTROL,
    MOD_OPTION, MOD_SHIFT, MS_MAX_SYLLABLES,
};
use std::borrow::Cow;

impl Engine {
    pub(in crate::engine) fn dispatch_flypy_run(
        &mut self,
        k: Key,
        ms: bool,
        ctrl_bs: bool,
        old_pred: Vec<Pred>,
    ) -> Result<Output, EngineError> {
        let m = k.modifiers;
        let is_char = k.kind == KeyKind::Char;
        let is_keypad = k.kind == KeyKind::Keypad;
        if is_char && (m == 0 || m == MOD_SHIFT) && k.ch.is_ascii_alphabetic() {
            let c = if m == MOD_SHIFT { k.ch.to_ascii_uppercase() } else { k.ch.to_ascii_lowercase() };
            self.flypy_run_push(c);
            self.pred_dirty = true;
            return self.handled();
        }
        if (is_char || is_keypad) && m == 0 && (k.ch.is_ascii_digit() || k.ch == '-') {
            self.flypy_run_push(k.ch);
            self.pred_dirty = true;
            return self.handled();
        }
        match k.kind {
            KeyKind::Backspace if m == 0 => {
                self.flypy.en_run.pop();
                self.flypy.en_run_ascii &= !self.flypy.en_run.is_empty();
                if self.flypy.en_run.is_empty() {
                    self.clear_pred();
                    if self.flypy.is_empty() {
                        self.clear_all();
                    }
                } else {
                    self.pred_dirty = true;
                }
                self.handled()
            }
            KeyKind::Esc if m == 0 => {
                self.flypy.en_run.clear();
                self.flypy.en_run_ascii = false;
                self.clear_pred();
                if self.flypy.is_empty() {
                    self.clear_all();
                }
                self.handled()
            }
            KeyKind::Space if m == 0 => {
                if !self.flypy.en_run_ascii && self.english {
                    let u = self.flypy.en_run.clone();
                    let lower = u.to_ascii_lowercase();
                    let is_known_en =
                        english_table().contains_key(&lower) || self.auto_table.as_ref().is_some_and(|t| t.has(&lower));
                    if !is_known_en {
                        let (up_len, mixed_matches) = self.flypy_en_run_mixed_rows(&u, false);
                        if up_len >= 2 {
                            if let Some(rm) = mixed_matches.into_iter().next() {
                                if let (Some(en_part), Some(han_part)) = (rm.word.get(..up_len), rm.word.get(up_len..))
                                {
                                    let orig_prefix = &u[..up_len];
                                    let tail = &u[up_len..];
                                    self.flypy.en_run.clear();
                                    self.flypy.en_run_ascii = false;
                                    self.clear_pred();
                                    self.flypy_push_mixed_split(
                                        orig_prefix.to_string(),
                                        en_part,
                                        han_part,
                                        rm.reading,
                                        tail.to_string(),
                                        None,
                                    );
                                    return self.handled();
                                }
                            }
                        }
                    }
                }
                self.flypy_end_run();
                self.handled()
            }
            KeyKind::Enter if m == 0 || m == MOD_SHIFT => {
                self.flypy_end_run();
                let commit = self.flypy.confirmed_text();
                self.learn_flypy_commit();
                self.clear_all();
                Ok(self.view(m & MOD_SHIFT == 0, commit))
            }
            _ => {
                if is_keypad && m == 0 {
                    self.flypy_end_run();
                    let mut commit = self.flypy.confirmed_text();
                    commit.push(k.ch);
                    self.learn_flypy_commit();
                    self.clear_all();
                    return Ok(self.view(true, commit));
                }
                if self.is_flypy_backtick_leader_key(k, ms) {
                    self.flypy_end_run();
                    self.punct_popup = Some(PunctPopup::Leader { ms });
                    return self.handled();
                }
                let punct = if is_char {
                    self.flypy_punct(k.ch, m, ms, ctrl_bs).or_else(|| {
                        if ms {
                            self.ms_punct_of(k.ch, m, true).map(|c| Cow::Owned(c.to_string()))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };
                if let Some(p) = punct {
                    self.flypy_end_run();
                    let mut commit = self.flypy.confirmed_text();
                    commit.push_str(&p);
                    self.learn_flypy_commit();
                    self.clear_all();
                    return Ok(self.view(true, commit));
                }
                self.pred = old_pred;
                self.handled()
            }
        }
    }

    pub(in crate::engine) fn flypy_delete_previous_word(&mut self) -> Result<Output, EngineError> {
        self.clear_pred();
        if !self.flypy.en_run.is_empty() {
            truncate_previous_ascii_word(&mut self.flypy.en_run);
            if !self.flypy.en_run.is_empty() {
                self.pred_dirty = true;
                return self.handled();
            }
            self.flypy.en_run_ascii = false;
        } else if !self.flypy.raw_buf.is_empty() {
            let raw_len = self.flypy.raw_buf.len();
            let keep = if let Some((_, end)) = self.flypy.promoted_mixed.as_ref() {
                // The promoted mixed word is shown as one unit, optionally followed by raw keys.
                if *end < raw_len {
                    *end
                } else {
                    0
                }
            } else if !self.flypy.trailing_raw.is_empty() {
                raw_len - self.flypy.trailing_raw.len()
            } else {
                self.flypy.decoded.last().map_or(0, |word| raw_len.saturating_sub(2 * word.span_len))
            };
            self.flypy.raw_buf.truncate(keep);
        } else {
            while self.flypy.confirmed.last().is_some_and(|last| last.is_ascii_symbol && last.word == " ") {
                self.flypy.confirmed.pop();
            }
            if let Some(last) = self.flypy.confirmed.last_mut().filter(|word| word.decoded_parts.len() > 1) {
                // Starting an English run can confirm several decoded words together.
                let removed = last.decoded_parts.pop().unwrap();
                last.raw.truncate(last.raw.len().saturating_sub(2 * removed.span_len));
                last.word = last.decoded_parts.iter().map(|part| part.word.as_str()).collect();
                last.reading.clear();
                last.displaced = None;
                last.displaced_new.clear();
            } else {
                self.flypy.confirmed.pop();
            }
        }
        if self.flypy.is_empty() {
            self.clear_all();
        } else {
            self.refresh_flypy()?;
        }
        self.handled()
    }

    /// Resolves a Flypy/Pinyin punctuation keycap into `(mark, from_half_punct)` across `Ctrl+\`, `half_punct_of`, and `punct_layout` 0–3 (`docs/spec/keys-and-composition.md` §2.3, §8.1).
    pub(in crate::engine) fn flypy_punct_with_origin(
        &self,
        ch: char,
        m: u32,
        ms: bool,
        ctrl_bs: bool,
    ) -> Option<(Cow<'static, str>, bool)> {
        if ctrl_bs {
            return Some((Cow::Borrowed("、"), false));
        }
        if m == MOD_SHIFT {
            if ms {
                return None;
            }
            if let Some(c) = self.half_punct_of(ch, MOD_SHIFT, true) {
                return Some((Cow::Owned(c.to_string()), true));
            }
            if self.punct_layout == 3 && matches!(self.layout, Layout::Flypy | Layout::Pinyin) {
                return SHIFT_PUNCT_3.iter().find(|&&(k, _)| k == ch).map(|&(_, p)| (Cow::Borrowed(p), false));
            }
            return self.punct_of(&SHIFT_PUNCT_1, &SHIFT_PUNCT, ch).map(|c| (Cow::Owned(c.to_string()), false));
        }
        if m == 0 {
            match ch {
                ',' => return Some((Cow::Borrowed("，"), false)),
                '.' => return Some((Cow::Borrowed("。"), false)),
                ';' => return Some((Cow::Borrowed("；"), false)),
                '/' => return Some((Cow::Borrowed("／"), false)),
                '`' | '[' | ']' | '\\' | '\'' if !ms => {
                    if let Some(c) = self.half_punct_of(ch, 0, true) {
                        return Some((Cow::Owned(c.to_string()), true));
                    }
                    if self.punct_layout == 3 && matches!(self.layout, Layout::Flypy | Layout::Pinyin) {
                        return PLAIN_PUNCT_3.iter().find(|&&(k, _)| k == ch).map(|&(_, p)| (Cow::Borrowed(p), false));
                    }
                    return self.punct_of(&PLAIN_PUNCT_1, &PLAIN_PUNCT, ch).map(|c| (Cow::Owned(c.to_string()), false));
                }
                _ => return None,
            }
        }
        None
    }

    pub(in crate::engine) fn flypy_punct(
        &self,
        ch: char,
        m: u32,
        ms: bool,
        ctrl_bs: bool,
    ) -> Option<Cow<'static, str>> {
        self.flypy_punct_with_origin(ch, m, ms, ctrl_bs).map(|(p, _)| p)
    }

    /// Whether `k` is an unmodified backtick (`` ` ``) that opens `PunctPopup::Leader` in Flypy/Pinyin under scheme `ms` (`docs/spec/keys-and-composition.md` §2.3, §4.1.1 rule 2b).
    pub(in crate::engine) fn is_flypy_backtick_leader_key(&self, k: Key, ms: bool) -> bool {
        k.kind == KeyKind::Char
            && k.modifiers == 0
            && k.ch == '`'
            && !self.ascii
            && (ms || self.half_punct_of('`', 0, true).is_none())
    }

    pub(in crate::engine) fn dispatch_flypy(&mut self, k: Key) -> Result<Output, EngineError> {
        if self.punct_popup.is_some() {
            return self.dispatch_punct_popup(k);
        }
        let m = k.modifiers;
        let is_char = k.kind == KeyKind::Char;
        let is_keypad = k.kind == KeyKind::Keypad;
        let ms = self.cands.as_ref().map_or(self.key_scheme == 1, |c| c.ms);

        // PageUp / PageDown work when a vertical candidate window is open without modifiers.
        if matches!(k.kind, KeyKind::PageUp | KeyKind::PageDown)
            && !(m == 0 && self.cands.as_ref().is_some_and(|c| c.vertical))
        {
            return self.passthrough(String::new());
        }

        // Cmd+Backspace forgets highlighted prediction-row item while entered (before rule 1).
        if let (KeyKind::Backspace, true, Some(sel)) = (k.kind, m & MOD_COMMAND != 0, self.pred_sel) {
            if self.pred[sel].key == EN_WORD_KEY {
                return self.handled();
            }
            let Pred { word, reading, .. } = &self.pred[sel];
            let (word, reading) = (word.clone(), reading.clone());
            for item in &mut self.flypy.confirmed {
                if item.en_mixed_learn.as_ref().is_some_and(|(_, r, w)| r == &reading && w == &word) {
                    item.en_mixed_learn = None;
                }
            }
            self.forget_entry(&reading, &word);
            self.recompute_pred();
            if !self.pred.is_empty() {
                self.pred_sel = Some(self.pred.iter().position(|p| p.word == word).unwrap_or(0));
            }
            return self.handled();
        }

        // Cmd+Backspace forgets highlighted lexicon/learned candidate while composing.
        if k.kind == KeyKind::Backspace && m & MOD_COMMAND != 0 && self.cands.is_some() {
            self.forget_highlighted()?;
            return self.handled();
        }

        // Key scheme 1 rule 1m: Ctrl+<symbol> and Ctrl+Shift+<symbol> full-width punctuation; under key scheme 0 with `ctrl_punct` too.
        // Not in the ASCII state or with an open English run, as in `dispatch_key` and pinyin mode: the keys pass on.
        if (ms || self.ctrl_punct) && is_char && self.flypy.en_run.is_empty() && !self.ascii {
            if let Some(p) = ms_ctrl_punct_of(k.ch, m) {
                if self.flypy.is_empty() {
                    self.clear_left();
                    return Ok(self.view(true, p.to_string()));
                }
                let mut commit = self.shown().0;
                commit.push(p);
                self.learn_flypy_commit();
                self.clear_all();
                return Ok(self.view(true, commit));
            }
        }

        // Rule 1o: Option / Option+Shift full-width characters outside the ASCII state.
        if !self.ascii && is_char && m & !MOD_SHIFT == MOD_OPTION {
            if let Some(p) = option_char(k.ch, m & MOD_SHIFT != 0) {
                if !self.flypy.is_empty() {
                    self.eaten = true;
                    return self.handled();
                }
                self.clear_left();
                return Ok(self.view(true, p.to_string()));
            }
        }

        if self.key_scheme == 0 && !ms && k.kind == KeyKind::Backspace && m == MOD_OPTION && !self.flypy.is_empty() {
            return self.flypy_delete_previous_word();
        }
        let ctrl_bs = !ms && is_char && k.ch == '\\' && m == MOD_CONTROL;
        // Rule 1: pass through unsupported modifier combinations.
        if m & (MOD_OPTION | MOD_COMMAND | MOD_CAPSLOCK) != 0 || (m & MOD_CONTROL != 0 && !ctrl_bs) {
            return self.passthrough(String::new());
        }

        // In-composition ASCII state (`set_ascii(1)`).
        if self.ascii && self.ascii_on() {
            if k.kind == KeyKind::Space
                && m == 0
                && self.cands.is_none()
                && self.pred_sel.is_none()
                && self.flypy.raw_buf.is_empty()
                && (!self.flypy.en_run.is_empty()
                    || self.flypy.confirmed.last().is_some_and(FlypyConfirmed::is_ascii_token))
            {
                if !self.flypy.en_run.is_empty() {
                    self.flypy_end_run();
                }
                self.clear_pred();
                self.flypy.confirmed.push(FlypyConfirmed::ascii_symbol(" ".to_string()));
                return self.handled();
            }
            if is_char && m == 0 && ('!'..='~').contains(&k.ch) {
                self.cands = None;
                self.clear_pred();
                if self.flypy.en_run.is_empty() && !self.flypy.raw_buf.is_empty() {
                    let trailing = self.flypy_confirm_decoded_and_take_trailing();
                    if self.english {
                        for ch in trailing.chars() {
                            self.flypy_run_push(ch);
                        }
                    }
                }
                if !(k.ch.is_ascii_alphanumeric() || ",.;/-".contains(k.ch)) {
                    if !self.flypy.en_run.is_empty() {
                        self.flypy_end_run();
                    }
                    self.flypy.confirmed.push(FlypyConfirmed::ascii_symbol(k.ch.to_string()));
                    return self.handled();
                }
                self.flypy_run_push(k.ch);
                return self.handled();
            }
            if is_keypad {
                if m == 0 && !self.flypy.is_empty() {
                    self.cands = None;
                    self.clear_pred();
                    if self.flypy.en_run.is_empty() && !self.flypy.raw_buf.is_empty() {
                        let trailing = self.flypy_confirm_decoded_and_take_trailing();
                        if self.english {
                            for ch in trailing.chars() {
                                self.flypy_run_push(ch);
                            }
                        }
                    }
                    if !matches!(k.ch, '0'..='9' | '.' | '/' | '-') {
                        if !self.flypy.en_run.is_empty() {
                            self.flypy_end_run();
                        }
                        self.flypy.confirmed.push(FlypyConfirmed::ascii_symbol(k.ch.to_string()));
                        return self.handled();
                    }
                    self.flypy_run_push(k.ch);
                    return self.handled();
                }
                if m == MOD_SHIFT {
                    if self.cands.is_some() || !self.flypy.is_empty() {
                        return self.handled();
                    }
                    return self.passthrough(String::new());
                }
            }
        }

        // Entered prediction row on an open Shift English run.
        let was_pred_entered = self.pred_sel.is_some();
        if let Some(sel) = self.pred_sel {
            let len = self.pred.len();
            let digit =
                ((is_char || is_keypad) && m == 0 && ('1'..='9').contains(&k.ch)).then(|| k.ch as usize - '1' as usize);
            match (k.kind, digit) {
                (KeyKind::Char | KeyKind::Keypad, Some(d)) => {
                    if d < len {
                        return self.choose_pred(d);
                    }
                    return self.handled();
                }
                (KeyKind::Left, _) => self.pred_sel = Some(sel.saturating_sub(1)),
                (KeyKind::Right, _) => self.pred_sel = Some((sel + 1).min(len - 1)),
                (KeyKind::Up, _) if self.cand_vertical => self.pred_sel = Some(sel.saturating_sub(1)),
                (KeyKind::Down, _) if self.cand_vertical => self.pred_sel = Some((sel + 1).min(len - 1)),
                (KeyKind::Tab, _) if m & MOD_SHIFT == 0 => self.pred_sel = Some((sel + 1).min(len - 1)),
                (KeyKind::Tab, _) | (KeyKind::Esc, _) => self.pred_sel = None,
                (KeyKind::Enter, _) => return self.choose_pred(sel),
                (KeyKind::Space, _) if m == 0 => return self.choose_pred(sel),
                _ => self.pred_sel = None,
            }
            if matches!(k.kind, KeyKind::Left | KeyKind::Right | KeyKind::Tab | KeyKind::Esc)
                || (self.cand_vertical && matches!(k.kind, KeyKind::Up | KeyKind::Down))
            {
                return self.handled();
            }
        }

        let old_pred = std::mem::take(&mut self.pred);
        if !was_pred_entered
            && ((k.kind == KeyKind::Tab && (m == 0 || m == MOD_SHIFT)) || (k.kind == KeyKind::Down && m == 0))
            && !old_pred.is_empty()
            && self.cands.is_none()
        {
            self.pred = old_pred;
            self.pred_sel = Some(0);
            return self.handled();
        }

        if !self.flypy.en_run.is_empty() {
            return self.dispatch_flypy_run(k, ms, ctrl_bs, old_pred);
        }

        if self.flypy.is_empty() {
            if is_char && m == 0 && k.ch.is_ascii_lowercase() {
                self.flypy.raw_buf.push(k.ch);
                self.refresh_flypy()?;
                return self.handled();
            }
            if is_char && m == MOD_SHIFT && k.ch.is_ascii_alphabetic() && self.english {
                self.flypy_run_push(k.ch.to_ascii_uppercase());
                self.pred_dirty = true;
                return self.handled();
            }
            if self.is_flypy_backtick_leader_key(k, ms) {
                self.punct_popup = Some(PunctPopup::Leader { ms });
                return self.handled();
            }
            if is_char {
                if let Some(p) = self.flypy_punct(k.ch, m, ms, ctrl_bs) {
                    self.clear_left();
                    return Ok(self.view(true, p.into_owned()));
                }
            }
            return self.passthrough(String::new());
        }

        // Composing state:
        // 0. Shift+<letter> confirms any decoded prefix (and carries undecodable trailing raw) into a new English run.
        if is_char && m == MOD_SHIFT && k.ch.is_ascii_alphabetic() && self.english {
            self.cands = None;
            self.clear_pred();
            let trailing = self.flypy_confirm_decoded_and_take_trailing();
            for ch in trailing.chars() {
                self.flypy_run_push(ch);
            }
            self.flypy_run_push(k.ch.to_ascii_uppercase());
            self.pred_dirty = true;
            return self.handled();
        }

        // 1. ASCII lowercase letter (or scheme-valid `';'` on odd key position) appends to buffer (capped at MAX_SYLLABLES * 2 keys).
        if is_char && m == 0 && k.ch.is_ascii_lowercase() {
            let max_keys = if self.key_scheme == 1 { MS_MAX_SYLLABLES } else { MAX_SYLLABLES } * 2;
            if self.flypy.raw_buf.len() < max_keys {
                self.flypy.raw_buf.push(k.ch);
                self.refresh_flypy()?;
            }
            return self.handled();
        }
        if is_char && m == 0 && k.ch == ';' && self.flypy.raw_buf.len() % 2 == 1 {
            let max_keys = if self.key_scheme == 1 { MS_MAX_SYLLABLES } else { MAX_SYLLABLES } * 2;
            if self.flypy.raw_buf.len() < max_keys {
                let prev = self.flypy.raw_buf.as_bytes()[self.flypy.raw_buf.len() - 1] as char;
                if self.shuangpin_scheme.accepts_semicolon_after(prev) {
                    self.flypy.raw_buf.push(';');
                    self.refresh_flypy()?;
                    return self.handled();
                }
            }
        }

        // 2. Digit 1..=9 (main-row or keypad) picks corresponding item on current candidate page (or eats out-of-range).
        if (is_char || is_keypad) && m == 0 && ('1'..='9').contains(&k.ch) {
            let d = k.ch as usize - '1' as usize;
            if let Some(idx) = self.cands.as_ref().and_then(|c| c.digit_index(d)) {
                return self.flypy_choose(idx);
            }
            return self.handled();
        }
        // 2b. Remaining unmodified keypad keys (`0`, `.`, `+`, `-`, `*`, `/`, `=`) commit best Chinese + literal char atomically.
        if is_keypad && m == 0 {
            let mut commit = self.shown().0;
            commit.push(k.ch);
            self.learn_flypy_commit();
            self.clear_all();
            return Ok(self.view(true, commit));
        }

        // 3. Plain '-' / '=' and PageUp / PageDown page candidates while composing.
        if ((is_char && m == 0 && (k.ch == '-' || k.ch == '='))
            || matches!(k.kind, KeyKind::PageUp | KeyKind::PageDown))
            && m == 0
        {
            if self.cands.is_some() {
                let delta = if k.kind == KeyKind::PageUp || (is_char && k.ch == '-') { -1 } else { 1 };
                if let Some(out) = self.page(delta)? {
                    return Ok(out);
                }
            }
            return self.handled();
        }

        // 4. Space chooses the highlighted candidate, commits a confirmed prefix when the unconfirmed buffer is empty, or eats otherwise (e.g. invalid raw pair).
        if k.kind == KeyKind::Space && m == 0 {
            if let Some(sel) = self.cands.as_ref().map(|c| c.sel) {
                return self.flypy_choose(sel);
            }
            if !self.flypy.confirmed.is_empty() && self.flypy.raw_buf.is_empty() {
                let commit = self.flypy.confirmed_text();
                self.flypy.decoded.clear();
                self.learn_flypy_commit();
                self.clear_all();
                return Ok(self.view(true, commit));
            }
            return self.handled();
        }

        // 5. Enter / Shift+Enter commits finalized composition when ASCII state (`set_ascii(1)`) has no raw buffer
        //    (open `en_run` is handled in `dispatch_flypy_run`); otherwise commits raw ASCII without Chinese learning.
        if k.kind == KeyKind::Enter && (m == 0 || m == MOD_SHIFT) {
            if self.ascii && self.flypy.raw_buf.is_empty() {
                let commit = self.flypy.confirmed_text();
                self.flypy.decoded.clear();
                self.learn_flypy_commit();
                self.clear_all();
                return Ok(self.view(m & MOD_SHIFT == 0, commit));
            }
            let mut raw = self.flypy.confirmed_raw();
            raw.push_str(&self.flypy.raw_buf);
            self.clear_all();
            return Ok(self.view(m & MOD_SHIFT == 0, raw));
        }

        // 6. Esc cancels composition.
        if k.kind == KeyKind::Esc && m == 0 {
            self.clear_all();
            return self.handled();
        }

        // 7. Backspace edits unconfirmed buffer, reopens an English token when mixing/ASCII is on, drops a symbol unit, or pops the last confirmed Chinese prefix back to raw keys.
        if k.kind == KeyKind::Backspace && m == 0 {
            if self.flypy.raw_buf.pop().is_none() {
                if let Some(last) = self.flypy.confirmed.pop() {
                    if last.is_english {
                        if self.english || self.ascii {
                            let by_table =
                                !last.en_verbatim && (last.word == english_writing(&last.raw) || last.en_own.is_some());
                            let mut letters = if by_table { last.raw } else { last.word };
                            letters.pop();
                            self.flypy.en_run = letters;
                            self.flypy.en_run_ascii = (self.ascii || !by_table) && !self.flypy.en_run.is_empty();
                            if !self.flypy.en_run.is_empty() {
                                self.pred_dirty = true;
                            } else if self.flypy.is_empty() {
                                self.clear_all();
                            }
                            return self.handled();
                        }
                        if self.flypy.is_empty() {
                            self.clear_all();
                        }
                        return self.handled();
                    }
                    if last.is_ascii_symbol {
                        if self.flypy.is_empty() {
                            self.clear_all();
                        }
                        return self.handled();
                    }
                    self.flypy.raw_buf = last.raw;
                }
            }
            if self.flypy.is_empty() {
                self.clear_all();
            } else {
                self.refresh_flypy()?;
            }
            return self.handled();
        }

        // 8. Arrow / Tab candidate navigation.
        if matches!(k.kind, KeyKind::Up | KeyKind::Down | KeyKind::Left | KeyKind::Right | KeyKind::Tab) {
            self.flypy_nav_key(k);
            return self.handled();
        }

        // 9. Punctuation while composing opens backtick leader or commits best shown text + punctuation mark.
        if self.is_flypy_backtick_leader_key(k, ms) {
            self.punct_popup = Some(PunctPopup::Leader { ms });
            return self.handled();
        }
        let punct = if is_char {
            self.flypy_punct(k.ch, m, ms, ctrl_bs).or_else(|| {
                if ms {
                    self.ms_punct_of(k.ch, m, true).map(|c| Cow::Owned(c.to_string()))
                } else {
                    None
                }
            })
        } else {
            None
        };
        if let Some(p) = punct {
            let mut commit = self.shown().0;
            commit.push_str(&p);
            self.learn_flypy_commit();
            self.clear_all();
            return Ok(self.view(true, commit));
        }

        // Eat all other keys while composing so Windows `may_eat == true` never loses keys.
        self.handled()
    }

    pub(in crate::engine) fn flypy_nav_key(&mut self, k: Key) {
        if let Some(c) = &mut self.cands {
            Self::nav_cands(c, k);
        }
    }
}
