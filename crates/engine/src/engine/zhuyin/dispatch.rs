use super::punctuation::{
    ms_backtick_of, ms_ctrl_punct_of, option_char, PLAIN_PUNCT, PLAIN_PUNCT_1, SHIFT_PUNCT, SHIFT_PUNCT_1,
};
use super::space::is_pref_space_unit;
use crate::engine::composition::{Pred, EN_WORD_KEY};
use crate::engine::{
    Engine, EngineError, Key, KeyKind, Output, Revert, ABBR_MAX_UNITS, ENGLISH_RUN_MAX, MOD_CAPSLOCK, MOD_COMMAND,
    MOD_CONTROL, MOD_OPTION, MOD_SHIFT,
};
use crate::language::layout::TONE_MARKS;
use crate::learn::{english_of, PUNCT_PREFIX};

impl Engine {
    pub(in crate::engine) fn dispatch_key(&mut self, k: Key) -> Result<Output, EngineError> {
        let m = k.modifiers;
        let is_char = k.kind == KeyKind::Char;
        let is_keypad = k.kind == KeyKind::Keypad;
        // The key scheme in force for this key (docs/spec/keys-and-composition.md §4.1.1): the scheme the open window opened with, else the current setting. Read once, here:
        // a window that closes under rule 8 and lets the key go on does not change it, and a setting changed with a window open does not reach the rows until it closes.
        let ms = self.cands.as_ref().map_or(self.key_scheme == 1, |c| c.ms);
        // docs/spec/macos-shell.md §8.6.2: Page Up / Down mean something only in an open vertical window, without
        // modifiers; anywhere else the key changes nothing (not even the prediction row) and is not handled.
        if matches!(k.kind, KeyKind::PageUp | KeyKind::PageDown)
            && !(m == 0 && self.cands.as_ref().is_some_and(|c| c.vertical))
        {
            return self.passthrough(String::new());
        }
        // docs/spec/prediction.md §4.4: ⌘⌫ while the prediction row is entered forgets the selected item (before rule 1).
        if let (KeyKind::Backspace, true, Some(sel)) = (k.kind, m & MOD_COMMAND != 0, self.pred_sel) {
            if self.pred[sel].key == EN_WORD_KEY {
                return self.handled(); // an English completion is no record: nothing to forget
            }
            let Pred { word, reading, .. } = &self.pred[sel];
            let (word, reading) = (word.clone(), reading.clone());
            self.note_forgot(&reading);
            self.forget_entry(&reading, &word);
            // The free segments decode without the forgotten record; unlike the candidate window's ⌘⌫ no frozen word
            // is freed (docs/spec/keys-and-composition.md §6.6).
            self.refresh()?;
            self.cap_freeze()?; // before the row is built from the decode
            self.recompute_pred();
            if !self.pred.is_empty() {
                self.pred_sel = Some(self.pred.iter().position(|p| p.word == word).unwrap_or(0));
            }
            return self.handled();
        }
        // docs/spec/learning.md §9.1: ⌘⌫ with candidates open forgets the highlighted word (before rule 1 passes ⌘ keys on).
        if k.kind == KeyKind::Backspace && m & MOD_COMMAND != 0 && self.cands.is_some() {
            self.forget_highlighted()?;
            return self.handled();
        }
        let ctrl_bs = !ms && is_char && k.ch == '\\' && m == MOD_CONTROL;
        // Key scheme 1, rule 1m (docs/spec/keys-and-composition.md §4.1.1, step 3): the 6 measured Microsoft Bopomofo
        // `Ctrl+<symbol>` keys and 5 measured `Ctrl+Shift+<symbol>` keys put a full-width mark into the composition,
        // an exception to rule 1 (any unfinished syllable goes, including `drun_is_s1()`, and an open window closes);
        // `Ctrl+\` and all other `Ctrl+<key>` / `Ctrl+Shift+<key>` pass through.
        // Not with an English run or digit-showing `drun` open, nor in the ASCII state: those pass on as rule 1 says.
        // Key scheme 0 with `ctrl_punct` (docs/spec/keys-and-composition.md §4.1.1) takes the same keys here; `Ctrl+\` stays its rule 2.
        if (ms || self.ctrl_punct)
            && is_char
            && self.run.is_empty()
            && (self.drun.is_none() || self.drun_is_s1())
            && !self.ascii
        {
            if let Some(p) = ms_ctrl_punct_of(k.ch, m) {
                self.drun = None;
                self.clear_pred();
                return self.insert_punct(p);
            }
        }
        // 1o (docs/spec/keys-and-composition.md §4.1, step 3, before rule 1): Option, or Option+Shift, with a key of the main block, outside the ASCII state. Apple's
        // Zhuyin (measured 2026-11-20): the full-width character goes into the composition as rule 2 puts a mark in; behind an unfinished syllable the key does
        // nothing. Here it is also eaten with a window open, the prediction row entered, or an English run or digit run open (not measured). Eaten: handled, and
        // every later output is what it would be without the key (`eaten`, `mark_noop`; the row, the Up run and all else are left as rule 1 leaves them).
        if !self.ascii && is_char && m & !MOD_SHIFT == MOD_OPTION {
            if let Some(p) = option_char(k.ch, m & MOD_SHIFT != 0) {
                if self.pend.iter().any(Option::is_some)
                    || !self.pend_prev.is_empty()
                    || self.backtick_leader
                    || self.cands.is_some()
                    || self.pred_sel.is_some()
                    || !self.run.is_empty()
                    || self.drun.is_some()
                {
                    self.eaten = true;
                    self.mark_noop();
                    return self.handled();
                }
                self.up_run = None;
                self.clear_pred(); // as rule 2: the row goes, `insert_token` says when it is computed again
                return self.insert_punct(p);
            }
        }
        // Rule 1w: keep the App from independently deleting the marked text while the engine still owns it.
        if self.key_scheme == 0 && !ms && k.kind == KeyKind::Backspace && m == MOD_OPTION && !self.composition_empty() {
            return self.delete_previous_word();
        }
        // 1: pass through, no state change.
        if m & (MOD_OPTION | MOD_COMMAND | MOD_CAPSLOCK) != 0 || (m & MOD_CONTROL != 0 && !ctrl_bs) {
            return self.passthrough(String::new());
        }
        // Rule 16u: any other key that gets past rules 1 and 5q ends a run of Up presses (the ones above that change the composition, ⌘⌫ and rule 1m's Ctrl+<symbol> keys,
        // fail `UpRun`'s check instead).
        if k.kind != KeyKind::Up {
            self.up_run = None;
        }
        // docs/spec/keys-and-composition.md §9.3: in the ASCII state, where it is available (`ascii_on`), a printable ASCII character
        // closes an open window or row without choosing (so `1` is a character, never a pick) and then either goes on the English run as
        // typed (the characters `english_of` accepts: no lower case, no tone key, no revert or split) or, being any other character,
        // settles the open run as a token and goes in as its own half-width punctuation unit, so every English token keeps `english_of`'s
        // invariants.
        // Space with an open run settles the run as a token and types a half-width space unit; with no run open, right after a token unit
        // (English token, space unit, digit token, or a half-width mark of this branch), it types a space unit as rule 16a does after an English token.
        if self.ascii
            && k.kind == KeyKind::Space
            && m == 0
            && self.ascii_on()
            && self.cands.is_none()
            && self.pred_sel.is_none()
            && self.drun.is_none()
            && (!self.run.is_empty() || (self.cursor > 0 && self.is_ascii_token(self.cursor - 1)))
        {
            // docs/spec/keys-and-composition.md §4.1.4: commit mode at the end commits; compose mode types the same space unit as below.
            if let Some(r) = if self.run.is_empty() { self.pref_space_key() } else { self.pref_space_after_run() } {
                return r;
            }
            let sent = if self.run.is_empty() { String::new() } else { self.end_run()? };
            self.clear_pred();
            self.pred_dirty = true;
            let mut o = self.insert_token(format!("{PUNCT_PREFIX} "), Some(" ".to_string()), None)?;
            o.commit.insert_str(0, &sent);
            return Ok(o);
        }
        if self.ascii && is_char && m == 0 && ('!'..='~').contains(&k.ch) && self.ascii_on() {
            self.cands = None;
            self.clear_pred();
            let opened = self.run.is_empty();
            if opened {
                self.run = std::mem::take(&mut self.typed);
                self.run_ascii = !self.run.is_empty();
                self.clear_pend();
            }
            if !(k.ch.is_ascii_alphanumeric() || ",.;/-".contains(k.ch)) {
                let sent = if self.run.is_empty() { String::new() } else { self.end_run()? };
                let p = k.ch;
                let mut o = self.insert_token(format!("{PUNCT_PREFIX}{p}"), Some(p.to_string()), None)?;
                o.commit.insert_str(0, &sent);
                return Ok(o);
            }
            let full = self.run.len() == ENGLISH_RUN_MAX;
            let commit = self.run_push(k.ch)?;
            if (opened || full) && self.cursor < self.syls.len() {
                self.refresh()?; // a run opened in front of units: they decode apart from it (docs/spec/english-mixed.md §4.7), as `start_run` does; so does the 33rd character's
            }
            return Ok(self.view(true, commit));
        }
        // NUMPAD-1: keypad keys in ASCII state with an active composition mirror the ASCII branch above;
        // Shift+Keypad is a no-op while composing/window open and passes through when empty.
        if self.ascii && is_keypad && self.ascii_on() {
            if m == 0 && !self.composition_empty() {
                self.cands = None;
                self.clear_pred();
                let opened = self.run.is_empty();
                if opened {
                    self.run = std::mem::take(&mut self.typed);
                    self.run_ascii = !self.run.is_empty();
                    self.clear_pend();
                }
                if !matches!(k.ch, '0'..='9' | '.' | '/' | '-') {
                    let sent = if self.run.is_empty() { String::new() } else { self.end_run()? };
                    let p = k.ch;
                    let mut o = self.insert_token(format!("{PUNCT_PREFIX}{p}"), Some(p.to_string()), None)?;
                    o.commit.insert_str(0, &sent);
                    return Ok(o);
                }
                let full = self.run.len() == ENGLISH_RUN_MAX;
                let commit = self.run_push(k.ch)?;
                if (opened || full) && self.cursor < self.syls.len() {
                    self.refresh()?;
                }
                return Ok(self.view(true, commit));
            }
            if m == MOD_SHIFT {
                if self.cands.is_some() || !self.composition_empty() {
                    self.mark_noop();
                    return self.handled();
                }
                return self.passthrough(String::new());
            }
        }
        // docs/spec/keys-and-composition.md §4.1.4: a Space that leaves the entered row goes on under the original rules.
        let row_space = self.pred_sel.is_some() && k.kind == KeyKind::Space;
        // docs/spec/prediction.md §4.2: the entered prediction row, between rules 1 and 2. Any other key leaves it and goes on.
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
                // docs/spec/macos-shell.md §8.6.4: in the vertical row Up / Down move like Left / Right, stopping at both ends.
                (KeyKind::Up, _) if self.cand_vertical => self.pred_sel = Some(sel.saturating_sub(1)),
                (KeyKind::Down, _) if self.cand_vertical => self.pred_sel = Some((sel + 1).min(len - 1)),
                (KeyKind::Tab, _) if m & MOD_SHIFT == 0 => self.pred_sel = Some((sel + 1).min(len - 1)),
                (KeyKind::Tab, _) | (KeyKind::Esc, _) => self.pred_sel = None,
                (KeyKind::Enter, _) => return self.choose_pred(sel),
                _ => self.pred_sel = None,
            }
            if matches!(k.kind, KeyKind::Left | KeyKind::Right | KeyKind::Tab | KeyKind::Esc)
                || (self.cand_vertical && matches!(k.kind, KeyKind::Up | KeyKind::Down))
            {
                return self.handled();
            }
            // NUMPAD-1: non-digit keypad key exiting a post-commit (empty composition) entered prediction row must
            // return `handled = true` and clear the stale row so Windows IMM32 never drops a claimed key.
            if is_keypad && self.composition_empty() {
                self.clear_pred();
                return self.handled();
            }
        }
        // docs/spec/prediction.md §12.4 (catch-up point 1): every path from here on reads the row (`old`) or gives it back, so an owed row is computed first,
        // with the state the previous key left. The paths above return before this line and leave the owed row as it is (docs/spec/prediction.md §12.3).
        self.catch_up_pred();
        // Every other change clears the row; the rules below that recompute or keep it say so.
        let old = std::mem::take(&mut self.pred);
        let was_chain = std::mem::take(&mut self.pred_chain);
        if k.kind == KeyKind::Tab && m == 0 && !old.is_empty() && self.cands.is_none() {
            self.pred = old;
            self.pred_sel = Some(0);
            self.pred_chain = was_chain;
            return self.handled();
        }
        // NUMPAD-1: Shift+Keypad preserves passive prediction row and open runs while composing, and passes through when empty.
        if is_keypad && m != 0 {
            if self.cands.is_some() || !self.composition_empty() {
                self.nothing(old);
                return self.handled();
            }
            return self.passthrough(String::new());
        }
        // NUMPAD-1: unmodified keypad key while a digit run or English run is open settles/extends the run cleanly.
        if is_keypad && self.drun.is_some() {
            let (sent, _) = self.digit_end(true)?;
            let p = k.ch;
            if !self.syls.is_empty() || !sent.is_empty() {
                let mut o = self.insert_punct(p)?;
                o.commit.insert_str(0, &sent);
                return Ok(o);
            }
            self.clear_pend();
            self.clear_left();
            return Ok(self.view(true, p.to_string()));
        }
        if is_keypad && !self.run.is_empty() {
            if matches!(k.ch, '0'..='9' | '.' | '/' | '-') {
                let full = self.run.len() == ENGLISH_RUN_MAX;
                let commit = self.run_push(k.ch)?;
                self.pred_dirty = true;
                if full && self.cursor < self.syls.len() {
                    self.refresh()?;
                }
                return Ok(self.view(true, commit));
            }
            let sent = self.end_run()?;
            let mut o = self.insert_punct(k.ch)?;
            o.commit.insert_str(0, &sent);
            return Ok(o);
        }
        // docs/spec/english-mixed.md §7.4: an open run of digit-alphabet keys sees the key before anything else (the entered row and the Tab
        // that enters it came first; a window cannot be open while a run is).
        if self.drun.is_some() {
            return self.digit_run_key(k);
        }
        // docs/spec/english-mixed.md §4.1: an open English run sees the key before anything else.
        if !self.run.is_empty() {
            // docs/spec/keys-and-composition.md §4.1.4: the Space that left the entered row ends the run under the original rules too.
            self.space_hold = row_space;
            let r = self.run_key(k, old);
            self.space_hold = false;
            return r;
        }
        if self.backtick_leader {
            debug_assert!(self.key_scheme == 1 && self.cands.is_none() && !self.ascii);
            match k.kind {
                KeyKind::Esc | KeyKind::Backspace => {
                    self.backtick_leader = false;
                    return self.handled();
                }
                KeyKind::Enter => {
                    let first = self.insert_punct('`')?.commit;
                    let rest = self.take_commit();
                    return Ok(self.view(true, first + &rest));
                }
                KeyKind::Char => {
                    if let Some(p) = ms_backtick_of(k.ch, m) {
                        return self.insert_punct(p);
                    }
                }
                _ => {}
            }
            self.nothing(old);
            return self.handled();
        }
        if ms {
            // Key scheme 1, rule 2b (docs/spec/keys-and-composition.md §4.1.1): plain backtick (`` ` ``) outside ASCII
            // mode opens the backtick leader (dropping any unfinished syllable in S1; eaten no-op in S3).
            if !self.ascii && is_char && m == 0 && k.ch == '`' {
                if self.cands.is_some() {
                    self.mark_noop();
                    return self.handled();
                }
                self.clear_pend();
                self.backtick_leader = true;
                return self.handled();
            }
            // Key scheme 1, rule 2m (docs/spec/keys-and-composition.md §4.1.1, step 7): all 21 Shift+<symbol> keys and
            // 5 plain non-Zhuyin/non-tone symbol keys (`[ ] \ ' =`) produce half-width ASCII (half_punct_of and Mac rule 2 do not run).
            // With a window open they are eaten (K24a). Nothing composed: passed on (K8). Only an unfinished syllable: it
            // goes and the character is committed, never passed on (K9; IMM32 drops a claimed-then-passed key,
            // docs/spec/windows-tip.md §5.4). Otherwise the character becomes a half-width unit at the cursor (K10, K9a).
            if let Some(c) = self.ms_punct_of(k.ch, m, is_char) {
                if self.cands.is_some() {
                    self.mark_noop();
                    return self.handled();
                }
                if !self.syls.is_empty() {
                    return self.insert_punct(c);
                }
                if self.pend.iter().any(Option::is_some) {
                    self.clear_pend();
                    self.clear_left(); // the app's text changes under the cursor, as at a rule 22 pass-through
                    return Ok(self.view(true, c.to_string()));
                }
                self.clear_left();
                return self.passthrough(String::new());
            }
        } else {
            // Partial half-width punctuation (`set_half_punct`): before Mac rule 2 (`punct_of`).
            if let Some(p) = self.half_punct_of(k.ch, m, is_char) {
                return self.insert_half_punct(p);
            }
            // 2: punctuation.
            let punct = if ctrl_bs {
                Some('、')
            } else if is_char && m == MOD_SHIFT {
                self.punct_of(&SHIFT_PUNCT_1, &SHIFT_PUNCT, k.ch)
            } else if is_char && m == 0 && !self.is_zhuyin_or_tone(k.ch) {
                self.punct_of(&PLAIN_PUNCT_1, &PLAIN_PUNCT, k.ch)
            } else {
                None
            };
            if let Some(p) = punct {
                // docs/spec/keys-and-composition.md §8.2: into the composition at the cursor, not committed. Anything unfinished is dropped.
                return self.insert_punct(p);
            }
        }
        let plain = m == 0;
        // Key scheme 1, K3, K3a and K7 (before step 8, with no window open; with one, K24 eats the key in `candidate_key_ms`): Shift+letter. Only an unfinished
        // syllable: it goes and the upper-case letter is committed (K3). Otherwise the letter becomes a half-width unit at the cursor (K3a after the unfinished
        // syllable went, K7). Nothing composed: the rules below (rule 22, or an English run).
        if ms && is_char && m == MOD_SHIFT && k.ch.is_ascii_alphabetic() && self.cands.is_none() {
            let upper = k.ch.to_ascii_uppercase();
            if !self.syls.is_empty() {
                return self.insert_punct(upper);
            }
            if self.pend.iter().any(Option::is_some) {
                self.clear_pend();
                self.clear_left();
                return Ok(self.view(true, upper.to_string()));
            }
        }
        // docs/spec/english-mixed.md §4.1: Shift+letter starts an English run (the letter in upper case, from the keycap and Shift).
        if is_char && m == MOD_SHIFT && k.ch.is_ascii_alphabetic() && self.shadow_on() {
            return self.start_run(k.ch.to_ascii_uppercase());
        }
        let zy = if is_char && plain { self.layout.symbol_of(k.ch) } else { None };
        // NUMPAD-1: under key scheme 1 (`c.ms`), non-digit keypad keys (`0`, `.`, `+`, `-`, `*`, `/`, `=`) are eaten
        // while a candidate window is open (matching `ms_punct_of`), regardless of `c.vertical`.
        if is_keypad && !('1'..='9').contains(&k.ch) && self.cands.as_ref().is_some_and(|c| c.ms) {
            self.mark_noop();
            return self.handled();
        }
        // 3-8: candidates open.
        if self.cands.is_some() && self.candidate_key(k)? {
            return self.chosen();
        }
        // NUMPAD-1: remaining unmodified keypad keys (no open window, or window just closed under scheme 0).
        if is_keypad {
            let p = k.ch;
            if !self.syls.is_empty() {
                return self.insert_punct(p);
            }
            if self.pend.iter().any(Option::is_some) || !self.pend_prev.is_empty() {
                self.clear_pend();
                self.clear_left();
                return Ok(self.view(true, p.to_string()));
            }
            self.clear_left();
            return self.passthrough(String::new());
        }
        // docs/spec/english-mixed.md §7.4: a digit-alphabet key with nothing unfinished opens a run.
        if let Some(o) = self.digit_start(k)? {
            return Ok(o);
        }
        let tone = match k.kind {
            KeyKind::Space => Some(0),
            KeyKind::Char if plain => self.layout.tone_of(k.ch),
            _ => None,
        };
        let has_pending = self.pend.iter().any(Option::is_some);
        if has_pending {
            // 9-13
            if let Some((col, sym)) = zy {
                // docs/spec/english-mixed.md §3.2: a key over a symbol of its column (a), or in a column before one that is filled (b), is English.
                if self.shadow_on() {
                    let occupied = self.pend[col].is_some();
                    let later = self.pend[col + 1..].iter().any(Option::is_some);
                    if occupied && self.english_overwrite {
                        return self.revert_keys(Revert::Overwrite, k.ch);
                    }
                    if !occupied && later && self.english_key_order && !self.english_reversal_guard {
                        return self.revert_keys(Revert::Order, k.ch);
                    }
                }
                // docs/spec/prediction.md §6: a symbol whose column does not strictly advance opens a new unit; at the cap with
                // two or more units, such a key is eaten without changing the composition or row.
                if self.abbr_composer() && self.pend[col..].iter().any(Option::is_some) {
                    let units = self.pend_prev.len() + 1;
                    if units < ABBR_MAX_UNITS && self.syls.len() + units < self.unit_cap() {
                        self.pend_tone = None;
                        self.pend_prev.push(std::mem::take(&mut self.pend));
                    } else if !self.pend_prev.is_empty() {
                        self.nothing(old);
                        return self.handled();
                    }
                }
                self.late_keep(col, k.ch);
                self.pend_tone = None;
                if self.shadow_on() {
                    // docs/spec/english-mixed.md §16.1: what the closing key's comparison counts.
                    let later = self.pend[col + 1..].iter().any(Option::is_some);
                    self.pend_dup += u32::from(self.shadow_key[col].is_some_and(|(key, _)| key == k.ch));
                    self.pend_rev |=
                        self.pend[col].is_none() && later && self.english_key_order && self.english_reversal_guard;
                }
                self.shadow_push(k.ch, col);
                self.pend[col] = Some(sym);
                self.pred_dirty = true;
            } else if let Some(t) = tone {
                if self.pend_prev.is_empty() {
                    if t == 0 && plain && self.space_behavior != 0 && !row_space && !self.space_hold {
                        return self.finish_syllable_then_pref_space(old); // docs/spec/keys-and-composition.md §4.1.4
                    }
                    return self.finish_syllable(t, old, true);
                }
                self.nothing(old); // two or more units: tone and space do nothing (docs/spec/prediction.md §6)
            } else if k.kind == KeyKind::Backspace {
                if self.pend_tone.take().is_some() {
                    self.pred_dirty = true;
                    return self.handled();
                }
                // docs/spec/english-mixed.md §17: with the raw keys shown, Backspace takes the last key shown; what is left is the Zhuyin
                // replay of the other keys, as if only they had been typed (columns, shadow, record and the §16.1 counts).
                if self.raw_preedit_shown() && self.pend_prev.is_empty() {
                    let mut keys = self.typed.clone();
                    keys.pop();
                    if let Some(r) = self.replay(&keys).filter(|r| r.done.is_empty()) {
                        (self.pend, self.shadow_key, self.typed, self.pend_dup, self.pend_rev) =
                            (r.pend, r.shadow, r.typed, r.dup, r.rev);
                        if self.pend.iter().all(Option::is_none) {
                            self.clear_shadow(); // the syllable is gone
                        }
                        self.pred_dirty = true;
                        return self.handled();
                    }
                }
                // Row 11: the last symbol in display order (final, then medial, then initial), as Apple Zhuyin and
                // McBopomofo do (measured 2026-10-06: ㄉㄨㄟ, ㄅ replaces ㄉ, then Backspace gives ㄅㄨ, then ㄅ).
                if let Some(col) = (0..3).rev().find(|&c| self.pend[c].is_some()) {
                    self.pend[col] = None;
                    self.shadow_key[col] = None; // docs/spec/english-mixed.md §3.1: the column's key goes with its symbol
                    self.typed = self.shadow_text(); // and the record forgets the replaced keys: Backspace is mending Zhuyin
                    (self.pend_dup, self.pend_rev) = (0, false); // docs/spec/english-mixed.md §16.1: and the counts with them
                }
                if self.pend.iter().all(Option::is_none) {
                    self.pend_prev.pop().into_iter().for_each(|u| self.pend = u); // an emptied unit goes
                    if self.pend.iter().all(Option::is_none) {
                        self.clear_shadow(); // the syllable is gone
                    }
                }
                self.pred_dirty = true;
            } else if k.kind == KeyKind::Esc {
                self.clear_pend();
            } else if k.kind == KeyKind::Enter {
                return self.commit_enter(m); // 12a, 12b (12m removed in BopoMola Mini)
            } else if k.kind == KeyKind::Down && self.pend_prev.is_empty() && self.pend_tone.is_none() {
                // docs/spec/prediction.md §5: one unfinished syllable has no lexicon candidates; the window lists the row
                // (an empty row opens nothing, so the key is ignored as before).
                self.open_with_rows(old);
            } else {
                self.nothing(old); // the key does nothing
            }
            return self.handled();
        }
        // 14
        if let Some((col, sym)) = zy {
            self.start_syllable(k.ch, col, sym);
            return self.handled();
        }
        if self.syls.is_empty() {
            // 22a: a tone key on an empty composition types its mark
            // (ˊ ˇ ˋ ˙) as Apple Zhuyin does, instead of passing the digit on. Unlike Apple, which
            // commits the mark at once, it goes into the composition like punctuation (s3d), so
            // Backspace can still take it back and Enter sends it with the sentence (user's choice).
            if let (KeyKind::Char, Some(t)) = (k.kind, tone) {
                let mark = TONE_MARKS[t];
                return self.insert_token(format!("{PUNCT_PREFIX}{mark}"), Some(mark.to_string()), None);
            }
            // docs/spec/semantic-rerank.md §5.2: the composition stays empty, and the app's text changes under the cursor.
            self.clear_left();
            return self.passthrough(String::new()); // 22
        }
        let n = self.syls.len();
        match k.kind {
            // docs/spec/keys-and-composition.md §4.1.4: the Space preference comes before rules 15 and 16a, and its commit at the end before rule 15m
            // (a space unit under key scheme 1 is rule 15m's own; a modified Space keeps the rules).
            KeyKind::Space
                if m == 0
                    && !row_space
                    && !self.space_hold
                    && (self.space_commits() || (self.space_behavior != 0 && !ms)) =>
            {
                return self.pref_space_key().unwrap_or_else(|| self.handled());
            }
            // docs/spec/english-mixed.md §5.4 (English mixing on): Space right after an English token or a space unit types a space.
            KeyKind::Space if self.cursor > 0 && self.breaks_with_space(self.cursor - 1) => {
                self.pred_dirty = true; // docs/spec/english-mixed.md §8: the row behind English reaches the space unit (empty without the table, as before)
                return self.insert_token(format!("{PUNCT_PREFIX} "), Some(" ".to_string()), None);
            }
            // Key scheme 1, K5: Space types a half-width space unit; only Down opens the window.
            KeyKind::Space if ms => return self.insert_punct(' '),
            // In front of one (cursor 0) Space opens nothing: the writings list opens with Down only.
            KeyKind::Space if self.cursor == 0 && self.breaks_with_space(0) => self.nothing(old),
            // Key scheme 1, rule 15d: Down opens the window anchored by cursor (`ms_down_anchor`) with the item shown over its span first.
            // Key scheme 0 with `candidate_forward` (docs/spec/keys-and-composition.md §6.1): Space and Down open that same window; the keys
            // inside it stay scheme 0's (`Cands::ms` is false).
            KeyKind::Down if ms => {
                self.open_candidates_with_anchor(Vec::new(), self.ms_down_anchor(), None);
                self.shown_first();
            }
            KeyKind::Space | KeyKind::Down if self.candidate_forward => {
                self.open_candidates_with_anchor(Vec::new(), self.ms_down_anchor(), None);
                self.shown_first();
            }
            KeyKind::Space | KeyKind::Down => {
                self.open_candidates_with_anchor(if was_chain { Vec::new() } else { old }, None, None)
            }
            // Key scheme 1, rule 16u: Up swaps the character before the cursor.
            KeyKind::Up if ms => return self.up_swap(old),
            KeyKind::Up => self.nothing(old),
            KeyKind::Char if tone.is_some() => {
                // Key scheme 1, K25: a tone key types its mark as a unit, as rule 22a does on an empty composition.
                if let (1, Some(t)) = (u8::from(ms), tone) {
                    return self.insert_punct(TONE_MARKS[t].chars().next().unwrap_or(' '));
                }
                self.nothing(old)
            }
            // Key scheme 1, K6: Tab and Shift+Tab do nothing.
            KeyKind::Tab if ms => self.nothing(old),
            KeyKind::Right | KeyKind::End if self.cursor == n => self.nothing(old), // nothing moves
            KeyKind::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyKind::Right => self.cursor = (self.cursor + 1).min(n),
            KeyKind::Home => self.cursor = 0,
            KeyKind::End => self.cursor = n,
            // docs/spec/english-mixed.md §5.3 (English mixing on): the unit before the cursor is an English token. It goes and its
            // text without the last letter becomes an English run there (a one-letter token just goes).
            KeyKind::Backspace
                if self.cursor > 0 && self.shadow_on() && english_of(&self.syls[self.cursor - 1]).is_some() =>
            {
                self.reopen_token(self.cursor - 1)?;
            }
            KeyKind::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                self.remove_syllable(self.cursor)?;
            }
            KeyKind::Delete if self.cursor < n => self.remove_syllable(self.cursor)?,
            KeyKind::Backspace | KeyKind::Delete => self.nothing(old),
            // Key scheme 1, K19: Shift+Enter sends the composition and the key is handled, so the app gets no line break.
            KeyKind::Enter if ms => {
                let commit = self.take_commit();
                return Ok(self.view(true, commit));
            }
            KeyKind::Enter => return self.commit_enter(m), // 19, 19a
            KeyKind::Esc => {
                // docs/spec/english-mixed.md §16.6: right after the token the comparison made at Space, Esc is the syllable those keys are today.
                if let Some((i, e, syl)) = self
                    .la_now
                    .take()
                    .filter(|(i, e, _)| self.syls.get(*i).and_then(|r| english_of(r)) == Some(e.as_str()))
                {
                    if self.cursor == i + 1 {
                        return self.auto_undo(i, e, syl);
                    }
                    // docs/spec/keys-and-composition.md §4.1.4: the preference put a space unit after the token in the same press (compose mode, or commit
                    // mode away from the end); Esc takes both back.
                    if self.cursor == i + 2
                        && self.space_behavior != 0
                        && self.syls.get(i + 1).is_some_and(|r| is_pref_space_unit(r))
                    {
                        self.cursor = i + 1;
                        self.remove_syllable(i + 1)?;
                        return self.auto_undo(i, e, syl);
                    }
                }
                self.clear_all()
            }
            _ => {
                let commit = self.take_commit(); // 21
                return self.passthrough(commit);
            }
        }
        self.handled()
    }
}
