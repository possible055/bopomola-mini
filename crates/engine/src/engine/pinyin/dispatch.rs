use super::state::{Cand, Cover, PINYIN_MAX_LETTERS, PinyinState, utf16_len};
use crate::engine::zhuyin::{PunctPopup, ms_ctrl_punct_of, option_char};
use crate::engine::{
    Engine, EngineError, Key, KeyKind, MOD_CAPSLOCK, MOD_COMMAND, MOD_CONTROL, MOD_OPTION, MOD_SHIFT, Output, PAGE_SIZE,
};
use std::borrow::Cow;

impl Engine {
    /// What Enter / reset commits: the picked text and the raw letters.
    pub(in crate::engine) fn pinyin_raw_text(st: &PinyinState) -> String {
        format!("{}{}", st.picked, st.letters)
    }

    /// What a punctuation key commits before its mark: the picked text and the first sentence,
    /// or the raw letters when there is no sentence candidate.
    pub(in crate::engine) fn pinyin_best_text(st: &PinyinState) -> String {
        match st.cands.first() {
            Some(Cand { text, cover: Cover::Sentence(_), .. }) => format!("{}{text}", st.picked),
            _ => Self::pinyin_raw_text(st),
        }
    }

    /// The snapshot of the pinyin composition (`view` in `Layout::Pinyin`): `preedit` is the picked text followed
    /// by the raw letters, the cursor at its end; the active span is the letters (the picked text when there are none);
    /// the candidates are the page of the highlighted one, or the visible grid rows while expanded.
    pub(in crate::engine) fn pinyin_view(&self, handled: bool, commit: String) -> Output {
        let st = &self.pinyin;
        let mut preedit = format!("{}{}", st.picked, st.letters);
        let base_utf16 = utf16_len(&preedit);
        let (active_span_utf16_start, active_span_utf16_len) = if let Some(p) = &self.punct_popup {
            let suf = p.preedit_suffix();
            preedit.push_str(suf);
            (base_utf16, utf16_len(suf))
        } else if !st.letters.is_empty() {
            (utf16_len(&st.picked), utf16_len(&st.letters))
        } else {
            (0, base_utf16)
        };
        let cursor_utf16 = utf16_len(&preedit);
        let (candidates, selected, columns, first, total, vertical) = match &self.punct_popup {
            Some(PunctPopup::Leader { .. }) => (Vec::new(), None, 0, 0, 0, 0),
            Some(PunctPopup::Window { cands, .. }) => Self::cands_view(cands),
            None => {
                if st.cands.is_empty() {
                    (Vec::new(), None, 0, 0, 0, 0)
                } else {
                    let (first, shown) = st.visible();
                    let list = st.cands[first..first + shown].iter().map(|c| c.text.clone()).collect();
                    let columns = if st.grid_top.is_some() { PAGE_SIZE as u32 } else { 0 };
                    (list, Some(st.sel - first), columns, first as u32, st.cands.len() as u32, st.cand_vertical as u32)
                }
            }
        };
        Output {
            handled,
            commit,
            preedit,
            cursor_utf16,
            candidates,
            selected,
            columns,
            first,
            total,
            vertical,
            english_run_utf16_start: 0,
            english_run_utf16_len: 0,
            active_span_utf16_start,
            active_span_utf16_len,
            letters: false,
            full_width: self.full_width,
        }
    }

    /// Runs `f` on `self.pinyin` (taken out of the engine for the call so `f` may decode with `self`)
    /// and returns the snapshot `f` asks for: `(handled, commit)`.
    pub(in crate::engine) fn with_pinyin(
        &mut self,
        f: impl FnOnce(&mut Engine, &mut PinyinState) -> (bool, String),
    ) -> Output {
        let mut st = std::mem::take(&mut self.pinyin);
        let (handled, commit) = f(self, &mut st);
        self.pinyin = st;
        self.pinyin_view(handled, commit)
    }

    /// Re-decodes the active pinyin composition after a mid-composition setting change (`Engine::refresh`).
    pub(in crate::engine) fn pinyin_refresh_current(&mut self) {
        let mut st = std::mem::take(&mut self.pinyin);
        st.clear_cache();
        if st.letters.is_empty() {
            self.invalidate();
            self.path.clear();
            st.rerank_pool.clear();
            st.prefix_words.clear();
            st.cands.clear();
            st.sel = 0;
            st.grid_top = None;
            st.cand_vertical = false;
            st.cand_ms = false;
        } else {
            self.pinyin_refresh(&mut st);
        }
        self.pinyin = st;
    }

    /// `dispatch` in `Layout::Pinyin` (docs/spec/pinyin.md §3).
    pub(in crate::engine) fn dispatch_pinyin(&mut self, k: Key) -> Result<Output, EngineError> {
        if self.punct_popup.is_some() {
            return self.dispatch_punct_popup(k);
        }
        Ok(self.with_pinyin(
            |e, st| {
                if st.is_empty() { e.pinyin_empty_key(st, k) } else { e.pinyin_composing_key(st, k) }
            },
        ))
    }

    /// A key on an empty pinyin composition:
    /// - `key_scheme == 1` (or `ctrl_punct`) `Ctrl+<sym>` / `Ctrl+Shift+<sym>` (`MS_CTRL_PUNCT` / `MS_CTRL_SHIFT_PUNCT`) commit full-width punctuation;
    /// - `Option` / `Option+Shift` rule 1o commits its full-width character;
    /// - `a-z` without modifiers starts composing;
    /// - `flypy_punct` commits punctuation (`key_scheme == 0`: `, . ; /`, `` ` [ ] \ ' ``, `Shift+sym`, `Ctrl+\`; `key_scheme == 1`: `, . ; /`);
    /// - everything else (and every key in ASCII mode) passes through.
    pub(in crate::engine) fn pinyin_empty_key(&mut self, st: &mut PinyinState, k: Key) -> (bool, String) {
        let m = k.modifiers;
        let is_char = k.kind == KeyKind::Char;
        let ms = self.key_scheme == 1;

        if self.ascii {
            return (false, String::new());
        }

        // Key scheme 1 rule 1m: Ctrl+<symbol> and Ctrl+Shift+<symbol> full-width punctuation (`ctrl_punct_on`).
        if self.ctrl_punct_on(ms)
            && is_char
            && let Some(p) = ms_ctrl_punct_of(k.ch, m)
        {
            self.clear_left();
            return (true, p.to_string());
        }

        // Rule 1o: Option / Option+Shift full-width characters.
        if is_char
            && m & !MOD_SHIFT == MOD_OPTION
            && let Some(p) = option_char(k.ch, m & MOD_SHIFT != 0)
        {
            self.clear_left();
            return (true, p.to_string());
        }

        let ctrl_bs = !ms && is_char && k.ch == '\\' && m == MOD_CONTROL;
        // Rule 1: unsupported modifiers pass through.
        if m & (MOD_OPTION | MOD_COMMAND | MOD_CAPSLOCK) != 0 || (m & MOD_CONTROL != 0 && !ctrl_bs) {
            return (false, String::new());
        }

        if is_char && m == 0 && k.ch.is_ascii_lowercase() {
            st.base = self.left.clone();
            st.base_full = if self.left_full.is_empty() { self.left.clone() } else { self.left_full.clone() };
            st.letters.push(k.ch);
            self.pinyin_refresh(st);
            return (true, String::new());
        }

        if self.is_flypy_backtick_leader_key(k, ms) {
            self.punct_popup = Some(PunctPopup::Leader { ms });
            return (true, String::new());
        }

        if is_char && let Some(p) = self.flypy_punct(k.ch, m, ms, ctrl_bs) {
            self.clear_left();
            return (true, p.into_owned());
        }

        (false, String::new())
    }

    /// A key while composing in `Layout::Pinyin` (parity with `dispatch_flypy` and Windows IMM32 `may_eat`).
    pub(in crate::engine) fn pinyin_composing_key(&mut self, st: &mut PinyinState, k: Key) -> (bool, String) {
        let m = k.modifiers;
        let is_char = k.kind == KeyKind::Char;
        let is_keypad = k.kind == KeyKind::Keypad;
        // While a candidate window is open, keep the key scheme it opened with through the window-closing key (shanjie.h).
        let ms = if st.cands.is_empty() { self.key_scheme == 1 } else { st.cand_ms };
        let eaten = (true, String::new());

        // PageUp / PageDown work only when a vertical candidate window is open without modifiers.
        if matches!(k.kind, KeyKind::PageUp | KeyKind::PageDown) {
            if !(m == 0 && st.cand_vertical && !st.cands.is_empty()) {
                return (false, String::new());
            }
            st.turn_page(k.kind == KeyKind::PageDown);
            return eaten;
        }

        // Key scheme 1 rule 1m: Ctrl+<symbol> and Ctrl+Shift+<symbol> commit best sentence + full-width mark (`ctrl_punct_on`).
        if self.ctrl_punct_on(ms)
            && is_char
            && !self.ascii
            && let Some(p) = ms_ctrl_punct_of(k.ch, m)
        {
            let mut text = Self::pinyin_best_text(st);
            text.push(p);
            self.pinyin_learn_commit(st);
            self.pinyin_done(st);
            return (true, text);
        }

        // Option (with or without Shift) on a key of rule 1o's table is eaten while composing.
        if is_char && m & !MOD_SHIFT == MOD_OPTION && option_char(k.ch, m & MOD_SHIFT != 0).is_some() {
            return eaten;
        }

        if self.key_scheme == 0 && !ms && k.kind == KeyKind::Backspace && m == MOD_OPTION {
            self.pinyin_delete_previous_word(st);
            return eaten;
        }

        let ctrl_bs = !ms && is_char && k.ch == '\\' && m == MOD_CONTROL;
        // Rule 1: Option, Command, Caps Lock or Control (except Mac Ctrl+\) pass through and change nothing.
        if m & (MOD_OPTION | MOD_COMMAND | MOD_CAPSLOCK) != 0 || (m & MOD_CONTROL != 0 && !ctrl_bs) {
            return (false, String::new());
        }

        // ASCII state: a printable character commits the picked text and raw letters, then passes through.
        if self.ascii && is_char && m == 0 && ('!'..='~').contains(&k.ch) {
            let text = Self::pinyin_raw_text(st);
            self.pinyin_learn_commit(st);
            self.pinyin_done(st);
            return (false, text);
        }
        // NUMPAD-1: in ASCII state, unmodified keypad key commits raw letters + char atomically (`handled = true`
        // so Windows IMM32 never drops a claimed key).
        if self.ascii && is_keypad && m == 0 {
            let mut text = Self::pinyin_raw_text(st);
            text.push(k.ch);
            self.pinyin_learn_commit(st);
            self.pinyin_done(st);
            return (true, text);
        }
        // NUMPAD-1: outside ASCII state, unmodified keypad `1`-`9` picks candidate on current page when candidates
        // exist (or commits best Chinese + literal char when candidate list is empty); other keypad chars commit
        // best Chinese + literal char atomically.
        if is_keypad && m == 0 {
            if ('1'..='9').contains(&k.ch) && !st.cands.is_empty() {
                let i = st.sel / PAGE_SIZE * PAGE_SIZE + (k.ch as usize - '1' as usize);
                return self.pinyin_pick(st, i).unwrap_or(eaten);
            }
            let mut text = Self::pinyin_best_text(st);
            text.push(k.ch);
            self.pinyin_learn_commit(st);
            self.pinyin_done(st);
            return (true, text);
        }
        if is_keypad {
            return eaten;
        }

        // Precedence while composing (BOTH key_scheme == 0 and key_scheme == 1):
        // unshifted a-z, `'`, 1-9, `-`, `=` are handled BEFORE punctuation tables.
        if is_char && m == 0 {
            match k.ch {
                'a'..='z' | '\'' => {
                    let sep = k.ch == '\'';
                    if st.letters.len() >= PINYIN_MAX_LETTERS
                        || (sep && (st.letters.is_empty() || st.letters.ends_with('\'')))
                    {
                        return eaten;
                    }
                    st.letters.push(k.ch);
                    self.pinyin_refresh(st);
                    return eaten;
                }
                '1'..='9' => {
                    let i = st.sel / PAGE_SIZE * PAGE_SIZE + (k.ch as usize - '1' as usize);
                    return self.pinyin_pick(st, i).unwrap_or(eaten);
                }
                '-' | '=' => {
                    st.turn_page(k.ch == '=');
                    return eaten;
                }
                ']' if st.grid_top.is_some() => {
                    st.turn_page(true);
                    return eaten;
                }
                ']' if st.expand(self.ascii) => return eaten,
                '[' if st.grid_top.take().is_some() => return eaten,
                _ => {}
            }
        }

        // Remaining punctuation: `flypy_punct` (both schemes), plus `ms_punct_of` in scheme 1 so Windows IMM32
        // never drops a claimed key (`Shift+sym`, plain `[ ] \`) while composing; plain `` ` `` opens the backtick leader.
        if self.is_flypy_backtick_leader_key(k, ms) {
            self.punct_popup = Some(PunctPopup::Leader { ms });
            return eaten;
        }
        if is_char && !self.ascii {
            let mark = self
                .flypy_punct(k.ch, m, ms, ctrl_bs)
                .or_else(|| if ms { self.ms_punct_of(k.ch, m, true).map(|c| Cow::Owned(c.to_string())) } else { None });
            if let Some(p) = mark {
                let mut text = Self::pinyin_best_text(st);
                text.push_str(&p);
                self.pinyin_learn_commit(st);
                self.pinyin_done(st);
                return (true, text);
            }
        }

        match k.kind {
            // Other character keys (e.g. Shift+letter, unmapped symbols): eaten.
            KeyKind::Char => eaten,
            KeyKind::Space if m == 0 => match self.pinyin_pick(st, st.sel) {
                Some(r) => r,
                None => {
                    // Empty candidate list: commit picked prefix if no raw letters remain; otherwise eat
                    // (`handled == true`, never passing through while composing so Windows IMM32 never loses the key).
                    if st.letters.is_empty() && !st.picked.is_empty() {
                        let text = std::mem::take(&mut st.picked);
                        self.pinyin_learn_commit(st);
                        self.pinyin_done(st);
                        (true, text)
                    } else {
                        eaten
                    }
                }
            },
            KeyKind::Enter if m == 0 => {
                let text = Self::pinyin_raw_text(st);
                self.pinyin_learn_commit(st);
                self.pinyin_done(st);
                (true, text)
            }
            KeyKind::Backspace if m == 0 => {
                if st.letters.pop().is_some() {
                    if st.is_empty() {
                        self.pinyin_done(st);
                    } else {
                        self.pinyin_refresh(st);
                    }
                } else {
                    st.picked.pop();
                    self.pinyin_after_picked_delete(st);
                }
                eaten
            }
            KeyKind::Esc => {
                if st.grid_top.take().is_none() {
                    self.pinyin_done(st);
                }
                eaten
            }
            KeyKind::Up if m == 0 && st.grid_top.is_some() => {
                if st.sel < PAGE_SIZE {
                    st.grid_top = None;
                } else {
                    st.select(st.sel - PAGE_SIZE);
                }
                eaten
            }
            KeyKind::Down if m == 0 && st.grid_top.is_some() => {
                let last = st.cands.len() - 1;
                if st.sel / PAGE_SIZE < last / PAGE_SIZE {
                    st.select((st.sel + PAGE_SIZE).min(last));
                }
                eaten
            }
            KeyKind::Down if m == 0 && st.expand(self.ascii) => eaten,
            KeyKind::Left | KeyKind::Up if m == 0 => {
                st.select(st.sel.saturating_sub(1));
                eaten
            }
            KeyKind::Right | KeyKind::Down if m == 0 => {
                if st.sel + 1 < st.cands.len() {
                    st.select(st.sel + 1);
                }
                eaten
            }
            // Shift+Enter, Shift+Space, Delete, Home, End, Tab and the rest: eaten.
            _ => eaten,
        }
    }

    pub(in crate::engine) fn pinyin_delete_previous_word(&mut self, st: &mut PinyinState) {
        if st.letters.is_empty() {
            st.picked.truncate(st.picked_word_starts.last().copied().unwrap_or(0));
            self.pinyin_after_picked_delete(st);
            return;
        }

        let letters = st.letters.trim_end_matches('\'');
        let keep = match st.rerank_pool.first().and_then(|(_, data)| data.last_word_bytes()) {
            Some((_, end)) if end < letters.len() => end,
            Some((start, _)) => start,
            None => letters.rfind('\'').unwrap_or(0),
        };
        st.letters.truncate(letters[..keep].trim_end_matches('\'').len());
        if st.is_empty() {
            self.pinyin_done(st);
        } else {
            self.pinyin_refresh(st);
        }
    }

    pub(in crate::engine) fn pinyin_after_picked_delete(&mut self, st: &mut PinyinState) {
        st.picked_word_starts.retain(|&start| start < st.picked.len());
        let kept = st.picked.chars().count();
        st.pending.retain(|s| s.picked_end <= kept);
        if st.picked.is_empty() {
            self.pinyin_done(st);
        } else {
            st.clear_cache();
            let ctx = format!("{}{}", st.base, st.picked);
            self.set_left_context(&ctx);
            self.left_fresh = false;
            self.invalidate();
            self.path.clear();
        }
    }
}
