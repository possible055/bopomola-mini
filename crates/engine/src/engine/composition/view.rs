use crate::engine::candidates::Cands;
use crate::engine::zhuyin::{DigitAlt, PunctPopup};
use crate::engine::{ENGLISH_RECORD_MAX, Engine, Layout, Output, PAGE_SIZE, WIN_EXPAND_COLS};
use crate::language::layout::{TONE_KEYS_STANDARD, TONE_MARKS};
use crate::lm::Lm;

impl Engine {
    /// The syllables of the composition (test and tool hook): what `finish_syllable` stored, or a choice rewrote.
    pub fn syllables(&self) -> &[String] {
        &self.syls
    }

    pub(in crate::engine) fn pending(&self) -> String {
        if self.backtick_leader || self.symbols_open() {
            return "`".to_string();
        }
        let mut s: String = self.pend_prev.iter().chain([&self.pend]).flatten().flatten().collect();
        if let Some(t) = self.pend_tone {
            s.push_str(TONE_MARKS[t]);
        }
        s
    }

    /// Measurement hook (not in the C ABI): the unfinished units in typing order, each one's symbols in initial, medial, final order;
    /// empty with nothing unfinished. Reads only.
    #[doc(hidden)]
    pub fn pending_units(&self) -> Vec<String> {
        self.pend_prev
            .iter()
            .chain([&self.pend])
            .map(|u| u.iter().flatten().collect::<String>())
            .filter(|u| !u.is_empty())
            .collect()
    }

    /// Measurement hook (not in the C ABI): hands `f` what `recompute_pred` queries with: the prediction index, the model and the
    /// profile's scoring. `None` without a model. Reads only; no second index is built.
    #[doc(hidden)]
    pub fn with_predict_parts<R>(
        &self,
        f: impl FnOnce(&crate::predict::Index, &Lm, crate::lm::Scoring) -> R,
    ) -> Option<R> {
        let st = self.lm.as_ref()?;
        Some(f(st.capped.predict_index(&st.lm), &st.lm, st.lm.scoring(self.profile)))
    }

    /// docs/spec/english-mixed.md §17: the unfinished syllable is shown as its raw keys. A full record may have dropped later keys, so it
    /// shows (and commits) the Zhuyin instead of that truncated string.
    pub(in crate::engine) fn raw_preedit_shown(&self) -> bool {
        self.english_raw_preedit
            && self.shadow_on()
            && !self.pend_plain
            && !self.typed.is_empty()
            && self.typed.len() < ENGLISH_RECORD_MAX
    }

    /// What sits at the cursor in `shown`: the open English run, the raw keys of the unfinished syllable (raw preedit), or its
    /// Zhuyin. `active_span` measures the unfinished part with this same string.
    pub(in crate::engine) fn unfinished(&self) -> String {
        if !self.run.is_empty() {
            self.run_shown().into_owned() // docs/spec/english-mixed.md §4.1: the English run sits at the cursor
        } else if self.raw_preedit_shown() {
            let mut raw = self.typed.clone();
            if let Some(tone) = self.pend_tone {
                raw.push(TONE_KEYS_STANDARD[tone - 1]);
            }
            raw
        } else {
            self.pending()
        }
    }

    /// The unfinished Zhuyin syllable(s), as displayed, in UTF-16 units. An English run is not a syllable, even when `pend` mirrors its suffix.
    /// Read-only; `(0, 0)` without unfinished Zhuyin. The browser's first-syllable rule uses this instead of guessing from raw letters.
    pub fn unfinished_span(&self) -> (u32, u32) {
        if self.pred_preview.is_some() || !self.run.is_empty() || self.pending().is_empty() {
            return (0, 0);
        }
        let len = self.unfinished().encode_utf16().count() as u32;
        let (_, cursor, _) = self.shown();
        (cursor.saturating_sub(len), len)
    }

    /// The composition as shown: the display text with the unfinished symbols at the cursor, the cursor after
    /// them in UTF-16 code units, and the open English run's (start, length) in UTF-16 code units (0, 0 without a run).
    pub(in crate::engine) fn shown(&self) -> (String, u32, (u32, u32)) {
        self.shown_as(&self.display)
    }

    /// `shown` with `display` as the decoded text.
    fn shown_as(&self, display: &str) -> (String, u32, (u32, u32)) {
        if let Some(preview) = &self.pred_preview {
            let p = &self.pred[preview.sel];
            let mut text = if self.layout == Layout::Flypy {
                self.flypy.confirmed_text()
            } else {
                let start = (0..p.start).map(|i| self.token_width(i)).sum();
                let mut prefix: String = display.chars().take(start).collect();
                if let Some(r) = &self.drun {
                    prefix.extend(&r.buf[..r.m]);
                }
                prefix
            };
            text.push_str(&p.word);
            let cursor = text.encode_utf16().count() as u32;
            return (text, cursor, (0, 0));
        }
        if self.layout == Layout::Flypy {
            let mut text = self.flypy.confirmed_text();
            let run_start = text.encode_utf16().count() as u32;
            let run = if !self.flypy.en_run.is_empty() {
                text.push_str(&self.flypy.en_run_shown());
                let end_utf16 = text.encode_utf16().count() as u32;
                (run_start, end_utf16 - run_start)
            } else {
                text.push_str(&self.flypy.preedit_unconfirmed);
                (0, 0)
            };
            if let Some(p) = &self.punct_popup {
                text.push_str(p.preedit_suffix());
            }
            let cursor_utf16 = text.encode_utf16().count() as u32;
            return (text, cursor_utf16, run);
        }
        let chars: Vec<char> = display.chars().collect();
        // Every path that sends what is shown (Enter, `reset(Commit)`, the token that reaches `MAX_SYLLABLES`) comes through here.
        let unfinished = self.unfinished();
        // A syllable shows as one char (lexicon invariant); a punctuation token as its fixed word,
        // which can be longer (⋯⋯, docs/spec/keys-and-composition.md §8.3). Clamped in case the invariant ever breaks.
        let at = (0..self.cursor).map(|i| self.token_width(i)).sum::<usize>().min(chars.len());
        let mut text: String = chars[..at].iter().collect();
        // docs/spec/english-mixed.md §7.1: the buffered keys that show as digits sit before the unfinished syllable (the tail, mirrored in `pend`).
        if let Some(r) = &self.drun {
            text.extend(&r.buf[..r.m]);
        }
        let run_start = text.encode_utf16().count() as u32;
        text.push_str(&unfinished);
        let cursor_utf16 = text.encode_utf16().count() as u32;
        let run = if self.run.is_empty() { (0, 0) } else { (run_start, cursor_utf16 - run_start) };
        text.extend(chars[at..].iter());
        (text, cursor_utf16, run)
    }

    /// docs/spec/windows-tip.md §3.10, §4.4: active word/span in `preedit` as `(start_utf16, len_utf16)`.
    pub(in crate::engine) fn active_span(
        &self,
        preedit: &str,
        cursor_utf16: u32,
        english_run: (u32, u32),
    ) -> (u32, u32) {
        if preedit.is_empty() {
            return (0, 0);
        }
        if let Some(preview) = &self.pred_preview {
            let len = self.pred[preview.sel].word.encode_utf16().count() as u32;
            return (cursor_utf16 - len, len);
        }
        if self.layout == Layout::Flypy {
            if let Some(p) = &self.punct_popup {
                let total_utf16 = preedit.encode_utf16().count() as u32;
                let suf_utf16 = p.preedit_suffix().encode_utf16().count() as u32;
                return (total_utf16.saturating_sub(suf_utf16), suf_utf16);
            }
            if english_run.1 > 0 {
                return english_run;
            }
            let total_utf16 = preedit.encode_utf16().count() as u32;
            let conf_utf16 = self.flypy.confirmed_text().encode_utf16().count() as u32;
            let unconf_utf16 = total_utf16.saturating_sub(conf_utf16);
            return if unconf_utf16 > 0 { (conf_utf16, unconf_utf16) } else { (0, total_utf16) };
        }
        let chars: Vec<char> = self.display.chars().collect();
        let total_utf16 = preedit.encode_utf16().count() as u32;
        let utf16_of = |cs: &[char]| -> u32 { cs.iter().map(|c| c.len_utf16() as u32).sum() };
        let token_off = |idx: usize| -> usize {
            (0..idx.min(self.syls.len())).map(|i| self.token_width(i)).sum::<usize>().min(chars.len())
        };
        let at = token_off(self.cursor);
        let before_cursor_utf16 = utf16_of(&chars[..at]);
        let insert_utf16 = cursor_utf16.saturating_sub(before_cursor_utf16);
        let span_utf16 = |s: usize, e: usize| -> (u32, u32) {
            let s = s.min(self.syls.len());
            let e = e.min(self.syls.len());
            if s >= e {
                return (0, 0);
            }
            let off_s = token_off(s);
            let off_e = token_off(e);
            if off_s >= off_e {
                return (0, 0);
            }
            let shift = if s >= self.cursor { insert_utf16 } else { 0 };
            let start = utf16_of(&chars[..off_s]) + shift;
            let len = utf16_of(&chars[off_s..off_e]);
            (start, len)
        };
        let res = if let Some(c) = self.cands.as_ref().filter(|c| c.symbols.is_none()) {
            // 2a. Prediction row item
            if c.sel < c.rows.len() {
                let p = &c.rows[c.sel];
                let pend_str = self.unfinished(); // as `shown` puts it at the cursor (raw keys or Zhuyin)
                let pend_utf16 = pend_str.encode_utf16().count() as u32;
                let s = p.start.min(self.cursor).min(self.syls.len());
                let e = self.cursor.min(self.syls.len());
                let off_s = token_off(s);
                let off_e = token_off(e);
                let disp_len = utf16_of(&chars[off_s..off_e]);
                if disp_len == 0 && pend_utf16 == 0 {
                    (0, 0)
                } else {
                    let start = if disp_len == 0 {
                        let drun_utf16 =
                            self.drun.as_ref().map_or(0, |r| r.buf[..r.m].iter().map(|ch| ch.len_utf16() as u32).sum());
                        before_cursor_utf16 + drun_utf16
                    } else {
                        utf16_of(&chars[..off_s])
                    };
                    (start, disp_len + pend_utf16)
                }
            } else if let Some(alt) = c.dalt.as_ref().filter(|_| c.sel + 1 == c.list.len() && c.sel >= c.rows.len()) {
                // 2b. Digit alternative item
                let s = match alt {
                    DigitAlt::Syllable { n, .. } => self.cursor.saturating_sub(*n),
                    DigitAlt::Digits(_) => self.cursor.saturating_sub(1),
                };
                span_utf16(s, self.cursor)
            } else if let Some((word, l)) = c.list.get(c.sel) {
                // 2c. Remaining candidate items
                let is_mixed_or_whole = c.mixed.as_ref().is_some_and(|m| m.0 == *word && m.1 == *l)
                    || (*l == 2 && self.whole_item().is_some_and(|w| w.0 == *word && w.1 == *l));
                let (s, e) = if is_mixed_or_whole {
                    (self.cursor.saturating_sub(*l), self.cursor)
                } else {
                    self.cand_span(c.anchor_start, *l)
                };
                span_utf16(s, e)
            } else {
                (0, 0)
            }
        } else if english_run.1 > 0 {
            // 3. Open English run
            english_run
        } else if self.pend_tone.is_some() {
            // Key scheme 1 (S1 tone key on an incomplete/lexicon-missing syllable): highlight the entire segment.
            (0, total_utf16)
        } else {
            let pend_str = self.pending();
            if !pend_str.is_empty() {
                // 4. Unfinished syllable(s), measured as `shown` puts them at the cursor (raw keys or Zhuyin)
                let pend_utf16 = self.unfinished().encode_utf16().count() as u32;
                (cursor_utf16.saturating_sub(pend_utf16), pend_utf16)
            } else if let Some(r) = self.drun.as_ref().filter(|r| r.m > 0) {
                // 5. Open digit run (`drun.buf[..r.m]`)
                let drun_utf16: u32 = r.buf[..r.m].iter().map(|ch| ch.len_utf16() as u32).sum();
                (cursor_utf16.saturating_sub(drun_utf16), drun_utf16)
            } else if !self.syls.is_empty() {
                // 6. Decoded segment from `path` (LM) or `unigram_spans` (no LM)
                let target = if self.cursor == 0 { 0 } else { (self.cursor - 1).min(self.syls.len() - 1) };
                self.decoded_span_at(target).map_or((0, 0), |(s, e)| span_utf16(s, e))
            } else {
                (0, 0)
            }
        };
        debug_assert!(res.0 + res.1 <= total_utf16);
        res
    }

    pub(in crate::engine) fn decoded_span_at(&self, target: usize) -> Option<(usize, usize)> {
        if self.lm.is_none() {
            return self.unigram_spans.iter().copied().find(|&(start, end)| start <= target && target < end);
        }
        let mut start = 0;
        for word in &self.path {
            let end = start + word.syllables;
            if target < end {
                return Some((start, end));
            }
            start = end;
        }
        None
    }

    /// Projects the visible window slice and pagination metadata of `c` into `Output` fields (`docs/spec/c-abi.md` §3.1).
    pub(in crate::engine) fn cands_view(c: &Cands) -> (Vec<String>, Option<usize>, u32, u32, u32, u32) {
        let (first, n) = c.window();
        let list = c.list[first..first + n].iter().map(|(w, _)| w.clone()).collect();
        let columns = if c.expanded { if c.vertical { WIN_EXPAND_COLS as u32 } else { PAGE_SIZE as u32 } } else { 0 };
        (list, Some(c.sel - first), columns, first as u32, c.list.len() as u32, c.vertical as u32)
    }

    pub(in crate::engine) fn view(&self, handled: bool, commit: String) -> Output {
        if self.layout == Layout::Pinyin {
            return self.pinyin_view(handled, commit);
        }
        let held = self.held_display();
        let (preedit, cursor_utf16, (english_run_utf16_start, english_run_utf16_len)) =
            self.shown_as(held.as_deref().unwrap_or(&self.display));
        let (active_span_utf16_start, active_span_utf16_len) =
            self.active_span(&preedit, cursor_utf16, (english_run_utf16_start, english_run_utf16_len));
        let (candidates, selected, columns, first, total, vertical) = match &self.punct_popup {
            Some(PunctPopup::Leader { .. }) => (Vec::new(), None, 0, 0, 0, 0),
            Some(PunctPopup::Window { cands, .. }) => Self::cands_view(cands),
            None => match &self.cands {
                Some(c) => Self::cands_view(c),
                None => {
                    let (list, sel, total) = self.pred_view();
                    (list, sel, 0, 0, total, self.pred_vertical())
                }
            },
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
            english_run_utf16_start,
            english_run_utf16_len,
            active_span_utf16_start,
            active_span_utf16_len,
            letters: self.letters_pick(),
            full_width: self.full_width,
        }
    }

    /// docs/spec/english-mixed.md §4.7: where the open English run sits among the units (the cursor), if one is open. The decode treats
    /// it as it does an English token: stretches end and start there, and what follows is not after a Han character.
    pub(in crate::engine) fn run_cut(&self) -> Option<usize> {
        (!self.run.is_empty()).then_some(self.cursor)
    }
}
