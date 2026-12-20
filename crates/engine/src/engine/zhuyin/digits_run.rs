use super::digits::{DRun, Late, LateEvent};
use crate::digits::{is_alphabet, CompCtx, MAX_BUF};
use crate::engine::{Engine, EngineError, Key, KeyKind, Layout, Output, MOD_SHIFT};
use crate::language::layout::{TONE_KEYS_STANDARD, TONE_MARKS};
use crate::learn::digit_of;

impl Engine {
    /// A key that opens a run (hook 2 of `dispatch`): a key of the alphabet with no unfinished syllable and no window. `None`: not ours.
    pub(in crate::engine) fn digit_start(&mut self, k: Key) -> Result<Option<Output>, EngineError> {
        if !(self.digits_active() && k.kind == KeyKind::Char && k.modifiers == 0 && is_alphabet(k.ch)) {
            return Ok(None);
        }
        if self.pend.iter().any(Option::is_some)
            || !self.pend_prev.is_empty()
            || self.cands.is_some()
            || !self.run.is_empty()
        {
            return Ok(None);
        }
        let Some(env) = self.digit_env() else { return Ok(None) };
        let ctx = self.run_ctx(&env.st);
        let c = k.ch;
        self.pred_dirty = true;
        if Layout::Standard.key_tone_mark(c).is_some() {
            // A tone key cannot be a tail alone: a digit token that opens the run (replaces rule 22a and rule 16's eating).
            let commit = self.emit_tokens(&[c])?;
            self.d_shown = 1;
            self.d_reuse.new_run();
            self.drun = Some(DRun { ctx, emitted: vec![c], buf: Vec::new(), m: 0 });
            return Ok(Some(self.view(true, commit)));
        }
        self.d_reuse.new_run();
        let mut run = DRun { ctx, emitted: Vec::new(), buf: vec![c], m: 0 };
        let dec = env.scorer().decide(
            &run.ctx,
            &run.emitted,
            &run.buf,
            None,
            None,
            false,
            true,
            env.reorder,
            None,
            false,
            env.reuse(&mut self.d_reuse),
        );
        self.trace(&run, 0, &dec);
        run.m = Self::picked(&dec, 1).0;
        self.set_pend_from(&run.buf[run.m..]);
        self.d_shown = run.m;
        self.drun = Some(run);
        Ok(Some(self.view(true, String::new())))
    }

    /// Hook 1 of `dispatch`: every key while a run is open (docs/spec/english-mixed.md §7.4).
    pub(in crate::engine) fn digit_run_key(&mut self, k: Key) -> Result<Output, EngineError> {
        let c = (k.kind == KeyKind::Char && k.modifiers == 0).then_some(k.ch);
        match (k.kind, c) {
            (KeyKind::Char, Some(c)) if is_alphabet(c) => self.drun_alphabet(c),
            (KeyKind::Space, _) => self.drun_space(k),
            (KeyKind::Char, Some(c)) if Layout::Standard.symbol_of(c).is_some() => self.drun_tail_key(c),
            (KeyKind::Backspace, _) => self.drun_backspace(k),
            // Not in docs/spec/english-mixed.md §7.4's list of boundary keys, so as today: behind an unfinished syllable the key does nothing.
            (KeyKind::Up, _) => {
                self.pred_dirty = true; // the row was taken at the top of `dispatch`
                self.mark_noop(); // changes nothing: the short-word mark stays, by the same rule as every other arm that does nothing
                self.handled()
            }
            (KeyKind::Esc, _) => {
                // Same as rule 12: the buffer and the tail go, the tokens stay.
                self.drun = None;
                self.clear_pend();
                self.pred_dirty = true;
                self.handled()
            }
            _ => self.drun_boundary(k),
        }
    }

    /// A key of the alphabet: it joins the buffer (the oldest key leaves it as a token when there are five) and the splits are scored again.
    pub(in crate::engine) fn drun_alphabet(&mut self, c: char) -> Result<Output, EngineError> {
        let (Some(env), Some(mut run)) = (self.digit_env(), self.drun.take()) else { return self.handled() };
        let prev_d = run.emitted.len() + run.m;
        run.buf.push(c);
        let mut flushed = Vec::new();
        while run.buf.len() > MAX_BUF {
            flushed.push(run.buf.remove(0));
        }
        run.emitted.extend(&flushed);
        let commit = self.emit_tokens(&flushed)?;
        let tone = Layout::Standard.key_tone_mark(c).is_some();
        let zhuyin_first_d0 = self.digit_reorder_zhuyin_first && self.english_reversal_guard;
        let comp_match =
            (zhuyin_first_d0 && run.emitted.is_empty() && tone).then(|| self.comp_prefix_match()).flatten();
        let comp = comp_match.map(|(trailing_han, han_units_match)| CompCtx {
            capped: &env.st.capped,
            trailing_han,
            cursor_syls: &self.syls[..self.cursor],
            han_units_match,
            rho_comp: self.rho_comp,
        });
        let dec = env.scorer().decide(
            &run.ctx,
            &run.emitted,
            &run.buf,
            None,
            Some(prev_d),
            tone,
            true,
            env.reorder,
            comp.as_ref(),
            zhuyin_first_d0,
            env.reuse(&mut self.d_reuse),
        );
        self.trace(&run, flushed.len(), &dec);
        let (m, t) = Self::picked(&dec, run.buf.len());
        if tone && t > 0 {
            // The tail is a complete syllable: the run ends, the syllable is made as rule 10 makes it.
            let tone_no = Layout::Standard.tone_of(c).unwrap_or(0);
            let tail = run.buf[m..run.buf.len() - 1].to_vec();
            return self.drun_finish(run, m, &tail, tone_no, commit);
        }
        run.m = m;
        self.set_pend_from(&run.buf[m..]);
        self.d_shown = run.emitted.len() + m;
        self.drun = Some(run);
        self.pred_dirty = true;
        Ok(self.view(true, commit))
    }

    /// The tail of the pick closes a syllable (`tone_no` 0: Space): the first `m` buffered keys become tokens, the syllable is made, the run ends.
    pub(in crate::engine) fn drun_finish(
        &mut self,
        run: DRun,
        m: usize,
        symbols: &[char],
        tone_no: usize,
        mut commit: String,
    ) -> Result<Output, EngineError> {
        commit.push_str(&self.emit_tokens(&run.buf[..m])?);
        self.d_shown = run.emitted.len() + m;
        self.set_pend_from(symbols);
        let tail_keys: String = run.buf[m..].iter().collect();
        let mut o = self.finish_syllable(tone_no, Vec::new(), false)?;
        // docs/spec/english-mixed.md §7.7: the keys stay available as the other reading of this syllable, unless the syllable went out with a `MAX_SYLLABLES`-unit commit.
        if o.commit.is_empty() || self.cursor > 0 {
            self.last_digits = Some(tail_keys);
        }
        o.commit.insert_str(0, &commit);
        Ok(o)
    }

    pub(in crate::engine) fn drun_space(&mut self, k: Key) -> Result<Output, EngineError> {
        let (Some(env), Some(run)) = (self.digit_env(), self.drun.take()) else { return self.handled() };
        let prev_d = run.emitted.len() + run.m;
        let zhuyin_first_d0 = self.digit_reorder_zhuyin_first && self.english_reversal_guard;
        let comp_match = (zhuyin_first_d0 && run.emitted.is_empty()).then(|| self.comp_prefix_match()).flatten();
        let comp = comp_match.map(|(trailing_han, han_units_match)| CompCtx {
            capped: &env.st.capped,
            trailing_han,
            cursor_syls: &self.syls[..self.cursor],
            han_units_match,
            rho_comp: self.rho_comp,
        });
        let dec = env.scorer().decide(
            &run.ctx,
            &run.emitted,
            &run.buf,
            Some(' '),
            Some(prev_d),
            true,
            true,
            env.reorder,
            comp.as_ref(),
            zhuyin_first_d0,
            env.reuse(&mut self.d_reuse),
        );
        self.trace(&run, 0, &dec);
        let (m, t) = Self::picked(&dec, run.buf.len());
        if t > 0 {
            let tail = run.buf[m..].to_vec();
            return self.drun_finish(run, m, &tail, 0, String::new());
        }
        // The digits win: the buffer becomes tokens and the Space is sent again (it types a space after digits).
        let commit = self.emit_tokens(&run.buf)?;
        self.d_shown = run.emitted.len() + run.buf.len();
        self.clear_pend();
        // docs/spec/keys-and-composition.md §4.1.4: the run's own Space, so the Space preference does not take it.
        self.space_hold = true;
        let o = self.dispatch(k);
        self.space_hold = false;
        let mut o = o?;
        o.commit.insert_str(0, &commit);
        Ok(o)
    }

    /// A Zhuyin key that is not in the alphabet can only be in the tail: the best legal tail ends the run; none: every key is a digit and the key
    /// opens a syllable of its own (rule 14).
    pub(in crate::engine) fn drun_tail_key(&mut self, c: char) -> Result<Output, EngineError> {
        let (Some(env), Some(run)) = (self.digit_env(), self.drun.take()) else { return self.handled() };
        let prev_d = run.emitted.len() + run.m;
        let dec = env.scorer().decide(
            &run.ctx,
            &run.emitted,
            &run.buf,
            Some(c),
            Some(prev_d),
            false,
            true,
            env.reorder,
            None,
            false,
            env.reuse(&mut self.d_reuse),
        );
        self.trace(&run, 0, &dec);
        self.pred_dirty = true;
        let Some(pick) = dec.pick else {
            let commit = self.emit_tokens(&run.buf)?;
            self.d_shown = run.emitted.len() + run.buf.len();
            self.clear_pend();
            if let Some((col, sym)) = Layout::Standard.symbol_of(c) {
                self.start_syllable(c, col, sym);
            }
            self.note_late(&run, &run.buf, &[c]);
            return Ok(self.view(true, commit));
        };
        let m = dec.splits[pick].m;
        let commit = self.emit_tokens(&run.buf[..m])?;
        self.d_shown = run.emitted.len() + m;
        let tail: Vec<char> = run.buf[m..].iter().copied().chain([c]).collect();
        self.set_pend_from(&tail);
        self.note_late(&run, &run.buf[..m], &tail);
        Ok(self.view(true, commit))
    }

    /// docs/spec/english-mixed.md §7.4 "待歸鍵": a run ended by a key outside the alphabet made digit tokens of `emit` (the buffered keys that show as digits, or all
    /// of them), and the syllable now being typed is `tail`. Remember the last two of `emit` at most, nearest the cursor first taken, as long as each sits in a
    /// column of its own that `tail` and the keys already taken leave free: the next key may find them to be the front of that syllable. Only with the
    /// reversal guard on (a digit-alphabet key is then a candidate for the syllable's column order).
    pub(in crate::engine) fn note_late(&mut self, run: &DRun, emit: &[char], tail: &[char]) {
        if !self.english_reversal_guard {
            return;
        }
        let col = |k: char| Layout::Standard.symbol_of(k).map(|x| x.0);
        let mut used: Vec<usize> = tail.iter().filter_map(|&k| col(k)).collect();
        let mut n = 0;
        for &k in emit.iter().rev().take(2) {
            match col(k) {
                Some(c) if !used.contains(&c) => {
                    used.push(c);
                    n += 1;
                }
                _ => break,
            }
        }
        if n > 0 {
            let cut = emit.len() - n;
            self.late = Some(Late {
                keys: emit[cut..].to_vec(),
                before: run.emitted.iter().chain(&emit[..cut]).copied().collect(),
                ctx: run.ctx.clone(),
                dup: false,
            });
        }
    }

    /// A symbol key `ch` goes into column `col` of the syllable behind the late tokens (rule 9, before it is put in):
    /// - If `before` is empty and there is a single late key equal to `ch` (same exact keycap), keep it marked `dup = true` for the
    ///   same-syllable duplicate check at the closing key (docs/spec/english-mixed.md §7.4, issue #382). If another key later overwrites
    ///   that same column with a different keycap, drop it into `before` as a digit for good.
    /// - Otherwise, a late key of column `col`, and the ones before it, are digits for good (they move to `before`); the others stay late.
    pub(in crate::engine) fn late_keep(&mut self, col: usize, ch: char) {
        if let Some(mut l) = self.late_in.take() {
            if l.before.is_empty() && l.keys.len() == 1 && l.keys[0] == ch {
                l.dup = true;
                self.late = Some(l);
                return;
            }
            if let Some(i) = l.keys.iter().rposition(|&k| Layout::Standard.symbol_of(k).map(|x| x.0) == Some(col)) {
                let gone: Vec<char> = l.keys.drain(..=i).collect();
                l.before.extend(gone);
                l.dup = false;
            }
            if !l.keys.is_empty() {
                self.late = Some(l);
            }
        }
    }

    /// At the closing key (`tone` 0 is Space) of the syllable typed behind late tokens (docs/spec/english-mixed.md §7.4): if the tokens are still right before the cursor
    /// (not sent in a `MAX_SYLLABLES` commit, no `pend_prev`), `Scorer::late_decision` says whether the last `take` of them rejoin the syllable; then
    /// those tokens go and their keys are put back in the columns, and the caller makes the syllable as it makes any.
    /// When `l.dup` is set (single stray duplicate digit key), `Scorer::late_dup_decision` decides whether to absorb that single token when the
    /// completed syllable matches the syllable immediately before the token.
    pub(in crate::engine) fn late_merge(&mut self, l: Late, tone: usize) -> Result<bool, EngineError> {
        let k = l.keys.len();
        if !(self.english_reversal_guard && self.digits_active()) || !self.pend_prev.is_empty() || self.cursor < k {
            return Ok(false);
        }
        if !(0..k).all(|i| digit_of(&self.syls[self.cursor - k + i]) == Some(l.keys[i])) {
            return Ok(false);
        }
        let Some(env) = self.digit_env() else { return Ok(false) };
        let closing = if tone == 0 { ' ' } else { TONE_KEYS_STANDARD[tone - 1] };
        let pend_keys: Vec<char> =
            self.pend.iter().flatten().filter_map(|&s| Layout::Standard.key_of_symbol(s)).collect();
        if l.dup {
            if !l.before.is_empty() || k != 1 || self.cursor < 2 {
                return Ok(false);
            }
            let mut cur_syl: String = self.pend.iter().flatten().collect();
            cur_syl.push_str(TONE_MARKS[tone]);
            if self.syls[self.cursor - 2] != cur_syl {
                return Ok(false);
            }
            let (wins, _, _) =
                env.scorer().late_dup_decision(&l.ctx, l.keys[0], &pend_keys, closing, crate::digits::RHO_DUP);
            if !wins {
                return Ok(false);
            }
            self.cursor -= 1;
            self.remove_syllable(self.cursor)?;
            return Ok(true);
        }
        let (rho, rho_sym) = self.reorder;
        let result = env.scorer().late_decision(&l.ctx, &l.before, &l.keys, &pend_keys, closing, rho, rho_sym);
        if let Some(t) = &mut self.ltrace {
            t.push(LateEvent {
                ctx: l.ctx.clone(),
                before: l.before.iter().collect(),
                keys: l.keys.iter().collect(),
                pend: pend_keys.iter().collect(),
                closing,
                rho,
                rho_sym,
                result,
            });
        }
        let (Some(take), true, _, _) = result else { return Ok(false) };
        for _ in 0..take {
            self.cursor -= 1;
            self.remove_syllable(self.cursor)?;
        }
        for &key in &l.keys[k - take..] {
            if let Some((col, sym)) = Layout::Standard.symbol_of(key) {
                self.shadow_push(key, col); // ranked newest though typed first (docs/spec/english-mixed.md §14): it only orders the letters of a later revert to English
                self.pend[col] = Some(sym);
            }
        }
        Ok(true)
    }

    /// Backspace takes the last buffered key and scores again; with nothing buffered the run ends and the key is the ordinary one (rules 11, 18).
    pub(in crate::engine) fn drun_backspace(&mut self, k: Key) -> Result<Output, EngineError> {
        let (Some(env), Some(mut run)) = (self.digit_env(), self.drun.take()) else { return self.handled() };
        if run.buf.is_empty() {
            self.clear_pend();
            return self.dispatch(k);
        }
        run.buf.pop();
        if run.buf.is_empty() {
            run.m = 0;
            self.d_reuse.clear(); // a unit of length 0: the next first symbol is a new prefix (contract digits-plain-reuse §1 step 1)
            self.clear_pend();
        } else {
            // Only the display is scored again: no tail may close a syllable (that is a key's job).
            let dec = env.scorer().decide(
                &run.ctx,
                &run.emitted,
                &run.buf,
                None,
                None,
                false,
                false,
                None,
                None,
                false,
                env.reuse(&mut self.d_reuse),
            );
            self.trace(&run, 0, &dec);
            run.m = Self::picked(&dec, run.buf.len()).0;
            self.set_pend_from(&run.buf[run.m..]);
        }
        self.d_shown = run.emitted.len() + run.m;
        if !(run.buf.is_empty() && run.emitted.is_empty()) {
            self.drun = Some(run);
        }
        self.pred_dirty = true;
        self.handled()
    }

    /// Any other key ends the run: the buffer becomes tokens (a tail without a tone is not a word, so its keys are digits), the row is
    /// recomputed for them (a window opened by this key lists it), and the key is handled as it would be. Down, Enter and Shift+Enter
    /// (docs/spec/english-mixed.md §7.5) end it as the screen shows it instead: the tail that shows as Zhuyin stays an unfinished syllable.
    pub(in crate::engine) fn drun_boundary(&mut self, k: Key) -> Result<Output, EngineError> {
        let by_screen = matches!(k.kind, KeyKind::Down | KeyKind::Enter)
            || (self.key_scheme == 1
                && self.drun_is_s1()
                && ((k.kind == KeyKind::Char && k.modifiers == MOD_SHIFT && k.ch.is_ascii_alphabetic())
                    || (k.kind == KeyKind::Char && k.modifiers == 0 && k.ch == '`')
                    || self.ms_punct_of(k.ch, k.modifiers, k.kind == KeyKind::Char).is_some()));
        let (commit, _) = self.digit_end(by_screen)?;
        let tail = self.pend.iter().any(Option::is_some);
        if k.kind == KeyKind::Enter && !commit.is_empty() && self.syls.is_empty() && !tail {
            return Ok(self.view(true, commit)); // Enter that sent everything stops there (a unit that reaches `MAX_SYLLABLES` can leave tokens in a new composition)
        }
        self.pred_dirty = false;
        self.recompute_pred();
        let mut o = self.dispatch(k)?;
        o.commit.insert_str(0, &commit);
        Ok(o)
    }
}
