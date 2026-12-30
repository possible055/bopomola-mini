use crate::engine::composition::Pred;
use crate::engine::english::english_writing;
use crate::engine::{Engine, EngineError, Key, KeyKind, Layout, MOD_SHIFT, Output, ResetMode};

/// The keys of candidates 1-9 with `set_selection_letters`.
const SELECTION_LETTERS: &str = "asdfghjkl";

impl Engine {
    /// Only where a letter cannot go on typing: on the Zhuyin layouts, with a window open or the prediction row entered.
    pub(in crate::engine) fn letters_pick(&self) -> bool {
        self.selection_letters
            && matches!(self.layout, Layout::Standard | Layout::Eten)
            && !self.ascii
            && (self.cands.is_some() || self.pred_preview.is_some())
    }

    /// The output of a key or pick that chose a candidate: the commit of the unit that reaches `MAX_SYLLABLES` (a digit alternative, a row item, a short word), or the
    /// plain snapshot.
    pub(in crate::engine) fn chosen(&mut self) -> Result<Output, EngineError> {
        match self.commit_out.take() {
            Some(commit) => Ok(self.view(true, commit)),
            None => self.handled(),
        }
    }

    /// What `set_prediction(false)` and `set_abbreviation(false)` do with two or more unfinished units: they go, the row
    /// with them, as with Esc (which goes through `clear_pend`); the composition, fixed words and cursor stay.
    pub(in crate::engine) fn drop_units(&mut self) {
        if !self.pend_prev.is_empty() {
            self.clear_pend();
            self.clear_pred();
        }
    }

    /// docs/spec/prediction.md §6: the abbreviation composer's unit rule runs only with the setting on, the row on (it needs a
    /// model to show) and the cursor at the end of the composition.
    pub(in crate::engine) fn abbr_composer(&self) -> bool {
        self.abbr && self.predict_on && self.lm.is_some() && self.cursor == self.syls.len()
    }

    pub(in crate::engine) fn clear_pend(&mut self) {
        self.pend = [None; 3];
        self.pend_tone = None;
        self.close_backtick();
        self.pend_prev.clear();
        self.clear_shadow();
    }

    /// docs/spec/c-abi.md §1, reset: Commit returns the composition as shown, unfinished symbols included, like Enter (
    /// docs/spec/keys-and-composition.md §7.1; no learning here); CommitFinished drops the unfinished syllable first; all clear everything.
    pub fn reset(&mut self, mode: ResetMode) -> Output {
        if mode != ResetMode::Discard && self.pred_preview.is_some() {
            let commit = self.shown().0;
            self.clear_all();
            return self.view(true, commit);
        }
        if self.layout == Layout::Flypy {
            return self.reset_flypy(mode);
        }
        if self.layout == Layout::Pinyin {
            return self.pinyin_reset(mode);
        }
        let mode = if mode == ResetMode::CommitFinished {
            self.clear_pend();
            ResetMode::Commit
        } else {
            mode
        };
        // docs/spec/english-mixed.md §7.4: the buffered digits are tokens before the composition is sent (Commit); Discard drops them with the rest.
        let digits = if mode == ResetMode::Commit { self.digit_flush().unwrap_or_default().0 } else { String::new() };
        if mode == ResetMode::Commit && !self.run.is_empty() && !self.run_ascii {
            // docs/spec/english-mixed.md §4.4: an open run goes out in its writing, the text Enter would send (Enter ends the run first).
            self.run = english_writing(&self.take_run_shown());
        }
        let commit = if mode == ResetMode::Commit { digits + &self.shown().0 } else { String::new() };
        self.clear_all();
        self.view(true, commit)
    }

    pub fn key(&mut self, k: Key) -> Result<Output, EngineError> {
        self.key_timed(k)
    }

    pub(in crate::engine) fn key_timed(&mut self, mut k: Key) -> Result<Output, EngineError> {
        if k.kind == KeyKind::Char
            && k.modifiers == 0
            && self.letters_pick()
            && let Some(i) = SELECTION_LETTERS.find(k.ch)
        {
            k.ch = char::from(b'1' + i as u8);
        }
        self.turn(|e| e.dispatch(k))
    }

    /// What surrounds the work of one key, or of a symbol from the shell's keypad.
    pub(in crate::engine) fn turn(
        &mut self,
        act: impl FnOnce(&mut Self) -> Result<Output, EngineError>,
    ) -> Result<Output, EngineError> {
        // The shell reads the left text only before a key that may start a composition (a character key without modifiers or with Shift alone);
        // other keys start one too (Ctrl+\ on an empty composition), and Backspace to empty or Esc on unfinished symbols alone leaves the text of an
        // earlier composition, perhaps another app's. A key on an empty composition without a `set_left_context` since the last key forgets it.
        if !std::mem::take(&mut self.left_fresh) && self.composition_empty() {
            self.clear_left();
        }
        self.pred_dirty = false;
        self.ld_now = self.last_digits.take();
        self.late_in = self.late.take();
        self.d_emitted = 0;
        self.d_shown = self.drun.as_ref().map_or(0, |r| r.emitted.len() + r.m);
        self.reverted = None; // the one place the tool hooks are cleared; the key sets them again below
        self.split = false;
        self.noop = false;
        self.eaten = false;
        self.depth = 0;
        let short = self.last_short.take();
        self.ls_now = short.clone();
        let auto = self.last_auto.take();
        self.la_now = auto.clone();
        self.pu_now = self.last_punct_undo.take();
        let chain_before = self.pred_chain;
        (self.auto_point, self.auto_event) = (None, None);
        // docs/spec/learning.md §8.1: `paused` marks a composition with a key handled while learning was off. A key on an empty
        // composition starts a new one (however the last one emptied: commit, Esc, Backspace), so the mark goes first.
        if self.composition_empty() {
            self.paused = false;
        }
        if !self.learning {
            self.paused = true;
        }
        self.cap_snapshot();
        let mut r = act(self).and_then(|mut o| self.cap_after(&mut o).map(|()| o));
        self.punct_insertion = None;
        let punct_undo = self.pu_now.take();
        // docs/spec/english-mixed.md §7.4: a key the engine passes on untouched (key-and-composition rule 1, rule 5q: not handled, nothing committed) leaves the late
        // tokens as they were, and so does a key rule 1o ate. Rule 9 put them back itself (`late_keep`); every other key lets them go.
        if matches!(&r, Ok(o) if o.commit.is_empty() && (self.eaten || !o.handled)) {
            self.late = self.late.take().or(self.late_in.take());
        }
        // Rule 1o, eaten: the other reading of the syllable that just closed (docs/spec/english-mixed.md §7.7) stays for the next key too.
        if self.eaten && r.is_ok() {
            self.last_digits = self.last_digits.take().or(self.ld_now.take());
        }
        // docs/spec/english-mixed.md §6: a key that changes nothing (a key passed on, or an arm that calls `nothing`) leaves the short word's
        // mark where it was. The one place; a new arm that does nothing calls `nothing` and needs no other line.
        if matches!(&r, Ok(o) if o.commit.is_empty() && (self.noop || !o.handled)) {
            self.last_short = self.last_short.take().or(short);
            self.last_auto = self.last_auto.take().or(auto);
            self.last_punct_undo = self.last_punct_undo.take().or(punct_undo);
            self.pred_chain = chain_before;
        }
        self.mixed_sweep();
        match &mut r {
            Err(_) => self.clear_all(),
            Ok(o) if std::mem::take(&mut self.pred_dirty) => {
                self.refresh_pred(); // docs/spec/prediction.md §12.5: the one call site that is the point of `set_pred_async`
                (o.candidates, o.selected, o.total) = self.pred_view();
                o.vertical = self.pred_vertical();
            }
            Ok(_) => {}
        }
        if self.composition_empty() && self.cands.is_none() {
            self.clear_left();
            self.drop_leftovers();
        }
        r
    }

    /// The core's rerank-job condition (docs/spec/semantic-rerank.md §6.1): the small model is loaded, the switch is on and the demotion table is on.
    pub(in crate::engine) fn jobs_on(&self) -> bool {
        self.tinylm.is_some() && self.rerank_on && self.demote
    }

    pub(in crate::engine) fn handled(&self) -> Result<Output, EngineError> {
        Ok(self.view(true, String::new()))
    }
    pub(in crate::engine) fn passthrough(&self, commit: String) -> Result<Output, EngineError> {
        Ok(self.view(false, commit))
    }
    /// Commit the whole composition as shown, unfinished symbols included (docs/spec/keys-and-composition.md §4.1 rule 12a), and clear all state. Learning
    /// sees the decoded text only.
    pub(in crate::engine) fn take_commit(&mut self) -> String {
        let (shown, ..) = self.shown();
        let s = std::mem::take(&mut self.display);
        self.learn_commit(&s);
        self.clear_all();
        shown
    }

    /// The key changes nothing: the prediction row stays as it was (`old`, taken at the top of `dispatch`) and the short-word mark
    /// (docs/spec/english-mixed.md §6) is given back by `key()`.
    pub(in crate::engine) fn nothing(&mut self, old: Vec<Pred>) {
        self.pred = old;
        self.mark_noop();
    }

    /// The key as a whole changed nothing, if this is the outermost `dispatch` of the key. In an inner one (a run or a digit buffer was
    /// ended first, which is a change) the mark is not given back.
    pub(in crate::engine) fn mark_noop(&mut self) {
        if self.depth == 1 {
            self.noop = true;
        }
    }

    pub(in crate::engine) fn dispatch_pred_preview(&mut self, k: Key) -> Result<Output, EngineError> {
        let preview = self.pred_preview.as_mut().expect("entered prediction row");
        let sel = preview.sel;
        let len = self.pred.len();
        match k.kind {
            KeyKind::Keypad if k.modifiers != 0 => self.mark_noop(),
            KeyKind::Char | KeyKind::Keypad if k.modifiers == 0 && ('1'..='9').contains(&k.ch) => {
                let index = k.ch as usize - '1' as usize;
                if index < len {
                    return self.choose_pred(index, true);
                }
            }
            KeyKind::Up | KeyKind::Down if !self.cand_vertical => {}
            KeyKind::Left | KeyKind::Up => preview.sel = sel.saturating_sub(1),
            KeyKind::Tab if k.modifiers & MOD_SHIFT != 0 => {
                if sel == 0 {
                    self.cancel_pred_preview()?;
                } else {
                    preview.sel -= 1;
                }
            }
            KeyKind::Right | KeyKind::Down | KeyKind::Tab => preview.sel = (sel + 1).min(len - 1),
            KeyKind::Esc | KeyKind::Backspace => self.cancel_pred_preview()?,
            KeyKind::Enter => return self.choose_pred(sel, true),
            KeyKind::Space if k.modifiers == 0 => return self.choose_pred(sel, true),
            _ => {
                let mut commit = self.accept_pred_preview()?;
                if k.kind == KeyKind::Keypad && self.composition_empty() {
                    commit.push(k.ch);
                    self.clear_left();
                    return Ok(self.view(true, commit));
                }
                let mut o = self.dispatch(k)?;
                o.commit.insert_str(0, &commit);
                return Ok(o);
            }
        }
        self.handled()
    }

    pub(in crate::engine) fn dispatch(&mut self, k: Key) -> Result<Output, EngineError> {
        self.depth += 1;
        let r = match self.layout {
            Layout::Flypy => self.dispatch_flypy(k),
            Layout::Pinyin => self.dispatch_pinyin(k),
            _ => self.dispatch_key(k),
        };
        self.depth -= 1;
        r
    }
}
