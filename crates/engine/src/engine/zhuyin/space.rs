use crate::engine::composition::Pred;
use crate::engine::{Engine, EngineError, Output};
use crate::language::layout::DUAL_PUNCT_STANDARD;
use crate::learn::PUNCT_PREFIX;

/// 0 the rules as they are (default), 1 at the end of the composition commit it and one space, 2 type a space unit in the composition.
pub(in crate::engine) const SPACE_ORIGINAL: u8 = 0;
pub(in crate::engine) const SPACE_COMMIT: u8 = 1;
pub(in crate::engine) const SPACE_COMPOSE: u8 = 2;

/// A space unit this preference types: half-width, or U+3000 in the full-width state.
pub(in crate::engine) fn is_pref_space_unit(reading: &str) -> bool {
    matches!(reading.strip_prefix(PUNCT_PREFIX), Some(" " | "\u{3000}"))
}

impl Engine {
    /// Any value above 2 changes nothing (`None`, the C ABI's 2). The setting is read when Space arrives; changing it commits nothing and
    /// leaves an open window as it is, so the snapshot equals the output before the call.
    pub fn set_space_behavior(&mut self, behavior: u32) -> Result<Option<Output>, EngineError> {
        let Ok(b) = u8::try_from(behavior) else { return Ok(None) };
        if b > SPACE_COMPOSE {
            return Ok(None);
        }
        self.setting_changed();
        self.space_behavior = b;
        self.handled().map(Some)
    }

    /// The preference, for tests and the shells (0, 1 or 2).
    pub fn space_behavior(&self) -> u8 {
        self.space_behavior
    }

    pub(in crate::engine) fn pref_space(&self) -> char {
        self.width_of(' ')
    }

    /// Whether a plain Space at the cursor commits (commit mode and the cursor at the end of the composition).
    pub(in crate::engine) fn space_commits(&self) -> bool {
        self.space_behavior == SPACE_COMMIT && self.cursor == self.syls.len()
    }

    /// Whether the Space that ends the English `text` also types a space (or commits, in commit mode). Under the original rules only the Microsoft
    /// scheme does, and only after a key that doubles as Zhuyin: the other punctuation keys have already ended the word when Space arrives.
    pub(in crate::engine) fn space_follows(&self, text: &str) -> bool {
        !self.space_hold
            && (self.space_behavior != SPACE_ORIGINAL || (self.key_scheme == 1 && text.ends_with(DUAL_PUNCT_STANDARD)))
    }

    /// Space with no unfinished syllable, no window, no run, on a composition that is not empty: `None` under the original rules (the caller
    /// goes on to rule 15, 15m or 16a). Commit mode at the end sends what is shown, as Enter does (rule 12a: no decode again, so an applied
    /// rerank stays), then the space; anywhere else both modes type a space unit at the cursor.
    pub(in crate::engine) fn pref_space_key(&mut self) -> Option<Result<Output, EngineError>> {
        (self.space_behavior != SPACE_ORIGINAL && !self.space_hold).then(|| self.type_pref_space())
    }

    fn type_pref_space(&mut self) -> Result<Output, EngineError> {
        if self.space_commits() {
            let mut commit = self.take_commit();
            commit.push(self.pref_space());
            return Ok(self.view(true, commit));
        }
        self.pred_dirty = true;
        let p = self.pref_space();
        self.insert_token(format!("{PUNCT_PREFIX}{p}"), Some(p.to_string()), None)
    }

    /// Space (tone 1) on an unfinished syllable where `space_follows` its keys. A syllable the keys close into stays as the original rules leave it: tone 1, no
    /// space. Keys the close turns into English instead (a revert, docs/spec/english-mixed.md §3.4, or the automatic English of §16) are a word
    /// the user ended with Space, so the space unit follows (or, commit mode at the end, the commit and the space) in the same press, as on a run.
    pub(in crate::engine) fn finish_syllable_then_pref_space(&mut self, old: Vec<Pred>) -> Result<Output, EngineError> {
        self.space_english = false;
        let o = self.finish_syllable(0, old, true)?;
        let english = std::mem::take(&mut self.space_english) || !self.run.is_empty();
        if !english || self.pend.iter().any(Option::is_some) || self.cands.is_some() {
            return Ok(o);
        }
        // The token may have reached the unit cap and committed (`o.commit`): the space follows that commit as it follows a run's (`pref_space_after_run`).
        let r = if self.run.is_empty() { Some(self.type_pref_space()) } else { self.pref_space_after_run() };
        match r {
            Some(Ok(mut p)) => {
                p.commit.insert_str(0, &o.commit);
                Ok(p)
            }
            Some(Err(e)) => Err(e),
            None => Ok(o),
        }
    }

    /// Space on an open English run (Chinese mode, docs/spec/english-mixed.md §4.1, or the ASCII state, §9.3): `None` unless `space_follows` the run.
    /// Commit mode at the end sends what is shown with the run as typed (no token, no decode again), then the space; otherwise the run ends as a
    /// token and a space unit follows, in one press (the original rules in Chinese mode take two).
    pub(in crate::engine) fn pref_space_after_run(&mut self) -> Option<Result<Output, EngineError>> {
        if !self.space_follows(&self.run) {
            return None;
        }
        if self.space_commits() {
            let mut commit = self.take_commit();
            commit.push(self.pref_space());
            return Some(Ok(self.view(true, commit)));
        }
        Some((|| {
            let sent = self.end_run()?;
            self.clear_pred();
            self.pred_dirty = true;
            let p = self.pref_space();
            let mut o = self.insert_token(format!("{PUNCT_PREFIX}{p}"), Some(p.to_string()), None)?;
            o.commit.insert_str(0, &sent);
            Ok(o)
        })())
    }
}
