use super::state::{CAP_BUFFER, CAP_EDGE, CAP_WINDOW_NO_MODEL, CapSnap, Fixed};
use crate::engine::{Engine, EngineError, Output};

impl Engine {
    /// docs/spec/keys-and-composition.md §5.3: the window W of characters a free stretch may hold and the buffer under it: the small model's `ctx - 3` (or
    /// `CAP_WINDOW_NO_MODEL`), and `CAP_BUFFER`, except that a window not wider than the buffer (a model with ctx 19 or less; none is made
    /// and none is tested) freezes down to W itself, there being no room for a buffer. `None`: ctx 3 or less, nothing fits any window.
    pub(in crate::engine) fn cap_window(&self) -> Option<(usize, usize)> {
        let w =
            self.tinylm.as_ref().map_or(Some(CAP_WINDOW_NO_MODEL), |m| m.ctx().checked_sub(3)).filter(|&w| w > 0)?;
        Some((w, if w > CAP_BUFFER { CAP_BUFFER } else { 0 }))
    }

    /// docs/spec/keys-and-composition.md §5.3 step 1: the path and the syllables before a key or pick runs (kept in `self.cap`), only when the key could leave a
    /// free stretch longer than W: the characters shown plus the most one key adds (a prediction pick of the longest word, plus two) pass W.
    /// With the rerank on or off, with or without the small model; the n-gram model gives the path.
    pub(in crate::engine) fn cap_snapshot(&mut self) {
        self.forgot.clear();
        self.cap = None;
        self.held.screen = None;
        let Some((w, _)) = self.cap_window() else { return };
        if self.lm.is_none() || self.syls.is_empty() || self.display.chars().count() + self.max_window_len() + 2 <= w {
            return;
        }
        self.cap = Some(CapSnap {
            path: self.path.iter().map(|w| (w.word.clone(), w.syllables)).collect(),
            syls: self.syls.clone(),
            generation: self.generation,
            frozen: self.fixed.iter().filter(|f| f.frozen).map(|f| (f.start, f.end)).collect(),
        });
    }

    /// docs/spec/keys-and-composition.md §5.3 steps 3 and 4 for the running key: when it decoded (the generation changed) a non-empty composition, freeze the
    /// head of every free stretch longer than W and decode again. Takes the snapshot, so it runs once per key; the two places that rebuild
    /// the prediction row or the window's rows from a decode (the ⌘⌫ forgets) call it right after their own decode, before the rebuild.
    pub(in crate::engine) fn cap_freeze(&mut self) -> Result<bool, EngineError> {
        let Some(snap) = self.cap.take().filter(|s| s.generation != self.generation && !self.syls.is_empty()) else {
            return Ok(false);
        };
        if !self.cap_refreeze(&snap) {
            return Ok(false);
        }
        self.refresh()?;
        Ok(true)
    }

    /// The part of `key()` and `pick()` after `dispatch`: `cap_freeze`, and when it froze, rebuild `o` from the new state (`view` with the
    /// key's `handled` and `commit`; the caller adds the prediction row).
    pub(in crate::engine) fn cap_after(&mut self, o: &mut Output) -> Result<(), EngineError> {
        if self.cap_freeze()? {
            let commit = std::mem::take(&mut o.commit);
            *o = self.view(o.handled, commit);
        }
        Ok(())
    }

    /// docs/spec/keys-and-composition.md §5.3 step 3. For every free stretch of the latest decode (`self.free`) of more than W characters: from its start, word
    /// by word (the word across the W - H point too), freeze the words of the path shown before the key until W - H (`CAP_BUFFER`) or fewer
    /// characters are left (counted on the new decode, from the syllable after the last frozen word on). Only words that lie wholly in the
    /// longest common prefix of the syllables before and after the key are frozen, and the freeze stops at the first word that is not, that
    /// lies in a range ⌘⌫ forgot, or that was free before the key and ends less than `CAP_EDGE` syllables before that prefix ends (a word
    /// that was frozen before the key is put back at any distance). Returns whether anything froze.
    pub(in crate::engine) fn cap_refreeze(&mut self, snap: &CapSnap) -> bool {
        let Some(st) = self.lm.clone() else { return false };
        let Some((w, buffer)) = self.cap_window() else { return false };
        // The alignment guard of `freeze_outside`, for the path as it was shown (a composition typed before a model was set has none).
        if snap.path.iter().map(|p| p.1).sum::<usize>() != snap.syls.len()
            || self.path.iter().map(|p| p.syllables).sum::<usize>() != self.syls.len()
        {
            return false;
        }
        let lcp = snap.syls.iter().zip(&self.syls).take_while(|(a, b)| a == b).count();
        // Characters of the new decode per syllable (a word of m syllables and c characters gives each syllable c / m, the rest to the first).
        let mut chars = vec![0usize; self.syls.len()];
        let mut at = 0;
        for p in &self.path {
            let (m, c) = (p.syllables, p.word.chars().count());
            for j in 0..m {
                chars[at + j] = c / m + usize::from(j < c % m);
            }
            at += m;
        }
        // The old path's words with their syllable ranges.
        let mut old = Vec::with_capacity(snap.path.len());
        let mut at = 0;
        for (word, n) in &snap.path {
            old.push((at, at + n, word));
            at += n;
        }
        let mut frozen = Vec::new();
        for &(from, to) in &self.free {
            let mut left: usize = chars[from..to].iter().sum();
            if left <= w {
                continue;
            }
            let mut next = from;
            while left > w - buffer {
                // The old word that starts here and lies in the stretch and the common prefix.
                let Some(&(a, b, word)) = old.iter().find(|o| o.0 == next) else { break };
                let put_back = snap.frozen.contains(&(a, b));
                let fits = b <= to.min(lcp)
                    && (put_back || b + CAP_EDGE <= lcp)
                    && !self.forgot.iter().any(|&(x, y)| a < y && x < b);
                if !fits
                    || (st.capped.best_lp_delta_with(&self.syls[a..b], word, self.tone3).is_none()
                        && !self.is_user_word(&self.syls[a..b], word))
                {
                    break;
                }
                frozen.push(Fixed::frozen(a, b, word.clone()));
                next = b;
                left = chars[next..to].iter().sum();
            }
        }
        let any = !frozen.is_empty();
        self.fixed.extend(frozen);
        self.fixed.sort_by_key(|f| f.start);
        any
    }
}
