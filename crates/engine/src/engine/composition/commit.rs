use super::state::Fixed;
use crate::engine::english::english_tail;
use crate::engine::{Engine, EngineError, MAX_SYLLABLES, MOD_SHIFT, MS_MAX_SYLLABLES, Output};
use crate::learn::{SENTINEL, context_key, last_chars};

impl Engine {
    /// Also renews the generation (docs/spec/semantic-rerank.md §6.2): a commit or a reset inside one call (the `MAX_SYLLABLES` auto-commit, a commit from
    /// the prediction row) voids the job the refresh before it made.
    pub(in crate::engine) fn clear_all(&mut self) {
        self.invalidate();
        self.clear_left();
        self.syls.clear();
        self.cursor = 0;
        self.clear_pend();
        self.fixed.clear();
        self.display.clear();
        self.path.clear();
        self.prev_reranked = false;
        self.held = Default::default();
        self.unigram_spans.clear();
        self.cands = None;
        self.run.clear();
        self.run_ascii = false;
        self.run_rev = false;
        self.revert_point = None;
        self.last_short = None;
        self.last_auto = None;
        self.last_punct_undo = None;
        self.pu_now = None;
        self.punct_insertion = None;
        self.drun = None;
        self.last_digits = None;
        self.late = None;
        self.late_in = None;
        self.flypy.clear();
        self.pinyin.clear();
        self.punct_popup = None;
        self.clear_decode_caches();
        self.clear_pred();
        self.paused = false;
    }

    pub(in crate::engine) fn leading_segment_len(&self) -> usize {
        let seg = if self.lm.is_some() {
            self.path.first().map(|pw| pw.syllables)
        } else {
            self.unigram_spans.first().map(|&(s, e)| e - s)
        };
        seg.unwrap_or(1).clamp(1, self.syls.len().saturating_sub(1).max(1))
    }

    pub(in crate::engine) fn learn_leading(&mut self, k: usize, prefix_display: &str) {
        if !self.learning {
            return;
        }
        self.mixed_sweep();
        let saved_fixed = std::mem::take(&mut self.fixed);
        let (prefix_fixed, rest_fixed): (Vec<Fixed>, Vec<Fixed>) = saved_fixed.into_iter().partition(|f| f.end <= k);
        self.fixed = prefix_fixed;
        let saved_path = std::mem::take(&mut self.path);
        let mut taken = 0usize;
        self.path = saved_path
            .iter()
            .take_while(|pw| {
                let keep = taken + pw.syllables <= k;
                taken += pw.syllables;
                keep
            })
            .cloned()
            .collect();
        self.learn_commit(prefix_display);
        self.fixed = rest_fixed;
        self.path = saved_path;
    }

    /// Key scheme 1 (Microsoft Bopomofo, docs/spec/keys-and-composition.md §4.1.1, §5.2): commit leading decoded segments
    /// from the front until `self.syls.len() <= MS_MAX_SYLLABLES`, leaving the remaining composition intact.
    pub(in crate::engine) fn commit_leading(&mut self) -> Result<String, EngineError> {
        let mut committed = String::new();
        while self.syls.len() > MS_MAX_SYLLABLES {
            let k = self.leading_segment_len();
            let prefix = self.span_text(0, k);
            committed.push_str(&prefix);
            self.learn_leading(k, &prefix);
            let combined_left = format!("{}{}", self.left, prefix);
            let ck = context_key(&combined_left);
            self.left = if ck == SENTINEL { String::new() } else { ck };
            if let Some(l) = self.tinylm.as_ref().and_then(|m| m.left_len()) {
                let base =
                    if self.left_full.is_empty() { combined_left } else { format!("{}{prefix}", self.left_full) };
                self.left_cut |= base.chars().nth(l).is_some();
                self.left_full = last_chars(&base, l);
            } else {
                let base = format!("{}{prefix}", self.left_full);
                self.left_full = english_tail(&base).map_or_else(String::new, |(_, kept)| kept);
                self.left_cut = false;
            }
            self.left_committed_bytes =
                (self.left_committed_bytes + prefix.len()).min(self.left.len().max(self.left_full.len()));
            self.syls.drain(..k);
            self.shift_held(k);
            self.cursor = self.cursor.saturating_sub(k);
            self.fixed.retain_mut(|f| {
                if f.end <= k || f.start < k {
                    false
                } else {
                    f.start -= k;
                    f.end -= k;
                    true
                }
            });
            self.last_short = self.last_short.take().and_then(|(p, w)| (p >= k).then(|| (p - k, w)));
            self.ls_now = self.ls_now.take().and_then(|(p, w)| (p >= k).then(|| (p - k, w)));
            self.last_auto = self.last_auto.take().and_then(|(p, e, s)| (p >= k).then(|| (p - k, e, s)));
            self.la_now = self.la_now.take().and_then(|(p, e, s)| (p >= k).then(|| (p - k, e, s)));
            self.last_punct_undo = self.last_punct_undo.take().and_then(|u| u.shift_left(k));
            self.pu_now = self.pu_now.take().and_then(|u| u.shift_left(k));
            self.punct_insertion = self.punct_insertion.take().and_then(|u| u.shift_left(k));
            if self.cursor == 0 {
                self.last_digits = None;
                self.ld_now = None;
                self.late = None;
                self.late_in = None;
            }
            self.up_run = None;
            self.forgot.retain_mut(|(s, e)| {
                if *e <= k {
                    false
                } else {
                    *s = s.saturating_sub(k);
                    *e -= k;
                    true
                }
            });
            self.cap = None;
            self.refresh()?;
        }
        Ok(committed)
    }

    pub(in crate::engine) fn flush_cap(&mut self) -> Result<String, EngineError> {
        if self.key_scheme == 1 {
            if self.syls.len() > MS_MAX_SYLLABLES { self.commit_leading() } else { Ok(String::new()) }
        } else if self.syls.len() >= MAX_SYLLABLES {
            Ok(self.take_commit())
        } else {
            Ok(String::new())
        }
    }

    /// Rules 12a, 12b, 19, 19a: Enter commits what is shown; Shift+Enter then passes the key on (Apple Zhuyin, measured 2026-10-09:
    /// it commits and the app gets the line break).
    pub(in crate::engine) fn commit_enter(&mut self, m: u32) -> Result<Output, EngineError> {
        let commit = self.take_commit();
        Ok(self.view(m & MOD_SHIFT == 0, commit))
    }
}
