use crate::engine::{Engine, EngineError, MAX_SYLLABLES, MOD_SHIFT, Output};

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
        self.flypy.clear();
        self.pinyin.clear();
        self.punct_popup = None;
        self.clear_decode_caches();
        self.clear_pred();
        self.paused = false;
        self.drop_leftovers();
    }

    /// What only an open composition or the running key reads. The next key would replace it, but none has to come.
    pub(in crate::engine) fn drop_leftovers(&mut self) {
        self.ls_now = None;
        self.la_now = None;
        self.ld_now = None;
        self.late_in = None;
        self.cap = None;
        self.forgot.clear();
        self.held = Default::default();
        self.pinyin.forget_units();
    }

    pub(in crate::engine) fn flush_cap(&mut self) -> Result<String, EngineError> {
        if self.syls.len() >= MAX_SYLLABLES { Ok(self.take_commit()) } else { Ok(String::new()) }
    }

    /// Rules 12a, 12b, 19, 19a: Enter commits what is shown; Shift+Enter then passes the key on (Apple Zhuyin, measured 2026-10-09:
    /// it commits and the app gets the line break).
    pub(in crate::engine) fn commit_enter(&mut self, m: u32) -> Result<Output, EngineError> {
        let commit = self.take_commit();
        Ok(self.view(m & MOD_SHIFT == 0, commit))
    }
}
