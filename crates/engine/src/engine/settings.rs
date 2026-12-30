use crate::engine::composition::LmState;
use crate::engine::zhuyin::{HALF_PUNCT_ALL_MASK, PUNCT_TABLE_MAX_BYTES, PUNCT_TABLE_MAX_LINES, PunctPopup};
use crate::engine::{BacktickKey, CtrlPunct, Engine, EngineError, Layout, Output, effective_fuzzy_for};
use crate::english_next::EnglishTable;
use crate::fuzzy::{FUZZY_ADJACENT, FUZZY_ALL, FUZZY_ONE_SYM};
use crate::learn::{NEWWORD_MAX, PUNCT_PREFIX};
use crate::lm::{CappedLexicon, Lm};
use crate::mixed::MixedTable;
use crate::tinylm::RerankLevel;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

impl Engine {
    /// Whether rerank jobs are made (default off, S7c-2c); recomputes the composition and returns the snapshot like `set_demote`,
    /// so turning it off shows the n-gram result at once. On a decode failure the engine resets itself.
    pub fn set_rerank(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.invalidate();
        self.rerank_on = on;
        self.clear_pred();
        if let Err(e) = self.refresh() {
            self.clear_all();
            return Err(e);
        }
        self.handled()
    }

    /// Evaluation only (docs/spec/evaluation.md §4.3, `--learn-guard`): turns the learning guard off so stretches with a learned
    /// boost still go to the small model. The next decode uses it; the pending job is dropped like any decoding change.
    pub fn set_learn_guard(&mut self, on: bool) {
        self.setting_changed();
        self.invalidate();
        self.learn_guard = on;
    }

    /// Evaluation only (`shanjie-replay --no-reading-decode`): with `false` the n-gram decoder does not add the reading term
    /// (docs/spec/decoder.md §5), the arithmetic of a lexicon without it. It reaches the model already loaded and the next
    /// `load_lm`; the pending job is dropped like any decoding change.
    pub fn set_reading_decode(&mut self, on: bool) {
        self.setting_changed();
        self.invalidate();
        self.reading_decode = on;
        if let Some(st) = &self.lm {
            st.capped.set_reading_active(on);
        }
    }

    /// Evaluation only (`shanjie-replay --no-word-boost`, `--word-boost V`; not in shanjie.h): with `on` false the decoder does not add the
    /// word boost (docs/spec/decoder.md §4.8), the arithmetic of an engine whose data directory has no `word-boost.tsv`; `value` replaces
    /// `lm::WORD_BOOST` for one use of a row. It reaches the model already loaded and the next `load_lm`; the pending job is dropped like
    /// any decoding change.
    pub fn set_word_boost(&mut self, on: bool, value: f64) {
        self.setting_changed();
        self.invalidate();
        (self.word_boost_on, self.word_boost_value) = (on, value);
        if let Some(st) = &self.lm {
            st.capped.set_word_boost(on, value);
        }
    }

    /// The summary tag of the word-boost table the decoder uses now (`+wb:<sha8>`, `:b<V>` after it off the default value; empty without a
    /// model, without a table or with it switched off): what `shanjie-replay` prints.
    pub fn word_boost_tag(&self) -> String {
        self.lm.as_ref().and_then(|st| st.capped.word_boost_tag()).unwrap_or_default()
    }

    /// Whether the engine had a word-boost table (`word-boost.tsv` or a pack's) when it was built (tests, `shanjie-replay`).
    pub fn word_boost_loaded(&self) -> bool {
        self.word_boost.is_some()
    }

    /// Evaluation only (`shanjie-replay --no-recur`): with `false` the decoder does not get the context recurrence set (docs/spec/decoder.md §4.6), the arithmetic without the term; the set itself is kept and cleared as before. The pending job is dropped like any decoding change.
    pub fn set_recur(&mut self, on: bool) {
        self.setting_changed();
        self.invalidate();
        self.recur_on = on;
    }

    /// Evaluation only (`shanjie-replay --no-pool-recur`): with `false` the rerank jobs do not get the context recurrence weight on the pool
    /// (docs/spec/semantic-rerank.md §3.1.1), the jobs of the engine before it; the decoder's term (`set_recur`) is unchanged. Not in shanjie.h. The pending
    /// job is dropped like any decoding change.
    pub fn set_pool_recur(&mut self, on: bool) {
        self.setting_changed();
        self.invalidate();
        self.pool_recur_on = on;
    }

    /// The summary tag of the reading table the decoder uses now (`+rd+rx:<sha8>+rm+rn`; empty without a model or with `set_reading_decode(false)`): what
    /// `shanjie-replay` prints, so the tag names the table the engine really loaded.
    pub fn reading_tag(&self) -> String {
        self.lm.as_ref().and_then(|st| st.capped.reading_tag()).unwrap_or_default()
    }

    /// How many stretches the learning guard kept out of the current job: stretches that would have gone to the small model
    /// (rerank on, model loaded, demotion table on, two candidates or more). Counted by each decode; 0 after any change that
    /// drops the job (a commit, Esc, a setting) until the next decode, and 0 with the guard off.
    pub fn guard_skips(&self) -> usize {
        self.guard_skips
    }

    /// How many stretches the fuzzy-sound rule kept out of the current job (docs/spec/decoder.md §6.5): stretches that would have
    /// gone to the small model whose n-gram first path has a fuzzy word (a rescue is shown as the n-gram has it). Counted and reset like
    /// `guard_skips`; always 0 without a fuzzy-sound bit.
    pub fn fuzzy_skips(&self) -> usize {
        self.fuzzy_skips
    }

    /// Rerank strength (docs/spec/semantic-rerank.md §7): which of the model's (alpha, tau, delta) the jobs use. Remembered without a
    /// model and kept by `load_tinylm` / `load_lm`; with a version 1 or 2 file every level uses the standard triple. Recomputes the
    /// composition and returns the snapshot like `set_profile`; on a decode failure the engine resets itself.
    pub fn set_rerank_level(&mut self, level: RerankLevel) -> Result<Output, EngineError> {
        self.setting_changed();
        self.invalidate();
        self.rerank_level = level;
        self.clear_pred();
        if let Err(e) = self.refresh() {
            self.clear_all();
            return Err(e);
        }
        self.handled()
    }

    /// The levels the loaded small model offers, as `shanjie_engine_rerank_levels` reports them (bit0 conservative, bit1 standard,
    /// bit2 aggressive): 0 without a model, 2 for a version 1 or 2 file, 7 for a version 3 or 4 file (whatever its values or the profile).
    pub fn rerank_levels(&self) -> u32 {
        match &self.tinylm {
            None => 0,
            Some(m) if m.has_levels() => 7,
            Some(_) => 2,
        }
    }

    /// The longest word a candidate window can list (the bound `window_list` uses). Read-only; the replay tool stops its scan there.
    pub fn max_window_len(&self) -> usize {
        self.lex.max_len.max(NEWWORD_MAX).max(self.user_words.max_len())
    }

    /// Whether `key`, `pick` and `apply_rerank` leave the prediction row to `take_pred_job`, `PredJob::run` and `apply_pred_job` (default off: the row is
    /// computed inside the call, as it always was). It changes nothing the row has now: a row that is owed stays owed and a job already made stays valid.
    pub fn set_pred_async(&mut self, on: bool) {
        self.pred_async = on;
    }

    /// docs/spec/prediction.md §3.3 step 8: whether a row planned for another thread (`set_pred_async`) may be ordered by the small model (default off:
    /// the row is step 7's, as it always was). A shell turns it on only where it measured the job (the macOS shell). It changes nothing the row has
    /// now: it is read when a row is planned.
    pub fn set_pred_model(&mut self, on: bool) {
        self.pred_model = on;
    }

    /// docs/spec/prediction.md §12.3: whether the row is owed: planned, and neither applied, computed by a key or setting that needed it, nor cleared since.
    /// While it is, the output carries an empty row. Reads only.
    pub fn pred_pending(&self) -> bool {
        self.pred_owed
    }

    /// How many times a key, a pick or a setting computed an owed row itself (docs/spec/prediction.md §12.4). Reads only.
    pub fn pred_catch_ups(&self) -> u64 {
        self.pred_catch_ups
    }

    /// docs/spec/keys-and-composition.md §8.3: replace the punctuation alternatives with `table` (lines `mark\talt\talt…`, blank
    /// lines ignored, a repeated mark overrides the earlier line). On any invalid input nothing
    /// changes and `false` is returned. The composition is not recomputed.
    pub fn set_punctuation(&mut self, table: &str) -> bool {
        if table.len() > PUNCT_TABLE_MAX_BYTES {
            return false;
        }
        let lines: Vec<&str> = table.split('\n').filter(|l| !l.is_empty()).collect();
        if lines.is_empty() || lines.len() > PUNCT_TABLE_MAX_LINES {
            return false;
        }
        let mut map = HashMap::new();
        for line in lines {
            let mut fields = line.split('\t');
            let mut key = fields.next().unwrap_or("").chars();
            let (Some(mark), None) = (key.next(), key.next()) else { return false };
            let alts: Vec<String> = fields.map(str::to_string).collect();
            if alts.is_empty() || alts.iter().any(String::is_empty) {
                return false;
            }
            map.insert(mark, alts);
        }
        self.punct = map;
        self.punct_custom = true;
        true
    }

    /// Display chars of token `i`: 1 for a syllable, the fixed word's length for punctuation.
    pub(in crate::engine) fn token_width(&self, i: usize) -> usize {
        if !self.is_punct(i) {
            return 1;
        }
        self.fixed.iter().find(|f| f.start == i).map_or(1, |f| f.word.chars().count())
    }

    /// Evaluation and test hook (docs/spec/decoder.md §4.7; Rust only, not in shanjie.h): the bonus of the mixed word's edge instead of `lm::MIXED_BONUS`.
    #[doc(hidden)]
    pub fn set_mixed_bonus(&mut self, bonus: f64) {
        self.invalidate();
        self.mixed_bonus = bonus;
    }
    /// docs/spec/english-mixed.md §5.7: takes `text` as the mixed-words table. A table with any row that breaks a rule is not loaded
    /// and the table before it goes too (the engine is as it is without one). `Engine::new` calls this with `mixed-words.tsv`;
    /// tests call it on `with_lexicon` engines.
    pub fn set_mixed_words(&mut self, text: &str) -> bool {
        self.mixed = MixedTable::parse(text, &self.lex).map(Arc::new);
        self.mixed.is_some()
    }
    pub fn mixed_words_loaded(&self) -> bool {
        self.mixed.is_some()
    }
    /// Every row of the loaded table as (English part, reading, writing): what the check set's test types.
    pub fn mixed_words(&self) -> Vec<(String, Vec<String>, String)> {
        self.mixed.iter().flat_map(|t| t.rows()).map(|(e, r, w)| (e.to_string(), r.to_vec(), w.to_string())).collect()
    }

    /// Test-purpose injection for `with_lexicon` engines: a prebuilt model and its capped lexicon
    /// (built by `CappedLexicon::new` from this engine's lexicon).
    pub fn set_lm(&mut self, lm: Arc<Lm>, capped: Arc<CappedLexicon>) {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: as `load_lm`
        self.setting_changed();
        self.invalidate();
        self.lm = Some(LmState { lm, capped });
        self.clear_decode_caches();
        self.set_tinylm(None);
    }

    /// Whether the demotion table applies (default on, remembered even before a model is loaded);
    /// recomputes the composition and returns the snapshot, like `set_profile`. On a decode failure the
    /// engine resets itself.
    pub fn set_demote(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.invalidate();
        self.demote = on;
        self.clear_pred();
        if let Err(e) = self.refresh() {
            self.clear_all();
            return Err(e);
        }
        self.handled()
    }

    /// Whether the prediction row is computed (default on, docs/spec/prediction.md §7). Off clears the row (an entered row is left);
    /// on recomputes it, so a row that fits docs/spec/prediction.md §1.2 shows at once. Returns the snapshot.
    pub fn set_prediction(&mut self, on: bool) -> Result<Output, EngineError> {
        self.cancel_pred_preview()?;
        self.setting_changed();
        self.predict_on = on;
        if self.layout == Layout::Flypy {
            if !self.flypy.en_run.is_empty() {
                self.recompute_pred();
                return self.handled();
            }
            if !self.flypy.is_empty() {
                return self.refresh_flypy_preserving_selection();
            }
            return self.handled();
        }
        if !on {
            self.drop_units(); // the units' only way out is the row (docs/spec/prediction.md §6)
            self.close_row_window();
            self.clear_pred();
        }
        self.recompute_pred(); // clears first; returns empty while off
        self.handled()
    }

    /// Orientation of the candidate windows that open from now on (default horizontal; docs/spec/macos-shell.md §8.6.2). A candidate window already open keeps the orientation it opened with. A prediction row has no opening
    /// and follows the setting on every output (docs/spec/macos-shell.md §8.6.4), so a row on screen is re-rendered in the new orientation in
    /// the returned snapshot; with a candidate window open or nothing shown the snapshot equals the output before the call.
    pub fn set_candidate_vertical(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.cand_vertical = on;
        self.handled()
    }

    /// docs/spec/keys-and-composition.md §6.1: the candidate range of Space and Down under key scheme 0 and 2 (default off). On takes rule 15d's range;
    /// key scheme 1 always does. A window already open keeps the range it opened with, so the snapshot equals the output before the call.
    pub fn set_candidate_forward(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.candidate_forward = on;
        self.handled()
    }

    /// `SELECTION_LETTERS` pick candidates like the digits (default off). Nothing shown changes but `Output::letters`.
    pub fn set_selection_letters(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.selection_letters = on;
        self.handled()
    }

    /// Nothing shown changes. `Ctrl+\` is not one of these keys and stays key scheme 0's (rule 2).
    pub fn set_ctrl_punct(&mut self, keys: CtrlPunct) -> Result<Output, EngineError> {
        self.setting_changed();
        self.ctrl_punct = keys;
        self.handled()
    }

    /// Under key scheme 1 on the Zhuyin layouts, Shift+symbol types the full-width mark of key scheme 0 (default off: half-width).
    pub fn set_shift_punct_full(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.shift_punct_full = on;
        self.handled()
    }

    /// An open leader or symbol table closes when the new value has none.
    pub fn set_backtick_key(&mut self, key: BacktickKey) -> Result<Output, EngineError> {
        self.setting_changed();
        self.backtick_key = key;
        self.backtick_leader &= self.leader_key_on(self.key_scheme == 1);
        if key != BacktickKey::Symbols && self.symbols_open() {
            self.cands = None;
        }
        self.handled()
    }

    /// On the Zhuyin layouts, Shift+letter puts that one letter into a composition with nothing unfinished (default off).
    pub fn set_shift_letter_unit(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.shift_letter_unit = on;
        self.handled()
    }

    /// Under key scheme 1 on the Zhuyin layouts, letters, digits, symbols and spaces typed as themselves are full-width (default off). The shell
    /// keeps the state of each document and sets it before every key; `Shift+Space` changes it in `Output::full_width`. Nothing composed changes.
    pub fn set_full_width(&mut self, on: bool) {
        self.full_width = on;
    }

    pub(in crate::engine) fn fw(&self) -> bool {
        self.full_width && self.key_scheme == 1 && matches!(self.layout, Layout::Standard | Layout::Eten)
    }

    pub(in crate::engine) fn ctrl_punct_on(&self, ms: bool) -> bool {
        match self.ctrl_punct {
            CtrlPunct::Scheme => ms,
            CtrlPunct::FullWidth => true,
            CtrlPunct::Pass => false,
        }
    }

    pub(in crate::engine) fn leader_key_on(&self, ms: bool) -> bool {
        match self.backtick_key {
            BacktickKey::Scheme => ms,
            BacktickKey::Dot | BacktickKey::Symbols => false,
            BacktickKey::Leader => true,
        }
    }

    /// The key scheme (docs/spec/keys-and-composition.md §4.1, the `m` rows; default 0): 0 the rules as they are, 1 the Microsoft Zhuyin habits of the Windows text service.
    /// Any other value changes nothing and gives `Ok(None)`. Changing `key_scheme` clears an active `PunctPopup::Leader`
    /// (and scheme-1 `backtick_leader` / `pend_tone` when switching away from 1), while any open candidate window stays latched to the scheme it opened with.
    pub fn set_key_scheme(&mut self, scheme: u32) -> Result<Option<Output>, EngineError> {
        if scheme > 1 {
            return Ok(None);
        }
        self.setting_changed();
        // The tone-key hold exists under scheme 1 only, and the leader where `leader_key_on` gives it (`dispatch_key` asserts it).
        if scheme != 1 {
            self.pend_tone = None;
        }
        self.backtick_leader &= self.leader_key_on(scheme == 1);
        if matches!(self.punct_popup, Some(PunctPopup::Leader { .. })) && self.key_scheme != scheme as u8 {
            self.punct_popup = None;
        }
        self.key_scheme = scheme as u8;
        self.handled().map(Some)
    }

    /// Whether a vertical candidate window opened under `key_scheme == 1` expands into 3×9 columns on Tab / Shift+Tab / Right (default false).
    /// Latched on window open (`Cands::win_expand`); an open window keeps the setting it opened with.
    pub fn set_vertical_expand(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.vertical_expand = on;
        self.handled()
    }

    /// The punctuation layout (docs/spec/keys-and-composition.md §8.1; default 0): 0 Apple Zhuyin's keys, 1 McBopomofo's (ten cells differ, `SHIFT_PUNCT_1` and
    /// `PLAIN_PUNCT_1`), 3 Pinyin/Shuangpin's (`SHIFT_PUNCT_3`, `PLAIN_PUNCT_3`; active under `Layout::Flypy` / `Layout::Pinyin` with `key_scheme != 1`, falling back on Zhuyin layouts to 0).
    /// Any other value changes nothing and gives `Ok(None)`. The next key reads it; nothing shown changes, so the snapshot equals the output before the call.
    pub fn set_punct_layout(&mut self, layout: u32) -> Result<Option<Output>, EngineError> {
        if !matches!(layout, 0 | 1 | 3) {
            return Ok(None);
        }
        self.setting_changed();
        self.punct_layout = layout as u8;
        self.handled().map(Some)
    }

    /// Partial half-width punctuation mask (bits 0..=26, `HALF_PUNCT_ALL_MASK`; default 0). Any bit outside `HALF_PUNCT_ALL_MASK`
    /// changes nothing and gives `Ok(None)` (the C ABI's 2). The next key reads it; nothing shown changes, so the snapshot equals
    /// the output before the call.
    pub fn set_half_punct(&mut self, mask: u32) -> Result<Option<Output>, EngineError> {
        if mask & !HALF_PUNCT_ALL_MASK != 0 {
            return Ok(None);
        }
        self.setting_changed();
        self.half_punct_mask = mask;
        self.handled().map(Some)
    }

    /// Whether a non-advancing symbol opens a new unfinished unit (default off, docs/spec/prediction.md §6).
    /// Turning it off with two or more units drops them all (as Esc does); otherwise nothing changes. Returns the snapshot.
    pub fn set_abbreviation(&mut self, on: bool) -> Result<Output, EngineError> {
        self.cancel_pred_preview()?;
        self.catch_up_pred();
        self.setting_changed();
        self.abbr = on;
        if !on {
            self.drop_units();
            self.sync_shadow();
        } else {
            let flushed = self.digit_flush()?; // docs/spec/english-mixed.md §1.1, §11: the buffered digits become tokens
            self.clear_shadow(); // docs/spec/english-mixed.md §1.2: the two are exclusive
            self.close_english_row_window();
            return self.settle_with(flushed);
        }
        self.handled()
    }

    /// Whether each prediction query skips candidates whose character count exceeds the queried unit count (default off;
    /// docs/spec/prediction.md §3.3, §7). Recomputes the prediction row when the composition is non-empty and prediction is
    /// on; otherwise only remembers `on`. Returns the snapshot.
    pub fn set_candidate_length_cap(&mut self, on: bool) -> Result<Output, EngineError> {
        self.cancel_pred_preview()?;
        self.catch_up_pred();
        self.setting_changed();
        self.cand_len_cap = on;
        if self.layout == Layout::Flypy {
            if !self.flypy.raw_buf.is_empty() && self.predict_on {
                return self.refresh_flypy_preserving_selection();
            }
            return self.handled();
        }
        if !self.composition_empty() && self.predict_on {
            self.recompute_pred();
        }
        self.handled()
    }

    /// docs/spec/english-mixed.md §17: show the raw keys of an unfinished syllable where English mixing records them.
    /// Returns the snapshot without changing parsing, candidates, prediction work or rerank work. Commit sends what is shown.
    pub fn set_english_raw_preedit(&mut self, on: bool) -> Result<Output, EngineError> {
        self.english_raw_preedit = on;
        self.handled()
    }

    /// zhen-mixed (docs/spec/english-mixed.md §1.1): the switch, default off. Takes effect only with the standard layout and the
    /// abbreviation composer off (`shadow_on`). Off clears the shadow and
    /// keeps an open English run as a token. Returns the snapshot.
    pub fn set_english(&mut self, on: bool) -> Result<Output, EngineError> {
        self.cancel_pred_preview()?;
        self.catch_up_pred();
        self.english = on;
        self.setting_changed();
        if self.layout == Layout::Flypy {
            if !on {
                self.clear_pred();
                if !self.flypy.en_run.is_empty() {
                    self.flypy_end_run();
                }
            }
            if !self.flypy.raw_buf.is_empty() {
                return self.refresh_flypy_preserving_selection();
            }
            return self.handled();
        }
        if !on {
            let flushed = self.digit_flush()?; // docs/spec/english-mixed.md §1.1, §11: the buffered digits become tokens
            self.clear_shadow();
            self.close_english_row_window();
            return self.settle_with(flushed);
        }
        self.sync_shadow();
        self.handled()
    }

    /// Fuzzy input (docs/spec/decoder.md §6): `flags` bits 0-3 are the sound pairs (ㄣ/ㄥ, ㄓ/ㄗ, ㄔ/ㄘ, ㄕ/ㄙ), bit 4 the
    /// adjacent-key slips, bit 5 the one-symbol slips (docs/spec/decoder.md §6); default 0, and 0 changes nothing. Bits 4 and 5 only decide whether
    /// `finish_syllable` accepts a syllable the lexicon lacks; a syllable already accepted is decoded whatever the flags say, except that bit 5 changes
    /// which table reads it: when the flags change so that the table reading an accepted syllable changes (bit 5 turned off, or turned on without
    /// bit 4), every such syllable of the composition (not under a fixed word) is first stored as the lexicon reading it is shown as now, so the
    /// composition keeps its text and a syllable only the old table knew never has no path. Recomputes the composition and returns the
    /// snapshot, like `set_demote`; on a decode failure the engine resets itself. Bits above 5 are ignored here (the C ABI refuses them).
    pub fn set_fuzzy(&mut self, flags: u32) -> Result<Output, EngineError> {
        self.setting_changed();
        self.invalidate();
        let new = flags & FUZZY_ALL;
        let (old_eff, new_eff) = (self.effective_fuzzy(), effective_fuzzy_for(self.layout, new));
        let leaves = old_eff & FUZZY_ONE_SYM != 0 && new_eff & FUZZY_ONE_SYM == 0;
        let enters = (old_eff & FUZZY_ONE_SYM == 0 || old_eff & FUZZY_ADJACENT != 0)
            && new_eff & FUZZY_ONE_SYM != 0
            && new_eff & FUZZY_ADJACENT == 0;
        if (leaves || enters) && self.freeze_unknown_syllables(old_eff) {
            self.cands = None;
        }
        self.fuzzy = new;
        self.clear_pred();
        if let Err(e) = self.refresh() {
            self.clear_all();
            return Err(e);
        }
        self.handled()
    }

    /// The flags the decoder, the window and the learning guard read (`effective_fuzzy_for`).
    pub(in crate::engine) fn effective_fuzzy(&self) -> u32 {
        effective_fuzzy_for(self.layout, self.fuzzy)
    }

    /// The learning guard's positions (docs/spec/learning.md §4.5): the syllables of the composition that stand there only because bit 5
    /// accepted them, i.e. no lexicon syllable, no punctuation or English token, no sandhi or neutral one (the position table marks those unaccepted). Never one
    /// the user chose from the window (that rewrites the syllable to the lexicon reading). All false without bit 5, so with the flags 0 and 16 nothing of learning changes.
    pub(in crate::engine) fn bit5_unknown(&self) -> Vec<bool> {
        if self.effective_fuzzy() & FUZZY_ONE_SYM == 0 {
            return vec![false; self.syls.len()];
        }
        let t3 = self.t3();
        (0..self.syls.len())
            .map(|i| {
                !self.is_punct(i) && !self.lex.has_syllable(&self.syls[i]) && !t3.get(i).is_some_and(|p| p.unaccepted)
            })
            .collect()
    }

    /// `set_fuzzy`'s rewrite: each syllable of the composition the lexicon lacks (not under a fixed word, no punctuation or English token, no sandhi one) is
    /// stored as the lexicon reading the decode under `old_eff` shows it as (`path_readings_with_fuzzy`); one the path does not cover through a table
    /// (a learned word's) falls back to its first adjacent, then one-symbol, alternative. Returns whether a syllable changed.
    pub(in crate::engine) fn freeze_unknown_syllables(&mut self, old_eff: u32) -> bool {
        let t3 = self.t3();
        let unknown = |i: usize| {
            !self.fixed.iter().any(|f| f.start <= i && i < f.end)
                && !self.is_punct(i)
                && !t3.get(i).is_some_and(|x| x.unaccepted)
                && !self.lex.has_syllable(&self.syls[i])
        };
        let mut edits: Vec<(usize, String)> = Vec::new();
        for (p, s) in self.path.iter().zip(self.path_starts()) {
            if p.is_punct || !(s..s + p.syllables).any(unknown) {
                continue;
            }
            let used = self.lex.path_readings_with_fuzzy(
                &self.syls[s..s + p.syllables],
                [(p.word.as_str(), p.syllables)],
                &t3[s..s + p.syllables],
                old_eff,
            );
            for i in (s..s + p.syllables).filter(|&i| unknown(i)) {
                let now = &used[i - s];
                if self.lex.has_syllable(now) {
                    edits.push((i, now.clone()));
                } else if let Some(a) = self.lex.adjacent_alts(now).first().or(self.lex.one_sym_alts(now).first()) {
                    edits.push((i, a.to_string()));
                }
            }
        }
        for (i, to) in &edits {
            self.syls[*i] = to.clone();
        }
        !edits.is_empty()
    }

    /// Third-tone and colloquial sandhi (docs/spec/decoder.md §6.6, §8.7, docs/spec/keys-and-composition.md §3.2): on (the default), `finish_syllable` accepts
    /// an unaccepted syllable and a neutral syllable K takes, the decoder and the window read the sandhi and the neutral source, and the `colloq` rows of the
    /// lexicon are read. Off, the position table is empty and those rows are not read; every unaccepted syllable or neutral tail the composition holds (not
    /// under a fixed word) is stored as its third tone Xˇ, as a window pick rewrites a span to the lexicon reading, any other neutral syllable K took as the
    /// best-scoring of X, Xˊ, Xˇ, Xˋ, and a fixed word only the `colloq` rows have is unfixed, so the composition keeps a path. Recomputes the composition and
    /// returns the snapshot, like `set_fuzzy`; on a decode failure the engine resets itself.
    pub fn set_tone3(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        self.invalidate();
        if self.tone3 && !on {
            // A fixed word only the colloquial rows have under its reading (docs/spec/decoder.md §8.7) is no word of the lexicon read with the switch off: unfixed,
            // so its syllables are free like the rest.
            let (syls, lex) = (&self.syls, &self.lex);
            self.fixed.retain(|f| {
                let r = &syls[f.start..f.end];
                lex.has(r, &f.word) || !lex.has_with(r, &f.word, true)
            });
            // The rule reads the syllables as typed: an earlier rewrite to Xˇ must not change whether the previous one rose.
            let orig = self.syls.clone();
            for i in 0..self.syls.len() {
                let s = &orig[i];
                let fixed = self.fixed.iter().any(|f| f.start <= i && i < f.end);
                if fixed {
                    continue;
                }
                // The neutral tail the sandhi rule took (after a second tone) is stored as Xˇ, as before K; any other neutral syllable K took as its best alternative.
                let prev_rises =
                    i.checked_sub(1).is_some_and(|j| orig[j].ends_with('ˊ') && !orig[j].starts_with(PUNCT_PREFIX));
                if crate::tone3::unaccepted(&self.lex, s) || (prev_rises && crate::tone3::unaccepted_tail(&self.lex, s))
                {
                    if let Some(t) = crate::tone3::third(s) {
                        self.syls[i] = t;
                    }
                } else if let Some(t) = self.neutral_best(s) {
                    self.syls[i] = t;
                }
            }
        }
        self.tone3 = on;
        self.clear_pred();
        if let Err(e) = self.refresh() {
            self.clear_all();
            return Err(e);
        }
        self.handled()
    }

    /// Whether third-tone sandhi is on (`set_tone3`).
    pub fn tone3(&self) -> bool {
        self.tone3
    }

    /// Whether the colloquial rows are read (docs/spec/decoder.md §8.7): the switch on and a model loaded, as the decoder reads them.
    pub(in crate::engine) fn colloq_on(&self) -> bool {
        self.tone3 && self.lm.is_some()
    }

    /// K (docs/spec/keys-and-composition.md §3.2 (2)): for ˙X without a one-syllable entry, the one of X, Xˊ, Xˇ, Xˋ whose best one-syllable entry scores
    /// highest (the earlier one on a tie); `None` when `syl` is no such syllable.
    pub(in crate::engine) fn neutral_best(&self, syl: &str) -> Option<String> {
        if !crate::tone3::neutral_single(&self.lex, syl) {
            return None;
        }
        let top = |t: &String| self.lex.entries(std::slice::from_ref(t)).first().map(|e| e.1);
        let mut best: Option<(f64, String)> = None;
        for t in crate::tone3::four(syl)? {
            if let Some(sc) = top(&t).filter(|&sc| best.as_ref().is_none_or(|b| sc > b.0)) {
                best = Some((sc, t));
            }
        }
        best.map(|b| b.1)
    }

    /// The position table of the composition (docs/spec/decoder.md §6.6), the one function the evaluation CLI calls too.
    pub(in crate::engine) fn t3(&self) -> Vec<crate::tone3::Pos> {
        crate::tone3::positions(&self.syls, &self.lex, self.tone3)
    }

    /// docs/spec/english-mixed.md §1.1, §1.2, §3.2: the switch "a key over a symbol already in its column is English" (rule 9; default on). Only where
    /// `shadow_on`. Nothing is open that the switch could close: an English run is text and stays. Returns the snapshot.
    pub fn set_english_overwrite(&mut self, on: bool) -> Result<Output, EngineError> {
        self.english_overwrite = on;
        self.setting_changed();
        self.handled()
    }

    /// The Shift+letter that opens an English run shows in lower case (default off). An open run keeps the setting it opened with.
    pub fn set_english_lower_first(&mut self, on: bool) -> Result<Output, EngineError> {
        self.english_lower_first = on;
        self.handled()
    }

    /// docs/spec/english-mixed.md §11 as docs/spec/english-mixed.md §1.1, §1.2, §3.2 changes it: the key-order switch (default on) covers the keys out of
    /// column order (rule 9) and the tone key that makes a syllable the lexicon lacks (rule 10). Only where `shadow_on`; an English
    /// run is text and stays. Returns the snapshot.
    pub fn set_english_key_order(&mut self, on: bool) -> Result<Output, EngineError> {
        self.english_key_order = on;
        self.setting_changed();
        self.handled()
    }

    /// docs/spec/english-mixed.md §1.1, §3.2: the reversal guard (default on). On, a key in a column before a filled one goes into its column
    /// (Apple Zhuyin), so trigger (b) never fires; (a) overwrite and (c) are untouched. Returns the snapshot.
    pub fn set_english_reversal_guard(&mut self, on: bool) -> Result<Output, EngineError> {
        self.english_reversal_guard = on;
        self.setting_changed();
        self.handled()
    }

    /// docs/spec/english-mixed.md §1.1, §7.3, §12: opt-in toggle (default off) giving whole-run (`d == 0`) column-reordered closing
    /// digit-row syllables zero reorder penalty (`penalty = 0.0`) when `english_reversal_guard` and `digits_active` are on; `d >= 1`
    /// and late rejoin stay unchanged. Returns the snapshot.
    pub fn set_digit_reorder_zhuyin_first(&mut self, on: bool) -> Result<Output, EngineError> {
        self.digit_reorder_zhuyin_first = on;
        self.setting_changed();
        self.handled()
    }

    /// Switching to ASCII accepts an active preview, closes a passive row or window, flushes digits and handles the unfinished
    /// syllable (with English mixing on its shadow keys open the English run, as Shift+letter does; with it off the syllable is dropped,
    /// as Esc drops it). Without a syllable the run opens with the first
    /// character. `off` ends an open run as a token (no space) and the usual rules return. An empty composition only records the
    /// state. Returns the snapshot (`commit` is what a unit that reaches `MAX_SYLLABLES` sent).
    pub fn set_ascii(&mut self, on: bool) -> Result<Output, EngineError> {
        self.setting_changed();
        if self.ascii == on {
            return self.handled();
        }
        if on && self.ascii_on() && self.pred_preview.is_some() {
            self.cap_snapshot();
            let commit = self.accept_pred_preview()?;
            self.cap_freeze()?;
            self.ascii = true;
            return Ok(self.view(true, commit));
        }
        self.ascii = on;
        if on {
            self.run = self.take_run_shown();
            self.flypy.en_run = self.flypy.take_en_run_shown();
        }
        if self.layout == Layout::Flypy {
            if on {
                self.backtick_leader = false;
                self.punct_popup = None;
                self.cands = None;
                self.clear_pred();
                if !self.flypy.raw_buf.is_empty() {
                    let trailing = self.flypy_confirm_decoded_and_take_trailing();
                    if self.english {
                        for ch in trailing.chars() {
                            self.flypy_run_push(ch);
                        }
                    }
                }
            } else if !self.flypy.en_run.is_empty() {
                self.flypy_end_run();
            }
            return self.handled();
        }
        if self.layout == Layout::Pinyin {
            if on {
                self.punct_popup = None;
            }
            return self.handled();
        }
        if on {
            self.close_backtick();
        }
        if !on {
            return self.settle_run();
        }
        // Where the ASCII state is not available (Eten, abbreviation composer) the engine keeps no English run in a composition: only the
        // state is recorded, the composition stays as it is and the ASCII branch of `dispatch_key` does not apply (the shell sends the
        // composition first, docs/spec/keys-and-composition.md §9.2).
        if !self.ascii_on() {
            return self.handled();
        }
        self.cands = None;
        self.clear_pred();
        let (commit, _) = self.digit_flush()?;
        if self.pend.iter().any(Option::is_some) {
            // English mixing off: there is no key record, and the unfinished syllable is dropped (docs/spec/keys-and-composition.md §9.3 step 3).
            let mixing = self.shadow_on();
            let keep = std::mem::take(&mut self.typed);
            self.clear_pend();
            if mixing {
                self.open_run(keep);
                self.run_ascii = true;
                if self.run_divides() {
                    self.refresh()?;
                }
            }
        }
        Ok(self.view(true, commit))
    }

    /// Test hook (docs/spec/prediction.md §3.5): false leaves the English completions out of the row of an open run; the mixed words stay.
    #[doc(hidden)]
    pub fn set_english_complete(&mut self, on: bool) {
        self.en_complete = on;
    }

    /// Test and tool hook (docs/spec/english-mixed.md §8): the table (shared across engines), or none.
    #[doc(hidden)]
    pub fn set_english_next(&mut self, table: Option<Arc<EnglishTable>>) {
        self.en_table = table;
        self.en_words = None; // the cache belongs to the table
        self.en_cache(); // built now, not at the first key (a table and a model)
        self.clear_pred();
        self.pred_dirty = true;
    }

    /// Test and tool hook: read `english-next.tsv` at `path`; an error message (nothing changes) when it is missing or does not parse.
    #[doc(hidden)]
    pub fn load_english_next(&mut self, path: &Path) -> Result<(), String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("english-next table: cannot read file ({:?})", e.kind()))?;
        self.set_english_next(Some(Arc::new(EnglishTable::parse(&text).map_err(|e| e.to_string())?)));
        Ok(())
    }
}
