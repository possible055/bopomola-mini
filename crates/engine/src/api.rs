use crate::engine::{
    AssetMode, Engine, EngineError, Key, Layout, Output, PredJob, PredResult, RerankJob, RerankResult, Shared,
};
pub use crate::engine::{BacktickKey, CtrlPunct, PredTrace, RerankOutcome, RerankTrace, StretchTrace};
use crate::flypy::ShuangpinScheme;
use crate::lm::Profile;
pub use crate::tinylm::trace::{
    TinyLmTraceStats, acquire as acquire_debug_trace, is_enabled as is_debug_trace_enabled,
    release as release_debug_trace, selected_kernel_name as tinylm_kernel_name, set_enabled as set_debug_trace_enabled,
};
use crate::tinylm::{ActiveBackend, Backend, BackendFallback, InferenceBackend, RerankLevel, RerankThreads};
#[cfg(feature = "bench-isa")]
use crate::tinylm::{BenchLoadError, IsaOverride};
use crate::user_words::UserWords;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Built-in Windows punctuation candidate table (preserves `DEFAULT_PUNCT`, adds `……`/`⋯⋯`/`…`/`——`/`—` and `MS_DEFAULT_PUNCT` rows).
pub const WINDOWS_PUNCT_TABLE: &str = concat!(
    "，\t〈\t《\t︿\t︽\n",
    "。\t．\t〉\t》\t﹀\t︾\t……\t⋯⋯\t…\n",
    "：\t；\n",
    "「\t『\t《\t〔\t｛\t〈\t【\t〖\n",
    "」\t』\t》\t〕\t｝\t〉\t】\t〗\n",
    "、\t＼\t／\t——\t—\n",
    "『\t「\t《\t〔\t｛\t〈\t【\t〖\n",
    "』\t」\t》\t〕\t｝\t〉\t】\t〗\n",
    "‘\t’\n",
    "“\t”\n",
    "～\t——\t—\n",
    "【\t「\t『\t（\t《\t〔\t｛\t〈\t〖\n",
    "】\t」\t』\t）\t》\t〕\t｝\t〉\t〗\n",
    "；\t：\n",
    "｛\t（\t「\t『\t【\t《\t〔\t〈\n",
    "｝\t）\t」\t』\t】\t》\t〕\t〉\n",
    "［\t「\t『\t【\t（\t《\t〔\t｛\t〈\n",
    "］\t」\t』\t】\t）\t》\t〕\t｝\t〉\n",
);

/// Read-only, shareable model and lexicon assets (loaded once, reused across engine rebuilds).
pub struct Assets {
    pub(crate) shared: Shared,
    pub(crate) install_dir: PathBuf,
    pub(crate) mode: AssetMode,
}

impl Assets {
    /// Loads the core lexicon and paired model bundle from `install_dir`.
    pub fn load(install_dir: &Path, mode: AssetMode) -> Result<Arc<Assets>, EngineError> {
        Self::load_with_options(install_dir, mode, InferenceBackend::Rust, RerankThreads::Single)
    }

    pub fn load_with_options(
        install_dir: &Path,
        mode: AssetMode,
        request: InferenceBackend<'_>,
        threads: RerankThreads,
    ) -> Result<Arc<Self>, EngineError> {
        let lex_dir = install_dir.join("data/lexicon");
        let lm_dir = install_dir.join("data/lm");
        let packs_dir = install_dir.join("data/packs");
        let mut eng = Engine::new_with_mode(&lex_dir, Layout::Standard, Some((&packs_dir, 0)), mode)?;
        eng.load_lm(&lm_dir.join("bigram.sjlm"))?;
        eng.load_tinylm_with_backend(&lm_dir.join("tinylm.sjtl"), request, threads)?;
        eng.finish_model_bundle(&lm_dir)?;
        let shared = eng.share().ok_or(EngineError::Internal)?;
        Ok(Arc::new(Assets { shared, install_dir: install_dir.to_path_buf(), mode }))
    }

    #[cfg(feature = "bench-isa")]
    pub fn load_with_bench_options(
        install_dir: &Path,
        mode: AssetMode,
        request: InferenceBackend<'_>,
        isa: IsaOverride,
        threads: RerankThreads,
    ) -> Result<Arc<Self>, BenchLoadError> {
        let lex_dir = install_dir.join("data/lexicon");
        let lm_dir = install_dir.join("data/lm");
        let packs_dir = install_dir.join("data/packs");
        let mut eng = Engine::new_with_mode(&lex_dir, Layout::Standard, Some((&packs_dir, 0)), mode)
            .map_err(BenchLoadError::Engine)?;
        eng.load_lm(&lm_dir.join("bigram.sjlm"))
            .map_err(|e| eng.predidx_error().map_or(BenchLoadError::Engine(e), BenchLoadError::PredictionIndex))?;
        eng.load_tinylm_with_bench_backend(&lm_dir.join("tinylm.sjtl"), request, isa, threads)?;
        eng.finish_model_bundle(&lm_dir).map_err(BenchLoadError::Engine)?;
        let shared = eng.share().ok_or(BenchLoadError::Engine(EngineError::Internal))?;
        Ok(Arc::new(Assets { shared, install_dir: install_dir.to_path_buf(), mode }))
    }

    pub fn active_isa_name(&self) -> &'static str {
        self.shared.tinylm().map_or("none", |model| model.active_isa_name())
    }

    pub fn rerank_threads(&self) -> Option<RerankThreads> {
        self.shared.tinylm().and_then(|model| model.rerank_threads())
    }

    pub fn backend_status(&self) -> (ActiveBackend, Option<BackendFallback>) {
        self.shared.tinylm().map_or((ActiveBackend::Rust, None), |model| (model.active_backend(), model.fallback))
    }

    pub fn tinylm_backend(&self) -> Backend {
        self.shared.tinylm_backend()
    }

    pub fn install_dir(&self) -> &Path {
        &self.install_dir
    }

    pub fn mode(&self) -> AssetMode {
        self.mode
    }
}

/// Settings that require rebuilding the `Engine` (lexicon composition). The asset mode is not one of them: an engine
/// takes it from the `Assets` it is built on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct BuildConfig {
    pub layout: Layout,
    pub packs: u32,
}

impl BuildConfig {
    pub const fn new(layout: Layout, packs: u32) -> Self {
        Self { layout, packs }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyConfig {
    pub key_scheme: u32,
    pub space_behavior: u32,
    pub ctrl_punct: CtrlPunct,
    pub shift_punct_full: bool,
    pub backtick: BacktickKey,
    pub shift_letter_unit: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PunctConfig {
    pub punct_layout: u32,
    pub half_punct_mask: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CandidateConfig {
    pub vertical: bool,
    pub forward: bool,
    pub letters: bool,
    pub prediction: bool,
    pub abbreviation: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct EnglishConfig {
    pub enabled: bool,
    pub reversal_guard: bool,
    pub key_order: bool,
    pub overwrite: bool,
    pub raw_preedit: bool,
    pub lower_first: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ToleranceConfig {
    pub fuzzy: u32,
    pub tone3_sandhi: bool,
}

/// Settings that can be applied in place without rebuilding the `Engine`.
#[derive(Clone)]
pub struct LiveConfig {
    pub keys: KeyConfig,
    pub punct: PunctConfig,
    pub candidates: CandidateConfig,
    pub english: EnglishConfig,
    pub tolerance: ToleranceConfig,
    pub shuangpin: Arc<ShuangpinScheme>,
    pub user_words: Arc<UserWords>,
    pub rerank: Option<RerankLevel>,
    pub demote_sensitive: bool,
    pub profile: Profile,
}

impl PartialEq for LiveConfig {
    fn eq(&self, other: &Self) -> bool {
        self.keys == other.keys
            && self.punct == other.punct
            && self.candidates == other.candidates
            && self.english == other.english
            && self.tolerance == other.tolerance
            && self.shuangpin.generation() == other.shuangpin.generation()
            && self.user_words.generation() == other.user_words.generation()
            && self.rerank == other.rerank
            && self.demote_sensitive == other.demote_sensitive
            && self.profile == other.profile
    }
}

/// Per-key context supplied by the host (already filtered by privacy/token gates).
/// `left_context`: `None` preserves the existing left context (Key 2+ of a composition);
/// `Some("")` explicitly clears it; `Some(text)` sets it to `text`.
pub struct KeyContext<'a> {
    pub left_context: Option<&'a str>,
    pub allow_learning: bool,
}

/// Background work handed out by `Engine::take_job`.
pub enum BackgroundJob {
    Rerank(RerankJob),
    Predict(PredJob),
}

/// Completed background work passed back to `Engine::apply_job`.
pub enum JobResult {
    Rerank(RerankResult),
    Predict(PredResult),
}

impl Engine {
    /// Builds a new `Engine` from shared `Assets`, `BuildConfig`, and `LiveConfig`.
    pub fn from_assets(assets: &Assets, build: &BuildConfig, live: &LiveConfig) -> Result<Engine, EngineError> {
        let packs_dir = assets.install_dir.join("data/packs");
        let mut eng = Engine::new_shared(&assets.shared, build.layout, Some((&packs_dir, build.packs)))?;
        eng.set_pred_async(true);
        let _ = eng.set_vertical_expand(true)?;
        let _ = eng.set_punctuation(WINDOWS_PUNCT_TABLE);
        eng.apply(live)?;
        Ok(eng)
    }

    /// Applies a `LiveConfig` snapshot in place.
    pub fn apply(&mut self, live: &LiveConfig) -> Result<(), EngineError> {
        self.apply_live(None, live)
    }

    /// Applies only fields that changed between `old` and `live` without clearing active composition unnecessarily.
    pub fn apply_changes(&mut self, old: &LiveConfig, live: &LiveConfig) -> Result<(), EngineError> {
        self.apply_live(Some(old), live)
    }

    fn apply_live(&mut self, old: Option<&LiveConfig>, live: &LiveConfig) -> Result<(), EngineError> {
        if old.is_none_or(|o| o.keys.key_scheme != live.keys.key_scheme) {
            self.set_key_scheme(live.keys.key_scheme)?.ok_or(EngineError::Internal)?;
        }
        if old.is_none_or(|o| o.keys.space_behavior != live.keys.space_behavior) {
            self.set_space_behavior(live.keys.space_behavior)?;
        }
        if old.is_none_or(|o| o.keys.ctrl_punct != live.keys.ctrl_punct) {
            self.set_ctrl_punct(live.keys.ctrl_punct)?;
        }
        if old.is_none_or(|o| o.keys.shift_punct_full != live.keys.shift_punct_full) {
            self.set_shift_punct_full(live.keys.shift_punct_full)?;
        }
        if old.is_none_or(|o| o.keys.backtick != live.keys.backtick) {
            self.set_backtick_key(live.keys.backtick)?;
        }
        if old.is_none_or(|o| o.keys.shift_letter_unit != live.keys.shift_letter_unit) {
            self.set_shift_letter_unit(live.keys.shift_letter_unit)?;
        }

        if old.is_none_or(|o| o.punct.punct_layout != live.punct.punct_layout) {
            self.set_punct_layout(live.punct.punct_layout)?.ok_or(EngineError::Internal)?;
        }
        if old.is_none_or(|o| o.punct.half_punct_mask != live.punct.half_punct_mask) {
            self.set_half_punct(live.punct.half_punct_mask)?.ok_or(EngineError::Internal)?;
        }

        if old.is_none_or(|o| o.candidates.vertical != live.candidates.vertical) {
            self.set_candidate_vertical(live.candidates.vertical)?;
        }
        if old.is_none_or(|o| o.candidates.forward != live.candidates.forward) {
            self.set_candidate_forward(live.candidates.forward)?;
        }
        if old.is_none_or(|o| o.candidates.letters != live.candidates.letters) {
            self.set_selection_letters(live.candidates.letters)?;
        }
        if old.is_none_or(|o| o.candidates.prediction != live.candidates.prediction) {
            self.set_prediction(live.candidates.prediction)?;
        }
        if old.is_none_or(|o| o.candidates.abbreviation != live.candidates.abbreviation) {
            self.set_abbreviation(live.candidates.abbreviation)?;
        }

        if old.is_none_or(|o| o.english.enabled != live.english.enabled) {
            self.set_english(live.english.enabled)?;
        }
        if old.is_none_or(|o| o.english.reversal_guard != live.english.reversal_guard) {
            self.set_english_reversal_guard(live.english.reversal_guard)?;
        }
        if old.is_none_or(|o| o.english.key_order != live.english.key_order) {
            self.set_english_key_order(live.english.key_order)?;
        }
        if old.is_none_or(|o| o.english.overwrite != live.english.overwrite) {
            self.set_english_overwrite(live.english.overwrite)?;
        }
        if old.is_none_or(|o| o.english.raw_preedit != live.english.raw_preedit) {
            self.set_english_raw_preedit(live.english.raw_preedit)?;
        }
        if old.is_none_or(|o| o.english.lower_first != live.english.lower_first) {
            self.set_english_lower_first(live.english.lower_first)?;
        }

        if old.is_none_or(|o| o.tolerance.fuzzy != live.tolerance.fuzzy) {
            self.set_fuzzy(live.tolerance.fuzzy)?;
        }
        if old.is_none_or(|o| o.tolerance.tone3_sandhi != live.tolerance.tone3_sandhi) {
            self.set_tone3(live.tolerance.tone3_sandhi)?;
        }

        if old.is_none_or(|o| o.demote_sensitive != live.demote_sensitive) {
            self.set_demote(live.demote_sensitive)?;
        }
        match (old.map(|o| o.rerank), live.rerank) {
            (None | Some(None), Some(level)) => {
                self.set_rerank(true)?;
                self.set_rerank_level(level)?;
            }
            (Some(Some(old_l)), Some(new_l)) if old_l != new_l => {
                self.set_rerank_level(new_l)?;
            }
            (None | Some(Some(_)), None) => {
                self.set_rerank(false)?;
            }
            _ => {}
        }
        if old.is_none_or(|o| o.profile != live.profile) {
            self.set_profile(live.profile)?;
        }
        if old.is_none_or(|o| o.shuangpin.generation() != live.shuangpin.generation())
            && self.shuangpin_scheme().generation() != live.shuangpin.generation()
        {
            self.apply_shuangpin_scheme(Arc::clone(&live.shuangpin));
        }
        self.set_user_words(Arc::clone(&live.user_words));
        Ok(())
    }

    /// Handles a key press with per-key context (`left_context`, `allow_learning`).
    pub fn handle_key(&mut self, key: Key, cx: &KeyContext<'_>) -> Result<Output, EngineError> {
        self.set_learning(cx.allow_learning);
        if let Some(left) = cx.left_context {
            self.set_left_context(left);
        }
        self.key(key)
    }

    /// Picks a candidate/prediction index with the caller's learning gate.
    pub fn pick_with_context(&mut self, index: usize, allow_learning: bool) -> Result<Option<Output>, EngineError> {
        self.set_learning(allow_learning);
        self.pick(index)
    }

    /// Switches ASCII mode with the caller's learning gate.
    pub fn set_ascii_with_context(&mut self, on: bool, allow_learning: bool) -> Result<Output, EngineError> {
        self.set_learning(allow_learning);
        self.set_ascii(on)
    }

    /// Takes the next pending background job (semantic rerank takes priority over prediction).
    pub fn take_job(&mut self) -> Option<BackgroundJob> {
        if let Some(job) = self.take_rerank_job() {
            return Some(BackgroundJob::Rerank(job));
        }
        self.take_pred_job().map(BackgroundJob::Predict)
    }

    /// Applies the result of a completed background job.
    pub fn apply_job(&mut self, done: JobResult) -> Result<Option<Output>, EngineError> {
        match done {
            JobResult::Rerank(r) => self.apply_rerank(r),
            JobResult::Predict(p) => self.apply_pred_job(p),
        }
    }
}
