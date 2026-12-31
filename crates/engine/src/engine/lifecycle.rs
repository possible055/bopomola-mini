// Adapted from Nanako0129/BopoMola v1.4.0 core/src/engine.rs (Apache-2.0) for Mini's pack loading, sharing and error handling.
use crate::assets::{
    LMIDX_BIN, LoadSource, PACK_ALL, READING_EXEMPT_FILE, VARIANT_ORDER_FILE, load_capped_core_mode, load_digit_table,
    load_lexicon_engine, load_reading_decode, load_word_boosts, read_file,
};
use crate::colloquial::{Colloquial, ColloquialTable};
use crate::engine::composition::{Held, LmState};
use crate::engine::english::english_tail;
use crate::engine::flypy::FlypyState;
use crate::engine::jobs::{SinitStats, next_generation};
use crate::engine::pinyin::PinyinState;
use crate::engine::zhuyin::default_punct;
use crate::engine::{AssetMode, BacktickKey, CtrlPunct, Engine, EngineError, Layout, PartPtrs, Shared};
use crate::english_auto::{AutoTable, Params as AutoParams};
use crate::english_next::EnglishTable;
use crate::learn::{Learner, context_key, last_chars};
use crate::lm::{CappedLexicon, Demote, Lm, Profile, RecurGrams, TonelessDecodeCache};
use crate::tinylm::{RerankLevel, TinyLm};
use crate::{Lexicon, VariantOrder};
use std::path::Path;
use std::sync::Arc;

impl Engine {
    pub fn new(data_dir: &Path, layout: Layout) -> Result<Engine, EngineError> {
        Engine::new_with_packs(data_dir, layout, None)
    }

    /// `new` with word packs: `packs` is the packs directory and the `PACK_*` bits to enable (acg-pack
    /// docs/spec/lexicon-and-packs.md §4.1). The pack rows are a layer over the always-on lexicon (`Lexicon::with_layer_exempt`), made here, so a pack is fixed for the engine's life;
    /// the shell switches by building a new engine, like a layout change. Mask 0 / `None`: same as `new`.
    /// An unknown bit is `LoadFailed`.
    pub fn new_with_packs(data_dir: &Path, layout: Layout, packs: Option<(&Path, u32)>) -> Result<Engine, EngineError> {
        Engine::new_with_mode(data_dir, layout, packs, AssetMode::MemoryFirst)
    }

    /// `new_with_packs` with an explicit load mode, kept on the engine for its life (`AssetMode`).
    pub fn new_with_mode(
        data_dir: &Path,
        layout: Layout,
        packs: Option<(&Path, u32)>,
        mode: AssetMode,
    ) -> Result<Engine, EngineError> {
        Engine::build(data_dir, layout, packs, None, mode)
    }

    /// The load mode this engine was built with.
    pub fn asset_mode(&self) -> AssetMode {
        self.asset_mode
    }

    /// `new_with_packs`; with `shared`, the digit table and the English follower table are the loaded ones, not read again.
    pub(in crate::engine) fn build(
        data_dir: &Path,
        layout: Layout,
        packs: Option<(&Path, u32)>,
        shared: Option<&Shared>,
        mode: AssetMode,
    ) -> Result<Engine, EngineError> {
        if packs.is_some_and(|(_, m)| m & !PACK_ALL != 0) {
            return Err(EngineError::LoadFailed);
        }
        let packs = packs.filter(|&(_, m)| m != 0);
        let lex = load_lexicon_engine(shared.map(|s| &*s.lex_core), data_dir, packs, mode)
            .map_err(|_| EngineError::LoadFailed)?;
        let mut e = Engine::with_lexicon(lex, layout);
        e.asset_mode = mode;
        // Required like the other data files, and every row must name an entry of the lexicon (docs/spec/decoder.md §2.4); `load_lm` reads it again to resolve it against the capped lexicon.
        let demote = std::fs::read_to_string(data_dir.join("demote.tsv")).map_err(|_| EngineError::LoadFailed)?;
        if !Demote::parse(&demote).is_some_and(|d| d.check(&e.lex)) {
            return Err(EngineError::LoadFailed);
        }
        e.data_dir = Some(data_dir.to_path_buf());
        // Optional (docs/spec/decoder.md §4.8): absent leaves the feature off; a file that is there and breaks a rule is a load failure (a
        // mistyped row must not quietly boost nothing). Read here only: `load_lm` gives the capped lexicon this table.
        // The pack tables (`<pack>-boost.tsv`) of this engine's packs are merged in, read at every build (`Shared` keeps `word-boost.tsv`'s table alone).
        (e.word_boost_file, e.word_boost) =
            load_word_boosts(&e.lex, data_dir, packs, true, shared.and_then(|s| s.word_boost.as_ref()))
                .map_err(|_| EngineError::LoadFailed)?;
        // Optional (docs/spec/english-mixed.md §7.2, §7.8): a missing or malformed table leaves the digit feature off and says nothing.
        // With the always-on lexicon mapped the table is the lexicon file's (`load_digit_table`).
        e.digit_table = match shared {
            Some(s) => s.digit_table.clone(),
            None => load_digit_table(&e.lex, data_dir),
        };
        e.auto_table = match shared {
            Some(s) => s.auto_table.clone(),
            None => AutoTable::load_mode(data_dir, mode).map_err(|_| EngineError::LoadFailed)?.map(Arc::new),
        };
        // Optional (docs/spec/english-mixed.md §5.7): a missing table, or one with a row that breaks a rule, loads nothing and says nothing.
        if let Ok(t) = std::fs::read_to_string(data_dir.join("mixed-words.tsv")) {
            e.set_mixed_words(&t);
        }
        // Optional (docs/spec/english-mixed.md §8): absent leaves the feature off; a file that is there and does not parse is a load failure (a shipping error
        // must not switch the feature off unseen).
        if let Some(s) = shared {
            e.en_table = s.en_table.clone();
            return Ok(e);
        }
        match std::fs::read_to_string(data_dir.join("english-next.tsv")) {
            Ok(t) => e.en_table = Some(Arc::new(EnglishTable::parse(&t).map_err(|_| EngineError::LoadFailed)?)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return Err(EngineError::LoadFailed), // there but unreadable (not UTF-8, permissions)
        }
        Ok(e)
    }

    /// Where this engine's always-on lexicon came from (docs/spec/lexicon-binary.md §5): `mmap` (a mapped `lexicon-core.sjlx`) or `text`. The
    /// evaluation CLI, the replay and `pack_switch_bench` print it as `lexicon: source=…`; the C ABI does not carry it.
    pub fn lexicon_source(&self) -> &'static str {
        self.lex.core_source()
    }

    /// Where the core part of this engine's prediction index came from (docs/spec/prediction-index-binary.md §5): `mmap` (read on demand
    /// from file-backed `predidx-core.sjpi` via `BlockFile` + `BlockCache`; `"mmap"` label preserved for CLI/eval/test compatibility) or
    /// `text` (built by `load_lm`; also before any `load_lm`). An engine built from shared parts reports its source's.
    /// The evaluation CLI, the replay and `pack_switch_bench` print it as `predidx: source=…`; the C ABI does not carry it.
    pub fn predidx_source(&self) -> &'static str {
        self.lm.as_ref().map_or("text", |st| st.capped.core().index_source())
    }

    /// Where the capped scores of this engine's always-on lexicon came from (docs/spec/prediction-index-binary.md §5): `mmap` (read on demand
    /// from file-backed `predidx-core.sjpi` via `BlockFile` + `BlockCache`; overlay-add.tsv and names-add.tsv were not read to cap it) or
    /// `text` (capped by `load_lm` from those two files; also before any `load_lm`). An engine built from shared parts reports its source's. The replay, the evaluation CLI's
    /// `--pred-row-dump` and `pack_switch_bench` print it as `capped: source=…`; the C ABI does not carry it.
    pub fn capped_source(&self) -> &'static str {
        self.lm.as_ref().map_or("text", |st| st.capped.core().source())
    }

    pub fn packimg_source(&self) -> &'static str {
        match (self.lex.pack_image(), &self.lm) {
            (None, _) => "text",
            (Some(_), Some(st)) if st.capped.layer_is_mapped() => "mmap",
            (Some(_), _) => "mixed",
        }
    }

    /// How each of the eight files read through `BlockFile` is backed now (SPEEDFIRST-FULLMAP §2.2): `Some(true)` a whole-file mapping,
    /// `Some(false)` read through `BlockCache`, `None` not loaded. The colloquial table's model is `colloquial.sjlm`.
    #[cfg(test)]
    pub(crate) fn file_backings(&self) -> Vec<(&'static str, Option<bool>)> {
        let mut v = self.lm.as_ref().map(|st| st.lm.file_backings()).unwrap_or_default();
        v.push(("predidx-core.sjpi", self.lm.as_ref().and_then(|st| st.capped.core().image_whole_mapped())));
        v.push(("colloquial.sjlm", self.colloquial.as_ref().and_then(|c| c.table().lm().file_backings()[0].1)));
        v
    }

    #[cfg(test)]
    pub(crate) fn tinylm_is_mapped(&self) -> Option<bool> {
        self.tinylm.as_ref().map(|m| m.is_mapped())
    }

    #[cfg(test)]
    pub(crate) fn lexicon_is_block_cached(&self) -> bool {
        self.lex.core.is_block_cached()
    }

    /// Where this engine's digit table came from (docs/spec/lexicon-binary.md §5): `mmap` (read in place from a mapped `lexicon-core.sjlx`),
    /// `text` (built from `digits.tsv`, also a table a test or a tool set) or `none` (no table: the digit feature is off). The evaluation
    /// CLI, the replay and `pack_switch_bench` print it as `digits: source=…`; the C ABI does not carry it.
    pub fn digits_source(&self) -> &'static str {
        self.digit_table.as_ref().map_or("none", |t| t.source())
    }

    /// Why the last `load_lm` (or the build from shared parts) refused `predidx-core.sjpi`; `None` when it did not fail for that. `load_lm`
    /// itself answers `LoadFailed` as for every other file; this is for the tools' messages.
    pub fn predidx_error(&self) -> Option<crate::predidx::PredidxError> {
        self.predidx_error
    }

    /// Where the word offsets and back-off weights of this engine's n-gram model are (docs/spec/models.md §2.4): `mmap` (read on demand from
    /// file-backed `.sjli` via `BlockFile` + `BlockCache`; `"mmap"` label preserved for CLI/eval/test compatibility) or `text` (built on the
    /// heap by `load_lm`; also before any `load_lm`). An engine built from shared parts
    /// reports its source's. The evaluation CLI's `--pred-row-dump`, the replay and `pack_switch_bench` print it as `lmidx: source=…`; the
    /// C ABI does not carry it.
    pub fn lmidx_source(&self) -> &'static str {
        self.lm.as_ref().map_or("text", |st| st.lm.index_source())
    }

    /// Why the last `load_lm` refused the model's index file (`.sjli`); `None` when it did not fail for that. For the tools' messages, like `predidx_error`.
    pub fn lmidx_error(&self) -> Option<crate::lmidx::LmIdxError> {
        self.lmidx_error
    }

    /// The parts of this engine a new engine can reuse (docs/spec/c-abi.md §5.4): only `Arc`s are copied, nothing is read. `None` without a data
    /// folder or an n-gram model (nothing to share). Owns no user input (no left context, composition, learner or candidates).
    pub fn share(&self) -> Option<Shared> {
        let (dir, st) = (self.data_dir.clone()?, self.lm.as_ref()?);
        Some(Shared {
            data_dir: dir,
            asset_mode: self.asset_mode,
            lex_core: Arc::new(self.lex.core_view()),
            capped_core: st.capped.core().clone(),
            lm: st.lm.clone(),
            tinylm: self.tinylm.clone(),
            colloquial: self.colloquial.as_ref().map(|c| c.table().clone()),
            reading: st.capped.reading_table().cloned(),
            src_pack_single: self.lex.layer_has_single(),
            digit_table: self.digit_table.clone(),
            en_table: self.en_table.clone(),
            auto_table: self.auto_table.clone(),
            word_boost: self.word_boost_file.clone(),
        })
    }

    /// `new_with_packs` followed by `load_lm`, `load_tinylm` and `load_colloquial`, with the parts of `shared` in place of what those read
    /// (docs/spec/c-abi.md §5.4). All or nothing: any step failing is `LoadFailed` and no engine is returned. The files the engine builds from
    /// (lexicon and pack rows, `demote.tsv`, `variant-order.tsv`, `rerank-protect.tsv`, `std-exempt.tsv`, `mixed-words.tsv`) are read as
    /// `new_with_packs` and `load_lm` read them. The output equals that of the engine built from the files.
    pub fn new_shared(shared: &Shared, layout: Layout, packs: Option<(&Path, u32)>) -> Result<Engine, EngineError> {
        let mut e = Engine::build(&shared.data_dir, layout, packs, Some(shared), shared.asset_mode)?;
        e.install_lm(shared.lm.clone(), Some(shared))?;
        e.set_tinylm(shared.tinylm.clone());
        if let Some(t) = &shared.colloquial {
            e.data_dir.as_ref().ok_or(EngineError::LoadFailed)?;
            e.colloquial = Some(Arc::new(e.colloquial_on(t.clone())));
        }
        Ok(e)
    }

    /// The identity of each part that `share` hands over, as addresses (0 for none): tests compare them with the source engine's to see what was
    /// shared and what was built again.
    pub fn part_ptrs(&self) -> PartPtrs {
        let addr = |p: Option<*const ()>| p.map_or(0, |p| p as usize);
        PartPtrs {
            lm: addr(self.lm.as_ref().map(|s| Arc::as_ptr(&s.lm).cast())),
            tinylm: addr(self.tinylm.as_ref().map(|t| Arc::as_ptr(t).cast())),
            colloquial: addr(self.colloquial.as_ref().map(|c| Arc::as_ptr(c.table()).cast())),
            reading: addr(self.lm.as_ref().and_then(|s| s.capped.reading_table()).map(|r| Arc::as_ptr(r).cast())),
            digit_table: addr(self.digit_table.as_ref().map(|t| Arc::as_ptr(t).cast())),
            en_table: addr(self.en_table.as_ref().map(|t| Arc::as_ptr(t).cast())),
        }
    }

    /// Share an already-loaded lexicon (tests load the 131 MB file once).
    pub fn with_lexicon(lex: Arc<Lexicon>, layout: Layout) -> Engine {
        Engine {
            lex,
            asset_mode: AssetMode::MemoryFirst,
            data_dir: None,
            predidx_error: None,
            lmidx_error: None,
            lm: None,
            profile: Profile::Chat,
            demote: true,
            path: Vec::new(),
            unigram_spans: Vec::new(),
            punct: default_punct(),
            punct_custom: false,
            layout,
            syls: Vec::new(),
            cursor: 0,
            pend: [None; 3],
            pend_tone: None,
            backtick_leader: false,
            punct_popup: None,
            pend_prev: Vec::new(),
            fixed: Vec::new(),
            display: String::new(),
            cands: None,
            pred: Vec::new(),
            pred_preview: None,
            predict_on: true,
            cand_vertical: false,
            candidate_forward: false,
            selection_letters: false,
            ctrl_punct: CtrlPunct::Scheme,
            shift_punct_full: false,
            backtick_key: BacktickKey::Scheme,
            shift_letter_unit: false,
            full_width: false,
            space_behavior: 0,
            space_hold: false,
            space_english: false,
            key_scheme: 0,
            vertical_expand: false,
            punct_layout: 0,
            half_punct_mask: 0,
            up_run: None,
            abbr: false,
            cand_len_cap: false,
            scan_gate: true,
            pred_dirty: false,
            pred_chain: false,
            pred_async: false,
            pred_model: false,
            pred_gen: next_generation(),
            pred_live: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            pred_owed: false,
            pred_job: None,
            pred_catch_ups: 0,
            left: String::new(),
            left_full: String::new(),
            left_cut: false,
            recur: RecurGrams::default(),
            recur_on: true,
            pool_recur_on: true,
            left_fresh: false,
            learning: false,
            learning_read: true,
            paused: false,
            newword: true,
            subspans: crate::learn::NEWWORD_SUBSPANS,
            eps_global: crate::lm::LEARN_EPS_GLOBAL,
            eps_sinit: 1.0,
            sinit: SinitStats::default(),
            learner: Learner::default(),
            no_learner: Learner::default(),
            user_words: Arc::default(),
            store: None,
            write_failed: false,
            must_rewrite: false,
            faded: 0,
            forget_owed: false,
            last_full: None,
            appended: 0,
            today: None,
            tinylm: None,
            rerank_on: false,
            colloquial: None,
            reading_decode: true,
            word_boost: None,
            word_boost_file: None,
            word_boost_on: true,
            word_boost_value: crate::lm::WORD_BOOST,
            rerank_level: RerankLevel::Standard,
            learn_guard: true,
            guard_skips: 0,
            fuzzy_skips: 0,
            generation: next_generation(),
            rerank_job: None,
            english: false,
            english_raw_preedit: false,
            shadow_key: [None; 3],
            typed: String::new(),
            english_overwrite: true,
            english_lower_first: false,
            english_key_order: true,
            english_reversal_guard: true,
            ascii: false,
            commit_out: None,
            reverted: None,
            split: false,
            revert_point: None,
            last_short: None,
            ls_now: None,
            auto_on: true,
            auto_table: None,
            auto_params: AutoParams::default(),
            pend_dup: 0,
            pend_rev: false,
            pend_plain: false,
            last_auto: None,
            la_now: None,
            last_punct_undo: None,
            pu_now: None,
            punct_insertion: None,
            auto_point: None,
            auto_event: None,
            noop: false,
            eaten: false,
            depth: 0,
            fuzzy: 0,
            tone3: true,
            run: String::new(),
            run_ascii: false,
            run_lower: None,
            run_rev: false,
            digit_table: None,
            mixed: None,
            mixed_bonus: crate::lm::MIXED_BONUS,
            en_index: None,
            en_complete: true,
            digit_cache: None,
            digit_reuse: true,
            d_reuse: Default::default(),
            en_table: None,
            en_words: None,
            drun: None,
            last_digits: None,
            ld_now: None,
            d_shown: 0,
            d_emitted: 0,
            dtrace: None,
            late: None,
            late_in: None,
            reorder: (crate::digits::RHO, crate::digits::RHO_SYM),
            digit_reorder_zhuyin_first: false,
            rho_comp: crate::digits::RHO_COMP,
            ltrace: None,
            forgot: Vec::new(),
            cap: None,
            free: Vec::new(),
            decodes: 0,
            flypy: FlypyState::default(),
            shuangpin_scheme: crate::flypy::ShuangpinScheme::builtin_microsoft(),
            shuangpin_fkb: None,
            pattern_index: None,
            pinyin: PinyinState::default(),
            zhuyin_caches: Vec::new(),
            lift_caches: Vec::new(),
            flypy_cache: TonelessDecodeCache::default(),
            recur_gen: 0,
            prev_reranked: false,
            held: Held::default(),
        }
    }

    /// docs/spec/semantic-rerank.md §6.2: called wherever decoding changes (every `refresh`, `clear_all`, a new n-gram or small model,
    /// a new colloquial table, the rerank switch, the rerank level, the profile, the demotion table, learning open / clear, `set_learn_guard`): a job made
    /// before is stale from now on, and its `guard_skips` count goes with it.
    /// `set_learning` is not among them: the flag only decides whether picks are recorded (`pre`), never how the composition
    /// decodes (decoding reads the learner whenever it is non-empty).
    /// Keys that do not re-decode (cursor moves, unfinished symbols, entering the prediction row, pass-through) keep it.
    /// A setting that changes how the composition decodes, what the keys do or what the candidate window lists was set (docs/spec/english-mixed.md §6):
    /// the short-word mark goes. Every such setter calls this; the ones that do NOT, on purpose, are: `set_learning` and
    /// `set_left_context` (the shell calls `set_learning` before every key and `set_left_context` before a key that may start a composition, so they
    /// would clear the mark of the key before), `set_full_width` with the state it already has (the Linux engine calls it before every key too), `set_punctuation`,
    /// `set_newword`, `set_newword_subspans`, `set_scan_gate`, `set_eps_global`, `set_today` and `set_english_next` (they change a table or
    /// a learning knob, not the composition or the short word's items), and the `load_*` functions and `learning_open`/`learning_clear`
    /// (they run when the engine is built, before the first key, and do not recompute the composition). Not `invalidate()` itself:
    /// `refresh()` calls that inside a key.
    pub(in crate::engine) fn setting_changed(&mut self) {
        self.last_short = None;
        self.last_auto = None;
        self.last_punct_undo = None;
        self.prev_reranked = false;
        self.held.syls.clear();
        self.held.screen = None;
    }

    pub(in crate::engine) fn invalidate(&mut self) {
        self.generation = next_generation();
        self.rerank_job = None;
        self.guard_skips = 0;
        self.fuzzy_skips = 0;
        self.sinit = SinitStats::default();
    }

    /// docs/spec/semantic-rerank.md §7: the small model at `path` for this engine's n-gram model. Fails (the previous model, or none, stays) when
    /// the file cannot be read or is malformed, when no n-gram model is loaded, when the `.sjtl` was tuned with another n-gram
    /// model, or when its recorded Kneser-Ney side file hash is not the loaded side file's (none for a file tuned without KN;
    /// docs/spec/models.md §3.5, §8.1). A pairing check, not an integrity check of the `.sjtl`. Leaves the rerank switch and the display as
    /// they are.
    pub fn load_tinylm(&mut self, path: &Path) -> Result<(), EngineError> {
        self.load_tinylm_with_backend(path, crate::tinylm::InferenceBackend::Rust, crate::tinylm::RerankThreads::Single)
    }

    #[cfg(feature = "bench-isa")]
    pub(crate) fn load_tinylm_with_bench_backend(
        &mut self,
        path: &Path,
        request: crate::tinylm::InferenceBackend<'_>,
        isa: crate::tinylm::IsaOverride,
        threads: crate::tinylm::RerankThreads,
    ) -> Result<(), crate::tinylm::BenchLoadError> {
        self.catch_up_pred();
        self.invalidate();
        let st = self.lm.as_ref().ok_or(crate::tinylm::BenchLoadError::Engine(EngineError::LoadFailed))?;
        let mut model = TinyLm::load_with_bench_backend(path, &st.lm, self.asset_mode, request, isa)?;
        model.set_rerank_threads(threads);
        self.set_tinylm(Some(Arc::new(model)));
        Ok(())
    }

    pub(crate) fn load_tinylm_with_backend(
        &mut self,
        path: &Path,
        request: crate::tinylm::InferenceBackend<'_>,
        threads: crate::tinylm::RerankThreads,
    ) -> Result<(), EngineError> {
        self.catch_up_pred();
        self.invalidate();
        let st = self.lm.as_ref().ok_or(EngineError::LoadFailed)?;
        let mut model =
            TinyLm::load_with_backend(path, &st.lm, self.asset_mode, request).map_err(|_| EngineError::LoadFailed)?;
        model.set_rerank_threads(threads);
        self.set_tinylm(Some(Arc::new(model)));
        Ok(())
    }

    /// Every change of the small model: `left_full` was cut for the model loaded at `set_left_context` (its L, or the English word without
    /// one), so it goes with it; the next composition start sets it again (docs/spec/semantic-rerank.md §5.2). `left` and the recurrence set do not
    /// depend on the model and stay.
    pub(in crate::engine) fn set_tinylm(&mut self, model: Option<Arc<TinyLm>>) {
        if let Some(old) = &self.tinylm {
            old.forget_pred_prefix();
        }
        self.tinylm = model;
        self.left_full.clear();
        self.left_cut = false;
    }

    pub(crate) fn finish_model_bundle(&mut self, dir: &Path) -> Result<(), EngineError> {
        let lm = &self.lm.as_ref().ok_or(EngineError::LoadFailed)?.lm;
        if !lm.embedded_index() {
            return self.load_colloquial(&dir.join("colloquial.sjlm"));
        }
        if !lm.tri_loaded(self.profile)
            || lm.kn_sha256().is_none()
            || !self.tinylm.as_ref().is_some_and(|m| m.use_eos())
        {
            return Err(EngineError::LoadFailed);
        }
        Ok(())
    }

    /// The colloquial table at `path` (docs/spec/semantic-rerank.md §4), with the word sets of its k term read off the engine's lexicon
    /// (built from `mcbpmf-data.txt`, `overlay-add.tsv` and the pack rows this engine was built with; no file is read again). Callable before or
    /// after `load_lm` / `load_tinylm`: the pairing is checked per job. Turns the SR-TW-M first-word estimate on (`Colloquial::unseen_start_unigram`).
    /// Fails (the previous table, or none, stays) when the engine has no data folder or the table file cannot be read or parsed. Drops the pending job.
    pub fn load_colloquial(&mut self, path: &Path) -> Result<(), EngineError> {
        self.invalidate();
        self.data_dir.as_ref().ok_or(EngineError::LoadFailed)?;
        let table = Arc::new(ColloquialTable::load_mode(path, self.asset_mode).map_err(|_| EngineError::LoadFailed)?);
        self.colloquial = Some(Arc::new(self.colloquial_on(table)));
        Ok(())
    }

    /// The colloquial term on a loaded table: the word sets of k read off this engine's lexicon, which holds the pack rows it was built with
    /// (`load_colloquial`, `new_shared`).
    pub(in crate::engine) fn colloquial_on(&self, table: Arc<ColloquialTable>) -> Colloquial {
        let mut co = Colloquial::with_table_lexicon(table, self.lex.clone());
        // The shipping setting (docs/spec/semantic-rerank.md §4.4): a first word the table has no `<s>` bigram for is scored by the unigram estimate.
        co.set_unseen_start_unigram(true);
        co
    }

    /// The loaded colloquial table, if any (tests).
    pub fn colloquial(&self) -> Option<&Colloquial> {
        self.colloquial.as_deref()
    }

    /// docs/spec/learning.md §2.1: keep only the last ≤ 2 consecutive Han characters of `text` (none: empty) for decoding, learning and the prediction row's
    /// key. docs/spec/semantic-rerank.md §5.2: `left_full` keeps only what the small model or the English table can use (see the field). The decoder also
    /// reads the recurrence set, the Han pairs of the last `lm::RECUR_CHARS` characters (`recur`), rebuilt here; the text itself is not kept.
    /// The C ABI passes "" for NULL and for text that is not UTF-8, so all three leave every one of them empty. A key that starts a composition on
    /// an empty one without this call first clears them (`key`).
    pub fn set_left_context(&mut self, text: &str) {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: changes `left` and `left_full`, which the row reads and keeps; an owed row is computed first
        // docs/spec/privacy.md §5.2: an emptied left text (a password field, a shell clearing it) takes the prediction row's cache with it.
        if text.is_empty()
            && let Some(m) = &self.tinylm
        {
            m.forget_pred_prefix();
        }
        let k = context_key(text);
        self.left = if k == crate::learn::SENTINEL { String::new() } else { k };
        (self.left_full, self.left_cut) = match self.tinylm.as_ref().and_then(|m| m.left_len()) {
            Some(l) => (last_chars(text, l), text.chars().nth(l).is_some()),
            None => (english_tail(text).map_or_else(String::new, |(_, kept)| kept), false),
        };
        self.recur = RecurGrams::from_text(text);
        self.recur_gen = self.recur_gen.wrapping_add(1);
        self.left_fresh = true;
        self.clear_decode_caches();
    }

    /// Test hook: how many pairs the recurrence set holds (the pairs themselves are never handed out).
    #[doc(hidden)]
    pub fn recur_pairs(&self) -> usize {
        self.recur.len()
    }

    /// Everything kept from the left text goes at once: `left`, `left_full`, `left_cut` and the recurrence set. The one place they are cleared
    /// together (`clear_all`, the rule 22 pass-throughs, a key on an empty composition without a fresh left text); `set_tinylm` clears only `left_full`.
    pub(in crate::engine) fn clear_left(&mut self) {
        self.left.clear();
        self.left_full.clear();
        // docs/spec/privacy.md §5.2: the prediction row's kept prefix (`TinyLm::forget_pred_prefix`) goes with the left text.
        if let Some(m) = &self.tinylm {
            m.forget_pred_prefix();
        }
        self.left_cut = false;
        self.recur = RecurGrams::default();
        self.recur_gen = self.recur_gen.wrapping_add(1);
        self.clear_decode_caches();
    }

    pub(in crate::engine) fn clear_decode_caches(&mut self) {
        self.pinyin.clear_cache();
        self.zhuyin_caches.clear();
        self.lift_caches.clear();
        self.flypy_cache.clear();
    }

    /// Release cached working memory and rebuildable caches without disturbing active
    /// composition, user context, candidate/prediction windows, learner, pending async jobs,
    /// or generation counters (`SEC-3A-03`, `docs/spec/c-abi.md` §5.4).
    pub fn trim_memory(&mut self) {
        crate::block_cache::purge_all();
        if let Some(t) = &self.tinylm {
            t.trim_memory();
        }
        // Replace decode caches with `Default::default()` so HashMap/Vec backing allocations are
        // actually returned to the allocator (`SEC-3A-03`).
        self.zhuyin_caches = Vec::new();
        self.lift_caches = Vec::new();
        self.flypy_cache = TonelessDecodeCache::default();
        self.pinyin.trim_caches(self.layout != Layout::Pinyin);
        // Drop rebuildable lazy caches.
        self.en_index = None;
        if self.drun.is_none() {
            self.d_reuse = Default::default();
        }
        if self.layout != Layout::Pinyin {
            self.pattern_index = None;
        }
        if self.layout != Layout::Flypy {
            self.shuangpin_fkb = None;
        }
        // When idle, shrink empty composition buffers only (NEVER `.clear()`, and NEVER touch
        // `left*`, `recur`, `cands`, `pred`, `learner`, `store`, `generation`, `pred_gen`,
        // `rerank_job`, `pred_job`, `last_*`, or `late`).
        if self.composition_empty() {
            self.syls.shrink_to_fit();
            self.fixed.shrink_to_fit();
            self.display.shrink_to_fit();
            self.path.shrink_to_fit();
            self.unigram_spans.shrink_to_fit();
            self.run.shrink_to_fit();
            self.forgot.shrink_to_fit();
            self.free.shrink_to_fit();
        }
    }

    /// The composition shows nothing (the shell's "not composing", `Output::preedit` empty): no unit, no English run, no unfinished symbol and no
    /// open digit buffer (its keys can all show as digits while the other three are empty).
    pub(in crate::engine) fn composition_empty(&self) -> bool {
        self.syls.is_empty()
            && self.run.is_empty()
            && self.pending().is_empty()
            && self.drun.is_none()
            && self.flypy.is_empty()
            && self.pinyin.is_empty()
            && self.punct_popup.is_none()
    }

    /// Test hook: how many characters `left_full` holds (docs/spec/semantic-rerank.md §10; the text itself is never handed out).
    #[doc(hidden)]
    pub fn left_full_chars(&self) -> usize {
        self.left_full.chars().count()
    }

    /// S2c: read the model at `path` and `data_dir/overlay-add.tsv` and `names-add.tsv` (line by line, as bits of the always-on lexicon's word index), cap the
    /// always-on lexicon (`CappedCore`), then the pack layer over it (`CappedLexicon::layered`; the layer knows its own rows, nothing is read for the packs).
    /// With a `predidx-core.sjpi` in the data folder the capped always-on lexicon is that file's instead and the two overlay files are not read
    /// for it (`load_capped_core`).
    /// Failure leaves the previous state. The composition display is not recomputed;
    /// the next change to it decodes with the new model.
    pub fn load_lm(&mut self, path: &Path) -> Result<(), EngineError> {
        self.predidx_error = None;
        self.lmidx_error = None;
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: a new model changes what the row queries and keeps the row; an owed row is computed first
        self.invalidate();
        if self.data_dir.is_none() {
            return Err(EngineError::LoadFailed);
        }
        // The model is read first, then `install_lm` reads the small files; every failure is the same `LoadFailed` and the state is set at the end only.
        // The engine's main model is the one load that reads the model's index file (docs/spec/models.md §2.4): `<model>.sjli` beside it when
        // there is one (or the `set_lmidx_bin` file), every element checked against the model; the word offsets and the back-off weights
        // are then read in place. A file that fails a check fails the load (`lmidx_error` names it), never the heap tables instead.
        // Only the current profile's trigram table is mapped now; the other one waits for `set_profile` (TRIGRAM-SLIM-2A).
        let forced = LMIDX_BIN.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let idx = forced.as_deref().map_or(crate::lm::LmIdxFrom::Beside, crate::lm::LmIdxFrom::File);
        let lm = Lm::load_indexed_for_profile_mode(path, idx, self.profile, self.asset_mode).map_err(|e| {
            if let crate::lm::LmError::Index(kind) = e {
                self.lmidx_error = Some(kind);
            }
            EngineError::LoadFailed
        })?;
        self.install_lm(Arc::new(lm), None)
    }

    /// The part of `load_lm` after the model file: the capped lexicon, the reading term (`shared`: its table when it can be reused, else built),
    /// the prediction index and the caches. Failure leaves the previous state.
    pub(in crate::engine) fn install_lm(&mut self, lm: Arc<Lm>, shared: Option<&Shared>) -> Result<(), EngineError> {
        self.invalidate();
        lm.ensure_tri(self.profile).map_err(|_| EngineError::LoadFailed)?;
        let dir = self.data_dir.as_ref().ok_or(EngineError::LoadFailed)?;
        let demote_text = std::fs::read_to_string(dir.join("demote.tsv")).map_err(|_| EngineError::LoadFailed)?;
        let demote = Demote::parse(&demote_text).ok_or(EngineError::LoadFailed)?;
        // The table is already in `self.lex` (`new`); read again here so a file that went missing or bad since then fails the load too.
        VariantOrder::parse(
            &std::fs::read_to_string(dir.join(VARIANT_ORDER_FILE)).map_err(|_| EngineError::LoadFailed)?,
        )
        .map_err(|_| EngineError::LoadFailed)?;
        // The always-on part is capped once per model and shared (`Shared`); the packs' layer is capped here. Without a shared one the overlay words
        // are read from overlay-add.tsv and names-add.tsv line by line, as bits of the core's word index (`stream_capping_word_bits`): the text
        // is never held, and neither it nor the demote table is there when the reading table and the prediction index are built below.
        // A shared capped core brings its part of the prediction index along (and where both came from). A new one is the data folder's
        // `predidx-core.sjpi` when there is one, checked in full before anything reads it: the capped entries and the index's tables are then
        // read in place and the two overlay files are not read at all here (docs/spec/prediction-index-binary.md §5).
        self.predidx_error = None;
        let core = match shared.filter(|s| s.lex_core.same_core(&self.lex)) {
            Some(s) => s.capped_core.clone(),
            None => match load_capped_core_mode(&self.lex.core_view(), dir, &lm, Some(&demote), self.asset_mode) {
                Ok(core) => Arc::new(core),
                Err(e) => {
                    self.predidx_error = e;
                    return Err(EngineError::LoadFailed);
                }
            },
        };
        let capped = if self.lex.pack_image().is_some() {
            crate::packimg::load_model(&self.lex, &core, &lm, &demote_text, &demote)
                .map_err(|_| EngineError::LoadFailed)?
        } else {
            CappedLexicon::layered(self.lex.clone(), core, &lm, Some(&demote)).ok_or(EngineError::LoadFailed)?
        };
        // The decoder's reading term (docs/spec/decoder.md §5): built from the merged lexicon and the data directory, always, so a missing
        // std-exempt.tsv fails here; `set_reading_decode(false)` only switches it off.
        let reuse =
            shared.and_then(|s| s.reading.as_ref().filter(|_| !s.src_pack_single && !self.lex.layer_has_single()));
        let capped = match reuse {
            // Reusable (docs/spec/decoder.md §5): the table reads only one-syllable readings, which no enabled pack adds to. The exemption list is
            // still read and parsed, so a list gone bad fails the load as it does in `load_reading_decode`.
            Some(rd) => {
                let exempt = read_file(dir.join(READING_EXEMPT_FILE), LoadSource::DataDir)
                    .map_err(|_| EngineError::LoadFailed)?;
                crate::reading::parse_exempt(&exempt).map_err(|_| EngineError::LoadFailed)?;
                capped.with_reading(rd.clone())
            }
            None => capped.with_reading(load_reading_decode(&self.lex, dir).map_err(|_| EngineError::LoadFailed)?),
        };
        capped.set_reading_active(self.reading_decode);
        // The word-boost table read when the engine was built (docs/spec/decoder.md §4.8); the file is not read again here.
        let capped = match &self.word_boost {
            Some(wb) => capped.with_word_boost(wb),
            None => capped,
        };
        capped.set_word_boost(self.word_boost_on, self.word_boost_value);
        // Built now, not at the first key: the index takes hundreds of ms (docs/spec/prediction.md §3.1).
        capped.predict_index(&lm);
        let capped = capped.with_one_syllable(&lm);
        self.lm = Some(LmState { lm, capped: Arc::new(capped) });
        self.clear_decode_caches();
        self.set_tinylm(None); // Tuned for the previous model
        self.digit_cache = None;
        self.en_words = None;
        self.en_cache();
        // Built now, not at the first digit key (a table loaded and a model: the legal tails and the word readings). An engine without `shared` is
        // there to share its parts (`Assets`) and is dropped with its own copy, so it builds them only if a digit key asks.
        if shared.is_some() && self.layout == Layout::Standard {
            self.digit_env();
        }
        if self.layout == Layout::Flypy {
            self.lex.toneless();
        } else if self.layout == Layout::Pinyin {
            self.warm_pinyin();
        }
        Ok(())
    }
}
