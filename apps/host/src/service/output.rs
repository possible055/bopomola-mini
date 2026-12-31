use super::context::context_map;
use super::rerank::Owner;
use super::{ConfigSnapshot, ConnAuth, EngineSlot, InputService, Snapshot};
use crate::config::profile;
use crate::debug_trace::DebugTracer;
use crate::simplified::{LoadError, RegionalPhrases, SimplifiedConverter, load_st_characters};
use bopomola_config::{Settings, SimplifiedContextMode};
use bopomola_engine::api::BackgroundJob;
use bopomola_engine::engine::{Engine, EngineError, Key as CoreKey, KeyKind, Output, RerankVocabulary, ResetMode};
use bopomola_protocol::{
    APP_CHAT_CHAT, APP_CHAT_FORMAL, APP_CHAT_HIDDEN, CAND_MAX, CAND_MAX_UTF16, Key as WireKey,
    LEARNING_STATUS_CANNOT_SAVE, LEARNING_STATUS_UNAVAILABLE, Out,
};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, PoisonError, Weak};

impl Snapshot {
    pub(super) fn reconcile(self, engine: &mut Engine, shown_snap: u64) -> Option<Output> {
        let previous = self.previous?;
        let matched = if shown_snap == 0 {
            engine.restore_candidates(previous)
        } else {
            shown_snap == self.id && previous.generation() == engine.rerank_generation()
        };
        (!matched).then(|| engine.current_output())
    }
}

pub(super) struct SimplifiedOutput {
    converter: SimplifiedConverter,
    context: HashMap<char, char>,
}

fn report_table_error(stage: &'static str, error: LoadError) {
    let kind = match error {
        LoadError::Io => "Io",
        LoadError::InvalidTable => "InvalidTable",
    };
    crate::startup::report_failure(6, stage, kind);
}

fn load_phrases(dir: &Path, enabled: bool) -> Option<RegionalPhrases> {
    if !enabled {
        return None;
    }
    RegionalPhrases::load_from_install_dir(dir).inspect_err(|&e| report_table_error("SimplifiedPhrases", e)).ok()
}

fn context_mode(settings: &Settings) -> SimplifiedContextMode {
    if settings.simplified_output && settings.rerank && settings.demote_sensitive {
        settings.simplified_context_mode
    } else {
        SimplifiedContextMode::Off
    }
}

fn load_context(
    dir: &Path,
    mode: SimplifiedContextMode,
    snapshot: impl FnOnce() -> (Arc<HashMap<char, char>>, Option<RerankVocabulary>),
) -> HashMap<char, char> {
    if mode == SimplifiedContextMode::Off {
        return HashMap::new();
    }
    let (characters, Some(vocab)) = snapshot() else { return HashMap::new() };
    let reverse = if mode == SimplifiedContextMode::Unique {
        HashMap::new()
    } else {
        match load_st_characters(dir) {
            Ok(table) => table,
            Err(e) => {
                report_table_error("SimplifiedContext", e);
                return HashMap::new();
            }
        }
    };
    let map = context_map(mode, &characters, &reverse, |ch| vocab.contains(ch));
    if map.is_empty() {
        report_table_error("SimplifiedContext", LoadError::InvalidTable);
    }
    map
}

impl SimplifiedOutput {
    pub(super) fn trace_config(tracer: &DebugTracer, output: Option<&Self>, settings: &Settings) {
        let entries = output.map_or(0, |o| o.context.len());
        let mode = if entries == 0 { SimplifiedContextMode::Off } else { context_mode(settings) };
        tracer.record_bench_output(
            output.is_some(),
            output.is_some_and(|o| o.converter.has_regional_phrases()),
            mode,
            entries,
        );
    }

    pub(super) fn load(
        dir: &Path,
        settings: &Settings,
        vocabulary: impl FnOnce() -> Option<RerankVocabulary>,
    ) -> Option<Box<Self>> {
        if !settings.simplified_output {
            return None;
        }
        let mut converter = SimplifiedConverter::load_from_install_dir(dir)
            .inspect_err(|&e| report_table_error("SimplifiedOutput", e))
            .ok()?;
        converter.replace_phrases(load_phrases(dir, settings.simplified_phrases));
        let context = load_context(dir, context_mode(settings), || (converter.characters(), vocabulary()));
        Some(Box::new(Self { converter, context }))
    }
}

pub(super) enum OutputUpdate {
    Keep,
    Replace(Option<Box<SimplifiedOutput>>),
    Options { phrases: Option<Option<RegionalPhrases>>, context: Option<HashMap<char, char>> },
}

impl OutputUpdate {
    pub(super) fn prepare(service: &InputService, old: &Settings, next: &Settings, active: bool) -> Self {
        let dir = service.assets.install_dir();
        if active != next.simplified_output {
            return Self::Replace(SimplifiedOutput::load(dir, next, || {
                service.slot.lock().unwrap_or_else(PoisonError::into_inner).engine.rerank_vocabulary()
            }));
        }
        if !active {
            return Self::Keep;
        }
        let phrases =
            (old.simplified_phrases != next.simplified_phrases).then(|| load_phrases(dir, next.simplified_phrases));
        let mode = context_mode(next);
        let context = (context_mode(old) != mode).then(|| {
            load_context(dir, mode, || {
                let slot = service.slot.lock().unwrap_or_else(PoisonError::into_inner);
                let output = slot.simplified.as_ref().expect("active simplified output");
                (output.converter.characters(), slot.engine.rerank_vocabulary())
            })
        });
        Self::Options { phrases, context }
    }

    pub(super) fn swap(&mut self, slot: &mut EngineSlot, worker: &super::BackgroundWorker) -> bool {
        let retire = match self {
            Self::Keep => false,
            Self::Replace(new) => {
                std::mem::swap(&mut slot.simplified, new);
                slot.simplified.as_ref().or(new.as_ref()).is_some_and(|s| !s.context.is_empty())
            }
            Self::Options { phrases, context } => {
                let output = slot.simplified.as_mut().expect("active simplified output");
                if let Some(new) = phrases {
                    *new = output.converter.replace_phrases(new.take());
                }
                if let Some(new) = context {
                    std::mem::swap(&mut output.context, new);
                    !new.is_empty() || !output.context.is_empty()
                } else {
                    false
                }
            }
        };
        if retire {
            slot.engine.invalidate_rerank();
            worker.discard();
        }
        slot.simplified.is_some()
    }
}

impl EngineSlot {
    fn context_map(&self) -> Option<&HashMap<char, char>> {
        self.simplified.as_ref().map(|output| &output.context).filter(|map| !map.is_empty())
    }
}

impl InputService {
    pub(super) fn warmup_rerank(&self, slot: &EngineSlot, owner: Owner) {
        if let Some(warmup) = slot.engine.rerank_warmup(slot.context_map()) {
            self.rerank_worker.warmup(owner, slot.engine.rerank_generation(), warmup);
        }
    }

    pub(super) fn sync_rerank(&self, slot: &mut EngineSlot) -> bool {
        let Some(owner) = slot.owner else { return false };
        if let Some(mut job) = slot.engine.take_rerank_job() {
            if let Some(map) = slot.context_map() {
                let mapped = job.normalize_external_context(map);
                if bopomola_protocol::ids::BENCH_BUILD && mapped {
                    self.tracer.count_mapped_job();
                }
            }
            return self.rerank_worker.put(owner, BackgroundJob::Rerank(job), slot.completion.clone());
        }
        if slot.composing {
            self.rerank_worker.discard_if_stale(owner, slot.engine.rerank_generation());
        } else {
            self.rerank_worker.discard();
        }
        false
    }

    pub(super) fn sync_prediction(&self, slot: &mut EngineSlot, me: Owner) -> bool {
        if let Some(job) = slot.engine.take_pred_job() {
            // Poll cannot consume a prediction until the pending rerank has been taken.
            let wake = if self.rerank_worker.pending(me) { Weak::new() } else { slot.completion.clone() };
            return self.pred_worker.put(me, BackgroundJob::Predict(job), wake);
        }
        if !slot.engine.pred_pending() {
            self.pred_worker.discard();
        }
        false
    }

    pub(super) fn finalize_output(
        &self,
        slot: &mut EngineSlot,
        me: Owner,
        cfg_gen: u64,
        took_over: bool,
        o: Output,
    ) -> (Out, bool, bool) {
        slot.composing = !o.preedit.is_empty() || o.selected.is_some();
        slot.window = o.selected.is_some();
        slot.selected_top = o.selected == Some(0) && o.first == 0 && o.columns == 0;
        let preedit: Vec<u16> = o.preedit.encode_utf16().collect();
        let pre_len = preedit.len();
        let (u_start, u_len) = slot.engine.unfinished_span();
        let unfinished_span = if u_len > 0 && u64::from(u_start) + u64::from(u_len) <= pre_len as u64 {
            (u_start, u_len)
        } else {
            (0, 0)
        };
        slot.space_commits_ready = !o.preedit.is_empty()
            && o.selected.is_none()
            && unfinished_span.1 == 0
            && (o.cursor_utf16.min(pre_len as u32) as usize) == pre_len;
        slot.snap = None;
        let rerank_queued = self.sync_rerank(slot);
        let pred_queued = self.sync_prediction(slot, me);
        let pending = self.rerank_worker.pending(me);
        let pred_pending = self.pred_worker.pending(me);
        if !slot.composing {
            slot.ctx_allow_learning = false;
            slot.completion = Weak::new();
            let _ = slot.engine.set_ascii(false);
            slot.engine.set_left_context("");
            slot.engine.set_learning(false);
        }
        (
            self.convert_output_with_preedit(
                slot,
                cfg_gen,
                took_over,
                &o,
                preedit,
                unfinished_span,
                pending,
                pred_pending,
            ),
            rerank_queued,
            pred_queued,
        )
    }

    pub(super) fn convert_output(
        &self,
        slot: &mut EngineSlot,
        cfg_gen: u64,
        took_over: bool,
        o: &Output,
        pending: bool,
        pred_pending: bool,
    ) -> Out {
        let preedit: Vec<u16> = o.preedit.encode_utf16().collect();
        let (u_start, u_len) = slot.engine.unfinished_span();
        let unfinished_span = if u_len > 0 && u64::from(u_start) + u64::from(u_len) <= preedit.len() as u64 {
            (u_start, u_len)
        } else {
            (0, 0)
        };
        self.convert_output_with_preedit(slot, cfg_gen, took_over, o, preedit, unfinished_span, pending, pred_pending)
    }

    #[allow(clippy::too_many_arguments)]
    fn convert_output_with_preedit(
        &self,
        slot: &EngineSlot,
        cfg_gen: u64,
        took_over: bool,
        o: &Output,
        preedit: Vec<u16>,
        (unfinished_span_utf16_start, unfinished_span_utf16_len): (u32, u32),
        pending: bool,
        pred_pending: bool,
    ) -> Out {
        let pre_len = preedit.len() as u32;
        let candidates: Vec<Vec<u16>> = o.candidates.iter().take(CAND_MAX).map(|c| candidate_utf16(c)).collect();
        let has_cands = !candidates.is_empty();
        let selected = o.selected.map_or(-1, |i| i as i32);
        let mut wire = Out {
            config_gen: cfg_gen,
            ran: true,
            core_error: false,
            took_over,
            handled: o.handled,
            pending,
            pred_pending,
            commit: Vec::new(),
            preedit,
            cursor_utf16: o.cursor_utf16.min(pre_len),
            candidate_selected: if has_cands { selected } else { -1 },
            candidate_first: if has_cands { o.first } else { 0 },
            candidate_total: if has_cands { o.total } else { 0 },
            candidate_vertical: if has_cands { (o.vertical.min(2)) as u8 } else { 0 },
            candidate_columns: if has_cands && selected >= 0 && matches!(o.columns, 0 | 3 | 9) {
                o.columns as u8
            } else {
                0
            },
            candidate_letters: has_cands && selected >= 0 && o.letters,
            full_width: o.full_width,
            english_run_utf16_start: o.english_run_utf16_start,
            english_run_utf16_len: o.english_run_utf16_len,
            active_span_utf16_start: o.active_span_utf16_start,
            active_span_utf16_len: o.active_span_utf16_len,
            unfinished_span_utf16_start,
            unfinished_span_utf16_len,
            candidates,
        };
        if let Some(output) = &slot.simplified
            && !o.commit.is_empty()
        {
            wire.commit = output.converter.convert(&o.commit).encode_utf16().collect();
            if bopomola_protocol::out_fits_frame(&wire) {
                return wire;
            }
            crate::startup::report_failure(6, "SimplifiedOutput", "FrameTooLarge");
        }
        wire.commit = o.commit.encode_utf16().collect();
        wire
    }
}

/// Clients refuse an `Out` with a candidate over `CAND_MAX_UTF16`. Picks go by index, so only the shown text is cut.
fn candidate_utf16(text: &str) -> Vec<u16> {
    let mut wire: Vec<u16> = text.encode_utf16().collect();
    if wire.len() > CAND_MAX_UTF16 {
        let splits_pair = (0xDC00..0xE000).contains(&wire[CAND_MAX_UTF16 - 1]);
        wire.truncate(CAND_MAX_UTF16 - 1 - usize::from(splits_pair));
        wire.push(0x2026);
    }
    wire
}

/// Centralized panic + internal-error guard.
pub(super) fn run_engine_guarded<T>(
    engine: &mut Engine,
    f: impl FnOnce(&mut Engine) -> Result<T, EngineError>,
) -> Result<T, ()> {
    let outcome = catch_unwind(AssertUnwindSafe(|| f(engine)));
    match outcome {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(_)) | Err(_) => {
            let _ = engine.reset(ResetMode::Discard);
            let _ = engine.set_ascii(false);
            Err(())
        }
    }
}

pub(super) fn empty_out(config_gen: u64, took_over: bool, core_error: bool) -> Out {
    Out {
        config_gen,
        ran: true,
        core_error,
        took_over,
        handled: false,
        pending: false,
        pred_pending: false,
        commit: Vec::new(),
        preedit: Vec::new(),
        cursor_utf16: 0,
        candidate_selected: -1,
        candidate_first: 0,
        candidate_total: 0,
        candidate_vertical: 0,
        candidate_columns: 0,
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: Vec::new(),
    }
}

pub(super) fn to_core_key(k: WireKey) -> Option<CoreKey> {
    let kind = KeyKind::from_code(k.kind)?;
    let ch = match kind {
        KeyKind::Char => char::from_u32(k.ch)?,
        KeyKind::Keypad => {
            let c = char::from_u32(k.ch)?;
            if !matches!(c, '0'..='9' | '.' | '+' | '-' | '*' | '/' | '=') {
                return None;
            }
            c
        }
        _ => '\0',
    };
    Some(CoreKey { kind, ch, modifiers: k.modifiers })
}

pub(super) fn compute_learning_flags(unavailable: bool, status: u32) -> u8 {
    let mut flags = 0u8;
    if unavailable {
        flags |= LEARNING_STATUS_UNAVAILABLE;
    }
    if status != 0 {
        flags |= LEARNING_STATUS_CANNOT_SAVE;
    }
    flags
}

pub(super) fn resolve_app_chat_state(cfg: &ConfigSnapshot, auth: &ConnAuth) -> u8 {
    if !auth.may_toggle_app_chat || auth.is_app_container {
        return APP_CHAT_HIDDEN;
    }
    let Some(exe) = auth.exe_basename.as_deref() else {
        return APP_CHAT_HIDDEN;
    };
    if crate::startup::is_app_chat_blocked(exe) {
        return APP_CHAT_HIDDEN;
    }
    let Some(id) = auth.identity else { return APP_CHAT_HIDDEN };
    if id.app_id_hash.is_none() {
        return APP_CHAT_HIDDEN;
    }
    if cfg.settings.profile_mode != 0 {
        return APP_CHAT_HIDDEN;
    }
    let policy = profile::ClientPolicy { is_app_container: false, identity: id };
    if profile::resolve_profile(0, &cfg.app_profiles_hashed, policy) == profile::PROFILE_CHAT {
        APP_CHAT_CHAT
    } else {
        APP_CHAT_FORMAL
    }
}
