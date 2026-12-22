use super::rerank::Owner;
use super::{ConfigSnapshot, ConnAuth, EngineSlot, InputService};
use crate::config::profile;
use bopomola_engine::api::BackgroundJob;
use bopomola_engine::engine::{Engine, EngineError, Key as CoreKey, KeyKind, Output, ResetMode};
use bopomola_protocol::{
    APP_CHAT_CHAT, APP_CHAT_FORMAL, APP_CHAT_HIDDEN, CAND_MAX, Key as WireKey, LEARNING_STATUS_CANNOT_SAVE,
    LEARNING_STATUS_UNAVAILABLE, Out,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

impl InputService {
    pub(super) fn sync_rerank(&self, slot: &mut EngineSlot) -> bool {
        let Some(owner) = slot.owner else { return false };
        if let Some(job) = slot.engine.take_rerank_job() {
            return self.rerank_worker.put(owner, BackgroundJob::Rerank(job));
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
            return self.pred_worker.put(me, BackgroundJob::Predict(job));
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
        let commit_str = if slot.simplified_on && !o.commit.is_empty() {
            slot.simplified.as_deref().map_or_else(|| o.commit.clone(), |c| c.convert(&o.commit))
        } else {
            o.commit.clone()
        };
        let pre_len = preedit.len() as u32;
        let candidates: Vec<Vec<u16>> =
            o.candidates.iter().take(CAND_MAX).map(|c| c.encode_utf16().collect()).collect();
        let has_cands = !candidates.is_empty();
        let selected = o.selected.map_or(-1, |i| i as i32);
        Out {
            config_gen: cfg_gen,
            ran: true,
            core_error: false,
            took_over,
            handled: o.handled,
            pending,
            pred_pending,
            commit: commit_str.encode_utf16().collect(),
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
            english_run_utf16_start: o.english_run_utf16_start,
            english_run_utf16_len: o.english_run_utf16_len,
            active_span_utf16_start: o.active_span_utf16_start,
            active_span_utf16_len: o.active_span_utf16_len,
            unfinished_span_utf16_start,
            unfinished_span_utf16_len,
            candidates,
        }
    }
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
