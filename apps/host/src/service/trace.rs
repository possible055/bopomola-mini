use super::rerank::Owner;
use super::{ConnAuth, InputService};
use crate::debug_trace::sysinfo::{sample_process_resources, ProcessResources, ThreadCpu};
use crate::debug_trace::{sample_cpu, ActionTraceEvent, KeyTraceEvent, PollTraceEvent};
use bopomola_engine::engine::{Key as CoreKey, KeyKind};
use bopomola_engine::lm::Profile;
use bopomola_protocol::Out;
use std::time::Instant;

pub(super) struct KeyTimings {
    pub start_ts_us: u64,
    pub should_wait: bool,
    pub wait_rerank_us: u64,
    pub wait_rerank_timed_out: bool,
    pub wait_rerank_applied: bool,
    pub lock_wait_us: u64,
    pub engine_key_us: u64,
    pub finalize_us: u64,
    pub t_total: Option<Instant>,
    pub cpu0: Option<ThreadCpu>,
    pub res0: Option<ProcessResources>,
    pub rerank_queued: bool,
    pub pred_queued: bool,
    pub composing_after: bool,
    pub window_after: bool,
}

impl InputService {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_key_trace(
        &self,
        me: Owner,
        auth: &ConnAuth,
        target_profile: Profile,
        core_key: CoreKey,
        left_update: Option<&str>,
        redacted: bool,
        out: &Out,
        tm: &KeyTimings,
    ) {
        let total_us = tm.t_total.map_or(0, |t| t.elapsed().as_micros() as u64);
        let cpu_us = tm.cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0));
        let io_read_bytes_delta =
            tm.res0.map_or(0, |r0| sample_process_resources().io_read_bytes.saturating_sub(r0.io_read_bytes));
        let preedit_s = String::from_utf16_lossy(&out.preedit);
        let commit_s = String::from_utf16_lossy(&out.commit);
        let cands_top: Vec<String> = if redacted {
            Vec::new()
        } else {
            out.candidates.iter().take(8).map(|c| String::from_utf16_lossy(c)).collect()
        };
        let left_len = left_update.map_or(0, |s| s.chars().count());
        let key_ch = matches!(core_key.kind, KeyKind::Char | KeyKind::Keypad).then_some(core_key.ch);
        self.tracer.record_key(&KeyTraceEvent {
            conn: me.conn,
            ctx: me.ctx,
            app: auth.debug_app.as_deref().or(auth.exe_basename.as_deref()),
            profile: if target_profile == Profile::Chat { "chat" } else { "formal" },
            redacted,
            key_kind: key_kind_name(core_key.kind),
            key_ch,
            modifiers: core_key.modifiers,
            left_ctx_len: left_len,
            left_ctx: left_update,
            should_wait_rerank: tm.should_wait,
            wait_rerank_us: tm.wait_rerank_us,
            wait_rerank_timed_out: tm.wait_rerank_timed_out,
            wait_rerank_applied: tm.wait_rerank_applied,
            lock_wait_us: tm.lock_wait_us,
            engine_key_us: tm.engine_key_us,
            finalize_us: tm.finalize_us,
            total_us,
            cpu_us,
            io_read_bytes_delta,
            handled: out.handled,
            composing: tm.composing_after,
            window: tm.window_after,
            took_over: out.took_over,
            core_error: out.core_error,
            rerank_queued: tm.rerank_queued,
            pred_queued: tm.pred_queued,
            preedit: &preedit_s,
            commit: &commit_s,
            cand_count: out.candidates.len(),
            cand_selected: out.candidate_selected,
            cands_top: &cands_top,
            start_ts_us: tm.start_ts_us,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_action_trace(
        &self,
        kind: &str,
        me: Owner,
        auth: &ConnAuth,
        redacted: bool,
        detail: &str,
        start_ts_us: u64,
        t0: Option<Instant>,
        cpu0: Option<ThreadCpu>,
        composing: bool,
        out: &Out,
    ) {
        let preedit_s = String::from_utf16_lossy(&out.preedit);
        let commit_s = String::from_utf16_lossy(&out.commit);
        self.tracer.record_action(&ActionTraceEvent {
            kind,
            conn: me.conn,
            ctx: me.ctx,
            app: auth.debug_app.as_deref().or(auth.exe_basename.as_deref()),
            redacted,
            detail,
            start_ts_us,
            dur_us: t0.map_or(0, |t| t.elapsed().as_micros() as u64),
            cpu_us: cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0)),
            composing,
            preedit: &preedit_s,
            commit: &commit_s,
            cand_count: out.candidates.len(),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_poll_trace(
        &self,
        me: Owner,
        acked: u64,
        start_ts_us: u64,
        t0: Option<Instant>,
        apply_us: u64,
        result: &str,
        applied_kind: &str,
        rerank_pending: bool,
        pred_pending: bool,
        redacted: bool,
        preedit: &str,
        cand_count: usize,
    ) {
        self.tracer.record_poll(&PollTraceEvent {
            conn: me.conn,
            ctx: me.ctx,
            acked,
            start_ts_us,
            dur_us: t0.map_or(0, |t| t.elapsed().as_micros() as u64),
            apply_us,
            result,
            applied_kind,
            rerank_pending,
            pred_pending,
            redacted,
            preedit,
            cand_count,
        });
    }
}

pub(super) fn is_password_manager_auth(auth: &ConnAuth) -> bool {
    auth.debug_app.as_deref() == Some("<password_manager>")
        || auth.exe_basename.as_deref().is_some_and(crate::startup::is_password_manager_exe)
}

fn key_kind_name(k: KeyKind) -> &'static str {
    match k {
        KeyKind::Char => "char",
        KeyKind::Backspace => "backspace",
        KeyKind::Enter => "enter",
        KeyKind::Space => "space",
        KeyKind::Esc => "esc",
        KeyKind::Left => "left",
        KeyKind::Right => "right",
        KeyKind::Up => "up",
        KeyKind::Down => "down",
        KeyKind::PageUp => "page_up",
        KeyKind::PageDown => "page_down",
        KeyKind::Home => "home",
        KeyKind::End => "end",
        KeyKind::Delete => "delete",
        KeyKind::Tab => "tab",
        KeyKind::Keypad => "keypad",
    }
}
