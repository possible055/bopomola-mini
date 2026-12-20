use super::rerank::Owner;
use super::InputService;
use crate::debug_trace::sysinfo::{sample_process_resources, ProcessResources, ThreadCpu};
use crate::debug_trace::{sample_cpu, ActionTraceEvent, KeyTraceEvent, PollTraceEvent};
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
    pub(super) fn emit_key_trace(
        &self,
        me: Owner,
        target_profile: Profile,
        left_ctx_len: usize,
        out: &Out,
        tm: &KeyTimings,
    ) {
        let total_us = tm.t_total.map_or(0, |t| t.elapsed().as_micros() as u64);
        let cpu_us = tm.cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0));
        let io_read_bytes_delta =
            tm.res0.map_or(0, |r0| sample_process_resources().io_read_bytes.saturating_sub(r0.io_read_bytes));
        self.tracer.record_key(&KeyTraceEvent {
            conn: me.conn,
            ctx: me.ctx,
            profile: if target_profile == Profile::Chat { "chat" } else { "formal" },
            left_ctx_len,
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
            preedit_utf16: out.preedit.len(),
            commit_utf16: out.commit.len(),
            cand_count: out.candidates.len(),
            start_ts_us: tm.start_ts_us,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_action_trace(
        &self,
        kind: &str,
        me: Owner,
        start_ts_us: u64,
        t0: Option<Instant>,
        cpu0: Option<ThreadCpu>,
        composing: bool,
        out: &Out,
    ) {
        self.tracer.record_action(&ActionTraceEvent {
            kind,
            conn: me.conn,
            ctx: me.ctx,
            start_ts_us,
            dur_us: t0.map_or(0, |t| t.elapsed().as_micros() as u64),
            cpu_us: cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0)),
            composing,
            preedit_utf16: out.preedit.len(),
            commit_utf16: out.commit.len(),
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
        preedit_utf16: usize,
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
            preedit_utf16,
            cand_count,
        });
    }
}
