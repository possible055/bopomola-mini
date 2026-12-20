pub mod json;
pub mod sysinfo;
mod writer;

use self::json::JsonObj;
use self::sysinfo::{
    current_pid, current_tid, sample_process_resources, sample_thread_cpu, wall_time_ms, ProcessResources, ThreadCpu,
};
use self::writer::{spawn_writer, TraceCmd, WriterHandle};
use bopomola_config::Settings;
use bopomola_engine::api::{
    set_debug_trace_enabled, tinylm_kernel_name, PredTrace, RerankTrace, StretchTrace, TinyLmTraceStats,
};
use bopomola_engine::engine::AssetMode;
use bopomola_protocol::ids::IDS;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

pub struct SessionMeta<'a> {
    pub asset_mode: AssetMode,
    pub settings: &'a Settings,
    pub reason: &'a str,
}

pub struct KeyTraceEvent<'a> {
    pub conn: u64,
    pub ctx: u64,
    pub app: Option<&'a str>,
    pub profile: &'a str,
    pub redacted: bool,
    pub key_kind: &'a str,
    pub key_ch: Option<char>,
    pub modifiers: u32,
    pub left_ctx_len: usize,
    pub left_ctx: Option<&'a str>,
    pub should_wait_rerank: bool,
    pub wait_rerank_us: u64,
    pub wait_rerank_timed_out: bool,
    pub wait_rerank_applied: bool,
    pub lock_wait_us: u64,
    pub engine_key_us: u64,
    pub finalize_us: u64,
    pub total_us: u64,
    pub cpu_us: u64,
    pub io_read_bytes_delta: u64,
    pub handled: bool,
    pub composing: bool,
    pub window: bool,
    pub took_over: bool,
    pub core_error: bool,
    pub rerank_queued: bool,
    pub pred_queued: bool,
    pub preedit: &'a str,
    pub commit: &'a str,
    pub cand_count: usize,
    pub cand_selected: i32,
    pub cands_top: &'a [String],
    pub start_ts_us: u64,
}

pub struct ActionTraceEvent<'a> {
    pub kind: &'a str,
    pub conn: u64,
    pub ctx: u64,
    pub app: Option<&'a str>,
    pub redacted: bool,
    pub detail: &'a str,
    pub start_ts_us: u64,
    pub dur_us: u64,
    pub cpu_us: u64,
    pub composing: bool,
    pub preedit: &'a str,
    pub commit: &'a str,
    pub cand_count: usize,
}

pub struct PollTraceEvent<'a> {
    pub conn: u64,
    pub ctx: u64,
    pub acked: u64,
    pub start_ts_us: u64,
    pub dur_us: u64,
    pub apply_us: u64,
    pub result: &'a str,
    pub applied_kind: &'a str,
    pub rerank_pending: bool,
    pub pred_pending: bool,
    pub redacted: bool,
    pub preedit: &'a str,
    pub cand_count: usize,
}

pub struct JobTraceMeta {
    pub job_id: u64,
    pub owner_conn: u64,
    pub owner_ctx: u64,
    pub generation: u64,
    pub redacted: bool,
    pub queued_at_us: Option<u64>,
    pub started_at_us: u64,
    pub dur_us: u64,
    pub cpu_us: u64,
    pub io_read_bytes_delta: u64,
    pub page_faults_delta: u64,
    pub outcome: &'static str,
}

pub struct SettingsReloadTrace {
    pub start_ts_us: u64,
    pub dur_us: u64,
    pub cpu_us: u64,
    pub need_live: bool,
    pub rebuilt_engine: bool,
    pub rebuild_us: u64,
    pub rebuild_failed: bool,
    pub installed_immediately: bool,
    pub debug_trace: bool,
}

pub struct DebugTracer {
    enabled: AtomicBool,
    force_cli: bool,
    origin: Instant,
    dir: Option<PathBuf>,
    dropped: AtomicU64,
    next_job_id: AtomicU64,
    writer: Mutex<Option<WriterHandle>>,
}

impl DebugTracer {
    pub fn new(dir: Option<PathBuf>, force_cli: bool) -> Self {
        Self {
            enabled: AtomicBool::new(false),
            force_cli,
            origin: Instant::now(),
            dir,
            dropped: AtomicU64::new(0),
            next_job_id: AtomicU64::new(1),
            writer: Mutex::new(None),
        }
    }

    pub fn default_dir() -> Option<PathBuf> {
        let base = std::env::var_os("LOCALAPPDATA")?;
        Some(PathBuf::from(base).join(IDS.data_dir).join("debug"))
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn now_us(&self) -> u64 {
        self.origin.elapsed().as_micros() as u64
    }

    #[inline]
    pub fn next_job_id(&self) -> u64 {
        self.next_job_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn sync_enabled(&self, reg_enabled: bool, meta: SessionMeta<'_>) {
        let want = self.force_cli || reg_enabled;
        let mut g = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        let currently_on = g.is_some();
        if want == currently_on {
            return;
        }
        if want {
            let Some(dir) = self.dir.clone() else { return };
            let Some(handle) = spawn_writer(dir) else { return };
            let res = sample_process_resources();
            let mut o = self.base_event("session_start", self.now_us(), "host");
            o.u64("wall_ms", wall_time_ms());
            o.u64("pid", u64::from(current_pid()));
            o.str("reason", meta.reason);
            o.str("asset_mode", if meta.asset_mode == AssetMode::SpeedFirst { "speed_first" } else { "memory_first" });
            o.str("kernel", tinylm_kernel_name());
            o.u64("layout", u64::from(meta.settings.layout));
            o.u64("packs_mask", u64::from(meta.settings.packs_mask()));
            o.bool("prediction", meta.settings.prediction);
            o.bool("rerank", meta.settings.rerank);
            o.u64("rerank_level", u64::from(meta.settings.rerank_level));
            o.u64("profile_mode", u64::from(meta.settings.profile_mode));
            o.bool("english", meta.settings.english);
            o.bool("force_cli", self.force_cli);
            o.str("trace_file", &handle.path.to_string_lossy());
            o.obj("res", |r| write_resources(r, &res));
            let _ = handle.tx.try_send(TraceCmd::Line(o.finish()));
            *g = Some(handle);
            self.enabled.store(true, Ordering::Release);
            set_debug_trace_enabled(true);
        } else {
            self.enabled.store(false, Ordering::Release);
            set_debug_trace_enabled(false);
            if let Some(handle) = g.take() {
                let res = sample_process_resources();
                let mut o = self.base_event("session_end", self.now_us(), "host");
                o.u64("wall_ms", wall_time_ms());
                o.str("reason", meta.reason);
                o.u64("dropped_events", self.dropped.load(Ordering::Relaxed));
                o.obj("res", |r| write_resources(r, &res));
                let _ = handle.tx.try_send(TraceCmd::Line(o.finish()));
                let _ = handle.tx.send(TraceCmd::Stop);
                drop(g);
                let _ = handle.join.join();
            }
        }
    }

    fn emit(&self, line: String) {
        let g = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(h) = g.as_ref() else { return };
        if h.tx.try_send(TraceCmd::Line(line)).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn base_event(&self, ev: &str, ts_us: u64, thread: &str) -> JsonObj {
        let mut o = JsonObj::new();
        o.str("ev", ev);
        o.u64("ts_us", ts_us);
        o.u64("tid", u64::from(current_tid()));
        o.str("thread", thread);
        o
    }

    pub fn record_startup(
        &self,
        assets_load_us: u64,
        service_init_us: u64,
        before: ProcessResources,
        after: ProcessResources,
    ) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("startup_load", 0, "host");
        o.u64("assets_load_us", assets_load_us);
        o.u64("service_init_us", service_init_us);
        o.u64("dur_us", assets_load_us + service_init_us);
        o.obj("res_before", |r| write_resources(r, &before));
        o.obj("res_after", |r| write_resources(r, &after));
        self.emit(o.finish());
    }

    pub fn record_conn(&self, ev: &str, conn: u64, app: Option<&str>, is_app_container: bool, may_learn_write: bool) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event(ev, self.now_us(), "pipe");
        o.u64("conn", conn);
        o.opt_str("app", app);
        o.bool("is_app_container", is_app_container);
        o.bool("may_learn_write", may_learn_write);
        self.emit(o.finish());
    }

    pub fn record_key(&self, e: &KeyTraceEvent<'_>) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("key", e.start_ts_us, "pipe");
        o.u64("conn", e.conn);
        o.u64("ctx", e.ctx);
        o.opt_str("app", e.app);
        o.str("profile", e.profile);
        o.bool("redacted", e.redacted);
        o.str("key_kind", e.key_kind);
        if e.redacted {
            o.opt_str("key_ch", None);
        } else {
            let ch_s = e.key_ch.map(|c| c.to_string());
            o.opt_str("key_ch", ch_s.as_deref());
        }
        o.u64("modifiers", u64::from(e.modifiers));
        o.u64("left_ctx_len", e.left_ctx_len as u64);
        o.opt_str("left_ctx", if e.redacted { None } else { e.left_ctx });
        o.bool("should_wait_rerank", e.should_wait_rerank);
        o.u64("wait_rerank_us", e.wait_rerank_us);
        o.bool("wait_rerank_timed_out", e.wait_rerank_timed_out);
        o.bool("wait_rerank_applied", e.wait_rerank_applied);
        o.u64("lock_wait_us", e.lock_wait_us);
        o.u64("engine_key_us", e.engine_key_us);
        o.u64("finalize_us", e.finalize_us);
        o.u64("dur_us", e.total_us);
        o.u64("cpu_us", e.cpu_us);
        o.u64("io_read_bytes_delta", e.io_read_bytes_delta);
        o.bool("handled", e.handled);
        o.bool("composing", e.composing);
        o.bool("window", e.window);
        o.bool("took_over", e.took_over);
        o.bool("core_error", e.core_error);
        o.bool("rerank_queued", e.rerank_queued);
        o.bool("pred_queued", e.pred_queued);
        o.u64("preedit_chars", e.preedit.chars().count() as u64);
        o.u64("commit_chars", e.commit.chars().count() as u64);
        o.u64("cand_count", e.cand_count as u64);
        o.i64("cand_selected", i64::from(e.cand_selected));
        if !e.redacted {
            o.str("preedit", e.preedit);
            o.str("commit", e.commit);
            o.str_arr("cands_top", e.cands_top);
        }
        self.emit(o.finish());
    }

    pub fn record_action(&self, e: &ActionTraceEvent<'_>) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event(e.kind, e.start_ts_us, "pipe");
        o.u64("conn", e.conn);
        o.u64("ctx", e.ctx);
        o.opt_str("app", e.app);
        o.bool("redacted", e.redacted);
        o.str("detail", e.detail);
        o.u64("dur_us", e.dur_us);
        o.u64("cpu_us", e.cpu_us);
        o.bool("composing", e.composing);
        o.u64("preedit_chars", e.preedit.chars().count() as u64);
        o.u64("commit_chars", e.commit.chars().count() as u64);
        o.u64("cand_count", e.cand_count as u64);
        if !e.redacted {
            o.str("preedit", e.preedit);
            o.str("commit", e.commit);
        }
        self.emit(o.finish());
    }

    pub fn record_poll(&self, e: &PollTraceEvent<'_>) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("poll", e.start_ts_us, "pipe");
        o.u64("conn", e.conn);
        o.u64("ctx", e.ctx);
        o.u64("acked", e.acked);
        o.u64("dur_us", e.dur_us);
        o.u64("apply_us", e.apply_us);
        o.str("result", e.result);
        o.str("applied_kind", e.applied_kind);
        o.bool("rerank_pending", e.rerank_pending);
        o.bool("pred_pending", e.pred_pending);
        o.u64("preedit_chars", e.preedit.chars().count() as u64);
        o.u64("cand_count", e.cand_count as u64);
        if !e.redacted && !e.preedit.is_empty() {
            o.str("preedit", e.preedit);
        }
        self.emit(o.finish());
    }

    pub fn record_rerank_job(&self, meta: &JobTraceMeta, trace: Option<&RerankTrace>) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("rerank_job", meta.started_at_us, "rerank");
        write_job_meta(&mut o, meta);
        if let Some(t) = trace {
            o.u64("engine_run_us", t.run_us);
            o.u64("stretch_count", t.stretches.len() as u64);
            let redacted = meta.redacted;
            o.obj_arr("stretches", &t.stretches, |so, st| write_stretch(so, st, redacted));
        }
        self.emit(o.finish());
    }

    pub fn record_pred_job(&self, meta: &JobTraceMeta, trace: Option<&PredTrace>) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("pred_job", meta.started_at_us, "pred");
        write_job_meta(&mut o, meta);
        if let Some(t) = trace {
            o.u64("engine_run_us", t.run_us);
            o.u64("index_scan_us", t.index_scan_us);
            o.u64("model_score_us", t.model_score_us);
            o.u64("query_count", t.query_count as u64);
            o.u64("q_digits", t.q_digits as u64);
            o.u64("q_english", t.q_english as u64);
            o.u64("q_general", t.q_general as u64);
            o.u64("q_next_word", t.q_next_word as u64);
            o.u64("total_hits", t.total_hits as u64);
            o.bool("model_scored", t.model_scored);
            o.str("model_skip_reason", t.model_skip_reason);
            if let Some(tl) = &t.tinylm {
                if tl.forward_calls > 0 {
                    o.obj("tinylm", |to| write_tinylm(to, tl));
                }
            }
            if !meta.redacted {
                o.str_arr("top_words", &t.top_words);
            }
        }
        self.emit(o.finish());
    }

    pub fn record_job_dropped(
        &self,
        kind: &str,
        job_id: u64,
        generation: u64,
        queued_at_us: Option<u64>,
        reason: &str,
    ) {
        if !self.is_enabled() {
            return;
        }
        let now = self.now_us();
        let mut o = self.base_event(kind, now, "host");
        o.u64("job_id", job_id);
        o.u64("generation", generation);
        o.u64("queued_for_us", queued_at_us.map_or(0, |q| now.saturating_sub(q)));
        o.str("reason", reason);
        self.emit(o.finish());
    }

    pub fn record_settings_reload(&self, e: &SettingsReloadTrace) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("settings_reload", e.start_ts_us, "host");
        o.u64("dur_us", e.dur_us);
        o.u64("cpu_us", e.cpu_us);
        o.bool("need_live", e.need_live);
        o.bool("rebuilt_engine", e.rebuilt_engine);
        o.u64("rebuild_us", e.rebuild_us);
        o.bool("rebuild_failed", e.rebuild_failed);
        o.bool("installed_immediately", e.installed_immediately);
        o.bool("debug_trace", e.debug_trace);
        self.emit(o.finish());
    }

    pub fn record_memory_trim(
        &self,
        start_ts_us: u64,
        dur_us: u64,
        force: bool,
        did_trim: bool,
        before: ProcessResources,
        after: ProcessResources,
    ) {
        if !self.is_enabled() {
            return;
        }
        let mut o = self.base_event("memory_trim", start_ts_us, "trim");
        o.u64("dur_us", dur_us);
        o.bool("force", force);
        o.bool("did_trim", did_trim);
        o.obj("res_before", |r| write_resources(r, &before));
        o.obj("res_after", |r| write_resources(r, &after));
        self.emit(o.finish());
    }

    pub fn record_resource_sample(&self, active_conns: u64) {
        if !self.is_enabled() {
            return;
        }
        let res = sample_process_resources();
        let mut o = self.base_event("resource_sample", self.now_us(), "sampler");
        o.u64("wall_ms", wall_time_ms());
        o.u64("active_conns", active_conns);
        o.u64("dropped_events", self.dropped.load(Ordering::Relaxed));
        o.obj("res", |r| write_resources(r, &res));
        self.emit(o.finish());
    }
}

impl Drop for DebugTracer {
    fn drop(&mut self) {
        let mut g = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(h) = g.take() {
            self.enabled.store(false, Ordering::Release);
            set_debug_trace_enabled(false);
            let _ = h.tx.send(TraceCmd::Stop);
            drop(g);
            let _ = h.join.join();
        }
    }
}

pub fn sample_cpu() -> ThreadCpu {
    sample_thread_cpu()
}

fn write_job_meta(o: &mut JsonObj, meta: &JobTraceMeta) {
    o.u64("job_id", meta.job_id);
    o.u64("conn", meta.owner_conn);
    o.u64("ctx", meta.owner_ctx);
    o.u64("generation", meta.generation);
    o.bool("redacted", meta.redacted);
    o.u64("queue_wait_us", meta.queued_at_us.map_or(0, |q| meta.started_at_us.saturating_sub(q)));
    o.u64("dur_us", meta.dur_us);
    o.u64("cpu_us", meta.cpu_us);
    o.u64("io_read_bytes_delta", meta.io_read_bytes_delta);
    o.u64("page_faults_delta", meta.page_faults_delta);
    o.str("outcome", meta.outcome);
}

fn write_stretch(o: &mut JsonObj, st: &StretchTrace, redacted: bool) {
    o.u64("n_cands", st.n_cands as u64);
    o.u64("left_chars", st.left_chars as u64);
    o.u64("max_cand_chars", st.max_cand_chars as u64);
    o.bool("colloquial", st.colloquial);
    o.u64("level", u64::from(st.level));
    o.bool("model_ran", st.model_ran);
    o.u64("shown", st.shown as u64);
    o.u64("pick", st.pick as u64);
    o.bool("changed_pick", st.changed_pick);
    o.bool("overturned", st.overturned);
    o.u64("stretch_us", st.stretch_us);
    o.f64_arr("ng", &st.ng);
    if let Some(ll) = &st.ll {
        o.f64_arr("ll", ll);
    }
    if let Some(tl) = &st.tinylm {
        if tl.forward_calls > 0 {
            o.obj("tinylm", |to| write_tinylm(to, tl));
        }
    }
    if !redacted {
        o.str("key", &st.key);
        o.str("shown_text", &st.shown_text);
        o.str("picked_text", &st.picked_text);
        o.str_arr("cands", &st.cands);
    }
}

fn write_tinylm(o: &mut JsonObj, s: &TinyLmTraceStats) {
    o.str("path", s.path);
    o.str("kernel", s.kernel);
    o.u64("forward_calls", u64::from(s.forward_calls));
    o.u64("n_cands", s.n_cands as u64);
    o.u64("n_groups", s.n_groups as u64);
    o.u64("prefix_rows", s.prefix_rows as u64);
    o.u64("suffix_rows", s.suffix_rows as u64);
    o.u64("cached_prefix_hit_rows", s.cached_prefix_hit_rows as u64);
    o.u64("saved_prefix_rows", s.saved_prefix_rows as u64);
    o.u64("logits_rows", s.logits_rows as u64);
    o.u64("emb_us", s.emb_us);
    o.u64("pass1_us", s.pass1_us);
    o.u64("pass2_us", s.pass2_us);
    o.u64("pass3_logits_us", s.pass3_logits_us);
    o.u64("linear_gemm_us", s.linear_gemm_us);
    o.u64("linear_gemm_calls", u64::from(s.linear_gemm_calls));
    o.u64("linear_q8_read_us", s.linear_q8_read_us);
    o.u64("linear_q8_read_bytes", s.linear_q8_read_bytes);
    o.u64("attn_us", s.attn_us);
    o.u64("layernorm_us", s.layernorm_us);
    o.u64("gelu_us", s.gelu_us);
    o.u64("logits_gemm_us", s.logits_gemm_us);
    o.u64("logits_q8_read_us", s.logits_q8_read_us);
    o.u64("logits_q8_read_bytes", s.logits_q8_read_bytes);
    o.u64("softmax_us", s.softmax_us);
}

fn write_resources(o: &mut JsonObj, r: &ProcessResources) {
    o.u64("working_set_bytes", r.working_set_bytes);
    o.u64("peak_working_set_bytes", r.peak_working_set_bytes);
    o.u64("private_bytes", r.private_bytes);
    o.u64("page_faults", r.page_faults);
    o.u64("proc_user_us", r.proc_user_us);
    o.u64("proc_kernel_us", r.proc_kernel_us);
    o.u64("io_read_ops", r.io_read_ops);
    o.u64("io_read_bytes", r.io_read_bytes);
    o.u64("io_write_ops", r.io_write_ops);
    o.u64("io_write_bytes", r.io_write_bytes);
}
