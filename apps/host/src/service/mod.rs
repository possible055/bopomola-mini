//! Self-contained host service (`InputService`) encapsulating engine ownership, background rerank/prediction,
//! configuration snapshots, and panic/error guarding.
//!
//! No global mutable statics: tests construct an `InputService` with a `MemoryStore` and real `Assets`,
//! then drive `handle(conn, msg, &auth)` directly without named pipes or Win32 tokens.

mod output;
mod reload;
pub mod rerank;
mod trace;
mod worker;

#[cfg(test)]
mod tests;

pub(crate) use worker::run_job;
pub use worker::BackgroundWorker;

use self::output::{compute_learning_flags, empty_out, resolve_app_chat_state, run_engine_guarded, to_core_key};
use self::reload::{load_simplified, resolve_shuangpin};
use self::rerank::Owner;
use self::trace::{is_password_manager_auth, KeyTimings};
use crate::config;
use crate::config::profile::{self, AppIdentity};
use crate::debug_trace::sysinfo::sample_process_resources;
use crate::debug_trace::{sample_cpu, DebugTracer, SessionMeta};
use crate::simplified::SimplifiedConverter;
use bopomola_config::{ProfileMode, SettingKey, Settings, SettingsStore};
use bopomola_engine::api::{Assets, BuildConfig, JobResult, KeyContext, LiveConfig};
use bopomola_engine::engine::{Engine, EngineError, KeyKind, Layout, ResetMode};
use bopomola_engine::lm::Profile;
use bopomola_protocol::{
    self as proto, ClientConfig, ClientMsg, Key as WireKey, MenuAction, Out, PollResult, Polled, ServerMsg,
    LEARNING_STATUS_UNAVAILABLE,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};
use std::time::{Duration, Instant};

static START: OnceLock<Instant> = OnceLock::new();

pub fn now_secs() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_secs()
}

/// Connection identifier assigned by the transport layer.
pub type ConnId = u64;

/// How long Enter waits for an in-flight semantic rerank before committing what is on screen.
const ENTER_RERANK_WAIT: Duration = Duration::from_millis(100);
/// Minimum gap between host menu write actions (WIN-W12 S7).
const MENU_WRITE_MIN_GAP: Duration = Duration::from_millis(150);

/// Verified authorization flags derived from the client's OS token (or mocked in tests).
#[derive(Clone)]
pub struct ConnAuth {
    pub may_learn_read: bool,
    pub may_learn_write: bool,
    pub may_clear_learning: bool,
    pub may_menu_action: bool,
    pub may_toggle_app_chat: bool,
    pub allow_left_context: bool,
    pub is_app_container: bool,
    pub identity: Option<AppIdentity>,
    /// Transient OS-verified executable basename (populated only when `may_toggle_app_chat` passed).
    pub exe_basename: Option<String>,
    /// Debug-trace-only application label (redacted for password managers).
    pub debug_app: Option<String>,
}

impl Default for ConnAuth {
    fn default() -> Self {
        Self {
            may_learn_read: true,
            may_learn_write: true,
            may_clear_learning: true,
            may_menu_action: true,
            may_toggle_app_chat: false,
            allow_left_context: true,
            is_app_container: false,
            identity: None,
            exe_basename: None,
            debug_app: None,
        }
    }
}

/// Optional callback invoked when `MenuAction::OpenSettings` or `OpenClearLearning` is requested.
pub type LaunchCallback = Arc<dyn Fn(Option<&str>) + Send + Sync>;

/// Optional callback returning custom Double Pinyin scheme bytes (read outside locks).
pub type ShuangpinLoader = Arc<dyn Fn() -> Option<Vec<u8>> + Send + Sync>;

struct PendingEngine {
    engine: Engine,
    build: BuildConfig,
    rerank_levels_mask: u8,
}

struct Snapshot {
    id: u64,
    out: Out,
}

#[derive(Clone, Copy)]
struct EngineMeta {
    rev: u64,
    build: BuildConfig,
    rerank_levels_mask: u8,
    learning_status_flags: u8,
}

struct EngineSlot {
    engine: Engine,
    engine_rev: u64,
    build: BuildConfig,
    rerank_levels_mask: u8,
    active_profile: Profile,
    pending: Option<PendingEngine>,
    owner: Option<Owner>,
    composing: bool,
    window: bool,
    selected_top: bool,
    space_commits_ready: bool,
    snap: Option<Snapshot>,
    snaps: u64,
    learning_dir: Option<PathBuf>,
    learning_unavailable: bool,
    ctx_allow_learning: bool,
    ctx_redacted: bool,
    simplified: Option<Arc<SimplifiedConverter>>,
    simplified_on: bool,
}

impl EngineSlot {
    fn meta(&self) -> EngineMeta {
        EngineMeta {
            rev: self.engine_rev,
            build: self.build,
            rerank_levels_mask: self.rerank_levels_mask,
            learning_status_flags: compute_learning_flags(self.learning_unavailable, self.engine.learning_status()),
        }
    }
}

struct ConfigSnapshot {
    settings: Settings,
    config_gen: u64,
    engine_rev: u64,
    client_config: ClientConfig,
    live: LiveConfig,
    app_profiles_hashed: HashMap<u64, u8>,
}

/// Core host service managing one shared `Engine`, background jobs, and live settings reload.
pub struct InputService {
    assets: Arc<Assets>,
    slot: Mutex<EngineSlot>,
    rerank_worker: BackgroundWorker,
    pred_worker: BackgroundWorker,
    config: RwLock<ConfigSnapshot>,
    store: Arc<dyn SettingsStore>,
    rebuild_lock: Mutex<()>,
    menu_write_last: Mutex<Option<Instant>>,
    launcher: Option<LaunchCallback>,
    shuangpin_loader: Option<ShuangpinLoader>,
    last_activity_secs: AtomicU64,
    activity_seq: AtomicU64,
    tracer: Arc<DebugTracer>,
}

impl InputService {
    #[cfg(test)]
    pub fn new(
        assets: Arc<Assets>,
        store: Arc<dyn SettingsStore>,
        learning_dir: Option<PathBuf>,
        launcher: Option<LaunchCallback>,
        shuangpin_loader: Option<ShuangpinLoader>,
    ) -> Result<Self, EngineError> {
        Self::new_with_tracer(
            assets,
            store,
            learning_dir,
            launcher,
            shuangpin_loader,
            Arc::new(DebugTracer::new(None, false)),
        )
    }

    pub fn new_with_tracer(
        assets: Arc<Assets>,
        store: Arc<dyn SettingsStore>,
        learning_dir: Option<PathBuf>,
        launcher: Option<LaunchCallback>,
        shuangpin_loader: Option<ShuangpinLoader>,
        tracer: Arc<DebugTracer>,
    ) -> Result<Self, EngineError> {
        let settings = store.load();
        tracer.sync_enabled(
            settings.debug_trace,
            SessionMeta { asset_mode: assets.mode(), settings: &settings, reason: "startup" },
        );
        let shuangpin = resolve_shuangpin(&settings, shuangpin_loader.as_deref());
        let (build, live, mut client_config) =
            config::map_settings(&settings, shuangpin, Profile::Formal, 1, 0, LEARNING_STATUS_UNAVAILABLE);
        let mut engine = Engine::from_assets(&assets, &build, &live)?;
        let rerank_levels_mask = (engine.rerank_levels() & 0x07) as u8;
        let learning_unavailable = match &learning_dir {
            Some(dir) => engine.learning_open(dir).is_err(),
            None => true,
        };
        let learning_flags = compute_learning_flags(learning_unavailable, engine.learning_status());
        client_config.rerank_levels_mask = rerank_levels_mask;
        client_config.loaded_packs_mask = build.packs;
        client_config.learning_status_flags = learning_flags;
        let simplified = settings.simplified_output.then(|| load_simplified(assets.install_dir())).flatten();
        let hashed = profile::build_hashed_profiles(&settings.app_profiles);

        Ok(Self {
            assets,
            slot: Mutex::new(EngineSlot {
                engine,
                engine_rev: 1,
                build,
                rerank_levels_mask,
                active_profile: Profile::Formal,
                pending: None,
                owner: None,
                composing: false,
                window: false,
                selected_top: false,
                space_commits_ready: false,
                snap: None,
                snaps: 0,
                learning_dir,
                learning_unavailable,
                ctx_allow_learning: false,
                ctx_redacted: false,
                simplified,
                simplified_on: settings.simplified_output,
            }),
            rerank_worker: BackgroundWorker::spawn("bopomola-mini-rerank", Arc::clone(&tracer), run_job),
            pred_worker: BackgroundWorker::spawn("bopomola-mini-pred", Arc::clone(&tracer), run_job),
            config: RwLock::new(ConfigSnapshot {
                settings,
                config_gen: 1,
                engine_rev: 1,
                client_config,
                live,
                app_profiles_hashed: hashed,
            }),
            store,
            rebuild_lock: Mutex::new(()),
            menu_write_last: Mutex::new(None),
            launcher,
            shuangpin_loader,
            last_activity_secs: AtomicU64::new(now_secs()),
            activity_seq: AtomicU64::new(0),
            tracer,
        })
    }

    pub fn tracer(&self) -> &Arc<DebugTracer> {
        &self.tracer
    }

    pub fn activity_seq(&self) -> u64 {
        self.activity_seq.load(Ordering::Acquire)
    }

    pub fn last_activity_secs(&self) -> u64 {
        self.last_activity_secs.load(Ordering::Acquire)
    }

    fn touch_activity(&self) {
        self.last_activity_secs.store(now_secs(), Ordering::Release);
        self.activity_seq.fetch_add(1, Ordering::AcqRel);
    }

    /// Trims engine caches (and drops cached Simplified table if `force` or idle).
    pub fn trim_memory(&self, force: bool) -> bool {
        let trace_on = self.tracer.is_enabled();
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t0 = trace_on.then(Instant::now);
        let res_before = trace_on.then(sample_process_resources);
        let displaced = {
            let mut slot = if force {
                self.slot.lock().unwrap_or_else(PoisonError::into_inner)
            } else {
                match self.slot.try_lock() {
                    Ok(g) => g,
                    Err(std::sync::TryLockError::WouldBlock) => return false,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                }
            };
            if !force && slot.composing {
                return false;
            }
            slot.engine.trim_memory();
            if force && !slot.simplified_on {
                slot.simplified.take()
            } else {
                None
            }
        };
        drop(displaced);
        if let (Some(t), Some(before)) = (t0, res_before) {
            let after = sample_process_resources();
            self.tracer.record_memory_trim(start_ts_us, t.elapsed().as_micros() as u64, force, true, before, after);
        }
        true
    }

    pub fn client_config(&self) -> ClientConfig {
        self.config.read().unwrap_or_else(PoisonError::into_inner).client_config
    }

    pub fn client_config_for(&self, auth: &ConnAuth) -> ClientConfig {
        let g = self.config.read().unwrap_or_else(PoisonError::into_inner);
        let mut cfg = g.client_config;
        cfg.app_chat_state = resolve_app_chat_state(&g, auth);
        cfg
    }

    /// Central handler for all decoded `ClientMsg` variants.
    pub fn handle(&self, conn: ConnId, msg: ClientMsg, auth: &ConnAuth) -> Option<ServerMsg> {
        match msg {
            ClientMsg::Hello { .. } => None,
            ClientMsg::GetConfig => Some(ServerMsg::Config(self.client_config_for(auth))),
            ClientMsg::Key { ctx, key, allow_learning, mut left_context } => {
                let sanitized = WireKey { modifiers: crate::startup::sanitize_modifiers(key.modifiers), ..key };
                let out = self.handle_key(Owner { conn, ctx }, sanitized, &mut left_context, allow_learning, auth);
                left_context.fill(0);
                std::hint::black_box(&left_context);
                Some(ServerMsg::Out(out))
            }
            ClientMsg::Pick { ctx, index, allow_learning } => {
                let out = self.handle_pick(Owner { conn, ctx }, index, allow_learning, auth);
                Some(ServerMsg::Out(out))
            }
            ClientMsg::Page { ctx, delta } => {
                let out = self.handle_page(Owner { conn, ctx }, delta, auth);
                Some(ServerMsg::Out(out))
            }
            ClientMsg::SetAscii { ctx, on, allow_learning } => {
                let out = self.handle_set_ascii(Owner { conn, ctx }, on, allow_learning, auth);
                Some(ServerMsg::Out(out))
            }
            ClientMsg::Poll { ctx, snap } => Some(ServerMsg::Polled(self.handle_poll(Owner { conn, ctx }, snap))),
            ClientMsg::Release { ctx } | ClientMsg::Reset { ctx } => {
                self.release_or_reset_owner(Owner { conn, ctx });
                None
            }
            ClientMsg::ClearLearning => {
                if !auth.may_clear_learning {
                    return None;
                }
                Some(ServerMsg::Cleared { ok: self.clear_learning() })
            }
            ClientMsg::MenuAction { action } => {
                if !auth.may_menu_action {
                    return None;
                }
                let act = MenuAction::from_u8(action)?;
                let live_cfg = self.client_config();
                if crate::startup::menu_action_precondition_ok(act, &live_cfg, auth.may_toggle_app_chat) {
                    let is_launch = matches!(act, MenuAction::OpenSettings | MenuAction::OpenClearLearning);
                    if is_launch {
                        self.handle_menu_action(act, auth);
                    } else {
                        let allowed = {
                            let mut last = self.menu_write_last.lock().unwrap_or_else(PoisonError::into_inner);
                            crate::startup::rate_limit_allow(&mut last, Instant::now(), MENU_WRITE_MIN_GAP)
                        };
                        if allowed {
                            let cfg2 = self.client_config();
                            if crate::startup::menu_action_precondition_ok(act, &cfg2, auth.may_toggle_app_chat) {
                                self.handle_menu_action(act, auth);
                            }
                        }
                    }
                }
                Some(ServerMsg::Config(self.client_config_for(auth)))
            }
        }
    }

    /// Cleans up ownership and promotes any parked rebuilt engine when a client disconnects.
    pub fn drop_connection(&self, conn: ConnId) {
        self.cleanup_owner_if(|o| o.conn == conn);
    }

    fn release_or_reset_owner(&self, me: Owner) {
        self.cleanup_owner_if(|o| o == me);
    }

    fn cleanup_owner_if(&self, pred: impl FnOnce(Owner) -> bool) {
        let (displaced, promoted) = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.owner.is_some_and(pred) {
                self.reset_slot_and_owner(&mut slot);
                self.promote_pending_locked(&mut slot)
            } else {
                (None, None)
            }
        };
        drop(displaced);
        if let Some(meta) = promoted {
            let _ = self.publish_engine_meta(meta);
        }
    }

    fn clear_learning(&self) -> bool {
        let (ok, meta) = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            let ok = slot.engine.learning_clear().is_ok();
            slot.engine_rev += 1;
            (ok, slot.meta())
        };
        let _ = self.publish_engine_meta(meta);
        ok
    }

    fn handle_menu_action(&self, action: MenuAction, auth: &ConnAuth) {
        match action {
            MenuAction::OpenSettings => {
                if let Some(cb) = &self.launcher {
                    cb(None);
                }
            }
            MenuAction::OpenClearLearning => {
                if let Some(cb) = &self.launcher {
                    cb(Some("--clear-learning"));
                }
            }
            MenuAction::SetLayoutStandard => {
                let _ = self.store.write(SettingKey::Layout, 0);
                self.on_settings_changed();
            }
            MenuAction::SetLayoutEten => {
                let _ = self.store.write(SettingKey::Layout, 1);
                self.on_settings_changed();
            }
            MenuAction::SetLayoutFlypy => {
                let _ = self.store.write(SettingKey::Layout, 2);
                self.on_settings_changed();
            }
            MenuAction::SetLayoutPinyin => {
                let _ = self.store.write(SettingKey::Layout, 3);
                self.on_settings_changed();
            }
            MenuAction::ToggleDemoteSensitive => {
                let cur = self.store.load().demote_sensitive;
                let _ = self.store.write(SettingKey::DemoteSensitive, u32::from(!cur));
                self.on_settings_changed();
            }
            MenuAction::TogglePrediction => {
                let cur = self.store.load().prediction;
                let _ = self.store.write(SettingKey::Prediction, u32::from(!cur));
                self.on_settings_changed();
            }
            MenuAction::ToggleAbbreviation => {
                let cur = self.store.load().abbreviation;
                let _ = self.store.write(SettingKey::Abbreviation, u32::from(!cur));
                self.on_settings_changed();
            }
            MenuAction::ToggleEnglish => {
                let cur = self.store.load().english;
                let _ = self.store.write(SettingKey::English, u32::from(!cur));
                self.on_settings_changed();
            }
            MenuAction::ToggleRerank => {
                let cur = self.store.load().rerank;
                let _ = self.store.write(SettingKey::Rerank, u32::from(!cur));
                self.on_settings_changed();
            }
            MenuAction::ToggleSimplifiedOutput => {
                let cur = self.store.load().simplified_output;
                let _ = self.store.write(SettingKey::SimplifiedOutput, u32::from(!cur));
                self.on_settings_changed();
            }
            MenuAction::ToggleThisAppChat => {
                if !auth.may_toggle_app_chat {
                    return;
                }
                if let Some(exe) = auth.exe_basename.as_deref() {
                    if crate::startup::is_app_chat_blocked(exe) {
                        return;
                    }
                    let s = self.store.load();
                    let next = match s.app_profiles.get(exe).copied() {
                        Some(0) => Some(ProfileMode::Formal),
                        Some(1) => Some(ProfileMode::Chat),
                        _ => {
                            if profile::is_builtin_chat_app(exe) {
                                Some(ProfileMode::Formal)
                            } else {
                                Some(ProfileMode::Chat)
                            }
                        }
                    };
                    let _ = self.store.set_app_profile(exe, next);
                    self.on_settings_changed();
                }
            }
        }
    }

    fn handle_key(
        &self,
        me: Owner,
        wire_key: WireKey,
        raw_left_context: &mut [u16],
        allow_learning: bool,
        auth: &ConnAuth,
    ) -> Out {
        self.touch_activity();
        let trace_on = self.tracer.is_enabled();
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t_total = trace_on.then(Instant::now);
        let cpu0 = trace_on.then(sample_cpu);
        let res0 = trace_on.then(sample_process_resources);
        let (cfg_gen, space_behavior) = {
            let g = self.config.read().unwrap_or_else(PoisonError::into_inner);
            (g.config_gen, g.settings.space_behavior)
        };
        let Some(core_key) = to_core_key(wire_key) else {
            return empty_out(cfg_gen, false, false);
        };
        let (should_wait, live_layout) = {
            let slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            let layout = slot.build.layout;
            let wait = slot.owner == Some(me)
                && if matches!(layout, Layout::Flypy | Layout::Pinyin) {
                    core_key.kind == KeyKind::Space && core_key.modifiers == 0 && slot.selected_top
                } else {
                    !slot.window
                        && (core_key.kind == KeyKind::Enter
                            || (core_key.kind == KeyKind::Space
                                && core_key.modifiers == 0
                                && slot.space_commits_ready
                                && space_behavior == 1))
                };
            (wait, layout)
        };
        let (mut wait_rerank_us, mut wait_rerank_timed_out, mut wait_rerank_applied) = (0u64, false, false);
        if should_wait {
            let t_w = trace_on.then(Instant::now);
            let (timed_out, applied) = self.wait_and_apply_pending_rerank(me);
            wait_rerank_us = t_w.map_or(0, |t| t.elapsed().as_micros() as u64);
            wait_rerank_timed_out = timed_out;
            wait_rerank_applied = applied;
        }
        let target_profile = self.effective_profile(auth);
        let mut left_update: Option<String> = if !auth.allow_left_context {
            Some(String::new())
        } else if !raw_left_context.is_empty() {
            let trim_spaces = !matches!(live_layout, Layout::Flypy | Layout::Pinyin) && space_behavior == 1;
            let decoded = match String::from_utf16(raw_left_context) {
                Ok(mut utf8) => {
                    let trimmed_len = if trim_spaces {
                        utf8.trim_end_matches(|c: char| {
                            c.is_whitespace()
                                && !matches!(c, '\n' | '\r' | '\x0B' | '\x0C' | '\u{0085}' | '\u{2028}' | '\u{2029}')
                        })
                        .len()
                    } else {
                        utf8.len()
                    };
                    let kept = if trimmed_len > 0 { utf8[..trimmed_len].to_owned() } else { String::new() };
                    // SAFETY: zeroing UTF-8 bytes in place before drop (R2 hygiene).
                    unsafe { utf8.as_bytes_mut().fill(0) };
                    std::hint::black_box(&utf8);
                    kept
                }
                Err(_) => String::new(),
            };
            Some(decoded)
        } else {
            None
        };
        let redacted = !allow_learning || is_password_manager_auth(auth);
        let (
            displaced,
            promoted,
            lock_wait_us,
            engine_key_us,
            finalize_us,
            rerank_queued,
            pred_queued,
            composing_after,
            window_after,
        );
        let mut out = {
            let t_lock = trace_on.then(Instant::now);
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            lock_wait_us = t_lock.map_or(0, |t| t.elapsed().as_micros() as u64);
            let took_over = self.ensure_owner(&mut slot, me);
            slot.active_profile = target_profile;
            if slot.engine.profile() != target_profile {
                let _ = slot.engine.set_profile(target_profile);
                if !took_over {
                    self.rerank_worker.discard();
                    self.pred_worker.discard();
                }
            }
            let allow_read = auth.may_learn_read;
            let allow_write = auth.may_learn_write && allow_learning;
            slot.ctx_allow_learning = allow_write;
            slot.ctx_redacted = redacted;
            slot.engine.set_learning_read(allow_read);
            let cx = KeyContext { left_context: left_update.as_deref(), allow_learning: allow_write };
            let t_eng = trace_on.then(Instant::now);
            let res = run_engine_guarded(&mut slot.engine, |e| e.handle_key(core_key, &cx));
            engine_key_us = t_eng.map_or(0, |t| t.elapsed().as_micros() as u64);
            let t_fin = trace_on.then(Instant::now);
            let (res, rq, pq) = match res {
                Ok(o) => self.finalize_output(&mut slot, me, cfg_gen, took_over, o),
                Err(()) => {
                    self.reset_slot_and_owner(&mut slot);
                    (empty_out(cfg_gen, took_over, true), false, false)
                }
            };
            rerank_queued = rq;
            pred_queued = pq;
            finalize_us = t_fin.map_or(0, |t| t.elapsed().as_micros() as u64);
            composing_after = slot.composing;
            window_after = slot.window;
            (displaced, promoted) = if !slot.composing { self.promote_pending_locked(&mut slot) } else { (None, None) };
            res
        };
        if trace_on {
            self.emit_key_trace(
                me,
                auth,
                target_profile,
                core_key,
                left_update.as_deref(),
                redacted,
                &out,
                &KeyTimings {
                    start_ts_us,
                    should_wait,
                    wait_rerank_us,
                    wait_rerank_timed_out,
                    wait_rerank_applied,
                    lock_wait_us,
                    engine_key_us,
                    finalize_us,
                    t_total,
                    cpu0,
                    res0,
                    rerank_queued,
                    pred_queued,
                    composing_after,
                    window_after,
                },
            );
        }
        if let Some(mut s) = left_update.take() {
            // SAFETY: zeroing UTF-8 bytes in place before drop (R2 hygiene).
            unsafe { s.as_bytes_mut().fill(0) };
            std::hint::black_box(&s);
        }
        drop(displaced);
        if let Some(meta) = promoted {
            out.config_gen = self.publish_engine_meta(meta);
        }
        out
    }

    fn handle_pick(&self, me: Owner, index: u32, allow_learning: bool, auth: &ConnAuth) -> Out {
        self.touch_activity();
        let trace_on = self.tracer.is_enabled();
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t0 = trace_on.then(Instant::now);
        let cpu0 = trace_on.then(sample_cpu);
        let cfg_gen = self.config.read().unwrap_or_else(PoisonError::into_inner).config_gen;
        let (displaced, promoted, composing);
        let mut redacted = !allow_learning || is_password_manager_auth(auth);
        let mut out = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.owner != Some(me) {
                return empty_out(cfg_gen, true, true);
            }
            redacted |= slot.ctx_redacted;
            let allow_write = auth.may_learn_write && allow_learning && slot.ctx_allow_learning;
            let res = run_engine_guarded(&mut slot.engine, |e| e.pick_with_context(index as usize, allow_write));
            let res = match res {
                Ok(Some(o)) => self.finalize_output(&mut slot, me, cfg_gen, false, o).0,
                Ok(None) => empty_out(cfg_gen, false, false),
                Err(()) => {
                    self.reset_slot_and_owner(&mut slot);
                    empty_out(cfg_gen, false, true)
                }
            };
            composing = slot.composing;
            (displaced, promoted) = if !slot.composing { self.promote_pending_locked(&mut slot) } else { (None, None) };
            res
        };
        if trace_on {
            let detail = format!("index={index}");
            self.emit_action_trace("pick", me, auth, redacted, &detail, start_ts_us, t0, cpu0, composing, &out);
        }
        drop(displaced);
        if let Some(meta) = promoted {
            out.config_gen = self.publish_engine_meta(meta);
        }
        out
    }

    fn handle_page(&self, me: Owner, delta: i8, auth: &ConnAuth) -> Out {
        self.touch_activity();
        let trace_on = self.tracer.is_enabled();
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t0 = trace_on.then(Instant::now);
        let cpu0 = trace_on.then(sample_cpu);
        let cfg_gen = self.config.read().unwrap_or_else(PoisonError::into_inner).config_gen;
        let (displaced, promoted, composing);
        let mut redacted = is_password_manager_auth(auth);
        let mut out = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.owner != Some(me) {
                return empty_out(cfg_gen, true, true);
            }
            redacted |= slot.ctx_redacted;
            slot.engine.set_learning_read(auth.may_learn_read);
            let res = run_engine_guarded(&mut slot.engine, |e| e.page(i32::from(delta)));
            let res = match res {
                Ok(Some(o)) => self.finalize_output(&mut slot, me, cfg_gen, false, o).0,
                Ok(None) => empty_out(cfg_gen, false, false),
                Err(()) => {
                    self.reset_slot_and_owner(&mut slot);
                    empty_out(cfg_gen, false, true)
                }
            };
            composing = slot.composing;
            (displaced, promoted) = if !slot.composing { self.promote_pending_locked(&mut slot) } else { (None, None) };
            res
        };
        if trace_on {
            let detail = format!("delta={delta}");
            self.emit_action_trace("page", me, auth, redacted, &detail, start_ts_us, t0, cpu0, composing, &out);
        }
        drop(displaced);
        if let Some(meta) = promoted {
            out.config_gen = self.publish_engine_meta(meta);
        }
        out
    }

    fn handle_set_ascii(&self, me: Owner, on: bool, allow_learning: bool, auth: &ConnAuth) -> Out {
        self.touch_activity();
        let trace_on = self.tracer.is_enabled();
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t0 = trace_on.then(Instant::now);
        let cpu0 = trace_on.then(sample_cpu);
        let cfg_gen = self.config.read().unwrap_or_else(PoisonError::into_inner).config_gen;
        let (displaced, promoted, composing);
        let mut redacted = !allow_learning || is_password_manager_auth(auth);
        let mut out = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.owner != Some(me) {
                return empty_out(cfg_gen, true, true);
            }
            redacted |= slot.ctx_redacted;
            let allow_write = auth.may_learn_write && allow_learning;
            let res = run_engine_guarded(&mut slot.engine, |e| e.set_ascii_with_context(on, allow_write));
            let res = match res {
                Ok(o) => self.finalize_output(&mut slot, me, cfg_gen, false, o).0,
                Err(()) => {
                    self.reset_slot_and_owner(&mut slot);
                    empty_out(cfg_gen, false, true)
                }
            };
            composing = slot.composing;
            (displaced, promoted) = if !slot.composing { self.promote_pending_locked(&mut slot) } else { (None, None) };
            res
        };
        if trace_on {
            let detail = if on { "on=true" } else { "on=false" };
            self.emit_action_trace("set_ascii", me, auth, redacted, detail, start_ts_us, t0, cpu0, composing, &out);
        }
        drop(displaced);
        if let Some(meta) = promoted {
            out.config_gen = self.publish_engine_meta(meta);
        }
        out
    }

    fn handle_poll(&self, me: Owner, acked: u64) -> Polled {
        let trace_on = self.tracer.is_enabled();
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t0 = trace_on.then(Instant::now);
        let cfg_gen = self.config.read().unwrap_or_else(PoisonError::into_inner).config_gen;
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let redacted = slot.ctx_redacted;
        if slot.owner != Some(me) {
            return Polled { config_gen: cfg_gen, pending: false, pred_pending: false, what: PollResult::Idle };
        }
        if let Some(snap) = &slot.snap {
            if snap.id != acked {
                let pending = self.rerank_worker.pending(me);
                let pred_pending = slot.engine.pred_pending() || self.pred_worker.pending(me);
                let out = snap.out.clone();
                let pre_s = if trace_on && !redacted { String::from_utf16_lossy(&out.preedit) } else { String::new() };
                let cand_n = out.candidates.len();
                let polled = Polled {
                    config_gen: cfg_gen,
                    pending,
                    pred_pending,
                    what: PollResult::Snapshot { snap: snap.id, out },
                };
                if trace_on {
                    self.emit_poll_trace(
                        me,
                        acked,
                        start_ts_us,
                        t0,
                        0,
                        "snapshot_resend",
                        "none",
                        pending,
                        pred_pending,
                        redacted,
                        &pre_s,
                        cand_n,
                    );
                }
                return polled;
            }
            slot.snap = None;
        }
        let done = self.rerank_worker.take_done(me).or_else(|| self.pred_worker.take_done(me));
        let mut apply_us = 0u64;
        let mut applied_kind = "none";
        if let Some(result) = done {
            applied_kind = match &result {
                JobResult::Rerank(_) => "rerank",
                JobResult::Predict(_) => "predict",
            };
            let t_ap = trace_on.then(Instant::now);
            let applied = run_engine_guarded(&mut slot.engine, |e| e.apply_job(result));
            apply_us = t_ap.map_or(0, |t| t.elapsed().as_micros() as u64);
            if let Ok(Some(o)) = applied {
                let wire = self.convert_output(&mut slot, cfg_gen, false, &o, false, false);
                if proto::snapshot_ok(&wire) {
                    slot.snaps = slot.snaps.wrapping_add(1).max(1);
                    let id = slot.snaps;
                    slot.snap = Some(Snapshot { id, out: wire.clone() });
                    let pending = self.rerank_worker.pending(me);
                    let pred_pending = slot.engine.pred_pending() || self.pred_worker.pending(me);
                    if trace_on {
                        self.emit_poll_trace(
                            me,
                            acked,
                            start_ts_us,
                            t0,
                            apply_us,
                            "snapshot",
                            applied_kind,
                            pending,
                            pred_pending,
                            redacted,
                            &o.preedit,
                            wire.candidates.len(),
                        );
                    }
                    return Polled {
                        config_gen: cfg_gen,
                        pending,
                        pred_pending,
                        what: PollResult::Snapshot { snap: id, out: wire },
                    };
                }
            }
        }
        let running = self.rerank_worker.in_flight(me) || self.pred_worker.in_flight(me);
        let what = if running { PollResult::Running } else { PollResult::Idle };
        let pending = self.rerank_worker.pending(me);
        let pred_pending = slot.engine.pred_pending() || self.pred_worker.pending(me);
        if trace_on {
            let res_str = if running { "running" } else { "idle" };
            self.emit_poll_trace(
                me,
                acked,
                start_ts_us,
                t0,
                apply_us,
                res_str,
                applied_kind,
                pending,
                pred_pending,
                redacted,
                "",
                0,
            );
        }
        Polled { config_gen: cfg_gen, pending, pred_pending, what }
    }

    fn wait_and_apply_pending_rerank(&self, me: Owner) -> (bool, bool) {
        if !self.rerank_worker.pending(me) {
            return (false, false);
        }
        let timed_out = self.rerank_worker.wait_until_ready(me, ENTER_RERANK_WAIT);
        let mut applied = false;
        if let Some(result) = self.rerank_worker.take_done(me) {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.owner == Some(me) {
                applied = matches!(run_engine_guarded(&mut slot.engine, |e| e.apply_job(result)), Ok(Some(_)));
            }
        }
        (timed_out, applied)
    }

    fn ensure_owner(&self, slot: &mut EngineSlot, me: Owner) -> bool {
        if slot.owner == Some(me) {
            return false;
        }
        let took_over = slot.owner.is_some();
        self.reset_slot_and_owner(slot);
        slot.owner = Some(me);
        took_over
    }

    fn reset_slot_and_owner(&self, slot: &mut EngineSlot) {
        self.clear_comp_state(slot);
        let _ = slot.engine.reset(ResetMode::Discard);
        let _ = slot.engine.set_ascii(false);
        slot.engine.set_left_context("");
        slot.engine.set_learning(false);
        slot.owner = None;
    }

    fn clear_comp_state(&self, slot: &mut EngineSlot) {
        slot.composing = false;
        slot.window = false;
        slot.selected_top = false;
        slot.space_commits_ready = false;
        slot.snap = None;
        slot.ctx_allow_learning = false;
        slot.ctx_redacted = false;
        self.rerank_worker.discard();
        self.pred_worker.discard();
    }

    #[cfg(test)]
    pub(crate) fn test_recur_and_ready(&self) -> (usize, bool) {
        let slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        (slot.engine.recur_pairs(), slot.space_commits_ready)
    }

    #[cfg(test)]
    pub(crate) fn test_engine_profile(&self) -> Profile {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner).engine.profile()
    }

    #[cfg(test)]
    pub(crate) fn test_rerank_pending(&self, conn: ConnId, ctx: u64) -> bool {
        self.rerank_worker.pending(Owner { conn, ctx })
    }

    fn effective_profile(&self, auth: &ConnAuth) -> Profile {
        let g = self.config.read().unwrap_or_else(PoisonError::into_inner);
        let policy = profile::ClientPolicy {
            is_app_container: auth.is_app_container,
            identity: auth.identity.unwrap_or_default(),
        };
        if profile::resolve_profile(g.settings.profile_mode, &g.app_profiles_hashed, policy) == profile::PROFILE_CHAT {
            Profile::Chat
        } else {
            Profile::Formal
        }
    }
}
