use super::compatibility::{poll_snapshot_allowed, sanitize_mismatched_config, sanitize_mismatched_out};
use super::pending::{busy_retry_delay, has_retry_roundtrip_budget, PeekFrameStatus, PendingKey};
use crate::link::poll::{Asked, Late, Seq, PENDING_KEY_WINDOW_MS, POLL_MS};
use crate::pipeio::{ERR_BAD_DATA, ERR_TIMEOUT};
use bopomola_protocol::{self as proto, ClientConfig, ClientMsg, Out, PollResult, ServerMsg};
use std::time::Duration;

/// §5.4's 500 ms deadline. The in-DLL engine measured a per-key p95 of 5.5 ms and a maximum of 12.5 ms (§3.13); 500 ms is far above both.
pub const REPLY_MS: u64 = 500;
/// 5,000 ms maximum recovery window for an in-flight key (composing or idle first key) whose first 500 ms wait timed out with 0 bytes read.
pub const PENDING_KEY_TIMEOUT_MS: u64 = PENDING_KEY_WINDOW_MS;
pub const ERR_TIMEOUT_CODE: u32 = 1460;
pub const ERR_BAD_DATA_CODE: u32 = 13;
#[allow(dead_code)]
pub const ERR_BROKEN_PIPE_CODE: u32 = 109;

#[cfg(windows)]
const _: () = {
    assert!(ERR_TIMEOUT_CODE == ERR_TIMEOUT);
    assert!(ERR_BAD_DATA_CODE == ERR_BAD_DATA);
    assert!(ERR_BROKEN_PIPE_CODE == windows::Win32::Foundation::ERROR_BROKEN_PIPE.0);
};

#[cfg(windows)]
pub(crate) const REPLY: Duration = Duration::from_millis(REPLY_MS);

/// Portable per-connection protocol state shared between the Win32 `Link` and cross-platform state-machine tests.
pub(crate) struct ConnState {
    pub(crate) seq: u64,
    /// The last answer had a composition (non-empty preedit); idle close also waits for `PendingKey` to finish.
    pub(crate) composing: bool,
    /// The host's latest `ClientConfig` snapshot (from `Welcome` or `T_CONFIG`; WIN-W1 §1.2, W1-05).
    pub(crate) config: ClientConfig,
    /// The polls, config refreshes, and focus-abandoned `PendingKey` answers of this connection whose answers are still to come; gone with the connection.
    pub(crate) late: Late,
    /// True when `Welcome.build_hash != proto::BUILD_HASH` (old DLL talking to upgraded host, or vice versa).
    pub(crate) version_mismatch: bool,
    /// In-flight key awaiting late `Out(seq)` after a 0-byte `ERR_TIMEOUT`.
    pub(crate) pending_key: Option<PendingKey>,
}

impl ConnState {
    pub(crate) fn new() -> Self {
        Self {
            seq: 0,
            composing: false,
            config: ClientConfig::default(),
            late: Late::default(),
            version_mismatch: false,
            pending_key: None,
        }
    }

    /// True iff no composition is open AND no `PendingKey` is in flight, so the 60 s idle timer may close the pipe.
    pub(crate) fn may_idle_close(&self) -> bool {
        !self.composing && self.pending_key.is_none()
    }

    pub(crate) fn send(&mut self, port: &mut impl ClientPort, m: &ClientMsg, deadline_ms: u64) -> Result<u64, u32> {
        self.seq += 1;
        let mut f = proto::encode_client(self.seq, m).ok_or(ERR_BAD_DATA_CODE)?;
        let res = port.write_frame(&f, deadline_ms);
        f.fill(0);
        std::hint::black_box(&f);
        res?;
        Ok(self.seq)
    }

    /// The answer to the message `seq`. The late answer of a poll that timed out is dropped in front of it (`Late`); any other seq, a type this direction does
    /// not have (`T_PUSHED` among them) and an `Out` that fails the client's checks are malformed. A failure also says how many bytes of the message it
    /// stopped in had been read: 0 means the stream still stands at a message boundary.
    pub(crate) fn answer_counted(
        &mut self,
        port: &mut impl ClientPort,
        seq: u64,
        deadline_ms: u64,
    ) -> Result<ServerMsg, (u32, usize)> {
        loop {
            let f = port.read_frame_counted(deadline_ms)?;
            let bad = (ERR_BAD_DATA_CODE, f.len());
            let (s, m) = proto::decode_server(&f).ok_or(bad)?;
            match self.late.judge(s, seq) {
                Seq::Mine => {}
                Seq::Late => continue,
                Seq::Bad => return Err(bad),
            }
            if let ServerMsg::Out(o) = &m {
                if !o.ran || !proto::out_ok(o) {
                    return Err(bad);
                }
            }
            return Ok(m);
        }
    }

    pub(super) fn get_config_on(&mut self, port: &mut impl ClientPort) -> bool {
        let deadline_ms = port.now_ms().saturating_add(POLL_MS);
        let Ok(seq) = self.send(port, &ClientMsg::GetConfig, deadline_ms) else {
            return false;
        };
        match self.answer_counted(port, seq, deadline_ms) {
            Ok(ServerMsg::Config(cfg)) => {
                let sanitized = if self.version_mismatch { sanitize_mismatched_config(cfg) } else { cfg };
                self.config = sanitized;
                port.on_config_updated(sanitized);
                port.mark_active();
                true
            }
            Ok(m) => {
                port.on_refused(&m);
                false
            }
            Err((code, read)) => code == ERR_TIMEOUT_CODE && self.late.timed_out(seq, read),
        }
    }

    pub(super) fn finish_out(&mut self, port: &mut impl ClientPort, mut o: Out) -> (Out, bool) {
        port.on_timeouts_reset();
        port.mark_active();
        if self.version_mismatch {
            sanitize_mismatched_out(&mut o);
        }
        self.composing = !o.preedit.is_empty();
        let keep = if o.config_gen != self.config.config_gen { self.get_config_on(port) } else { true };
        (o, keep)
    }

    pub(crate) fn call_msg(&mut self, port: &mut impl ClientPort, m: ClientMsg) -> Result<(Out, bool), Step> {
        let m = ZeroClientMsg(m);
        let deadline_ms = port.now_ms().saturating_add(REPLY_MS);
        let mut attempt: u32 = 0;
        loop {
            let seq = self.send(port, &m.0, deadline_ms).map_err(Step::Write)?;
            match self.answer_counted(port, seq, deadline_ms) {
                Ok(ServerMsg::Out(o)) => return Ok(self.finish_out(port, o)),
                Ok(ServerMsg::Busy) => {
                    let remaining = Duration::from_millis(deadline_ms.saturating_sub(port.now_ms()));
                    if let Some(wait) = busy_retry_delay(attempt, remaining) {
                        port.sleep_ms(wait.as_millis() as u64);
                        let after_sleep = Duration::from_millis(deadline_ms.saturating_sub(port.now_ms()));
                        if has_retry_roundtrip_budget(after_sleep) {
                            attempt = attempt.saturating_add(1);
                            continue;
                        }
                    }
                    return Err(Step::Answer(Box::new(ServerMsg::Busy)));
                }
                Ok(other) => return Err(Step::Answer(Box::new(other))),
                Err((code, read)) => return Err(Step::Read { code, read, seq }),
            }
        }
    }
}

pub(crate) trait ClientPort {
    fn now_ms(&self) -> u64;
    fn write_frame(&mut self, frame: &[u8], deadline_ms: u64) -> Result<(), u32>;
    fn read_frame_counted(&mut self, deadline_ms: u64) -> Result<Vec<u8>, (u32, usize)>;
    fn peek_pipe(&mut self) -> Result<PeekFrameStatus, u32>;
    fn sleep_ms(&mut self, ms: u64);
    fn mark_active(&mut self);
    fn on_timeouts_reset(&mut self);
    fn on_failed(&mut self, code: u32);
    fn on_refused(&mut self, m: &ServerMsg);
    fn on_config_updated(&mut self, cfg: ClientConfig);
}

/// How a key exchange ended without an `Out`.
pub(crate) enum Step {
    /// The host did not get the key (§5.4: reconnect once, send once more).
    Write(u32),
    /// Sent; the answer failed or was malformed: never sent again (the host may have acted on it).
    Read {
        code: u32,
        read: usize,
        seq: u64,
    },
    Answer(Box<ServerMsg>),
}

/// Zeroes a temporary UTF-16 left-context buffer on every exit path (R2 / F5 defense-in-depth).
#[cfg(windows)]
pub(super) struct ZeroU16(pub(super) Vec<u16>);

#[cfg(windows)]
impl Drop for ZeroU16 {
    fn drop(&mut self) {
        self.0.fill(0);
        std::hint::black_box(&self.0);
    }
}

/// Zeroes a temporary UTF-16 left-context buffer inside `ClientMsg::Key` on every exit path (R2 / F5 defense-in-depth).
struct ZeroClientMsg(ClientMsg);

impl Drop for ZeroClientMsg {
    fn drop(&mut self) {
        if let ClientMsg::Key { ref mut left_context, .. } = self.0 {
            left_context.fill(0);
            std::hint::black_box(left_context);
        }
    }
}

pub(crate) fn menu_action_conn(
    core: &mut ConnState,
    port: &mut impl ClientPort,
    action: proto::MenuAction,
) -> (Option<ClientConfig>, bool) {
    if core.pending_key.is_some() {
        return (None, true);
    }
    if core.version_mismatch && action == proto::MenuAction::ToggleSimplifiedOutput {
        return (None, true);
    }
    let deadline_ms = port.now_ms().saturating_add(POLL_MS);
    let Ok(seq) = core.send(port, &ClientMsg::MenuAction { action: action as u8 }, deadline_ms) else {
        return (None, false);
    };
    match core.answer_counted(port, seq, deadline_ms) {
        Ok(ServerMsg::Config(cfg)) => {
            let effective = if core.version_mismatch { sanitize_mismatched_config(cfg) } else { cfg };
            core.config = effective;
            port.on_config_updated(effective);
            port.mark_active();
            (Some(effective), true)
        }
        Ok(m) => {
            port.on_refused(&m);
            (None, false)
        }
        Err((code, read)) => {
            let keep = code == ERR_TIMEOUT_CODE && core.late.timed_out(seq, read);
            (None, keep)
        }
    }
}

/// Captures `prev_simplified = Some(core.config.simplified_output)` immediately before invoking
/// `menu_action_conn`, allowing callers to distinguish a cold-start `1 -> 0` toggle from a `<150 ms`
/// `MENU_WRITE_LAST` rate-limited no-op.
pub(crate) fn menu_action_with_prev_conn(
    core: &mut ConnState,
    port: &mut impl ClientPort,
    action: proto::MenuAction,
) -> (Option<(Option<bool>, ClientConfig)>, bool) {
    let prev_simplified = Some(core.config.simplified_output);
    let (cfg, keep) = menu_action_conn(core, port, action);
    (cfg.map(|c| (prev_simplified, c)), keep)
}

/// Refreshes a live connection's `ClientConfig` for lone-Shift tap (or preserves cached config during `PendingKey`).
/// Returns `None` when the pipe is dead/corrupt or `get_config_on` fails so the caller drops it and tries `connect_existing`.
pub(crate) fn refresh_live_config_conn(core: &mut ConnState, port: &mut impl ClientPort) -> Option<ClientConfig> {
    if core.pending_key.is_some() {
        return Some(core.config);
    }
    match port.peek_pipe() {
        Ok(PeekFrameStatus::Waiting | PeekFrameStatus::Ready(_)) if core.get_config_on(port) => Some(core.config),
        _ => None,
    }
}

/// Unified non-spawning config refresh for lone-Shift release (shared by production `config_for_shift_tap` and unit tests):
/// - If `slot` is connected and alive, refreshes via `refresh` (40 ms timeout); on dead pipe or failed refresh, drops `slot`.
/// - If `slot` is `None` (fresh window, dead pipe, or 60 s idle close), connects to an ALREADY running host
///   via `connect_existing` (never launches `shanjie-host.exe` / `CreateProcessW`).
pub(crate) fn config_for_shift_tap_with<T, C>(
    slot: &mut Option<T>,
    ctx: &mut C,
    is_blocked: impl Fn(&C) -> bool,
    mut refresh: impl FnMut(&mut C, &mut T) -> Option<ClientConfig>,
    connect_existing: impl FnOnce(&mut C) -> Option<T>,
    config_of: impl Fn(&T) -> ClientConfig,
) -> Option<ClientConfig> {
    if is_blocked(ctx) {
        return None;
    }
    if let Some(conn) = slot.as_mut() {
        if let Some(cfg) = refresh(ctx, conn) {
            return Some(cfg);
        }
        *slot = None;
    }
    if slot.is_none() && !is_blocked(ctx) {
        *slot = connect_existing(ctx);
    }
    slot.as_ref().map(config_of)
}

/// One `Poll` and its `Polled` on any `ClientPort`: the body of `poll` without the thread's connection slot.
/// Its failures are never counted by the circuit breaker.
pub(crate) fn poll_conn(core: &mut ConnState, port: &mut impl ClientPort, ctx: u64, acked: u64) -> Asked {
    let deadline_ms = port.now_ms().saturating_add(POLL_MS);
    let Ok(seq) = core.send(port, &ClientMsg::Poll { ctx, snap: acked }, deadline_ms) else {
        return Asked::Failed;
    };
    match core.answer_counted(port, seq, deadline_ms) {
        Ok(ServerMsg::Polled(p)) => {
            if p.config_gen != core.config.config_gen && !core.get_config_on(port) {
                return Asked::Failed;
            }
            let pred_pending = !core.version_mismatch && p.pred_pending;
            match p.what {
                PollResult::Snapshot { snap, mut out } => {
                    if !poll_snapshot_allowed(core.config.layout, &out) {
                        return Asked::Failed;
                    }
                    if core.version_mismatch {
                        sanitize_mismatched_out(&mut out);
                    }
                    Asked::Snapshot { snap, out, pending: p.pending, pred_pending }
                }
                PollResult::Idle => Asked::Idle { pending: p.pending, pred_pending },
                PollResult::Running => {
                    if core.version_mismatch && !p.pending {
                        Asked::Idle { pending: false, pred_pending: false }
                    } else {
                        Asked::Running
                    }
                }
            }
        }
        Ok(m) => {
            port.on_refused(&m);
            Asked::Failed
        }
        Err((code, read)) => {
            if code == ERR_TIMEOUT_CODE && core.late.timed_out(seq, read) {
                Asked::TimedOut
            } else {
                Asked::Failed
            }
        }
    }
}
