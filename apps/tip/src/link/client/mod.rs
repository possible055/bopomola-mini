mod compatibility;
mod connection;
mod pending;
#[cfg(test)]
mod tests;
mod transport;

use crate::guard;
use crate::link::poll::Asked;
#[cfg(test)]
use crate::link::poll::{Seq, POLL_MS};
use crate::pipeio::{self, Pipe};
#[cfg(test)]
use bopomola_protocol::PollResult;
use bopomola_protocol::{self as proto, ClientConfig, ClientMsg, Key, Out, ServerMsg};
use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Pipes::PeekNamedPipe;
use windows::Win32::UI::WindowsAndMessaging::KillTimer;

#[cfg(test)]
pub(crate) use compatibility::apply_welcome;
#[cfg(test)]
use compatibility::{
    poll_snapshot_allowed, sanitize_mismatched_config, sanitize_mismatched_out, token_may_menu_action,
};
#[cfg(test)]
use connection::{
    config_for_shift_tap_with, menu_action_conn, menu_action_with_prev_conn, poll_conn, refresh_live_config_conn,
    ClientPort, ConnState, Step, ZeroU16, ERR_BROKEN_PIPE_CODE, ERR_TIMEOUT_CODE,
};
#[cfg(not(test))]
use connection::{
    config_for_shift_tap_with, menu_action_with_prev_conn, poll_conn, refresh_live_config_conn, ClientPort, ConnState,
    Step, ZeroU16,
};
#[cfg(test)]
use pending::{
    busy_retry_delay, escape_pending_key_conn, has_retry_roundtrip_budget, key_attempt_conn, peek_pending_key_conn,
    reap_pending_key_conn, transfer_pending_to_late_conn, KeyAttempt,
};
#[cfg(not(test))]
use pending::{
    escape_pending_key_conn, key_attempt_conn, peek_pending_key_conn, reap_pending_key_conn,
    transfer_pending_to_late_conn, KeyAttempt,
};
#[cfg(test)]
use transport::{connect, connect_existing, failed, handshake, me, open, refused, BREAKER_UNTIL, TIMEOUTS};
#[cfg(not(test))]
use transport::{connect, connect_existing, failed, me, refused, TIMEOUTS};

#[cfg(windows)]
pub(crate) use connection::{REPLY, REPLY_MS};
pub use pending::{classify_peek_bytes, PeekFrameStatus, PeekPending, ReapResult, Reply};
pub use transport::{
    allow_learning_process, allows_left_context, attempted, blocked, may_connect, may_menu_action, now_ms,
};

#[cfg(windows)]
const IDLE: Duration = Duration::from_secs(60);

pub(super) struct Link {
    pub(super) pipe: Pipe,
    pub(super) core: ConnState,
    pub(super) last: Instant,
    /// The thread timer of the idle check (0: none).
    pub(super) timer: usize,
}

impl Drop for Link {
    fn drop(&mut self) {
        if self.timer != 0 {
            // SAFETY: a timer this thread set; failure is ignored.
            unsafe {
                let _ = KillTimer(None, self.timer);
            }
        }
    }
}

pub(super) struct WinPort<'a> {
    pipe: &'a Pipe,
    last: &'a mut Instant,
}

impl<'a> WinPort<'a> {
    pub(super) fn for_link(link: &'a mut Link) -> (&'a mut ConnState, Self) {
        (&mut link.core, Self { pipe: &link.pipe, last: &mut link.last })
    }

    fn deadline_from_ms(&self, deadline_ms: u64) -> Instant {
        let rem = deadline_ms.saturating_sub(now_ms());
        Instant::now() + Duration::from_millis(rem)
    }
}

impl ClientPort for WinPort<'_> {
    fn now_ms(&self) -> u64 {
        now_ms()
    }
    fn write_frame(&mut self, frame: &[u8], deadline_ms: u64) -> Result<(), u32> {
        self.pipe.write_all(frame, Some(self.deadline_from_ms(deadline_ms)))
    }
    fn read_frame_counted(&mut self, deadline_ms: u64) -> Result<Vec<u8>, (u32, usize)> {
        self.pipe.read_frame_counted(Some(self.deadline_from_ms(deadline_ms)))
    }
    fn peek_pipe(&mut self) -> Result<PeekFrameStatus, u32> {
        let mut hdr4 = [0u8; 4];
        let mut bytes_read = 0u32;
        let mut total_avail = 0u32;
        // SAFETY: `self.pipe.handle()` is owned by `Link`; pointers and 4-byte buffer are valid for this call.
        unsafe {
            PeekNamedPipe(
                self.pipe.handle(),
                Some(hdr4.as_mut_ptr().cast()),
                4,
                Some(&mut bytes_read),
                Some(&mut total_avail),
                None,
            )
        }
        .map_err(|e| pipeio::win32(&e))?;
        Ok(classify_peek_bytes(bytes_read as usize, total_avail as usize, hdr4))
    }
    fn sleep_ms(&mut self, ms: u64) {
        std::thread::sleep(Duration::from_millis(ms));
    }
    fn mark_active(&mut self) {
        *self.last = Instant::now();
    }
    fn on_timeouts_reset(&mut self) {
        TIMEOUTS.store(0, Ordering::Release);
    }
    fn on_failed(&mut self, code: u32) {
        failed(code);
    }
    fn on_refused(&mut self, m: &ServerMsg) {
        refused(m);
    }
    fn on_config_updated(&mut self, cfg: ClientConfig) {
        cache_last_config(cfg);
    }
}

#[cfg(windows)]
thread_local! {
    pub(super) static LINK: RefCell<Option<Link>> = const { RefCell::new(None) };
    static LAST_CONFIG: RefCell<Option<ClientConfig>> = const { RefCell::new(None) };
}

#[cfg(windows)]
pub(super) fn cache_last_config(cfg: ClientConfig) {
    let _ = LAST_CONFIG.try_with(|c| {
        if let Ok(mut g) = c.try_borrow_mut() {
            *g = Some(cfg);
        }
    });
}

impl Link {
    pub(super) fn send(&mut self, m: &ClientMsg, deadline: Instant) -> Result<u64, u32> {
        let deadline_ms =
            now_ms().saturating_add(deadline.saturating_duration_since(Instant::now()).as_millis() as u64);
        let (core, mut port) = WinPort::for_link(self);
        core.send(&mut port, m, deadline_ms)
    }

    pub(super) fn answer(&mut self, seq: u64, deadline: Instant) -> Result<ServerMsg, u32> {
        let deadline_ms =
            now_ms().saturating_add(deadline.saturating_duration_since(Instant::now()).as_millis() as u64);
        let (core, mut port) = WinPort::for_link(self);
        core.answer_counted(&mut port, seq, deadline_ms).map_err(|(code, _)| code)
    }
}

/// Sends `T_GET_CONFIG` on `link` with a 40 ms deadline (`POLL_MS`). Never trips the key circuit breaker.
/// Returns `true` if the connection remains usable (updated or timed out cleanly before any byte arrived),
/// or `false` if the stream was cut / malformed / broken and the connection must close.
fn get_config_on(link: &mut Link) -> bool {
    let (core, mut port) = WinPort::for_link(link);
    core.get_config_on(&mut port)
}

/// Sends `T_MENU_ACTION` on `link` with a 40 ms deadline (`POLL_MS`), following `get_config_on` semantics:
/// 0-byte timeout keeps the connection and never trips the key circuit breaker; partial-frame timeout or
/// malformed answer closes the connection; `ServerMsg::Config` updates `link.config` and `LAST_CONFIG` (WIN-W12 §1.3).
#[cfg(test)]
fn menu_action_on(link: &mut Link, action: proto::MenuAction) -> (Option<ClientConfig>, bool) {
    let (core, mut port) = WinPort::for_link(link);
    menu_action_conn(core, &mut port, action)
}

fn menu_action_with_prev_on(
    link: &mut Link,
    action: proto::MenuAction,
) -> (Option<(Option<bool>, ClientConfig)>, bool) {
    let (core, mut port) = WinPort::for_link(link);
    menu_action_with_prev_conn(core, &mut port, action)
}

/// Sends a closed-enum taskbar/hotkey menu action (`T_MENU_ACTION`) to the host and returns
/// `(prev_simplified, updated_config)`, capturing `prev_simplified` after `ready()` and before
/// writing `T_MENU_ACTION`. Caller MUST hold zero `TextService` / `LangBarButton` `RefCell` borrows (WIN-W12 §1.3, S2, S8).
#[cfg(windows)]
pub fn menu_action_with_prev(action: proto::MenuAction) -> Option<(Option<bool>, ClientConfig)> {
    if blocked() || !may_menu_action() || has_pending_key() {
        return None;
    }
    if !ready() {
        return None;
    }
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return None };
        let link = slot.as_mut()?;
        if link.core.pending_key.is_some() {
            return None;
        }
        let (res, keep) = menu_action_with_prev_on(link, action);
        if !keep {
            *slot = None;
        }
        res
    })
    .ok()
    .flatten()
}

/// Sends a closed-enum taskbar menu action (`T_MENU_ACTION`) to the host and returns the refreshed `ClientConfig`.
/// Caller MUST hold zero `TextService` / `LangBarButton` `RefCell` borrows (WIN-W12 §1.3, S2, S8).
#[cfg(windows)]
pub fn menu_action(action: proto::MenuAction) -> Option<ClientConfig> {
    menu_action_with_prev(action).map(|(_, cfg)| cfg)
}

fn call_msg(link: &mut Link, m: ClientMsg) -> Result<(Out, bool), Step> {
    let (core, mut port) = WinPort::for_link(link);
    core.call_msg(&mut port, m)
}

#[cfg(windows)]
#[cfg_attr(not(test), allow(dead_code))]
fn call(link: &mut Link, ctx: u64, k: Key, allow_learning: bool, left_context: &[u16]) -> Result<(Out, bool), Step> {
    call_msg(link, ClientMsg::Key { ctx, key: k, allow_learning, left_context: left_context.to_vec() })
}

/// Mouse pick of candidate/prediction index `index` for `ctx` (WIN-W2 §1.3, WIN-W8 §1.3).
/// Never reconnects on pipe failure (an open composition's host state cannot survive a dropped pipe);
/// transient `ServerMsg::Busy` retries on the same live pipe inside the 500 ms `REPLY` deadline.
#[cfg(windows)]
pub fn pick(ctx: u64, index: u32) -> Reply {
    if blocked() {
        return Reply::Pass;
    }
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return Reply::Pass };
        let Some(link) = slot.as_mut() else { return Reply::Pass };
        // ponytail: `true` keeps the host's write at its own gate AND `ctx_allow_learning` (the behaviour before PROTO 10);
        // filling the gate sampled at the click is WIN-PICK-LEARN-1.
        match call_msg(link, ClientMsg::Pick { ctx, index, allow_learning: true }) {
            Ok((o, keep)) => {
                if !keep {
                    *slot = None;
                }
                Reply::Out(o)
            }
            Err(step) => {
                *slot = None;
                match step {
                    Step::Write(e) | Step::Read { code: e, .. } => failed(e),
                    Step::Answer(m) => refused(&m),
                }
                Reply::Pass
            }
        }
    })
    .unwrap_or(Reply::Pass)
}

/// Candidate page turn (`delta` ∈ {-1, +1}) for `ctx` (WIN-W8 §1.2, §1.3, W8-05).
/// Never reconnects on pipe failure; transient `ServerMsg::Busy` retries on the same live pipe within `REPLY`;
/// rejects any `delta` outside `{-1, 1}` locally before encoding.
#[cfg(windows)]
pub fn page(ctx: u64, delta: i8) -> Reply {
    if blocked() || (delta != -1 && delta != 1) {
        return Reply::Pass;
    }
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return Reply::Pass };
        let Some(link) = slot.as_mut() else { return Reply::Pass };
        match call_msg(link, ClientMsg::Page { ctx, delta }) {
            Ok((o, keep)) => {
                if !keep {
                    *slot = None;
                }
                Reply::Out(o)
            }
            Err(step) => {
                *slot = None;
                match step {
                    Step::Write(e) | Step::Read { code: e, .. } => failed(e),
                    Step::Answer(m) => refused(&m),
                }
                Reply::Pass
            }
        }
    })
    .unwrap_or(Reply::Pass)
}

/// One key for `ctx` (this thread's context; its meaning stays inside this connection). `composing`: this instance has a composition
/// open; then a failed write is not sent again, because the host's state for that composition is gone (§5.6, first row).
/// `allow_learning`: per-key InputScope verdict, further narrowed by the cached password-manager process gate (`me.allow_learning_process`).
/// `left_context` is never cached and is zeroed on return.
#[cfg(windows)]
pub fn key(ctx: u64, k: Key, composing: bool, allow_learning: bool, left_context: Vec<u16>) -> Reply {
    let left_context = ZeroU16(left_context);
    if blocked() {
        return Reply::Pass;
    }
    let Some(me) = me() else { return Reply::Pass };
    let effective_allow = me.allow_learning_process && allow_learning;
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return Reply::Pass };
        for again in [false, true] {
            if slot.is_none() {
                *slot = connect(me);
            }
            let Some(link) = slot.as_mut() else { return Reply::Pass };
            let (attempt, close) = {
                let (core, mut port) = WinPort::for_link(link);
                key_attempt_conn(core, &mut port, ctx, k, composing, effective_allow, &left_context.0, again)
            };
            if close {
                *slot = None;
            }
            match attempt {
                KeyAttempt::Done(reply) => return reply,
                KeyAttempt::RetryReconnect => continue,
            }
        }
        Reply::Pass
    })
    .unwrap_or(Reply::Pass)
}

/// Non-blocking check of an in-flight `PendingKey` via 4-byte `PeekNamedPipe`.
pub fn peek_pending_key() -> PeekPending {
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return PeekPending::None };
        let Some(link) = slot.as_mut() else { return PeekPending::None };
        let (core, mut port) = WinPort::for_link(link);
        peek_pending_key_conn(core, &mut port)
    })
    .unwrap_or(PeekPending::None)
}

/// Reaps an in-flight `PendingKey`: `wait_up_to = None` for non-blocking timer/click reap,
/// `Some(REPLY)` for synchronous next-key `K+1` reap.
pub fn reap_pending_key(wait_up_to: Option<Duration>) -> ReapResult {
    let wait_ms = wait_up_to.map(|d| d.as_millis() as u64);
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return ReapResult::NoPending };
        let Some(link) = slot.as_mut() else { return ReapResult::NoPending };
        let (res, close) = {
            let (core, mut port) = WinPort::for_link(link);
            reap_pending_key_conn(core, &mut port, wait_ms)
        };
        if close {
            *slot = None;
        }
        res
    })
    .unwrap_or(ReapResult::NoPending)
}

/// Zero-I/O local `Esc` escape while `PendingKey` is active: drops the pipe immediately without incrementing `TIMEOUTS`.
pub fn escape_pending_key() {
    let _ = LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return };
        let Some(link) = slot.as_mut() else { return };
        if escape_pending_key_conn(&mut link.core) {
            *slot = None;
        }
    });
}

/// True iff this thread's live connection currently holds an active `PendingKey`.
pub fn has_pending_key() -> bool {
    LINK.try_with(|cell| {
        cell.try_borrow().ok().is_some_and(|slot| slot.as_ref().is_some_and(|l| l.core.pending_key.is_some()))
    })
    .unwrap_or(false)
}

/// Transfers any active `PendingKey` sequence into `link.late` on focus change or release so `GetConfig` skips late `Out(N)`.
pub fn transfer_pending_to_late() {
    let _ = LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return };
        let Some(link) = slot.as_mut() else { return };
        if transfer_pending_to_late_conn(&mut link.core) {
            *slot = None;
        }
    });
}

/// Switches engine ASCII mode (`T_SET_ASCII`) for an open composition in `ctx` (WIN-W3 §1.2).
/// Routes through `call_msg` so `version_mismatch` output sanitization and `EV_WAIT` apply.
/// Never reconnects/retries on write failure because the host's composition state is gone if the pipe dropped.
#[cfg(windows)]
pub fn set_ascii(ctx: u64, on: bool) -> Reply {
    if blocked() {
        return Reply::Pass;
    }
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return Reply::Pass };
        let Some(link) = slot.as_mut() else { return Reply::Pass };
        // ponytail: `true` as in `pick` (WIN-PICK-LEARN-1).
        match call_msg(link, ClientMsg::SetAscii { ctx, on, allow_learning: true }) {
            Ok((o, keep)) => {
                if !keep {
                    *slot = None;
                }
                Reply::Out(o)
            }
            Err(step) => {
                *slot = None;
                match step {
                    Step::Write(e) | Step::Read { code: e, .. } => failed(e),
                    Step::Answer(m) => refused(&m),
                }
                Reply::Pass
            }
        }
    })
    .unwrap_or(Reply::Pass)
}

/// Refreshes this thread's cached `ClientConfig` from the host if already connected (WIN-W1 §1.2, W1-05).
/// Called from `OnSetThreadFocus` and `OnSetFocus` when no composition is open. 40 ms timeout; never opens
/// a new connection, never starts the host, and never trips the key circuit breaker.
pub fn get_config() {
    if blocked() {
        return;
    }
    let _ = LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return };
        let Some(link) = slot.as_mut() else { return };
        if !get_config_on(link) {
            *slot = None;
        }
    });
}

/// Non-spawning `ClientConfig` refresh used on lone-Shift key-up (`handle_shift_up`).
/// Never calls `launch()` / `CreateProcessW` and never trips the key circuit breaker when the host
/// is not running, while still picking up `ShiftToggle`/`ShiftSide` flips after 60 s idle disconnects.
pub fn config_for_shift_tap() -> Option<ClientConfig> {
    if blocked() {
        return None;
    }
    let me = me()?;
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return None };
        config_for_shift_tap_with(
            &mut *slot,
            &mut (),
            |()| blocked(),
            |(), link| {
                let (core, mut port) = WinPort::for_link(link);
                refresh_live_config_conn(core, &mut port)
            },
            |()| connect_existing(me),
            |l| l.core.config,
        )
    })
    .ok()
    .flatten()
}

/// One poll for the rerank of the composition in `ctx` (docs/spec/windows-tip.md §5.4), from an asynchronous edit session: `acked` is the number of the last snapshot written.
/// Never connects and never starts the host: with no connection (or the client blocked) there is nothing to ask, and the next key deals with that (§5.6).
/// - No byte of the answer within `POLL_MS`: `TimedOut`. The connection stays, the circuit breaker does not count it, the late answer is dropped later.
/// - The answer cut off part-way, a failed write, a malformed message, a broken pipe, an answer of another type: `Failed`, the connection is closed.
///
/// The snapshot's own checks (`proto::snapshot_ok`) are the caller's (`poll::Poller::session`).
#[cfg(windows)]
pub fn poll(ctx: u64, acked: u64) -> Asked {
    const NOTHING: Asked = Asked::Idle { pending: false, pred_pending: false };
    if blocked() {
        return NOTHING;
    }
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return NOTHING };
        let Some(link) = slot.as_mut() else { return NOTHING };
        let asked = poll_on(link, ctx, acked);
        if matches!(asked, Asked::Failed) {
            *slot = None;
        }
        asked
    })
    .unwrap_or(NOTHING)
}

fn poll_on(link: &mut Link, ctx: u64, acked: u64) -> Asked {
    let (core, mut port) = WinPort::for_link(link);
    poll_conn(core, &mut port, ctx, acked)
}

/// Called from `OnTestKeyDown` with an empty composition (§5.4): makes sure this thread has a working connection, connecting (and
/// starting the host when the pipe is missing and this process may) as `key` would. `false` means the key must pass through, and
/// `OnTestKeyDown` must say so itself: in an IMM32 (CUAS) host such as the Run dialog, a key `OnTestKeyDown` claimed reaches the app
/// as `VK_PROCESSKEY` and is lost when `OnKeyDown` then lets it go (seen in the VM: the passed-through `s` never appeared).
#[cfg(windows)]
pub fn ready() -> bool {
    if blocked() {
        return false;
    }
    let Some(me) = me() else { return false };
    LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return false };
        // A connection kept from an earlier key may point at a host that has since ended: a broken pipe fails a zero-byte peek at
        // once (no wait), so it is dropped and a new one made here, before the key is claimed.
        // SAFETY: a pipe handle this connection owns; no buffers.
        if slot.as_ref().is_some_and(|l| unsafe { PeekNamedPipe(l.pipe.handle(), None, 0, None, None, None) }.is_err())
        {
            *slot = None;
        }
        if slot.is_none() {
            *slot = connect(me);
        }
        slot.is_some()
    })
    .unwrap_or(false)
}

/// The latest `ClientConfig` cached on this thread's live connection (for W2–W8 consumers).
pub fn config() -> Option<ClientConfig> {
    LINK.try_with(|cell| cell.try_borrow().ok().and_then(|slot| slot.as_ref().map(|l| l.core.config))).ok().flatten()
}

/// The live connection's `ClientConfig` if connected, else the most recent sanitized `ClientConfig` observed on this thread
/// (preserves `cjk_spacing` / `shift_toggle` across 60 s idle pipe closes without waking the host).
#[cfg(windows)]
pub fn last_config() -> Option<ClientConfig> {
    config().or_else(|| LAST_CONFIG.try_with(|c| c.try_borrow().ok().and_then(|g| *g)).ok().flatten())
}

/// True iff this thread's live connection observed `Welcome.build_hash != proto::BUILD_HASH`.
#[cfg(windows)]
pub fn version_mismatch() -> bool {
    LINK.try_with(|cell| {
        cell.try_borrow().ok().is_some_and(|slot| slot.as_ref().is_some_and(|l| l.core.version_mismatch))
    })
    .unwrap_or(false)
}

#[cfg(all(windows, test))]
pub(crate) fn set_test_last_config(cfg: Option<ClientConfig>) {
    let _ = LAST_CONFIG.try_with(|c| {
        if let Ok(mut g) = c.try_borrow_mut() {
            *g = cfg;
        }
    });
}

/// A message without an answer (`Release`, `Reset`); a failed write closes the connection.
#[cfg(windows)]
fn tell(m: ClientMsg) {
    let _ = LINK.try_with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else { return };
        let ok = match slot.as_mut() {
            Some(link) => {
                let sent = link.send(&m, Instant::now() + REPLY).is_ok();
                link.core.composing = false;
                link.last = Instant::now();
                sent
            }
            None => true,
        };
        if !ok {
            *slot = None;
        }
    });
}

/// This instance's composition in `ctx` ended (focus moved, `Deactivate`, the app ended it, a failed edit): the host drops it if this
/// connection and `ctx` still own its engine. Any active `PendingKey` seq is transferred to `Late` first so subsequent `GetConfig` skips it.
#[cfg(windows)]
pub fn release(ctx: u64) {
    transfer_pending_to_late();
    tell(ClientMsg::Release { ctx });
}

/// After a caught panic: the host resets whatever this connection owns, and the connection is closed (an exchange may have been cut
/// in the middle).
#[cfg(windows)]
pub fn reset_after_panic() {
    tell(ClientMsg::Reset { ctx: 0 });
    close();
}

/// `Deactivate`: this thread's connection closes.
#[cfg(windows)]
pub fn close() {
    let _ = LINK.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = None;
        }
    });
}

/// The idle check (a thread timer: it runs on this UI thread, from its message loop). It never waits and never runs inside a key's
/// exchange (the link is borrowed then).
#[cfg(windows)]
pub(super) unsafe extern "system" fn idle_tick(_hwnd: HWND, _msg: u32, id: usize, _time: u32) {
    guard::run(
        (),
        || {
            let _ = LINK.try_with(|cell| {
                let Ok(mut slot) = cell.try_borrow_mut() else { return };
                match slot.as_ref() {
                    Some(l) if l.timer == id => {
                        if l.core.may_idle_close() && l.last.elapsed() >= IDLE {
                            *slot = None;
                        }
                    }
                    // A timer whose connection is gone.
                    _ => {
                        // SAFETY: a timer of this thread.
                        unsafe {
                            let _ = KillTimer(None, id);
                        }
                    }
                }
            });
        },
        || {},
    );
}
