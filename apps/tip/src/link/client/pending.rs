use super::connection::{ClientPort, ConnState, Step, ERR_BAD_DATA_CODE, ERR_TIMEOUT_CODE, PENDING_KEY_TIMEOUT_MS};
use bopomola_protocol::{self as proto, ClientMsg, Key, Out, ServerMsg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingKey {
    pub seq: u64,
    pub deadline_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeekPending {
    None,
    Waiting,
    Ready,
    Expired,
    Broken,
}

#[derive(Clone, PartialEq)]
pub enum ReapResult {
    NoPending,
    StillPending,
    Out(Out),
    Failed {
        #[cfg_attr(not(test), allow(dead_code))]
        timed_out_5s: bool,
    },
}

#[derive(Clone, PartialEq)]
pub enum Reply {
    /// The host's answer (checked: seq, caret, the candidate window's fields, no control characters; `proto::out_ok`).
    Out(Out),
    /// Key timed out with 0 bytes read; connection stays open in `PendingKey` recovery mode.
    Pending,
    /// No answer to use: pass the key through (or, with a composition open, end it; §5.6). The connection is closed.
    Pass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeekFrameStatus {
    Waiting,
    Ready(#[cfg_attr(not(test), allow(dead_code))] usize),
    Broken,
}

/// Classifies a non-blocking 4-byte `PeekNamedPipe` read against `proto::frame_len` so half-frames never block the UI thread.
pub fn classify_peek_bytes(bytes_read: usize, total_avail: usize, hdr4: [u8; 4]) -> PeekFrameStatus {
    if bytes_read < 4 {
        return PeekFrameStatus::Waiting;
    }
    match proto::frame_len(hdr4) {
        None => PeekFrameStatus::Broken,
        Some(want) => {
            if total_avail < want {
                PeekFrameStatus::Waiting
            } else {
                PeekFrameStatus::Ready(want)
            }
        }
    }
}

/// Short bounded backoff steps (ms) when the host replies `ServerMsg::Busy` due to a transient `SHARED.try_lock()` hold
/// (e.g. concurrent `Poll`, `GetConfig`, or settings hot-reload). Retries stay on the SAME live pipe and strictly inside
/// the single 500 ms `REPLY` deadline so transient contention never aborts an open composition or drops a keystroke.
const BUSY_BACKOFF_MS: [u64; 5] = [5, 10, 15, 20, 25];
/// Minimum remaining budget (ms) inside `REPLY` required AFTER waking from backoff sleep to safely send and read one
/// retry round-trip without turning `Busy` into `ERR_TIMEOUT` (well above the 5.5 ms p95 key decode time).
const BUSY_MIN_REMAIN_MS: u64 = 25;
/// Extra pre-sleep margin (ms) accounting for Windows' default 15.625 ms system timer quantization on `thread::sleep`.
const BUSY_TIMER_SLACK_MS: u64 = 16;

/// Computes how long to sleep before retrying on the same live pipe after `ServerMsg::Busy`,
/// given zero-based `attempt` and the time remaining until the overall `REPLY` deadline.
/// Returns `None` unless `remaining` covers the backoff step plus Windows timer slack and a full retry round-trip.
pub(super) fn busy_retry_delay(attempt: u32, remaining: std::time::Duration) -> Option<std::time::Duration> {
    let idx = (attempt as usize).min(BUSY_BACKOFF_MS.len() - 1);
    let step = std::time::Duration::from_millis(BUSY_BACKOFF_MS[idx]);
    let required = step + std::time::Duration::from_millis(BUSY_MIN_REMAIN_MS + BUSY_TIMER_SLACK_MS);
    if remaining < required {
        return None;
    }
    Some(step)
}

/// Post-sleep guard: returns `true` iff enough time remains before `deadline` to send and read another retry
/// without risking `wait_ms == 0` -> `ERR_TIMEOUT` -> `TIMEOUTS` circuit-breaker corruption.
pub(super) fn has_retry_roundtrip_budget(remaining: std::time::Duration) -> bool {
    remaining >= std::time::Duration::from_millis(BUSY_MIN_REMAIN_MS)
}

pub(crate) fn peek_pending_key_conn(core: &ConnState, port: &mut impl ClientPort) -> PeekPending {
    let Some(pk) = core.pending_key else {
        return PeekPending::None;
    };
    match port.peek_pipe() {
        Err(_) | Ok(PeekFrameStatus::Broken) => PeekPending::Broken,
        Ok(PeekFrameStatus::Ready(_)) => PeekPending::Ready,
        Ok(PeekFrameStatus::Waiting) => {
            if port.now_ms() >= pk.deadline_ms {
                PeekPending::Expired
            } else {
                PeekPending::Waiting
            }
        }
    }
}

pub(crate) fn reap_pending_key_conn(
    core: &mut ConnState,
    port: &mut impl ClientPort,
    wait_up_to_ms: Option<u64>,
) -> (ReapResult, bool) {
    let Some(pk) = core.pending_key else {
        return (ReapResult::NoPending, false);
    };
    let now_ms = port.now_ms();

    let Some(max_wait_ms) = wait_up_to_ms else {
        // Non-blocking timer / click reap: inspect with 4-byte PeekNamedPipe first.
        match port.peek_pipe() {
            Err(code) => {
                core.pending_key = None;
                port.on_failed(code);
                return (ReapResult::Failed { timed_out_5s: false }, true);
            }
            Ok(PeekFrameStatus::Broken) => {
                core.pending_key = None;
                port.on_failed(ERR_BAD_DATA_CODE);
                return (ReapResult::Failed { timed_out_5s: false }, true);
            }
            Ok(PeekFrameStatus::Waiting) => {
                if now_ms >= pk.deadline_ms {
                    core.pending_key = None;
                    port.on_failed(ERR_TIMEOUT_CODE);
                    return (ReapResult::Failed { timed_out_5s: true }, true);
                }
                return (ReapResult::StillPending, false);
            }
            Ok(PeekFrameStatus::Ready(_)) => {
                // Full frame ready (could be a prior `Seq::Late` ahead of `Out(N)`).
                let read_deadline = now_ms.saturating_add(50);
                return match core.answer_counted(port, pk.seq, read_deadline) {
                    Ok(ServerMsg::Out(o)) => {
                        core.pending_key = None;
                        let (out, keep) = core.finish_out(port, o);
                        (ReapResult::Out(out), !keep)
                    }
                    Err((ERR_TIMEOUT_CODE, 0)) => {
                        if port.now_ms() < pk.deadline_ms {
                            (ReapResult::StillPending, false)
                        } else {
                            core.pending_key = None;
                            port.on_failed(ERR_TIMEOUT_CODE);
                            (ReapResult::Failed { timed_out_5s: true }, true)
                        }
                    }
                    Ok(other) => {
                        core.pending_key = None;
                        port.on_refused(&other);
                        (ReapResult::Failed { timed_out_5s: false }, true)
                    }
                    Err((code, _read)) => {
                        core.pending_key = None;
                        port.on_failed(code);
                        (ReapResult::Failed { timed_out_5s: false }, true)
                    }
                };
            }
        }
    };

    // Blocking next-key K+1 reap (bounded by `min(max_wait_ms, remaining_until_5s)`).
    if now_ms >= pk.deadline_ms {
        core.pending_key = None;
        port.on_failed(ERR_TIMEOUT_CODE);
        return (ReapResult::Failed { timed_out_5s: true }, true);
    }
    let remaining_ms = pk.deadline_ms.saturating_sub(now_ms);
    let budget_ms = max_wait_ms.min(remaining_ms);
    match core.answer_counted(port, pk.seq, now_ms.saturating_add(budget_ms)) {
        Ok(ServerMsg::Out(o)) => {
            core.pending_key = None;
            let (out, keep) = core.finish_out(port, o);
            (ReapResult::Out(out), !keep)
        }
        Err((ERR_TIMEOUT_CODE, 0)) => {
            if port.now_ms() >= pk.deadline_ms {
                core.pending_key = None;
                port.on_failed(ERR_TIMEOUT_CODE);
                (ReapResult::Failed { timed_out_5s: true }, true)
            } else {
                (ReapResult::StillPending, false)
            }
        }
        Ok(other) => {
            core.pending_key = None;
            port.on_refused(&other);
            (ReapResult::Failed { timed_out_5s: false }, true)
        }
        Err((code, _read)) => {
            core.pending_key = None;
            port.on_failed(code);
            (ReapResult::Failed { timed_out_5s: false }, true)
        }
    }
}

pub(crate) fn escape_pending_key_conn(core: &mut ConnState) -> bool {
    core.pending_key.take().is_some()
}

pub(crate) fn transfer_pending_to_late_conn(core: &mut ConnState) -> bool {
    core.pending_key.take().is_some_and(|pk| !core.late.timed_out(pk.seq, 0))
}

pub(crate) enum KeyAttempt {
    Done(Reply),
    RetryReconnect,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn key_attempt_conn(
    core: &mut ConnState,
    port: &mut impl ClientPort,
    ctx: u64,
    k: Key,
    composing: bool,
    allow_learning: bool,
    left_context: &[u16],
    again: bool,
) -> (KeyAttempt, bool) {
    let msg = ClientMsg::Key { ctx, key: k, allow_learning, left_context: left_context.to_vec() };
    match core.call_msg(port, msg) {
        Ok((o, keep)) => (KeyAttempt::Done(Reply::Out(o)), !keep),
        Err(Step::Write(e)) => {
            port.on_failed(e);
            let done = composing || again;
            (if done { KeyAttempt::Done(Reply::Pass) } else { KeyAttempt::RetryReconnect }, true)
        }
        Err(Step::Read { code, read, seq }) => {
            if code == ERR_TIMEOUT_CODE && read == 0 {
                core.composing = composing;
                core.pending_key =
                    Some(PendingKey { seq, deadline_ms: port.now_ms().saturating_add(PENDING_KEY_TIMEOUT_MS) });
                (KeyAttempt::Done(Reply::Pending), false)
            } else {
                port.on_failed(code);
                (KeyAttempt::Done(Reply::Pass), true)
            }
        }
        Err(Step::Answer(m)) => {
            port.on_refused(&m);
            (KeyAttempt::Done(Reply::Pass), true)
        }
    }
}
