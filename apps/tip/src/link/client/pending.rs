use super::connection::{ClientPort, ConnState, PENDING_KEY_TIMEOUT_MS, Step};
use crate::pipeio::{ERR_BAD_DATA, ERR_TIMEOUT};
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

fn finish_reap_read(
    core: &mut ConnState,
    port: &mut impl ClientPort,
    pk: PendingKey,
    res: Result<ServerMsg, (u32, usize)>,
) -> (ReapResult, bool) {
    match res {
        Ok(ServerMsg::Out(o)) => {
            core.pending_key = None;
            let (out, keep) = core.finish_out(port, o);
            (ReapResult::Out(out), !keep)
        }
        Err((ERR_TIMEOUT, 0)) => {
            if port.now_ms() < pk.deadline_ms {
                (ReapResult::StillPending, false)
            } else {
                core.pending_key = None;
                port.on_failed(ERR_TIMEOUT);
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
        match port.peek_pipe() {
            Err(code) => {
                core.pending_key = None;
                port.on_failed(code);
                return (ReapResult::Failed { timed_out_5s: false }, true);
            }
            Ok(PeekFrameStatus::Broken) => {
                core.pending_key = None;
                port.on_failed(ERR_BAD_DATA);
                return (ReapResult::Failed { timed_out_5s: false }, true);
            }
            Ok(PeekFrameStatus::Waiting) => {
                if now_ms >= pk.deadline_ms {
                    core.pending_key = None;
                    port.on_failed(ERR_TIMEOUT);
                    return (ReapResult::Failed { timed_out_5s: true }, true);
                }
                return (ReapResult::StillPending, false);
            }
            Ok(PeekFrameStatus::Ready(_)) => {
                let res = core.answer_counted(port, pk.seq, now_ms.saturating_add(50));
                return finish_reap_read(core, port, pk, res);
            }
        }
    };

    if now_ms >= pk.deadline_ms {
        core.pending_key = None;
        port.on_failed(ERR_TIMEOUT);
        return (ReapResult::Failed { timed_out_5s: true }, true);
    }
    let budget_ms = max_wait_ms.min(pk.deadline_ms.saturating_sub(now_ms));
    let res = core.answer_counted(port, pk.seq, now_ms.saturating_add(budget_ms));
    finish_reap_read(core, port, pk, res)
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
    full_width: bool,
    left_context: &[u16],
    again: bool,
) -> (KeyAttempt, bool) {
    let msg = ClientMsg::Key {
        ctx,
        shown_snap: core.shown_snap(ctx),
        key: k,
        allow_learning,
        full_width,
        left_context: left_context.to_vec(),
    };
    match core.call_msg(port, msg) {
        Ok((o, keep)) => (KeyAttempt::Done(Reply::Out(o)), !keep),
        Err(Step::Write(e)) => {
            port.on_failed(e);
            let done = composing || again;
            (if done { KeyAttempt::Done(Reply::Pass) } else { KeyAttempt::RetryReconnect }, true)
        }
        Err(Step::Read { code, read, seq }) => {
            if code == ERR_TIMEOUT && read == 0 {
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
