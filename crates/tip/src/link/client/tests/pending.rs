use super::super::*;
use bopomola_protocol::{self as proto, ClientConfig, Key, MenuAction, Out, PollResult, ServerMsg};
use std::collections::VecDeque;

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

fn out_pre(text: &str, pending: bool) -> Out {
    let preedit = w(text);
    Out {
        config_gen: 0,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending,
        pred_pending: false,
        commit: vec![],
        cursor_utf16: preedit.len() as u32,
        preedit,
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
        candidates: vec![],
    }
}

enum MockRead {
    Frame(Vec<u8>),
    Err(u32, usize, u64),
    DelayThenFrame { wait_ms: u64, frame: Vec<u8> },
}

struct MockPipe {
    now_ms: u64,
    timeouts: u32,
    breaker_until_ms: u64,
    reads: VecDeque<MockRead>,
    peek_override: Option<Result<PeekFrameStatus, u32>>,
    write_err: Option<u32>,
    written: Vec<Vec<u8>>,
    last_cfg: Option<ClientConfig>,
    connect_count: u32,
}

impl MockPipe {
    fn new(now_ms: u64) -> Self {
        Self {
            now_ms,
            timeouts: 0,
            breaker_until_ms: 0,
            reads: VecDeque::new(),
            peek_override: None,
            write_err: None,
            written: Vec::new(),
            last_cfg: None,
            connect_count: 0,
        }
    }

    fn blocked(&self) -> bool {
        self.now_ms < self.breaker_until_ms
    }

    fn connect_preserve_timeouts(&mut self, slot: &mut Option<ConnState>) {
        self.connect_count += 1;
        // Models connect(): Welcome handshake does NOT reset `timeouts`.
        *slot = Some(ConnState::new());
    }

    fn send_key(&mut self, slot: &mut Option<ConnState>, ctx: u64, k: Key, composing: bool) -> Reply {
        if self.blocked() {
            return Reply::Pass;
        }
        for again in [false, true] {
            if slot.is_none() {
                self.connect_preserve_timeouts(slot);
            }
            let Some(core) = slot.as_mut() else { return Reply::Pass };
            let (attempt, close) = key_attempt_conn(core, self, ctx, k, composing, true, &[], again);
            if close {
                *slot = None;
            }
            match attempt {
                KeyAttempt::Done(r) => return r,
                KeyAttempt::RetryReconnect => continue,
            }
        }
        Reply::Pass
    }

    fn peek(&mut self, slot: &Option<ConnState>) -> PeekPending {
        let Some(core) = slot.as_ref() else { return PeekPending::None };
        peek_pending_key_conn(core, self)
    }

    fn reap(&mut self, slot: &mut Option<ConnState>, wait_up_to_ms: Option<u64>) -> ReapResult {
        let Some(core) = slot.as_mut() else { return ReapResult::NoPending };
        let (res, close) = reap_pending_key_conn(core, self, wait_up_to_ms);
        if close {
            *slot = None;
        }
        res
    }

    fn escape(&mut self, slot: &mut Option<ConnState>) {
        if let Some(core) = slot.as_mut() {
            if escape_pending_key_conn(core) {
                *slot = None;
            }
        }
    }

    fn transfer_to_late(&mut self, slot: &mut Option<ConnState>) {
        if let Some(core) = slot.as_mut() {
            if transfer_pending_to_late_conn(core) {
                *slot = None;
            }
        }
    }

    fn get_config(&mut self, slot: &mut Option<ConnState>) -> bool {
        let Some(core) = slot.as_mut() else { return false };
        let keep = core.get_config_on(self);
        if !keep {
            *slot = None;
        }
        keep
    }

    fn menu_action(&mut self, slot: &mut Option<ConnState>, action: MenuAction) -> Option<ClientConfig> {
        let core = slot.as_mut()?;
        if core.pending_key.is_some() {
            return None;
        }
        let (cfg, keep) = menu_action_conn(core, self, action);
        if !keep {
            *slot = None;
        }
        cfg
    }
}

impl ClientPort for MockPipe {
    fn now_ms(&self) -> u64 {
        self.now_ms
    }
    fn write_frame(&mut self, frame: &[u8], _deadline_ms: u64) -> Result<(), u32> {
        if let Some(e) = self.write_err.take() {
            return Err(e);
        }
        self.written.push(frame.to_vec());
        Ok(())
    }
    fn read_frame_counted(&mut self, deadline_ms: u64) -> Result<Vec<u8>, (u32, usize)> {
        match self.reads.pop_front() {
            Some(MockRead::Frame(f)) => Ok(f),
            Some(MockRead::Err(code, read, advance_ms)) => {
                self.now_ms += advance_ms;
                Err((code, read))
            }
            Some(MockRead::DelayThenFrame { wait_ms, frame }) => {
                let budget = deadline_ms.saturating_sub(self.now_ms);
                if wait_ms <= budget {
                    self.now_ms += wait_ms;
                    Ok(frame)
                } else {
                    self.now_ms = deadline_ms;
                    self.reads.push_front(MockRead::DelayThenFrame { wait_ms: wait_ms - budget, frame });
                    Err((ERR_TIMEOUT_CODE, 0))
                }
            }
            None => {
                self.now_ms = deadline_ms.max(self.now_ms);
                Err((ERR_TIMEOUT_CODE, 0))
            }
        }
    }
    fn peek_pipe(&mut self) -> Result<PeekFrameStatus, u32> {
        if let Some(over) = self.peek_override.take() {
            return over;
        }
        match self.reads.front() {
            Some(MockRead::Frame(f)) => Ok(classify_peek_bytes(4, f.len(), [f[0], f[1], f[2], f[3]])),
            Some(MockRead::DelayThenFrame { wait_ms: 0, frame }) => {
                Ok(classify_peek_bytes(4, frame.len(), [frame[0], frame[1], frame[2], frame[3]]))
            }
            Some(MockRead::Err(code, 0, _)) if *code == ERR_BROKEN_PIPE_CODE => Err(ERR_BROKEN_PIPE_CODE),
            _ => Ok(PeekFrameStatus::Waiting),
        }
    }
    fn sleep_ms(&mut self, ms: u64) {
        self.now_ms += ms;
    }
    fn mark_active(&mut self) {}
    fn on_timeouts_reset(&mut self) {
        self.timeouts = 0;
    }
    fn on_failed(&mut self, code: u32) {
        if code == ERR_TIMEOUT_CODE {
            self.timeouts += 1;
            if self.timeouts >= 2 {
                self.breaker_until_ms = self.now_ms + 10_000;
                self.timeouts = 0;
            }
        } else {
            self.timeouts = 0;
        }
    }
    fn on_refused(&mut self, _m: &ServerMsg) {
        self.timeouts = 0;
    }
    fn on_config_updated(&mut self, cfg: ClientConfig) {
        self.last_cfg = Some(cfg);
    }
}

#[test]
fn pending_key_classify_peek_bytes_handles_partial_header_invalid_len_and_half_frame() {
    assert_eq!(classify_peek_bytes(0, 0, [0; 4]), PeekFrameStatus::Waiting);
    assert_eq!(classify_peek_bytes(3, 3, [20, 0, 0, 0]), PeekFrameStatus::Waiting);
    // Invalid frame length (< HEADER_LEN = 16 or > MAX_LEN = 65536).
    assert_eq!(classify_peek_bytes(4, 16, 15u32.to_le_bytes()), PeekFrameStatus::Broken);
    assert_eq!(classify_peek_bytes(4, 70_000, ((proto::MAX_LEN as u32) + 1).to_le_bytes()), PeekFrameStatus::Broken);
    // Valid length 32, but only 16 bytes currently in pipe -> Waiting (half-frame guard).
    assert_eq!(classify_peek_bytes(4, 16, 32u32.to_le_bytes()), PeekFrameStatus::Waiting);
    // Full 32 bytes available -> Ready(32).
    assert_eq!(classify_peek_bytes(4, 32, 32u32.to_le_bytes()), PeekFrameStatus::Ready(32));
}

#[test]
fn pending_key_row1_row2_enters_on_composing_0byte_timeout_and_reaps_via_timer() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    // Prior Poll timed out on seq 1 before key on seq 2.
    slot.as_mut().unwrap().late.timed_out(1, 0);
    slot.as_mut().unwrap().seq = 1;

    // Key seq 2 times out at 500ms with 0 bytes read -> enters PendingKey without incrementing timeouts.
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    let r = p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true);
    assert!(matches!(r, Reply::Pending));
    assert!(slot.as_ref().unwrap().composing);
    let pk = slot.as_ref().unwrap().pending_key.expect("pending_key set");
    assert_eq!(pk.seq, 2);
    assert_eq!(pk.deadline_ms, 6_500);
    assert_eq!(p.timeouts, 0);

    // Half-frame in pipe -> PeekPending::Waiting -> ReapResult::StillPending.
    p.peek_override = Some(Ok(PeekFrameStatus::Waiting));
    assert_eq!(p.peek(&slot), PeekPending::Waiting);
    p.peek_override = Some(Ok(PeekFrameStatus::Waiting));
    assert!(matches!(p.reap(&mut slot, None), ReapResult::StillPending));

    // Prior Seq::Late (seq 1) arrives ahead of Out(seq 2): answer_counted drains Late and hits 0-byte timeout -> StillPending!
    let late_polled = proto::encode_server(
        1,
        &ServerMsg::Polled(proto::Polled {
            config_gen: 0,
            pending: false,
            pred_pending: false,
            what: PollResult::Idle,
        }),
    )
    .unwrap();
    p.reads.push_back(MockRead::Frame(late_polled));
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 50));
    assert_eq!(p.peek(&slot), PeekPending::Ready);
    assert!(matches!(p.reap(&mut slot, None), ReapResult::StillPending));
    assert!(slot.as_ref().unwrap().pending_key.is_some(), "PendingKey kept when Late frame preceded Out(N)");

    // At +796ms total (1000 -> 1796ms), Out(seq 2) with config_gen=2 arrives -> reaped via timer + config refreshed!
    p.now_ms = 1_796;
    let mut out_n = out_pre("他ㄗ", true);
    out_n.config_gen = 2;
    let cfg_v2 = ClientConfig { config_gen: 2, ..ClientConfig::default() };
    p.reads.push_back(MockRead::Frame(proto::encode_server(2, &ServerMsg::Out(out_n)).unwrap()));
    p.reads.push_back(MockRead::Frame(proto::encode_server(3, &ServerMsg::Config(cfg_v2)).unwrap()));
    p.timeouts = 1; // verify ServerMsg::Out reap resets timeouts to 0
    assert_eq!(p.peek(&slot), PeekPending::Ready);
    match p.reap(&mut slot, None) {
        ReapResult::Out(o) => assert_eq!(o.preedit, w("他ㄗ")),
        _ => panic!("expected Out(N) from timer reap"),
    }
    assert!(slot.as_ref().unwrap().pending_key.is_none());
    assert_eq!(p.timeouts, 0);
    assert_eq!(slot.as_ref().unwrap().config.config_gen, 2);
}

#[test]
fn pending_key_read_gt_zero_or_broken_never_enters_pending_key() {
    // 1. Both composing and idle: ERR_TIMEOUT with read > 0 (half-frame cut) -> closes pipe, increments timeouts, returns Pass.
    for composing in [false, true] {
        let mut p = MockPipe::new(100);
        let mut slot = Some(ConnState::new());
        slot.as_mut().unwrap().composing = composing;
        p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 7, 500));
        assert!(matches!(
            p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, composing),
            Reply::Pass
        ));
        assert!(slot.is_none());
        assert_eq!(p.timeouts, 1);
    }

    // 2. Both composing and idle: ERROR_BROKEN_PIPE -> closes pipe without incrementing timeouts, returns Pass.
    for composing in [false, true] {
        let mut p = MockPipe::new(100);
        let mut slot = Some(ConnState::new());
        slot.as_mut().unwrap().composing = composing;
        p.timeouts = 1;
        p.reads.push_back(MockRead::Err(ERR_BROKEN_PIPE_CODE, 0, 1));
        assert!(matches!(
            p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, composing),
            Reply::Pass
        ));
        assert!(slot.is_none());
        assert_eq!(p.timeouts, 0);
        assert!(!p.blocked());
    }

    // 3. composing == true, write error -> closes pipe, returns Pass.
    let mut p = MockPipe::new(100);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    p.write_err = Some(ERR_BROKEN_PIPE_CODE);
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pass));
    assert!(slot.is_none());
}

#[test]
fn pending_key_idle_first_key_0byte_timeout_enters_and_reaps_without_touching_timeouts() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    assert!(!slot.as_ref().unwrap().composing);

    // Idle first key hits 0-byte ERR_TIMEOUT -> enters PendingKey with ENTER(col2=1), core.composing stays false,
    // pipe stays open (and may_idle_close() is false so idle_tick keeps it open), TIMEOUTS stays 0.
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    let r = p.send_key(&mut slot, 7, Key { kind: 1, ch: 'w' as u32, modifiers: 0 }, false);
    assert!(matches!(r, Reply::Pending));
    let core = slot.as_ref().unwrap();
    assert!(!core.composing, "idle first key must NOT force core.composing = true");
    assert!(!core.may_idle_close(), "idle_tick must keep pipe open while PendingKey is active");
    let pk = core.pending_key.expect("pending_key set");
    assert_eq!(pk.seq, 1);
    assert_eq!(pk.deadline_ms, 6_500);
    assert_eq!(p.timeouts, 0);

    // Timer reap receives Out(preedit="ㄊ") -> updates core.composing = true, resets timeouts to 0.
    p.now_ms = 1_800;
    p.timeouts = 1;
    p.reads.push_back(MockRead::Frame(proto::encode_server(1, &ServerMsg::Out(out_pre("ㄊ", false))).unwrap()));
    assert_eq!(p.peek(&slot), PeekPending::Ready);
    match p.reap(&mut slot, None) {
        ReapResult::Out(o) => assert_eq!(o.preedit, w("ㄊ")),
        _ => panic!("expected ReapResult::Out"),
    }
    let core = slot.as_ref().unwrap();
    assert!(core.pending_key.is_none());
    assert!(core.composing, "finish_out updates core.composing from !out.preedit.is_empty()");
    assert!(!core.may_idle_close());
    assert_eq!(p.timeouts, 0);

    // Subsequent idle Out(preedit="") clears core.composing and allows idle_tick close again.
    p.reads.push_back(MockRead::Frame(proto::encode_server(2, &ServerMsg::Out(out_pre("", false))).unwrap()));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: ' ' as u32, modifiers: 0 }, true), Reply::Out(_)));
    assert!(!slot.as_ref().unwrap().composing);
    assert!(slot.as_ref().unwrap().may_idle_close());
}

#[test]
fn idle_pending_key_esc_5s_single_vs_double_timeout_and_broken_pipe() {
    // 1. Esc during idle PendingKey closes pipe with 0 writes and leaves TIMEOUTS untouched.
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'w' as u32, modifiers: 0 }, false), Reply::Pending));
    let writes_before = p.written.len();
    p.timeouts = 1;
    p.now_ms = 1_600;
    p.escape(&mut slot);
    assert!(slot.is_none());
    assert_eq!(p.written.len(), writes_before);
    assert_eq!(p.timeouts, 1);

    // 2. Single 5s expiry on idle PendingKey increments TIMEOUTS 0 -> 1 without tripping 10s breaker;
    //    2nd consecutive 5s expiry on idle PendingKey trips 10s breaker.
    let mut p2 = MockPipe::new(1_000);
    let mut slot2 = Some(ConnState::new());
    p2.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p2.send_key(&mut slot2, 7, Key { kind: 1, ch: 'w' as u32, modifiers: 0 }, false), Reply::Pending));
    p2.now_ms = 6_500;
    assert!(matches!(p2.reap(&mut slot2, None), ReapResult::Failed { timed_out_5s: true }));
    assert!(slot2.is_none());
    assert_eq!(p2.timeouts, 1);
    assert!(!p2.blocked(), "single 5s timeout must NOT trip 10s breaker");

    p2.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p2.send_key(&mut slot2, 7, Key { kind: 1, ch: 'w' as u32, modifiers: 0 }, false), Reply::Pending));
    p2.now_ms = 12_000;
    assert!(matches!(p2.reap(&mut slot2, None), ReapResult::Failed { timed_out_5s: true }));
    assert!(slot2.is_none());
    assert_eq!(p2.timeouts, 0);
    assert!(p2.blocked(), "2nd consecutive 5s timeout must trip 10s breaker");

    // 3. BROKEN_OR_BAD during idle PendingKey reap closes pipe without incrementing TIMEOUTS.
    for bad_read in [
        MockRead::Err(ERR_BROKEN_PIPE_CODE, 0, 1),
        MockRead::Frame(proto::encode_server(1, &ServerMsg::NotReady).unwrap()),
    ] {
        let mut p3 = MockPipe::new(1_000);
        let mut slot3 = Some(ConnState::new());
        p3.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
        assert!(matches!(
            p3.send_key(&mut slot3, 7, Key { kind: 1, ch: 'w' as u32, modifiers: 0 }, false),
            Reply::Pending
        ));
        p3.timeouts = 1;
        p3.reads.push_back(bad_read);
        assert!(matches!(p3.reap(&mut slot3, None), ReapResult::Failed { timed_out_5s: false }));
        assert!(slot3.is_none());
        assert_eq!(p3.timeouts, 0, "BROKEN_OR_BAD must never increment TIMEOUTS");
        assert!(!p3.blocked());
    }
}

#[test]
fn pending_key_row3_next_key_reaps_796ms_and_still_pending_eats_without_breaker() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    // Key 1 enters PendingKey at 1500ms (deadline = 6500ms).
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pending));

    // K+1 arrives at 1550ms; Out(N) takes another 700ms so K+1's 500ms reap hits StillPending!
    p.now_ms = 1_550;
    p.reads.push_back(MockRead::DelayThenFrame {
        wait_ms: 700,
        frame: proto::encode_server(1, &ServerMsg::Out(out_pre("他ㄗ", true))).unwrap(),
    });
    assert!(matches!(p.reap(&mut slot, Some(REPLY_MS)), ReapResult::StillPending));
    assert_eq!(p.now_ms, 2_050);
    assert_eq!(p.timeouts, 0, "StillPending on K+1 must NEVER increment TIMEOUTS");
    assert!(slot.is_some() && slot.as_ref().unwrap().pending_key.is_some());

    // K+2 arrives at 2100ms; remaining 200ms arrives inside budget -> ReapResult::Out!
    p.now_ms = 2_100;
    match p.reap(&mut slot, Some(REPLY_MS)) {
        ReapResult::Out(o) => assert_eq!(o.preedit, w("他ㄗ")),
        _ => panic!("expected ReapResult::Out on K+2"),
    }
    assert_eq!(p.now_ms, 2_300);
    assert_eq!(p.timeouts, 0);
    assert!(slot.as_ref().unwrap().pending_key.is_none());
}

#[test]
fn pending_key_row4_esc_zero_io_closes_pipe_without_incrementing_timeouts() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pending));
    let writes_before = p.written.len();
    p.timeouts = 1;
    p.now_ms = 1_800;
    p.escape(&mut slot);
    assert!(slot.is_none(), "Esc closes pipe immediately");
    assert_eq!(p.written.len(), writes_before, "Esc performs ZERO pipe writes");
    assert_eq!(p.timeouts, 1, "Esc does not increment or reset TIMEOUTS");
}

#[test]
fn pending_key_row5_5s_expiry_and_broken_pipe_open_breaker_on_second_timeout() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pending));

    // 5s deadline expires at 6500ms -> closes pipe, increments timeouts to 1.
    p.now_ms = 6_500;
    assert_eq!(p.peek(&slot), PeekPending::Expired);
    assert!(matches!(p.reap(&mut slot, None), ReapResult::Failed { timed_out_5s: true }));
    assert!(slot.is_none());
    assert_eq!(p.timeouts, 1);
    assert!(!p.blocked());

    // Reconnect on next key (connect preserves timeouts == 1!), then a non-PendingKey timeout (read > 0) opens 10s breaker!
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 4, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, false), Reply::Pass));
    assert!(p.blocked(), "2nd timeout after reconnect must open 10s circuit breaker");

    // Invalid header during PendingKey -> PeekPending::Broken -> ReapResult::Failed { timed_out_5s: false }.
    let mut p2 = MockPipe::new(1_000);
    let mut slot2 = Some(ConnState::new());
    slot2.as_mut().unwrap().composing = true;
    p2.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p2.send_key(&mut slot2, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pending));
    p2.peek_override = Some(Ok(PeekFrameStatus::Broken));
    assert_eq!(p2.peek(&slot2), PeekPending::Broken);
    p2.peek_override = Some(Ok(PeekFrameStatus::Broken));
    assert!(matches!(p2.reap(&mut slot2, None), ReapResult::Failed { timed_out_5s: false }));
    assert!(slot2.is_none());
}

#[test]
fn pending_key_row8_menu_action_ignored_during_pending_key() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pending));
    let writes_before = p.written.len();
    assert!(p.menu_action(&mut slot, MenuAction::TogglePrediction).is_none());
    assert_eq!(p.written.len(), writes_before, "MenuAction sends nothing while PendingKey is active");
    assert!(slot.is_some());
}

#[test]
fn pending_key_row9_transfer_to_late_lets_get_config_skip_late_out() {
    let mut p = MockPipe::new(1_000);
    let mut slot = Some(ConnState::new());
    slot.as_mut().unwrap().composing = true;
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 0, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, true), Reply::Pending));
    assert_eq!(slot.as_ref().unwrap().pending_key.unwrap().seq, 1);

    p.now_ms = 1_700;
    p.transfer_to_late(&mut slot);
    assert!(slot.is_some() && slot.as_ref().unwrap().pending_key.is_none());

    // Late Out(seq 1) arrives before Config(seq 2) for GetConfig -> skipped cleanly!
    let cfg_v3 = ClientConfig { config_gen: 3, ..ClientConfig::default() };
    p.reads.push_back(MockRead::Frame(proto::encode_server(1, &ServerMsg::Out(out_pre("他", true))).unwrap()));
    p.reads.push_back(MockRead::Frame(proto::encode_server(2, &ServerMsg::Config(cfg_v3)).unwrap()));
    assert!(p.get_config(&mut slot));
    assert_eq!(slot.as_ref().unwrap().config.config_gen, 3);
}

#[test]
fn connect_preserves_timeouts_and_second_timeout_opens_breaker_while_out_resets_it() {
    // Case A: timeout 1 (read > 0) -> reconnect -> timeout 2 (read > 0) => opens breaker (client.rs:1046 fix).
    let mut p = MockPipe::new(1_000);
    let mut slot = None;
    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 4, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, false), Reply::Pass));
    assert_eq!(p.timeouts, 1);
    assert!(!p.blocked());

    p.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 4, 500));
    assert!(matches!(p.send_key(&mut slot, 7, Key { kind: 1, ch: 'b' as u32, modifiers: 0 }, false), Reply::Pass));
    assert_eq!(p.connect_count, 2, "reconnected before second timeout");
    assert!(p.blocked(), "connect() must NOT reset TIMEOUTS; second timeout opens breaker");

    // Case B: timeout 1 (read > 0) -> reconnect -> ServerMsg::Out resets TIMEOUTS to 0 -> another single timeout does not trip breaker.
    let mut p2 = MockPipe::new(1_000);
    let mut slot2 = None;
    p2.reads.push_back(MockRead::Err(ERR_TIMEOUT_CODE, 4, 500));
    assert!(matches!(p2.send_key(&mut slot2, 7, Key { kind: 1, ch: 'a' as u32, modifiers: 0 }, false), Reply::Pass));
    assert_eq!(p2.timeouts, 1);

    p2.reads.push_back(MockRead::Frame(proto::encode_server(1, &ServerMsg::Out(out_pre("ㄊ", true))).unwrap()));
    assert!(matches!(p2.send_key(&mut slot2, 7, Key { kind: 1, ch: 'w' as u32, modifiers: 0 }, false), Reply::Out(_)));
    assert_eq!(p2.timeouts, 0, "ServerMsg::Out resets TIMEOUTS to 0");
}

#[test]
fn persistent_busy_exhausts_within_reply_deadline_without_tripping_breaker() {
    let mut p = MockPipe::new(1_000);
    let mut core = ConnState::new();
    core.composing = true;
    for seq in 1..=64u64 {
        p.reads.push_back(MockRead::Frame(proto::encode_server(seq, &ServerMsg::Busy).unwrap()));
    }
    let msg = ClientMsg::Key {
        ctx: 7,
        key: Key { kind: 1, ch: '8' as u32, modifiers: 0 },
        allow_learning: true,
        left_context: Vec::new(),
    };
    assert!(matches!(core.call_msg(&mut p, msg), Err(Step::Answer(b)) if matches!(*b, ServerMsg::Busy)));
    assert!(p.now_ms <= 1_000 + REPLY_MS, "persistent Busy must stay bounded by REPLY_MS");
    assert_eq!(p.timeouts, 0, "persistent Busy must never increment TIMEOUTS circuit breaker");
}

#[test]
fn config_for_shift_tap_refreshes_live_reconnects_after_60s_idle_and_never_launches_host() {
    let run = |slot: &mut Option<ConnState>,
               pipe: &mut MockPipe,
               host_present: bool,
               welcome_cfg: ClientConfig|
     -> (Option<ClientConfig>, u32) {
        let mut connect_calls = 0u32;
        let got = config_for_shift_tap_with(
            slot,
            pipe,
            |p| p.blocked(),
            |p, core| refresh_live_config_conn(core, p),
            |p| {
                connect_calls += 1;
                if !host_present {
                    return None;
                }
                let mut cs = ConnState::new();
                cs.config = welcome_cfg;
                p.last_cfg = Some(welcome_cfg);
                Some(cs)
            },
            |c| c.config,
        );
        (got, connect_calls)
    };

    // (a) Live connection refreshes stale shift_toggle / shift_side via T_GET_CONFIG.
    let stale_cfg = ClientConfig { config_gen: 1, shift_toggle: false, shift_side: 0, ..ClientConfig::default() };
    let fresh_cfg = ClientConfig { config_gen: 2, shift_toggle: true, shift_side: 1, ..ClientConfig::default() };
    let mut pipe_a = MockPipe::new(1_000);
    let mut slot_a = Some(ConnState { config: stale_cfg, ..ConnState::new() });
    pipe_a.reads.push_back(MockRead::Frame(proto::encode_server(1, &ServerMsg::Config(fresh_cfg)).unwrap()));
    let (got_a, connects_a) = run(&mut slot_a, &mut pipe_a, true, fresh_cfg);
    let got_a = got_a.expect("live config");
    assert!(got_a.shift_toggle && got_a.shift_side == 1 && got_a.config_gen == 2);
    assert!(pipe_a.last_cfg == Some(fresh_cfg));
    assert_eq!(connects_a, 0);

    // (b) Disconnected after 60 s idle (slot == None) reconnects via connect_existing, picks up flipped shift_toggle.
    let flipped_cfg = ClientConfig { config_gen: 3, shift_toggle: true, shift_side: 2, ..ClientConfig::default() };
    let mut pipe_b = MockPipe::new(1_000);
    pipe_b.last_cfg = Some(stale_cfg);
    let mut slot_b = None;
    let (got_b, connects_b) = run(&mut slot_b, &mut pipe_b, true, flipped_cfg);
    let got_b = got_b.expect("reconnected existing host");
    assert!(got_b.shift_toggle && got_b.shift_side == 2);
    assert!(pipe_b.last_cfg == Some(flipped_cfg));
    assert_eq!(connects_b, 1);

    // (c) No running host pipe returns None and never trips breaker.
    let mut pipe_c = MockPipe::new(1_000);
    let mut slot_c = None;
    let (got_c, connects_c) = run(&mut slot_c, &mut pipe_c, false, fresh_cfg);
    assert!(got_c.is_none() && slot_c.is_none() && connects_c == 1);
    assert_eq!(pipe_c.timeouts, 0);
    assert!(!pipe_c.blocked());

    // (d) Dead live pipe (broken PeekNamedPipe) falls back once to connect_existing.
    let mut pipe_d = MockPipe::new(1_000);
    pipe_d.peek_override = Some(Err(ERR_BROKEN_PIPE_CODE));
    let mut slot_d = Some(ConnState { config: stale_cfg, ..ConnState::new() });
    let (got_d, connects_d) = run(&mut slot_d, &mut pipe_d, true, flipped_cfg);
    let got_d = got_d.expect("reconnect on dead peek");
    assert!(got_d.shift_toggle && got_d.shift_side == 2);
    assert_eq!(connects_d, 1);
}

#[test]
fn poll_snapshot_allowed_restricts_open_bar_to_flypy_and_pinyin() {
    let passive = out_pre("你", false);
    for layout in [0u8, 1, 2, 3] {
        assert!(poll_snapshot_allowed(layout, &passive), "closed/passive snapshot allowed for layout {layout}");
    }

    let mut open_bar = out_pre("你好", false);
    open_bar.candidates = vec![w("你好"), w("擬好")];
    open_bar.candidate_selected = 0;
    open_bar.candidate_first = 0;
    open_bar.candidate_total = 2;
    open_bar.candidate_columns = 0;

    assert!(!poll_snapshot_allowed(0, &open_bar), "Standard must reject open-bar snapshot");
    assert!(!poll_snapshot_allowed(1, &open_bar), "ETen must reject open-bar snapshot");
    assert!(poll_snapshot_allowed(2, &open_bar), "Flypy allows top-of-page unexpanded open-bar snapshot");
    assert!(poll_snapshot_allowed(3, &open_bar), "Pinyin allows top-of-page unexpanded open-bar snapshot");

    let mut moved = open_bar.clone();
    moved.candidate_selected = 1;
    assert!(!poll_snapshot_allowed(2, &moved), "moved selection must fail snapshot check for Flypy");
    assert!(!poll_snapshot_allowed(3, &moved), "moved selection must fail snapshot check for Pinyin");

    let mut paged = open_bar.clone();
    paged.candidate_first = 9;
    paged.candidate_total = 11;
    assert!(!poll_snapshot_allowed(2, &paged), "non-first-page snapshot must fail for Flypy");
    assert!(!poll_snapshot_allowed(3, &paged), "non-first-page snapshot must fail for Pinyin");

    let mut expanded = open_bar;
    expanded.candidate_columns = 9;
    assert!(!poll_snapshot_allowed(2, &expanded), "expanded grid snapshot must fail for Flypy");
    assert!(!poll_snapshot_allowed(3, &expanded), "expanded grid snapshot must fail for Pinyin");
}

#[test]
fn menu_action_short_circuits_toggle_simplified_on_version_mismatch_and_keeps_link() {
    let mut p = MockPipe::new(1_000);
    let mut core = ConnState::new();
    core.version_mismatch = true;
    core.config.simplified_output = false;

    let (cfg, keep) = menu_action_conn(&mut core, &mut p, MenuAction::ToggleSimplifiedOutput);
    assert!(cfg.is_none(), "version_mismatch must refuse ToggleSimplifiedOutput");
    assert!(keep, "short-circuit must keep connection alive");
    assert!(p.written.is_empty(), "zero frames may be written on pipe under version_mismatch");
    assert_eq!(core.seq, 0, "seq must not advance on short-circuit");

    let (res, keep2) = menu_action_with_prev_conn(&mut core, &mut p, MenuAction::ToggleSimplifiedOutput);
    assert!(res.is_none() && keep2);
    assert!(p.written.is_empty(), "menu_action_with_prev_conn must also write zero frames");
}

#[test]
fn menu_action_with_prev_captures_pre_toggle_state_for_cold_start_and_rate_limit() {
    let mut p = MockPipe::new(2_000);
    let mut core = ConnState::new();
    // Simulate cold-start Welcome having populated simplified_output = true before sending T_MENU_ACTION.
    core.config = ClientConfig { config_gen: 3, simplified_output: true, ..ClientConfig::default() };

    // 1. Cold-start 1 -> 0 toggle: prev_simplified = Some(true), updated = false.
    let cfg_off = ClientConfig { config_gen: 4, simplified_output: false, ..ClientConfig::default() };
    p.reads.push_back(MockRead::Frame(proto::encode_server(1, &ServerMsg::Config(cfg_off)).unwrap()));
    let (res, keep) = menu_action_with_prev_conn(&mut core, &mut p, MenuAction::ToggleSimplifiedOutput);
    assert!(keep);
    let (prev, got) = res.expect("cold-start toggle succeeded");
    assert_eq!(prev, Some(true), "prev_simplified captured from post-Welcome config");
    assert!(!got.simplified_output);
    assert_eq!(p.written.len(), 1);
    assert!(matches!(
        proto::decode_client(&p.written[0]),
        Some((1, ClientMsg::MenuAction { action })) if action == MenuAction::ToggleSimplifiedOutput as u8
    ));

    // 2. Normal 0 -> 1 toggle: prev_simplified = Some(false), updated = true.
    let cfg_on = ClientConfig { config_gen: 5, simplified_output: true, ..ClientConfig::default() };
    p.reads.push_back(MockRead::Frame(proto::encode_server(2, &ServerMsg::Config(cfg_on)).unwrap()));
    let (res2, keep2) = menu_action_with_prev_conn(&mut core, &mut p, MenuAction::ToggleSimplifiedOutput);
    assert!(keep2);
    let (prev2, got2) = res2.expect("0 -> 1 toggle succeeded");
    assert_eq!(prev2, Some(false));
    assert!(got2.simplified_output);

    // 3. Host <150 ms MENU_WRITE_LAST rate-limited no-op (1 -> 1): prev == Some(got.simplified_output).
    p.reads.push_back(MockRead::Frame(proto::encode_server(3, &ServerMsg::Config(cfg_on)).unwrap()));
    let (res3, keep3) = menu_action_with_prev_conn(&mut core, &mut p, MenuAction::ToggleSimplifiedOutput);
    assert!(keep3);
    let (prev3, got3) = res3.expect("rate-limited Config reply returned");
    assert_eq!(prev3, Some(true));
    assert!(got3.simplified_output);
}

#[test]
fn poll_conn_uses_poll_ms_deadline_without_tripping_breaker() {
    let mut p = MockPipe::new(5_000);
    let mut core = ConnState::new();
    core.composing = true;
    // Frame arrives 1 ms past POLL_MS -> must time out at exact virtual deadline (5_000 + POLL_MS),
    // record seq=1 as late, and never increment `p.timeouts`.
    let late_frame = proto::encode_server(
        1,
        &ServerMsg::Polled(proto::Polled {
            config_gen: 0,
            pending: true,
            pred_pending: false,
            what: PollResult::Snapshot { snap: 1, out: out_pre("我再", true) },
        }),
    )
    .unwrap();
    p.reads.push_back(MockRead::DelayThenFrame { wait_ms: POLL_MS + 1, frame: late_frame });

    assert!(matches!(poll_conn(&mut core, &mut p, 7, 0), Asked::TimedOut));
    assert_eq!(p.now_ms, 5_000 + POLL_MS, "poll deadline must be exactly POLL_MS");
    assert_eq!(p.timeouts, 0, "poll timeout must not trip circuit breaker");

    // Next key drops the late seq=1 frame and returns seq=2.
    let key_frame = proto::encode_server(2, &ServerMsg::Out(out_pre("我再ㄋ", true))).unwrap();
    p.reads.push_back(MockRead::Frame(key_frame));
    let (attempt, close) =
        key_attempt_conn(&mut core, &mut p, 7, Key { kind: 1, ch: 's' as u32, modifiers: 0 }, true, true, &[], false);
    assert!(!close);
    assert!(
        matches!(attempt, KeyAttempt::Done(Reply::Out(ref o)) if o.preedit == w("我再ㄋ")),
        "next key must discard late poll answer and return its own Out"
    );
    assert!(matches!(core.late.judge(1, 3), Seq::Bad), "late seq=1 must be consumed once dropped");
}
