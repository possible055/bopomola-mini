//! §5.5 item 3 (§5.11 item 10): a test server impersonates a client opened with the production `open`, and the
//! impersonation level it gets is `SecurityIdentification`.
use super::super::open;
use crate::pipeio::{self, Pipe};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{CloseHandle, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, HANDLE, INVALID_HANDLE_VALUE};
use windows::Win32::Security::{
    GetTokenInformation, RevertToSelf, SECURITY_IMPERSONATION_LEVEL, SecurityIdentification, TOKEN_QUERY,
    TokenImpersonationLevel,
};
use windows::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX};
use windows::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, ImpersonateNamedPipeClient, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS,
    PIPE_TYPE_BYTE, PIPE_WAIT,
};
use windows::Win32::System::Threading::{GetCurrentThread, OpenThreadToken};
use windows::core::PCWSTR;

#[test]
fn the_host_can_only_identify_the_client() {
    let name: Vec<u16> =
        format!(r"\\.\pipe\shanjie-test-sqos-{}", std::process::id()).encode_utf16().chain([0]).collect();
    // SAFETY: plain calls; the handles are owned by `Pipe`.
    let server = unsafe {
        let h = CreateNamedPipeW(
            PCWSTR(name.as_ptr()),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            1,
            4096,
            4096,
            0,
            None,
        );
        assert!(h != INVALID_HANDLE_VALUE, "test pipe created");
        Pipe::new(h).expect("event")
    };
    let client_name = name.clone();
    let client = std::thread::spawn(move || {
        let c = open(&client_name).expect("the production open reaches the test pipe");
        c.write_all(&[7], Some(Instant::now() + Duration::from_secs(5))).expect("one byte written");
        let mut done = [0u8; 1];
        let _ = c.read_exact(&mut done, Some(Instant::now() + Duration::from_secs(5)));
    });
    // SAFETY: `ov` stays alive until the connect has completed (a pending one is waited for with bWait = TRUE).
    unsafe {
        let mut ov = OVERLAPPED { hEvent: server.event(), ..Default::default() };
        if let Err(e) = ConnectNamedPipe(server.handle(), Some(&mut ov)) {
            if pipeio::win32(&e) == ERROR_IO_PENDING.0 {
                let mut n = 0u32;
                GetOverlappedResult(server.handle(), &ov, &mut n, true).expect("client connected");
            } else {
                assert!(pipeio::win32(&e) == ERROR_PIPE_CONNECTED.0, "client connected");
            }
        }
    }
    // A pipe server can impersonate only after it has read from the client.
    let mut b = [0u8; 1];
    server.read_exact(&mut b, Some(Instant::now() + Duration::from_secs(5))).expect("byte read");
    let mut level = SECURITY_IMPERSONATION_LEVEL(-1);
    // SAFETY: impersonation is reverted before anything else runs on this thread.
    unsafe {
        ImpersonateNamedPipeClient(server.handle()).expect("impersonate");
        let mut t = HANDLE::default();
        let opened = OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, true, &mut t);
        let mut len = 0u32;
        let read = opened.is_ok()
            && GetTokenInformation(
                t,
                TokenImpersonationLevel,
                Some((&mut level as *mut SECURITY_IMPERSONATION_LEVEL).cast()),
                4,
                &mut len,
            )
            .is_ok();
        if opened.is_ok() {
            let _ = CloseHandle(t);
        }
        RevertToSelf().expect("revert");
        assert!(read, "the impersonation token can be read with OpenAsSelf");
    }
    assert!(level == SecurityIdentification, "the client allows identification only");
    server.write_all(&[1], Some(Instant::now() + Duration::from_secs(5))).expect("release the client");
    client.join().expect("client thread");
}

/// A one-instance test pipe and the server's end of it, connected to a client opened with the production `open`.
fn pair(tag: &str) -> (Pipe, Pipe) {
    let name: Vec<u16> =
        format!(r"\\.\pipe\shanjie-test-{tag}-{}", std::process::id()).encode_utf16().chain([0]).collect();
    // SAFETY: plain calls; the handles are owned by `Pipe`; `ov` stays alive until the connect has completed.
    unsafe {
        let h = CreateNamedPipeW(
            PCWSTR(name.as_ptr()),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            1,
            4096,
            4096,
            0,
            None,
        );
        assert!(h != INVALID_HANDLE_VALUE, "test pipe created");
        let server = Pipe::new(h).expect("event");
        let mut ov = OVERLAPPED { hEvent: server.event(), ..Default::default() };
        let pending = ConnectNamedPipe(server.handle(), Some(&mut ov));
        let client = open(&name).expect("the production open reaches the test pipe");
        if let Err(e) = pending {
            if pipeio::win32(&e) == ERROR_IO_PENDING.0 {
                let mut n = 0u32;
                GetOverlappedResult(server.handle(), &ov, &mut n, true).expect("client connected");
            } else {
                assert!(pipeio::win32(&e) == ERROR_PIPE_CONNECTED.0, "client connected");
            }
        }
        (server, client)
    }
}

fn soon() -> Option<Instant> {
    Some(Instant::now() + Duration::from_secs(5))
}

fn composition(text: &str, pending: bool) -> super::super::Out {
    let preedit: Vec<u16> = text.encode_utf16().collect();
    super::super::Out {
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
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: vec![],
    }
}

static TIMEOUTS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct ResetBreakerGuard;
impl Drop for ResetBreakerGuard {
    fn drop(&mut self) {
        super::super::TIMEOUTS.store(0, std::sync::atomic::Ordering::Release);
        super::super::BREAKER_UNTIL.store(0, std::sync::atomic::Ordering::Release);
    }
}

fn link(pipe: Pipe) -> super::super::Link {
    let mut core = super::super::ConnState::new();
    core.composing = true;
    super::super::Link { pipe, core, last: Instant::now(), timer: 0, wake: None }
}

/// docs/spec/windows-tip.md §5.6: a poll whose answer has not begun to arrive in 40 ms keeps the connection and is not counted by the circuit breaker; its late answer is
/// dropped in front of the next key's answer, whose composition is then the right one.
#[test]
fn a_poll_that_times_out_with_nothing_read_keeps_the_connection_and_its_late_answer_is_dropped() {
    use super::super::{Asked, ClientMsg, Key, PollResult, ServerMsg, proto};
    let _lock = TIMEOUTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = ResetBreakerGuard;
    let (server, client) = pair("late");
    let mut l = link(client);
    let before = super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire);
    let t0 = Instant::now();
    assert!(
        matches!(super::super::poll_on(&mut l, 7, 0), Asked::TimedOut),
        "no answer in time: a timeout, not a failure"
    );
    let took = t0.elapsed();
    // Upper bound guards against regressing to the 2 s normal key timeout; do not assert a tight
    // wall-clock lower bound because Windows WaitForSingleObject rounds on ~15.6 ms timer ticks
    // and `pipeio::wait_ms` truncates fractional milliseconds. Exact `POLL_MS` deadline accounting
    // is verified deterministically in `pending_key_tests::poll_conn_uses_poll_ms_deadline_without_tripping_breaker`.
    assert!(took < Duration::from_millis(1000), "poll timeout should use its short deadline (~40 ms), took {took:?}");
    assert!(
        super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire) == before,
        "the circuit breaker does not count a poll"
    );
    let late = proto::encode_server(
        1,
        &ServerMsg::Polled(proto::Polled {
            config_gen: 0,
            pending: true,
            pred_pending: false,
            what: PollResult::Snapshot { snap: 1, out: composition("我再", true) },
        }),
    )
    .unwrap();
    server.write_all(&late, soon()).expect("late answer written");
    server
        .write_all(&proto::encode_server(2, &ServerMsg::Out(composition("我再ㄋ", true))).unwrap(), soon())
        .expect("key answer written");
    match super::super::call(&mut l, 7, Key { kind: 1, ch: 's' as u32, modifiers: 0 }, true, &[]) {
        Ok((o, true)) => assert!(
            o.preedit == "我再ㄋ".encode_utf16().collect::<Vec<u16>>(),
            "the key's own answer is taken, the late one dropped"
        ),
        _ => panic!("the key after a timed-out poll failed"),
    }
    let seq = l.send(&ClientMsg::Release { ctx: 7 }, Instant::now() + Duration::from_secs(1)).expect("write");
    assert!(seq == 3);
    server.write_all(&late, soon()).expect("written");
    assert!(
        l.answer(seq, Instant::now() + Duration::from_secs(1)).is_err(),
        "an old seq with nothing owed is malformed"
    );
    let (_server2, client2) = pair("late2");
    assert!(
        matches!(link(client2).core.late.judge(1, 2), super::super::Seq::Bad),
        "the record of late answers does not outlive its connection"
    );
}

#[test]
fn a_poll_whose_answer_is_cut_off_part_way_fails_and_the_connection_is_closed() {
    use super::super::{Asked, LINK, PollResult, ServerMsg, proto};
    for cut in [1usize, 4, 26] {
        let (server, client) = pair(&format!("cut{cut}"));
        let f = proto::encode_server(
            1,
            &ServerMsg::Polled(proto::Polled {
                config_gen: 0,
                pending: true,
                pred_pending: false,
                what: PollResult::Running,
            }),
        )
        .unwrap();
        assert!(f.len() == 27);
        server.write_all(&f[..cut], soon()).expect("part of an answer written");
        LINK.with(|cell| *cell.borrow_mut() = Some(link(client)));
        assert!(matches!(super::super::poll(7, 0), Asked::Failed), "{cut} bytes read, then the deadline: a failure");
        assert!(LINK.with(|cell| cell.borrow().is_none()), "the connection is closed");
        assert!(
            matches!(super::super::poll(7, 0), Asked::Idle { pending: false, pred_pending: false }),
            "with no connection a poll asks nothing"
        );
    }
}

#[test]
fn a_poll_reads_polled_and_nothing_else() {
    use super::super::{Asked, PollResult, ServerMsg, proto};
    let (server, client) = pair("types");
    let mut l = link(client);
    for (seq, what) in [
        (1, PollResult::Running),
        (2, PollResult::Idle),
        (3, PollResult::Snapshot { snap: 3, out: composition("我再", true) }),
    ] {
        server
            .write_all(
                &proto::encode_server(
                    seq,
                    &ServerMsg::Polled(proto::Polled { config_gen: 0, pending: true, pred_pending: false, what }),
                )
                .unwrap(),
                soon(),
            )
            .expect("written");
    }
    let mut f = proto::encode_server(4, &ServerMsg::Cleared { ok: false }).unwrap();
    f[6..8].copy_from_slice(&0x86u16.to_le_bytes());
    server.write_all(&f, soon()).expect("written");
    assert!(matches!(super::super::poll_on(&mut l, 7, 0), Asked::Running));
    assert!(matches!(super::super::poll_on(&mut l, 7, 0), Asked::Idle { pending: true, pred_pending: false }));
    assert!(matches!(
        super::super::poll_on(&mut l, 7, 0),
        Asked::Snapshot { snap: 3, pending: true, pred_pending: false, .. }
    ));
    assert!(matches!(super::super::poll_on(&mut l, 7, 3), Asked::Failed), "unknown type 0x86 is malformed");
    assert!(matches!(super::super::poll(7, 0), Asked::Idle { pending: false, pred_pending: false }));
}

/// WIN-W1 §1.2 (W1-05): `config_gen` mismatch on `Out` triggers `T_GET_CONFIG` refresh,
/// and a 40 ms timeout on `T_GET_CONFIG` keeps the connection without tripping the key breaker.
#[test]
fn config_gen_mismatch_refreshes_config_and_timeout_does_not_trip_breaker() {
    use super::super::{ClientConfig, Key, ServerMsg, proto};
    let _lock = TIMEOUTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = ResetBreakerGuard;
    let (server, client) = pair("cfg");
    let mut l = link(client);
    assert!(l.core.config.config_gen == 0 && l.core.config.key_scheme == 1);
    // 1. Key answer (seq 1) announces config_gen=2, followed by Config (seq 2) switching key_scheme to 0.
    let mut out_v2 = composition("你", false);
    out_v2.config_gen = 2;
    let cfg_v2 = ClientConfig { config_gen: 2, key_scheme: 0, ..ClientConfig::default() };
    server.write_all(&proto::encode_server(1, &ServerMsg::Out(out_v2)).unwrap(), soon()).expect("out written");
    server.write_all(&proto::encode_server(2, &ServerMsg::Config(cfg_v2)).unwrap(), soon()).expect("cfg written");
    let Ok((o, keep)) = super::super::call(&mut l, 7, Key { kind: 1, ch: 's' as u32, modifiers: 0 }, true, &[]) else {
        panic!("key call")
    };
    assert!(keep && o.config_gen == 2);
    assert!(l.core.config == cfg_v2 && l.core.config.key_scheme == 0, "ClientConfig updated on config_gen mismatch");

    // 2. Explicit get_config timeout with 0 bytes read keeps connection and leaves TIMEOUTS untouched.
    let before = super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire);
    assert!(super::super::get_config_on(&mut l), "0-byte timeout keeps link alive");
    assert!(
        super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire) == before,
        "circuit breaker not tripped by get_config"
    );
}

/// WIN-W2 §3.1: `client::pick` sends `T_PICK` over the live pipe without reconnecting/retrying on failure.
#[test]
fn pick_sends_t_pick_and_does_not_retry_on_failure() {
    use super::super::{ClientMsg, ServerMsg, proto};
    let _lock = TIMEOUTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct ClearLink;
    impl Drop for ClearLink {
        fn drop(&mut self) {
            super::super::LINK.with(|cell| *cell.borrow_mut() = None);
        }
    }
    let _clear = ClearLink;

    let (server, client) = pair("pick");
    let l = link(client);
    super::super::LINK.with(|cell| *cell.borrow_mut() = Some(l));

    let reply_out = composition("你", false);
    server.write_all(&proto::encode_server(1, &ServerMsg::Out(reply_out)).unwrap(), soon()).expect("out written");
    assert!(!super::super::allow_learning_process(), "the test process has no TIP DLL identity");
    match super::super::pick(7, 2, true) {
        Some(o) => assert!(o.ran && o.preedit == "你".encode_utf16().collect::<Vec<u16>>()),
        None => panic!("pick did not return Out"),
    }
    let req_frame = server.read_frame(soon()).expect("server reads T_PICK request");
    assert!(matches!(
        proto::decode_client(&req_frame),
        Some((1, ClientMsg::Pick { ctx: 7, shown_snap: 0, index: 2, allow_learning: false }))
    ));
    server
        .write_all(&proto::encode_server(2, &ServerMsg::Out(composition("你", false))).unwrap(), soon())
        .expect("out written");
    let out = super::super::set_ascii(7, true, true).expect("set_ascii returns Out");
    assert!(out.ran && out.preedit == "你".encode_utf16().collect::<Vec<u16>>());
    let req_frame = server.read_frame(soon()).expect("server reads T_SET_ASCII request");
    assert!(matches!(
        proto::decode_client(&req_frame),
        Some((2, ClientMsg::SetAscii { ctx: 7, on: true, allow_learning: false }))
    ));

    // Broken pipe: `client::pick` returns `None`, drops the dead link, and NEVER retries/reconnects.
    drop(server);
    assert!(super::super::pick(7, 0, false).is_none());
    assert!(super::super::LINK.with(|cell| cell.borrow().is_none()), "failed pick clears LINK without retrying");
}

#[test]
fn menu_action_updates_config_and_zero_byte_timeout_preserves_link() {
    use bopomola_protocol::{self as proto, ClientConfig, ClientMsg, MenuAction, ServerMsg};
    let _lock = TIMEOUTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = ResetBreakerGuard;
    let (server, client) = pair("menu-action");
    let soon = || Some(Instant::now() + Duration::from_secs(5));
    let mut l = link(client);

    // 1. Normal reply updates `l.core.config` and keeps the link.
    let updated = ClientConfig {
        config_gen: 12,
        prediction: false,
        rerank: false,
        app_chat_state: proto::APP_CHAT_CHAT,
        ..ClientConfig::default()
    };
    server
        .write_all(&proto::encode_server(1, &ServerMsg::Config(updated)).unwrap(), soon())
        .expect("config reply written");
    let (ok, keep) = super::super::menu_action_on(&mut l, MenuAction::TogglePrediction);
    assert!(ok.is_some() && keep, "normal Config reply succeeds and keeps link");
    assert_eq!(l.core.config.config_gen, 12);
    assert!(!l.core.config.prediction && !l.core.config.rerank);
    assert_eq!(l.core.config.app_chat_state, proto::APP_CHAT_CHAT);

    let req_frame = server.read_frame(soon()).expect("server reads T_MENU_ACTION request");
    assert!(matches!(
        proto::decode_client(&req_frame),
        Some((1, ClientMsg::MenuAction { action: MenuAction::TogglePrediction }))
    ));

    // 2. 0-byte timeout (server does not answer within REPLY_MS): returns (None, true) and does NOT trip TIMEOUTS breaker.
    let before_timeouts = super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Relaxed);
    let (ok2, keep2) = super::super::menu_action_on(&mut l, MenuAction::OpenSettings);
    assert!(ok2.is_none() && keep2, "0-byte timeout must preserve link");
    assert_eq!(
        super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Relaxed),
        before_timeouts,
        "menu_action timeout must never increment key-path TIMEOUTS breaker"
    );
}

struct ClearWinLink;
impl Drop for ClearWinLink {
    fn drop(&mut self) {
        super::super::LINK.with(|cell| *cell.borrow_mut() = None);
    }
}

fn enter_pending_key_on_link(l: &mut super::super::Link, seq_ctx: u64, ch: char) -> super::super::Reply {
    let (core, mut port) = super::super::WinPort::for_link(l);
    let (attempt, close) = super::super::key_attempt_conn(
        core,
        &mut port,
        seq_ctx,
        super::super::Key { kind: 1, ch: ch as u32, modifiers: 0 },
        true,
        true,
        false,
        &[],
        false,
    );
    assert!(!close, "composing 0-byte timeout must keep pipe open");
    match attempt {
        super::super::KeyAttempt::Done(r) => r,
        super::super::KeyAttempt::RetryReconnect => panic!("composing key never reconnects"),
    }
}

#[test]
fn win_peek_named_pipe_partial_vs_full_frame() {
    use super::super::{ClientPort, PeekFrameStatus, ServerMsg, proto};
    let (server, client) = pair("win-peek");
    let mut l = link(client);
    let frame = proto::encode_server(1, &ServerMsg::Out(composition("你好", false))).unwrap();
    // 1. 0 bytes -> Waiting.
    assert_eq!(super::super::WinPort::for_link(&mut l).1.peek_pipe().unwrap(), PeekFrameStatus::Waiting);
    // 2. Partial 2-byte header -> Waiting.
    server.write_all(&frame[..2], soon()).expect("write 2 bytes");
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(super::super::WinPort::for_link(&mut l).1.peek_pipe().unwrap(), PeekFrameStatus::Waiting);
    // 3. Half-frame (4-byte length + partial body) -> Waiting.
    server.write_all(&frame[2..10], soon()).expect("write up to 10 bytes");
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(super::super::WinPort::for_link(&mut l).1.peek_pipe().unwrap(), PeekFrameStatus::Waiting);
    // 4. Remainder arrives -> Ready(frame.len()).
    server.write_all(&frame[10..], soon()).expect("write remainder");
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(super::super::WinPort::for_link(&mut l).1.peek_pipe().unwrap(), PeekFrameStatus::Ready(frame.len()));
    // Drain frame, then send invalid length header -> Broken.
    let _ = l.pipe.read_frame(soon()).expect("drain");
    server.write_all(&[1, 0, 0, 0], soon()).expect("write invalid len");
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(super::super::WinPort::for_link(&mut l).1.peek_pipe().unwrap(), PeekFrameStatus::Broken);
}

/// Real named-pipe end-to-end smoke test: verifies overlapped 0-byte timeout cancellation,
/// `PeekNamedPipe` waiting/ready transitions, and `reap_pending_key` recovery on Windows.
#[test]
fn win_pending_key_timeout_and_reap_over_named_pipe() {
    use super::super::{LINK, PeekPending, ReapResult, Reply, ServerMsg, proto};
    let _lock = TIMEOUTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = ResetBreakerGuard;
    let _clear = ClearWinLink;
    let (server, client) = pair("win-reap-smoke");
    let mut l = link(client);
    assert!(matches!(enter_pending_key_on_link(&mut l, 7, 'a'), Reply::Pending));
    assert_eq!(
        super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire),
        0,
        "PendingKey entry does not touch TIMEOUTS"
    );
    LINK.with(|cell| *cell.borrow_mut() = Some(l));
    assert!(super::super::has_pending_key());
    assert_eq!(super::super::peek_pending_key(), PeekPending::Waiting);
    assert!(matches!(super::super::reap_pending_key(None), ReapResult::StillPending));

    let delayed = proto::encode_server(1, &ServerMsg::Out(composition("他ㄗ", true))).unwrap();
    server.write_all(&delayed, soon()).expect("delayed out written");
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(super::super::peek_pending_key(), PeekPending::Ready);
    match super::super::reap_pending_key(None) {
        ReapResult::Out(o) => assert_eq!(o.preedit, "他ㄗ".encode_utf16().collect::<Vec<u16>>()),
        _ => panic!("expected ReapResult::Out"),
    }
    assert!(!super::super::has_pending_key());
    assert_eq!(super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire), 0);
    assert!(LINK.with(|cell| cell.borrow().is_some()), "pipe remains open after reap");
}

#[test]
fn win_handshake_preserves_timeouts_while_server_out_resets_it() {
    use super::super::{ClientConfig, Key, ServerMsg, proto};
    let _lock = TIMEOUTS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = ResetBreakerGuard;
    let (server, client) = pair("win-timeouts-handshake");
    let mut l = link(client);
    super::super::TIMEOUTS.store(1, std::sync::atomic::Ordering::Release);
    server
        .write_all(&proto::encode_server(1, &ServerMsg::Welcome { config: ClientConfig::default() }).unwrap(), soon())
        .expect("welcome");
    assert!(super::super::handshake(&mut l, 100, 200));
    assert_eq!(
        super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire),
        1,
        "Welcome handshake must preserve TIMEOUTS"
    );
    server.write_all(&proto::encode_server(2, &ServerMsg::Out(composition("你", true))).unwrap(), soon()).expect("out");
    assert!(super::super::call(&mut l, 7, Key { kind: 1, ch: 's' as u32, modifiers: 0 }, true, &[]).is_ok());
    assert_eq!(
        super::super::TIMEOUTS.load(std::sync::atomic::Ordering::Acquire),
        0,
        "ServerMsg::Out must reset TIMEOUTS to 0"
    );
}
