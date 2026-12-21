use bopomola_protocol::{self as proto, ClientConfig, ClientMsg, ServerMsg};
use bopomola_winutil::fs;
use bopomola_winutil::pipeio::{self, Pipe, PIPE_ACCESS, PIPE_FLAGS};
use bopomola_winutil::token::{self, Facts};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, HANDLE};
use windows::Win32::Storage::FileSystem::{CreateFileW, FILE_SHARE_MODE, OPEN_EXISTING};
use windows::Win32::System::Threading::GetCurrentThreadId;

const TIMEOUT: Duration = Duration::from_secs(2);

fn expected_host_exe() -> Option<PathBuf> {
    Some(fs::module_path(None)?.parent()?.join(proto::ids::IDS.host_exe))
}

pub fn server_ok(me: &Facts, h: HANDLE, expected_host: &Path) -> bool {
    pipeio::verify_host_pipe(me, h, expected_host, false)
}

/// Outcome of requesting `T_CLEAR_LEARNING` over the named pipe (WIN-W4 §1.2, F3, F9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClearPipeResult {
    /// Verified host answered `T_CLEARED { ok }`.
    HostAnswered(bool),
    /// Pipe returned `ERROR_FILE_NOT_FOUND` (no resident host running in this session); caller may run locked offline clear.
    HostNotRunning,
    /// Pipe existed but verification, I/O, or protocol failed; caller MUST fail closed (never run offline clear).
    Failed,
}

enum OpenPipeErr {
    NotFound,
    Other,
}

fn open_verified_detailed(me: &Facts, pipe_name: &[u16], expected_host: &Path) -> Result<Pipe, OpenPipeErr> {
    // SAFETY: NUL-terminated pipe name; `SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION`.
    let h = unsafe {
        CreateFileW(PCWSTR(pipe_name.as_ptr()), PIPE_ACCESS, FILE_SHARE_MODE(0), None, OPEN_EXISTING, PIPE_FLAGS, None)
    }
    .map_err(|e| {
        if pipeio::win32(&e) == ERROR_FILE_NOT_FOUND.0 {
            OpenPipeErr::NotFound
        } else {
            OpenPipeErr::Other
        }
    })?;
    let pipe = Pipe::new(h).ok_or(OpenPipeErr::Other)?;
    if !server_ok(me, pipe.handle(), expected_host) {
        return Err(OpenPipeErr::Other);
    }
    Ok(pipe)
}

#[cfg(test)]
fn open_verified(me: &Facts, pipe_name: &[u16], expected_host: &Path) -> Option<Pipe> {
    open_verified_detailed(me, pipe_name, expected_host).ok()
}

fn connect_and_hello_detailed(me: &Facts) -> Result<(Pipe, u64, ClientConfig), OpenPipeErr> {
    let sid = token::sid_string(&me.user).ok_or(OpenPipeErr::Other)?;
    let pipe_name: Vec<u16> = proto::pipe_name(&sid, me.session).encode_utf16().chain([0]).collect();
    let host_exe = expected_host_exe().ok_or(OpenPipeErr::Other)?;
    let pipe = open_verified_detailed(me, &pipe_name, &host_exe)?;
    let deadline = Some(Instant::now() + TIMEOUT);
    // SAFETY: plain query.
    let (pid, tid) = (std::process::id(), unsafe { GetCurrentThreadId() });
    let seq = 1u64;
    let hello =
        proto::encode_client(seq, &ClientMsg::Hello { build_hash: proto::BUILD_HASH, pid, tid, app_id: Vec::new() })
            .ok_or(OpenPipeErr::Other)?;
    pipe.write_all(&hello, deadline).map_err(|_| OpenPipeErr::Other)?;
    let frame = pipe.read_frame(deadline).map_err(|_| OpenPipeErr::Other)?;
    match proto::decode_server(&frame).ok_or(OpenPipeErr::Other)? {
        (s, ServerMsg::Welcome { config, .. }) if s == seq => Ok((pipe, seq, config)),
        _ => Err(OpenPipeErr::Other),
    }
}

pub type BackendStatus = (proto::ActiveBackend, proto::BackendIssue, proto::ThreadStatus);

pub fn host_status(me: &Facts) -> Option<(ClientConfig, Option<BackendStatus>)> {
    let (pipe, seq, cfg) = connect_and_hello_detailed(me).ok()?;
    Some((cfg, backend(&pipe, seq + 1)))
}

fn backend(pipe: &Pipe, seq: u64) -> Option<BackendStatus> {
    let deadline = Some(Instant::now() + TIMEOUT);
    let req = proto::encode_client(seq, &ClientMsg::GetBackend)?;
    pipe.write_all(&req, deadline).ok()?;
    let frame = pipe.read_frame(deadline).ok()?;
    match proto::decode_server(&frame)? {
        (s, ServerMsg::Backend { active, issue, threads }) if s == seq => Some((active, issue, threads)),
        _ => None,
    }
}

/// Sends `T_CLEAR_LEARNING` to the host, distinguishing `ERROR_FILE_NOT_FOUND` (host not running)
/// from verification/protocol failures so offline clear runs ONLY when no resident host exists.
pub fn clear_learning_status(me: &Facts) -> ClearPipeResult {
    let (pipe, mut seq, _) = match connect_and_hello_detailed(me) {
        Ok(v) => v,
        Err(OpenPipeErr::NotFound) => return ClearPipeResult::HostNotRunning,
        Err(OpenPipeErr::Other) => return ClearPipeResult::Failed,
    };
    let deadline = Some(Instant::now() + TIMEOUT);
    seq += 1;
    let Some(req) = proto::encode_client(seq, &ClientMsg::ClearLearning) else {
        return ClearPipeResult::Failed;
    };
    if pipe.write_all(&req, deadline).is_err() {
        return ClearPipeResult::Failed;
    }
    let Ok(frame) = pipe.read_frame(deadline) else {
        return ClearPipeResult::Failed;
    };
    match proto::decode_server(&frame) {
        Some((s, ServerMsg::Cleared { ok })) if s == seq => ClearPipeResult::HostAnswered(ok),
        _ => ClearPipeResult::Failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::{ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, INVALID_HANDLE_VALUE};
    use windows::Win32::Storage::FileSystem::{FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX};
    use windows::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;
    use windows::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};

    /// WIN-W1 §3.1 (W1-02): `server_ok` strictly enforces fail-closed image path, pipe owner SID == current user,
    /// and Medium non-AC non-restricted server token (passing on both Medium desktop and elevated CI/188 runners).
    #[test]
    fn server_ok_rejects_mismatched_server_image() {
        let me = token::process_facts().expect("own token");
        let own_exe = fs::module_path(None).expect("own exe path");
        let bogus_host = PathBuf::from(r"C:\NonExistent\shanjie-host.exe");

        // 1. Image path verification: exact match succeeds, mismatched path fails closed.
        // SAFETY: pseudo handle of current process.
        unsafe {
            let self_proc = GetCurrentProcess();
            assert!(pipeio::image_ok(&own_exe, self_proc), "own image path matches");
            assert!(!pipeio::image_ok(&bogus_host, self_proc), "mismatched image path rejected");
            let want_token_ok = me.integrity == token::MEDIUM_RID && me.app_container.is_none() && !me.restricted;
            assert_eq!(
                pipeio::server_token_ok(&me, self_proc),
                want_token_ok,
                "server_token_ok matches strict Medium non-AC non-restricted rule"
            );
        }

        // 2. End-to-end pipe verification: mismatched server image is ALWAYS rejected.
        let name: Vec<u16> =
            format!(r"\\.\pipe\shanjie-settings-test-srv-{}", std::process::id()).encode_utf16().chain([0]).collect();
        // SAFETY: test pipe owned by `Pipe`.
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
        let mut ov = OVERLAPPED { hEvent: server.event(), ..Default::default() };
        // SAFETY: `ov` stays alive across connect.
        let pending = unsafe { ConnectNamedPipe(server.handle(), Some(&mut ov)) };

        assert!(open_verified(&me, &name, &bogus_host).is_none(), "mismatched server image must be refused");

        if let Err(e) = pending {
            if pipeio::win32(&e) == ERROR_IO_PENDING.0 {
                let mut n = 0u32;
                // SAFETY: `ov` is live.
                let _ = unsafe { GetOverlappedResult(server.handle(), &ov, &mut n, true) };
            } else {
                assert!(pipeio::win32(&e) == ERROR_PIPE_CONNECTED.0);
            }
        }
        drop(server);

        // 3. Matching own image on a fresh pipe instance:
        //    - Plain Medium desktop where pipe owner == user SID -> passes `server_ok`.
        //    - Elevated shell (e.g. CI/188 with HIGH_RID / BUILTIN\Administrators owner) -> STILL fails closed.
        let name2: Vec<u16> = format!(r"\\.\pipe\shanjie-settings-test-srv-ok-{}", std::process::id())
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: test pipe owned by `Pipe`.
        let server2 = unsafe {
            let h = CreateNamedPipeW(
                PCWSTR(name2.as_ptr()),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                1,
                4096,
                4096,
                0,
                None,
            );
            assert!(h != INVALID_HANDLE_VALUE);
            Pipe::new(h).expect("event")
        };
        let mut ov2 = OVERLAPPED { hEvent: server2.event(), ..Default::default() };
        // SAFETY: `ov2` stays alive.
        let _ = unsafe { ConnectNamedPipe(server2.handle(), Some(&mut ov2)) };
        let expect_pass = me.integrity == token::MEDIUM_RID
            && me.app_container.is_none()
            && !me.restricted
            && pipeio::pipe_owner(server2.handle()).as_deref() == Some(me.user.as_slice());
        assert_eq!(
            open_verified(&me, &name2, &own_exe).is_some(),
            expect_pass,
            "server_ok must pass iff Medium non-AC non-restricted user owns the pipe and image matches"
        );
    }
}
