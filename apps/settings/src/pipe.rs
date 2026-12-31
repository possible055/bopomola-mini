use bopomola_protocol::{self as proto, ClientConfig, ClientMsg, ServerMsg};
use bopomola_winutil::fs;
use bopomola_winutil::pipeio::{self, PIPE_ACCESS, PIPE_FLAGS, Pipe};
use bopomola_winutil::token::{self, Facts};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, HANDLE};
use windows::Win32::Storage::FileSystem::{CreateFileW, FILE_SHARE_MODE, OPEN_EXISTING};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::core::PCWSTR;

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
        if pipeio::win32(&e) == ERROR_FILE_NOT_FOUND.0 { OpenPipeErr::NotFound } else { OpenPipeErr::Other }
    })?;
    let pipe = Pipe::new(h).ok_or(OpenPipeErr::Other)?;
    if !server_ok(me, pipe.handle(), expected_host) {
        return Err(OpenPipeErr::Other);
    }
    Ok(pipe)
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
        proto::encode_client(seq, &ClientMsg::Hello { pid, tid, app_id: Vec::new() }).ok_or(OpenPipeErr::Other)?;
    pipe.write_all(&hello, deadline).map_err(|_| OpenPipeErr::Other)?;
    let frame = pipe.read_frame(deadline).map_err(|_| OpenPipeErr::Other)?;
    match proto::decode_server(&frame).ok_or(OpenPipeErr::Other)? {
        (s, ServerMsg::Welcome { config }) if s == seq => Ok((pipe, seq, config)),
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
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::Storage::FileSystem::PIPE_ACCESS_DUPLEX;
    use windows::Win32::System::Pipes::{
        CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
    };
    use windows::Win32::System::Threading::GetCurrentProcess;

    fn test_server(tag: &str) -> (Vec<u16>, fs::OwnedHandle) {
        let name: Vec<_> =
            format!(r"\\.\pipe\shanjie-settings-test-{tag}-{}", std::process::id()).encode_utf16().chain([0]).collect();
        // SAFETY: the name is NUL-terminated. The client can open a fresh instance before ConnectNamedPipe.
        let handle = unsafe {
            CreateNamedPipeW(
                PCWSTR(name.as_ptr()),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                1,
                4096,
                4096,
                0,
                None,
            )
        };
        assert_ne!(handle, INVALID_HANDLE_VALUE, "test pipe created");
        (name, fs::OwnedHandle(handle))
    }

    #[test]
    fn server_ok_rejects_mismatched_server_image() {
        let me = token::process_facts().expect("own token");
        let own_exe = fs::module_path(None).expect("own exe path");
        let bogus_host = PathBuf::from(r"C:\NonExistent\shanjie-host.exe");
        let someone_else = Facts { user: Vec::new(), ..token::process_facts().expect("own token") };
        let eligible = matches!((me.integrity, &me.app_container, me.restricted), (token::MEDIUM_RID, None, false));

        // SAFETY: pseudo handle of the current process.
        let self_proc = unsafe { GetCurrentProcess() };
        assert!(pipeio::image_ok(&own_exe, self_proc), "own image path matches");
        assert!(!pipeio::image_ok(&bogus_host, self_proc), "mismatched image path rejected");
        assert_eq!(pipeio::server_token_ok(&me, self_proc), eligible, "only unrestricted Medium desktop tokens");
        assert!(!pipeio::server_token_ok(&someone_else, self_proc), "another user's server is refused");

        let (name, _server) = test_server("wrong-image");
        assert!(matches!(open_verified_detailed(&me, &name, &bogus_host), Err(OpenPipeErr::Other)));

        let (name, server) = test_server("own-image");
        let owner = pipeio::pipe_owner(server.0).expect("query the test pipe owner");
        let client = open_verified_detailed(&me, &name, &own_exe);
        assert!(!matches!(client, Err(OpenPipeErr::NotFound)), "the test pipe must exist");
        assert_eq!(client.is_ok(), eligible && owner == me.user, "own image, eligible token and matching owner");
    }
}
