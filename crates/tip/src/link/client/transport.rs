use super::compatibility::{apply_welcome, emit_build_mismatch_diag, token_may_menu_action};
use super::connection::{ConnState, REPLY};
use super::{cache_last_config, idle_tick, Link};
use crate::com::dll;
use crate::input::{appinfo, leftctx, privacy_gate};
use crate::pipeio::{self, Pipe, ERR_BAD_DATA, ERR_TIMEOUT};
use crate::token::{self, Facts};
use bopomola_protocol::{self as proto, ClientMsg, ServerMsg};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::core::{PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, LocalFree, ERROR_FILE_NOT_FOUND, ERROR_PIPE_BUSY, ERROR_SUCCESS, HANDLE, HLOCAL,
};
use windows::Win32::Globalization::{CompareStringOrdinal, CSTR_EQUAL};
use windows::Win32::Security::Authorization::{GetSecurityInfo, SE_KERNEL_OBJECT};
use windows::Win32::Security::{
    OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES, TOKEN_QUERY,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_FLAGS_AND_ATTRIBUTES, FILE_FLAG_OVERLAPPED, FILE_GENERIC_READ, FILE_GENERIC_WRITE,
    FILE_SHARE_MODE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT,
};
use windows::Win32::System::Pipes::{GetNamedPipeServerProcessId, GetNamedPipeServerSessionId};
use windows::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
use windows::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetCurrentProcessId, GetCurrentThreadId,
    InitializeProcThreadAttributeList, OpenProcess, OpenProcessToken, QueryFullProcessImageNameW,
    UpdateProcThreadAttribute, CREATE_BREAKAWAY_FROM_JOB, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT,
    DETACHED_PROCESS, EXTENDED_STARTUPINFO_PRESENT, LPPROC_THREAD_ATTRIBUTE_LIST, NORMAL_PRIORITY_CLASS,
    PROCESS_INFORMATION, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    STARTF_USESTDHANDLES, STARTUPINFOEXW, STARTUPINFOW,
};
use windows::Win32::UI::WindowsAndMessaging::SetTimer;

/// How often the idle check runs (the connection closes between 60 and 75 s idle).
#[cfg(windows)]
const IDLE_TICK_MS: u32 = 15_000;
#[cfg(windows)]
const BREAKER: Duration = Duration::from_secs(10);
#[cfg(windows)]
const COOLDOWN: Duration = Duration::from_secs(60);
const BACKOFF: Duration = Duration::from_secs(10);
/// `FILE_READ_DATA | FILE_WRITE_DATA | SYNCHRONIZE | READ_CONTROL` (§5.5 item 2): exactly what the pipe's DACL grants an
/// AppContainer. `GENERIC_READ`/`GENERIC_WRITE` would ask for more and make every AppContainer look shut out.
pub const PIPE_ACCESS: u32 = 0x0000_0001 | 0x0000_0002 | 0x0010_0000 | 0x0002_0000;
/// §5.5 item 3: the host can identify the client, never act as it.
pub const PIPE_FLAGS: FILE_FLAGS_AND_ATTRIBUTES =
    FILE_FLAGS_AND_ATTRIBUTES(FILE_FLAG_OVERLAPPED.0 | SECURITY_SQOS_PRESENT.0 | SECURITY_IDENTIFICATION.0);
const HOST_EXE: &str = bopomola_protocol::ids::IDS.host_exe;
/// The one fixed argument of the host's command line (§5.2).
const HOST_FLAG: &str = "--resident";

#[cfg(windows)]
pub(super) struct Me {
    facts: Facts,
    /// The pipe name, NUL-terminated.
    pipe: Vec<u16>,
    dir: PathBuf,
    host: PathBuf,
    may_connect: bool,
    may_launch: bool,
    allows_left_context: bool,
    /// Cached once at `Me` init (WIN-W4 §1.3, F8): `false` for the 10 password managers or unavailable image path.
    pub(super) allow_learning_process: bool,
}

#[cfg(windows)]
pub(super) fn me() -> Option<&'static Me> {
    static ME: OnceLock<Option<Me>> = OnceLock::new();
    ME.get_or_init(|| {
        let facts = token::process_facts()?;
        // The host sits beside this DLL (§5.1); a path that is not complete gives no client at all (dll::module_path).
        let dir = dll::module_path()?.parent()?.to_path_buf();
        let sid = token::sid_string(&facts.user)?;
        let pipe = proto::pipe_name(&sid, facts.session).encode_utf16().chain([0]).collect();
        let may_connect = !token::is_service_account(&facts.user) && facts.integrity < token::SYSTEM_RID;
        let may_launch = may_connect
            && facts.integrity == token::MEDIUM_RID
            && facts.app_container.is_none()
            && !facts.elevated
            && !facts.restricted
            && facts.session != 0
            && !token::has_package();
        let allows_left_context = leftctx::token_allows_left_context(
            facts.elevated,
            facts.integrity,
            facts.app_container.is_some(),
            facts.restricted,
        );
        let allow_learning_process = privacy_gate::query_current_process_allows_learning();
        Some(Me {
            host: dir.join(HOST_EXE),
            dir,
            pipe,
            facts,
            may_connect,
            may_launch,
            allows_left_context,
            allow_learning_process,
        })
    })
    .as_ref()
}

/// Whether this process's token permits reading and sending left context (WIN-W5 §1.1, F1, F2).
#[cfg(windows)]
pub fn allows_left_context() -> bool {
    me().is_some_and(|m| m.allows_left_context)
}

/// Whether this process is eligible to connect to the resident host (WIN-W12 S6).
#[cfg(windows)]
pub fn may_connect() -> bool {
    me().is_some_and(|m| m.may_connect)
}

/// Whether this process's token satisfies `S2` (`!app_container && !restricted && integrity >= MEDIUM_RID`).
#[cfg(windows)]
pub fn may_menu_action() -> bool {
    me().is_some_and(|m| token_may_menu_action(m.facts.app_container.is_some(), m.facts.restricted, m.facts.integrity))
}

/// Whether this process is NOT on the 10-entry password manager list (cached once in `Me`, WIN-W4 F8 / WIN-W12 §1.2).
#[cfg(windows)]
pub fn allow_learning_process() -> bool {
    me().is_some_and(|m| m.allow_learning_process)
}

/// Milliseconds since this process first asked (for the process-wide deadlines below, kept in atomics, and for the poll timer of `tip.rs`).
#[cfg(windows)]
pub fn now_ms() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_millis() as u64
}

#[cfg(windows)]
fn later(d: Duration) -> u64 {
    now_ms() + d.as_millis() as u64
}

/// `Refuse { 1 }`: a host of another protocol version; only restarting the app helps (§5.6).
#[cfg(windows)]
static PERMANENT: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
pub(super) static BREAKER_UNTIL: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static COOLDOWN_UNTIL: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
pub(super) static TIMEOUTS: AtomicU32 = AtomicU32::new(0);
/// A connection (with its thread timer and thread-local destructor) has existed in this process.
#[cfg(windows)]
static ATTEMPTED: AtomicBool = AtomicBool::new(false);

/// Every key passes through: the circuit breaker, the permanent pass-through or the `Refuse { 3 }` cool-down (§5.4). The only
/// connection state `OnTestKeyDown` looks at.
#[cfg(windows)]
pub fn blocked() -> bool {
    let now = now_ms();
    PERMANENT.load(Ordering::Acquire)
        || now < BREAKER_UNTIL.load(Ordering::Acquire)
        || now < COOLDOWN_UNTIL.load(Ordering::Acquire)
}

/// The DLL must stay loaded: a thread timer or a thread-local destructor of this DLL may exist.
#[cfg(windows)]
pub fn attempted() -> bool {
    ATTEMPTED.load(Ordering::Acquire)
}

pub(super) fn failed(code: u32) {
    if code == ERR_TIMEOUT {
        if TIMEOUTS.fetch_add(1, Ordering::AcqRel) + 1 >= 2 {
            BREAKER_UNTIL.store(later(BREAKER), Ordering::Release);
            TIMEOUTS.store(0, Ordering::Release);
        }
    } else {
        TIMEOUTS.store(0, Ordering::Release);
    }
}

/// Any answer but the one wanted (§5.6): apply its pass-through rule.
pub(super) fn refused(m: &ServerMsg) {
    TIMEOUTS.store(0, Ordering::Release);
    match m {
        ServerMsg::Refuse { reason: proto::REFUSE_PROTO } => {
            PERMANENT.store(true, Ordering::Release);
        }
        ServerMsg::Refuse { reason: proto::REFUSE_CLIENT } => {
            COOLDOWN_UNTIL.store(later(COOLDOWN), Ordering::Release);
        }
        _ => {}
    }
}

/// Opens the pipe exactly as §5.5 items 2 and 3 say (access and impersonation level). The Win32 code on failure.
#[cfg(windows)]
pub fn open(name: &[u16]) -> Result<Pipe, u32> {
    // SAFETY: `name` is NUL-terminated.
    let h = unsafe {
        CreateFileW(PCWSTR(name.as_ptr()), PIPE_ACCESS, FILE_SHARE_MODE(0), None, OPEN_EXISTING, PIPE_FLAGS, None)
    }
    .map_err(|e| pipeio::win32(&e))?;
    Pipe::new(h).ok_or(ERR_BAD_DATA)
}

#[cfg(windows)]
pub(super) fn handshake(link: &mut Link, pid: u32, tid: u32) -> bool {
    let deadline = Instant::now() + REPLY;
    let hello = ClientMsg::Hello { build_hash: proto::BUILD_HASH, pid, tid, app_id: appinfo::hello_app_id() };
    match link.send(&hello, deadline).and_then(|seq| link.answer(seq, deadline)) {
        Ok(ServerMsg::Welcome { build_hash, config }) => {
            let (cfg, mismatch) = apply_welcome(build_hash, config);
            link.core.version_mismatch = mismatch;
            link.core.config = cfg;
            cache_last_config(cfg);
            if mismatch {
                emit_build_mismatch_diag();
            }
            true
        }
        Ok(m) => {
            refused(&m);
            false
        }
        Err(e) => {
            failed(e);
            false
        }
    }
}

#[cfg(windows)]
pub(super) fn connect(me: &Me) -> Option<Link> {
    connect_inner(me, true)
}

#[cfg(windows)]
pub(super) fn connect_existing(me: &Me) -> Option<Link> {
    connect_inner(me, false)
}

fn connect_inner(me: &Me, allow_launch: bool) -> Option<Link> {
    if !me.may_connect {
        return None;
    }
    let pipe = match open(&me.pipe) {
        Ok(p) => p,
        Err(e) if e == ERROR_FILE_NOT_FOUND.0 => {
            if allow_launch {
                launch(me);
            }
            return None;
        }
        Err(e) if e == ERROR_PIPE_BUSY.0 => return None,
        // ERROR_ACCESS_DENIED for a sandbox the DACL does not let in, among others.
        Err(e) => {
            failed(e);
            return None;
        }
    };
    if !server_ok(me, pipe.handle()) {
        return None;
    }
    let mut link = Link { pipe, core: ConnState::new(), last: Instant::now(), timer: 0 };
    // SAFETY: plain queries.
    let (pid, tid) = unsafe { (GetCurrentProcessId(), GetCurrentThreadId()) };
    if !handshake(&mut link, pid, tid) {
        return None;
    }
    ATTEMPTED.store(true, Ordering::Release);
    // SAFETY: a thread timer; its procedure is guarded and this DLL never unloads once `attempted`.
    link.timer = unsafe { SetTimer(None, 0, IDLE_TICK_MS, Some(idle_tick)) };
    Some(link)
}

/// The pipe's owner SID, from the handle alone.
#[cfg(windows)]
fn pipe_owner(h: HANDLE) -> Option<Vec<u8>> {
    let mut owner = PSID::default();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: valid out pointers; the descriptor is LocalAlloc memory, freed after the SID is copied out of it.
    unsafe {
        if GetSecurityInfo(
            h,
            SE_KERNEL_OBJECT,
            OWNER_SECURITY_INFORMATION,
            Some(&mut owner),
            None,
            None,
            None,
            Some(&mut sd),
        ) != ERROR_SUCCESS
        {
            return None;
        }
        let b = token::sid_bytes(owner);
        let _ = LocalFree(Some(HLOCAL(sd.0)));
        b
    }
}

/// §5.5 item 1: (a) the pipe's owner is this user and the server is in this session (every client, AppContainer included);
/// (b) outside an AppContainer, the server process's token is this user at exactly Medium, not an AppContainer, not restricted; (c)
/// its image is the `shanjie-host.exe` beside this DLL, as a supplement. An AppContainer cannot open the server process, so it gets
/// (a) only: the residual risk §5.5 item 1 accepts.
#[cfg(windows)]
fn server_ok(me: &Me, h: HANDLE) -> bool {
    let mut session = u32::MAX;
    // SAFETY: valid out pointer.
    let same_session = unsafe { GetNamedPipeServerSessionId(h, &mut session) }.is_ok() && session == me.facts.session;
    if !same_session || pipe_owner(h).as_deref() != Some(me.facts.user.as_slice()) {
        return false;
    }
    if me.facts.app_container.is_some() {
        return true;
    }
    let mut pid = 0u32;
    // SAFETY: valid out pointer.
    if unsafe { GetNamedPipeServerProcessId(h, &mut pid) }.is_err() {
        return false;
    }
    // SAFETY: a query-only handle, closed below.
    let Ok(p) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }) else { return false };
    let ok = server_token_ok(me, p) && image_ok(me, p);
    // SAFETY: opened above.
    unsafe {
        let _ = CloseHandle(p);
    }
    ok
}

#[cfg(windows)]
fn server_token_ok(me: &Me, p: HANDLE) -> bool {
    let mut t = HANDLE::default();
    // SAFETY: valid out pointer; the token is closed below.
    if unsafe { OpenProcessToken(p, TOKEN_QUERY, &mut t) }.is_err() {
        return false;
    }
    let f = token::facts(t);
    // SAFETY: opened above.
    unsafe {
        let _ = CloseHandle(t);
    }
    f.is_some_and(|f| {
        f.user == me.facts.user && f.integrity == token::MEDIUM_RID && f.app_container.is_none() && !f.restricted
    })
}

/// Win32 path, compared ordinally without case; a path that cannot be read fails.
#[cfg(windows)]
fn image_ok(me: &Me, p: HANDLE) -> bool {
    let mut buf = vec![0u16; 32_768];
    let mut n = buf.len() as u32;
    // SAFETY: `buf` holds `n` units.
    if unsafe { QueryFullProcessImageNameW(p, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut n) }.is_err() {
        return false;
    }
    let want: Vec<u16> = me.host.as_os_str().encode_wide().collect();
    // SAFETY: two live slices.
    unsafe { CompareStringOrdinal(&buf[..n as usize], &want, true) == CSTR_EQUAL }
}

static LAUNCH: Mutex<Option<Instant>> = Mutex::new(None);

/// The pipe is not there. Starts the host when this process may, without waiting: this key passes through either way. One start at a
/// time per process (`try_lock`), at most one per 10 s.
fn launch(me: &Me) {
    if !me.may_launch {
        return;
    }
    let Ok(mut g) = LAUNCH.try_lock() else {
        return;
    };
    if g.is_some_and(|at| at.elapsed() < BACKOFF) {
        return;
    }
    spawn(me);
    *g = Some(Instant::now());
}

#[cfg(windows)]
fn wide_nul(s: &std::ffi::OsStr) -> Vec<u16> {
    s.encode_wide().chain([0]).collect()
}

/// `SystemRoot=<Windows folder>` and nothing else: no `PATH`, `__COMPAT_LAYER` or `RUST_*` of the host app reaches the host.
#[cfg(windows)]
fn minimal_environment() -> Option<Vec<u16>> {
    let mut dir = vec![0u16; 512];
    // SAFETY: `dir` is a live buffer.
    let n = unsafe { GetSystemWindowsDirectoryW(Some(&mut dir)) } as usize;
    if n == 0 || n >= dir.len() {
        return None;
    }
    let mut env: Vec<u16> = "SystemRoot=".encode_utf16().collect();
    env.extend_from_slice(&dir[..n]);
    env.extend_from_slice(&[0, 0]);
    Some(env)
}

/// `CreateProcessW` of §5.2: the absolute path beside this DLL, a quoted command line with one fixed flag, the install folder
/// as the working directory, the minimal environment, only an inheritable NUL handle as the three standard handles (the handle list
/// lets nothing else through), no window, detached, out of the app's job: a job that refuses breakaway makes this fail, and then the
/// host is not started at all.
fn spawn(me: &Me) {
    let app = wide_nul(me.host.as_os_str());
    let quote = u16::from(b'"');
    let mut cmd: Vec<u16> = std::iter::once(quote)
        .chain(me.host.as_os_str().encode_wide())
        .chain([quote])
        .chain(format!(" {HOST_FLAG}").encode_utf16())
        .chain([0])
        .collect();
    let dir = wide_nul(me.dir.as_os_str());
    let Some(env) = minimal_environment() else { return };
    let nul_name: Vec<u16> = "NUL".encode_utf16().chain([0]).collect();
    let inherit = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: std::ptr::null_mut(),
        bInheritHandle: true.into(),
    };
    // SAFETY: plain calls with live, NUL-terminated buffers; every handle and the attribute list are released before returning.
    unsafe {
        let Ok(nul) = CreateFileW(
            PCWSTR(nul_name.as_ptr()),
            (FILE_GENERIC_READ | FILE_GENERIC_WRITE).0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            Some(&inherit),
            OPEN_EXISTING,
            FILE_FLAGS_AND_ATTRIBUTES(0),
            None,
        ) else {
            return;
        };
        let mut size = 0usize;
        let _ = InitializeProcThreadAttributeList(None, 1, None, &mut size);
        // usize elements: the list is pointer-aligned.
        let mut list_buf = vec![0usize; size.div_ceil(std::mem::size_of::<usize>()).max(1)];
        let list = LPPROC_THREAD_ATTRIBUTE_LIST(list_buf.as_mut_ptr().cast());
        let mut pi = PROCESS_INFORMATION::default();
        let handles = [nul];
        let started = InitializeProcThreadAttributeList(Some(list), 1, None, &mut size).is_ok() && {
            let ok = UpdateProcThreadAttribute(
                list,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                Some(handles.as_ptr().cast()),
                std::mem::size_of_val(&handles),
                None,
                None,
            )
            .is_ok()
                && {
                    let si = STARTUPINFOEXW {
                        StartupInfo: STARTUPINFOW {
                            cb: std::mem::size_of::<STARTUPINFOEXW>() as u32,
                            dwFlags: STARTF_USESTDHANDLES,
                            hStdInput: nul,
                            hStdOutput: nul,
                            hStdError: nul,
                            ..Default::default()
                        },
                        lpAttributeList: list,
                    };
                    let flags = CREATE_NO_WINDOW
                        | DETACHED_PROCESS
                        | CREATE_BREAKAWAY_FROM_JOB
                        | EXTENDED_STARTUPINFO_PRESENT
                        | CREATE_UNICODE_ENVIRONMENT
                        | NORMAL_PRIORITY_CLASS;
                    CreateProcessW(
                        PCWSTR(app.as_ptr()),
                        Some(PWSTR(cmd.as_mut_ptr())),
                        None,
                        None,
                        true,
                        flags,
                        Some(env.as_ptr().cast()),
                        PCWSTR(dir.as_ptr()),
                        &si.StartupInfo,
                        &mut pi,
                    )
                    .is_ok()
                };
            DeleteProcThreadAttributeList(list);
            ok
        };
        let _ = CloseHandle(nul);
        if started {
            let _ = CloseHandle(pi.hThread);
            let _ = CloseHandle(pi.hProcess);
        }
    }
}
