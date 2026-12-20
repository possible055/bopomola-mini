//! Thin named-pipe transport wrapping `InputService`.
//!
//! Responsibilities: process self-check, WER exclusion, model loading & `InputService` creation,
//! `RegistryStore` watch registration, named-pipe accept loop, per-client token authorization,
//! frame encode/decode, and resident memory trimming.

use crate::config;
use crate::config::profile::AppIdentity;
use crate::config::shuangpin;
use crate::debug_trace::sysinfo::sample_process_resources;
use crate::debug_trace::DebugTracer;
use crate::learn_lock::{self, LockOutcome};
use crate::service::{self, ConnAuth, InputService, LaunchCallback, ShuangpinLoader};
use crate::startup::{exit, Launch};
use bopomola_config::{RegistryStore, SettingsStore};
use bopomola_engine::api::Assets;
use bopomola_protocol::ids::IDS;
use bopomola_protocol::{self as proto, Accept, ClientMsg, HostSession, ServerMsg};
use bopomola_winutil::fs::{OwnedHandle, OwnedSd};
use bopomola_winutil::guard;
use bopomola_winutil::pipeio::{self, Pipe};
use bopomola_winutil::token::{self, Facts};
use std::collections::BTreeMap;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use windows::core::{GUID, PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
    WAIT_TIMEOUT,
};
use windows::Win32::Security::Authorization::{ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1};
use windows::Win32::Security::{RevertToSelf, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_DUPLICATE, TOKEN_QUERY};
use windows::Win32::Storage::FileSystem::{
    GetFileType, FILE_FLAGS_AND_ATTRIBUTES, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ,
    FILE_TYPE_DISK, PIPE_ACCESS_DUPLEX,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
};
use windows::Win32::System::Environment::{CreateEnvironmentBlock, DestroyEnvironmentBlock};
use windows::Win32::System::ErrorReporting::WerAddExcludedApplication;
use windows::Win32::System::LibraryLoader::{
    GetModuleFileNameW, SetDefaultDllDirectories, LOAD_LIBRARY_SEARCH_SYSTEM32,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, CreateMemoryResourceNotification, LowMemoryResourceNotification, MapViewOfFile,
    PrefetchVirtualMemory, SetProcessWorkingSetSizeEx, UnmapViewOfFile, FILE_MAP_READ, PAGE_READONLY,
    SETPROCESSWORKINGSETSIZEEX_FLAGS, WIN32_MEMORY_RANGE_ENTRY,
};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, GetNamedPipeClientProcessId, ImpersonateNamedPipeClient,
    PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
};
use windows::Win32::System::Threading::{
    CreateProcessW, GetCurrentProcess, GetCurrentThread, OpenProcess, OpenProcessToken, OpenThreadToken,
    ProcessMemoryPriority, ProcessPowerThrottling, QueryFullProcessImageNameW, ResetEvent, SetPriorityClass,
    SetProcessInformation, WaitForSingleObject, INFINITE, MEMORY_PRIORITY_INFORMATION, MEMORY_PRIORITY_NORMAL,
    NORMAL_PRIORITY_CLASS, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION, PROCESS_NAME_WIN32,
    PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
    PROCESS_QUERY_LIMITED_INFORMATION, STARTUPINFOW,
};
use windows::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
use windows::Win32::UI::TextServices::{CLSID_TF_InputProcessorProfiles, ITfInputProcessorProfiles};

const MENU_LAUNCH_MIN_GAP: Duration = Duration::from_secs(2);

const MAX_INSTANCES: u32 = 64;
const WARM_LISTENERS: u32 = 2;
const PER_CLIENT: u32 = 4;
const HELLO: Duration = Duration::from_secs(1);
const WRITE: Duration = Duration::from_secs(1);
const LINGER: Duration = Duration::from_secs(1);
const BUFFER: u32 = 4096;

pub const EXIT_SELF_CHECK: i32 = 2;
pub const EXIT_SETUP: i32 = 3;
pub const EXIT_PIPE: i32 = 4;
pub const EXIT_LOAD: i32 = 5;
pub const EXIT_REVERT: i32 = 7;
pub const EXIT_NOT_ENABLED: i32 = 8;
const LANGID_ZH_TW: u16 = 0x0404;

const IDLE_TRIM_POLL_MS: u32 = 30_000;
const IDLE_TRIM_AFTER_SECS: u64 = 60;
const LOW_MEM_COOLDOWN: Duration = Duration::from_secs(10);

fn sddl(user_sid: &str) -> String {
    format!("D:P(A;;0x12019F;;;{user_sid})(A;;0x120083;;;AC)(A;;0x120083;;;S-1-15-2-2)S:(ML;;NW;;;LW)")
}

fn soon(d: Duration) -> Option<Instant> {
    Some(Instant::now() + d)
}

fn exe_path() -> Option<PathBuf> {
    let mut cap = 512usize;
    loop {
        let mut buf = vec![0u16; cap];
        // SAFETY: `buf` holds `cap` units.
        let n = unsafe { GetModuleFileNameW(None, &mut buf) } as usize;
        if n == 0 {
            return None;
        }
        if n < cap {
            return Some(PathBuf::from(std::ffi::OsString::from_wide(&buf[..n])));
        }
        if cap >= 65536 {
            return None;
        }
        cap *= 2;
    }
}

fn self_check(f: &Facts) -> bool {
    token::is_plain_medium_user(f) && f.session != 0 && !token::is_service_account(&f.user) && !token::has_package()
}

fn profile_enabled() -> bool {
    // SAFETY: plain COM calls with live arguments; `CoUninitialize` pairs successful `CoInitializeEx`.
    unsafe {
        if CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_err() {
            return false;
        }
        let (clsid, profile) = (GUID::from_u128(IDS.clsid), GUID::from_u128(IDS.profile));
        let profiles: windows::core::Result<ITfInputProcessorProfiles> =
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER);
        let answer = profiles
            .and_then(|p| p.IsEnabledLanguageProfile(&clsid, LANGID_ZH_TW, &profile))
            .is_ok_and(|b| b.as_bool());
        CoUninitialize();
        answer
    }
}

fn query_pid_exe_basename(pid: Option<u32>) -> Option<String> {
    let pid = pid.filter(|&p| p != 0)?;
    // SAFETY: query-only process handle, closed below.
    let proc_h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
    let mut buf = vec![0u16; 32_768];
    let mut len = buf.len() as u32;
    // SAFETY: `buf` holds `len` UTF-16 code units.
    let ok =
        unsafe { QueryFullProcessImageNameW(proc_h, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len) }.is_ok();
    // SAFETY: opened above.
    unsafe {
        let _ = CloseHandle(proc_h);
    }
    if !ok || len == 0 || (len as usize) > buf.len() {
        return None;
    }
    crate::startup::extract_exe_basename(&buf[..len as usize])
}

/// Spawns `<host_dir>\<IDS.settings_exe>` with zero inherited handles and a clean environment block.
fn spawn_settings_child(host_dir: &Path, literal_arg: Option<&str>) -> bool {
    let exe = host_dir.join(IDS.settings_exe);
    let app_w: Vec<u16> = exe.as_os_str().encode_wide().chain([0]).collect();
    let dir_w: Vec<u16> = host_dir.as_os_str().encode_wide().chain([0]).collect();
    let mut cmd_w: Option<Vec<u16>> = literal_arg.filter(|a| *a == "--clear-learning").map(|arg| {
        let q = u16::from(b'"');
        std::iter::once(q)
            .chain(exe.as_os_str().encode_wide())
            .chain([q, u16::from(b' ')])
            .chain(arg.encode_utf16())
            .chain([0])
            .collect()
    });

    let mut htok = HANDLE::default();
    // SAFETY: pseudo handle of current process; closed immediately after `CreateEnvironmentBlock`.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &mut htok) }.is_err() {
        return false;
    }
    let mut env_block: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: `htok` has TOKEN_QUERY | TOKEN_DUPLICATE; `bInherit = false`; freed below.
    let env_ok = unsafe { CreateEnvironmentBlock(&mut env_block, Some(htok), false) };
    // SAFETY: opened above.
    unsafe {
        let _ = CloseHandle(htok);
    }
    if env_ok.is_err() || env_block.is_null() {
        return false;
    }

    let si = STARTUPINFOW { cb: std::mem::size_of::<STARTUPINFOW>() as u32, ..Default::default() };
    let mut pi = PROCESS_INFORMATION::default();
    let primary = PROCESS_CREATION_FLAGS(crate::startup::host_settings_launch_flags());
    // SAFETY: pinned app path, optional writable command line, clean user env block, bInheritHandles = false.
    let started = unsafe {
        let cmd_ptr = cmd_w.as_mut().map(|v| PWSTR(v.as_mut_ptr()));
        if CreateProcessW(
            PCWSTR(app_w.as_ptr()),
            cmd_ptr,
            None,
            None,
            false,
            primary,
            Some(env_block),
            PCWSTR(dir_w.as_ptr()),
            &si,
            &mut pi,
        )
        .is_ok()
        {
            true
        } else {
            let last_err = GetLastError().0;
            if let Some(fb) = crate::startup::host_settings_launch_fallback_flags(last_err) {
                pi = PROCESS_INFORMATION::default();
                let cmd_ptr_fb = cmd_w.as_mut().map(|v| PWSTR(v.as_mut_ptr()));
                CreateProcessW(
                    PCWSTR(app_w.as_ptr()),
                    cmd_ptr_fb,
                    None,
                    None,
                    false,
                    PROCESS_CREATION_FLAGS(fb),
                    Some(env_block),
                    PCWSTR(dir_w.as_ptr()),
                    &si,
                    &mut pi,
                )
                .is_ok()
            } else {
                false
            }
        }
    };
    // SAFETY: allocated by `CreateEnvironmentBlock` above.
    unsafe {
        let _ = DestroyEnvironmentBlock(env_block);
    }
    if started {
        // SAFETY: handles returned by `CreateProcessW`.
        unsafe {
            let _ = CloseHandle(pi.hThread);
            let _ = CloseHandle(pi.hProcess);
        }
    }
    started
}

fn normalize_process_priority() {
    // SAFETY: pseudo handle of current process and POD local structs with explicit byte sizes.
    unsafe {
        let h = GetCurrentProcess();
        let _ = SetPriorityClass(h, NORMAL_PRIORITY_CLASS);
        let power = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetProcessInformation(
            h,
            ProcessPowerThrottling,
            (&power as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        );
        let mem_in = MEMORY_PRIORITY_INFORMATION { MemoryPriority: MEMORY_PRIORITY_NORMAL };
        let _ = SetProcessInformation(
            h,
            ProcessMemoryPriority,
            (&mem_in as *const MEMORY_PRIORITY_INFORMATION).cast(),
            std::mem::size_of::<MEMORY_PRIORITY_INFORMATION>() as u32,
        );
    }
}

fn trim_process_working_set() {
    // SAFETY: current-process pseudo handle; `(usize::MAX, usize::MAX)` asks Windows to trim the working set.
    unsafe {
        let _ = SetProcessWorkingSetSizeEx(
            GetCurrentProcess(),
            usize::MAX,
            usize::MAX,
            SETPROCESSWORKINGSETSIZEEX_FLAGS(0),
        );
    }
}

const PREFETCH_MAX_BYTES: u64 = 256 * 1024 * 1024;
const PREFETCH_BASE_FILES: [&str; 6] = [
    r"lexicon\lexicon-core.sjlx",
    r"lm\bigram.sjlm",
    r"lm\classes.sjc",
    r"lm\kn.sjkn",
    r"lm\tinylm.sjtl",
    r"lm\colloquial.sjlm",
];

fn prefetch_models(dir: &Path, profile_mode: u8) {
    let data = dir.join("data");
    let active_tri = if profile_mode == 2 { r"lm\trigram.sjt3" } else { r"lm\trigram-chat.sjt3" };
    for rel in PREFETCH_BASE_FILES.into_iter().chain(std::iter::once(active_tri)) {
        let path = data.join(rel);
        let Ok(f) = std::fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ.0).open(&path) else {
            continue;
        };
        let Ok(meta) = f.metadata() else {
            continue;
        };
        let len64 = meta.len();
        if !meta.is_file() || len64 == 0 || len64 > PREFETCH_MAX_BYTES {
            continue;
        }
        let Ok(len) = usize::try_from(len64) else {
            continue;
        };
        let h = HANDLE(f.as_raw_handle());
        // SAFETY: `h` stays valid for `f`'s lifetime; `view` is unmapped before exit and `map` is closed once.
        unsafe {
            if GetFileType(h) != FILE_TYPE_DISK {
                continue;
            }
            let Ok(map) =
                CreateFileMappingW(h, None, PAGE_READONLY, (len64 >> 32) as u32, len64 as u32, PCWSTR::null())
            else {
                continue;
            };
            let view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, len);
            let _ = CloseHandle(map);
            if view.Value.is_null() {
                continue;
            }
            let entries = [WIN32_MEMORY_RANGE_ENTRY { VirtualAddress: view.Value, NumberOfBytes: len }];
            let _ = PrefetchVirtualMemory(GetCurrentProcess(), &entries, 0);
            let _ = UnmapViewOfFile(view);
        }
    }
}

fn spawn_prefetch_models(dir: PathBuf, profile_mode: u8) {
    let _ = std::thread::Builder::new().name("prefetch".into()).spawn(move || {
        guard::run((), || prefetch_models(&dir, profile_mode));
    });
}

pub fn run(launch: Launch, force_debug_trace: bool) -> ! {
    guard::install_hook();
    let me = token::process_facts().filter(self_check).unwrap_or_else(|| exit(EXIT_SELF_CHECK));
    // SAFETY: plain call with constant flag.
    unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32) }.unwrap_or_else(|_| exit(EXIT_SETUP));
    if launch == Launch::Logon && !profile_enabled() {
        exit(EXIT_NOT_ENABLED);
    }
    let exe = exe_path().unwrap_or_else(|| exit(EXIT_SETUP));
    let exe_name: Vec<u16> = exe.file_name().unwrap_or_else(|| exit(EXIT_SETUP)).encode_wide().chain([0]).collect();
    // SAFETY: NUL-terminated.
    unsafe { WerAddExcludedApplication(PCWSTR(exe_name.as_ptr()), false) }.unwrap_or_else(|_| exit(EXIT_SETUP));
    normalize_process_priority();

    let sid = token::sid_string(&me.user).unwrap_or_else(|| exit(EXIT_SETUP));
    let name = proto::pipe_name(&sid, me.session);
    let dir = exe.parent().map(PathBuf::from).unwrap_or_else(|| exit(EXIT_SETUP));

    let store: Arc<dyn SettingsStore> = Arc::new(RegistryStore::new(IDS.settings_key));
    let initial = store.load();
    let tracer = Arc::new(DebugTracer::new(DebugTracer::default_dir(), force_debug_trace));
    let res_before_load = sample_process_resources();
    let t_assets = Instant::now();
    let assets = Assets::load(&dir, config::asset_mode_of(initial.asset_mode)).unwrap_or_else(|_| exit(EXIT_LOAD));
    let assets_load_us = t_assets.elapsed().as_micros() as u64;

    let (_host_lock, learning_dir) = match learn_lock::acquire_default() {
        LockOutcome::Acquired { lock, learning_dir } => (Some(lock), Some(learning_dir)),
        LockOutcome::AlreadyHeld | LockOutcome::Failed => (None, None),
    };

    let host_dir = dir.clone();
    let launch_last = Arc::new(Mutex::new(None::<Instant>));
    let launch_cb: LaunchCallback = Arc::new(move |arg: Option<&str>| {
        let mut last = launch_last.lock().unwrap_or_else(PoisonError::into_inner);
        if crate::startup::rate_limit_allow(&mut last, Instant::now(), MENU_LAUNCH_MIN_GAP) {
            let _ = spawn_settings_child(&host_dir, arg);
        }
    });
    let sp_loader: ShuangpinLoader = Arc::new(shuangpin::read_custom_scheme);

    let t_svc = Instant::now();
    let service = Arc::new(
        InputService::new_with_tracer(
            assets,
            Arc::clone(&store),
            learning_dir,
            Some(launch_cb),
            Some(sp_loader),
            Arc::clone(&tracer),
        )
        .unwrap_or_else(|_| exit(EXIT_LOAD)),
    );
    let service_init_us = t_svc.elapsed().as_micros() as u64;
    if tracer.is_enabled() {
        tracer.record_startup(assets_load_us, service_init_us, res_before_load, sample_process_resources());
    }

    let active_conns = Arc::new(AtomicU64::new(0));
    if !start(&name, MAX_INSTANCES, me, Arc::clone(&service), Arc::clone(&active_conns)) {
        exit(EXIT_PIPE);
    }

    let svc_watch = Arc::clone(&service);
    let _watch = store.watch(Box::new(move || {
        guard::run((), || svc_watch.on_settings_changed());
    }));

    spawn_resource_sampler(Arc::clone(&tracer), Arc::clone(&active_conns));
    trim_process_working_set();
    spawn_prefetch_models(dir, initial.profile_mode);
    run_memory_trim_loop(&service);
}

fn spawn_resource_sampler(tracer: Arc<DebugTracer>, active_conns: Arc<AtomicU64>) {
    let _ = std::thread::Builder::new().name("bopomola-mini-sampler".into()).spawn(move || loop {
        std::thread::sleep(Duration::from_secs(5));
        if tracer.is_enabled() {
            tracer.record_resource_sample(active_conns.load(Ordering::Relaxed));
        }
    });
}

fn run_memory_trim_loop(service: &InputService) -> ! {
    // SAFETY: returns owned kernel handle on success or error on fallback.
    let low_mem = unsafe { CreateMemoryResourceNotification(LowMemoryResourceNotification) }
        .ok()
        .filter(|h| !h.is_invalid())
        .map(OwnedHandle);
    let mut last_trimmed_activity: Option<u64> = None;

    loop {
        guard::run((), || {
            if let Some(ref handle) = low_mem {
                // SAFETY: valid kernel handle owned for the loop lifetime.
                match unsafe { WaitForSingleObject(handle.0, IDLE_TRIM_POLL_MS) } {
                    WAIT_OBJECT_0 => {
                        let covered = service.activity_seq();
                        let _ = service.trim_memory(true);
                        trim_process_working_set();
                        last_trimmed_activity = Some(covered);
                        std::thread::sleep(LOW_MEM_COOLDOWN);
                    }
                    WAIT_TIMEOUT => idle_trim_tick(service, &mut last_trimmed_activity),
                    _ => std::thread::sleep(Duration::from_millis(u64::from(IDLE_TRIM_POLL_MS))),
                }
            } else {
                std::thread::sleep(Duration::from_millis(u64::from(IDLE_TRIM_POLL_MS)));
                idle_trim_tick(service, &mut last_trimmed_activity);
            }
        });
    }
}

fn idle_trim_tick(service: &InputService, last_trimmed_activity: &mut Option<u64>) {
    let seq = service.activity_seq();
    let last = service.last_activity_secs();
    if service::now_secs().saturating_sub(last) >= IDLE_TRIM_AFTER_SECS
        && *last_trimmed_activity != Some(seq)
        && service.trim_memory(false)
    {
        trim_process_working_set();
        *last_trimmed_activity = Some(seq);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PoolState {
    idle: u32,
    total: u32,
}

impl PoolState {
    fn new_warm(initial: u32) -> Self {
        Self { idle: initial, total: initial }
    }

    fn mark_active(&mut self, was_idle: &mut bool, warm_target: u32, max_instances: u32) -> u32 {
        if *was_idle {
            self.idle = self.idle.saturating_sub(1);
            *was_idle = false;
        }
        let want = warm_target.saturating_sub(self.idle);
        let room = max_instances.saturating_sub(self.total);
        let n = want.min(room);
        self.idle += n;
        self.total += n;
        n
    }

    fn try_recycle(&mut self, is_idle: &mut bool, warm_target: u32) -> bool {
        if self.idle < warm_target {
            self.idle += 1;
            *is_idle = true;
            true
        } else {
            false
        }
    }

    fn drop_instance(&mut self, is_idle: bool) {
        if is_idle {
            self.idle = self.idle.saturating_sub(1);
        }
        self.total = self.total.saturating_sub(1);
    }
}

struct ServerCtx {
    me: Facts,
    service: Arc<InputService>,
    next_conn: AtomicU64,
    active_conns: Arc<AtomicU64>,
    per_client: Mutex<BTreeMap<Who, u32>>,
    pipe_name_w: Vec<u16>,
    sddl_w: Vec<u16>,
    max_instances: u32,
    warm_target: u32,
    pool: Mutex<PoolState>,
}

fn create_pipe(ctx: &ServerCtx, first: bool) -> Option<Pipe> {
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: `ctx.sddl_w` is NUL-terminated; `OwnedSd` frees `sd` via `LocalFree` on drop.
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            PCWSTR(ctx.sddl_w.as_ptr()),
            SDDL_REVISION_1,
            &mut sd,
            None,
        )
    }
    .ok()?;
    let _sd = OwnedSd(sd);
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: false.into(),
    };
    let first_flag = if first { FILE_FLAG_FIRST_PIPE_INSTANCE.0 } else { 0 };
    let open = FILE_FLAGS_AND_ATTRIBUTES(PIPE_ACCESS_DUPLEX.0 | FILE_FLAG_OVERLAPPED.0 | first_flag);
    // SAFETY: NUL-terminated pipe name, live `SECURITY_ATTRIBUTES`.
    let h = unsafe {
        CreateNamedPipeW(
            PCWSTR(ctx.pipe_name_w.as_ptr()),
            open,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            ctx.max_instances,
            BUFFER,
            BUFFER,
            0,
            Some(&sa),
        )
    };
    (h != INVALID_HANDLE_VALUE).then(|| Pipe::new(h)).flatten()
}

fn spawn_listener(ctx: &Arc<ServerCtx>) {
    let Some(pipe) = create_pipe(ctx, false) else {
        let mut p = ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
        p.idle = p.idle.saturating_sub(1);
        p.total = p.total.saturating_sub(1);
        return;
    };
    let c = Arc::clone(ctx);
    if std::thread::Builder::new().spawn(move || instance(pipe, c)).is_err() {
        let mut p = ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
        p.idle = p.idle.saturating_sub(1);
        p.total = p.total.saturating_sub(1);
    }
}

struct InstanceGuard {
    ctx: Arc<ServerCtx>,
    is_idle: bool,
}

impl InstanceGuard {
    fn new_idle(ctx: Arc<ServerCtx>) -> Self {
        Self { ctx, is_idle: true }
    }

    fn mark_active(&mut self) {
        let spawn_count = {
            let mut p = self.ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
            p.mark_active(&mut self.is_idle, self.ctx.warm_target, self.ctx.max_instances)
        };
        for _ in 0..spawn_count {
            spawn_listener(&self.ctx);
        }
    }

    fn try_recycle(&mut self) -> bool {
        let mut p = self.ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
        p.try_recycle(&mut self.is_idle, self.ctx.warm_target)
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        let mut p = self.ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
        p.drop_instance(self.is_idle);
    }
}

pub fn start(
    name: &str,
    max_instances: u32,
    me: Facts,
    service: Arc<InputService>,
    active_conns: Arc<AtomicU64>,
) -> bool {
    if max_instances == 0 {
        return false;
    }
    let Some(sid) = token::sid_string(&me.user) else {
        return false;
    };
    let sddl_w: Vec<u16> = sddl(&sid).encode_utf16().chain([0]).collect();
    let pipe_name_w: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let warm_target = max_instances.min(WARM_LISTENERS);
    let ctx = Arc::new(ServerCtx {
        me,
        service,
        next_conn: AtomicU64::new(1),
        active_conns,
        per_client: Mutex::new(BTreeMap::new()),
        pipe_name_w,
        sddl_w,
        max_instances,
        warm_target,
        pool: Mutex::new(PoolState::new_warm(0)),
    });
    // Create the first pipe synchronously with `FILE_FLAG_FIRST_PIPE_INSTANCE` so `start` returns `false`
    // (`EXIT_PIPE`) immediately if another host is already running.
    let Some(first_pipe) = create_pipe(&ctx, true) else {
        return false;
    };
    // Create all remaining warm pipes BEFORE spawning any listener thread so an early client on `first_pipe`
    // cannot race with the startup loop and overshoot `warm_target`.
    let mut pipes = Vec::with_capacity(warm_target as usize);
    pipes.push(first_pipe);
    for _ in 1..warm_target {
        if let Some(pipe) = create_pipe(&ctx, false) {
            pipes.push(pipe);
        }
    }
    {
        let mut p = ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
        *p = PoolState::new_warm(pipes.len() as u32);
    }
    let mut spawned = 0u32;
    for pipe in pipes {
        let c = Arc::clone(&ctx);
        if std::thread::Builder::new().spawn(move || instance(pipe, c)).is_ok() {
            spawned += 1;
        } else {
            let mut p = ctx.pool.lock().unwrap_or_else(PoisonError::into_inner);
            p.drop_instance(true);
        }
    }
    spawned > 0
}

fn instance(p: Pipe, ctx: Arc<ServerCtx>) {
    let mut inst = InstanceGuard::new_idle(Arc::clone(&ctx));
    loop {
        if !accept(&p) {
            std::thread::sleep(Duration::from_millis(10));
            // SAFETY: the instance's own handle.
            unsafe {
                let _ = DisconnectNamedPipe(p.handle());
            }
            continue;
        }
        inst.mark_active();

        let conn = ctx.next_conn.fetch_add(1, Ordering::Relaxed);
        guard::run((), || serve(&p, conn, &ctx));
        ctx.service.drop_connection(conn);

        // SAFETY: the instance's own handle.
        unsafe {
            let _ = DisconnectNamedPipe(p.handle());
        }

        if !inst.try_recycle() {
            // Close the pipe handle BEFORE `InstanceGuard::drop` decrements `pool.total`,
            // so `pool.total` never under-counts live kernel pipe instances.
            drop(p);
            return;
        }
    }
}

fn accept(p: &Pipe) -> bool {
    let mut ov = OVERLAPPED { hEvent: p.event(), ..Default::default() };
    // SAFETY: `ov` stays alive until the connect completes.
    unsafe {
        let _ = ResetEvent(p.event());
        match ConnectNamedPipe(p.handle(), Some(&mut ov)) {
            Ok(()) => true,
            Err(e) => match pipeio::win32(&e) {
                c if c == ERROR_PIPE_CONNECTED.0 => true,
                c if c == ERROR_IO_PENDING.0 => {
                    let _ = WaitForSingleObject(p.event(), INFINITE);
                    let mut n = 0u32;
                    GetOverlappedResult(p.handle(), &ov, &mut n, false).is_ok()
                }
                _ => false,
            },
        }
    }
}

fn send(p: &Pipe, seq: u64, m: &ServerMsg) -> bool {
    proto::encode_server(seq, m).is_some_and(|f| p.write_all(&f, soon(WRITE)).is_ok())
}

fn last_word(p: &Pipe, seq: u64, m: &ServerMsg) {
    if send(p, seq, m) {
        let mut b = [0u8; 1];
        let _ = p.read_exact(&mut b, soon(LINGER));
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Who {
    AppContainer(Vec<u8>),
    Pid(u32),
}

struct Slot {
    ctx: Arc<ServerCtx>,
    who: Who,
}

impl Slot {
    fn take(ctx: &Arc<ServerCtx>, who: Who) -> Option<Slot> {
        let mut m = ctx.per_client.lock().unwrap_or_else(PoisonError::into_inner);
        let n = m.entry(who.clone()).or_insert(0);
        if *n >= PER_CLIENT {
            return None;
        }
        *n += 1;
        Some(Slot { ctx: Arc::clone(ctx), who })
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut m = self.ctx.per_client.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = m.get_mut(&self.who) {
            *n -= 1;
            if *n == 0 {
                m.remove(&self.who);
            }
        }
    }
}

struct Client {
    who: Who,
    auth: ConnAuth,
}

/// Derives `(exe_basename, may_toggle_app_chat, identity)` from the token gate, OS-queried exe basename,
/// and client-supplied `Hello` identity. Blocked executables and missing basenames never retain toggle rights.
pub(crate) fn resolve_client_app_chat(
    token_may_toggle: bool,
    queried_exe: Option<String>,
    hello_identity: AppIdentity,
) -> (Option<String>, bool, Option<AppIdentity>) {
    let exe_basename =
        if token_may_toggle { queried_exe.filter(|exe| !crate::startup::is_app_chat_blocked(exe)) } else { None };
    let may_toggle_app_chat = exe_basename.is_some();
    let verified_identity = exe_basename.as_deref().map(AppIdentity::from_name).or(Some(hello_identity));
    (exe_basename, may_toggle_app_chat, verified_identity)
}

fn check_client(p: &Pipe, me: &Facts, hello_identity: AppIdentity, hello_app_raw: Option<String>) -> Option<Client> {
    let mut t = HANDLE::default();
    // SAFETY: impersonation lasts only for the token query; token is closed below; failed revert exits process.
    let facts = unsafe {
        let f = if ImpersonateNamedPipeClient(p.handle()).is_ok()
            && OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, true, &mut t).is_ok()
        {
            let f = token::facts(t);
            let _ = CloseHandle(t);
            f
        } else {
            None
        };
        if RevertToSelf().is_err() {
            exit(EXIT_REVERT);
        }
        f
    }?;
    if facts.user != me.user || facts.session != me.session {
        return None;
    }
    let mut raw_pid = 0u32;
    // SAFETY: valid out pointer; failure or 0 yields `None`.
    let pid = unsafe { GetNamedPipeClientProcessId(p.handle(), &mut raw_pid) }
        .ok()
        .and_then(|()| (raw_pid != 0).then_some(raw_pid));
    let who = match &facts.app_container {
        Some(sid) => Who::AppContainer(sid.clone()),
        None => Who::Pid(pid.unwrap_or(0)),
    };
    let plain_medium = token::is_plain_medium_user(&facts);
    let medium_or_higher = token::is_medium_or_higher_non_restricted(&facts);
    let queried_exe = query_pid_exe_basename(pid);
    let debug_app = queried_exe.clone().or(hello_app_raw).map(|name| {
        if crate::startup::is_password_manager_exe(&name) {
            "<password_manager>".to_owned()
        } else {
            name
        }
    });
    let (exe_basename, may_toggle_app_chat, verified_identity) =
        resolve_client_app_chat(plain_medium, if plain_medium { queried_exe } else { None }, hello_identity);
    let auth = ConnAuth {
        may_learn_read: medium_or_higher,
        may_learn_write: plain_medium,
        may_clear_learning: medium_or_higher,
        may_menu_action: medium_or_higher,
        may_toggle_app_chat,
        allow_left_context: plain_medium,
        is_app_container: facts.app_container.is_some(),
        identity: verified_identity,
        exe_basename,
        debug_app,
    };
    Some(Client { who, auth })
}

fn serve(p: &Pipe, conn: u64, ctx: &Arc<ServerCtx>) {
    let Ok(first) = p.read_frame(soon(HELLO)) else { return };
    let mut session = HostSession::default();
    let (seq, app_id) = match session.accept(&first) {
        Accept::Msg(seq, ClientMsg::Hello { app_id, .. }) => (seq, app_id),
        Accept::VersionMismatch(seq) => return last_word(p, seq, &ServerMsg::Refuse { reason: proto::REFUSE_PROTO }),
        _ => return,
    };
    let hello_identity = AppIdentity::from_hello_app_id(&app_id);
    let hello_app_raw = String::from_utf16(&app_id).ok().and_then(|s| bopomola_config::sanitize_app_profile_name(&s));
    drop(app_id);
    let Some(client) = check_client(p, &ctx.me, hello_identity, hello_app_raw) else {
        return last_word(p, seq, &ServerMsg::Refuse { reason: proto::REFUSE_CLIENT });
    };
    let Some(_slot) = Slot::take(ctx, client.who.clone()) else {
        return last_word(p, seq, &ServerMsg::Refuse { reason: proto::REFUSE_LIMIT });
    };
    let welcome =
        ServerMsg::Welcome { build_hash: proto::BUILD_HASH, config: ctx.service.client_config_for(&client.auth) };
    if !send(p, seq, &welcome) {
        return;
    }
    ctx.active_conns.fetch_add(1, Ordering::Relaxed);
    ctx.service.tracer().record_conn(
        "conn_open",
        conn,
        client.auth.debug_app.as_deref(),
        client.auth.is_app_container,
        client.auth.may_learn_write,
    );
    struct ConnDrop<'a>(&'a ServerCtx, u64, &'a ConnAuth);
    impl Drop for ConnDrop<'_> {
        fn drop(&mut self) {
            self.0.active_conns.fetch_sub(1, Ordering::Relaxed);
            self.0.service.tracer().record_conn(
                "conn_close",
                self.1,
                self.2.debug_app.as_deref(),
                self.2.is_app_container,
                self.2.may_learn_write,
            );
        }
    }
    let _conn_drop = ConnDrop(ctx, conn, &client.auth);

    loop {
        let Ok(f) = p.read_frame(None) else { return };
        let Accept::Msg(seq, msg) = session.accept(&f) else { return };
        let expects_reply = !matches!(msg, ClientMsg::Release { .. } | ClientMsg::Reset { .. });
        match ctx.service.handle(conn, msg, &client.auth) {
            Some(reply) => {
                if !send(p, seq, &reply) {
                    return;
                }
            }
            None if expects_reply => return,
            None => {}
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use super::PoolState;

    #[test]
    fn warm_pool_never_overshoots_when_first_listener_accepts_immediately() {
        let warm_target = 2;
        let max_instances = 64;
        // All warm listeners are accounted for before any thread starts accepting.
        let mut pool = PoolState::new_warm(warm_target);
        let mut first_idle = true;
        let mut second_idle = true;

        // First listener accepts immediately -> replenishes exactly 1 warm listener.
        let spawned = pool.mark_active(&mut first_idle, warm_target, max_instances);
        assert_eq!(spawned, 1);
        assert!(!first_idle);
        assert_eq!(pool, PoolState { idle: 2, total: 3 });

        // First listener disconnects while 2 listeners are already idle -> must retire, not recycle.
        assert!(!pool.try_recycle(&mut first_idle, warm_target));
        pool.drop_instance(first_idle);
        assert_eq!(pool, PoolState { idle: 2, total: 2 });

        // Second listener accepts then recycles if one warm slot failed to replenish.
        let spawned2 = pool.mark_active(&mut second_idle, warm_target, max_instances);
        assert_eq!(spawned2, 1);
        // Simulate replenish spawn failure: drop the failed idle reservation.
        pool.drop_instance(true);
        assert_eq!(pool, PoolState { idle: 1, total: 2 });
        assert!(pool.try_recycle(&mut second_idle, warm_target));
        assert!(second_idle);
        assert_eq!(pool, PoolState { idle: 2, total: 2 });
    }

    #[test]
    fn warm_pool_respects_max_instances_cap() {
        let warm_target = 2;
        let max_instances = 2;
        let mut pool = PoolState::new_warm(warm_target);
        let mut a = true;
        let mut b = true;
        assert_eq!(pool.mark_active(&mut a, warm_target, max_instances), 0);
        assert_eq!(pool, PoolState { idle: 1, total: 2 });
        assert_eq!(pool.mark_active(&mut b, warm_target, max_instances), 0);
        assert_eq!(pool, PoolState { idle: 0, total: 2 });
        assert!(pool.try_recycle(&mut a, warm_target));
        assert!(pool.try_recycle(&mut b, warm_target));
        assert_eq!(pool, PoolState { idle: 2, total: 2 });
    }
}
