use crate::admission::{AdmissionState, PoolState, Who};
use crate::config;
use crate::config::profile::AppIdentity;
use crate::config::{shuangpin, user_words};
use crate::debug_trace::DebugTracer;
use crate::debug_trace::sysinfo::sample_process_resources;
use crate::learn_lock::{self, LockOutcome};
use crate::service::{self, ConnAuth, InputService, LaunchCallback, UserFiles};
use crate::startup::{Launch, exit};
use bopomola_config::{RegistryStore, SettingsStore};
use bopomola_engine::api::Assets;
use bopomola_engine::engine::{AssetMode, EngineError};
use bopomola_protocol::ids::IDS;
use bopomola_protocol::{self as proto, Accept, ClientMsg, HostSession, ServerMsg};
use bopomola_winutil::fs::{self, OwnedHandle, OwnedSd};
use bopomola_winutil::guard;
use bopomola_winutil::pipeio::{self, Pipe};
use bopomola_winutil::token::{self, Facts};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, GetLastError, HANDLE, INVALID_HANDLE_VALUE, WAIT_FAILED,
    WAIT_OBJECT_0,
};
use windows::Win32::Security::Authorization::{ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1};
use windows::Win32::Security::{PSECURITY_DESCRIPTOR, RevertToSelf, SECURITY_ATTRIBUTES, TOKEN_DUPLICATE, TOKEN_QUERY};
use windows::Win32::Storage::FileSystem::{
    FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_READ, FILE_TYPE_DISK,
    GetFileType, PIPE_ACCESS_DUPLEX,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::Win32::System::Environment::{CreateEnvironmentBlock, DestroyEnvironmentBlock};
use windows::Win32::System::ErrorReporting::WerAddExcludedApplication;
use windows::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
use windows::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, SetDefaultDllDirectories};
use windows::Win32::System::Memory::{
    CreateFileMappingW, CreateMemoryResourceNotification, FILE_MAP_READ, LowMemoryResourceNotification, MapViewOfFile,
    PAGE_READONLY, PrefetchVirtualMemory, SETPROCESSWORKINGSETSIZEEX_FLAGS, SetProcessWorkingSetSizeEx,
    UnmapViewOfFile, WIN32_MEMORY_RANGE_ENTRY,
};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, GetNamedPipeClientProcessId, ImpersonateNamedPipeClient,
    PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT,
};
use windows::Win32::System::Threading::{
    CreateProcessW, GetCurrentProcess, GetCurrentThread, INFINITE, MEMORY_PRIORITY_INFORMATION, MEMORY_PRIORITY_NORMAL,
    NORMAL_PRIORITY_CLASS, OpenProcess, OpenProcessToken, OpenThreadToken, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION,
    PROCESS_NAME_WIN32, PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
    PROCESS_POWER_THROTTLING_STATE, PROCESS_QUERY_LIMITED_INFORMATION, ProcessMemoryPriority, ProcessPowerThrottling,
    QueryFullProcessImageNameW, ResetEvent, STARTUPINFOW, SetPriorityClass, SetProcessInformation,
    WaitForMultipleObjects,
};
use windows::Win32::UI::TextServices::{CLSID_TF_InputProcessorProfiles, ITfInputProcessorProfiles};
use windows::core::{GUID, PCWSTR, PWSTR};

const MENU_LAUNCH_MIN_GAP: Duration = Duration::from_secs(2);

const MAX_INSTANCES: u32 = 64;
const WARM_LISTENERS: u32 = 2;
const PER_CLIENT: u32 = 4;
const MAX_PENDING_HANDSHAKES: u32 = 8;
const PER_PID_PENDING: u32 = 2;
const MAX_LOW_TRUST_CONNS: u32 = 16;
const HELLO: Duration = Duration::from_secs(1);
const WRITE: Duration = Duration::from_secs(1);
const LINGER: Duration = Duration::from_secs(1);
const IDLE_READ: Duration = Duration::from_secs(120);
const BUFFER: u32 = 4096;

pub const EXIT_SELF_CHECK: i32 = 2;
pub const EXIT_SETUP: i32 = 3;
pub const EXIT_PIPE: i32 = 4;
pub const EXIT_LOAD: i32 = 5;
pub const EXIT_REVERT: i32 = 7;
pub const EXIT_NOT_ENABLED: i32 = 8;
const LANGID_ZH_TW: u16 = 0x0404;

const IDLE_TRIM_RETRY_MS: u32 = 30_000;
const IDLE_TRIM_AFTER_MS: u64 = 60_000;
const LOW_MEM_COOLDOWN: Duration = Duration::from_secs(10);
const LOW_MEM_QUIET_SECS: u64 = 5;
const LOW_MEM_RETRY: Duration = Duration::from_secs(1);

fn sddl(user_sid: &str) -> String {
    format!("D:P(A;;0x12019F;;;{user_sid})(A;;0x120083;;;AC)(A;;0x120083;;;S-1-15-2-2)S:(ML;;NW;;;LW)")
}

fn soon(d: Duration) -> Option<Instant> {
    Some(Instant::now() + d)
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
    let result = unsafe {
        SetProcessWorkingSetSizeEx(GetCurrentProcess(), usize::MAX, usize::MAX, SETPROCESSWORKINGSETSIZEEX_FLAGS(0))
    };
    if result.is_err() {
        crate::startup::report_failure(6, "MemoryTrim", "WorkingSetFailed");
    }
}

const PREFETCH_MAX_BYTES: u64 = 256 * 1024 * 1024;
const PREFETCH_BASE_FILES: [&str; 6] = [
    r"lexicon\lexicon-core.sjlx",
    r"lm\bigram.sjlm",
    r"lm\classes.sjc",
    r"lm\kn.sjkn",
    r"lm\tinylm.sjtl",
    r"lm\trigram.sjt3",
];

fn prefetch_models(dir: &Path) {
    let data = dir.join("data");
    for rel in PREFETCH_BASE_FILES {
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

fn spawn_prefetch_models(dir: PathBuf) {
    let _ = std::thread::Builder::new().name("prefetch".into()).spawn(move || {
        guard::run((), || prefetch_models(&dir));
    });
}

fn exit_load(stage: &'static str, error: EngineError) -> ! {
    let kind = match error {
        EngineError::LoadFailed => "LoadFailed",
        EngineError::Internal => "Internal",
    };
    crate::startup::report_failure(EXIT_LOAD as u32, stage, kind);
    exit(EXIT_LOAD)
}

pub fn run(launch: Launch, force_debug_trace: bool) -> ! {
    guard::install_hook();
    let me = token::process_facts().filter(self_check).unwrap_or_else(|| exit(EXIT_SELF_CHECK));
    // SAFETY: plain call with constant flag.
    unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32) }.unwrap_or_else(|_| exit(EXIT_SETUP));
    if launch == Launch::Logon && !profile_enabled() {
        exit(EXIT_NOT_ENABLED);
    }
    let exe = fs::module_path(None).unwrap_or_else(|| exit(EXIT_SETUP));
    let exe_name: Vec<u16> = exe.file_name().unwrap_or_else(|| exit(EXIT_SETUP)).encode_wide().chain([0]).collect();
    // SAFETY: NUL-terminated.
    unsafe { WerAddExcludedApplication(PCWSTR(exe_name.as_ptr()), false) }.unwrap_or_else(|_| exit(EXIT_SETUP));
    normalize_process_priority();

    let sid = token::sid_string(&me.user).unwrap_or_else(|| exit(EXIT_SETUP));
    let name = proto::pipe_name(&sid, me.session);
    let dir = exe.parent().map(PathBuf::from).unwrap_or_else(|| exit(EXIT_SETUP));

    let store: Arc<dyn SettingsStore> = Arc::new(RegistryStore::new(IDS.settings_key));
    let initial = match store.load() {
        Ok(s) => s,
        Err(e) => {
            service::report_store_failure("StartupSettingsLoad", e);
            bopomola_config::Settings::default()
        }
    };
    let active_conns = Arc::new(AtomicU64::new(0));
    let tracer = Arc::new(DebugTracer::new_default(force_debug_trace, Arc::clone(&active_conns)));
    let trace_startup = force_debug_trace || initial.debug_trace;
    let res_before_load = trace_startup.then(sample_process_resources);
    let t_assets = Instant::now();
    let onednn_dll = dir.join("dnnl.dll");
    let cache = if initial.inference_backend == 2 { learn_lock::cache_dir() } else { None };
    let backend =
        config::inference_backend(initial.inference_backend, &onednn_dll, cache.as_ref().map(|d| d.path.as_path()));
    let assets = Assets::load_with_options(
        &dir,
        config::asset_mode_of(initial.asset_mode),
        backend,
        config::rerank_threads(&initial),
    )
    .unwrap_or_else(|e| exit_load("Assets", e));
    drop(cache);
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
    let user_files =
        UserFiles { shuangpin: Box::new(shuangpin::read_custom_scheme), user_words: Box::new(user_words::read) };

    let t_svc = Instant::now();
    let asset_mode = assets.mode();
    let service = Arc::new(
        InputService::new_with_tracer(
            assets,
            Arc::clone(&store),
            initial,
            learning_dir,
            Some(launch_cb),
            Some(user_files),
            Arc::clone(&tracer),
        )
        .unwrap_or_else(|e| exit_load("InputService", e)),
    );
    let service_init_us = t_svc.elapsed().as_micros() as u64;
    if let Some(before) = res_before_load
        && tracer.is_enabled()
    {
        tracer.record_startup(assets_load_us, service_init_us, before, sample_process_resources());
    }

    if !start(&name, &sid, MAX_INSTANCES, me, Arc::clone(&service), Arc::clone(&active_conns)) {
        exit(EXIT_PIPE);
    }

    let svc_watch = Arc::clone(&service);
    let _watch = store.watch(Box::new(move || {
        guard::run((), || svc_watch.on_settings_changed());
    }));

    trim_process_working_set();
    spawn_prefetch_models(dir);
    run_memory_trim_loop(&service, asset_mode);
}

#[derive(Debug, PartialEq, Eq)]
enum IdleAction {
    Wait(u32),
    Park,
    Trim { working_set: bool },
}

fn idle_action(quiet_ms: u64, trimmed: bool, mode: AssetMode) -> IdleAction {
    if trimmed {
        IdleAction::Park
    } else if quiet_ms < IDLE_TRIM_AFTER_MS {
        IdleAction::Wait((IDLE_TRIM_AFTER_MS - quiet_ms) as u32)
    } else {
        IdleAction::Trim { working_set: mode == AssetMode::MemoryFirst }
    }
}

fn run_memory_trim_loop(service: &InputService, mode: AssetMode) -> ! {
    // SAFETY: a successful call transfers ownership of a new notification handle.
    let low_mem = match unsafe { CreateMemoryResourceNotification(LowMemoryResourceNotification) } {
        Ok(handle) => Some(OwnedHandle(handle)),
        Err(_) => {
            crate::startup::report_failure(6, "MemoryTrim", "CreateNotificationFailed");
            None
        }
    };
    let activity = &service.activity;
    let mut handles = Vec::with_capacity(2);
    if let Some(handle) = &low_mem {
        handles.push(handle.0);
    }
    handles.extend(activity.event());
    let mut last_trimmed_activity: Option<u64> = None;
    let mut low_mem_owed = false;

    loop {
        guard::run((), || {
            if low_mem_owed {
                // The notification stays signalled while memory is low, so waiting on it here would spin.
                std::thread::sleep(LOW_MEM_RETRY);
                low_mem_trim_tick(service, &mut low_mem_owed, &mut last_trimmed_activity);
                return;
            }
            let seq = activity.seq();
            let timeout = match idle_action(activity.quiet_ms(), last_trimmed_activity == Some(seq), mode) {
                IdleAction::Wait(ms) => ms,
                IdleAction::Park if activity.event().is_none() => IDLE_TRIM_RETRY_MS,
                IdleAction::Park => {
                    if !activity.arm(seq) {
                        return;
                    }
                    INFINITE
                }
                IdleAction::Trim { working_set } => {
                    if service.trim_memory(false) {
                        if working_set && seq == activity.seq() {
                            trim_process_working_set();
                        }
                        last_trimmed_activity = Some(seq);
                        return;
                    }
                    IDLE_TRIM_RETRY_MS
                }
            };
            if handles.is_empty() {
                std::thread::sleep(Duration::from_millis(u64::from(timeout)));
                return;
            }
            // SAFETY: low_mem and the service own the distinct handles throughout the wait.
            let result = unsafe { WaitForMultipleObjects(&handles, false, timeout) };
            if timeout == INFINITE {
                activity.disarm();
            }
            if result == WAIT_FAILED {
                crate::startup::report_failure(6, "MemoryTrim", "WaitFailed");
                std::thread::sleep(Duration::from_millis(u64::from(IDLE_TRIM_RETRY_MS)));
            } else if result == WAIT_OBJECT_0 && low_mem.is_some() {
                low_mem_trim_tick(service, &mut low_mem_owed, &mut last_trimmed_activity);
            }
        });
    }
}

/// Trims for low memory once the user has stopped typing. Until then the trim stays owed, even if memory recovers.
fn low_mem_trim_tick(service: &InputService, owed: &mut bool, last_trimmed_activity: &mut Option<u64>) {
    *owed = true;
    let seq = service.activity.seq();
    let quiet_secs = service.activity.quiet_secs();
    if quiet_secs <= LOW_MEM_QUIET_SECS || !service.trim_memory(true) {
        return;
    }
    trim_process_working_set();
    *last_trimmed_activity = Some(seq);
    *owed = false;
    std::thread::sleep(LOW_MEM_COOLDOWN);
}

#[test]
fn idle_trim_waits_for_the_deadline_and_parks_after_either_mode() {
    use AssetMode::{MemoryFirst, SpeedFirst};

    assert_eq!(idle_action(17_800, false, SpeedFirst), IdleAction::Wait(42_200));
    assert_eq!(idle_action(59_999, false, MemoryFirst), IdleAction::Wait(1));
    assert_eq!(idle_action(60_000, false, MemoryFirst), IdleAction::Trim { working_set: true });
    assert_eq!(idle_action(60_001, false, SpeedFirst), IdleAction::Trim { working_set: false });
    assert_eq!(idle_action(90_000, true, MemoryFirst), IdleAction::Park);
    assert_eq!(idle_action(10_000, true, SpeedFirst), IdleAction::Park);
}

struct ServerCtx {
    me: Facts,
    service: Arc<InputService>,
    next_conn: AtomicU64,
    active_conns: Arc<AtomicU64>,
    admission: Mutex<AdmissionState>,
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
    sid: &str,
    max_instances: u32,
    me: Facts,
    service: Arc<InputService>,
    active_conns: Arc<AtomicU64>,
) -> bool {
    if max_instances == 0 {
        return false;
    }
    let sddl_w: Vec<u16> = sddl(sid).encode_utf16().chain([0]).collect();
    let pipe_name_w: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let warm_target = max_instances.min(WARM_LISTENERS);
    let ctx = Arc::new(ServerCtx {
        me,
        service,
        next_conn: AtomicU64::new(1),
        active_conns,
        admission: Mutex::new(AdmissionState::default()),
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

fn client_pid(p: &Pipe) -> Option<u32> {
    let mut raw_pid = 0u32;
    // SAFETY: valid out pointer; failure or 0 yields `None`.
    unsafe { GetNamedPipeClientProcessId(p.handle(), &mut raw_pid) }
        .ok()
        .and_then(|()| (raw_pid != 0).then_some(raw_pid))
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
        let pid = client_pid(&p);
        let Some(pending) = PendingGuard::take(&ctx, pid.unwrap_or(0)) else {
            // SAFETY: the instance's own handle.
            unsafe {
                let _ = DisconnectNamedPipe(p.handle());
            }
            continue;
        };
        inst.mark_active();

        let conn = ctx.next_conn.fetch_add(1, Ordering::Relaxed);
        guard::run((), || serve(&p, conn, &ctx, pid, pending));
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
        if ResetEvent(p.event()).is_err() {
            return false;
        }
        match ConnectNamedPipe(p.handle(), Some(&mut ov)) {
            Ok(()) => true,
            Err(e) => match pipeio::win32(&e) {
                c if c == ERROR_PIPE_CONNECTED.0 => true,
                c if c == ERROR_IO_PENDING.0 => {
                    let mut n = 0u32;
                    GetOverlappedResult(p.handle(), &ov, &mut n, true).is_ok()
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

struct PendingGuard {
    ctx: Arc<ServerCtx>,
    pid: u32,
}

impl PendingGuard {
    fn take(ctx: &Arc<ServerCtx>, pid: u32) -> Option<Self> {
        let mut st = ctx.admission.lock().unwrap_or_else(PoisonError::into_inner);
        st.try_take_pending(pid, MAX_PENDING_HANDSHAKES, PER_PID_PENDING).then(|| Self { ctx: Arc::clone(ctx), pid })
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        let mut st = self.ctx.admission.lock().unwrap_or_else(PoisonError::into_inner);
        st.release_pending(self.pid);
    }
}

struct Slot {
    ctx: Arc<ServerCtx>,
    who: Who,
    low_trust: bool,
}

impl Slot {
    fn take(ctx: &Arc<ServerCtx>, who: Who, low_trust: bool) -> Option<Slot> {
        let mut st = ctx.admission.lock().unwrap_or_else(PoisonError::into_inner);
        st.try_take_slot(&who, low_trust, PER_CLIENT, MAX_LOW_TRUST_CONNS).then(|| Slot {
            ctx: Arc::clone(ctx),
            who,
            low_trust,
        })
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut st = self.ctx.admission.lock().unwrap_or_else(PoisonError::into_inner);
        st.release_slot(&self.who, self.low_trust);
    }
}

struct Client {
    allow_completion: bool,
    who: Who,
    low_trust: bool,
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

fn check_client(p: &Pipe, me: &Facts, pid: Option<u32>, hello_identity: AppIdentity) -> Option<Client> {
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
    let who = match &facts.app_container {
        Some(sid) => Who::AppContainer(sid.clone()),
        None => Who::Pid(pid.unwrap_or(0)),
    };
    let plain_medium = token::is_plain_medium_user(&facts);
    let medium_or_higher = token::is_medium_or_higher_non_restricted(&facts);
    let queried_exe = query_pid_exe_basename(pid);
    let password_manager = queried_exe.as_deref().is_some_and(crate::startup::is_password_manager_exe);
    let allow_completion = plain_medium && queried_exe.is_some() && !password_manager;
    let learning = !proto::ids::BENCH_BUILD || std::env::var_os("BOPOMOLA_BENCH_NO_LEARNING").is_none();
    let (exe_basename, may_toggle_app_chat, verified_identity) =
        resolve_client_app_chat(plain_medium, queried_exe, hello_identity);
    let auth = ConnAuth {
        completion: None,
        may_learn_read: learning && medium_or_higher,
        may_learn_write: learning && plain_medium && !password_manager,
        may_clear_learning: medium_or_higher,
        may_menu_action: medium_or_higher,
        may_toggle_app_chat,
        allow_left_context: plain_medium && !password_manager,
        is_app_container: facts.app_container.is_some(),
        identity: verified_identity,
        exe_basename,
    };
    Some(Client { allow_completion, who, low_trust: !medium_or_higher, auth })
}

fn accept_frame(session: &mut HostSession, mut frame: Vec<u8>) -> Accept {
    let accepted = session.accept(&frame);
    frame.fill(0);
    std::hint::black_box(&frame);
    accepted
}

fn serve(p: &Pipe, conn: u64, ctx: &Arc<ServerCtx>, pid: Option<u32>, pending: PendingGuard) {
    let Ok(first) = p.read_frame(soon(HELLO)) else { return };
    let mut session = HostSession::default();
    let (seq, app_id) = match accept_frame(&mut session, first) {
        Accept::Msg(seq, ClientMsg::Hello { app_id, .. }) => (seq, app_id),
        Accept::VersionMismatch(seq) => return last_word(p, seq, &ServerMsg::Refuse { reason: proto::REFUSE_PROTO }),
        _ => return,
    };
    let hello_identity = AppIdentity::from_hello_app_id(&app_id);
    drop(app_id);
    let Some(mut client) = check_client(p, &ctx.me, pid, hello_identity) else {
        return last_word(p, seq, &ServerMsg::Refuse { reason: proto::REFUSE_CLIENT });
    };
    let Some(_slot) = Slot::take(ctx, client.who.clone(), client.low_trust) else {
        return last_word(p, seq, &ServerMsg::Refuse { reason: proto::REFUSE_LIMIT });
    };
    if client.allow_completion {
        client.auth.completion = crate::completion::Completion::create(pid, seq);
    }
    let welcome = ServerMsg::Welcome { config: ctx.service.client_config_for(&client.auth) };
    if !send(p, seq, &welcome) {
        return;
    }
    drop(pending);
    ctx.active_conns.fetch_add(1, Ordering::Relaxed);
    ctx.service.tracer().record_conn("conn_open", conn, client.auth.is_app_container, client.auth.may_learn_write);
    struct ConnDrop<'a>(&'a ServerCtx, u64, &'a ConnAuth);
    impl Drop for ConnDrop<'_> {
        fn drop(&mut self) {
            self.0.active_conns.fetch_sub(1, Ordering::Relaxed);
            self.0.service.tracer().record_conn("conn_close", self.1, self.2.is_app_container, self.2.may_learn_write);
        }
    }
    let _conn_drop = ConnDrop(ctx, conn, &client.auth);

    loop {
        let f = match p.read_frame_counted(soon(IDLE_READ)) {
            Ok(f) => f,
            // Only keep waiting across an idle deadline when the stream sits on a frame boundary
            // and this connection currently owns an open composition.
            Err((code, 0)) if code == pipeio::ERR_TIMEOUT && ctx.service.owns_active_composition(conn) => continue,
            Err(_) => return,
        };
        let Accept::Msg(seq, msg) = accept_frame(&mut session, f) else { return };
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
