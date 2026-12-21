use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs::{self, disk_dir_is_plain, disk_file_info, CallerSids, OwnedHandle};
use bopomola_winutil::pipeio;
use std::path::{Path, PathBuf};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, ERROR_SHARING_VIOLATION, GENERIC_READ, GENERIC_WRITE, HANDLE,
};
use windows::Win32::Security::{SetKernelObjectSecurity, DACL_SECURITY_INFORMATION, SECURITY_ATTRIBUTES};
use windows::Win32::Storage::FileSystem::{
    CreateDirectoryW, CreateFileW, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_NONE, FILE_SHARE_READ,
    FILE_SHARE_WRITE, OPEN_ALWAYS, READ_CONTROL, WRITE_DAC,
};

pub(crate) struct CacheDir {
    pub path: PathBuf,
    _guards: [OwnedHandle; 3],
}

pub(crate) fn cache_dir() -> Option<CacheDir> {
    let mut path = fs::local_app_data_dir()?;
    let base =
        fs::open_nolink(&path, FILE_READ_ATTRIBUTES.0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, true)?;
    if !disk_dir_is_plain(base.0) {
        return None;
    }
    let sids = CallerSids::current()?;
    let mut pin = |name: &str| {
        path.push(name);
        if let Err(e) = std::fs::create_dir(&path) {
            if e.kind() != std::io::ErrorKind::AlreadyExists {
                return None;
            }
        }
        let h =
            fs::open_nolink(&path, FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0, FILE_SHARE_READ | FILE_SHARE_WRITE, true)?;
        (disk_dir_is_plain(h.0) && sids.owns(&fs::handle_owner_sid(h.0)?)).then_some(h)
    };
    let app = pin(IDS.data_dir)?;
    let cache = pin("cache")?;
    Some(CacheDir { path, _guards: [base, app, cache] })
}

pub const LOCK_FILE_NAME: &str = "host.lock";
pub const LEARNING_SUBDIR: &str = "learning";

/// Process-lifetime exclusive lock on `%LOCALAPPDATA%\<IDS.timing_dir>\host.lock`.
/// Intentionally does not derive `Debug` (R2).
pub struct HostLock {
    handle: HANDLE,
}

// SAFETY: A Win32 file handle is process-wide kernel state, not thread-affine; `CloseHandle` may run on any thread.
unsafe impl Send for HostLock {}

impl Drop for HostLock {
    fn drop(&mut self) {
        if !self.handle.is_invalid() {
            // SAFETY: exclusively owned valid handle opened by `acquire_in_base`.
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

/// Outcome of acquiring the cross-session learning lock.
pub enum LockOutcome {
    /// Exclusive lock acquired; caller owns `HostLock` for process lifetime and may open `learning_dir`.
    Acquired { lock: HostLock, learning_dir: PathBuf },
    /// Another session (or offline clearer) currently holds `host.lock`: run memory-only without touching files.
    AlreadyHeld,
    /// Directory resolution or security verification failed: fail-closed to memory-only mode.
    Failed,
}

pub fn acquire_default() -> LockOutcome {
    let Some(base) = fs::local_app_data_dir() else {
        return LockOutcome::Failed;
    };
    acquire_in_base(&base, IDS.data_dir)
}

/// Parameterized lock acquisition under `local_app_data\<timing_dir_name>\host.lock` (testable on temp dirs).
pub fn acquire_in_base(local_app_data: &Path, timing_dir_name: &str) -> LockOutcome {
    if timing_dir_name.is_empty()
        || timing_dir_name.contains(['\\', '/', ':'])
        || timing_dir_name == "."
        || timing_dir_name == ".."
    {
        return LockOutcome::Failed;
    }
    let Some(sids) = CallerSids::current() else {
        return LockOutcome::Failed;
    };
    let Some(sd) = sids.strict_sd() else {
        return LockOutcome::Failed;
    };

    // Layer 1: verify `<local_app_data>` is a real non-reparse disk directory.
    // Include `FILE_SHARE_DELETE` on Layer 1 (`%LOCALAPPDATA%`, matching `core/src/learn_store.rs`)
    // so we never block unrelated operations on the user's LocalAppData directory; Layer 2 (`<timing_dir>`)
    // remains pinned WITHOUT `FILE_SHARE_DELETE` to prevent junction TOCTOU.
    let Some(_base_guard) = fs::open_nolink(
        local_app_data,
        FILE_READ_ATTRIBUTES.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        true,
    ) else {
        return LockOutcome::Failed;
    };
    if !disk_dir_is_plain(_base_guard.0) {
        return LockOutcome::Failed;
    }

    // Layer 2: create (if absent) and pin `<local_app_data>\<timing_dir_name>` without `FILE_SHARE_DELETE`.
    let timing_dir = local_app_data.join(timing_dir_name);
    let Some(timing_w) = fs::wide_nul(&timing_dir) else {
        return LockOutcome::Failed;
    };
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0 .0,
        bInheritHandle: false.into(),
    };
    // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`.
    if let Err(e) = unsafe { CreateDirectoryW(PCWSTR(timing_w.as_ptr()), Some(&sa)) } {
        if pipeio::win32(&e) != ERROR_ALREADY_EXISTS.0 {
            return LockOutcome::Failed;
        }
    }
    // Pin `<timing_dir>` without `FILE_SHARE_DELETE` so it cannot be swapped for a junction while opening `host.lock`.
    let Some(_dir_guard) =
        fs::open_nolink(&timing_dir, FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0, FILE_SHARE_READ | FILE_SHARE_WRITE, true)
    else {
        return LockOutcome::Failed;
    };
    if !disk_dir_is_plain(_dir_guard.0) {
        return LockOutcome::Failed;
    }
    if fs::handle_owner_sid(_dir_guard.0).as_deref().is_none_or(|o| !sids.owns(o)) {
        return LockOutcome::Failed;
    }

    // Layer 3: acquire exclusive `host.lock` (`share_mode = 0`, `FILE_FLAG_OPEN_REPARSE_POINT`, strict DACL).
    let lock_path = timing_dir.join(LOCK_FILE_NAME);
    let Some(lock_w) = fs::wide_nul(&lock_path) else {
        return LockOutcome::Failed;
    };
    // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`; handle owned by `HostLock` on success.
    let lock_h = match unsafe {
        CreateFileW(
            PCWSTR(lock_w.as_ptr()),
            GENERIC_READ.0 | GENERIC_WRITE.0 | READ_CONTROL.0 | WRITE_DAC.0,
            FILE_SHARE_NONE,
            Some(&sa),
            OPEN_ALWAYS,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_ATTRIBUTE_NORMAL,
            None,
        )
    } {
        Ok(h) => h,
        Err(e) if pipeio::win32(&e) == ERROR_SHARING_VIOLATION.0 => return LockOutcome::AlreadyHeld,
        Err(_) => return LockOutcome::Failed,
    };
    let lock = HostLock { handle: lock_h };
    let Some(lock_info) = disk_file_info(lock.handle) else {
        return LockOutcome::Failed;
    };
    if (lock_info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) != 0
        || (lock_info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0
        || lock_info.nNumberOfLinks != 1
    {
        return LockOutcome::Failed;
    }
    if fs::handle_owner_sid(lock.handle).as_deref().is_none_or(|o| !sids.owns(o)) {
        return LockOutcome::Failed;
    }
    // Harden DACL on the verified open file handle (never `SetSecurityInfo` on a directory).
    // SAFETY: `lock.handle` opened with `WRITE_DAC` and verified regular non-reparse single-link file owned by us.
    if unsafe { SetKernelObjectSecurity(lock.handle, DACL_SECURITY_INFORMATION, sd.0) }.is_err() {
        return LockOutcome::Failed;
    }

    LockOutcome::Acquired { lock, learning_dir: timing_dir.join(LEARNING_SUBDIR) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    const CHILD_LOCK_ENV: &str = "SHANJIE_TEST_LOCK_BASE";
    const CHILD_KNOWN_FOLDER_TEST: &str = "learn_lock::tests::child_known_folder_systemroot_only";
    const CHILD_LOCK_TEST: &str = "learn_lock::tests::child_try_acquire_host_lock";

    fn is_exact_child(name: &str) -> bool {
        let a: Vec<String> = std::env::args().collect();
        a.iter().any(|x| x == "--exact") && a.iter().any(|x| x == name)
    }

    #[test]
    fn child_known_folder_systemroot_only() {
        if !is_exact_child(CHILD_KNOWN_FOLDER_TEST) {
            return;
        }
        // Must succeed even when the ONLY environment variable is `SystemRoot`.
        assert!(std::env::var_os("LOCALAPPDATA").is_none(), "LOCALAPPDATA must be absent in SystemRoot-only child");
        let p = fs::local_app_data_dir().expect("SHGetKnownFolderPath must succeed with SystemRoot-only environment");
        assert!(p.is_absolute() && p.is_dir(), "resolved LocalAppData must be an existing absolute directory");
    }

    /// WIN-W4 §1.1 / §3.1 (F11): `SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_NO_PACKAGE_REDIRECTION, None)`
    /// resolves cleanly in a child process whose ONLY environment variable is `SystemRoot`.
    #[test]
    fn shgetknownfolderpath_works_in_systemroot_only_child() {
        let sys_root =
            std::env::var_os("SystemRoot").or_else(|| std::env::var_os("SYSTEMROOT")).expect("SystemRoot env");
        let out = Command::new(std::env::current_exe().expect("current_exe"))
            .env_clear()
            .env("SystemRoot", sys_root)
            .args(["--exact", CHILD_KNOWN_FOLDER_TEST, "--nocapture"])
            .output()
            .expect("spawn SystemRoot-only child");
        assert!(
            out.status.success(),
            "SystemRoot-only child failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"), "child test must actually execute");
    }

    #[test]
    fn child_try_acquire_host_lock() {
        if !is_exact_child(CHILD_LOCK_TEST) {
            return;
        }
        let base = PathBuf::from(std::env::var_os(CHILD_LOCK_ENV).expect("lock base env"));
        match acquire_in_base(&base, "ShanjieLockTest") {
            LockOutcome::Acquired { .. } => println!("LOCK_RESULT=ACQUIRED"),
            LockOutcome::AlreadyHeld => println!("LOCK_RESULT=HELD"),
            LockOutcome::Failed => println!("LOCK_RESULT=FAILED"),
        }
    }

    /// WIN-W4 §1.1 / §3.1 (F9): two processes racing on `host.lock` — the second process receives `AlreadyHeld`
    /// while the first holds `HostLock`, and succeeds immediately once the first drops `HostLock`.
    #[test]
    fn dual_process_host_lock_enforces_mutual_exclusion() {
        let base = std::env::temp_dir().join(format!("shanjie-host-lock-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("create temp base");

        let lock = match acquire_in_base(&base, "ShanjieLockTest") {
            LockOutcome::Acquired { lock, learning_dir } => {
                assert_eq!(learning_dir, base.join("ShanjieLockTest").join("learning"));
                lock
            }
            _ => panic!("first process must acquire host.lock"),
        };

        // While parent holds `lock`, child process MUST observe `AlreadyHeld`.
        let out1 = Command::new(std::env::current_exe().expect("current_exe"))
            .env(CHILD_LOCK_ENV, &base)
            .args(["--exact", CHILD_LOCK_TEST, "--nocapture"])
            .output()
            .expect("spawn child 1");
        assert!(out1.status.success());
        assert!(
            String::from_utf8_lossy(&out1.stdout).contains("LOCK_RESULT=HELD"),
            "second process must see AlreadyHeld while first holds lock"
        );

        // After parent drops `lock`, next child process MUST acquire cleanly.
        drop(lock);
        let out2 = Command::new(std::env::current_exe().expect("current_exe"))
            .env(CHILD_LOCK_ENV, &base)
            .args(["--exact", CHILD_LOCK_TEST, "--nocapture"])
            .output()
            .expect("spawn child 2");
        assert!(out2.status.success());
        assert!(
            String::from_utf8_lossy(&out2.stdout).contains("LOCK_RESULT=ACQUIRED"),
            "process must acquire after holder drops lock"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    /// WIN-W4 §1.1 (F9): if `<timing_dir>` is a junction/reparse point, `acquire_in_base` fails closed.
    #[test]
    fn acquire_rejects_junction_timing_dir() {
        let base = std::env::temp_dir().join(format!("shanjie-host-lock-junc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let target = base.join("real-target");
        let junc = base.join("ShanjieJunc");
        std::fs::create_dir_all(&target).expect("create target");

        // `cmd /c mklink /J` works without SeCreateSymbolicLinkPrivilege (plain Medium desktop & CI).
        let status = Command::new("cmd")
            .args(["/C", "mklink", "/J", &junc.to_string_lossy(), &target.to_string_lossy()])
            .status()
            .expect("run mklink /J");
        assert!(status.success(), "mklink /J must succeed");

        assert!(
            matches!(acquire_in_base(&base, "ShanjieJunc"), LockOutcome::Failed),
            "junction timing_dir must fail closed"
        );
        assert!(!target.join(LOCK_FILE_NAME).exists(), "must not create host.lock inside junction target");

        let _ = std::fs::remove_dir(&junc);
        let _ = std::fs::remove_dir_all(&base);
    }
}
