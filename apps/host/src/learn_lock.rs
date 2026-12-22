use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs::{self, CallerSids, OwnedHandle};
use bopomola_winutil::pipeio;
use std::path::{Path, PathBuf};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{ERROR_SHARING_VIOLATION, GENERIC_READ, GENERIC_WRITE};
use windows::Win32::Security::{SetKernelObjectSecurity, DACL_SECURITY_INFORMATION, SECURITY_ATTRIBUTES};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_NONE, OPEN_ALWAYS, READ_CONTROL,
    WRITE_DAC,
};

pub(crate) struct CacheDir {
    pub path: PathBuf,
    _guards: [OwnedHandle; 3],
}

pub(crate) fn cache_dir() -> Option<CacheDir> {
    let base_path = fs::local_app_data_dir()?;
    let base = fs::open_plain_base_dir(&base_path)?;
    let sids = CallerSids::current()?;
    let sd = sids.strict_sd()?;
    let (app_path, app) = fs::open_or_create_pinned_subdir(&base_path, IDS.data_dir, &sids, Some(&sd)).ok()??;
    let (cache_path, cache) = fs::open_or_create_pinned_subdir(&app_path, "cache", &sids, Some(&sd)).ok()??;
    Some(CacheDir { path: cache_path, _guards: [base, app, cache] })
}

pub const LOCK_FILE_NAME: &str = "host.lock";
pub const LEARNING_SUBDIR: &str = "learning";

/// Process-lifetime exclusive lock on `%LOCALAPPDATA%\<IDS.timing_dir>\host.lock`.
/// Intentionally does not derive `Debug` (R2).
pub struct HostLock {
    _handle: OwnedHandle,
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
    let Some(sids) = CallerSids::current() else {
        return LockOutcome::Failed;
    };
    let Some(sd) = sids.strict_sd() else {
        return LockOutcome::Failed;
    };
    let Some(_base_guard) = fs::open_plain_base_dir(local_app_data) else {
        return LockOutcome::Failed;
    };
    let Ok(Some((timing_dir, _dir_guard))) =
        fs::open_or_create_pinned_subdir(local_app_data, timing_dir_name, &sids, Some(&sd))
    else {
        return LockOutcome::Failed;
    };
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0 .0,
        bInheritHandle: false.into(),
    };
    let lock_path = timing_dir.join(LOCK_FILE_NAME);
    let Some(lock_w) = fs::wide_nul(&lock_path) else {
        return LockOutcome::Failed;
    };
    // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`; handle owned by `OwnedHandle`.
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
        Ok(h) => OwnedHandle(h),
        Err(e) if pipeio::win32(&e) == ERROR_SHARING_VIOLATION.0 => return LockOutcome::AlreadyHeld,
        Err(_) => return LockOutcome::Failed,
    };
    if !fs::file_is_plain_owned(lock_h.0, &sids) {
        return LockOutcome::Failed;
    }
    // SAFETY: `lock_h.0` opened with `WRITE_DAC` and verified regular non-reparse single-link file owned by us.
    if unsafe { SetKernelObjectSecurity(lock_h.0, DACL_SECURITY_INFORMATION, sd.0) }.is_err() {
        return LockOutcome::Failed;
    }

    LockOutcome::Acquired { lock: HostLock { _handle: lock_h }, learning_dir: timing_dir.join(LEARNING_SUBDIR) }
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
