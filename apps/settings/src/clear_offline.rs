use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs::{self, CallerSids, OwnedHandle};
use std::path::Path;
use windows::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE};
use windows::Win32::Security::SECURITY_ATTRIBUTES;
use windows::Win32::Storage::FileSystem::{
    CreateFileW, DELETE, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_NONE, OPEN_ALWAYS,
    READ_CONTROL,
};
use windows::core::PCWSTR;

const LOCK_FILE_NAME: &str = "host.lock";
const LEARNING_SUBDIR: &str = "learning";
const LEARNING_FILES: [&str; 4] = ["learning.tsv", "learning.tsv.tmp", "learning.tsv.corrupt", "learning.tsv.prev"];

/// Clears `%LOCALAPPDATA%\<IDS.timing_dir>\learning` offline using pure Win32 safe handle checks and `host.lock`.
/// Returns `Some(())` on clean clear (or when directories do not exist), `None` on any lock contention or security check failure.
pub fn clear() -> Option<()> {
    let base = fs::local_app_data_dir()?;
    clear_in_base(&base, IDS.data_dir)
}

/// Parameterized offline clear under `local_app_data\<timing_dir_name>\learning` (unit-testable on temp dirs).
fn clear_in_base(local_app_data: &Path, timing_dir_name: &str) -> Option<()> {
    let sids = CallerSids::current()?;
    let _base_guard = fs::open_plain_base_dir(local_app_data)?;
    let (timing_dir, _timing_guard) =
        match fs::open_or_create_pinned_subdir(local_app_data, timing_dir_name, &sids, None) {
            Ok(Some(v)) => v,
            Ok(None) => return Some(()),
            Err(_) => return None,
        };
    let (learning_dir, _learning_guard) =
        match fs::open_or_create_pinned_subdir(&timing_dir, LEARNING_SUBDIR, &sids, None) {
            Ok(Some(v)) => v,
            Ok(None) => return Some(()),
            Err(_) => return None,
        };

    // Any open error (including `ERROR_SHARING_VIOLATION`) fails closed so another session's host is never raced.
    let sd = sids.strict_sd()?;
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0.0,
        bInheritHandle: false.into(),
    };
    let lock_path = timing_dir.join(LOCK_FILE_NAME);
    let lock_w = fs::wide_nul(&lock_path)?;
    // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`; closed by `OwnedHandle`.
    let lock_h = OwnedHandle(
        unsafe {
            CreateFileW(
                PCWSTR(lock_w.as_ptr()),
                GENERIC_READ.0 | GENERIC_WRITE.0 | READ_CONTROL.0 | DELETE.0,
                FILE_SHARE_NONE,
                Some(&sa),
                OPEN_ALWAYS,
                FILE_FLAG_OPEN_REPARSE_POINT | FILE_ATTRIBUTE_NORMAL,
                None,
            )
        }
        .ok()?,
    );
    if !fs::file_is_plain_owned(lock_h.0, &sids) {
        return None;
    }

    let mut all_ok = true;
    for name in LEARNING_FILES {
        if !fs::delete_checked_file(&learning_dir, name, &sids) {
            all_ok = false;
        }
    }

    let _ = fs::mark_delete(lock_h.0);
    drop(lock_h);

    all_ok.then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    fn temp_base(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("shanjie-settings-offline-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp base");
        p
    }

    /// WIN-W4 §3.1 (a): missing `<timing_dir>` or missing `learning` returns `Ok(true)` and creates NO directory or `host.lock`.
    #[test]
    fn offline_clear_missing_dirs_returns_ok_and_creates_nothing() {
        let base = temp_base("missing");
        let timing = base.join("ShanjieTest");
        assert_eq!(clear_in_base(&base, "ShanjieTest"), Some(()));
        assert!(!timing.exists(), "must not create timing dir when absent");

        // Create `<timing_dir>` without `learning`: still returns Ok(true) and must NOT create `learning` or `host.lock`!
        std::fs::create_dir_all(&timing).expect("create timing dir");
        assert_eq!(clear_in_base(&base, "ShanjieTest"), Some(()));
        assert!(!timing.join(LEARNING_SUBDIR).exists(), "must not create learning dir when absent");
        assert!(!timing.join(LOCK_FILE_NAME).exists(), "must not create host.lock when learning dir absent");

        let _ = std::fs::remove_dir_all(&base);
    }

    /// WIN-W4 §3.1 (b): unlocked `learning` directory deletes the learning files cleanly and leaves unrelated files untouched.
    #[test]
    fn offline_clear_unlocked_deletes_only_learning_files() {
        let base = temp_base("unlocked");
        let timing = base.join("ShanjieTest");
        let learning = timing.join(LEARNING_SUBDIR);
        std::fs::create_dir_all(&learning).expect("create learning dir");

        for name in LEARNING_FILES {
            std::fs::write(learning.join(name), b"#shanjie-learning v1\n").expect("write learning file");
        }
        let unrelated = learning.join("keep-me.txt");
        std::fs::write(&unrelated, b"untouched").expect("write unrelated file");

        assert_eq!(clear_in_base(&base, "ShanjieTest"), Some(()));
        for name in LEARNING_FILES {
            assert!(!learning.join(name).exists(), "{name} must be deleted");
        }
        assert!(unrelated.exists(), "non-whitelisted file must remain untouched");
        assert!(!timing.join(LOCK_FILE_NAME).exists(), "empty host.lock cleaned up after unlock");

        let _ = std::fs::remove_dir_all(&base);
    }

    /// WIN-W4 §3.1 (c): when `host.lock` is held (`share_mode = 0`), offline clear fails closed and leaves `learning.tsv` intact.
    #[test]
    fn offline_clear_fails_closed_when_host_lock_is_held() {
        let base = temp_base("locked");
        let timing = base.join("ShanjieTest");
        let learning = timing.join(LEARNING_SUBDIR);
        std::fs::create_dir_all(&learning).expect("create learning dir");
        let tsv = learning.join("learning.tsv");
        std::fs::write(&tsv, b"#shanjie-learning v1\n").expect("write learning.tsv");

        // Hold `host.lock` exclusively (`share_mode = 0`), simulating a host in another logon session.
        let lock_w = fs::wide_nul(timing.join(LOCK_FILE_NAME)).expect("wide lock path");
        // SAFETY: test lock handle closed below.
        let held = OwnedHandle(
            unsafe {
                CreateFileW(
                    PCWSTR(lock_w.as_ptr()),
                    GENERIC_READ.0 | GENERIC_WRITE.0,
                    FILE_SHARE_NONE,
                    None,
                    OPEN_ALWAYS,
                    FILE_FLAG_OPEN_REPARSE_POINT | FILE_ATTRIBUTE_NORMAL,
                    None,
                )
            }
            .expect("hold host.lock"),
        );

        assert_eq!(clear_in_base(&base, "ShanjieTest"), None, "held host.lock must fail closed");
        assert!(tsv.exists(), "learning.tsv must remain untouched while host.lock is held");

        drop(held);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// WIN-W4 §3.1 (d): when `<timing_dir>` or `learning` is a junction/reparse point, fails closed and leaves target files intact.
    #[test]
    fn offline_clear_rejects_junction_directories_and_spares_targets() {
        let base = temp_base("junction");
        let target = base.join("real-target");
        std::fs::create_dir_all(&target).expect("create target");
        let victim = target.join("learning.tsv");
        std::fs::write(&victim, b"precious").expect("write target file");

        // Case 1: `learning` itself is a junction pointing to `real-target`.
        let timing = base.join("ShanjieJuncLearn");
        std::fs::create_dir_all(&timing).expect("create timing");
        let junc_learn = timing.join(LEARNING_SUBDIR);
        let st1 = Command::new("cmd")
            .args(["/C", "mklink", "/J", &junc_learn.to_string_lossy(), &target.to_string_lossy()])
            .status()
            .expect("mklink /J learning");
        assert!(st1.success());

        assert_eq!(clear_in_base(&base, "ShanjieJuncLearn"), None, "junction learning dir must fail closed");
        assert!(victim.exists(), "target file inside junction must remain intact");
        assert!(
            !timing.join(LOCK_FILE_NAME).exists(),
            "must not create host.lock when learning dir fails verification"
        );
        let _ = std::fs::remove_dir(&junc_learn);

        // Case 2: `<timing_dir>` itself is a junction pointing to a dir that has `learning\learning.tsv`.
        let outer_target = base.join("outer-target");
        std::fs::create_dir_all(outer_target.join(LEARNING_SUBDIR)).expect("create outer target");
        let victim2 = outer_target.join(LEARNING_SUBDIR).join("learning.tsv");
        std::fs::write(&victim2, b"precious2").expect("write victim2");

        let junc_timing = base.join("ShanjieJuncTiming");
        let st2 = Command::new("cmd")
            .args(["/C", "mklink", "/J", &junc_timing.to_string_lossy(), &outer_target.to_string_lossy()])
            .status()
            .expect("mklink /J timing");
        assert!(st2.success());

        assert_eq!(clear_in_base(&base, "ShanjieJuncTiming"), None, "junction timing dir must fail closed");
        assert!(victim2.exists(), "target file under junction timing dir must remain intact");
        let _ = std::fs::remove_dir(&junc_timing);

        let _ = std::fs::remove_dir_all(&base);
    }
}
