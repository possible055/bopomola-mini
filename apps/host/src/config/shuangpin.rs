//! Hardened read of the imported custom Double Pinyin scheme (SHUANGPIN-SCHEME-2, SEC-02 / SEC-05):
//! `%LOCALAPPDATA%\<IDS.timing_dir>\shuangpin-custom.dat`, written only by `shanjie-settings.exe` after `shanjie_shuangpin_validate`.
//!
//! Called ONLY outside `SHARED` (`engine::load_shuangpin_payload`). Same three-layer contract as the writer and `learn_lock`:
//! - Layer 1 `<LocalAppData>` (from `SHGetKnownFolderPath`, never the environment): `FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT`,
//!   share read/write/delete; disk, directory, not a reparse point; owner not checked (SYSTEM- or Administrators-owned LocalAppData).
//! - Layer 2 `<IDS.timing_dir>`: never created here; pinned without `FILE_SHARE_DELETE`; disk, directory, not a reparse point, owner is
//!   `TokenUser` or `TokenOwner`.
//! - Layer 3 `shuangpin-custom.dat`: `FILE_FLAG_OPEN_REPARSE_POINT`, share read/write/delete (so the writer's POSIX rename and the reset's
//!   delete never meet a sharing violation); disk, not a directory, not a reparse point, exactly one link, owner as Layer 2; size
//!   `1..=65536`, read bounded at 65537 bytes.
//!
//! Any failure returns `None` and the caller falls back to Microsoft Double Pinyin. R2: nothing here logs a path, a name or file content.

use crate::learn_lock::{disk_dir_is_plain, disk_file_info, CallerSids};
use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs;
use std::path::Path;
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
    FILE_SHARE_WRITE, READ_CONTROL,
};

/// The custom scheme's file name under `<IDS.data_dir>` (shared with `bopomola-mini-settings.exe` and the uninstaller's `DeleteSettings`).
pub const CUSTOM_FILE_NAME: &str = "shuangpin-custom.dat";
/// `SHANJIE_SHUANGPIN_MAX_BYTES` (shanjie.h).
pub const MAX_BYTES: usize = 65_536;

/// Reads the custom scheme of the current user, or `None` (missing, rejected by a check, or unreadable).
pub fn read_custom_scheme() -> Option<Vec<u8>> {
    let base = fs::local_app_data_dir()?;
    read_custom_scheme_in(&base, IDS.data_dir)
}

/// Parameterized read under `local_app_data\<timing_dir_name>\shuangpin-custom.dat` (testable on temporary directories).
pub(crate) fn read_custom_scheme_in(local_app_data: &Path, timing_dir_name: &str) -> Option<Vec<u8>> {
    if timing_dir_name.is_empty()
        || timing_dir_name.contains(['\\', '/', ':'])
        || timing_dir_name == "."
        || timing_dir_name == ".."
    {
        return None;
    }
    let sids = CallerSids::current()?;
    let base = fs::open_nolink(
        local_app_data,
        FILE_READ_ATTRIBUTES.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        true,
    )?;
    if !disk_dir_is_plain(base.0) {
        return None;
    }
    let timing = local_app_data.join(timing_dir_name);
    // Pinned: no `FILE_SHARE_DELETE`, so the directory cannot be swapped for a junction while the file is opened.
    let pin =
        fs::open_nolink(&timing, FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0, FILE_SHARE_READ | FILE_SHARE_WRITE, true)?;
    if !disk_dir_is_plain(pin.0) || fs::handle_owner_sid(pin.0).as_deref().is_none_or(|o| !sids.owns(o)) {
        return None;
    }
    let fh = fs::open_nolink(
        &timing.join(CUSTOM_FILE_NAME),
        GENERIC_READ.0 | READ_CONTROL.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        false,
    )?;
    let info = disk_file_info(fh.0)?;
    if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) != 0
        || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0
        || info.nNumberOfLinks != 1
        || fs::handle_owner_sid(fh.0).as_deref().is_none_or(|o| !sids.owns(o))
    {
        return None;
    }
    fs::read_bounded(fh.0, MAX_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    fn temp_base(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("shanjie-host-shuangpin-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create temp base");
        p
    }

    /// SHUANGPIN-SCHEME-2 §3: the host reads a plain file and refuses missing, empty, oversize, hard-linked and junction-reached files.
    #[test]
    fn host_reader_accepts_plain_file_and_rejects_links_junctions_and_bad_sizes() {
        let base = temp_base("read");
        let timing = base.join("ShanjieSp");
        std::fs::create_dir_all(&timing).expect("create timing dir");
        let dat = timing.join(CUSTOM_FILE_NAME);

        assert!(read_custom_scheme_in(&base, "ShanjieSp").is_none(), "missing file reads None");
        assert!(
            read_custom_scheme_in(&base, "..").is_none() && read_custom_scheme_in(&base, r"a\b").is_none(),
            "bad timing dir names refused"
        );

        std::fs::write(&dat, b"").expect("write empty");
        assert!(read_custom_scheme_in(&base, "ShanjieSp").is_none(), "empty file refused");
        std::fs::write(&dat, vec![b'x'; MAX_BYTES + 1]).expect("write oversize");
        assert!(read_custom_scheme_in(&base, "ShanjieSp").is_none(), "65537-byte file refused");
        std::fs::write(&dat, vec![b'x'; MAX_BYTES]).expect("write max");
        assert_eq!(
            read_custom_scheme_in(&base, "ShanjieSp").map(|v| v.len()),
            Some(MAX_BYTES),
            "65536-byte file read whole"
        );
        std::fs::write(&dat, b"abc").expect("write small");
        assert_eq!(read_custom_scheme_in(&base, "ShanjieSp").as_deref(), Some(&b"abc"[..]));

        // nNumberOfLinks == 2: refused even with valid bytes.
        let other = base.join("elsewhere.dat");
        std::fs::hard_link(&dat, &other).expect("hard link");
        assert!(read_custom_scheme_in(&base, "ShanjieSp").is_none(), "hard-linked file refused");
        std::fs::remove_file(&other).expect("remove link");
        assert!(read_custom_scheme_in(&base, "ShanjieSp").is_some(), "single link again reads");

        // Layer 2 junction to a directory holding a valid file: refused.
        let target = base.join("junction-target");
        std::fs::create_dir_all(&target).expect("create target");
        std::fs::write(target.join(CUSTOM_FILE_NAME), b"abc").expect("write target");
        let junc = base.join("ShanjieJunc");
        let st = Command::new("cmd")
            .args(["/C", "mklink", "/J", &junc.to_string_lossy(), &target.to_string_lossy()])
            .status()
            .expect("mklink /J");
        assert!(st.success());
        assert!(read_custom_scheme_in(&base, "ShanjieJunc").is_none(), "junction timing dir refused");
        let _ = std::fs::remove_dir(&junc);

        let _ = std::fs::remove_dir_all(&base);
    }
}
