//! Import, reset and presence check of the custom Double Pinyin scheme for `shanjie-settings.exe` (SHUANGPIN-SCHEME-2,
//! SEC-01 / SEC-03 / SEC-05 / SEC-06).
//!
//! Source (the file the user picked): the UTF-16 path is scanned within `1..32_768` units and must be a plain local drive path
//! (`X:\…`, no `/`, no `:` after the drive, no empty / `.` / `..` component, no trailing `\`, no DOS device stem). It is opened in two
//! stages: a metadata-only probe with `FILE_FLAG_OPEN_REPARSE_POINT` (refuses directories and every reparse point but the Cloud Files /
//! OneDrive placeholder tags), then the read handle (non-reparse files keep `FILE_FLAG_OPEN_REPARSE_POINT`, so a symlink swapped in
//! after the probe is opened as itself and refused); both must be disk files whose final path is `\\?\X:\…`, never `\\?\UNC\`. Size
//! `1..=65536`, read bounded at 65537, then `shanjie_shuangpin_validate` must answer 0.
//!
//! Destination `%LOCALAPPDATA%\<IDS.timing_dir>\shuangpin-custom.dat`, the same three layers as the host's reader (`config/shuangpin.rs`):
//! Layer 1 `<LocalAppData>` real directory (owner not checked); Layer 2 `<IDS.timing_dir>` created with `D:P(A;;FA;;;<TokenUser>)(A;;FA;;;SY)`
//! if absent and pinned without `FILE_SHARE_DELETE`, owned by `TokenUser` or `TokenOwner`; Layer 3 written as `.tmp` (`CREATE_NEW`,
//! share none, the same DACL, Medium label `S:(ML;;NRNW;;;ME)` set on the handle), flushed, and renamed onto `.dat` through the still
//! open handle (`FileRenameInfoEx`, replace + POSIX semantics). Any failure before the rename deletes the `.tmp` through its handle; the
//! handle is closed right after the rename, before the registry is written (R3 item 2).
//!
//! R2: no path, file name or file content reaches a log; the error texts are fixed strings.

#[cfg(test)]
mod tests;

use bopomola_config::sanitize_shuangpin_custom_name;

/// The custom scheme's file name under `<IDS.timing_dir>` (shared with the host's `config/shuangpin.rs` and the uninstaller).
pub(crate) const CUSTOM_FILE_NAME: &str = "shuangpin-custom.dat";
/// The temporary name an import writes before the atomic rename.
pub(crate) const TMP_FILE_NAME: &str = "shuangpin-custom.dat.tmp";
/// `SHANJIE_SHUANGPIN_MAX_BYTES` (shanjie.h).
pub(crate) const MAX_BYTES: usize = 65_536;
/// Exclusive upper bound on the UTF-16 units of a source path (the Win32 long-path limit).
pub(crate) const PATH_MAX_UNITS: usize = 32_768;
/// Reset result bit: the registry now selects Microsoft Double Pinyin.
pub(crate) const RESET_REGISTRY_WRITTEN: i32 = 1;
/// Reset result bit: `.dat` and `.tmp` are gone (or were never there).
pub(crate) const RESET_FILES_REMOVED: i32 = 2;

/// Why an import failed; the message is a fixed zh-TW string with no path or file content.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ImportError {
    BadPath,
    Unreadable,
    Size,
    Invalid,
    Store,
    Registry,
}

impl ImportError {
    pub(crate) fn message(self) -> &'static str {
        match self {
            Self::BadPath => "只能匯入本機磁碟上的一般檔案。",
            Self::Unreadable => "無法讀取這個檔案。",
            Self::Size => "檔案是空的或超過 64 KiB。",
            Self::Invalid => "檔案格式不符：支援善解 JSON、唯音 JSON、fcitx5 INI 與 Rime YAML。",
            Self::Store => "無法儲存方案檔。",
            Self::Registry => "無法寫入設定。",
        }
    }
}

const BACKSLASH: u16 = b'\\' as u16;

/// Whether a path component's stem (the part before the first `.`, trailing spaces dropped) is a DOS device name.
fn is_dos_device(component: &[u16]) -> bool {
    let Ok(c) = String::from_utf16(component) else {
        return true;
    };
    let stem = c.split('.').next().unwrap_or("").trim_end_matches(' ').to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || ((stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.chars().count() == 4
            && stem.chars().nth(3).is_some_and(|d| matches!(d, '1'..='9' | '¹' | '²' | '³')))
}

/// SEC-03 path shape: `[A-Za-z]:\` then components separated by single `\`; no `/`, no `:` after index 1, no trailing `\`, no empty,
/// `.` or `..` component, no component ending in `.` or space (Win32 would strip it), and no DOS device stem in any component.
pub(crate) fn validate_source_path(p: &[u16]) -> bool {
    if p.len() < 4
        || p.len() >= PATH_MAX_UNITS
        || !(p[0] < 128 && (p[0] as u8).is_ascii_alphabetic())
        || p[1] != u16::from(b':')
        || p[2] != BACKSLASH
    {
        return false;
    }
    if p.contains(&u16::from(b'/'))
        || p[2..].contains(&u16::from(b':'))
        || p.contains(&0)
        || p.last() == Some(&BACKSLASH)
    {
        return false;
    }
    p[3..].split(|&u| u == BACKSLASH).all(|c| {
        !c.is_empty()
            && c != [u16::from(b'.')]
            && c != [u16::from(b'.'), u16::from(b'.')]
            && c.last().is_none_or(|&u| u != u16::from(b'.') && u != u16::from(b' '))
            && !is_dos_device(c)
    })
}

/// The display name of an already validated path: its last component, converted strictly (an unpaired surrogate gives `None`), then
/// `sanitize_shuangpin_custom_name`.
pub(crate) fn source_basename(p: &[u16]) -> Option<String> {
    let last = p.rsplit(|&u| u == BACKSLASH).next()?;
    String::from_utf16(last).ok().and_then(|s| sanitize_shuangpin_custom_name(&s))
}

pub(crate) use imp::{import, installed_name, reset};

mod imp {
    use super::*;
    use crate::clear_offline::{handle_file_info, mark_delete, CallerSids};
    use bopomola_config::registry as reg;
    use bopomola_config::{RegistryStore, VAL_SHUANGPIN_CUSTOM_GEN, VAL_SHUANGPIN_CUSTOM_NAME, VAL_SHUANGPIN_SCHEME};
    use bopomola_protocol::ids::IDS;
    use bopomola_winutil::fs::{self, OwnedHandle, OwnedSd};
    use bopomola_winutil::pipeio;
    use std::path::{Path, PathBuf};
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{
        ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INVALID_FUNCTION, ERROR_INVALID_PARAMETER,
        ERROR_NOT_SUPPORTED, ERROR_PATH_NOT_FOUND, GENERIC_READ, GENERIC_WRITE, HANDLE,
    };
    use windows::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows::Win32::Security::{
        SetKernelObjectSecurity, LABEL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES,
    };
    use windows::Win32::Storage::FileSystem::{
        CreateDirectoryW, CreateFileW, FileAttributeTagInfo, FileRenameInfo, FileRenameInfoEx, FlushFileBuffers,
        GetFileInformationByHandleEx, GetFileSizeEx, GetFileType, GetFinalPathNameByHandleW, ReadFile,
        SetFileInformationByHandle, WriteFile, CREATE_NEW, DELETE, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_ATTRIBUTE_TAG_INFO, FILE_CREATION_DISPOSITION, FILE_FLAGS_AND_ATTRIBUTES,
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_NAME_NORMALIZED, FILE_READ_ATTRIBUTES,
        FILE_RENAME_INFO, FILE_SHARE_DELETE, FILE_SHARE_MODE, FILE_SHARE_NONE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        FILE_TYPE_DISK, FILE_WRITE_ATTRIBUTES, GETFINALPATHNAMEBYHANDLE_FLAGS, OPEN_EXISTING, READ_CONTROL,
        SYNCHRONIZE, VOLUME_NAME_DOS, WRITE_DAC, WRITE_OWNER,
    };
    use windows::Win32::System::Registry::{HKEY, KEY_READ, KEY_WRITE};

    // `Win32_System_WindowsProgramming` is not a feature of this crate (shanjie.h-independent Win32 constants).
    const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x1;
    const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 0x2;
    /// `IO_REPARSE_TAG_ONEDRIVE`.
    const TAG_ONEDRIVE: u32 = 0x8000_0021;
    /// `IO_REPARSE_TAG_CLOUD` .. `IO_REPARSE_TAG_CLOUD_F` (bits 12..15 are the sub-tag).
    const TAG_CLOUD_MASK: u32 = 0xFFFF_0FFF;
    const TAG_CLOUD: u32 = 0x9000_001A;
    const LABEL_SDDL: &str = "S:(ML;;NRNW;;;ME)";

    fn win32_of(e: &windows::core::Error) -> u32 {
        pipeio::win32(e)
    }

    fn nul_terminated(p: &[u16]) -> Vec<u16> {
        let mut v = p.to_vec();
        v.push(0);
        v
    }

    pub(super) fn create(
        w: &[u16],
        access: u32,
        share: FILE_SHARE_MODE,
        disp: FILE_CREATION_DISPOSITION,
        flags: FILE_FLAGS_AND_ATTRIBUTES,
        sa: Option<&SECURITY_ATTRIBUTES>,
    ) -> Result<OwnedHandle, u32> {
        // SAFETY: `w` is NUL-terminated; `sa` (when given) outlives the call; the handle is closed by `OwnedHandle`.
        unsafe { CreateFileW(PCWSTR(w.as_ptr()), access, share, sa.map(|s| s as *const _), disp, flags, None) }
            .map(OwnedHandle)
            .map_err(|e| win32_of(&e))
    }

    fn open_path(
        path: &Path,
        access: u32,
        share: FILE_SHARE_MODE,
        flags: FILE_FLAGS_AND_ATTRIBUTES,
    ) -> Result<OwnedHandle, u32> {
        let w = fs::wide_nul(path).ok_or(ERROR_PATH_NOT_FOUND.0)?;
        create(&w, access, share, OPEN_EXISTING, flags, None)
    }

    fn missing(code: u32) -> bool {
        code == ERROR_FILE_NOT_FOUND.0 || code == ERROR_PATH_NOT_FOUND.0
    }

    fn tag_info(h: HANDLE) -> Option<FILE_ATTRIBUTE_TAG_INFO> {
        let mut t = FILE_ATTRIBUTE_TAG_INFO::default();
        // SAFETY: valid handle with `FILE_READ_ATTRIBUTES`; `t` has the size passed.
        unsafe {
            GetFileInformationByHandleEx(
                h,
                FileAttributeTagInfo,
                (&mut t as *mut FILE_ATTRIBUTE_TAG_INFO).cast(),
                std::mem::size_of::<FILE_ATTRIBUTE_TAG_INFO>() as u32,
            )
        }
        .ok()?;
        Some(t)
    }

    fn is_cloud_tag(tag: u32) -> bool {
        (tag & TAG_CLOUD_MASK) == TAG_CLOUD || tag == TAG_ONEDRIVE
    }

    /// `\\?\X:\…` and never `\\?\UNC\…` (a mapped or redirected drive resolves to UNC and is refused).
    fn final_path_is_local_drive(h: HANDLE) -> bool {
        let mut buf = vec![0u16; PATH_MAX_UNITS];
        // SAFETY: valid handle; `buf` is writable for its length.
        let n = unsafe {
            GetFinalPathNameByHandleW(
                h,
                &mut buf,
                GETFINALPATHNAMEBYHANDLE_FLAGS(FILE_NAME_NORMALIZED.0 | VOLUME_NAME_DOS.0),
            )
        } as usize;
        if n < 7 || n >= buf.len() {
            return false;
        }
        let p = &buf[..n];
        let prefix: Vec<u16> = r"\\?\".encode_utf16().collect();
        p.starts_with(&prefix)
            && p[4] < 128
            && (p[4] as u8).is_ascii_alphabetic()
            && p[5] == u16::from(b':')
            && p[6] == BACKSLASH
    }

    /// Size `1..=65536`, then reads at most 65537 bytes: 0 bytes or more than 65536 refuses.
    pub(super) fn read_bounded(h: HANDLE) -> Result<Vec<u8>, ImportError> {
        let mut size = 0i64;
        // SAFETY: valid handle and out pointer.
        unsafe { GetFileSizeEx(h, &mut size) }.map_err(|_| ImportError::Unreadable)?;
        if !(1..=MAX_BYTES as i64).contains(&size) {
            return Err(ImportError::Size);
        }
        let mut buf = vec![0u8; MAX_BYTES + 1];
        let mut total = 0usize;
        while total < buf.len() {
            let mut n = 0u32;
            // SAFETY: synchronous handle; `buf[total..]` is writable; `n` is a valid out pointer.
            unsafe { ReadFile(h, Some(&mut buf[total..]), Some(&mut n), None) }.map_err(|_| ImportError::Unreadable)?;
            if n == 0 {
                break;
            }
            total += n as usize;
        }
        if total == 0 || total > MAX_BYTES {
            return Err(ImportError::Size);
        }
        buf.truncate(total);
        Ok(buf)
    }

    fn validate_scheme(bytes: &[u8]) -> bool {
        bopomola_shuangpin::validate_shuangpin_bytes(bytes).is_ok()
    }

    /// SEC-03: reads the picked file (path already validated) through the two-stage reparse-aware open.
    fn read_source(path: &[u16]) -> Result<Vec<u8>, ImportError> {
        let w = nul_terminated(path);
        let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        // Stage 1: metadata-only probe (no symlink followed, no SMB, no cloud hydration).
        let probe = create(&w, FILE_READ_ATTRIBUTES.0, share, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, None)
            .map_err(|_| ImportError::Unreadable)?;
        let t = tag_info(probe.0).ok_or(ImportError::Unreadable)?;
        if (t.FileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) != 0 {
            return Err(ImportError::BadPath);
        }
        let cloud = (t.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0;
        if cloud && !is_cloud_tag(t.ReparseTag) {
            return Err(ImportError::BadPath);
        }
        drop(probe);
        // Stage 2: the read handle. A plain file keeps `FILE_FLAG_OPEN_REPARSE_POINT` (a symlink swapped in after the probe opens as itself and
        // is refused below); a Cloud Files placeholder opens normally so OneDrive hydrates it.
        let flags = if cloud { FILE_ATTRIBUTE_NORMAL } else { FILE_FLAG_OPEN_REPARSE_POINT };
        let h = create(&w, GENERIC_READ.0, share, OPEN_EXISTING, flags, None).map_err(|_| ImportError::Unreadable)?;
        // SAFETY: valid handle.
        if unsafe { GetFileType(h.0) } != FILE_TYPE_DISK {
            return Err(ImportError::BadPath);
        }
        let t2 = tag_info(h.0).ok_or(ImportError::Unreadable)?;
        if (t2.FileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) != 0
            || (!cloud && (t2.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0)
        {
            return Err(ImportError::BadPath);
        }
        if !final_path_is_local_drive(h.0) {
            return Err(ImportError::BadPath);
        }
        let bytes = read_bounded(h.0)?;
        if !validate_scheme(&bytes) {
            return Err(ImportError::Invalid);
        }
        Ok(bytes)
    }

    fn dir_ok(h: &OwnedHandle, sids: Option<&CallerSids>) -> bool {
        // SAFETY: valid open handle.
        let is_disk = unsafe { GetFileType(h.0) } == FILE_TYPE_DISK;
        is_disk
            && fs::dir_is_plain(h.0)
            && sids.is_none_or(|s| fs::handle_owner_sid(h.0).as_deref().is_some_and(|o| s.owns(o)))
    }

    /// A regular single-link disk file owned by the caller (`TokenUser` or `TokenOwner`).
    fn file_ok(h: &OwnedHandle, sids: &CallerSids) -> bool {
        let Some(info) = handle_file_info(h.0) else {
            return false;
        };
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) == 0
            && (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0
            && info.nNumberOfLinks == 1
            && fs::handle_owner_sid(h.0).as_deref().is_some_and(|o| sids.owns(o))
    }

    /// The pinned `<LocalAppData>\<timing_dir>` (Layers 1 and 2) and the caller's SIDs.
    struct Pinned {
        _base: OwnedHandle,
        _dir: OwnedHandle,
        dir: PathBuf,
        sids: CallerSids,
    }

    struct StoreErr;

    /// Opens Layers 1 and 2; with `create`, makes Layer 2 (protected DACL) when absent. `Ok(None)`: Layer 2 absent and not created.
    fn pin(local_app_data: &Path, timing_dir_name: &str, create_dir: bool) -> Result<Option<Pinned>, StoreErr> {
        if timing_dir_name.is_empty()
            || timing_dir_name.contains(['\\', '/', ':'])
            || timing_dir_name == "."
            || timing_dir_name == ".."
        {
            return Err(StoreErr);
        }
        let sids = CallerSids::current().ok_or(StoreErr)?;
        let base = fs::open_nolink(
            local_app_data,
            FILE_READ_ATTRIBUTES.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            true,
        )
        .ok_or(StoreErr)?;
        if !dir_ok(&base, None) {
            return Err(StoreErr);
        }
        let dir = local_app_data.join(timing_dir_name);
        if create_dir {
            let sd = sids.strict_sd().ok_or(StoreErr)?;
            let sa = SECURITY_ATTRIBUTES {
                nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
                lpSecurityDescriptor: sd.0 .0,
                bInheritHandle: false.into(),
            };
            let w = fs::wide_nul(&dir).ok_or(StoreErr)?;
            // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`.
            if let Err(e) = unsafe { CreateDirectoryW(PCWSTR(w.as_ptr()), Some(&sa)) } {
                if win32_of(&e) != ERROR_ALREADY_EXISTS.0 {
                    return Err(StoreErr);
                }
            }
        }
        // Pinned: no `FILE_SHARE_DELETE`, so Layer 2 cannot be swapped for a junction while it is open.
        let pinned = match open_path(
            &dir,
            FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
        ) {
            Ok(h) => h,
            Err(code) if missing(code) && !create_dir => return Ok(None),
            Err(_) => return Err(StoreErr),
        };
        if !dir_ok(&pinned, Some(&sids)) {
            return Err(StoreErr);
        }
        Ok(Some(Pinned { _base: base, _dir: pinned, dir, sids }))
    }

    /// Deletes `dir\name` through its own verified handle; absent counts as done.
    fn delete_checked(p: &Pinned, name: &str) -> Result<(), StoreErr> {
        let h = match open_path(
            &p.dir.join(name),
            DELETE.0 | FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_OPEN_REPARSE_POINT,
        ) {
            Ok(h) => h,
            Err(code) if missing(code) => return Ok(()),
            Err(_) => return Err(StoreErr),
        };
        if file_ok(&h, &p.sids) && mark_delete(h.0) {
            Ok(())
        } else {
            Err(StoreErr)
        }
    }

    fn label_sd() -> Option<OwnedSd> {
        let w: Vec<u16> = LABEL_SDDL.encode_utf16().chain([0]).collect();
        let mut sd = PSECURITY_DESCRIPTOR::default();
        // SAFETY: NUL-terminated SDDL; the descriptor is freed by `OwnedSd`.
        unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(w.as_ptr()), SDDL_REVISION_1, &mut sd, None)
        }
        .ok()?;
        (!sd.0.is_null()).then_some(OwnedSd(sd))
    }

    fn write_all(h: HANDLE, mut bytes: &[u8]) -> Result<(), StoreErr> {
        while !bytes.is_empty() {
            let mut n = 0u32;
            // SAFETY: synchronous handle with write access; `bytes` is readable; `n` is a valid out pointer.
            unsafe { WriteFile(h, Some(bytes), Some(&mut n), None) }.map_err(|_| StoreErr)?;
            if n == 0 {
                return Err(StoreErr);
            }
            bytes = &bytes[n as usize..];
        }
        Ok(())
    }

    /// Atomic replace through the open handle (`FileRenameInfoEx`, replace + POSIX), falling back to `FileRenameInfo` only where the
    /// filesystem does not know the Ex class (`core/src/learn_store.rs` `rename_by_handle`).
    fn rename_by_handle(h: HANDLE, dst: &Path) -> Result<(), StoreErr> {
        let wide = fs::wide_nul(dst).ok_or(StoreErr)?;
        let name_bytes = u32::try_from((wide.len() - 1) * 2).map_err(|_| StoreErr)?;
        let header = std::mem::offset_of!(FILE_RENAME_INFO, FileName);
        let total = header + wide.len() * 2;
        let total_u32 = u32::try_from(total).map_err(|_| StoreErr)?;
        // `Vec<u64>`: aligned for `FILE_RENAME_INFO` on 32- and 64-bit targets.
        let mut buf = vec![0u64; total.div_ceil(8)];
        // SAFETY: zeroed, aligned, at least `total` bytes.
        unsafe {
            let info = buf.as_mut_ptr().cast::<FILE_RENAME_INFO>();
            (*info).Anonymous.Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
            (*info).RootDirectory = HANDLE::default();
            (*info).FileNameLength = name_bytes;
            std::ptr::copy_nonoverlapping(
                wide.as_ptr(),
                buf.as_mut_ptr().cast::<u8>().add(header).cast::<u16>(),
                wide.len(),
            );
        }
        // SAFETY: `h` has `DELETE`; `buf` holds a valid `FILE_RENAME_INFO` of `total_u32` bytes.
        match unsafe { SetFileInformationByHandle(h, FileRenameInfoEx, buf.as_ptr().cast(), total_u32) } {
            Ok(()) => Ok(()),
            Err(e) => {
                let code = win32_of(&e);
                if code != ERROR_INVALID_FUNCTION.0
                    && code != ERROR_NOT_SUPPORTED.0
                    && code != ERROR_INVALID_PARAMETER.0
                {
                    return Err(StoreErr);
                }
                // SAFETY: the same buffer; the union is cleared before `ReplaceIfExists` is set.
                unsafe {
                    let info = buf.as_mut_ptr().cast::<FILE_RENAME_INFO>();
                    (*info).Anonymous.Flags = 0;
                    (*info).Anonymous.ReplaceIfExists = true;
                }
                // SAFETY: as above.
                unsafe { SetFileInformationByHandle(h, FileRenameInfo, buf.as_ptr().cast(), total_u32) }
                    .map_err(|_| StoreErr)
            }
        }
    }

    /// SEC-01 / SEC-05: writes `bytes` to `<timing_dir>\shuangpin-custom.dat` by handle-based atomic replace.
    pub(super) fn store_in(local_app_data: &Path, timing_dir_name: &str, bytes: &[u8]) -> Result<(), ImportError> {
        let p =
            pin(local_app_data, timing_dir_name, true).map_err(|_| ImportError::Store)?.ok_or(ImportError::Store)?;
        delete_checked(&p, TMP_FILE_NAME).map_err(|_| ImportError::Store)?;
        let sd = p.sids.strict_sd().ok_or(ImportError::Store)?;
        let label = label_sd().ok_or(ImportError::Store)?;
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0 .0,
            bInheritHandle: false.into(),
        };
        let tmp_w = fs::wide_nul(p.dir.join(TMP_FILE_NAME)).ok_or(ImportError::Store)?;
        let access = DELETE.0
            | GENERIC_WRITE.0
            | READ_CONTROL.0
            | WRITE_DAC.0
            | WRITE_OWNER.0
            | FILE_READ_ATTRIBUTES.0
            | FILE_WRITE_ATTRIBUTES.0
            | SYNCHRONIZE.0;
        let h_tmp = create(
            &tmp_w,
            access,
            FILE_SHARE_NONE,
            CREATE_NEW,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_ATTRIBUTE_NORMAL,
            Some(&sa),
        )
        .map_err(|_| ImportError::Store)?;
        let dat = p.dir.join(CUSTOM_FILE_NAME);
        let res = (|| -> Result<(), StoreErr> {
            if !file_ok(&h_tmp, &p.sids) {
                return Err(StoreErr);
            }
            // SAFETY: `h_tmp` has `WRITE_OWNER` (needed for the label); `label` is a live descriptor.
            unsafe { SetKernelObjectSecurity(h_tmp.0, LABEL_SECURITY_INFORMATION, label.0) }.map_err(|_| StoreErr)?;
            write_all(h_tmp.0, bytes)?;
            // SAFETY: valid handle with write access.
            unsafe { FlushFileBuffers(h_tmp.0) }.map_err(|_| StoreErr)?;
            // An existing `.dat` must be ours before it is replaced (probe only; closed before the rename).
            match open_path(
                &dat,
                FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                FILE_FLAG_OPEN_REPARSE_POINT,
            ) {
                Ok(probe) => {
                    if !file_ok(&probe, &p.sids) {
                        return Err(StoreErr);
                    }
                }
                Err(code) if missing(code) => {}
                Err(_) => return Err(StoreErr),
            }
            rename_by_handle(h_tmp.0, &dat)
        })();
        if res.is_err() {
            let _ = mark_delete(h_tmp.0);
            drop(h_tmp);
            return Err(ImportError::Store);
        }
        // R3 item 2: `h_tmp` was opened with share none; close it now, before the registry write wakes the host's reader.
        drop(h_tmp);
        Ok(())
    }

    fn write_shuangpin_import_under(reg_root: HKEY, reg_subkey: &str, name: Option<&str>) -> Result<(), u32> {
        let cur = reg::read_settings_under(reg_root, reg_subkey);
        let next_gen = cur.shuangpin_custom_gen.wrapping_add(1).max(1);
        reg::write_dword_under(reg_root, reg_subkey, VAL_SHUANGPIN_CUSTOM_GEN, next_gen)?;
        match name {
            Some(n) => reg::write_sz_under(reg_root, reg_subkey, VAL_SHUANGPIN_CUSTOM_NAME, n)?,
            None => reg::delete_value_under(reg_root, reg_subkey, VAL_SHUANGPIN_CUSTOM_NAME)?,
        }
        reg::write_dword_under(reg_root, reg_subkey, VAL_SHUANGPIN_SCHEME, 2)
    }

    fn write_shuangpin_reset_under(reg_root: HKEY, reg_subkey: &str) -> Result<(), u32> {
        reg::write_dword_under(reg_root, reg_subkey, VAL_SHUANGPIN_SCHEME, 0)?;
        reg::delete_value_under(reg_root, reg_subkey, VAL_SHUANGPIN_CUSTOM_NAME)
    }

    /// The import with every location given (tests use a temporary base and a volatile registry key).
    pub(super) fn import_in(
        path: &[u16],
        local_app_data: &Path,
        timing_dir_name: &str,
        reg_root: HKEY,
        reg_subkey: &str,
    ) -> Result<Option<String>, ImportError> {
        if !validate_source_path(path) {
            return Err(ImportError::BadPath);
        }
        let name = source_basename(path);
        let bytes = read_source(path)?;
        let _key = reg::create_or_open_path_nolink(reg_root, reg_subkey, KEY_READ | KEY_WRITE)
            .map_err(|_| ImportError::Registry)?;
        store_in(local_app_data, timing_dir_name, &bytes)?;
        write_shuangpin_import_under(reg_root, reg_subkey, name.as_deref()).map_err(|_| ImportError::Registry)?;
        Ok(name)
    }

    /// Imports `path` for the current user: returns the sanitized display name (`None` when the basename sanitizes to nothing).
    pub(crate) fn import(path: &[u16]) -> Result<Option<String>, ImportError> {
        let base = fs::local_app_data_dir().ok_or(ImportError::Store)?;
        let hkcu = reg::open_hkcu(KEY_READ | KEY_WRITE).map_err(|_| ImportError::Registry)?;
        import_in(path, &base, IDS.data_dir, hkcu.0, IDS.settings_key)
    }

    /// Deletes `.dat` and `.tmp` (absent is fine) and writes the Microsoft default to the registry. The registry is written even when a
    /// file was refused (the safe default). The answer is [`RESET_REGISTRY_WRITTEN`] | [`RESET_FILES_REMOVED`] for what succeeded.
    pub(super) fn reset_in(local_app_data: &Path, timing_dir_name: &str, reg_root: HKEY, reg_subkey: &str) -> i32 {
        // Registry first: when it cannot be written, the stored file stays, so the registry (still scheme 2) and the file agree and
        // the user can retry; deleting first would leave scheme 2 pointing at no file.
        let reg_ok = write_shuangpin_reset_under(reg_root, reg_subkey).is_ok();
        if !reg_ok {
            return 0;
        }
        let files_ok = match pin(local_app_data, timing_dir_name, false) {
            Ok(Some(p)) => delete_checked(&p, CUSTOM_FILE_NAME).is_ok() & delete_checked(&p, TMP_FILE_NAME).is_ok(),
            Ok(None) => true,
            Err(StoreErr) => false,
        };
        RESET_REGISTRY_WRITTEN | if files_ok { RESET_FILES_REMOVED } else { 0 }
    }

    pub(crate) fn reset() -> i32 {
        let Some(base) = fs::local_app_data_dir() else {
            return 0;
        };
        let Ok(hkcu) = reg::open_hkcu(KEY_READ | KEY_WRITE) else {
            return 0;
        };
        reset_in(&base, IDS.data_dir, hkcu.0, IDS.settings_key)
    }

    /// The stored scheme as the host would accept it: same three layers and checks as `config/shuangpin.rs`, plus `shanjie_shuangpin_validate`.
    pub(super) fn installed_bytes_in(local_app_data: &Path, timing_dir_name: &str) -> Option<Vec<u8>> {
        let p = pin(local_app_data, timing_dir_name, false).ok()??;
        let h = fs::open_nolink(
            &p.dir.join(CUSTOM_FILE_NAME),
            GENERIC_READ.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            false,
        )?;
        if !file_ok(&h, &p.sids) {
            return None;
        }
        let bytes = read_bounded(h.0).ok()?;
        validate_scheme(&bytes).then_some(bytes)
    }

    /// `Some(display name or None)` when a valid custom scheme is stored for the current user, `None` when not.
    pub(crate) fn installed_name() -> Option<Option<String>> {
        let base = fs::local_app_data_dir()?;
        installed_bytes_in(&base, IDS.data_dir)?;
        Some(RegistryStore::new(IDS.settings_key).read_custom_shuangpin_name())
    }
}
