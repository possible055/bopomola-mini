//! Hardened Windows filesystem helpers (NUL-terminated UTF-16 paths, RAII handles/SDs,
//! anti-reparse open, file/owner metadata, and bounded reads).

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, LocalFree, HANDLE, HLOCAL};
use windows::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
use windows::Win32::Security::{OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, GetFileInformationByHandle, GetFileSizeEx, ReadFile, BY_HANDLE_FILE_INFORMATION,
    FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_MODE, OPEN_EXISTING,
};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::UI::Shell::{FOLDERID_LocalAppData, SHGetKnownFolderPath, KF_FLAG_NO_PACKAGE_REDIRECTION};

/// Owned Win32 `HANDLE` closed on drop.
pub struct OwnedHandle(pub HANDLE);

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        // SAFETY: owned handle, closed once.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

/// Owned Win32 `LocalAlloc` security descriptor freed on drop.
pub struct OwnedSd(pub PSECURITY_DESCRIPTOR);

impl Drop for OwnedSd {
    fn drop(&mut self) {
        if !self.0 .0.is_null() {
            // SAFETY: allocated by Win32 security APIs (`LocalAlloc`), freed once.
            unsafe {
                let _ = LocalFree(Some(HLOCAL(self.0 .0)));
            }
        }
    }
}

/// Encodes an OS string as NUL-terminated UTF-16, rejecting embedded NULs.
pub fn wide_nul(s: impl AsRef<OsStr>) -> Option<Vec<u16>> {
    let mut w: Vec<u16> = s.as_ref().encode_wide().collect();
    if w.contains(&0) {
        return None;
    }
    w.push(0);
    Some(w)
}

/// Queries `BY_HANDLE_FILE_INFORMATION` for an open handle.
pub fn handle_file_info(h: HANDLE) -> Option<BY_HANDLE_FILE_INFORMATION> {
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: valid handle and initialized out-struct.
    unsafe { GetFileInformationByHandle(h, &mut info) }.ok()?;
    Some(info)
}

/// Returns the raw owner SID bytes of an open file or directory handle.
pub fn handle_owner_sid(h: HANDLE) -> Option<Vec<u8>> {
    let mut owner = PSID::default();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: `GetSecurityInfo` writes `owner` pointing into `sd`; `OwnedSd` frees `sd` on drop.
    let err = unsafe {
        GetSecurityInfo(
            h,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION,
            Some(&mut owner),
            None,
            None,
            None,
            Some(&mut sd),
        )
    };
    let _sd = OwnedSd(sd);
    if err.0 != 0 {
        return None;
    }
    // SAFETY: `owner` points into `_sd`, which stays alive for this call.
    unsafe { crate::token::sid_bytes(owner) }
}

/// True iff `h` refers to a real directory and not a reparse point (junction/symlink).
pub fn dir_is_plain(h: HANDLE) -> bool {
    let Some(info) = handle_file_info(h) else {
        return false;
    };
    (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) != 0
        && (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0
}

/// Opens an existing file or directory with `FILE_FLAG_OPEN_REPARSE_POINT` so junctions/symlinks are inspected rather than followed.
pub fn open_nolink(path: &Path, access: u32, share: FILE_SHARE_MODE, dir: bool) -> Option<OwnedHandle> {
    let w = wide_nul(path)?;
    let flags =
        if dir { FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT } else { FILE_FLAG_OPEN_REPARSE_POINT };
    // SAFETY: NUL-terminated path; handle closed by `OwnedHandle`.
    unsafe { CreateFileW(PCWSTR(w.as_ptr()), access, share, None, OPEN_EXISTING, flags, None) }.ok().map(OwnedHandle)
}

/// Reads an open synchronous file handle enforcing exact `1..=max_bytes` size bounds (allocating only the reported size + 1).
pub fn read_bounded(h: HANDLE, max_bytes: usize) -> Option<Vec<u8>> {
    let mut size = 0i64;
    // SAFETY: valid handle and out pointer.
    if unsafe { GetFileSizeEx(h, &mut size) }.is_err() || !(1..=max_bytes as i64).contains(&size) {
        return None;
    }
    let cap = (size as usize).min(max_bytes) + 1;
    let mut buf = vec![0u8; cap];
    let mut total = 0usize;
    loop {
        if total == buf.len() {
            if total > max_bytes {
                return None;
            }
            let next_len = (buf.len() * 2).min(max_bytes + 1);
            buf.resize(next_len, 0);
        }
        let mut n = 0u32;
        // SAFETY: valid synchronous handle; `buf[total..]` is writable and `n` is a valid out pointer.
        if unsafe { ReadFile(h, Some(&mut buf[total..]), Some(&mut n), None) }.is_err() {
            return None;
        }
        if n == 0 {
            break;
        }
        total += n as usize;
        if total > max_bytes {
            return None;
        }
    }
    if total == 0 {
        return None;
    }
    buf.truncate(total);
    Some(buf)
}

/// Resolves `%LOCALAPPDATA%` via `SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_NO_PACKAGE_REDIRECTION)`.
pub fn local_app_data_dir() -> Option<PathBuf> {
    // SAFETY: returns a `CoTaskMemAlloc` UTF-16 string freed via `CoTaskMemFree`.
    let raw = unsafe { SHGetKnownFolderPath(&FOLDERID_LocalAppData, KF_FLAG_NO_PACKAGE_REDIRECTION, None) }.ok()?;
    // SAFETY: NUL-terminated UTF-16 string valid until `CoTaskMemFree`.
    let path = unsafe {
        let s = raw.to_string().ok();
        CoTaskMemFree(Some(raw.0.cast()));
        s.map(PathBuf::from)
    }?;
    (!path.as_os_str().is_empty()).then_some(path)
}
