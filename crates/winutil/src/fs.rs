use std::ffi::{OsStr, OsString};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    CloseHandle, LocalFree, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INVALID_FUNCTION,
    ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, ERROR_PATH_NOT_FOUND, HANDLE, HLOCAL, HMODULE,
};
use windows::Win32::Security::Authorization::{
    ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo, SDDL_REVISION_1, SE_FILE_OBJECT,
};
use windows::Win32::Security::{
    GetTokenInformation, TokenOwner, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES,
    TOKEN_OWNER, TOKEN_QUERY,
};
use windows::Win32::Storage::FileSystem::{
    CreateDirectoryW, CreateFileW, FileDispositionInfo, FileDispositionInfoEx, GetFileInformationByHandle,
    GetFileSizeEx, GetFileType, ReadFile, SetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION, DELETE,
    FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_FLAG_DELETE,
    FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO, FILE_DISPOSITION_INFO_EX,
    FILE_DISPOSITION_INFO_EX_FLAGS, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
    FILE_SHARE_DELETE, FILE_SHARE_MODE, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_TYPE_DISK, OPEN_EXISTING, READ_CONTROL,
};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::System::LibraryLoader::GetModuleFileNameW;
use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows::Win32::UI::Shell::{FOLDERID_LocalAppData, SHGetKnownFolderPath, KF_FLAG_NO_PACKAGE_REDIRECTION};

/// Owned Win32 `HANDLE` closed on drop.
pub struct OwnedHandle(pub HANDLE);

// SAFETY: A Win32 kernel file/directory handle is process-wide state and may be closed on any thread.
unsafe impl Send for OwnedHandle {}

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
    let cap = (size as usize) + 1;
    let mut buf = vec![0u8; cap];
    let mut total = 0usize;
    loop {
        if total == buf.len() {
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

pub fn module_path(module: Option<HMODULE>) -> Option<PathBuf> {
    let mut cap = 512usize;
    loop {
        let mut buf = vec![0u16; cap];
        // SAFETY: `buf` holds `cap` UTF-16 units; `GetModuleFileNameW` writes at most `cap`.
        let n = unsafe { GetModuleFileNameW(module, &mut buf) } as usize;
        if n == 0 {
            return None;
        }
        if n < cap {
            return Some(PathBuf::from(OsString::from_wide(&buf[..n])));
        }
        if cap >= 65_536 {
            return None;
        }
        cap *= 2;
    }
}

pub fn disk_file_info(h: HANDLE) -> Option<BY_HANDLE_FILE_INFORMATION> {
    // SAFETY: valid open file or directory handle.
    if unsafe { GetFileType(h) } != FILE_TYPE_DISK {
        return None;
    }
    handle_file_info(h)
}

pub fn disk_dir_is_plain(h: HANDLE) -> bool {
    // SAFETY: valid open file or directory handle.
    let is_disk = unsafe { GetFileType(h) == FILE_TYPE_DISK };
    is_disk && dir_is_plain(h)
}

pub struct CallerSids {
    user: Vec<u8>,
    owner: Vec<u8>,
    user_str: String,
}

impl CallerSids {
    pub fn current() -> Option<Self> {
        let facts = crate::token::process_facts()?;
        let user_str = crate::token::sid_string(&facts.user)?;
        if !user_str.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return None;
        }
        let mut tok = HANDLE::default();
        // SAFETY: current process pseudo-handle; closed by `_tok_guard`.
        unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut tok) }.ok()?;
        let _tok_guard = OwnedHandle(tok);
        let mut needed = 0u32;
        // SAFETY: size query.
        let _ = unsafe { GetTokenInformation(tok, TokenOwner, None, 0, &mut needed) };
        if needed == 0 {
            return None;
        }
        let mut buf = vec![0u64; (needed as usize).div_ceil(8)];
        // SAFETY: 8-byte aligned buffer of size `needed`.
        unsafe { GetTokenInformation(tok, TokenOwner, Some(buf.as_mut_ptr().cast()), needed, &mut needed) }.ok()?;
        // SAFETY: kernel-populated `TOKEN_OWNER`.
        let owner = unsafe { crate::token::sid_bytes((*buf.as_ptr().cast::<TOKEN_OWNER>()).Owner) }?;
        Some(Self { user: facts.user, owner, user_str })
    }

    pub fn owns(&self, sid: &[u8]) -> bool {
        sid == self.user.as_slice() || sid == self.owner.as_slice()
    }

    pub fn strict_sd(&self) -> Option<OwnedSd> {
        let sddl: Vec<u16> = format!("D:P(A;;FA;;;{})(A;;FA;;;SY)", self.user_str).encode_utf16().chain([0]).collect();
        let mut sd = PSECURITY_DESCRIPTOR::default();
        // SAFETY: NUL-terminated SDDL; returned descriptor freed by `OwnedSd`.
        unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(sddl.as_ptr()), SDDL_REVISION_1, &mut sd, None)
        }
        .ok()?;
        (!sd.0.is_null()).then_some(OwnedSd(sd))
    }
}

pub fn is_valid_dir_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['\\', '/', ':']) && name != "." && name != ".."
}

pub fn is_missing_win32(code: u32) -> bool {
    code == ERROR_FILE_NOT_FOUND.0 || code == ERROR_PATH_NOT_FOUND.0
}

pub fn file_is_plain_owned(h: HANDLE, sids: &CallerSids) -> bool {
    let Some(info) = disk_file_info(h) else {
        return false;
    };
    (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY.0) == 0
        && (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0
        && info.nNumberOfLinks == 1
        && handle_owner_sid(h).as_deref().is_some_and(|o| sids.owns(o))
}

pub fn open_plain_base_dir(base: &Path) -> Option<OwnedHandle> {
    let h = open_nolink(base, FILE_READ_ATTRIBUTES.0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, true)?;
    disk_dir_is_plain(h.0).then_some(h)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinDirError;

pub fn open_or_create_pinned_subdir(
    parent_dir: &Path,
    name: &str,
    sids: &CallerSids,
    create_sd: Option<&OwnedSd>,
) -> Result<Option<(PathBuf, OwnedHandle)>, PinDirError> {
    if !is_valid_dir_name(name) {
        return Err(PinDirError);
    }
    let path = parent_dir.join(name);
    let w = wide_nul(&path).ok_or(PinDirError)?;
    if let Some(sd) = create_sd {
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd.0 .0,
            bInheritHandle: false.into(),
        };
        // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`.
        if let Err(e) = unsafe { CreateDirectoryW(PCWSTR(w.as_ptr()), Some(&sa)) } {
            if crate::pipeio::win32(&e) != ERROR_ALREADY_EXISTS.0 {
                return Err(PinDirError);
            }
        }
    }
    // SAFETY: NUL-terminated path; omitting `FILE_SHARE_DELETE` pins the directory against rename/junction swaps.
    let h = match unsafe {
        CreateFileW(
            PCWSTR(w.as_ptr()),
            FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            None,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
    } {
        Ok(h) => OwnedHandle(h),
        Err(e) if create_sd.is_none() && is_missing_win32(crate::pipeio::win32(&e)) => return Ok(None),
        Err(_) => return Err(PinDirError),
    };
    if !disk_dir_is_plain(h.0) || handle_owner_sid(h.0).as_deref().is_none_or(|o| !sids.owns(o)) {
        return Err(PinDirError);
    }
    Ok(Some((path, h)))
}

pub fn mark_delete(h: HANDLE) -> bool {
    let ex = FILE_DISPOSITION_INFO_EX {
        Flags: FILE_DISPOSITION_INFO_EX_FLAGS(FILE_DISPOSITION_FLAG_DELETE.0 | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS.0),
    };
    // SAFETY: valid open handle with `DELETE` access and valid struct pointer/size.
    match unsafe {
        SetFileInformationByHandle(
            h,
            FileDispositionInfoEx,
            (&ex as *const FILE_DISPOSITION_INFO_EX).cast(),
            std::mem::size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
        )
    } {
        Ok(()) => true,
        Err(e) => {
            let code = crate::pipeio::win32(&e);
            if code == ERROR_INVALID_FUNCTION.0 || code == ERROR_NOT_SUPPORTED.0 || code == ERROR_INVALID_PARAMETER.0 {
                let legacy = FILE_DISPOSITION_INFO { DeleteFile: true };
                // SAFETY: fallback on filesystems without POSIX disposition semantics.
                unsafe {
                    SetFileInformationByHandle(
                        h,
                        FileDispositionInfo,
                        (&legacy as *const FILE_DISPOSITION_INFO).cast(),
                        std::mem::size_of::<FILE_DISPOSITION_INFO>() as u32,
                    )
                }
                .is_ok()
            } else {
                false
            }
        }
    }
}

pub fn delete_checked_file(dir: &Path, name: &str, sids: &CallerSids) -> bool {
    let path = dir.join(name);
    let Some(w) = wide_nul(&path) else {
        return false;
    };
    // SAFETY: NUL-terminated path; `FILE_FLAG_OPEN_REPARSE_POINT` prevents following symlinks.
    let fh = match unsafe {
        CreateFileW(
            PCWSTR(w.as_ptr()),
            DELETE.0 | FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            None,
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
    } {
        Ok(h) => OwnedHandle(h),
        Err(e) => return is_missing_win32(crate::pipeio::win32(&e)),
    };
    file_is_plain_owned(fh.0, sids) && mark_delete(fh.0)
}
