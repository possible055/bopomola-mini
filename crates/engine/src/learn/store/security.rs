use super::format::StoreError;
use std::ffi::c_void;
use std::mem::{size_of, zeroed, MaybeUninit};
use std::os::windows::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::ptr;
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, LocalFree, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_PARAMETER, ERROR_PATH_NOT_FOUND, ERROR_SUCCESS, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo, SDDL_REVISION_1,
    SE_FILE_OBJECT,
};
use windows_sys::Win32::Security::{
    AclSizeInformation, EqualSid, GetAce, GetAclInformation, GetSecurityDescriptorControl, GetTokenInformation,
    IsWellKnownSid, SetKernelObjectSecurity, TokenOwner, TokenUser, WinLocalSystemSid, ACCESS_ALLOWED_ACE, ACE_HEADER,
    ACL, ACL_SIZE_INFORMATION, DACL_SECURITY_INFORMATION, LABEL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION,
    PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES, SE_DACL_PROTECTED, TOKEN_OWNER, TOKEN_QUERY, TOKEN_USER,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateDirectoryW, CreateFileW, FileBasicInfo, GetFileInformationByHandle, SetFileInformationByHandle,
    BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_NOT_CONTENT_INDEXED,
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_BASIC_INFO, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows_sys::Win32::System::SystemServices::ACCESS_ALLOWED_ACE_TYPE;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

pub(super) struct OwnedHandle(HANDLE);

// SAFETY: A Win32 file/directory/token HANDLE is process-wide kernel state, not thread-affine;
// transferring exclusive ownership to another thread is sound (`CloseHandle` may run on any thread).
unsafe impl Send for OwnedHandle {}

impl OwnedHandle {
    pub(super) fn new(h: HANDLE) -> Result<Self, StoreError> {
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            Err(StoreError::Io)
        } else {
            Ok(Self(h))
        }
    }

    pub(super) fn raw(&self) -> HANDLE {
        self.0
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` is an exclusively owned valid Win32 handle.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

struct LocalMem(*mut c_void);

impl Drop for LocalMem {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by a Win32 API returning a `LocalAlloc` block.
            unsafe {
                LocalFree(self.0);
            }
        }
    }
}

pub(super) fn path_to_wide(p: &Path) -> Result<Vec<u16>, StoreError> {
    let mut wide: Vec<u16> = Vec::new();
    for w in p.as_os_str().encode_wide() {
        if w == 0 {
            return Err(StoreError::Io);
        }
        wide.push(w);
    }
    if wide.is_empty() {
        return Err(StoreError::Io);
    }
    wide.push(0);
    Ok(wide)
}

fn str_to_wide(s: &str) -> Result<Vec<u16>, StoreError> {
    let mut wide: Vec<u16> = Vec::with_capacity(s.len() + 1);
    for w in s.encode_utf16() {
        if w == 0 {
            return Err(StoreError::Io);
        }
        wide.push(w);
    }
    wide.push(0);
    Ok(wide)
}

pub(super) fn absolute_path(p: &Path) -> Result<PathBuf, StoreError> {
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        std::env::current_dir().map(|cwd| cwd.join(p)).map_err(|_| StoreError::Io)
    }
}

pub(super) struct TokenIdentity {
    // `Vec<u64>` guarantees 8-byte alignment for `TOKEN_USER` / `TOKEN_OWNER` on both 32-bit and 64-bit targets.
    user_buf: Vec<u64>,
    owner_buf: Vec<u64>,
}

impl TokenIdentity {
    pub(super) fn current() -> Result<Self, StoreError> {
        let mut raw_tok: HANDLE = ptr::null_mut();
        // SAFETY: `GetCurrentProcess()` returns a pseudo-handle valid for `OpenProcessToken`.
        let ok = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw_tok) };
        if ok == 0 {
            return Err(StoreError::Io);
        }
        let tok = OwnedHandle::new(raw_tok)?;
        let user_buf = query_token_info(tok.raw(), TokenUser, size_of::<TOKEN_USER>())?;
        let owner_buf = query_token_info(tok.raw(), TokenOwner, size_of::<TOKEN_OWNER>())?;
        let id = Self { user_buf, owner_buf };
        if id.user_sid().is_null() || id.owner_sid().is_null() {
            return Err(StoreError::Io);
        }
        Ok(id)
    }

    fn user_sid(&self) -> PSID {
        // SAFETY: `user_buf` is 8-byte aligned and holds a kernel-populated `TOKEN_USER`.
        unsafe { (*(self.user_buf.as_ptr() as *const TOKEN_USER)).User.Sid }
    }

    fn owner_sid(&self) -> PSID {
        // SAFETY: `owner_buf` is 8-byte aligned and holds a kernel-populated `TOKEN_OWNER`.
        unsafe { (*(self.owner_buf.as_ptr() as *const TOKEN_OWNER)).Owner }
    }

    fn is_owned_by_us(&self, sid: PSID) -> bool {
        if sid.is_null() {
            return false;
        }
        // SAFETY: `sid`, `user_sid()`, and `owner_sid()` are non-null valid SIDs.
        unsafe { EqualSid(sid, self.user_sid()) != 0 || EqualSid(sid, self.owner_sid()) != 0 }
    }

    fn is_allowed_ace_sid(&self, sid: PSID) -> bool {
        if sid.is_null() {
            return false;
        }
        // SAFETY: `sid` and `user_sid()` are non-null valid SIDs.
        unsafe { EqualSid(sid, self.user_sid()) != 0 || IsWellKnownSid(sid, WinLocalSystemSid) != 0 }
    }

    fn user_sid_string(&self) -> Result<String, StoreError> {
        let mut raw_str: *mut u16 = ptr::null_mut();
        // SAFETY: `user_sid()` is a valid SID; `ConvertSidToStringSidW` allocates a NUL-terminated UTF-16 string.
        if unsafe { ConvertSidToStringSidW(self.user_sid(), &mut raw_str) } == 0 || raw_str.is_null() {
            return Err(StoreError::Io);
        }
        let _guard = LocalMem(raw_str.cast());
        let mut len = 0usize;
        // SAFETY: `raw_str` is NUL-terminated; cap scan length defensively at 256 UTF-16 units.
        while len < 256 && unsafe { *raw_str.add(len) } != 0 {
            len += 1;
        }
        if len == 0 || len == 256 {
            return Err(StoreError::Io);
        }
        // SAFETY: `raw_str` is valid for `len` UTF-16 code units.
        let slice = unsafe { std::slice::from_raw_parts(raw_str, len) };
        let s = String::from_utf16(slice).map_err(|_| StoreError::Io)?;
        if !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Err(StoreError::Io);
        }
        Ok(s)
    }

    pub(super) fn dir_dacl_sddl(&self) -> Result<String, StoreError> {
        let sid = self.user_sid_string()?;
        // No `OICI`: every store file sets its own explicit protected DACL, and `SetKernelObjectSecurity`
        // updates only the directory object itself without traversing children or hardlink peers.
        Ok(format!("D:P(A;;FA;;;{sid})(A;;FA;;;SY)"))
    }

    pub(super) fn dir_sddl(&self) -> Result<String, StoreError> {
        let sid = self.user_sid_string()?;
        Ok(format!("D:P(A;;FA;;;{sid})(A;;FA;;;SY)S:(ML;;NRNW;;;ME)"))
    }

    pub(super) fn file_dacl_sddl(&self) -> Result<String, StoreError> {
        let sid = self.user_sid_string()?;
        Ok(format!("D:P(A;;FA;;;{sid})(A;;FA;;;SY)"))
    }

    pub(super) fn file_sddl(&self) -> Result<String, StoreError> {
        let sid = self.user_sid_string()?;
        Ok(format!("D:P(A;;FA;;;{sid})(A;;FA;;;SY)S:(ML;;NRNW;;;ME)"))
    }
}

fn query_token_info(tok: HANDLE, class: i32, min_bytes: usize) -> Result<Vec<u64>, StoreError> {
    let mut needed: u32 = 0;
    // SAFETY: First call queries required buffer size.
    let ok = unsafe { GetTokenInformation(tok, class, ptr::null_mut(), 0, &mut needed) };
    if ok != 0 {
        return Err(StoreError::Io);
    }
    // SAFETY: `GetLastError` reads thread-local last error.
    if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER || (needed as usize) < min_bytes {
        return Err(StoreError::Io);
    }
    let mut buf = vec![0u64; (needed as usize).div_ceil(8)];
    let mut written: u32 = 0;
    // SAFETY: `buf` is at least `needed` bytes long and 8-byte aligned.
    let ok = unsafe { GetTokenInformation(tok, class, buf.as_mut_ptr().cast(), needed, &mut written) };
    if ok == 0 || (written as usize) < min_bytes {
        return Err(StoreError::Io);
    }
    Ok(buf)
}

pub(super) struct SecurityDesc {
    mem: LocalMem,
}

impl SecurityDesc {
    pub(super) fn from_sddl(sddl: &str) -> Result<Self, StoreError> {
        let wide = str_to_wide(sddl)?;
        let mut sd: PSECURITY_DESCRIPTOR = ptr::null_mut();
        // SAFETY: `wide` is NUL-terminated UTF-16; `sd` is allocated with `LocalAlloc`.
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                ptr::null_mut(),
            )
        };
        if ok == 0 || sd.is_null() {
            return Err(StoreError::Io);
        }
        Ok(Self { mem: LocalMem(sd) })
    }

    pub(super) fn raw(&self) -> PSECURITY_DESCRIPTOR {
        self.mem.0
    }

    pub(super) fn apply_to_handle(&self, h: HANDLE) -> Result<(), StoreError> {
        // Use `SetKernelObjectSecurity` (direct `NtSetSecurityObject`) rather than `SetSecurityInfo`:
        // it applies the self-relative SD's protected DACL (`SE_DACL_PROTECTED`) and Mandatory Label
        // (`S:(ML;;NRNW;;;ME)`) to ONLY the object referenced by `h`, with zero subtree auto-inheritance
        // walk so pre-existing children or hardlink peers inside the directory are never touched.
        // SAFETY: `h` has `WRITE_DAC | WRITE_OWNER`; `self.raw()` is a valid SD with both DACL and SACL.
        let ok =
            unsafe { SetKernelObjectSecurity(h, DACL_SECURITY_INFORMATION | LABEL_SECURITY_INFORMATION, self.raw()) };
        if ok == 0 {
            return Err(StoreError::Io);
        }
        Ok(())
    }
}

pub(super) fn file_info(h: HANDLE) -> Result<BY_HANDLE_FILE_INFORMATION, StoreError> {
    // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a plain Win32 C struct.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { zeroed() };
    // SAFETY: `h` is a valid open file/directory handle.
    if unsafe { GetFileInformationByHandle(h, &mut info) } == 0 {
        return Err(StoreError::Io);
    }
    Ok(info)
}

pub(super) fn set_not_content_indexed(h: HANDLE) -> Result<(), StoreError> {
    let info = file_info(h)?;
    let mut attrs = info.dwFileAttributes | FILE_ATTRIBUTE_NOT_CONTENT_INDEXED;
    if attrs != FILE_ATTRIBUTE_NORMAL {
        attrs &= !FILE_ATTRIBUTE_NORMAL;
    }
    // Zero timestamps leave all four NTFS timestamps unchanged.
    let basic =
        FILE_BASIC_INFO { CreationTime: 0, LastAccessTime: 0, LastWriteTime: 0, ChangeTime: 0, FileAttributes: attrs };
    // SAFETY: `h` has `FILE_WRITE_ATTRIBUTES`; `basic` has the exact `FILE_BASIC_INFO` layout.
    let ok = unsafe {
        SetFileInformationByHandle(
            h,
            FileBasicInfo,
            (&basic as *const FILE_BASIC_INFO).cast(),
            size_of::<FILE_BASIC_INFO>() as u32,
        )
    };
    if ok == 0 {
        return Err(StoreError::Io);
    }
    Ok(())
}

pub(super) fn is_handle_owned_by_us(h: HANDLE, tok: &TokenIdentity) -> Result<bool, StoreError> {
    let mut owner_sid: PSID = ptr::null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = ptr::null_mut();
    // SAFETY: `h` has `READ_CONTROL`; `sd` is freed via `LocalMem` on return.
    let rc = unsafe {
        GetSecurityInfo(
            h,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION,
            &mut owner_sid,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut sd,
        )
    };
    let _guard = LocalMem(sd);
    if rc != ERROR_SUCCESS {
        return Err(StoreError::Io);
    }
    Ok(tok.is_owned_by_us(owner_sid))
}

pub(super) fn verify_append_security(h: HANDLE, tok: &TokenIdentity) -> Result<(), StoreError> {
    let mut owner_sid: PSID = ptr::null_mut();
    let mut dacl: *mut ACL = ptr::null_mut();
    let mut sd: PSECURITY_DESCRIPTOR = ptr::null_mut();
    // SAFETY: `h` has `READ_CONTROL`; `sd` owns `owner_sid` and `dacl` until `_guard` drops.
    let rc = unsafe {
        GetSecurityInfo(
            h,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner_sid,
            ptr::null_mut(),
            &mut dacl,
            ptr::null_mut(),
            &mut sd,
        )
    };
    let _guard = LocalMem(sd);
    if rc != ERROR_SUCCESS || sd.is_null() || !tok.is_owned_by_us(owner_sid) {
        return Err(StoreError::Io);
    }
    let mut control: u16 = 0;
    let mut revision: u32 = 0;
    // SAFETY: `sd` is valid.
    if unsafe { GetSecurityDescriptorControl(sd, &mut control, &mut revision) } == 0
        || (control & SE_DACL_PROTECTED) == 0
    {
        return Err(StoreError::Io);
    }
    if dacl.is_null() {
        return Err(StoreError::Io);
    }
    let mut acl_info = ACL_SIZE_INFORMATION { AceCount: 0, AclBytesInUse: 0, AclBytesFree: 0 };
    // SAFETY: `dacl` is a valid non-null ACL inside `sd`.
    if unsafe {
        GetAclInformation(
            dacl,
            (&mut acl_info as *mut ACL_SIZE_INFORMATION).cast(),
            size_of::<ACL_SIZE_INFORMATION>() as u32,
            AclSizeInformation,
        )
    } == 0
    {
        return Err(StoreError::Io);
    }
    for i in 0..acl_info.AceCount {
        let mut ace = MaybeUninit::<*mut c_void>::uninit();
        // SAFETY: `i < acl_info.AceCount` on a valid ACL.
        if unsafe { GetAce(dacl, i, ace.as_mut_ptr()) } == 0 {
            return Err(StoreError::Io);
        }
        // SAFETY: `GetAce` succeeded, so it wrote the pointer.
        let ace_ptr = unsafe { ace.assume_init() };
        if ace_ptr.is_null() {
            return Err(StoreError::Io);
        }
        // SAFETY: Every ACE begins with an `ACE_HEADER`.
        let header = unsafe { *(ace_ptr as *const ACE_HEADER) };
        // Reject any non-standard allow ACE (e.g. callback/object ACE) as well as unexpected types.
        if header.AceType != ACCESS_ALLOWED_ACE_TYPE as u8
            || (header.AceSize as usize) < size_of::<ACCESS_ALLOWED_ACE>()
        {
            return Err(StoreError::Io);
        }
        // SAFETY: `header.AceType == ACCESS_ALLOWED_ACE_TYPE` and `AceSize >= size_of::<ACCESS_ALLOWED_ACE>()`.
        let sid = unsafe { ptr::addr_of!((*(ace_ptr as *const ACCESS_ALLOWED_ACE)).SidStart) as PSID };
        if !tok.is_allowed_ace_sid(sid) {
            return Err(StoreError::Io);
        }
    }
    Ok(())
}

pub(super) fn open_handle_raw(
    path: &Path,
    access: u32,
    share: u32,
    disposition: u32,
    flags: u32,
    sa: Option<&SECURITY_ATTRIBUTES>,
) -> Result<OwnedHandle, u32> {
    let wide = path_to_wide(path).map_err(|_| ERROR_INVALID_PARAMETER)?;
    let sa_ptr = sa.map_or(ptr::null(), |s| s as *const SECURITY_ATTRIBUTES);
    // SAFETY: `wide` is NUL-terminated UTF-16; `sa_ptr` is NULL or valid for the call.
    let h = unsafe { CreateFileW(wide.as_ptr(), access, share, sa_ptr, disposition, flags, ptr::null_mut()) };
    if h.is_null() || h == INVALID_HANDLE_VALUE {
        // SAFETY: `GetLastError` reads thread-local last error.
        Err(unsafe { GetLastError() })
    } else {
        Ok(OwnedHandle(h))
    }
}

pub(super) fn same_file_id(a: &BY_HANDLE_FILE_INFORMATION, b: &BY_HANDLE_FILE_INFORMATION) -> bool {
    a.dwVolumeSerialNumber == b.dwVolumeSerialNumber
        && a.nFileIndexHigh == b.nFileIndexHigh
        && a.nFileIndexLow == b.nFileIndexLow
}

fn verify_dir_component(p: &Path) -> Result<bool, StoreError> {
    match open_handle_raw(
        p,
        FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    ) {
        Ok(h) => {
            let info = file_info(h.raw())?;
            if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0
                || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            {
                return Err(StoreError::Io);
            }
            Ok(true)
        }
        Err(ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND) => Ok(false),
        Err(_) => Err(StoreError::Io),
    }
}

/// Walks every path component without following reparse points and creates missing directories
/// with the strict security descriptor. Rejects `..` components and any reparse point along the path.
pub(super) fn ensure_dir_no_reparse(abs_dir: &Path, dir_sd: &SecurityDesc) -> Result<(), StoreError> {
    let mut cur = PathBuf::new();
    for comp in abs_dir.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => continue,
            Component::ParentDir => return Err(StoreError::Io),
            Component::Normal(seg) => {
                cur.push(seg);
                if verify_dir_component(&cur)? {
                    continue;
                }
                let wide = path_to_wide(&cur)?;
                let sa = SECURITY_ATTRIBUTES {
                    nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
                    lpSecurityDescriptor: dir_sd.raw(),
                    bInheritHandle: 0,
                };
                // SAFETY: `wide` is NUL-terminated UTF-16 and `sa` is valid for the call.
                if unsafe { CreateDirectoryW(wide.as_ptr(), &sa) } == 0 {
                    // SAFETY: `GetLastError` reads thread-local last error.
                    if unsafe { GetLastError() } != ERROR_ALREADY_EXISTS {
                        return Err(StoreError::Io);
                    }
                }
                if !verify_dir_component(&cur)? {
                    return Err(StoreError::Io);
                }
            }
        }
    }
    Ok(())
}
