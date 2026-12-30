use bopomola_winutil::fs::{self, CallerSids, OwnedHandle, OwnedSd};
use bopomola_winutil::pipeio;
use std::path::{Path, PathBuf};
use windows::Win32::Foundation::{
    ERROR_INVALID_FUNCTION, ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, ERROR_PATH_NOT_FOUND, GENERIC_READ,
    GENERIC_WRITE, HANDLE,
};
use windows::Win32::Security::Authorization::{ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1};
use windows::Win32::Security::{
    LABEL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, SetKernelObjectSecurity,
};
use windows::Win32::Storage::FileSystem::{
    CREATE_NEW, CreateFileW, DELETE, FILE_ATTRIBUTE_NORMAL, FILE_CREATION_DISPOSITION, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_FLAGS_AND_ATTRIBUTES, FILE_READ_ATTRIBUTES, FILE_RENAME_INFO, FILE_SHARE_DELETE, FILE_SHARE_MODE,
    FILE_SHARE_NONE, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_WRITE_ATTRIBUTES, FileRenameInfo, FileRenameInfoEx,
    FlushFileBuffers, OPEN_EXISTING, READ_CONTROL, SYNCHRONIZE, SetFileInformationByHandle, WRITE_DAC, WRITE_OWNER,
    WriteFile,
};
use windows::core::PCWSTR;

// `Win32_System_WindowsProgramming` is not a feature of this crate (shanjie.h-independent Win32 constants).
const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x1;
const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 0x2;
const LABEL_SDDL: &str = "S:(ML;;NRNW;;;ME)";

fn win32_of(e: &windows::core::Error) -> u32 {
    pipeio::win32(e)
}

pub(crate) fn create(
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

/// The pinned `<LocalAppData>\<timing_dir>` (Layers 1 and 2) and the caller's SIDs.
pub(crate) struct Pinned {
    _base: OwnedHandle,
    _dir: OwnedHandle,
    pub dir: PathBuf,
    pub sids: CallerSids,
}

pub(crate) struct StoreErr;

/// Opens Layers 1 and 2; with `create`, makes Layer 2 (protected DACL) when absent. `Ok(None)`: Layer 2 absent and not created.
pub(crate) fn pin(local_app_data: &Path, timing_dir_name: &str, create_dir: bool) -> Result<Option<Pinned>, StoreErr> {
    let sids = CallerSids::current().ok_or(StoreErr)?;
    let base = fs::open_plain_base_dir(local_app_data).ok_or(StoreErr)?;
    let create_sd = if create_dir { Some(sids.strict_sd().ok_or(StoreErr)?) } else { None };
    let Some((dir, pinned)) =
        fs::open_or_create_pinned_subdir(local_app_data, timing_dir_name, &sids, create_sd.as_ref())
            .map_err(|_| StoreErr)?
    else {
        return Ok(None);
    };
    Ok(Some(Pinned { _base: base, _dir: pinned, dir, sids }))
}

impl Pinned {
    /// `Ok(None)` when the file does not exist; an error when it is not a plain file of the user or not `1..=max_bytes` long.
    pub(crate) fn read(&self, name: &str, max_bytes: usize) -> Result<Option<Vec<u8>>, StoreErr> {
        let h = match open_path(
            &self.dir.join(name),
            GENERIC_READ.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_OPEN_REPARSE_POINT,
        ) {
            Ok(h) => h,
            Err(code) if fs::is_missing_win32(code) => return Ok(None),
            Err(_) => return Err(StoreErr),
        };
        if !fs::file_is_plain_owned(h.0, &self.sids) {
            return Err(StoreErr);
        }
        fs::read_bounded(h.0, max_bytes).map(Some).ok_or(StoreErr)
    }
}

fn label_sd() -> Option<OwnedSd> {
    let w: Vec<u16> = LABEL_SDDL.encode_utf16().chain([0]).collect();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: NUL-terminated SDDL; the descriptor is freed by `OwnedSd`.
    unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(w.as_ptr()), SDDL_REVISION_1, &mut sd, None) }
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
            if code != ERROR_INVALID_FUNCTION.0 && code != ERROR_NOT_SUPPORTED.0 && code != ERROR_INVALID_PARAMETER.0 {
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

/// SEC-01 / SEC-05: replaces `<dir_name>\<name>` by a handle-based atomic rename of `<tmp_name>`. `make` gives the new content; it runs while
/// the temporary file is held exclusively, so another writer cannot come between what it reads and what is written.
pub(crate) fn replace_in<E: From<StoreErr>>(
    local_app_data: &Path,
    dir_name: &str,
    name: &str,
    tmp_name: &str,
    make: impl FnOnce(&Pinned) -> Result<Vec<u8>, E>,
) -> Result<(), E> {
    let p = pin(local_app_data, dir_name, true)?.ok_or(StoreErr)?;
    if !fs::delete_checked_file(&p.dir, tmp_name, &p.sids) {
        return Err(StoreErr.into());
    }
    let sd = p.sids.strict_sd().ok_or(StoreErr)?;
    let label = label_sd().ok_or(StoreErr)?;
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0.0,
        bInheritHandle: false.into(),
    };
    let tmp_w = fs::wide_nul(p.dir.join(tmp_name)).ok_or(StoreErr)?;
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
    .map_err(|_| StoreErr)?;
    let dat = p.dir.join(name);
    let res = (|| -> Result<(), E> {
        if !fs::file_is_plain_owned(h_tmp.0, &p.sids) {
            return Err(StoreErr.into());
        }
        // SAFETY: `h_tmp` has `WRITE_OWNER` (needed for the label); `label` is a live descriptor.
        unsafe { SetKernelObjectSecurity(h_tmp.0, LABEL_SECURITY_INFORMATION, label.0) }.map_err(|_| StoreErr)?;
        write_all(h_tmp.0, &make(&p)?)?;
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
                if !fs::file_is_plain_owned(probe.0, &p.sids) {
                    return Err(StoreErr.into());
                }
            }
            Err(code) if fs::is_missing_win32(code) => {}
            Err(_) => return Err(StoreErr.into()),
        }
        Ok(rename_by_handle(h_tmp.0, &dat)?)
    })();
    if res.is_err() {
        let _ = fs::mark_delete(h_tmp.0);
    }
    // R3 item 2: `h_tmp` was opened with share none; close it now, before the registry write wakes the host's reader.
    drop(h_tmp);
    res
}
