use super::LearnStore;
use super::format::{CORRUPT, FILE, HEADER, MAX_BYTES, Opened, PREV, StoreError, TMP, lines, parse};
use super::security::{
    OwnedHandle, SecurityDesc, TokenIdentity, absolute_path, ensure_dir_no_reparse, file_info, is_handle_owned_by_us,
    open_handle_raw, path_to_wide, same_file_id, set_not_content_indexed, verify_append_security,
};
use crate::learn::Record;
use std::mem::{offset_of, size_of};
use std::path::Path;
use std::ptr;
use windows_sys::Win32::Foundation::{
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_FUNCTION, ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, GENERIC_WRITE,
    GetLastError, HANDLE,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, CREATE_NEW, DELETE, FILE_APPEND_DATA, FILE_ATTRIBUTE_DIRECTORY,
    FILE_ATTRIBUTE_NOT_CONTENT_INDEXED, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_FLAG_DELETE,
    FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO, FILE_DISPOSITION_INFO_EX, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_READ_DATA, FILE_RENAME_INFO,
    FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_TYPE_DISK, FILE_WRITE_ATTRIBUTES, FileDispositionInfo,
    FileDispositionInfoEx, FileRenameInfo, FileRenameInfoEx, FlushFileBuffers, GetFileType, OPEN_EXISTING,
    READ_CONTROL, ReadFile, SYNCHRONIZE, SetFileInformationByHandle, WRITE_DAC, WRITE_OWNER, WriteFile,
};
use windows_sys::Win32::System::WindowsProgramming::{
    FILE_RENAME_FLAG_POSIX_SEMANTICS, FILE_RENAME_FLAG_REPLACE_IF_EXISTS,
};

fn is_ex_unsupported(err: u32) -> bool {
    matches!(err, ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED | ERROR_INVALID_PARAMETER)
}

fn mark_delete_handle(h: HANDLE) -> Result<(), StoreError> {
    let ex = FILE_DISPOSITION_INFO_EX { Flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS };
    // SAFETY: `h` has `DELETE`; `ex` matches `FileDispositionInfoEx`.
    if unsafe {
        SetFileInformationByHandle(
            h,
            FileDispositionInfoEx,
            (&ex as *const FILE_DISPOSITION_INFO_EX).cast(),
            size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
        )
    } != 0
    {
        return Ok(());
    }
    // SAFETY: `GetLastError` reads thread-local last error.
    if !is_ex_unsupported(unsafe { GetLastError() }) {
        return Err(StoreError::Io);
    }
    let basic = FILE_DISPOSITION_INFO { DeleteFile: 1 };
    // SAFETY: `h` has `DELETE`; `basic` matches `FileDispositionInfo`.
    if unsafe {
        SetFileInformationByHandle(
            h,
            FileDispositionInfo,
            (&basic as *const FILE_DISPOSITION_INFO).cast(),
            size_of::<FILE_DISPOSITION_INFO>() as u32,
        )
    } == 0
    {
        return Err(StoreError::Io);
    }
    Ok(())
}

/// Missing files are already clear. Only delete a plain, single-link file owned by the current caller.
fn delete_file_safe(path: &Path, tok: &TokenIdentity) -> Result<(), StoreError> {
    let h = match open_handle_raw(
        path,
        DELETE | READ_CONTROL | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
        None,
    ) {
        Ok(h) => h,
        Err(ERROR_FILE_NOT_FOUND) => return Ok(()),
        Err(_) => return Err(StoreError::Io),
    };
    let info = file_info(h.raw())?;
    // SAFETY: the handle remains open until deletion has been requested.
    if unsafe { GetFileType(h.raw()) } != FILE_TYPE_DISK
        || info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT) != 0
        || info.nNumberOfLinks != 1
        || !is_handle_owned_by_us(h.raw(), tok)?
    {
        return Err(StoreError::Io);
    }
    mark_delete_handle(h.raw())
}

fn rename_by_handle(h: HANDLE, dst_abs: &Path) -> Result<(), StoreError> {
    let wide = path_to_wide(dst_abs)?;
    // `FileNameLength` is in bytes and excludes the trailing NUL.
    let name_bytes =
        u32::try_from((wide.len() - 1).checked_mul(2).ok_or(StoreError::Io)?).map_err(|_| StoreError::Io)?;
    let header_len = offset_of!(FILE_RENAME_INFO, FileName);
    let total_len = header_len.checked_add(wide.len().checked_mul(2).ok_or(StoreError::Io)?).ok_or(StoreError::Io)?;
    let total_u32 = u32::try_from(total_len).map_err(|_| StoreError::Io)?;
    // `Vec<u64>` guarantees alignment >= align_of::<FILE_RENAME_INFO>() on both 32-bit and 64-bit targets.
    let mut buf = vec![0u64; total_len.div_ceil(8)];
    // SAFETY: `buf` is zero-initialized, 8-byte aligned, and at least `total_len` bytes long.
    unsafe {
        let info = buf.as_mut_ptr() as *mut FILE_RENAME_INFO;
        (*info).Anonymous.Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
        (*info).RootDirectory = ptr::null_mut();
        (*info).FileNameLength = name_bytes;
        let dst = (buf.as_mut_ptr() as *mut u8).add(header_len) as *mut u16;
        ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
    }
    // SAFETY: `h` has `DELETE`; `buf` contains a valid `FILE_RENAME_INFO` of `total_u32` bytes.
    if unsafe { SetFileInformationByHandle(h, FileRenameInfoEx, buf.as_ptr().cast(), total_u32) } != 0 {
        return Ok(());
    }
    // SAFETY: `GetLastError` reads thread-local last error.
    if !is_ex_unsupported(unsafe { GetLastError() }) {
        return Err(StoreError::Io);
    }
    // Fallback for filesystems that do not support `FileRenameInfoEx`.
    // SAFETY: `buf` holds the same `FILE_RENAME_INFO`; clear the union before writing `ReplaceIfExists`.
    unsafe {
        let info = buf.as_mut_ptr() as *mut FILE_RENAME_INFO;
        (*info).Anonymous.Flags = 0;
        (*info).Anonymous.ReplaceIfExists = 1;
    }
    // SAFETY: `h` has `DELETE`; `buf` contains a valid `FILE_RENAME_INFO` of `total_u32` bytes.
    if unsafe { SetFileInformationByHandle(h, FileRenameInfo, buf.as_ptr().cast(), total_u32) } == 0 {
        return Err(StoreError::Io);
    }
    Ok(())
}

fn read_capped(h: HANDLE, cap: u64) -> Result<Vec<u8>, StoreError> {
    let cap_usize = usize::try_from(cap).map_err(|_| StoreError::Io)?;
    let mut out = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    while out.len() < cap_usize {
        let want = (cap_usize - out.len()).min(chunk.len()) as u32;
        let mut got: u32 = 0;
        // SAFETY: `h` has `FILE_READ_DATA`; `chunk` is writable for `want` bytes.
        if unsafe { ReadFile(h, chunk.as_mut_ptr(), want, &mut got, ptr::null_mut()) } == 0 {
            return Err(StoreError::Io);
        }
        if got == 0 {
            break;
        }
        out.extend_from_slice(&chunk[..got as usize]);
    }
    Ok(out)
}

fn write_all_handle(h: HANDLE, mut data: &[u8]) -> Result<(), StoreError> {
    while !data.is_empty() {
        let want = data.len().min(1 << 20) as u32;
        let mut wrote: u32 = 0;
        // SAFETY: `h` has write access; `data` is valid for `want` bytes.
        if unsafe { WriteFile(h, data.as_ptr(), want, &mut wrote, ptr::null_mut()) } == 0 || wrote == 0 {
            return Err(StoreError::Io);
        }
        data = &data[wrote as usize..];
    }
    Ok(())
}

impl LearnStore {
    /// Creates `dir` without traversing reparse points, pins it against rename/delete,
    /// checks ownership (`TokenUser || TokenOwner`), tightens DACL + Mandatory Label +
    /// `FILE_ATTRIBUTE_NOT_CONTENT_INDEXED` via NTFS File-ID-verified `CreateFileW`, then loads `FILE`.
    pub fn open(dir: &Path) -> Result<(LearnStore, Vec<Record>, Opened), StoreError> {
        let abs_dir = absolute_path(dir)?;
        let tok = TokenIdentity::current()?;
        // Use DACL-only SECURITY_ATTRIBUTES at CreateDirectoryW time (no SACL so SeSecurityPrivilege is
        // never required), then apply DACL + Mandatory Label (`S:(ML;;NRNW;;;ME)`) via SetKernelObjectSecurity below.
        let dir_create_sd = SecurityDesc::from_sddl(&tok.dir_dacl_sddl()?)?;
        let dir_sd = SecurityDesc::from_sddl(&tok.dir_sddl()?)?;
        ensure_dir_no_reparse(&abs_dir, &dir_create_sd)?;

        // Step 1: read-only open without `FILE_SHARE_DELETE` pins the directory against rename/delete
        // while still allowing concurrent `LearnStore::open` calls on the same directory.
        let dir_handle = open_handle_raw(
            &abs_dir,
            FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
        .map_err(|_| StoreError::Io)?;

        // SAFETY: `dir_handle` is a valid open handle.
        if unsafe { GetFileType(dir_handle.raw()) } != FILE_TYPE_DISK {
            return Err(StoreError::Io);
        }
        let info = file_info(dir_handle.raw())?;
        if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0
            || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        {
            return Err(StoreError::Io);
        }
        if !is_handle_owned_by_us(dir_handle.raw(), &tok)? {
            return Err(StoreError::Ownership);
        }

        // Step 2: while `dir_handle` remains open and pinned without `FILE_SHARE_DELETE`, open a
        // write handle via `CreateFileW` and verify identical NTFS File ID, type, attributes and owner (zero TOCTOU).
        let write_handle = open_handle_raw(
            &abs_dir,
            WRITE_DAC | WRITE_OWNER | FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES | READ_CONTROL,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
        .map_err(|_| StoreError::Io)?;
        // SAFETY: `write_handle` is a valid open handle.
        if unsafe { GetFileType(write_handle.raw()) } != FILE_TYPE_DISK {
            return Err(StoreError::Io);
        }
        let write_info = file_info(write_handle.raw())?;
        if !same_file_id(&info, &write_info)
            || (write_info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0
            || (write_info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || !is_handle_owned_by_us(write_handle.raw(), &tok)?
        {
            return Err(StoreError::Io);
        }
        dir_sd.apply_to_handle(write_handle.raw())?;
        set_not_content_indexed(write_handle.raw())?;
        drop(write_handle);

        let store = LearnStore { dir: dir.to_path_buf(), abs_dir, _dir_handle: dir_handle };
        let (records, opened) = store.load(&tok)?;
        Ok((store, records, opened))
    }

    fn load(&self, tok: &TokenIdentity) -> Result<(Vec<Record>, Opened), StoreError> {
        let path = self.abs_dir.join(FILE);
        // Step 1: read-only open without following reparse points and with full sharing so even
        // an externally opened hardlink or directory/junction can be inspected and rejected safely.
        let h = match open_handle_raw(
            &path,
            FILE_READ_DATA | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
            None,
        ) {
            Ok(h) => h,
            Err(ERROR_FILE_NOT_FOUND) => return Ok((Vec::new(), Opened::Fresh)),
            Err(_) => return Err(StoreError::Io),
        };
        // SAFETY: `h` is a valid open handle.
        if unsafe { GetFileType(h.raw()) } != FILE_TYPE_DISK {
            return Ok((Vec::new(), Opened::Corrupt));
        }
        let Ok(info) = file_info(h.raw()) else {
            return Ok((Vec::new(), Opened::Corrupt));
        };
        if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0
            || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || info.nNumberOfLinks != 1
            || !is_handle_owned_by_us(h.raw(), tok)?
        {
            // Never read, modify ACLs, or rename directories, reparse points, foreign-owned files,
            // or hardlinks: leave them untouched for a subsequent atomic `save()` to replace.
            return Ok((Vec::new(), Opened::Corrupt));
        }
        let file_len = ((info.nFileSizeHigh as u64) << 32) | (info.nFileSizeLow as u64);
        let bytes = if file_len <= MAX_BYTES { read_capped(h.raw(), MAX_BYTES + 1)? } else { Vec::new() };
        let mut lines = bytes.split(|&b| b == b'\n');
        if file_len > MAX_BYTES || bytes.len() as u64 > MAX_BYTES || lines.next() != Some(HEADER.as_bytes()) {
            self.quarantine(h, &info, tok)?;
            return Ok((Vec::new(), Opened::Corrupt));
        }
        let (mut records, mut skipped) = (Vec::<Record>::new(), 0);
        let mut at = std::collections::HashMap::new();
        let cut = !bytes.ends_with(b"\n");
        let mut lines = lines.filter(|l| !l.is_empty()).peekable();
        while let Some(line) = lines.next() {
            let Some(r) = std::str::from_utf8(line).ok().and_then(parse) else {
                skipped += 1;
                continue;
            };
            match at.entry((r.context.clone(), r.reading.clone(), r.word.clone())) {
                std::collections::hash_map::Entry::Occupied(_) if cut && lines.peek().is_none() => skipped += 1,
                std::collections::hash_map::Entry::Occupied(e) => records[*e.get()] = r,
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(records.len());
                    records.push(r);
                }
            }
        }
        Ok((records, Opened::Loaded { skipped }))
    }

    /// Step 2 of load: while `h` remains open, opens a write/delete handle via `CreateFileW`
    /// and verifies identical NTFS File ID, type, attributes, link count and owner (zero TOCTOU),
    /// tightens its DACL, Mandatory Label and `FILE_ATTRIBUTE_NOT_CONTENT_INDEXED`, closes `h`,
    /// and atomically renames the file to `CORRUPT` via `FileRenameInfoEx`.
    fn quarantine(
        &self,
        h: OwnedHandle,
        h_info: &BY_HANDLE_FILE_INFORMATION,
        tok: &TokenIdentity,
    ) -> Result<(), StoreError> {
        let qh = open_handle_raw(
            &self.abs_dir.join(FILE),
            DELETE | WRITE_DAC | WRITE_OWNER | FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES | READ_CONTROL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
            None,
        )
        .map_err(|_| StoreError::Io)?;
        // SAFETY: `qh` is a valid open handle.
        if unsafe { GetFileType(qh.raw()) } != FILE_TYPE_DISK {
            return Err(StoreError::Io);
        }
        let q_info = file_info(qh.raw())?;
        if !same_file_id(h_info, &q_info)
            || (q_info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0
            || (q_info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || q_info.nNumberOfLinks != 1
            || !is_handle_owned_by_us(qh.raw(), tok)?
        {
            return Err(StoreError::Io);
        }
        let file_sd = SecurityDesc::from_sddl(&tok.file_sddl()?)?;
        file_sd.apply_to_handle(qh.raw())?;
        set_not_content_indexed(qh.raw())?;
        drop(h);
        rename_by_handle(qh.raw(), &self.abs_dir.join(CORRUPT))
    }

    pub fn save(&self, records: &[Record]) -> Result<(), StoreError> {
        self.rewrite(FILE, records, false)
    }

    pub fn save_forgetting(&self, records: &[Record]) -> Result<(), StoreError> {
        self.rewrite(FILE, records, true)
    }

    /// Copies the records `FILE` holds to `PREV`, replacing an older copy. Without a readable `FILE` there is nothing to keep.
    pub fn keep_previous(&self) -> Result<(), StoreError> {
        let (records, _) = self.load(&TokenIdentity::current()?)?;
        if records.is_empty() { Ok(()) } else { self.rewrite(PREV, &records, false) }
    }

    pub fn delete_previous(&self) -> Result<(), StoreError> {
        delete_file_safe(&self.abs_dir.join(PREV), &TokenIdentity::current()?)
    }

    fn rewrite(&self, name: &str, records: &[Record], rename_unsynced: bool) -> Result<(), StoreError> {
        let mut buf = String::with_capacity(64 + records.len() * 40);
        buf.push_str(HEADER);
        buf.push('\n');
        lines(records, &mut buf);
        if buf.len() as u64 > MAX_BYTES {
            return Err(StoreError::Io);
        }

        let tok = TokenIdentity::current()?;
        // CreateFileW takes DACL-only SECURITY_ATTRIBUTES (protected DACL from creation without needing
        // SeSecurityPrivilege); `apply_to_handle` immediately sets `S:(ML;;NRNW;;;ME)` before any bytes are written.
        let file_create_sd = SecurityDesc::from_sddl(&tok.file_dacl_sddl()?)?;
        let file_sd = SecurityDesc::from_sddl(&tok.file_sddl()?)?;
        let tmp = self.abs_dir.join(TMP);
        delete_file_safe(&tmp, &tok)?;

        let sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: file_create_sd.raw(),
            bInheritHandle: 0,
        };
        let h = open_handle_raw(
            &tmp,
            DELETE
                | GENERIC_WRITE
                | READ_CONTROL
                | WRITE_DAC
                | WRITE_OWNER
                | FILE_READ_ATTRIBUTES
                | FILE_WRITE_ATTRIBUTES
                | SYNCHRONIZE,
            0,
            CREATE_NEW,
            FILE_ATTRIBUTE_NOT_CONTENT_INDEXED | FILE_FLAG_OPEN_REPARSE_POINT,
            Some(&sa),
        )
        .map_err(|_| StoreError::Io)?;

        let res = (|| -> Result<(), StoreError> {
            file_sd.apply_to_handle(h.raw())?;
            set_not_content_indexed(h.raw())?;
            write_all_handle(h.raw(), buf.as_bytes())?;
            // SAFETY: `h` is a valid open handle with write access.
            if unsafe { FlushFileBuffers(h.raw()) } == 0 && !rename_unsynced {
                return Err(StoreError::Io);
            }
            rename_by_handle(h.raw(), &self.abs_dir.join(name))
        })();

        if res.is_err() {
            let _ = mark_delete_handle(h.raw());
            drop(h);
            let _ = delete_file_safe(&tmp, &tok);
            return Err(StoreError::Io);
        }
        Ok(())
    }

    pub fn append(&self, records: &[Record]) -> Result<(), StoreError> {
        let mut buf = String::new();
        lines(records, &mut buf);
        let tok = TokenIdentity::current()?;
        let h = open_handle_raw(
            &self.abs_dir.join(FILE),
            FILE_APPEND_DATA | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT,
            None,
        )
        .map_err(|_| StoreError::Io)?;

        // SAFETY: `h` is a valid open handle.
        if unsafe { GetFileType(h.raw()) } != FILE_TYPE_DISK {
            return Err(StoreError::Io);
        }
        let info = file_info(h.raw())?;
        if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0
            || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            || info.nNumberOfLinks != 1
        {
            return Err(StoreError::Io);
        }
        let len = ((info.nFileSizeHigh as u64) << 32) | (info.nFileSizeLow as u64);
        let buf_len = buf.len() as u64;
        if len <= HEADER.len() as u64 || len.checked_add(buf_len).is_none_or(|n| n > MAX_BYTES) {
            return Err(StoreError::Io);
        }
        verify_append_security(h.raw(), &tok)?;

        let want = u32::try_from(buf.len()).map_err(|_| StoreError::Io)?;
        let mut wrote: u32 = 0;
        // SAFETY: `h` has `FILE_APPEND_DATA`; single `WriteFile` appends atomically at EOF.
        let ok = unsafe { WriteFile(h.raw(), buf.as_ptr(), want, &mut wrote, ptr::null_mut()) };
        if ok != 0 && wrote == want { Ok(()) } else { Err(StoreError::Io) }
    }

    /// Deletes `FILE`, `TMP`, `CORRUPT`, and `PREV` via `FILE_FLAG_OPEN_REPARSE_POINT` + `FileDispositionInfoEx`,
    /// attempting all four while preserving the directory and its ACL.
    pub fn clear(&self) -> Result<(), StoreError> {
        let tok = TokenIdentity::current()?;
        let mut res = Ok(());
        for name in [FILE, TMP, CORRUPT, PREV] {
            if delete_file_safe(&self.abs_dir.join(name), &tok).is_err() {
                res = Err(StoreError::Io);
            }
        }
        res
    }
}
