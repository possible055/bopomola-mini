//! Read-only file mapping primitives (docs/spec/decoder.md §3.5, docs/spec/semantic-rerank.md §2.2):
//! - `StagedMapped` -> `seal(self) -> Mapped`: consuming typestate for persistent read-only mappings, used in speed first
//!   (docs/spec/c-abi.md §5.6) by `tinylm.sjtl` (`tinylm.rs`), `lexicon-core.sjlx` (`lexbin.rs`) and the other model/index files listed below
//!   (`storage::backing::StagedBytes::open_staged_mode`, `predidx::open_mode`; kept as `BlockFile::from_mapped`). The loader validates
//!   and hashes the file through `&StagedMapped`, then calls `seal()`
//!   to close any staged descriptor/section handle and make a best-effort release of post-verification PTEs back to the
//!   OS page cache / Standby List while retaining clean pages in kernel cache.
//! - `open_regular_file` + `TempMapped`: in memory first, load-time temporary read-only mapping over an already-opened regular
//!   `File` used by the 8 block-cached model/index assets (`lexicon-core.sjlx`, `bigram.sjlm`, `bigram.sjli`, `classes.sjc`, `kn.sjkn`,
//!   `trigram*.sjt3`, `colloquial.sjlm`, `predidx-core.sjpi`). After validation, `TempMapped` is dropped (unmapping the VMA
//!   completely) and the exact same open `File` handle is handed to `block_cache::BlockFile`.
//!
//! One open, the checks on that same handle, then one mapping of exactly the length checked, so the file checked is the
//! file mapped. R2: errors carry a kind only; `seal()` is infallible and emits no logs or paths.
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::path::Path;

#[cfg(test)]
thread_local! {
    /// Test-only fault-injection flag: when set, the next `StagedMapped::seal()` simulates a remap failure (`NULL`)
    /// so the map-new-first fallback path is exercised deterministically without UB.
    pub(super) static INJECT_REMAP_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn take_remap_fail_for_test() -> bool {
    INJECT_REMAP_FAIL.with(|c| c.replace(false))
}

/// Why `StagedMapped::open_bounded` refused. `Io`: the file cannot be opened, is not a regular (disk) file, or the mapping failed; `Empty`: 0
/// bytes; `TooLarge`: over the caller's cap, or over `isize::MAX` (what a slice may span; on a 32-bit target a length that does not fit is refused
/// here, never truncated).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MapError {
    Io,
    Empty,
    TooLarge,
}

/// The length checks of `open_bounded`, on the 64-bit length the file system reported: 0 is `Empty`, past `max` or past `isize::MAX` is
/// `TooLarge`; otherwise the length as `usize`. Separate so the bounds a host cannot make a file for (`isize::MAX`) are tested.
pub(super) fn checked_len(len64: u64, max: Option<u64>) -> Result<usize, MapError> {
    if len64 == 0 {
        return Err(MapError::Empty);
    }
    if max.is_some_and(|m| len64 > m) {
        return Err(MapError::TooLarge);
    }
    let len = isize::try_from(len64).map_err(|_| MapError::TooLarge)?;
    usize::try_from(len).map_err(|_| MapError::TooLarge)
}

/// Opens `path` once with `GENERIC_READ` + `FILE_SHARE_READ`, `meta.is_file()`, `GetFileType == FILE_TYPE_DISK`, and `checked_len`.
pub(crate) fn open_regular_file(path: &Path, max: Option<u64>) -> Result<(std::fs::File, usize), MapError> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, FILE_TYPE_DISK, GetFileType};
    let f = std::fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(path).map_err(|_| MapError::Io)?;
    let meta = f.metadata().map_err(|_| MapError::Io)?;
    let h = f.as_raw_handle();
    // SAFETY: `h` is the open handle owned by `f`.
    if !meta.is_file() || unsafe { GetFileType(h) } != FILE_TYPE_DISK {
        return Err(MapError::Io);
    }
    let len = checked_len(meta.len(), max)?;
    Ok((f, len))
}

/// Temporary read-only mapping over an already-opened regular `File` for load-time validation and hashing only.
/// Distinct from `StagedMapped`: neither `Send` nor `Sync` (raw pointer field), non-sealable (`SEC-BC-01`),
/// and `Drop` unmaps the view only without closing the caller's `File`.
pub(crate) struct TempMapped {
    ptr: *mut c_void,
    len: usize,
    /// Speed first (`BlockFile::temp_map` over a whole-file mapping): a view into that mapping, kept alive by this reference and not unmapped here.
    keep: Option<std::sync::Arc<Mapped>>,
}

impl TempMapped {
    /// Maps `0..len` of an already-opened regular `file` read-only for validation before switching to `BlockFile`.
    /// Creates a read-only section for `len` bytes, maps one view, and immediately closes the section handle.
    ///
    /// # Safety
    /// The file must not be truncated or rewritten in place while `TempMapped` is alive.
    pub(crate) unsafe fn from_open_file(file: &std::fs::File, len: usize) -> Result<TempMapped, MapError> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};
        if len == 0 {
            return Err(MapError::Empty);
        }
        if len > isize::MAX as usize {
            return Err(MapError::TooLarge);
        }
        let len64 = len as u64;
        let h = file.as_raw_handle();
        // SAFETY: `h` is a valid open read-only file handle; `len64` is non-zero and `<= isize::MAX`.
        let map = unsafe {
            CreateFileMappingW(h, std::ptr::null(), PAGE_READONLY, (len64 >> 32) as u32, len64 as u32, std::ptr::null())
        };
        if map.is_null() {
            return Err(MapError::Io);
        }
        // SAFETY: `map` is a valid read-only section of `len` bytes.
        let view = unsafe { MapViewOfFile(map, FILE_MAP_READ, 0, 0, len) };
        // SAFETY: `map` is uniquely owned here and closed immediately once the view is created.
        let _ = unsafe { CloseHandle(map) };
        if view.Value.is_null() {
            return Err(MapError::Io);
        }
        Ok(TempMapped { ptr: view.Value, len, keep: None })
    }

    /// Borrows a view into an already-sealed `Arc<Mapped>` without creating a second OS mapping.
    pub(crate) fn from_mapped_arc(m: std::sync::Arc<Mapped>) -> TempMapped {
        TempMapped { ptr: m.as_ptr() as *mut c_void, len: m.len(), keep: Some(m) }
    }
}

impl Deref for TempMapped {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes until `drop`; `0 < len <= isize::MAX`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for TempMapped {
    fn drop(&mut self) {
        if self.keep.is_some() {
            return; // a view into a `Mapped` this does not own
        }
        // SAFETY: unmaps only the temporary mapping; never closes the caller's `File`.
        let _ = unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.ptr },
            )
        };
    }
}

/// RAII wrapper around a Windows file-mapping section handle (`CreateFileMappingW`) kept during `StagedMapped` verification so `seal()`
/// can remap the exact same section without re-opening the path, and any error or panic deterministically closes the handle.
struct OwnedSection(windows_sys::Win32::Foundation::HANDLE);

impl Drop for OwnedSection {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a valid non-null section handle owned uniquely by `OwnedSection`.
        let _ = unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

/// A read-only mapping in its pre-seal verification/hashing phase (loading thread only; neither `Send` nor `Sync`).
///
/// The caller validates headers, invariants, and any file SHA-256 through `&StagedMapped`, then consumes it via `seal(self) -> Mapped`.
/// Rust's move semantics guarantee at compile time that no `&[u8]` derived from `StagedMapped` can outlive `seal()`, and that the long-lived
/// `Mapped` returned afterwards retains no open file descriptor or section handle (on Windows it keeps the checked `File` handle, `Mapped`).
pub(crate) struct StagedMapped {
    pub(super) ptr: *mut c_void,
    len: usize,
    section: OwnedSection,
    file: std::fs::File,
}

impl StagedMapped {
    /// `open_bounded` without a cap (test-only uncapped helper): with no cap `TooLarge` can only mean past `isize::MAX`.
    ///
    /// # Safety
    /// As `open_bounded`.
    #[cfg(test)]
    pub(crate) unsafe fn open(path: &Path) -> Result<StagedMapped, MapError> {
        // SAFETY: the caller's promise, passed on.
        unsafe { Self::open_bounded(path, None) }
    }

    /// Maps the regular file at `path` read-only for verification before `seal()`.
    ///
    /// # Safety
    /// The file must not be truncated or rewritten in place while the mapping (or the `Mapped` produced by `seal()`) is alive.
    pub(crate) unsafe fn open_bounded(path: &Path, max: Option<u64>) -> Result<StagedMapped, MapError> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};
        let (f, len) = open_regular_file(path, max)?;
        let len64 = len as u64;
        let h = f.as_raw_handle();
        // SAFETY: a valid read-only handle; the size is the checked non-zero length of the file; no name, default security.
        let map = unsafe {
            CreateFileMappingW(h, std::ptr::null(), PAGE_READONLY, (len64 >> 32) as u32, len64 as u32, std::ptr::null())
        };
        if map.is_null() {
            return Err(MapError::Io);
        }
        let section = OwnedSection(map);
        // SAFETY: `section.0` is the mapping object just created, of `len` bytes; the view is exactly those bytes from offset 0.
        let view = unsafe { MapViewOfFile(section.0, FILE_MAP_READ, 0, 0, len) };
        if view.Value.is_null() {
            // `section` and `f` drop here and close their handles.
            return Err(MapError::Io);
        }
        Ok(StagedMapped { ptr: view.Value, len, section, file: f })
    }

    /// Consumes the staged mapping, closes any staged descriptor/section handle, makes a best-effort release of post-verification
    /// page-table entries back to the OS page cache / Standby List, and returns a valid immutable `Mapped` handle.
    ///
    /// Infallible and silent (Privacy R2: zero logs, paths, or errno): mapping validity and handle release are guaranteed, whereas
    /// resident-page reclamation is best-effort. On Linux, `madvise(MADV_DONTNEED)` failures (e.g. `EINVAL` on locked pages) are
    /// ignored while keeping the valid mapping; on Apple/BSD and Windows, the fresh view is mapped **first** while the old mapping
    /// stays live (SEC-RSS-01), and if remapping fails, the existing valid mapping is retained (without clearing its resident PTEs)
    /// while the descriptor/section handle is still closed.
    pub(crate) fn seal(self) -> Mapped {
        use windows_sys::Win32::System::Memory::{
            FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
        };
        let me = ManuallyDrop::new(self);
        let old_ptr = me.ptr;
        let len = me.len;
        // SAFETY: `me` is wrapped in `ManuallyDrop`, so moving `me.section` and `me.file` out via `ptr::read` takes unique ownership once.
        let section = unsafe { std::ptr::read(&me.section) };
        let file = unsafe { std::ptr::read(&me.file) };
        #[cfg(test)]
        let injected_fail = take_remap_fail_for_test();
        #[cfg(not(test))]
        let injected_fail = false;
        // SAFETY: `section.0` is the checked read-only section of `len` bytes.
        // Map-new-first while `old_ptr` is still live so a remap failure cannot leave a dangling pointer (SEC-RSS-01).
        let new_ptr = if injected_fail {
            std::ptr::null_mut()
        } else {
            unsafe { MapViewOfFile(section.0, FILE_MAP_READ, 0, 0, len).Value }
        };
        let ptr = if !new_ptr.is_null() {
            // SAFETY: `old_ptr` is live and non-overlapping with `new_ptr`; unmap it once.
            let _ = unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: old_ptr }) };
            new_ptr
        } else {
            old_ptr
        };
        drop(section);
        Mapped { ptr, len, _file: file }
    }
}

impl Deref for StagedMapped {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes until `seal` or `drop`; `len <= isize::MAX` (`checked_len`).
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for StagedMapped {
    fn drop(&mut self) {
        // SAFETY: exactly the view `MapViewOfFile` returned, unmapped once (`section` drops afterwards).
        let _ = unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.ptr },
            )
        };
    }
}

/// A whole file mapped read-only, sealed after verification. Keeps the checked `File` handle (`FILE_SHARE_READ` only)
/// until dropped after the view is unmapped so the file cannot be opened for writing while mapped.
pub(crate) struct Mapped {
    pub(super) ptr: *mut c_void,
    len: usize,
    _file: std::fs::File,
}

// SAFETY: this handle only reads, so sharing it between threads is a plain shared read.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Deref for Mapped {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes until `drop`; `len <= isize::MAX` (`checked_len`).
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: exactly the view `MapViewOfFile` returned, unmapped once.
        let _ = unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.ptr },
            )
        };
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed marker for element types whose all-zero bit pattern is valid (`AnonBuf` elements).
pub(crate) trait Zeroable: sealed::Sealed + Copy {
    const ZERO: Self;
}

impl Zeroable for u8 {
    const ZERO: Self = 0;
}
impl Zeroable for u32 {
    const ZERO: Self = 0;
}
impl Zeroable for f32 {
    const ZERO: Self = 0.0;
}
impl Zeroable for f64 {
    const ZERO: Self = 0.0;
}

/// Exact-sized zero-initialized buffer.
pub(crate) struct AnonBuf<T: Zeroable> {
    buf: Box<[T]>,
}

impl<T: Zeroable> AnonBuf<T> {
    /// Allocate a zeroed buffer of `len` elements.
    /// Returns `None` on byte-size overflow, `byte_len > isize::MAX`, or allocation failure.
    pub(crate) fn try_new_zeroed(len: usize) -> Option<AnonBuf<T>> {
        const {
            assert!(std::mem::align_of::<T>() <= 4096);
            assert!(std::mem::size_of::<T>() > 0);
        }
        let byte_len = len.checked_mul(std::mem::size_of::<T>())?;
        if byte_len > isize::MAX as usize {
            return None;
        }
        let mut v = Vec::new();
        v.try_reserve_exact(len).ok()?;
        v.resize(len, T::ZERO);
        Some(AnonBuf { buf: v.into_boxed_slice() })
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.buf
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.buf
    }
}

impl<T: Zeroable> Deref for AnonBuf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Zeroable> DerefMut for AnonBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    /// Counts `(valid_pages, total_pages)` in the process Working Set across `[ptr, ptr + len)` via `K32QueryWorkingSetEx`.
    pub(crate) fn windows_working_set_valid_pages(ptr: *const u8, len: usize) -> (usize, usize) {
        use std::ffi::c_void;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct WorkingSetExInfo {
            virtual_address: *mut c_void,
            virtual_attributes: usize,
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32QueryWorkingSetEx(hprocess: HANDLE, pv: *mut c_void, cb: u32) -> i32;
        }

        let mut si = std::mem::MaybeUninit::<SYSTEM_INFO>::zeroed();
        // SAFETY: `si` points to a valid `SYSTEM_INFO`.
        let page = unsafe {
            GetSystemInfo(si.as_mut_ptr());
            si.assume_init().dwPageSize.max(4096) as usize
        };
        let base = (ptr as usize) & !(page - 1);
        let end = (ptr as usize + len).div_ceil(page) * page;
        let total = (end - base) / page;
        let mut info: Vec<WorkingSetExInfo> = (0..total)
            .map(|i| WorkingSetExInfo { virtual_address: (base + i * page) as *mut c_void, virtual_attributes: 0 })
            .collect();
        // SAFETY: `info` is a valid contiguous array of `WorkingSetExInfo`; `cb` is its exact byte length.
        let ok = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr() as *mut c_void,
                (info.len() * std::mem::size_of::<WorkingSetExInfo>()) as u32,
            )
        };
        assert_ne!(ok, 0, "K32QueryWorkingSetEx failed");
        let valid = info.iter().filter(|e| (e.virtual_attributes & 1) != 0).count();
        (valid, total)
    }
}
