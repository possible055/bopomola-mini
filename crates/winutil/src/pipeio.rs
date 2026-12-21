use crate::fs::OwnedSd;
use crate::token::{self, Facts};
use bopomola_protocol as proto;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::time::Instant;
use windows::core::PWSTR;
use windows::Win32::Foundation::{
    CloseHandle, ERROR_BROKEN_PIPE, ERROR_INVALID_DATA, ERROR_IO_PENDING, ERROR_OPERATION_ABORTED, ERROR_SUCCESS,
    ERROR_TIMEOUT, HANDLE, WAIT_OBJECT_0,
};
use windows::Win32::Globalization::{CompareStringOrdinal, CSTR_EQUAL};
use windows::Win32::Security::Authorization::{GetSecurityInfo, SE_KERNEL_OBJECT};
use windows::Win32::Security::{OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, TOKEN_QUERY};
use windows::Win32::Storage::FileSystem::{
    ReadFile, WriteFile, FILE_FLAGS_AND_ATTRIBUTES, FILE_FLAG_OVERLAPPED, SECURITY_IDENTIFICATION,
    SECURITY_SQOS_PRESENT,
};
use windows::Win32::System::Pipes::{GetNamedPipeServerProcessId, GetNamedPipeServerSessionId};
use windows::Win32::System::Threading::{
    CreateEventW, OpenProcess, OpenProcessToken, QueryFullProcessImageNameW, ResetEvent, WaitForSingleObject, INFINITE,
    PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};

/// `FILE_READ_DATA | FILE_WRITE_DATA | SYNCHRONIZE | READ_CONTROL`: matches the pipe DACL for AppContainer clients.
pub const PIPE_ACCESS: u32 = 0x0000_0001 | 0x0000_0002 | 0x0010_0000 | 0x0002_0000;
pub const PIPE_FLAGS: FILE_FLAGS_AND_ATTRIBUTES =
    FILE_FLAGS_AND_ATTRIBUTES(FILE_FLAG_OVERLAPPED.0 | SECURITY_SQOS_PRESENT.0 | SECURITY_IDENTIFICATION.0);

pub const ERR_TIMEOUT: u32 = ERROR_TIMEOUT.0;
pub const ERR_BAD_DATA: u32 = ERROR_INVALID_DATA.0;

pub fn pipe_owner(h: HANDLE) -> Option<Vec<u8>> {
    let mut owner = PSID::default();
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: `GetSecurityInfo` writes `owner` pointing into `sd`; `OwnedSd` frees `sd` on drop.
    let rc = unsafe {
        GetSecurityInfo(
            h,
            SE_KERNEL_OBJECT,
            OWNER_SECURITY_INFORMATION,
            Some(&mut owner),
            None,
            None,
            None,
            Some(&mut sd),
        )
    };
    let _sd = OwnedSd(sd);
    if rc != ERROR_SUCCESS {
        return None;
    }
    // SAFETY: `owner` points into `_sd`, which stays alive for this call.
    unsafe { token::sid_bytes(owner) }
}

pub fn server_token_ok(me: &Facts, p: HANDLE) -> bool {
    let mut t = HANDLE::default();
    // SAFETY: valid out pointer; closed below.
    if unsafe { OpenProcessToken(p, TOKEN_QUERY, &mut t) }.is_err() {
        return false;
    }
    let f = token::facts(t);
    // SAFETY: opened above.
    unsafe {
        let _ = CloseHandle(t);
    }
    f.is_some_and(|f| {
        f.user == me.user && f.integrity == token::MEDIUM_RID && f.app_container.is_none() && !f.restricted
    })
}

pub fn image_ok(expected_host: &Path, p: HANDLE) -> bool {
    let mut buf = vec![0u16; 32_768];
    let mut n = buf.len() as u32;
    // SAFETY: `buf` holds `n` UTF-16 units.
    if unsafe { QueryFullProcessImageNameW(p, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut n) }.is_err() {
        return false;
    }
    let want: Vec<u16> = expected_host.as_os_str().encode_wide().collect();
    // SAFETY: two live slices.
    unsafe { CompareStringOrdinal(&buf[..n as usize], &want, true) == CSTR_EQUAL }
}

pub fn verify_host_pipe(me: &Facts, h: HANDLE, expected_host: &Path, allow_app_container: bool) -> bool {
    let mut session = u32::MAX;
    // SAFETY: valid out pointer.
    let same_session = unsafe { GetNamedPipeServerSessionId(h, &mut session) }.is_ok() && session == me.session;
    if !same_session || pipe_owner(h).as_deref() != Some(me.user.as_slice()) {
        return false;
    }
    if allow_app_container && me.app_container.is_some() {
        return true;
    }
    let mut pid = 0u32;
    // SAFETY: valid out pointer.
    if unsafe { GetNamedPipeServerProcessId(h, &mut pid) }.is_err() || pid == 0 {
        return false;
    }
    // SAFETY: query-only process handle, closed below.
    let Ok(p) = (unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }) else {
        return false;
    };
    let ok = server_token_ok(me, p) && image_ok(expected_host, p);
    // SAFETY: opened above.
    unsafe {
        let _ = CloseHandle(p);
    }
    ok
}

/// The Win32 code inside an `HRESULT_FROM_WIN32` error (any other HRESULT as its bits).
pub fn win32(e: &windows_core::Error) -> u32 {
    let h = e.code().0 as u32;
    if h & 0xFFFF_0000 == 0x8007_0000 {
        h & 0xFFFF
    } else {
        h
    }
}

/// Milliseconds left until `deadline` (INFINITE without one).
fn wait_ms(deadline: Option<Instant>) -> u32 {
    match deadline {
        None => INFINITE,
        Some(d) => d.saturating_duration_since(Instant::now()).as_millis().min(u128::from(INFINITE - 1)) as u32,
    }
}

/// A pipe handle and the manual-reset event its overlapped operations wait on; both are closed on drop.
pub struct Pipe {
    h: HANDLE,
    ev: HANDLE,
}

// SAFETY: the handles are plain kernel handles; a `Pipe` is used by one thread at a time (moved into the host's instance thread, or
// held by the client thread's link).
unsafe impl Send for Pipe {}

impl Drop for Pipe {
    fn drop(&mut self) {
        // SAFETY: owned handles, closed once.
        unsafe {
            let _ = CloseHandle(self.h);
            let _ = CloseHandle(self.ev);
        }
    }
}

impl Pipe {
    /// Takes ownership of `h`, which was opened for overlapped I/O (it is closed here when no event can be made).
    pub fn new(h: HANDLE) -> Option<Pipe> {
        // SAFETY: an unnamed manual-reset event.
        match unsafe { CreateEventW(None, true, false, None) } {
            Ok(ev) => Some(Pipe { h, ev }),
            Err(_) => {
                // SAFETY: owned, closed once.
                unsafe {
                    let _ = CloseHandle(h);
                }
                None
            }
        }
    }

    pub fn handle(&self) -> HANDLE {
        self.h
    }

    pub fn event(&self) -> HANDLE {
        self.ev
    }

    /// One overlapped operation started by `start`, waited for until `deadline`. On a timeout the operation is cancelled and its
    /// completion awaited before this returns, so `ov` and the caller's buffer outlive it.
    fn io(
        &self,
        deadline: Option<Instant>,
        start: impl FnOnce(*mut OVERLAPPED) -> windows_core::Result<()>,
    ) -> Result<usize, u32> {
        let mut ov = OVERLAPPED { hEvent: self.ev, ..Default::default() };
        // SAFETY: `ov` and the buffer captured by `start` stay alive until the operation has completed or its cancellation has.
        unsafe {
            let _ = ResetEvent(self.ev);
            if let Err(e) = start(&mut ov) {
                let c = win32(&e);
                if c != ERROR_IO_PENDING.0 {
                    return Err(c);
                }
            }
            if WaitForSingleObject(self.ev, wait_ms(deadline)) != WAIT_OBJECT_0 {
                let _ = CancelIoEx(self.h, Some(&ov));
                let mut n = 0u32;
                return match GetOverlappedResult(self.h, &ov, &mut n, true) {
                    Ok(()) if n > 0 => Ok(n as usize),
                    Ok(()) => Err(ERROR_BROKEN_PIPE.0),
                    Err(e) => {
                        let code = win32(&e);
                        if code == ERROR_OPERATION_ABORTED.0 {
                            Err(ERR_TIMEOUT)
                        } else {
                            Err(code)
                        }
                    }
                };
            }
            let mut n = 0u32;
            GetOverlappedResult(self.h, &ov, &mut n, false).map_err(|e| win32(&e))?;
            Ok(n as usize)
        }
    }

    pub fn read_exact(&self, buf: &mut [u8], deadline: Option<Instant>) -> Result<(), u32> {
        self.read_counted(buf, deadline).map_err(|(code, _)| code)
    }

    /// `read_exact`; a failure also says how many bytes of `buf` were filled (taken off the pipe) before it.
    fn read_counted(&self, buf: &mut [u8], deadline: Option<Instant>) -> Result<(), (u32, usize)> {
        let mut at = 0;
        while at < buf.len() {
            let rest = &mut buf[at..];
            // SAFETY: `rest` is borrowed for the whole operation (see `io`).
            let n = self
                .io(deadline, |ov| unsafe { ReadFile(self.h, Some(rest), None, Some(ov)) })
                .map_err(|code| (code, at))?;
            if n == 0 {
                return Err((ERROR_BROKEN_PIPE.0, at));
            }
            at += n;
        }
        Ok(())
    }

    pub fn write_all(&self, buf: &[u8], deadline: Option<Instant>) -> Result<(), u32> {
        let mut at = 0;
        while at < buf.len() {
            let rest = &buf[at..];
            // SAFETY: `rest` is borrowed for the whole operation (see `io`).
            let n = self.io(deadline, |ov| unsafe { WriteFile(self.h, Some(rest), None, Some(ov)) })?;
            if n == 0 {
                return Err(ERROR_BROKEN_PIPE.0);
            }
            at += n;
        }
        Ok(())
    }

    /// One whole message: the four length bytes are checked before the rest is allocated and read.
    pub fn read_frame(&self, deadline: Option<Instant>) -> Result<Vec<u8>, u32> {
        self.read_frame_counted(deadline).map_err(|(code, _)| code)
    }

    /// `read_frame`; a failure also says how many bytes of the message were taken off the pipe before it (0: the stream still stands at a message boundary).
    pub fn read_frame_counted(&self, deadline: Option<Instant>) -> Result<Vec<u8>, (u32, usize)> {
        let mut prefix = [0u8; 4];
        self.read_counted(&mut prefix, deadline)?;
        let n = proto::frame_len(prefix).ok_or((ERR_BAD_DATA, 4))?;
        let mut f = vec![0u8; n];
        f[..4].copy_from_slice(&prefix);
        self.read_counted(&mut f[4..], deadline).map_err(|(code, read)| (code, 4 + read))?;
        Ok(f)
    }
}
