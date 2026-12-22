//! The COM boundary wrapper (docs/spec/windows-tip.md §3.9). Every COM method body, every `Dll*` export, every
//! `IClassFactory` method and `DoEditSession` runs inside it: a silent panic hook installed on first entry (`DllMain` does nothing, so it
//! cannot be installed there), `catch_unwind`, and a bare failure code. Failures are `Error::from_hresult`, never an error with a message
//! (which would hang an `IErrorInfo` on the thread or hand text to a debugger).
use windows::Win32::Foundation::{E_OUTOFMEMORY, SysAllocStringLen};
use windows::core::BSTR;
use windows_core::{Error, Result};

pub use bopomola_winutil::guard::{fail, run_with as run};

/// Non-panicking `BSTR` allocation from UTF-16 code units, returning `E_OUTOFMEMORY` on OOM (W8-03).
pub fn alloc_bstr_units(units: &[u16]) -> Result<BSTR> {
    if units.is_empty() {
        return Ok(BSTR::new());
    }
    if u32::try_from(units.len()).is_err() {
        return Err(Error::from_hresult(E_OUTOFMEMORY));
    }
    // SAFETY: `units` is a valid non-empty UTF-16 slice whose length fits in `u32`.
    let bstr = unsafe { SysAllocStringLen(Some(units)) };
    if bstr.is_empty() {
        return Err(Error::from_hresult(E_OUTOFMEMORY));
    }
    Ok(bstr)
}

/// Non-panicking `BSTR` allocation from a UTF-8 string slice.
pub fn alloc_bstr_str(s: &str) -> Result<BSTR> {
    let units: Vec<u16> = s.encode_utf16().collect();
    alloc_bstr_units(&units)
}

/// The default wrapper: after a caught panic the host is told to reset this connection's state (discard) and the connection closes.
pub fn com<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    com_with(f, || {})
}

/// `com` plus the instance's own cleanup (it drops the composition object it holds).
pub fn com_with<T>(f: impl FnOnce() -> Result<T>, cleanup: impl FnOnce()) -> Result<T> {
    run(Err(fail()), f, || {
        crate::link::client::reset_after_panic();
        cleanup();
    })
}
