//! Silent panic boundary helpers (R2: a panic payload may carry user keystrokes, so nothing is printed).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Once;
use windows::Win32::Foundation::E_FAIL;
use windows_core::Error;

/// Installs a process-wide silent panic hook once so user keystrokes never leak to stderr or debuggers.
pub fn install_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| std::panic::set_hook(Box::new(|_| {})));
}

/// Bare `E_FAIL` with no message and no `IErrorInfo`.
pub fn fail() -> Error {
    Error::from_hresult(E_FAIL)
}

/// Runs `f`; on panic returns `fail`.
pub fn run<T>(fail: T, f: impl FnOnce() -> T) -> T {
    install_hook();
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fail)
}

/// Runs `f`; on panic runs `cleanup` (itself guarded) and returns `fail`.
pub fn run_with<T>(fail: T, f: impl FnOnce() -> T, cleanup: impl FnOnce()) -> T {
    install_hook();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            let _ = catch_unwind(AssertUnwindSafe(cleanup));
            fail
        }
    }
}
