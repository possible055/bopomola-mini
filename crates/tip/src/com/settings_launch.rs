//! Safe launch of sibling `shanjie-settings.exe` (W1-01, W8-01) and `ITfFunctionProvider` /
//! `ITfFunction` / `ITfFnConfigure` implementations for `TextService`.
use super::dll;
use super::service::TextService_Impl;
use crate::guard;
use crate::guids::{CLSID_SHANJIE, LANGID_ZH_TW, PROFILE_SHANJIE};
use crate::token;
use std::os::windows::ffi::OsStrExt;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::core::{BSTR, PCWSTR};
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ACCESS_DENIED, E_ACCESSDENIED, E_INVALIDARG, E_NOINTERFACE, HANDLE, HWND,
};
use windows::Win32::Security::{TOKEN_DUPLICATE, TOKEN_QUERY};
use windows::Win32::System::Environment::{CreateEnvironmentBlock, DestroyEnvironmentBlock};
use windows::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetCurrentProcess, InitializeProcThreadAttributeList,
    OpenProcessToken, UpdateProcThreadAttribute, CREATE_BREAKAWAY_FROM_JOB, CREATE_UNICODE_ENVIRONMENT,
    EXTENDED_STARTUPINFO_PRESENT, LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_CREATION_FLAGS, PROCESS_INFORMATION,
    PROC_THREAD_ATTRIBUTE_DESKTOP_APP_POLICY, STARTUPINFOEXW, STARTUPINFOW,
};
use windows::Win32::UI::TextServices::{
    ITfFnConfigure, ITfFnConfigure_Impl, ITfFunction, ITfFunctionProvider_Impl, ITfFunction_Impl,
};
use windows_core::{Error, IUnknown, IUnknownImpl, Interface, Result, GUID};

const FLAG_CREATE_UNICODE_ENVIRONMENT: u32 = CREATE_UNICODE_ENVIRONMENT.0;
const FLAG_CREATE_BREAKAWAY_FROM_JOB: u32 = CREATE_BREAKAWAY_FROM_JOB.0;
const FLAG_EXTENDED_STARTUPINFO_PRESENT: u32 = EXTENDED_STARTUPINFO_PRESENT.0;
const WIN32_ERROR_ACCESS_DENIED: u32 = ERROR_ACCESS_DENIED.0;

/// `PROCESS_CREATION_DESKTOP_APP_BREAKAWAY_OVERRIDE` (`WinBase.h`): breaks a packaged Medium caller's child out of the MSIX container.
const PROCESS_CREATION_DESKTOP_APP_BREAKAWAY_OVERRIDE: u32 = 4;
const SHOW_RATE_LIMIT: Duration = Duration::from_secs(2);
static LAST_SHOW: Mutex<Option<Instant>> = Mutex::new(None);

/// Computes the primary `CreateProcessW` flags for launching `shanjie-settings.exe`:
/// always `CREATE_UNICODE_ENVIRONMENT | CREATE_BREAKAWAY_FROM_JOB`, plus
/// `EXTENDED_STARTUPINFO_PRESENT` when the caller has package identity (to attach
/// `PROC_THREAD_ATTRIBUTE_DESKTOP_APP_POLICY = PROCESS_CREATION_DESKTOP_APP_BREAKAWAY_OVERRIDE`).
pub(crate) const fn settings_launch_flags(packaged: bool) -> u32 {
    let base = FLAG_CREATE_UNICODE_ENVIRONMENT | FLAG_CREATE_BREAKAWAY_FROM_JOB;
    if packaged {
        base | FLAG_EXTENDED_STARTUPINFO_PRESENT
    } else {
        base
    }
}

/// Computes fallback `CreateProcessW` flags when the primary launch fails with `last_err`.
///
/// Only `ERROR_ACCESS_DENIED` (5) — returned when the caller lives in a Job Object without
/// `JOB_OBJECT_LIMIT_BREAKAWAY_OK` — triggers a single retry with `CREATE_BREAKAWAY_FROM_JOB`
/// stripped while preserving `CREATE_UNICODE_ENVIRONMENT` (and `EXTENDED_STARTUPINFO_PRESENT`
/// when `packaged`). Every other error code returns `None` (no retry).
pub(crate) const fn settings_launch_fallback_flags(packaged: bool, last_err: u32) -> Option<u32> {
    if last_err != WIN32_ERROR_ACCESS_DENIED {
        return None;
    }
    Some(settings_launch_flags(packaged) & !FLAG_CREATE_BREAKAWAY_FROM_JOB)
}

fn configure_display_name() -> &'static str {
    "善解 Mini 設定"
}

/// W1-01 / W8-01 caller token allowlist for launching `shanjie-settings.exe`:
/// rejects service accounts, session 0, elevated, non-Medium integrity, AppContainer, and restricted tokens.
/// Packaged Medium callers (e.g. Windows Settings, packaged Notepad) are allowed and broken out via `DESKTOP_APP_POLICY`.
pub(crate) fn token_allows_settings(f: &token::Facts) -> bool {
    !token::is_service_account(&f.user)
        && f.session != 0
        && !f.elevated
        && f.integrity == token::MEDIUM_RID
        && f.app_container.is_none()
        && !f.restricted
}

/// Cached per-process token check used to hide/disable the candidate window settings gear button (W8-01).
/// `launch_settings()` still re-enforces `token_allows_settings()` unconditionally on every call.
pub(crate) fn can_launch_settings() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| token::process_facts().is_some_and(|f| token_allows_settings(&f)))
}

/// 2-second rate limiter shared by `ITfFnConfigure::Show` and the candidate window gear button (W8-01).
fn rate_limit_allow(last: &mut Option<Instant>, now: Instant) -> bool {
    if last.is_some_and(|t| now.saturating_duration_since(t) < SHOW_RATE_LIMIT) {
        return false;
    }
    *last = Some(now);
    true
}

/// Launches sibling `shanjie-settings.exe` safely (WIN-W1 §1.5, W1-01, WIN-W8 §1.2, W8-01).
/// Shared single entry point for BOTH `ITfFnConfigure::Show` AND the candidate window settings gear button.
pub(crate) fn launch_settings() -> Result<()> {
    // 1. Strict caller token gate (unconditionally enforced even on spoofed clicks).
    let Some(f) = token::process_facts() else {
        return Err(Error::from_hresult(E_ACCESSDENIED));
    };
    if !token_allows_settings(&f) {
        return Err(Error::from_hresult(E_ACCESSDENIED));
    }

    // 2. 2-second rate limit so repeated clicks/calls cannot spawn a storm of settings processes.
    {
        let mut last = LAST_SHOW.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !rate_limit_allow(&mut last, Instant::now()) {
            return Ok(());
        }
    }

    // 3. Strictly resolve `<dll_dir>\shanjie-settings.exe` from this DLL's own path.
    let dir = dll::module_path().and_then(|p| p.parent().map(|d| d.to_path_buf())).ok_or_else(guard::fail)?;
    let exe = dir.join(bopomola_protocol::ids::IDS.settings_exe);
    let app_w: Vec<u16> = exe.as_os_str().encode_wide().chain([0]).collect();
    let dir_w: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();

    // 4. Build a clean user environment block (no host app env vars inherited).
    let mut htok = HANDLE::default();
    // SAFETY: pseudo handle of current process; closed below.
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &mut htok) }
        .map_err(|_| guard::fail())?;
    let mut env_block: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: `htok` has TOKEN_QUERY | TOKEN_DUPLICATE; `bInherit = false`; freed with `DestroyEnvironmentBlock`.
    let env_ok = unsafe { CreateEnvironmentBlock(&mut env_block, Some(htok), false) };
    // SAFETY: token opened above.
    unsafe {
        let _ = CloseHandle(htok);
    }
    if env_ok.is_err() || env_block.is_null() {
        return Err(guard::fail());
    }

    let packaged = token::has_package();
    let mut pi = PROCESS_INFORMATION::default();
    let primary_flags = PROCESS_CREATION_FLAGS(settings_launch_flags(packaged));

    // SAFETY: NUL-terminated paths, live environment block (freed below), bInheritHandles = FALSE, no untrusted arguments.
    // Caller guarantees `startup_info` (and any referenced attribute list when `packaged`) stays valid across both attempts.
    let spawn = |startup_info: &STARTUPINFOW, pi: &mut PROCESS_INFORMATION| -> bool {
        unsafe {
            if CreateProcessW(
                PCWSTR(app_w.as_ptr()),
                None,
                None,
                None,
                false,
                primary_flags,
                Some(env_block),
                PCWSTR(dir_w.as_ptr()),
                startup_info,
                pi,
            )
            .is_ok()
            {
                return true;
            }
            // Capture last-error immediately before `DeleteProcThreadAttributeList` or `DestroyEnvironmentBlock` can clobber it.
            let last_err = GetLastError().0;
            let Some(fallback_flags) = settings_launch_fallback_flags(packaged, last_err) else {
                return false;
            };
            *pi = PROCESS_INFORMATION::default();
            CreateProcessW(
                PCWSTR(app_w.as_ptr()),
                None,
                None,
                None,
                false,
                PROCESS_CREATION_FLAGS(fallback_flags),
                Some(env_block),
                PCWSTR(dir_w.as_ptr()),
                startup_info,
                pi,
            )
            .is_ok()
        }
    };

    let started = if packaged {
        // SAFETY: attribute list is initialized, updated with live `policy`, used while live, and always deleted before returning.
        unsafe {
            let mut size = 0usize;
            let _ = InitializeProcThreadAttributeList(None, 1, None, &mut size);
            let mut list_buf = vec![0usize; size.div_ceil(std::mem::size_of::<usize>()).max(1)];
            let list = LPPROC_THREAD_ATTRIBUTE_LIST(list_buf.as_mut_ptr().cast());
            let mut policy = PROCESS_CREATION_DESKTOP_APP_BREAKAWAY_OVERRIDE;
            if InitializeProcThreadAttributeList(Some(list), 1, None, &mut size).is_ok() {
                let ok = UpdateProcThreadAttribute(
                    list,
                    0,
                    PROC_THREAD_ATTRIBUTE_DESKTOP_APP_POLICY as usize,
                    Some((&mut policy as *mut u32).cast()),
                    std::mem::size_of::<u32>(),
                    None,
                    None,
                )
                .is_ok()
                    && {
                        let si = STARTUPINFOEXW {
                            StartupInfo: STARTUPINFOW {
                                cb: std::mem::size_of::<STARTUPINFOEXW>() as u32,
                                ..Default::default()
                            },
                            lpAttributeList: list,
                        };
                        spawn(&si.StartupInfo, &mut pi)
                    };
                DeleteProcThreadAttributeList(list);
                ok
            } else {
                false
            }
        }
    } else {
        let si = STARTUPINFOW { cb: std::mem::size_of::<STARTUPINFOW>() as u32, ..Default::default() };
        spawn(&si, &mut pi)
    };

    // SAFETY: allocated by `CreateEnvironmentBlock` above.
    unsafe {
        let _ = DestroyEnvironmentBlock(env_block);
    }

    if !started {
        return Err(guard::fail());
    }
    // SAFETY: process/thread handles returned by `CreateProcessW`.
    unsafe {
        let _ = CloseHandle(pi.hThread);
        let _ = CloseHandle(pi.hProcess);
    }
    Ok(())
}

impl ITfFunctionProvider_Impl for TextService_Impl {
    fn GetType(&self) -> Result<GUID> {
        guard::com(|| Ok(CLSID_SHANJIE))
    }

    fn GetDescription(&self) -> Result<BSTR> {
        guard::com(|| Ok(BSTR::from(configure_display_name())))
    }

    fn GetFunction(&self, rguid: *const GUID, riid: *const GUID) -> Result<IUnknown> {
        guard::com(|| {
            if rguid.is_null() || riid.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            // SAFETY: checked non-null; TSF passes valid GUID pointers.
            let (g, iid) = unsafe { (*rguid, *riid) };
            if g != GUID::zeroed() && g != CLSID_SHANJIE {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            if iid != ITfFnConfigure::IID && iid != ITfFunction::IID && iid != IUnknown::IID {
                return Err(Error::from_hresult(E_NOINTERFACE));
            }
            let cfg: ITfFnConfigure = self.to_interface();
            Ok(cfg.into())
        })
    }
}

impl ITfFunction_Impl for TextService_Impl {
    fn GetDisplayName(&self) -> Result<BSTR> {
        guard::com(|| Ok(BSTR::from(configure_display_name())))
    }
}

impl ITfFnConfigure_Impl for TextService_Impl {
    fn Show(&self, _hwndparent: HWND, langid: u16, rguidprofile: *const GUID) -> Result<()> {
        guard::com(|| {
            if langid != LANGID_ZH_TW || rguidprofile.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            // SAFETY: checked non-null; TSF passes a valid GUID pointer.
            let profile = unsafe { *rguidprofile };
            if profile != PROFILE_SHANJIE && profile != GUID::zeroed() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            launch_settings()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_flags_include_breakaway_and_unicode_env() {
        let unpackaged = settings_launch_flags(false);
        assert_eq!(unpackaged, FLAG_CREATE_UNICODE_ENVIRONMENT | FLAG_CREATE_BREAKAWAY_FROM_JOB);
        assert_eq!(unpackaged & FLAG_EXTENDED_STARTUPINFO_PRESENT, 0);

        let packaged = settings_launch_flags(true);
        assert_eq!(
            packaged,
            FLAG_CREATE_UNICODE_ENVIRONMENT | FLAG_CREATE_BREAKAWAY_FROM_JOB | FLAG_EXTENDED_STARTUPINFO_PRESENT
        );
    }

    #[test]
    fn error_access_denied_retries_without_job_breakaway_and_preserves_other_flags() {
        let fallback_unpackaged = settings_launch_fallback_flags(false, WIN32_ERROR_ACCESS_DENIED);
        assert_eq!(fallback_unpackaged, Some(FLAG_CREATE_UNICODE_ENVIRONMENT));
        assert_eq!(fallback_unpackaged.unwrap() & FLAG_CREATE_BREAKAWAY_FROM_JOB, 0);
        assert_eq!(fallback_unpackaged.unwrap() & FLAG_EXTENDED_STARTUPINFO_PRESENT, 0);

        let fallback_packaged = settings_launch_fallback_flags(true, WIN32_ERROR_ACCESS_DENIED);
        assert_eq!(fallback_packaged, Some(FLAG_CREATE_UNICODE_ENVIRONMENT | FLAG_EXTENDED_STARTUPINFO_PRESENT));
        assert_eq!(fallback_packaged.unwrap() & FLAG_CREATE_BREAKAWAY_FROM_JOB, 0);
    }

    #[test]
    fn non_access_denied_errors_never_retry() {
        for &err in &[0u32, 1, 2, 3, 4, 6, 87, 193, 740, u32::MAX] {
            assert_eq!(settings_launch_fallback_flags(false, err), None, "unpackaged must not retry on error {err}");
            assert_eq!(settings_launch_fallback_flags(true, err), None, "packaged must not retry on error {err}");
        }
    }

    fn well_known_sid_bytes(kind: windows::Win32::Security::WELL_KNOWN_SID_TYPE) -> Vec<u8> {
        use windows::Win32::Security::{CreateWellKnownSid, PSID};
        let mut buf = vec![0u8; 68];
        let mut sz = buf.len() as u32;
        // SAFETY: valid buffer for well-known SID.
        unsafe { CreateWellKnownSid(kind, None, Some(PSID(buf.as_mut_ptr().cast())), &mut sz) }
            .expect("CreateWellKnownSid");
        buf.truncate(sz as usize);
        buf
    }

    /// W8-01 / §3.1: verifies all 6 unauthorized caller token classes are rejected by `token_allows_settings`
    /// and that the shared 2-second rate limiter throttles rapid clicks.
    #[test]
    fn launch_settings_rejects_six_token_classes_and_throttles_2s() {
        use windows::Win32::Security::WinLocalSystemSid;
        let own = token::process_facts().expect("process token facts");
        let base = token::Facts {
            user: own.user.clone(),
            session: 1,
            integrity: token::MEDIUM_RID,
            app_container: None,
            restricted: false,
            elevated: false,
        };
        if !token::is_service_account(&base.user) {
            assert!(token_allows_settings(&base), "plain Medium interactive token is allowed");
        }

        // 1. Service account (SYSTEM)
        let mut svc =
            token::Facts { user: well_known_sid_bytes(WinLocalSystemSid), ..token::Facts { user: vec![], ..base } };
        assert!(!token_allows_settings(&svc), "service account rejected");
        svc.user = own.user.clone();

        // 2. Session 0
        let s0 = token::Facts { session: 0, ..token::Facts { user: own.user.clone(), ..svc } };
        assert!(!token_allows_settings(&s0), "session 0 rejected");

        // 3. Elevated
        let elev = token::Facts { elevated: true, ..token::Facts { user: own.user.clone(), ..s0 } };
        let elev = token::Facts { session: 1, ..elev };
        assert!(!token_allows_settings(&elev), "elevated token rejected");

        // 4. Non-Medium integrity (Low 0x1000 and High 0x3000)
        let low =
            token::Facts { integrity: 0x1000, elevated: false, ..token::Facts { user: own.user.clone(), ..elev } };
        assert!(!token_allows_settings(&low), "Low integrity rejected");
        let high = token::Facts { integrity: 0x3000, ..token::Facts { user: own.user.clone(), ..low } };
        assert!(!token_allows_settings(&high), "High integrity rejected");

        // 5. AppContainer
        let ac = token::Facts {
            integrity: token::MEDIUM_RID,
            app_container: Some(vec![1, 2, 3]),
            ..token::Facts { user: own.user.clone(), ..high }
        };
        assert!(!token_allows_settings(&ac), "AppContainer token rejected");

        // 6. Restricted token
        let restr =
            token::Facts { app_container: None, restricted: true, ..token::Facts { user: own.user.clone(), ..ac } };
        assert!(!token_allows_settings(&restr), "restricted token rejected");

        // 2-second rate limit throttle check.
        let t0 = Instant::now();
        let mut slot = None;
        assert!(rate_limit_allow(&mut slot, t0), "first call allowed");
        assert!(!rate_limit_allow(&mut slot, t0 + Duration::from_millis(1999)), "call within 2s throttled");
        assert!(rate_limit_allow(&mut slot, t0 + Duration::from_secs(2)), "call at >= 2s allowed");
    }
}
