use super::service::TextService;
use crate::guard;
use crate::guids::{CLSID_SHANJIE, LANGID_ZH_TW, PROFILE_NAME, PROFILE_SHANJIE};
use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};
use windows::Win32::Foundation::{
    CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_POINTER, ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND,
    ERROR_SUCCESS, HINSTANCE, HMODULE, S_FALSE, S_OK, TRUE, WIN32_ERROR,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize, IClassFactory,
    IClassFactory_Impl,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_READ, KEY_WOW64_32KEY, KEY_WOW64_64KEY, KEY_WRITE, REG_CREATE_KEY_DISPOSITION,
    REG_CREATED_NEW_KEY, REG_OPTION_NON_VOLATILE, REG_OPTION_OPEN_LINK, REG_SAM_FLAGS, REG_SZ, RegCloseKey,
    RegCreateKeyExW, RegDeleteTreeW, RegOpenKeyExW, RegSetValueExW,
};
use windows::Win32::UI::Input::KeyboardAndMouse::HKL;
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    GUID_TFCAT_TIP_KEYBOARD, GUID_TFCAT_TIPCAP_COMLESS, GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    GUID_TFCAT_TIPCAP_UIELEMENTENABLED, ITfCategoryMgr, ITfInputProcessorProfileMgr, ITfInputProcessorProfiles,
};
use windows::core::{BOOL, GUID, HRESULT, PCWSTR};
use windows_core::{Error, IUnknown, Interface, Ref, Result, implement};

/// Returns the Win32 `KEY_WOW64_*` access flag selecting the opposite registry view for a Windows `target_arch`:
/// - `x86` (32-bit WOW64 `bopomola_mini_tip32.dll`) -> `KEY_WOW64_64KEY` (64-bit native view)
/// - `x86_64` / `aarch64` / `arm64ec` (64-bit `bopomola_mini_tip.dll`) -> `KEY_WOW64_32KEY` (32-bit `WOW6432Node` view)
/// - Any unsupported arch -> `None` (paired with a compile-time `compile_error!`).
pub(crate) const fn other_view_sam_for_arch(arch: &str) -> Option<u32> {
    match arch.as_bytes() {
        b"x86" => Some(KEY_WOW64_64KEY.0),
        b"x86_64" | b"aarch64" | b"arm64ec" => Some(KEY_WOW64_32KEY.0),
        _ => None,
    }
}

/// Validates a recorded `HMODULE` raw handle before passing it to `GetModuleFileNameW`.
/// Rejects `0` (NULL) so `module_path()` fails closed instead of resolving the host process `.exe` path (F2).
pub(crate) const fn module_handle_is_valid(raw: isize) -> bool {
    raw != 0
}

/// Classifies the Win32 error code returned when probing the opposite registry view's `CLSID` key
/// (`KEY_WOW64_64KEY` on `x86`, `KEY_WOW64_32KEY` on `x86_64`, `aarch64` and `arm64ec`).
/// - `Ok(true)`: the opposite bitness's `CLSID` key exists -> keep shared `HKLM\SOFTWARE\Microsoft\CTF\TIP\{CLSID}`.
/// - `Ok(false)`: the opposite bitness's `CLSID` key is absent -> safe to unregister shared `CTF\TIP`.
/// - `Err(code)`: unexpected error (e.g. `ERROR_ACCESS_DENIED`) -> fail closed (keep shared `CTF\TIP`, surface error).
pub(crate) fn classify_other_view_open(code: u32) -> std::result::Result<bool, u32> {
    match code {
        c if c == ERROR_SUCCESS.0 => Ok(true),
        c if c == ERROR_FILE_NOT_FOUND.0 || c == ERROR_PATH_NOT_FOUND.0 => Ok(false),
        other => Err(other),
    }
}

static MODULE: AtomicIsize = AtomicIsize::new(0);
/// Live `TextService` objects and `LockServer` locks, for `DllCanUnloadNow`.
pub static OBJECTS: AtomicU32 = AtomicU32::new(0);
static LOCKS: AtomicU32 = AtomicU32::new(0);

fn err(h: HRESULT) -> Error {
    Error::from_hresult(h)
}

/// Records the module handle and nothing else (docs/spec/windows-tip.md §3.2).
#[unsafe(no_mangle)]
pub extern "system" fn DllMain(hinst: HINSTANCE, _reason: u32, _reserved: *mut c_void) -> BOOL {
    MODULE.store(hinst.0 as isize, Ordering::Relaxed);
    TRUE
}

/// This DLL's module handle (the window class of the candidate window is its own).
pub fn module() -> HMODULE {
    HMODULE(MODULE.load(Ordering::Relaxed) as *mut c_void)
}

/// The full path of this DLL. Fails closed (`None`) if `DllMain` never recorded a non-null module handle
/// (never passing NULL to `GetModuleFileNameW`, which would return the host `.exe` path).
pub fn module_path() -> Option<PathBuf> {
    let h = module();
    if !module_handle_is_valid(h.0 as isize) {
        return None;
    }
    bopomola_winutil::fs::module_path(Some(h))
}

#[implement(IClassFactory)]
struct Factory;

impl IClassFactory_Impl for Factory_Impl {
    fn CreateInstance(
        &self,
        punkouter: Ref<'_, IUnknown>,
        riid: *const GUID,
        ppvobject: *mut *mut c_void,
    ) -> Result<()> {
        guard::com(|| {
            if ppvobject.is_null() || riid.is_null() {
                return Err(err(E_POINTER));
            }
            // SAFETY: checked non-null; TSF passes a valid out pointer.
            unsafe { *ppvobject = std::ptr::null_mut() };
            if !punkouter.is_null() {
                return Err(err(CLASS_E_NOAGGREGATION));
            }
            let obj: IUnknown = TextService::new().into();
            // SAFETY: valid IID and out pointer, checked above.
            unsafe { obj.query(riid, ppvobject) }.ok()
        })
    }

    fn LockServer(&self, flock: BOOL) -> Result<()> {
        guard::com(|| {
            if flock.as_bool() {
                LOCKS.fetch_add(1, Ordering::AcqRel);
            } else {
                let _ = LOCKS.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
            }
            Ok(())
        })
    }
}

/// # Safety
/// Called by COM with valid pointers (checked for null here).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn DllGetClassObject(
    rclsid: *const GUID,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    guard::com(|| {
        if ppv.is_null() || rclsid.is_null() || riid.is_null() {
            return Err(err(E_POINTER));
        }
        // SAFETY: checked non-null above.
        unsafe {
            *ppv = std::ptr::null_mut();
            if *rclsid != CLSID_SHANJIE {
                return Err(err(CLASS_E_CLASSNOTAVAILABLE));
            }
            let f: IClassFactory = Factory.into();
            f.query(riid, ppv).ok()
        }
    })
    .into()
}

/// Once a connection to the host existed, or the candidate or mode-hint window's class was registered, the answer is always `S_FALSE`:
/// a thread timer, thread-local destructors and a window procedure of this DLL may still be in use (docs/spec/windows-tip.md §5.4, §3.15).
#[unsafe(no_mangle)]
pub extern "system" fn DllCanUnloadNow() -> HRESULT {
    guard::run(
        S_FALSE,
        || {
            if OBJECTS.load(Ordering::Acquire) == 0
                && LOCKS.load(Ordering::Acquire) == 0
                && !crate::link::client::attempted()
                && !crate::ui::candidate::attempted()
                && !crate::ui::modehint::attempted()
                && !crate::ui::keypad::attempted()
                && !crate::ui::langbar::attempted()
                && !super::timers::attempted()
            {
                S_OK
            } else {
                S_FALSE
            }
        },
        || {},
    )
}

fn clsid_key() -> String {
    format!("SOFTWARE\\Classes\\CLSID\\{{{:?}}}", CLSID_SHANJIE)
}

fn wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn reg_str(key: HKEY, name: Option<&str>, value: &str) -> Result<()> {
    let n = name.map(wide_nul);
    let v: Vec<u8> = wide_nul(value).into_iter().flat_map(u16::to_le_bytes).collect();
    let pn = n.as_ref().map_or(PCWSTR::null(), |n| PCWSTR(n.as_ptr()));
    // SAFETY: `pn` is NULL or NUL-terminated and outlives the call.
    unsafe { RegSetValueExW(key, pn, None, REG_SZ, Some(&v)) }.ok()
}

fn create_key(path: &str) -> Result<(HKEY, bool)> {
    let p = wide_nul(path);
    let mut h = HKEY::default();
    let mut disposition = REG_CREATE_KEY_DISPOSITION::default();
    // SAFETY: `p` is NUL-terminated and both outputs are writable.
    unsafe {
        RegCreateKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(p.as_ptr()),
            None,
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut h,
            Some(&mut disposition),
        )
    }
    .ok()?;
    Ok((h, disposition == REG_CREATED_NEW_KEY))
}

fn register() -> Result<()> {
    let dll = module_path().ok_or_else(guard::fail)?;
    let icon = dll.as_path();
    #[cfg(target_arch = "x86")]
    let native = dll.with_file_name(bopomola_protocol::ids::IDS.tip_dll);
    #[cfg(target_arch = "x86")]
    let icon = match native.metadata() {
        Ok(meta) if meta.is_file() => native.as_path(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => icon,
        _ => return Err(guard::fail()),
    };
    let path = dll.to_str().ok_or_else(guard::fail)?;
    let base = clsid_key();
    let (k, created) = create_key(&base)?;
    let r = reg_str(k, None, PROFILE_NAME);
    // SAFETY: `k` was opened above.
    unsafe { _ = RegCloseKey(k) };
    let result = r.and_then(|_| {
        let (k, _) = create_key(&format!("{base}\\InprocServer32"))?;
        let r = reg_str(k, None, path).and_then(|_| reg_str(k, Some("ThreadingModel"), "Apartment"));
        // SAFETY: `k` was opened above.
        unsafe { _ = RegCloseKey(k) };
        r?;
        register_tsf(icon)
    });
    if created && result.is_err() {
        let _ = unregister_all();
    }
    result
}

/// The five categories of docs/spec/windows-tip.md §3.2 (shared by register and unregister, W8-06).
/// `TIPCAP_UIELEMENTENABLED` is claimed for UILess (`ITfCandidateListUIElement`); `TIPCAP_SECUREMODE` is explicitly NEVER claimed.
pub(crate) const CATEGORIES: [GUID; 5] = [
    GUID_TFCAT_TIP_KEYBOARD,
    GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    GUID_TFCAT_TIPCAP_COMLESS,
    GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
];

/// Runs `f` with COM initialised on this thread (regsvr32 already did; this is for any other caller).
fn with_com<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    // SAFETY: balanced with `CoUninitialize` below when it succeeded.
    let inited = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
    let r = f();
    if inited {
        // SAFETY: the matching call for the successful `CoInitializeEx`.
        unsafe { CoUninitialize() };
    }
    r
}

fn register_tsf(icon: &std::path::Path) -> Result<()> {
    with_com(|| {
        let desc: Vec<u16> = PROFILE_NAME.encode_utf16().collect();
        let icon_file: Vec<u16> = icon.as_os_str().encode_wide().collect();
        // SAFETY: plain COM calls with live arguments.
        unsafe {
            let profiles: ITfInputProcessorProfileMgr =
                CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)?;
            profiles.RegisterProfile(
                &CLSID_SHANJIE,
                LANGID_ZH_TW,
                &PROFILE_SHANJIE,
                &desc,
                &icon_file,
                0,
                HKL::default(),
                0,
                true,
                0,
            )?;
            let cats: ITfCategoryMgr = CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
            for c in &CATEGORIES {
                cats.RegisterCategory(&CLSID_SHANJIE, c, &CLSID_SHANJIE)?;
            }
        }
        Ok(())
    })
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm64ec")))]
compile_error!("unsupported Windows target_arch for opposite-view CLSID probe");

/// Probes whether the opposite registry view (`KEY_WOW64_64KEY` on `x86`, `KEY_WOW64_32KEY` on `x86_64`, `aarch64` and `arm64ec`) still holds
/// `HKLM\SOFTWARE\Classes\CLSID\{CLSID_SHANJIE}`, using `REG_OPTION_OPEN_LINK` on the canonical path (never hardcoding `WOW6432Node`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm64ec"))]
fn other_view_clsid_exists() -> std::result::Result<bool, u32> {
    const OTHER_VIEW_BITS: u32 = match other_view_sam_for_arch(std::env::consts::ARCH) {
        Some(bits) => bits,
        None => panic!("unsupported Windows target_arch for opposite-view CLSID probe"),
    };
    let other_view = REG_SAM_FLAGS(OTHER_VIEW_BITS);

    let p = wide_nul(&clsid_key());
    let mut h = HKEY::default();
    // SAFETY: `p` is NUL-terminated; `h` is a valid out pointer; read-only existence probe.
    let rc = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(p.as_ptr()),
            Some(REG_OPTION_OPEN_LINK.0),
            KEY_READ | other_view,
            &mut h,
        )
    };
    let res = classify_other_view_open(rc.0);
    if matches!(res, Ok(true)) {
        // SAFETY: `h` was opened by `RegOpenKeyExW` on `ERROR_SUCCESS`.
        unsafe { _ = RegCloseKey(h) };
    }
    res
}

/// Everything of `register_*` is removed one item at a time. When the opposite bitness's `CLSID` still exists (or the probe fails),
/// shared `HKLM\SOFTWARE\Microsoft\CTF\TIP\{CLSID}` is left intact so unregistering one view cannot break the other (Issue #323).
/// When the opposite view is absent, the TSF calls (UnregisterCategory, UnregisterProfile, Unregister) run best-effort before deleting
/// this view's `CLSID` tree (a missing key is not an error). The driver checks the keys afterwards (docs/spec/windows-tip.md §3.13 (h)).
fn unregister_all() -> Result<()> {
    let mut first: Result<()> = Ok(());
    let mut note = |r: Result<()>| {
        if first.is_ok() {
            first = r;
        }
    };
    let should_unregister_tsf = match other_view_clsid_exists() {
        Ok(false) => true,
        Ok(true) => false,
        Err(code) => {
            note(WIN32_ERROR(code).ok());
            false
        }
    };
    if should_unregister_tsf {
        note(with_com(|| {
            // SAFETY: plain COM calls with live arguments.
            unsafe {
                let cats: ITfCategoryMgr = CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
                for c in &CATEGORIES {
                    let _ = cats.UnregisterCategory(&CLSID_SHANJIE, c, &CLSID_SHANJIE);
                }
                let profiles: ITfInputProcessorProfileMgr =
                    CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)?;
                let _ = profiles.UnregisterProfile(&CLSID_SHANJIE, LANGID_ZH_TW, &PROFILE_SHANJIE, 0);
                // UnregisterProfile leaves HKLM\SOFTWARE\Microsoft\CTF\TIP\{CLSID} (with its Category and LanguageProfile subkeys) behind;
                // only the older interface's Unregister removes the text service's TIP key (measured in the test VM, slot 4).
                if let Ok(old) = profiles.cast::<ITfInputProcessorProfiles>() {
                    let _ = old.Unregister(&CLSID_SHANJIE);
                }
            }
            Ok(())
        }));
    }
    let p = wide_nul(&clsid_key());
    // SAFETY: `p` is NUL-terminated.
    let rc = unsafe { RegDeleteTreeW(HKEY_LOCAL_MACHINE, PCWSTR(p.as_ptr())) };
    note(if rc == ERROR_FILE_NOT_FOUND { Ok(()) } else { rc.ok() });
    first
}

#[unsafe(no_mangle)]
pub extern "system" fn DllRegisterServer() -> HRESULT {
    guard::com(register).into()
}

#[unsafe(no_mangle)]
pub extern "system" fn DllUnregisterServer() -> HRESULT {
    guard::com(unregister_all).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WIN-ARM64-TIP32 / WIN-ARM64-ARM64X-TIP: opposite-view WOW64 SAM mapping covers x86, x86_64, aarch64 and arm64ec, and rejects unknown arches.
    #[test]
    fn other_view_sam_matches_supported_arches() {
        assert_eq!(other_view_sam_for_arch("x86"), Some(KEY_WOW64_64KEY.0));
        assert_eq!(other_view_sam_for_arch("x86_64"), Some(KEY_WOW64_32KEY.0));
        assert_eq!(other_view_sam_for_arch("aarch64"), Some(KEY_WOW64_32KEY.0));
        assert_eq!(other_view_sam_for_arch("arm64ec"), Some(KEY_WOW64_32KEY.0));
        assert_eq!(other_view_sam_for_arch("arm"), None);
        assert_eq!(other_view_sam_for_arch(""), None);
    }

    #[test]
    fn module_path_fails_closed_when_dllmain_not_run() {
        // In `cargo test`, `DllMain` is never invoked so `MODULE` remains 0; `module_path()` must return `None`
        // rather than calling `GetModuleFileNameW(NULL)` and returning the test runner executable.
        assert!(module().0.is_null());
        assert_eq!(module_path(), None);
    }

    /// Issue #323 (security finding F6): opposite-view CLSID probe classification is fail-closed on unexpected Win32 errors.
    #[test]
    fn classify_other_view_open_is_fail_closed() {
        assert_eq!(classify_other_view_open(0), Ok(true), "ERROR_SUCCESS means opposite CLSID exists");
        assert_eq!(classify_other_view_open(2), Ok(false), "ERROR_FILE_NOT_FOUND means opposite CLSID absent");
        assert_eq!(classify_other_view_open(3), Ok(false), "ERROR_PATH_NOT_FOUND means opposite CLSID absent");
        assert_eq!(classify_other_view_open(5), Err(5), "ERROR_ACCESS_DENIED must fail closed");
        assert_eq!(classify_other_view_open(1018), Err(1018), "ERROR_KEY_DELETED or other errors must fail closed");
    }

    /// W8-06: shared `CATEGORIES` includes `TIPCAP_UIELEMENTENABLED` and NEVER includes `TIPCAP_SECUREMODE`.
    #[test]
    fn categories_include_uielement_and_exclude_securemode() {
        use windows::Win32::UI::TextServices::GUID_TFCAT_TIPCAP_SECUREMODE;
        assert!(CATEGORIES.contains(&GUID_TFCAT_TIPCAP_UIELEMENTENABLED), "UIELEMENTENABLED must be registered");
        assert!(!CATEGORIES.contains(&GUID_TFCAT_TIPCAP_SECUREMODE), "SECUREMODE must never be registered");
        assert_eq!(CATEGORIES.len(), 5);
    }
}
