//! Shared fail-closed privacy gate for the Windows TSF text service (WIN-W4 / WIN-W5 §1.1, F3, F8).
//!
//! R2: no process name, window class, or document text is ever logged or transmitted to the resident host.

use windows::Win32::Foundation::{E_FAIL, E_NOTIMPL, HWND, S_OK};
use windows::Win32::UI::TextServices::{
    ITfContext, ITfRange, IS_ALPHANUMERIC_PIN, IS_ALPHANUMERIC_PIN_SET, IS_EMAILNAME_OR_ADDRESS,
    IS_EMAIL_SMTPEMAILADDRESS, IS_EMAIL_USERNAME, IS_LOGINNAME, IS_NUMERIC_PASSWORD, IS_NUMERIC_PIN, IS_PASSWORD,
    IS_PRIVATE,
};
use windows::Win32::UI::WindowsAndMessaging::ES_PASSWORD;

/// Unified upper bound on `ITfInputScope::GetInputScopes` count: counts above 256 fail closed.
pub const MAX_INPUT_SCOPES: usize = 256;

/// Five `PASSWORD_OR_PIN` codes (`allow_learning = false, suppress_cand = true`):
pub const IS_PASSWORD_CODE: i32 = IS_PASSWORD.0;
pub const IS_NUMERIC_PASSWORD_CODE: i32 = IS_NUMERIC_PASSWORD.0;
pub const IS_NUMERIC_PIN_CODE: i32 = IS_NUMERIC_PIN.0;
pub const IS_ALPHANUMERIC_PIN_CODE: i32 = IS_ALPHANUMERIC_PIN.0;
pub const IS_ALPHANUMERIC_PIN_SET_CODE: i32 = IS_ALPHANUMERIC_PIN_SET.0;

/// Five `PRIVATE_ONLY` codes (`allow_learning = false, suppress_cand = false`):
pub const IS_EMAIL_USERNAME_CODE: i32 = IS_EMAIL_USERNAME.0;
pub const IS_EMAIL_SMTPEMAILADDRESS_CODE: i32 = IS_EMAIL_SMTPEMAILADDRESS.0;
pub const IS_LOGINNAME_CODE: i32 = IS_LOGINNAME.0;
pub const IS_EMAILNAME_OR_ADDRESS_CODE: i32 = IS_EMAILNAME_OR_ADDRESS.0;
pub const IS_PRIVATE_CODE: i32 = IS_PRIVATE.0;

/// `S_OK`, returned by `windows_core::Error::empty().code()` when COM returns `S_FALSE` with a null out-interface pointer.
pub const HRESULT_S_OK: i32 = S_OK.0;
/// `E_NOTIMPL`, treated as absent/unsupported property.
pub const HRESULT_E_NOTIMPL: i32 = E_NOTIMPL.0;
/// `E_FAIL`, returned by Win32 RichEdit (`RichEditD2DPT`) when no `InputScope` is registered;
/// only allowed on verified non-password RichEdit windows (`allow_e_fail == true`).
pub const HRESULT_E_FAIL: i32 = E_FAIL.0;

/// Win32 `ES_PASSWORD` window style bit, valid on Edit / RichEdit controls.
pub const ES_PASSWORD_STYLE: u32 = ES_PASSWORD as u32;

/// Buffer length (in UTF-16 code units, including NUL) passed to `GetClassNameW`.
/// Any return length `>= CLASS_NAME_BUF_LEN - 1` is treated as truncated and rejected.
pub const CLASS_NAME_BUF_LEN: usize = 64;

/// Win32 RichEdit class names (lowercase ASCII) whose initial `GetValue(&GUID_PROP_INPUTSCOPE)`
/// `E_FAIL` may be treated as absent `InputScope` when `GWL_STYLE != 0` and `ES_PASSWORD` is
/// clear (Narrowed Option 2; strict subset of `EDIT_PASSWORD_CLASSES`, excluding `"edit"`).
pub const RICHEDIT_CLASSES: [&str; 8] = [
    "richedit",
    "richedit20a",
    "richedit20w",
    "richedit50a",
    "richedit50w",
    "richedit60w",
    "richeditd2d",
    "richeditd2dpt",
];

/// Win32 Edit / RichEdit class names (lowercase ASCII) whose `GWL_STYLE` carries `ES_PASSWORD`.
pub const EDIT_PASSWORD_CLASSES: [&str; 9] = [
    "edit",
    "richedit",
    "richedit20a",
    "richedit20w",
    "richedit50a",
    "richedit50w",
    "richedit60w",
    "richeditd2d",
    "richeditd2dpt",
];

/// Unified 10 password-manager executable basenames (lowercase ASCII, shared by WIN-W4 and WIN-W5).
/// Never bypassed by `AppProfiles`.
pub const PASSWORD_MANAGERS: [&str; 10] = [
    "1password.exe",
    "bitwarden.exe",
    "keepassxc.exe",
    "keepass.exe",
    "enpass.exe",
    "dashlane.exe",
    "lastpass.exe",
    "protonpass.exe",
    "roboform.exe",
    "nordpass.exe",
];

/// Classification of the active TSF view window (`GetClassNameW` + `GWL_STYLE`) for privacy gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwndEditKind {
    /// Confirmed Win32 `Edit` or `RichEdit` control with `ES_PASSWORD` set -> block immediately.
    Password,
    /// Confirmed Win32 `RichEdit` control (one of `RICHEDIT_CLASSES`) with a valid non-zero
    /// `GWL_STYLE` (`style != 0`) and `ES_PASSWORD` clear -> initial `GetValue` `E_FAIL` may be
    /// treated as absent `InputScope`.
    RichEditNonPassword,
    /// Any other window class, plain Win32 `Edit` without `ES_PASSWORD`, failed/truncated
    /// `GetClassNameW`, failed `GetWindowLongW` (`style == 0`), or unavailable `HWND` ->
    /// fail-closed on `GetValue` `E_FAIL`.
    Other,
}

/// Outcome of sampling privacy signals on the current TSF context/range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeVerdict {
    /// Whether this field allows learning, left-context reads, and `CjkSpacing` (`false` on all 10
    /// sensitive `InputScope` values, `ES_PASSWORD`, or any sampling error / `n > MAX_INPUT_SCOPES`).
    pub allow_learning: bool,
    /// Whether the candidate window must be suppressed (`true` on the 5 password/PIN codes or
    /// `ES_PASSWORD`; `false` on `PRIVATE_ONLY` and `FAIL_CLOSED`).
    pub suppress_cand: bool,
    /// Whether sampling failed closed (unexpected COM error, invalid `VARIANT`, missing selection,
    /// or `n > MAX_INPUT_SCOPES`), distinguishing errors from explicit `PRIVATE_ONLY` scopes.
    pub fail_closed: bool,
}

impl ScopeVerdict {
    pub const NORMAL: Self = Self { allow_learning: true, suppress_cand: false, fail_closed: false };
    pub const PRIVATE_ONLY: Self = Self { allow_learning: false, suppress_cand: false, fail_closed: false };
    pub const PASSWORD_OR_PIN: Self = Self { allow_learning: false, suppress_cand: true, fail_closed: false };
    /// Sampling failure, invalid `VARIANT`, or `n > MAX_INPUT_SCOPES`: fail-closed on learning, left-context,
    /// `CjkSpacing`, and non-essential hint popups (`modehint` / English break hint).
    pub const FAIL_CLOSED: Self = Self { allow_learning: false, suppress_cand: false, fail_closed: true };

    /// Returns `true` when `CjkSpacing` must be suppressed and `LastCharKind` reset to `Unknown`
    /// (`PASSWORD_OR_PIN`, `PRIVATE_ONLY`, `ES_PASSWORD`, and `FAIL_CLOSED`).
    pub const fn blocks_cjk_spacing(self) -> bool {
        !self.allow_learning
    }

    /// Returns `true` when hint popups (`modehint`, `"空白：英文斷開"`) must be suppressed
    /// (`PASSWORD_OR_PIN`, `ES_PASSWORD`, and `FAIL_CLOSED`; allows `NORMAL` and `PRIVATE_ONLY`).
    pub const fn blocks_hint(self) -> bool {
        self.suppress_cand || self.fail_closed
    }
}

/// Single source of truth for classifying a slice of `InputScope` integer codes (checked against `MAX_INPUT_SCOPES`).
pub fn classify_scopes(scopes: &[i32]) -> ScopeVerdict {
    if scopes.len() > MAX_INPUT_SCOPES {
        return ScopeVerdict::FAIL_CLOSED;
    }
    let mut allow_learning = true;
    let mut suppress_cand = false;
    for &code in scopes {
        match code {
            IS_PASSWORD_CODE
            | IS_NUMERIC_PASSWORD_CODE
            | IS_NUMERIC_PIN_CODE
            | IS_ALPHANUMERIC_PIN_CODE
            | IS_ALPHANUMERIC_PIN_SET_CODE => {
                allow_learning = false;
                suppress_cand = true;
            }
            IS_EMAIL_USERNAME_CODE
            | IS_EMAIL_SMTPEMAILADDRESS_CODE
            | IS_LOGINNAME_CODE
            | IS_EMAILNAME_OR_ADDRESS_CODE
            | IS_PRIVATE_CODE => {
                allow_learning = false;
            }
            _ => {}
        }
    }
    ScopeVerdict { allow_learning, suppress_cand, fail_closed: false }
}

/// Classifies an `Err` HRESULT returned by `ITfContext::GetAppProperty(&GUID_PROP_INPUTSCOPE)`.
///
/// - `S_OK` (`0`, produced by `windows_core::Error::empty()` when COM returns `S_FALSE` with a `NULL` out-pointer)
///   or `E_NOTIMPL` (`0x80004001`): app does not expose `GUID_PROP_INPUTSCOPE` -> treat InputScope as absent
///   (`ScopeVerdict::NORMAL`; still protected by `TF_TMAE_SECUREMODE`, process image gate, host token gate, and `ES_PASSWORD`).
/// - Any other HRESULT (`E_FAIL`, `TF_E_DISCONNECTED`, `TF_E_NOLOCK`, `E_OUTOFMEMORY`, etc.) -> `ScopeVerdict::FAIL_CLOSED`.
pub fn classify_get_app_property_err(hresult: i32) -> ScopeVerdict {
    if matches!(hresult, HRESULT_S_OK | HRESULT_E_NOTIMPL) {
        ScopeVerdict::NORMAL
    } else {
        ScopeVerdict::FAIL_CLOSED
    }
}

/// Classifies an `Err` HRESULT returned by the initial `ITfReadOnlyProperty::GetValue(ec, range)`.
///
/// - `E_NOTIMPL` (`0x80004001`): property value unsupported -> `ScopeVerdict::NORMAL`.
/// - `E_FAIL` (`0x80004005`) ONLY when `allow_e_fail` is `true` (active view HWND classified as
///   `HwndEditKind::RichEditNonPassword`, e.g., Win11 MSIX Notepad `RichEditD2DPT`) -> `ScopeVerdict::NORMAL`.
/// - Any other HRESULT (including `E_FAIL` when `allow_e_fail == false`, `S_OK`, `S_FALSE`, `TF_E_*`,
///   `E_OUTOFMEMORY`, `E_INVALIDARG`, `E_ACCESSDENIED`) -> `ScopeVerdict::FAIL_CLOSED`.
pub fn classify_get_value_err(hresult: i32, allow_e_fail: bool) -> ScopeVerdict {
    match hresult {
        HRESULT_E_NOTIMPL => ScopeVerdict::NORMAL,
        HRESULT_E_FAIL if allow_e_fail => ScopeVerdict::NORMAL,
        _ => ScopeVerdict::FAIL_CLOSED,
    }
}

/// Returns `true` if `lower_exe` matches the unified 10-entry Windows password manager blocklist.
pub fn is_password_manager(lower_exe: &str) -> bool {
    PASSWORD_MANAGERS.contains(&lower_exe)
}

/// Fail-closed process-level privacy check: unknown/empty executable basename OR password manager -> blocked (`true`).
pub fn is_app_blocked(lower_exe: Option<&str>) -> bool {
    match lower_exe {
        None | Some("") => true,
        Some(exe) => is_password_manager(exe),
    }
}

/// Evaluates whether a process image path allows learning.
/// Returns `false` (fail-closed) if the image path is unavailable/empty/trailing-slash or matches `PASSWORD_MANAGERS`.
pub fn process_allows_learning(image_path: Option<&[u16]>) -> bool {
    let Some(path) = image_path.filter(|p| !p.is_empty()) else {
        return false;
    };
    let start = path.iter().rposition(|&c| c == u16::from(b'\\') || c == u16::from(b'/')).map_or(0, |i| i + 1);
    let base = &path[start..];
    if base.is_empty() {
        return false;
    }
    let mut lower = String::with_capacity(base.len());
    for &u in base {
        if u > 0x7F {
            // Non-ASCII basename cannot match any ASCII password-manager executable name.
            return true;
        }
        lower.push((u as u8 as char).to_ascii_lowercase());
    }
    !is_app_blocked(Some(&lower))
}

/// Queries the current host process's Win32 image path once (cached in `Me`) and returns whether learning is allowed.
/// Unavailable image path fails closed (`false`). The path is never logged or transmitted.
pub fn query_current_process_allows_learning() -> bool {
    use windows::core::PWSTR;
    use windows::Win32::System::Threading::{GetCurrentProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32};

    let mut buf = vec![0u16; 32_768];
    let mut len = buf.len() as u32;
    // SAFETY: pseudo handle of current process; `buf` holds `len` UTF-16 code units.
    let ok = unsafe {
        QueryFullProcessImageNameW(GetCurrentProcess(), PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
    }
    .is_ok();
    if !ok || len == 0 || len as usize > buf.len() {
        return false;
    }
    process_allows_learning(Some(&buf[..len as usize]))
}

fn matches_ascii_ci(class_name: &[u16], expected: &str) -> bool {
    class_name.len() == expected.len()
        && class_name.iter().zip(expected.bytes()).all(|(&u, b)| u <= 0x7F && (u as u8).to_ascii_lowercase() == b)
}

/// Returns `true` if a UTF-16 Win32 window class name matches one of the 8 RichEdit
/// control classes (ASCII case-insensitive, exact match).
pub fn is_richedit_class_utf16(class_name: &[u16]) -> bool {
    if class_name.is_empty() || class_name.len() >= CLASS_NAME_BUF_LEN - 1 {
        return false;
    }
    RICHEDIT_CLASSES.iter().any(|&expected| matches_ascii_ci(class_name, expected))
}

/// Returns `true` if a UTF-16 Win32 window class name matches one of the 9 Edit/RichEdit
/// control classes (ASCII case-insensitive, exact match, rejecting truncated `len >= 63`).
pub fn is_edit_class_utf16(class_name: &[u16]) -> bool {
    if class_name.is_empty() || class_name.len() >= CLASS_NAME_BUF_LEN - 1 {
        return false;
    }
    EDIT_PASSWORD_CLASSES.iter().any(|&expected| matches_ascii_ci(class_name, expected))
}

/// Validates a `GetClassNameW` return count `n` against `buf`, rejecting undersized buffers
/// (`buf.len() < 2`), failed queries (`n <= 0`), and any potentially truncated result
/// (`n >= buf.len() - 1`).
pub fn class_name_from_buf(buf: &[u16], n: i32) -> Option<&[u16]> {
    if buf.len() < 2 || n <= 0 || (n as usize) >= buf.len() - 1 {
        return None;
    }
    Some(&buf[..n as usize])
}

/// Pure classifier for a Win32 window class name and `GWL_STYLE`:
/// - Any of the 8 `RICHEDIT_CLASSES`:
///   - `ES_PASSWORD` set -> `HwndEditKind::Password`
///   - `style != 0` and `ES_PASSWORD` clear -> `HwndEditKind::RichEditNonPassword`
///   - `style == 0` (`GetWindowLongW` error sentinel / no styles) -> `HwndEditKind::Other`
/// - Plain Win32 `"edit"`:
///   - `ES_PASSWORD` set -> `HwndEditKind::Password`
///   - otherwise -> `HwndEditKind::Other` (never relaxes `GetValue` `E_FAIL`)
/// - Any other class, empty, non-ASCII, or truncated (`len >= CLASS_NAME_BUF_LEN - 1`) -> `HwndEditKind::Other`.
pub fn classify_edit_kind(class_name: &[u16], style: u32) -> HwndEditKind {
    if is_richedit_class_utf16(class_name) {
        if (style & ES_PASSWORD_STYLE) != 0 {
            HwndEditKind::Password
        } else if style != 0 {
            HwndEditKind::RichEditNonPassword
        } else {
            HwndEditKind::Other
        }
    } else if class_name.len() < CLASS_NAME_BUF_LEN - 1 && matches_ascii_ci(class_name, "edit") {
        if (style & ES_PASSWORD_STYLE) != 0 {
            HwndEditKind::Password
        } else {
            HwndEditKind::Other
        }
    } else {
        HwndEditKind::Other
    }
}

/// Classifies a Win32 `HWND` via read-only `GetClassNameW` and `GetWindowLongW(GWL_STYLE)`.
/// NEVER calls `SendMessage`.
pub fn classify_hwnd_edit(hwnd: HWND) -> HwndEditKind {
    use windows::Win32::UI::WindowsAndMessaging::{GetClassNameW, GetWindowLongW, GWL_STYLE};

    if hwnd.0.is_null() {
        return HwndEditKind::Other;
    }
    let mut cls = [0u16; CLASS_NAME_BUF_LEN];
    // SAFETY: plain read-only window query on a buffer of 64 UTF-16 units; never sends messages.
    let n = unsafe { GetClassNameW(hwnd, &mut cls) };
    let Some(name) = class_name_from_buf(&cls, n) else {
        return HwndEditKind::Other;
    };
    if !is_edit_class_utf16(name) {
        return HwndEditKind::Other;
    }
    // SAFETY: plain read-only style query; never sends messages.
    let style = unsafe { GetWindowLongW(hwnd, GWL_STYLE) } as u32;
    classify_edit_kind(name, style)
}

/// Classifies the active TSF view's `HWND` (`ctx.GetActiveView()?.GetWnd()`) once for privacy
/// gating. Any failure to obtain the view or `HWND` returns `HwndEditKind::Other` (fail-closed:
/// never relaxes `GetValue` `E_FAIL`).
///
/// # Safety
/// `ctx` must be a live `ITfContext`.
pub unsafe fn classify_context_edit(ctx: &ITfContext) -> HwndEditKind {
    // SAFETY: caller contract; read-only TSF COM queries (zero `SendMessage`).
    match unsafe { ctx.GetActiveView().and_then(|v| v.GetWnd()) } {
        Ok(hwnd) => classify_hwnd_edit(hwnd),
        Err(_) => HwndEditKind::Other,
    }
}

/// Checks whether `hwnd` is one of the 9 Win32 Edit/RichEdit controls with `ES_PASSWORD` set
/// in `GWL_STYLE`. Only reads window class name and style; NEVER calls `SendMessage`.
pub fn hwnd_is_edit_password(hwnd: HWND) -> bool {
    classify_hwnd_edit(hwnd) == HwndEditKind::Password
}

/// Samples `GUID_PROP_INPUTSCOPE` via `ITfContext::GetAppProperty` on `range` inside an active TSF edit session.
/// Single shared implementation for both `sample_context` (WIN-W4 learning + candidate suppression)
/// and `range_is_sensitive` (WIN-W5 left-context gating).
///
/// - `GetAppProperty` returning `S_OK` (`Error::empty()`, i.e. COM `S_FALSE` + `NULL` out-pointer) or `E_NOTIMPL`
///   -> `ScopeVerdict::NORMAL` (InputScope absent; other privacy gates still apply). Any other error (including `E_FAIL`) -> `ScopeVerdict::FAIL_CLOSED`.
/// - Initial `GetValue` returning `E_NOTIMPL`, or `E_FAIL` strictly when `allow_e_fail == true` (caller verified
///   active view HWND as `HwndEditKind::RichEditNonPassword`) -> `ScopeVerdict::NORMAL`; any other error -> `ScopeVerdict::FAIL_CLOSED`.
/// - `VT_EMPTY` on a non-empty `range` (`IsEmpty == FALSE`): clones and collapses to `TF_ANCHOR_START` and re-queries
///   (collapsed re-query stays UNCONDITIONALLY `ScopeVerdict::FAIL_CLOSED` on any error); only if still empty -> `ScopeVerdict::NORMAL`.
/// - Non-empty `VARIANT` with cast failure, `GetInputScopes` failure, null pointer with `n > 0`, or `n > 256` -> `ScopeVerdict::FAIL_CLOSED`.
///
/// # Safety
/// `ec` is the cookie of the running edit session and `range` belongs to `ctx`.
pub unsafe fn sample_range(ec: u32, ctx: &ITfContext, range: &ITfRange, allow_e_fail: bool) -> ScopeVerdict {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::TextServices::{ITfInputScope, InputScope, GUID_PROP_INPUTSCOPE, TF_ANCHOR_START};
    use windows_core::Interface;

    struct CoTaskMemGuard<T>(*mut T);
    impl<T> Drop for CoTaskMemGuard<T> {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: CoTaskMem allocation returned by `ITfInputScope::GetInputScopes`.
                unsafe { CoTaskMemFree(Some(self.0.cast())) };
            }
        }
    }

    // SAFETY: caller contract; `GUID_PROP_INPUTSCOPE` is a read-only app property.
    let prop = match unsafe { ctx.GetAppProperty(&GUID_PROP_INPUTSCOPE) } {
        Ok(p) => p,
        Err(e) => return classify_get_app_property_err(e.code().0),
    };
    // SAFETY: caller contract.
    let value = match unsafe { prop.GetValue(ec, range) } {
        Ok(v) => v,
        Err(e) => return classify_get_value_err(e.code().0, allow_e_fail),
    };
    let value = if value.is_empty() {
        // `VT_EMPTY` / `S_FALSE` on a non-empty range can indicate multiple property values
        // across the selection; collapse to `TF_ANCHOR_START` and re-query before allowing.
        // SAFETY: caller contract.
        let is_empty_range = match unsafe { range.IsEmpty(ec) } {
            Ok(b) => b.as_bool(),
            Err(_) => return ScopeVerdict::FAIL_CLOSED,
        };
        if is_empty_range {
            return ScopeVerdict::NORMAL;
        }
        // SAFETY: caller contract; clone and collapse to start anchor to read the point property value.
        let Ok(collapsed) = (unsafe { range.Clone() }) else {
            return ScopeVerdict::FAIL_CLOSED;
        };
        // SAFETY: `collapsed` is a fresh range in `ctx` under edit cookie `ec`.
        if unsafe { collapsed.Collapse(ec, TF_ANCHOR_START) }.is_err() {
            return ScopeVerdict::FAIL_CLOSED;
        }
        // SAFETY: `collapsed` is a valid empty range in `ctx` under edit cookie `ec`.
        // Collapsed re-query stays unconditionally FAIL_CLOSED on ANY error (never relaxed by
        // `allow_e_fail` or `E_NOTIMPL`, because the initial `GetValue` already succeeded).
        let Ok(re_val) = (unsafe { prop.GetValue(ec, &collapsed) }) else {
            return ScopeVerdict::FAIL_CLOSED;
        };
        if re_val.is_empty() {
            return ScopeVerdict::NORMAL;
        }
        re_val
    } else {
        value
    };

    // A non-empty VARIANT was stored in `GUID_PROP_INPUTSCOPE`: strictly fail closed if it
    // cannot be extracted as `IUnknown` or cast to `ITfInputScope`.
    let Ok(unknown) = windows_core::IUnknown::try_from(&value) else {
        return ScopeVerdict::FAIL_CLOSED;
    };
    let Ok(scope) = unknown.cast::<ITfInputScope>() else {
        return ScopeVerdict::FAIL_CLOSED;
    };
    let mut scopes: *mut InputScope = std::ptr::null_mut();
    let mut n = 0u32;
    // SAFETY: `scope` is a live `ITfInputScope`; `_guard` frees `scopes` on every exit path including unwind.
    let res = unsafe { scope.GetInputScopes(&mut scopes, &mut n) };
    let _guard = CoTaskMemGuard(scopes);
    if res.is_err() || (n as usize) > MAX_INPUT_SCOPES || (n > 0 && scopes.is_null()) {
        return ScopeVerdict::FAIL_CLOSED;
    }
    if n == 0 {
        return ScopeVerdict::NORMAL;
    }
    let count = n as usize;
    let mut codes = [0i32; MAX_INPUT_SCOPES];
    // SAFETY: `GetInputScopes` succeeded with `1 <= count <= MAX_INPUT_SCOPES` and non-null `scopes`.
    let slice = unsafe { std::slice::from_raw_parts(scopes, count) };
    for (dst, src) in codes[..count].iter_mut().zip(slice.iter()) {
        *dst = src.0;
    }
    classify_scopes(&codes[..count])
}

/// Boolean sensitivity check for WIN-W5 left-context reads, derived directly from `sample_range`.
///
/// # Safety
/// `ec` is the cookie of the running edit session and `range` belongs to `ctx`.
pub unsafe fn range_is_sensitive(ec: u32, ctx: &ITfContext, range: &ITfRange, allow_e_fail: bool) -> bool {
    // SAFETY: caller contract.
    !unsafe { sample_range(ec, ctx, range, allow_e_fail) }.allow_learning
}

/// Samples privacy signals before sending a key: classifies the active view HWND once (`classify_context_edit`),
/// immediately returning `PASSWORD_OR_PIN` on Edit/RichEdit `ES_PASSWORD` and setting `allow_e_fail` strictly for
/// `HwndEditKind::RichEditNonPassword`, then samples `GUID_PROP_INPUTSCOPE` via `GetAppProperty` on `comp_range`
/// (when composing in `ctx`) or the default selection range inside the active synchronous edit session.
/// Fails closed on any unexpected error.
///
/// # Safety
/// `ec` is the cookie of the running edit session on `ctx`, and `comp_range` (if `Some`) belongs to `ctx`.
pub unsafe fn sample_context(ec: u32, ctx: &ITfContext, comp_range: Option<&ITfRange>) -> ScopeVerdict {
    use windows::Win32::UI::TextServices::TF_DEFAULT_SELECTION;

    // SAFETY: caller contract.
    let allow_e_fail = match unsafe { classify_context_edit(ctx) } {
        HwndEditKind::Password => return ScopeVerdict::PASSWORD_OR_PIN,
        HwndEditKind::RichEditNonPassword => true,
        HwndEditKind::Other => false,
    };
    if let Some(range) = comp_range {
        // SAFETY: caller contract.
        return unsafe { sample_range(ec, ctx, range, allow_e_fail) };
    }
    let mut sel = crate::tsf::SelGuard::new();
    let mut fetched = 0u32;
    // SAFETY: `ec` is the running edit session cookie; `SelGuard` drops `sel.0[0].range` even on unwind.
    let ok = unsafe { ctx.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel.0, &mut fetched) }.is_ok();
    let range = if ok && fetched > 0 { sel.0[0].range.as_ref().cloned() } else { None };
    drop(sel);
    match range {
        Some(r) => {
            // SAFETY: `r` belongs to `ctx` in edit session `ec`.
            unsafe { sample_range(ec, ctx, &r, allow_e_fail) }
        }
        None => ScopeVerdict::FAIL_CLOSED,
    }
}
