use windows::Win32::Foundation::HWND;
use windows::Win32::UI::TextServices::{
    IS_ALPHANUMERIC_PIN, IS_ALPHANUMERIC_PIN_SET, IS_EMAIL_SMTPEMAILADDRESS, IS_EMAIL_USERNAME,
    IS_EMAILNAME_OR_ADDRESS, IS_LOGINNAME, IS_NUMERIC_PASSWORD, IS_NUMERIC_PIN, IS_PASSWORD, IS_PRIVATE, ITfContext,
    ITfRange,
};
use windows::Win32::UI::WindowsAndMessaging::ES_PASSWORD;

/// Most codes `ITfInputScope::GetInputScopes` may answer; a longer list is not read.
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

/// Win32 `ES_PASSWORD` window style bit, valid on Edit / RichEdit controls.
pub const ES_PASSWORD_STYLE: u32 = ES_PASSWORD as u32;

/// Buffer length (in UTF-16 code units, including NUL) passed to `GetClassNameW`.
/// Any return length `>= CLASS_NAME_BUF_LEN - 1` is treated as truncated and rejected.
pub const CLASS_NAME_BUF_LEN: usize = 64;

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

pub use bopomola_protocol::ids::PASSWORD_MANAGERS;

/// Classification of the active TSF view window (`GetClassNameW` + `GWL_STYLE`) for privacy gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwndEditKind {
    /// Confirmed Win32 `Edit` or `RichEdit` control with `ES_PASSWORD` set -> block immediately.
    Password,
    /// Any other window, also one whose class or style cannot be read.
    Other,
}

/// What the field in the current TSF context/range allows. A field that does not say what it takes is an ordinary one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeVerdict {
    /// Whether this field allows learning, left-context reads, and `CjkSpacing` (`false` on all 10
    /// sensitive `InputScope` values and `ES_PASSWORD`).
    pub allow_learning: bool,
    /// Whether the candidate window must be suppressed (`true` on the 5 password/PIN codes or `ES_PASSWORD`).
    pub suppress_cand: bool,
}

impl ScopeVerdict {
    pub const NORMAL: Self = Self { allow_learning: true, suppress_cand: false };
    pub const PRIVATE_ONLY: Self = Self { allow_learning: false, suppress_cand: false };
    pub const PASSWORD_OR_PIN: Self = Self { allow_learning: false, suppress_cand: true };

    /// Returns `true` when `CjkSpacing` must be suppressed and `LastCharKind` reset to `Unknown`
    /// (`PASSWORD_OR_PIN`, `PRIVATE_ONLY`, and `ES_PASSWORD`).
    pub const fn blocks_cjk_spacing(self) -> bool {
        !self.allow_learning
    }

    /// Returns `true` when hint popups (`modehint`) must be suppressed
    /// (`PASSWORD_OR_PIN` and `ES_PASSWORD`; allows `NORMAL` and `PRIVATE_ONLY`).
    pub const fn blocks_hint(self) -> bool {
        self.suppress_cand
    }
}

/// Single source of truth for classifying a slice of `InputScope` integer codes.
pub fn classify_scopes(scopes: &[i32]) -> ScopeVerdict {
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
    ScopeVerdict { allow_learning, suppress_cand }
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

/// Queries the current host process's cached executable basename and returns whether learning is allowed.
/// Unavailable image path fails closed (`false`).
pub fn query_current_process_allows_learning() -> bool {
    !is_app_blocked(super::appinfo::raw_exe_basename())
}

fn matches_ascii_ci(class_name: &[u16], expected: &str) -> bool {
    class_name.len() == expected.len()
        && class_name.iter().zip(expected.bytes()).all(|(&u, b)| u <= 0x7F && (u as u8).to_ascii_lowercase() == b)
}

pub fn is_edit_class_utf16(class_name: &[u16]) -> bool {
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

/// Classifies a Win32 window by its class name and `GWL_STYLE`; `ES_PASSWORD` has that meaning only in `EDIT_PASSWORD_CLASSES`.
pub fn classify_edit_kind(class_name: &[u16], style: u32) -> HwndEditKind {
    if (style & ES_PASSWORD_STYLE) != 0 && is_edit_class_utf16(class_name) {
        HwndEditKind::Password
    } else {
        HwndEditKind::Other
    }
}

/// Classifies a Win32 `HWND` via read-only `GetClassNameW` and `GetWindowLongW(GWL_STYLE)`.
/// NEVER calls `SendMessage`.
pub fn classify_hwnd_edit(hwnd: HWND) -> HwndEditKind {
    use windows::Win32::UI::WindowsAndMessaging::{GWL_STYLE, GetClassNameW, GetWindowLongW};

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
/// gating. Any failure to obtain the view or `HWND` returns `HwndEditKind::Other`.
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

/// Samples `GUID_PROP_INPUTSCOPE` on `range` inside an active TSF edit session. Whatever keeps the answer from being read
/// leaves an ordinary field.
///
/// # Safety
/// `ec` is the cookie of the running edit session and `range` belongs to `ctx`.
pub unsafe fn sample_range(ec: u32, ctx: &ITfContext, range: &ITfRange) -> ScopeVerdict {
    // SAFETY: caller contract.
    unsafe { read_scopes(ec, ctx, range) }.unwrap_or(ScopeVerdict::NORMAL)
}

/// `None`: the app does not say what `range` takes.
///
/// # Safety
/// As `sample_range`.
unsafe fn read_scopes(ec: u32, ctx: &ITfContext, range: &ITfRange) -> Option<ScopeVerdict> {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::TextServices::{GUID_PROP_INPUTSCOPE, ITfInputScope, InputScope, TF_ANCHOR_START};
    use windows_core::{IUnknown, Interface};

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
    let prop = unsafe { ctx.GetAppProperty(&GUID_PROP_INPUTSCOPE) }.ok()?;
    // SAFETY: caller contract.
    let mut value = unsafe { prop.GetValue(ec, range) }.ok()?;
    // SAFETY: caller contract.
    if value.is_empty() && !unsafe { range.IsEmpty(ec) }.ok()?.as_bool() {
        // A selection over several values answers with none: ask at its start.
        // SAFETY: caller contract; `start` is a fresh range in `ctx`.
        value = unsafe {
            let start = range.Clone().ok()?;
            start.Collapse(ec, TF_ANCHOR_START).ok()?;
            prop.GetValue(ec, &start).ok()?
        };
    }
    let scope = IUnknown::try_from(&value).ok()?.cast::<ITfInputScope>().ok()?;
    let mut scopes: *mut InputScope = std::ptr::null_mut();
    let mut n = 0u32;
    // SAFETY: `scope` is a live `ITfInputScope`; `_guard` frees `scopes` on every exit path including unwind.
    let res = unsafe { scope.GetInputScopes(&mut scopes, &mut n) };
    let _guard = CoTaskMemGuard(scopes);
    let count = n as usize;
    if res.is_err() || scopes.is_null() || count > MAX_INPUT_SCOPES {
        return None;
    }
    // SAFETY: `GetInputScopes` succeeded with `count` codes at non-null `scopes`; `InputScope` is a transparent `i32`.
    Some(classify_scopes(unsafe { std::slice::from_raw_parts(scopes.cast::<i32>(), count) }))
}

/// Boolean sensitivity check for WIN-W5 left-context reads, derived directly from `sample_range`.
///
/// # Safety
/// `ec` is the cookie of the running edit session and `range` belongs to `ctx`.
pub unsafe fn range_is_sensitive(ec: u32, ctx: &ITfContext, range: &ITfRange) -> bool {
    // SAFETY: caller contract.
    !unsafe { sample_range(ec, ctx, range) }.allow_learning
}

/// Samples privacy signals before sending a key: `PASSWORD_OR_PIN` on an Edit/RichEdit `ES_PASSWORD` window, otherwise the
/// `GUID_PROP_INPUTSCOPE` of `comp_range` (when composing in `ctx`) or of the default selection.
///
/// # Safety
/// `ec` is the cookie of the running edit session on `ctx`, and `comp_range` (if `Some`) belongs to `ctx`.
pub unsafe fn sample_context(ec: u32, ctx: &ITfContext, comp_range: Option<&ITfRange>) -> ScopeVerdict {
    // SAFETY: caller contract.
    unsafe {
        if classify_context_edit(ctx) == HwndEditKind::Password {
            return ScopeVerdict::PASSWORD_OR_PIN;
        }
        match comp_range {
            Some(range) => sample_range(ec, ctx, range),
            None => selection(ec, ctx).map_or(ScopeVerdict::NORMAL, |range| sample_range(ec, ctx, &range)),
        }
    }
}

/// The range of the default selection: where typed text goes. `None`: nothing can be typed in `ctx` now.
///
/// # Safety
/// `ec` is the cookie of the running edit session on `ctx`.
pub unsafe fn selection(ec: u32, ctx: &ITfContext) -> Option<ITfRange> {
    use windows::Win32::UI::TextServices::TF_DEFAULT_SELECTION;

    let mut sel = crate::tsf::SelGuard::new();
    let mut fetched = 0u32;
    // SAFETY: caller contract; `SelGuard` drops the range even on unwind.
    unsafe { ctx.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel.0, &mut fetched) }.ok()?;
    if fetched > 0 { sel.0[0].range.as_ref().cloned() } else { None }
}
