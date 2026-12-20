use super::menu::may_register_langbar;
use crate::link::client;
use crate::token;
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_MORE_DATA, ERROR_SUCCESS};
use windows::Win32::System::Registry::{
    RegCloseKey, RegOpenCurrentUser, RegOpenKeyExW, RegQueryValueExW, HKEY, KEY_QUERY_VALUE, KEY_READ, REG_DWORD,
    REG_LINK, REG_OPTION_OPEN_LINK, REG_VALUE_TYPE,
};

/// Process-level S6 gate checked BEFORE querying `ITfLangBarItemMgr` or creating any icon.
pub fn process_may_register_langbar() -> bool {
    let Some(f) = token::process_facts() else {
        return false;
    };
    may_register_langbar(f.session, token::is_service_account(&f.user), f.integrity, client::may_connect())
}

struct RegKey(HKEY);
impl Drop for RegKey {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: opened by `RegOpenCurrentUser` or `RegOpenKeyExW` below.
            unsafe {
                let _ = RegCloseKey(self.0);
            }
        }
    }
}

fn is_symlink(h: HKEY) -> bool {
    let mut ty = REG_VALUE_TYPE::default();
    let mut cb = 0u32;
    // SAFETY: read-only query on opened key handle.
    let rc = unsafe { RegQueryValueExW(h, w!("SymbolicLinkValue"), None, Some(&mut ty), None, Some(&mut cb)) };
    (rc == ERROR_SUCCESS || rc == ERROR_MORE_DATA) && ty == REG_LINK
}

fn open_layer_nolink(parent: HKEY, layer: &str) -> std::result::Result<RegKey, u32> {
    let wname: Vec<u16> = layer.encode_utf16().chain([0]).collect();
    let mut h = HKEY::default();
    // SAFETY: NUL-terminated layer name; `REG_OPTION_OPEN_LINK` opens a symlink itself without following it.
    let rc =
        unsafe { RegOpenKeyExW(parent, PCWSTR(wname.as_ptr()), Some(REG_OPTION_OPEN_LINK.0), KEY_QUERY_VALUE, &mut h) };
    if rc != ERROR_SUCCESS {
        return Err(rc.0);
    }
    let key = RegKey(h);
    if is_symlink(key.0) {
        return Err(ERROR_ACCESS_DENIED.0);
    }
    Ok(key)
}

/// Reads `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\SystemUsesLightTheme`
/// without following any `REG_LINK`. Returns `false` for dark taskbar (`0`), and safely falls back to
/// `true` (light taskbar) on `AppContainer` access denial, missing key, symlink, or unexpected type (§1.1).
pub fn system_uses_light_theme() -> bool {
    let mut hkcu_raw = HKEY::default();
    // SAFETY: valid out pointer; closed by `RegKey`.
    if unsafe { RegOpenCurrentUser(KEY_READ.0, &mut hkcu_raw) } != ERROR_SUCCESS {
        return true;
    }
    let hkcu = RegKey(hkcu_raw);
    let mut cur: Option<RegKey> = None;
    for layer in ["Software", "Microsoft", "Windows", "CurrentVersion", "Themes", "Personalize"] {
        let parent = cur.as_ref().map_or(hkcu.0, |k| k.0);
        let Ok(next) = open_layer_nolink(parent, layer) else {
            return true;
        };
        cur = Some(next);
    }
    let Some(key) = cur else {
        return true;
    };
    let mut ty = REG_VALUE_TYPE::default();
    let mut data = 1u32;
    let mut cb = std::mem::size_of::<u32>() as u32;
    // SAFETY: 4-byte out buffer and static NUL-terminated value name.
    let rc = unsafe {
        RegQueryValueExW(
            key.0,
            w!("SystemUsesLightTheme"),
            None,
            Some(&mut ty),
            Some((&mut data as *mut u32).cast::<u8>()),
            Some(&mut cb),
        )
    };
    if rc == ERROR_SUCCESS && ty == REG_DWORD && cb == 4 {
        data != 0
    } else {
        true
    }
}
