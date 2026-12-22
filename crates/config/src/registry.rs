use crate::schema::{self, AppProfiles, ProfileMode, SettingKey, Settings, APP_PROFILES_MAX};
use crate::store::{SettingsStore, StoreError, WatchHandle};
use std::sync::Arc;
use std::time::Duration;
use windows::core::{w, PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CloseHandle, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_KEY_DELETED, ERROR_MORE_DATA, ERROR_NO_MORE_ITEMS,
    ERROR_PATH_NOT_FOUND, ERROR_SUCCESS, ERROR_UNSUPPORTED_TYPE, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteValueW, RegEnumValueW, RegNotifyChangeKeyValue, RegOpenCurrentUser,
    RegOpenKeyExW, RegQueryValueExW, RegSetValueExW, HKEY, KEY_CREATE_SUB_KEY, KEY_NOTIFY, KEY_QUERY_VALUE, KEY_READ,
    KEY_SET_VALUE, KEY_WRITE, REG_CREATE_KEY_DISPOSITION, REG_DWORD, REG_LINK, REG_NOTIFY_CHANGE_LAST_SET,
    REG_NOTIFY_CHANGE_NAME, REG_OPENED_EXISTING_KEY, REG_OPTION_NON_VOLATILE, REG_OPTION_OPEN_LINK, REG_SAM_FLAGS,
    REG_SZ, REG_VALUE_TYPE,
};
use windows::Win32::System::Threading::{
    CreateEventW, ResetEvent, SetEvent, WaitForMultipleObjects, WaitForSingleObject, INFINITE,
};

pub const DEBOUNCE: Duration = Duration::from_millis(200);
const ERROR_BACKOFF: Duration = Duration::from_millis(500);
const MAX_ENUM_VALUES: u32 = 2048;

/// RAII wrapper around an opened `HKEY`.
pub struct RegKey(pub HKEY);

impl Drop for RegKey {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: handle opened by this module, closed once.
            unsafe {
                let _ = RegCloseKey(self.0);
            }
        }
    }
}

struct EventHandle(HANDLE);

// SAFETY: Win32 Event kernel handles are safe to signal and wait on across threads;
// `Arc<EventHandle>` guarantees `CloseHandle` runs once after all threads finish using it.
unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

impl EventHandle {
    fn new_manual_reset() -> Option<Self> {
        // SAFETY: creates an unnamed manual-reset event, initially non-signaled.
        unsafe { CreateEventW(None, true, false, None) }.ok().map(Self)
    }

    fn signal(&self) {
        // SAFETY: live event handle.
        unsafe {
            let _ = SetEvent(self.0);
        }
    }

    fn reset(&self) {
        // SAFETY: live event handle.
        unsafe {
            let _ = ResetEvent(self.0);
        }
    }

    fn is_signaled(&self) -> bool {
        // SAFETY: live event handle.
        unsafe { WaitForSingleObject(self.0, 0) != WAIT_TIMEOUT }
    }

    fn wait_timeout(&self, dur: Duration) -> bool {
        let ms = dur.as_millis().min((u32::MAX - 1) as u128) as u32;
        // SAFETY: live event handle.
        unsafe { WaitForSingleObject(self.0, ms) != WAIT_TIMEOUT }
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        // SAFETY: created by `CreateEventW`, closed once.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

enum WaitOutcome {
    Changed,
    Stopped,
    Error,
}

fn wait_change_or_stop(change_ev: &EventHandle, stop_ev: &EventHandle) -> WaitOutcome {
    let handles = [stop_ev.0, change_ev.0];
    // SAFETY: both handles are live manual-reset event handles; `stop_ev` has index 0 so stop wins ties.
    let w = unsafe { WaitForMultipleObjects(&handles, false, INFINITE) };
    if w == WAIT_OBJECT_0 {
        WaitOutcome::Stopped
    } else if w.0 == WAIT_OBJECT_0.0 + 1 {
        WaitOutcome::Changed
    } else {
        WaitOutcome::Error
    }
}

pub fn wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

pub fn open_hkcu(sam: REG_SAM_FLAGS) -> Result<RegKey, u32> {
    let mut h = HKEY::default();
    // SAFETY: valid out pointer; closed by `RegKey`.
    let rc = unsafe { RegOpenCurrentUser(sam.0, &mut h) };
    if rc == ERROR_SUCCESS {
        Ok(RegKey(h))
    } else {
        Err(rc.0)
    }
}

pub fn is_symlink(h: HKEY) -> bool {
    let mut ty = REG_VALUE_TYPE::default();
    let mut cb = 0u32;
    // SAFETY: `h` opened with `KEY_QUERY_VALUE`.
    let rc = unsafe { RegQueryValueExW(h, w!("SymbolicLinkValue"), None, Some(&mut ty), None, Some(&mut cb)) };
    (rc == ERROR_SUCCESS || rc == ERROR_MORE_DATA) && ty == REG_LINK
}

pub fn open_layer_nolink(parent: HKEY, layer: &str, sam: REG_SAM_FLAGS) -> Result<RegKey, u32> {
    let wname = wide_nul(layer);
    let mut h = HKEY::default();
    // SAFETY: `REG_OPTION_OPEN_LINK` opens a symlink key as itself rather than following it.
    let rc = unsafe {
        RegOpenKeyExW(parent, PCWSTR(wname.as_ptr()), Some(REG_OPTION_OPEN_LINK.0), sam | KEY_QUERY_VALUE, &mut h)
    };
    if rc != ERROR_SUCCESS {
        return Err(rc.0);
    }
    let key = RegKey(h);
    if is_symlink(key.0) {
        return Err(ERROR_ACCESS_DENIED.0);
    }
    Ok(key)
}

pub fn open_path_nolink(root: HKEY, subkey_path: &str, final_sam: REG_SAM_FLAGS) -> Result<RegKey, u32> {
    let layers: Vec<&str> = subkey_path.split('\\').collect();
    if layers.is_empty() || layers.iter().any(|s| s.is_empty()) {
        return Err(ERROR_PATH_NOT_FOUND.0);
    }
    let mut cur: Option<RegKey> = None;
    let last = layers.len() - 1;
    for (i, layer) in layers.iter().enumerate() {
        let parent = cur.as_ref().map_or(root, |k| k.0);
        let sam = if i == last { final_sam } else { KEY_QUERY_VALUE };
        cur = Some(open_layer_nolink(parent, layer, sam)?);
    }
    cur.ok_or(ERROR_PATH_NOT_FOUND.0)
}

pub fn create_or_open_path_nolink(root: HKEY, subkey_path: &str, final_sam: REG_SAM_FLAGS) -> Result<RegKey, u32> {
    let layers: Vec<&str> = subkey_path.split('\\').collect();
    if layers.is_empty() || layers.iter().any(|s| s.is_empty()) {
        return Err(ERROR_PATH_NOT_FOUND.0);
    }
    let mut cur: Option<RegKey> = None;
    let last = layers.len() - 1;
    for (i, layer) in layers.iter().enumerate() {
        let parent = cur.as_ref().map_or(root, |k| k.0);
        let sam = if i == last { final_sam | KEY_QUERY_VALUE } else { KEY_QUERY_VALUE | KEY_CREATE_SUB_KEY };
        match open_layer_nolink(parent, layer, sam) {
            Ok(k) => cur = Some(k),
            Err(rc) if rc == ERROR_FILE_NOT_FOUND.0 || rc == ERROR_PATH_NOT_FOUND.0 => {
                let wname = wide_nul(layer);
                let mut h = HKEY::default();
                let mut disp = REG_CREATE_KEY_DISPOSITION::default();
                // SAFETY: `wname` is NUL-terminated; `h` closed by `RegKey`.
                let crc = unsafe {
                    RegCreateKeyExW(
                        parent,
                        PCWSTR(wname.as_ptr()),
                        None,
                        PCWSTR::null(),
                        REG_OPTION_NON_VOLATILE,
                        sam,
                        None,
                        &mut h,
                        Some(&mut disp),
                    )
                };
                if crc != ERROR_SUCCESS {
                    return Err(crc.0);
                }
                let created = RegKey(h);
                if disp == REG_OPENED_EXISTING_KEY {
                    drop(created);
                    cur = Some(open_layer_nolink(parent, layer, sam)?);
                } else {
                    if is_symlink(created.0) {
                        return Err(ERROR_ACCESS_DENIED.0);
                    }
                    cur = Some(created);
                }
            }
            Err(rc) => return Err(rc),
        }
    }
    cur.ok_or(ERROR_PATH_NOT_FOUND.0)
}

pub fn query_dword(key: HKEY, name: &str) -> (u32, u32) {
    let wname = wide_nul(name);
    let mut ty = REG_VALUE_TYPE::default();
    let mut data = 0u32;
    let mut cb = std::mem::size_of::<u32>() as u32;
    // SAFETY: `data` is 4 bytes; `wname` is NUL-terminated.
    let rc = unsafe {
        RegQueryValueExW(
            key,
            PCWSTR(wname.as_ptr()),
            None,
            Some(&mut ty),
            Some((&mut data as *mut u32).cast::<u8>()),
            Some(&mut cb),
        )
    };
    if rc == ERROR_MORE_DATA {
        return (ERROR_UNSUPPORTED_TYPE.0, 0);
    }
    if rc != ERROR_SUCCESS {
        return (rc.0, 0);
    }
    if ty != REG_DWORD || cb != 4 {
        return (ERROR_UNSUPPORTED_TYPE.0, 0);
    }
    (ERROR_SUCCESS.0, data)
}

pub fn query_sz_bounded(key: HKEY, name: &str, max_bytes: u32) -> Option<String> {
    let wname = wide_nul(name);
    let mut ty = REG_VALUE_TYPE::default();
    let mut cb = 0u32;
    // SAFETY: querying type and size first.
    let rc = unsafe { RegQueryValueExW(key, PCWSTR(wname.as_ptr()), None, Some(&mut ty), None, Some(&mut cb)) };
    if rc != ERROR_SUCCESS || ty != REG_SZ || cb == 0 || cb > max_bytes || !cb.is_multiple_of(2) {
        return None;
    }
    let mut buf = vec![0u16; (cb / 2) as usize];
    // SAFETY: `buf` holds `cb` bytes.
    let rc2 = unsafe {
        RegQueryValueExW(
            key,
            PCWSTR(wname.as_ptr()),
            None,
            Some(&mut ty),
            Some(buf.as_mut_ptr().cast::<u8>()),
            Some(&mut cb),
        )
    };
    if rc2 != ERROR_SUCCESS || ty != REG_SZ || cb == 0 || !cb.is_multiple_of(2) || (cb as usize) > buf.len() * 2 {
        return None;
    }
    let slice = &buf[..(cb as usize) / 2];
    let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    String::from_utf16(&slice[..end]).ok()
}

pub fn write_dword_under(root: HKEY, subkey_path: &str, name: &str, value: u32) -> Result<(), u32> {
    let key = create_or_open_path_nolink(root, subkey_path, KEY_SET_VALUE)?;
    let wname = wide_nul(name);
    let bytes = value.to_le_bytes();
    // SAFETY: NUL-terminated name and 4-byte DWORD slice.
    let rc = unsafe { RegSetValueExW(key.0, PCWSTR(wname.as_ptr()), None, REG_DWORD, Some(&bytes)) };
    if rc == ERROR_SUCCESS {
        Ok(())
    } else {
        Err(rc.0)
    }
}

pub fn write_sz_under(root: HKEY, subkey_path: &str, name: &str, value: &str) -> Result<(), u32> {
    if value.contains('\0') {
        return Err(ERROR_ACCESS_DENIED.0);
    }
    let key = create_or_open_path_nolink(root, subkey_path, KEY_SET_VALUE)?;
    let wname = wide_nul(name);
    let bytes: Vec<u8> = wide_nul(value).into_iter().flat_map(u16::to_le_bytes).collect();
    // SAFETY: NUL-terminated name and UTF-16LE NUL-terminated string bytes.
    let rc = unsafe { RegSetValueExW(key.0, PCWSTR(wname.as_ptr()), None, REG_SZ, Some(&bytes)) };
    if rc == ERROR_SUCCESS {
        Ok(())
    } else {
        Err(rc.0)
    }
}

pub fn delete_value_under(root: HKEY, subkey_path: &str, name: &str) -> Result<(), u32> {
    match open_path_nolink(root, subkey_path, KEY_SET_VALUE) {
        Ok(key) => {
            let wname = wide_nul(name);
            // SAFETY: `key.0` is an opened non-link key handle; `wname` is NUL-terminated.
            let rc = unsafe { RegDeleteValueW(key.0, PCWSTR(wname.as_ptr())) };
            if rc == ERROR_SUCCESS || rc == ERROR_FILE_NOT_FOUND {
                Ok(())
            } else {
                Err(rc.0)
            }
        }
        Err(rc) if rc == ERROR_FILE_NOT_FOUND.0 || rc == ERROR_PATH_NOT_FOUND.0 => Ok(()),
        Err(rc) => Err(rc),
    }
}

pub fn read_app_profiles(settings_key: HKEY) -> Result<Vec<(String, u32)>, u32> {
    let sub = match open_layer_nolink(settings_key, schema::SUBKEY_APP_PROFILES, KEY_READ) {
        Ok(sub) => sub,
        Err(rc) if is_missing_rc(rc) => return Ok(Vec::new()),
        Err(rc) => return Err(rc),
    };
    let mut out = Vec::new();
    let mut name_buf = vec![0u16; 256];
    for idx in 0..MAX_ENUM_VALUES {
        let mut name_len = name_buf.len() as u32;
        let mut ty = 0u32;
        let mut data = 0u32;
        let mut data_len = std::mem::size_of::<u32>() as u32;
        // SAFETY: live buffers and out pointers.
        let rc = unsafe {
            RegEnumValueW(
                sub.0,
                idx,
                Some(PWSTR(name_buf.as_mut_ptr())),
                &mut name_len,
                None,
                Some(&mut ty),
                Some((&mut data as *mut u32).cast::<u8>()),
                Some(&mut data_len),
            )
        };
        if rc == ERROR_NO_MORE_ITEMS {
            break;
        }
        if rc == ERROR_SUCCESS {
            if ty == REG_DWORD.0 && data_len == 4 {
                out.push((String::from_utf16_lossy(&name_buf[..name_len as usize]), data));
            } else {
                return Err(ERROR_UNSUPPORTED_TYPE.0);
            }
        } else {
            return Err(rc.0);
        }
    }
    Ok(out)
}

fn read_app_profiles_under(root: HKEY, subkey_path: &str) -> Result<AppProfiles, u32> {
    let key = match open_path_nolink(root, subkey_path, KEY_READ) {
        Ok(key) => key,
        Err(rc) if is_missing_rc(rc) => return Ok(AppProfiles::new()),
        Err(rc) => return Err(rc),
    };
    Ok(schema::sanitize_app_profiles(read_app_profiles(key.0)?))
}

pub fn read_settings_under(root: HKEY, subkey_path: &str) -> Result<Settings, u32> {
    let key = match open_path_nolink(root, subkey_path, KEY_READ) {
        Ok(key) => key,
        Err(rc) if is_missing_rc(rc) => return Ok(Settings::default()),
        Err(rc) => return Err(rc),
    };
    let profiles = read_app_profiles(key.0)?;
    let query_err = std::cell::Cell::new(None);
    let settings = Settings::from_lookup(
        |name| {
            if query_err.get().is_some() {
                return None;
            }
            let (rc, data) = query_dword(key.0, name);
            if rc == ERROR_SUCCESS.0 {
                Some(data)
            } else if rc == ERROR_FILE_NOT_FOUND.0 {
                None
            } else {
                query_err.set(Some(rc));
                None
            }
        },
        profiles,
    );
    match query_err.get() {
        Some(rc) => Err(rc),
        None => Ok(settings),
    }
}

fn is_missing_rc(rc: u32) -> bool {
    rc == ERROR_FILE_NOT_FOUND.0 || rc == ERROR_PATH_NOT_FOUND.0
}

fn is_valid_subkey(subkey: &str) -> bool {
    !subkey.is_empty() && subkey.split('\\').all(|s| !s.is_empty())
}

/// Finds the deepest existing ancestor of `subkey_path` under `root` (or `None` to watch `root`)
/// along with the missing immediate child layer name beneath that ancestor.
fn open_deepest_ancestor(root: HKEY, subkey_path: &str) -> Result<(Option<RegKey>, &str), u32> {
    let layers: Vec<&str> = subkey_path.split('\\').collect();
    if layers.is_empty() || layers.iter().any(|s| s.is_empty()) {
        return Err(ERROR_PATH_NOT_FOUND.0);
    }
    for prefix_len in (1..layers.len()).rev() {
        let prefix = layers[..prefix_len].join("\\");
        match open_path_nolink(root, &prefix, KEY_READ | KEY_NOTIFY) {
            Ok(key) => return Ok((Some(key), layers[prefix_len])),
            Err(rc) if is_missing_rc(rc) => continue,
            Err(rc) => return Err(rc),
        }
    }
    Ok((None, layers[0]))
}

fn map_win32_err(rc: u32) -> StoreError {
    if rc == ERROR_ACCESS_DENIED.0 {
        StoreError::AccessDenied
    } else {
        StoreError::Os(rc)
    }
}

/// Anti-symlink `HKCU\<subkey>` implementation of `SettingsStore`.
pub struct RegistryStore {
    subkey: String,
}

impl RegistryStore {
    pub fn new(subkey: impl Into<String>) -> Self {
        Self { subkey: subkey.into() }
    }

    pub fn read_custom_shuangpin_name(&self) -> Option<String> {
        let hkcu = open_hkcu(KEY_READ).ok()?;
        let key = open_path_nolink(hkcu.0, &self.subkey, KEY_READ).ok()?;
        let raw = query_sz_bounded(key.0, schema::VAL_SHUANGPIN_CUSTOM_NAME, 512)?;
        schema::sanitize_shuangpin_custom_name(&raw)
    }
}

impl SettingsStore for RegistryStore {
    fn load(&self) -> Result<Settings, StoreError> {
        let hkcu = open_hkcu(KEY_READ).map_err(map_win32_err)?;
        read_settings_under(hkcu.0, &self.subkey).map_err(map_win32_err)
    }

    fn write(&self, key: SettingKey, value: u32) -> Result<(), StoreError> {
        let hkcu = open_hkcu(KEY_READ | KEY_WRITE).map_err(map_win32_err)?;
        let sanitized = schema::sanitize_value(key, value);
        write_dword_under(hkcu.0, &self.subkey, key.reg_name(), sanitized).map_err(map_win32_err)
    }

    fn app_profiles(&self) -> Result<AppProfiles, StoreError> {
        let hkcu = open_hkcu(KEY_READ).map_err(map_win32_err)?;
        read_app_profiles_under(hkcu.0, &self.subkey).map_err(map_win32_err)
    }

    fn set_app_profile(&self, exe: &str, mode: Option<ProfileMode>) -> Result<(), StoreError> {
        let clean = schema::sanitize_app_profile_name(exe).ok_or(StoreError::InvalidValue)?;
        let hkcu = open_hkcu(KEY_READ | KEY_WRITE).map_err(map_win32_err)?;
        let subkey = format!(r"{}\{}", self.subkey, schema::SUBKEY_APP_PROFILES);
        match mode {
            Some(m) => {
                let current = read_app_profiles_under(hkcu.0, &self.subkey).map_err(map_win32_err)?;
                if !current.contains_key(&clean) && current.len() >= APP_PROFILES_MAX {
                    return Err(StoreError::LimitReached);
                }
                write_dword_under(hkcu.0, &subkey, &clean, u32::from(m.to_u8())).map_err(map_win32_err)
            }
            None => delete_value_under(hkcu.0, &subkey, &clean).map_err(map_win32_err),
        }
    }

    fn watch(&self, on_change: Box<dyn Fn() + Send>) -> WatchHandle {
        if !is_valid_subkey(&self.subkey) {
            return WatchHandle::new(|| {});
        }
        let Some(stop_ev) = EventHandle::new_manual_reset().map(Arc::new) else {
            return WatchHandle::new(|| {});
        };
        let stop_t = Arc::clone(&stop_ev);
        let subkey = self.subkey.clone();
        let handle = std::thread::Builder::new()
            .name("config-watch".to_owned())
            .spawn(move || {
                let Some(change_ev) = EventHandle::new_manual_reset() else {
                    return;
                };
                let mut notified_missing = false;
                while !stop_t.is_signaled() {
                    let Ok(hkcu) = open_hkcu(KEY_READ | KEY_NOTIFY) else {
                        if stop_t.wait_timeout(ERROR_BACKOFF) {
                            return;
                        }
                        continue;
                    };
                    match open_path_nolink(hkcu.0, &subkey, KEY_READ | KEY_NOTIFY) {
                        Ok(key) => {
                            notified_missing = false;
                            while !stop_t.is_signaled() {
                                change_ev.reset();
                                // SAFETY: `key.0` is an opened non-link key handle; `change_ev.0` outlives `key`.
                                let rc = unsafe {
                                    RegNotifyChangeKeyValue(
                                        key.0,
                                        true,
                                        REG_NOTIFY_CHANGE_NAME | REG_NOTIFY_CHANGE_LAST_SET,
                                        Some(change_ev.0),
                                        true,
                                    )
                                };
                                if rc == ERROR_KEY_DELETED {
                                    on_change();
                                    notified_missing = true;
                                    break;
                                }
                                if rc != ERROR_SUCCESS {
                                    if stop_t.wait_timeout(ERROR_BACKOFF) {
                                        return;
                                    }
                                    break;
                                }
                                on_change();
                                match wait_change_or_stop(&change_ev, &stop_t) {
                                    WaitOutcome::Changed => {
                                        if stop_t.wait_timeout(DEBOUNCE) {
                                            return;
                                        }
                                    }
                                    WaitOutcome::Stopped => return,
                                    WaitOutcome::Error => {
                                        if stop_t.wait_timeout(ERROR_BACKOFF) {
                                            return;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        Err(rc) if is_missing_rc(rc) => {
                            if !notified_missing {
                                on_change();
                                notified_missing = true;
                            }
                            let Ok((ancestor_opt, missing_child)) = open_deepest_ancestor(hkcu.0, &subkey) else {
                                if stop_t.wait_timeout(ERROR_BACKOFF) {
                                    return;
                                }
                                continue;
                            };
                            let ancestor_hkey = ancestor_opt.as_ref().map_or(hkcu.0, |k| k.0);
                            change_ev.reset();
                            // SAFETY: non-recursive watch on deepest existing ancestor; `change_ev.0` outlives `ancestor_opt` and `hkcu`.
                            let rc = unsafe {
                                RegNotifyChangeKeyValue(
                                    ancestor_hkey,
                                    false,
                                    REG_NOTIFY_CHANGE_NAME,
                                    Some(change_ev.0),
                                    true,
                                )
                            };
                            if rc != ERROR_SUCCESS {
                                if stop_t.wait_timeout(ERROR_BACKOFF) {
                                    return;
                                }
                                continue;
                            }
                            match open_layer_nolink(ancestor_hkey, missing_child, KEY_QUERY_VALUE) {
                                Ok(_) => continue,
                                Err(rc) if is_missing_rc(rc) => {}
                                Err(_) => {
                                    if stop_t.wait_timeout(ERROR_BACKOFF) {
                                        return;
                                    }
                                    continue;
                                }
                            }
                            match wait_change_or_stop(&change_ev, &stop_t) {
                                WaitOutcome::Changed => {}
                                WaitOutcome::Stopped => return,
                                WaitOutcome::Error => {
                                    if stop_t.wait_timeout(ERROR_BACKOFF) {
                                        return;
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            if stop_t.wait_timeout(ERROR_BACKOFF) {
                                return;
                            }
                        }
                    }
                }
            })
            .ok();
        WatchHandle::new(move || {
            stop_ev.signal();
            if let Some(jh) = handle {
                let _ = jh.join();
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Registry::{RegDeleteTreeW, REG_OPTION_VOLATILE};

    #[test]
    fn read_settings_distinguishes_missing_keys_from_corrupt_types() {
        let hkcu = open_hkcu(KEY_READ | KEY_WRITE).unwrap();
        let subkey = format!(r"Software\BopoMolaMiniTest_{}", std::process::id());
        let wsub = wide_nul(&subkey);
        unsafe {
            let _ = RegDeleteTreeW(hkcu.0, PCWSTR(wsub.as_ptr()));
        }
        assert!(read_settings_under(hkcu.0, &subkey).unwrap() == Settings::default());

        let mut h = HKEY::default();
        let rc = unsafe {
            RegCreateKeyExW(
                hkcu.0,
                PCWSTR(wsub.as_ptr()),
                None,
                PCWSTR::null(),
                REG_OPTION_VOLATILE,
                KEY_READ | KEY_WRITE,
                None,
                &mut h,
                None,
            )
        };
        assert_eq!(rc, ERROR_SUCCESS);
        let _guard = RegKey(h);

        write_sz_under(hkcu.0, &subkey, SettingKey::Layout.reg_name(), "not-a-dword").unwrap();
        assert!(read_settings_under(hkcu.0, &subkey) == Err(ERROR_UNSUPPORTED_TYPE.0));
        write_sz_under(hkcu.0, &subkey, SettingKey::Layout.reg_name(), "x").unwrap();
        assert!(read_settings_under(hkcu.0, &subkey) == Err(ERROR_UNSUPPORTED_TYPE.0));

        unsafe {
            let _ = RegDeleteTreeW(hkcu.0, PCWSTR(wsub.as_ptr()));
        }
    }
}
