#![cfg_attr(not(test), windows_subsystem = "windows")]

use bopomola_protocol::ids::IDS;
use bopomola_winutil::{fs::OwnedHandle, guard, token};
use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Security::{
    DuplicateTokenEx, SecurityImpersonation, TOKEN_ADJUST_DEFAULT, TOKEN_ADJUST_SESSIONID, TOKEN_ASSIGN_PRIMARY,
    TOKEN_DUPLICATE, TOKEN_QUERY, TokenPrimary,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, SetDefaultDllDirectories};
use windows::Win32::System::Threading::{
    CreateProcessWithTokenW, GetExitCodeProcess, OpenProcess, OpenProcessToken, PROCESS_INFORMATION,
    PROCESS_QUERY_LIMITED_INFORMATION, STARTUPINFOW, TerminateProcess, WaitForSingleObject,
};
use windows::Win32::UI::TextServices::{
    CLSID_TF_InputProcessorProfiles, CLSID_TF_ThreadMgr, GUID_TFCAT_TIP_KEYBOARD, ITfInputProcessorProfileMgr,
    ITfInputProcessorProfiles, ITfThreadMgr, TF_INPUTPROCESSORPROFILE as Profile, TF_IPP_FLAG_ENABLED,
    TF_IPP_FLAG_SUBSTITUTEDBYINPUTPROCESSOR, TF_IPPMF_FORSESSION, TF_PROFILETYPE_INPUTPROCESSOR,
    TF_PROFILETYPE_KEYBOARDLAYOUT,
};
use windows::Win32::UI::WindowsAndMessaging::{GetShellWindow, GetWindowThreadProcessId};
use windows::core::{GUID, HSTRING, Interface, PCWSTR, PWSTR, Result};

const ZH_TW: u16 = 0x0404;
const BOPOMOFO: GUID = GUID::from_u128(0xb115690a_ea02_48d5_a231_e3578d2fdf80);
const BOPOMOFO_PROFILE: GUID = GUID::from_u128(0xb2f9c502_1742_11d4_9790_0080c882687e);
const SWITCHED: u32 = 10;
const NO_ALTERNATIVE: u32 = 11;
const SWITCH_FAILED: u32 = 12;
const NO_DESKTOP: u32 = 13;

fn is_mini(p: &Profile) -> bool {
    p.dwProfileType == TF_PROFILETYPE_INPUTPROCESSOR
        && p.langid == ZH_TW
        && p.clsid == GUID::from_u128(IDS.clsid)
        && p.guidProfile == GUID::from_u128(IDS.profile)
}

fn preference(p: &Profile) -> Option<u8> {
    if p.dwFlags & TF_IPP_FLAG_ENABLED == 0 || p.dwFlags & TF_IPP_FLAG_SUBSTITUTEDBYINPUTPROCESSOR != 0 {
        return None;
    }
    match p.dwProfileType {
        TF_PROFILETYPE_INPUTPROCESSOR
            if p.catid == GUID_TFCAT_TIP_KEYBOARD && p.clsid != GUID::from_u128(IDS.clsid) =>
        {
            match p.langid {
                ZH_TW if p.clsid == BOPOMOFO && p.guidProfile == BOPOMOFO_PROFILE => Some(0),
                ZH_TW => Some(1),
                0x0c04 | 0x1404 => Some(2),
                _ => Some(4),
            }
        }
        TF_PROFILETYPE_KEYBOARDLAYOUT if !p.hkl.0.is_null() => Some(3),
        _ => None,
    }
}

fn active(manager: &ITfInputProcessorProfileMgr) -> Result<Profile> {
    let mut profile = Profile::default();
    // SAFETY: Both arguments are valid for the entire call. S_FALSE leaves no active profile.
    unsafe { manager.GetActiveProfile(&GUID_TFCAT_TIP_KEYBOARD, &mut profile)? };
    if !matches!(profile.dwProfileType, TF_PROFILETYPE_INPUTPROCESSOR | TF_PROFILETYPE_KEYBOARDLAYOUT) {
        return Err(guard::fail());
    }
    Ok(profile)
}

fn switch_from_mini() -> Result<u32> {
    // SAFETY: The calling thread is in an active TSF apartment.
    let manager: ITfInputProcessorProfileMgr =
        unsafe { CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)? };
    if !is_mini(&active(&manager)?) {
        return Ok(0);
    }
    // SAFETY: A zero language ID enumerates all installed profiles.
    let profiles = unsafe { manager.EnumProfiles(0)? };
    let mut alternatives = Vec::new();
    loop {
        let mut row = [Profile::default()];
        let mut fetched = 0;
        // SAFETY: The output slice has one element and fetched is writable.
        unsafe { profiles.Next(&mut row, &mut fetched)? };
        if fetched == 0 {
            break;
        }
        if let Some(rank) = preference(&row[0]) {
            alternatives.push((rank, row[0]));
        }
    }
    if alternatives.is_empty() {
        return Ok(NO_ALTERNATIVE);
    }
    alternatives.sort_by_key(|&(rank, _)| rank);
    for (_, next) in alternatives {
        if !is_mini(&active(&manager)?) {
            return Ok(0);
        }
        let activated = activate(&manager, &next).is_ok();
        let now = active(&manager)?;
        if !is_mini(&now) {
            return Ok(if activated && same_profile(&now, &next) { SWITCHED } else { 0 });
        }
    }
    Err(guard::fail())
}

fn same_profile(a: &Profile, b: &Profile) -> bool {
    a.dwProfileType == b.dwProfileType
        && a.langid == b.langid
        && match a.dwProfileType {
            TF_PROFILETYPE_INPUTPROCESSOR => a.clsid == b.clsid && a.guidProfile == b.guidProfile,
            TF_PROFILETYPE_KEYBOARDLAYOUT => a.hkl == b.hkl,
            _ => false,
        }
}

fn activate(manager: &ITfInputProcessorProfileMgr, next: &Profile) -> Result<()> {
    // SAFETY: All identifiers come from the same TSF enumeration. No enable or default flags are set.
    unsafe {
        if next.langid != ZH_TW {
            manager.cast::<ITfInputProcessorProfiles>()?.ChangeCurrentLanguage(next.langid)?;
        }
        manager.ActivateProfile(
            next.dwProfileType,
            next.langid,
            &next.clsid,
            &next.guidProfile,
            next.hkl,
            TF_IPPMF_FORSESSION,
        )
    }
}

fn switch_on_desktop() -> Result<u32> {
    // SAFETY: This is the helper's only thread. All COM references drop before CoUninitialize.
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
        let result = (|| {
            let threads: ITfThreadMgr = CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER)?;
            threads.Activate()?;
            let result = switch_from_mini();
            threads.Deactivate()?;
            result
        })();
        CoUninitialize();
        result
    }
}

fn run_as_desktop_user(session: u32) -> Result<u32> {
    let mut pid = 0;
    let mut raw = HANDLE::default();
    // SAFETY: The shell window belongs to this desktop. Both handles are owned and closed on return.
    let shell_token = unsafe {
        if GetWindowThreadProcessId(GetShellWindow(), Some(&mut pid)) == 0 {
            return Err(guard::fail());
        }
        let shell = OwnedHandle(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid)?);
        OpenProcessToken(shell.0, TOKEN_QUERY | TOKEN_DUPLICATE, &mut raw)?;
        OwnedHandle(raw)
    };
    let user = token::facts(shell_token.0).ok_or_else(guard::fail)?;
    if user.session != session || !token::is_plain_medium_user(&user) || token::is_service_account(&user.user) {
        return Err(guard::fail());
    }
    let exe = HSTRING::from(std::env::current_exe().map_err(|_| guard::fail())?.as_os_str());
    let mut command: Vec<u16> = "bopomola-mini-switch.exe --before-uninstall\0".encode_utf16().collect();
    let startup = STARTUPINFOW { cb: size_of::<STARTUPINFOW>() as u32, ..Default::default() };
    let mut child = PROCESS_INFORMATION::default();
    // SAFETY: CreateProcessWithTokenW needs a private primary token it can adjust, not the shell's live token.
    unsafe {
        let mut primary = HANDLE::default();
        DuplicateTokenEx(
            shell_token.0,
            TOKEN_QUERY | TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT | TOKEN_ADJUST_SESSIONID,
            None,
            SecurityImpersonation,
            TokenPrimary,
            &mut primary,
        )?;
        let primary = OwnedHandle(primary);
        CreateProcessWithTokenW(
            primary.0,
            Default::default(),
            &exe,
            Some(PWSTR(command.as_mut_ptr())),
            Default::default(),
            None,
            PCWSTR::null(),
            &startup,
            &mut child,
        )?;
        let process = OwnedHandle(child.hProcess);
        let _thread = OwnedHandle(child.hThread);
        match WaitForSingleObject(process.0, 10000) {
            WAIT_OBJECT_0 => {}
            WAIT_TIMEOUT => {
                if TerminateProcess(process.0, SWITCH_FAILED).is_ok() {
                    let _ = WaitForSingleObject(process.0, 1000);
                }
                return Ok(SWITCH_FAILED);
            }
            _ => return Ok(SWITCH_FAILED),
        }
        let mut code = 0;
        GetExitCodeProcess(process.0, &mut code)?;
        Ok(code)
    }
}

fn main() {
    guard::install_hook();
    if !std::env::args_os().skip(1).eq(["--before-uninstall"]) {
        std::process::exit(1);
    }
    // SAFETY: Constant process-local DLL search policy.
    if unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32) }.is_err() {
        std::process::exit(NO_DESKTOP as i32);
    }
    let Some(me) = token::process_facts() else { std::process::exit(NO_DESKTOP as i32) };
    let status = if me.session == 0 || token::is_service_account(&me.user) || token::has_package() {
        NO_DESKTOP
    } else if token::is_plain_medium_user(&me) {
        switch_on_desktop().unwrap_or(SWITCH_FAILED)
    } else if me.elevated {
        run_as_desktop_user(me.session).unwrap_or(NO_DESKTOP)
    } else {
        NO_DESKTOP
    };
    std::process::exit(status as i32);
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::UI::Input::KeyboardAndMouse::HKL;

    #[test]
    fn only_the_exact_mini_keyboard_triggers_a_switch() {
        let mini = Profile {
            dwProfileType: TF_PROFILETYPE_INPUTPROCESSOR,
            langid: ZH_TW,
            catid: GUID_TFCAT_TIP_KEYBOARD,
            clsid: GUID::from_u128(IDS.clsid),
            guidProfile: GUID::from_u128(IDS.profile),
            dwFlags: TF_IPP_FLAG_ENABLED,
            ..Default::default()
        };
        assert!(is_mini(&mini));
        assert!(!is_mini(&Profile { guidProfile: BOPOMOFO_PROFILE, ..mini }));
        assert!(!is_mini(&Profile { clsid: BOPOMOFO, ..mini }));
        assert!(!is_mini(&Profile { langid: 0x0409, ..mini }));
        assert_eq!(preference(&mini), None);
        assert!(!same_profile(&mini, &Profile { guidProfile: BOPOMOFO_PROFILE, ..mini }));
    }

    #[test]
    fn only_enabled_keyboards_are_ranked_with_bopomofo_first() {
        let phonetic = Profile {
            dwProfileType: TF_PROFILETYPE_INPUTPROCESSOR,
            langid: ZH_TW,
            catid: GUID_TFCAT_TIP_KEYBOARD,
            clsid: BOPOMOFO,
            guidProfile: BOPOMOFO_PROFILE,
            dwFlags: TF_IPP_FLAG_ENABLED,
            ..Default::default()
        };
        let layout = Profile {
            dwProfileType: TF_PROFILETYPE_KEYBOARDLAYOUT,
            langid: 0x0409,
            hkl: HKL(std::ptr::dangling_mut()),
            dwFlags: TF_IPP_FLAG_ENABLED,
            ..Default::default()
        };
        assert_eq!(preference(&phonetic), Some(0));
        assert_eq!(preference(&Profile { guidProfile: GUID::zeroed(), ..phonetic }), Some(1));
        assert_eq!(preference(&Profile { langid: 0x0c04, ..phonetic }), Some(2));
        assert_eq!(preference(&layout), Some(3));
        assert_eq!(preference(&Profile { langid: 0x0411, ..phonetic }), Some(4));
        assert_eq!(preference(&Profile { dwFlags: 0, ..phonetic }), None);
        assert_eq!(preference(&Profile { catid: GUID::zeroed(), ..phonetic }), None);
        assert_eq!(
            preference(&Profile { dwFlags: TF_IPP_FLAG_ENABLED | TF_IPP_FLAG_SUBSTITUTEDBYINPUTPROCESSOR, ..layout }),
            None
        );
        assert!(!same_profile(&layout, &Profile { hkl: HKL::default(), ..layout }));
    }
}
