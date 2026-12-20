//! The resident host's command line, menu/modifier policy helpers, and pure-Rust startup utilities.
use bopomola_protocol::{ClientConfig, MenuAction};
use std::time::{Duration, Instant};

pub fn exit(code: i32) -> ! {
    std::process::exit(code)
}

/// How the host was started (docs/spec/windows-tip.md §5.2).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Launch {
    /// Started by the text service DLL (`--resident`), or by anything else: no check before the start.
    Resident,
    /// Started at logon by the installer's Run value (`--resident --logon`): ends at once unless this build's profile is enabled for the user.
    Logon,
}

/// `args` is the command line without the program name. Exactly `["--resident", "--logon"]` is `Logon`; every other list, however long, in whatever
/// order and with whatever words, is `Resident`: an unknown argument never ends the process and nothing is printed.
pub fn parse_args(args: &[String]) -> Launch {
    match args {
        [a, b] if a == "--resident" && b == "--logon" => Launch::Logon,
        _ => Launch::Resident,
    }
}

pub fn has_debug_trace_flag(args: &[String]) -> bool {
    if args.iter().any(|a| a == "--debug-trace") {
        return true;
    }
    std::env::var_os("BOPOMOLA_DEBUG_TRACE")
        .is_some_and(|v| matches!(v.to_str(), Some("1" | "true" | "TRUE" | "yes" | "on")))
}

const PASSWORD_MANAGER_EXES: [&str; 10] = [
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

pub fn is_password_manager_exe(clean_lower: &str) -> bool {
    PASSWORD_MANAGER_EXES.contains(&clean_lower)
}

/// Executable basenames unconditionally excluded from `ToggleThisAppChat` and `app_chat_state` (WIN-W12 S3):
/// the 10 password managers plus `bopomola-mini-settings.exe` and `bopomola-mini-host.exe`.
pub const APP_CHAT_BLOCKED_EXES: [&str; 12] = [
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
    "bopomola-mini-settings.exe",
    "bopomola-mini-host.exe",
];

/// Returns `true` if `clean_lower` is excluded from per-app chat toggling (WIN-W12 S3).
pub fn is_app_chat_blocked(clean_lower: &str) -> bool {
    APP_CHAT_BLOCKED_EXES.contains(&clean_lower)
}

/// Extracts and sanitizes the lowercase ASCII executable basename from an OS-queried UTF-16 Win32 image path (WIN-W12 S3).
/// Rejects unpaired surrogates, empty basenames, `.`/`..`, length > 128, and non-ASCII/disallowed characters.
pub fn extract_exe_basename(path_utf16: &[u16]) -> Option<String> {
    if path_utf16.is_empty() {
        return None;
    }
    let start = path_utf16.iter().rposition(|&u| u == u16::from(b'\\') || u == u16::from(b'/')).map_or(0, |i| i + 1);
    let base = &path_utf16[start..];
    if base.is_empty() {
        return None;
    }
    let decoded = String::from_utf16(base).ok()?;
    bopomola_config::sanitize_app_profile_name(&decoded)
}

/// Authoritative server-side precondition gate for `T_MENU_ACTION` (WIN-W12 S3, S5, S8).
/// Rejects dependent actions whose prerequisite is currently inactive.
pub fn menu_action_precondition_ok(action: MenuAction, cfg: &ClientConfig, may_toggle_chat: bool) -> bool {
    match action {
        MenuAction::SetLayoutStandard
        | MenuAction::SetLayoutEten
        | MenuAction::SetLayoutFlypy
        | MenuAction::SetLayoutPinyin
        | MenuAction::ToggleSimplifiedOutput
        | MenuAction::ToggleDemoteSensitive
        | MenuAction::TogglePrediction
        | MenuAction::OpenSettings
        | MenuAction::OpenClearLearning => true,
        MenuAction::ToggleAbbreviation => cfg.prediction && !matches!(cfg.layout, 2 | 3),
        MenuAction::ToggleEnglish => matches!(cfg.layout, 0 | 2),
        MenuAction::ToggleRerank => cfg.demote_sensitive && cfg.rerank_levels_mask != 0,
        MenuAction::ToggleThisAppChat => may_toggle_chat && cfg.profile_mode == 0,
    }
}

/// Monotonic rate limiter shared by host menu UI launches (`>= 2 s`) and HKCU writes (`>= 150 ms`) (WIN-W12 S7).
pub fn rate_limit_allow(last: &mut Option<Instant>, now: Instant, min_gap: Duration) -> bool {
    if last.is_some_and(|t| now.saturating_duration_since(t) < min_gap) {
        return false;
    }
    *last = Some(now);
    true
}

/// Win32 creation flags for host spawning `bopomola-mini-settings.exe` (WIN-W12 S1):
/// `CREATE_UNICODE_ENVIRONMENT | CREATE_BREAKAWAY_FROM_JOB`, with single fallback without
/// `CREATE_BREAKAWAY_FROM_JOB` ONLY on `ERROR_ACCESS_DENIED` (5).
pub const HOST_FLAG_CREATE_UNICODE_ENVIRONMENT: u32 = 0x0000_0400;
pub const HOST_FLAG_CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
pub const HOST_WIN32_ERROR_ACCESS_DENIED: u32 = 5;

pub const fn host_settings_launch_flags() -> u32 {
    HOST_FLAG_CREATE_UNICODE_ENVIRONMENT | HOST_FLAG_CREATE_BREAKAWAY_FROM_JOB
}

pub const fn host_settings_launch_fallback_flags(last_err: u32) -> Option<u32> {
    if last_err == HOST_WIN32_ERROR_ACCESS_DENIED {
        Some(HOST_FLAG_CREATE_UNICODE_ENVIRONMENT)
    } else {
        None
    }
}

/// Allowed modifier bits from a TSF client (WIN-W4 §1.2, F2): `MOD_SHIFT (1) | MOD_CONTROL (2) | MOD_CAPS (16)`.
/// Strips `MOD_OPTION (4)`, `MOD_COMMAND (8)` and all unknown bits so no client can forge `MOD_COMMAND+Backspace`
/// to bypass `set_learning(0)` and call `forget_entry()`.
pub const ALLOWED_MODIFIERS: u32 = (1 << 0) | (1 << 1) | (1 << 4);

pub fn sanitize_modifiers(modifiers: u32) -> u32 {
    modifiers & ALLOWED_MODIFIERS
}

#[cfg(test)]
mod tests {
    use super::*;
    use bopomola_winutil::token::{self, Facts, MEDIUM_RID, SYSTEM_RID};

    fn parse(a: &[&str]) -> Launch {
        parse_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    fn make_facts(integrity: u32, app_container: bool, restricted: bool, elevated: bool) -> Facts {
        Facts {
            user: vec![1],
            session: 1,
            integrity,
            app_container: app_container.then(|| vec![2]),
            restricted,
            elevated,
        }
    }

    #[test]
    fn only_resident_logon_in_that_order_is_a_logon_start() {
        assert_eq!(parse(&["--resident", "--logon"]), Launch::Logon);
        assert_eq!(parse(&[]), Launch::Resident);
        assert_eq!(parse(&["--resident"]), Launch::Resident);
        assert_eq!(parse(&["--logon"]), Launch::Resident, "--logon alone");
        assert_eq!(parse(&["--logon", "--resident"]), Launch::Resident, "the other order");
        assert_eq!(parse(&["--resident", "--foo"]), Launch::Resident, "an unknown argument");
        assert_eq!(
            parse(&["--resident", "--logon", "--foo"]),
            Launch::Resident,
            "an extra argument after a logon start"
        );
        assert_eq!(parse(&["--resident", "--LOGON"]), Launch::Resident, "case matters");
        assert_eq!(parse(&["", ""]), Launch::Resident);
    }

    #[test]
    fn token_auth_predicates_enforce_privilege_boundaries() {
        const LOW_RID: u32 = 0x1000;
        const UIACCESS_RID: u32 = 0x2100;
        const HIGH_RID: u32 = 0x3000;

        // Plain Medium desktop: passes both plain-medium (write/left-context/app-chat) and medium-or-higher (read/clear/menu).
        let plain_med = make_facts(MEDIUM_RID, false, false, false);
        assert!(token::is_plain_medium_user(&plain_med));
        assert!(token::is_medium_or_higher_non_restricted(&plain_med));

        // Elevated / High / UIAccess / System: allowed medium-or-higher, DENIED plain-medium (prevents UAC/UIPI write/context leak).
        for f in [
            make_facts(MEDIUM_RID, false, false, true),
            make_facts(UIACCESS_RID, false, false, false),
            make_facts(HIGH_RID, false, false, false),
            make_facts(HIGH_RID, false, false, true),
            make_facts(SYSTEM_RID, false, false, true),
        ] {
            assert!(!token::is_plain_medium_user(&f));
            assert!(token::is_medium_or_higher_non_restricted(&f));
        }

        // Low, Untrusted, AppContainer, Restricted: DENIED both.
        for f in [
            make_facts(LOW_RID, false, false, false),
            make_facts(0, false, false, false),
            make_facts(MEDIUM_RID, true, false, false),
            make_facts(MEDIUM_RID, false, true, false),
        ] {
            assert!(!token::is_plain_medium_user(&f));
            assert!(!token::is_medium_or_higher_non_restricted(&f));
        }
    }

    #[test]
    fn modifier_allowlist_strips_command_option_and_unknown_bits() {
        const MOD_SHIFT: u32 = 1 << 0;
        const MOD_CONTROL: u32 = 1 << 1;
        const MOD_OPTION: u32 = 1 << 2;
        const MOD_COMMAND: u32 = 1 << 3;
        const MOD_CAPS: u32 = 1 << 4;
        assert_eq!(sanitize_modifiers(MOD_SHIFT | MOD_CONTROL | MOD_CAPS), MOD_SHIFT | MOD_CONTROL | MOD_CAPS);
        assert_eq!(sanitize_modifiers(MOD_COMMAND), 0, "MOD_COMMAND must be stripped");
        assert_eq!(sanitize_modifiers(MOD_OPTION), 0, "MOD_OPTION must be stripped");
        assert_eq!(sanitize_modifiers(u32::MAX), MOD_SHIFT | MOD_CONTROL | MOD_CAPS, "only allowlisted bits survive");
    }

    #[test]
    fn extract_exe_basename_handles_separators_and_rejects_invalid_names() {
        let w = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        assert_eq!(extract_exe_basename(&w(r"C:\Windows\System32\Notepad.EXE")).as_deref(), Some("notepad.exe"));
        assert_eq!(
            extract_exe_basename(&w(r"C:/Program Files/Shanjie/shanjie-settings.exe")).as_deref(),
            Some("shanjie-settings.exe")
        );
        assert_eq!(extract_exe_basename(&w(r"C:\Apps\has space.exe")), None);
        assert_eq!(extract_exe_basename(&w(r"C:\Apps\..")), None);
        assert_eq!(extract_exe_basename(&[]), None);
        let mut bad = w(r"C:\Apps\");
        bad.push(0xD800);
        assert_eq!(extract_exe_basename(&bad), None);
    }

    #[test]
    fn menu_action_preconditions_reject_inactive_dependencies() {
        let mut cfg = ClientConfig {
            prediction: true,
            layout: 0,
            demote_sensitive: true,
            rerank_levels_mask: 0b111,
            profile_mode: 0,
            ..ClientConfig::default()
        };

        // Baseline: all enabled.
        for a in 0..=MenuAction::MAX {
            let Some(act) = MenuAction::from_u8(a) else { continue };
            assert!(menu_action_precondition_ok(act, &cfg, true), "baseline allows {a}");
        }

        // ToggleAbbreviation requires prediction == true && layout not in {2 (Flypy), 3 (Pinyin)}.
        cfg.prediction = false;
        assert!(!menu_action_precondition_ok(MenuAction::ToggleAbbreviation, &cfg, true));
        cfg.prediction = true;

        // ToggleEnglish requires layout in {0 (Standard), 2 (Flypy)} (neither ETen nor Pinyin).
        cfg.layout = 0;
        assert!(menu_action_precondition_ok(MenuAction::ToggleEnglish, &cfg, true));
        cfg.layout = 1;
        assert!(!menu_action_precondition_ok(MenuAction::ToggleEnglish, &cfg, true));
        cfg.layout = 2;
        assert!(menu_action_precondition_ok(MenuAction::SetLayoutFlypy, &cfg, true));
        assert!(!menu_action_precondition_ok(MenuAction::ToggleAbbreviation, &cfg, true));
        assert!(menu_action_precondition_ok(MenuAction::ToggleEnglish, &cfg, true));
        cfg.layout = 3;
        assert!(menu_action_precondition_ok(MenuAction::SetLayoutPinyin, &cfg, true));
        assert!(!menu_action_precondition_ok(MenuAction::ToggleAbbreviation, &cfg, true));
        assert!(!menu_action_precondition_ok(MenuAction::ToggleEnglish, &cfg, true));
        cfg.layout = 0;

        // ToggleRerank requires demote_sensitive && rerank_levels_mask != 0.
        cfg.demote_sensitive = false;
        assert!(!menu_action_precondition_ok(MenuAction::ToggleRerank, &cfg, true));
        cfg.demote_sensitive = true;
        cfg.rerank_levels_mask = 0;
        assert!(
            !menu_action_precondition_ok(MenuAction::ToggleRerank, &cfg, true),
            "ToggleRerank MUST be rejected when rerank_levels_mask == 0"
        );
        cfg.rerank_levels_mask = 0b010;
        assert!(menu_action_precondition_ok(MenuAction::ToggleRerank, &cfg, true));

        // ToggleThisAppChat requires may_toggle_chat && profile_mode == 0.
        assert!(!menu_action_precondition_ok(MenuAction::ToggleThisAppChat, &cfg, false));
        cfg.profile_mode = 1;
        assert!(!menu_action_precondition_ok(MenuAction::ToggleThisAppChat, &cfg, true));
        cfg.profile_mode = 2;
        assert!(!menu_action_precondition_ok(MenuAction::ToggleThisAppChat, &cfg, true));
    }

    #[test]
    fn rate_limit_enforces_minimum_gap() {
        let t0 = Instant::now();
        let mut last = None;
        assert!(rate_limit_allow(&mut last, t0, Duration::from_secs(2)));
        assert!(!rate_limit_allow(&mut last, t0 + Duration::from_millis(1999), Duration::from_secs(2)));
        assert!(rate_limit_allow(&mut last, t0 + Duration::from_secs(2), Duration::from_secs(2)));

        let mut last_w = None;
        assert!(rate_limit_allow(&mut last_w, t0, Duration::from_millis(150)));
        assert!(!rate_limit_allow(&mut last_w, t0 + Duration::from_millis(149), Duration::from_millis(150)));
        assert!(rate_limit_allow(&mut last_w, t0 + Duration::from_millis(150), Duration::from_millis(150)));
    }
}
