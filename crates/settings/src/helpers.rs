//! Focused backend helpers for `bopomola-mini-settings`: token self-check,
//! single-instance mutex names, closed-world CLI allowlist, and status labels.

use bopomola_protocol::ids::IDS;
use bopomola_protocol::{ClientConfig, LEARNING_STATUS_CANNOT_SAVE, LEARNING_STATUS_UNAVAILABLE};

/// `SECURITY_MANDATORY_MEDIUM_RID`.
pub const MEDIUM_RID: u32 = 0x2000;

/// Pure self-check predicate: settings runs only as a plain unpackaged Medium desktop user.
pub fn self_check_ok(
    integrity: u32,
    is_app_container: bool,
    restricted: bool,
    elevated: bool,
    session: u32,
    is_service: bool,
    has_package: bool,
) -> bool {
    integrity == MEDIUM_RID
        && !is_app_container
        && !restricted
        && !elevated
        && session != 0
        && !is_service
        && !has_package
}

/// Single-instance mutex name scoped to build identity, user SID, and logon session.
pub fn mutex_name(user_sid: &str, session: u32) -> String {
    format!(r"Local\{}settings-{user_sid}-{session}", IDS.pipe_prefix)
}

/// Independent single-instance mutex name for `--clear-learning`.
pub fn clear_learning_mutex_name(user_sid: &str, session: u32) -> String {
    format!(r"Local\{}clear-learning-{user_sid}-{session}", IDS.pipe_prefix)
}

/// Closed-world CLI dispatch mode (rejects unknown or extra arguments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CliMode {
    Gui,
    ClearLearning,
}

pub fn parse_cli_mode(args: &[String]) -> Option<CliMode> {
    match args {
        [] => Some(CliMode::Gui),
        [a] if a == "--clear-learning" => Some(CliMode::ClearLearning),
        _ => None,
    }
}

pub fn window_title() -> String {
    format!("{}設定", IDS.profile_name)
}

pub fn memory_status_text(host_cfg: Option<ClientConfig>) -> String {
    match host_cfg {
        Some(c) if c.learning_status_flags & LEARNING_STATUS_UNAVAILABLE != 0 => {
            "選字記憶狀態：尚未啟用持久化（目前僅於本次工作階段暫存）。".to_owned()
        }
        Some(c) if c.learning_status_flags & LEARNING_STATUS_CANNOT_SAVE != 0 => {
            "選字記憶狀態：上次儲存失敗，請檢查本機存取權限。".to_owned()
        }
        Some(_) => "選字記憶狀態：運作正常。".to_owned(),
        None => format!("選字記憶狀態：尚未連線到{}常駐程序。", IDS.profile_name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_mode_allowlist_is_closed() {
        assert_eq!(parse_cli_mode(&[]), Some(CliMode::Gui));
        assert_eq!(parse_cli_mode(&["--clear-learning".to_owned()]), Some(CliMode::ClearLearning));
        assert_eq!(parse_cli_mode(&["--check-update".to_owned()]), None);
        assert_eq!(parse_cli_mode(&["--unknown".to_owned()]), None);
        assert_eq!(parse_cli_mode(&["--clear-learning".to_owned(), "extra".to_owned()]), None);
    }

    #[test]
    fn self_check_enforces_plain_medium_user() {
        assert!(self_check_ok(MEDIUM_RID, false, false, false, 1, false, false));
        assert!(!self_check_ok(0x3000, false, false, false, 1, false, false));
        assert!(!self_check_ok(MEDIUM_RID, true, false, false, 1, false, false));
        assert!(!self_check_ok(MEDIUM_RID, false, true, false, 1, false, false));
        assert!(!self_check_ok(MEDIUM_RID, false, false, true, 1, false, false));
        assert!(!self_check_ok(MEDIUM_RID, false, false, false, 0, false, false));
        assert!(!self_check_ok(MEDIUM_RID, false, false, false, 1, true, false));
        assert!(!self_check_ok(MEDIUM_RID, false, false, false, 1, false, true));
    }
}
