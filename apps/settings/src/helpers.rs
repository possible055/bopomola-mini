use bopomola_protocol::ids::IDS;
use bopomola_protocol::{ClientConfig, LEARNING_STATUS_CANNOT_SAVE, LEARNING_STATUS_UNAVAILABLE};
use bopomola_winutil::token::{self, Facts};

pub fn self_check_ok(f: &Facts, is_service: bool, has_package: bool) -> bool {
    token::is_plain_medium_user(f) && f.session != 0 && !is_service && !has_package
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
    format!("{} 設定", IDS.profile_name)
}

pub fn memory_status(host_cfg: Option<ClientConfig>) -> (&'static str, bool) {
    match host_cfg {
        Some(c) if c.learning_status_flags & LEARNING_STATUS_UNAVAILABLE != 0 => ("僅本次暫存（未寫入磁碟）", false),
        Some(c) if c.learning_status_flags & LEARNING_STATUS_CANNOT_SAVE != 0 => ("儲存失敗，請檢查資料夾權限", false),
        Some(_) => ("運作正常", true),
        None => ("常駐服務未連線", false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(integrity: u32, app_container: bool, restricted: bool, elevated: bool, session: u32) -> Facts {
        Facts { user: vec![1], session, integrity, app_container: app_container.then(|| vec![2]), restricted, elevated }
    }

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
        assert!(self_check_ok(&facts(token::MEDIUM_RID, false, false, false, 1), false, false));
        assert!(!self_check_ok(&facts(0x3000, false, false, false, 1), false, false));
        assert!(!self_check_ok(&facts(token::MEDIUM_RID, true, false, false, 1), false, false));
        assert!(!self_check_ok(&facts(token::MEDIUM_RID, false, true, false, 1), false, false));
        assert!(!self_check_ok(&facts(token::MEDIUM_RID, false, false, true, 1), false, false));
        assert!(!self_check_ok(&facts(token::MEDIUM_RID, false, false, false, 0), false, false));
        assert!(!self_check_ok(&facts(token::MEDIUM_RID, false, false, false, 1), true, false));
        assert!(!self_check_ok(&facts(token::MEDIUM_RID, false, false, false, 1), false, true));
    }
}
