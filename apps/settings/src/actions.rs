//! Non-UI actions for `bopomola-mini-settings`: clear learning memory (pipe first,
//! locked offline fallback only when host is not running), custom Double Pinyin scheme
//! import/reset, and host status query.

use crate::{clear_offline, helpers, pipe, shuangpin_store};
use bopomola_config::{ProfileMode, SettingsStore};
use bopomola_winutil::token;

/// Result of clearing learned choice memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClearResult {
    ClearedOnline,
    ClearedOffline,
    HostRefused,
    Failed,
}

impl ClearResult {
    pub fn is_ok(self) -> bool {
        matches!(self, Self::ClearedOnline | Self::ClearedOffline)
    }

    pub fn message(self) -> &'static str {
        match self {
            Self::ClearedOnline => "已清除選字記憶。",
            Self::ClearedOffline => "常駐服務未啟動，已離線清除選字記憶。",
            Self::HostRefused => "常駐服務無法清除選字記憶，請檢查記憶檔與權限。",
            Self::Failed => "清除選字記憶失敗，請檢查常駐服務與權限。",
        }
    }
}

fn backend_status_text(status: Option<pipe::BackendStatus>) -> String {
    use bopomola_protocol::{ActiveBackend, BackendIssue};
    let Some((active, issue, threads)) = status else {
        return "常駐服務未連線".into();
    };
    let name = match active {
        ActiveBackend::Rust => "原生（Rust）",
        ActiveBackend::OneDnn => "標準（oneDNN）",
        ActiveBackend::Avx2 => "量化加速（AVX2）",
        ActiveBackend::AvxVnni => "量化加速（AVX-VNNI）",
        ActiveBackend::Avx512Vnni => "量化加速（AVX-512 VNNI）",
    };
    let reason = match issue {
        BackendIssue::None => "",
        BackendIssue::OneDnnUnavailable => "（oneDNN 無法載入）",
        BackendIssue::UnsupportedCpu => "（CPU 不支援 AVX2）",
        BackendIssue::UnsupportedModel => "（模型不支援 INT8）",
        BackendIssue::CacheUnavailable => "（INT8 快取無法使用）",
    };
    let mode = match threads {
        bopomola_protocol::ThreadStatus::Single => "1T",
        bopomola_protocol::ThreadStatus::Dual => "2T",
        bopomola_protocol::ThreadStatus::Unavailable => "1T（無法建立輔助執行緒）",
    };
    format!("使用中：{name} · {mode}{reason}")
}

pub fn fetch_host_status() -> (String, String) {
    let status = token::process_facts().and_then(|me| pipe::host_status(&me));
    let backend = status.as_ref().and_then(|(_, backend)| *backend);
    (helpers::memory_status_text(status.map(|(cfg, _)| cfg)), backend_status_text(backend))
}

pub fn clear_learning() -> ClearResult {
    let Some(me) = token::process_facts() else {
        return ClearResult::Failed;
    };
    match pipe::clear_learning_status(&me) {
        pipe::ClearPipeResult::HostAnswered(true) => ClearResult::ClearedOnline,
        pipe::ClearPipeResult::HostAnswered(false) => ClearResult::HostRefused,
        pipe::ClearPipeResult::HostNotRunning => match clear_offline::clear() {
            Some(()) => ClearResult::ClearedOffline,
            None => ClearResult::Failed,
        },
        pipe::ClearPipeResult::Failed => ClearResult::Failed,
    }
}

pub fn installed_shuangpin_state() -> (bool, String) {
    match shuangpin_store::installed_name() {
        Some(Some(name)) => (true, format!("自訂方案：{name}")),
        Some(None) => (true, "自訂方案：已匯入".to_owned()),
        None => (false, "目前未匯入自訂方案".to_owned()),
    }
}

pub fn import_shuangpin_path(path: &str) -> Result<String, String> {
    let wide: Vec<u16> = path.encode_utf16().collect();
    match shuangpin_store::import(&wide) {
        Ok(Some(name)) => Ok(format!("已匯入：{name}")),
        Ok(None) => Ok("已匯入自訂雙拼方案。".to_owned()),
        Err(e) => Err(e.message().to_owned()),
    }
}

pub fn reset_shuangpin() -> String {
    let bits = shuangpin_store::reset();
    let reg_ok = bits & shuangpin_store::RESET_REGISTRY_WRITTEN != 0;
    let files_ok = bits & shuangpin_store::RESET_FILES_REMOVED != 0;
    match (reg_ok, files_ok) {
        (true, true) => "已還原為微軟雙拼。".to_owned(),
        (true, false) => "已切回微軟雙拼，但舊檔案無法移除。".to_owned(),
        _ => "還原雙拼方案失敗。".to_owned(),
    }
}

pub fn format_app_profiles(store: &dyn SettingsStore) -> Vec<(String, u8)> {
    store.app_profiles().into_iter().collect()
}

pub fn update_app_profile(store: &dyn SettingsStore, exe: &str, mode_code: i32) -> Result<(), String> {
    let mode = match mode_code {
        0 => Some(ProfileMode::Chat),
        1 => Some(ProfileMode::Formal),
        _ => None,
    };
    store.set_app_profile(exe.trim(), mode).map_err(|_| "應用程式名稱無效或已達上限。".to_owned())
}
