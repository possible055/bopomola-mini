pub mod profile;
pub mod shuangpin;
pub mod user_words;

use bopomola_config::Settings;
use bopomola_engine::api::{
    BacktickKey, BuildConfig, CandidateConfig, CtrlPunct, EnglishConfig, KeyConfig, LiveConfig, PunctConfig,
    ToleranceConfig,
};
use bopomola_engine::engine::{AssetMode, Layout};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_engine::tinylm::RerankLevel;
use bopomola_engine::user_words::UserWords;
use bopomola_protocol::{APP_CHAT_HIDDEN, ClientConfig};
use bopomola_winutil::fs::{self, CallerSids};
use std::path::Path;
use std::sync::Arc;
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, READ_CONTROL};

/// Reads `1..=max_bytes` of a plain file of the user, whose folder the caller has pinned.
fn read_user_file(path: &Path, sids: &CallerSids, max_bytes: usize) -> Option<Vec<u8>> {
    let fh = fs::open_nolink(
        path,
        GENERIC_READ.0 | READ_CONTROL.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        false,
    )?;
    if !fs::file_is_plain_owned(fh.0, sids) {
        return None;
    }
    fs::read_bounded(fh.0, max_bytes)
}

pub fn layout_of(v: u8) -> Layout {
    match v {
        1 => Layout::Eten,
        2 => Layout::Flypy,
        3 => Layout::Pinyin,
        _ => Layout::Standard,
    }
}

/// Read once, when the host loads its `Assets`: a change takes effect at the next host start.
pub fn asset_mode_of(v: u8) -> AssetMode {
    match v {
        0 => AssetMode::MemoryFirst,
        _ => AssetMode::SpeedFirst,
    }
}

pub fn inference_backend<'a>(
    value: u8,
    dll: &'a std::path::Path,
    cache_dir: Option<&'a std::path::Path>,
) -> bopomola_engine::tinylm::InferenceBackend<'a> {
    use bopomola_engine::tinylm::InferenceBackend;
    match value {
        1 => InferenceBackend::Rust,
        2 => InferenceBackend::Int8 { cache_dir, fallback_dll: dll },
        _ => InferenceBackend::OneDnn(dll),
    }
}

pub fn rerank_threads(settings: &Settings) -> bopomola_engine::tinylm::RerankThreads {
    use bopomola_engine::tinylm::RerankThreads;
    if settings.rerank_thread_mode == 1 { RerankThreads::Dual } else { RerankThreads::Single }
}

pub fn backend_status(assets: &bopomola_engine::api::Assets) -> bopomola_protocol::ServerMsg {
    use bopomola_engine::tinylm::{ActiveBackend as Active, BackendFallback};
    use bopomola_protocol::{ActiveBackend, BackendIssue, ServerMsg};
    let (name, fallback) = assets.backend_status();
    let active = match name {
        Active::Rust => ActiveBackend::Rust,
        Active::OneDnn => ActiveBackend::OneDnn,
        Active::Avx2 => ActiveBackend::Avx2,
        Active::AvxVnni => ActiveBackend::AvxVnni,
        Active::Avx512Vnni => ActiveBackend::Avx512Vnni,
    };
    let issue = match fallback {
        None => BackendIssue::None,
        Some(BackendFallback::OneDnnUnavailable) => BackendIssue::OneDnnUnavailable,
        Some(BackendFallback::UnsupportedCpu) => BackendIssue::UnsupportedCpu,
        Some(BackendFallback::UnsupportedModel) => BackendIssue::UnsupportedModel,
        Some(BackendFallback::CacheUnavailable) => BackendIssue::CacheUnavailable,
    };
    use bopomola_engine::tinylm::RerankThreads;
    use bopomola_protocol::ThreadStatus;
    let threads = match assets.rerank_threads() {
        Some(RerankThreads::Single) => ThreadStatus::Single,
        Some(RerankThreads::Dual) => ThreadStatus::Dual,
        None => ThreadStatus::Unavailable,
    };
    ServerMsg::Backend { active, issue, threads }
}

pub fn rerank_level_of(v: u8) -> RerankLevel {
    match v {
        0 => RerankLevel::Conservative,
        2 => RerankLevel::Aggressive,
        _ => RerankLevel::Standard,
    }
}

/// Projects `Settings` (+ resolved `shuangpin` scheme, `user_words` and current `profile`) into
/// `(BuildConfig, LiveConfig, ClientConfig)`.
pub fn map_settings(
    s: &Settings,
    shuangpin: Arc<ShuangpinScheme>,
    user_words: Arc<UserWords>,
    profile: Profile,
    config_gen: u64,
    rerank_levels_mask: u8,
    learning_status_flags: u8,
) -> (BuildConfig, LiveConfig, ClientConfig) {
    let build = BuildConfig::new(layout_of(s.layout), s.packs_mask());
    let punct_layout = match s.punct_layout {
        0 | 1 | 3 => s.punct_layout,
        _ => 0,
    };
    let half_punct_mask = s.effective_half_punct_mask();
    let live = LiveConfig {
        keys: KeyConfig {
            key_scheme: u32::from(s.key_scheme.min(1)),
            space_behavior: u32::from(s.space_behavior.min(2)),
            ctrl_punct: match s.ctrl_punct {
                0 => CtrlPunct::Scheme,
                1 => CtrlPunct::FullWidth,
                _ => CtrlPunct::Pass,
            },
            shift_punct_full: s.shift_punct == 1,
            backtick: match s.backtick_in_force() {
                0 => BacktickKey::Scheme,
                1 => BacktickKey::Dot,
                2 => BacktickKey::Leader,
                _ => BacktickKey::Symbols,
            },
            shift_letter_unit: s.shift_letter == 1,
        },
        punct: PunctConfig { punct_layout: u32::from(punct_layout), half_punct_mask },
        candidates: CandidateConfig {
            vertical: s.candidate_vertical,
            forward: s.candidate_forward,
            letters: s.selection_keys == 1,
            prediction: s.prediction,
            abbreviation: s.abbreviation,
        },
        english: EnglishConfig {
            enabled: s.english,
            reversal_guard: s.english_reversal_guard,
            key_order: s.english_key_order,
            overwrite: s.english_overwrite,
            raw_preedit: s.english_raw_preedit,
            lower_first: s.english_lower_first,
        },
        tolerance: ToleranceConfig {
            fuzzy: s.fuzzy_flags & bopomola_config::FUZZY_ALL_MASK,
            tone3_sandhi: s.tone3_sandhi,
        },
        shuangpin,
        user_words,
        rerank: s.rerank.then(|| rerank_level_of(s.rerank_level)),
        demote_sensitive: s.demote_sensitive,
        profile,
    };
    let client = ClientConfig {
        config_gen,
        key_scheme: s.key_scheme.min(1),
        layout: build.layout as u8,
        punct_layout,
        half_punct_mask,
        english: s.english,
        shift_toggle: s.shift_toggle,
        shift_side: s.shift_side.min(2),
        cjk_spacing: s.cjk_spacing,
        prediction: s.prediction,
        browser_first_syllable: s.browser_first_syllable,
        abbreviation: s.abbreviation,
        candidate_vertical: s.candidate_vertical,
        profile_mode: s.profile_mode.min(2),
        rerank_levels_mask: rerank_levels_mask & 0x07,
        learning_status_flags: learning_status_flags & 0x03,
        demote_sensitive: s.demote_sensitive,
        rerank: s.rerank,
        loaded_packs_mask: 0,
        app_chat_state: APP_CHAT_HIDDEN,
        candidate_size: s.candidate_size.min(bopomola_config::CANDIDATE_SIZE_MAX),
        ctrl_punct: s.ctrl_punct.min(bopomola_config::CTRL_PUNCT_MAX),
        shift_punct_full: s.shift_punct == 1,
        space_behavior: s.space_behavior.min(bopomola_config::SPACE_BEHAVIOR_MAX),
        simplified_output: s.simplified_output,
        mode_hint: s.mode_hint,
    };
    (build, live, client)
}
