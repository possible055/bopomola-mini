use bopomola_protocol::{self as proto, ClientConfig, Out};
use windows::core::PCSTR;
use windows::Win32::System::Diagnostics::Debug::OutputDebugStringA;

/// Clamps UI feature flags to safe single-column defaults when `Welcome.build_hash != proto::BUILD_HASH`,
/// preserving `key_scheme`, `layout`, and `config_gen` so basic composition continues cleanly.
pub(crate) fn sanitize_mismatched_config(mut cfg: ClientConfig) -> ClientConfig {
    cfg.candidate_vertical = true;
    cfg.prediction = false;
    cfg.english = false;
    cfg.shift_toggle = false;
    cfg.shift_side = 0;
    cfg.browser_first_syllable = false;
    cfg.abbreviation = false;
    cfg.cjk_spacing = false;
    // PROTO 6 fields degraded safely on build_hash mismatch (WIN-W12).
    cfg.loaded_packs_mask = 0;
    cfg.app_chat_state = bopomola_protocol::APP_CHAT_HIDDEN;
    // PROTO 11 field degraded safely to standard size (WIN-CAND-SIZE).
    cfg.candidate_size = 0;
    // PROTO 15 fields degraded safely on build_hash mismatch (WIN-PARITY-1).
    cfg.ctrl_punct = false;
    cfg.space_behavior = 0;
    // PROTO 16 field degraded safely on build_hash mismatch (WIN-PARITY-2).
    cfg.simplified_output = false;
    cfg
}

/// Pure token eligibility predicate matching host `startup::may_menu_action` (WIN-W12 S2):
/// `!app_container && !restricted && integrity >= MEDIUM_RID (0x2000)`.
pub(crate) const fn token_may_menu_action(app_container: bool, restricted: bool, integrity: u32) -> bool {
    !app_container && !restricted && integrity >= 0x2000
}

/// Returns whether a polled `Out` snapshot is valid for `layout`:
/// `proto::snapshot_ok(out)` must hold, and an open top-of-page candidate bar
/// (`candidate_selected >= 0`) is allowed only for Flypy (`layout == 2`) and Pinyin (`layout == 3`).
pub(crate) fn poll_snapshot_allowed(layout: u8, out: &Out) -> bool {
    proto::snapshot_ok(out) && (out.candidate_selected < 0 || matches!(layout, 2 | 3))
}

/// Degrades an `Out` from a mismatched host build into safe single-column vertical form
/// satisfying `proto::out_ok`: clears closed/empty/passive-prediction candidate states
/// uniformly, caps open candidate windows at `MAX_VISIBLE_ROWS` (9) single-column
/// vertical rows (`candidate_vertical = 1`, `candidate_columns = 0`), clamps
/// `candidate_selected` into `0..(candidates.len() as i32)`, keeps `candidate_first` /
/// `candidate_total` consistent with `proto::out_ok`, and clears newer UI metadata
/// (`pred_pending`, `english_run_utf16_*`, `active_span_utf16_*`, `unfinished_span_utf16_*`).
pub(crate) fn sanitize_mismatched_out(out: &mut Out) {
    out.pred_pending = false;
    out.english_run_utf16_start = 0;
    out.english_run_utf16_len = 0;
    out.active_span_utf16_start = 0;
    out.active_span_utf16_len = 0;
    out.unfinished_span_utf16_start = 0;
    out.unfinished_span_utf16_len = 0;
    if out.candidate_selected < 0 || out.candidates.is_empty() || out.preedit.is_empty() {
        out.candidates.clear();
        out.candidate_selected = -1;
        out.candidate_first = 0;
        out.candidate_total = 0;
        out.candidate_vertical = 0;
        out.candidate_columns = 0;
    } else {
        out.candidate_vertical = 1;
        out.candidate_columns = 0;
        out.candidates.truncate(crate::MAX_VISIBLE_ROWS);
        let max_sel = (out.candidates.len() - 1) as i32;
        out.candidate_selected = out.candidate_selected.clamp(0, max_sel);
        let len = out.candidates.len() as u32;
        out.candidate_first = out.candidate_first.min(u32::MAX - len);
        out.candidate_total = out.candidate_total.max(out.candidate_first + len);
    }
}

/// Evaluates `Welcome.build_hash` against `proto::BUILD_HASH`, returning `(sanitized_or_raw_config, version_mismatch)`.
pub(crate) fn apply_welcome(build_hash: u64, config: ClientConfig) -> (ClientConfig, bool) {
    let mismatch = build_hash != bopomola_protocol::BUILD_HASH;
    let cfg = if mismatch { sanitize_mismatched_config(config) } else { config };
    (cfg, mismatch)
}

#[cfg(windows)]
const MISMATCH_DIAG: &[u8] = b"shanjie_tip: build_hash mismatch; degrading candidate UI\0";

pub(super) fn emit_build_mismatch_diag() {
    // SAFETY: static NUL-terminated ASCII literal with zero paths, user text, or build hashes (R2).
    unsafe {
        OutputDebugStringA(PCSTR(MISMATCH_DIAG.as_ptr()));
    }
}
