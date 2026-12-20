use super::super::*;
use bopomola_protocol as proto;

fn sample_out() -> Out {
    Out {
        config_gen: 3,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending: false,
        pred_pending: true,
        commit: vec![],
        preedit: vec![0x4F60, 0x597D],
        cursor_utf16: 2,
        candidate_selected: 15,
        candidate_first: 0,
        candidate_total: 27,
        candidate_vertical: 0,
        candidate_columns: 3,
        english_run_utf16_start: 0,
        english_run_utf16_len: 2,
        active_span_utf16_start: 1,
        active_span_utf16_len: 1,
        unfinished_span_utf16_start: 1,
        unfinished_span_utf16_len: 1,
        candidates: (0..27).map(|i| vec![0x4E00 + i as u16]).collect(),
    }
}

#[test]
fn sanitize_mismatched_out_clamps_grid_and_clears_new_fields() {
    // Horizontal 5x9 (vertical=0, columns=9) and vertical 3x9 (vertical=1, columns=3) across selections.
    for (vertical, columns) in [(0u8, 9u8), (1u8, 3u8), (2u8, 3u8)] {
        for sel in [0i32, 8, 9, 26] {
            let mut out = sample_out();
            out.candidate_vertical = vertical;
            out.candidate_columns = columns;
            out.candidate_selected = sel;
            sanitize_mismatched_out(&mut out);
            assert!(proto::out_ok(&out));
            assert_eq!(out.candidate_vertical, 1);
            assert_eq!(out.candidate_columns, 0);
            assert_eq!(out.candidates.len(), 9);
            assert_eq!(out.candidate_selected, sel.min(8));
            assert!(!out.pred_pending);
            assert_eq!(out.english_run_utf16_start, 0);
            assert_eq!(out.english_run_utf16_len, 0);
            assert_eq!(out.active_span_utf16_start, 0);
            assert_eq!(out.active_span_utf16_len, 0);
            assert_eq!(out.unfinished_span_utf16_start, 0);
            assert_eq!(out.unfinished_span_utf16_len, 0);
        }
    }

    // Empty candidates with selected = -1 and selected = 0 (malformed) both clear uniformly.
    for sel in [-1i32, 0] {
        let mut empty = sample_out();
        empty.candidates.clear();
        empty.candidate_selected = sel;
        empty.candidate_first = 3;
        empty.candidate_total = 10;
        empty.candidate_vertical = 1;
        empty.candidate_columns = 9;
        sanitize_mismatched_out(&mut empty);
        assert!(proto::out_ok(&empty));
        assert!(empty.candidates.is_empty());
        assert_eq!(empty.candidate_selected, -1);
        assert_eq!(empty.candidate_first, 0);
        assert_eq!(empty.candidate_total, 0);
        assert_eq!(empty.candidate_vertical, 0);
        assert_eq!(empty.candidate_columns, 0);
        assert!(!empty.pred_pending);
        assert_eq!(empty.english_run_utf16_start, 0);
        assert_eq!(empty.english_run_utf16_len, 0);
        assert_eq!(empty.active_span_utf16_start, 0);
        assert_eq!(empty.active_span_utf16_len, 0);
        assert_eq!(empty.unfinished_span_utf16_start, 0);
        assert_eq!(empty.unfinished_span_utf16_len, 0);
    }

    // Passive prediction row (candidate_vertical = 2, candidate_selected = -1, candidates.len() = 5)
    // clears all candidate fields uniformly and satisfies both out_ok and snapshot_ok.
    let mut pred = sample_out();
    pred.candidate_vertical = 2;
    pred.candidate_columns = 0;
    pred.candidate_selected = -1;
    pred.candidate_first = 0;
    pred.candidate_total = 5;
    pred.candidates = (0..5).map(|i| vec![0x4E00 + i as u16]).collect();
    assert!(proto::out_ok(&pred));
    assert!(proto::snapshot_ok(&pred));
    sanitize_mismatched_out(&mut pred);
    assert!(proto::out_ok(&pred));
    assert!(proto::snapshot_ok(&pred));
    assert!(pred.candidates.is_empty());
    assert_eq!(pred.candidate_selected, -1);
    assert_eq!(pred.candidate_first, 0);
    assert_eq!(pred.candidate_total, 0);
    assert_eq!(pred.candidate_vertical, 0);
    assert_eq!(pred.candidate_columns, 0);
    assert!(!pred.pred_pending);
    assert_eq!(pred.english_run_utf16_start, 0);
    assert_eq!(pred.english_run_utf16_len, 0);
    assert_eq!(pred.active_span_utf16_start, 0);
    assert_eq!(pred.active_span_utf16_len, 0);
    assert_eq!(pred.unfinished_span_utf16_start, 0);
    assert_eq!(pred.unfinished_span_utf16_len, 0);

    // Snapshot with empty candidates also remains snapshot_ok.
    let mut snap_empty = sample_out();
    snap_empty.candidates.clear();
    snap_empty.candidate_selected = -1;
    snap_empty.candidate_first = 0;
    snap_empty.candidate_total = 0;
    snap_empty.candidate_vertical = 0;
    snap_empty.candidate_columns = 0;
    assert!(proto::snapshot_ok(&snap_empty));
    sanitize_mismatched_out(&mut snap_empty);
    assert!(proto::snapshot_ok(&snap_empty));

    // Malformed/new-format edge cases: negative < -1, candidate_total < candidate_first + len,
    // candidate_first near u32::MAX, empty preedit with open candidates, nonzero span starts.
    let mut neg = sample_out();
    neg.candidate_selected = -2;
    sanitize_mismatched_out(&mut neg);
    assert!(proto::out_ok(&neg));
    assert!(neg.candidates.is_empty() && neg.candidate_selected == -1);

    let mut short_total = sample_out();
    short_total.candidates = (0..5).map(|i| vec![0x4E00 + i as u16]).collect();
    short_total.candidate_selected = 9;
    short_total.candidate_first = 10;
    short_total.candidate_total = 4;
    sanitize_mismatched_out(&mut short_total);
    assert!(proto::out_ok(&short_total));
    assert_eq!(short_total.candidate_selected, 4);
    assert_eq!(short_total.candidate_first, 10);
    assert_eq!(short_total.candidate_total, 15);

    let mut max_first = sample_out();
    max_first.candidate_first = u32::MAX;
    max_first.candidate_total = u32::MAX;
    sanitize_mismatched_out(&mut max_first);
    assert!(proto::out_ok(&max_first));
    assert_eq!(max_first.candidate_first, u32::MAX - 9);
    assert_eq!(max_first.candidate_total, u32::MAX);

    let mut empty_preedit = sample_out();
    empty_preedit.preedit.clear();
    empty_preedit.cursor_utf16 = 0;
    sanitize_mismatched_out(&mut empty_preedit);
    assert!(proto::out_ok(&empty_preedit));
    assert!(empty_preedit.candidates.is_empty() && empty_preedit.candidate_selected == -1);
}

#[test]
fn sanitize_mismatched_config_clamps_ui_flags_and_preserves_composition_fields() {
    let cfg = ClientConfig {
        config_gen: 42,
        key_scheme: 0,
        layout: 1,
        candidate_vertical: false,
        prediction: true,
        english: true,
        shift_toggle: true,
        shift_side: 1,
        browser_first_syllable: true,
        abbreviation: true,
        cjk_spacing: true,
        loaded_packs_mask: 0x1F,
        app_chat_state: 2,
        candidate_size: 2,
        ctrl_punct: true,
        space_behavior: 1,
        simplified_output: true,
        ..ClientConfig::default()
    };
    let sanitized = sanitize_mismatched_config(cfg);
    assert!(sanitized.candidate_vertical);
    assert!(!sanitized.prediction);
    assert!(!sanitized.english);
    assert!(!sanitized.shift_toggle);
    assert_eq!(sanitized.shift_side, 0);
    assert!(!sanitized.browser_first_syllable);
    assert!(!sanitized.abbreviation);
    assert!(!sanitized.cjk_spacing);
    assert_eq!(sanitized.loaded_packs_mask, 0);
    assert_eq!(sanitized.app_chat_state, 0);
    assert_eq!(sanitized.candidate_size, 0);
    assert!(!sanitized.ctrl_punct);
    assert_eq!(sanitized.space_behavior, 0);
    assert!(!sanitized.simplified_output);
    assert_eq!(sanitized.key_scheme, 0);
    assert_eq!(sanitized.layout, 1);
    assert_eq!(sanitized.config_gen, 42);
    // MEME9-S3: the PROTO 17 u32 mask with all nine pack bits (bit 256 included) is cleared too.
    let all_nine = sanitize_mismatched_config(ClientConfig { loaded_packs_mask: 0x1FF, ..cfg });
    assert_eq!(all_nine.loaded_packs_mask, 0);
}

#[test]
fn token_may_menu_action_matches_s2_policy() {
    assert!(token_may_menu_action(false, false, 0x2000));
    assert!(token_may_menu_action(false, false, 0x3000));
    assert!(!token_may_menu_action(true, false, 0x2000));
    assert!(!token_may_menu_action(false, true, 0x2000));
    assert!(!token_may_menu_action(false, false, 0x1000));
}

#[test]
fn apply_welcome_detects_mismatch_and_sanitizes_config() {
    let cfg = ClientConfig {
        config_gen: 9,
        key_scheme: 0,
        layout: 1,
        candidate_vertical: false,
        prediction: true,
        ..ClientConfig::default()
    };
    let (matched_cfg, matched_flag) = apply_welcome(proto::BUILD_HASH, cfg);
    assert!(!matched_flag);
    assert!(matched_cfg == cfg);

    let (mismatched_cfg, mismatch_flag) = apply_welcome(proto::BUILD_HASH ^ 1, cfg);
    assert!(mismatch_flag);
    assert!(mismatched_cfg.candidate_vertical);
    assert!(!mismatched_cfg.prediction);
    assert_eq!(mismatched_cfg.key_scheme, 0);
    assert_eq!(mismatched_cfg.layout, 1);
    assert_eq!(mismatched_cfg.config_gen, 9);
}

#[test]
fn busy_retry_delay_backs_off_and_stops_within_budget() {
    use std::time::Duration;
    assert_eq!(busy_retry_delay(0, Duration::from_millis(500)), Some(Duration::from_millis(5)));
    assert_eq!(busy_retry_delay(0, Duration::from_millis(200)), Some(Duration::from_millis(5)));
    assert_eq!(busy_retry_delay(1, Duration::from_millis(190)), Some(Duration::from_millis(10)));
    assert_eq!(busy_retry_delay(2, Duration::from_millis(175)), Some(Duration::from_millis(15)));
    assert_eq!(busy_retry_delay(3, Duration::from_millis(155)), Some(Duration::from_millis(20)));
    assert_eq!(busy_retry_delay(4, Duration::from_millis(130)), Some(Duration::from_millis(25)));
    assert_eq!(busy_retry_delay(99, Duration::from_millis(100)), Some(Duration::from_millis(25)));
    // Exact threshold: step + BUSY_MIN_REMAIN_MS (25) + BUSY_TIMER_SLACK_MS (16) = step + 41 ms.
    assert_eq!(busy_retry_delay(0, Duration::from_millis(46)), Some(Duration::from_millis(5)));
    assert_eq!(busy_retry_delay(0, Duration::from_millis(45)), None);
    assert_eq!(busy_retry_delay(4, Duration::from_millis(66)), Some(Duration::from_millis(25)));
    assert_eq!(busy_retry_delay(4, Duration::from_millis(65)), None);
    assert_eq!(busy_retry_delay(0, Duration::from_millis(0)), None);
    // Post-sleep round-trip budget guard rejects overslept wakes below BUSY_MIN_REMAIN_MS (25 ms).
    assert!(has_retry_roundtrip_budget(Duration::from_millis(25)));
    assert!(!has_retry_roundtrip_budget(Duration::from_millis(24)));
    assert!(!has_retry_roundtrip_budget(Duration::from_millis(0)));
}
