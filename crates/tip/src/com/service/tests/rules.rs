use crate::com::service::keyboard::rules::*;
use crate::com::service::TextService;
use crate::com::timers;
use crate::input::keys::{self, Mods};
use crate::input::shift_tap::IdleModeHintTracker;
use crate::link::client;
use bopomola_protocol::ClientConfig;
use std::cell::Cell;
use windows_core::ComObject;

#[test]
fn openclose_change_decision_covers_bidirectional_ctrl_space_rules() {
    assert_eq!(decide_openclose_change(true, false, false, false), OpenCloseAction::ChineseIdle);
    assert_eq!(decide_openclose_change(false, false, false, false), OpenCloseAction::EnglishIdle);
    assert_eq!(decide_openclose_change(false, true, false, false), OpenCloseAction::IconOnly);
    assert_eq!(decide_openclose_change(false, false, true, false), OpenCloseAction::IconOnly);
    assert_eq!(decide_openclose_change(true, true, false, false), OpenCloseAction::IconOnly);
    assert_eq!(decide_openclose_change(true, false, true, false), OpenCloseAction::IconOnly);
    assert_eq!(decide_openclose_change(false, false, false, true), OpenCloseAction::IconOnly);
    assert_eq!(decide_openclose_change(true, false, false, true), OpenCloseAction::IconOnly);

    assert!(should_record_external_english(true, false));
    assert!(!should_record_external_english(false, false), "unseen pre-focus dim must not poison ascii_dims");
    assert!(!should_record_external_english(true, true), "unfocused thread must not poison ascii_dims");
    assert!(!should_record_external_english(false, true));

    assert!(!should_restore_doc_openclose(false, false, false));
    assert!(should_restore_doc_openclose(true, false, false));
    assert!(should_restore_doc_openclose(false, true, false));
    assert!(should_restore_doc_openclose(true, true, false));
    assert!(should_restore_doc_openclose(false, false, true));
}

#[test]
fn keyboard_is_elsewhere_needs_a_positive_reading() {
    assert!(!keyboard_is_elsewhere(None, 7), "nothing to read is not a proof");
    assert!(!keyboard_is_elsewhere(Some(7), 7));
    assert!(keyboard_is_elsewhere(Some(8), 7));
}

#[test]
fn key_restores_doc_openclose_only_while_idle() {
    assert!(!key_restores_doc_openclose(false, false, false, false), "an ordinary key restores nothing");
    assert!(
        key_restores_doc_openclose(true, false, false, false),
        "first key after OnKillThreadFocus, before any focus sink"
    );
    assert!(key_restores_doc_openclose(false, true, false, false), "a key that meets an unattributed close");
    assert!(!key_restores_doc_openclose(true, true, true, false), "never under a live composition");
    assert!(!key_restores_doc_openclose(true, true, false, true), "never with a PendingKey in flight");
}

#[test]
fn open_awaits_read_back_only_while_the_last_seen_value_is_closed() {
    assert!(open_awaits_read_back(true, false), "open now, closed when last seen");
    assert!(!open_awaits_read_back(true, true), "an open already seen is not new");
    assert!(!open_awaits_read_back(false, false));
    assert!(!open_awaits_read_back(false, true), "a close is not taken here: it goes through take_external_close");
}

#[test]
fn null_focus_bounce_and_grace_window_decisions() {
    assert!(!should_defer_null_focus(false, false));
    assert!(should_defer_null_focus(true, false));
    assert!(should_defer_null_focus(false, true));
    assert!(should_defer_null_focus(true, true));

    assert!(was_null_focus_deferred(Some(1000), 1002));
    assert_eq!(decide_null_focus_return(true, false, true), NullFocusReturnAction::PreserveComp);

    assert!(was_null_focus_deferred(Some(1000), 1000 + u64::from(NULL_FOCUS_GRACE_MS)));
    assert_eq!(
        decide_null_focus_return(was_null_focus_deferred(Some(1000), 1002), false, true),
        NullFocusReturnAction::PreserveComp
    );

    assert!(!was_null_focus_deferred(Some(1000), 1000 + u64::from(NULL_FOCUS_GRACE_MS) + 1));
    assert!(!was_null_focus_deferred(Some(1000), 1100));
    assert_eq!(
        decide_null_focus_return(was_null_focus_deferred(Some(1000), 1100), false, true),
        NullFocusReturnAction::EndComp
    );

    assert!(!was_null_focus_deferred(None, 1002));
    assert_eq!(decide_null_focus_return(true, true, true), NullFocusReturnAction::EndComp);
    assert_eq!(decide_null_focus_return(true, false, false), NullFocusReturnAction::EndComp);
    assert_eq!(decide_null_focus_return(false, false, true), NullFocusReturnAction::EndComp);
}

#[test]
fn timer_tls_touched_child() {
    if std::env::var_os("SHANJIE_TEST_TLS_CHILD").is_none() {
        return;
    }
    assert!(!timers::attempted(), "TIMER_TLS_TOUCHED must start false in a fresh process");

    let svc = ComObject::new(TextService::new());
    svc.poll_sync();
    svc.kill_present_timer();
    svc.kill_inertia_timer();
    svc.kill_layout_unadvise_timer();
    assert!(!svc.cancel_null_focus_timer());
    svc.deactivate().unwrap();
    assert!(!timers::attempted(), "unarmed timer disarms and Deactivate() must leave timers::attempted() == false");

    timers::mark_touched();
    assert!(timers::attempted());
}

#[test]
fn timer_tls_touched_latch_starts_false_and_flips_on_mark() {
    let exe = std::env::current_exe().expect("current_exe");
    let st = std::process::Command::new(exe)
        .args(["--exact", "com::service::tests::rules::timer_tls_touched_child", "--nocapture"])
        .env("SHANJIE_TEST_TLS_CHILD", "1")
        .status()
        .expect("spawn timer_tls_touched_child");
    assert!(st.success(), "timer_tls_touched_child failed with {st}");
}

#[test]
fn bug4_post_enter_null_bounce_decisions() {
    assert!(!should_defer_null_focus(false, false));
    assert!(!should_restore_doc_openclose(false, false, false));
    assert_eq!(decide_null_focus_return(false, false, true), NullFocusReturnAction::EndComp);
}

#[test]
fn closed_openclose_cjk_spacing_and_focus_doc_switch_gates() {
    assert!(closed_openclose_allows_cjk_spacing(false, false, false, true, true, true));
    assert!(!closed_openclose_allows_cjk_spacing(true, false, false, true, true, true));
    assert!(!closed_openclose_allows_cjk_spacing(false, true, false, true, true, true));
    assert!(!closed_openclose_allows_cjk_spacing(false, false, true, true, true, true));
    assert!(!closed_openclose_allows_cjk_spacing(false, false, false, false, true, true));
    assert!(!closed_openclose_allows_cjk_spacing(false, false, false, true, false, true));
    assert!(!closed_openclose_allows_cjk_spacing(false, false, false, true, true, false));

    assert!(focus_doc_switched(None, false));
    assert!(focus_doc_switched(Some(false), false));
    assert!(focus_doc_switched(Some(true), true));
    assert!(!focus_doc_switched(Some(true), false));
}

struct MockToggleDocPort {
    keyboard_open: bool,
    in_ascii_dim: bool,
    has_comp: bool,
    sync_write_ok: bool,
    hints_shown: Vec<bool>,
    set_ascii_calls: Vec<bool>,
    toggle_shown_calls: u32,
    sync_icon_calls: u32,
}

impl ToggleDocModePort for MockToggleDocPort {
    fn keyboard_open(&self) -> bool {
        self.keyboard_open
    }
    fn set_keyboard_open(&mut self, open: bool) {
        self.keyboard_open = open;
    }
    fn remove_ascii_dim(&mut self) -> bool {
        let had = self.in_ascii_dim;
        self.in_ascii_dim = false;
        had
    }
    fn add_ascii_dim(&mut self) {
        self.in_ascii_dim = true;
    }
    fn toggle_ascii_dim(&mut self) -> bool {
        self.in_ascii_dim = !self.in_ascii_dim;
        self.in_ascii_dim
    }
    fn has_comp(&self) -> bool {
        self.has_comp
    }
    fn sync_read_show_hint(&mut self, ascii: bool) {
        self.hints_shown.push(ascii);
    }
    fn sync_write_set_ascii(&mut self, new_on: bool) -> std::result::Result<(), ()> {
        self.set_ascii_calls.push(new_on);
        if self.sync_write_ok {
            Ok(())
        } else {
            Err(())
        }
    }
    fn on_toggle_shown(&mut self) {
        self.toggle_shown_calls += 1;
    }
    fn sync_langbar_icon(&mut self) {
        self.sync_icon_calls += 1;
    }
}

#[test]
fn toggle_doc_english_mode_reopen_composing_sends_set_ascii_false_and_rolls_back_on_refusal() {
    let mut p_idle = MockToggleDocPort {
        keyboard_open: false,
        in_ascii_dim: false,
        has_comp: false,
        sync_write_ok: true,
        hints_shown: Vec::new(),
        set_ascii_calls: Vec::new(),
        toggle_shown_calls: 0,
        sync_icon_calls: 0,
    };
    run_toggle_doc_english_mode(&mut p_idle);
    assert!(p_idle.keyboard_open && !p_idle.in_ascii_dim);
    assert!(p_idle.set_ascii_calls.is_empty());
    assert_eq!(p_idle.hints_shown, vec![false]);
    assert_eq!(p_idle.toggle_shown_calls, 1);
    assert_eq!(p_idle.sync_icon_calls, 1);

    let mut p_comp_ok = MockToggleDocPort {
        keyboard_open: false,
        in_ascii_dim: true,
        has_comp: true,
        sync_write_ok: true,
        hints_shown: Vec::new(),
        set_ascii_calls: Vec::new(),
        toggle_shown_calls: 0,
        sync_icon_calls: 0,
    };
    run_toggle_doc_english_mode(&mut p_comp_ok);
    assert!(p_comp_ok.keyboard_open && !p_comp_ok.in_ascii_dim);
    assert_eq!(p_comp_ok.set_ascii_calls, vec![false]);
    assert_eq!(p_comp_ok.toggle_shown_calls, 1);
    assert_eq!(p_comp_ok.sync_icon_calls, 1);

    let mut p_comp_refused = MockToggleDocPort {
        keyboard_open: false,
        in_ascii_dim: true,
        has_comp: true,
        sync_write_ok: false,
        hints_shown: Vec::new(),
        set_ascii_calls: Vec::new(),
        toggle_shown_calls: 0,
        sync_icon_calls: 0,
    };
    run_toggle_doc_english_mode(&mut p_comp_refused);
    assert!(!p_comp_refused.keyboard_open, "SYNC_WRITE refusal must roll back OPENCLOSE=0");
    assert!(p_comp_refused.in_ascii_dim, "SYNC_WRITE refusal must restore had_ad=true");
    assert_eq!(p_comp_refused.set_ascii_calls, vec![false]);
    assert_eq!(p_comp_refused.toggle_shown_calls, 0);
    assert_eq!(p_comp_refused.sync_icon_calls, 0);

    let mut p_open_refused = MockToggleDocPort {
        keyboard_open: true,
        in_ascii_dim: false,
        has_comp: true,
        sync_write_ok: false,
        hints_shown: Vec::new(),
        set_ascii_calls: Vec::new(),
        toggle_shown_calls: 0,
        sync_icon_calls: 0,
    };
    run_toggle_doc_english_mode(&mut p_open_refused);
    assert!(p_open_refused.keyboard_open);
    assert!(!p_open_refused.in_ascii_dim, "OPEN SYNC_WRITE refusal must revert ascii_dims");
    assert_eq!(p_open_refused.set_ascii_calls, vec![true]);
    assert_eq!(p_open_refused.toggle_shown_calls, 0);
    assert_eq!(p_open_refused.sync_icon_calls, 0);

    let mut p_idle_to_en = MockToggleDocPort {
        keyboard_open: true,
        in_ascii_dim: false,
        has_comp: false,
        sync_write_ok: true,
        hints_shown: Vec::new(),
        set_ascii_calls: Vec::new(),
        toggle_shown_calls: 0,
        sync_icon_calls: 0,
    };
    run_toggle_doc_english_mode(&mut p_idle_to_en);
    assert!(!p_idle_to_en.keyboard_open, "S0 idle EN must close OPENCLOSE=0 for native Ctrl+Space parity");
    assert!(p_idle_to_en.in_ascii_dim);
    assert!(p_idle_to_en.set_ascii_calls.is_empty());
    assert_eq!(p_idle_to_en.hints_shown, vec![true]);
    assert_eq!(p_idle_to_en.toggle_shown_calls, 1);
    assert_eq!(p_idle_to_en.sync_icon_calls, 1);

    let mut p_comp_to_en = MockToggleDocPort {
        keyboard_open: true,
        in_ascii_dim: false,
        has_comp: true,
        sync_write_ok: true,
        hints_shown: Vec::new(),
        set_ascii_calls: Vec::new(),
        toggle_shown_calls: 0,
        sync_icon_calls: 0,
    };
    run_toggle_doc_english_mode(&mut p_comp_to_en);
    assert!(p_comp_to_en.keyboard_open, "mid-comp EN must keep OPENCLOSE=1 while composing");
    assert!(p_comp_to_en.in_ascii_dim);
    assert_eq!(p_comp_to_en.set_ascii_calls, vec![true]);
    assert_eq!(p_comp_to_en.toggle_shown_calls, 1);
    assert_eq!(p_comp_to_en.sync_icon_calls, 1);
}

#[test]
fn test_key_down_decision_eats_space_backspace_enter_and_zhuyin_during_idle_pending_key() {
    let plain = Mods::default();
    let ms_cfg = Some(ClientConfig { key_scheme: 1, ..ClientConfig::default() });

    assert!(matches!(
        decide_test_key_down(0x20, plain, false, false, false, false, false, false, ms_cfg),
        TestKeyDecision::PassUpdateKind
    ));
    assert!(matches!(
        decide_test_key_down(0x08, plain, false, false, false, false, false, false, ms_cfg),
        TestKeyDecision::PassUpdateKind
    ));
    assert!(matches!(
        decide_test_key_down(0x0D, plain, false, false, false, false, false, false, ms_cfg),
        TestKeyDecision::PassUpdateKind
    ));
    assert!(matches!(
        decide_test_key_down(0x53, plain, false, false, false, false, false, false, ms_cfg),
        TestKeyDecision::NeedReadyCheck(_)
    ));

    for vk in [0x20u32, 0x08, 0x0D, 0x25, 0x27, 0x1B, 0x53, 0x55, 0x33, 0x21, 0x22] {
        assert!(
            matches!(
                decide_test_key_down(vk, plain, false, false, false, true, false, false, ms_cfg),
                TestKeyDecision::Eat
            ),
            "vk {vk:#x} must be eaten during idle PendingKey without calling client::ready()"
        );
    }
    assert!(matches!(
        decide_test_key_down(0x20, plain, false, false, false, true, true, false, ms_cfg),
        TestKeyDecision::Eat
    ));
    assert!(matches!(
        decide_test_key_down(0x41, Mods { caps: true, ..plain }, false, false, false, true, false, false, ms_cfg),
        TestKeyDecision::Eat
    ));
    assert!(matches!(
        decide_test_key_down(0x41, Mods { caps: true, ..plain }, false, false, false, false, false, false, ms_cfg),
        TestKeyDecision::NeedReadyCheck(_)
    ));
    assert!(matches!(
        decide_test_key_down(0x41, Mods { caps: true, ..plain }, false, false, false, false, true, false, ms_cfg),
        TestKeyDecision::PassUpdateKind
    ));
    assert!(matches!(
        decide_test_key_down(0x41, Mods { alt: true, ..plain }, false, false, false, true, false, false, ms_cfg),
        TestKeyDecision::PassKeepKind
    ));
    assert!(matches!(
        decide_test_key_down(0x70, plain, false, false, false, true, false, false, ms_cfg),
        TestKeyDecision::PassKeepKind
    ));
}

#[test]
fn post_key_idle_hint_uses_welcome_shift_toggle_even_when_pre_connect_config_was_empty_or_stale() {
    let typing_mods = Mods::default();
    assert!(keys::is_typing_key(0x41, typing_mods));

    let mut tracker = IdleModeHintTracker::default();
    let pre_connect_none: Option<ClientConfig> = None;
    assert!(!pre_connect_none.is_some_and(|c| c.shift_toggle));
    let idle_due_1 = keys::is_typing_key(0x41, typing_mods) && tracker.on_typing_key(true, false, 1_000);
    assert!(idle_due_1);
    assert_eq!(tracker.last_typing_ms(), Some(1_000));
    let (welcome_on, mismatch_on) = client::apply_welcome(
        bopomola_protocol::BUILD_HASH,
        ClientConfig { shift_toggle: true, ..ClientConfig::default() },
    );
    assert!(!mismatch_on);
    assert!(should_show_post_key_idle_hint(idle_due_1, Some(welcome_on), false));
    let idle_due_2 = keys::is_typing_key(0x42, typing_mods) && tracker.on_typing_key(true, false, 1_050);
    assert!(!idle_due_2);
    assert!(!should_show_post_key_idle_hint(idle_due_2, Some(welcome_on), false));

    tracker.on_focus_or_deactivate();
    let idle_due_3 = keys::is_typing_key(0x41, typing_mods) && tracker.on_typing_key(true, false, 2_000);
    assert!(idle_due_3);
    let (welcome_off, mismatch_off) = client::apply_welcome(
        bopomola_protocol::BUILD_HASH,
        ClientConfig { shift_toggle: false, ..ClientConfig::default() },
    );
    assert!(!mismatch_off);
    assert!(!should_show_post_key_idle_hint(idle_due_3, Some(welcome_off), false));

    tracker.on_focus_or_deactivate();
    let idle_due_4 = keys::is_typing_key(0x41, typing_mods) && tracker.on_typing_key(true, false, 3_000);
    assert!(idle_due_4);
    assert!(should_show_post_key_idle_hint(idle_due_4, Some(welcome_on), false));
    assert!(!should_show_post_key_idle_hint(idle_due_4, Some(welcome_on), true));

    let (welcome_mismatch, mismatch) = client::apply_welcome(
        bopomola_protocol::BUILD_HASH ^ 1,
        ClientConfig { shift_toggle: true, ..ClientConfig::default() },
    );
    assert!(mismatch && !welcome_mismatch.shift_toggle);
    assert!(!should_show_post_key_idle_hint(idle_due_4, Some(welcome_mismatch), false));
}

#[test]
fn mode_hint_gate_respects_config() {
    assert!(mode_hint_enabled(None));
    let mut cfg = ClientConfig::default();
    assert!(mode_hint_enabled(Some(cfg)));
    cfg.mode_hint = false;
    assert!(!mode_hint_enabled(Some(cfg)));
}

#[test]
fn simplified_hotkey_eligibility_enforces_all_five_security_gates() {
    use crate::input::privacy_gate::HwndEditKind;
    assert!(simplified_hotkey_eligible(true, true, true, false, HwndEditKind::Other));
    assert!(simplified_hotkey_eligible(true, true, true, false, HwndEditKind::RichEditNonPassword));
    assert!(!simplified_hotkey_eligible(false, true, true, false, HwndEditKind::Other), "!may_connect refused");
    assert!(!simplified_hotkey_eligible(true, false, true, false, HwndEditKind::Other), "!may_menu_action refused");
    assert!(!simplified_hotkey_eligible(true, true, false, false, HwndEditKind::Other), "password manager refused");
    assert!(!simplified_hotkey_eligible(true, true, true, true, HwndEditKind::Other), "version_mismatch refused");
    assert!(!simplified_hotkey_eligible(true, true, true, false, HwndEditKind::Password), "ES_PASSWORD refused");
}

#[test]
fn simplified_hotkey_preserve_key_gate_and_repeat_latch_rules() {
    assert!(should_preserve_simplified_hotkey(true, true, true));
    assert!(!should_preserve_simplified_hotkey(false, true, true), "!may_connect skips PreserveKey");
    assert!(!should_preserve_simplified_hotkey(true, false, true), "!may_menu_action skips PreserveKey");
    assert!(!should_preserve_simplified_hotkey(true, true, false), "password manager skips PreserveKey");

    assert!(!is_simplified_hotkey_held(None, 1000));
    assert!(is_simplified_hotkey_held(Some(1000), 1000));
    assert!(is_simplified_hotkey_held(Some(1000), 1000 + SIMPLIFIED_HOTKEY_REPEAT_WINDOW_MS));
    assert!(!is_simplified_hotkey_held(Some(1000), 1000 + SIMPLIFIED_HOTKEY_REPEAT_WINDOW_MS + 1));

    assert_eq!(decide_simplified_hotkey_post_privacy(false, false), SimplifiedHotkeyPostPrivacyAction::DenyPass);
    assert_eq!(decide_simplified_hotkey_post_privacy(false, true), SimplifiedHotkeyPostPrivacyAction::DenyPass);
    assert_eq!(decide_simplified_hotkey_post_privacy(true, true), SimplifiedHotkeyPostPrivacyAction::RepeatEatNoIpc);
    assert_eq!(decide_simplified_hotkey_post_privacy(true, false), SimplifiedHotkeyPostPrivacyAction::ToggleAndEat);

    let plain = Mods::default();
    let ctrl_alt = Mods { ctrl: true, alt: true, ..plain };
    let ctrl = Mods { ctrl: true, ..plain };
    assert!(!clears_simplified_hotkey_held_on_down(keys::VK_G, ctrl_alt, false));
    assert!(!clears_simplified_hotkey_held_on_down(keys::VK_G, ctrl_alt, true));
    assert!(clears_simplified_hotkey_held_on_down(keys::VK_G, plain, false), "plain G clears stale latch");
    assert!(clears_simplified_hotkey_held_on_down(0x11, ctrl, false), "fresh Ctrl down clears latch");
    assert!(!clears_simplified_hotkey_held_on_down(0x11, ctrl, true), "autorepeat Ctrl keeps latch");
    assert!(clears_simplified_hotkey_held_on_down(0x20, plain, false), "other key clears latch");

    for vk in [keys::VK_G, 0x11, 0xA2, 0xA3, 0x12, 0xA4, 0xA5] {
        assert!(clears_simplified_hotkey_held_on_up(vk), "vk {vk:#x} up clears latch");
    }
    assert!(!clears_simplified_hotkey_held_on_up(0x41));
    assert!(!clears_simplified_hotkey_held_on_up(0x20));
}

#[test]
fn simplified_hotkey_key_down_checks_eligibility_strictly_before_repeat() {
    assert_eq!(decide_simplified_hotkey_key_down(false, true), SimplifiedHotkeyKeyDownAction::IneligiblePass);
    assert_eq!(decide_simplified_hotkey_key_down(false, false), SimplifiedHotkeyKeyDownAction::IneligiblePass);
    assert_eq!(decide_simplified_hotkey_key_down(true, true), SimplifiedHotkeyKeyDownAction::RepeatEat);
    assert_eq!(decide_simplified_hotkey_key_down(true, false), SimplifiedHotkeyKeyDownAction::ProceedToPrivacyGate);
}

#[test]
fn simplified_hotkey_privacy_gate_is_fail_closed_and_updates_sensitive_and_cjk_spacing() {
    use crate::input::privacy_gate::ScopeVerdict;

    assert_eq!(
        eval_simplified_hotkey_privacy(true, Some(ScopeVerdict::NORMAL)),
        SimplifiedPrivacyOutcome { allow_toggle: true, field_sensitive: Some(false), reset_last_char_kind: false }
    );
    assert_eq!(
        eval_simplified_hotkey_privacy(true, Some(ScopeVerdict::PRIVATE_ONLY)),
        SimplifiedPrivacyOutcome { allow_toggle: true, field_sensitive: Some(true), reset_last_char_kind: true }
    );
    assert_eq!(
        eval_simplified_hotkey_privacy(true, Some(ScopeVerdict::PASSWORD_OR_PIN)),
        SimplifiedPrivacyOutcome { allow_toggle: false, field_sensitive: Some(true), reset_last_char_kind: true }
    );
    assert_eq!(
        eval_simplified_hotkey_privacy(true, Some(ScopeVerdict::FAIL_CLOSED)),
        SimplifiedPrivacyOutcome { allow_toggle: false, field_sensitive: Some(true), reset_last_char_kind: true }
    );
    assert_eq!(
        eval_simplified_hotkey_privacy(false, None),
        SimplifiedPrivacyOutcome { allow_toggle: false, field_sensitive: None, reset_last_char_kind: true }
    );
    assert_eq!(
        eval_simplified_hotkey_privacy(false, Some(ScopeVerdict::NORMAL)),
        SimplifiedPrivacyOutcome { allow_toggle: false, field_sensitive: None, reset_last_char_kind: true }
    );
    assert_eq!(
        eval_simplified_hotkey_privacy(true, None),
        SimplifiedPrivacyOutcome { allow_toggle: false, field_sensitive: None, reset_last_char_kind: true }
    );
}

#[test]
fn simplified_popup_shows_on_cold_start_and_toggle_and_suppresses_rate_limited_noop() {
    assert!(should_show_simplified_popup(None, false), "cold start None -> false shows popup");
    assert!(should_show_simplified_popup(None, true), "cold start None -> true shows popup");
    assert!(should_show_simplified_popup(Some(true), false), "cold start 1 -> 0 shows '繁'");
    assert!(should_show_simplified_popup(Some(false), true), "toggle 0 -> 1 shows '簡'");
    assert!(!should_show_simplified_popup(Some(true), true), "<150ms rate-limited 1 -> 1 suppresses popup");
    assert!(!should_show_simplified_popup(Some(false), false), "<150ms rate-limited 0 -> 0 suppresses popup");
}

#[test]
fn bare_ctrl_and_alt_preserve_last_char_kind_across_test_key_down_and_key_down() {
    let plain = Mods::default();
    let ctrl = Mods { ctrl: true, ..plain };
    let alt = Mods { alt: true, ..plain };
    let ctrl_alt = Mods { ctrl: true, alt: true, ..plain };
    let cfg = Some(ClientConfig::default());

    for vk in [0x11u32, 0xA2, 0xA3, 0x12, 0xA4, 0xA5] {
        for mods in [plain, ctrl, alt, ctrl_alt, Mods { ctrl: true, caps: true, ..plain }] {
            assert!(preserves_last_char_kind(vk, mods), "bare Ctrl/Alt vk {vk:#x}");
            for ascii_mode in [false, true] {
                assert!(
                    decide_test_key_down(vk, mods, false, false, false, false, ascii_mode, true, cfg)
                        == TestKeyDecision::PassKeepKind,
                    "vk {vk:#x} ascii={ascii_mode} must keep LastCharKind::Han"
                );
            }
        }
        assert!(!preserves_last_char_kind(vk, Mods { ctrl: true, shift: true, ..plain }));
        assert!(!preserves_last_char_kind(vk, Mods { alt: true, win: true, ..plain }));
    }
    assert!(!preserves_last_char_kind(keys::VK_G, ctrl_alt));
    assert!(!preserves_last_char_kind(0x20, plain));
    assert!(!preserves_last_char_kind(0x10, Mods { shift: true, ..plain }));
}

#[test]
fn deferred_and_mismatch_langbar_sync_flush_outside_edit_session() {
    let pending = Cell::new(false);
    assert!(!simplified_state_mismatched(None, true));
    assert!(!note_deferred_langbar_sync(&pending, None, true));
    assert!(!pending.get());

    assert!(!simplified_state_mismatched(Some(false), false));
    assert!(!simplified_state_mismatched(Some(true), true));
    assert!(!note_deferred_langbar_sync(&pending, Some(false), false));
    assert!(!pending.get());

    assert!(simplified_state_mismatched(Some(false), true));
    assert!(note_deferred_langbar_sync(&pending, Some(false), true));
    assert!(pending.get());

    assert!(take_deferred_langbar_sync(&pending, Some(false), true));
    assert!(!pending.get(), "pending cleared after flush");
    assert!(!take_deferred_langbar_sync(&pending, Some(false), true), "second flush without re-arming is no-op");

    assert!(note_deferred_langbar_sync(&pending, Some(false), true));
    assert!(!take_deferred_langbar_sync(&pending, Some(true), true));
    assert!(!pending.get());
}
