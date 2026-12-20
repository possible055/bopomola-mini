use crate::input::cjk_spacing;
use crate::input::keys::{self, map_key, may_eat, may_eat_either, Key, Mods};
use crate::link::client;
use bopomola_protocol::ClientConfig;
use std::cell::Cell;

/// Grace window (ms) for deferring composition teardown on `OnSetFocus(NULL)` so Excel's
/// 0.67–1.25 ms Ready->Edit focus bounce (`OnSetFocus(NULL) -> OnSetFocus(same_dim)`) keeps
/// the first keystroke's composition alive instead of dropping it.
pub(crate) const NULL_FOCUS_GRACE_MS: u32 = 35;

/// Returns `true` iff `OnSetFocus(NULL)` should defer composition teardown behind `NULL_FOCUS_TIMER`.
pub(crate) fn should_defer_null_focus(has_comp: bool, has_pending_ctx: bool) -> bool {
    has_comp || has_pending_ctx
}

/// Returns `true` iff an arriving `OnSetFocus(Some(d))` is still within the deferred `OnSetFocus(NULL)`
/// grace window (`NULL_FOCUS_GRACE_MS`).
pub(crate) fn was_null_focus_deferred(since_ms: Option<u64>, now_ms: u64) -> bool {
    since_ms.is_some_and(|t| now_ms.saturating_sub(t) <= u64::from(NULL_FOCUS_GRACE_MS))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NullFocusReturnAction {
    PreserveComp,
    EndComp,
}

/// Pure decision on `OnSetFocus(Some(d))`: preserves the live composition ONLY when returning from
/// a deferred `OnSetFocus(NULL)` within the grace window to the exact same document and top context.
pub(crate) fn decide_null_focus_return(
    was_deferred_null: bool,
    switched_doc: bool,
    same_top_ctx: bool,
) -> NullFocusReturnAction {
    if was_deferred_null && !switched_doc && same_top_ctx {
        NullFocusReturnAction::PreserveComp
    } else {
        NullFocusReturnAction::EndComp
    }
}

/// Pure guard for recording an external `OPENCLOSE = 0` transition into `ascii_dims`.
pub(crate) fn should_record_external_english(dim_seen: bool, thread_unfocused: bool) -> bool {
    dim_seen && !thread_unfocused
}

/// Pure decision for whether the keyboard is known to be on another thread.
pub(crate) fn keyboard_is_elsewhere(receiver_thread: Option<u32>, this_thread: u32) -> bool {
    receiver_thread.is_some_and(|t| t != this_thread)
}

/// Pure decision for whether `OnSetFocus(Some(d))` must restore `d`'s saved `ascii_dims` state
/// into `OPENCLOSE` instead of reading a potentially stale external `OPENCLOSE`.
pub(crate) fn should_restore_doc_openclose(
    switched_doc: bool,
    returning_from_thread_loss: bool,
    unattributed_close: bool,
) -> bool {
    switched_doc || returning_from_thread_loss || unattributed_close
}

/// Pure decision on a key arriving (`on_key_focus_reconcile`).
pub(crate) fn key_restores_doc_openclose(
    returning_from_thread_loss: bool,
    unattributed_close: bool,
    composing: bool,
    has_pending_key: bool,
) -> bool {
    (returning_from_thread_loss || unattributed_close) && !composing && !has_pending_key
}

/// Pure decision for whether `OPENCLOSE` holds an open that this text service has not taken in yet.
pub(crate) fn open_awaits_read_back(open: bool, last_openclose: bool) -> bool {
    open && !last_openclose
}

/// Pure decision for `ITfCompartmentEventSink::OnChange(GUID_COMPARTMENT_KEYBOARD_OPENCLOSE)` (WIN-SHIFT-TOGGLE §2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenCloseAction {
    ChineseIdle,
    EnglishIdle,
    IconOnly,
}

pub(crate) fn decide_openclose_change(
    open: bool,
    composing: bool,
    has_pending_key: bool,
    thread_unfocused: bool,
) -> OpenCloseAction {
    if composing || has_pending_key || thread_unfocused {
        OpenCloseAction::IconOnly
    } else if open {
        OpenCloseAction::ChineseIdle
    } else {
        OpenCloseAction::EnglishIdle
    }
}

/// Portable abstraction of `toggle_doc_english_mode` so `REOPEN` composing (`T_SET_ASCII(false)`) and
/// `SYNC_WRITE` refusal rollback (`OPENCLOSE = 0`, restore `had_ad`) run identically in tests.
pub(crate) trait ToggleDocModePort {
    fn keyboard_open(&self) -> bool;
    fn set_keyboard_open(&mut self, open: bool);
    fn remove_ascii_dim(&mut self) -> bool;
    fn add_ascii_dim(&mut self);
    fn toggle_ascii_dim(&mut self) -> bool;
    fn has_comp(&self) -> bool;
    fn sync_read_show_hint(&mut self, ascii: bool);
    fn sync_write_set_ascii(&mut self, new_on: bool) -> std::result::Result<(), ()>;
    fn on_toggle_shown(&mut self);
    fn sync_langbar_icon(&mut self);
}

pub(crate) fn run_toggle_doc_english_mode<P: ToggleDocModePort>(port: &mut P) {
    if !port.keyboard_open() {
        let had_ad = port.remove_ascii_dim();
        port.set_keyboard_open(true);
        if port.has_comp() {
            if port.sync_write_set_ascii(false).is_err() {
                port.set_keyboard_open(false);
                if had_ad {
                    port.add_ascii_dim();
                }
                return;
            }
        } else {
            port.sync_read_show_hint(false);
        }
        port.on_toggle_shown();
        port.sync_langbar_icon();
        return;
    }
    let new_on = port.toggle_ascii_dim();
    if port.has_comp() {
        if port.sync_write_set_ascii(new_on).is_err() {
            let _ = port.toggle_ascii_dim();
            return;
        }
        if new_on && !port.has_comp() {
            port.set_keyboard_open(false);
        }
    } else {
        if new_on {
            port.set_keyboard_open(false);
        }
        port.sync_read_show_hint(new_on);
    }
    port.on_toggle_shown();
    port.sync_langbar_icon();
}

pub(crate) fn should_show_post_key_idle_hint(
    idle_due: bool,
    post_key_cfg: Option<ClientConfig>,
    blocks_hint: bool,
) -> bool {
    idle_due && post_key_cfg.is_some_and(|c| c.shift_toggle) && !blocks_hint
}

/// Pure gate for floating mode hint popups (`ModeHint`).
pub(crate) fn mode_hint_enabled(cfg: Option<ClientConfig>) -> bool {
    cfg.is_none_or(|c| c.mode_hint)
}

pub(in crate::com::service) fn ascii_on_last_config() -> bool {
    client::last_config().is_none_or(|c| c.ascii_on())
}

/// Pure gate for `CjkSpacing` while `OPENCLOSE == 0`.
pub(crate) fn closed_openclose_allows_cjk_spacing(
    has_comp: bool,
    sel_open: bool,
    has_pending_key: bool,
    cjk_spacing_active: bool,
    last_is_han: bool,
    strict_alnum: bool,
) -> bool {
    !has_comp && !sel_open && !has_pending_key && cjk_spacing_active && last_is_han && strict_alnum
}

/// Pure decision for whether focus landed on a different document (or after `OnUninitDocumentMgr`
/// cleared `last_focus_dim`), requiring `open_if_new` to restore the incoming document's `OPENCLOSE`.
pub(crate) fn focus_doc_switched(tracked_same_as_incoming: Option<bool>, prev_arg_differs: bool) -> bool {
    !tracked_same_as_incoming.unwrap_or(false) || prev_arg_differs
}

/// Pure `OnTestKeyDown` decision after context/keyboard-open gates (R2: no `Debug` because variant carries `Key`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TestKeyDecision {
    Eat,
    NeedReadyCheck(Key),
    PassKeepKind,
    PassUpdateKind,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decide_test_key_down(
    vk: u32,
    mods: Mods,
    has_comp: bool,
    window: bool,
    page_keys_open: bool,
    has_pending_key: bool,
    ascii_mode: bool,
    cjk_spacing_han: bool,
    live_cfg: Option<ClientConfig>,
) -> TestKeyDecision {
    if has_pending_key && vk == 0x1B && !mods.alt && !mods.win && !mods.ctrl {
        return TestKeyDecision::Eat;
    }
    if preserves_last_char_kind(vk, mods) {
        return TestKeyDecision::PassKeepKind;
    }
    let composing = has_comp || window || has_pending_key;
    if ascii_mode && !composing {
        if cjk_spacing_han && cjk_spacing::strict_ascii_alnum(vk, mods).is_some() {
            return TestKeyDecision::Eat;
        }
        return TestKeyDecision::PassUpdateKind;
    }
    let key_mods = if ascii_mode { mods } else { Mods { caps: false, ..mods } };
    let Some(k) = map_key(vk, key_mods, page_keys_open || has_pending_key) else {
        return if composing { TestKeyDecision::PassKeepKind } else { TestKeyDecision::PassUpdateKind };
    };
    let eat = if composing {
        may_eat(&ClientConfig::default(), true, window, k)
    } else {
        match live_cfg {
            Some(cfg) => may_eat(&cfg, false, false, k),
            None => may_eat_either(k),
        }
    };
    if eat && !composing {
        TestKeyDecision::NeedReadyCheck(k)
    } else if eat {
        TestKeyDecision::Eat
    } else if composing {
        TestKeyDecision::PassKeepKind
    } else {
        TestKeyDecision::PassUpdateKind
    }
}

/// True for bare `Ctrl` / `Alt` modifier key-downs (`!mods.win && !mods.shift`) that must preserve
/// `CjkSpacing`'s `last_char_kind` across `Ctrl+Alt+G` sequences instead of resetting `Han` to `Unknown`.
pub(crate) const fn preserves_last_char_kind(vk: u32, mods: Mods) -> bool {
    keys::is_ctrl_or_alt_vk(vk) && !mods.win && !mods.shift
}

/// Maximum gap (ms) between consecutive `Ctrl+Alt+G` key-downs while held down before the latch self-heals.
pub(crate) const SIMPLIFIED_HOTKEY_REPEAT_WINDOW_MS: u64 = 1200;

/// True iff `advise()` may register `ITfKeystrokeMgr::PreserveKey` for `Ctrl+Alt+G` in this process.
pub(crate) const fn should_preserve_simplified_hotkey(
    may_connect: bool,
    may_menu_action: bool,
    allow_learning_process: bool,
) -> bool {
    may_connect && may_menu_action && allow_learning_process
}

/// True iff an earlier `Ctrl+Alt+G` press that already passed eligibility and the `SYNC_READ` privacy gate
/// is still latched within `SIMPLIFIED_HOTKEY_REPEAT_WINDOW_MS`.
pub(crate) const fn is_simplified_hotkey_held(held_since_ms: Option<u64>, now_ms: u64) -> bool {
    match held_since_ms {
        Some(last_ms) => now_ms.saturating_sub(last_ms) <= SIMPLIFIED_HOTKEY_REPEAT_WINDOW_MS,
        None => false,
    }
}

/// Post-`SYNC_READ` action for an unlatched `Ctrl+Alt+G` press in `handle_simplified_hotkey_down`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimplifiedHotkeyPostPrivacyAction {
    DenyPass,
    RepeatEatNoIpc,
    ToggleAndEat,
}

pub(crate) const fn decide_simplified_hotkey_post_privacy(
    allow_toggle: bool,
    lparam_repeat: bool,
) -> SimplifiedHotkeyPostPrivacyAction {
    if !allow_toggle {
        SimplifiedHotkeyPostPrivacyAction::DenyPass
    } else if lparam_repeat {
        SimplifiedHotkeyPostPrivacyAction::RepeatEatNoIpc
    } else {
        SimplifiedHotkeyPostPrivacyAction::ToggleAndEat
    }
}

/// True iff a key-down `(vk, mods, is_repeat)` proves `Ctrl+Alt+G` is no longer held.
pub(crate) const fn clears_simplified_hotkey_held_on_down(vk: u32, mods: Mods, is_repeat: bool) -> bool {
    if keys::is_simplified_hotkey(vk, mods) {
        false
    } else if keys::is_ctrl_or_alt_vk(vk) {
        !is_repeat
    } else {
        true
    }
}

/// True iff a key-up `vk` releases part of the `Ctrl+Alt+G` chord.
pub(crate) const fn clears_simplified_hotkey_held_on_up(vk: u32) -> bool {
    vk == keys::VK_G || keys::is_ctrl_or_alt_vk(vk)
}

/// Shared authorization & eligibility gate for `Ctrl+Alt+G` in `test_key_down`, `key_down`, and `preserved_key`.
pub(crate) const fn simplified_hotkey_eligible(
    may_connect: bool,
    may_menu_action: bool,
    allow_learning_process: bool,
    version_mismatch: bool,
    edit_kind: crate::input::privacy_gate::HwndEditKind,
) -> bool {
    may_connect
        && may_menu_action
        && allow_learning_process
        && !version_mismatch
        && !matches!(edit_kind, crate::input::privacy_gate::HwndEditKind::Password)
}

/// Pre-`SYNC_READ` action for `Ctrl+Alt+G` in `key_down`: enforces eligibility strictly before repeat suppression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimplifiedHotkeyKeyDownAction {
    IneligiblePass,
    RepeatEat,
    ProceedToPrivacyGate,
}

pub(crate) const fn decide_simplified_hotkey_key_down(
    eligible: bool,
    is_repeat: bool,
) -> SimplifiedHotkeyKeyDownAction {
    if !eligible {
        SimplifiedHotkeyKeyDownAction::IneligiblePass
    } else if is_repeat {
        SimplifiedHotkeyKeyDownAction::RepeatEat
    } else {
        SimplifiedHotkeyKeyDownAction::ProceedToPrivacyGate
    }
}

/// Fail-closed evaluation of `Ctrl+Alt+G`'s `SYNC_READ` privacy sampling in `key_down`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SimplifiedPrivacyOutcome {
    pub allow_toggle: bool,
    pub field_sensitive: Option<bool>,
    pub reset_last_char_kind: bool,
}

pub(crate) fn eval_simplified_hotkey_privacy(
    granted_ok: bool,
    verdict: Option<crate::input::privacy_gate::ScopeVerdict>,
) -> SimplifiedPrivacyOutcome {
    let field_sensitive = if granted_ok { verdict.map(|v| !v.allow_learning) } else { None };
    let allow_toggle = granted_ok && verdict.is_some_and(|v| !v.blocks_hint());
    let reset_last_char_kind = !granted_ok || verdict.is_none_or(|v| v.blocks_cjk_spacing());
    SimplifiedPrivacyOutcome { allow_toggle, field_sensitive, reset_last_char_kind }
}

/// True iff the caret `'簡'`/`'繁'` Vermilion Seal popup should appear after `ToggleSimplifiedOutput`.
pub(crate) const fn should_show_simplified_popup(prev_simplified: Option<bool>, next_simplified: bool) -> bool {
    match prev_simplified {
        Some(prev) => prev != next_simplified,
        None => true,
    }
}

/// Zero-syscall check: true iff a live taskbar button's cached `simplified` state mismatches `latest_simplified`.
pub(crate) const fn simplified_state_mismatched(cached: Option<bool>, latest_simplified: bool) -> bool {
    match cached {
        Some(cur) => cur != latest_simplified,
        None => false,
    }
}

/// Records deferred taskbar sync inside `DoEditSession` (zero COM / zero registry calls).
pub(crate) fn note_deferred_langbar_sync(pending: &Cell<bool>, cached: Option<bool>, latest_simplified: bool) -> bool {
    if simplified_state_mismatched(cached, latest_simplified) {
        pending.set(true);
        true
    } else {
        false
    }
}

/// Consumes `pending` outside `DoEditSession` and returns `true` iff taskbar sync is still needed.
pub(crate) fn take_deferred_langbar_sync(pending: &Cell<bool>, cached: Option<bool>, latest_simplified: bool) -> bool {
    pending.replace(false) && simplified_state_mismatched(cached, latest_simplified)
}
