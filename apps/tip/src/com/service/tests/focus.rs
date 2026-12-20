use super::mocks::{LastConfigGuard, MockClosedThreadMgr, MockContext, MockDocMgr, ModeRig};
use crate::com::service::{TextService, TEST_KEYBOARD_ELSEWHERE};
use crate::link::client;
use bopomola_protocol::ClientConfig;
use windows::Win32::Foundation::{FALSE, LPARAM, WPARAM};
use windows::Win32::UI::TextServices::{ITfContext, ITfDocumentMgr, ITfKeyEventSink_Impl, ITfThreadFocusSink_Impl};
use windows_core::{ComObject, Ref};

#[test]
fn close_written_right_after_the_window_was_left_does_not_stick_as_english() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();

    rig.set_focus(None, Some(&a));
    rig.external_write(false);
    assert!(!rig.svc.is_ascii_dim(&a), "a close with no document focused is not the last document's English choice");
    rig.svc.OnKillThreadFocus().unwrap();

    rig.set_focus(Some(&a), None);
    assert!(rig.is_chinese(&a), "the document's own mode is back as soon as it has the focus");
    rig.svc.OnSetThreadFocus().unwrap();
    assert!(rig.is_chinese(&a));
    assert!(!rig.svc.unattributed_close.get());
}

#[test]
fn close_written_with_no_document_focused_is_undone_when_the_same_document_returns() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();

    rig.set_focus(None, Some(&a));
    rig.external_write(false);
    assert!(rig.svc.unattributed_close.get());
    assert!(!rig.svc.is_ascii_dim(&a));

    rig.set_focus(Some(&a), None);
    assert!(rig.is_chinese(&a), "same document, no thread loss: the unattributed close alone asks for the restore");
    assert!(!rig.svc.unattributed_close.get());
}

#[test]
fn close_written_while_the_keyboard_is_on_another_thread_is_not_recorded() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();

    TEST_KEYBOARD_ELSEWHERE.with(|k| k.set(true));
    rig.external_write(false);
    assert!(!rig.svc.is_ascii_dim(&a));
    assert!(rig.svc.unattributed_close.get());
    rig.svc.OnKillThreadFocus().unwrap();

    TEST_KEYBOARD_ELSEWHERE.with(|k| k.set(false));
    rig.svc.OnSetThreadFocus().unwrap();
    assert!(rig.is_chinese(&a));
    assert!(!rig.svc.unattributed_close.get());
}

#[test]
fn first_key_after_the_return_restores_the_mode_before_any_focus_sink() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();
    let ctx: ITfContext = ComObject::new(MockContext::new(a.clone())).to_interface();

    rig.svc.OnKillThreadFocus().unwrap();
    rig.external_write(false);
    assert!(!rig.svc.keyboard_open() && !rig.svc.is_ascii_dim(&a));

    rig.svc.on_key_focus_reconcile(&ctx);
    assert!(rig.is_chinese(&a), "the key must not meet a close that nobody chose");
    assert!(!rig.svc.thread_unfocused.get() && !rig.svc.unattributed_close.get());
    assert!(rig.svc.sync_observed_openclose(), "nothing is left for the read-back to record");
    assert!(!rig.svc.is_ascii_dim(&a));
}

#[test]
fn key_whose_restore_write_fails_leaves_the_restore_to_the_next_key() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();
    let ctx: ITfContext = ComObject::new(MockContext::new(a.clone())).to_interface();

    rig.svc.OnKillThreadFocus().unwrap();
    rig.external_write(false);
    assert!(rig.svc.unattributed_close.get());

    rig.set_fails.set(true);
    rig.svc.on_key_focus_reconcile(&ctx);
    assert!(!rig.svc.keyboard_open(), "the write failed: OPENCLOSE is still the close nobody chose");
    assert!(rig.svc.unattributed_close.get(), "so the close is still unattributed");
    assert!(!rig.svc.is_ascii_dim(&a));

    rig.set_fails.set(false);
    rig.svc.on_key_focus_reconcile(&ctx);
    assert!(rig.is_chinese(&a));
    assert!(!rig.svc.unattributed_close.get());
}

#[test]
fn first_key_takes_an_open_that_no_onchange_reported_before_it_restores() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();
    let ctx: ITfContext = ComObject::new(MockContext::new(a.clone())).to_interface();
    rig.external_write(false);
    assert!(rig.svc.is_ascii_dim(&a) && !rig.svc.last_openclose.get());

    rig.svc.OnKillThreadFocus().unwrap();
    rig.open.set(1);

    rig.svc.on_key_focus_reconcile(&ctx);
    assert!(rig.is_chinese(&a), "the restore must not write the open back to closed");
    assert!(rig.svc.last_openclose.get() && !rig.svc.unattributed_close.get());
    assert!(rig.svc.sync_observed_openclose());
    assert!(!rig.svc.is_ascii_dim(&a));
}

#[test]
fn first_key_keeps_english_over_an_open_that_onchange_reported_while_away() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();
    let ctx: ITfContext = ComObject::new(MockContext::new(a.clone())).to_interface();
    rig.external_write(false);

    rig.svc.OnKillThreadFocus().unwrap();
    rig.external_write(true);
    assert!(rig.svc.is_ascii_dim(&a) && rig.svc.last_openclose.get());

    rig.svc.on_key_focus_reconcile(&ctx);
    assert!(!rig.svc.keyboard_open() && rig.svc.is_ascii_dim(&a));
}

#[test]
fn ctrl_space_on_the_focused_document_still_sets_and_keeps_english() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();

    rig.external_write(false);
    assert!(rig.svc.is_ascii_dim(&a), "focused, seen, keyboard here: this is the user's Ctrl+Space");
    assert!(!rig.svc.unattributed_close.get());

    rig.set_focus(None, Some(&a));
    rig.svc.OnKillThreadFocus().unwrap();
    rig.external_write(true);
    assert!(rig.svc.is_ascii_dim(&a));
    rig.set_focus(Some(&a), None);
    rig.svc.OnSetThreadFocus().unwrap();
    assert!(!rig.svc.keyboard_open() && rig.svc.is_ascii_dim(&a));

    let ctx: ITfContext = ComObject::new(MockContext::new(a.clone())).to_interface();
    rig.svc.on_key_focus_reconcile(&ctx);
    assert!(!rig.svc.keyboard_open() && rig.svc.is_ascii_dim(&a));

    rig.external_write(true);
    assert!(rig.is_chinese(&a));
}

#[test]
fn read_back_of_a_close_follows_the_same_guard() {
    let rig = ModeRig::new();
    let a = rig.focused_doc();

    *rig.mgr.focus.borrow_mut() = None;
    rig.open.set(0);
    assert!(!rig.svc.sync_observed_openclose());
    assert!(!rig.svc.is_ascii_dim(&a), "no document focused: the last one does not take the close");
    assert!(rig.svc.unattributed_close.get());

    rig.set_focus(Some(&a), None);
    assert!(rig.is_chinese(&a));

    rig.open.set(0);
    assert!(!rig.svc.sync_observed_openclose());
    assert!(rig.svc.is_ascii_dim(&a), "focused and seen: recorded as before");
}

#[test]
fn test_key_down_passthrough_fires_idle_hint_once_without_key_down_double_fire() {
    let _guard = LastConfigGuard(client::last_config());
    client::set_test_last_config(Some(ClientConfig { shift_toggle: true, ..ClientConfig::default() }));

    let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();

    let ctx_closed_obj = ComObject::new(MockContext::new(dim.clone()));
    let ctx_closed: ITfContext = ctx_closed_obj.to_interface();
    let svc_closed = ComObject::new(TextService::new());
    svc_closed.active.set(true);
    *svc_closed.thread_mgr.borrow_mut() = Some(ComObject::new(MockClosedThreadMgr).to_interface());
    assert!(!svc_closed.keyboard_open());
    assert_eq!(svc_closed.idle_hint.borrow().last_typing_ms(), None);

    assert_eq!(svc_closed.OnTestKeyDown(Ref::from(&ctx_closed), WPARAM(0x41), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(ctx_closed_obj.sync_read_requests.get(), 1, "!keyboard_open OnTestKeyDown must fire idle_hint once");
    assert!(svc_closed.idle_hint.borrow().last_typing_ms().is_some(), "OnTestKeyDown must stamp last_typing_ms");

    assert_eq!(svc_closed.OnKeyDown(Ref::from(&ctx_closed), WPARAM(0x41), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(ctx_closed_obj.sync_read_requests.get(), 1, "subsequent OnKeyDown must not double-fire idle_hint");

    let ctx_ascii_obj = ComObject::new(MockContext::new(dim.clone()));
    let ctx_ascii: ITfContext = ctx_ascii_obj.to_interface();
    let svc_ascii = ComObject::new(TextService::new());
    svc_ascii.active.set(true);
    svc_ascii.ascii_dims.borrow_mut().push(dim.clone());
    assert!(svc_ascii.keyboard_open());
    assert_eq!(svc_ascii.idle_hint.borrow().last_typing_ms(), None);

    assert_eq!(svc_ascii.OnTestKeyDown(Ref::from(&ctx_ascii), WPARAM(0x41), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(ctx_ascii_obj.sync_read_requests.get(), 1, "ascii_mode OnTestKeyDown must fire idle_hint once");
    assert!(svc_ascii.idle_hint.borrow().last_typing_ms().is_some(), "OnTestKeyDown must stamp last_typing_ms");

    assert_eq!(svc_ascii.OnKeyDown(Ref::from(&ctx_ascii), WPARAM(0x41), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(ctx_ascii_obj.sync_read_requests.get(), 1, "subsequent OnKeyDown must not double-fire idle_hint");

    client::set_test_last_config(Some(ClientConfig { shift_toggle: false, ..ClientConfig::default() }));
    let ctx_off_obj = ComObject::new(MockContext::new(dim.clone()));
    let ctx_off: ITfContext = ctx_off_obj.to_interface();
    let svc_off = ComObject::new(TextService::new());
    svc_off.active.set(true);
    svc_off.ascii_dims.borrow_mut().push(dim);
    assert_eq!(svc_off.OnTestKeyDown(Ref::from(&ctx_off), WPARAM(0x41), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(ctx_off_obj.sync_read_requests.get(), 0, "shift_toggle == false must not fire idle_hint");
    assert!(svc_off.idle_hint.borrow().last_typing_ms().is_some());
}
