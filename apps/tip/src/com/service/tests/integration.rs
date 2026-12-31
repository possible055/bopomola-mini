use super::mocks::{
    AsyncReadMode, CountingLangBarSink, DualCom, MockComposition, MockContext, MockContextView, MockDocMgr,
    MockInputScope, MockPollPort, MockRange, MockReadOnlyProp, cand_out, create_test_edit_hwnd,
    pump_thread_timers_until,
};
use crate::com::service::candidates::PollSession;
use crate::com::service::keyboard::pending::TimerReapOutcome;
use crate::com::service::mode::{GUID_PRESERVEDKEY_SIMPLIFIED, GUID_PRESERVEDKEY_SIMPLIFIED_UP};
use crate::com::service::{TEST_MODS, TextService, TextService_Impl};
use crate::document::doc::Comp;
use crate::document::layout_retry::CompAnchorCache;
use crate::input::cjk_spacing::LastCharKind;
use crate::input::keys::Mods;
use crate::input::privacy_gate::{ScopeVerdict, sample_context};
use crate::input::shift_tap;
use crate::link::poll::{self, RowAction};
use crate::tsf::{com_identity_key, same_com_identity};
use crate::ui::candidate as cand;
use crate::ui::candidate::layout::Rect;
use crate::ui::langbar::{LangBarButton, LearningPause};
use bopomola_protocol::ClientConfig;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use windows::Win32::Foundation::{FALSE, HWND, LPARAM, POINT, RECT, TRUE, WPARAM};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::TextServices::{
    IS_EMAIL_USERNAME, IS_PASSWORD, ITfComposition, ITfContext, ITfDocumentMgr, ITfFnConfigure, ITfFunction,
    ITfInputScope, ITfKeyEventSink_Impl, ITfLangBarItemButton, ITfLangBarItemSink, ITfRange, ITfReadOnlyProperty,
    ITfSource, ITfThreadMgrEventSink_Impl, TF_LBI_CLK_LEFT, TF_LBI_ICON, TF_LBI_STATUS, TF_LBI_TOOLTIP, TF_LC_CHANGE,
    TF_LC_DESTROY,
};
use windows::Win32::UI::WindowsAndMessaging::GUITHREADINFO;
use windows_core::{ComObject, GUID, IUnknown, Interface, Ref, Result};

#[test]
fn com_identity_compares_canonical_iunknown() {
    let a = ComObject::new(DualCom);
    let b = ComObject::new(DualCom);
    let a_fn: ITfFunction = a.to_interface();
    let a_cfg: ITfFnConfigure = a.to_interface();
    let a_u1: IUnknown = a_fn.cast().unwrap();
    let a_u2: IUnknown = a_cfg.cast().unwrap();
    let b_fn: ITfFunction = b.to_interface();
    assert_ne!(a_fn.as_raw(), a_cfg.as_raw());
    assert!(same_com_identity(&a_u1, &a_u2));
    assert!(same_com_identity(&a_fn, &a_fn.clone()));
    assert!(!same_com_identity(&a_fn, &b_fn));
}

#[test]
fn on_key_down_passthrough_updates_last_char_kind_identically_to_test_key_down() {
    let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
    let ctx: ITfContext = ComObject::new(MockContext::new(dim.clone())).to_interface();

    let svc_test = ComObject::new(TextService::new());
    let svc_key = ComObject::new(TextService::new());
    svc_test.active.set(true);
    svc_key.active.set(true);
    svc_test.add_ascii_dim(&dim);
    svc_key.add_ascii_dim(&dim);

    for (vk, expected) in [
        (0x41usize, LastCharKind::Ascii),
        (0x20, LastCharKind::Other),
        (0xBC, LastCharKind::Other),
        (0x25, LastCharKind::Unknown),
    ] {
        svc_test.last_char_kind.set(LastCharKind::Han);
        svc_key.last_char_kind.set(LastCharKind::Han);
        assert_eq!(svc_test.OnTestKeyDown(Ref::from(&ctx), WPARAM(vk), LPARAM(0)).unwrap(), FALSE);
        assert_eq!(svc_key.OnKeyDown(Ref::from(&ctx), WPARAM(vk), LPARAM(0)).unwrap(), FALSE);
        assert_eq!(svc_test.last_char_kind.get(), expected, "OnTestKeyDown vk {vk:#x}");
        assert_eq!(svc_key.last_char_kind.get(), svc_test.last_char_kind.get(), "OnKeyDown parity vk {vk:#x}");
    }

    svc_test.ascii_dims.borrow_mut().clear();
    svc_key.ascii_dims.borrow_mut().clear();
    for vk in [0x70usize, 0x21, 0x71] {
        svc_test.last_char_kind.set(LastCharKind::Han);
        svc_key.last_char_kind.set(LastCharKind::Han);
        assert_eq!(svc_test.OnTestKeyDown(Ref::from(&ctx), WPARAM(vk), LPARAM(0)).unwrap(), FALSE);
        assert_eq!(svc_key.OnKeyDown(Ref::from(&ctx), WPARAM(vk), LPARAM(0)).unwrap(), FALSE);
        assert_eq!(svc_test.last_char_kind.get(), LastCharKind::Unknown);
        assert_eq!(svc_key.last_char_kind.get(), svc_test.last_char_kind.get());
    }
    svc_test.last_char_kind.set(LastCharKind::Han);
    svc_key.last_char_kind.set(LastCharKind::Han);
    assert_eq!(svc_test.OnTestKeyDown(Ref::from(&ctx), WPARAM(0x60), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(svc_key.OnKeyDown(Ref::from(&ctx), WPARAM(0x60), LPARAM(0)).unwrap(), FALSE);
    assert_eq!(svc_test.last_char_kind.get(), LastCharKind::Ascii);
    assert_eq!(svc_key.last_char_kind.get(), LastCharKind::Ascii);

    svc_test.sel_open.set(true);
    svc_key.sel_open.set(true);
    for vk in [0x70usize, 0x21] {
        svc_test.last_char_kind.set(LastCharKind::Han);
        svc_key.last_char_kind.set(LastCharKind::Han);
        assert_eq!(svc_test.OnTestKeyDown(Ref::from(&ctx), WPARAM(vk), LPARAM(0)).unwrap(), FALSE);
        assert_eq!(svc_key.OnKeyDown(Ref::from(&ctx), WPARAM(vk), LPARAM(0)).unwrap(), FALSE);
        assert_eq!(svc_test.last_char_kind.get(), LastCharKind::Han);
        assert_eq!(svc_key.last_char_kind.get(), svc_test.last_char_kind.get());
    }
}

#[test]
fn ctrl_a_ends_the_composition_and_reaches_the_host_unless_the_window_is_open() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    const VK_A: WPARAM = WPARAM(0x41);
    let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
    let ctx_obj = ComObject::new(MockContext::new(dim));
    let ctx: ITfContext = ctx_obj.to_interface();
    let range: ITfRange = ComObject::new(MockRange { ctx: ctx.clone() }).to_interface();
    let composition: ITfComposition = ComObject::new(MockComposition { range }).to_interface();
    let svc = ComObject::new(TextService::new());
    svc.active.set(true);
    let compose = |sel_open: bool| {
        *svc.comp.borrow_mut() = Some(Comp { composition: composition.clone(), ctx: ctx.clone() });
        *svc.last_preedit.borrow_mut() = (vec![0x4F60], 1, None);
        svc.sel_open.set(sel_open);
    };
    let test_key = || svc.OnTestKeyDown(Ref::from(&ctx), VK_A, LPARAM(0)).unwrap();
    let key = || svc.OnKeyDown(Ref::from(&ctx), VK_A, LPARAM(0)).unwrap();
    let settled = || svc.comp.borrow().is_none() && svc.last_preedit.borrow().0.is_empty() && !svc.sel_open.get();
    let ctrl = Mods { ctrl: true, ..Mods::default() };

    ctx_obj.grant_sync_write.set(true);
    for mods in [ctrl, Mods { caps: true, ..ctrl }] {
        TEST_MODS.with(|m| m.set(mods));
        compose(false);
        assert_eq!(test_key(), FALSE, "the host must receive the key to select all");
        assert!(settled(), "OnTestKeyDown ends the composition");
        assert_eq!(key(), FALSE, "nothing is left to end");

        compose(false);
        assert_eq!(key(), FALSE, "a host may skip OnTestKeyDown");
        assert!(settled());

        compose(true);
        assert_eq!(test_key(), TRUE);
        assert!(svc.comp.borrow().is_some(), "with the window open OnKeyDown does the work");
        assert_eq!(key(), TRUE);
        assert!(settled());
    }

    TEST_MODS.with(|m| m.set(Mods { shift: true, ..ctrl }));
    compose(false);
    assert_eq!(test_key(), TRUE);
    assert!(svc.comp.borrow().is_some(), "Ctrl+Shift+A is not select all");

    TEST_MODS.with(|m| m.set(ctrl));
    ctx_obj.grant_sync_write.set(false);
    assert_eq!(test_key(), TRUE, "a refused session falls back to OnKeyDown");
    assert!(svc.comp.borrow().is_some());
    assert_eq!(key(), FALSE);
    assert!(settled());

    TEST_MODS.with(|m| m.set(Mods::default()));
    svc.deactivate().unwrap();
    cand::destroy();
}

#[test]
fn shift_msg_scancodes_and_key_sink_on_key_down_up_paths() {
    let l_down = 0x002A_0001isize;
    let l_up = 0xC02A_0001u32 as i32 as isize;
    let r_down = 0x0036_0001isize;
    let r_up = 0xC036_0001u32 as i32 as isize;
    assert_eq!(shift_tap::shift_side_from_msg(0x10, l_down), Some(shift_tap::ShiftSide::Left));
    assert_eq!(shift_tap::shift_side_from_msg(0x10, l_up), Some(shift_tap::ShiftSide::Left));
    assert_eq!(shift_tap::shift_side_from_msg(0x10, r_down), Some(shift_tap::ShiftSide::Right));
    assert_eq!(shift_tap::shift_side_from_msg(0x10, r_up), Some(shift_tap::ShiftSide::Right));

    let svc = ComObject::new(TextService::new());
    svc.shift_tap.borrow_mut().on_shift_down(
        shift_tap::ShiftSide::Left,
        false,
        shift_tap::ShiftEnv { left_down: true, ..Default::default() },
        1000,
    );
    assert!(!svc.observe_shift_or_interrupt_down(0x41, LPARAM(0x001E_0001)));
    assert_eq!(svc.OnKeyUp(Ref::default(), WPARAM(0x10), LPARAM(l_up)).unwrap(), FALSE);
    assert_eq!(svc.OnKeyUp(Ref::default(), WPARAM(0x41), LPARAM(0xC01E_0001u32 as i32 as isize)).unwrap(), FALSE);
    assert!(svc.observe_shift_or_interrupt_down(0x10, LPARAM(l_down)));
    assert_eq!(svc.OnKeyUp(Ref::default(), WPARAM(0x10), LPARAM(l_up)).unwrap(), FALSE);
}

#[test]
fn shift_key_down_skips_poller_bump_and_key_up_returns_false() {
    let svc = ComObject::new(TextService::new());
    svc.shift_tap.borrow_mut().on_shift_down(
        shift_tap::ShiftSide::Left,
        false,
        shift_tap::ShiftEnv { left_down: true, ..Default::default() },
        1000,
    );
    assert!(svc.idle_hint.borrow_mut().on_typing_key(true, false, 1000));
    assert!(!svc.idle_hint.borrow_mut().on_typing_key(true, false, 1050));
    <TextService_Impl as ITfKeyEventSink_Impl>::OnSetFocus(&svc, TRUE).unwrap();
    let env_up = shift_tap::ShiftEnv::default();
    assert_eq!(svc.shift_tap.borrow_mut().on_shift_up(shift_tap::ShiftSide::Left, env_up, 1060), None);
    assert!(svc.idle_hint.borrow_mut().on_typing_key(true, false, 1070), "OnSetFocus resets idle_hint");

    svc.last_char_kind.set(LastCharKind::Han);
    let l_down = 0x002A_0001isize;
    let l_up = 0xC02A_0001u32 as i32 as isize;
    svc.poller.borrow_mut().key_answered(true, false, 100);
    let req = svc.poller.borrow_mut().tick(130, Some(7), false).expect("tick armed");
    assert_eq!(svc.OnTestKeyDown(Ref::default(), WPARAM(0x10), LPARAM(l_down)).unwrap(), FALSE);
    assert_eq!(svc.OnKeyDown(Ref::default(), WPARAM(0x10), LPARAM(l_down)).unwrap(), FALSE);
    assert_eq!(svc.last_char_kind.get(), LastCharKind::Han);
    assert_eq!(svc.OnTestKeyUp(Ref::default(), WPARAM(0x10), LPARAM(l_up)).unwrap(), FALSE);
    assert_eq!(svc.OnKeyUp(Ref::default(), WPARAM(0x10), LPARAM(l_up)).unwrap(), FALSE);
    let mut port = MockPollPort { comp_id: 7, asked: Cell::new(false) };
    svc.poller.borrow_mut().session(req, &mut port);
    assert!(port.asked.get(), "Shift OnKeyDown must not invalidate pending poll generation");
}

#[test]
fn langbar_onclick_toggles_ascii_mode_and_notifies_sink() {
    let svc = ComObject::new(TextService::new());
    svc.active.set(true);
    let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
    *svc.last_focus_dim.borrow_mut() = Some(dim.clone());

    let btn = ComObject::new(LangBarButton::new(svc.clone(), false, false));
    *svc.langbar.borrow_mut() = Some(btn.clone());

    let sink_obj = ComObject::new(CountingLangBarSink { flags: RefCell::new(Vec::new()) });
    let sink_unk: IUnknown = sink_obj.to_interface::<ITfLangBarItemSink>().cast().unwrap();
    let src: ITfSource = btn.to_interface();
    // SAFETY: live COM objects.
    let cookie = unsafe { src.AdviseSink(&ITfLangBarItemSink::IID, &sink_unk) }.expect("AdviseSink");

    assert!(!svc.is_ascii_dim(&dim));
    let btn_if: ITfLangBarItemButton = btn.to_interface();
    // SAFETY: live COM object, left click.
    unsafe { btn_if.OnClick(TF_LBI_CLK_LEFT, POINT::default(), std::ptr::null()) }.expect("OnClick 1");
    assert!(svc.is_ascii_dim(&dim), "left click must switch document to English mode");
    assert_eq!(sink_obj.flags.borrow().last().copied(), Some(TF_LBI_ICON | TF_LBI_TOOLTIP | TF_LBI_STATUS));

    // SAFETY: live COM object, left click.
    unsafe { btn_if.OnClick(TF_LBI_CLK_LEFT, POINT::default(), std::ptr::null()) }.expect("OnClick 2");
    assert!(!svc.is_ascii_dim(&dim), "second left click must return document to Chinese mode");
    assert_eq!(sink_obj.flags.borrow().len(), 2);

    // SAFETY: live COM objects.
    let _ = unsafe { src.UnadviseSink(cookie) };
    btn.detach();
    *svc.langbar.borrow_mut() = None;
}

#[test]
fn a_field_that_does_not_say_what_it_takes_is_an_ordinary_one() {
    let ctx_obj = ComObject::new(MockContext::new(ComObject::new(MockDocMgr).to_interface()));
    let ctx: ITfContext = ctx_obj.to_interface();
    let range: ITfRange = ComObject::new(MockRange { ctx: ctx.clone() }).to_interface();
    let says = |code| ComObject::new(MockInputScope { code }).to_interface::<IUnknown>();
    for (answer, verdict) in [
        (ComObject::new(MockDocMgr).to_interface::<IUnknown>(), ScopeVerdict::NORMAL),
        (says(IS_EMAIL_USERNAME), ScopeVerdict::PRIVATE_ONLY),
        (says(IS_PASSWORD), ScopeVerdict::PASSWORD_OR_PIN),
    ] {
        let prop = MockReadOnlyProp { ctx: ctx.clone(), scope: answer };
        *ctx_obj.input_scope_prop.borrow_mut() = Some(ComObject::new(prop).to_interface());
        // SAFETY: a mock context and its range; the mocks ignore the edit cookie.
        assert_eq!(unsafe { sample_context(1, &ctx, Some(&range)) }, verdict);
    }
    // SAFETY: as above; the mock has no selection.
    assert_eq!(unsafe { sample_context(1, &ctx, None) }, ScopeVerdict::NORMAL, "nor does one without a caret");
    *ctx_obj.input_scope_prop.borrow_mut() = None;
}

#[test]
#[ignore = "requires a Windows desktop"]
fn desktop_password_and_pin_blocks_anchor_cache_gui_caret_layout_retry_and_async_read() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
    let ctx_obj = ComObject::new(MockContext::new(dim.clone()));
    let ctx: ITfContext = ctx_obj.to_interface();
    let range: ITfRange = ComObject::new(MockRange { ctx: ctx.clone() }).to_interface();
    let comp: ITfComposition = ComObject::new(MockComposition { range }).to_interface();
    let comp_key = com_identity_key(&comp);
    let ctx_key = com_identity_key(&ctx);

    let out = cand_out();
    let cfg = ClientConfig::default();
    let cached_rect = Rect { left: 120, top: 240, right: 136, bottom: 264 };

    let pw_scope: IUnknown =
        ComObject::new(MockInputScope { code: IS_PASSWORD }).to_interface::<ITfInputScope>().cast().unwrap();
    let pw_prop: ITfReadOnlyProperty =
        ComObject::new(MockReadOnlyProp { ctx: ctx.clone(), scope: pw_scope }).to_interface();
    let view_obj = ComObject::new(MockContextView::new(HWND::default(), None));
    *ctx_obj.view.borrow_mut() = Some(view_obj.to_interface());
    *ctx_obj.input_scope_prop.borrow_mut() = Some(pw_prop.clone());

    let mut cache = CompAnchorCache::default();
    cache.record(comp_key, ctx_key, cached_rect, 0);
    assert!(cand::capture(1, &ctx, &comp, &out, &cfg, false, &mut cache).is_none());
    assert_eq!(
        view_obj.get_text_ext_calls.get(),
        0,
        "password InputScope must block before GetTextExt / cache / GetGUIThreadInfo"
    );

    *ctx_obj.input_scope_prop.borrow_mut() = None;
    let pw_edit = create_test_edit_hwnd(true);
    let normal_edit = create_test_edit_hwnd(false);
    view_obj.wnd.set(pw_edit.0);
    assert!(cand::capture(1, &ctx, &comp, &out, &cfg, false, &mut cache).is_none());
    assert_eq!(
        view_obj.get_text_ext_calls.get(),
        0,
        "ES_PASSWORD HWND must block before GetTextExt / cache / GetGUIThreadInfo"
    );

    // SAFETY: no preconditions.
    let tid = unsafe { GetCurrentThreadId() };
    let mut gui = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        hwndCaret: pw_edit.0,
        rcCaret: RECT { left: 10, top: 20, right: 12, bottom: 38 },
        ..Default::default()
    };
    assert!(matches!(cand::gui_thread_caret_from_info(tid, &gui), cand::GuiCaret::PasswordBlocked));
    gui.hwndCaret = normal_edit.0;
    assert!(matches!(cand::gui_thread_caret_from_info(tid, &gui), cand::GuiCaret::Hit(_, h) if h == normal_edit.0));

    view_obj.wnd.set(normal_edit.0);
    let svc = ComObject::new(TextService::new());
    svc.active.set(true);
    *svc.comp.borrow_mut() = Some(Comp { composition: comp.clone(), ctx: ctx.clone() });
    svc.last_anchor.borrow_mut().record(comp_key, ctx_key, cached_rect, normal_edit.0.0 as usize);
    let show = cand::capture(1, &ctx, &comp, &out, &cfg, false, &mut svc.last_anchor.borrow_mut())
        .expect("fallback from CompAnchorCache succeeds on non-password context");
    assert!(show.needs_layout_retry);
    svc.apply_row_action(RowAction::Replace(Some(show)));
    svc.sync_layout_sink_for_comp();
    assert!(svc.layout_retry.borrow().is_some(), "LayoutRetry must be armed");

    *ctx_obj.input_scope_prop.borrow_mut() = Some(pw_prop);
    ctx_obj.async_read_mode.set(AsyncReadMode::SyncInvoke(7));
    ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();

    assert!(svc.layout_retry.borrow().is_none(), "ASYNC_READ privacy block must drop/zero LayoutRetry");
    assert!(svc.last_anchor.borrow().is_empty(), "ASYNC_READ privacy block must clear CompAnchorCache");
    assert!(
        cand::interactive_cache_empty_for_test(),
        "ASYNC_READ privacy block must immediately clear D2D candidate copy & click state before timer runs"
    );
    let due = svc.presentation.borrow_mut().take_due();
    assert!(matches!(due, Some(RowAction::Hide)), "ASYNC_READ privacy block must schedule RowAction::Hide");

    ctx_obj.grant_sync_write.set(true);
    svc.toggle_doc_english_mode(&dim, Some(&ctx));
    assert_eq!(svc.sample_learning_pause_for_menu(), LearningPause::SecureInput);

    svc.deactivate().unwrap();
    cand::destroy();
}

#[test]
#[ignore = "requires a Windows desktop"]
fn desktop_layout_sink_lifecycle_reentrancy_rollback_and_zero_leak() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let normal_edit = create_test_edit_hwnd(false);
    let out = cand_out();
    let cfg = ClientConfig::default();

    let make_env = || {
        let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
        let ctx_obj = ComObject::new(MockContext::new(dim.clone()));
        let ctx: ITfContext = ctx_obj.to_interface();
        let view_obj = ComObject::new(MockContextView::new(normal_edit.0, None));
        *ctx_obj.view.borrow_mut() = Some(view_obj.to_interface());
        let range: ITfRange = ComObject::new(MockRange { ctx: ctx.clone() }).to_interface();
        let comp: ITfComposition = ComObject::new(MockComposition { range }).to_interface();
        let svc = ComObject::new(TextService::new());
        let dropped = Rc::new(Cell::new(false));
        *svc.drop_flag.borrow_mut() = Some(dropped.clone());
        svc.active.set(true);
        (dim, ctx_obj, ctx, view_obj, comp, svc, dropped)
    };

    let arm_retry = |svc: &ComObject<TextService>, ctx: &ITfContext, comp: &ITfComposition| {
        *svc.comp.borrow_mut() = Some(Comp { composition: comp.clone(), ctx: ctx.clone() });
        let show =
            cand::capture(1, ctx, comp, &out, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("Fallback C");
        assert!(show.needs_layout_retry && show.rect.is_none());
        svc.apply_row_action(RowAction::Replace(Some(show)));
        svc.sync_layout_sink_for_comp();
        assert!(svc.layout_retry.borrow().is_some());
    };

    {
        let (dim, ctx_obj, ctx, _view, comp, svc, dropped) = make_env();
        let bg_dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
        let bg_ctx_obj = ComObject::new(MockContext::new(bg_dim.clone()));
        let bg_ctx: ITfContext = bg_ctx_obj.to_interface();

        arm_retry(&svc, &ctx, &comp);
        assert_eq!(ctx_obj.advise_count.get(), 1);
        assert_eq!(ctx_obj.sinks.borrow().len(), 1);

        svc.OnPopContext(Ref::from(&bg_ctx)).unwrap();
        svc.OnUninitDocumentMgr(Ref::from(&bg_dim)).unwrap();
        assert_eq!(ctx_obj.unadvise_count.get(), 0);
        assert!(svc.comp.borrow().is_some() && svc.layout_retry.borrow().is_some());

        svc.OnPopContext(Ref::from(&ctx)).unwrap();
        assert_eq!(ctx_obj.unadvise_count.get(), 1);
        assert!(
            ctx_obj.sinks.borrow().is_empty() && svc.comp.borrow().is_none() && svc.layout_retry.borrow().is_none()
        );

        arm_retry(&svc, &ctx, &comp);
        assert_eq!(ctx_obj.advise_count.get(), 2);
        svc.OnUninitDocumentMgr(Ref::from(&dim)).unwrap();
        assert_eq!(ctx_obj.unadvise_count.get(), 2);
        assert!(ctx_obj.sinks.borrow().is_empty() && svc.comp.borrow().is_none());

        arm_retry(&svc, &ctx, &comp);
        assert_eq!(ctx_obj.advise_count.get(), 3);
        svc.end_own_composition();
        assert_eq!(ctx_obj.unadvise_count.get(), 3);

        svc.deactivate().unwrap();
        drop(svc);
        assert!(dropped.get(), "TextService dropped with zero COM cycle");
    }

    {
        let (_dim, ctx_obj, ctx, _view, comp, svc, dropped) = make_env();

        arm_retry(&svc, &ctx, &comp);
        svc.composition_terminated(1, Ref::from(&comp)).unwrap();
        assert!(svc.layout_retry.borrow().is_none());
        pump_thread_timers_until(|| ctx_obj.unadvise_count.get() == 1, 1000);
        assert_eq!(ctx_obj.unadvise_count.get(), 1, "composition_terminated must unadvise via timer");

        arm_retry(&svc, &ctx, &comp);
        {
            let mut port = PollSession { ec: 1, svc: &svc, expected_ui_gen: svc.presentation.borrow().generation() };
            <PollSession<'_> as poll::Port>::give_up(&mut port);
        }
        assert!(svc.layout_retry.borrow().is_none());
        pump_thread_timers_until(|| ctx_obj.unadvise_count.get() == 2, 1000);
        assert_eq!(ctx_obj.unadvise_count.get(), 2, "PollSession::give_up must unadvise via timer");

        arm_retry(&svc, &ctx, &comp);
        drop(svc.comp.borrow_mut().take());
        svc.finish_pending_key_reap(svc.presentation.borrow().generation(), TimerReapOutcome::Failed);
        assert!(svc.layout_retry.borrow().is_none());
        pump_thread_timers_until(|| ctx_obj.unadvise_count.get() == 3, 1000);
        assert_eq!(ctx_obj.unadvise_count.get(), 3, "pending_key_session failure must unadvise via timer");

        arm_retry(&svc, &ctx, &comp);
        drop(svc.comp.borrow_mut().take());
        svc.poller.borrow_mut().enter_pending_key(100);
        let req = svc.poller.borrow_mut().tick_pending_key(10_000, None).unwrap();
        svc.pending_key_session(1, req, svc.presentation.borrow().generation());
        assert!(svc.layout_retry.borrow().is_none());
        pump_thread_timers_until(|| ctx_obj.unadvise_count.get() == 4, 1000);
        assert_eq!(ctx_obj.unadvise_count.get(), 4, "pending_key_session missing-context exit must unadvise via timer");

        arm_retry(&svc, &ctx, &comp);
        let other_dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
        let other_ctx: ITfContext = ComObject::new(MockContext::new(other_dim)).to_interface();
        ctx_obj.fire_layout_change(&other_ctx, TF_LC_DESTROY).unwrap();
        assert!(svc.layout_retry.borrow().is_some(), "unrelated TF_LC_DESTROY must be ignored");
        ctx_obj.fire_layout_change(&ctx, TF_LC_DESTROY).unwrap();
        assert!(svc.layout_retry.borrow().is_none());
        pump_thread_timers_until(|| ctx_obj.unadvise_count.get() == 5, 1000);
        assert_eq!(ctx_obj.unadvise_count.get(), 5, "TF_LC_DESTROY must unadvise via timer");

        arm_retry(&svc, &ctx, &comp);
        let prev_adv = ctx_obj.advise_count.get();
        let prev_unadv = ctx_obj.unadvise_count.get();
        ctx_obj.fire_layout_change(&ctx, TF_LC_DESTROY).unwrap();
        svc.sync_layout_sink_for_comp();
        assert_eq!(
            ctx_obj.unadvise_count.get(),
            prev_unadv + 1,
            "sync after TF_LC_DESTROY must unadvise destroyed sink"
        );
        assert_eq!(ctx_obj.advise_count.get(), prev_adv + 1, "sync after TF_LC_DESTROY must re-advise new sink");
        assert_eq!(ctx_obj.sinks.borrow().len(), 1);
        svc.unadvise_layout_sink();

        arm_retry(&svc, &ctx, &comp);
        let panicked = svc.guarded(|| -> Result<()> { panic!("simulated panic") });
        assert!(panicked.is_err());
        assert!(svc.layout_retry.borrow().is_none());
        let expect_unadv = ctx_obj.advise_count.get();
        pump_thread_timers_until(|| ctx_obj.unadvise_count.get() == expect_unadv, 1000);
        assert_eq!(ctx_obj.unadvise_count.get(), expect_unadv, "panic cleanup must unadvise via timer");

        svc.deactivate().unwrap();
        cand::destroy();
        drop(svc);
        assert!(dropped.get(), "TextService dropped with zero COM cycle after timer exits");
    }

    {
        let (_dim, ctx_obj, ctx, view_obj, comp, svc, dropped) = make_env();
        arm_retry(&svc, &ctx, &comp);

        ctx_obj.async_read_mode.set(AsyncReadMode::ErrFail);
        ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();
        {
            let guard = svc.layout_retry.borrow();
            let retry = guard.as_ref().expect("retry remains after 1st request Err");
            assert!(!retry.gate.in_flight(), "in_flight MUST roll back on doc::request Err");
            assert_eq!(retry.gate.attempts, 1);
        }

        let real_rect = RECT { left: 300, top: 420, right: 316, bottom: 444 };
        view_obj.rect.set(Some(real_rect));
        ctx_obj.async_read_mode.set(AsyncReadMode::SyncInvoke(9));
        ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();
        assert!(svc.layout_retry.borrow().is_none(), "LayoutRetry taken on successful ASYNC_READ");
        assert_eq!(
            svc.last_anchor.borrow().get(com_identity_key(&comp), com_identity_key(&ctx)),
            Some((Rect { left: 300, top: 420, right: 316, bottom: 444 }, normal_edit.0.0 as usize))
        );

        svc.flush_presentation();
        assert!(svc.layout_retry.borrow().is_none(), "needs_layout_retry == false must NOT re-arm LayoutRetry");
        let prev_reqs = ctx_obj.async_read_requests.get();
        ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();
        assert_eq!(ctx_obj.async_read_requests.get(), prev_reqs, "no further ASYNC_READ after retry succeeded");

        svc.deactivate().unwrap();
        assert_eq!(ctx_obj.advise_count.get(), ctx_obj.unadvise_count.get());
        assert!(ctx_obj.sinks.borrow().is_empty());
        cand::destroy();
        drop(svc);
        assert!(dropped.get(), "TextService dropped with zero COM cycle");
    }
}

#[test]
fn layout_retry_queued_reads_stale_gen_and_same_gen_poll_invalidation() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let normal_edit = create_test_edit_hwnd(false);
    let cfg = ClientConfig::default();

    let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
    let ctx_obj = ComObject::new(MockContext::new(dim));
    let ctx: ITfContext = ctx_obj.to_interface();
    let view_obj = ComObject::new(MockContextView::new(normal_edit.0, None));
    *ctx_obj.view.borrow_mut() = Some(view_obj.to_interface());
    let range: ITfRange = ComObject::new(MockRange { ctx: ctx.clone() }).to_interface();
    let comp: ITfComposition = ComObject::new(MockComposition { range }).to_interface();
    let svc = ComObject::new(TextService::new());
    svc.active.set(true);
    *svc.comp.borrow_mut() = Some(Comp { composition: comp.clone(), ctx: ctx.clone() });

    let mut out_a = cand_out();
    out_a.candidates = vec!["舊".encode_utf16().collect()];
    let mut out_b = cand_out();
    out_b.candidates = vec!["新".encode_utf16().collect()];

    let show_a = cand::capture(1, &ctx, &comp, &out_a, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("A");
    svc.apply_row_action(RowAction::Replace(Some(show_a)));
    svc.sync_layout_sink_for_comp();
    ctx_obj.async_read_mode.set(AsyncReadMode::Queue);
    ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();
    assert_eq!(ctx_obj.queued_reads.borrow().len(), 1);

    let ui_gen = svc.presentation.borrow().generation();
    let show_b = cand::capture(1, &ctx, &comp, &out_b, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("B");
    assert!(svc.schedule_poll_action(ui_gen, RowAction::Replace(Some(show_b))));
    assert!(svc.layout_retry.borrow().is_none(), "scheduling newer same-gen snapshot must clear old LayoutRetry");

    view_obj.rect.set(Some(RECT { left: 200, top: 300, right: 216, bottom: 324 }));
    assert!(ctx_obj.run_next_queued_read(11));
    match svc.presentation.borrow_mut().take_due() {
        Some(RowAction::Replace(Some(s))) => {
            assert_eq!(
                s.items,
                vec!["新".encode_utf16().collect::<Vec<u16>>()],
                "pending B must not be overwritten by stale A"
            );
        }
        _ => panic!("expected pending B to remain intact"),
    }

    svc.clear_anchor_cache();
    view_obj.rect.set(None);
    let show_a2 = cand::capture(1, &ctx, &comp, &out_a, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("A2");
    svc.apply_row_action(RowAction::Replace(Some(show_a2)));
    ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();

    let show_b2 = cand::capture(1, &ctx, &comp, &out_b, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("B2");
    svc.apply_row_action(RowAction::Replace(Some(show_b2)));
    ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();
    assert_eq!(ctx_obj.queued_reads.borrow().len(), 2);

    assert!(ctx_obj.run_next_queued_read(12));
    assert!(
        svc.layout_retry.borrow().as_ref().is_some_and(|r| r.gate.in_flight()),
        "stale read #1 must not clear #2 in_flight"
    );

    let real_rect = RECT { left: 310, top: 410, right: 326, bottom: 434 };
    view_obj.rect.set(Some(real_rect));
    assert!(ctx_obj.run_next_queued_read(13));
    assert!(svc.layout_retry.borrow().is_none(), "read #2 must take and finish LayoutRetry");
    match svc.presentation.borrow_mut().take_due() {
        Some(RowAction::Replace(Some(s))) => {
            assert_eq!(s.items, vec!["新".encode_utf16().collect::<Vec<u16>>()]);
            assert_eq!(s.rect, Some(real_rect));
            assert!(!s.needs_layout_retry);
        }
        _ => panic!("read #2 must schedule updated Show for B2"),
    }

    svc.clear_anchor_cache();
    view_obj.rect.set(None);
    let show_g1 = cand::capture(1, &ctx, &comp, &out_a, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("G1");
    svc.apply_row_action(RowAction::Replace(Some(show_g1)));
    ctx_obj.fire_layout_change(&ctx, TF_LC_CHANGE).unwrap();
    svc.invalidate_presentation();
    let show_g2 = cand::capture(1, &ctx, &comp, &out_b, &cfg, false, &mut svc.last_anchor.borrow_mut()).expect("G2");
    svc.apply_row_action(RowAction::Replace(Some(show_g2)));
    assert!(svc.layout_retry.borrow().is_some());
    assert!(ctx_obj.run_next_queued_read(14));
    assert!(svc.layout_retry.borrow().is_some(), "stale ui_gen read must NOT clear newer generation's LayoutRetry");

    let mut hl_out = cand_out();
    hl_out.active_span_utf16_start = 0;
    hl_out.active_span_utf16_len = 1;
    svc.record_last_preedit(&hl_out, false);
    let retry_plan = svc.compute_doc_edit_plan(&ctx, &hl_out);
    assert!(
        !retry_plan.set_text && retry_plan.set_attrs && !retry_plan.set_caret,
        "failed highlight must retry attrs only"
    );
    svc.record_last_preedit(&hl_out, true);
    let steady_plan = svc.compute_doc_edit_plan(&ctx, &hl_out);
    assert!(!steady_plan.set_text && !steady_plan.set_attrs && !steady_plan.set_caret, "applied highlight skips attrs");

    svc.deactivate().unwrap();
    cand::destroy();
}

#[test]
fn on_preserved_key_handles_null_unknown_up_and_inactive() {
    let svc = ComObject::new(TextService::new());
    svc.simplified_hotkey_held.set(Some(1234));
    assert_eq!(svc.OnPreservedKey(Ref::default(), std::ptr::null()).unwrap(), FALSE);
    assert_eq!(svc.simplified_hotkey_held.get(), Some(1234), "null GUID leaves held state untouched");

    let other = GUID::from_u128(0x1111_2222_3333_4444_5555_6666_7777_8888);
    assert_eq!(svc.OnPreservedKey(Ref::default(), &other).unwrap(), FALSE);
    assert_eq!(svc.simplified_hotkey_held.get(), Some(1234), "unknown GUID leaves held state untouched");

    assert_eq!(svc.OnPreservedKey(Ref::default(), &GUID_PRESERVEDKEY_SIMPLIFIED_UP).unwrap(), FALSE);
    assert_eq!(svc.simplified_hotkey_held.get(), None, "UP preserved key clears held latch without eating");

    svc.simplified_hotkey_held.set(Some(5678));
    assert_eq!(svc.OnPreservedKey(Ref::default(), &GUID_PRESERVEDKEY_SIMPLIFIED).unwrap(), FALSE);
    assert_eq!(svc.simplified_hotkey_held.get(), None, "inactive service clears held latch and does not eat");
}
