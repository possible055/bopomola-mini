use super::layout::{HitTarget, MAX_FRAME_DIM, Mode};
use super::render::{candidate_label, visible_bounds};
use super::window::STATE;
use super::*;
use crate::ui::gfx::Frame;
use std::cell::RefCell;
use std::sync::PoisonError;
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
#[cfg(target_pointer_width = "64")]
use windows::Win32::UI::WindowsAndMessaging::{
    GCL_CBWNDEXTRA, GWLP_USERDATA, GetClassLongPtrW, GetWindowLongPtrW, SendMessageW, SetWindowLongPtrW,
    WINDOW_LONG_PTR_INDEX,
};
#[cfg(target_pointer_width = "32")]
use windows::Win32::UI::WindowsAndMessaging::{
    GCL_CBWNDEXTRA, GWLP_USERDATA, GetClassLongW, GetWindowLongW, SendMessageW, SetWindowLongW, WINDOW_LONG_PTR_INDEX,
};
use windows::Win32::UI::WindowsAndMessaging::{WM_CANCELMODE, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEWHEEL};

#[cfg(target_pointer_width = "64")]
unsafe fn window_userdata_and_extra(hwnd: HWND) -> (isize, usize) {
    // SAFETY: the caller passes a live window; both calls only read.
    unsafe { (GetWindowLongPtrW(hwnd, GWLP_USERDATA), GetClassLongPtrW(hwnd, GCL_CBWNDEXTRA)) }
}

#[cfg(target_pointer_width = "32")]
unsafe fn window_userdata_and_extra(hwnd: HWND) -> (isize, usize) {
    // SAFETY: the caller passes a live window; both calls only read.
    unsafe { (GetWindowLongW(hwnd, GWLP_USERDATA) as isize, GetClassLongW(hwnd, GCL_CBWNDEXTRA) as usize) }
}

#[cfg(target_pointer_width = "64")]
unsafe fn set_window_long_ptr(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX, new_val: isize) -> isize {
    // SAFETY: the caller passes a live window and a value valid for `index`.
    unsafe { SetWindowLongPtrW(hwnd, index, new_val) }
}

#[cfg(target_pointer_width = "32")]
unsafe fn set_window_long_ptr(hwnd: HWND, index: WINDOW_LONG_PTR_INDEX, new_val: isize) -> isize {
    // SAFETY: the caller passes a live window and a value valid for `index`.
    unsafe { SetWindowLongW(hwnd, index, new_val as i32) as isize }
}

fn make_lparam(x: i16, y: i16) -> LPARAM {
    let low = (x as u16) as usize;
    let high = ((y as u16) as usize) << 16;
    LPARAM((low | high) as isize)
}

fn make_wheel_wparam(delta: i16) -> WPARAM {
    WPARAM(((delta as u16) as usize) << 16)
}

fn sample_show(mode: Mode, count: usize, total: u32) -> Show {
    let items: Vec<Vec<u16>> = (0..count).map(|i| format!("字{i}").encode_utf16().collect()).collect();
    Show {
        rect: Some(RECT { left: 100, top: 100, right: 160, bottom: 124 }),
        owner: HWND::default(),
        doc_mgr: None,
        items,
        selected: Some(0),
        mode,
        columns: match mode {
            Mode::VerticalCandExpand => 3,
            Mode::HorizontalCandExpand => 9,
            _ => 0,
        },
        letters: false,
        candidate_first: 0,
        candidate_total: total,
        key_scheme: 1,
        candidate_size: 0,
        show_settings: false,
        needs_layout_retry: false,
        anchor_span: None,
    }
}

#[test]
fn a_row_has_nine_labels_of_the_keys_that_pick() {
    for (letters, labels) in [(false, "123456789"), (true, "ASDFGHJKL")] {
        for (idx, label) in labels.encode_utf16().enumerate() {
            assert_eq!(candidate_label(idx, letters), Some([label]));
        }
        for idx in (9..=30).chain([usize::MAX]) {
            assert_eq!(candidate_label(idx, letters), None, "idx {idx}");
        }
    }
}

#[test]
fn visible_bounds_caps_rows_and_clamps_selection() {
    assert_eq!(visible_bounds(0, 0), None);
    assert_eq!(visible_bounds(5, 2), Some((5, 2)));
    assert_eq!(visible_bounds(5, 10), Some((5, 4)));
    assert_eq!(visible_bounds(27, 15), Some((9, 8)));
}

/// W8-07 / §3.1: `Frame::new` strictly enforces `1..=8192` px.
#[test]
fn frame_cap_enforces_8192_px_limit() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(Frame::new(0, 10).is_none());
    assert!(Frame::new(10, 0).is_none());
    assert!(Frame::new(-1, 10).is_none());
    assert!(Frame::new(MAX_FRAME_DIM + 1, 10).is_none());
    assert!(Frame::new(10, MAX_FRAME_DIM + 1).is_none());
    assert!(Frame::new(16, 16).is_some());
}

/// A shown window placed above the text (the text sits at the bottom of the work area) is updated in place.
#[test]
#[ignore = "requires a Windows desktop"]
fn desktop_update_of_shown_window_above_text_does_not_park_it_below() {
    use windows::Win32::UI::WindowsAndMessaging::{
        CallWindowProcW, GWLP_WNDPROC, GetWindowRect, SWP_NOMOVE, WINDOWPOS, WM_WINDOWPOSCHANGING, WNDPROC,
    };
    thread_local! {
        static MOVES: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
        static ORIGINAL: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    }
    unsafe extern "system" fn spy(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        if msg == WM_WINDOWPOSCHANGING {
            // SAFETY: `WM_WINDOWPOSCHANGING` carries a valid `WINDOWPOS`.
            let wp = unsafe { &*(l.0 as *const WINDOWPOS) };
            if (wp.flags & SWP_NOMOVE).0 == 0 {
                MOVES.with(|m| m.borrow_mut().push(wp.y));
            }
        }
        // SAFETY: the procedure this test replaced, called with the same arguments.
        unsafe {
            let original: WNDPROC = std::mem::transmute(ORIGINAL.with(|o| o.get()));
            CallWindowProcW(original, hwnd, msg, w, l)
        }
    }
    struct DestroyGuard;
    impl Drop for DestroyGuard {
        fn drop(&mut self) {
            destroy();
        }
    }
    struct SubclassGuard {
        hwnd: HWND,
        orig: isize,
    }
    impl Drop for SubclassGuard {
        fn drop(&mut self) {
            // SAFETY: restoring the thread's candidate window procedure saved when this guard was created.
            unsafe {
                let _ = set_window_long_ptr(self.hwnd, GWLP_WNDPROC, self.orig);
            }
            ORIGINAL.with(|o| o.set(0));
        }
    }

    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    destroy();
    let _destroy = DestroyGuard;
    let _dpi = DpiScope::enter();
    // SAFETY: plain monitor queries in the same Per-Monitor v2 DPI scope as `show_inner`.
    let work = unsafe {
        let mon = MonitorFromRect(&RECT { left: 100, top: 100, right: 101, bottom: 101 }, MONITOR_DEFAULTTONEAREST);
        let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        assert!(GetMonitorInfoW(mon, &mut mi).as_bool());
        mi.rcWork
    };
    let text = RECT { left: work.left + 100, top: work.bottom - 30, right: work.left + 160, bottom: work.bottom - 6 };
    let show = || {
        let mut v = sample_show(Mode::VerticalCand, 9, 9);
        v.rect = Some(text);
        v
    };
    assert!(show_with_action(&show(), None));
    let (hwnd, shown) = window_for_test().expect("candidate window created");
    assert!(shown);
    let mut initial_rect = RECT::default();
    // SAFETY: querying the candidate window's rect in PMv2 coordinates.
    assert!(unsafe { GetWindowRect(hwnd, &mut initial_rect) }.is_ok());
    assert!(
        initial_rect.bottom <= text.top,
        "initial window should open above text: win={initial_rect:?} text={text:?}"
    );

    MOVES.with(|m| m.borrow_mut().clear());
    // SAFETY: subclassing this thread's window for the update only; `SubclassGuard` restores it on exit or unwind.
    let orig = unsafe {
        let f: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT = spy;
        set_window_long_ptr(hwnd, GWLP_WNDPROC, f as usize as isize)
    };
    assert_ne!(orig, 0, "subclassing candidate window failed");
    ORIGINAL.with(|o| o.set(orig));
    let updated = {
        let _sub = SubclassGuard { hwnd, orig };
        show_with_action(&show(), None)
    };
    let mut after_rect = RECT::default();
    // SAFETY: querying the candidate window's rect after the update.
    assert!(unsafe { GetWindowRect(hwnd, &mut after_rect) }.is_ok());
    let still_shown = window_for_test().is_some_and(|(h, s)| h == hwnd && s);
    assert!(updated && still_shown, "the update redrew the same, still shown window");
    assert!(after_rect.bottom <= text.top, "updated window should remain above text: win={after_rect:?} text={text:?}");
    let moves = MOVES.with(|m| m.take());
    assert!(moves.iter().all(|&y| y < text.top), "window parked below the text during the update: {moves:?}");

    // One pixel short of nine rows below the text, so only a shorter window fits there.
    let bottom = work.bottom - (after_rect.bottom - after_rect.top) + 1;
    let text = RECT { top: bottom - 24, bottom, ..text };
    let is_above = |rows: usize| {
        let mut v = sample_show(Mode::VerticalCand, rows, rows as u32);
        v.rect = Some(text);
        assert!(show_with_action(&v, None));
        let mut win = RECT::default();
        // SAFETY: querying the candidate window's rect after it was presented.
        assert!(unsafe { GetWindowRect(hwnd, &mut win) }.is_ok());
        win.bottom <= text.top
    };
    assert!(is_above(9));
    assert!(is_above(2), "a shorter row moved to the other side of the text");
    hide();
    assert!(is_above(2), "hiding the row forgot the composition's side");
    forget_side();
    assert!(!is_above(2), "a new composition kept the previous one's side");
}

/// W8-02 / §3.1: verifies `GWLP_USERDATA == 0`, `GCL_CBWNDEXTRA == 0`, unpaired/hidden/cross-page
/// `WM_LBUTTONUP` is ignored, paired click fires once, and spoofed `WM_MOUSEWHEEL` (`32760`, `i16::MIN`)
/// fires at most 1 `CandAction::Page` per message.
#[test]
#[ignore = "requires a Windows desktop"]
fn desktop_wnd_proc_security_invariants_click_pairing_and_wheel_cap() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let log: Rc<RefCell<Vec<CandAction>>> = Rc::new(RefCell::new(Vec::new()));
    let log_cb = log.clone();
    let cb: ActionCb = Rc::new(move |act| log_cb.borrow_mut().push(act));

    show_with_action(&sample_show(Mode::VerticalCand, 9, 30), Some(cb.clone()));
    let (hwnd, shown) = window_for_test().expect("candidate window created");
    assert!(shown);

    // SAFETY: querying our own thread's window attributes (W8-02).
    unsafe {
        let (userdata, cbwndextra) = window_userdata_and_extra(hwnd);
        assert_eq!(userdata, 0, "GWLP_USERDATA must always be 0");
        assert_eq!(cbwndextra, 0, "GCL_CBWNDEXTRA must always be 0");
    }

    let (p0, p1) = STATE.with(|s| {
        let g = s.borrow();
        let st = g.as_ref().unwrap();
        let r0 = st.regions.iter().find(|r| r.target == HitTarget::Item(0)).unwrap().rect;
        let r1 = st.regions.iter().find(|r| r.target == HitTarget::Item(1)).unwrap().rect;
        (((r0.left + 2) as i16, (r0.top + 2) as i16), ((r1.left + 2) as i16, (r1.top + 2) as i16))
    });

    // SAFETY: synchronously dispatching mouse/wheel messages to our own thread's window.
    unsafe {
        let _ = SendMessageW(hwnd, WM_LBUTTONUP, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        assert!(log.borrow().is_empty(), "unpaired WM_LBUTTONUP must not fire");

        let _ = SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        let _ = SendMessageW(hwnd, WM_LBUTTONUP, Some(WPARAM(0)), Some(make_lparam(p1.0, p1.1)));
        assert!(log.borrow().is_empty(), "mismatched DOWN/UP must not fire");

        let _ = SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        let _ = SendMessageW(hwnd, WM_CANCELMODE, Some(WPARAM(0)), Some(LPARAM(0)));
        let _ = SendMessageW(hwnd, WM_LBUTTONUP, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        assert!(log.borrow().is_empty(), "WM_CANCELMODE must clear pressed target");

        let _ = SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        show_with_action(&sample_show(Mode::VerticalCand, 9, 30), Some(cb.clone()));
        let _ = SendMessageW(hwnd, WM_LBUTTONUP, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        assert!(log.borrow().is_empty(), "page update must clear pressed target");

        let _ = SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        let _ = SendMessageW(hwnd, WM_LBUTTONUP, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        assert_eq!(&*log.borrow(), &[CandAction::Pick(0)]);
        log.borrow_mut().clear();

        let _ = SendMessageW(hwnd, WM_MOUSEWHEEL, Some(make_wheel_wparam(32760)), Some(LPARAM(0)));
        assert_eq!(&*log.borrow(), &[CandAction::Page(-1)], "delta=32760 emits at most 1 page");
        log.borrow_mut().clear();
        let _ = SendMessageW(hwnd, WM_MOUSEWHEEL, Some(make_wheel_wparam(i16::MIN)), Some(LPARAM(0)));
        assert_eq!(&*log.borrow(), &[CandAction::Page(1)], "delta=i16::MIN emits at most 1 page without overflow");
        log.borrow_mut().clear();

        hide();
        let _ = SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        let _ = SendMessageW(hwnd, WM_LBUTTONUP, Some(WPARAM(0)), Some(make_lparam(p0.0, p0.1)));
        let _ = SendMessageW(hwnd, WM_MOUSEWHEEL, Some(make_wheel_wparam(-120)), Some(LPARAM(0)));
        assert!(log.borrow().is_empty(), "hidden window must ignore clicks and wheel");
    }
    destroy();
}
