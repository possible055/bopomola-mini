//! R2 behaviour tests (docs/spec/windows-tip.md §3.13):
//! - `guard::com` / `guard::com_with` install the silent panic hook, return bare `E_FAIL`, and attach no `IErrorInfo`.
//! - Candidate and mode-hint popup windows never expose user text in window titles, and retained `ITfCandidateListUIElement`
//!   COM references clear synchronously on `hide`, `hide_later`, `destroy`, and caught panic.
use crate::guard;
use crate::ui::candidate::layout::Mode;
use crate::ui::candidate::{self as cand, uielem};
use crate::ui::{keypad, modehint};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::rc::Rc;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, FALSE, HWND, RECT};
use windows::Win32::UI::Input::KeyboardAndMouse::GetActiveWindow;
use windows::Win32::UI::TextServices::{
    IEnumTfUIElements, ITfCandidateListUIElement, ITfUIElement, ITfUIElementMgr, ITfUIElementMgr_Impl,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DestroyWindow, GWL_STYLE, GetWindowLongW, GetWindowTextLengthW, GetWindowTextW, IsWindow, WS_VISIBLE,
};
use windows_core::{BOOL, ComObject, Error, Interface, Ref, Result, implement};

const MARKER: &str = "R2MARKER7F3A9C";

#[link(name = "oleaut32")]
unsafe extern "system" {
    fn GetErrorInfo(reserved: u32, info: *mut *mut c_void) -> i32;
}

#[implement(ITfUIElementMgr)]
struct R2MockMgr {
    next_id: Cell<u32>,
    retained: RefCell<Option<ITfCandidateListUIElement>>,
}

impl R2MockMgr {
    fn new() -> ComObject<Self> {
        Self { next_id: Cell::new(1), retained: RefCell::new(None) }.into()
    }
}

impl ITfUIElementMgr_Impl for R2MockMgr_Impl {
    fn BeginUIElement(
        &self,
        pelement: Ref<'_, ITfUIElement>,
        pbshow: *mut BOOL,
        pdwuielementid: *mut u32,
    ) -> Result<()> {
        let id = self.next_id.get();
        self.next_id.set(id + 1);
        let cand: ITfCandidateListUIElement = pelement.ok()?.cast()?;
        *self.retained.borrow_mut() = Some(cand);
        // SAFETY: valid test out pointers.
        unsafe {
            *pbshow = FALSE;
            *pdwuielementid = id;
        }
        Ok(())
    }
    fn UpdateUIElement(&self, _dwuielementid: u32) -> Result<()> {
        Ok(())
    }
    fn EndUIElement(&self, _dwuielementid: u32) -> Result<()> {
        Ok(())
    }
    fn GetUIElement(&self, _dwuielementid: u32) -> Result<ITfUIElement> {
        Err(Error::from_hresult(E_NOTIMPL))
    }
    fn EnumUIElements(&self) -> Result<IEnumTfUIElements> {
        Err(Error::from_hresult(E_NOTIMPL))
    }
}

/// The WS_VISIBLE bit of the window's style.
unsafe fn style_visible(hwnd: HWND) -> bool {
    // SAFETY: the caller passes a window of this thread.
    (unsafe { GetWindowLongW(hwnd, GWL_STYLE) } as u32) & WS_VISIBLE.0 != 0
}

#[test]
fn r2_guard_catches_panic_silently_as_bare_e_fail_without_error_info() {
    let r: Result<()> = guard::com(|| -> Result<()> { panic!("{MARKER}") });
    let e = r.expect_err("a panic inside guard::com must come back as an error, not unwind");
    assert_eq!(e.code(), E_FAIL, "failure must be bare E_FAIL");
    let mut info: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid out pointer.
    let hr = unsafe { GetErrorInfo(0, &mut info) };
    assert!(hr == 1 && info.is_null(), "GetErrorInfo must be S_FALSE with no thread error object");

    let cleaned = Cell::new(false);
    let r2: Result<()> = guard::com_with(|| -> Result<()> { panic!("{MARKER}") }, || cleaned.set(true));
    assert_eq!(r2.expect_err("guard::com_with catches panic").code(), E_FAIL);
    assert!(cleaned.get(), "guard::com_with must run cleanup on panic");
    let mut info2: *mut c_void = std::ptr::null_mut();
    // SAFETY: valid out pointer.
    let hr2 = unsafe { GetErrorInfo(0, &mut info2) };
    assert!(hr2 == 1 && info2.is_null(), "GetErrorInfo remains S_FALSE after com_with panic");
}

#[test]
#[ignore = "requires a Windows desktop"]
fn desktop_r2_popups_and_uielem_keep_empty_title_and_zero_on_clear_and_panic() {
    let _g = crate::GDI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let marker: Vec<u16> = MARKER.encode_utf16().collect();
    let rect = RECT { left: 100, top: 100, right: 160, bottom: 124 };

    // 1. Candidate & prediction popup windows always keep an empty title and hide cleanly.
    for (mode, selected, cols) in [
        (Mode::VerticalCand, Some(0), 0u8),
        (Mode::VerticalCandExpand, Some(0), 3),
        (Mode::HorizontalCand, Some(0), 0),
        (Mode::HorizontalCandExpand, Some(0), 9),
        (Mode::VerticalPred, None, 0),
        (Mode::VerticalPred, Some(0), 0),
        (Mode::HorizontalPred, None, 0),
    ] {
        cand::show(cand::Show {
            rect: Some(rect),
            owner: HWND::default(),
            doc_mgr: None,
            items: vec![marker.clone(), marker.clone()],
            selected,
            mode,
            columns: cols,
            candidate_first: 0,
            candidate_total: 20,
            letters: false,
            key_scheme: 1,
            candidate_size: 0,
            show_settings: false,
            needs_layout_retry: false,
            anchor_span: None,
        });
        let (hwnd, shown) = cand::window_for_test().expect("candidate window created");
        // SAFETY: plain queries on a window of this thread.
        let (visible, title_len, title) = unsafe {
            let mut buf = [0u16; 16];
            (style_visible(hwnd), GetWindowTextLengthW(hwnd), GetWindowTextW(hwnd, &mut buf))
        };
        assert!(shown && visible && title_len == 0 && title == 0, "candidate window visible with empty title");
        cand::hold();
        // SAFETY: plain query on a window of this thread.
        assert!(!unsafe { style_visible(hwnd) }, "the open keypad takes the place of the candidates");
        cand::release();
        // SAFETY: as above.
        assert!(unsafe { style_visible(hwnd) }, "the candidates return when the keypad closes");
        cand::hold();
        assert!(keypad::show(None, Rc::new(|_| {})));
        // SAFETY: a window of this thread, destroyed as its owner would.
        unsafe { DestroyWindow(keypad::window_for_test().unwrap()) }.unwrap();
        // SAFETY: as above.
        assert!(!keypad::is_open() && unsafe { style_visible(hwnd) }, "and when the app takes the keypad with it");
        cand::hide();
        // SAFETY: plain query on a window of this thread.
        assert!(!unsafe { style_visible(hwnd) }, "candidate window hidden after hide");
    }

    // 2. Mode-hint popup window keeps an empty title and marks attempted() for DllCanUnloadNow.
    modehint::show(modehint::HintTarget { rect, owner: HWND::default() }, true);
    assert!(modehint::attempted(), "modehint::attempted() protects DllCanUnloadNow");
    let (mhwnd, mshown) = modehint::window_for_test().expect("modehint window created");
    // SAFETY: plain queries on a window of this thread.
    let (mvisible, mtitle_len, mtitle) = unsafe {
        let mut buf = [0u16; 16];
        (style_visible(mhwnd), GetWindowTextLengthW(mhwnd), GetWindowTextW(mhwnd, &mut buf))
    };
    assert!(mshown && mvisible && mtitle_len == 0 && mtitle == 0, "modehint visible with empty title");
    modehint::show(modehint::HintTarget { rect, owner: HWND::default() }, false);
    modehint::destroy();

    // The symbol keypad keeps an empty title, never takes the keyboard and leaves no window behind.
    assert!(keypad::show(None, Rc::new(|_| {})));
    let khwnd = keypad::window_for_test().expect("keypad window created");
    // SAFETY: plain queries on a window of this thread.
    let (kvisible, ktitle_len, kactive) =
        unsafe { (style_visible(khwnd), GetWindowTextLengthW(khwnd), GetActiveWindow() == khwnd) };
    assert!(kvisible && ktitle_len == 0 && !kactive, "keypad visible with empty title and not active");
    keypad::close();
    // SAFETY: plain query.
    assert!(!unsafe { IsWindow(Some(khwnd)) }.as_bool(), "keypad window gone after close");

    // 3. Retained ITfCandidateListUIElement COM ref clears synchronously on hide, hide_later, destroy, and panic.
    let mgr_obj = R2MockMgr::new();
    let mgr: ITfUIElementMgr = mgr_obj.to_interface();
    let make_show = |with_rect: Option<RECT>, needs_layout_retry: bool| cand::Show {
        rect: with_rect,
        owner: HWND::default(),
        doc_mgr: None,
        items: vec![marker.clone(), marker.clone()],
        selected: Some(0),
        mode: Mode::VerticalCand,
        columns: 0,
        candidate_first: 0,
        candidate_total: 20,
        letters: false,
        key_scheme: 1,
        candidate_size: 0,
        show_settings: false,
        needs_layout_retry,
        anchor_span: needs_layout_retry.then_some((0, 1)),
    };
    let assert_cleared = |what: &str| {
        let retained = mgr_obj.retained.borrow();
        let c = retained.as_ref().expect("retained COM ref");
        // SAFETY: querying retained COM ref after clear path.
        unsafe {
            let ui: ITfUIElement = c.cast().unwrap();
            let desc = ui.GetDescription().unwrap().to_string();
            assert!(!desc.contains(MARKER), "{what}: GetDescription must never contain candidate text");
            assert_eq!(c.GetCount().unwrap(), 0, "{what}: GetCount must be 0 after clear");
            assert_eq!(
                c.GetString(0).unwrap_err().code(),
                E_INVALIDARG,
                "{what}: GetString(0) must be E_INVALIDARG after clear"
            );
        }
    };

    assert!(cand::present_ui(Some(&mgr), make_show(Some(rect), false), None).is_none());
    assert!(uielem::active_element_for_test().is_some());
    cand::hide();
    assert_cleared("hide");

    assert!(cand::present_ui(Some(&mgr), make_show(Some(rect), false), None).is_none());
    cand::hide_later();
    assert_cleared("hide_later");
    cand::hide();

    assert!(cand::present_ui(Some(&mgr), make_show(Some(rect), false), None).is_none());
    cand::destroy();
    assert_cleared("destroy");

    assert!(cand::present_ui(Some(&mgr), make_show(Some(rect), false), None).is_none());
    let r: Result<()> = guard::com_with(|| -> Result<()> { panic!("{MARKER}") }, cand::hide);
    assert!(r.is_err());
    assert_cleared("panic");

    // 4. present_ui retry contract: HostDraws drops Show immediately; DrawD2D returns Some(Show).
    let (retry, endpoint) = cand::present_with_result(Some(&mgr), make_show(Some(rect), true), None);
    assert!(retry.is_none());
    assert_eq!(endpoint, Some(cand::Presented::Tsf));
    cand::hide();

    let (retry, endpoint) = cand::present_with_result(None, make_show(Some(rect), true), None);
    assert_eq!(endpoint, Some(cand::Presented::D2d));
    let returned = retry.expect("DrawD2D && needs_layout_retry returns Some(Show)");
    assert!(returned.needs_layout_retry);
    assert_eq!(returned.anchor_span, Some((0, 1)));
    drop(returned);
    cand::hide();

    let (retry, endpoint) = cand::present_with_result(None, make_show(None, true), None);
    assert_eq!(endpoint, None);
    let returned_none = retry.expect("Fallback C DrawD2D returns Some(Show)");
    let r2: Result<()> = guard::com_with(
        || -> Result<()> {
            let _held = returned_none;
            panic!("{MARKER}");
        },
        cand::hide,
    );
    assert!(r2.is_err());
    cand::destroy();
}
