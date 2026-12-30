use super::layout::Mode;
use super::uielem::{
    CandUIElement, DESCRIPTION, Decision, TF_INVALID_UIELEMENTID, clear_cache_now, end_active, has_active,
    schedule_hide_later, update_or_begin,
};
use super::{Show, hide_later, present_ui};
use crate::guids::UI_ELEMENT_CAND;
use std::cell::{Cell, RefCell};
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, FALSE, HWND, S_OK};
use windows::Win32::UI::TextServices::{
    IEnumTfUIElements, ITfCandidateListUIElement, ITfUIElement, ITfUIElementMgr, ITfUIElementMgr_Impl,
};
use windows::Win32::UI::WindowsAndMessaging::{DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, WM_TIMER};
use windows::core::BOOL;
use windows_core::{ComObject, Error, Interface, Ref, Result, implement};

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// W8-03 / §3.1: COM FFI negative and bounds tests on `ITfCandidateListUIElement` via raw vtable.
#[test]
fn com_negative_and_bounds_checks() {
    let items: Vec<Vec<u16>> = (0..27).map(|i| w(&format!("候選{i}"))).collect();
    let obj = CandUIElement::new_with(&items, 10, 3, None);
    let iface: ITfCandidateListUIElement = obj.to_interface();
    let ui: ITfUIElement = iface.clone().into();
    // SAFETY: exercising raw COM vtable methods on our own live COM object.
    unsafe {
        assert_eq!(ui.GetGUID().unwrap(), UI_ELEMENT_CAND);
        assert_eq!(ui.GetDescription().unwrap().to_string(), DESCRIPTION);
        assert!(ui.IsShown().unwrap().as_bool());
        assert_eq!(iface.GetCount().unwrap(), 27);
        assert_eq!(iface.GetSelection().unwrap(), 10);
        assert_eq!(iface.GetCurrentPage().unwrap(), 1);
        assert_eq!(iface.GetDocumentMgr().unwrap_err().code(), E_FAIL);
        assert_eq!(iface.GetString(0).unwrap().to_string(), "候選0");
        assert_eq!(iface.GetString(u32::MAX).unwrap_err().code(), E_INVALIDARG);
        assert_eq!(iface.GetString(27).unwrap_err().code(), E_INVALIDARG);

        let vtbl = Interface::vtable(&iface);
        let raw = Interface::as_raw(&iface);

        assert_eq!((vtbl.GetPageIndex)(raw, std::ptr::null_mut(), 0, std::ptr::null_mut()), E_POINTER);

        let mut cnt = 99u32;
        assert_eq!((vtbl.GetPageIndex)(raw, std::ptr::null_mut(), 0, &mut cnt), S_OK);
        assert_eq!(cnt, 3);

        let mut buf = [0xDEAD_BEEFu32; 4];
        cnt = 0;
        assert_eq!((vtbl.GetPageIndex)(raw, buf.as_mut_ptr(), 0, &mut cnt), E_INVALIDARG);
        assert_eq!(cnt, 3);
        assert_eq!(buf[0], 0xDEAD_BEEF);

        assert_eq!((vtbl.GetPageIndex)(raw, buf.as_mut_ptr(), u32::MAX, &mut cnt), S_OK);
        assert_eq!(cnt, 3);
        assert_eq!(&buf[..3], &[0, 9, 18]);
        assert_eq!(buf[3], 0xDEAD_BEEF, "canary slot past page_cnt must never be written");

        assert_eq!((vtbl.SetPageIndex)(raw, std::ptr::null(), u32::MAX), E_NOTIMPL);

        obj.clear_cache();
        assert_eq!(iface.GetCount().unwrap(), 0);
        assert_eq!(iface.GetString(0).unwrap_err().code(), E_INVALIDARG);
        assert_eq!(iface.GetSelection().unwrap_err().code(), E_FAIL);
        assert_eq!(iface.GetCurrentPage().unwrap_err().code(), E_FAIL);
        assert!(!ui.IsShown().unwrap().as_bool());
    }
}

#[derive(Clone, Copy)]
enum MockBehavior {
    FailBegin,
    LeaveBShowUnchanged,
    InvalidId,
    HostDrawsAndReenter,
    HidesInsideBegin,
    HidesAndFailsBegin,
    HidesInsideUpdate,
}

#[implement(ITfUIElementMgr)]
struct MockMgr {
    behavior: Cell<MockBehavior>,
    next_id: Cell<u32>,
    begin_calls: Cell<u32>,
    update_calls: Cell<u32>,
    end_calls: RefCell<Vec<u32>>,
    reentered_count: Cell<u32>,
    retained: RefCell<Option<ITfCandidateListUIElement>>,
}

impl MockMgr {
    fn new(behavior: MockBehavior) -> ComObject<Self> {
        Self {
            behavior: Cell::new(behavior),
            next_id: Cell::new(100),
            begin_calls: Cell::new(0),
            update_calls: Cell::new(0),
            end_calls: RefCell::new(Vec::new()),
            reentered_count: Cell::new(0),
            retained: RefCell::new(None),
        }
        .into()
    }
}

impl ITfUIElementMgr_Impl for MockMgr_Impl {
    fn BeginUIElement(
        &self,
        pelement: Ref<'_, ITfUIElement>,
        pbshow: *mut BOOL,
        pdwuielementid: *mut u32,
    ) -> Result<()> {
        self.begin_calls.set(self.begin_calls.get() + 1);
        match self.behavior.get() {
            MockBehavior::FailBegin => Err(Error::from_hresult(E_FAIL)),
            MockBehavior::LeaveBShowUnchanged => {
                let id = self.next_id.get();
                self.next_id.set(id + 1);
                if let Ok(elem) = pelement.ok()
                    && let Ok(cand) = elem.cast::<ITfCandidateListUIElement>()
                {
                    *self.retained.borrow_mut() = Some(cand);
                }
                // SAFETY: valid test out pointer.
                unsafe { *pdwuielementid = id };
                Ok(())
            }
            MockBehavior::InvalidId => {
                // SAFETY: valid test out pointer.
                unsafe {
                    *pbshow = FALSE;
                    *pdwuielementid = TF_INVALID_UIELEMENTID;
                }
                Ok(())
            }
            MockBehavior::HidesAndFailsBegin => {
                hide_later();
                *self.retained.borrow_mut() = Some(pelement.ok()?.cast()?);
                Err(Error::from_hresult(E_FAIL))
            }
            MockBehavior::HidesInsideBegin | MockBehavior::HidesInsideUpdate => {
                let id = self.next_id.get();
                self.next_id.set(id + 1);
                if matches!(self.behavior.get(), MockBehavior::HidesInsideBegin) {
                    hide_later();
                }
                *self.retained.borrow_mut() = Some(pelement.ok()?.cast()?);
                // SAFETY: valid test out pointers.
                unsafe {
                    *pbshow = FALSE;
                    *pdwuielementid = id;
                }
                Ok(())
            }
            MockBehavior::HostDrawsAndReenter => {
                let id = self.next_id.get();
                self.next_id.set(id + 1);
                let elem = pelement.ok()?;
                let cand: ITfCandidateListUIElement = elem.cast()?;
                // SAFETY: live COM object, exercising synchronous ITfUIElementSink re-entrancy.
                unsafe {
                    let cnt = cand.GetCount()?;
                    assert!(cnt > 0);
                    let s0 = cand.GetString(0)?;
                    assert!(!s0.is_empty());
                    let mut pcnt = 0u32;
                    let mut pbuf = [0u32; 5];
                    let vtbl = Interface::vtable(&cand);
                    let raw = Interface::as_raw(&cand);
                    assert_eq!((vtbl.GetPageIndex)(raw, pbuf.as_mut_ptr(), 5, &mut pcnt), S_OK);
                    assert!(pcnt >= 1);
                    assert_eq!(cand.GetSelection()?, 0);
                    assert_eq!(cand.GetCurrentPage()?, 0);
                    assert_ne!(cand.GetUpdatedFlags()?, 0);
                    self.reentered_count.set(self.reentered_count.get() + 1);
                    *self.retained.borrow_mut() = Some(cand);
                    *pbshow = FALSE;
                    *pdwuielementid = id;
                }
                Ok(())
            }
        }
    }

    fn UpdateUIElement(&self, _dwuielementid: u32) -> Result<()> {
        self.update_calls.set(self.update_calls.get() + 1);
        if matches!(self.behavior.get(), MockBehavior::HidesInsideUpdate) {
            hide_later();
        }
        Ok(())
    }

    fn EndUIElement(&self, dwuielementid: u32) -> Result<()> {
        self.end_calls.borrow_mut().push(dwuielementid);
        Ok(())
    }

    fn GetUIElement(&self, _dwuielementid: u32) -> Result<ITfUIElement> {
        Err(Error::from_hresult(E_NOTIMPL))
    }

    fn EnumUIElements(&self) -> Result<IEnumTfUIElements> {
        Err(Error::from_hresult(E_NOTIMPL))
    }
}

fn pump_timers_until(pred: impl Fn() -> bool, max_ms: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(max_ms);
    while !pred() && std::time::Instant::now() < deadline {
        let mut msg = MSG::default();
        // SAFETY: pumping this thread's own WM_TIMER messages.
        unsafe {
            if PeekMessageW(&mut msg, None, WM_TIMER, WM_TIMER, PM_REMOVE).as_bool() {
                DispatchMessageW(&msg);
            } else {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
}

/// W8-07 & Blocker #1 / §3.1: Mock `ITfUIElementMgr` tests for E_FAIL fallback, untouched `pbShow` fallback,
/// `TF_INVALID_UIELEMENTID` guard, synchronous re-entrancy with `pbShow == FALSE`, HWND-independent
/// `hide_later` calling `EndUIElement` once, and stale `hide_later` generation protection.
#[test]
fn mock_ui_element_mgr_fallback_reentrancy_and_hide_later_generation() {
    let items = vec![w("你好"), w("泥好")];

    end_active();
    let m_fail = MockMgr::new(MockBehavior::FailBegin);
    let iface: ITfUIElementMgr = m_fail.to_interface();
    assert_eq!(update_or_begin(Some(&iface), &items, 0, 0, None), Decision::DrawD2D);
    assert!(!has_active());
    end_active();
    assert!(m_fail.end_calls.borrow().is_empty());

    let m_untouched = MockMgr::new(MockBehavior::LeaveBShowUnchanged);
    let iface: ITfUIElementMgr = m_untouched.to_interface();
    assert_eq!(update_or_begin(Some(&iface), &items, 0, 0, None), Decision::DrawD2D);
    assert!(has_active());
    end_active();
    assert_eq!(*m_untouched.end_calls.borrow(), vec![100]);

    let m_inv = MockMgr::new(MockBehavior::InvalidId);
    let iface: ITfUIElementMgr = m_inv.to_interface();
    assert_eq!(update_or_begin(Some(&iface), &items, 0, 0, None), Decision::DrawD2D);
    assert!(!has_active());
    end_active();
    assert!(m_inv.end_calls.borrow().is_empty());

    let m_uiless = MockMgr::new(MockBehavior::HostDrawsAndReenter);
    let iface: ITfUIElementMgr = m_uiless.to_interface();
    assert_eq!(update_or_begin(Some(&iface), &items, 0, 0, None), Decision::HostDraws);
    assert_eq!(m_uiless.reentered_count.get(), 1, "synchronous sink re-entrancy succeeded without panic");
    assert!(has_active());
    assert_eq!(m_uiless.update_calls.get(), 1, "a host that draws is told to read the first list");
    {
        let retained = m_uiless.retained.borrow();
        let cand = retained.as_ref().expect("sink retained COM ref");
        // SAFETY: querying the live element of this test.
        unsafe {
            assert_eq!(cand.IsShown().unwrap(), FALSE);
            cand.Show(false).unwrap();
            assert_eq!(cand.GetString(0).unwrap(), "你好", "Show(FALSE) hides only our window");
            assert_eq!(cand.GetSelection().unwrap(), 0);
            assert_eq!(cand.GetCurrentPage().unwrap(), 0);
        }
    }

    assert_eq!(update_or_begin(Some(&iface), &items, 1, 0, None), Decision::HostDraws);
    assert_eq!(m_uiless.update_calls.get(), 2);

    clear_cache_now();
    {
        let retained = m_uiless.retained.borrow();
        let cand = retained.as_ref().expect("sink retained COM ref");
        // SAFETY: querying retained COM ref right after clear_cache_now.
        unsafe {
            assert_eq!(cand.GetCount().unwrap(), 0, "cache cleared synchronously before timer");
            assert_eq!(cand.GetString(0).unwrap_err().code(), E_INVALIDARG);
        }
    }
    static D2D_HIDES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    fn count_d2d_hide() {
        D2D_HIDES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    D2D_HIDES.store(0, std::sync::atomic::Ordering::SeqCst);
    schedule_hide_later(count_d2d_hide);
    pump_timers_until(|| !m_uiless.end_calls.borrow().is_empty(), 2000);
    assert_eq!(*m_uiless.end_calls.borrow(), vec![100], "hide_later called EndUIElement exactly once");
    assert_eq!(D2D_HIDES.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(!has_active());

    assert_eq!(update_or_begin(Some(&iface), &items, 0, 0, None), Decision::HostDraws);
    clear_cache_now();
    schedule_hide_later(count_d2d_hide);
    assert_eq!(update_or_begin(Some(&iface), &items, 0, 0, None), Decision::HostDraws);
    std::thread::sleep(std::time::Duration::from_millis(40));
    pump_timers_until(|| false, 50);
    assert!(has_active(), "stale hide_later MUST NOT close active UIElement");
    assert_eq!(*m_uiless.end_calls.borrow(), vec![100], "no spurious EndUIElement for active id 101");

    end_active();
    assert_eq!(*m_uiless.end_calls.borrow(), vec![100, 101]);

    let m_d2d_fail = MockMgr::new(MockBehavior::LeaveBShowUnchanged);
    let iface_fail: ITfUIElementMgr = m_d2d_fail.to_interface();
    let marker: Vec<u16> = "機密候選字".encode_utf16().collect();
    let retry_ret = present_ui(
        Some(&iface_fail),
        Show {
            rect: None,
            owner: HWND::default(),
            doc_mgr: None,
            items: vec![marker],
            selected: Some(0),
            mode: Mode::VerticalCand,
            columns: 0,
            candidate_first: 0,
            candidate_total: 1,
            letters: false,
            key_scheme: 1,
            candidate_size: 0,
            show_settings: false,
            needs_layout_retry: false,
            anchor_span: None,
        },
        None,
    );
    assert!(retry_ret.is_none());
    assert_eq!(
        *m_d2d_fail.end_calls.borrow(),
        vec![100],
        "failed show_inner under DrawD2D must call EndUIElement once"
    );
    assert!(!has_active(), "failed show_inner must leave no active UIElement");
    {
        let retained = m_d2d_fail.retained.borrow();
        let cand = retained.as_ref().expect("retained DrawD2D COM ref");
        // SAFETY: querying retained COM ref after failed present_ui.
        unsafe {
            assert_eq!(cand.IsShown().unwrap(), FALSE, "IsShown must be FALSE after failed show_inner");
            assert_eq!(cand.GetCount().unwrap(), 0, "GetCount must be 0 after failed show_inner");
            assert_eq!(
                cand.GetString(0).unwrap_err().code(),
                E_INVALIDARG,
                "GetString(0) must return E_INVALIDARG after failed show_inner"
            );
        }
    }
}

#[test]
fn a_composition_ended_while_the_host_runs_leaves_no_list() {
    for (behavior, begun) in [
        (MockBehavior::HidesInsideBegin, true),
        (MockBehavior::HidesAndFailsBegin, false),
        (MockBehavior::HidesInsideUpdate, true),
    ] {
        end_active();
        let m = MockMgr::new(behavior);
        let iface: ITfUIElementMgr = m.to_interface();
        assert_eq!(update_or_begin(Some(&iface), &[w("你好")], 0, 0, None), Decision::Stale);
        // SAFETY: querying the retained element of this test.
        assert_eq!(unsafe { m.retained.borrow().as_ref().unwrap().GetCount() }.unwrap(), 0);
        pump_timers_until(|| m.end_calls.borrow().is_empty() != begun, 2000);
        assert!(!has_active());
        assert_eq!(*m.end_calls.borrow(), if begun { vec![100] } else { vec![] });
    }
}
