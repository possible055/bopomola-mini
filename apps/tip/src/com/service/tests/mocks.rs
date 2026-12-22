use crate::com::service::keyboard::pending::empty_out;
use crate::com::service::{TextService, TextService_Impl, TEST_KEYBOARD_ELSEWHERE};
use crate::document::doc;
use crate::link::client;
use crate::link::poll::{self, Asked, WriteOutcome};
use bopomola_protocol::{ClientConfig, Out};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};
use windows::core::{BOOL, BSTR, PCWSTR};
use windows::Win32::Foundation::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, FALSE, HWND, POINT, RECT, S_OK, TRUE,
};
use windows::Win32::System::Com::{CoTaskMemAlloc, IDataObject, IEnumGUID};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::TextServices::{
    IEnumTfContextViews, IEnumTfContexts, IEnumTfDocumentMgrs, IEnumTfFunctionProviders, IEnumTfProperties,
    IEnumTfRanges, ITfCompartment, ITfCompartmentEventSink_Impl, ITfCompartmentMgr, ITfCompartmentMgr_Impl,
    ITfCompartment_Impl, ITfComposition, ITfComposition_Impl, ITfContext, ITfContextView, ITfContextView_Impl,
    ITfContext_Impl, ITfDocumentMgr, ITfDocumentMgr_Impl, ITfEditSession, ITfFnConfigure, ITfFnConfigure_Impl,
    ITfFunction, ITfFunctionProvider, ITfFunction_Impl, ITfInputScope, ITfInputScope_Impl, ITfLangBarItemSink,
    ITfLangBarItemSink_Impl, ITfProperty, ITfRange, ITfRangeBackup, ITfRange_Impl, ITfReadOnlyProperty,
    ITfReadOnlyProperty_Impl, ITfSource, ITfSource_Impl, ITfTextLayoutSink, ITfThreadMgr, ITfThreadMgrEventSink_Impl,
    ITfThreadMgr_Impl, InputScope, TfAnchor, TfGravity, TfLayoutCode, TfShiftDir, GUID_COMPARTMENT_KEYBOARD_OPENCLOSE,
    GUID_PROP_INPUTSCOPE, TF_CONTEXT_EDIT_CONTEXT_FLAGS, TF_HALTCOND, TF_SELECTION, TS_STATUS,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DestroyWindow, DispatchMessageW, PeekMessageW, TranslateMessage, ES_PASSWORD, MSG, PM_REMOVE,
    WINDOW_STYLE, WS_POPUP,
};
use windows_core::{implement, ComObject, Error, IUnknown, Interface, OutRef, Ref, Result, GUID, HRESULT, PWSTR};

#[implement(ITfFunction, ITfFnConfigure)]
pub(super) struct DualCom;

impl ITfFunction_Impl for DualCom_Impl {
    fn GetDisplayName(&self) -> Result<BSTR> {
        Ok(BSTR::new())
    }
}

impl ITfFnConfigure_Impl for DualCom_Impl {
    fn Show(&self, _hwnd: HWND, _langid: u16, _profile: *const GUID) -> Result<()> {
        Ok(())
    }
}

#[implement(ITfDocumentMgr)]
pub(super) struct MockDocMgr;

impl ITfDocumentMgr_Impl for MockDocMgr_Impl {
    fn CreateContext(
        &self,
        _tidowner: u32,
        _dwflags: u32,
        _punk: Ref<'_, IUnknown>,
        _ppic: OutRef<'_, ITfContext>,
        _pectextstore: *mut u32,
    ) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn Push(&self, _pic: Ref<'_, ITfContext>) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn Pop(&self, _dwflags: u32) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetTop(&self) -> Result<ITfContext> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetBase(&self) -> Result<ITfContext> {
        Err(Error::from(E_NOTIMPL))
    }
    fn EnumContexts(&self) -> Result<IEnumTfContexts> {
        Err(Error::from(E_NOTIMPL))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AsyncReadMode {
    DefaultErr,
    ErrFail,
    SyncInvoke(u32),
    Queue,
}

#[implement(ITfContext, ITfSource)]
pub(super) struct MockContext {
    pub(super) dim: ITfDocumentMgr,
    pub(super) sync_read_requests: Cell<u32>,
    pub(super) grant_sync_write: Cell<bool>,
    pub(super) advise_count: Cell<u32>,
    pub(super) unadvise_count: Cell<u32>,
    pub(super) next_cookie: Cell<u32>,
    pub(super) sinks: RefCell<Vec<(u32, ITfTextLayoutSink)>>,
    pub(super) view: RefCell<Option<ITfContextView>>,
    pub(super) input_scope_prop: RefCell<Option<ITfReadOnlyProperty>>,
    pub(super) async_read_mode: Cell<AsyncReadMode>,
    pub(super) async_read_requests: Cell<u32>,
    pub(super) queued_reads: RefCell<Vec<ITfEditSession>>,
}

impl MockContext {
    pub(super) fn new(dim: ITfDocumentMgr) -> Self {
        Self {
            dim,
            sync_read_requests: Cell::new(0),
            grant_sync_write: Cell::new(false),
            advise_count: Cell::new(0),
            unadvise_count: Cell::new(0),
            next_cookie: Cell::new(1),
            sinks: RefCell::new(Vec::new()),
            view: RefCell::new(None),
            input_scope_prop: RefCell::new(None),
            async_read_mode: Cell::new(AsyncReadMode::DefaultErr),
            async_read_requests: Cell::new(0),
            queued_reads: RefCell::new(Vec::new()),
        }
    }

    pub(super) fn run_next_queued_read(&self, ec: u32) -> bool {
        let es = {
            let mut q = self.queued_reads.borrow_mut();
            if q.is_empty() {
                None
            } else {
                Some(q.remove(0))
            }
        };
        if let Some(es) = es {
            // SAFETY: live queued edit session in test.
            let _ = unsafe { es.DoEditSession(ec) };
            true
        } else {
            false
        }
    }

    pub(super) fn fire_layout_change(&self, self_ctx: &ITfContext, code: TfLayoutCode) -> Result<()> {
        let sinks: Vec<ITfTextLayoutSink> = self.sinks.borrow().iter().map(|(_, s)| s.clone()).collect();
        let view = self.view.borrow().clone();
        for s in sinks {
            // SAFETY: live sink and context in test.
            unsafe {
                match view.as_ref() {
                    Some(v) => s.OnLayoutChange(self_ctx, code, v)?,
                    None => s.OnLayoutChange(self_ctx, code, None)?,
                }
            }
        }
        Ok(())
    }
}

impl ITfSource_Impl for MockContext_Impl {
    fn AdviseSink(&self, riid: *const GUID, punk: Ref<'_, IUnknown>) -> Result<u32> {
        if riid.is_null() {
            return Err(Error::from(E_INVALIDARG));
        }
        // SAFETY: caller passes valid GUID pointer in test.
        if unsafe { *riid } != ITfTextLayoutSink::IID {
            return Err(Error::from(E_NOINTERFACE));
        }
        let sink: ITfTextLayoutSink = punk.ok()?.cast()?;
        let cookie = self.next_cookie.get();
        self.next_cookie.set(cookie + 1);
        self.advise_count.set(self.advise_count.get() + 1);
        self.sinks.borrow_mut().push((cookie, sink));
        Ok(cookie)
    }

    fn UnadviseSink(&self, dwcookie: u32) -> Result<()> {
        let mut sinks = self.sinks.borrow_mut();
        if let Some(pos) = sinks.iter().position(|(c, _)| *c == dwcookie) {
            sinks.remove(pos);
            self.unadvise_count.set(self.unadvise_count.get() + 1);
            Ok(())
        } else {
            Err(Error::from(E_INVALIDARG))
        }
    }
}

impl ITfContext_Impl for MockContext_Impl {
    fn RequestEditSession(
        &self,
        _tid: u32,
        pes: Ref<'_, ITfEditSession>,
        dwflags: TF_CONTEXT_EDIT_CONTEXT_FLAGS,
    ) -> Result<HRESULT> {
        if dwflags == doc::SYNC_READ {
            self.sync_read_requests.set(self.sync_read_requests.get() + 1);
        }
        if dwflags == doc::SYNC_WRITE && self.grant_sync_write.get() {
            // SAFETY: live edit session invoked synchronously, as `TF_ES_SYNC` does.
            unsafe { pes.ok()?.DoEditSession(1)? };
            return Ok(S_OK);
        }
        if dwflags == doc::ASYNC_READ {
            self.async_read_requests.set(self.async_read_requests.get() + 1);
            match self.async_read_mode.get() {
                AsyncReadMode::DefaultErr => return Err(Error::from(E_NOTIMPL)),
                AsyncReadMode::ErrFail => return Err(Error::from(E_FAIL)),
                AsyncReadMode::SyncInvoke(ec) => {
                    let es = pes.ok()?;
                    // SAFETY: live edit session invoking synchronously per TF_ES_ASYNCDONTCARE.
                    unsafe { es.DoEditSession(ec)? };
                    return Ok(S_OK);
                }
                AsyncReadMode::Queue => {
                    let es = pes.ok()?;
                    self.queued_reads.borrow_mut().push(es.clone());
                    return Ok(S_OK);
                }
            }
        }
        Err(Error::from(E_NOTIMPL))
    }
    fn InWriteSession(&self, _tid: u32) -> Result<BOOL> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetSelection(
        &self,
        _ec: u32,
        _ulindex: u32,
        _ulcount: u32,
        _pselection: *mut TF_SELECTION,
        _pcfetched: *mut u32,
    ) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn SetSelection(&self, _ec: u32, _ulcount: u32, _pselection: *const TF_SELECTION) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetStart(&self, _ec: u32) -> Result<ITfRange> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetEnd(&self, _ec: u32) -> Result<ITfRange> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetActiveView(&self) -> Result<ITfContextView> {
        self.view.borrow().clone().ok_or_else(|| Error::from(E_NOTIMPL))
    }
    fn EnumViews(&self) -> Result<IEnumTfContextViews> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetStatus(&self) -> Result<TS_STATUS> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetProperty(&self, _guidprop: *const GUID) -> Result<ITfProperty> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetAppProperty(&self, guidprop: *const GUID) -> Result<ITfReadOnlyProperty> {
        // SAFETY: caller passes valid GUID pointer in test.
        if !guidprop.is_null() && unsafe { *guidprop } == GUID_PROP_INPUTSCOPE {
            if let Some(prop) = self.input_scope_prop.borrow().clone() {
                return Ok(prop);
            }
        }
        Err(Error::from(E_NOTIMPL))
    }
    fn TrackProperties(
        &self,
        _prgprop: *const *const GUID,
        _cprop: u32,
        _prgappprop: *const *const GUID,
        _cappprop: u32,
    ) -> Result<ITfReadOnlyProperty> {
        Err(Error::from(E_NOTIMPL))
    }
    fn EnumProperties(&self) -> Result<IEnumTfProperties> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        Ok(self.dim.clone())
    }
    fn CreateRangeBackup(&self, _ec: u32, _prange: Ref<'_, ITfRange>) -> Result<ITfRangeBackup> {
        Err(Error::from(E_NOTIMPL))
    }
}

pub(super) struct MockPollPort {
    pub(super) comp_id: usize,
    pub(super) asked: Cell<bool>,
}

impl poll::Port for MockPollPort {
    fn comp(&self) -> Option<usize> {
        Some(self.comp_id)
    }
    fn ask(&mut self, _acked: u64) -> Asked {
        self.asked.set(true);
        Asked::Idle { pending: false, pred_pending: false }
    }
    fn write(&mut self, _out: &Out) -> WriteOutcome {
        WriteOutcome::Changed
    }
    fn on_snapshot(&mut self, _out: &Out) {}
    fn on_idle(&mut self, _pred_pending: bool) {}
    fn give_up(&mut self) {}
}

#[implement(ITfLangBarItemSink)]
pub(super) struct CountingLangBarSink {
    pub(super) flags: RefCell<Vec<u32>>,
}

impl ITfLangBarItemSink_Impl for CountingLangBarSink_Impl {
    fn OnUpdate(&self, dwflags: u32) -> Result<()> {
        self.flags.borrow_mut().push(dwflags);
        Ok(())
    }
}

#[implement(ITfCompartment)]
pub(super) struct MockClosedCompartment;

impl ITfCompartment_Impl for MockClosedCompartment_Impl {
    fn SetValue(&self, _tid: u32, _pvarvalue: *const VARIANT) -> Result<()> {
        Ok(())
    }
    fn GetValue(&self) -> Result<VARIANT> {
        Ok(VARIANT::from(0i32))
    }
}

#[implement(ITfThreadMgr, ITfCompartmentMgr)]
pub(super) struct MockClosedThreadMgr;

impl ITfThreadMgr_Impl for MockClosedThreadMgr_Impl {
    fn Activate(&self) -> Result<u32> {
        Err(Error::from(E_NOTIMPL))
    }
    fn Deactivate(&self) -> Result<()> {
        Ok(())
    }
    fn CreateDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
    fn EnumDocumentMgrs(&self) -> Result<IEnumTfDocumentMgrs> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetFocus(&self) -> Result<ITfDocumentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
    fn SetFocus(&self, _pdimfocus: Ref<'_, ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }
    fn AssociateFocus(&self, _hwnd: HWND, _pdimnew: Ref<'_, ITfDocumentMgr>) -> Result<ITfDocumentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
    fn IsThreadFocus(&self) -> Result<BOOL> {
        Ok(TRUE)
    }
    fn GetFunctionProvider(&self, _clsid: *const GUID) -> Result<ITfFunctionProvider> {
        Err(Error::from(E_NOTIMPL))
    }
    fn EnumFunctionProviders(&self) -> Result<IEnumTfFunctionProviders> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetGlobalCompartment(&self) -> Result<ITfCompartmentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
}

impl ITfCompartmentMgr_Impl for MockClosedThreadMgr_Impl {
    fn GetCompartment(&self, rguid: *const GUID) -> Result<ITfCompartment> {
        // SAFETY: caller passes valid GUID pointer in test.
        if !rguid.is_null() && unsafe { *rguid } == GUID_COMPARTMENT_KEYBOARD_OPENCLOSE {
            Ok(ComObject::new(MockClosedCompartment).to_interface())
        } else {
            Err(Error::from(E_NOTIMPL))
        }
    }
    fn ClearCompartment(&self, _tid: u32, _rguid: *const GUID) -> Result<()> {
        Ok(())
    }
    fn EnumCompartments(&self) -> Result<IEnumGUID> {
        Err(Error::from(E_NOTIMPL))
    }
}

#[implement(ITfCompartment)]
pub(super) struct MockModeCompartment {
    pub(super) open: Rc<Cell<i32>>,
    pub(super) set_fails: Rc<Cell<bool>>,
}

impl ITfCompartment_Impl for MockModeCompartment_Impl {
    fn SetValue(&self, _tid: u32, pvarvalue: *const VARIANT) -> Result<()> {
        if self.set_fails.get() {
            return Err(Error::from(E_FAIL));
        }
        // SAFETY: the text service passes a live VARIANT.
        let value = unsafe { pvarvalue.as_ref() }
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| Error::from(E_INVALIDARG))?;
        self.open.set(value);
        Ok(())
    }
    fn GetValue(&self) -> Result<VARIANT> {
        Ok(VARIANT::from(self.open.get()))
    }
}

#[implement(ITfThreadMgr, ITfCompartmentMgr)]
pub(super) struct MockModeThreadMgr {
    pub(super) open: Rc<Cell<i32>>,
    pub(super) set_fails: Rc<Cell<bool>>,
    pub(super) focus: RefCell<Option<ITfDocumentMgr>>,
}

impl ITfThreadMgr_Impl for MockModeThreadMgr_Impl {
    fn Activate(&self) -> Result<u32> {
        Err(Error::from(E_NOTIMPL))
    }
    fn Deactivate(&self) -> Result<()> {
        Ok(())
    }
    fn CreateDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
    fn EnumDocumentMgrs(&self) -> Result<IEnumTfDocumentMgrs> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetFocus(&self) -> Result<ITfDocumentMgr> {
        self.focus.borrow().clone().ok_or_else(|| Error::from(E_NOTIMPL))
    }
    fn SetFocus(&self, _pdimfocus: Ref<'_, ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }
    fn AssociateFocus(&self, _hwnd: HWND, _pdimnew: Ref<'_, ITfDocumentMgr>) -> Result<ITfDocumentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
    fn IsThreadFocus(&self) -> Result<BOOL> {
        Ok(TRUE)
    }
    fn GetFunctionProvider(&self, _clsid: *const GUID) -> Result<ITfFunctionProvider> {
        Err(Error::from(E_NOTIMPL))
    }
    fn EnumFunctionProviders(&self) -> Result<IEnumTfFunctionProviders> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetGlobalCompartment(&self) -> Result<ITfCompartmentMgr> {
        Err(Error::from(E_NOTIMPL))
    }
}

impl ITfCompartmentMgr_Impl for MockModeThreadMgr_Impl {
    fn GetCompartment(&self, rguid: *const GUID) -> Result<ITfCompartment> {
        // SAFETY: caller passes valid GUID pointer in test.
        if !rguid.is_null() && unsafe { *rguid } == GUID_COMPARTMENT_KEYBOARD_OPENCLOSE {
            Ok(ComObject::new(MockModeCompartment { open: self.open.clone(), set_fails: self.set_fails.clone() })
                .to_interface())
        } else {
            Err(Error::from(E_NOTIMPL))
        }
    }
    fn ClearCompartment(&self, _tid: u32, _rguid: *const GUID) -> Result<()> {
        Ok(())
    }
    fn EnumCompartments(&self) -> Result<IEnumGUID> {
        Err(Error::from(E_NOTIMPL))
    }
}

pub(super) struct ModeRig {
    pub(super) svc: ComObject<TextService>,
    pub(super) mgr: ComObject<MockModeThreadMgr>,
    pub(super) open: Rc<Cell<i32>>,
    pub(super) set_fails: Rc<Cell<bool>>,
}

impl ModeRig {
    pub(super) fn new() -> Self {
        TEST_KEYBOARD_ELSEWHERE.with(|k| k.set(false));
        let open = Rc::new(Cell::new(1));
        let set_fails = Rc::new(Cell::new(false));
        let mgr = ComObject::new(MockModeThreadMgr {
            open: open.clone(),
            set_fails: set_fails.clone(),
            focus: RefCell::new(None),
        });
        let svc = ComObject::new(TextService::new());
        svc.active.set(true);
        svc.last_openclose.set(true);
        *svc.thread_mgr.borrow_mut() = Some(mgr.to_interface());
        Self { svc, mgr, open, set_fails }
    }
    pub(super) fn focused_doc(&self) -> ITfDocumentMgr {
        let dim: ITfDocumentMgr = ComObject::new(MockDocMgr).to_interface();
        self.set_focus(Some(&dim), None);
        assert!(self.svc.keyboard_open() && !self.svc.is_ascii_dim(&dim));
        dim
    }
    pub(super) fn set_focus(&self, to: Option<&ITfDocumentMgr>, prev: Option<&ITfDocumentMgr>) {
        let (to, prev) = (to.cloned(), prev.cloned());
        *self.mgr.focus.borrow_mut() = to.clone();
        <TextService_Impl as ITfThreadMgrEventSink_Impl>::OnSetFocus(&self.svc, Ref::from(&to), Ref::from(&prev))
            .unwrap();
    }
    pub(super) fn external_write(&self, open: bool) {
        self.open.set(i32::from(open));
        self.svc.OnChange(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE).unwrap();
    }
    pub(super) fn is_chinese(&self, dim: &ITfDocumentMgr) -> bool {
        self.svc.keyboard_open() && !self.svc.is_ascii_dim(dim)
    }
}

pub(super) struct LastConfigGuard(pub(super) Option<ClientConfig>);
impl Drop for LastConfigGuard {
    fn drop(&mut self) {
        client::set_test_last_config(self.0);
    }
}

#[implement(ITfRange)]
pub(super) struct MockRange {
    pub(super) ctx: ITfContext,
}

impl ITfRange_Impl for MockRange_Impl {
    fn GetText(&self, _ec: u32, _dwflags: u32, _pchtext: PWSTR, _cchmax: u32, pcch: *mut u32) -> Result<()> {
        if !pcch.is_null() {
            // SAFETY: valid out pointer.
            unsafe { *pcch = 0 };
        }
        Ok(())
    }
    fn SetText(&self, _ec: u32, _dwflags: u32, _pchtext: &PCWSTR, _cch: i32) -> Result<()> {
        Ok(())
    }
    fn GetFormattedText(&self, _ec: u32) -> Result<IDataObject> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetEmbedded(&self, _ec: u32, _rguidservice: *const GUID, _riid: *const GUID) -> Result<IUnknown> {
        Err(Error::from(E_NOTIMPL))
    }
    fn InsertEmbedded(&self, _ec: u32, _dwflags: u32, _pdataobject: Ref<'_, IDataObject>) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn ShiftStart(&self, _ec: u32, cchreq: i32, pcch: *mut i32, _phalt: *const TF_HALTCOND) -> Result<()> {
        if !pcch.is_null() {
            // SAFETY: valid out pointer.
            unsafe { *pcch = cchreq };
        }
        Ok(())
    }
    fn ShiftEnd(&self, _ec: u32, cchreq: i32, pcch: *mut i32, _phalt: *const TF_HALTCOND) -> Result<()> {
        if !pcch.is_null() {
            // SAFETY: valid out pointer.
            unsafe { *pcch = cchreq };
        }
        Ok(())
    }
    fn ShiftStartToRange(&self, _ec: u32, _prange: Ref<'_, ITfRange>, _aanchor: TfAnchor) -> Result<()> {
        Ok(())
    }
    fn ShiftEndToRange(&self, _ec: u32, _prange: Ref<'_, ITfRange>, _aanchor: TfAnchor) -> Result<()> {
        Ok(())
    }
    fn ShiftStartRegion(&self, _ec: u32, _dir: TfShiftDir) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn ShiftEndRegion(&self, _ec: u32, _dir: TfShiftDir) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn IsEmpty(&self, _ec: u32) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn Collapse(&self, _ec: u32, _aanchor: TfAnchor) -> Result<()> {
        Ok(())
    }
    fn IsEqualStart(&self, _ec: u32, _pwith: Ref<'_, ITfRange>, _aanchor: TfAnchor) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn IsEqualEnd(&self, _ec: u32, _pwith: Ref<'_, ITfRange>, _aanchor: TfAnchor) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn CompareStart(&self, _ec: u32, _pwith: Ref<'_, ITfRange>, _aanchor: TfAnchor) -> Result<i32> {
        Ok(0)
    }
    fn CompareEnd(&self, _ec: u32, _pwith: Ref<'_, ITfRange>, _aanchor: TfAnchor) -> Result<i32> {
        Ok(0)
    }
    fn AdjustForInsert(&self, _ec: u32, _cch: u32) -> Result<BOOL> {
        Ok(FALSE)
    }
    fn GetGravity(&self, _pgstart: *mut TfGravity, _pgend: *mut TfGravity) -> Result<()> {
        Ok(())
    }
    fn SetGravity(&self, _ec: u32, _gstart: TfGravity, _gend: TfGravity) -> Result<()> {
        Ok(())
    }
    fn Clone(&self) -> Result<ITfRange> {
        Ok(ComObject::new(MockRange { ctx: self.ctx.clone() }).to_interface())
    }
    fn GetContext(&self) -> Result<ITfContext> {
        Ok(self.ctx.clone())
    }
}

#[implement(ITfComposition)]
pub(super) struct MockComposition {
    pub(super) range: ITfRange,
}

impl ITfComposition_Impl for MockComposition_Impl {
    fn GetRange(&self) -> Result<ITfRange> {
        Ok(self.range.clone())
    }
    fn ShiftStart(&self, _ecwrite: u32, _pnewstart: Ref<'_, ITfRange>) -> Result<()> {
        Ok(())
    }
    fn ShiftEnd(&self, _ecwrite: u32, _pnewend: Ref<'_, ITfRange>) -> Result<()> {
        Ok(())
    }
    fn EndComposition(&self, _ecwrite: u32) -> Result<()> {
        Ok(())
    }
}

#[implement(ITfContextView)]
pub(super) struct MockContextView {
    pub(super) wnd: Cell<HWND>,
    pub(super) rect: Cell<Option<RECT>>,
    pub(super) get_text_ext_calls: Cell<u32>,
}

impl MockContextView {
    pub(super) fn new(wnd: HWND, rect: Option<RECT>) -> Self {
        Self { wnd: Cell::new(wnd), rect: Cell::new(rect), get_text_ext_calls: Cell::new(0) }
    }
}

impl ITfContextView_Impl for MockContextView_Impl {
    fn GetRangeFromPoint(&self, _ec: u32, _ppt: *const POINT, _dwflags: u32) -> Result<ITfRange> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetTextExt(&self, _ec: u32, _prange: Ref<'_, ITfRange>, prc: *mut RECT, pfclipped: *mut BOOL) -> Result<()> {
        self.get_text_ext_calls.set(self.get_text_ext_calls.get() + 1);
        if let Some(r) = self.rect.get() {
            if !prc.is_null() {
                // SAFETY: valid out pointer.
                unsafe { *prc = r };
            }
            if !pfclipped.is_null() {
                // SAFETY: valid out pointer.
                unsafe { *pfclipped = FALSE };
            }
            Ok(())
        } else {
            const TF_E_NOLAYOUT: i32 = 0x8004_0206u32 as i32;
            Err(Error::from_hresult(HRESULT(TF_E_NOLAYOUT)))
        }
    }
    fn GetScreenExt(&self) -> Result<RECT> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetWnd(&self) -> Result<HWND> {
        Ok(self.wnd.get())
    }
}

#[implement(ITfInputScope)]
pub(super) struct MockInputScope {
    pub(super) code: InputScope,
}

impl ITfInputScope_Impl for MockInputScope_Impl {
    fn GetInputScopes(&self, pprginputscopes: *mut *mut InputScope, pc_count: *mut u32) -> Result<()> {
        // SAFETY: allocates 1 InputScope via CoTaskMemAlloc as required by TSF.
        unsafe {
            let p = CoTaskMemAlloc(std::mem::size_of::<InputScope>()).cast::<InputScope>();
            if p.is_null() {
                return Err(Error::from(E_OUTOFMEMORY));
            }
            *p = self.code;
            *pprginputscopes = p;
            *pc_count = 1;
        }
        Ok(())
    }
    fn GetPhrase(&self, _ppbstrphrases: *mut *mut BSTR, _pc_count: *mut u32) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetRegularExpression(&self) -> Result<BSTR> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetSRGS(&self) -> Result<BSTR> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetXML(&self) -> Result<BSTR> {
        Err(Error::from(E_NOTIMPL))
    }
}

#[implement(ITfReadOnlyProperty)]
pub(super) struct MockReadOnlyProp {
    pub(super) ctx: ITfContext,
    pub(super) scope: IUnknown,
}

impl ITfReadOnlyProperty_Impl for MockReadOnlyProp_Impl {
    fn GetType(&self) -> Result<GUID> {
        Ok(GUID_PROP_INPUTSCOPE)
    }
    fn GetContext(&self) -> Result<ITfContext> {
        Ok(self.ctx.clone())
    }
    fn EnumRanges(&self, _ec: u32, _ppenum: OutRef<'_, IEnumTfRanges>, _prange: Ref<'_, ITfRange>) -> Result<()> {
        Err(Error::from(E_NOTIMPL))
    }
    fn GetValue(&self, _ec: u32, _prange: Ref<'_, ITfRange>) -> Result<VARIANT> {
        Ok(VARIANT::from(self.scope.clone()))
    }
}

pub(super) struct TestHwndGuard(pub(super) HWND);
impl Drop for TestHwndGuard {
    fn drop(&mut self) {
        if !self.0 .0.is_null() {
            // SAFETY: test-created window on current thread.
            unsafe {
                let _ = DestroyWindow(self.0);
            }
        }
    }
}

pub(super) fn create_test_edit_hwnd(masked: bool) -> TestHwndGuard {
    let cls: Vec<u16> = "Edit".encode_utf16().chain([0]).collect();
    let style = if masked { WS_POPUP | WINDOW_STYLE(ES_PASSWORD as u32) } else { WS_POPUP };
    // SAFETY: creates a hidden Edit control on the current thread.
    let hwnd = unsafe {
        CreateWindowExW(
            Default::default(),
            PCWSTR(cls.as_ptr()),
            PCWSTR::null(),
            style,
            0,
            0,
            100,
            24,
            None,
            None,
            None,
            None,
        )
    }
    .expect("CreateWindowExW Edit");
    TestHwndGuard(hwnd)
}

pub(super) fn pump_thread_timers_until(done: impl Fn() -> bool, max_ms: u64) {
    let start = Instant::now();
    while !done() && start.elapsed() < Duration::from_millis(max_ms) {
        let mut msg = MSG::default();
        // SAFETY: standard current-thread message pump.
        unsafe {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

pub(super) fn cand_out() -> Out {
    let mut o = empty_out();
    o.preedit = "測試".encode_utf16().collect();
    o.cursor_utf16 = 2;
    o.candidate_selected = 0;
    o.candidate_total = 2;
    o.candidate_vertical = 1;
    o.active_span_utf16_start = 0;
    o.active_span_utf16_len = 2;
    o.candidates = vec!["測試".encode_utf16().collect(), "策士".encode_utf16().collect()];
    o
}
