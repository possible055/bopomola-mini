use crate::com::service::TextService;
use crate::com::service::keyboard::pending::empty_out;
use crate::document::doc::{self, Atoms, SYNC_WRITE, request};
use crate::input::cjk_spacing::LastCharKind;
use bopomola_protocol::Out;
use std::cell::Cell;
use std::mem::ManuallyDrop;
use std::ptr;
use std::rc::Rc;
use windows::Win32::Foundation::E_FAIL;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::Win32::UI::TextServices::{
    CLSID_TF_ThreadMgr, ITfCompositionSink, ITfCompositionView, ITfContext, ITfContextOwnerCompositionServices,
    ITfContextOwnerCompositionSink, ITfContextOwnerCompositionSink_Impl, ITfRange, ITfThreadMgr, ITfThreadMgrEx,
    TF_DEFAULT_SELECTION, TF_POPF_ALL, TF_SELECTION, TF_TMAE_NOACTIVATETIP,
};
use windows_core::{BOOL, ComObject, IUnknown, Interface, Ref, Result, implement};

#[implement(ITfContextOwnerCompositionSink)]
struct App {
    updates: Rc<Cell<u32>>,
}

impl ITfContextOwnerCompositionSink_Impl for App_Impl {
    fn OnStartComposition(&self, _view: Ref<'_, ITfCompositionView>) -> Result<BOOL> {
        Ok(true.into())
    }
    fn OnUpdateComposition(&self, _view: Ref<'_, ITfCompositionView>, _new: Ref<'_, ITfRange>) -> Result<()> {
        self.updates.set(self.updates.get() + 1);
        Ok(())
    }
    fn OnEndComposition(&self, _view: Ref<'_, ITfCompositionView>) -> Result<()> {
        Ok(())
    }
}

struct Rig {
    ctx: ITfContext,
    tid: u32,
    svc: ComObject<TextService>,
    updates: Rc<Cell<u32>>,
}

impl Rig {
    fn session(&self, job: impl FnOnce(u32, &ITfContext, &ComObject<TextService>) -> Result<()> + 'static) {
        let (ctx, svc) = (self.ctx.clone(), self.svc.clone());
        request(&self.ctx, self.tid, SYNC_WRITE, move |ec| job(ec, &ctx, &svc)).expect("edit session");
    }

    fn show(&self, caret: u32, highlight: u32) -> u32 {
        self.updates.set(0);
        self.session(move |ec, ctx, svc| {
            let out = Out {
                preedit: "你好嗎".encode_utf16().collect(),
                cursor_utf16: caret,
                active_span_utf16_start: highlight,
                active_span_utf16_len: 1,
                ..empty_out()
            };
            let sink: ITfCompositionSink = svc.to_interface();
            let atoms = Atoms { composing: 101, active: 202 };
            let applied = svc.apply_doc(ec, ctx, &sink, atoms, &out, false, &mut LastCharKind::Unknown)?;
            assert!(applied, "highlight not applied");
            svc.record_last_preedit(&out, applied);
            Ok(())
        });
        self.updates.get()
    }

    fn caret(&self) -> i32 {
        let at = Rc::new(Cell::new(-1));
        let to = at.clone();
        self.session(move |ec, ctx, _| {
            let mut sel = [TF_SELECTION::default()];
            let (mut fetched, mut moved) = (0u32, 0i32);
            // SAFETY: valid out pointers; the returned range is owned and released here.
            unsafe {
                ctx.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel, &mut fetched)?;
                let [sel] = sel;
                let range = ManuallyDrop::into_inner(sel.range).expect("selection");
                range.ShiftStart(ec, -100, &mut moved, ptr::null())?;
            }
            to.set(-moved);
            Ok(())
        });
        at.get()
    }

    fn terminate_from_app(&self) {
        let services: ITfContextOwnerCompositionServices = self.ctx.cast().unwrap();
        // SAFETY: live context with no edit session open.
        unsafe { services.TerminateComposition(None) }.expect("terminate");
        assert!(self.svc.comp.borrow().is_none());
    }
}

fn on_tsf(test: impl FnOnce(&Rig)) {
    // SAFETY: COM and TSF are set up and torn down on this thread; every interface used is live.
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok().expect("COM");
        {
            let mgr: ITfThreadMgr = match CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER) {
                Ok(mgr) => mgr,
                Err(e) if e.code() == E_FAIL => {
                    eprintln!("not run: this session has no desktop, so no TSF");
                    CoUninitialize();
                    return;
                }
                Err(e) => panic!("thread manager: {e:?}"),
            };
            let mut tid = 0u32;
            mgr.cast::<ITfThreadMgrEx>().unwrap().ActivateEx(&mut tid, TF_TMAE_NOACTIVATETIP).expect("activate");
            let doc_mgr = mgr.CreateDocumentMgr().expect("document manager");
            let updates = Rc::new(Cell::new(0));
            let app: ITfContextOwnerCompositionSink = App { updates: updates.clone() }.into();
            let (mut ctx, mut cookie) = (None, 0u32);
            doc_mgr
                .CreateContext(tid, 0, &app.cast::<IUnknown>().unwrap(), &mut ctx, &mut cookie)
                .expect("create context");
            let ctx = ctx.expect("context");
            doc_mgr.Push(&ctx).expect("push");
            mgr.SetFocus(&doc_mgr).expect("focus");
            let rig = Rig { ctx, tid, svc: ComObject::new(TextService::new()), updates };
            test(&rig);
            let _ = doc_mgr.Pop(TF_POPF_ALL);
            drop(rig);
            let _ = mgr.Deactivate();
        }
        CoUninitialize();
    }
}

#[test]
fn a_highlight_change_alone_notifies_the_app_once() {
    on_tsf(|rig| {
        rig.show(2, 1);
        assert_eq!(rig.show(2, 2), 1, "highlight moved, text and caret unchanged");
        assert_eq!(rig.show(2, 2), 0, "nothing changed");
    });
}

#[test]
fn the_caret_follows_the_text_when_a_composition_ends() {
    on_tsf(|rig| {
        rig.show(1, 0);
        assert_eq!(rig.caret(), 1);
        rig.session(|ec, _, svc| doc::end_composition(ec, &svc.comp.borrow_mut().take().expect("composition")));
        assert_eq!(rig.caret(), 3, "ended by the service");
    });
    on_tsf(|rig| {
        rig.show(1, 0);
        rig.terminate_from_app();
        assert_eq!(rig.caret(), 3, "ended by the app");
    });
    on_tsf(|rig| {
        rig.show(1, 0);
        rig.svc.last_preedit.borrow_mut().1 = 2;
        rig.terminate_from_app();
        assert_eq!(rig.caret(), 1, "a caret moved by the user stays");
    });
}
