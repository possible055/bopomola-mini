use super::mocks::MockInputScope;
use crate::com::service::keyboard::pending::{QueuedKey, empty_out};
use crate::com::service::{TEST_MODS, TextService};
use crate::document::doc::{self, Atoms, SYNC_WRITE, request};
use crate::input::cjk_spacing::LastCharKind;
use crate::input::keys::Mods;
use crate::ui::keypad;
use bopomola_protocol::Out;
use std::cell::Cell;
use std::mem::ManuallyDrop;
use std::ptr;
use std::rc::Rc;
use windows::Win32::Foundation::{E_FAIL, E_NOTIMPL, HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::TextServices::{
    CLSID_TF_ThreadMgr, IS_PASSWORD, ITfCompositionSink, ITfCompositionView, ITfContext, ITfContextOwner,
    ITfContextOwner_Impl, ITfContextOwnerCompositionServices, ITfContextOwnerCompositionSink,
    ITfContextOwnerCompositionSink_Impl, ITfKeyEventSink, ITfRange, ITfSource, ITfTextInputProcessorEx,
    ITfThreadFocusSink, ITfThreadMgr, ITfThreadMgrEx, InputScope, TF_DEFAULT_SELECTION, TF_POPF_ALL, TF_SELECTION,
    TF_TMAE_NOACTIVATETIP, TF_TMAE_SECUREMODE, TS_STATUS,
};
use windows_core::{BOOL, ComObject, GUID, IUnknown, Interface, Ref, Result, implement};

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

/// An app that answers what a field takes: `None` is anything.
#[implement(ITfContextOwner)]
struct Field {
    takes: Rc<Cell<Option<InputScope>>>,
}

impl ITfContextOwner_Impl for Field_Impl {
    fn GetACPFromPoint(&self, _screen: *const POINT, _flags: u32) -> Result<i32> {
        Err(E_NOTIMPL.into())
    }
    fn GetTextExt(&self, _start: i32, _end: i32, _rect: *mut RECT, _clipped: *mut BOOL) -> Result<()> {
        Err(E_NOTIMPL.into())
    }
    fn GetScreenExt(&self) -> Result<RECT> {
        Err(E_NOTIMPL.into())
    }
    fn GetStatus(&self) -> Result<TS_STATUS> {
        Ok(TS_STATUS::default())
    }
    fn GetWnd(&self) -> Result<HWND> {
        Err(E_NOTIMPL.into())
    }
    fn GetAttribute(&self, _attribute: *const GUID) -> Result<VARIANT> {
        Ok(self.takes.get().map_or_else(VARIANT::default, |code| {
            VARIANT::from(ComObject::new(MockInputScope { code }).to_interface::<IUnknown>())
        }))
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

    /// The text before the caret.
    fn text(&self) -> String {
        let text = Rc::new(Cell::new(String::new()));
        let to = text.clone();
        self.session(move |ec, ctx, _| {
            let mut sel = [TF_SELECTION::default()];
            let (mut fetched, mut moved, mut buf, mut len) = (0u32, 0i32, [0u16; 32], 0u32);
            // SAFETY: valid out pointers; the returned range is owned and released here.
            unsafe {
                ctx.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel, &mut fetched)?;
                let [sel] = sel;
                let range = ManuallyDrop::into_inner(sel.range).expect("selection");
                range.ShiftStart(ec, -100, &mut moved, ptr::null())?;
                range.GetText(ec, 0, &mut buf, &mut len)?;
            }
            to.set(String::from_utf16_lossy(&buf[..len as usize]));
            Ok(())
        });
        text.take()
    }

    fn terminate_from_app(&self) {
        let services: ITfContextOwnerCompositionServices = self.ctx.cast().unwrap();
        // SAFETY: live context with no edit session open.
        unsafe { services.TerminateComposition(None) }.expect("terminate");
        assert!(self.svc.comp.borrow().is_none());
    }
}

fn on_tsf(test: impl FnOnce(&Rig)) {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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

#[test]
fn secure_activation_ends_the_previous_one() {
    on_tsf(|rig| {
        // SAFETY: live thread manager of this thread.
        let mgr: ITfThreadMgr = unsafe { CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER) }.unwrap();
        let tip: ITfTextInputProcessorEx = rig.svc.to_interface();
        for active in [true, false] {
            rig.show(2, 1);
            rig.svc.active.set(active);
            *rig.svc.thread_mgr.borrow_mut() = Some(mgr.clone());
            // SAFETY: live interfaces of this thread.
            unsafe { tip.ActivateEx(&mgr, rig.tid, TF_TMAE_SECUREMODE) }.unwrap();
            assert!(rig.svc.comp.borrow().is_none(), "the open composition ends (active={active})");
            assert!(rig.svc.thread_mgr.borrow().is_none() && !rig.svc.active.get());
        }
    });
}

#[test]
fn a_keypad_key_types_one_symbol_and_closes_unless_pinned() {
    const COMMA: usize = 0xBC;
    const Q: usize = 0x51;
    const PIN: usize = 0xC0;
    const ESC: usize = 0x1B;
    const HELD: isize = 1 << 30;
    on_tsf(|rig| {
        // SAFETY: live thread manager of this thread.
        let mgr: ITfThreadMgr = unsafe { CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER) }.unwrap();
        rig.svc.active.set(true);
        rig.svc.tid.set(rig.tid);
        *rig.svc.thread_mgr.borrow_mut() = Some(mgr);
        let sink: ITfKeyEventSink = rig.svc.to_interface();
        // Whether the key is kept from the app, which both calls must agree on.
        let down = |vk: usize, flags: isize| {
            // SAFETY: live interfaces of this thread.
            let [test, real] = unsafe {
                [
                    sink.OnTestKeyDown(&rig.ctx, WPARAM(vk), LPARAM(flags)).unwrap(),
                    sink.OnKeyDown(&rig.ctx, WPARAM(vk), LPARAM(flags)).unwrap(),
                ]
            };
            assert_eq!(test, real, "{vk:#x}");
            real.as_bool()
        };
        // SAFETY: as above.
        let up = |vk: usize| assert!(!unsafe { sink.OnKeyUp(&rig.ctx, WPARAM(vk), LPARAM(0)) }.unwrap().as_bool());
        let press = |vk| {
            let eaten = down(vk, 0);
            up(vk);
            eaten
        };
        let open = || assert!(keypad::show(None, Rc::new(|_| {})) && keypad::is_open());

        open();
        TEST_MODS.set(Mods { ctrl: true, alt: true, ..Mods::default() });
        assert!(press(COMMA) && !keypad::is_open(), "the shortcut closes it");
        TEST_MODS.set(Mods::default());

        open();
        assert!(press(Q) && !keypad::is_open());
        assert_eq!(rig.text(), "‘", "a field that does not say what it takes");

        let takes = Rc::new(Cell::new(Some(IS_PASSWORD)));
        let source: ITfSource = rig.ctx.cast().unwrap();
        // SAFETY: as above.
        unsafe { source.AdviseSink(&ITfContextOwner::IID, &ITfContextOwner::from(Field { takes: takes.clone() })) }
            .unwrap();
        open();
        assert!(press(Q) && !keypad::is_open());
        assert_eq!(rig.text(), "‘", "a password field gets nothing");

        takes.set(None);
        open();
        assert!(down(Q, 0) && !keypad::is_open());
        assert!(down(Q, HELD), "the repeats of the key that typed stay away from the app");
        // SAFETY: as above.
        let asked =
            [0, HELD].map(|at| unsafe { sink.OnTestKeyDown(&rig.ctx, WPARAM(Q), LPARAM(at)) }.unwrap().as_bool());
        assert_eq!(asked, [false, false], "a new press after a release that went elsewhere is the app's");
        assert_eq!(rig.text(), "‘‘");

        open();
        assert!(press(PIN) && down(Q, 0) && down(Q, HELD) && keypad::is_open());
        up(Q);
        assert_eq!(rig.text(), "‘‘‘", "one press, one symbol");
        assert!(press(ESC) && !keypad::is_open() && !press(ESC), "Esc closes it, the next one is the app's");

        open();
        // SAFETY: as above.
        unsafe { rig.svc.to_interface::<ITfThreadFocusSink>().OnKillThreadFocus() }.unwrap();
        assert!(!keypad::is_open(), "it closes when the window loses the keyboard");

        rig.svc.key_queue.borrow_mut().push_back(QueuedKey::default());
        rig.svc.catching_up.set(true);
        assert!(down(Q, 0));
        assert_eq!(rig.svc.key_queue.borrow().len(), 1, "a key in the middle of a session leaves the held-back ones");
        rig.svc.catching_up.set(false);
        *rig.svc.thread_mgr.borrow_mut() = None;
    });
}
