use super::keyboard::rules::{OpenCloseAction, decide_openclose_change, should_preserve_simplified_hotkey};
use super::keypad::{preserve_shortcut, unpreserve_shortcut};
use super::mode::{
    GUID_PRESERVEDKEY_SIMPLIFIED, GUID_PRESERVEDKEY_SIMPLIFIED_UP, SIMPLIFIED_PRESERVED_KEY,
    SIMPLIFIED_PRESERVED_KEY_UP,
};
use super::{TextService_Impl, ctx_id, keyboard_elsewhere_now};
use crate::document::display::{DisplayEnum, DisplayInfo};
use crate::document::doc;
use crate::guard;
use crate::guids::{DISPLAY_ATTR_ACTIVE, DISPLAY_ATTR_COMPOSING};
use crate::input::cjk_spacing::LastCharKind;
use crate::link::client;
use crate::tsf::com_identity_key;
use crate::ui::candidate as cand;
use crate::ui::modehint;
use bopomola_protocol::ids::BENCH_BUILD;
use std::cell::Cell;
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, IEnumTfDisplayAttributeInfo, ITfCategoryMgr,
    ITfCompartmentEventSink, ITfCompartmentEventSink_Impl, ITfCompartmentMgr, ITfDisplayAttributeInfo,
    ITfDisplayAttributeProvider_Impl, ITfDocumentMgr, ITfKeyEventSink, ITfKeystrokeMgr, ITfLangBarItem,
    ITfLangBarItemButton, ITfLangBarItemMgr, ITfSource, ITfTextInputProcessor_Impl, ITfTextInputProcessorEx_Impl,
    ITfThreadFocusSink, ITfThreadMgr, ITfThreadMgrEventSink, TF_TMAE_SECUREMODE,
};
use windows_core::{Error, GUID, IUnknown, IUnknownImpl, Interface, Ref, Result};

impl TextService_Impl {
    fn activate(&self, ptim: Ref<'_, ITfThreadMgr>, tid: u32, flags: u32) -> Result<()> {
        self.deactivate()?;
        if flags & TF_TMAE_SECUREMODE != 0 {
            return Ok(());
        }
        self.guarded(|| {
            let mgr = ptim.ok()?.clone();
            self.tid.set(tid);
            *self.thread_mgr.borrow_mut() = Some(mgr.clone());
            if let Err(e) = self.advise(&mgr, tid) {
                self.unadvise();
                return Err(e);
            }
            self.active.set(true);
            // SAFETY: live interface.
            if let Ok(d) = unsafe { mgr.GetFocus() } {
                let key = com_identity_key(&d);
                *self.last_focus_dim.borrow_mut() = Some(d.clone());
                self.seen_dims.borrow_mut().push((key, d));
            }
            self.register_langbar(&mgr);
            Ok(())
        })
    }

    fn advise(&self, mgr: &ITfThreadMgr, tid: u32) -> Result<()> {
        // SAFETY: live interfaces; the sinks are this object's own interfaces.
        unsafe {
            let ks: ITfKeystrokeMgr = mgr.cast()?;
            match ks.AdviseKeyEventSink(tid, &self.to_interface::<ITfKeyEventSink>(), true) {
                Ok(()) => self.key_sink_on.set(true),
                // Windows refuses an unregistered text service here. The typing bench never registers it and hands over the keys itself.
                Err(_) if BENCH_BUILD => {}
                Err(e) => return Err(e),
            }
            if should_preserve_simplified_hotkey(
                client::may_connect(),
                client::may_menu_action(),
                client::allow_learning_process(),
            ) {
                let desc_down: Vec<u16> = "BopoMola Mini Toggle Simplified Output".encode_utf16().collect();
                if ks.PreserveKey(tid, &GUID_PRESERVEDKEY_SIMPLIFIED, &SIMPLIFIED_PRESERVED_KEY, &desc_down).is_ok() {
                    self.simplified_key_preserved.set(true);
                    let desc_up: Vec<u16> = "BopoMola Mini Toggle Simplified Output (Up)".encode_utf16().collect();
                    if ks
                        .PreserveKey(tid, &GUID_PRESERVEDKEY_SIMPLIFIED_UP, &SIMPLIFIED_PRESERVED_KEY_UP, &desc_up)
                        .is_ok()
                    {
                        self.simplified_key_up_preserved.set(true);
                    }
                }
            }
            preserve_shortcut(&ks, tid);
            let src: ITfSource = mgr.cast()?;
            let a: IUnknown = self.to_interface::<ITfThreadMgrEventSink>().cast()?;
            self.mgr_cookie.set(Some(src.AdviseSink(&ITfThreadMgrEventSink::IID, &a)?));
            let b: IUnknown = self.to_interface::<ITfThreadFocusSink>().cast()?;
            self.focus_cookie.set(Some(src.AdviseSink(&ITfThreadFocusSink::IID, &b)?));
            let cats: ITfCategoryMgr = CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
            self.atom.set(cats.RegisterGUID(&DISPLAY_ATTR_COMPOSING)?);
            self.atom_active.set(cats.RegisterGUID(&DISPLAY_ATTR_ACTIVE)?);
            self.set_open_val(mgr, tid, true);
            self.last_openclose.set(true);
            if let Ok(cm) = mgr.cast::<ITfCompartmentMgr>()
                && let Ok(comp) = cm.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE)
                && let Ok(oc_src) = comp.cast::<ITfSource>()
                && let Ok(sink) = self.to_interface::<ITfCompartmentEventSink>().cast::<IUnknown>()
                && let Ok(cookie) = oc_src.AdviseSink(&ITfCompartmentEventSink::IID, &sink)
            {
                *self.openclose_source.borrow_mut() = Some(oc_src);
                self.openclose_cookie.set(Some(cookie));
            }
        }
        Ok(())
    }

    /// Writes `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE` (`1` or `0`) under a re-entrancy guard on
    /// `reconciling_openclose`.
    pub(in crate::com::service) fn set_open_val(&self, mgr: &ITfThreadMgr, tid: u32, open: bool) {
        struct ReconcileGuard<'a>(&'a Cell<bool>, bool);
        impl Drop for ReconcileGuard<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _guard = ReconcileGuard(&self.reconciling_openclose, self.reconciling_openclose.replace(true));
        let Ok(cm) = mgr.cast::<ITfCompartmentMgr>() else { return };
        // SAFETY: live interfaces; a failure leaves the compartment as it was.
        let wrote_ok = unsafe {
            cm.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE)
                .and_then(|c| c.SetValue(tid, &VARIANT::from(if open { 1i32 } else { 0i32 })))
                .is_ok()
        };
        if wrote_ok {
            self.last_openclose.set(open);
            self.unattributed_close.set(false);
        }
    }

    /// Reads `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE` and reconciles `ascii_dims` + taskbar icon
    /// if the compartment changed externally without a prior `OnChange` call.
    pub(in crate::com::service) fn sync_observed_openclose(&self) -> bool {
        let open = self.keyboard_open();
        let prev = self.last_openclose.replace(open);
        if open != prev && self.comp.borrow().is_none() && !client::has_pending_key() {
            if open {
                self.unattributed_close.set(false);
                if let Some(d) = self.focused_dim() {
                    let _ = self.remove_ascii_dim(&d);
                }
            } else {
                let _ = self.take_external_close(self.thread_unfocused.get() || keyboard_elsewhere_now());
            }
            self.sync_langbar_icon(false);
        }
        open
    }

    /// After a composition finishes, if the focused document is still in `ascii_dims`, close `OPENCLOSE`.
    pub(in crate::com::service) fn sync_openclose_if_idle_ascii(&self) {
        if !self.active.get() || self.comp.borrow().is_some() || client::has_pending_key() {
            return;
        }
        if self.keyboard_open()
            && self.focused_dim().is_some_and(|d| self.is_ascii_dim(&d))
            && let Some(mgr) = self.thread_mgr.borrow().clone()
        {
            self.set_open_val(&mgr, self.tid.get(), false);
        }
    }

    /// Opens the keyboard the first time a document gets focus, or restores a seen document's saved mode.
    pub(in crate::com::service) fn open_if_new(&self, dim: Option<&ITfDocumentMgr>, sync_existing_doc: bool) {
        if !self.active.get() {
            return;
        }
        let Some(m) = self.thread_mgr.borrow().clone() else { return };
        // SAFETY: live interface.
        let focus = match dim {
            Some(d) => Some(d.clone()),
            None => unsafe { m.GetFocus() }.ok(),
        };
        let Some(d) = focus else { return };
        let key = com_identity_key(&d);
        let new = !self.seen_dims.borrow().iter().any(|(k, _)| *k == key);
        if new {
            let _ = self.remove_ascii_dim(&d);
            self.seen_dims.borrow_mut().push((key, d));
            self.set_open_val(&m, self.tid.get(), true);
        } else if sync_existing_doc {
            let want_open = !self.is_ascii_dim(&d);
            if self.keyboard_open() != want_open {
                self.set_open_val(&m, self.tid.get(), want_open);
            } else {
                self.last_openclose.set(want_open);
                self.unattributed_close.set(false);
            }
        }
    }

    fn unadvise(&self) {
        self.unadvise_layout_sink();
        let oc_src = self.openclose_source.borrow_mut().take();
        let oc_cookie = self.openclose_cookie.take();
        if let (Some(src), Some(cookie)) = (oc_src, oc_cookie) {
            // SAFETY: live `ITfSource` on `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE`; zero `RefCell` borrows held.
            unsafe {
                let _ = src.UnadviseSink(cookie);
            }
        }
        let mgr = self.thread_mgr.borrow().clone();
        let old_langbar = self.langbar.borrow_mut().take();
        if let Some(btn) = old_langbar {
            if let Some(mgr_ref) = mgr.as_ref()
                && let Ok(lbm) = mgr_ref.cast::<ITfLangBarItemMgr>()
            {
                let item: ITfLangBarItem = btn.to_interface::<ITfLangBarItemButton>().into();
                // SAFETY: live `ITfLangBarItemMgr` and live COM `ITfLangBarItem`; zero `RefCell` borrows held.
                unsafe {
                    let _ = lbm.RemoveItem(&item);
                }
            }
            btn.detach();
        }
        let Some(mgr) = mgr else { return };
        // SAFETY: live interfaces; failures at teardown are ignored.
        unsafe {
            if let Ok(src) = mgr.cast::<ITfSource>() {
                if let Some(c) = self.focus_cookie.take() {
                    let _ = src.UnadviseSink(c);
                }
                if let Some(c) = self.mgr_cookie.take() {
                    let _ = src.UnadviseSink(c);
                }
            }
            let unpreserve_down = self.simplified_key_preserved.replace(false);
            let unpreserve_up = self.simplified_key_up_preserved.replace(false);
            if (unpreserve_down || unpreserve_up)
                && let Ok(ks) = mgr.cast::<ITfKeystrokeMgr>()
            {
                if unpreserve_up {
                    let _ = ks.UnpreserveKey(&GUID_PRESERVEDKEY_SIMPLIFIED_UP, &SIMPLIFIED_PRESERVED_KEY_UP);
                }
                if unpreserve_down {
                    let _ = ks.UnpreserveKey(&GUID_PRESERVEDKEY_SIMPLIFIED, &SIMPLIFIED_PRESERVED_KEY);
                }
            }
            if let Ok(ks) = mgr.cast::<ITfKeystrokeMgr>() {
                unpreserve_shortcut(&ks);
            }
            if self.key_sink_on.replace(false)
                && let Ok(ks) = mgr.cast::<ITfKeystrokeMgr>()
            {
                let _ = ks.UnadviseKeyEventSink(self.tid.get());
            }
        }
    }

    /// Ends this instance's own composition in its own context and tells the host to let go of it.
    pub(in crate::com::service) fn end_own_composition(&self) {
        self.clear_null_focus_defer();
        let open = self.comp.borrow_mut().take();
        let pending_ctx = self.pending_ctx.borrow_mut().take();
        *self.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        self.clear_anchor_cache();
        self.clear_layout_retry();
        let release_ctx = open.as_ref().map(|c| ctx_id(&c.ctx)).or_else(|| pending_ctx.as_ref().map(ctx_id));
        self.abandon_pending_key(release_ctx);
        if let Some(c) = open {
            doc::end_composition_later(self.tid.get(), c);
        }
        self.cand_closed();
        self.poll_ended();
        self.unadvise_layout_sink();
    }

    pub(in crate::com::service) fn deactivate(&self) -> Result<()> {
        self.guarded(|| {
            if !self.active.get() && self.thread_mgr.borrow().is_none() {
                return Ok(());
            }
            self.clear_null_focus_defer();
            self.thread_unfocused.set(false);
            self.unattributed_close.set(false);
            self.end_own_composition();
            self.clear_anchor_cache();
            self.clear_layout_retry();
            self.shift_tap.borrow_mut().interrupt();
            self.idle_hint.borrow_mut().on_focus_or_deactivate();
            self.last_char_kind.set(LastCharKind::Unknown);
            self.last_field_sensitive.set(false);
            self.langbar_sync_pending.set(false);
            self.simplified_hotkey_held.set(None);
            self.keypad_held.set(None);
            self.close_keypad();
            cand::destroy();
            self.kill_present_timer();
            self.kill_inertia_timer();
            self.kill_layout_unadvise_timer();
            modehint::destroy();
            self.unadvise();
            client::close();
            let old_seen = std::mem::take(&mut *self.seen_dims.borrow_mut());
            let old_ascii = std::mem::take(&mut *self.ascii_dims.borrow_mut());
            let old_full_width = std::mem::take(&mut *self.full_width_dims.borrow_mut());
            let old_last = self.last_focus_dim.borrow_mut().take();
            let old_mgr = self.thread_mgr.borrow_mut().take();
            drop((old_seen, old_ascii, old_full_width, old_last, old_mgr));
            self.last_openclose.set(true);
            self.active.set(false);
            Ok(())
        })
    }
}

impl ITfTextInputProcessor_Impl for TextService_Impl {
    fn Activate(&self, ptim: Ref<'_, ITfThreadMgr>, tid: u32) -> Result<()> {
        self.activate(ptim, tid, 0)
    }
    fn Deactivate(&self) -> Result<()> {
        self.deactivate()
    }
}

impl ITfTextInputProcessorEx_Impl for TextService_Impl {
    fn ActivateEx(&self, ptim: Ref<'_, ITfThreadMgr>, tid: u32, dwflags: u32) -> Result<()> {
        self.activate(ptim, tid, dwflags)
    }
}

impl ITfCompartmentEventSink_Impl for TextService_Impl {
    fn OnChange(&self, rguid: *const GUID) -> Result<()> {
        self.guarded(|| {
            if rguid.is_null() {
                return Ok(());
            }
            // SAFETY: checked non-null; TSF passes a valid GUID pointer.
            let guid = unsafe { *rguid };
            if guid != GUID_COMPARTMENT_KEYBOARD_OPENCLOSE {
                return Ok(());
            }
            if !self.active.get() || self.reconciling_openclose.get() {
                return Ok(());
            }
            let open = self.keyboard_open();
            self.last_openclose.set(open);
            if open {
                self.unattributed_close.set(false);
            } else {
                self.close_keypad();
            }
            let composing = self.comp.borrow().is_some();
            let has_pending_key = client::has_pending_key();
            let thread_unfocused = self.thread_unfocused.get() || keyboard_elsewhere_now();
            match decide_openclose_change(open, composing, has_pending_key, thread_unfocused) {
                OpenCloseAction::ChineseIdle => {
                    if let Some(d) = self.focused_dim() {
                        let _ = self.remove_ascii_dim(&d);
                        // SAFETY: live `ITfDocumentMgr`; zero `RefCell` borrows held.
                        if let Ok(ctx) = unsafe { d.GetTop() }
                            && Self::context_usable(&ctx)
                        {
                            self.show_idle_mode_hint(&ctx, false);
                        }
                    }
                    self.idle_hint.borrow_mut().on_toggle_shown(client::now_ms());
                    self.sync_langbar_icon(false);
                }
                OpenCloseAction::EnglishIdle => {
                    if let Some(d) = self.take_external_close(thread_unfocused) {
                        // SAFETY: live `ITfDocumentMgr`; zero `RefCell` borrows held.
                        if let Ok(ctx) = unsafe { d.GetTop() }
                            && Self::context_usable(&ctx)
                        {
                            self.show_idle_mode_hint(&ctx, true);
                        }
                        self.idle_hint.borrow_mut().on_toggle_shown(client::now_ms());
                    }
                    self.sync_langbar_icon(false);
                }
                OpenCloseAction::IconOnly => {
                    if !open && thread_unfocused {
                        self.unattributed_close.set(true);
                    }
                    self.sync_langbar_icon(false);
                }
            }
            Ok(())
        })
    }
}

impl ITfDisplayAttributeProvider_Impl for TextService_Impl {
    fn EnumDisplayAttributeInfo(&self) -> Result<IEnumTfDisplayAttributeInfo> {
        guard::com(|| Ok(DisplayEnum::new().into()))
    }
    fn GetDisplayAttributeInfo(&self, guid: *const GUID) -> Result<ITfDisplayAttributeInfo> {
        guard::com(|| {
            if guid.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            // SAFETY: checked non-null; TSF passes a valid GUID pointer.
            let g = unsafe { *guid };
            if g == DISPLAY_ATTR_COMPOSING {
                Ok(DisplayInfo::composing().into())
            } else if g == DISPLAY_ATTR_ACTIVE {
                Ok(DisplayInfo::active().into())
            } else {
                Err(Error::from_hresult(E_INVALIDARG))
            }
        })
    }
}
