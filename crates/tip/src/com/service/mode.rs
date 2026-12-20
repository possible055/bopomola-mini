use super::candidates::capture_action;
use super::keyboard::pending::{should_ignore_langbar_ascii_toggle, Outcome};
use super::keyboard::rules::{
    ascii_on_last_config, decide_simplified_hotkey_key_down, decide_simplified_hotkey_post_privacy,
    eval_simplified_hotkey_privacy, is_simplified_hotkey_held, mode_hint_enabled, note_deferred_langbar_sync,
    run_toggle_doc_english_mode, should_show_simplified_popup, simplified_hotkey_eligible, simplified_state_mismatched,
    take_deferred_langbar_sync, SimplifiedHotkeyKeyDownAction, SimplifiedHotkeyPostPrivacyAction, ToggleDocModePort,
};
use super::{ctx_id, end_stale, read_mods, TextService_Impl};
use crate::document::doc;
use crate::input::appinfo;
use crate::input::cjk_spacing::{self, LastCharKind};
use crate::input::keys::{self, Mods};
use crate::link::client::{self, Reply};
use crate::tsf::same_com_identity;
use crate::ui::candidate as cand;
use crate::ui::langbar::{self, LangBarButton, LearningPause};
use crate::ui::modehint;
use std::cell::Cell;
use std::rc::Rc;
use windows::Win32::UI::TextServices::{
    ITfCompositionSink, ITfContext, ITfDocumentMgr, ITfLangBarItem, ITfLangBarItemButton, ITfLangBarItemMgr,
    ITfThreadMgr, TF_MOD_ALT, TF_MOD_CONTROL, TF_MOD_ON_KEYUP, TF_PRESERVEDKEY,
};
use windows_core::{ComObject, IUnknownImpl, Interface, Ref, Result, GUID};

/// Compile-time `ITfKeystrokeMgr::PreserveKey` GUIDs for `Ctrl+Alt+G` (unique to BopoMola Mini).
pub(in crate::com::service) const GUID_PRESERVEDKEY_SIMPLIFIED: GUID =
    GUID::from_u128(0xe9a8ce39_5414_40a8_b5a7_93300f5165d8);
pub(in crate::com::service) const GUID_PRESERVEDKEY_SIMPLIFIED_UP: GUID =
    GUID::from_u128(0xc0b6a12e_808d_4397_960e_1a88dcb030b5);
pub(in crate::com::service) const SIMPLIFIED_PRESERVED_KEY: TF_PRESERVEDKEY =
    TF_PRESERVEDKEY { uVKey: keys::VK_G, uModifiers: TF_MOD_CONTROL | TF_MOD_ALT };
pub(in crate::com::service) const SIMPLIFIED_PRESERVED_KEY_UP: TF_PRESERVEDKEY =
    TF_PRESERVEDKEY { uVKey: keys::VK_G, uModifiers: TF_MOD_CONTROL | TF_MOD_ALT | TF_MOD_ON_KEYUP };

impl TextService_Impl {
    /// The core's candidate window / prediction row is gone, or the composition it belonged to ended.
    pub(in crate::com::service) fn cand_closed(&self) {
        self.page_keys_open.set(false);
        self.sel_open.set(false);
        self.invalidate_presentation();
        self.clear_layout_retry();
        self.kill_inertia_timer();
        if let Ok(mut pr) = self.presentation.try_borrow_mut() {
            pr.clear_inertia();
        }
        cand::hide();
    }

    pub(in crate::com::service) fn cjk_spacing_active(&self) -> bool {
        self.active.get()
            && client::last_config().is_some_and(|c| c.cjk_spacing)
            && !cjk_spacing::host_excluded()
            && appinfo::process_info().is_some_and(|i| !i.privacy_blocked)
    }

    pub(in crate::com::service) fn ascii_on_cfg(&self) -> bool {
        ascii_on_last_config()
    }

    pub(in crate::com::service) fn is_seen_dim(&self, dim: &ITfDocumentMgr) -> bool {
        self.seen_dims.borrow().iter().any(|x| same_com_identity(x, dim))
    }

    fn toggle_ascii_dim(&self, dim: &ITfDocumentMgr) -> bool {
        let mut dims = self.ascii_dims.borrow_mut();
        if let Some(pos) = dims.iter().position(|x| same_com_identity(x, dim)) {
            dims.remove(pos);
            false
        } else {
            dims.push(dim.clone());
            true
        }
    }

    pub(in crate::com::service) fn add_ascii_dim(&self, dim: &ITfDocumentMgr) {
        let mut dims = self.ascii_dims.borrow_mut();
        if !dims.iter().any(|x| same_com_identity(x, dim)) {
            dims.push(dim.clone());
        }
    }

    pub(in crate::com::service) fn remove_ascii_dim(&self, dim: &ITfDocumentMgr) -> bool {
        let mut dims = self.ascii_dims.borrow_mut();
        if let Some(pos) = dims.iter().position(|x| same_com_identity(x, dim)) {
            dims.remove(pos);
            true
        } else {
            false
        }
    }

    fn current_ascii_mode(&self) -> bool {
        !self.keyboard_open() || self.focused_dim().is_some_and(|d| self.is_ascii_dim(&d))
    }

    pub(in crate::com::service) fn show_idle_mode_hint(&self, ctx: &ITfContext, ascii: bool) {
        if !mode_hint_enabled(client::last_config()) {
            return;
        }
        let target = Rc::new(Cell::new(None));
        let (t2, ctx2) = (target.clone(), ctx.clone());
        let granted = doc::request(ctx, self.tid.get(), doc::SYNC_READ, move |ec| {
            t2.set(modehint::capture_from_context(ec, &ctx2, None));
            Ok(())
        });
        if granted.is_ok() {
            if let Some(hint_target) = target.take() {
                modehint::show(hint_target, ascii);
            }
        }
    }

    pub(in crate::com::service) fn maybe_show_passthrough_idle_hint(
        &self,
        ctx: &ITfContext,
        vk: u32,
        mods: Mods,
        ascii: bool,
    ) {
        if !keys::is_typing_key(vk, mods) {
            return;
        }
        let shift_toggle_on = client::last_config().is_some_and(|c| c.shift_toggle);
        let composing_now = self.comp.borrow().is_some() || self.sel_open.get() || client::has_pending_key();
        if self.idle_hint.borrow_mut().on_typing_key(shift_toggle_on, composing_now, client::now_ms()) {
            self.show_idle_mode_hint(ctx, ascii);
        }
    }

    /// Registers the taskbar mode indicator button (`GUID_LBI_INPUTMODE`) when permitted by `S6`.
    pub(in crate::com::service) fn register_langbar(&self, mgr: &ITfThreadMgr) {
        if !langbar::process_may_register_langbar() {
            return;
        }
        let Ok(lbm) = mgr.cast::<ITfLangBarItemMgr>() else {
            return;
        };
        let initial_ascii = self.current_ascii_mode();
        let initial_simplified = client::last_config().is_some_and(|c| c.simplified_output);
        let btn = ComObject::new(LangBarButton::new(self.to_object(), initial_ascii, initial_simplified));
        let item: ITfLangBarItem = btn.to_interface::<ITfLangBarItemButton>().into();
        // SAFETY: live `ITfLangBarItemMgr` and live COM `ITfLangBarItem`.
        let added = unsafe { lbm.AddItem(&item) };
        if added.is_ok() {
            btn.register_thread_active();
            *self.langbar.borrow_mut() = Some(btn);
        } else {
            btn.detach();
        }
    }

    fn cached_langbar_simplified(&self) -> Option<bool> {
        self.langbar.try_borrow().ok().and_then(|slot| slot.as_ref().and_then(|b| b.cached_simplified()))
    }

    /// Synchronizes the taskbar icon and tooltip with the focused document's current mode (zero borrow across `OnUpdate`).
    pub(crate) fn sync_langbar_icon(&self, force_notify: bool) {
        self.langbar_sync_pending.set(false);
        let btn = self.langbar.try_borrow().ok().and_then(|slot| slot.clone());
        if let Some(btn) = btn {
            let simplified = client::last_config().is_some_and(|c| c.simplified_output);
            btn.sync_state(self.current_ascii_mode(), simplified, force_notify);
        }
    }

    pub(in crate::com::service) fn sync_langbar_if_simplified_mismatched(&self) {
        let latest = client::last_config().is_some_and(|c| c.simplified_output);
        if simplified_state_mismatched(self.cached_langbar_simplified(), latest) {
            self.sync_langbar_icon(false);
        }
    }

    pub(in crate::com::service) fn note_langbar_sync_if_mismatched(&self) {
        let latest = client::last_config().is_some_and(|c| c.simplified_output);
        let _ = note_deferred_langbar_sync(&self.langbar_sync_pending, self.cached_langbar_simplified(), latest);
    }

    pub(in crate::com::service) fn flush_pending_langbar_sync(&self) {
        let latest = client::last_config().is_some_and(|c| c.simplified_output);
        if take_deferred_langbar_sync(&self.langbar_sync_pending, self.cached_langbar_simplified(), latest) {
            self.sync_langbar_icon(false);
        }
    }

    pub(in crate::com::service) fn is_simplified_hotkey_eligible(&self, ctx: &ITfContext) -> bool {
        if !client::may_connect()
            || !client::may_menu_action()
            || !client::allow_learning_process()
            || client::version_mismatch()
        {
            return false;
        }
        // SAFETY: live `ITfContext`; read-only TSF view/window query.
        let edit_kind = unsafe { crate::input::privacy_gate::classify_context_edit(ctx) };
        simplified_hotkey_eligible(true, true, true, false, edit_kind)
    }

    pub(in crate::com::service) fn handle_simplified_hotkey_down(
        &self,
        ctx: &ITfContext,
        lparam_repeat: bool,
    ) -> Result<bool> {
        let now = client::now_ms();
        let held_repeat = is_simplified_hotkey_held(self.simplified_hotkey_held.get(), now);
        match decide_simplified_hotkey_key_down(self.is_simplified_hotkey_eligible(ctx), held_repeat) {
            SimplifiedHotkeyKeyDownAction::IneligiblePass => {
                self.simplified_hotkey_held.set(None);
                self.last_char_kind.set(LastCharKind::Unknown);
                return Ok(false);
            }
            SimplifiedHotkeyKeyDownAction::RepeatEat => {
                self.simplified_hotkey_held.set(Some(now));
                return Ok(true);
            }
            SimplifiedHotkeyKeyDownAction::ProceedToPrivacyGate => {}
        }
        let sampled = Rc::new(Cell::new(None));
        let target = Rc::new(Cell::new(None));
        let (s2, t2, ctx2) = (sampled.clone(), target.clone(), ctx.clone());
        let svc = self.to_object();
        let granted = doc::request(ctx, self.tid.get(), doc::SYNC_READ, move |ec| {
            let svc = svc.get();
            let comp_owned = svc.comp.try_borrow().ok().and_then(|slot| slot.clone());
            let matching_comp = comp_owned.filter(|c| same_com_identity(&c.ctx, &ctx2)).map(|c| c.composition);
            let comp_range = matching_comp.as_ref().and_then(|comp| {
                // SAFETY: live composition verified to belong to `ctx2` in `ec`.
                unsafe { comp.GetRange().ok() }
            });
            // SAFETY: `ec` is the active read edit session for `ctx2`.
            let verdict = unsafe { crate::input::privacy_gate::sample_context(ec, &ctx2, comp_range.as_ref()) };
            s2.set(Some(verdict));
            if !verdict.blocks_hint() {
                t2.set(modehint::capture_from_context(ec, &ctx2, matching_comp.as_ref()));
            }
            Ok(())
        });
        let privacy = eval_simplified_hotkey_privacy(granted.is_ok(), sampled.get());
        if let Some(sens) = privacy.field_sensitive {
            self.last_field_sensitive.set(sens);
        }
        if privacy.reset_last_char_kind {
            self.last_char_kind.set(LastCharKind::Unknown);
        }
        match decide_simplified_hotkey_post_privacy(privacy.allow_toggle, lparam_repeat) {
            SimplifiedHotkeyPostPrivacyAction::DenyPass => {
                self.simplified_hotkey_held.set(None);
                return Ok(false);
            }
            SimplifiedHotkeyPostPrivacyAction::RepeatEatNoIpc => {
                self.simplified_hotkey_held.set(Some(now));
                return Ok(true);
            }
            SimplifiedHotkeyPostPrivacyAction::ToggleAndEat => {}
        }
        self.simplified_hotkey_held.set(Some(now));
        match client::menu_action_with_prev(bopomola_protocol::MenuAction::ToggleSimplifiedOutput) {
            Some((prev_simplified, cfg)) => {
                if self.active.get() {
                    self.sync_langbar_icon(true);
                    if cfg.mode_hint && should_show_simplified_popup(prev_simplified, cfg.simplified_output) {
                        if let Some(hint_target) = target.take() {
                            modehint::show_simplified(hint_target, cfg.simplified_output);
                        }
                    }
                }
            }
            None => {
                if self.active.get() {
                    self.sync_langbar_if_simplified_mismatched();
                }
            }
        }
        Ok(true)
    }

    pub(in crate::com::service) fn preserved_key(&self, pic: Ref<'_, ITfContext>, rguid: *const GUID) -> Result<bool> {
        if rguid.is_null() {
            return Ok(false);
        }
        // SAFETY: checked non-null; TSF passes a valid GUID pointer.
        let guid = unsafe { *rguid };
        if guid == GUID_PRESERVEDKEY_SIMPLIFIED_UP {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        }
        if guid != GUID_PRESERVEDKEY_SIMPLIFIED {
            return Ok(false);
        }
        self.shift_tap.borrow_mut().interrupt();
        if !self.active.get() || client::blocked() {
            self.simplified_hotkey_held.set(None);
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if client::has_pending_key() {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        }
        let Ok(ctx) = pic.ok() else {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        };
        let ctx = ctx.clone();
        self.on_key_focus_reconcile(&ctx);
        let _ = self.sync_observed_openclose();
        if !Self::context_usable(&ctx) {
            self.simplified_hotkey_held.set(None);
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if !keys::is_simplified_hotkey(keys::VK_G, read_mods()) {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        }
        self.handle_simplified_hotkey_down(&ctx, false)
    }

    /// Shared mode-toggle entry point for both taskbar `OnClick` and lone Shift release (WIN-SHIFT-TOGGLE §2.1).
    pub(in crate::com::service) fn toggle_doc_english_mode(&self, dim: &ITfDocumentMgr, ctx_opt: Option<&ITfContext>) {
        if should_ignore_langbar_ascii_toggle(self.active.get(), client::blocked(), client::has_pending_key()) {
            return;
        }
        let _ = self.sync_observed_openclose();
        struct RealToggleDocPort<'a> {
            svc: &'a TextService_Impl,
            dim: &'a ITfDocumentMgr,
            ctx_opt: Option<&'a ITfContext>,
        }
        impl ToggleDocModePort for RealToggleDocPort<'_> {
            fn keyboard_open(&self) -> bool {
                self.svc.keyboard_open()
            }
            fn set_keyboard_open(&mut self, open: bool) {
                if let Some(mgr) = self.svc.thread_mgr.borrow().clone() {
                    let _ = self.svc.set_open_val(&mgr, self.svc.tid.get(), open);
                }
            }
            fn remove_ascii_dim(&mut self) -> bool {
                self.svc.remove_ascii_dim(self.dim)
            }
            fn add_ascii_dim(&mut self) {
                self.svc.add_ascii_dim(self.dim);
            }
            fn toggle_ascii_dim(&mut self) -> bool {
                self.svc.toggle_ascii_dim(self.dim)
            }
            fn has_comp(&self) -> bool {
                self.svc.comp.borrow().is_some()
            }
            fn sync_read_show_hint(&mut self, ascii: bool) {
                if let Some(ctx) = self.ctx_opt {
                    self.svc.show_idle_mode_hint(ctx, ascii);
                }
            }
            fn sync_write_set_ascii(&mut self, new_on: bool) -> std::result::Result<(), ()> {
                let Some(ctx) = self.svc.comp.borrow().as_ref().map(|c| c.ctx.clone()) else {
                    return Ok(());
                };
                self.svc.poller.borrow_mut().key();
                self.svc.invalidate_presentation();
                let tid = self.svc.tid.get();
                let me = ctx_id(&ctx);
                let atoms = self.svc.atoms();
                let sink: ITfCompositionSink = self.svc.to_interface();
                let svc = self.svc.to_object();
                let spacing_on = self.svc.cjk_spacing_active();
                let outcome = Rc::new(Cell::new(Outcome::default()));
                let (o2, ctx2) = (outcome.clone(), ctx.clone());
                let granted = doc::request(&ctx, tid, doc::SYNC_WRITE, move |ec| {
                    let svc = svc.get();
                    let end_stale_local = || {
                        let stale = svc.comp.borrow_mut().take();
                        *svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                        svc.clear_anchor_cache();
                        svc.clear_layout_retry();
                        if let Some(s) = stale {
                            end_stale(ec, &ctx2, tid, s);
                        }
                        svc.last_char_kind.set(LastCharKind::Unknown);
                    };
                    let out = match client::set_ascii(me, new_on) {
                        Reply::Out(o) => o,
                        Reply::Pass | Reply::Pending => {
                            end_stale_local();
                            o2.set(Outcome { pass: true, ..Default::default() });
                            return Ok(());
                        }
                    };
                    if out.took_over {
                        end_stale_local();
                    }
                    if out.core_error {
                        o2.set(Outcome { ran: true, ..Default::default() });
                        return Ok(());
                    }
                    let mut kind = svc.last_char_kind.get();
                    match svc.apply_doc(ec, &ctx2, &sink, atoms, &out, spacing_on, &mut kind) {
                        Ok(hl_applied) => {
                            svc.last_char_kind.set(kind);
                            svc.record_last_preedit(&out, hl_applied);
                        }
                        Err(_) => {
                            let open = svc.comp.borrow_mut().take();
                            *svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                            svc.clear_anchor_cache();
                            svc.clear_layout_retry();
                            if let Some(c) = open {
                                let _ = doc::end_composition(ec, &c);
                            }
                            svc.last_char_kind.set(LastCharKind::Unknown);
                            client::release(me);
                            o2.set(Outcome { ran: true, ..Default::default() });
                            return Ok(());
                        }
                    }
                    let page_keys_open = keys::page_keys_open(&out);
                    let sel_open = out.candidate_selected >= 0;
                    let action = capture_action(ec, &ctx2, &svc.comp, &svc.last_anchor, &out, false);
                    let comp = svc.comp.borrow().clone();
                    let mode_hint = modehint::capture_from_context(ec, &ctx2, comp.as_ref().map(|c| &c.composition));
                    o2.set(Outcome {
                        ran: true,
                        page_keys_open,
                        sel_open,
                        action,
                        mode_hint,
                        pending: out.pending,
                        pred_pending: out.pred_pending,
                        ..Default::default()
                    });
                    Ok(())
                });
                if granted.is_err() {
                    return Err(());
                }
                let o = outcome.take();
                if o.pass {
                    self.svc.cand_closed();
                    self.svc.poll_ended();
                    self.svc.sync_layout_sink_for_comp();
                    return Ok(());
                }
                if o.ran {
                    cand::prewarm();
                    self.svc.page_keys_open.set(o.page_keys_open);
                    self.svc.sel_open.set(o.sel_open);
                    self.svc.apply_row_action(o.action);
                    let comp_open = self.svc.comp.borrow().is_some();
                    self.svc.poller.borrow_mut().key_answered(
                        o.pending && comp_open,
                        o.pred_pending && comp_open,
                        client::now_ms(),
                    );
                    self.svc.poll_sync();
                    self.svc.sync_layout_sink_for_comp();
                }
                if let Some(hint_target) = o.mode_hint {
                    if mode_hint_enabled(client::last_config()) {
                        modehint::show(hint_target, new_on);
                    }
                }
                Ok(())
            }
            fn on_toggle_shown(&mut self) {
                self.svc.idle_hint.borrow_mut().on_toggle_shown(client::now_ms());
            }
            fn sync_langbar_icon(&mut self) {
                self.svc.sync_langbar_icon(false);
            }
        }
        let mut port = RealToggleDocPort { svc: self, dim, ctx_opt };
        run_toggle_doc_english_mode(&mut port);
    }

    /// Left-click handler from `LangBarButton::OnClick` (WIN-W12 §1.1, S10).
    pub(crate) fn toggle_ascii_from_langbar(&self) {
        if should_ignore_langbar_ascii_toggle(self.active.get(), client::blocked(), client::has_pending_key()) {
            return;
        }
        if let Some(dim) = self.focused_dim() {
            // SAFETY: live `ITfDocumentMgr`; zero `RefCell` borrow held.
            let top_ctx = unsafe { dim.GetTop() }.ok();
            let hint_ctx = top_ctx.as_ref().filter(|ctx| Self::context_usable(ctx));
            self.toggle_doc_english_mode(&dim, hint_ctx);
        } else if self.comp.borrow().is_none() {
            if let Some(mgr) = self.thread_mgr.borrow().clone() {
                let want_open = !self.keyboard_open();
                let _ = self.set_open_val(&mgr, self.tid.get(), want_open);
                self.idle_hint.borrow_mut().on_toggle_shown(client::now_ms());
                self.sync_langbar_icon(true);
            }
        }
    }

    /// Samples whether personal learning is paused for the active field or host process (`InitMenu` Item 1, WIN-W12 §1.2).
    pub(crate) fn sample_learning_pause_for_menu(&self) -> LearningPause {
        let mut field_sensitive = self.last_field_sensitive.get();
        if let Some(dim) = self.focused_dim() {
            // SAFETY: live `ITfDocumentMgr`; zero `RefCell` borrows held.
            if let Ok(ctx) = unsafe { dim.GetTop() } {
                // SAFETY: live `ITfContext`; read-only TSF view/window query.
                if unsafe { crate::input::privacy_gate::classify_context_edit(&ctx) }
                    == crate::input::privacy_gate::HwndEditKind::Password
                {
                    self.last_field_sensitive.set(true);
                    return LearningPause::SecureInput;
                }
                let sampled = Rc::new(Cell::new(None));
                let (s2, ctx2) = (sampled.clone(), ctx.clone());
                let svc = self.to_object();
                let granted = doc::request(&ctx, self.tid.get(), doc::SYNC_READ, move |ec| {
                    let svc = svc.get();
                    let comp_range = svc.comp.borrow().as_ref().and_then(|c| {
                        if c.ctx.as_raw() != ctx2.as_raw() {
                            return None;
                        }
                        // SAFETY: live composition verified to belong to `ctx2` in `ec`.
                        unsafe { c.composition.GetRange().ok() }
                    });
                    // SAFETY: `ec` is the active read edit session for `ctx2`.
                    let verdict = unsafe { crate::input::privacy_gate::sample_context(ec, &ctx2, comp_range.as_ref()) };
                    s2.set(Some(!verdict.allow_learning));
                    Ok(())
                });
                if granted.is_ok() {
                    if let Some(sens) = sampled.get() {
                        self.last_field_sensitive.set(sens);
                        field_sensitive = sens;
                    }
                }
            }
        }
        if field_sensitive {
            LearningPause::SecureInput
        } else if !client::allow_learning_process() {
            LearningPause::ThisApp
        } else {
            LearningPause::None
        }
    }
}
