use super::TextService_Impl;
use super::keyboard::rules::{
    NULL_FOCUS_GRACE_MS, NullFocusReturnAction, decide_null_focus_return, focus_doc_switched,
    key_restores_doc_openclose, open_awaits_read_back, should_defer_null_focus, should_record_external_english,
    should_restore_doc_openclose, was_null_focus_deferred,
};
use crate::input::cjk_spacing::LastCharKind;
use crate::link::client;
use crate::tsf::{com_identity_key, same_com_identity};
use crate::ui::modehint;
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::TextServices::{
    ITfContext, ITfDocumentMgr, ITfThreadFocusSink_Impl, ITfThreadMgrEventSink_Impl,
};
use windows::Win32::UI::WindowsAndMessaging::{GetWindowThreadProcessId, IsWindow};
use windows_core::{Ref, Result};

impl TextService_Impl {
    /// Fired when `NULL_FOCUS_GRACE_MS` elapsed after `OnSetFocus(NULL)` without returning to the same doc+context.
    pub(in crate::com::service) fn flush_null_focus_timeout(&self) {
        let _ = self.guarded(|| {
            modehint::hide();
            self.end_own_composition();
            self.close_keypad();
            self.sync_openclose_if_idle_ascii();
            self.sync_langbar_icon(false);
            Ok(())
        });
    }

    /// Returns `true` iff any live composition or `pending_ctx` belongs to `ctx`.
    fn active_comp_matches_ctx(&self, ctx: &ITfContext) -> bool {
        if let Some(c) = self.comp.borrow().as_ref() {
            return same_com_identity(&c.ctx, ctx);
        }
        if let Some(pc) = self.pending_ctx.borrow().as_ref() {
            return same_com_identity(pc, ctx);
        }
        false
    }

    /// Called on entering `test_key_down` / `key_down`: clears `thread_unfocused`, resolves pending
    /// `OnSetFocus(NULL)` deferral, and restores the document's saved mode into `OPENCLOSE` if needed.
    pub(in crate::com::service) fn on_key_focus_reconcile(&self, ctx: &ITfContext) {
        let returning = self.thread_unfocused.replace(false);
        let was_armed = self.cancel_null_focus_timer();
        if (was_armed || self.null_focus_since_ms.get().is_some()) && !self.active_comp_matches_ctx(ctx) {
            self.null_focus_since_ms.set(None);
            self.end_own_composition();
        }
        let owed_elsewhere = self.pending_ctx.borrow().as_ref().is_some_and(|c| !same_com_identity(c, ctx));
        if owed_elsewhere {
            self.end_own_composition();
        }
        if !self.active.get() {
            return;
        }
        let composing = self.comp.borrow().is_some();
        if key_restores_doc_openclose(returning, self.unattributed_close.get(), composing, client::has_pending_key())
            && let Some(d) = self.doc_mgr_for(ctx)
        {
            if open_awaits_read_back(self.keyboard_open(), self.last_openclose.get()) {
                self.last_openclose.set(true);
                self.unattributed_close.set(false);
                let _ = self.remove_ascii_dim(&d);
            }
            self.open_if_new(Some(&d), true);
            self.sync_langbar_icon(false);
        }
    }

    pub(in crate::com::service) fn focused_dim(&self) -> Option<ITfDocumentMgr> {
        let mgr = self.thread_mgr.borrow().clone();
        if let Some(m) = mgr {
            // SAFETY: live interface; `thread_mgr` borrow dropped before COM call.
            if let Ok(d) = unsafe { m.GetFocus() } {
                return Some(d);
            }
        }
        self.last_focus_dim.borrow().clone()
    }

    /// The document that holds the TSF focus right now (never falls back to `last_focus_dim`).
    fn tsf_focus_dim(&self) -> Option<ITfDocumentMgr> {
        let mgr = self.thread_mgr.borrow().clone()?;
        // SAFETY: live interface; `thread_mgr` borrow dropped before COM call.
        unsafe { mgr.GetFocus() }.ok()
    }

    /// Files an `OPENCLOSE = 0` that this text service did not write.
    pub(in crate::com::service) fn take_external_close(&self, thread_unfocused: bool) -> Option<ITfDocumentMgr> {
        let dim =
            self.tsf_focus_dim().filter(|d| should_record_external_english(self.is_seen_dim(d), thread_unfocused));
        if let Some(d) = dim.as_ref() {
            self.add_ascii_dim(d);
        }
        self.unattributed_close.set(dim.is_none());
        dim
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active.get()
    }

    /// Returns the focused document's active view window if it is a live `HWND` on this UI thread.
    pub(crate) fn popup_owner_hwnd(&self) -> Option<HWND> {
        let dim = self.focused_dim()?;
        // SAFETY: live `ITfDocumentMgr` / `ITfContext` / `ITfContextView`; zero `RefCell` borrow held across COM calls.
        unsafe {
            let ctx = dim.GetTop().ok()?;
            let view = ctx.GetActiveView().ok()?;
            let hwnd = view.GetWnd().ok()?;
            if !hwnd.is_invalid()
                && IsWindow(Some(hwnd)).as_bool()
                && GetWindowThreadProcessId(hwnd, None) == GetCurrentThreadId()
            {
                Some(hwnd)
            } else {
                None
            }
        }
    }
}

impl ITfThreadMgrEventSink_Impl for TextService_Impl {
    fn OnInitDocumentMgr(&self, _pdim: Ref<'_, ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }
    fn OnUninitDocumentMgr(&self, pdim: Ref<'_, ITfDocumentMgr>) -> Result<()> {
        self.guarded(|| {
            let mut removed_ascii = false;
            let mut matches_layout_doc_mgr = false;
            let mut matches_last_focus = false;
            if let Ok(d) = pdim.ok() {
                let key = com_identity_key(d);
                matches_layout_doc_mgr = self.layout_doc_mgr_key.get() == Some(key);
                let removed_seen: Vec<_> = self.seen_dims.borrow_mut().extract_if(.., |(k, _)| *k == key).collect();
                drop(removed_seen);
                let removed_ascii_items: Vec<_> =
                    self.ascii_dims.borrow_mut().extract_if(.., |(k, _)| *k == key).collect();
                removed_ascii = !removed_ascii_items.is_empty();
                drop(removed_ascii_items);
                self.forget_full_width(key);
                let last_snapshot = self.last_focus_dim.borrow().clone();
                if last_snapshot.as_ref().is_some_and(|x| com_identity_key(x) == key) {
                    let old_last = self.last_focus_dim.borrow_mut().take();
                    drop(old_last);
                    matches_last_focus = true;
                }
            }
            if matches_last_focus {
                self.clear_null_focus_defer();
                if self.comp.borrow().is_some() || self.pending_ctx.borrow().is_some() {
                    self.end_own_composition();
                }
                self.close_keypad();
            }
            if removed_ascii {
                self.sync_langbar_icon(false);
            }
            if matches_layout_doc_mgr {
                self.clear_anchor_cache();
                self.clear_layout_retry();
                let comp_matches_layout = self
                    .comp
                    .borrow()
                    .as_ref()
                    .is_some_and(|c| self.layout_ctx_key.get() == Some(com_identity_key(&c.ctx)));
                if comp_matches_layout {
                    self.end_own_composition();
                } else {
                    self.unadvise_layout_sink();
                }
            }
            Ok(())
        })
    }
    fn OnSetFocus(&self, pdimfocus: Ref<'_, ITfDocumentMgr>, pdimprevfocus: Ref<'_, ITfDocumentMgr>) -> Result<()> {
        self.guarded(|| {
            self.shift_tap.borrow_mut().interrupt();
            self.idle_hint.borrow_mut().on_focus_or_deactivate();
            self.last_char_kind.set(LastCharKind::Unknown);
            self.last_field_sensitive.set(false);
            self.simplified_hotkey_held.set(None);
            if let Ok(d) = pdimfocus.ok() {
                let _ = self.cancel_null_focus_timer();
                let since = self.null_focus_since_ms.take();
                let was_deferred = was_null_focus_deferred(since, client::now_ms());
                let prev_tracked = self.last_focus_dim.borrow().clone();
                let switched_doc = focus_doc_switched(
                    prev_tracked.as_ref().map(|prev| same_com_identity(prev, d)),
                    pdimprevfocus.ok().is_ok_and(|prev| !same_com_identity(prev, d)),
                );
                // SAFETY: live `ITfDocumentMgr`; zero `RefCell` borrow held.
                let same_top_ctx = unsafe { d.GetTop() }.ok().is_some_and(|top| self.active_comp_matches_ctx(&top));
                let preserve = decide_null_focus_return(was_deferred, switched_doc, same_top_ctx)
                    == NullFocusReturnAction::PreserveComp;
                if !preserve {
                    modehint::hide();
                    self.end_own_composition();
                    self.close_keypad();
                }
                let returning = self.thread_unfocused.replace(false);
                let restore_doc = should_restore_doc_openclose(switched_doc, returning, self.unattributed_close.get());
                if !restore_doc {
                    let _ = self.sync_observed_openclose();
                }
                *self.last_focus_dim.borrow_mut() = Some(d.clone());
                self.open_if_new(Some(d), restore_doc);
                if !restore_doc {
                    self.sync_openclose_if_idle_ascii();
                }
                if !preserve && self.active.get() && self.comp.borrow().is_none() && self.pending_ctx.borrow().is_none()
                {
                    self.abandon_pending_key(None);
                    client::get_config();
                }
                self.sync_langbar_icon(true);
            } else {
                let has_comp = self.comp.borrow().is_some();
                let has_pending_ctx = self.pending_ctx.borrow().is_some();
                if should_defer_null_focus(has_comp, has_pending_ctx) && self.arm_null_focus_timer(NULL_FOCUS_GRACE_MS)
                {
                    self.null_focus_since_ms.set(Some(client::now_ms()));
                    return Ok(());
                }
                self.clear_null_focus_defer();
                modehint::hide();
                self.end_own_composition();
                self.close_keypad();
                let _ = self.sync_observed_openclose();
                self.sync_openclose_if_idle_ascii();
                if self.active.get() && self.comp.borrow().is_none() && self.pending_ctx.borrow().is_none() {
                    self.abandon_pending_key(None);
                    client::get_config();
                }
                self.sync_langbar_icon(false);
            }
            Ok(())
        })
    }
    fn OnPushContext(&self, _pic: Ref<'_, ITfContext>) -> Result<()> {
        Ok(())
    }
    fn OnPopContext(&self, pic: Ref<'_, ITfContext>) -> Result<()> {
        self.guarded(|| {
            let Ok(ctx) = pic.ok() else {
                return Ok(());
            };
            let popped_key = com_identity_key(ctx);
            let matches_layout = self.layout_ctx_key.get() == Some(popped_key);
            let matches_comp = self.comp.borrow().as_ref().is_some_and(|c| com_identity_key(&c.ctx) == popped_key);
            let matches_pending = self.pending_ctx.borrow().as_ref().is_some_and(|c| com_identity_key(c) == popped_key);
            if matches_layout || matches_comp || matches_pending {
                self.clear_anchor_cache();
                self.clear_layout_retry();
                if matches_comp || matches_pending {
                    self.clear_null_focus_defer();
                    self.end_own_composition();
                } else {
                    self.unadvise_layout_sink();
                }
            }
            Ok(())
        })
    }
}

impl ITfThreadFocusSink_Impl for TextService_Impl {
    fn OnSetThreadFocus(&self) -> Result<()> {
        self.guarded(|| {
            self.shift_tap.borrow_mut().interrupt();
            self.idle_hint.borrow_mut().on_focus_or_deactivate();
            self.last_char_kind.set(LastCharKind::Unknown);
            self.last_field_sensitive.set(false);
            self.simplified_hotkey_held.set(None);
            let cur_dim = self
                .thread_mgr
                .borrow()
                .clone()
                // SAFETY: live interface; `thread_mgr` borrow dropped before COM call.
                .and_then(|m| unsafe { m.GetFocus() }.ok());
            if let Some(d) = cur_dim.as_ref() {
                self.thread_unfocused.set(false);
                *self.last_focus_dim.borrow_mut() = Some(d.clone());
            }
            self.open_if_new(cur_dim.as_ref(), true);
            if self.active.get() && self.comp.borrow().is_none() && self.pending_ctx.borrow().is_none() {
                self.abandon_pending_key(None);
                client::get_config();
            }
            self.sync_langbar_icon(true);
            Ok(())
        })
    }
    fn OnKillThreadFocus(&self) -> Result<()> {
        self.guarded(|| {
            self.thread_unfocused.set(true);
            self.clear_null_focus_defer();
            self.shift_tap.borrow_mut().interrupt();
            self.idle_hint.borrow_mut().on_focus_or_deactivate();
            self.last_char_kind.set(LastCharKind::Unknown);
            self.last_field_sensitive.set(false);
            self.simplified_hotkey_held.set(None);
            modehint::hide();
            self.end_own_composition();
            self.close_keypad();
            self.sync_openclose_if_idle_ascii();
            Ok(())
        })
    }
}
