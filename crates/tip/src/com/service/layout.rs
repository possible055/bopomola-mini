use super::TextService_Impl;
use crate::document::doc;
use crate::document::layout_retry::{BeginRetry, LayoutRetryGate};
use crate::link::poll::RowAction;
use crate::tsf::{com_identity_key, same_com_identity};
use crate::ui::candidate as cand;
use crate::ui::candidate::layout::{rect_usable, Rect};
use windows::core::BOOL;
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::UI::TextServices::{
    ITfContext, ITfContextView, ITfSource, ITfTextLayoutSink, ITfTextLayoutSink_Impl, TfLayoutCode, TF_LC_CHANGE,
    TF_LC_DESTROY,
};
use windows_core::{IUnknown, IUnknownImpl, Interface, Ref, Result};

/// Pending `ITfTextLayoutSink::OnLayoutChange` anchor retry state (R2: omits `Debug`; owns `cand::Show` which zeroes on `Drop`).
pub(in crate::com::service) struct LayoutRetry {
    pub(in crate::com::service) gate: LayoutRetryGate,
    pub(in crate::com::service) show: cand::Show,
}

impl TextService_Impl {
    pub(in crate::com::service) fn flush_layout_unadvise(&self) {
        let still_needed = !self.layout_destroy_pending.get()
            && self.comp.borrow().as_ref().is_some_and(|c| Some(com_identity_key(&c.ctx)) == self.layout_ctx_key.get());
        if !still_needed {
            self.unadvise_layout_sink();
        }
    }

    pub(in crate::com::service) fn unadvise_layout_sink(&self) {
        self.kill_layout_unadvise_timer();
        self.layout_destroy_pending.set(false);
        let src = self.layout_source.borrow_mut().take();
        let cookie = self.layout_cookie.take();
        self.layout_ctx_key.set(None);
        self.layout_doc_mgr_key.set(None);
        if let (Some(src), Some(cookie)) = (src, cookie) {
            // SAFETY: live `ITfSource` on `ITfContext`; zero `RefCell` borrows held across `UnadviseSink`.
            unsafe {
                let _ = src.UnadviseSink(cookie);
            }
        }
    }

    pub(in crate::com::service) fn sync_layout_sink_for_comp(&self) {
        let comp = self.comp.borrow().clone();
        let Some(c) = comp else {
            self.unadvise_layout_sink();
            return;
        };
        self.kill_layout_unadvise_timer();
        let destroy_pending = self.layout_destroy_pending.replace(false);
        let want_ctx_key = com_identity_key(&c.ctx);
        if !destroy_pending
            && self.layout_ctx_key.get() == Some(want_ctx_key)
            && self.layout_source.borrow().is_some()
            && self.layout_cookie.get().is_some()
        {
            return;
        }
        self.unadvise_layout_sink();
        let Ok(src) = c.ctx.cast::<ITfSource>() else {
            return;
        };
        let Ok(sink) = self.to_interface::<ITfTextLayoutSink>().cast::<IUnknown>() else {
            return;
        };
        // SAFETY: live `ITfSource` and `ITfTextLayoutSink`; zero `RefCell` borrows held across `AdviseSink`.
        let Ok(cookie) = (unsafe { src.AdviseSink(&ITfTextLayoutSink::IID, &sink) }) else {
            return;
        };
        // SAFETY: live `ITfContext`; zero `RefCell` borrows held.
        let doc_mgr_key = unsafe { c.ctx.GetDocumentMgr() }.ok().map(|dm| com_identity_key(&dm));
        let still_same = self.comp.borrow().as_ref().is_some_and(|cur| com_identity_key(&cur.ctx) == want_ctx_key);
        if !still_same {
            // SAFETY: live `ITfSource`; zero `RefCell` borrows held.
            unsafe {
                let _ = src.UnadviseSink(cookie);
            }
            return;
        }
        if self.layout_source.borrow().is_some() {
            self.unadvise_layout_sink();
        }
        *self.layout_source.borrow_mut() = Some(src);
        self.layout_cookie.set(Some(cookie));
        self.layout_ctx_key.set(Some(want_ctx_key));
        self.layout_doc_mgr_key.set(doc_mgr_key);
    }

    fn on_layout_change(
        &self,
        pic: Ref<'_, ITfContext>,
        lcode: TfLayoutCode,
        _pview: Ref<'_, ITfContextView>,
    ) -> Result<()> {
        if lcode == TF_LC_DESTROY {
            if pic.ok().is_ok_and(|p| self.layout_ctx_key.get() == Some(com_identity_key(p))) {
                self.clear_layout_retry();
                self.layout_destroy_pending.set(true);
                self.schedule_layout_unadvise();
            }
            return Ok(());
        }
        if lcode != TF_LC_CHANGE || !self.active.get() {
            return Ok(());
        }
        let Ok(pic_ctx) = pic.ok() else {
            return Ok(());
        };
        let req_info = {
            let comp_guard = self.comp.borrow();
            let Some(comp) = comp_guard.as_ref() else {
                drop(comp_guard);
                self.clear_layout_retry();
                return Ok(());
            };
            if !same_com_identity(pic_ctx, &comp.ctx) {
                return Ok(());
            }
            let comp_key = com_identity_key(&comp.composition);
            let ctx_key = com_identity_key(&comp.ctx);
            let ctx = comp.ctx.clone();
            drop(comp_guard);

            let ui_gen = self.presentation.borrow().generation();
            let mut retry_slot = self.layout_retry.borrow_mut();
            let Some(retry) = retry_slot.as_mut() else {
                return Ok(());
            };
            let req_id = self.next_layout_retry_req_id();
            match retry.gate.try_begin(ui_gen, comp_key, ctx_key, req_id) {
                BeginRetry::Start => Some((ctx, ui_gen, comp_key, ctx_key, req_id)),
                BeginRetry::BusyOrExhausted => None,
                BeginRetry::Stale => {
                    let _old = retry_slot.take();
                    None
                }
            }
        };
        let Some((ctx, ui_gen, comp_key, ctx_key, req_id)) = req_info else {
            return Ok(());
        };
        let svc = self.to_object();
        let asked = doc::request(&ctx, self.tid.get(), doc::ASYNC_READ, move |ec| {
            svc.layout_retry_session(ec, ui_gen, comp_key, ctx_key, req_id);
            Ok(())
        });
        if asked.is_err() {
            let mut retry_slot = self.layout_retry.borrow_mut();
            if let Some(retry) = retry_slot.as_mut() {
                if retry.gate.matches_in_flight(ui_gen, comp_key, ctx_key, req_id)
                    && retry.gate.finish_failed_attempt(req_id)
                {
                    let _old = retry_slot.take();
                }
            }
        }
        Ok(())
    }

    fn layout_retry_session(&self, ec: u32, ui_gen: u64, comp_key: usize, ctx_key: usize, req_id: u64) {
        if !self.active.get() {
            self.clear_layout_retry();
            return;
        }
        let (comp, anchor_span) = {
            if self.presentation.borrow().generation() != ui_gen {
                return;
            }
            let comp_guard = self.comp.borrow();
            let Some(c) = comp_guard.as_ref() else {
                drop(comp_guard);
                self.clear_layout_retry();
                return;
            };
            if com_identity_key(&c.composition) != comp_key || com_identity_key(&c.ctx) != ctx_key {
                return;
            }
            let c_cloned = c.clone();
            drop(comp_guard);

            let retry_guard = self.layout_retry.borrow();
            let Some(retry) = retry_guard.as_ref() else {
                return;
            };
            if !retry.gate.matches_in_flight(ui_gen, comp_key, ctx_key, req_id) {
                return;
            }
            (c_cloned, retry.show.anchor_span)
        };

        // SAFETY: `comp.ctx` is a live `ITfContext` inside edit session `ec`.
        let edit_blocked = unsafe { crate::input::privacy_gate::classify_context_edit(&comp.ctx) }
            == crate::input::privacy_gate::HwndEditKind::Password;
        let range = if !edit_blocked {
            // SAFETY: live composition inside edit session `ec`.
            unsafe { comp.composition.GetRange().ok() }
        } else {
            None
        };
        let range_blocked = range.as_ref().is_some_and(|r| {
            // SAFETY: live interfaces inside edit session `ec`.
            unsafe { crate::input::privacy_gate::sample_range(ec, &comp.ctx, r, false).suppress_cand }
        });
        if edit_blocked || range_blocked {
            cand::clear_interactive_and_zero_now();
            self.clear_layout_retry();
            self.clear_anchor_cache();
            if !self.schedule_poll_action(ui_gen, RowAction::Hide) {
                cand::hide_later();
            }
            return;
        }

        let mut queried: Option<(Rect, HWND)> = None;
        if let Some(range_ref) = range.as_ref() {
            // SAFETY: live interfaces inside edit session `ec`.
            if let Ok(view) = unsafe { comp.ctx.GetActiveView() } {
                let mut r = RECT::default();
                let mut clipped = BOOL(0);
                if let Some((start, len)) = anchor_span {
                    // SAFETY: live `ec` and `range_ref`.
                    if let Some(sub) = unsafe { doc::sub_range(ec, range_ref, start, len) } {
                        // SAFETY: live interfaces inside edit session `ec`.
                        if unsafe { view.GetTextExt(ec, &sub, &mut r, &mut clipped) }.is_ok()
                            && rect_usable(r.left, r.top, r.right, r.bottom)
                        {
                            // SAFETY: live view interface.
                            queried = Some((
                                Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
                                unsafe { view.GetWnd() }.unwrap_or_default(),
                            ));
                        }
                    }
                }
                if queried.is_none() {
                    r = RECT::default();
                    clipped = BOOL(0);
                    // SAFETY: live interfaces inside edit session `ec`.
                    if unsafe { view.GetTextExt(ec, range_ref, &mut r, &mut clipped) }.is_ok()
                        && rect_usable(r.left, r.top, r.right, r.bottom)
                    {
                        // SAFETY: live view interface.
                        queried = Some((
                            Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
                            unsafe { view.GetWnd() }.unwrap_or_default(),
                        ));
                    }
                }
            }
        }

        if !self.active.get() || self.comp.borrow().is_none() {
            self.clear_layout_retry();
            return;
        }
        let still_same =
            self.presentation.borrow().generation() == ui_gen
                && self.comp.borrow().as_ref().is_some_and(|c| {
                    com_identity_key(&c.composition) == comp_key && com_identity_key(&c.ctx) == ctx_key
                });
        if !still_same {
            return;
        }

        if let Some((new_rect, owner)) = queried {
            let taken = {
                let mut retry_slot = self.layout_retry.borrow_mut();
                if retry_slot.as_ref().is_some_and(|r| r.gate.matches_in_flight(ui_gen, comp_key, ctx_key, req_id)) {
                    retry_slot.take()
                } else {
                    None
                }
            };
            let Some(mut retry) = taken else {
                return;
            };
            self.last_anchor.borrow_mut().record(comp_key, ctx_key, new_rect, owner.0 as usize);
            if retry.gate.should_redraw(new_rect) {
                retry.show.rect = Some(RECT {
                    left: new_rect.left,
                    top: new_rect.top,
                    right: new_rect.right,
                    bottom: new_rect.bottom,
                });
                retry.show.owner = owner;
                retry.show.needs_layout_retry = false;
                let _ = self.schedule_poll_action(ui_gen, RowAction::Replace(Some(retry.show)));
            }
        } else {
            let mut retry_slot = self.layout_retry.borrow_mut();
            if let Some(retry) = retry_slot.as_mut() {
                if retry.gate.matches_in_flight(ui_gen, comp_key, ctx_key, req_id)
                    && retry.gate.finish_failed_attempt(req_id)
                {
                    let _old = retry_slot.take();
                }
            }
        }
    }
}

impl ITfTextLayoutSink_Impl for TextService_Impl {
    fn OnLayoutChange(
        &self,
        pic: Ref<'_, ITfContext>,
        lcode: TfLayoutCode,
        pview: Ref<'_, ITfContextView>,
    ) -> Result<()> {
        self.guarded(|| self.on_layout_change(pic, lcode, pview))
    }
}
