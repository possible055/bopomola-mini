use crate::com::service::keyboard::pending::{
    classify_cand_action_pending, process_pending_timer_reap, CandPendingAction, Outcome, PendingKeyMeta,
    RealPendingKeyPort, TimerReapOutcome,
};
use crate::com::service::{ctx_id, end_stale, TextService_Impl};
use crate::com::settings_launch;
use crate::document::doc::{self, CompSlot};
use crate::document::layout_retry::CompAnchorCache;
use crate::guard;
use crate::input::cjk_spacing::LastCharKind;
use crate::input::keys::{self, Key};
use crate::link::client::{self, Reply};
use crate::link::poll::{self, RowAction};
use crate::tsf::same_com_identity;
use crate::ui::candidate as cand;
use bopomola_protocol::Out;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use windows::Win32::UI::TextServices::{
    ITfComposition, ITfCompositionSink, ITfCompositionSink_Impl, ITfContext, GUID_PROP_ATTRIBUTE,
};
use windows_core::{IUnknownImpl, Interface, Ref, Result};

pub(in crate::com::service) fn capture_action(
    ec: u32,
    ctx: &ITfContext,
    comp_slot: &CompSlot,
    last_anchor: &RefCell<CompAnchorCache>,
    out: &Out,
    suppress_cand: bool,
) -> RowAction<cand::Show> {
    if suppress_cand {
        return RowAction::Hide;
    }
    if !out.candidates.is_empty() {
        let cfg = client::config().unwrap_or_default();
        let comp = comp_slot.borrow().clone();
        let show = comp.as_ref().and_then(|c| {
            let mut cache = *last_anchor.borrow();
            let res = cand::capture(ec, ctx, &c.composition, out, &cfg, false, &mut cache);
            if comp_slot.borrow().as_ref().is_some_and(|cur| same_com_identity(&cur.composition, &c.composition)) {
                *last_anchor.borrow_mut() = cache;
            }
            res
        });
        return poll::row_action_for(out, show);
    }
    poll::row_action_for(out, None)
}

impl TextService_Impl {
    /// Mouse click / wheel / footer button action from candidate window (WIN-W2 §1.3, WIN-W8 §1.2, §1.3, W8-01, W8-02).
    pub(in crate::com::service) fn handle_cand_action(&self, action: cand::CandAction) {
        guard::run(
            (),
            || {
                if !self.active.get() {
                    return;
                }
                if matches!(action, cand::CandAction::Settings) {
                    let _ = settings_launch::launch_settings();
                    return;
                }
                if client::blocked() {
                    return;
                }
                if client::has_pending_key() {
                    match classify_cand_action_pending(client::peek_pending_key()) {
                        CandPendingAction::WaitingDiscard => return,
                        CandPendingAction::NeedReapSession => {
                            self.poller.borrow_mut().key();
                            self.invalidate_presentation();
                            let ctx = self
                                .comp
                                .borrow()
                                .as_ref()
                                .map(|c| c.ctx.clone())
                                .or_else(|| self.pending_ctx.borrow().clone());
                            let Some(ctx) = ctx else {
                                self.clear_pending_key_meta();
                                client::transfer_pending_to_late();
                                self.cand_closed();
                                self.poll_ended();
                                self.sync_layout_sink_for_comp();
                                return;
                            };
                            let tid = self.tid.get();
                            let sink: ITfCompositionSink = self.to_interface();
                            let svc = self.to_object();
                            let spacing_on = self.cjk_spacing_active();
                            let outcome = Rc::new(Cell::new(Outcome::default()));
                            let (o2, ctx2) = (outcome.clone(), ctx.clone());
                            let granted = doc::request(&ctx, tid, doc::SYNC_WRITE, move |ec| {
                                let svc = svc.get();
                                let mut port = RealPendingKeyPort::new(svc, ec, &ctx2, &sink, spacing_on);
                                match process_pending_timer_reap(&mut port) {
                                    TimerReapOutcome::Applied(applied) => o2.set(Outcome {
                                        ran: applied.ran,
                                        eaten: applied.eaten,
                                        page_keys_open: applied.page_keys_open,
                                        sel_open: applied.sel_open,
                                        action: applied.action,
                                        pending: applied.pending,
                                        pred_pending: applied.pred_pending,
                                        ..Default::default()
                                    }),
                                    TimerReapOutcome::StillPending => {
                                        o2.set(Outcome { still_pending: true, keep_ui: true, ..Default::default() })
                                    }
                                    TimerReapOutcome::Failed | TimerReapOutcome::ApplyFailed => {
                                        o2.set(Outcome { pass: true, ..Default::default() })
                                    }
                                    TimerReapOutcome::NoPending => {}
                                }
                                Ok(())
                            });
                            if granted.is_ok() {
                                let o = outcome.take();
                                if o.still_pending {
                                    self.poll_sync();
                                } else if o.ran {
                                    self.page_keys_open.set(o.page_keys_open);
                                    self.sel_open.set(o.sel_open);
                                    self.apply_row_action(o.action);
                                    let comp_open = self.comp.borrow().is_some();
                                    self.poller.borrow_mut().key_answered(
                                        o.pending && comp_open,
                                        o.pred_pending && comp_open,
                                        client::now_ms(),
                                    );
                                    self.poll_sync();
                                    self.sync_layout_sink_for_comp();
                                    if !comp_open {
                                        self.sync_openclose_if_idle_ascii();
                                    }
                                } else if o.pass {
                                    self.cand_closed();
                                    self.poll_ended();
                                    self.sync_layout_sink_for_comp();
                                    self.sync_openclose_if_idle_ascii();
                                } else {
                                    if let Ok(mut p) = self.poller.try_borrow_mut() {
                                        p.clear_pending_key();
                                    }
                                    self.poll_sync();
                                    self.sync_layout_sink_for_comp();
                                }
                            }
                            self.sync_langbar_if_simplified_mismatched();
                            return;
                        }
                        CandPendingAction::Proceed => {}
                    }
                }
                if let cand::CandAction::Expand { vertical: true } = action {
                    if client::config().is_none_or(|c| c.key_scheme != 1) {
                        return;
                    }
                }
                self.poller.borrow_mut().key();
                self.invalidate_presentation();
                let Some(ctx) = self.comp.borrow().as_ref().map(|c| c.ctx.clone()) else {
                    self.cand_closed();
                    self.poll_ended();
                    self.sync_layout_sink_for_comp();
                    return;
                };
                let me = ctx_id(&ctx);
                let tid = self.tid.get();
                let atoms = self.atoms();
                let sink: ITfCompositionSink = self.to_interface();
                let svc = self.to_object();
                let spacing_on = self.cjk_spacing_active();
                let outcome = Rc::new(Cell::new(Outcome::default()));
                let (o2, ctx2) = (outcome.clone(), ctx.clone());
                let granted = doc::request(&ctx, tid, doc::SYNC_WRITE, move |ec| {
                    let svc = svc.get();
                    if !svc.comp.borrow().as_ref().is_some_and(|c| c.ctx.as_raw() == ctx2.as_raw()) {
                        return Ok(());
                    }
                    let comp_range = svc.comp.borrow().as_ref().and_then(|c| {
                        // SAFETY: live composition verified above to belong to `ctx2` in `ec`.
                        unsafe { c.composition.GetRange().ok() }
                    });
                    // SAFETY: `ec` is the active edit session cookie for `ctx2`.
                    let privacy = unsafe { crate::input::privacy_gate::sample_context(ec, &ctx2, comp_range.as_ref()) };
                    svc.last_field_sensitive.set(!privacy.allow_learning);
                    let reply = match action {
                        cand::CandAction::Pick(index) => client::pick(me, index),
                        cand::CandAction::Page(delta) => client::page(me, delta),
                        cand::CandAction::Expand { vertical } => {
                            let kind = if vertical {
                                13 /* TAB */
                            } else {
                                10 /* DOWN */
                            };
                            let allow_learning = svc.active.get() && privacy.allow_learning;
                            client::key(me, Key { kind, ch: 0, modifiers: 0 }, true, allow_learning, Vec::new())
                        }
                        cand::CandAction::Settings => return Ok(()),
                    };
                    let out = match reply {
                        Reply::Out(o) => o,
                        Reply::Pending => {
                            let vk = match action {
                                cand::CandAction::Expand { vertical: true } => 0x09,
                                cand::CandAction::Expand { vertical: false } => 0x28,
                                _ => 0,
                            };
                            let _old_meta = svc.pending_key_meta.borrow_mut().replace(PendingKeyMeta {
                                vk,
                                mods: 0,
                                composing_before: true,
                            });
                            let _old_ctx = svc.pending_ctx.borrow_mut().replace(ctx2.clone());
                            o2.set(Outcome { eaten: true, keep_ui: true, entered_pending: true, ..Default::default() });
                            return Ok(());
                        }
                        Reply::Pass => {
                            svc.last_char_kind.set(LastCharKind::Unknown);
                            svc.clear_anchor_cache();
                            svc.clear_layout_retry();
                            let open = svc.comp.borrow_mut().take();
                            *svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                            if let Some(c) = open {
                                end_stale(ec, &ctx2, tid, c);
                            }
                            o2.set(Outcome { eaten: true, ..Default::default() });
                            return Ok(());
                        }
                    };
                    if out.took_over {
                        svc.last_char_kind.set(LastCharKind::Unknown);
                        svc.clear_anchor_cache();
                        svc.clear_layout_retry();
                        let stale = svc.comp.borrow_mut().take();
                        *svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                        if let Some(s) = stale {
                            end_stale(ec, &ctx2, tid, s);
                        }
                    }
                    if out.core_error {
                        o2.set(Outcome {
                            ran: true,
                            keep_ui: !out.took_over,
                            pending: out.pending,
                            pred_pending: out.pred_pending,
                            ..Default::default()
                        });
                        return Ok(());
                    }
                    if matches!(action, cand::CandAction::Page(_)) && !out.handled {
                        o2.set(Outcome {
                            ran: true,
                            keep_ui: true,
                            pending: out.pending,
                            pred_pending: out.pred_pending,
                            ..Default::default()
                        });
                        return Ok(());
                    }
                    let mut kind = svc.last_char_kind.get();
                    match svc.apply_doc(ec, &ctx2, &sink, atoms, &out, spacing_on, &mut kind) {
                        Ok(hl_applied) => {
                            svc.last_char_kind.set(kind);
                            svc.record_last_preedit(&out, hl_applied);
                            let page_keys_open = keys::page_keys_open(&out);
                            let sel_open = out.candidate_selected >= 0;
                            let action =
                                capture_action(ec, &ctx2, &svc.comp, &svc.last_anchor, &out, privacy.suppress_cand);
                            o2.set(Outcome {
                                ran: true,
                                eaten: out.handled,
                                page_keys_open,
                                sel_open,
                                action,
                                pending: out.pending,
                                pred_pending: out.pred_pending,
                                keep_ui: false,
                                ..Default::default()
                            });
                        }
                        Err(_) => {
                            svc.last_char_kind.set(LastCharKind::Unknown);
                            svc.clear_anchor_cache();
                            svc.clear_layout_retry();
                            let open = svc.comp.borrow_mut().take();
                            *svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                            if let Some(c) = open {
                                let _ = doc::end_composition(ec, &c);
                            }
                            client::release(me);
                        }
                    }
                    Ok(())
                });
                let o = outcome.take();
                if o.entered_pending {
                    if granted.is_ok() {
                        self.poller.borrow_mut().enter_pending_key(client::now_ms());
                        self.poll_sync();
                        self.sync_layout_sink_for_comp();
                        self.sync_langbar_if_simplified_mismatched();
                        return;
                    }
                    self.clear_pending_key_meta();
                    self.clear_anchor_cache();
                    client::transfer_pending_to_late();
                    self.cand_closed();
                    self.poll_ended();
                    self.sync_layout_sink_for_comp();
                    self.sync_langbar_if_simplified_mismatched();
                    return;
                }
                if o.ran || o.eaten {
                    if granted.is_ok() {
                        if !o.keep_ui {
                            self.page_keys_open.set(o.page_keys_open);
                            self.sel_open.set(o.sel_open);
                            self.apply_row_action(o.action);
                        }
                    } else {
                        self.cand_closed();
                    }
                }
                if o.ran {
                    if granted.is_err() {
                        self.comp.borrow_mut().take();
                        *self.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                        self.clear_anchor_cache();
                        self.clear_layout_retry();
                        self.last_char_kind.set(LastCharKind::Unknown);
                        client::release(me);
                    }
                    let comp_open = granted.is_ok() && self.comp.borrow().is_some();
                    self.poller.borrow_mut().key_answered(
                        o.pending && comp_open,
                        o.pred_pending && comp_open,
                        client::now_ms(),
                    );
                    self.poll_sync();
                    self.sync_layout_sink_for_comp();
                    if !comp_open {
                        self.sync_openclose_if_idle_ascii();
                    }
                } else if o.eaten {
                    self.poll_ended();
                    self.sync_layout_sink_for_comp();
                    self.sync_openclose_if_idle_ascii();
                } else {
                    self.sync_layout_sink_for_comp();
                }
                self.sync_langbar_if_simplified_mismatched();
            },
            || self.cleanup_after_panic(true),
        );
    }

    pub(in crate::com::service) fn composition_terminated(
        &self,
        ecwrite: u32,
        pcomposition: Ref<'_, ITfComposition>,
    ) -> Result<()> {
        self.guarded(|| {
            self.shift_tap.borrow_mut().interrupt();
            self.idle_hint.borrow_mut().on_focus_or_deactivate();
            self.last_char_kind.set(LastCharKind::Unknown);
            let Ok(done) = pcomposition.ok() else { return Ok(()) };
            let open = {
                let mut slot = self.comp.borrow_mut();
                if slot.as_ref().is_some_and(|c| same_com_identity(&c.composition, done)) {
                    slot.take()
                } else {
                    None
                }
            };
            if let Some(c) = open {
                self.clear_null_focus_defer();
                *self.last_preedit.borrow_mut() = (Vec::new(), 0, None);
                self.clear_anchor_cache();
                self.clear_layout_retry();
                self.page_keys_open.set(false);
                self.sel_open.set(false);
                self.invalidate_presentation();
                self.kill_inertia_timer();
                if let Ok(mut pr) = self.presentation.try_borrow_mut() {
                    pr.clear_inertia();
                }
                cand::hide_later();
                self.poll_ended();
                self.schedule_layout_unadvise();
                // SAFETY: live interfaces; best effort.
                unsafe {
                    if let (Ok(range), Ok(p)) = (done.GetRange(), c.ctx.GetProperty(&GUID_PROP_ATTRIBUTE)) {
                        let _ = p.Clear(ecwrite, &range);
                    }
                }
                self.abandon_pending_key(Some(ctx_id(&c.ctx)));
                self.sync_openclose_if_idle_ascii();
            }
            Ok(())
        })
    }
}

impl ITfCompositionSink_Impl for TextService_Impl {
    fn OnCompositionTerminated(&self, ecwrite: u32, pcomposition: Ref<'_, ITfComposition>) -> Result<()> {
        self.composition_terminated(ecwrite, pcomposition)
    }
}
