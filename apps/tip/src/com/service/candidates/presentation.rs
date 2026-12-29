use crate::com::service::layout::LayoutRetry;
use crate::com::service::{TextService_Impl, ctx_id};
use crate::com::timers::{self, TimerKind};
use crate::document::doc;
use crate::document::layout_retry::LayoutRetryGate;
use crate::link::client;
use crate::link::poll::{self, ApplyEffect, RowAction};
use crate::tsf::com_identity_key;
use crate::ui::candidate as cand;
use crate::ui::candidate::layout::Rect;
use std::rc::Rc;
use windows::Win32::UI::TextServices::ITfUIElementMgr;
use windows::Win32::UI::WindowsAndMessaging::USER_TIMER_MINIMUM;
use windows_core::{IUnknownImpl, Interface};

impl TextService_Impl {
    pub(in crate::com::service) fn invalidate_presentation(&self) {
        if let Some(trace) = &self.latency {
            trace.invalidate();
        }
        self.kill_present_timer();
        self.clear_layout_retry();
        if let Ok(mut pr) = self.presentation.try_borrow_mut() {
            pr.invalidate();
        }
    }

    pub(in crate::com::service) fn schedule_poll_action(
        &self,
        expected_gen: u64,
        action: RowAction<cand::Show>,
    ) -> bool {
        let scheduled = self.presentation.try_borrow_mut().is_ok_and(|mut pr| pr.schedule(expected_gen, action));
        if !scheduled {
            return false;
        }
        self.clear_layout_retry();
        timers::arm_oneshot(self, TimerKind::Present, USER_TIMER_MINIMUM)
    }

    pub(in crate::com::service) fn flush_presentation(&self) {
        let due = self.presentation.try_borrow_mut().ok().and_then(|mut pr| pr.take_due());
        if let Some(action) = due {
            self.apply_row_action(action);
            self.sync_layout_sink_for_comp();
        }
        self.flush_pending_langbar_sync();
    }

    pub(in crate::com::service) fn check_inertia(&self) {
        let check = match self.presentation.try_borrow_mut() {
            Ok(mut pr) => pr.inertia_check(client::now_ms()),
            Err(_) => return,
        };
        match check {
            poll::InertiaCheck::Expired => cand::hide(),
            poll::InertiaCheck::Remaining(rem) => self.arm_inertia_timer(rem.min(poll::INERTIA_MS) as u32),
            poll::InertiaCheck::Inactive => {}
        }
    }

    pub(in crate::com::service) fn atoms(&self) -> doc::Atoms {
        doc::Atoms { composing: self.atom.get(), active: self.atom_active.get() }
    }

    fn ui_elem_mgr(&self) -> Option<ITfUIElementMgr> {
        self.thread_mgr.borrow().as_ref().and_then(|m| m.cast::<ITfUIElementMgr>().ok())
    }

    pub(in crate::com::service) fn apply_row_action(&self, action: RowAction<cand::Show>) {
        self.clear_layout_retry();
        let effect = match self.presentation.try_borrow_mut() {
            Ok(mut pr) => pr.resolve(action, cand::is_passive_shown(), client::now_ms()),
            Err(_) => return,
        };
        match effect {
            ApplyEffect::Show(show) => {
                self.kill_inertia_timer();
                let comp_keys =
                    self.comp.borrow().as_ref().map(|c| (com_identity_key(&c.composition), com_identity_key(&c.ctx)));
                let ui_gen = self.presentation.borrow().generation();
                let shown_rect = show.rect.map(|r| Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom });
                let svc = self.to_object();
                let cb: cand::ActionCb = Rc::new(move |act| {
                    svc.handle_cand_action(act);
                });
                let mgr = self.ui_elem_mgr();
                let active_list = show.selected.is_some();
                let (retry, presented) = cand::present_with_result(mgr.as_ref(), show, Some(cb));
                if let Some(endpoint) = presented
                    && self.active.get()
                    && self.presentation.try_borrow().is_ok_and(|pr| pr.generation() == ui_gen)
                {
                    if active_list && let Some(c) = self.comp.borrow().as_ref() {
                        client::candidates_presented(ctx_id(&c.ctx));
                    }
                    if let Some(trace) = &self.latency
                        && !self.last_field_sensitive.get()
                    {
                        trace.presented(endpoint);
                    }
                }
                if let Some(retry_show) = retry
                    && let Some((comp_key, ctx_key)) = comp_keys
                {
                    let still_valid = self.active.get()
                        && self.presentation.borrow().generation() == ui_gen
                        && self.comp.borrow().as_ref().is_some_and(|c| {
                            com_identity_key(&c.composition) == comp_key && com_identity_key(&c.ctx) == ctx_key
                        });
                    if still_valid {
                        *self.layout_retry.borrow_mut() = Some(LayoutRetry {
                            gate: LayoutRetryGate::new(ui_gen, comp_key, ctx_key, shown_rect),
                            show: retry_show,
                        });
                    }
                }
            }
            ApplyEffect::RetainInert => {
                cand::set_waiting(true);
                self.arm_inertia_timer(poll::INERTIA_MS as u32);
            }
            ApplyEffect::Hide => {
                self.kill_inertia_timer();
                cand::hide();
            }
        }
    }
}
