use super::actions::capture_action;
use crate::com::service::keyboard::pending::{RealPendingKeyPort, TimerReapOutcome, process_pending_timer_reap};
use crate::com::service::{TextService_Impl, ctx_id};
use crate::com::timers;
use crate::document::doc;
use crate::input::cjk_spacing::LastCharKind;
use crate::input::keys;
use crate::link::client::{self, PeekPending};
use crate::link::poll::{self, Asked, RowAction, WriteOutcome};
use crate::tsf::com_identity_key;
use crate::ui::candidate as cand;
use bopomola_protocol::Out;
use windows::Win32::UI::TextServices::ITfCompositionSink;
use windows::Win32::UI::WindowsAndMessaging::GetInputState;
use windows_core::IUnknownImpl;

/// What one asynchronous edit session of the poll timer sees of TSF and the pipe (`poll::Port`).
pub(in crate::com::service) struct PollSession<'a> {
    pub(in crate::com::service) ec: u32,
    pub(in crate::com::service) svc: &'a TextService_Impl,
    pub(in crate::com::service) expected_ui_gen: u64,
}

impl poll::Port for PollSession<'_> {
    fn comp(&self) -> Option<usize> {
        self.svc.comp.borrow().as_ref().map(|c| com_identity_key(&c.composition))
    }
    fn ask(&mut self, acked: u64) -> Asked {
        let ctx = self.svc.comp.borrow().as_ref().map(|c| ctx_id(&c.ctx));
        match ctx {
            Some(ctx) => client::poll(ctx, acked),
            None => Asked::Idle { pending: false, pred_pending: false },
        }
    }
    fn write(&mut self, out: &Out) -> WriteOutcome {
        let Some(c) = self.svc.comp.borrow().clone() else {
            return WriteOutcome::Failed;
        };
        let hl = doc::highlight_span(out);
        let changed = {
            let prev = self.svc.last_preedit.borrow();
            prev.0 != out.preedit || prev.1 != out.cursor_utf16 || prev.2 != hl
        };
        if !changed {
            return WriteOutcome::Unchanged;
        }
        match doc::apply_snapshot(self.ec, &c, self.svc.atoms(), out) {
            Ok(hl_applied) => {
                *self.svc.last_preedit.borrow_mut() =
                    (out.preedit.clone(), out.cursor_utf16, if hl_applied { hl } else { None });
                self.svc.clear_layout_retry();
                if let Some(trace) = &self.svc.latency
                    && !self.svc.last_field_sensitive.get()
                    && self.svc.presentation.try_borrow().is_ok_and(|pr| pr.generation() == self.expected_ui_gen)
                {
                    trace.preedit_changed();
                }
                WriteOutcome::Changed
            }
            Err(_) => WriteOutcome::Failed,
        }
    }
    fn on_snapshot(&mut self, out: &Out) {
        self.svc.page_keys_open.set(keys::page_keys_open(out));
        self.svc.sel_open.set(out.candidate_selected >= 0);
        let action = match self.svc.comp.borrow().as_ref().map(|c| c.ctx.clone()) {
            Some(ctx) => capture_action(self.ec, &ctx, &self.svc.comp, &self.svc.last_anchor, out, false),
            None => poll::row_action_for(out, None),
        };
        if self.svc.schedule_poll_action(self.expected_ui_gen, action)
            && let Some(trace) = &self.svc.latency
        {
            trace.snapshot();
        }
    }
    fn on_idle(&mut self, pred_pending: bool) {
        if !pred_pending && cand::is_waiting() {
            self.svc.schedule_poll_action(self.expected_ui_gen, RowAction::Hide);
        }
    }
    /// docs/spec/windows-tip.md §5.6, first row: the composition ends here and the connection closes.
    fn give_up(&mut self) {
        let open = self.svc.comp.borrow_mut().take();
        *self.svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        self.svc.clear_anchor_cache();
        self.svc.clear_layout_retry();
        if let Some(c) = open {
            let _ = doc::end_composition(self.ec, &c);
        }
        client::close();
        self.svc.page_keys_open.set(false);
        self.svc.sel_open.set(false);
        self.svc.last_char_kind.set(LastCharKind::Unknown);
        self.svc.invalidate_presentation();
        self.svc.kill_inertia_timer();
        if let Ok(mut pr) = self.svc.presentation.try_borrow_mut() {
            pr.clear_inertia();
        }
        cand::hide_later();
        self.svc.schedule_layout_unadvise();
    }
}

impl TextService_Impl {
    /// The composition ended or the focus left: no more polls, and a session already asked for will do nothing.
    pub(in crate::com::service) fn poll_ended(&self) {
        if let Ok(mut p) = self.poller.try_borrow_mut() {
            p.ended();
        }
        self.poll_sync();
    }

    /// Starts or stops this thread's poll timer to match the poller.
    pub(in crate::com::service) fn poll_sync(&self) {
        let Ok((armed, pending)) = self.poller.try_borrow().map(|p| (p.armed(), p.pending_generation())) else {
            return;
        };
        timers::sync_poll(self, armed);
        if let Some(generation) = pending
            && !self.last_field_sensitive.get()
            && self.timers.is_armed(timers::TimerKind::Poll)
        {
            client::wait_for_completion(generation);
        }
    }

    pub(crate) fn poll_ready(&self, generation: u64) {
        if !self.active.get()
            || self.thread_unfocused.get()
            || self.null_focus_since_ms.get().is_some()
            || self.catching_up.get()
            || self.last_field_sensitive.get()
            || !self.poller.try_borrow().is_ok_and(|p| p.pending_generation() == Some(generation))
            || !self.comp.try_borrow().is_ok_and(|c| c.is_some())
            // SAFETY: query only this UI thread, giving queued input priority.
            || unsafe { GetInputState() }.as_bool()
        {
            return;
        }
        self.poll_tick();
    }

    /// The poll timer fired: ask for an asynchronous edit session on the composition's context.
    pub(crate) fn poll_tick(&self) {
        self.poll_tick_inner();
        self.flush_pending_langbar_sync();
    }

    fn poll_tick_inner(&self) {
        if self.catching_up.get() {
            return;
        }
        if self.poller.borrow().in_pending_key() {
            match client::peek_pending_key() {
                PeekPending::None => {
                    self.clear_pending_key_meta();
                    if let Ok(mut p) = self.poller.try_borrow_mut() {
                        p.clear_pending_key();
                    }
                    self.poll_sync();
                    return;
                }
                PeekPending::Waiting => return,
                PeekPending::Ready | PeekPending::Expired | PeekPending::Broken => {
                    let comp = self.comp.borrow().clone();
                    let ctx = comp.as_ref().map(|c| c.ctx.clone()).or_else(|| self.pending_ctx.borrow().clone());
                    let Some(ctx) = ctx else {
                        self.clear_pending_key_meta();
                        client::transfer_pending_to_late();
                        self.poll_ended();
                        return;
                    };
                    let comp_id = comp.as_ref().map(|c| com_identity_key(&c.composition));
                    let req = match self.poller.try_borrow_mut() {
                        Ok(mut p) => p.tick_pending_key(client::now_ms(), comp_id),
                        Err(_) => None,
                    };
                    if let Some(req) = req {
                        let expected_ui_gen = self.presentation.borrow().generation();
                        let svc = self.to_object();
                        let asked = doc::request(&ctx, self.tid.get(), doc::ASYNC_WRITE, move |ec| {
                            svc.pending_key_session(ec, req, expected_ui_gen);
                            Ok(())
                        });
                        if asked.is_err()
                            && let Ok(mut p) = self.poller.try_borrow_mut()
                        {
                            p.refused();
                        }
                    }
                    self.poll_sync();
                    return;
                }
            }
        }
        let comp = self.comp.borrow().clone();
        let req = match self.poller.try_borrow_mut() {
            Ok(mut p) => p.tick(
                client::now_ms(),
                comp.as_ref().map(|c| com_identity_key(&c.composition)),
                self.sel_open.get() && client::config().is_none_or(|c| !matches!(c.layout, 2 | 3)),
            ),
            Err(_) => None,
        };
        if let (Some(req), Some(c)) = (req, comp) {
            let expected_ui_gen = self.presentation.borrow().generation();
            let previous_snapshot = self.poller.borrow().last_snapshot();
            let svc = self.to_object();
            let asked = doc::request(&c.ctx, self.tid.get(), doc::ASYNC_WRITE, move |ec| {
                svc.poll_session(ec, req, expected_ui_gen);
                Ok(())
            });
            if asked.is_err() {
                if let Ok(mut p) = self.poller.try_borrow_mut() {
                    p.refused();
                }
            } else if self.poller.borrow().last_snapshot() != previous_snapshot {
                self.present_polled_row(expected_ui_gen);
            }
        }
        self.poll_sync();
    }

    // TF_ES_ASYNCDONTCARE can finish inside RequestEditSession. Only draw after it returns.
    fn present_polled_row(&self, generation: u64) {
        if self.active.get()
            && !self.thread_unfocused.get()
            && self.null_focus_since_ms.get().is_none()
            && self.timers.is_armed(timers::TimerKind::Present)
            && self.presentation.try_borrow().is_ok_and(|pr| {
                pr.pending_replacement(generation).is_some_and(|show| show.selected.is_none())
            })
            // SAFETY: Query only this UI thread. Leave queued input ahead of the timer.
            && !unsafe { GetInputState() }.as_bool()
        {
            self.kill_present_timer();
            self.flush_presentation();
        }
    }

    pub(in crate::com::service) fn pending_key_session(&self, ec: u32, req: poll::Req, expected_ui_gen: u64) {
        let comp = self.comp.borrow().clone();
        let comp_id = comp.as_ref().map(|c| com_identity_key(&c.composition));
        let ok = self.poller.try_borrow_mut().is_ok_and(|mut p| p.begin_pending_key_session(&req, comp_id));
        if !ok {
            return;
        }
        let Some(ctx) = comp.as_ref().map(|c| c.ctx.clone()).or_else(|| self.pending_ctx.borrow().clone()) else {
            self.clear_pending_key_meta();
            self.clear_anchor_cache();
            self.clear_layout_retry();
            client::transfer_pending_to_late();
            self.poll_ended();
            self.schedule_layout_unadvise();
            return;
        };
        let sink: ITfCompositionSink = self.to_interface();
        let mut port = RealPendingKeyPort::new(self, ec, &ctx, &sink, self.cjk_spacing_active());
        let outcome = process_pending_timer_reap(&mut port, None);
        self.finish_pending_key_reap(expected_ui_gen, outcome);
        self.note_langbar_sync_if_mismatched();
    }

    pub(in crate::com::service) fn finish_pending_key_reap(
        &self,
        expected_ui_gen: u64,
        outcome: TimerReapOutcome<cand::Show>,
    ) {
        let still_owed = matches!(outcome, TimerReapOutcome::AppliedThenPending(_));
        match outcome {
            TimerReapOutcome::Applied(applied) | TimerReapOutcome::AppliedThenPending(applied) => {
                self.page_keys_open.set(applied.page_keys_open);
                self.sel_open.set(applied.sel_open);
                self.schedule_poll_action(expected_ui_gen, applied.action);
                let comp_open = self.comp.borrow().is_some();
                if let Ok(mut p) = self.poller.try_borrow_mut() {
                    if still_owed {
                        p.enter_pending_key(client::now_ms());
                    } else {
                        p.key_answered(
                            applied.pending && comp_open,
                            applied.pred_pending && comp_open,
                            client::now_ms(),
                        );
                    }
                }
                self.poll_sync();
                if !comp_open {
                    self.clear_anchor_cache();
                    self.clear_layout_retry();
                    self.schedule_layout_unadvise();
                    self.sync_openclose_if_idle_ascii();
                }
            }
            TimerReapOutcome::StillPending => {
                self.poll_sync();
            }
            TimerReapOutcome::Failed => {
                self.page_keys_open.set(false);
                self.sel_open.set(false);
                self.invalidate_presentation();
                self.kill_inertia_timer();
                if let Ok(mut pr) = self.presentation.try_borrow_mut() {
                    pr.clear_inertia();
                }
                self.clear_anchor_cache();
                self.clear_layout_retry();
                cand::hide_later();
                self.poll_ended();
                self.schedule_layout_unadvise();
                self.sync_openclose_if_idle_ascii();
            }
            TimerReapOutcome::NoPending => {
                if let Ok(mut p) = self.poller.try_borrow_mut() {
                    p.clear_pending_key();
                }
                self.poll_sync();
                if self.comp.borrow().is_none() {
                    self.schedule_layout_unadvise();
                }
            }
        }
    }

    fn poll_session(&self, ec: u32, req: poll::Req, expected_ui_gen: u64) {
        if let Ok(mut p) = self.poller.try_borrow_mut() {
            p.session(req, &mut PollSession { ec, svc: self, expected_ui_gen });
        }
        self.note_langbar_sync_if_mismatched();
    }
}
