mod candidates;
mod focus;
mod keyboard;
mod keypad;
mod latency;
mod layout;
mod lifecycle;
mod mode;
#[cfg(test)]
mod tests;
mod width;

use super::timers::{self, ArmedFlags, TimerKind};
use crate::document::doc::{self, Comp, CompSlot};
use crate::document::layout_retry::CompAnchorCache;
use crate::guard;
use crate::input::cjk_spacing::LastCharKind;
use crate::input::keys::Mods;
use crate::input::shift_tap::{IdleModeHintTracker, ShiftTap};
use crate::link::client;
use crate::link::poll::{Poller, Presentation};
use crate::tsf::same_com_identity;
use crate::ui::candidate as cand;
use crate::ui::langbar::LangBarButton;
use crate::ui::modehint;
use bopomola_protocol::Out;
use keyboard::pending::{Outcome, PendingKeyMeta, QueuedKey};
use keyboard::rules::mode_hint_enabled;
use layout::LayoutRetry;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
#[cfg(test)]
use std::rc::Rc;
use std::sync::atomic::Ordering;
#[cfg(not(test))]
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::System::Variant::VARIANT;
#[cfg(not(test))]
use windows::Win32::UI::Input::KeyboardAndMouse::GetKeyState;
use windows::Win32::UI::TextServices::{
    GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, ITfCompartmentEventSink, ITfCompartmentMgr, ITfCompositionSink, ITfContext,
    ITfDisplayAttributeProvider, ITfDocumentMgr, ITfFnConfigure, ITfFunctionProvider, ITfKeyEventSink, ITfSource,
    ITfTextInputProcessorEx, ITfTextLayoutSink, ITfThreadFocusSink, ITfThreadMgr, ITfThreadMgrEventSink,
};
#[cfg(not(test))]
use windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId;
use windows::Win32::UI::WindowsAndMessaging::USER_TIMER_MINIMUM;
use windows::core::BOOL;
use windows_core::{ComObject, GUID, Interface, Result, implement};

pub(in crate::com::service) type PreeditSnap = (Vec<u16>, u32, Option<(u32, u32)>);

#[implement(
    ITfTextInputProcessorEx,
    ITfThreadMgrEventSink,
    ITfThreadFocusSink,
    ITfKeyEventSink,
    ITfCompositionSink,
    ITfCompartmentEventSink,
    ITfTextLayoutSink,
    ITfDisplayAttributeProvider,
    ITfFunctionProvider,
    ITfFnConfigure
)]
pub struct TextService {
    pub(in crate::com::service) tid: Cell<u32>,
    pub(in crate::com::service) thread_mgr: RefCell<Option<ITfThreadMgr>>,
    /// False before `ActivateEx`, after `Deactivate`, and in secure mode: the TIP does nothing.
    pub(in crate::com::service) active: Cell<bool>,
    pub(in crate::com::service) key_sink_on: Cell<bool>,
    /// True when `ITfKeystrokeMgr::PreserveKey` registered `Ctrl+Alt+G` down/up on this thread.
    pub(in crate::com::service) simplified_key_preserved: Cell<bool>,
    pub(in crate::com::service) simplified_key_up_preserved: Cell<bool>,
    /// Monotonic ms timestamp of the last handled `Ctrl+Alt+G` key-down while the chord remains held.
    pub(in crate::com::service) simplified_hotkey_held: Cell<Option<u64>>,
    /// The key the symbol keypad answered last, while it may still be down, and when (monotonic ms). Outlives a change of focus: Excel
    /// moves it to the cell editor on the very symbol, with the key still down.
    pub(in crate::com::service) keypad_held: Cell<Option<(u32, u64)>>,
    pub(in crate::com::service) mgr_cookie: Cell<Option<u32>>,
    pub(in crate::com::service) focus_cookie: Cell<Option<u32>>,
    /// `ITfSource` of `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE` and its advise cookie (broken in `unadvise()`).
    pub(in crate::com::service) openclose_source: RefCell<Option<ITfSource>>,
    pub(in crate::com::service) openclose_cookie: Cell<Option<u32>>,
    /// Re-entrancy guard set while programmatic `OPENCLOSE` writes run (`set_open_val`).
    pub(in crate::com::service) reconciling_openclose: Cell<bool>,
    /// Last `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE` state observed or written by this instance.
    pub(in crate::com::service) last_openclose: Cell<bool>,
    /// `TfGuidAtom` of the composition's dashed underline attribute (`DISPLAY_ATTR_COMPOSING`).
    pub(in crate::com::service) atom: Cell<u32>,
    /// `TfGuidAtom` of the active word/span or English-run highlight attribute (`DISPLAY_ATTR_ACTIVE`).
    pub(in crate::com::service) atom_active: Cell<u32>,
    /// The composition this instance opened (each instance ends its own, docs/spec/windows-tip.md §3.8).
    pub(in crate::com::service) comp: CompSlot,
    /// Last applied `(preedit, cursor_utf16, highlight_span)`.
    pub(in crate::com::service) last_preedit: RefCell<PreeditSnap>,
    /// `candidate_vertical == 1 && candidate_selected >= 0`: ONLY flag passed to `keys::map_key` for `VK_PRIOR`/`VK_NEXT`.
    pub(in crate::com::service) page_keys_open: Cell<bool>,
    /// `candidate_selected >= 0`: passed to `poller.tick` and `may_eat`.
    pub(in crate::com::service) sel_open: Cell<bool>,
    /// Document managers this thread has already focused, paired with their `IUnknown` identity keys.
    pub(in crate::com::service) seen_dims: RefCell<Vec<(usize, ITfDocumentMgr)>>,
    /// Document managers currently in per-document ASCII mode, paired with their `IUnknown` identity keys.
    pub(in crate::com::service) ascii_dims: RefCell<Vec<(usize, ITfDocumentMgr)>>,
    /// Document managers in the full-width state, paired with their `IUnknown` identity keys.
    pub(in crate::com::service) full_width_dims: RefCell<Vec<(usize, ITfDocumentMgr)>>,
    /// Most recently focused document manager on this thread.
    pub(in crate::com::service) last_focus_dim: RefCell<Option<ITfDocumentMgr>>,
    /// Cached per-field privacy verdict from the latest key in the current focus.
    pub(in crate::com::service) last_field_sensitive: Cell<bool>,
    /// Whether the field was a secure one when the latest key was sent from it.
    pub(in crate::com::service) sent_from_secure_field: Cell<bool>,
    /// Native TSF taskbar input-indicator button (`GUID_LBI_INPUTMODE`, WIN-W12).
    pub(in crate::com::service) langbar: RefCell<Option<ComObject<LangBarButton>>>,
    /// Deferred taskbar sync flag set inside `DoEditSession`, flushed strictly outside `DoEditSession`.
    pub(in crate::com::service) langbar_sync_pending: Cell<bool>,
    /// Lone Shift tap state machine (`shift_tap.rs`).
    pub(in crate::com::service) shift_tap: RefCell<ShiftTap>,
    /// Focus-switch and >= 30 s idle reminder tracker (`shift_tap.rs`).
    pub(in crate::com::service) idle_hint: RefCell<IdleModeHintTracker>,
    /// Memory-only previous-character category for `CjkSpacing`.
    pub(in crate::com::service) last_char_kind: Cell<LastCharKind>,
    /// When to ask the host for the rerank / prediction of the open composition.
    pub(in crate::com::service) poller: RefCell<Poller>,
    /// Generation-guarded UI presentation queue + 100 ms inertia state.
    pub(in crate::com::service) presentation: RefCell<Presentation<cand::Show>>,
    latency: Option<latency::Latency>,
    /// Single in-flight key metadata while `PendingKey` waits for late `Out(N)`.
    pub(in crate::com::service) pending_key_meta: RefCell<Option<PendingKeyMeta>>,
    /// Keys typed after the one in flight, not sent yet. Memory only; each is zeroed when it leaves.
    pub(in crate::com::service) key_queue: RefCell<VecDeque<QueuedKey>>,
    /// A session is applying owed answers; an app that runs its message loop meanwhile must not start another.
    pub(in crate::com::service) catching_up: Cell<bool>,
    /// Context associated with an in-flight `PendingKey`.
    pub(in crate::com::service) pending_ctx: RefCell<Option<ITfContext>>,
    /// Last usable anchor rectangle for the open composition (zero text, zero COM references).
    pub(in crate::com::service) last_anchor: RefCell<CompAnchorCache>,
    /// `ITfSource` of the composition context subscribed for `ITfTextLayoutSink` and its advise cookie.
    pub(in crate::com::service) layout_source: RefCell<Option<ITfSource>>,
    pub(in crate::com::service) layout_cookie: Cell<Option<u32>>,
    /// Canonical `IUnknown` integer keys for the advised context and its document manager.
    pub(in crate::com::service) layout_ctx_key: Cell<Option<usize>>,
    pub(in crate::com::service) layout_doc_mgr_key: Cell<Option<usize>>,
    /// Set on `TF_LC_DESTROY` so `LAYOUT_UNADVISE_TIMER` unadvises even if the host didn't terminate `comp`.
    pub(in crate::com::service) layout_destroy_pending: Cell<bool>,
    /// Monotonic request ID generator for `OnLayoutChange` -> `ASYNC_READ` retries.
    pub(in crate::com::service) layout_retry_seq: Cell<u64>,
    /// Armed `OnLayoutChange` -> `ASYNC_READ` anchor retry state.
    pub(in crate::com::service) layout_retry: RefCell<Option<LayoutRetry>>,
    /// True after `OnKillThreadFocus` until focus returns to a concrete document or keystroke on this thread.
    pub(in crate::com::service) thread_unfocused: Cell<bool>,
    /// `OPENCLOSE` holds a `0` that this text service did not write and that no document took.
    pub(in crate::com::service) unattributed_close: Cell<bool>,
    /// Monotonic ms timestamp recorded when `OnSetFocus(NULL)` deferred composition teardown.
    pub(in crate::com::service) null_focus_since_ms: Cell<Option<u64>>,
    /// Per-slot armed bitmask so disarm/kill paths never touch `timers` TLS on untouched threads.
    pub(in crate::com::service) timers: ArmedFlags,
    #[cfg(test)]
    pub(in crate::com::service) drop_flag: RefCell<Option<Rc<Cell<bool>>>>,
}

impl TextService {
    pub fn new() -> Self {
        crate::com::dll::OBJECTS.fetch_add(1, Ordering::AcqRel);
        Self {
            tid: Cell::new(0),
            thread_mgr: RefCell::new(None),
            active: Cell::new(false),
            key_sink_on: Cell::new(false),
            simplified_key_preserved: Cell::new(false),
            simplified_key_up_preserved: Cell::new(false),
            simplified_hotkey_held: Cell::new(None),
            keypad_held: Cell::new(None),
            mgr_cookie: Cell::new(None),
            focus_cookie: Cell::new(None),
            openclose_source: RefCell::new(None),
            openclose_cookie: Cell::new(None),
            reconciling_openclose: Cell::new(false),
            last_openclose: Cell::new(true),
            atom: Cell::new(0),
            atom_active: Cell::new(0),
            comp: RefCell::new(None),
            last_preedit: RefCell::new((Vec::new(), 0, None)),
            page_keys_open: Cell::new(false),
            sel_open: Cell::new(false),
            seen_dims: RefCell::new(Vec::new()),
            ascii_dims: RefCell::new(Vec::new()),
            full_width_dims: RefCell::new(Vec::new()),
            last_focus_dim: RefCell::new(None),
            last_field_sensitive: Cell::new(false),
            sent_from_secure_field: Cell::new(false),
            langbar: RefCell::new(None),
            langbar_sync_pending: Cell::new(false),
            shift_tap: RefCell::new(ShiftTap::default()),
            idle_hint: RefCell::new(IdleModeHintTracker::default()),
            last_char_kind: Cell::new(LastCharKind::Unknown),
            poller: RefCell::new(Poller::default()),
            presentation: RefCell::new(Presentation::default()),
            latency: latency::Latency::open(),
            pending_key_meta: RefCell::new(None),
            key_queue: RefCell::default(),
            catching_up: Cell::new(false),
            pending_ctx: RefCell::new(None),
            last_anchor: RefCell::new(CompAnchorCache::default()),
            layout_source: RefCell::new(None),
            layout_cookie: Cell::new(None),
            layout_ctx_key: Cell::new(None),
            layout_doc_mgr_key: Cell::new(None),
            layout_destroy_pending: Cell::new(false),
            layout_retry_seq: Cell::new(0),
            layout_retry: RefCell::new(None),
            thread_unfocused: Cell::new(false),
            unattributed_close: Cell::new(false),
            null_focus_since_ms: Cell::new(None),
            timers: ArmedFlags::default(),
            #[cfg(test)]
            drop_flag: RefCell::new(None),
        }
    }

    pub(in crate::com::service) fn clear_pending_key_meta(&self) {
        let _old_meta = self.pending_key_meta.try_borrow_mut().ok().and_then(|mut s| s.take());
        let _old_ctx = self.pending_ctx.try_borrow_mut().ok().and_then(|mut c| c.take());
        self.clear_key_queue();
    }

    pub(in crate::com::service) fn clear_key_queue(&self) {
        if let Ok(mut q) = self.key_queue.try_borrow_mut() {
            q.clear();
        }
    }

    pub(in crate::com::service) fn clear_anchor_cache(&self) {
        if let Ok(mut c) = self.last_anchor.try_borrow_mut() {
            c.clear();
        }
        cand::forget_side();
    }

    pub(in crate::com::service) fn next_layout_retry_req_id(&self) -> u64 {
        let next = self.layout_retry_seq.get().wrapping_add(1);
        let id = if next == 0 { 1 } else { next };
        self.layout_retry_seq.set(id);
        id
    }

    pub(in crate::com::service) fn record_last_preedit(&self, out: &Out, hl_applied: bool) {
        if out.preedit.is_empty() && out.candidate_selected < 0 {
            *self.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        } else {
            let hl = if hl_applied { doc::highlight_span(out) } else { None };
            *self.last_preedit.borrow_mut() = (out.preedit.clone(), out.cursor_utf16, hl);
        }
    }

    pub(in crate::com::service) fn reset_comp_state(&self) -> Option<Comp> {
        self.last_char_kind.set(LastCharKind::Unknown);
        self.clear_anchor_cache();
        self.clear_layout_retry();
        *self.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        self.comp.borrow_mut().take()
    }

    pub(in crate::com::service) fn end_stale_comp(&self, ec: u32, ctx: &ITfContext, tid: u32) -> bool {
        if let Some(stale) = self.reset_comp_state() {
            end_stale(ec, ctx, tid, stale);
            true
        } else {
            false
        }
    }

    pub(in crate::com::service) fn abort_comp_on_apply_err(&self, ec: u32, me: u64) {
        if let Some(open) = self.reset_comp_state() {
            let _ = doc::end_composition(ec, &open);
        }
        client::release(me);
    }

    pub(in crate::com::service) fn clear_layout_retry(&self) {
        if let Ok(mut slot) = self.layout_retry.try_borrow_mut() {
            let _old = slot.take();
        }
    }

    pub(in crate::com::service) fn compute_doc_edit_plan(
        &self,
        ctx: &ITfContext,
        out: &Out,
    ) -> crate::document::layout_retry::DocEditPlan {
        let comp = self.comp.borrow();
        let had_existing_comp = comp.is_some();
        let same_ctx = comp.as_ref().is_some_and(|c| same_com_identity(&c.ctx, ctx));
        drop(comp);
        let has_commit = !out.commit.is_empty();
        let next_hl = doc::highlight_span(out);
        let prev = self.last_preedit.borrow();
        crate::document::layout_retry::plan_preedit_edit(
            had_existing_comp,
            same_ctx,
            has_commit,
            (&prev.0, prev.1, prev.2),
            (&out.preedit, out.cursor_utf16, next_hl),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::com::service) fn apply_doc(
        &self,
        ec: u32,
        ctx: &ITfContext,
        sink: &ITfCompositionSink,
        atoms: doc::Atoms,
        out: &Out,
        spacing_on: bool,
        last_kind: &mut LastCharKind,
    ) -> Result<bool> {
        if !out.commit.is_empty() || out.preedit.is_empty() {
            self.clear_anchor_cache();
        }
        let plan = self.compute_doc_edit_plan(ctx, out);
        doc::apply(ec, ctx, &self.comp, sink, atoms, out, plan, spacing_on, last_kind)
    }

    pub(in crate::com::service) fn doc_mgr_for(&self, ctx: &ITfContext) -> Option<ITfDocumentMgr> {
        // SAFETY: live interface.
        unsafe { ctx.GetDocumentMgr() }.ok().or_else(|| {
            let mgr = self.thread_mgr.borrow().clone()?;
            // SAFETY: live interface; `thread_mgr` borrow dropped before COM call.
            unsafe { mgr.GetFocus() }.ok()
        })
    }

    pub(in crate::com::service) fn is_ascii_dim(&self, dim: &ITfDocumentMgr) -> bool {
        mode::has_dim(&self.ascii_dims, dim)
    }

    /// Per-document English mode toggled via the taskbar button.
    pub(in crate::com::service) fn is_ascii_mode(&self, ctx: &ITfContext) -> bool {
        let Some(dim) = self.doc_mgr_for(ctx) else {
            return false;
        };
        self.is_ascii_dim(&dim)
    }

    /// Whether this thread's keyboard is open (default: yes when the compartment is empty).
    pub(in crate::com::service) fn keyboard_open(&self) -> bool {
        self.thread_mgr
            .borrow()
            .as_ref()
            .and_then(|m| m.cast::<ITfCompartmentMgr>().ok())
            .and_then(|cm| flag(&cm, &GUID_COMPARTMENT_KEYBOARD_OPENCLOSE))
            .unwrap_or(true)
    }
}

/// `Drop` runs inside `Release`: it only frees (the COM fields drop by themselves).
impl Drop for TextService {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.langbar.try_borrow_mut()
            && let Some(btn) = slot.take()
        {
            btn.detach();
        }
        #[cfg(test)]
        if let Ok(mut f) = self.drop_flag.try_borrow_mut()
            && let Some(flag) = f.take()
        {
            flag.set(true);
        }
        crate::com::dll::OBJECTS.fetch_sub(1, Ordering::AcqRel);
    }
}

impl TextService_Impl {
    pub(in crate::com::service) fn cleanup_after_panic(&self, reset_host: bool) {
        self.clear_null_focus_defer();
        self.clear_pending_key_meta();
        if reset_host {
            client::reset_after_panic();
        }
        drop(self.comp.try_borrow_mut().map(|mut c| c.take()));
        let _ = self.last_preedit.try_borrow_mut().map(|mut p| *p = (Vec::new(), 0, None));
        self.clear_anchor_cache();
        self.clear_layout_retry();
        let _ = self.shift_tap.try_borrow_mut().map(|mut s| s.interrupt());
        let _ = self.idle_hint.try_borrow_mut().map(|mut h| h.on_focus_or_deactivate());
        self.last_char_kind.set(LastCharKind::Unknown);
        self.simplified_hotkey_held.set(None);
        self.cand_closed();
        self.close_keypad();
        modehint::hide();
        self.poll_ended();
        self.langbar_sync_pending.set(false);
        if self.layout_source.try_borrow().ok().is_some_and(|s| s.is_some()) {
            self.schedule_layout_unadvise();
        }
    }

    /// A COM method body: panics become a bare failure code, the host is told to reset and the composition object dropped.
    pub(in crate::com::service) fn guarded<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        guard::com_with(f, || self.cleanup_after_panic(false))
    }

    /// A key method: on a panic or any error the answer is "not eaten", never an error code.
    pub(in crate::com::service) fn guarded_key(&self, f: impl FnOnce() -> Result<bool>) -> Result<BOOL> {
        let eaten = guard::run(false, || f().unwrap_or(false), || self.cleanup_after_panic(true));
        Ok(eaten.into())
    }

    pub(crate) fn timer_flags(&self) -> &ArmedFlags {
        &self.timers
    }

    pub(crate) fn on_oneshot_timer(&self, kind: TimerKind) {
        match kind {
            TimerKind::Poll => {}
            TimerKind::Present => self.flush_presentation(),
            TimerKind::Inertia => self.check_inertia(),
            TimerKind::LayoutUnadvise => self.flush_layout_unadvise(),
            TimerKind::NullFocus => {
                self.null_focus_since_ms.set(None);
                self.flush_null_focus_timeout();
            }
        }
    }

    pub(in crate::com::service) fn finish_sync_outcome(
        &self,
        mut o: Outcome,
        granted_ok: bool,
        release_me: Option<u64>,
        prewarm: bool,
        mode_hint_ascii: Option<bool>,
    ) -> bool {
        if o.still_pending {
            if prewarm {
                cand::prewarm();
            }
            self.poll_sync();
            self.sync_langbar_if_simplified_mismatched();
            return true;
        }
        if o.entered_pending {
            if granted_ok {
                if prewarm {
                    cand::prewarm();
                }
                if !o.keep_ui {
                    self.page_keys_open.set(o.page_keys_open);
                    self.sel_open.set(o.sel_open);
                    self.apply_row_action(o.action);
                }
                self.poller.borrow_mut().enter_pending_key(client::now_ms());
                self.poll_sync();
                self.sync_layout_sink_for_comp();
                self.sync_langbar_if_simplified_mismatched();
                return true;
            }
            self.clear_pending_key_meta();
            self.clear_anchor_cache();
            client::transfer_pending_to_late();
            self.cand_closed();
            self.poll_ended();
            self.sync_layout_sink_for_comp();
            self.sync_langbar_if_simplified_mismatched();
            return false;
        }
        if o.pass {
            self.cand_closed();
            self.poll_ended();
            self.sync_layout_sink_for_comp();
            self.sync_openclose_if_idle_ascii();
            self.sync_langbar_if_simplified_mismatched();
            return o.eaten && granted_ok;
        }
        let mode_hint = o.mode_hint.take();
        self.show_width_hint(o.width_hint.take());
        if o.ran || o.eaten {
            if prewarm && o.eaten {
                cand::prewarm();
            }
            if granted_ok {
                if !o.keep_ui {
                    self.page_keys_open.set(o.page_keys_open);
                    self.sel_open.set(o.sel_open);
                    self.apply_row_action(o.action);
                }
            } else {
                self.cand_closed();
            }
        }
        if granted_ok
            && let (Some(ascii), Some(hint_target)) = (mode_hint_ascii, mode_hint)
            && mode_hint_enabled(client::last_config())
        {
            modehint::show(hint_target, ascii);
        }
        if o.ran {
            if !granted_ok {
                self.reset_comp_state();
                if let Some(me) = release_me {
                    client::release(me);
                }
            }
            let comp_open = granted_ok && self.comp.borrow().is_some();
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
        o.eaten && granted_ok
    }

    pub(in crate::com::service) fn abandon_pending_key(&self, release_ctx: Option<u64>) {
        self.clear_pending_key_meta();
        client::transfer_pending_to_late();
        if let Some(ctx) = release_ctx {
            client::release(ctx);
        }
    }

    pub(in crate::com::service) fn kill_present_timer(&self) {
        let _ = timers::kill(&self.timers, TimerKind::Present);
    }

    pub(in crate::com::service) fn kill_inertia_timer(&self) {
        let _ = timers::kill(&self.timers, TimerKind::Inertia);
    }

    pub(in crate::com::service) fn arm_inertia_timer(&self, delay_ms: u32) {
        let _ = timers::arm_oneshot(self, TimerKind::Inertia, delay_ms);
    }

    pub(in crate::com::service) fn kill_layout_unadvise_timer(&self) {
        let _ = timers::kill(&self.timers, TimerKind::LayoutUnadvise);
    }

    pub(in crate::com::service) fn schedule_layout_unadvise(&self) {
        if !self.layout_source.try_borrow().ok().is_some_and(|s| s.is_some()) {
            return;
        }
        let _ = timers::arm_oneshot(self, TimerKind::LayoutUnadvise, USER_TIMER_MINIMUM);
    }

    pub(in crate::com::service) fn arm_null_focus_timer(&self, delay_ms: u32) -> bool {
        timers::arm_oneshot(self, TimerKind::NullFocus, delay_ms)
    }

    pub(in crate::com::service) fn cancel_null_focus_timer(&self) -> bool {
        timers::kill(&self.timers, TimerKind::NullFocus)
    }

    pub(in crate::com::service) fn clear_null_focus_defer(&self) {
        let _ = self.cancel_null_focus_timer();
        self.null_focus_since_ms.set(None);
    }
}

/// The context as this connection names it to the host: its pointer value.
pub(in crate::com::service) fn ctx_id(ctx: &ITfContext) -> u64 {
    ctx.as_raw() as usize as u64
}

/// Ends a composition the host no longer backs: in this edit session when it lives in `ctx`, else in its own context later.
pub(in crate::com::service) fn end_stale(ec: u32, ctx: &ITfContext, tid: u32, c: Comp) {
    if same_com_identity(&c.ctx, ctx) {
        let _ = doc::end_composition(ec, &c);
    } else {
        doc::end_composition_later(tid, c);
    }
}

#[cfg(not(test))]
fn down(vk: i32) -> bool {
    // SAFETY: plain query.
    unsafe { GetKeyState(vk) < 0 }
}

#[cfg(not(test))]
pub(in crate::com::service) fn read_mods() -> Mods {
    // SAFETY: plain query; the low bit of VK_CAPITAL is the toggle.
    let caps = unsafe { GetKeyState(0x14) } & 1 != 0;
    Mods { shift: down(0x10), ctrl: down(0x11), alt: down(0x12), win: down(0x5B) || down(0x5C), caps }
}

/// Avoid leaking live desktop modifier or Caps Lock state into unit tests.
#[cfg(test)]
pub(in crate::com::service) fn read_mods() -> Mods {
    TEST_MODS.with(Cell::get)
}

/// Whether the keyboard is on another thread right now, read from the foreground queue itself.
#[cfg(not(test))]
pub(in crate::com::service) fn keyboard_elsewhere_now() -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{GUITHREADINFO, GetGUIThreadInfo};
    let mut gui = GUITHREADINFO { cbSize: std::mem::size_of::<GUITHREADINFO>() as u32, ..Default::default() };
    // SAFETY: `gui` is a sized out structure; thread id 0 asks for the foreground thread.
    unsafe {
        if GetGUIThreadInfo(0, &mut gui).is_err() {
            return false;
        }
        let receiver = if gui.hwndFocus.is_invalid() { gui.hwndActive } else { gui.hwndFocus };
        let tid = if receiver.is_invalid() { 0 } else { GetWindowThreadProcessId(receiver, None) };
        tid != 0 && tid != GetCurrentThreadId()
    }
}

/// The test process never owns the foreground: the tests say where the keyboard is.
#[cfg(test)]
pub(in crate::com::service) fn keyboard_elsewhere_now() -> bool {
    TEST_KEYBOARD_ELSEWHERE.with(Cell::get)
}

#[cfg(test)]
thread_local! {
    pub(in crate::com::service) static TEST_KEYBOARD_ELSEWHERE: Cell<bool> = const { Cell::new(false) };
    pub(in crate::com::service) static TEST_MODS: Cell<Mods> =
        const { Cell::new(Mods { shift: false, ctrl: false, alt: false, win: false, caps: false }) };
}

/// A compartment holding a non-zero number.
pub(in crate::com::service) fn flag(mgr: &ITfCompartmentMgr, guid: &GUID) -> Option<bool> {
    // SAFETY: live interfaces.
    let v: VARIANT = unsafe { mgr.GetCompartment(guid).ok()?.GetValue().ok()? };
    i32::try_from(&v).ok().map(|n| n != 0)
}
