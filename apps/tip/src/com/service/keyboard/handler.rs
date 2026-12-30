use super::pending::{
    NextKeyOutcome, Outcome, PendingKeyMeta, RealPendingKeyPort, mods_to_bits, passthrough_commit_char,
    process_next_key_during_pending, process_pending_escape,
};
use super::rules::{
    TestKeyDecision, clears_simplified_hotkey_held_on_down, clears_simplified_hotkey_held_on_up,
    closed_openclose_allows_cjk_spacing, decide_test_key_down, mode_hint_enabled, preserves_last_char_kind,
    should_show_post_key_idle_hint,
};
use crate::com::service::candidates::capture_action;
use crate::com::service::{TextService_Impl, ctx_id, flag, read_mods};
use crate::document::doc;
use crate::input::appinfo;
use crate::input::cjk_spacing::{self, LastCharKind};
use crate::input::keys::{self, Mods, map_key, may_eat};
use crate::input::leftctx;
use crate::input::shift_tap;
use crate::link::client::{self, Reply};
use crate::tsf::same_com_identity;
use crate::ui::modehint;
use std::cell::Cell;
use std::rc::Rc;
use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::UI::TextServices::{
    GUID_COMPARTMENT_EMPTYCONTEXT, GUID_COMPARTMENT_KEYBOARD_DISABLED, ITfCompartmentMgr, ITfCompositionSink,
    ITfContext, ITfKeyEventSink_Impl,
};
use windows::core::BOOL;
use windows_core::{GUID, IUnknownImpl, Interface, Ref, Result};

impl TextService_Impl {
    /// Whether the context takes input (not disabled, not an empty context).
    pub(in crate::com::service) fn context_usable(ctx: &ITfContext) -> bool {
        match ctx.cast::<ITfCompartmentMgr>() {
            Ok(cm) => {
                flag(&cm, &GUID_COMPARTMENT_KEYBOARD_DISABLED) != Some(true)
                    && flag(&cm, &GUID_COMPARTMENT_EMPTYCONTEXT) != Some(true)
            }
            Err(_) => true,
        }
    }

    /// Observes a Shift key-down (from either `OnTestKeyDown` or `OnKeyDown`) or interrupts any
    /// in-progress lone-Shift press on a non-Shift key. Returns `true` iff `vk` is a Shift key.
    pub(in crate::com::service) fn observe_shift_or_interrupt_down(&self, vk: u32, lparam: LPARAM) -> bool {
        if !shift_tap::is_shift_vk(vk) {
            self.shift_tap.borrow_mut().interrupt();
            return false;
        }
        let msg_side = shift_tap::shift_side_from_msg(vk, lparam.0);
        let zero_sc = shift_tap::is_zero_scancode_shift(vk, lparam.0);
        let env = shift_tap::read_env();
        match shift_tap::resolve_down_side(msg_side, zero_sc, env) {
            Some(side) => self.shift_tap.borrow_mut().on_shift_down(
                side,
                shift_tap::is_repeat_lparam(lparam.0),
                env,
                client::now_ms(),
            ),
            None => self.shift_tap.borrow_mut().interrupt(),
        }
        true
    }

    fn test_key_down(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<bool> {
        let vk = wparam.0 as u32;
        if self.observe_shift_or_interrupt_down(vk, lparam) {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        }

        if !self.active.get() {
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if client::blocked() {
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        let ctx = pic.ok()?;
        self.on_key_focus_reconcile(ctx);
        let open = self.sync_observed_openclose();
        if !Self::context_usable(ctx) {
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if self.catching_up.get() {
            return Ok(true);
        }
        let mods = read_mods();
        if self.keypad_takes_key(ctx, vk, mods, lparam) {
            return Ok(true);
        }
        if clears_simplified_hotkey_held_on_down(vk, mods, shift_tap::is_repeat_lparam(lparam.0)) {
            self.simplified_hotkey_held.set(None);
        }
        let has_pending = client::has_pending_key();
        if !has_pending && keys::is_simplified_hotkey(vk, mods) {
            if self.is_simplified_hotkey_eligible(ctx) {
                return Ok(true);
            }
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if keys::is_ctrl_a(vk, mods) && self.has_input_in_progress() {
            // The host selects all only when it receives the untouched key, so the composition ends here, not in
            // `OnKeyDown`. A host that refuses the edit session gets the `OnKeyDown` path instead.
            return Ok(self.sel_open.get() || self.settle_composition(ctx).is_err());
        }
        if !self.has_input_in_progress() && self.answers_idle_key(ctx, vk, mods, open) {
            return Ok(true);
        }
        if !open {
            if closed_openclose_allows_cjk_spacing(
                self.comp.borrow().is_some(),
                self.sel_open.get(),
                has_pending,
                self.cjk_spacing_active(),
                self.last_char_kind.get() == LastCharKind::Han,
                cjk_spacing::strict_ascii_alnum(vk, mods).is_some(),
            ) {
                return Ok(true);
            }
            self.settle_before_app_key(ctx, vk, mods);
            if !preserves_last_char_kind(vk, mods) {
                self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
            }
            self.maybe_show_passthrough_idle_hint(ctx, vk, mods, true);
            return Ok(false);
        }
        let has_comp = self.comp.borrow().is_some();
        let ascii_mode = self.is_ascii_mode(ctx);
        let cjk_spacing_han = self.cjk_spacing_active() && self.last_char_kind.get() == LastCharKind::Han;
        let live_cfg = if has_pending { None } else { client::config() };
        match decide_test_key_down(
            vk,
            mods,
            has_comp,
            self.sel_open.get(),
            self.page_keys_open.get(),
            has_pending,
            ascii_mode,
            cjk_spacing_han,
            live_cfg,
        ) {
            TestKeyDecision::Eat => Ok(true),
            TestKeyDecision::NeedReadyCheck(k) => {
                if !client::ready() {
                    self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
                    self.maybe_show_passthrough_idle_hint(ctx, vk, mods, ascii_mode);
                    return Ok(false);
                }
                self.sync_langbar_if_simplified_mismatched();
                let eat = client::config().is_some_and(|cfg| may_eat(&cfg, false, false, k));
                if !eat {
                    self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
                    self.maybe_show_passthrough_idle_hint(ctx, vk, mods, ascii_mode);
                }
                Ok(eat)
            }
            TestKeyDecision::PassKeepKind => Ok(false),
            TestKeyDecision::PassUpdateKind => {
                self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
                self.maybe_show_passthrough_idle_hint(ctx, vk, mods, ascii_mode);
                Ok(false)
            }
        }
    }

    fn has_input_in_progress(&self) -> bool {
        self.comp.borrow().is_some() || self.sel_open.get() || client::has_pending_key()
    }

    /// Ends the composition with its text left in the document, and drops any key still waiting for the host's answer.
    /// `Err` when `ctx` refuses the synchronous edit session; nothing has changed then.
    fn settle_composition(&self, ctx: &ITfContext) -> Result<()> {
        let tid = self.tid.get();
        let svc = self.to_object();
        let ctx2 = ctx.clone();
        doc::request(ctx, tid, doc::SYNC_WRITE, move |ec| {
            svc.clear_null_focus_defer();
            let comp_ctx = svc.comp.borrow().as_ref().map(|c| ctx_id(&c.ctx));
            let pending_ctx = svc.pending_ctx.borrow().as_ref().map(ctx_id);
            svc.abandon_pending_key(Some(comp_ctx.or(pending_ctx).unwrap_or_else(|| ctx_id(&ctx2))));
            svc.end_stale_comp(ec, &ctx2, tid);
            Ok(())
        })?;
        self.cand_closed();
        self.poll_ended();
        self.sync_layout_sink_for_comp();
        self.sync_openclose_if_idle_ascii();
        Ok(())
    }

    /// The keyboard is closed, so the app acts on this key: the answers still owed must not be written after it.
    fn settle_before_app_key(&self, ctx: &ITfContext, vk: u32, mods: Mods) {
        if client::has_pending_key() && map_key(vk, mods, false).is_some() && self.settle_composition(ctx).is_err() {
            self.end_own_composition();
        }
    }

    /// Handles a Shift key-up (from either `OnTestKeyUp` or `OnKeyUp`). Always returns `Ok(false)`.
    fn handle_shift_up(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<bool> {
        let vk = wparam.0 as u32;
        if !shift_tap::is_shift_vk(vk) {
            return Ok(false);
        }
        let msg_side = shift_tap::shift_side_from_msg(vk, lparam.0);
        let zero_sc = shift_tap::is_zero_scancode_shift(vk, lparam.0);
        let env = shift_tap::read_env();
        let Some(side) = self.shift_tap.borrow().resolve_up_side(msg_side, zero_sc, env) else {
            self.shift_tap.borrow_mut().interrupt();
            return Ok(false);
        };
        let Some(side) = self.shift_tap.borrow_mut().on_shift_up(side, env, client::now_ms()) else {
            return Ok(false);
        };
        if !self.active.get() || client::blocked() || self.catching_up.get() {
            return Ok(false);
        }
        let Ok(ctx) = pic.ok() else {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        };
        let ctx = ctx.clone();
        if !Self::context_usable(&ctx) {
            return Ok(false);
        }
        let owed = client::has_pending_key();
        let cfg = if owed { client::last_config() } else { client::config_for_shift_tap() };
        let Some(cfg) = cfg else {
            return Ok(false);
        };
        self.sync_langbar_if_simplified_mismatched();
        if !cfg.shift_toggle || !shift_tap::side_allowed(cfg.shift_side, side) {
            return Ok(false);
        }
        if owed {
            // The keys typed before it are in the mode before it, so it waits for them as a key does.
            self.apply_answers(Some(client::REPLY_MS));
            if client::has_pending_key() {
                return Ok(false);
            }
        }
        let Some(dim) = self.doc_mgr_for(&ctx) else {
            return Ok(false);
        };
        self.toggle_doc_english_mode(&dim, Some(&ctx));
        Ok(false)
    }

    fn test_key_up(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<bool> {
        if clears_simplified_hotkey_held_on_up(wparam.0 as u32) {
            self.simplified_hotkey_held.set(None);
        }
        self.keypad_key_up(wparam.0 as u32);
        self.handle_shift_up(pic, wparam, lparam)
    }

    fn key_up(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<bool> {
        if clears_simplified_hotkey_held_on_up(wparam.0 as u32) {
            self.simplified_hotkey_held.set(None);
        }
        self.keypad_key_up(wparam.0 as u32);
        self.handle_shift_up(pic, wparam, lparam)
    }

    fn key_down(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<bool> {
        let started = self.latency.as_ref().map(|_| std::time::Instant::now());
        let vk = wparam.0 as u32;
        if self.observe_shift_or_interrupt_down(vk, lparam) {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        }
        if !self.active.get() {
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if client::blocked() {
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        let Ok(ctx) = pic.ok() else {
            self.simplified_hotkey_held.set(None);
            return Ok(false);
        };
        let ctx = ctx.clone();
        self.on_key_focus_reconcile(&ctx);
        let open = self.sync_observed_openclose();
        let mods = read_mods();
        if clears_simplified_hotkey_held_on_down(vk, mods, shift_tap::is_repeat_lparam(lparam.0)) {
            self.simplified_hotkey_held.set(None);
        }
        if !Self::context_usable(&ctx) {
            self.last_char_kind.set(LastCharKind::Unknown);
            return Ok(false);
        }
        if self.catching_up.get() {
            // The app runs its message loop in the middle of a session: the key has no place among those being answered.
            return Ok(true);
        }
        if self.keypad_key_down(&ctx, vk, mods, lparam) {
            return Ok(true);
        }
        if !client::has_pending_key() && keys::is_simplified_hotkey(vk, mods) {
            return self.handle_simplified_hotkey_down(&ctx, shift_tap::is_repeat_lparam(lparam.0));
        }
        self.poller.borrow_mut().key();
        self.invalidate_presentation();
        let timing = started.and_then(|start| Some((start, self.presentation.try_borrow().ok()?.generation())));
        if keys::is_ctrl_a(vk, mods) && self.has_input_in_progress() {
            let sel_open = self.sel_open.get();
            if self.settle_composition(&ctx).is_err() {
                self.last_char_kind.set(LastCharKind::Unknown);
                self.end_own_composition();
                self.sync_openclose_if_idle_ascii();
                return Ok(false);
            }
            return Ok(sel_open);
        }
        if self.has_input_in_progress() {
            if self.is_held_width_toggle(vk, mods, lparam) {
                return Ok(true);
            }
        } else if self.answers_idle_key(&ctx, vk, mods, open) {
            return Ok(self.is_held_width_toggle(vk, mods, lparam) || self.answer_idle_key(&ctx, vk, mods, open));
        }
        if !open
            && !closed_openclose_allows_cjk_spacing(
                self.comp.borrow().is_some(),
                self.sel_open.get(),
                client::has_pending_key(),
                self.cjk_spacing_active(),
                self.last_char_kind.get() == LastCharKind::Han,
                cjk_spacing::strict_ascii_alnum(vk, mods).is_some(),
            )
        {
            self.settle_before_app_key(&ctx, vk, mods);
            if !preserves_last_char_kind(vk, mods) {
                self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
            }
            self.maybe_show_passthrough_idle_hint(&ctx, vk, mods, true);
            return Ok(false);
        }
        let ascii_mode = !open || self.is_ascii_mode(&ctx);
        let shift_toggle_on = client::last_config().is_some_and(|c| c.shift_toggle);
        if client::has_pending_key() && vk == 0x1B && !mods.alt && !mods.win && !mods.ctrl {
            let tid = self.tid.get();
            let sink: ITfCompositionSink = self.to_interface();
            let svc = self.to_object();
            let spacing_on = self.cjk_spacing_active();
            let ctx2 = ctx.clone();
            let granted = doc::request(&ctx, tid, doc::SYNC_WRITE, move |ec| {
                let svc = svc.get();
                let mut port = RealPendingKeyPort::new(svc, ec, &ctx2, &sink, spacing_on);
                let _ = process_pending_escape(&mut port);
                Ok(())
            });
            if granted.is_err() {
                client::escape_pending_key();
                self.clear_pending_key_meta();
                self.end_own_composition();
                self.sync_openclose_if_idle_ascii();
                return Ok(false);
            }
            self.cand_closed();
            self.poll_ended();
            self.sync_layout_sink_for_comp();
            self.sync_openclose_if_idle_ascii();
            return Ok(true);
        }
        if client::has_pending_key() {
            if keys::is_typing_key(vk, mods) {
                let _ = self.idle_hint.borrow_mut().on_typing_key(shift_toggle_on, true, client::now_ms());
            }
            let tid = self.tid.get();
            let sink: ITfCompositionSink = self.to_interface();
            let svc = self.to_object();
            let spacing_on = self.cjk_spacing_active();
            let outcome = Rc::new(Cell::new(Outcome::default()));
            let (o2, ctx2) = (outcome.clone(), ctx.clone());
            let granted = doc::request(&ctx, tid, doc::SYNC_WRITE, move |ec| {
                let svc = svc.get();
                let mut port = RealPendingKeyPort::new(svc, ec, &ctx2, &sink, spacing_on);
                let res = process_next_key_during_pending(&mut port, vk, mods, ascii_mode);
                let out = match res {
                    NextKeyOutcome::Applied(applied) => Outcome {
                        ran: applied.ran,
                        eaten: applied.eaten,
                        page_keys_open: applied.page_keys_open,
                        sel_open: applied.sel_open,
                        action: applied.action,
                        pending: applied.pending,
                        pred_pending: applied.pred_pending,
                        ..Default::default()
                    },
                    NextKeyOutcome::EnteredPendingWithUi(applied_n) => Outcome {
                        ran: false,
                        eaten: true,
                        page_keys_open: applied_n.page_keys_open,
                        sel_open: applied_n.sel_open,
                        action: applied_n.action,
                        keep_ui: false,
                        entered_pending: true,
                        ..Default::default()
                    },
                    NextKeyOutcome::EnteredPendingKeepUi => {
                        Outcome { eaten: true, keep_ui: true, entered_pending: true, ..Default::default() }
                    }
                    NextKeyOutcome::KeepStillPending => {
                        Outcome { eaten: true, keep_ui: true, still_pending: true, ..Default::default() }
                    }
                    NextKeyOutcome::Aborted { eaten } => Outcome { eaten, pass: true, ..Default::default() },
                    NextKeyOutcome::Passthrough => Outcome::default(),
                };
                o2.set(out);
                Ok(())
            });
            if granted.is_err() {
                // The key goes to the app: the answers still owed must not be written after it.
                self.end_own_composition();
                self.sync_openclose_if_idle_ascii();
                self.sync_langbar_if_simplified_mismatched();
                return Ok(false);
            }
            return Ok(self.finish_sync_outcome(outcome.take(), true, None, true, None));
        }
        self.clear_pending_key_meta();
        let window = self.sel_open.get();
        let composing_now = self.comp.borrow().is_some() || window;
        let idle_due = keys::is_typing_key(vk, mods)
            && self.idle_hint.borrow_mut().on_typing_key(true, composing_now, client::now_ms());
        if ascii_mode && !composing_now {
            if self.cjk_spacing_active()
                && self.last_char_kind.get() == LastCharKind::Han
                && let Some(ch) = cjk_spacing::strict_ascii_alnum(vk, mods)
            {
                let tid = self.tid.get();
                let svc = self.to_object();
                let ctx2 = ctx.clone();
                let ok = Rc::new(Cell::new(false));
                let ok2 = ok.clone();
                let hint_target = Rc::new(Cell::new(None));
                let ht2 = hint_target.clone();
                let granted = doc::request(&ctx, tid, doc::SYNC_WRITE, move |ec| {
                    let svc = svc.get();
                    let mut kind = svc.last_char_kind.get();
                    let r = doc::insert_spaced_ascii(ec, &ctx2, ch, &mut kind);
                    svc.last_char_kind.set(if r.is_ok() { kind } else { LastCharKind::Unknown });
                    ok2.set(r.is_ok());
                    if r.is_ok() && idle_due && shift_toggle_on {
                        ht2.set(modehint::capture_from_context(ec, &ctx2, None));
                    }
                    r
                });
                if granted.is_err() {
                    self.last_char_kind.set(LastCharKind::Unknown);
                } else if ok.get()
                    && mode_hint_enabled(client::last_config())
                    && let Some(target) = hint_target.take()
                {
                    modehint::show(target, true);
                }
                return Ok(granted.is_ok() && ok.get());
            }
            if idle_due && shift_toggle_on {
                self.show_idle_mode_hint(&ctx, true);
            }
            if !preserves_last_char_kind(vk, mods) {
                self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
            }
            return Ok(false);
        }
        let key_mods = keys::core_mods(vk, mods, ascii_mode, composing_now, client::last_config().as_ref());
        let Some(raw_k) = map_key(vk, key_mods, self.page_keys_open.get()) else {
            if idle_due && shift_toggle_on {
                self.show_idle_mode_hint(&ctx, ascii_mode);
            }
            if !composing_now && !preserves_last_char_kind(vk, mods) {
                self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
            }
            return Ok(false);
        };
        if !composing_now && raw_k.kind == keys::KIND_KEYPAD {
            if idle_due && shift_toggle_on {
                self.show_idle_mode_hint(&ctx, ascii_mode);
            }
            self.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
            return Ok(false);
        }
        let k = if ascii_mode && composing_now && self.ascii_on_cfg() {
            keys::translate_ascii_composing(raw_k)
        } else {
            raw_k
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
            let comp_range = svc.comp.borrow().as_ref().and_then(|c| {
                if !same_com_identity(&c.ctx, &ctx2) {
                    return None;
                }
                // SAFETY: live composition verified to belong to `ctx2` in `ec`.
                unsafe { c.composition.GetRange().ok() }
            });
            let composing = svc.comp.borrow().is_some();
            let composing_before = composing || svc.sel_open.get();
            // SAFETY: `ec` is the active edit session cookie for `ctx2`.
            let privacy = unsafe { crate::input::privacy_gate::sample_context(ec, &ctx2, comp_range.as_ref()) };
            svc.last_field_sensitive.set(!privacy.allow_learning);
            svc.sent_from_secure_field.set(privacy.suppress_cand);
            let allow_learning = svc.active.get() && privacy.allow_learning;
            let left_context = if svc.active.get()
                && privacy.allow_learning
                && !composing
                && !svc.sel_open.get()
                && leftctx::should_read_for_key(k)
                && client::allows_left_context()
            {
                let trim_spaces =
                    client::last_config().is_some_and(|c| c.space_behavior == 1 && matches!(c.layout, 0 | 1));
                match appinfo::process_info() {
                    Some(info) if !info.privacy_blocked => {
                        doc::read_left_context(ec, &ctx2, info.is_terminal, trim_spaces)
                    }
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let full_width = svc.types_full_width(ec, &ctx2);
            let reply = client::key(me, k, composing, allow_learning, full_width, left_context);
            let out = match reply {
                Reply::Out(o) => o,
                Reply::Pending => {
                    let _old_meta = svc.pending_key_meta.borrow_mut().replace(PendingKeyMeta {
                        vk,
                        mods: mods_to_bits(mods),
                        composing_before: true,
                    });
                    let _old_ctx = svc.pending_ctx.borrow_mut().replace(ctx2.clone());
                    o2.set(Outcome { eaten: true, keep_ui: true, entered_pending: true, ..Default::default() });
                    return Ok(());
                }
                Reply::Pass => {
                    if svc.end_stale_comp(ec, &ctx2, tid) {
                        o2.set(Outcome { eaten: true, ..Default::default() });
                    }
                    return Ok(());
                }
            };
            o2.set(Outcome { ran: true, ..Default::default() });
            if out.took_over || out.core_error {
                svc.end_stale_comp(ec, &ctx2, tid);
            }
            if out.core_error {
                o2.set(Outcome { ran: true, eaten: composing_before, ..Default::default() });
                return Ok(());
            }
            let mut kind = svc.last_char_kind.get();
            match svc.apply_doc(ec, &ctx2, &sink, atoms, &out, spacing_on, &mut kind) {
                Ok(hl_applied) => {
                    let eaten = if let Some(ch) = passthrough_commit_char(composing_before, &out, vk, mods) {
                        let typed = svc.type_passed_char(ec, &ctx2, (ch, vk, mods), spacing_on, &mut kind).is_ok();
                        if !typed {
                            kind = LastCharKind::Unknown;
                        }
                        typed
                    } else {
                        if !out.handled {
                            kind = cjk_spacing::passthrough_next_kind(vk, mods);
                        }
                        out.handled
                    };
                    svc.last_char_kind.set(kind);
                    svc.record_last_preedit(&out, hl_applied);
                    let page_keys_open = keys::page_keys_open(&out);
                    let sel_open = out.candidate_selected >= 0;
                    let action = capture_action(ec, &ctx2, &svc.comp, &svc.last_anchor, &out, privacy.suppress_cand);
                    let mode_hint =
                        if should_show_post_key_idle_hint(idle_due, client::last_config(), privacy.blocks_hint()) {
                            let hint_comp = svc.comp.borrow().clone();
                            modehint::capture_from_context(ec, &ctx2, hint_comp.as_ref().map(|c| &c.composition))
                        } else {
                            None
                        };
                    let width_hint = svc.adopt_full_width(ec, &ctx2, vk, mods, &out).and_then(|on| {
                        let comp = svc.comp.borrow().clone();
                        Some((modehint::capture_from_context(ec, &ctx2, comp.as_ref().map(|c| &c.composition))?, on))
                    });
                    o2.set(Outcome {
                        ran: true,
                        eaten,
                        page_keys_open,
                        sel_open,
                        action,
                        mode_hint,
                        width_hint,
                        pending: out.pending,
                        pred_pending: out.pred_pending,
                        keep_ui: false,
                        ..Default::default()
                    });
                }
                Err(_) => {
                    svc.abort_comp_on_apply_err(ec, me);
                }
            }
            Ok(())
        });
        let outcome = outcome.take();
        if let (Some(trace), Some((start, generation))) = (&self.latency, timing)
            && granted.is_ok()
            && (outcome.ran || outcome.entered_pending)
            && self.active.get()
            && !self.last_field_sensitive.get()
            && self.presentation.try_borrow().is_ok_and(|pr| pr.generation() == generation)
        {
            trace.key(start, outcome.entered_pending);
        }
        Ok(self.finish_sync_outcome(outcome, granted.is_ok(), Some(me), true, Some(ascii_mode)))
    }
}

impl ITfKeyEventSink_Impl for TextService_Impl {
    fn OnSetFocus(&self, _fforeground: BOOL) -> Result<()> {
        self.guarded(|| {
            let _ = self.shift_tap.try_borrow_mut().map(|mut s| s.interrupt());
            let _ = self.idle_hint.try_borrow_mut().map(|mut h| h.on_focus_or_deactivate());
            self.simplified_hotkey_held.set(None);
            Ok(())
        })
    }
    fn OnTestKeyDown(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        self.guarded_key(|| self.test_key_down(pic, wparam, lparam))
    }
    fn OnTestKeyUp(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        self.guarded_key(|| self.test_key_up(pic, wparam, lparam))
    }
    fn OnKeyDown(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        self.guarded_key(|| self.key_down(pic, wparam, lparam))
    }
    fn OnKeyUp(&self, pic: Ref<'_, ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        self.guarded_key(|| self.key_up(pic, wparam, lparam))
    }
    fn OnPreservedKey(&self, pic: Ref<'_, ITfContext>, rguid: *const GUID) -> Result<BOOL> {
        self.guarded_key(|| self.preserved_key(pic, rguid))
    }
}
