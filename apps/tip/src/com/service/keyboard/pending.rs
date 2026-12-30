use super::rules::ascii_on_last_config;
use crate::com::service::candidates::capture_action;
use crate::com::service::{TextService, TextService_Impl, ctx_id};
use crate::document::doc;
use crate::input::appinfo;
use crate::input::cjk_spacing::{self, LastCharKind};
use crate::input::keys::{self, Key, Mods};
use crate::input::leftctx;
use crate::link::client::{self, PeekPending, ReapResult, Reply};
use crate::link::poll::RowAction;
use crate::tsf::same_com_identity;
use crate::ui::candidate as cand;
use crate::ui::modehint;
use bopomola_protocol::Out;
use std::cell::Cell;
use std::time::Duration;
use windows::Win32::UI::TextServices::{ITfCompositionSink, ITfContext};

/// Returns the printable ASCII character to insert directly when `OnTestKeyDown` already claimed
/// the key (`composing_before == true`) and the core returned without handling the key itself
/// (`!out.handled && out.preedit.is_empty() && out.candidate_selected < 0`, e.g. Rule 21), so
/// IMM32/CUAS hosts do not swallow `VK_PROCESSKEY`.
pub(crate) fn passthrough_commit_char(composing_before: bool, out: &Out, vk: u32, mods: Mods) -> Option<char> {
    if composing_before && !out.core_error && !out.handled && out.preedit.is_empty() && out.candidate_selected < 0 {
        keys::passthrough_ascii(vk, mods)
    } else {
        None
    }
}

/// Single in-flight key metadata held while `PendingKey` recovery waits for `Out(N)` (R2: zeroed on drop; never copied or stored as history).
#[derive(Default, PartialEq, Eq)]
pub(crate) struct PendingKeyMeta {
    pub vk: u32,
    pub mods: u32,
    pub composing_before: bool,
}

impl Drop for PendingKeyMeta {
    fn drop(&mut self) {
        // SAFETY: aligned mutable references to own fields; volatile writes + SeqCst compiler fence prevent dead-store elimination (R2).
        unsafe {
            std::ptr::write_volatile(&mut self.vk, 0);
            std::ptr::write_volatile(&mut self.mods, 0);
            std::ptr::write_volatile(&mut self.composing_before, false);
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

pub(crate) fn mods_to_bits(m: Mods) -> u32 {
    u32::from(m.shift)
        | (u32::from(m.ctrl) << 1)
        | (u32::from(m.alt) << 2)
        | (u32::from(m.win) << 3)
        | (u32::from(m.caps) << 4)
}

pub(crate) fn bits_to_mods(bits: u32) -> Mods {
    Mods {
        shift: bits & (1 << 0) != 0,
        ctrl: bits & (1 << 1) != 0,
        alt: bits & (1 << 2) != 0,
        win: bits & (1 << 3) != 0,
        caps: bits & (1 << 4) != 0,
    }
}

pub(crate) fn empty_out() -> Out {
    Out {
        config_gen: 0,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending: false,
        pred_pending: false,
        commit: Vec::new(),
        preedit: Vec::new(),
        cursor_utf16: 0,
        candidate_selected: -1,
        candidate_first: 0,
        candidate_total: 0,
        candidate_vertical: 0,
        candidate_columns: 0,
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: Vec::new(),
    }
}

pub(crate) struct KeyApplied<S> {
    pub ran: bool,
    pub eaten: bool,
    pub page_keys_open: bool,
    pub sel_open: bool,
    pub action: RowAction<S>,
    pub pending: bool,
    pub pred_pending: bool,
}

pub(crate) trait PendingKeySessionPort<S> {
    fn take_pending_meta(&mut self) -> Option<PendingKeyMeta>;
    fn set_pending_meta(&mut self, meta: PendingKeyMeta);
    fn has_comp(&self) -> bool;
    fn live_page_keys_open(&self) -> bool;
    fn live_sel_open(&self) -> bool;
    fn reset_last_char_kind(&mut self);
    fn end_stale_comp(&mut self);
    fn end_comp_on_apply_err(&mut self);
    fn release_host(&mut self);
    fn doc_apply(&mut self, out: &Out) -> std::result::Result<(), u32>;
    fn doc_apply_empty_escape(&mut self) -> bool;
    fn insert_passthrough_ascii(&mut self, ch: char, vk: u32, mods: Mods) -> bool;
    fn note_unhandled_passthrough(&mut self, vk: u32, mods: Mods);
    fn update_last_preedit(&mut self, out: &Out);
    fn capture_ui_action(&mut self, out: &Out) -> RowAction<S>;
    fn adopt_full_width(&mut self, vk: u32, mods: Mods, out: &Out);
    fn reap_pending_key(&mut self, wait_ms: Option<u64>) -> ReapResult;
    fn escape_pending_key(&mut self);
    fn limit_pending_key(&mut self, deadline_ms: u64);
    fn now_ms(&self) -> u64;
    fn queue_len(&self) -> usize;
    fn push_queued(&mut self, key: QueuedKey);
    fn pop_queued(&mut self) -> Option<QueuedKey>;
    fn clear_queue(&mut self);
    /// Whether the field stopped taking text since the owed key was pressed.
    fn field_refuses_text(&mut self) -> bool;
    fn spells(&self) -> bool;
    /// `leaves_text` for the composition shown and the keys owed and held back.
    fn leaves_text(&self) -> bool;
    fn ascii_on_cfg(&self) -> bool;
    fn allows_left_context_for(&self, k: Key) -> bool;
    fn sample_allow_learning(&mut self) -> bool;
    fn read_left_context(&mut self) -> Vec<u16>;
    fn send_key(&mut self, k: Key, composing: bool, allow_learning: bool, left_context: Vec<u16>) -> Reply;
}

pub(crate) fn apply_key_out_port<S, P: PendingKeySessionPort<S>>(
    port: &mut P,
    meta: PendingKeyMeta,
    out: &Out,
) -> std::result::Result<KeyApplied<S>, ()> {
    if out.took_over || out.core_error {
        port.reset_last_char_kind();
        port.end_stale_comp();
    }
    if out.core_error {
        return Err(());
    }
    if port.doc_apply(out).is_err() {
        port.reset_last_char_kind();
        port.end_comp_on_apply_err();
        port.release_host();
        return Err(());
    }
    let mods = bits_to_mods(meta.mods);
    let eaten = if let Some(ch) = passthrough_commit_char(meta.composing_before, out, meta.vk, mods) {
        port.insert_passthrough_ascii(ch, meta.vk, mods)
    } else {
        if !out.handled {
            port.note_unhandled_passthrough(meta.vk, mods);
        }
        out.handled
    };
    port.adopt_full_width(meta.vk, mods, out);
    port.update_last_preedit(out);
    let page_keys_open = keys::page_keys_open(out);
    let sel_open = out.candidate_selected >= 0;
    let action = port.capture_ui_action(out);
    Ok(KeyApplied {
        ran: true,
        eaten,
        page_keys_open,
        sel_open,
        action,
        pending: out.pending,
        pred_pending: out.pred_pending,
    })
}

/// A key held back while the host owes the answer to an earlier one.
#[derive(Default)]
pub(crate) struct QueuedKey {
    pub meta: PendingKeyMeta,
    pub ascii_mode: bool,
    pub pressed_ms: u64,
}

pub(crate) const QUEUE_MAX: usize = 128;
/// How long after its press a held-back key may still be typed: as long as a key that was sent at once.
pub(crate) const QUEUE_KEEP_MS: u64 = client::REPLY_MS + client::PENDING_KEY_TIMEOUT_MS;

/// Whether a key may be held back: not when what it does depends on a screen the user has not seen yet.
/// `spells`: the layout keeps the candidate window open while composing, and letters never pick from it.
pub(crate) fn queueable(vk: u32, mods: Mods, spells: bool, window: bool) -> bool {
    if vk == VK_BACKSPACE {
        return !(mods.shift || mods.ctrl || mods.alt || mods.win) && (spells || !window);
    }
    keys::passthrough_ascii(vk, mods).is_some() && if spells { is_letter(vk) } else { !window }
}

/// Whether the composition, `shown` characters long, still has text once the keys in front of a Backspace are answered.
/// `stays`: the engine keeps this key in the composition, though it may leave a single character of all that was there, as a tone does.
/// Without that certainty the Backspace may be the app's.
pub(crate) fn leaves_text(
    shown: usize,
    front: impl IntoIterator<Item = (u32, u32)>,
    stays: impl Fn(u32) -> bool,
) -> bool {
    let mut left = shown;
    for (vk, mods) in front {
        match (vk, mods) {
            (VK_BACKSPACE, 0) => left = left.saturating_sub(1),
            (_, 0) if stays(vk) => left = left.min(1),
            _ => return false,
        }
    }
    left > 0
}

const VK_BACKSPACE: u32 = 0x08;

const fn is_letter(vk: u32) -> bool {
    matches!(vk, 0x41..=0x5A)
}

enum CatchUp<S> {
    /// Nothing is owed or held back any more.
    Done(Option<KeyApplied<S>>),
    /// An answer is still owed.
    Waiting(Option<KeyApplied<S>>),
    /// A key failed or its field is gone: the keys behind it must be dropped, never sent again.
    Lost,
}

/// Applies the owed answer, then sends the held-back keys one by one, each after the one before it was answered.
fn catch_up<S, P: PendingKeySessionPort<S>>(port: &mut P, wait_ms: Option<u64>) -> CatchUp<S> {
    let out_n = match port.reap_pending_key(wait_ms) {
        ReapResult::StillPending => return CatchUp::Waiting(None),
        ReapResult::NoPending => {
            let _ = port.take_pending_meta();
            port.clear_queue();
            return CatchUp::Done(None);
        }
        ReapResult::Failed { .. } => {
            let _ = port.take_pending_meta();
            port.reset_last_char_kind();
            port.end_stale_comp();
            return CatchUp::Lost;
        }
        ReapResult::Out(out_n) => out_n,
    };
    let meta_n = port.take_pending_meta().unwrap_or(PendingKeyMeta { vk: 0, mods: 0, composing_before: true });
    if port.field_refuses_text() {
        return void_keys(port);
    }
    let mut behind = port.queue_len();
    let Ok(mut last) = apply_key_out_port(port, meta_n, &out_n) else { return CatchUp::Lost };
    while behind > 0 {
        // The app may end the composition while an answer is written; the queue is empty then.
        let Some(key) = port.pop_queued() else { return CatchUp::Lost };
        behind = port.queue_len();
        if port.field_refuses_text() {
            return void_keys(port);
        }
        match send_after_answers(port, key.meta.vk, bits_to_mods(key.meta.mods), key.ascii_mode, Some(last)) {
            NextKeyOutcome::Applied(applied) if applied.eaten || key.meta.vk == VK_BACKSPACE => last = applied,
            NextKeyOutcome::EnteredPendingWithUi(applied) => {
                port.limit_pending_key(key.pressed_ms.saturating_add(QUEUE_KEEP_MS));
                return CatchUp::Waiting(Some(applied));
            }
            _ => return CatchUp::Lost,
        }
    }
    CatchUp::Done(Some(last))
}

/// The field takes no text any more: what is composed is cleared, not left behind.
fn void_keys<S, P: PendingKeySessionPort<S>>(port: &mut P) -> CatchUp<S> {
    port.release_host();
    if port.has_comp() {
        let _ = port.doc_apply_empty_escape();
    }
    port.reset_last_char_kind();
    CatchUp::Lost
}

pub(crate) enum TimerReapOutcome<S> {
    Applied(KeyApplied<S>),
    /// An answer was applied and a key behind it is now waiting for its own.
    AppliedThenPending(KeyApplied<S>),
    StillPending,
    Failed,
    NoPending,
}

/// `wait_ms`: how long to wait for the owed answer; `None` takes only one that is there.
pub(crate) fn process_pending_timer_reap<S, P: PendingKeySessionPort<S>>(
    port: &mut P,
    wait_ms: Option<u64>,
) -> TimerReapOutcome<S> {
    match catch_up(port, wait_ms) {
        CatchUp::Done(Some(applied)) => TimerReapOutcome::Applied(applied),
        CatchUp::Done(None) => TimerReapOutcome::NoPending,
        CatchUp::Waiting(Some(applied)) => TimerReapOutcome::AppliedThenPending(applied),
        CatchUp::Waiting(None) => TimerReapOutcome::StillPending,
        CatchUp::Lost => {
            port.clear_queue();
            TimerReapOutcome::Failed
        }
    }
}

pub(crate) fn process_pending_escape<S, P: PendingKeySessionPort<S>>(port: &mut P) -> bool {
    port.escape_pending_key();
    port.clear_queue();
    let _ = port.take_pending_meta();
    let ok = port.doc_apply_empty_escape();
    port.reset_last_char_kind();
    ok
}

pub(crate) enum NextKeyOutcome<S> {
    Applied(KeyApplied<S>),
    EnteredPendingWithUi(KeyApplied<S>),
    EnteredPendingKeepUi,
    KeepStillPending,
    Aborted { eaten: bool },
    Passthrough,
}

/// A key arrives while the answer to an earlier one is owed. A key that may be held back does not wait; any other
/// waits for the answers in front of it and is dropped when they do not come.
pub(crate) fn process_next_key_during_pending<S, P: PendingKeySessionPort<S>>(
    port: &mut P,
    vk: u32,
    mods: Mods,
    ascii_mode: bool,
) -> NextKeyOutcome<S> {
    let mut last = None;
    let mut wait_ms = None;
    loop {
        match catch_up(port, wait_ms) {
            CatchUp::Lost => {
                port.clear_queue();
                return NextKeyOutcome::Aborted { eaten: true };
            }
            CatchUp::Done(applied) => return send_after_answers(port, vk, mods, ascii_mode, applied.or(last)),
            CatchUp::Waiting(applied) => last = applied.or(last),
        }
        let window = last.as_ref().map_or_else(|| port.live_sel_open(), |a| a.sel_open);
        let holds = queueable(vk, mods, port.spells(), window) && port.queue_len() < QUEUE_MAX;
        if wait_ms.is_none() && !(holds && (vk != VK_BACKSPACE || port.leaves_text())) {
            wait_ms = Some(client::REPLY_MS);
            continue;
        }
        if holds {
            port.push_queued(QueuedKey {
                meta: PendingKeyMeta { vk, mods: mods_to_bits(mods), composing_before: true },
                ascii_mode,
                pressed_ms: port.now_ms(),
            });
        }
        return last.map_or(NextKeyOutcome::KeepStillPending, NextKeyOutcome::EnteredPendingWithUi);
    }
}

/// Sends a key with nothing owed any more. `outcome_n`: the last answer applied.
fn send_after_answers<S, P: PendingKeySessionPort<S>>(
    port: &mut P,
    vk: u32,
    mods: Mods,
    ascii_mode: bool,
    outcome_n: Option<KeyApplied<S>>,
) -> NextKeyOutcome<S> {
    let composing_after = port.has_comp();
    let (page_keys_after, sel_after) = match &outcome_n {
        Some(a) => (a.page_keys_open, a.sel_open),
        None => (port.live_page_keys_open(), port.live_sel_open()),
    };
    let composing_or_sel_after = composing_after || sel_after;

    if ascii_mode && !composing_after {
        let eaten = if let Some(ch) = keys::passthrough_ascii(vk, mods) {
            port.insert_passthrough_ascii(ch, vk, mods)
        } else {
            port.note_unhandled_passthrough(vk, mods);
            false
        };
        return match outcome_n {
            Some(mut a) => {
                a.eaten = eaten;
                NextKeyOutcome::Applied(a)
            }
            None => NextKeyOutcome::Aborted { eaten },
        };
    }

    let key_mods = keys::core_mods(vk, mods, ascii_mode, composing_or_sel_after, client::last_config().as_ref());
    let Some(raw_k2) = keys::map_key(vk, key_mods, page_keys_after) else {
        return match outcome_n {
            Some(mut a) => {
                a.eaten = false;
                NextKeyOutcome::Applied(a)
            }
            None => NextKeyOutcome::Passthrough,
        };
    };

    let k2 = if ascii_mode && composing_or_sel_after && port.ascii_on_cfg() {
        keys::translate_ascii_composing(raw_k2)
    } else {
        raw_k2
    };
    let allow_learning = port.sample_allow_learning();
    let left_context = if !composing_after && !sel_after && port.allows_left_context_for(k2) {
        port.read_left_context()
    } else {
        Vec::new()
    };

    let k1_claimed_composing = composing_or_sel_after || outcome_n.is_some();

    match port.send_key(k2, composing_after, allow_learning, left_context) {
        Reply::Out(out_k1) => {
            let meta_k1 = PendingKeyMeta { vk, mods: mods_to_bits(mods), composing_before: k1_claimed_composing };
            match apply_key_out_port(port, meta_k1, &out_k1) {
                Ok(applied_k1) => NextKeyOutcome::Applied(applied_k1),
                Err(()) => NextKeyOutcome::Aborted { eaten: out_k1.core_error && k1_claimed_composing },
            }
        }
        Reply::Pending => {
            port.set_pending_meta(PendingKeyMeta { vk, mods: mods_to_bits(mods), composing_before: true });
            match outcome_n {
                Some(a) => NextKeyOutcome::EnteredPendingWithUi(a),
                None => NextKeyOutcome::EnteredPendingKeepUi,
            }
        }
        Reply::Pass => {
            port.reset_last_char_kind();
            port.end_stale_comp();
            NextKeyOutcome::Aborted { eaten: composing_or_sel_after }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CandPendingAction {
    WaitingDiscard,
    NeedReapSession,
    Proceed,
}

pub(crate) fn classify_cand_action_pending(peek: PeekPending) -> CandPendingAction {
    match peek {
        PeekPending::None => CandPendingAction::Proceed,
        PeekPending::Waiting => CandPendingAction::WaitingDiscard,
        PeekPending::Ready | PeekPending::Expired | PeekPending::Broken => CandPendingAction::NeedReapSession,
    }
}

pub(crate) fn should_ignore_langbar_ascii_toggle(active: bool, blocked: bool, has_pending_key: bool) -> bool {
    !active || blocked || has_pending_key
}

pub(in crate::com::service) struct Outcome {
    pub(in crate::com::service) ran: bool,
    pub(in crate::com::service) eaten: bool,
    pub(in crate::com::service) page_keys_open: bool,
    pub(in crate::com::service) sel_open: bool,
    pub(in crate::com::service) action: RowAction<cand::Show>,
    pub(in crate::com::service) mode_hint: Option<modehint::HintTarget>,
    pub(in crate::com::service) width_hint: Option<(modehint::HintTarget, bool)>,
    pub(in crate::com::service) pass: bool,
    pub(in crate::com::service) pending: bool,
    pub(in crate::com::service) pred_pending: bool,
    pub(in crate::com::service) keep_ui: bool,
    pub(in crate::com::service) entered_pending: bool,
    pub(in crate::com::service) still_pending: bool,
}

impl Default for Outcome {
    fn default() -> Self {
        Self {
            ran: false,
            eaten: false,
            page_keys_open: false,
            sel_open: false,
            action: RowAction::Hide,
            mode_hint: None,
            width_hint: None,
            pass: false,
            pending: false,
            pred_pending: false,
            keep_ui: false,
            entered_pending: false,
            still_pending: false,
        }
    }
}

pub(in crate::com::service) struct RealPendingKeyPort<'a> {
    svc: &'a TextService,
    ec: u32,
    ctx: &'a ITfContext,
    tid: u32,
    me: u64,
    atoms: doc::Atoms,
    sink: &'a ITfCompositionSink,
    spacing_on: bool,
    suppress_cand: Cell<bool>,
    privacy_sampled: Cell<bool>,
    last_hl_applied: Cell<bool>,
}

impl<'a> RealPendingKeyPort<'a> {
    pub(in crate::com::service) fn new(
        svc: &'a TextService,
        ec: u32,
        ctx: &'a ITfContext,
        sink: &'a ITfCompositionSink,
        spacing_on: bool,
    ) -> Self {
        svc.catching_up.set(true);
        Self {
            svc,
            ec,
            ctx,
            tid: svc.tid.get(),
            me: ctx_id(ctx),
            atoms: doc::Atoms { composing: svc.atom.get(), active: svc.atom_active.get() },
            sink,
            spacing_on,
            suppress_cand: Cell::new(false),
            privacy_sampled: Cell::new(false),
            last_hl_applied: Cell::new(true),
        }
    }

    fn sample_privacy_once(&self) -> crate::input::privacy_gate::ScopeVerdict {
        let comp_range = self.svc.comp.borrow().as_ref().and_then(|c| {
            if !same_com_identity(&c.ctx, self.ctx) {
                return None;
            }
            // SAFETY: live composition verified to belong to `self.ctx` in `self.ec`.
            unsafe { c.composition.GetRange().ok() }
        });
        // SAFETY: `self.ec` is the active edit session cookie for `self.ctx`.
        let privacy = unsafe { crate::input::privacy_gate::sample_context(self.ec, self.ctx, comp_range.as_ref()) };
        self.svc.last_field_sensitive.set(!privacy.allow_learning);
        self.suppress_cand.set(privacy.suppress_cand);
        self.privacy_sampled.set(true);
        privacy
    }
}

impl Drop for RealPendingKeyPort<'_> {
    fn drop(&mut self) {
        self.svc.catching_up.set(false);
    }
}

impl PendingKeySessionPort<cand::Show> for RealPendingKeyPort<'_> {
    fn take_pending_meta(&mut self) -> Option<PendingKeyMeta> {
        let _old_ctx = self.svc.pending_ctx.try_borrow_mut().ok().and_then(|mut c| c.take());
        self.svc.pending_key_meta.try_borrow_mut().ok().and_then(|mut s| s.take())
    }
    fn set_pending_meta(&mut self, meta: PendingKeyMeta) {
        let _old_meta = self.svc.pending_key_meta.try_borrow_mut().ok().and_then(|mut s| s.replace(meta));
        let _old_ctx = self.svc.pending_ctx.try_borrow_mut().ok().and_then(|mut c| c.replace(self.ctx.clone()));
    }
    fn has_comp(&self) -> bool {
        self.svc.comp.borrow().is_some()
    }
    fn live_page_keys_open(&self) -> bool {
        self.svc.page_keys_open.get()
    }
    fn live_sel_open(&self) -> bool {
        self.svc.sel_open.get()
    }
    fn reset_last_char_kind(&mut self) {
        self.svc.last_char_kind.set(LastCharKind::Unknown);
    }
    fn end_stale_comp(&mut self) {
        self.svc.end_stale_comp(self.ec, self.ctx, self.tid);
    }
    fn end_comp_on_apply_err(&mut self) {
        if let Some(c) = self.svc.reset_comp_state() {
            let _ = doc::end_composition(self.ec, &c);
        }
    }
    fn release_host(&mut self) {
        client::release(self.me);
    }
    fn doc_apply(&mut self, out: &Out) -> std::result::Result<(), u32> {
        let mut kind = self.svc.last_char_kind.get();
        match self.svc.apply_doc(self.ec, self.ctx, self.sink, self.atoms, out, self.spacing_on, &mut kind) {
            Ok(hl_applied) => {
                self.svc.last_char_kind.set(kind);
                self.last_hl_applied.set(hl_applied);
                Ok(())
            }
            Err(e) => Err(e.code().0 as u32),
        }
    }
    fn doc_apply_empty_escape(&mut self) -> bool {
        let mut kind = self.svc.last_char_kind.get();
        let ok = self.svc.apply_doc(self.ec, self.ctx, self.sink, self.atoms, &empty_out(), false, &mut kind).is_ok();
        if !ok {
            self.end_stale_comp();
        }
        *self.svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        ok
    }
    fn insert_passthrough_ascii(&mut self, ch: char, vk: u32, mods: Mods) -> bool {
        let mut kind = self.svc.last_char_kind.get();
        let typed = self.svc.type_passed_char(self.ec, self.ctx, (ch, vk, mods), self.spacing_on, &mut kind).is_ok();
        self.svc.last_char_kind.set(if typed { kind } else { LastCharKind::Unknown });
        typed
    }
    fn note_unhandled_passthrough(&mut self, vk: u32, mods: Mods) {
        self.svc.last_char_kind.set(cjk_spacing::passthrough_next_kind(vk, mods));
    }
    fn update_last_preedit(&mut self, out: &Out) {
        self.svc.record_last_preedit(out, self.last_hl_applied.get());
    }
    fn capture_ui_action(&mut self, out: &Out) -> RowAction<cand::Show> {
        if !self.privacy_sampled.get() {
            let _ = self.sample_privacy_once();
        }
        capture_action(self.ec, self.ctx, &self.svc.comp, &self.svc.last_anchor, out, self.suppress_cand.get())
    }
    fn adopt_full_width(&mut self, vk: u32, mods: Mods, out: &Out) {
        self.svc.adopt_full_width(self.ec, self.ctx, vk, mods, out);
    }
    fn reap_pending_key(&mut self, wait_ms: Option<u64>) -> ReapResult {
        client::reap_pending_key(wait_ms.map(Duration::from_millis))
    }
    fn escape_pending_key(&mut self) {
        client::escape_pending_key();
    }
    fn limit_pending_key(&mut self, deadline_ms: u64) {
        client::limit_pending_key(deadline_ms);
    }
    fn now_ms(&self) -> u64 {
        client::now_ms()
    }
    fn queue_len(&self) -> usize {
        self.svc.key_queue.try_borrow().map_or(0, |q| q.len())
    }
    fn push_queued(&mut self, key: QueuedKey) {
        if let Ok(mut q) = self.svc.key_queue.try_borrow_mut() {
            // Room for all at once, so that growing leaves no copy behind.
            let room = QUEUE_MAX - q.len();
            q.reserve_exact(room);
            q.push_back(key);
        }
    }
    fn pop_queued(&mut self) -> Option<QueuedKey> {
        let mut q = self.svc.key_queue.try_borrow_mut().ok()?;
        let key = std::mem::take(q.front_mut()?);
        q.pop_front();
        Some(key)
    }
    fn clear_queue(&mut self) {
        self.svc.clear_key_queue();
    }
    fn field_refuses_text(&mut self) -> bool {
        !self.svc.active.get()
            || !TextService_Impl::context_usable(self.ctx)
            || (self.sample_privacy_once().suppress_cand && !self.svc.sent_from_secure_field.get())
    }
    fn spells(&self) -> bool {
        client::last_config().is_some_and(|c| matches!(c.layout, 2 | 3))
    }
    fn leaves_text(&self) -> bool {
        let Some(cfg) = client::last_config() else { return false };
        let stays = |vk| {
            keys::map_key(vk, Mods::default(), false).is_some_and(|k| {
                k.kind == keys::KIND_CHAR
                    && if self.spells() { is_letter(vk) } else { keys::may_eat(&cfg, false, false, k) }
            })
        };
        // One Backspace takes a whole mark, also one written as two characters (`……`).
        let mut before = None;
        let shown = char::decode_utf16(self.svc.last_preedit.borrow().0.iter().copied())
            .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
            .filter(|c| !c.is_whitespace() && before.replace(*c) != Some(*c))
            .count();
        let owed = self.svc.pending_key_meta.borrow();
        let queue = self.svc.key_queue.borrow();
        leaves_text(shown, owed.iter().chain(queue.iter().map(|k| &k.meta)).map(|m| (m.vk, m.mods)), stays)
    }
    fn ascii_on_cfg(&self) -> bool {
        ascii_on_last_config()
    }
    fn allows_left_context_for(&self, k: Key) -> bool {
        self.svc.active.get() && leftctx::should_read_for_key(k) && client::allows_left_context()
    }
    fn sample_allow_learning(&mut self) -> bool {
        let privacy = self.sample_privacy_once();
        self.svc.active.get() && privacy.allow_learning
    }
    fn read_left_context(&mut self) -> Vec<u16> {
        let trim_spaces = client::last_config().is_some_and(|c| c.space_behavior == 1 && matches!(c.layout, 0 | 1));
        match appinfo::process_info() {
            Some(info) if !info.privacy_blocked => {
                doc::read_left_context(self.ec, self.ctx, info.is_terminal, trim_spaces)
            }
            _ => Vec::new(),
        }
    }
    fn send_key(&mut self, k: Key, composing: bool, allow_learning: bool, left_context: Vec<u16>) -> Reply {
        let full_width = self.svc.types_full_width(self.ec, self.ctx);
        self.svc.sent_from_secure_field.set(self.suppress_cand.get());
        client::key(self.me, k, composing, allow_learning, full_width, left_context)
    }
}
