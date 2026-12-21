use super::rules::ascii_on_last_config;
use crate::com::service::candidates::capture_action;
use crate::com::service::{ctx_id, end_stale, TextService};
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
#[derive(PartialEq, Eq)]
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
    fn reap_pending_key(&mut self, wait_ms: Option<u64>) -> ReapResult;
    fn escape_pending_key(&mut self);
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
    if out.took_over {
        port.reset_last_char_kind();
        port.end_stale_comp();
    }
    if out.core_error {
        return Ok(KeyApplied {
            ran: true,
            eaten: false,
            page_keys_open: false,
            sel_open: false,
            action: RowAction::Hide,
            pending: false,
            pred_pending: false,
        });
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

pub(crate) enum TimerReapOutcome<S> {
    Applied(KeyApplied<S>),
    StillPending,
    Failed,
    ApplyFailed,
    NoPending,
}

pub(crate) fn process_pending_timer_reap<S, P: PendingKeySessionPort<S>>(port: &mut P) -> TimerReapOutcome<S> {
    match port.reap_pending_key(None) {
        ReapResult::NoPending => {
            let _ = port.take_pending_meta();
            TimerReapOutcome::NoPending
        }
        ReapResult::StillPending => TimerReapOutcome::StillPending,
        ReapResult::Failed { .. } => {
            let _ = port.take_pending_meta();
            port.reset_last_char_kind();
            port.end_stale_comp();
            TimerReapOutcome::Failed
        }
        ReapResult::Out(out_n) => {
            let meta = port.take_pending_meta().unwrap_or(PendingKeyMeta { vk: 0, mods: 0, composing_before: true });
            match apply_key_out_port(port, meta, &out_n) {
                Ok(applied) => TimerReapOutcome::Applied(applied),
                Err(()) => TimerReapOutcome::ApplyFailed,
            }
        }
    }
}

pub(crate) fn process_pending_escape<S, P: PendingKeySessionPort<S>>(port: &mut P) -> bool {
    port.escape_pending_key();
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

pub(crate) fn process_next_key_during_pending<S, P: PendingKeySessionPort<S>>(
    port: &mut P,
    vk: u32,
    mods: Mods,
    ascii_mode: bool,
) -> NextKeyOutcome<S> {
    let outcome_n = match port.reap_pending_key(Some(client::REPLY_MS)) {
        ReapResult::Failed { .. } => {
            let _ = port.take_pending_meta();
            port.reset_last_char_kind();
            port.end_stale_comp();
            return NextKeyOutcome::Aborted { eaten: true };
        }
        ReapResult::StillPending => return NextKeyOutcome::KeepStillPending,
        ReapResult::NoPending => {
            let _ = port.take_pending_meta();
            None
        }
        ReapResult::Out(out_n) => {
            let meta_n = port.take_pending_meta().unwrap_or(PendingKeyMeta { vk: 0, mods: 0, composing_before: true });
            match apply_key_out_port(port, meta_n, &out_n) {
                Ok(applied_n) => Some(applied_n),
                Err(()) => return NextKeyOutcome::Aborted { eaten: true },
            }
        }
    };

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

    let key_mods = if ascii_mode { mods } else { Mods { caps: false, ..mods } };
    let Some(raw_k2) = keys::map_key(vk, key_mods, page_keys_after) else {
        return match outcome_n {
            Some(mut a) => {
                a.eaten = true;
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
                Err(()) => NextKeyOutcome::Aborted { eaten: false },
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
        let stale = self.svc.comp.borrow_mut().take();
        *self.svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        self.svc.clear_anchor_cache();
        self.svc.clear_layout_retry();
        if let Some(s) = stale {
            end_stale(self.ec, self.ctx, self.tid, s);
        }
    }
    fn end_comp_on_apply_err(&mut self) {
        let open = self.svc.comp.borrow_mut().take();
        *self.svc.last_preedit.borrow_mut() = (Vec::new(), 0, None);
        self.svc.clear_anchor_cache();
        self.svc.clear_layout_retry();
        if let Some(c) = open {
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
        let res = if self.spacing_on && kind == LastCharKind::Han && cjk_spacing::strict_ascii_alnum(vk, mods).is_some()
        {
            doc::insert_spaced_ascii(self.ec, self.ctx, ch, &mut kind)
        } else {
            let r = doc::insert_plain_ascii(self.ec, self.ctx, ch);
            if r.is_ok() {
                kind = cjk_spacing::passthrough_next_kind(vk, mods);
            }
            r
        };
        if res.is_ok() {
            self.svc.last_char_kind.set(kind);
            true
        } else {
            self.svc.last_char_kind.set(LastCharKind::Unknown);
            false
        }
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
    fn reap_pending_key(&mut self, wait_ms: Option<u64>) -> ReapResult {
        client::reap_pending_key(wait_ms.map(Duration::from_millis))
    }
    fn escape_pending_key(&mut self) {
        client::escape_pending_key();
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
        client::key(self.me, k, composing, allow_learning, left_context)
    }
}
