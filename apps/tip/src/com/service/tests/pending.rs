use crate::com::service::keyboard::pending::*;
use crate::input::keys::{self, Key, Mods};
use crate::link::client::{PeekPending, ReapResult, Reply};
use crate::link::poll::RowAction;
use bopomola_protocol::{ClientConfig, Out};
use std::collections::VecDeque;
use std::mem::offset_of;

fn rule21_out() -> Out {
    Out {
        config_gen: 1,
        ran: true,
        core_error: false,
        took_over: false,
        handled: false,
        pending: false,
        pred_pending: false,
        commit: vec![0x300C],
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

#[test]
fn passthrough_commit_char_inserts_only_on_composing_rule21_printable_ascii() {
    let out = rule21_out();
    let plain = Mods::default();
    let shift = Mods { shift: true, ..plain };
    let caps = Mods { caps: true, ..plain };
    let caps_shift = Mods { caps: true, shift: true, ..plain };

    assert_eq!(passthrough_commit_char(true, &out, 0x32, shift), Some('@'));
    assert_eq!(passthrough_commit_char(true, &out, 0x33, shift), Some('#'));
    assert_eq!(passthrough_commit_char(true, &out, 0xBD, shift), Some('_'));
    assert_eq!(passthrough_commit_char(true, &out, 0x41, shift), Some('A'));
    assert_eq!(passthrough_commit_char(true, &out, 0x35, plain), Some('5'));
    assert_eq!(passthrough_commit_char(true, &out, 0x36, plain), Some('6'));

    let rule1_non_empty = Out { commit: Vec::new(), preedit: vec![0x4F60], ..out.clone() };
    assert_eq!(passthrough_commit_char(true, &rule1_non_empty, 0x41, caps), None);
    assert_eq!(passthrough_commit_char(true, &rule1_non_empty, 0x20, caps), None);
    let took_over_empty = Out { took_over: true, commit: Vec::new(), ..out.clone() };
    assert_eq!(passthrough_commit_char(true, &took_over_empty, 0x41, caps), Some('A'));
    assert_eq!(passthrough_commit_char(true, &took_over_empty, 0x41, caps_shift), Some('a'));
    assert_eq!(passthrough_commit_char(true, &took_over_empty, 0x20, caps), Some(' '));

    assert_eq!(passthrough_commit_char(false, &out, 0x32, shift), None);
    assert_eq!(passthrough_commit_char(false, &out, 0x41, shift), None);

    let handled = Out { handled: true, ..out.clone() };
    assert_eq!(passthrough_commit_char(true, &handled, 0x32, shift), None);

    let err = Out { core_error: true, ..out.clone() };
    assert_eq!(passthrough_commit_char(true, &err, 0x32, shift), None);

    let with_preedit = Out { preedit: vec![0x4F60], ..out.clone() };
    assert_eq!(passthrough_commit_char(true, &with_preedit, 0x32, shift), None);

    let with_cand = Out { candidate_selected: 0, ..out.clone() };
    assert_eq!(passthrough_commit_char(true, &with_cand, 0x32, shift), None);

    assert_eq!(passthrough_commit_char(true, &out, 0x41, Mods { ctrl: true, ..plain }), None);
    assert_eq!(passthrough_commit_char(true, &out, 0x41, Mods { alt: true, ..plain }), None);
    assert_eq!(passthrough_commit_char(true, &out, 0x41, Mods { win: true, ..plain }), None);

    for vk in [0x0D, 0x1B, 0x25, 0x09, 0x08, 0x2E, 0x21, 0x70] {
        assert_eq!(passthrough_commit_char(true, &out, vk, plain), None, "vk {vk:#x}");
    }
}

#[test]
fn pending_key_meta_drop_zeroes_all_fields() {
    let mut slot =
        std::mem::MaybeUninit::<PendingKeyMeta>::new(PendingKeyMeta { vk: 0x41, mods: 0b1011, composing_before: true });
    // SAFETY: `slot` holds an initialized `PendingKeyMeta` and is dropped only here.
    unsafe { slot.assume_init_drop() };
    let bytes = slot.as_ptr().cast::<u8>();
    // SAFETY: `slot` owns the storage for the whole test, and each read is one field at its own offset and type.
    unsafe {
        assert_eq!(bytes.add(offset_of!(PendingKeyMeta, vk)).cast::<u32>().read_volatile(), 0);
        assert_eq!(bytes.add(offset_of!(PendingKeyMeta, mods)).cast::<u32>().read_volatile(), 0);
        assert_eq!(bytes.add(offset_of!(PendingKeyMeta, composing_before)).read_volatile(), 0);
    }
}

#[derive(Clone, PartialEq, Eq)]
struct TestShow {
    candidates: Vec<Vec<u16>>,
}

struct MockTipPort {
    meta: Option<PendingKeyMeta>,
    queue: VecDeque<QueuedKey>,
    has_comp: bool,
    live_page_keys_open: bool,
    live_sel_open: bool,
    preedit: Vec<u16>,
    inserted_ascii: Vec<char>,
    end_stale_calls: u32,
    end_apply_err_calls: u32,
    release_calls: u32,
    escape_calls: u32,
    doc_apply_err: Option<u32>,
    reap_result: ReapResult,
    send_reply: Reply,
    sent_keys: Vec<(Key, bool, bool, Vec<u16>)>,
    read_left_calls: u32,
    left_context_value: Vec<u16>,
    ascii_on_cfg: bool,
    kind_reset_calls: u32,
    unhandled_passthroughs: Vec<u32>,
    empty_escape_applied: bool,
}

impl MockTipPort {
    fn new(meta: PendingKeyMeta) -> Self {
        Self {
            meta: Some(meta),
            queue: VecDeque::new(),
            has_comp: true,
            live_page_keys_open: false,
            live_sel_open: false,
            preedit: "他".encode_utf16().collect(),
            inserted_ascii: Vec::new(),
            end_stale_calls: 0,
            end_apply_err_calls: 0,
            release_calls: 0,
            escape_calls: 0,
            doc_apply_err: None,
            reap_result: ReapResult::NoPending,
            send_reply: Reply::Pass,
            sent_keys: Vec::new(),
            read_left_calls: 0,
            left_context_value: "前文".encode_utf16().collect(),
            ascii_on_cfg: true,
            kind_reset_calls: 0,
            unhandled_passthroughs: Vec::new(),
            empty_escape_applied: false,
        }
    }

    fn idle(meta: PendingKeyMeta) -> Self {
        Self { has_comp: false, preedit: Vec::new(), ..Self::new(meta) }
    }
}

impl PendingKeySessionPort<TestShow> for MockTipPort {
    fn take_pending_meta(&mut self) -> Option<PendingKeyMeta> {
        self.meta.take()
    }
    fn set_pending_meta(&mut self, meta: PendingKeyMeta) {
        self.meta = Some(meta);
    }
    fn has_comp(&self) -> bool {
        self.has_comp
    }
    fn live_page_keys_open(&self) -> bool {
        self.live_page_keys_open
    }
    fn live_sel_open(&self) -> bool {
        self.live_sel_open
    }
    fn reset_last_char_kind(&mut self) {
        self.kind_reset_calls += 1;
    }
    fn end_stale_comp(&mut self) {
        self.end_stale_calls += 1;
        self.has_comp = false;
        self.preedit.clear();
    }
    fn end_comp_on_apply_err(&mut self) {
        self.end_apply_err_calls += 1;
        self.has_comp = false;
        self.preedit.clear();
    }
    fn release_host(&mut self) {
        self.release_calls += 1;
    }
    fn doc_apply(&mut self, out: &Out) -> std::result::Result<(), u32> {
        if let Some(hr) = self.doc_apply_err {
            return Err(hr);
        }
        self.has_comp = !out.preedit.is_empty();
        self.preedit = out.preedit.clone();
        Ok(())
    }
    fn doc_apply_empty_escape(&mut self) -> bool {
        self.empty_escape_applied = true;
        self.has_comp = false;
        self.preedit.clear();
        true
    }
    fn insert_passthrough_ascii(&mut self, ch: char, _vk: u32, _mods: Mods) -> bool {
        self.inserted_ascii.push(ch);
        true
    }
    fn note_unhandled_passthrough(&mut self, vk: u32, _mods: Mods) {
        self.unhandled_passthroughs.push(vk);
    }
    fn update_last_preedit(&mut self, _out: &Out) {}
    fn adopt_full_width(&mut self, _vk: u32, _mods: Mods, _out: &Out) {}
    fn capture_ui_action(&mut self, out: &Out) -> RowAction<TestShow> {
        let show = (!out.candidates.is_empty()).then(|| TestShow { candidates: out.candidates.clone() });
        crate::link::poll::row_action_for(out, show)
    }
    fn reap_pending_key(&mut self, _wait_ms: Option<u64>) -> ReapResult {
        self.reap_result.clone()
    }
    fn escape_pending_key(&mut self) {
        self.escape_calls += 1;
    }
    fn limit_pending_key(&mut self, _deadline_ms: u64) {}
    fn now_ms(&self) -> u64 {
        0
    }
    fn queue_len(&self) -> usize {
        self.queue.len()
    }
    fn push_queued(&mut self, key: QueuedKey) {
        self.queue.push_back(key);
    }
    fn pop_queued(&mut self) -> Option<QueuedKey> {
        self.queue.pop_front()
    }
    fn clear_queue(&mut self) {
        self.queue.clear();
    }
    fn field_refuses_text(&mut self) -> bool {
        false
    }
    fn spells(&self) -> bool {
        false
    }
    fn leaves_text(&self) -> bool {
        false
    }
    fn ascii_on_cfg(&self) -> bool {
        self.ascii_on_cfg
    }
    fn allows_left_context_for(&self, k: Key) -> bool {
        crate::input::leftctx::should_read_for_key(k)
    }
    fn sample_allow_learning(&mut self) -> bool {
        true
    }
    fn read_left_context(&mut self) -> Vec<u16> {
        self.read_left_calls += 1;
        self.left_context_value.clone()
    }
    fn send_key(&mut self, k: Key, composing: bool, allow_learning: bool, left_context: Vec<u16>) -> Reply {
        self.sent_keys.push((k, composing, allow_learning, left_context));
        self.send_reply.clone()
    }
}

fn out_with(pre: &str, commit: &str, cand_sel: i32, cand_vert: u8, cands: Vec<&str>) -> Out {
    let preedit: Vec<u16> = pre.encode_utf16().collect();
    let commit_u16: Vec<u16> = commit.encode_utf16().collect();
    let candidates: Vec<Vec<u16>> = cands.into_iter().map(|s| s.encode_utf16().collect()).collect();
    let len = candidates.len() as u32;
    Out {
        config_gen: 1,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending: false,
        pred_pending: false,
        commit: commit_u16,
        cursor_utf16: preedit.len() as u32,
        preedit,
        candidate_selected: cand_sel,
        candidate_first: 0,
        candidate_total: len,
        candidate_vertical: cand_vert,
        candidate_columns: 0,
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates,
    }
}

#[test]
fn pending_key_row3_out_n_flips_page_keys_open_before_k1_rederivation() {
    let mut port = MockTipPort::new(PendingKeyMeta { vk: 0x28, mods: 0, composing_before: true });
    port.live_page_keys_open = false;
    port.reap_result = ReapResult::Out(out_with("他", "", 0, 1, vec!["他", "她"]));
    let k1_out = out_with("他", "", 1, 1, vec!["它", "塔"]);
    port.send_reply = Reply::Out(k1_out);

    let res = process_next_key_during_pending(&mut port, 0x22, Mods::default(), false);
    assert!(matches!(res, NextKeyOutcome::Applied(_)));
    assert_eq!(port.sent_keys.len(), 1);
    assert_eq!(port.sent_keys[0].0.kind, 15, "PageDown re-derived from post-Out(N) page_keys_open=true");
    assert!(port.sent_keys[0].1, "composing_after == true");
}

#[test]
fn pending_key_row3_out_n_ends_comp_with_ascii_mode_true_and_false_rule21_and_left_ctx() {
    let mut p_ascii = MockTipPort::new(PendingKeyMeta { vk: 0x0D, mods: 0, composing_before: true });
    p_ascii.reap_result = ReapResult::Out(out_with("", "他", -1, 0, vec![]));
    let res = process_next_key_during_pending(&mut p_ascii, 0x41, Mods::default(), true);
    assert!(matches!(res, NextKeyOutcome::Applied(ref applied) if applied.eaten));
    assert!(p_ascii.sent_keys.is_empty(), "ascii_mode && !composing_after must NOT send ClientMsg::Key");
    assert_eq!(p_ascii.inserted_ascii, vec!['a']);

    let mut p_zh = MockTipPort::new(PendingKeyMeta {
        vk: 0x32,
        mods: mods_to_bits(Mods { shift: true, ..Mods::default() }),
        composing_before: true,
    });
    let mut out_n_rule21 = out_with("", "他", -1, 0, vec![]);
    out_n_rule21.handled = false;
    p_zh.reap_result = ReapResult::Out(out_n_rule21);
    p_zh.send_reply = Reply::Out(out_with("ㄊ", "", -1, 0, vec![]));

    let res2 = process_next_key_during_pending(&mut p_zh, 0x57, Mods::default(), false);
    assert!(matches!(res2, NextKeyOutcome::Applied(_)));
    assert_eq!(p_zh.inserted_ascii, vec!['@'], "Out(N) Rule 21 inserted '@' via N's PendingKeyMeta");
    assert_eq!(p_zh.read_left_calls, 1, "K+1 read left_context at new composition start");
    assert_eq!(p_zh.sent_keys.len(), 1);
    assert!(!p_zh.sent_keys[0].1, "composing_after == false");
    assert_eq!(p_zh.sent_keys[0].3, "前文".encode_utf16().collect::<Vec<u16>>());
}

#[test]
fn pending_key_row3_out_n_ends_comp_k1_s0_unhandled_printable_ascii_uses_rule21() {
    let mut p = MockTipPort::new(PendingKeyMeta { vk: 0x0D, mods: 0, composing_before: true });
    p.reap_result = ReapResult::Out(out_with("", "他", -1, 0, vec![]));
    let mut s0_unhandled = out_with("", "", -1, 0, vec![]);
    s0_unhandled.handled = false;
    p.send_reply = Reply::Out(s0_unhandled);

    let res = process_next_key_during_pending(&mut p, 0xDB, Mods::default(), false);
    assert!(matches!(res, NextKeyOutcome::Applied(ref applied) if applied.eaten));
    assert_eq!(p.inserted_ascii, vec!['['], "Rule 21 inserts S0-unhandled printable ASCII claimed during PendingKey");
}

#[test]
fn pending_key_row3_ascii_mode_non_printable_passes_through_and_resets_last_char_kind() {
    let mut p = MockTipPort::new(PendingKeyMeta { vk: 0x0D, mods: 0, composing_before: true });
    p.reap_result = ReapResult::Out(out_with("", "他", -1, 0, vec![]));
    let res = process_next_key_during_pending(&mut p, 0x0D, Mods::default(), true);
    assert!(matches!(res, NextKeyOutcome::Applied(ref applied) if applied.ran && !applied.eaten));
    assert!(p.sent_keys.is_empty());
    assert!(p.inserted_ascii.is_empty());
    assert_eq!(p.unhandled_passthroughs, vec![0x0D]);
}

#[test]
fn pending_key_row3_out_n_failure_aborts_k1_without_sending() {
    let mut p1 = MockTipPort::new(PendingKeyMeta { vk: 0x41, mods: 0, composing_before: true });
    p1.reap_result = ReapResult::Failed { timed_out_5s: true };
    let res1 = process_next_key_during_pending(&mut p1, 0x42, Mods::default(), false);
    assert!(matches!(res1, NextKeyOutcome::Aborted { eaten: true }));
    assert!(p1.sent_keys.is_empty(), "K+1 must NOT be sent when Out(N) fails");
    assert_eq!(p1.end_stale_calls, 1);
    assert!(p1.meta.is_none());

    let mut p2 = MockTipPort::new(PendingKeyMeta { vk: 0x41, mods: 0, composing_before: true });
    p2.reap_result = ReapResult::Out(out_with("他", "", -1, 0, vec![]));
    p2.doc_apply_err = Some(0x8000_4005);
    let res2 = process_next_key_during_pending(&mut p2, 0x42, Mods::default(), false);
    assert!(matches!(res2, NextKeyOutcome::Aborted { eaten: true }));
    assert!(p2.sent_keys.is_empty(), "K+1 must NOT be sent when Out(N) doc::apply fails");
    assert_eq!(p2.end_apply_err_calls, 1);
    assert_eq!(p2.release_calls, 1);

    let mut p3 = MockTipPort::new(PendingKeyMeta { vk: 0x20, mods: 0, composing_before: true });
    p3.reap_result = ReapResult::Out(Out { core_error: true, handled: false, ..empty_out() });
    let res3 = process_next_key_during_pending(&mut p3, 0x0D, Mods::default(), false);
    assert!(matches!(res3, NextKeyOutcome::Aborted { eaten: true }));
    assert!(p3.sent_keys.is_empty() && !p3.has_comp);
}

#[test]
fn pending_key_row3_out_n_succeeds_while_k1_times_out_still_publishes_out_n_ui() {
    let mut port = MockTipPort::new(PendingKeyMeta { vk: 0x28, mods: 0, composing_before: true });
    port.reap_result = ReapResult::Out(out_with("他", "", 0, 1, vec!["他", "她"]));
    port.send_reply = Reply::Pending;

    let res = process_next_key_during_pending(&mut port, 0x32, Mods::default(), false);
    match res {
        NextKeyOutcome::EnteredPendingWithUi(applied_n) => {
            assert!(applied_n.page_keys_open && applied_n.sel_open);
            assert!(matches!(applied_n.action, RowAction::Replace(Some(ref s)) if s.candidates.len() == 2));
        }
        _ => panic!("expected EnteredPendingWithUi with Out(N)'s UI"),
    }
    assert!(
        port.meta.as_ref().is_some_and(|m| m.vk == 0x32 && m.composing_before),
        "new PendingKeyMeta stored for K+1"
    );
}

#[test]
fn pending_key_row6_cand_action_discards_stale_click_waiting_and_ready_reap() {
    assert_eq!(classify_cand_action_pending(PeekPending::None), CandPendingAction::Proceed);
    assert_eq!(classify_cand_action_pending(PeekPending::Waiting), CandPendingAction::WaitingDiscard);
    assert_eq!(classify_cand_action_pending(PeekPending::Ready), CandPendingAction::NeedReapSession);
    assert_eq!(classify_cand_action_pending(PeekPending::Expired), CandPendingAction::NeedReapSession);
    assert_eq!(classify_cand_action_pending(PeekPending::Broken), CandPendingAction::NeedReapSession);

    let mut port = MockTipPort::new(PendingKeyMeta { vk: 0x31, mods: 0, composing_before: true });
    port.reap_result = ReapResult::Out(out_with("她", "", 0, 1, vec!["她"]));
    match process_pending_timer_reap(&mut port, None) {
        TimerReapOutcome::Applied(a) => assert!(a.sel_open && a.page_keys_open),
        _ => panic!("expected Applied"),
    }
    assert!(port.sent_keys.is_empty());
    assert!(port.meta.is_none());
}

#[test]
fn pending_key_row7_langbar_set_ascii_guard_blocks_before_flipping_ascii_dims() {
    assert!(!should_ignore_langbar_ascii_toggle(true, false, false));
    assert!(
        should_ignore_langbar_ascii_toggle(true, false, true),
        "PendingKey blocks SetAscii before toggle_ascii_dim"
    );
    assert!(should_ignore_langbar_ascii_toggle(false, false, false));
    assert!(should_ignore_langbar_ascii_toggle(true, true, false));
}

#[test]
fn pending_key_row4_esc_zero_io_local_escape_clears_preedit_and_underline() {
    let mut port = MockTipPort::new(PendingKeyMeta { vk: 0x41, mods: 0, composing_before: true });
    assert!(process_pending_escape(&mut port));
    assert_eq!(port.escape_calls, 1);
    assert!(port.empty_escape_applied);
    assert!(!port.has_comp && port.preedit.is_empty());
    assert!(port.meta.is_none());
    assert_eq!(port.kind_reset_calls, 1);
}

#[test]
fn pending_key_row5_5s_expiry_calls_end_stale() {
    let mut port = MockTipPort::new(PendingKeyMeta { vk: 0x41, mods: 0, composing_before: true });
    port.reap_result = ReapResult::Failed { timed_out_5s: true };
    assert!(matches!(process_pending_timer_reap(&mut port, None), TimerReapOutcome::Failed));
    assert_eq!(port.end_stale_calls, 1);
    assert!(!port.has_comp && port.preedit.is_empty());
    assert!(port.meta.is_none());
}

#[test]
fn idle_pending_key_next_key_reap_opens_comp_and_sends_space_or_backspace() {
    let mut port = MockTipPort::idle(PendingKeyMeta { vk: 0x53, mods: 0, composing_before: true });
    port.reap_result = ReapResult::Out(out_with("ㄋ", "", -1, 0, vec![]));
    port.send_reply = Reply::Out(out_with("呢", "", -1, 0, vec![]));

    let res = process_next_key_during_pending(&mut port, 0x20, Mods::default(), false);
    assert!(matches!(res, NextKeyOutcome::Applied(ref applied) if applied.eaten));
    assert_eq!(port.sent_keys.len(), 1);
    assert_eq!(port.sent_keys[0].0.kind, 2, "Space mapped to KIND_SPACE (2)");
    assert!(port.sent_keys[0].1, "composing_after == true because Out(N) opened composition");
    assert!(port.has_comp);
    assert_eq!(port.preedit, "呢".encode_utf16().collect::<Vec<u16>>());
    assert!(port.meta.is_none());

    let mut port2 = MockTipPort::idle(PendingKeyMeta { vk: 0x53, mods: 0, composing_before: true });
    port2.reap_result = ReapResult::Out(out_with("ㄋ", "", -1, 0, vec![]));
    port2.send_reply = Reply::Out(out_with("", "", -1, 0, vec![]));
    let res2 = process_next_key_during_pending(&mut port2, 0x08, Mods::default(), false);
    assert!(matches!(res2, NextKeyOutcome::Applied(ref applied) if applied.eaten));
    assert_eq!(port2.sent_keys[0].0.kind, 4, "Backspace mapped to KIND_BACKSPACE (4)");
    assert!(port2.sent_keys[0].1);
    assert!(!port2.has_comp);
}

#[test]
fn idle_pending_key_deferred_reap_unhandled_empty_out_inserts_passthrough_ascii() {
    let mut port = MockTipPort::idle(PendingKeyMeta {
        vk: 0x41,
        mods: mods_to_bits(Mods { shift: true, ..Mods::default() }),
        composing_before: true,
    });
    let mut unhandled_empty = out_with("", "", -1, 0, vec![]);
    unhandled_empty.handled = false;
    port.reap_result = ReapResult::Out(unhandled_empty.clone());

    match process_pending_timer_reap(&mut port, None) {
        TimerReapOutcome::Applied(applied) => {
            assert!(applied.eaten, "claimed idle PendingKey inserts passthrough ASCII and reports eaten=true")
        }
        _ => panic!("expected TimerReapOutcome::Applied"),
    }
    assert_eq!(port.inserted_ascii, vec!['A']);
    assert!(!port.has_comp);
    assert!(port.meta.is_none());

    let mut port2 = MockTipPort::idle(PendingKeyMeta {
        vk: 0x41,
        mods: mods_to_bits(Mods { shift: true, ..Mods::default() }),
        composing_before: true,
    });
    port2.reap_result = ReapResult::Out(unhandled_empty);
    port2.send_reply = Reply::Out(out_with("ㄊ", "", -1, 0, vec![]));

    let res2 = process_next_key_during_pending(&mut port2, 0x57, Mods::default(), false);
    assert!(matches!(res2, NextKeyOutcome::Applied(_)));
    assert_eq!(port2.inserted_ascii, vec!['A']);
    assert_eq!(port2.read_left_calls, 1);
    assert!(!port2.sent_keys[0].1, "composing_after == false");
}

#[test]
fn idle_pending_key_esc_and_5s_expiry() {
    let mut p_esc = MockTipPort::idle(PendingKeyMeta { vk: 0x53, mods: 0, composing_before: true });
    assert!(process_pending_escape(&mut p_esc));
    assert_eq!(p_esc.escape_calls, 1);
    assert!(!p_esc.has_comp && p_esc.preedit.is_empty());
    assert!(p_esc.meta.is_none());
    assert_eq!(p_esc.kind_reset_calls, 1);

    let mut p_exp = MockTipPort::idle(PendingKeyMeta { vk: 0x53, mods: 0, composing_before: true });
    p_exp.reap_result = ReapResult::Failed { timed_out_5s: true };
    assert!(matches!(process_pending_timer_reap(&mut p_exp, None), TimerReapOutcome::Failed));
    assert!(p_exp.meta.is_none());
    assert!(!p_exp.has_comp);
}

#[test]
fn shift_enter_commit_only_tip_preserves_cjk_spacing_and_interrupts_shift_tap() {
    use crate::input::cjk_spacing::{self, LastCharKind};
    use crate::input::shift_tap::{ShiftEnv, ShiftSide, ShiftTap};

    let shift = Mods { shift: true, ..Mods::default() };
    let shift_bits = mods_to_bits(shift);
    let shift_enter_key = keys::map_key(0x0D, shift, false).expect("VK_RETURN maps to Key");
    assert_eq!(shift_enter_key.kind, 3);
    assert_eq!(shift_enter_key.modifiers, keys::MOD_SHIFT);
    let cfg = ClientConfig::default();

    assert!(keys::may_eat(&cfg, true, false, shift_enter_key));
    assert!(!keys::may_eat(&cfg, false, false, shift_enter_key));

    let mut out_handled = out_with("", "你", -1, 0, vec![]);
    out_handled.handled = true;
    assert_eq!(passthrough_commit_char(true, &out_handled, 0x0D, shift), None);
    let (_, kind_after_commit) = cjk_spacing::apply(LastCharKind::Unknown, &out_handled.commit);
    assert_eq!(kind_after_commit, LastCharKind::Han);

    let make_meta = || PendingKeyMeta { vk: 0x0D, mods: shift_bits, composing_before: true };
    let mut port_on = MockTipPort::new(make_meta());
    let applied_on = apply_key_out_port(&mut port_on, make_meta(), &out_handled).expect("apply ok");
    assert!(applied_on.eaten, "Shift+Enter commit-only must be eaten (no newline to app)");
    assert!(port_on.unhandled_passthroughs.is_empty(), "handled=true must not call note_unhandled_passthrough");
    assert_eq!(port_on.kind_reset_calls, 0);

    let mut out_unhandled = out_with("", "你", -1, 0, vec![]);
    out_unhandled.handled = false;
    assert_eq!(passthrough_commit_char(true, &out_unhandled, 0x0D, shift), None);
    let mut port_off = MockTipPort::new(make_meta());
    let applied_off = apply_key_out_port(&mut port_off, make_meta(), &out_unhandled).expect("apply ok");
    assert!(!applied_off.eaten);
    assert_eq!(port_off.unhandled_passthroughs, vec![0x0D]);
    assert_eq!(cjk_spacing::passthrough_next_kind(0x0D, shift), LastCharKind::Unknown);

    assert!(!crate::input::shift_tap::is_shift_vk(0x0D));
    let mut tap = ShiftTap::default();
    tap.on_shift_down(ShiftSide::Left, false, ShiftEnv { left_down: true, ..Default::default() }, 1_000);
    tap.interrupt();
    assert_eq!(tap.on_shift_up(ShiftSide::Left, ShiftEnv::default(), 1_050), None);
}

#[test]
fn pending_key_out_n_followed_by_unmapped_key_passes_through_without_eating() {
    let mut port = MockTipPort::new(PendingKeyMeta { vk: 0x28, mods: 0, composing_before: true });
    port.reap_result = ReapResult::Out(out_with("他", "", 0, 1, vec!["他", "她"]));

    let res = process_next_key_during_pending(&mut port, 0x70, Mods::default(), false);
    match res {
        NextKeyOutcome::Applied(applied) => {
            assert!(applied.ran);
            assert!(!applied.eaten);
            assert!(applied.page_keys_open && applied.sel_open);
            assert!(matches!(applied.action, RowAction::Replace(Some(ref s)) if s.candidates.len() == 2));
        }
        _ => panic!("expected Applied with eaten=false for unmapped K+1 after Out(N)"),
    }
    assert!(port.sent_keys.is_empty());
}

/// A host that may pause: a key sent meanwhile times out, and its answer comes when the pause ends. A wait ends it.
#[derive(Default)]
struct PausingHost {
    engine: String,
    owed: Option<Out>,
    paused: bool,
    pauses_again: bool,
    broken: bool,
    refuses_text: bool,
    now_ms: u64,
    deadline_ms: u64,
    meta: Option<PendingKeyMeta>,
    queue: VecDeque<QueuedKey>,
    doc: String,
    preedit: String,
    steps: Vec<String>,
}

impl PausingHost {
    /// Letters compose, and `d` makes one character of the last two, as a tone does. Space sends the text or is the app's, 5 sends the text and
    /// is left to the caller.
    fn answer(&mut self, k: Key) -> Out {
        let mut o = Out { config_gen: 1, ..empty_out() };
        match (k.kind, k.ch) {
            (keys::KIND_CHAR, ch) if ch != u32::from('5') => {
                if ch == u32::from('d') {
                    self.engine.truncate(self.engine.len().saturating_sub(2));
                }
                self.engine.push(char::from_u32(ch).unwrap());
            }
            (4, _) => o.handled = self.engine.pop().is_some(),
            _ => {
                o.handled = k.kind == 2 && !self.engine.is_empty();
                o.commit = std::mem::take(&mut self.engine).encode_utf16().collect();
            }
        }
        o.preedit = self.engine.encode_utf16().collect();
        o.cursor_utf16 = o.preedit.len() as u32;
        o
    }

    /// Presses a key as the text service would, and lets the app have it when it is not eaten.
    fn press(&mut self, vk: u32) {
        let eaten = if self.owed.is_some() {
            match process_next_key_during_pending(self, vk, Mods::default(), false) {
                NextKeyOutcome::Applied(a) => a.eaten,
                NextKeyOutcome::Aborted { eaten } => eaten,
                NextKeyOutcome::Passthrough => false,
                _ => true,
            }
        } else if !self.has_comp() && matches!(vk, 0x08 | 0x20) {
            false
        } else {
            let composing_before = self.has_comp();
            let key = keys::map_key(vk, Mods::default(), false).unwrap();
            match self.send_key(key, composing_before, false, Vec::new()) {
                Reply::Out(out) => {
                    let meta = PendingKeyMeta { vk, mods: 0, composing_before };
                    apply_key_out_port(self, meta, &out).is_ok_and(|a| a.eaten)
                }
                Reply::Pending => {
                    self.set_pending_meta(PendingKeyMeta { vk, mods: 0, composing_before: true });
                    true
                }
                Reply::Pass => true,
            }
        };
        if !eaten {
            match vk {
                0x08 => drop(self.doc.pop()),
                _ => self.doc.push(keys::passthrough_ascii(vk, Mods::default()).unwrap()),
            }
        }
    }
}

impl PendingKeySessionPort<TestShow> for PausingHost {
    fn take_pending_meta(&mut self) -> Option<PendingKeyMeta> {
        self.meta.take()
    }
    fn set_pending_meta(&mut self, meta: PendingKeyMeta) {
        self.meta = Some(meta);
    }
    fn has_comp(&self) -> bool {
        !self.preedit.is_empty()
    }
    fn live_page_keys_open(&self) -> bool {
        false
    }
    fn live_sel_open(&self) -> bool {
        false
    }
    fn reset_last_char_kind(&mut self) {}
    fn end_stale_comp(&mut self) {
        self.doc += &std::mem::take(&mut self.preedit);
    }
    fn end_comp_on_apply_err(&mut self) {}
    fn release_host(&mut self) {
        self.engine.clear();
    }
    fn doc_apply(&mut self, out: &Out) -> std::result::Result<(), u32> {
        self.doc += &String::from_utf16(&out.commit).unwrap();
        let shown = std::mem::replace(&mut self.preedit, String::from_utf16(&out.preedit).unwrap());
        if !out.commit.is_empty() || shown != self.preedit {
            self.steps.push(format!("{}|{}", self.doc, self.preedit));
        }
        Ok(())
    }
    fn doc_apply_empty_escape(&mut self) -> bool {
        self.preedit.clear();
        true
    }
    fn insert_passthrough_ascii(&mut self, ch: char, _vk: u32, _mods: Mods) -> bool {
        self.doc.push(ch);
        true
    }
    fn note_unhandled_passthrough(&mut self, _vk: u32, _mods: Mods) {}
    fn update_last_preedit(&mut self, _out: &Out) {}
    fn adopt_full_width(&mut self, _vk: u32, _mods: Mods, _out: &Out) {}
    fn capture_ui_action(&mut self, _out: &Out) -> RowAction<TestShow> {
        RowAction::Hide
    }
    fn reap_pending_key(&mut self, wait_ms: Option<u64>) -> ReapResult {
        self.paused &= wait_ms.is_none();
        if self.owed.is_none() {
            return ReapResult::NoPending;
        }
        if self.broken || self.now_ms >= self.deadline_ms {
            self.owed = None;
            self.engine.clear();
            self.broken = false;
            return ReapResult::Failed { timed_out_5s: false };
        }
        if self.paused {
            return ReapResult::StillPending;
        }
        self.paused = self.pauses_again;
        ReapResult::Out(self.owed.take().unwrap())
    }
    fn escape_pending_key(&mut self) {}
    fn limit_pending_key(&mut self, deadline_ms: u64) {
        self.deadline_ms = self.deadline_ms.min(deadline_ms);
    }
    fn now_ms(&self) -> u64 {
        self.now_ms
    }
    fn queue_len(&self) -> usize {
        self.queue.len()
    }
    fn push_queued(&mut self, key: QueuedKey) {
        self.queue.push_back(key);
    }
    fn pop_queued(&mut self) -> Option<QueuedKey> {
        self.queue.pop_front()
    }
    fn clear_queue(&mut self) {
        self.queue.clear();
    }
    fn field_refuses_text(&mut self) -> bool {
        self.refuses_text
    }
    fn spells(&self) -> bool {
        false
    }
    fn leaves_text(&self) -> bool {
        let front = self.meta.iter().chain(self.queue.iter().map(|k| &k.meta)).map(|m| (m.vk, m.mods));
        leaves_text(self.preedit.chars().count(), front, |vk| vk != 0x20 && vk != 0x35)
    }
    fn ascii_on_cfg(&self) -> bool {
        false
    }
    fn allows_left_context_for(&self, _k: Key) -> bool {
        false
    }
    fn sample_allow_learning(&mut self) -> bool {
        false
    }
    fn read_left_context(&mut self) -> Vec<u16> {
        Vec::new()
    }
    fn send_key(&mut self, k: Key, _composing: bool, _allow_learning: bool, _left_context: Vec<u16>) -> Reply {
        assert!(self.owed.is_none(), "one key at a time on the wire");
        let out = self.answer(k);
        if self.paused {
            self.owed = Some(out);
            self.deadline_ms = self.now_ms + QUEUE_KEEP_MS;
            return Reply::Pending;
        }
        Reply::Out(out)
    }
}

fn numbers(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut state = seed;
    move |below| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    }
}

#[test]
fn keys_typed_while_the_host_pauses_give_the_same_text() {
    let mut next = numbers(7);
    let mut longest = 0;
    for run in 0..2_000 {
        let (mut plain, mut pausing) = (PausingHost::default(), PausingHost::default());
        for _ in 0..40 {
            if next(8) == 0 {
                pausing.paused = !pausing.paused;
            }
            if next(4) == 0 {
                let _ = process_pending_timer_reap(&mut pausing, None);
            }
            let vk = [0x41, 0x42, 0x43, 0x44, 0x35, 0x20, 0x08, 0x08][next(8) as usize];
            plain.press(vk);
            pausing.press(vk);
            longest = longest.max(pausing.queue.len());
        }
        pausing.paused = false;
        let _ = process_pending_timer_reap(&mut pausing, None);
        assert_eq!((&plain.doc, &plain.preedit), (&pausing.doc, &pausing.preedit), "run {run}");
        assert_eq!(plain.steps, pausing.steps, "run {run}: every step is applied once and in order");
        assert!(pausing.owed.is_none() && pausing.queue.is_empty() && pausing.meta.is_none());
    }
    assert!(longest > 10, "keys were held back");
}

#[test]
fn a_failure_or_a_changed_field_drops_the_held_back_keys_for_good() {
    let mut next = numbers(11);
    for run in 0..2_000 {
        let mut host = PausingHost { paused: true, ..Default::default() };
        let stop_at = next(25) as u32;
        for (i, vk) in (0x41..=0x5A).enumerate() {
            if i as u32 == stop_at {
                match run % 3 {
                    0 => host.broken = host.owed.is_some(),
                    1 => host.refuses_text = true,
                    _ => host.now_ms += QUEUE_KEEP_MS,
                }
                host.paused = run % 2 == 0 && run % 3 != 1;
                let owed = host.owed.is_some();
                let _ = process_pending_timer_reap(&mut host, None);
                assert!(host.queue.is_empty() && host.owed.is_none() && host.meta.is_none(), "run {run}");
                assert!(!(run % 3 == 1 && owed && host.has_comp()), "nothing is left in a field that takes no text");
                host.refuses_text = false;
            }
            host.press(vk);
            if next(6) == 0 {
                host.paused = !host.paused;
                let _ = process_pending_timer_reap(&mut host, None);
            }
        }
        host.paused = false;
        let _ = process_pending_timer_reap(&mut host, None);
        let text = host.doc.clone() + &host.preedit;
        assert!(text.bytes().is_sorted_by(|a, b| a < b), "run {run}: typed twice or out of order: {text}");
        assert!(text.ends_with('z'), "run {run}: typing goes on: {text}");
    }

    let mut host = PausingHost { paused: true, pauses_again: true, ..Default::default() };
    host.press(0x41);
    host.now_ms = 100;
    host.press(0x42);
    (host.now_ms, host.paused) = (5_000, false);
    assert!(matches!(process_pending_timer_reap(&mut host, None), TimerReapOutcome::AppliedThenPending(_)));
    host.now_ms = 100 + QUEUE_KEEP_MS;
    assert!(matches!(process_pending_timer_reap(&mut host, None), TimerReapOutcome::Failed), "counted from its press");
}

#[test]
fn only_keys_that_do_not_depend_on_the_screen_are_held_back() {
    let plain = Mods::default();
    let ctrl = Mods { ctrl: true, ..plain };
    for (vk, mods, zhuyin, zhuyin_window, spells) in [
        (0x41, plain, true, false, true),
        (0x31, plain, true, false, false),
        (0xBC, plain, true, false, false),
        (0x20, plain, true, false, false),
        (0x08, plain, true, false, true),
        (0x08, ctrl, false, false, false),
        (0x41, ctrl, false, false, false),
        (0x0D, plain, false, false, false),
        (0x28, plain, false, false, false),
    ] {
        assert_eq!(queueable(vk, mods, false, false), zhuyin, "vk {vk:#x}");
        assert_eq!(queueable(vk, mods, false, true), zhuyin_window, "vk {vk:#x} with the window open");
        assert_eq!(queueable(vk, mods, true, true), spells, "vk {vk:#x} in a spelling layout");
    }
    let mut host = PausingHost { paused: true, ..Default::default() };
    for _ in 0..=QUEUE_MAX {
        host.press(0x41);
    }
    assert_eq!(host.queue.len(), QUEUE_MAX);
}
