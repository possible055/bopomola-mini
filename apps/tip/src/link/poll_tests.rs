use super::poll::*;
use bopomola_protocol::{self as proto, Out};
use std::collections::VecDeque;

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

fn out(preedit: &str, pending: bool) -> Out {
    let preedit = w(preedit);
    Out {
        config_gen: 1,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending,
        pred_pending: false,
        commit: vec![],
        cursor_utf16: preedit.len() as u32,
        preedit,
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
        candidates: vec![],
    }
}

/// A poll the simulated host does not answer by its own rules.
enum Fault {
    /// The host does its part (applies a finished job), the answer does not arrive in time.
    TimedOut,
    Failed,
    /// The host sends this as the snapshot.
    Forged(Out),
}

/// The host and the document, simulated: one engine composition, one job, one applied snapshot (the rules of docs/spec/windows-tip.md §5.2), and a
/// document that is one composition's text.
#[derive(Default)]
struct World {
    /// The open composition: its identity and the text on the screen.
    comp: Option<(usize, Vec<u16>)>,
    /// The host's job: `Some(false)` running, `Some(true)` run and not applied.
    job: Option<bool>,
    /// What the rerank will make of the composition.
    reranked: Vec<u16>,
    /// The applied snapshot nobody confirmed yet.
    snapshot: Option<(u64, Out)>,
    snaps: u64,
    faults: VecDeque<Fault>,
    /// Everything the client did: the `acked` of every poll, every write, every give-up.
    asks: Vec<u64>,
    writes: Vec<Vec<u16>>,
    gave_up: u32,
    snaps_seen: usize,
}

impl World {
    /// The host's side of one poll (`engine::poll` for the owner).
    fn host(&mut self, acked: u64) -> Asked {
        match &self.snapshot {
            Some((id, out)) if *id != acked => {
                return Asked::Snapshot { snap: *id, out: out.clone(), pending: true, pred_pending: false };
            }
            _ => self.snapshot = None,
        }
        match self.job {
            Some(true) => {
                self.job = None;
                self.snaps += 1;
                let o =
                    Out { preedit: self.reranked.clone(), cursor_utf16: self.reranked.len() as u32, ..out("", true) };
                self.snapshot = Some((self.snaps, o.clone()));
                Asked::Snapshot { snap: self.snaps, out: o, pending: true, pred_pending: false }
            }
            Some(false) => Asked::Running,
            None => Asked::Idle { pending: false, pred_pending: false },
        }
    }
    fn text(&self) -> Option<&[u16]> {
        self.comp.as_ref().map(|c| c.1.as_slice())
    }
}

impl Port for World {
    fn comp(&self) -> Option<usize> {
        self.comp.as_ref().map(|c| c.0)
    }
    fn ask(&mut self, acked: u64) -> Asked {
        self.asks.push(acked);
        match self.faults.pop_front() {
            Some(Fault::TimedOut) => {
                let _ = self.host(acked);
                Asked::TimedOut
            }
            Some(Fault::Failed) => Asked::Failed,
            Some(Fault::Forged(o)) => Asked::Snapshot { snap: 99, out: o, pending: true, pred_pending: false },
            None => self.host(acked),
        }
    }
    fn write(&mut self, o: &Out) -> WriteOutcome {
        match &mut self.comp {
            Some(c) => {
                let changed = c.1 != o.preedit;
                c.1 = o.preedit.clone();
                if changed {
                    self.writes.push(o.preedit.clone());
                    WriteOutcome::Changed
                } else {
                    WriteOutcome::Unchanged
                }
            }
            None => WriteOutcome::Failed,
        }
    }
    fn on_snapshot(&mut self, _out: &Out) {
        self.snaps_seen += 1;
    }
    fn on_idle(&mut self, _pred_pending: bool) {}
    fn give_up(&mut self) {
        self.gave_up += 1;
        self.comp = None;
    }
}

/// The text service around the poller, as `tip.rs` drives it: keys, the timer, the sessions (run at once, or held back as a host app may).
#[derive(Default)]
struct Sim {
    p: Poller,
    w: World,
    now_ms: u64,
    /// Requests whose edit session the app has not run yet.
    held: VecDeque<Req>,
}

impl Sim {
    /// A key that decodes again: the screen shows the n-gram's `text`, the host has a new job that will make `reranked` of it.
    fn key(&mut self, text: &str, reranked: &str) {
        self.p.key();
        self.w.comp = Some((self.w.comp.as_ref().map_or(1, |c| c.0), w(text)));
        self.w.job = Some(false);
        self.w.snapshot = None;
        self.w.reranked = w(reranked);
        self.answered(true);
    }
    /// A key that does not decode again (an unfinished symbol): the job stays; the key's answer is the whole composition as the engine has it.
    fn symbol(&mut self, text: &str) {
        self.p.key();
        let pending = self.w.job.is_some();
        self.w.snapshot = None;
        if let Some(c) = &mut self.w.comp {
            c.1 = w(text);
        }
        self.answered(pending);
    }
    fn answered(&mut self, pending: bool) {
        self.p.key_answered(pending, false, self.now_ms);
    }
    /// The host's job finishes its run.
    fn job_done(&mut self) {
        self.w.job = Some(true);
    }
    /// `ms` pass; the timer fires every `TICK_MS` while it is armed, and each session it asks for runs at once.
    fn run(&mut self, ms: u64) {
        self.advance(ms, false);
    }
    /// As `run`, but the app does not run the sessions: they wait in `held`.
    fn run_holding(&mut self, ms: u64) {
        self.advance(ms, true);
    }
    fn advance(&mut self, ms: u64, hold: bool) {
        let end = self.now_ms + ms;
        while self.p.armed() && self.now_ms + u64::from(TICK_MS) <= end {
            self.now_ms += u64::from(TICK_MS);
            let comp = self.w.comp();
            if let Some(req) = self.p.tick(self.now_ms, comp, false) {
                if hold {
                    self.held.push_back(req);
                } else {
                    self.p.session(req, &mut self.w);
                }
            }
        }
        self.now_ms = end;
    }
    /// The app runs the sessions it held back.
    fn release_held(&mut self) {
        while let Some(req) = self.held.pop_front() {
            self.p.session(req, &mut self.w);
        }
    }
    fn asks(&self) -> usize {
        self.w.asks.len()
    }
}

#[test]
fn the_flag_arms_the_timer_and_the_session_asks_and_writes() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    assert!(s.p.armed());
    s.run(60);
    assert!(s.asks() == 2 && s.w.writes.is_empty(), "two ticks, two polls, the job still runs");
    s.job_done();
    s.run(30);
    assert!(s.w.text() == Some(&w("我再")[..]) && s.w.writes == [w("我再")], "the snapshot is written");
    assert!(s.p.armed(), "the snapshot is not confirmed yet: the flag is still set");
    // The next poll hands the snapshot's number back; the host then has nothing pending and the timer stops.
    s.run(30);
    assert!(s.w.asks == [0, 0, 0, 1] && !s.p.armed() && s.w.writes.len() == 1 && s.w.snapshot.is_none());
    s.run(300);
    assert!(s.asks() == 4, "no polls once the timer stopped");
    assert!(s.w.gave_up == 0);
}

#[test]
fn a_key_that_does_not_decode_again_keeps_the_polls_and_the_snapshot_still_lands() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.run(30);
    // An unfinished symbol while the job runs: the timer is not cancelled, the span starts again.
    s.symbol("我在ㄋ");
    assert!(s.p.armed());
    s.w.reranked = w("我再ㄋ");
    s.job_done();
    s.run(30);
    assert!(s.w.text() == Some(&w("我再ㄋ")[..]), "the poll after the symbol still writes the reranked composition");
}

#[test]
fn a_session_asked_for_before_a_key_does_not_ask_and_the_next_tick_writes() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.job_done();
    s.run_holding(30);
    assert!(s.held.len() == 1 && s.asks() == 0);
    // A key gets in before the app runs the session: the generation moved.
    s.symbol("我在ㄋ");
    s.w.reranked = w("我再ㄋ");
    s.release_held();
    assert!(s.asks() == 0 && s.w.writes.is_empty(), "the old session sends no poll and writes nothing");
    s.run(30);
    assert!(s.asks() == 1 && s.w.text() == Some(&w("我再ㄋ")[..]), "the next tick's session writes the reranked text");
}

#[test]
fn a_session_whose_composition_ended_asks_nothing_writes_nothing_and_opens_nothing() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.job_done();
    s.run_holding(30);
    // The app ended the composition (`OnCompositionTerminated`) before it ran the session.
    s.w.comp = None;
    s.p.ended();
    s.release_held();
    assert!(s.asks() == 0 && s.w.writes.is_empty() && s.w.comp.is_none() && !s.p.armed());
    // A new composition (another object) before an old session runs: not the same composition, even if the timer is armed again.
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.job_done();
    s.run_holding(30);
    s.w.comp = Some((2, w("你")));
    s.release_held();
    assert!(s.asks() == 0 && s.w.text() == Some(&w("你")[..]), "a session for another composition object does nothing");
}

#[test]
fn only_one_session_is_asked_for_at_a_time() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.run_holding(300);
    assert!(s.held.len() == 1, "the app sits on the first session: no pile of sessions behind it");
    s.job_done();
    s.release_held();
    assert!(s.asks() == 1 && s.w.writes.len() == 1);
}

#[test]
fn the_polls_go_on_for_600_ms_after_the_last_flagged_key_answer_and_a_new_one_starts_them_again() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    // The job never finishes: a poll every 30 ms while less than 600 ms have passed, none after.
    s.run(570);
    assert!(s.asks() == 19 && s.p.armed());
    s.run(30);
    assert!(s.asks() == 19 && !s.p.armed(), "the tick at 600 ms stops the timer and asks nothing");
    s.run(1000);
    assert!(s.asks() == 19);
    // The answer to a poll (`running`, flag set) never started the span again: it ended 600 ms after the key.
    // Another key answer with the flag: the timer starts again, for 600 ms from then.
    s.symbol("我在ㄋ");
    assert!(s.p.armed());
    s.run(300);
    assert!(s.asks() == 29);
    // A key answer in the middle starts the span again.
    s.symbol("我在ㄋㄧ");
    s.run(570);
    assert!(s.asks() == 48 && s.p.armed());
    s.run(60);
    assert!(!s.p.armed());
}

#[test]
fn a_poll_that_times_out_stops_the_timer_until_the_next_flagged_key_answer_and_keeps_the_connection() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.job_done();
    // The host applies the job, the answer does not arrive in time.
    s.w.faults.push_back(Fault::TimedOut);
    s.run(30);
    assert!(s.asks() == 1 && s.w.writes.is_empty() && !s.p.armed() && s.w.snapshot.is_some());
    assert!(s.w.gave_up == 0 && s.w.comp.is_some(), "the connection and the composition stay");
    s.run(300);
    assert!(s.asks() == 1, "no poll until a key answer with the flag");
    // The host kept the applied snapshot, so its flag is set in the next key's answer; the timer starts again and the next poll brings the snapshot.
    s.p.key();
    s.answered(true);
    s.run(30);
    assert!(
        s.asks() == 2 && s.w.text() == Some(&w("我再")[..]),
        "the tick after the next key writes the reranked text"
    );
    assert!(s.w.gave_up == 0);
}

#[test]
fn a_failed_poll_ends_the_composition_and_closes_the_connection() {
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.w.faults.push_back(Fault::Failed);
    s.run(30);
    assert!(s.w.gave_up == 1 && s.w.comp.is_none() && !s.p.armed() && s.w.writes.is_empty());
    s.run(300);
    assert!(s.asks() == 1);
}

#[test]
fn a_snapshot_that_commits_or_is_not_a_composition_changes_nothing_in_the_document() {
    let forged: [fn(&mut Out); 4] = [
        |o| o.commit = w("壞"),
        |o| {
            o.preedit = vec![];
            o.cursor_utf16 = 0;
        },
        |o| {
            o.candidates = vec![w("壞"), w("壞")];
            o.candidate_selected = 1;
            o.candidate_total = 2;
        },
        |o| o.took_over = true,
    ];
    for f in forged {
        let mut s = Sim::default();
        s.key("我在", "我再");
        let mut o = out("我再", true);
        f(&mut o);
        s.w.faults.push_back(Fault::Forged(o));
        s.run(30);
        assert!(s.w.writes.is_empty(), "nothing is written");
        assert!(s.w.gave_up == 1 && !s.p.armed(), "it is a malformed answer: the connection closes");
    }
    // The composition is gone when the session runs (no `ended` reached the poller): nothing is asked, nothing written, nothing opened.
    let mut s = Sim::default();
    s.key("我在", "我再");
    s.job_done();
    s.w.comp = None;
    s.run(30);
    assert!(s.asks() == 0 && s.w.writes.is_empty() && s.w.comp.is_none() && !s.p.armed());
}

#[test]
fn nothing_is_asked_while_the_candidate_window_is_open() {
    let mut p = Poller::default();
    p.key_answered(true, false, 0);
    assert!(p.tick(30, Some(1), true).is_none() && p.armed(), "no session with the window open, the timer stays");
    assert!(p.tick(60, Some(1), false).is_some());
}

#[test]
fn the_late_answer_of_a_poll_that_timed_out_is_dropped_and_no_other() {
    // Poll 5 timed out with nothing read; key 6 then reads the late answer first.
    let mut l = Late::default();
    assert!(l.timed_out(5, 0), "nothing read: the connection stays");
    assert!(matches!(l.judge(5, 6), Seq::Late), "the seq equal to the recorded one is dropped");
    assert!(matches!(l.judge(6, 6), Seq::Mine), "then the key's own answer is taken");
    // The record is used up: the same seq again is malformed.
    assert!(matches!(l.judge(5, 7), Seq::Bad));
    // An earlier seq is dropped too while an answer is owed, but never more answers than polls that timed out.
    let mut l = Late::default();
    assert!(l.timed_out(5, 0) && l.timed_out(8, 0));
    assert!(
        matches!(l.judge(5, 9), Seq::Late) && matches!(l.judge(8, 9), Seq::Late) && matches!(l.judge(7, 9), Seq::Bad)
    );
    // A seq between the recorded one and the one waited for is malformed, as before.
    let mut l = Late::default();
    assert!(l.timed_out(5, 0));
    assert!(matches!(l.judge(6, 7), Seq::Bad) && matches!(l.judge(9, 7), Seq::Bad));
    // Nothing owed: any other seq is malformed.
    assert!(matches!(Late::default().judge(1, 2), Seq::Bad) && matches!(Late::default().judge(0, 2), Seq::Bad));
    // A new connection starts with no record (`Link` holds a fresh `Late`).
    let mut l = Late::default();
    assert!(l.timed_out(5, 0));
    l = Late::default();
    assert!(matches!(l.judge(5, 6), Seq::Bad));
}

#[test]
fn a_poll_cut_off_part_way_closes_the_connection() {
    for read in [1, 3, 4, 17] {
        let mut l = Late::default();
        assert!(!l.timed_out(5, read), "{read} bytes were taken off the pipe: the stream is cut inside a message");
        assert!(matches!(l.judge(5, 6), Seq::Bad), "and nothing is owed");
    }
}

#[test]
fn poller_arms_on_pred_pending_and_stops_on_passive_snapshot() {
    struct PredPort {
        comp: usize,
        asked: Option<Asked>,
        snaps_seen: usize,
    }
    impl Port for PredPort {
        fn comp(&self) -> Option<usize> {
            Some(self.comp)
        }
        fn ask(&mut self, _acked: u64) -> Asked {
            self.asked.take().unwrap_or(Asked::Idle { pending: false, pred_pending: false })
        }
        fn write(&mut self, _out: &Out) -> WriteOutcome {
            WriteOutcome::Unchanged
        }
        fn on_snapshot(&mut self, _out: &Out) {
            self.snaps_seen += 1;
        }
        fn on_idle(&mut self, _pred_pending: bool) {}
        fn give_up(&mut self) {}
    }

    let mut p = Poller::default();
    p.key_answered(false, true, 100);
    assert!(p.armed());

    let req = p.tick(130, Some(1), false).expect("polls while pred_pending is true");
    let pred_out =
        Out { candidates: vec![w("好"), w("們")], candidate_total: 2, candidate_vertical: 2, ..out("你", false) };
    let mut port = PredPort {
        comp: 1,
        asked: Some(Asked::Snapshot { snap: 1, out: pred_out, pending: false, pred_pending: false }),
        snaps_seen: 0,
    };
    p.session(req, &mut port);
    assert_eq!(port.snaps_seen, 1);
    assert!(!p.armed(), "poller stops when both pending and pred_pending are false");
}

#[test]
fn unified_three_way_rule_inertia_and_generation_guard() {
    let mut pres: Presentation<Vec<Vec<u16>>> = Presentation::default();
    let row_a = vec![w("好"), w("們")];

    // 1. !empty replaces and clears inertia.
    let o1 = Out { candidates: row_a.clone(), candidate_total: 2, candidate_vertical: 2, ..out("你", false) };
    let eff1 = pres.resolve(row_action_for(&o1, Some(row_a.clone())), false, 1000);
    assert!(matches!(eff1, ApplyEffect::Show(_)));
    assert!(!pres.inertia_armed());

    // 2. empty && pred_pending retains passive row inert (`RetainInert`) and arms 100 ms timer.
    let o2 = Out { pred_pending: true, ..out("你", false) };
    let eff2 = pres.resolve(row_action_for(&o2, None), true, 1050);
    assert!(matches!(eff2, ApplyEffect::RetainInert));
    assert!(pres.inertia_armed());
    assert!(!pres.inertia_expired(1149));

    // 3. Another empty && pred_pending (e.g. from rerank_apply snapshot) restarts the 100 ms timer.
    let eff3 = pres.resolve(row_action_for(&o2, None), true, 1140);
    assert!(matches!(eff3, ApplyEffect::RetainInert));
    assert!(!pres.inertia_expired(1150), "restarted deadline is 1240");
    assert!(pres.inertia_expired(1240));
    assert!(!pres.inertia_armed());

    // 4. empty && !pred_pending hides immediately and clears inertia.
    let _ = pres.resolve(row_action_for(&o2, None), true, 1300);
    assert!(pres.inertia_armed());
    let o4 = out("你", false);
    let eff4 = pres.resolve(row_action_for(&o4, None), true, 1320);
    assert!(matches!(eff4, ApplyEffect::Hide));
    assert!(!pres.inertia_armed());

    // 5. Generation guard: a queued PollSession Show is discarded if a newer key/close invalidated the generation.
    let g0 = pres.generation();
    assert!(pres.schedule(g0, RowAction::Replace(Some(row_a.clone()))));
    pres.invalidate();
    assert!(pres.take_due().is_none(), "stale deferred Show dropped after invalidate");
    assert!(!pres.schedule(g0, RowAction::Replace(Some(row_a))), "stale generation cannot schedule");
}

#[test]
fn early_inertia_timer_wakeup_returns_remaining_until_deadline() {
    let mut pr: Presentation<u32> = Presentation::default();
    assert_eq!(pr.inertia_check(1000), InertiaCheck::Inactive);
    assert!(matches!(pr.resolve(RowAction::KeepWaitingOrHide, true, 1000), ApplyEffect::RetainInert));
    // Win32 SetTimer firing 4 ms early must report Remaining(4) and keep the deadline armed.
    assert_eq!(pr.inertia_check(1096), InertiaCheck::Remaining(4));
    assert!(pr.inertia_armed());
    // Once the deadline is reached, inertia_check clears it and returns Expired.
    assert_eq!(pr.inertia_check(1100), InertiaCheck::Expired);
    assert!(!pr.inertia_armed());
    assert_eq!(pr.inertia_check(1105), InertiaCheck::Inactive);
}

#[test]
fn pending_key_mode_suppresses_poll_ignores_window_and_ticks_to_5s_deadline() {
    let mut p = Poller::default();
    // Normal rerank poll was armed before timeout; entering PendingKey clears `armed` and suppresses Poll.
    p.key_answered(true, true, 1_000);
    assert!(p.armed() && !p.in_pending_key());
    let stale_poll_req = p.tick(1_030, Some(10), false).expect("normal poll req");
    assert_eq!(stale_poll_req.kind, TickKind::Poll);

    p.enter_pending_key(1_500);
    assert!(p.armed() && p.in_pending_key());

    // Stale normal Poll session queued prior to entering PendingKey must be ignored.
    let mut s = Sim::default();
    s.w.comp = Some((10, w("你")));
    s.w.job = Some(true);
    p.session(stale_poll_req, &mut s.w);
    assert_eq!(s.asks(), 0, "PendingKey suppresses normal Poll session");

    // Ignores sel_open (`window == true`) and never emits TickKind::Poll; ticks every 30ms up to 5000ms.
    let req1 = p.tick(1_530, Some(10), true).expect("ticks even when sel_open == true");
    assert_eq!(req1.kind, TickKind::PendingKeyReap);
    assert!(p.tick(1_560, Some(10), true).is_none(), "single in-flight session guard via asked");
    assert!(p.begin_pending_key_session(&req1, Some(10)));

    // Still before 5000ms deadline (6500ms) -> PendingKeyReap.
    let req2 = p.tick_pending_key(6_499, Some(10)).expect("before 5000ms deadline");
    assert_eq!(req2.kind, TickKind::PendingKeyReap);
    assert!(p.begin_pending_key_session(&req2, Some(10)));

    // At/after 5000ms deadline -> PendingKeyExpired.
    let req3 = p.tick_pending_key(6_500, Some(10)).expect("at 5000ms deadline");
    assert_eq!(req3.kind, TickKind::PendingKeyExpired);
    assert!(p.begin_pending_key_session(&req3, Some(10)));

    // Different comp object rejects session.
    let req4 = p.tick_pending_key(6_530, Some(10)).expect("expired tick");
    assert!(!p.begin_pending_key_session(&req4, Some(99)));
}

#[test]
fn pending_key_clears_on_key_answered_ended_clear_and_bumps_gen_on_key() {
    // 1. key() bumps generation without clearing PendingKey mode, invalidating prior async tick session.
    let mut p = Poller::default();
    p.enter_pending_key(100);
    let req_before_key = p.tick_pending_key(130, Some(7)).unwrap();
    p.key();
    assert!(p.in_pending_key() && p.armed(), "key() preserves PendingKey mode when K+1 is eaten");
    assert!(!p.begin_pending_key_session(&req_before_key, Some(7)), "stale req invalidated by key()");
    let req_after_key = p.tick_pending_key(160, Some(7)).expect("new tick allowed after key()");
    assert!(p.begin_pending_key_session(&req_after_key, Some(7)));

    // 2. key_answered clears PendingKey and arms normal Poll when pending/pred_pending set (or stops when false).
    p.key_answered(true, false, 200);
    assert!(!p.in_pending_key() && p.armed());
    assert_eq!(p.tick(230, Some(7), false).unwrap().kind, TickKind::Poll);

    p.enter_pending_key(300);
    p.key_answered(false, false, 350);
    assert!(!p.in_pending_key() && !p.armed());

    // 3. ended() clears PendingKey and stops timer.
    p.enter_pending_key(400);
    p.ended();
    assert!(!p.in_pending_key() && !p.armed());

    // 4. clear_pending_key() clears PendingKey and stops timer when Poll wasn't armed.
    p.enter_pending_key(500);
    p.clear_pending_key();
    assert!(!p.in_pending_key() && !p.armed());

    // 5. Normal Poll tick still stops when comp == None (only PendingKey allows comp == None).
    p.key_answered(true, false, 600);
    assert!(p.tick(630, None, false).is_none());
    assert!(!p.armed());
}

#[test]
fn pending_key_idle_comp_none_ticks_30ms_reap_and_transitions_to_normal_poll() {
    let mut p = Poller::default();
    p.enter_pending_key(1_000);
    assert!(p.in_pending_key() && p.armed());

    // At +30 ms with comp == None, tick() emits PendingKeyReap and does NOT clear PendingKey.
    let req1 = p.tick(1_030, None, false).expect("idle PendingKey ticks with comp == None");
    assert_eq!(req1.kind, TickKind::PendingKeyReap);
    assert_eq!(req1.comp, None);
    assert!(p.in_pending_key() && p.armed());
    // Single in-flight session guard holds while asked.
    assert!(p.tick(1_060, None, false).is_none());
    // Session validates only when comp is still None.
    assert!(!p.begin_pending_key_session(&req1, Some(42)));
    assert!(p.begin_pending_key_session(&req1, None));

    // After 5 s deadline with comp == None, emits PendingKeyExpired and validates with comp == None.
    let req_exp = p.tick_pending_key(6_000, None).expect("expired tick with comp == None");
    assert_eq!(req_exp.kind, TickKind::PendingKeyExpired);
    assert!(p.begin_pending_key_session(&req_exp, None));

    // Simulate reap opening a new composition (comp = Some(42)) with pending rerank -> switches to normal Poll.
    p.key_answered(true, false, 6_010);
    assert!(!p.in_pending_key() && p.armed());
    let poll_req = p.tick(6_040, Some(42), false).expect("normal Poll after idle reap opened comp");
    assert_eq!(poll_req.kind, TickKind::Poll);
    assert_eq!(poll_req.comp, Some(42));
}

#[test]
fn flypy_top_of_page_rerank_snapshot_updates_preedit_and_calls_on_snapshot() {
    let flypy_out = Out {
        candidates: vec![w("你好"), w("擬好")],
        candidate_selected: 0,
        candidate_first: 0,
        candidate_total: 2,
        candidate_vertical: 1,
        candidate_columns: 0,
        ..out("你好", true)
    };
    assert!(proto::snapshot_ok(&flypy_out), "Flypy top-of-page unexpanded bar passes snapshot_ok");

    let mut s = Sim::default();
    s.key("你號", "你好");
    s.w.snapshot = Some((1, flypy_out));
    s.run(30);
    assert_eq!(s.asks(), 1);
    assert_eq!(s.w.text(), Some(&w("你好")[..]));
    assert_eq!(s.w.snaps_seen, 1);
    assert_eq!(s.w.gave_up, 0);
}
