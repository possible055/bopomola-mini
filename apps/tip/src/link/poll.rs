//! When the text service asks the host for the result of the semantic rerank, and what it does with the answer (docs/spec/windows-tip.md §5.4, §5.6). Pure:
//! no TSF, no pipe, no clock of its own, so it is built and tested on every platform. `tip.rs` owns the timer and the edit sessions and gives this module the
//! world through `Port`; the tests give it a simulated host and document.
//!
//! - `Poller`: the timer's state. The answer to a key that carries the pending flag arms it for `WINDOW_MS`; every key answer starts that span again, an answer
//!   to a poll never does. It stops when the composition ends or the focus leaves (`ended`), when an answer says nothing is pending, when the span runs out,
//!   and after one poll that timed out (until the next key answer with the flag). The next key alone never stops it: a key that does not decode again
//!   keeps the job valid (`shanjie.h`).
//! - A tick (`tick`) only asks for an asynchronous edit session and notes the generation and the composition of that moment. The session (`session`) checks
//!   both again before it sends anything, asks, and writes the snapshot in the same session, so the snapshot is never older than the composition it lands in.
//! - `Late`: the answers of polls that timed out before a byte arrived are dropped when they turn up, by their seq.
use bopomola_protocol::{self as proto, Out};

/// How often the timer fires while it is armed.
pub const TICK_MS: u32 = 15;
/// How long after the last key answer with the flag the polls go on.
pub const WINDOW_MS: u64 = 600;
/// How long an in-flight key (composing or idle first key) that hit 0-byte `ERR_TIMEOUT` stays in `PendingKey` recovery mode.
pub const PENDING_KEY_WINDOW_MS: u64 = 5_000;
/// How long an already-shown passive prediction row stays inert (`waiting = true`) when an output has 0 candidates and `pred_pending = true`.
pub const INERTIA_MS: u64 = 100;
/// The deadline of one poll, write and read together (the key's is 500 ms): it runs on the UI thread outside any key.
pub const POLL_MS: u64 = 40;

/// What one poll came to.
pub enum Asked {
    /// Rerank or prediction changed the composition/row: all of it as it is now, and the number to hand back with the next poll.
    Snapshot {
        snap: u64,
        out: Out,
        pending: bool,
        pred_pending: bool,
    },
    Idle {
        pending: bool,
        pred_pending: bool,
    },
    /// A job is waiting or running, or the engine was busy.
    Running,
    /// No byte of the answer arrived in time. The connection stays (the late answer is dropped when it comes, `Late`).
    TimedOut,
    /// Anything else: the answer was cut off part-way, was malformed or of the wrong type, the pipe broke. The connection is closed.
    Failed,
}

/// Result of writing a snapshot into the TSF document.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WriteOutcome {
    Failed,
    /// Preedit and cursor matched what is already in the document (passive prediction row snapshot): no `EV_RERANK_SHOWN`.
    Unchanged,
    /// Preedit or cursor changed (semantic rerank applied): records `EV_RERANK_SHOWN`.
    Changed,
}

/// Unified 3-way rule for `(candidates.is_empty(), pred_pending)` shared by key/pick `Out` and `PollResult::Snapshot` (WIN-W2 §1.3).
#[derive(Clone, PartialEq, Eq)]
pub enum RowAction<S> {
    /// `!candidates.is_empty()`: `Some(s)` shows/replaces and clears waiting; `None` (suppressed by password/browser/rect) hides immediately.
    Replace(Option<S>),
    /// `candidates.is_empty() && !pred_pending`: hide immediately and clear waiting.
    Hide,
    /// `candidates.is_empty() && pred_pending`: retain currently shown passive row as inert (`waiting = true`) with 100 ms timer, or hide if none.
    KeepWaitingOrHide,
}

/// Computes the unified 3-way `RowAction` for an `Out` and its captured `Option<S>`.
pub fn row_action_for<S>(out: &Out, show: Option<S>) -> RowAction<S> {
    if !out.candidates.is_empty() {
        RowAction::Replace(show)
    } else if out.pred_pending {
        RowAction::KeepWaitingOrHide
    } else {
        RowAction::Hide
    }
}

/// Effect on the popup window after resolving a `RowAction` against current passive-row visibility.
#[derive(Clone, PartialEq, Eq)]
pub enum ApplyEffect<S> {
    Show(S),
    RetainInert,
    Hide,
}

/// Generation-guarded UI presentation queue + 100 ms inertia state machine (pure, cross-platform).
pub struct Presentation<S> {
    generation: u64,
    pending: Option<(u64, RowAction<S>)>,
    inertia_until_ms: Option<u64>,
}

impl<S> Default for Presentation<S> {
    fn default() -> Self {
        Self { generation: 0, pending: None, inertia_until_ms: None }
    }
}

/// Outcome of checking the 100 ms inertia deadline on a `WM_TIMER` wakeup (WIN-W2 §1.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InertiaCheck {
    /// No inertia window is armed.
    Inactive,
    /// Timer fired early relative to QPC `Instant::now()`; re-arm for the remaining milliseconds.
    Remaining(u64),
    /// Deadline reached; hide the retained inert prediction row.
    Expired,
}

impl<S> Presentation<S> {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Advances the generation and drops any queued deferred poll presentation.
    pub fn invalidate(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.pending = None;
    }

    pub fn clear_inertia(&mut self) {
        self.inertia_until_ms = None;
    }

    pub fn inertia_armed(&self) -> bool {
        self.inertia_until_ms.is_some()
    }

    /// Queues a deferred presentation from `PollSession` only if `expected_gen` is still current.
    pub fn schedule(&mut self, expected_gen: u64, action: RowAction<S>) -> bool {
        if expected_gen != self.generation {
            return false;
        }
        self.pending = Some((expected_gen, action));
        true
    }

    pub fn pending_replacement(&self, expected_gen: u64) -> Option<&S> {
        match &self.pending {
            Some((generation, RowAction::Replace(show))) if *generation == expected_gen => show.as_ref(),
            _ => None,
        }
    }

    /// Takes the queued deferred presentation on the UI timer tick iff its generation is still current.
    pub fn take_due(&mut self) -> Option<RowAction<S>> {
        let (g, action) = self.pending.take()?;
        (g == self.generation).then_some(action)
    }

    /// Resolves a `RowAction` against `passive_shown` and updates the 100 ms inertia deadline.
    pub fn resolve(&mut self, action: RowAction<S>, passive_shown: bool, now_ms: u64) -> ApplyEffect<S> {
        match action {
            RowAction::Replace(Some(s)) => {
                self.inertia_until_ms = None;
                ApplyEffect::Show(s)
            }
            RowAction::Replace(None) | RowAction::Hide => {
                self.inertia_until_ms = None;
                ApplyEffect::Hide
            }
            RowAction::KeepWaitingOrHide => {
                if passive_shown {
                    self.inertia_until_ms = Some(now_ms + INERTIA_MS);
                    ApplyEffect::RetainInert
                } else {
                    self.inertia_until_ms = None;
                    ApplyEffect::Hide
                }
            }
        }
    }

    /// Checks the 100 ms inertia deadline: clears and returns `Expired` once `now_ms >= until`,
    /// or returns `Remaining(until - now_ms)` so the caller can re-arm a Win32 timer that fired early.
    pub fn inertia_check(&mut self, now_ms: u64) -> InertiaCheck {
        match self.inertia_until_ms {
            Some(until) if now_ms >= until => {
                self.inertia_until_ms = None;
                InertiaCheck::Expired
            }
            Some(until) => InertiaCheck::Remaining(until - now_ms),
            None => InertiaCheck::Inactive,
        }
    }

    /// Returns `true` when the 100 ms inertia window has expired and clears the deadline.
    #[cfg(test)]
    pub fn inertia_expired(&mut self, now_ms: u64) -> bool {
        self.inertia_check(now_ms) == InertiaCheck::Expired
    }
}

/// The world as one asynchronous edit session sees it.
pub trait Port {
    /// The composition this text service has open, by identity (its interface pointer); `None`: none.
    fn comp(&self) -> Option<usize>;
    /// Sends one poll that confirms snapshot `acked` (0: none) and reads its answer.
    fn ask(&mut self, acked: u64) -> Asked;
    /// Updates text/underline/caret if changed (`Changed` / `Unchanged`), or `Failed` if the document refused.
    fn write(&mut self, out: &Out) -> WriteOutcome;
    /// Captures and schedules UI presentation for a valid `Snapshot` inside the edit session.
    fn on_snapshot(&mut self, out: &Out);
    /// Notifies UI presentation when `Idle` arrives (e.g. hides an inert retained row if `!pred_pending`).
    fn on_idle(&mut self, pred_pending: bool);
    /// The host's state for the composition is out of reach or cannot be trusted (docs/spec/windows-tip.md §5.6, first row): the composition ends, its text stays, the connection closes.
    fn give_up(&mut self);
}

/// What kind of work a `Poller` timer tick is requesting an edit session for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickKind {
    Poll,
    PendingKeyReap,
    PendingKeyExpired,
}

/// A tick's request for an edit session: what was true when it was made.
pub struct Req {
    generation: u64,
    pub(super) comp: Option<usize>,
    id: u64,
    pub kind: TickKind,
}

#[derive(Default)]
pub struct Poller {
    armed: bool,
    /// The polls stop at this time (ms of the caller's clock).
    until_ms: u64,
    /// Dedicated `PendingKey` recovery deadline (ms); suppresses `ClientMsg::Poll` and ignores `sel_open`.
    pending_key_until_ms: Option<u64>,
    /// Counts every key, every end of a composition and every change of focus.
    generation: u64,
    /// The number of the last snapshot written into the document; the next poll hands it back.
    acked: u64,
    /// A session was asked for and has not run: no second one is asked for meanwhile.
    asked: Option<u64>,
    requests: u64,
}

impl Poller {
    pub fn pending_generation(&self) -> Option<u64> {
        (self.armed && self.asked.is_none() && !self.in_pending_key()).then_some(self.generation)
    }

    pub fn last_snapshot(&self) -> u64 {
        self.acked
    }

    /// The timer should be running.
    pub fn armed(&self) -> bool {
        self.armed || self.pending_key_until_ms.is_some()
    }

    /// True while `Poller` is in dedicated `PendingKey` timeout-recovery mode.
    pub fn in_pending_key(&self) -> bool {
        self.pending_key_until_ms.is_some()
    }

    /// Enters `PendingKey` recovery mode for `PENDING_KEY_WINDOW_MS`, suppressing `ClientMsg::Poll`.
    pub fn enter_pending_key(&mut self, now_ms: u64) {
        self.generation += 1;
        self.pending_key_until_ms = Some(now_ms.saturating_add(PENDING_KEY_WINDOW_MS));
        self.armed = false;
        self.asked = None;
    }

    /// Clears `PendingKey` recovery mode and any in-flight session tracking.
    pub fn clear_pending_key(&mut self) {
        self.pending_key_until_ms = None;
        self.asked = None;
    }

    /// A key reached this text service (whatever becomes of it): sessions asked for before it must not ask or write.
    /// Preserves `PendingKey` mode when active so a `K+1` eaten while waiting keeps recovery alive.
    pub fn key(&mut self) {
        self.generation += 1;
        self.asked = None;
    }

    /// The host answered a key (or pick) with an `Out`. Clears `PendingKey` mode, then arms the timer when
    /// `rerank_pending || pred_pending`, or stops it when neither is pending.
    pub fn key_answered(&mut self, rerank_pending: bool, pred_pending: bool, now_ms: u64) {
        self.pending_key_until_ms = None;
        if !rerank_pending && !pred_pending {
            return self.stop();
        }
        self.armed = true;
        self.until_ms = now_ms + WINDOW_MS;
        // A session asked for before this key will not ask (its generation is old): the next tick may ask for a new one.
        self.asked = None;
    }

    fn stop(&mut self) {
        self.armed = false;
        self.pending_key_until_ms = None;
        self.asked = None;
    }

    /// The app refused the edit session a tick asked for: it will not run, so the next tick may ask again.
    pub fn refused(&mut self) {
        self.asked = None;
    }

    /// The composition ended or the focus left.
    pub fn ended(&mut self) {
        self.generation += 1;
        self.stop();
    }

    /// Dedicated `PendingKey` tick: ignores candidate-window `sel_open`, supports `comp == None` (idle first key),
    /// and emits `PendingKeyReap` or `PendingKeyExpired` without ever emitting `TickKind::Poll`.
    pub fn tick_pending_key(&mut self, now_ms: u64, comp: Option<usize>) -> Option<Req> {
        let deadline = self.pending_key_until_ms?;
        if self.asked.is_some() {
            return None;
        }
        self.requests += 1;
        self.asked = Some(self.requests);
        let kind = if now_ms >= deadline { TickKind::PendingKeyExpired } else { TickKind::PendingKeyReap };
        Some(Req { generation: self.generation, comp, id: self.requests, kind })
    }

    /// Validates an asynchronous `PendingKey` edit session against current `Poller` generation and composition identity
    /// (`None == None` for an idle first-key `PendingKey` that has not opened a composition yet).
    pub fn begin_pending_key_session(&mut self, req: &Req, comp: Option<usize>) -> bool {
        if self.asked == Some(req.id) {
            self.asked = None;
        }
        self.pending_key_until_ms.is_some() && self.generation == req.generation && comp == req.comp
    }

    /// The timer fired. `comp`: the open composition; `window`: the candidate window is open (the core applies no rerank then, so nothing is asked).
    /// While `in_pending_key()`, `window` is ignored and only `PendingKeyReap`/`PendingKeyExpired` is emitted.
    pub fn tick(&mut self, now_ms: u64, comp: Option<usize>, window: bool) -> Option<Req> {
        if self.in_pending_key() {
            return self.tick_pending_key(now_ms, comp);
        }
        if !self.armed {
            return None;
        }
        let Some(comp) = comp.filter(|_| now_ms < self.until_ms) else {
            self.stop();
            return None;
        };
        if window || self.asked.is_some() {
            return None;
        }
        self.requests += 1;
        self.asked = Some(self.requests);
        Some(Req { generation: self.generation, comp: Some(comp), id: self.requests, kind: TickKind::Poll })
    }

    /// The edit session a tick asked for is running. Nothing is sent, written or opened unless there still is a composition, it is the same object, and no
    /// key, end of composition or change of focus came in between. Then one poll, and its snapshot is written here, in the same session.
    pub fn session(&mut self, req: Req, p: &mut impl Port) {
        if self.asked == Some(req.id) {
            self.asked = None;
        }
        if req.kind != TickKind::Poll
            || self.in_pending_key()
            || !self.armed
            || self.generation != req.generation
            || p.comp().is_none()
            || p.comp() != req.comp
        {
            return;
        }
        let asked = p.ask(self.acked);
        match asked {
            Asked::Snapshot { snap, out, pending, pred_pending } => {
                // A snapshot that is not "this composition, changed" (it commits, it is empty, it has a candidate window) is malformed; so is one the document refuses.
                if !proto::snapshot_ok(&out) {
                    p.give_up();
                    return self.ended();
                }
                let wrote = p.write(&out);
                if wrote == WriteOutcome::Failed {
                    p.give_up();
                    return self.ended();
                }
                self.acked = snap;
                p.on_snapshot(&out);
                if !pending && !pred_pending {
                    self.stop();
                }
            }
            Asked::Idle { pending, pred_pending } => {
                p.on_idle(pred_pending);
                if !pending && !pred_pending {
                    self.stop();
                }
            }
            Asked::Running => {}
            // One timeout stops the polls until the next key answer with the flag so a slow host is not polled repeatedly.
            Asked::TimedOut => self.stop(),
            Asked::Failed => {
                p.give_up();
                self.ended();
            }
        }
    }
}

/// The polls of one connection that timed out before any byte of their answer arrived. Their answers are still on their way: each is dropped when it is
/// read, in front of the answer that is waited for. Lives in the connection object and goes with it.
#[derive(Default)]
pub struct Late {
    /// The seq of the last poll that timed out so.
    upto: u64,
    /// How many such answers have not turned up yet.
    owed: u32,
}

pub enum Seq {
    /// The answer that is waited for.
    Mine,
    /// The answer of a poll that timed out: drop it and read on.
    Late,
    /// Any other seq: malformed.
    Bad,
}

impl Late {
    /// The poll `seq` timed out with `read` bytes of its answer taken off the pipe. True: none, the connection stays and the answer is owed. False: the
    /// stream is cut inside a message, the connection must close.
    pub fn timed_out(&mut self, seq: u64, read: usize) -> bool {
        if read != 0 {
            return false;
        }
        self.upto = seq;
        self.owed += 1;
        true
    }

    /// An answer with seq `got` was read while the answer to `want` is waited for. No more answers are dropped than polls timed out, and a seq between the
    /// last such poll and `want` is never dropped.
    pub fn judge(&mut self, got: u64, want: u64) -> Seq {
        if got == want {
            return Seq::Mine;
        }
        if self.owed > 0 && got <= self.upto {
            self.owed -= 1;
            if self.owed == 0 {
                self.upto = 0;
            }
            return Seq::Late;
        }
        Seq::Bad
    }
}
