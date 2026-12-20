//! Bookkeeping for background rerank/prediction jobs (docs/spec/windows-tip.md §5.2, docs/spec/semantic-rerank.md §8.5):
//! which job `Q` is waiting, which one the worker thread holds, which result `D` has completed and waits to be applied,
//! and whose they are.
//!
//! One slot of each kind for the whole worker, never a map by owner. Every state transition that makes a queued job `Q`
//! or finished result `D` unwanted hands it back inside `Dropped<Q, D>` so the caller drops it outside the mutex:
//! no `Q` or `D` is ever dropped while holding the lock, and a running job is only invalidated by advancing `token`.

/// Who a composition belongs to: the host's connection id and the client's context value, which means something only on that connection.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Owner {
    pub conn: u64,
    pub ctx: u64,
}

/// Queued job and/or finished result a transition made unwanted (never the running one).
/// Callers drop this value strictly outside the mutex so `Q` and `D` are never freed under the lock.
#[must_use]
pub struct Dropped<Q, D> {
    queued: Option<Q>,
    done: Option<D>,
}

impl<Q, D> Dropped<Q, D> {
    pub fn take_queued(&mut self) -> Option<Q> {
        self.queued.take()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.queued.is_none() && self.done.is_none()
    }
}

impl<Q, D> Drop for Dropped<Q, D> {
    fn drop(&mut self) {
        drop(self.queued.take());
        drop(self.done.take());
    }
}

pub struct Slots<Q, D> {
    owner: Option<Owner>,
    generation: Option<u64>,
    /// The number of the newest job of `owner`; a job in the worker thread's hands is wanted only while its number is this one.
    token: u64,
    queued: Option<Q>,
    /// The number of the job the worker thread is running.
    running: Option<u64>,
    done: Option<D>,
}

impl<Q, D> Slots<Q, D> {
    pub const fn new() -> Self {
        Slots { owner: None, generation: None, token: 0, queued: None, running: None, done: None }
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    /// A job just taken from the engine for `owner`: replaces whatever was there (the engine makes a job only when it decoded again,
    /// making every earlier job stale). Any job currently running becomes unwanted.
    pub fn put(&mut self, owner: Owner, generation: u64, job: Q) -> Dropped<Q, D> {
        let old = self.discard();
        self.owner = Some(owner);
        self.generation = Some(generation);
        self.queued = Some(job);
        old
    }

    /// Nothing of the current owner is wanted any more (another owner, a release, a closed connection, a composition that ended).
    pub fn discard(&mut self) -> Dropped<Q, D> {
        self.owner = None;
        self.generation = None;
        self.token += 1;
        Dropped { queued: self.queued.take(), done: self.done.take() }
    }

    pub fn discard_if_stale(&mut self, owner: Owner, live_gen: u64) -> Dropped<Q, D> {
        if self.pending(owner) && self.generation != Some(live_gen) {
            self.discard()
        } else {
            Dropped { queued: None, done: None }
        }
    }

    #[cfg(test)]
    pub fn owner(&self) -> Option<Owner> {
        self.owner
    }

    /// The worker thread: takes the waiting job, now running, and its token.
    pub fn start(&mut self) -> Option<(u64, Q)> {
        let job = self.queued.take()?;
        self.running = Some(self.token);
        Some((self.token, job))
    }

    /// The worker thread: the run of job `token` returned with `result` (`None` if the run failed/panicked).
    /// Kept as the finished result when still wanted; any unwanted or displaced `D` is returned in `Dropped`
    /// so the caller drops it outside the lock.
    #[cfg(test)]
    pub fn finish(&mut self, token: u64, result: Option<D>) -> Dropped<Q, D> {
        self.finish_tracked(token, result).0
    }

    pub fn finish_tracked(&mut self, token: u64, result: Option<D>) -> (Dropped<Q, D>, bool) {
        self.running = None;
        let has_result = result.is_some();
        if self.owner.is_some() && token == self.token {
            let prev = std::mem::replace(&mut self.done, result);
            (Dropped { queued: None, done: prev }, has_result)
        } else {
            (Dropped { queued: None, done: result }, false)
        }
    }

    /// The finished result of `owner`, to apply and then drop.
    pub fn take_done(&mut self, owner: Owner) -> Option<D> {
        if self.owner == Some(owner) {
            self.done.take()
        } else {
            None
        }
    }

    pub fn has_done(&self, owner: Owner) -> bool {
        self.owner == Some(owner) && self.done.is_some()
    }

    /// A job of `owner` is waiting or running (and still wanted).
    pub fn in_flight(&self, owner: Owner) -> bool {
        self.owner == Some(owner) && (self.queued.is_some() || self.running == Some(self.token))
    }

    /// `owner` has a job that is not applied yet: waiting, running or finished.
    pub fn pending(&self, owner: Owner) -> bool {
        self.in_flight(owner) || self.has_done(owner)
    }

    #[cfg(test)]
    pub fn has_queued(&self) -> bool {
        self.queued.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Queued job token that logs its id when dropped without being converted into `Done`.
    struct Job(u32, Rc<RefCell<Vec<u32>>>);

    impl Job {
        /// Consumes the queued job to produce a completed result with the same id.
        fn into_done(self) -> Done {
            let id = self.0;
            let log = self.1.clone();
            std::mem::forget(self);
            Done(id, log)
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            self.1.borrow_mut().push(self.0);
        }
    }

    /// Completed result distinct from `Job`, logging its id when dropped.
    struct Done(u32, Rc<RefCell<Vec<u32>>>);

    impl Drop for Done {
        fn drop(&mut self) {
            self.1.borrow_mut().push(self.0);
        }
    }

    struct Bench {
        freed: Rc<RefCell<Vec<u32>>>,
        made: u32,
    }

    impl Bench {
        fn new() -> Bench {
            Bench { freed: Rc::new(RefCell::new(Vec::new())), made: 0 }
        }
        fn job(&mut self) -> Job {
            self.made += 1;
            Job(self.made, self.freed.clone())
        }
        /// Every job/result made so far was freed exactly once.
        fn all_freed_once(&self) -> bool {
            let mut f = self.freed.borrow().clone();
            f.sort_unstable();
            f == (1..=self.made).collect::<Vec<_>>()
        }
        fn freed(&self) -> Vec<u32> {
            self.freed.borrow().clone()
        }
    }

    const A: Owner = Owner { conn: 1, ctx: 7 };
    const B: Owner = Owner { conn: 2, ctx: 7 };
    const A2: Owner = Owner { conn: 1, ctx: 8 };

    /// The worker thread's loop body: start, run (`Job -> Done`), finish, drop what is handed back.
    fn run_one(s: &mut Slots<Job, Done>) -> bool {
        match s.start() {
            Some((t, j)) => {
                let d = j.into_done();
                drop(s.finish(t, Some(d)));
                true
            }
            None => false,
        }
    }

    #[test]
    fn a_job_goes_from_queued_to_running_to_done_and_is_freed_when_taken() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job()));
        assert!(s.pending(A) && s.in_flight(A) && !s.has_done(A) && !s.pending(B) && !s.pending(A2));
        let (t, j) = s.start().unwrap();
        assert!(s.start().is_none(), "one job runs at a time: nothing else is waiting");
        assert!(s.in_flight(A) && !s.has_queued());
        let dropped = s.finish(t, Some(j.into_done()));
        assert!(dropped.is_empty(), "a wanted result is kept");
        drop(dropped);
        assert!(s.has_done(A) && !s.in_flight(A) && s.pending(A) && b.freed().is_empty());
        assert!(s.take_done(B).is_none() && s.take_done(A2).is_none(), "only the owner takes it");
        drop(s.take_done(A).unwrap());
        assert!(!s.pending(A) && b.all_freed_once());
    }

    #[test]
    fn a_new_job_replaces_the_queued_one_and_outdates_the_running_one() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job())); // 1
        drop(s.put(A, 2, b.job())); // 2 replaces 1 before it started
        assert!(b.freed() == [1]);
        let (t2, j2) = s.start().unwrap();
        drop(s.put(A, 3, b.job())); // 3 while 2 runs
        assert!(b.freed() == [1], "the running job is not freed by the connection thread");
        assert!(s.in_flight(A) && s.has_queued());
        let back = s.finish(t2, Some(j2.into_done()));
        assert!(!back.is_empty() && !s.has_done(A), "job 2 is not kept: a newer one exists");
        assert!(b.freed() == [1], "unwanted result is not dropped inside finish");
        drop(back);
        assert!(b.freed() == [1, 2]);
        assert!(run_one(&mut s) && s.has_done(A));
        // A finished result that a new put replaces is freed by the put.
        drop(s.put(A, 4, b.job())); // 4
        assert!(b.freed() == [1, 2, 3] && !s.has_done(A));
        drop(s.discard());
        assert!(b.all_freed_once());
    }

    #[test]
    fn a_failed_run_clears_running_without_producing_done() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job())); // 1
        let (t1, j1) = s.start().unwrap();
        drop(j1); // job panicked during execution
        let d = s.finish(t1, None);
        assert!(d.is_empty());
        drop(d);
        assert!(!s.in_flight(A) && !s.has_done(A) && !s.pending(A));
        assert!(b.all_freed_once());
    }

    #[test]
    fn a_finished_job_nobody_asked_for_is_freed_on_each_way_out() {
        // (a) a new put, (b) another owner, (c) a release, (d) a closed connection: for the slots the last three are one `discard`.
        for way in 0..3 {
            let mut b = Bench::new();
            let mut s: Slots<Job, Done> = Slots::new();
            drop(s.put(A, 1, b.job()));
            assert!(run_one(&mut s) && s.has_done(A) && b.freed().is_empty());
            match way {
                0 => drop(s.put(A, 2, b.job())),
                1 => {
                    drop(s.discard());
                    drop(s.put(B, 2, b.job()));
                }
                _ => drop(s.discard()),
            }
            assert!(b.freed() == [1], "way {way}: the finished result is freed at once");
            assert!(!s.has_done(A));
            while run_one(&mut s) {}
            drop(s.discard());
            assert!(b.all_freed_once(), "way {way}");
        }
    }

    #[test]
    fn another_owner_drops_the_old_owners_jobs_and_a_job_running_for_them_is_not_kept() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job()));
        let (t, j) = s.start().unwrap();
        drop(s.put(A, 2, b.job())); // 2 waits behind the running 1
        drop(s.discard()); // B typed
        assert!(b.freed() == [2] && !s.pending(A) && s.owner().is_none());
        drop(s.put(B, 3, b.job())); // 3
        drop(s.finish(t, Some(j.into_done())));
        assert!(
            b.freed() == [2, 1] && !s.has_done(B) && !s.has_done(A),
            "A's running job is dropped by the worker thread, never kept for B"
        );
        assert!(run_one(&mut s) && s.has_done(B) && s.take_done(A).is_none());
        drop(s.take_done(B));
        assert!(b.all_freed_once());
    }

    #[test]
    fn a_discard_while_a_job_runs_then_the_same_owner_again() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job()));
        let (t, j) = s.start().unwrap();
        drop(s.discard());
        assert!(!s.pending(A) && b.freed().is_empty());
        drop(s.put(A, 2, b.job()));
        // The old run returns after A owns the slots again: its token is old, so it is not mistaken for A's new job.
        drop(s.finish(t, Some(j.into_done())));
        assert!(b.freed() == [1] && !s.has_done(A) && s.in_flight(A));
        assert!(run_one(&mut s) && s.has_done(A));
        drop(s.discard());
        assert!(b.all_freed_once());
    }

    #[test]
    fn discard_if_stale_keeps_matching_generation_and_discards_mismatched() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 10, b.job()));
        let tok0 = s.token();

        let kept = s.discard_if_stale(A, 10);
        assert!(kept.is_empty());
        drop(kept);
        assert_eq!(s.token(), tok0);
        assert!(s.pending(A));

        // Different owner does not touch A's slot.
        let other = s.discard_if_stale(B, 99);
        assert!(other.is_empty());
        drop(other);
        assert_eq!(s.token(), tok0);
        assert!(s.pending(A));

        // Mismatched generation for A discards the queued job and advances token.
        let stale = s.discard_if_stale(A, 11);
        assert!(!stale.is_empty());
        drop(stale);
        assert_eq!(s.token(), tok0 + 1);
        assert!(!s.pending(A));
        assert!(b.all_freed_once());
    }

    /// Any order of puts, discards, starts, finishes (including failures) and takes frees every job/result exactly once.
    #[test]
    fn random_orders_free_every_job_exactly_once() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d) % n
        };
        for _ in 0..2_000 {
            let mut b = Bench::new();
            let mut s: Slots<Job, Done> = Slots::new();
            let mut hand: Option<(u64, Job)> = None;
            for step in 0..40u64 {
                let who = [A, B, A2][next(3) as usize];
                match next(8) {
                    0 | 1 => drop(s.put(who, step, b.job())),
                    2 => drop(s.discard()),
                    3 => drop(s.discard_if_stale(who, step + 1)),
                    4 if hand.is_none() => hand = s.start(),
                    5 => {
                        if let Some((t, j)) = hand.take() {
                            drop(s.finish(t, Some(j.into_done())));
                        }
                    }
                    6 => {
                        if let Some((t, j)) = hand.take() {
                            drop(j);
                            drop(s.finish(t, None));
                        }
                    }
                    _ => drop(s.take_done(who)),
                }
                assert!(!(s.has_done(A) && s.has_done(B)), "one finished job at most");
            }
            if let Some((t, j)) = hand.take() {
                drop(s.finish(t, Some(j.into_done())));
            }
            drop(s.discard());
            assert!(b.all_freed_once());
        }
    }
}
