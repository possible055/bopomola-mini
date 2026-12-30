#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Owner {
    pub conn: u64,
    pub ctx: u64,
}

#[must_use]
pub struct Dropped<Q, D> {
    queued: Option<Q>,
    #[allow(dead_code)]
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

pub struct Slots<Q, D> {
    owner: Option<Owner>,
    generation: Option<u64>,
    warmup: bool,
    /// The number of the newest job of `owner`; a job in the worker thread's hands is wanted only while its number is this one.
    token: u64,
    queued: Option<Q>,
    /// The number of the job the worker thread is running.
    running: Option<u64>,
    done: Option<D>,
}

impl<Q, D> Slots<Q, D> {
    pub const fn new() -> Self {
        Slots { owner: None, generation: None, warmup: false, token: 0, queued: None, running: None, done: None }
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

    pub fn put_warmup(&mut self, owner: Owner, generation: u64, job: Q) -> Dropped<Q, D> {
        let old = self.put(owner, generation, job);
        self.warmup = true;
        old
    }

    /// Nothing of the current owner is wanted any more (another owner, a release, a closed connection, a composition that ended).
    pub fn discard(&mut self) -> Dropped<Q, D> {
        self.owner = None;
        self.generation = None;
        self.warmup = false;
        self.token += 1;
        Dropped { queued: self.queued.take(), done: self.done.take() }
    }

    pub fn discard_if_stale(&mut self, owner: Owner, live_gen: u64) -> Dropped<Q, D> {
        if self.owner == Some(owner) && self.generation != Some(live_gen) && (self.busy() || self.done.is_some()) {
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
        if self.owner == Some(owner) { self.done.take() } else { None }
    }

    pub fn has_done(&self, owner: Owner) -> bool {
        self.owner == Some(owner) && self.done.is_some()
    }

    fn busy(&self) -> bool {
        self.queued.is_some() || self.running == Some(self.token)
    }

    pub fn active_warmup(&self) -> Option<u64> {
        (self.warmup && self.busy()).then_some(self.token)
    }

    /// Only jobs that produce a result can delay a commit or trigger polling.
    pub fn in_flight(&self, owner: Owner) -> bool {
        self.owner == Some(owner) && !self.warmup && self.busy()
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
    fn slots_lifecycle_replacement_and_failed_run_drop_outside_lock() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job()));
        assert!(s.pending(A) && s.in_flight(A) && !s.has_done(A) && !s.pending(B) && !s.pending(A2));
        let (t, j) = s.start().unwrap();
        assert!(s.start().is_none() && s.in_flight(A) && !s.has_queued());
        let dropped = s.finish(t, Some(j.into_done()));
        assert!(dropped.is_empty());
        drop(dropped);
        assert!(s.has_done(A) && !s.in_flight(A) && s.pending(A) && b.freed().is_empty());
        assert!(s.take_done(B).is_none() && s.take_done(A2).is_none());
        drop(s.take_done(A).unwrap());
        assert!(!s.pending(A) && b.all_freed_once());

        // Replacement outdates queued and running jobs; unwanted results are returned in Dropped.
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job()));
        drop(s.put(A, 2, b.job()));
        assert_eq!(b.freed(), [1]);
        let (t2, j2) = s.start().unwrap();
        drop(s.put(A, 3, b.job()));
        assert_eq!(b.freed(), [1]);
        let back = s.finish(t2, Some(j2.into_done()));
        assert!(!back.is_empty() && !s.has_done(A) && b.freed() == [1]);
        drop(back);
        assert_eq!(b.freed(), [1, 2]);
        assert!(run_one(&mut s) && s.has_done(A));
        drop(s.put(A, 4, b.job()));
        assert!(b.freed() == [1, 2, 3] && !s.has_done(A));
        let (t4, j4) = s.start().unwrap();
        drop(j4);
        let d = s.finish(t4, None);
        assert!(d.is_empty());
        drop(d);
        assert!(!s.in_flight(A) && !s.has_done(A) && !s.pending(A) && b.all_freed_once());
    }

    #[test]
    fn slots_owner_switch_token_and_stale_generation_isolation() {
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 1, b.job()));
        let (t, j) = s.start().unwrap();
        drop(s.put(A, 2, b.job()));
        drop(s.discard());
        assert!(b.freed() == [2] && !s.pending(A) && s.owner().is_none());
        drop(s.put(B, 3, b.job()));
        drop(s.finish(t, Some(j.into_done())));
        assert!(b.freed() == [2, 1] && !s.has_done(B) && !s.has_done(A));
        assert!(run_one(&mut s) && s.has_done(B) && s.take_done(A).is_none());
        drop(s.take_done(B));
        assert!(b.all_freed_once());

        // Same owner returning after discard must not accept stale token; discard_if_stale checks owner+gen.
        let mut b = Bench::new();
        let mut s: Slots<Job, Done> = Slots::new();
        drop(s.put(A, 10, b.job()));
        let (t1, j1) = s.start().unwrap();
        drop(s.discard());
        drop(s.put(A, 11, b.job()));
        let tok = s.token();
        assert!(s.discard_if_stale(A, 11).is_empty() && s.discard_if_stale(B, 99).is_empty());
        drop(s.finish(t1, Some(j1.into_done())));
        assert!(b.freed() == [1] && !s.has_done(A) && s.in_flight(A));
        let stale = s.discard_if_stale(A, 12);
        assert!(!stale.is_empty());
        drop(stale);
        assert_eq!(s.token(), tok + 1);
        assert!(!s.pending(A) && b.all_freed_once());
    }

    #[test]
    fn warmup_never_delays_a_commit_and_yields_to_new_work() {
        let mut slots = Slots::<_, u32>::new();
        assert!(slots.put_warmup(A, 1, 10).is_empty());
        assert!(!slots.pending(A) && !slots.in_flight(A));
        assert_eq!(slots.discard_if_stale(A, 2).take_queued(), Some(10));

        assert!(slots.put_warmup(A, 2, 20).is_empty());
        let (token, job) = slots.start().unwrap();
        assert_eq!(job, 20);
        assert!(!slots.pending(A) && !slots.in_flight(A));
        assert!(slots.put(A, 2, 30).is_empty());
        assert_ne!(slots.token(), token);
        assert!(slots.finish(token, None).is_empty());
        assert!(slots.pending(A) && slots.in_flight(A));
        let (token, job) = slots.start().unwrap();
        assert!(slots.finish(token, Some(job)).is_empty());
        assert_eq!(slots.take_done(A), Some(30));
    }

    #[test]
    fn random_orders_free_every_job_exactly_once() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d) % n
        };
        for _ in 0..500 {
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
