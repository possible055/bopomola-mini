use crate::service::rerank::{Owner, Slots};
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
