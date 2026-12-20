use super::kernel::{check_gemm_q8, gemm_q8, Kernel};
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

/// Worker threads; the calling thread runs the fourth segment.
const WORKERS: usize = 3;
/// Segments of one product: the workers' and the caller's.
const SEGMENTS: usize = WORKERS + 1;
/// Fewer rows than this: the calling thread alone (`linux-mt-1` measured 16 and 4 within run-to-run spread).
const MIN_ROWS: usize = 16;
/// The stack of a worker: what the single-thread path's rerank thread gets (the restore tile is on the heap, the kernels hold only small arrays).
const STACK: usize = 512 * 1024;

static BUILDS: AtomicU64 = AtomicU64::new(0);
static SEGMENTS_DONE: AtomicU64 = AtomicU64::new(0);

/// The process's one pool (3 workers parked on a condition variable when idle). `Sync`, so `&'static Pool` is `Copy` and `Send`.
pub struct Pool {
    shared: Arc<Shared>,
}

struct Shared {
    q: Mutex<VecDeque<Job<'static>>>,
    cv: Condvar,
}

/// One product's state: jobs not finished yet, whether a worker segment panicked, whether every kernel ran.
struct Latch {
    state: Mutex<LatchState>,
    cv: Condvar,
}

struct LatchState {
    left: usize,
    panicked: bool,
    ok: bool,
    /// Worker segments that finished computing (tests: the I1 check).
    #[cfg(test)]
    written: usize,
}

/// One worker segment: references, not raw pointers (`Send` comes from the field types). Its lifetime is extended to `'static` in
/// exactly one place (`Pool::gemm_q8`), under the invariants written there.
struct Job<'a> {
    kernel: Kernel,
    a: &'a [f32],
    bq: &'a [u8],
    sc: &'a [f32],
    c: &'a mut [f32],
    dims: (usize, usize, usize),
    latch: Arc<Latch>,
    #[cfg(test)]
    inject: test_hooks::JobInject,
}

thread_local! {
    /// The pool the products of this thread go to; `None` (the default, and always on a worker) is the single-thread path.
    static CURRENT: Cell<Option<&'static Pool>> = const { Cell::new(None) };
}

/// Runs `f` with this thread's products going to `pool` (`None`: the single-thread path), and restores the previous value when `f`
/// returns or unwinds.
pub fn scope<R>(pool: Option<&'static Pool>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<&'static Pool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CURRENT.with(|c| c.replace(pool)));
    f()
}

/// The pool of the innermost `scope` on this thread.
pub(in crate::tinylm) fn current() -> Option<&'static Pool> {
    CURRENT.with(|c| c.get())
}

/// Read-only counters, in shipping builds too (tests and the CLI read them; no behavior depends on them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    /// Pools built by `get_or_build` (0 or 1 in a process).
    pub builds: u64,
    /// Segments the workers finished.
    pub segments: u64,
}

pub fn stats() -> Stats {
    Stats { builds: BUILDS.load(Relaxed), segments: SEGMENTS_DONE.load(Relaxed) }
}

/// The process's pool, built on the first call. `None` when a worker thread could not be started; then every later call is `None`
/// too and nothing is tried again (the workers already started stay parked and never get a job). Two first calls at once: the
/// second waits for the first (`OnceLock`).
pub fn get_or_build() -> Option<&'static Pool> {
    static POOL: OnceLock<Option<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let p = build(WORKERS, &spawn_worker);
        if p.is_some() {
            BUILDS.fetch_add(1, Relaxed);
        }
        p
    })
    .as_ref()
}

/// Starts `workers` threads with `spawn` (false: it could not); `None` at the first failure. Nothing here panics (no `expect`/`unwrap`), so
/// a failed build never makes the `OnceLock` retry and start more threads.
fn build(workers: usize, spawn: &dyn Fn(usize, Arc<Shared>) -> bool) -> Option<Pool> {
    let shared = Arc::new(Shared { q: Mutex::new(VecDeque::new()), cv: Condvar::new() });
    for i in 0..workers {
        if !spawn(i, Arc::clone(&shared)) {
            return None;
        }
    }
    Some(Pool { shared })
}

/// A worker inherits the building thread's signal mask, CPU affinity and nice value, and gets no priority of its own (like the rerank
/// thread of the shared host engine). The name is fixed and at most 15 bytes.
fn spawn_worker(i: usize, shared: Arc<Shared>) -> bool {
    std::thread::Builder::new().name(format!("sj-rowpool-{i}")).stack_size(STACK).spawn(move || worker(&shared)).is_ok()
}

/// Calls `std::process::abort` if dropped: guards the two stretches that must not unwind (`mem::forget` at their normal end).
struct AbortOnUnwind;
impl Drop for AbortOnUnwind {
    fn drop(&mut self) {
        std::process::abort();
    }
}

/// Created by a worker as soon as it holds a job (I7): its `Drop`, outside the job's `catch_unwind`, counts the job as finished exactly
/// once, even if the worker unwinds past the `catch_unwind`.
struct Done {
    latch: Arc<Latch>,
    panicked: bool,
    ok: bool,
    #[cfg(test)]
    wrote: bool,
}

impl Drop for Done {
    fn drop(&mut self) {
        let sentinel = AbortOnUnwind;
        SEGMENTS_DONE.fetch_add(1, Relaxed);
        let mut g = self.latch.state.lock().unwrap_or_else(PoisonError::into_inner);
        // I7: never below zero (no wrap in release either).
        g.left = match g.left.checked_sub(1) {
            Some(l) => l,
            None => std::process::abort(),
        };
        g.panicked |= self.panicked;
        g.ok &= self.ok;
        #[cfg(test)]
        {
            g.written += usize::from(self.wrote);
        }
        self.latch.cv.notify_all();
        drop(g);
        std::mem::forget(sentinel);
    }
}

fn worker(shared: &Shared) {
    loop {
        let job = {
            let mut q = shared.q.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(j) = q.pop_front() {
                    break j;
                }
                q = shared.cv.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let Job {
            kernel,
            a,
            bq,
            sc,
            c,
            dims,
            latch,
            #[cfg(test)]
            inject,
        } = job;
        // `panicked` stays true unless the segment returns: an unwind past the `catch_unwind` still reports a panic.
        let mut done = Done {
            latch,
            panicked: true,
            ok: false,
            #[cfg(test)]
            wrote: false,
        };
        #[cfg(test)]
        test_hooks::pause(inject.before);
        // I6: the slices are moved into the closure and gone when it ends, before `done` counts the job as finished.
        let r = catch_unwind(AssertUnwindSafe(move || {
            #[cfg(test)]
            if inject.panic {
                std::panic::panic_any(test_hooks::INJECTED);
            }
            gemm_q8(kernel, a, bq, sc, c, dims, false)
        }));
        match r {
            Ok(ok) => {
                done.panicked = false;
                done.ok = ok;
                #[cfg(test)]
                {
                    done.wrote = true;
                }
            }
            // Dropped nowhere: a payload's own `Drop` could panic outside the `catch_unwind`.
            Err(payload) => std::mem::forget(payload),
        }
        #[cfg(test)]
        test_hooks::pause(inject.after);
        drop(done);
    }
}

/// Waits, when dropped, until every job of its product has finished: the calling thread neither returns nor unwinds past it before
/// then (the guarantee `std::thread::scope` gives, with resident threads). Its `Drop` only locks, compares and waits.
struct WaitAll<'l>(&'l Latch);
impl Drop for WaitAll<'_> {
    fn drop(&mut self) {
        let mut g = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        while g.left > 0 {
            g = self.0.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Pool {
    /// The not-transposed `gemm_q8` (c (m x n) += a (m x k) . b), split by rows over this pool. False when this CPU lacks `kernel`.
    /// A worker segment that panics makes this panic (fixed message, no content) after every segment has finished; a panic of the
    /// caller's own segment resumes after that too. Either way the half-written `c` reaches no result: `shanjie_rerank_run` catches
    /// the panic, returns 4 and keeps no result (docs/spec/semantic-rerank.md §2.4).
    pub(in crate::tinylm) fn gemm_q8(
        &self,
        kernel: Kernel,
        a: &[f32],
        bq: &[u8],
        sc: &[f32],
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
    ) -> bool {
        check_gemm_q8(a, bq, sc, c, (m, k, n), false);
        let seg = m / SEGMENTS;
        if m < MIN_ROWS || seg == 0 {
            return gemm_q8(kernel, a, bq, sc, c, (m, k, n), false);
        }
        #[cfg(test)]
        let inject = test_hooks::call_inject();
        let latch = Arc::new(Latch {
            state: Mutex::new(LatchState {
                left: WORKERS,
                panicked: false,
                ok: true,
                #[cfg(test)]
                written: 0,
            }),
            cv: Condvar::new(),
        });
        // Outside any lock (design §3): the three jobs over disjoint rows (`split_at_mut`, I2); lengths from the slices themselves (I3).
        let (mut a_rest, mut c_rest) = (a, c);
        let jobs: [Job<'_>; WORKERS] = std::array::from_fn(|_i| {
            let (a0, a1) = a_rest.split_at(seg * k);
            let (c0, c1) = std::mem::take(&mut c_rest).split_at_mut(seg * n);
            (a_rest, c_rest) = (a1, c1);
            Job {
                kernel,
                a: a0,
                bq,
                sc,
                c: c0,
                dims: (seg, k, n),
                latch: Arc::clone(&latch),
                #[cfg(test)]
                inject: inject.job(_i),
            }
        });
        let wait = WaitAll(&latch);
        {
            // From the guard being built until all three jobs are queued nothing may unwind: a panic here would leave queued jobs
            // without a waiting caller.
            let sentinel = AbortOnUnwind;
            let mut q = self.shared.q.lock().unwrap_or_else(PoisonError::into_inner);
            for j in jobs {
                // SAFETY: the one `unsafe` of the pool, a lifetime extension. Sound because:
                // I1 the references in `j` are used only until this call returns or unwinds: `wait` (built above) blocks both until
                //    every job has finished, and nothing between building `wait` and queueing the last job can unwind (`sentinel`);
                // I2 the `c` of the three jobs and `c_rest` are disjoint (`split_at_mut`); `a`, `bq`, `sc` are only read;
                // I3 every length is the slice's own; `gemm_q8` on the worker checks the dimensions again;
                // I4 a worker's thread-local pool is always `None`, so its `gemm_q8` never re-enters a pool and waits on itself;
                // I5 a worker's last access to the slices happens before it takes the latch lock to count the job, and `wait` reads the
                //    count under that same lock;
                // I6 a worker's slices end with its `catch_unwind` closure, before its `Done` counts the job;
                // I7 each job is counted exactly once (`Done::drop`, outside the `catch_unwind`, aborting below zero).
                q.push_back(unsafe { std::mem::transmute::<Job<'_>, Job<'static>>(j) });
            }
            drop(q);
            self.shared.cv.notify_all();
            std::mem::forget(sentinel);
        }
        #[cfg(test)]
        test_hooks::pause(inject.caller_after_push);
        let own = catch_unwind(AssertUnwindSafe(|| {
            #[cfg(test)]
            if inject.caller_panic {
                std::panic::panic_any(test_hooks::INJECTED);
            }
            gemm_q8(kernel, a_rest, bq, sc, c_rest, (m - seg * WORKERS, k, n), false)
        }));
        #[cfg(test)]
        test_hooks::pause(inject.caller_before_wait);
        drop(wait);
        let (panicked, ok) = {
            let g = latch.state.lock().unwrap_or_else(PoisonError::into_inner);
            #[cfg(test)]
            test_hooks::record_written(g.written);
            (g.panicked, g.ok)
        };
        match own {
            Err(payload) => resume_unwind(payload),
            Ok(_) if panicked => panic!("rowpool: a worker segment panicked"),
            Ok(own_ok) => own_ok && ok,
        }
    }
}

/// Tests: a pool of their own (not the process's), and the injection hooks.
#[cfg(test)]
pub(in crate::tinylm) fn test_pool() -> Pool {
    build(WORKERS, &spawn_worker).expect("test pool")
}
#[cfg(test)]
pub(in crate::tinylm) fn failing_build() -> Option<Pool> {
    build(WORKERS, &|_, _| false)
}

#[cfg(test)]
pub(crate) mod test_hooks {
    use std::cell::Cell;
    use std::time::Duration;

    pub(crate) const INJECTED: &str = "rowpool test: injected panic";

    /// What one call injects; `job_panic` bit i makes job i panic, `job_before`/`job_after` are per-job pauses in ms.
    #[derive(Clone, Copy, Default)]
    pub(crate) struct CallInject {
        pub job_panic: u8,
        pub job_before: [u64; 3],
        pub job_after: [u64; 3],
        pub caller_panic: bool,
        pub caller_after_push: u64,
        pub caller_before_wait: u64,
    }

    #[derive(Clone, Copy, Default)]
    pub(super) struct JobInject {
        pub panic: bool,
        pub before: u64,
        pub after: u64,
    }

    impl CallInject {
        pub(super) fn job(&self, i: usize) -> JobInject {
            JobInject { panic: self.job_panic & (1 << i) != 0, before: self.job_before[i], after: self.job_after[i] }
        }
    }

    thread_local! {
        static NEXT: Cell<CallInject> = const { Cell::new(CallInject {
            job_panic: 0, job_before: [0; 3], job_after: [0; 3], caller_panic: false, caller_after_push: 0, caller_before_wait: 0,
        }) };
        static WRITTEN: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// Arms the injection of this thread's calls (until changed).
    pub(crate) fn set(i: CallInject) {
        NEXT.with(|n| n.set(i));
    }
    pub(super) fn call_inject() -> CallInject {
        NEXT.with(|n| n.get())
    }
    pub(super) fn pause(ms: u64) {
        if ms > 0 {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    pub(super) fn record_written(w: usize) {
        WRITTEN.with(|x| x.set(Some(w)));
    }
    /// Worker segments that had finished computing when this thread's last split product stopped waiting.
    pub(crate) fn last_written() -> Option<usize> {
        WRITTEN.with(|x| x.get())
    }
}
