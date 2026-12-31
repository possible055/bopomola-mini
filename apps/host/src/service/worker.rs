use super::rerank::{Owner, Slots};
use crate::completion::Completion;
use crate::debug_trace::{DebugTracer, JobTraceMeta, sample_cpu};
use bopomola_engine::api::{BackgroundJob, JobResult, PredTrace, RerankOutcome, RerankTrace};
use bopomola_engine::engine::RerankWarmup;
use bopomola_protocol::ids::BENCH_BUILD;
use bopomola_winutil::guard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

struct TracedJob {
    job: BackgroundJob,
    job_id: u64,
    generation: u64,
    owner: Owner,
    queued_at_us: Option<u64>,
    is_rerank: bool,
    completion: Weak<Completion>,
}

#[allow(clippy::large_enum_variant)] // Keep the single worker slot inline without allocating on each key.
enum Work {
    Job(TracedJob),
    Warmup(RerankWarmup),
}

enum CapturedTrace {
    Rerank(Option<Box<RerankTrace>>),
    Pred(Option<Box<PredTrace>>),
    None,
}

struct WorkerState {
    slots: Slots<Work, JobResult>,
    stop: bool,
    cancel_requested: Option<Instant>,
}

impl WorkerState {
    fn publish_token(&mut self, live: &AtomicU64, trace_on: bool) {
        if trace_on {
            self.cancel_requested.get_or_insert_with(Instant::now);
        }
        live.store(self.slots.token(), Ordering::Release);
    }
}

struct ActiveWorker {
    shared: Arc<(Mutex<WorkerState>, Condvar)>,
    live_token: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

pub struct BackgroundWorker {
    active: Option<ActiveWorker>,
    tracer: Arc<DebugTracer>,
}

pub(crate) enum WorkerOutcome {
    Completed(JobResult),
    Cancelled(Option<Box<RerankTrace>>),
}

pub(crate) fn run_job(job: BackgroundJob) -> JobResult {
    match job {
        BackgroundJob::Rerank(j) => JobResult::Rerank(j.run()),
        BackgroundJob::Predict(j) => JobResult::Predict(j.run()),
    }
}

pub(crate) fn run_job_cancellable(job: BackgroundJob, live: Arc<AtomicU64>, expected: u64) -> WorkerOutcome {
    match job {
        BackgroundJob::Rerank(j) => match j.run_cancellable(live, expected) {
            RerankOutcome::Completed(r) => WorkerOutcome::Completed(JobResult::Rerank(r)),
            RerankOutcome::Cancelled(t) => WorkerOutcome::Cancelled(t),
        },
        BackgroundJob::Predict(j) => WorkerOutcome::Completed(JobResult::Predict(j.run())),
    }
}

impl BackgroundWorker {
    pub fn spawn(
        name: &str,
        tracer: Arc<DebugTracer>,
        run: impl Fn(BackgroundJob) -> JobResult + Send + 'static,
    ) -> Self {
        Self::spawn_cancellable(name, tracer, move |job, _, _| WorkerOutcome::Completed(run(job)))
    }

    pub(crate) fn spawn_cancellable(
        name: &str,
        tracer: Arc<DebugTracer>,
        run: impl Fn(BackgroundJob, Arc<AtomicU64>, u64) -> WorkerOutcome + Send + 'static,
    ) -> Self {
        let state = WorkerState { slots: Slots::new(), stop: false, cancel_requested: None };
        let shared = Arc::new((Mutex::new(state), Condvar::new()));
        let live_token = Arc::new(AtomicU64::new(0));
        let s2 = Arc::clone(&shared);
        let live_worker = Arc::clone(&live_token);
        let t_worker = Arc::clone(&tracer);
        let active = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                loop {
                    let (token, work) = {
                        let (mu, cv) = &*s2;
                        let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
                        loop {
                            if g.stop {
                                return;
                            }
                            if let Some((t, j)) = g.slots.start() {
                                g.cancel_requested = None;
                                break (t, j);
                            }
                            g = cv.wait(g).unwrap_or_else(PoisonError::into_inner);
                        }
                    };
                    let tj = match work {
                        Work::Job(tj) => tj,
                        Work::Warmup(warmup) => {
                            let run = || {
                                guard::run(false, || warmup.run_cancellable(Arc::clone(&live_worker), token).is_ok())
                            };
                            let (ok, stats) = if BENCH_BUILD && t_worker.is_enabled() {
                                bopomola_engine::tinylm::trace::scope(run)
                            } else {
                                (run(), None)
                            };
                            if !ok {
                                crate::startup::report_failure(6, "RerankWarmup", "RunFailed");
                            }
                            let mut state = s2.0.lock().unwrap_or_else(PoisonError::into_inner);
                            let current = state.slots.token() == token;
                            drop(state.slots.finish_tracked(token, None));
                            drop(state);
                            if current && let Some(stats) = stats {
                                let rows = stats.prefix_rows + stats.cached_prefix_hit_rows;
                                let outcome = if !ok {
                                    "failed"
                                } else if rows == 0 {
                                    "skipped"
                                } else {
                                    "completed"
                                };
                                t_worker.record_bench_warmup(token, outcome, rows);
                            }
                            continue;
                        }
                    };
                    let trace_on = t_worker.is_enabled();
                    let cpu0 = trace_on.then(sample_cpu);
                    let started_at_us = if trace_on { t_worker.now_us() } else { 0 };
                    let t0 = trace_on.then(Instant::now);
                    let job_id = tj.job_id;
                    let generation = tj.generation;
                    let owner = tj.owner;
                    let queued_at_us = tj.queued_at_us;
                    let is_rerank = tj.is_rerank;

                    let outcome = guard::run(None, || Some(run(tj.job, Arc::clone(&live_worker), token)));
                    let dur_us = t0.map_or(0, |t| t.elapsed().as_micros() as u64);
                    let cpu_us = cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0));
                    let (result, cancelled, captured) = match outcome {
                        Some(WorkerOutcome::Completed(res)) => {
                            let cap = if trace_on {
                                match &res {
                                    JobResult::Rerank(r) => CapturedTrace::Rerank(r.trace().cloned().map(Box::new)),
                                    JobResult::Predict(p) => CapturedTrace::Pred(p.trace().cloned().map(Box::new)),
                                }
                            } else {
                                CapturedTrace::None
                            };
                            (Some(res), false, cap)
                        }
                        Some(WorkerOutcome::Cancelled(t)) => {
                            let cap = if trace_on { CapturedTrace::Rerank(t) } else { CapturedTrace::None };
                            (None, true, cap)
                        }
                        None => (None, false, CapturedTrace::None),
                    };
                    let ran_ok = result.is_some();

                    let (dropped, kept, cancel_latency_us) = {
                        let (mu, cv) = &*s2;
                        let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
                        let (dropped, kept) = g.slots.finish_tracked(token, result);
                        let latency =
                            g.cancel_requested.take().filter(|_| cancelled).map(|t| t.elapsed().as_micros() as u64);
                        cv.notify_all();
                        (dropped, kept, latency)
                    };
                    if kept && let Some(event) = tj.completion.upgrade() {
                        event.signal();
                    }
                    drop(dropped);

                    if trace_on {
                        let outcome_str = if cancelled {
                            "cancelled"
                        } else if !ran_ok {
                            "panicked"
                        } else if kept {
                            "done_kept"
                        } else {
                            "done_stale_dropped"
                        };
                        let meta = JobTraceMeta {
                            job_id,
                            owner_conn: owner.conn,
                            owner_ctx: owner.ctx,
                            generation,
                            queued_at_us,
                            started_at_us,
                            dur_us,
                            cancel_latency_us,
                            cpu_us,
                            outcome: outcome_str,
                        };
                        match captured {
                            CapturedTrace::Rerank(t) => t_worker.record_rerank_job(&meta, t.as_deref()),
                            CapturedTrace::Pred(t) => t_worker.record_pred_job(&meta, t.as_deref()),
                            CapturedTrace::None if is_rerank => t_worker.record_rerank_job(&meta, None),
                            CapturedTrace::None => t_worker.record_pred_job(&meta, None),
                        }
                    }
                }
            })
            .inspect_err(|_| {
                crate::startup::report_failure(6, "BackgroundWorker", "SpawnFailed");
            })
            .ok()
            .map(|handle| ActiveWorker { shared, live_token, handle: Some(handle) });
        Self { active, tracer }
    }

    fn drop_old(&self, mut old: super::rerank::Dropped<Work, JobResult>, warmup: Option<u64>, reason: &'static str) {
        if BENCH_BUILD && let Some(token) = warmup {
            self.tracer.record_bench_warmup(token, reason, 0);
        }
        if let Some(Work::Job(dropped_q)) = old.take_queued() {
            if self.tracer.is_enabled() {
                let ev = if dropped_q.is_rerank { "rerank_dropped" } else { "pred_dropped" };
                self.tracer.record_job_dropped(
                    ev,
                    dropped_q.job_id,
                    dropped_q.generation,
                    dropped_q.queued_at_us,
                    reason,
                );
            }
            drop(dropped_q);
        }
        drop(old);
    }

    pub(crate) fn put(&self, owner: Owner, job: BackgroundJob, completion: Weak<Completion>) -> bool {
        let Some(active) = &self.active else { return false };
        let (is_rerank, generation) = match &job {
            BackgroundJob::Rerank(j) => (true, j.generation()),
            BackgroundJob::Predict(j) => (false, j.generation()),
        };
        let trace_on = self.tracer.is_enabled();
        let tj = TracedJob {
            job,
            job_id: if trace_on { self.tracer.next_job_id() } else { 0 },
            generation,
            owner,
            queued_at_us: trace_on.then(|| self.tracer.now_us()),
            is_rerank,
            completion,
        };
        let (mu, cv) = &*active.shared;
        let (old, warmup) = {
            let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
            let warmup = g.slots.active_warmup();
            let old = g.slots.put(owner, generation, Work::Job(tj));
            g.publish_token(&active.live_token, trace_on);
            (old, warmup)
        };
        self.drop_old(old, warmup, "replaced_by_new_job");
        cv.notify_all();
        true
    }

    pub(super) fn warmup(&self, owner: Owner, generation: u64, warmup: RerankWarmup) {
        let Some(active) = &self.active else { return };
        let (mu, cv) = &*active.shared;
        let (old, previous, token) = {
            let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
            if g.slots.pending(owner) {
                return;
            }
            let previous = g.slots.active_warmup();
            let old = g.slots.put_warmup(owner, generation, Work::Warmup(warmup));
            g.publish_token(&active.live_token, false);
            (old, previous, g.slots.token())
        };
        drop(old);
        if BENCH_BUILD {
            if let Some(previous) = previous {
                self.tracer.record_bench_warmup(previous, "replaced_by_warmup", 0);
            }
            self.tracer.record_bench_warmup(token, "queued", 0);
        }
        cv.notify_one();
    }

    pub(super) fn discard(&self) {
        let Some(active) = &self.active else { return };
        let (mu, cv) = &*active.shared;
        let (old, warmup) = {
            let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
            let warmup = g.slots.active_warmup();
            let old = g.slots.discard();
            g.publish_token(&active.live_token, self.tracer.is_enabled());
            (old, warmup)
        };
        self.drop_old(old, warmup, "discarded");
        cv.notify_all();
    }

    pub(super) fn discard_if_stale(&self, owner: Owner, live_gen: u64) {
        let Some(active) = &self.active else { return };
        let (mu, cv) = &*active.shared;
        let (old, changed, warmup) = {
            let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
            let prev = g.slots.token();
            let warmup = g.slots.active_warmup();
            let old = g.slots.discard_if_stale(owner, live_gen);
            let cur = g.slots.token();
            let changed = cur != prev;
            if changed {
                g.publish_token(&active.live_token, self.tracer.is_enabled());
            }
            (old, changed, warmup)
        };
        if changed {
            self.drop_old(old, warmup, "stale_generation");
            cv.notify_all();
        }
    }

    pub(crate) fn take_done(&self, owner: Owner) -> Option<JobResult> {
        let active = self.active.as_ref()?;
        let (mu, _) = &*active.shared;
        let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.slots.take_done(owner)
    }

    pub(crate) fn pending(&self, owner: Owner) -> bool {
        self.active.as_ref().is_some_and(|active| {
            let (mu, _) = &*active.shared;
            mu.lock().unwrap_or_else(PoisonError::into_inner).slots.pending(owner)
        })
    }

    pub(crate) fn wait_until_ready(&self, owner: Owner, timeout: Duration) -> bool {
        let Some(active) = &self.active else { return false };
        let deadline = Instant::now() + timeout;
        let (mu, cv) = &*active.shared;
        let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
        let mut timed_out = false;
        while g.slots.in_flight(owner) {
            let now = Instant::now();
            if now >= deadline {
                timed_out = true;
                break;
            }
            let (ng, res) = cv.wait_timeout(g, deadline - now).unwrap_or_else(PoisonError::into_inner);
            g = ng;
            if res.timed_out() {
                timed_out = g.slots.in_flight(owner);
                break;
            }
        }
        timed_out
    }
}

impl Drop for BackgroundWorker {
    fn drop(&mut self) {
        if let Some(active) = &mut self.active {
            let dropped = {
                let (mu, cv) = &*active.shared;
                let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
                g.stop = true;
                let d = g.slots.discard();
                g.publish_token(&active.live_token, self.tracer.is_enabled());
                cv.notify_all();
                d
            };
            drop(dropped);
            if let Some(jh) = active.handle.take() {
                let _ = jh.join();
            }
        }
    }
}
