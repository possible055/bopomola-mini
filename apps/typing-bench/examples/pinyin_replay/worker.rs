use crate::metrics::{JobTiming, RunTiming, micros};
use crate::rerank_slots::{Owner, Slots};
use bopomola_engine::api::RerankOutcome;
use bopomola_engine::engine::{Engine, RerankJob, RerankResult};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

const OWNER: Owner = Owner { conn: 1, ctx: 1 };

struct Queued {
    index: usize,
    job: RerankJob,
}

struct Finished {
    index: usize,
    result: RerankResult,
}

struct State {
    slots: Slots<Queued, Finished>,
    jobs: Vec<JobTiming>,
    running: bool,
    stop: bool,
    failed: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    live: Arc<AtomicU64>,
}

pub struct Worker {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub fn spawn() -> Result<Self, String> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                slots: Slots::new(),
                jobs: Vec::new(),
                running: false,
                stop: false,
                failed: false,
            }),
            changed: Condvar::new(),
            live: Arc::new(AtomicU64::new(0)),
        });
        let worker = Arc::clone(&shared);
        let thread = thread::Builder::new()
            .name("pinyin-rerank-replay".into())
            .spawn(move || worker.run())
            .map_err(|err| format!("start rerank worker: {err}"))?;
        Ok(Self { shared, thread: Some(thread) })
    }

    pub fn update(&self, key_index: usize, engine: &mut Engine) {
        let mut state = self.shared.state.lock().unwrap();
        let dropped = if let Some(job) = engine.take_rerank_job() {
            let index = state.jobs.len();
            state.jobs.push(JobTiming { key_index, queued: Instant::now(), run: None });
            state.slots.put(OWNER, job.generation(), Queued { index, job })
        } else {
            state.slots.discard_if_stale(OWNER, engine.rerank_generation())
        };
        self.shared.live.store(state.slots.token(), Ordering::Release);
        drop(state);
        drop(dropped);
        self.shared.changed.notify_all();
    }

    pub fn apply_until(&self, engine: &mut Engine, deadline: Option<Instant>) -> Result<(), String> {
        while let Some(finished) = self.shared.take_until(deadline)? {
            let changed =
                engine.apply_rerank(finished.result).map_err(|err| format!("apply rerank: {err:?}"))?.is_some();
            let mut state = self.shared.state.lock().unwrap();
            let timing = state.jobs[finished.index].run.as_mut().unwrap();
            timing.applied = true;
            timing.changed = changed;
        }
        Ok(())
    }

    pub fn finish_case(&self) -> Result<Vec<JobTiming>, String> {
        let mut state = self.shared.state.lock().unwrap();
        while state.running && !state.failed {
            state = self.shared.changed.wait(state).unwrap();
        }
        if state.failed {
            return Err("rerank worker panicked".into());
        }
        assert!(!state.slots.pending(OWNER));
        Ok(std::mem::take(&mut state.jobs))
    }
}

impl Shared {
    fn take_until(&self, deadline: Option<Instant>) -> Result<Option<Finished>, String> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.failed {
                return Err("rerank worker panicked".into());
            }
            if deadline.is_some_and(|at| Instant::now() >= at) {
                return Ok(None);
            }
            if let Some(done) = state.slots.take_done(OWNER) {
                return Ok(Some(done));
            }
            if let Some(at) = deadline {
                let wait = at.saturating_duration_since(Instant::now());
                (state, _) = self.changed.wait_timeout(state, wait).unwrap();
            } else if state.slots.in_flight(OWNER) {
                state = self.changed.wait(state).unwrap();
            } else {
                return Ok(None);
            }
        }
    }

    fn run(&self) {
        loop {
            let (token, queued, queued_at) = {
                let mut state = self.state.lock().unwrap();
                loop {
                    if state.stop {
                        return;
                    }
                    if let Some((token, queued)) = state.slots.start() {
                        state.running = true;
                        let queued_at = state.jobs[queued.index].queued;
                        break (token, queued, queued_at);
                    }
                    state = self.changed.wait(state).unwrap();
                }
            };
            let started = Instant::now();
            let outcome = catch_unwind(AssertUnwindSafe(|| queued.job.run_cancellable(Arc::clone(&self.live), token)));
            let run_us = micros(started.elapsed());
            let mut state = self.state.lock().unwrap();
            state.running = false;
            let result = match outcome {
                Ok(RerankOutcome::Completed(result)) => Some(Finished { index: queued.index, result }),
                Ok(RerankOutcome::Cancelled(_)) => None,
                Err(_) => {
                    state.failed = true;
                    self.changed.notify_all();
                    return;
                }
            };
            state.jobs[queued.index].run = Some(RunTiming {
                queue_us: micros(started.duration_since(queued_at)),
                run_us,
                completed: result.is_some(),
                applied: false,
                changed: false,
            });
            let dropped = state.slots.finish_tracked(token, result).0;
            drop(state);
            drop(dropped);
            self.changed.notify_all();
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap();
        state.stop = true;
        let dropped = state.slots.discard();
        self.shared.live.store(state.slots.token(), Ordering::Release);
        drop(state);
        drop(dropped);
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}
