use super::rerank::{Owner, Slots};
use bopomola_engine::api::{BackgroundJob, JobResult};
use bopomola_winutil::guard;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

struct WorkerState {
    slots: Slots<BackgroundJob, JobResult>,
    stop: bool,
}

struct ActiveWorker {
    shared: Arc<(Mutex<WorkerState>, Condvar)>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// Single background thread running semantic rerank and prediction jobs outside `EngineSlot`.
/// If spawning the worker thread fails, `active` stays `None` so every operation is a safe no-op.
pub struct BackgroundWorker {
    active: Option<ActiveWorker>,
}

/// Runs one job on the worker thread.
pub(crate) fn run_job(job: BackgroundJob) -> JobResult {
    match job {
        BackgroundJob::Rerank(j) => JobResult::Rerank(j.run()),
        BackgroundJob::Predict(j) => JobResult::Predict(j.run()),
    }
}

impl BackgroundWorker {
    pub fn spawn(name: &str, run: impl Fn(BackgroundJob) -> JobResult + Send + 'static) -> Self {
        let shared = Arc::new((Mutex::new(WorkerState { slots: Slots::new(), stop: false }), Condvar::new()));
        let s2 = Arc::clone(&shared);
        let active = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || loop {
                let (token, job) = {
                    let (mu, cv) = &*s2;
                    let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
                    loop {
                        if g.stop {
                            return;
                        }
                        if let Some((t, j)) = g.slots.start() {
                            break (t, j);
                        }
                        g = cv.wait(g).unwrap_or_else(PoisonError::into_inner);
                    }
                };
                let outcome = guard::run(None, || Some(run(job)));
                let dropped = {
                    let (mu, cv) = &*s2;
                    let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
                    // A failed job ends under its own number like any other, so a newer job already queued still runs.
                    let d = g.slots.finish(token, outcome);
                    cv.notify_all();
                    d
                };
                drop(dropped);
            })
            .ok()
            .map(|handle| ActiveWorker { shared, handle: Mutex::new(Some(handle)) });
        Self { active }
    }

    pub(crate) fn put(&self, owner: Owner, job: BackgroundJob) {
        let Some(active) = &self.active else {
            drop(job);
            return;
        };
        let (mu, cv) = &*active.shared;
        let old = {
            let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
            g.slots.put(owner, job)
        };
        drop(old);
        cv.notify_all();
    }

    pub(super) fn discard(&self) {
        let Some(active) = &self.active else { return };
        let (mu, cv) = &*active.shared;
        let old = {
            let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
            g.slots.discard()
        };
        drop(old);
        cv.notify_all();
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

    pub(super) fn in_flight(&self, owner: Owner) -> bool {
        self.active.as_ref().is_some_and(|active| {
            let (mu, _) = &*active.shared;
            mu.lock().unwrap_or_else(PoisonError::into_inner).slots.in_flight(owner)
        })
    }

    pub(crate) fn wait_until_ready(&self, owner: Owner, timeout: Duration) {
        let Some(active) = &self.active else { return };
        let deadline = Instant::now() + timeout;
        let (mu, cv) = &*active.shared;
        let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
        while g.slots.in_flight(owner) {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (ng, res) = cv.wait_timeout(g, deadline - now).unwrap_or_else(PoisonError::into_inner);
            g = ng;
            if res.timed_out() {
                break;
            }
        }
    }
}

impl Drop for BackgroundWorker {
    fn drop(&mut self) {
        if let Some(active) = &self.active {
            let dropped = {
                let (mu, cv) = &*active.shared;
                let mut g = mu.lock().unwrap_or_else(PoisonError::into_inner);
                g.stop = true;
                let d = g.slots.discard();
                cv.notify_all();
                d
            };
            drop(dropped);
            if let Ok(mut h) = active.handle.lock() {
                if let Some(jh) = h.take() {
                    let _ = jh.join();
                }
            }
        }
    }
}
