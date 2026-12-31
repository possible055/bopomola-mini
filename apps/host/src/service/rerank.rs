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
