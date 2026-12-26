use super::scratch::{Q8_TILE_ROWS, ScratchBuf, mul_checked};
use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::{Kernel, gemm_strided_kernel, restore_rows_with, selected_kernel};
use crate::tinylm::compute::onednn::{Columns, OneDnn, linear_stride};
use crate::tinylm::{RerankThreads, TinyLm, TinyLmError};
use std::any::Any;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError};
use std::thread::JoinHandle;

pub(super) const MIN_ROWS: usize = 8;

struct Task {
    run: unsafe fn(*mut ()),
    data: *mut (),
}

// SAFETY: `Task` is only dispatched from `HelperThread::join`, which blocks until the worker finishes before
// the stack frame owning `data` can return or unwind.
unsafe impl Send for Task {}

struct HelperState {
    task: Option<Task>,
    done: bool,
    panic: Option<Box<dyn Any + Send>>,
    shutdown: bool,
}

pub(in crate::tinylm) struct HelperThread {
    shared: Arc<(Mutex<HelperState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl HelperThread {
    fn spawn() -> std::io::Result<Self> {
        let shared = Arc::new((
            Mutex::new(HelperState { task: None, done: false, panic: None, shutdown: false }),
            Condvar::new(),
        ));
        let worker = Arc::clone(&shared);
        let handle = std::thread::Builder::new().name("rerank-2t".into()).spawn(move || {
            let (lock, cvar) = &*worker;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                while st.task.is_none() && !st.shutdown {
                    st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                let Some(task) = st.task.take() else { break };
                drop(st);
                let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // SAFETY: caller's `WaitGuard` keeps `task.data` live until `st.done` is set below.
                    unsafe { (task.run)(task.data) };
                }))
                .err();
                st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.panic = panicked;
                st.done = true;
                cvar.notify_one();
            }
        })?;
        Ok(Self { shared, handle: Some(handle) })
    }

    fn join<L, R>(&self, left: L, right: R) -> Result<(), TinyLmError>
    where
        L: FnOnce() -> Result<(), TinyLmError>,
        R: FnOnce() -> Result<(), TinyLmError> + Send,
    {
        struct Env<'a, F> {
            f: Option<F>,
            res: &'a mut Result<(), TinyLmError>,
        }
        unsafe fn invoke<F: FnOnce() -> Result<(), TinyLmError>>(ptr: *mut ()) {
            // SAFETY: `ptr` points to a live `Env<F>` owned by `join`'s stack frame until `WaitGuard` drops.
            let env = unsafe { &mut *ptr.cast::<Env<'_, F>>() };
            *env.res = (env.f.take().unwrap())();
        }
        struct WaitGuard<'a>(&'a (Mutex<HelperState>, Condvar));
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let (lock, cvar) = self.0;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !st.done {
                    st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                st.done = false;
                let panic = st.panic.take();
                drop(st);
                if let Some(payload) = panic
                    && !std::thread::panicking()
                {
                    std::panic::resume_unwind(payload);
                }
            }
        }

        cancel::check()?;
        let right = cancel::inherit(right);
        let mut right_res = Ok(());
        let mut env = Env { f: Some(right), res: &mut right_res };
        fn make_task<F: FnOnce() -> Result<(), TinyLmError>>(env: &mut Env<'_, F>) -> Task {
            Task { run: invoke::<F>, data: (env as *mut Env<'_, F>).cast() }
        }
        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.done = false;
            st.panic = None;
            st.task = Some(make_task(&mut env));
            cvar.notify_one();
        }
        let wait = WaitGuard(&self.shared);
        let left_res = left();
        drop(wait);
        left_res?;
        right_res?;
        cancel::check()
    }
}

impl Drop for HelperThread {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            cvar.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub(in crate::tinylm) enum Worker {
    Single,
    Dual(Mutex<HelperThread>),
    Unavailable,
}

impl TinyLm {
    pub fn set_rerank_threads(&mut self, threads: RerankThreads) {
        self.worker = match threads {
            RerankThreads::Single => Worker::Single,
            RerankThreads::Dual => match HelperThread::spawn() {
                Ok(helper) => Worker::Dual(Mutex::new(helper)),
                Err(_) => Worker::Unavailable,
            },
        };
    }

    /// None means the requested helper failed to start and reranking uses the caller alone.
    pub fn rerank_threads(&self) -> Option<RerankThreads> {
        match self.worker {
            Worker::Single => Some(RerankThreads::Single),
            Worker::Dual(_) => Some(RerankThreads::Dual),
            Worker::Unavailable => None,
        }
    }
}

pub(in crate::tinylm) struct Dual<'a> {
    helper: MutexGuard<'a, HelperThread>,
    right: &'a mut ScratchBuf,
}

enum Output<'a> {
    OneDnn(&'a OneDnn, Columns<'a>),
    Plain(&'a mut [f32], usize),
}

struct Panel<'a> {
    start: usize,
    width: usize,
    tile: &'a mut [f32],
    out: Output<'a>,
    offset: usize,
}

impl Panel<'_> {
    #[allow(clippy::too_many_arguments)]
    fn multiply(
        &mut self,
        kernel: Kernel,
        a: &[f32],
        a_off: usize,
        k: usize,
        col: usize,
        dims: (usize, usize, usize),
        transpose: bool,
        ldb: usize,
    ) {
        let rows = if transpose { dims.2 } else { dims.1 };
        let tile = &self.tile[..rows * ldb];
        let off = self.offset + col;
        match &mut self.out {
            Output::OneDnn(od, c) => od.sgemm_strided(a, a_off, k, tile, ldb, c, off, dims, transpose),
            Output::Plain(c, stride) => {
                let ran = gemm_strided_kernel(kernel, a, a_off, k, tile, c, off, *stride, dims, transpose);
                assert!(ran, "the selected kernel is one this CPU has");
            }
        }
    }
}

impl<'a> Dual<'a> {
    pub(in crate::tinylm) fn borrow(worker: &'a Worker, right: &'a mut ScratchBuf, rows: usize) -> Option<Self> {
        let Worker::Dual(helper) = worker else { return None };
        if rows < MIN_ROWS {
            return None;
        }
        let helper = match helper.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => return None,
            Err(TryLockError::Poisoned(err)) => {
                helper.clear_poison();
                err.into_inner()
            }
        };
        Some(Self { helper, right })
    }

    pub(super) fn map_rows<T: Send>(
        worker: Option<&Self>,
        out: &mut [T],
        width: usize,
        compute: impl Fn(usize, &mut [T]) -> Result<(), TinyLmError> + Sync,
    ) -> Result<(), TinyLmError> {
        let rows = out.len().div_ceil(width);
        let Some(worker) = worker.filter(|_| rows >= MIN_ROWS) else { return compute(0, out) };
        let mid = rows.div_ceil(2);
        let (left, right) = out.split_at_mut(mid * width);
        worker.helper.join(|| compute(0, left), || compute(mid, right))
    }

    pub(super) fn rows(
        &self,
        a: &[f32],
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
        compute: impl Fn(&[f32], &mut [f32], usize) -> Result<(), TinyLmError> + Sync,
    ) -> Result<(), TinyLmError> {
        // Give the caller the larger tile count without splitting a partial tile across threads.
        let aligned = (m / 4).div_ceil(2) * 4;
        let mid = aligned.max(m - aligned);
        let (al, ar) = a.split_at(mid * k);
        let (cl, cr) = c.split_at_mut(mid * n);
        self.helper.join(|| compute(al, cl, mid), || compute(ar, cr, m - mid))
    }

    fn split(
        &mut self,
        od: Option<&OneDnn>,
        c: &mut [f32],
        stride: usize,
        (offset, left, right): (usize, usize, usize),
        tile: &mut [f32],
        compute: impl Fn(Panel<'_>) -> Result<(), TinyLmError> + Sync,
    ) -> Result<(), TinyLmError> {
        let begin = offset + left;
        let (lt, rt) = tile.split_at_mut(tile.len() / 2);
        if let Some(od) = od {
            let (lo, hi) = Columns::new(c, stride).split_at(begin);
            return self.helper.join(
                || compute(Panel { start: 0, width: left, tile: lt, out: Output::OneDnn(od, lo), offset }),
                || compute(Panel { start: left, width: right, tile: rt, out: Output::OneDnn(od, hi), offset: begin }),
            );
        }
        let temp = self.right.ensure_len(mul_checked(c.len() / stride, right));
        // Products accumulate into the existing bias. Keep the two mutable outputs disjoint.
        for (row, dst) in c.chunks_exact(stride).zip(temp.chunks_exact_mut(right)) {
            dst.copy_from_slice(&row[begin..begin + right]);
        }
        self.helper.join(
            || compute(Panel { start: 0, width: left, tile: lt, out: Output::Plain(c, stride), offset }),
            || compute(Panel { start: left, width: right, tile: rt, out: Output::Plain(temp, right), offset: 0 }),
        )?;
        for (row, src) in c.chunks_exact_mut(stride).zip(temp.chunks_exact(right)) {
            row[begin..begin + right].copy_from_slice(src);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear(
        &mut self,
        od: Option<&OneDnn>,
        kernel: Kernel,
        a: &[f32],
        q: &[u8],
        scales: &[f32],
        c: &mut [f32],
        tile: &mut ScratchBuf,
        (m, k, n): (usize, usize, usize),
    ) -> Result<(), TinyLmError> {
        let half = n / 2;
        let restore_kernel = if od.is_some() { selected_kernel() } else { kernel };
        let stride = if od.is_some() { linear_stride(m, half) } else { half };
        let tile = tile.ensure_len(mul_checked(Q8_TILE_ROWS.min(k), 2 * stride));
        self.split(od, c, n, (0, half, half), tile, |mut p| {
            for off in (0..k).step_by(Q8_TILE_ROWS) {
                cancel::check()?;
                let rows = (k - off).min(Q8_TILE_ROWS);
                for (i, row) in p.tile[..rows * stride].chunks_exact_mut(stride).enumerate() {
                    let start = (off + i) * n + p.start;
                    restore_rows_with(
                        restore_kernel,
                        &q[start..start + half],
                        &scales[off + i..off + i + 1],
                        half,
                        &mut row[..half],
                    );
                }
                p.multiply(kernel, a, off, k, 0, (m, rows, half), false, stride);
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn logits(
        &mut self,
        od: Option<&OneDnn>,
        kernel: Kernel,
        a: &[f32],
        q: &[u8],
        scales: &[f32],
        c: &mut [f32],
        tile: &mut ScratchBuf,
        (m, k, n): (usize, usize, usize),
        chunk: usize,
    ) -> Result<(), TinyLmError> {
        let len = scales.len();
        let restore_kernel = if od.is_some() { selected_kernel() } else { kernel };
        let left = len / (2 * Q8_TILE_ROWS) * Q8_TILE_ROWS;
        let tile = tile.ensure_len(mul_checked(2 * Q8_TILE_ROWS, k));
        self.split(od, c, n, (chunk, left, len - left), tile, |mut p| {
            for off in (0..p.width).step_by(Q8_TILE_ROWS) {
                cancel::check()?;
                let rows = (p.width - off).min(Q8_TILE_ROWS);
                let start = p.start + off;
                let end = start + rows;
                restore_rows_with(
                    restore_kernel,
                    &q[start * k..end * k],
                    &scales[start..end],
                    k,
                    &mut p.tile[..rows * k],
                );
                p.multiply(kernel, a, 0, k, off, (m, k, rows), true, k);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn helper_is_exclusive_and_observes_the_callers_cancellation() {
        let worker = Worker::Dual(Mutex::new(HelperThread::spawn().unwrap()));
        let mut buf = ScratchBuf::with_capacity(None);
        assert!(Dual::borrow(&worker, &mut buf, 7).is_none());
        let dual = Dual::borrow(&worker, &mut buf, 8).unwrap();
        assert!(Dual::borrow(&worker, &mut ScratchBuf::with_capacity(None), 9).is_none());
        let live = Arc::new(AtomicU64::new(1));
        let caller = std::thread::current().id();
        let result = cancel::scope(live.clone(), 1, || {
            dual.helper.join(
                || Ok(()),
                || {
                    assert_ne!(std::thread::current().id(), caller);
                    assert!(cancel::active());
                    live.store(2, Ordering::Release);
                    cancel::check()
                },
            )
        });
        assert_eq!(result, Err(TinyLmError::Cancelled));
        let mut out = [0.0; 9];
        dual.rows(&[2.0; 9], &mut out, (9, 1, 1), |a, c, _| {
            assert!(!cancel::active());
            c.copy_from_slice(a);
            Ok(())
        })
        .unwrap();
        assert_eq!(out, [2.0; 9]);
    }
}
