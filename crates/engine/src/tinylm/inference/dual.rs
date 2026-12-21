use super::scratch::{mul_checked, ScratchBuf, Q8_TILE_ROWS};
use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::{gemm_strided_kernel, restore_rows, selected_kernel};
use crate::tinylm::compute::onednn::OneDnn;
use crate::tinylm::{RerankThreads, TinyLm, TinyLmError};
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::sync::{Mutex, MutexGuard, TryLockError};

pub(super) const MIN_ROWS: usize = 8;

pub(in crate::tinylm) enum Worker {
    Single,
    Dual(Mutex<ThreadPool>),
    Unavailable,
}

impl TinyLm {
    pub fn set_rerank_threads(&mut self, threads: RerankThreads) {
        self.worker = match threads {
            RerankThreads::Single => Worker::Single,
            RerankThreads::Dual => {
                match ThreadPoolBuilder::new().num_threads(1).thread_name(|_| "rerank-2t".into()).build() {
                    Ok(pool) => Worker::Dual(Mutex::new(pool)),
                    Err(_) => Worker::Unavailable,
                }
            }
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

pub(super) struct Dual<'a> {
    pool: MutexGuard<'a, ThreadPool>,
    right: &'a mut ScratchBuf,
}

struct Panel<'a> {
    start: usize,
    width: usize,
    tile: &'a mut [f32],
    out: &'a mut [f32],
    offset: usize,
    stride: usize,
}

impl Panel<'_> {
    #[allow(clippy::too_many_arguments)]
    fn multiply(
        &mut self,
        od: Option<&OneDnn>,
        a: &[f32],
        a_off: usize,
        k: usize,
        col: usize,
        dims: (usize, usize, usize),
        transpose: bool,
    ) {
        let tile = &self.tile[..dims.1 * dims.2];
        let off = self.offset + col;
        if let Some(od) = od {
            od.sgemm_strided(a, a_off, k, tile, self.out, off, self.stride, dims, transpose);
        } else {
            let ran =
                gemm_strided_kernel(selected_kernel(), a, a_off, k, tile, self.out, off, self.stride, dims, transpose);
            assert!(ran, "the selected kernel is one this CPU has");
        }
    }
}

fn join(
    pool: &ThreadPool,
    left: impl FnOnce() -> Result<(), TinyLmError>,
    right: impl FnOnce() -> Result<(), TinyLmError> + Send,
) -> Result<(), TinyLmError> {
    cancel::check()?;
    let right = cancel::inherit(right);
    let mut result = Ok(());
    pool.in_place_scope(|scope| {
        scope.spawn(|_| result = right());
        left()
    })?;
    result?;
    cancel::check()
}

impl<'a> Dual<'a> {
    pub(super) fn borrow(worker: &'a Worker, right: &'a mut ScratchBuf, rows: usize) -> Option<Self> {
        let Worker::Dual(pool) = worker else { return None };
        if rows < MIN_ROWS {
            return None;
        }
        let pool = match pool.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::WouldBlock) => return None,
            Err(TryLockError::Poisoned(err)) => {
                pool.clear_poison();
                err.into_inner()
            }
        };
        Some(Self { pool, right })
    }

    pub(super) fn rows(
        &self,
        a: &[f32],
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
        compute: impl Fn(&[f32], &mut [f32], usize) -> Result<(), TinyLmError> + Sync,
    ) -> Result<(), TinyLmError> {
        // Keep complete four-row activation groups together in the packed INT8 kernels.
        let mid = (m / 4).div_ceil(2) * 4;
        let (al, ar) = a.split_at(mid * k);
        let (cl, cr) = c.split_at_mut(mid * n);
        join(&self.pool, || compute(al, cl, mid), || compute(ar, cr, m - mid))
    }

    fn split(
        &mut self,
        c: &mut [f32],
        stride: usize,
        offset: usize,
        widths: (usize, usize),
        tile: &mut [f32],
        compute: impl Fn(Panel<'_>) -> Result<(), TinyLmError> + Sync,
    ) -> Result<(), TinyLmError> {
        let (left, right) = widths;
        let begin = offset + left;
        let temp = self.right.ensure_len(mul_checked(c.len() / stride, right));
        // Products accumulate into the existing bias. Keep the two mutable outputs disjoint.
        for (row, dst) in c.chunks_exact(stride).zip(temp.chunks_exact_mut(right)) {
            dst.copy_from_slice(&row[begin..begin + right]);
        }
        let (lt, rt) = tile.split_at_mut(tile.len() / 2);
        join(
            &self.pool,
            || compute(Panel { start: 0, width: left, tile: lt, out: c, offset, stride }),
            || compute(Panel { start: left, width: right, tile: rt, out: temp, offset: 0, stride: right }),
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
        a: &[f32],
        q: &[u8],
        scales: &[f32],
        c: &mut [f32],
        tile: &mut ScratchBuf,
        (m, k, n): (usize, usize, usize),
    ) -> Result<(), TinyLmError> {
        let half = n / 2;
        let tile = tile.ensure_len(mul_checked(Q8_TILE_ROWS.min(k), n));
        self.split(c, n, 0, (half, half), tile, |mut p| {
            for off in (0..k).step_by(Q8_TILE_ROWS) {
                cancel::check()?;
                let rows = (k - off).min(Q8_TILE_ROWS);
                for (i, row) in p.tile[..rows * half].chunks_exact_mut(half).enumerate() {
                    let start = (off + i) * n + p.start;
                    restore_rows(&q[start..start + half], &scales[off + i..off + i + 1], half, row);
                }
                p.multiply(od, a, off, k, 0, (m, rows, half), false);
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn logits(
        &mut self,
        od: Option<&OneDnn>,
        a: &[f32],
        q: &[u8],
        scales: &[f32],
        c: &mut [f32],
        tile: &mut ScratchBuf,
        (m, k, n): (usize, usize, usize),
        chunk: usize,
    ) -> Result<(), TinyLmError> {
        let len = scales.len();
        let left = len / (2 * Q8_TILE_ROWS) * Q8_TILE_ROWS;
        let tile = tile.ensure_len(mul_checked(2 * Q8_TILE_ROWS, k));
        self.split(c, n, chunk, (left, len - left), tile, |mut p| {
            for off in (0..p.width).step_by(Q8_TILE_ROWS) {
                cancel::check()?;
                let rows = (p.width - off).min(Q8_TILE_ROWS);
                let start = p.start + off;
                let end = start + rows;
                restore_rows(&q[start * k..end * k], &scales[start..end], k, &mut p.tile[..rows * k]);
                p.multiply(od, a, 0, k, off, (m, k, rows), true);
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    #[test]
    fn helper_is_exclusive_and_observes_the_callers_cancellation() {
        let worker = Worker::Dual(Mutex::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap()));
        let mut buf = ScratchBuf::with_capacity(None);
        assert!(Dual::borrow(&worker, &mut buf, 7).is_none());
        let dual = Dual::borrow(&worker, &mut buf, 8).unwrap();
        assert!(Dual::borrow(&worker, &mut ScratchBuf::with_capacity(None), 9).is_none());
        let live = Arc::new(AtomicU64::new(1));
        let caller = std::thread::current().id();
        let result = cancel::scope(live.clone(), 1, || {
            join(
                &dual.pool,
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
