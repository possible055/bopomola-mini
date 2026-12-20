#[cfg(test)]
use crate::tinylm::inference::prefix::prefix_kv_counter;
use crate::tinylm::load::TinyLm;
use crate::tinylm::BATCH;

/// Growable `f32` scratch buffer backed by `Vec<f32>` with fallible `try_reserve(cap)` and lazy
/// `resize(need, 0.0)` on first touch.
pub(in crate::tinylm) enum ScratchStorage {
    Heap(Vec<f32>),
}

impl ScratchStorage {
    #[inline]
    fn cap(&self) -> usize {
        match self {
            ScratchStorage::Heap(v) => v.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        match self {
            ScratchStorage::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            ScratchStorage::Heap(v) => v.as_mut_slice(),
        }
    }
}

pub(in crate::tinylm) struct ScratchBuf {
    pub(in crate::tinylm) storage: ScratchStorage,
    pub(in crate::tinylm) len: usize,
}

impl ScratchBuf {
    pub(in crate::tinylm) fn with_capacity(cap: Option<usize>) -> Self {
        let mut v = Vec::new();
        if let Some(n) = cap {
            let _ = v.try_reserve(n);
        }
        Self { storage: ScratchStorage::Heap(v), len: 0 }
    }

    fn grow_to(&mut self, need: usize) {
        let ScratchStorage::Heap(v) = &mut self.storage;
        if need > v.len() {
            v.resize(need, 0.0);
        }
    }

    #[inline]
    pub(in crate::tinylm) fn ensure_len(&mut self, need: usize) -> &mut [f32] {
        if need > self.storage.cap() {
            self.grow_to(need);
        }
        if self.len < need {
            self.len = need;
        }
        &mut self.storage.as_mut_slice()[..need]
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn resize(&mut self, new_len: usize, val: f32) {
        if new_len > self.storage.cap() {
            self.grow_to(new_len);
        }
        if new_len > self.len {
            self.storage.as_mut_slice()[self.len..new_len].fill(val);
        }
        self.len = new_len;
    }
}

impl std::ops::Deref for ScratchBuf {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        &self.storage.as_slice()[..self.len]
    }
}

impl std::ops::DerefMut for ScratchBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.storage.as_mut_slice()[..self.len]
    }
}

/// Reusable per-model inference working memory (`docs/spec/semantic-rerank.md` §2.4,
/// `docs/spec/privacy.md` §5.2).
///
/// Intentionally does NOT implement `Debug` (`docs/spec/c-abi.md` §7). Backed by demand-zeroed
/// `AnonBuf<f32>` on Unix (unmapping 100% on `Drop`) and lazy-resized `Vec<f32>` on non-Unix, grown
/// monotonically via `ensure_len` so pages beyond the historical high-water mark are never touched.
pub(in crate::tinylm) struct Scratch {
    pub(in crate::tinylm) x: ScratchBuf,
    pub(in crate::tinylm) ln: ScratchBuf,
    pub(in crate::tinylm) proj: ScratchBuf,
    pub(in crate::tinylm) rows: ScratchBuf,
    pub(in crate::tinylm) big: ScratchBuf,
    pub(in crate::tinylm) kv: ScratchBuf,
    /// docs/spec/prediction.md §3.3 step 8: the prediction row's prefix cache, made by `ll_pred_at` in the row's scratch only; `None` in the rerank
    /// jobs' scratch and in a temporary one.
    pub(in crate::tinylm) pred: Option<PredCache>,
}

/// docs/spec/prediction.md §3.3 step 8: the prefix the row's last call computed, kept for the next call. Its tokens (`f32::from_bits`), `len` of them;
/// per layer its K rows then its V rows (`ctx * d` each); the residual of every row after the last layer. `epoch`: the `TinyLm::pred_epoch` its text
/// belongs to (docs/spec/privacy.md §5.2).
pub(in crate::tinylm) struct PredCache {
    pub(in crate::tinylm) toks: ScratchBuf,
    pub(in crate::tinylm) kv: ScratchBuf,
    pub(in crate::tinylm) x: ScratchBuf,
    pub(in crate::tinylm) len: usize,
    pub(in crate::tinylm) epoch: u64,
}

impl PredCache {
    pub(in crate::tinylm) fn new(n_layers: usize, d: usize, ctx: usize, epoch: u64) -> Self {
        Self {
            toks: ScratchBuf::with_capacity(Some(ctx)),
            kv: ScratchBuf::with_capacity(
                n_layers.checked_mul(2).and_then(|n| n.checked_mul(ctx)).and_then(|n| n.checked_mul(d)),
            ),
            x: ScratchBuf::with_capacity(ctx.checked_mul(d)),
            len: 0,
            epoch,
        }
    }

    /// docs/spec/privacy.md §5.2: the kept prefix is no longer reused, and every token slot ever written (up to `ctx`) is overwritten with zeros (the
    /// K/V and residual rows stay until overwritten or reclaimed, like every other buffer's).
    pub(in crate::tinylm) fn forget(&mut self) {
        self.len = 0;
        let n = self.toks.len;
        if n > 0 {
            let toks = self.toks.ensure_len(n);
            toks.fill(0.0);
            // The zeros are written even when the buffer is freed right after (`Drop`).
            std::hint::black_box(toks);
        }
    }
}

/// docs/spec/privacy.md §5.2: every way the cache goes (`trim_memory`, `drop_on_return`, the model's release, an unwinding panic) zeroes its tokens
/// before the memory is given back.
impl Drop for PredCache {
    fn drop(&mut self) {
        self.forget();
        #[cfg(test)]
        prefix_kv_counter::PRED_DROPPED.with(|c| {
            let n = self.toks.len;
            let left = if n > 0 { self.toks.ensure_len(n).iter().filter(|t| t.to_bits() != 0).count() } else { 0 };
            c.set(Some((n, left)));
        });
    }
}

/// The row's cache in a scratch the caller made it in (`shared_prefix_ll` uses it only when `ll_pred_at` made it).
pub(in crate::tinylm) fn pc(p: &mut Option<PredCache>) -> &mut PredCache {
    p.as_mut().expect("prediction cache made by ll_pred_at")
}

/// docs/spec/privacy.md §5.2: the row's cache keeps only the text of the current epoch `now`; after a panic nothing in it is trusted.
fn sync_pred(g: &mut Option<Scratch>, now: u64) {
    if let Some(c) = g.as_mut().and_then(|s| s.pred.as_mut()) {
        if c.epoch != now || std::thread::panicking() {
            c.forget();
            c.epoch = now;
        }
    }
}

/// docs/spec/privacy.md §5.2: forget the row's cache now if the slot is free (a poisoned one too); when it is in use, its loan does it on return.
/// Whatever the cache's epoch: another clear may move the epoch on while this one holds the lock, and is then turned away.
/// A `trim_memory` that finds the slot held here arms `drop_on_return`; checked once unlocked, so it is not lost.
pub(in crate::tinylm) fn forget_pred_in(slot: &ScratchSlot, epoch: &std::sync::atomic::AtomicU64) {
    forget_pred_in_with_hook(slot, epoch, || {});
}

/// `forget_pred_in`, calling `held` while it holds the slot (a test trims there).
pub(in crate::tinylm) fn forget_pred_in_with_hook(
    slot: &ScratchSlot,
    epoch: &std::sync::atomic::AtomicU64,
    held: impl FnOnce(),
) {
    let mut g = match slot.cell.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(p)) => {
            let g = p.into_inner();
            slot.cell.clear_poison();
            g
        }
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    if let Some(c) = g.as_mut().and_then(|s| s.pred.as_mut()) {
        c.forget();
        c.epoch = epoch.load(std::sync::atomic::Ordering::SeqCst);
    }
    held();
    drop(g);
    if slot.drop_on_return.swap(false, std::sync::atomic::Ordering::SeqCst) {
        slot.drop_or_arm();
    }
}

pub(in crate::tinylm) fn mul_checked(a: usize, b: usize) -> usize {
    a.checked_mul(b).expect("tinylm scratch size overflow")
}

pub(in crate::tinylm) fn ensure_len(buf: &mut ScratchBuf, need: usize) -> &mut [f32] {
    buf.ensure_len(need)
}

impl Scratch {
    pub(in crate::tinylm) fn new(n_layers: usize, d: usize, ctx: usize, v: usize) -> Self {
        let max_rows = BATCH.checked_mul(ctx);
        let max_score_rows = ctx.checked_sub(1).and_then(|c| BATCH.checked_mul(c));
        let x_cap = max_rows.and_then(|r| r.checked_mul(d));
        let rows_cap = max_score_rows.and_then(|r| r.checked_mul(d));
        let big_hidden_cap = x_cap.and_then(|rd| rd.checked_mul(12));
        let big_logits_cap = max_score_rows.and_then(|r| r.checked_mul(v));
        let big_cap = big_hidden_cap.zip(big_logits_cap).map(|(a, b)| a.max(b));
        let kv_cap = n_layers
            .checked_mul(2)
            .and_then(|n| max_rows.and_then(|r| n.checked_mul(r)))
            .and_then(|nr| nr.checked_mul(d));
        Self {
            x: ScratchBuf::with_capacity(x_cap),
            ln: ScratchBuf::with_capacity(x_cap),
            proj: ScratchBuf::with_capacity(x_cap),
            rows: ScratchBuf::with_capacity(rows_cap),
            big: ScratchBuf::with_capacity(big_cap),
            kv: ScratchBuf::with_capacity(kv_cap),
            pred: None,
        }
    }
}

/// docs/spec/prediction.md §3.3 step 8: one rerank job counted in its model's `rerank_pending` from the moment it is made until it has run (`release`),
/// or until it is dropped unrun (replaced, discarded, or a panic unwinding it), so the prediction row gives the rerank the model first.
pub struct RerankPending {
    model: std::sync::Arc<TinyLm>,
    held: std::sync::atomic::AtomicBool,
}

impl RerankPending {
    pub fn new(model: &std::sync::Arc<TinyLm>) -> Self {
        model.rerank_pending.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self { model: model.clone(), held: std::sync::atomic::AtomicBool::new(true) }
    }

    /// The job has run: no longer counted. Once; later calls and the drop do nothing.
    pub fn release(&self) {
        if self.held.swap(false, std::sync::atomic::Ordering::SeqCst) {
            self.model.rerank_pending.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

impl Drop for RerankPending {
    fn drop(&mut self) {
        self.release();
    }
}

/// One reusable model-owned scratch and its trim flag (SEC-3A-01): the rerank jobs' `TinyLm::scratch` and the prediction row's `TinyLm::pred_scratch`
/// (docs/spec/prediction.md §3.3 step 8). Derefs to the mutex, so the lock calls read as on a plain `Mutex<Option<Scratch>>`.
pub(in crate::tinylm) struct ScratchSlot {
    pub(in crate::tinylm) cell: std::sync::Mutex<Option<Scratch>>,
    /// SEC-3A-01: set by `trim_memory()` before `try_lock()` so an in-flight `ScratchLoan` drops
    /// the scratch on return if `trim_memory()` observed `WouldBlock`.
    pub(in crate::tinylm) drop_on_return: std::sync::atomic::AtomicBool,
}

impl ScratchSlot {
    pub(in crate::tinylm) fn new() -> Self {
        Self { cell: std::sync::Mutex::new(None), drop_on_return: std::sync::atomic::AtomicBool::new(false) }
    }

    /// SEC-3A-01: drop the scratch now when idle, else arm `drop_on_return` for the loan that holds it.
    pub(in crate::tinylm) fn drop_or_arm(&self) {
        self.drop_on_return.store(true, std::sync::atomic::Ordering::SeqCst);
        match self.cell.try_lock() {
            Ok(mut g) => {
                *g = None;
                self.drop_on_return.store(false, std::sync::atomic::Ordering::SeqCst);
            }
            Err(std::sync::TryLockError::Poisoned(p)) => {
                let mut g = p.into_inner();
                *g = None;
                self.cell.clear_poison();
                self.drop_on_return.store(false, std::sync::atomic::Ordering::SeqCst);
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn has(&self) -> bool {
        match self.cell.try_lock() {
            Ok(g) => g.is_some(),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().is_some(),
            Err(std::sync::TryLockError::WouldBlock) => true,
        }
    }
}

impl std::ops::Deref for ScratchSlot {
    type Target = std::sync::Mutex<Option<Scratch>>;
    fn deref(&self) -> &Self::Target {
        &self.cell
    }
}

#[allow(clippy::large_enum_variant)] // stack-allocated guard holding either mutex lock or fallback scratch
pub(in crate::tinylm) enum ScratchLoan<'a> {
    Locked {
        slot: &'a ScratchSlot,
        guard: Option<std::sync::MutexGuard<'a, Option<Scratch>>>,
        /// The row's loan (`ll_pred_at`): `TinyLm::pred_epoch`, so the loan forgets the cache on return when the epoch moved while it was out.
        pred_epoch: Option<&'a std::sync::atomic::AtomicU64>,
    },
    Temp(Scratch),
}

impl ScratchLoan<'_> {
    pub(in crate::tinylm) fn as_mut(&mut self) -> &mut Scratch {
        match self {
            ScratchLoan::Locked { guard, .. } => {
                guard.as_mut().and_then(|g| g.as_mut()).expect("tinylm scratch initialized on lock")
            }
            ScratchLoan::Temp(s) => s,
        }
    }
}

impl Drop for ScratchLoan<'_> {
    fn drop(&mut self) {
        // SEC-3A-01: unwind-safe (zero unwrap/expect). If `trim_memory()` raced while we held the
        // lock, drop the scratch before unlocking; then recheck after unlocking with SeqCst so a
        // `trim_memory()` arriving between the first check and unlock cannot lose its trim.
        if let ScratchLoan::Locked { slot, guard, pred_epoch } = self {
            if let Some(mut g) = guard.take() {
                if slot.drop_on_return.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    *g = None;
                    drop(g);
                    return;
                }
                // docs/spec/privacy.md §5.2, the same pattern: an engine cleared its left text while the row held the scratch (or the call is
                // unwinding): forget the cache before unlocking, and recheck after unlocking.
                let seen = pred_epoch.map(|at| {
                    let now = at.load(std::sync::atomic::Ordering::SeqCst);
                    sync_pred(&mut g, now);
                    now
                });
                drop(g);
                if let (Some(at), Some(seen)) = (*pred_epoch, seen) {
                    if at.load(std::sync::atomic::Ordering::SeqCst) != seen {
                        forget_pred_in(slot, at);
                    }
                }
                if slot.drop_on_return.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    slot.drop_or_arm();
                }
            }
        }
    }
}

/// Growable `u8` scratch buffer for streaming read-only Q8 model weights (`SEC-3B-05`).
pub(in crate::tinylm) struct ScratchBufU8 {
    buf: Vec<u8>,
}

impl ScratchBufU8 {
    fn with_capacity(cap: Option<usize>) -> Self {
        let mut buf = Vec::new();
        if let Some(n) = cap {
            let _ = buf.try_reserve(n);
        }
        Self { buf }
    }

    #[inline]
    pub(in crate::tinylm) fn ensure_len(&mut self, need: usize) -> &mut [u8] {
        if need > self.buf.len() {
            self.buf.resize(need, 0);
        }
        &mut self.buf[..need]
    }
}

/// Reusable per-model weight streaming working memory (`docs/spec/privacy.md` §5.2, `SEC-3B-01`, `SEC-3B-05`).
pub(in crate::tinylm) struct WeightScratch {
    pub(in crate::tinylm) q_buf: ScratchBufU8,
}

impl WeightScratch {
    pub(in crate::tinylm) fn new(d: usize) -> Self {
        let mat_elems = d.checked_mul(d).and_then(|dd| dd.checked_mul(4));
        Self { q_buf: ScratchBufU8::with_capacity(mat_elems) }
    }
}

/// Reusable model-owned weight streaming scratch and its trim flag (`SEC-3B-05`).
/// Mirrors `ScratchSlot`: non-blocking `try_lock`, unwind-safe `drop_on_return`, and `Poisoned` reset.
pub(in crate::tinylm) struct WeightScratchSlot {
    pub(in crate::tinylm) cell: std::sync::Mutex<Option<WeightScratch>>,
    drop_on_return: std::sync::atomic::AtomicBool,
}

impl WeightScratchSlot {
    pub(in crate::tinylm) fn new() -> Self {
        Self { cell: std::sync::Mutex::new(None), drop_on_return: std::sync::atomic::AtomicBool::new(false) }
    }

    pub(in crate::tinylm) fn drop_or_arm(&self) {
        self.drop_on_return.store(true, std::sync::atomic::Ordering::SeqCst);
        match self.cell.try_lock() {
            Ok(mut g) => {
                *g = None;
                self.drop_on_return.store(false, std::sync::atomic::Ordering::SeqCst);
            }
            Err(std::sync::TryLockError::Poisoned(p)) => {
                let mut g = p.into_inner();
                *g = None;
                self.cell.clear_poison();
                self.drop_on_return.store(false, std::sync::atomic::Ordering::SeqCst);
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn has(&self) -> bool {
        match self.cell.try_lock() {
            Ok(g) => g.is_some(),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().is_some(),
            Err(std::sync::TryLockError::WouldBlock) => true,
        }
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn poison_for_test(&self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = self.cell.lock().unwrap();
            *g = Some(WeightScratch::new(64));
            panic!("synthetic weight_scratch poison");
        }));
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn is_poisoned_for_test(&self) -> bool {
        self.cell.is_poisoned()
    }
}

pub(in crate::tinylm) enum WeightScratchLoan<'a> {
    Locked { slot: &'a WeightScratchSlot, guard: Option<std::sync::MutexGuard<'a, Option<WeightScratch>>> },
    Temp(WeightScratch),
}

impl WeightScratchLoan<'_> {
    pub(in crate::tinylm) fn as_mut(&mut self) -> &mut WeightScratch {
        match self {
            WeightScratchLoan::Locked { guard, .. } => {
                guard.as_mut().and_then(|g| g.as_mut()).expect("tinylm weight scratch initialized on lock")
            }
            WeightScratchLoan::Temp(s) => s,
        }
    }
}

impl Drop for WeightScratchLoan<'_> {
    fn drop(&mut self) {
        if let WeightScratchLoan::Locked { slot, guard } = self {
            if let Some(mut g) = guard.take() {
                if slot.drop_on_return.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    *g = None;
                    drop(g);
                    return;
                }
                drop(g);
                if slot.drop_on_return.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    slot.drop_or_arm();
                }
            }
        }
    }
}
