use crate::tinylm::compute::kernel::{Kernel, selected_kernel};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static USERS: AtomicUsize = AtomicUsize::new(0);

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn acquire() {
    USERS.fetch_add(1, Ordering::Relaxed);
}

pub fn release() {
    let prev = USERS.fetch_sub(1, Ordering::Relaxed);
    debug_assert!(prev > 0, "debug trace release without matching acquire");
}

#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed) || USERS.load(Ordering::Relaxed) != 0
}

pub fn selected_kernel_name() -> &'static str {
    match selected_kernel() {
        Kernel::Scalar => "scalar",
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => "avx2",
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => "avx512",
    }
}

#[derive(Clone, Debug, Default)]
pub struct TinyLmTraceStats {
    pub path: &'static str,
    pub kernel: &'static str,
    pub forward_calls: u32,
    pub n_cands: usize,
    pub n_groups: usize,
    pub prefix_rows: usize,
    pub suffix_rows: usize,
    pub cached_prefix_hit_rows: usize,
    pub saved_prefix_rows: usize,
    pub logits_rows: usize,
    pub emb_us: u64,
    pub pass1_us: u64,
    pub pass2_us: u64,
    pub pass3_logits_us: u64,
    pub linear_gemm_us: u64,
    pub linear_gemm_calls: u32,
    pub dual_linear_calls: u32,
    pub dual_logits_calls: u32,
    pub linear_q8_read_us: u64,
    pub linear_q8_read_bytes: u64,
    pub attn_us: u64,
    pub layernorm_us: u64,
    pub gelu_us: u64,
    pub logits_gemm_us: u64,
    pub logits_q8_read_us: u64,
    pub logits_q8_read_bytes: u64,
    pub softmax_us: u64,
}

thread_local! {
    static ACTIVE: RefCell<Option<TinyLmTraceStats>> = const { RefCell::new(None) };
}

pub fn scope<R>(f: impl FnOnce() -> R) -> (R, Option<TinyLmTraceStats>) {
    if !is_enabled() {
        return (f(), None);
    }
    struct Guard(Option<TinyLmTraceStats>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let prev = self.0.take();
            ACTIVE.with(|c| {
                *c.borrow_mut() = prev;
            });
        }
    }
    let init = TinyLmTraceStats { path: "none", kernel: selected_kernel_name(), ..Default::default() };
    let prev = ACTIVE.with(|c| c.borrow_mut().replace(init));
    let mut guard = Guard(prev);
    let res = f();
    let stats = ACTIVE.with(|c| c.borrow_mut().take());
    let prev = guard.0.take();
    ACTIVE.with(|c| {
        *c.borrow_mut() = prev;
    });
    std::mem::forget(guard);
    (res, stats)
}

#[inline]
pub(in crate::tinylm) fn record(f: impl FnOnce(&mut TinyLmTraceStats)) {
    if !is_enabled() {
        return;
    }
    ACTIVE.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            f(s);
        }
    });
}

#[inline]
pub(in crate::tinylm) fn start() -> Option<Instant> {
    is_enabled().then(Instant::now)
}

#[inline]
pub(in crate::tinylm) fn elapsed_us(t: Option<Instant>) -> u64 {
    t.map_or(0, |t0| t0.elapsed().as_micros() as u64)
}
