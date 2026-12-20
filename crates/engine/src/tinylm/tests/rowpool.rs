use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use crate::tinylm::compute::kernel::{gemm_kernel, gemm_q8, restore_rows, selected_kernel, Kernel};
use crate::tinylm::rowpool::{self, test_hooks, test_hooks::CallInject, Pool};

/// The bits left in `c`'s guard bands; any other value there means a write outside `c`.
const GUARD: u32 = 0x7fa5_5a5a;

/// The test framework has no timeout: a hung pool test aborts the test binary after `secs` instead of running into the CI job's limit.
struct Watchdog(Arc<AtomicBool>);
impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}
fn watchdog(what: &'static str, secs: u64) -> Watchdog {
    let done = Arc::new(AtomicBool::new(false));
    let d = Arc::clone(&done);
    std::thread::spawn(move || {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(secs) {
            if d.load(Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // a test that ended during the last sleep is not a hang
        if d.load(Relaxed) {
            return;
        }
        eprintln!("rowpool test {what}: no end after {secs} s, aborting");
        std::process::abort();
    });
    Watchdog(done)
}

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state >> 33
}
fn rnd(state: &mut u64, s: f32) -> f32 {
    ((lcg(state) >> 7) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * s
}

/// a (m x k), int8 b (k x n) with its k scales, and c0 (m x n, the bias rows), from a fixed seed.
struct Mats {
    a: Vec<f32>,
    bq: Vec<u8>,
    sc: Vec<f32>,
    c0: Vec<f32>,
    dims: (usize, usize, usize),
}
fn mats((m, k, n): (usize, usize, usize), seed: u64) -> Mats {
    let mut st = seed;
    Mats {
        a: (0..m * k).map(|_| rnd(&mut st, 1.0)).collect(),
        bq: (0..k * n).map(|_| (rnd(&mut st, 128.0) as i32).clamp(-128, 127) as i8 as u8).collect(),
        sc: (0..k).map(|_| rnd(&mut st, 0.01).abs() + 1e-4).collect(),
        c0: (0..m * n).map(|_| rnd(&mut st, 0.5)).collect(),
        dims: (m, k, n),
    }
}

fn bits(c: &[f32]) -> Vec<u32> {
    c.iter().map(|x| x.to_bits()).collect()
}

/// The single-thread product.
fn one(x: &Mats) -> Vec<u32> {
    let mut c = x.c0.clone();
    assert!(gemm_q8(selected_kernel(), &x.a, &x.bq, &x.sc, &mut c, x.dims, false));
    bits(&c)
}

/// The split product on unguarded copies.
fn split(pool: &Pool, x: &Mats) -> Vec<u32> {
    let mut c = x.c0.clone();
    assert!(pool.gemm_q8(selected_kernel(), &x.a, &x.bq, &x.sc, &mut c, x.dims));
    bits(&c)
}

/// The split product with every input in the middle of a larger buffer: a and the scales between NaN (a read outside them puts a NaN
/// in c), b between -128 bytes, c between the guard pattern (checked unchanged).
fn split_guarded(pool: &Pool, x: &Mats, pad: usize) -> Vec<u32> {
    let ga = [vec![f32::NAN; pad], x.a.clone(), vec![f32::NAN; pad]].concat();
    let gq = [vec![0x80u8; pad], x.bq.clone(), vec![0x80u8; pad]].concat();
    let gs = [vec![f32::NAN; pad], x.sc.clone(), vec![f32::NAN; pad]].concat();
    let g = f32::from_bits(GUARD);
    let mut gc = [vec![g; pad], x.c0.clone(), vec![g; pad]].concat();
    let n = x.c0.len();
    assert!(pool.gemm_q8(
        selected_kernel(),
        &ga[pad..pad + x.a.len()],
        &gq[pad..pad + x.bq.len()],
        &gs[pad..pad + x.sc.len()],
        &mut gc[pad..pad + n],
        x.dims
    ));
    assert!(
        gc[..pad].iter().chain(&gc[pad + n..]).all(|v| v.to_bits() == GUARD),
        "a segment wrote outside c, dims {:?}",
        x.dims
    );
    let out = &gc[pad..pad + n];
    assert!(out.iter().all(|v| !v.is_nan()), "a segment read outside a or the scales, dims {:?}", x.dims);
    bits(out)
}

/// The four shapes of the shipped model's not-transposed products (qkv, proj, fc1, fc2), (k, n).
const SHIPPED: [(usize, usize); 4] = [(512, 1536), (512, 512), (512, 2048), (2048, 512)];

/// Bit for bit the single-thread product: m = 1, 15 (below the split), 16, 17, 31 and 263 (not multiples of 4), 72, 264 (the longest
/// left context's rows) and 1,003, on the four shipped shapes, with guard bands. A debug build (slow scalar arithmetic) runs every m on
/// proj and m = 16, 17 on the three larger shapes; a release build runs every m on every shape. Both builds run on CI.
#[test]
fn the_split_product_is_the_single_thread_product_bit_for_bit() {
    let _w = watchdog("bit for bit", 600);
    let pool = rowpool::test_pool();
    let ms = [1usize, 15, 16, 17, 31, 72, 263, 264, 1003];
    let mut cases = 0;
    for (s, &(k, n)) in SHIPPED.iter().enumerate() {
        for &m in &ms {
            if cfg!(debug_assertions) && (k, n) != (512, 512) && m != 16 && m != 17 {
                continue;
            }
            let x = mats((m, k, n), 0x5eed ^ ((s as u64) << 32) ^ m as u64);
            assert!(split_guarded(&pool, &x, 64 + m % 16) == one(&x), "split vs one thread, m={m} k={k} n={n}");
            cases += 1;
        }
    }
    println!("rowpool bit for bit: {cases} products, kernel {:?}", selected_kernel());
}

/// The restored-f32 view agrees too: the split product on int8 b equals the single-thread product on the f32 b it restores to.
#[test]
fn the_split_product_matches_the_restored_f32_product() {
    let _w = watchdog("restored f32", 120);
    let pool = rowpool::test_pool();
    let x = mats((40, 64, 48), 7);
    let mut bx = vec![0f32; 64 * 48];
    restore_rows(&x.bq, &x.sc, 48, &mut bx);
    let mut want = x.c0.clone();
    assert!(gemm_kernel(Kernel::Scalar, &x.a, &bx, &mut want, x.dims, false));
    // the scalar kernel defines the bits every kernel gives (kernels_agree_bit_for_bit)
    assert!(split(&pool, &x) == bits(&want));
}

/// 1,000 products in a row on one pool, then two calling threads at once with hundreds each: every result bit for bit, no deadlock.
#[test]
fn the_pool_holds_under_sequential_and_concurrent_load() {
    let _w = watchdog("stress", 300);
    let pool: &'static Pool = Box::leak(Box::new(rowpool::test_pool()));
    let sets: Vec<(Mats, Vec<u32>)> = (0..8u64)
        .map(|i| mats((16 + 3 * i as usize, 64, 48), 100 + i))
        .map(|x| {
            let w = one(&x);
            (x, w)
        })
        .collect();
    for i in 0..1000 {
        let (x, want) = &sets[i % sets.len()];
        assert!(split(pool, x) == *want, "sequential call {i}");
    }
    let sets = Arc::new(sets);
    let start = Arc::new(Barrier::new(2));
    let hs: Vec<_> = (0..2)
        .map(|t| {
            let (sets, start) = (Arc::clone(&sets), Arc::clone(&start));
            std::thread::spawn(move || {
                start.wait();
                for i in 0..400 {
                    let (x, want) = &sets[(i * 3 + t) % sets.len()];
                    assert!(split(pool, x) == *want, "thread {t} call {i}");
                }
            })
        })
        .collect();
    for h in hs {
        h.join().expect("a calling thread failed");
    }
}

/// I1 (design §9): the caller's own segment panics at once while every worker segment waits 50 ms before computing. The call must not
/// unwind before the three worker segments have finished, and nothing may write `c` after it has: a late-write sentinel fills `c`
/// after the unwind and checks it 60 ms later.
#[cfg(panic = "unwind")]
#[test]
fn a_panicking_caller_waits_for_every_worker_segment() {
    let _w = watchdog("I1", 120);
    let pool = rowpool::test_pool();
    let x = mats((64, 64, 48), 11);
    let mut c = x.c0.clone();
    test_hooks::set(CallInject { caller_panic: true, job_before: [50; 3], ..CallInject::default() });
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.gemm_q8(selected_kernel(), &x.a, &x.bq, &x.sc, &mut c, x.dims)
    }));
    test_hooks::set(CallInject::default());
    assert!(r.is_err(), "the caller's panic comes back");
    assert_eq!(test_hooks::last_written(), Some(3), "every worker segment had finished when the call unwound");
    let pattern = f32::from_bits(GUARD);
    c.fill(pattern);
    std::thread::sleep(Duration::from_millis(60));
    assert!(c.iter().all(|v| v.to_bits() == GUARD), "a worker wrote c after the call had returned");
    // and the pool still works
    assert!(split(&pool, &x) == one(&x));
}

/// The same with the workers delayed after computing (before they count their job): the call still returns only after all three.
#[cfg(panic = "unwind")]
#[test]
fn a_worker_slow_to_report_is_waited_for() {
    let _w = watchdog("slow report", 120);
    let pool = rowpool::test_pool();
    let x = mats((48, 64, 48), 12);
    test_hooks::set(CallInject { job_after: [30, 10, 50], caller_before_wait: 5, ..CallInject::default() });
    let got = split(&pool, &x);
    test_hooks::set(CallInject::default());
    assert_eq!(test_hooks::last_written(), Some(3));
    assert!(got == one(&x));
}

/// A worker segment's panic makes the call panic (after every segment finished), with a fixed message and no content of the payload.
#[cfg(panic = "unwind")]
#[test]
fn a_worker_panic_comes_back_as_the_callers_panic() {
    let _w = watchdog("worker panic", 120);
    let pool = rowpool::test_pool();
    let x = mats((32, 64, 48), 13);
    test_hooks::set(CallInject { job_panic: 0b010, job_before: [20, 0, 20], ..CallInject::default() });
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(&pool, &x)));
    test_hooks::set(CallInject::default());
    let payload = r.expect_err("a worker's panic comes back");
    let msg = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("");
    assert_eq!(msg, "rowpool: a worker segment panicked");
    assert_eq!(test_hooks::last_written(), Some(2), "the two other segments finished before the call came back");
}

/// More panicking segments than there are workers, call after call: no worker dies, the pool still finishes work.
#[cfg(panic = "unwind")]
#[test]
fn workers_survive_repeated_panics() {
    let _w = watchdog("repeated panics", 120);
    let pool = rowpool::test_pool();
    let x = mats((20, 64, 48), 14);
    test_hooks::set(CallInject { job_panic: 0b111, ..CallInject::default() });
    for i in 0..5 {
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(&pool, &x))).is_err(), "call {i}");
    }
    test_hooks::set(CallInject::default());
    for _ in 0..20 {
        assert!(split(&pool, &x) == one(&x));
    }
}

/// Two callers on one pool, only one of them injecting panics: the other's results are all bit for bit, every call of the first fails.
#[cfg(panic = "unwind")]
#[test]
fn a_panic_touches_only_its_own_call() {
    let _w = watchdog("isolation", 300);
    let pool: &'static Pool = Box::leak(Box::new(rowpool::test_pool()));
    let x = Arc::new(mats((36, 64, 48), 15));
    let want = Arc::new(one(&x));
    let start = Arc::new(Barrier::new(2));
    let bad = {
        let (x, start) = (Arc::clone(&x), Arc::clone(&start));
        std::thread::spawn(move || {
            test_hooks::set(CallInject { job_panic: 0b001, job_before: [1, 0, 0], ..CallInject::default() });
            start.wait();
            (0..150)
                .filter(|_| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(pool, &x))).is_err())
                .count()
        })
    };
    let good = {
        let (x, want, start) = (Arc::clone(&x), Arc::clone(&want), Arc::clone(&start));
        std::thread::spawn(move || {
            start.wait();
            (0..150).filter(|_| split(pool, &x) == *want).count()
        })
    };
    assert_eq!(bad.join().expect("panicking caller"), 150, "every injected call failed");
    assert_eq!(good.join().expect("clean caller"), 150, "every clean call was bit for bit");
}

/// Two callers, fixed-seed random pauses at every injection point and a panic in about one call in five (a worker's or the caller's):
/// hundreds of rounds, every call that did not inject a panic bit for bit, none hangs (the watchdog).
#[cfg(panic = "unwind")]
#[test]
fn interleaved_calls_with_random_pauses_and_panics() {
    let _w = watchdog("interleave", 300);
    let pool: &'static Pool = Box::leak(Box::new(rowpool::test_pool()));
    let x = Arc::new(mats((28, 64, 48), 16));
    let want = Arc::new(one(&x));
    let hs: Vec<_> = (0..2u64)
        .map(|t| {
            let (x, want) = (Arc::clone(&x), Arc::clone(&want));
            std::thread::spawn(move || {
                let mut st = 0xC0FFEE ^ t;
                let (mut ok, mut failed) = (0, 0);
                for _ in 0..250 {
                    let mut inj = CallInject::default();
                    for j in 0..3 {
                        inj.job_before[j] = lcg(&mut st) % 3;
                        inj.job_after[j] = lcg(&mut st) % 3;
                    }
                    inj.caller_after_push = lcg(&mut st) % 3;
                    inj.caller_before_wait = lcg(&mut st) % 2;
                    let roll = lcg(&mut st) % 10;
                    if roll == 0 {
                        inj.caller_panic = true;
                    } else if roll == 1 {
                        inj.job_panic = 1 << (lcg(&mut st) % 3);
                    }
                    let panics = inj.caller_panic || inj.job_panic != 0;
                    test_hooks::set(inj);
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| split(pool, &x)));
                    match (panics, r) {
                        (false, Ok(got)) => {
                            assert!(got == *want, "thread {t}: a clean call differs");
                            ok += 1;
                        }
                        (true, Err(_)) => failed += 1,
                        (p, r) => panic!("thread {t}: injected panic {p}, call ok {}", r.is_ok()),
                    }
                }
                test_hooks::set(CallInject::default());
                (ok, failed)
            })
        })
        .collect();
    for h in hs {
        let (ok, failed) = h.join().expect("an interleaving thread failed");
        assert!(ok > 150 && failed > 10, "the mix ran: {ok} clean, {failed} injected");
    }
}

/// A pool whose workers cannot be started is `None` (not a panic, not a half-built pool). Only `build` with a failing spawn: the
/// process's pool and its counter are not touched (the engine-level case runs in a child process, in `ffi`).
#[test]
fn a_pool_that_cannot_start_is_none() {
    assert!(rowpool::failing_build().is_none());
}

/// Below 16 rows, and outside any scope, nothing goes to a pool.
#[test]
fn small_products_and_no_scope_stay_on_the_calling_thread() {
    let _w = watchdog("small", 60);
    let pool = rowpool::test_pool();
    let x = mats((15, 64, 48), 17);
    test_hooks::set(CallInject { job_panic: 0b111, ..CallInject::default() });
    // 15 rows never reach a worker, so the injected worker panics never fire
    assert!(split(&pool, &x) == one(&x));
    test_hooks::set(CallInject::default());
    assert!(rowpool::scope(None, rowpool::current).is_none());
}
