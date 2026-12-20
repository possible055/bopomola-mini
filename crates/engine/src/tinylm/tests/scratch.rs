use std::path::Path;

use super::fixtures::{as_pairs, bits, random_file, random_file_dims, test_items, Store};
use crate::tinylm::inference::prefix::prefix_kv_counter;
use crate::tinylm::inference::{
    forget_pred_in, forget_pred_in_with_hook, ScratchBuf, ScratchLoan, ScratchStorage, WeightScratchLoan,
};
use crate::tinylm::{Backend, TinyLm};

/// Mode A streaming (`SEC-3B-05`): 6 threads scoring through one Q8 model concurrently while
/// another thread calls `trim_memory()` as fast as it can; every result stays bit-exact.
#[test]
fn mode_a_concurrent_threads_and_trim_stress() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let m = TinyLm::parse(&random_file(true)).unwrap();
    let items = test_items();
    let pairs = as_pairs(&items);
    let want = bits(&m.ll_many(&pairs).unwrap());
    let stop = AtomicBool::new(false);
    let trims = std::thread::scope(|sc| {
        let trimmer = sc.spawn(|| {
            let mut n = 0usize;
            while !stop.load(Ordering::Relaxed) {
                m.trim_memory();
                n += 1;
                std::thread::yield_now();
            }
            n
        });
        let workers: Vec<_> = (0..6)
            .map(|_| {
                sc.spawn(|| {
                    for _ in 0..15 {
                        assert_eq!(bits(&m.ll_many(&pairs).unwrap()), want);
                    }
                })
            })
            .collect();
        let ok = workers.into_iter().all(|w| w.join().is_ok());
        stop.store(true, Ordering::Relaxed);
        let n = trimmer.join().unwrap();
        assert!(ok, "a worker saw other scores");
        n
    });
    assert!(trims > 0);
    m.trim_memory();
    assert!(!m.has_scratch());
    assert!(!m.has_weight_scratch());
    assert_eq!(bits(&m.ll_many(&pairs).unwrap()), want);
}

/// TLM-SCRATCH-1 (a): reusing one model's `Scratch` across long -> short -> long calls,
/// interleaving prefix-KV (`rerank_ll_with`) and `ll_batch` (`ll_many_with`), and exceeding
/// the pre-reserved `BATCH * ctx` / `BATCH * (ctx - 1)` row cap produces bit-identical LLs
/// to a fresh model on every call.
#[test]
fn scratch_reuse_bit_for_bit_across_shapes_and_over_capacity() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };

    let check = |label: &str, bytes: &[u8], be: Backend, expect_prefix_kv: bool| {
        let m = TinyLm::parse(bytes).unwrap();
        let k_long = word(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let k_short = word(&[12, 13, 14, 15, 16, 17, 18, 19]);

        let c1 = word(&[20]);
        let c1b = word(&[41]);
        let c2 = word(&[21, 22]);
        let c3 = word(&[23, 24, 25]);
        let c4 = word(&[26, 27, 28, 29]);
        let c5 = word(&[30, 31, 32, 33, 34]);
        let c5b = word(&[42, 43, 44, 45, 46]);
        let c6 = word(&[35, 36, 37, 38, 39, 40]);

        // 1. Long multi-group prefix-KV call on ctx = 16:
        //    c1/c1b/c2/c3 share 12-char k_long (pre_len = 13, 4 members -> saved = 39),
        //    c5/c5b share 10-char truncated k_long (pre_len = 11, 2 members -> saved = 11),
        //    c4/c6 form two more groups -> total saved = 50 >= MIN_SAVED_PREFIX_ROWS (32).
        let cands_long =
            [c1.as_str(), c1b.as_str(), c2.as_str(), c3.as_str(), c4.as_str(), c5.as_str(), c5b.as_str(), c6.as_str()];
        let before = prefix_kv_counter::count();
        let got1 = m.rerank_ll_with(be, &cands_long, &k_long).unwrap();
        if expect_prefix_kv {
            assert_eq!(prefix_kv_counter::count() - before, 1, "{label}: step 1 must enter prefix-KV");
        }
        let want1 = TinyLm::parse(bytes).unwrap().rerank_ll_with(be, &cands_long, &k_long).unwrap();
        assert_eq!(bits(&got1), bits(&want1), "{label}: step 1 (long prefix-KV) mismatch");

        // 2. Short ragged `ll_many_with` (much smaller than step 1)
        let items_short = [(k_short.as_str(), c1.as_str()), ("", c2.as_str()), (k_short.as_str(), "")];
        let got2 = m.ll_many_with(be, &items_short).unwrap();
        let want2 = TinyLm::parse(bytes).unwrap().ll_many_with(be, &items_short).unwrap();
        assert_eq!(bits(&got2), bits(&want2), "{label}: step 2 (short ll_batch) mismatch");

        // 3. Long multi-chunk ragged `ll_many_with` (> BATCH items)
        let items_long: Vec<(&str, &str)> = vec![
            (&k_long, &c6),
            (&k_short, &c1),
            (&k_long, &c4),
            ("", &c5),
            (&k_long, &c2),
            (&k_short, &c3),
            (&k_long, &c1),
            (&k_short, &c6),
            (&k_long, &c5),
            (&k_short, &c2),
        ];
        let got3 = m.ll_many_with(be, &items_long).unwrap();
        let want3 = TinyLm::parse(bytes).unwrap().ll_many_with(be, &items_long).unwrap();
        assert_eq!(bits(&got3), bits(&want3), "{label}: step 3 (long multi-chunk ll_batch) mismatch");

        // 4. Shorter prefix-KV call (smaller `r_pre` than step 1; checks `kv` & `big` reuse)
        let cands_mid = [c1.as_str(), c2.as_str(), c3.as_str(), c1.as_str(), c2.as_str(), c3.as_str()];
        let before = prefix_kv_counter::count();
        let got4 = m.rerank_ll_with(be, &cands_mid, &k_short).unwrap();
        if expect_prefix_kv {
            assert_eq!(prefix_kv_counter::count() - before, 1, "{label}: step 4 must enter prefix-KV");
        }
        let want4 = TinyLm::parse(bytes).unwrap().rerank_ll_with(be, &cands_mid, &k_short).unwrap();
        assert_eq!(bits(&got4), bits(&want4), "{label}: step 4 (shorter prefix-KV) mismatch");

        // 5. Over-capacity call: 22 candidates of length 7 with 8-char prefix on ctx = 16 -> the suffix pass packs 6 rows each
        //    (the final token is not computed), r_suf = 132 > BATCH * ctx (128) and total_rows = 133 > BATCH * (ctx - 1) (120),
        //    forcing x/ln/proj/rows/big to grow past initial `try_reserve`.
        let owned_over: Vec<String> = (0..22u32)
            .map(|i| {
                word(&[
                    10 + (i % 40),
                    11 + (i % 40),
                    12 + (i % 40),
                    13 + (i % 40),
                    14 + (i % 40),
                    15 + (i % 40),
                    16 + (i % 40),
                ])
            })
            .collect();
        let cands_over: Vec<&str> = owned_over.iter().map(String::as_str).collect();
        let before = prefix_kv_counter::count();
        let got5 = m.rerank_ll_with(be, &cands_over, &k_short).unwrap();
        if expect_prefix_kv {
            assert_eq!(prefix_kv_counter::count() - before, 1, "{label}: step 5 must enter prefix-KV");
        }
        let want5 = TinyLm::parse(bytes).unwrap().rerank_ll_with(be, &cands_over, &k_short).unwrap();
        assert_eq!(bits(&got5), bits(&want5), "{label}: step 5 (over-capacity prefix-KV) mismatch");

        // 6. Follow-up short call after over-capacity growth (large retained tail beyond `need`).
        let got6 = m.ll_many_with(be, &items_short).unwrap();
        assert_eq!(bits(&got6), bits(&want2), "{label}: step 6 (post-over-cap short ll_batch) mismatch");
    };

    let bytes_d64 = random_file_dims(Store::Int8, 2, 4, 64, 16, 120);
    check("d64/plain", &bytes_d64, Backend::Plain, true);
    check("d64/default", &bytes_d64, Backend::DEFAULT, true);
}

/// TLM-SCRATCH-1 (b): when `self.scratch` is held by another caller, `try_lock` falls back to
/// a temporary `Scratch` without blocking and matches a fresh model bit-for-bit.
#[test]
fn scratch_contention_uses_temp_and_matches_bit_for_bit() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };
    let k = word(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let c1 = word(&[10]);
    let c2 = word(&[11, 12]);
    let c3 = word(&[13, 14, 15]);
    let c4 = word(&[16, 17]);
    let c5 = word(&[18, 19, 20]);
    let cands = [c1.as_str(), c2.as_str(), c3.as_str(), c4.as_str(), c5.as_str()];
    let items: Vec<(&str, &str)> = cands.iter().map(|&c| (k.as_str(), c)).collect();

    let check = |label: &str, bytes: &[u8], be: Backend| {
        let m = TinyLm::parse(bytes).unwrap();
        // Warm once so the Mutex holds Some(Scratch).
        let _ = m.ll_many_with(be, &items[..1]).unwrap();
        let _held = m.scratch.lock().unwrap();
        let got_batch = m.ll_many_with(be, &items).unwrap();
        let got_rerank = m.rerank_ll_with(be, &cands, &k).unwrap();
        drop(_held);
        let fresh = TinyLm::parse(bytes).unwrap();
        let want_batch = fresh.ll_many_with(be, &items).unwrap();
        let want_rerank = fresh.rerank_ll_with(be, &cands, &k).unwrap();
        assert_eq!(bits(&got_batch), bits(&want_batch), "{label}: contended ll_many_with mismatch");
        assert_eq!(bits(&got_rerank), bits(&want_rerank), "{label}: contended rerank_ll_with mismatch");
    };

    let bytes_d64 = random_file_dims(Store::Int8, 2, 4, 64, 24, 120);
    check("d64/plain", &bytes_d64, Backend::Plain);
    check("d64/default", &bytes_d64, Backend::DEFAULT);
}

/// TLM-SCRATCH-1 (c): recovering from a poisoned `Mutex<Option<Scratch>>` whose 6 buffers
/// (including `kv` and tails extending past `need`) are filled with `f32::NAN` produces
/// bit-identical LLs on both ragged-padded `ll_batch` and multi-group prefix-KV `rerank_ll_with`
/// for both `Backend::DEFAULT` and `Backend::Plain`.
#[cfg(panic = "unwind")]
#[test]
fn scratch_poison_recovers_from_nan_filled_buffers_bit_for_bit() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };

    let k_long = word(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
    let c1 = word(&[21]);
    let c2 = word(&[22, 23]);
    let c3 = word(&[24, 25, 26, 27]);
    let c4 = word(&[28, 29, 30, 31, 32, 33]);
    let c5 = word(&[34, 35, 36, 37, 38, 39]);
    // Multi-group: on ctx = 24, c1..c2 share 19-char k_long (20 tok), c3 gets 19->19, c4..c5 truncate k_long to 17 chars (18 tok).
    let cands_multi = [c1.as_str(), c2.as_str(), c3.as_str(), c4.as_str(), c5.as_str(), c1.as_str()];
    let items_ragged = [
        (k_long.as_str(), c4.as_str()),
        ("", c1.as_str()),
        (k_long.as_str(), c2.as_str()),
        ("", ""),
        (k_long.as_str(), c3.as_str()),
    ];

    let poison_with_nan = |bytes: &[u8], be: Backend| -> std::sync::Arc<TinyLm> {
        let m = std::sync::Arc::new(TinyLm::parse(bytes).unwrap());
        // Initialize Scratch via a real scored call so all 6 buffers exist.
        let _ = m.rerank_ll_with(be, &cands_multi, &k_long).unwrap();
        let m2 = std::sync::Arc::clone(&m);
        let h = std::thread::spawn(move || {
            let mut g = m2.scratch.lock().unwrap();
            let s = g.as_mut().expect("scratch initialized");
            for buf in [&mut s.x, &mut s.ln, &mut s.proj, &mut s.rows, &mut s.big, &mut s.kv] {
                let target = buf.len() + 1024;
                buf.resize(target, f32::NAN);
                buf.fill(f32::NAN);
            }
            panic!("intentional scratch poison");
        });
        assert!(h.join().is_err(), "poisoning thread must panic");
        assert!(m.scratch.lock().is_err(), "scratch mutex must be poisoned");
        m
    };

    let check = |label: &str, bytes: &[u8], be: Backend, expect_prefix_kv: bool| {
        let fresh = TinyLm::parse(bytes).unwrap();
        let want_ragged = fresh.ll_many_with(be, &items_ragged).unwrap();
        let want_prefix = fresh.rerank_ll_with(be, &cands_multi, &k_long).unwrap();

        // Fresh poisoned instance with 100% NaN buffers for ragged `ll_batch`.
        let m_batch = poison_with_nan(bytes, be);
        let got_ragged = m_batch.ll_many_with(be, &items_ragged).unwrap();
        assert!(got_ragged.iter().all(|v| v.is_finite()), "{label}: ragged ll_batch produced non-finite");
        assert_eq!(bits(&got_ragged), bits(&want_ragged), "{label}: poisoned ragged ll_batch mismatch");

        // Fresh poisoned instance with 100% NaN buffers (incl. `kv` + tail) for multi-group prefix-KV.
        let m_prefix = poison_with_nan(bytes, be);
        let before = prefix_kv_counter::count();
        let got_prefix = m_prefix.rerank_ll_with(be, &cands_multi, &k_long).unwrap();
        if expect_prefix_kv {
            assert_eq!(prefix_kv_counter::count() - before, 1, "{label}: must enter multi-group prefix-KV");
        }
        assert!(got_prefix.iter().all(|v| v.is_finite()), "{label}: prefix-KV produced non-finite");
        assert_eq!(bits(&got_prefix), bits(&want_prefix), "{label}: poisoned multi-group prefix-KV mismatch");
    };

    let bytes_d64 = random_file_dims(Store::Int8, 2, 4, 64, 24, 120);
    check("d64/plain", &bytes_d64, Backend::Plain, true);
    check("d64/default", &bytes_d64, Backend::DEFAULT, true);
}

/// `ScratchBuf::with_capacity` reserves capacity via fallible
/// `try_reserve` without eagerly zero-writing all `cap` elements, and `ensure_len` grows `len`
/// lazily up to the high-water mark without reallocating while `need <= cap`.
#[test]
fn scratch_buf_heap_backing_is_lazy_and_stays_within_reserved_capacity() {
    let mut buf = ScratchBuf::with_capacity(Some(4096));
    let ScratchStorage::Heap(v) = &buf.storage;
    assert_eq!(v.len(), 0, "with_capacity must not eagerly zero-initialize elements");
    assert!(v.capacity() >= 4096, "capacity should be reserved upfront");
    let orig_ptr = v.as_ptr();

    let s1 = buf.ensure_len(64);
    assert_eq!(s1.len(), 64);
    assert!(s1.iter().all(|&x| x == 0.0));
    s1[0] = 3.5;
    s1[63] = -2.25;
    let ScratchStorage::Heap(v) = &buf.storage;
    assert_eq!(v.len(), 64, "ensure_len must initialize only up to high-water mark");
    assert_eq!(v.as_ptr(), orig_ptr, "growing within reserved capacity must not reallocate");

    // Smaller request keeps high-water mark and existing data intact.
    let s2 = buf.ensure_len(16);
    assert_eq!(s2.len(), 16);
    assert_eq!(s2[0], 3.5);
    assert_eq!(buf.len(), 64);

    // Growing past reserved capacity preserves prefix and zero-initializes the tail.
    let s3 = buf.ensure_len(5000);
    assert_eq!(s3.len(), 5000);
    assert_eq!(s3[0], 3.5);
    assert_eq!(s3[63], -2.25);
    assert!(s3[64..].iter().all(|&x| x == 0.0));

    // Extreme capacity fails `try_reserve` cleanly without aborting and still grows on demand.
    let mut huge = ScratchBuf::with_capacity(Some(usize::MAX));
    assert_eq!(huge.ensure_len(8).len(), 8);
}

/// SEC-3A-01: `TinyLm::trim_memory` drops `Scratch` immediately when idle, drops it on
/// `ScratchLoan::drop` when called while loaned (zero lost-trim race), and recovers + clears
/// poisoned mutexes in both `trim_memory()` and `borrow_scratch()`.
#[test]
fn trim_memory_drops_scratch_idle_and_on_loan_return_and_recovers_poison() {
    let bytes = random_file_dims(Store::Int8, 2, 4, 64, 24, 120);
    let m = TinyLm::parse(&bytes).unwrap();
    let cands = ["\u{4e00}\u{4e01}", "\u{4e01}\u{4e00}"];
    let want = bits(&m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}").unwrap());
    assert!(m.has_scratch(), "premise: rerank populated reusable Scratch");

    // 1) Idle trim drops Scratch immediately.
    m.trim_memory();
    assert!(!m.has_scratch(), "idle trim_memory must drop Scratch");
    assert!(!m.scratch.drop_on_return.load(std::sync::atomic::Ordering::SeqCst));

    // 2) Trim while a ScratchLoan is active: non-blocking, sets flag, drops on loan return.
    {
        let mut loan = m.borrow_scratch();
        let _ = loan.as_mut();
        m.trim_memory();
        assert!(
            m.scratch.drop_on_return.load(std::sync::atomic::Ordering::SeqCst),
            "trim while loaned must arm drop_scratch_on_return"
        );
    }
    assert!(!m.has_scratch(), "ScratchLoan::drop must honor armed trim and leave scratch == None");
    assert!(!m.scratch.drop_on_return.load(std::sync::atomic::Ordering::SeqCst));

    // 3) Poison recovery in trim_memory() clears both Scratch and poison bit.
    let _ = m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}").unwrap();
    assert!(m.has_scratch());
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = m.scratch.lock().unwrap();
        panic!("synthetic scratch poison 1");
    }));
    assert!(m.scratch.is_poisoned());
    m.trim_memory();
    assert!(!m.scratch.is_poisoned(), "trim_memory must call clear_poison()");
    assert!(!m.has_scratch(), "trim_memory must drop Scratch even after poison");

    // 4) Poison recovery in borrow_scratch() clears poison bit and rerank stays bit-exact.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = m.scratch.lock().unwrap();
        panic!("synthetic scratch poison 2");
    }));
    assert!(m.scratch.is_poisoned());
    let got = bits(&m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}").unwrap());
    assert!(!m.scratch.is_poisoned(), "borrow_scratch must call clear_poison()");
    assert_eq!(got, want, "rerank after trim & poison recovery must stay bit-exact");

    // 5) docs/spec/prediction.md §3.3 step 8: the prediction row's own scratch is reclaimed the same way.
    let pred_want = bits(&m.ll_pred(&cands, "\u{4e00}").unwrap().unwrap());
    assert!(m.has_pred_scratch(), "premise: ll_pred populated pred_scratch");
    m.trim_memory();
    assert!(!m.has_pred_scratch(), "idle trim_memory must drop pred_scratch");
    let _ = m.ll_pred(&cands, "\u{4e00}").unwrap().unwrap();
    {
        let g = m.pred_scratch.lock().unwrap();
        let _loan = ScratchLoan::Locked { slot: &m.pred_scratch, guard: Some(g), pred_epoch: Some(&m.pred_epoch) };
        m.trim_memory();
        assert!(
            m.pred_scratch.drop_on_return.load(std::sync::atomic::Ordering::SeqCst),
            "trim while the row holds it must arm the row's slot"
        );
        assert!(m.ll_pred(&cands, "\u{4e00}").is_none(), "the row's slot in use: no score, no temporary scratch");
    }
    assert!(!m.has_pred_scratch(), "the row's loan must honor the armed trim");
    assert_eq!(bits(&m.ll_pred(&cands, "\u{4e00}").unwrap().unwrap()), pred_want, "ll_pred after trim stays bit-exact");
}

/// Every token slot of the row's cache (docs/spec/privacy.md §5.2), read as bits.
fn kept_token_bits(m: &TinyLm) -> Vec<u32> {
    let mut g = m.pred_scratch.lock().unwrap();
    let c = g.as_mut().and_then(|s| s.pred.as_mut()).expect("the row's cache");
    let n = c.toks.len;
    c.toks.ensure_len(n).iter().map(|t| t.to_bits()).collect()
}

/// docs/spec/privacy.md §5.2: every way the row's cache is released zeroes its tokens first, and a `trim_memory` that meets a clear holding the
/// scratch (a poisoned one too) still reclaims it, while a clear alone keeps the scratch.
#[test]
fn releasing_the_rows_cache_zeroes_its_tokens_and_a_clear_does_not_lose_a_trim() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let m = TinyLm::load(&root.join("data/lm/tinylm.sjtl")).unwrap();
    let key = m.key_for_pred("今天下午我們一起去公園", 2);
    let fill = || {
        m.ll_pred(&["天氣", "我們"], &key).unwrap().unwrap();
        assert!(kept_token_bits(&m).iter().any(|&t| t != 0), "premise: the cache holds tokens");
        prefix_kv_counter::PRED_DROPPED.with(|c| c.set(None));
    };
    let zeroed = |how: &str| {
        let (slots, left) = prefix_kv_counter::PRED_DROPPED
            .with(|c| c.take())
            .unwrap_or_else(|| panic!("{how}: the cache is released"));
        assert!(slots > 0 && left == 0, "{how}: {left} of {slots} token slots not zeroed");
        assert!(!m.has_pred_scratch(), "{how}: the scratch is reclaimed");
    };
    fill();
    m.trim_memory();
    zeroed("an idle trim");

    fill();
    {
        let g = m.pred_scratch.lock().unwrap();
        let _loan = ScratchLoan::Locked { slot: &m.pred_scratch, guard: Some(g), pred_epoch: Some(&m.pred_epoch) };
        m.forget_pred_prefix();
        m.trim_memory();
    }
    zeroed("a clear and a trim while on loan");

    fill();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let g = m.pred_scratch.lock().unwrap();
        let _loan = ScratchLoan::Locked { slot: &m.pred_scratch, guard: Some(g), pred_epoch: Some(&m.pred_epoch) };
        m.trim_memory();
        panic!("unwind with the scratch on loan");
    }));
    zeroed("a trim while on loan, then a panic");

    fill();
    forget_pred_in_with_hook(&m.pred_scratch, &m.pred_epoch, || {});
    assert!(m.has_pred_scratch(), "a clear alone keeps the scratch");
    for poison in [false, true] {
        fill();
        if poison {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _g = m.pred_scratch.lock().unwrap();
                panic!("poison the row's scratch");
            }));
            assert!(m.pred_scratch.is_poisoned(), "premise: poisoned");
        }
        forget_pred_in_with_hook(&m.pred_scratch, &m.pred_epoch, || m.trim_memory());
        zeroed("a trim that met a clear");
        assert!(
            !m.pred_scratch.drop_on_return.load(std::sync::atomic::Ordering::SeqCst),
            "the trim is done, not left armed"
        );
    }
}

/// docs/spec/privacy.md §5.2 and semantic-rerank.md §2.4: `forget_pred_prefix` forgets the row's cache and zeroes every token slot (the tail a
/// shorter prefix left too) now when the scratch is free, and on return of the loan that holds it (no later call needed); a call planned in an
/// earlier epoch neither scores nor keeps its text; a poisoned scratch's cache is not reused. The LLs stay those of a fresh scratch.
#[test]
fn the_kept_prefix_is_forgotten_and_not_reused_after_a_poison() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let m = TinyLm::load(&root.join("data/lm/tinylm.sjtl")).unwrap();
    let cands = ["天氣", "我們", "公園"];
    let key = m.key_for_pred("今天下午我們一起去公園", 2);
    let call = || {
        let ll = m.ll_pred(&cands, &key).unwrap().unwrap();
        (bits(&ll), prefix_kv_counter::PRED_NEW_ROWS.with(|c| c.get()))
    };
    // A long prefix, then a shorter different one: its tail stays in the token slots.
    m.ll_pred(&cands, &m.key_for_pred("我們明天早上要一起去山上看日出然後下山吃早餐", 2)).unwrap().unwrap();
    let (want, _) = call();
    let full = m.pred_kept_len();
    assert!(full > 1, "premise: the call kept its {full} rows");
    assert!(kept_token_bits(&m)[full..].iter().any(|&t| t != 0), "premise: the longer prefix's tail is still there");
    assert_eq!(call(), (want.clone(), 0), "premise: the same key reuses every row");

    // Forgotten while the scratch is free: at once, every slot zeroed.
    m.forget_pred_prefix();
    assert_eq!(m.pred_kept_len(), 0);
    assert!(kept_token_bits(&m).iter().all(|&t| t == 0), "every token slot is zeroed, the tail too");
    assert_eq!(call(), (want.clone(), full), "nothing reused after forgetting");

    // Forgotten while a row job's loan holds the scratch: on its return, with no later call.
    {
        let g = m.pred_scratch.lock().unwrap();
        let _loan = ScratchLoan::Locked { slot: &m.pred_scratch, guard: Some(g), pred_epoch: Some(&m.pred_epoch) };
        m.forget_pred_prefix();
    }
    assert_eq!(m.pred_kept_len(), 0, "the loan forgot it on return");
    assert!(kept_token_bits(&m).iter().all(|&t| t == 0));

    // Planned before an engine cleared its left text: not scored, nothing kept.
    let planned = m.pred_epoch();
    m.forget_pred_prefix();
    assert!(m.ll_pred_at(&cands, &key, planned).is_none(), "a stale row job does not run the model");
    assert_eq!(m.pred_kept_len(), 0, "nor keeps its text");
    assert_eq!(call(), (want.clone(), full));

    // Cleared right after a call took the scratch, before it checks the epoch again: it gives up, and the cache is forgotten on its return.
    assert!(kept_token_bits(&m).iter().any(|&t| t != 0), "premise: the cache holds tokens");
    assert!(m.ll_pred_at_with_hook(&cands, &key, m.pred_epoch(), || m.forget_pred_prefix()).is_none());
    assert_eq!(m.pred_kept_len(), 0, "a call that gives up forgets the cache");
    assert!(kept_token_bits(&m).iter().all(|&t| t == 0), "and zeroes its tokens");
    assert_eq!(call(), (want.clone(), full));

    // Two overlapping clears: the first holds the scratch having read the epoch the cache was filled in, so the second is turned away. Holding
    // the lock is enough to forget, whatever the epoch says.
    forget_pred_in(&m.pred_scratch, &m.pred_epoch);
    assert!(
        kept_token_bits(&m).iter().all(|&t| t == 0),
        "a clear that has the scratch forgets a cache of the same epoch too"
    );
    assert_eq!(call(), (want.clone(), full));

    // Poisoned while held: the next call does not reuse the kept prefix.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = m.pred_scratch.lock().unwrap();
        panic!("poison the row's scratch");
    }));
    assert!(m.pred_scratch.is_poisoned(), "premise: poisoned");
    assert_eq!(call(), (want, full), "a poisoned scratch's kept prefix is not reused");
    assert!(!m.pred_scratch.is_poisoned());

    // A rerank job's scratch never has the row's cache.
    assert!(m.rerank_ll(&cands, &key).is_ok());
    assert!(m.scratch.lock().unwrap().as_ref().is_none_or(|s| s.pred.is_none()), "the rerank scratch has no row cache");
}

/// SEC-3A-01 / SEC-3A-04: concurrent reranks and `trim_memory()` calls never deadlock, never
/// panic, remain bit-exact, and on Apple satisfy `PurgeableStats::check()` after convergence.
#[test]
fn trim_memory_concurrent_with_rerank_is_race_free_and_bit_exact() {
    use std::sync::{Arc, Barrier};
    let bytes = random_file_dims(Store::Int8, 2, 4, 64, 24, 120);
    let m = Arc::new(TinyLm::parse(&bytes).unwrap());
    let cands = ["\u{4e00}\u{4e01}\u{4e02}", "\u{4e02}\u{4e01}\u{4e00}", "\u{4e01}\u{4e02}\u{4e00}"];
    let want = bits(&m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}\u{4e01}").unwrap());

    let bar = Arc::new(Barrier::new(3));
    let mut hs = Vec::new();
    for _ in 0..2 {
        let (m, bar, want) = (Arc::clone(&m), Arc::clone(&bar), want.clone());
        hs.push(std::thread::spawn(move || {
            bar.wait();
            for _ in 0..40 {
                let got = bits(&m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}\u{4e01}").unwrap());
                assert_eq!(got, want, "concurrent rerank with trim_memory must stay bit-exact");
            }
        }));
    }
    {
        let (m, bar) = (Arc::clone(&m), Arc::clone(&bar));
        hs.push(std::thread::spawn(move || {
            bar.wait();
            for _ in 0..80 {
                m.trim_memory();
                std::thread::yield_now();
            }
        }));
    }
    for h in hs {
        h.join().expect("worker thread panicked");
    }
    // Final idle trim leaves scratch == None and weight_scratch == None.
    m.trim_memory();
    assert!(!m.has_scratch(), "final idle trim must reclaim Scratch");
    assert!(!m.has_weight_scratch(), "final idle trim must reclaim WeightScratch");
}

/// `SEC-3B-05` + `SEC-3B-09`: `WeightScratchSlot` non-blocking contention, mid-loan `trim_memory()`
/// arming `drop_on_return`, poison reset (`*g = None` + `clear_poison()`), and `SjtlBytes::Mem` OOB
/// panicking with static pathless `IO_PANIC_MSG`.
#[test]
fn weight_scratch_slot_trim_poison_recovery_and_mem_oob() {
    let bytes = random_file_dims(Store::Int8, 1, 2, 32, 16, 64);
    let m = TinyLm::parse(&bytes).unwrap();
    assert!(!m.is_file_backed(), "TinyLm::parse must be memory-backed");
    let cands = ["\u{4e00}\u{4e01}", "\u{4e01}\u{4e00}"];
    let want = bits(&m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}").unwrap());
    assert!(m.has_weight_scratch());

    // 1. Mid-loan trim_memory() arms drop_on_return (non-blocking) and drops on loan return.
    {
        let _loan = m.borrow_weight_scratch();
        m.trim_memory();
        // While loan is held, a concurrent caller receives a Temp WeightScratch without blocking.
        let mut concurrent = m.borrow_weight_scratch();
        assert!(matches!(concurrent, WeightScratchLoan::Temp(_)));
        let _ = concurrent.as_mut().q_buf.ensure_len(128);
    }
    assert!(!m.has_weight_scratch(), "armed drop_on_return must clear WeightScratch on loan return");

    // 2. Poisoned WeightScratchSlot: drop_or_arm() clears poison & resets *g = None.
    m.weight_scratch.poison_for_test();
    assert!(m.weight_scratch.is_poisoned_for_test());
    m.trim_memory();
    assert!(!m.weight_scratch.is_poisoned_for_test(), "trim_memory must call clear_poison()");
    assert!(!m.has_weight_scratch(), "trim_memory must reset poisoned slot to None");

    // 3. Poisoned WeightScratchSlot: borrow_weight_scratch() resets *g = None + clear_poison() and scores bit-exact.
    m.weight_scratch.poison_for_test();
    assert!(m.weight_scratch.is_poisoned_for_test());
    let got = bits(&m.rerank_ll_with(Backend::DEFAULT, &cands, "\u{4e00}").unwrap());
    assert_eq!(got, want, "rerank after poisoned WeightScratchSlot must be bit-exact");
    assert!(!m.weight_scratch.is_poisoned_for_test(), "borrow_weight_scratch must call clear_poison()");

    // 4. SEC-3B-09: SjtlBytes::Mem OOB panics with static pathless IO_PANIC_MSG.
    for (off, len) in [(m.raw.len(), 1usize), (usize::MAX, 1usize), (m.raw.len().saturating_sub(2), 4usize)] {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut dst = vec![0u8; len];
            m.raw.read_exact_at(off, &mut dst);
        }))
        .expect_err("SjtlBytes::Mem OOB must panic");
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
            .unwrap_or("");
        assert_eq!(msg, crate::block_cache::IO_PANIC_MSG);
    }
}
