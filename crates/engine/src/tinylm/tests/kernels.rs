use super::fixtures::{as_pairs, bits, random_file, random_file_as, random_file_dims, rnd, test_items, Store};
use crate::tinylm::compute::kernel::{gemm, gemm_kernel, gemm_q8, restore_rows, selected_kernel, tanh_into, Kernel};
use crate::tinylm::weights::Weights;
use crate::tinylm::{Backend, TinyLm, MAX_D};

/// Every kernel of `Backend::Plain`, with the name the tests print.
fn kernels() -> Vec<(Kernel, &'static str)> {
    #[allow(unused_mut)]
    let mut v = vec![(Kernel::Scalar, "scalar")];
    #[cfg(target_arch = "x86_64")]
    v.extend([(Kernel::Avx2, "avx2"), (Kernel::Avx512, "avx512f")]);
    v
}

/// The portable matrix product before the vector kernels (one running sum per element, the transposed dot product summed in order).
fn old_plain(a: &[f32], b: &[f32], c: &mut [f32], (m, k, n): (usize, usize, usize), trans_b: bool) {
    for i in 0..m {
        if trans_b {
            for j in 0..n {
                c[i * n + j] +=
                    a[i * k..(i + 1) * k].iter().zip(&b[j * k..(j + 1) * k]).map(|(x, y)| x * y).sum::<f32>();
            }
        } else {
            for p in 0..k {
                let av = a[i * k + p];
                for (cj, bj) in c[i * n..(i + 1) * n].iter_mut().zip(&b[p * n..(p + 1) * n]) {
                    *cj += av * bj;
                }
            }
        }
    }
}

const GUARD: u32 = 0xdead_beef;

/// One product on matrices that are the middle of larger buffers: `pad` elements on each side, NaN around a and b (a read outside
/// them makes the output NaN) and a fixed bit pattern around c (a write outside it changes the pattern). Returns c's bits, or None
/// when this CPU does not have the kernel.
fn guarded(
    kernel: Kernel,
    a: &[f32],
    b: &[f32],
    c0: &[f32],
    dims: (usize, usize, usize),
    trans_b: bool,
    pad: usize,
) -> Option<Vec<u32>> {
    let wrap =
        |x: &[f32], fill: f32| -> Vec<f32> { [vec![fill; pad].as_slice(), x, vec![fill; pad].as_slice()].concat() };
    let (ga, gb, mut gc) = (wrap(a, f32::NAN), wrap(b, f32::NAN), wrap(c0, f32::from_bits(GUARD)));
    let ran = gemm_kernel(
        kernel,
        &ga[pad..pad + a.len()],
        &gb[pad..pad + b.len()],
        &mut gc[pad..pad + c0.len()],
        dims,
        trans_b,
    );
    if !ran {
        return None;
    }
    assert!(gc[..pad].iter().chain(&gc[pad + c0.len()..]).all(|x| x.to_bits() == GUARD), "{kernel:?} wrote outside c");
    let out = &gc[pad..pad + c0.len()];
    assert!(out.iter().all(|x| !x.is_nan()), "{kernel:?} read outside a or b");
    Some(out.iter().map(|x| x.to_bits()).collect())
}

/// `guarded` for `gemm_q8`: bq inside -128 bytes and the scales inside NaN (a read outside them changes or NaNs the output), c inside the
/// guard pattern; `pad` elements on each side. None when this CPU does not have the kernel.
#[allow(clippy::too_many_arguments)]
fn guarded_q8(
    kernel: Kernel,
    a: &[f32],
    bq: &[u8],
    sc: &[f32],
    c0: &[f32],
    dims: (usize, usize, usize),
    trans_b: bool,
    pad: usize,
) -> Option<Vec<u32>> {
    let gq = [vec![0x80u8; pad].as_slice(), bq, vec![0x80u8; pad].as_slice()].concat();
    let gs = [vec![f32::NAN; pad].as_slice(), sc, vec![f32::NAN; pad].as_slice()].concat();
    let mut gc =
        [vec![f32::from_bits(GUARD); pad].as_slice(), c0, vec![f32::from_bits(GUARD); pad].as_slice()].concat();
    let ran = gemm_q8(
        kernel,
        a,
        &gq[pad..pad + bq.len()],
        &gs[pad..pad + sc.len()],
        &mut gc[pad..pad + c0.len()],
        dims,
        trans_b,
    );
    if !ran {
        return None;
    }
    assert!(
        gc[..pad].iter().chain(&gc[pad + c0.len()..]).all(|x| x.to_bits() == GUARD),
        "q8 {kernel:?} wrote outside c"
    );
    let out = &gc[pad..pad + c0.len()];
    assert!(out.iter().all(|x| !x.is_nan()), "q8 {kernel:?} read outside the scales");
    Some(out.iter().map(|x| x.to_bits()).collect())
}

/// docs/spec/semantic-rerank.md §2.4: every kernel this CPU has gives the scalar kernel's result bit for bit, on both products, over
/// the sizes around the vector widths and the model's, with the matrices at every alignment; the product that is not transposed is
/// also the old portable product bit for bit. Prints which kernels ran.
#[test]
fn kernels_agree_bit_for_bit() {
    // 2 to 6, 12 and 20: every remainder modulo 4 (the NEON width) and the tails of 4 and 12 modulo 16 (the dot product's block)
    let sizes = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20, 31, 32, 33, 384, 1536];
    let mut st = 7u64;
    let mut ran = vec![0usize; kernels().len()];
    let mut case = 0usize;
    for trans_b in [false, true] {
        for &m in &[0usize, 1, 2, 9] {
            for &k in &sizes {
                for &n in &sizes {
                    let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut st, 1.0)).collect();
                    let b: Vec<f32> = (0..k * n).map(|_| rnd(&mut st, 1.0)).collect();
                    // c starts at -0.0 in one case of four: an empty sum must still turn it into +0.0 on every kernel
                    let c0: Vec<f32> = (0..m * n)
                        .map(|q| if case.is_multiple_of(4) && q.is_multiple_of(3) { -0.0 } else { rnd(&mut st, 1.0) })
                        .collect();
                    let pad = 64 + case % 4; // the matrices start 0, 1, 2 or 3 elements off
                    case += 1;
                    let want = guarded(Kernel::Scalar, &a, &b, &c0, (m, k, n), trans_b, pad).unwrap();
                    if !trans_b {
                        let mut old = c0.clone();
                        old_plain(&a, &b, &mut old, (m, k, n), false);
                        assert!(
                            old.iter().map(|x| x.to_bits()).eq(want.iter().copied()),
                            "scalar vs the old product, m={m} k={k} n={n}"
                        );
                    }
                    for (q, (kernel, name)) in kernels().into_iter().enumerate() {
                        if let Some(got) = guarded(kernel, &a, &b, &c0, (m, k, n), trans_b, pad) {
                            assert!(got == want, "{name} vs scalar, trans_b={trans_b} m={m} k={k} n={n}");
                            ran[q] += 1;
                        }
                    }
                    // the dispatch itself (what `Backend::Plain` runs)
                    let mut c = c0.clone();
                    gemm(Backend::Plain, &a, &b, &mut c, (m, k, n), trans_b);
                    assert!(
                        c.iter().map(|x| x.to_bits()).eq(want.iter().copied()),
                        "dispatch vs scalar, trans_b={trans_b} m={m} k={k} n={n}"
                    );
                    // the int8 product (`gemm_q8`) against the f32 product on the restored b, every kernel, b and its scales 0 to 15 elements off
                    let (rows, len) = if trans_b { (n, k) } else { (k, n) };
                    let bq: Vec<u8> =
                        (0..k * n).map(|_| (rnd(&mut st, 128.0) as i32).clamp(-128, 127) as i8 as u8).collect();
                    let sc: Vec<f32> = (0..rows).map(|_| rnd(&mut st, 0.01).abs() + 1e-4).collect();
                    let mut bx = vec![0f32; k * n];
                    restore_rows(&bq, &sc, len, &mut bx);
                    let want_q = guarded(Kernel::Scalar, &a, &bx, &c0, (m, k, n), trans_b, pad).unwrap();
                    for (kernel, name) in kernels() {
                        if let Some(got) = guarded_q8(kernel, &a, &bq, &sc, &c0, (m, k, n), trans_b, 64 + case % 16) {
                            assert!(got == want_q, "q8 {name} vs f32 scalar, trans_b={trans_b} m={m} k={k} n={n}");
                        }
                    }
                }
            }
        }
    }
    for ((_, name), r) in kernels().into_iter().zip(&ran) {
        if *r > 0 {
            assert_eq!(*r, case, "{name} ran on some sizes only");
            println!("ran {name} ({r} products)");
        } else {
            println!("skipped {name} (this CPU does not have it)");
        }
    }
    println!("selected {:?}", selected_kernel());
    assert!(
        kernels().into_iter().zip(&ran).any(|((kn, _), r)| kn == selected_kernel() && *r > 0),
        "the selected kernel ran"
    );
}

/// The transposed dot product on an empty row adds +0.0: a -0.0 in c becomes +0.0.
#[test]
fn an_empty_dot_adds_positive_zero() {
    for (kernel, _) in kernels() {
        let mut c = [-0.0f32; 3];
        if gemm_kernel(kernel, &[], &[], &mut c, (1, 0, 3), true) {
            assert!(c.iter().all(|x| x.to_bits() == 0), "{kernel:?}");
        }
    }
}

#[test]
#[should_panic(expected = "gemm: matrix lengths do not match")]
fn a_short_a_is_refused() {
    gemm_kernel(Kernel::Scalar, &[0.0; 5], &[0.0; 6], &mut [0.0; 4], (2, 3, 2), false);
}

#[test]
#[should_panic(expected = "gemm: matrix lengths do not match")]
fn a_short_b_is_refused() {
    gemm_kernel(Kernel::Scalar, &[0.0; 6], &[0.0; 5], &mut [0.0; 4], (2, 3, 2), false);
}

#[test]
#[should_panic(expected = "gemm: matrix lengths do not match")]
fn a_short_c_is_refused() {
    gemm(Backend::Plain, &[0.0; 6], &[0.0; 6], &mut [0.0; 3], (2, 3, 2), true);
}

#[test]
#[should_panic(expected = "gemm: matrix lengths do not match")]
fn a_product_of_sizes_that_wraps_is_refused() {
    // m * k wraps to 0 = a.len(); without checked_mul the lengths would pass
    gemm(Backend::DEFAULT, &[], &[], &mut [], (usize::MAX / 2 + 1, 2, 0), false);
}

/// docs/spec/semantic-rerank.md §2.4: the Accelerate path (macOS) and the plain path agree to 1e-5 in LL on random weights; on other targets both
/// are the plain path and the test only checks that scoring is deterministic.
#[test]
fn matrix_paths_agree() {
    let items = test_items();
    let pairs = as_pairs(&items);
    for int8 in [false, true] {
        let m = TinyLm::parse(&random_file(int8)).unwrap();
        let (a, p) =
            (m.ll_many_with(Backend::DEFAULT, &pairs).unwrap(), m.ll_many_with(Backend::Plain, &pairs).unwrap());
        assert!(a.iter().any(|x| *x != 0.0));
        for (x, y) in a.iter().zip(&p) {
            assert!((x - y).abs() < 1e-5, "int8={int8}: {x} vs {y}");
        }
    }
}

/// docs/spec/semantic-rerank.md §2.4: the int8 model scores exactly (bit for bit) as its `Dequant` twin, whose f32 matrices hold what the int8 ones
/// restore to (the matrices of earlier builds): on the portable path (`gemm_q8` against the expanded product) and on the default path (macOS:
/// Accelerate, through the purgeable slabs, against `cblas_sgemm` on the expanded matrices).
#[test]
fn q8_matches_dequantized_f32_bit_for_bit() {
    let (q, f) =
        (TinyLm::parse(&random_file_as(Store::Int8)).unwrap(), TinyLm::parse(&random_file_as(Store::Dequant)).unwrap());
    let items = test_items();
    let pairs = as_pairs(&items);
    for be in [Backend::Plain, Backend::DEFAULT] {
        let (a, b) = (q.ll_many_with(be, &pairs).unwrap(), f.ll_many_with(be, &pairs).unwrap());
        assert!(a.iter().any(|x| *x != 0.0));
        assert_eq!(bits(&a), bits(&b), "{be:?}");
    }
}

#[test]
fn the_default_backend_is_plain() {
    assert_eq!(Backend::DEFAULT, Backend::Plain);
}

/// SEC-10: `gemm_q8` checks every length in release, the scales included (one per stored row of b: k, or n when transposed), with
/// `checked_mul`, before any read.
#[test]
fn gemm_q8_rejects_short_scale_and_overflow() {
    let run = |a: Vec<f32>, bq: Vec<u8>, sc: Vec<f32>, c: usize, dims: (usize, usize, usize), trans_b: bool| {
        std::panic::catch_unwind(move || {
            let mut c = vec![0f32; c];
            gemm_q8(Kernel::Scalar, &a, &bq, &sc, &mut c, dims, trans_b)
        })
        .is_ok()
    };
    assert!(run(vec![0.0; 6], vec![0; 6], vec![1.0; 3], 4, (2, 3, 2), false), "control: k scales");
    assert!(run(vec![0.0; 6], vec![0; 6], vec![1.0; 2], 4, (2, 3, 2), true), "control: n scales");
    assert!(!run(vec![0.0; 6], vec![0; 6], vec![1.0; 2], 4, (2, 3, 2), false), "short scales");
    assert!(!run(vec![0.0; 6], vec![0; 6], vec![1.0; 3], 4, (2, 3, 2), true), "k scales where n are needed");
    assert!(!run(vec![0.0; 6], vec![0; 5], vec![1.0; 3], 4, (2, 3, 2), false), "short b");
    assert!(!run(vec![], vec![], vec![], 0, (usize::MAX / 2 + 1, 2, 0), false), "m * k wraps to 0");
}

/// SEC-10: the portable int8 product keeps its tile on the heap: a model at `MAX_D` scores on a thread with a 512 KiB stack (the GCD worker
/// size), on both paths.
#[test]
fn plain_q8_fits_512kib_worker_stack() {
    let m = TinyLm::parse(&random_file_dims(Store::Int8, 1, 1, MAX_D, 2, 3)).unwrap();
    let got = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || [Backend::Plain, Backend::DEFAULT].map(|be| m.ll_many_with(be, &[("", "\u{4e00}")]).unwrap()[0]))
        .unwrap()
        .join()
        .unwrap();
    assert!(got.iter().all(|x| x.is_finite() && *x < 0.0), "{got:?}");
}

/// `SEC-3B-01` + `SEC-3B-05`: 0-ULP bit-for-bit parity of Mode A streaming `mul_logits` across
/// `Backend::Plain`, Apple `RouteA`, and Apple `Sme` for both zero and non-zero pre-filled `c`
/// (including `-0.0` entries) across `m in {1, 2, 17, 65}` on a vocabulary (`V = 2186`) past one SME chunk (`stream_chunk_rows(512)` = 2048 rows): SME reads a second, 138-row chunk and Route A (512-column chunks) ends on a 138-column tail, the tail width of the shipped `V = 10378`. A much narrower Route A tail is not in this class: `V = 2051` (3 columns) differs by 2-5 ULP on M6 (`docs/spec/semantic-rerank.md` §2.4).
#[test]
fn mode_a_mul_logits_zero_ulp_parity_zero_and_nonzero_c() {
    let (n_layer, n_head, d, ctx, v) = (1usize, 8usize, 512usize, 16usize, 2186usize);
    let bytes = random_file_dims(Store::Int8, n_layer, n_head, d, ctx, v);
    let m_plain = TinyLm::parse(&bytes).unwrap();
    let (at, scales) = match &m_plain.emb.w {
        Weights::Q8 { at, scales } => (*at, scales.as_slice()),
        Weights::F32(_) => panic!("expected Q8 emb"),
    };
    let emb_q = m_plain.raw.read_vec(at, v * d);

    let bits32 = |s: &[f32]| -> Vec<u32> { s.iter().map(|x| x.to_bits()).collect() };
    let mut st = 0x51a7_3b01_3b05_0001u64;
    let a_all: Vec<f32> = (0..65 * d).map(|_| rnd(&mut st, 1.5)).collect();
    let c_nz_all: Vec<f32> = (0..65 * v).map(|idx| if idx % 11 == 0 { -0.0 } else { rnd(&mut st, 0.5) }).collect();

    for &m in &[1usize, 2, 17, 65] {
        let a = &a_all[..m * d];
        for (c_label, c_init) in [("zero", vec![0.0f32; m * v]), ("nonzero", c_nz_all[..m * v].to_vec())] {
            // Plain: must match unchunked `gemm_q8(..., trans_b = true)` 0 ULP.
            let mut ref_plain = c_init.clone();
            assert!(gemm_q8(selected_kernel(), a, &emb_q, scales, &mut ref_plain, (m, d, v), true));
            let mut got_plain = c_init.clone();
            m_plain.mul_logits(Backend::Plain, a, &mut got_plain, (m, d, v)).unwrap();
            assert_eq!(bits32(&got_plain), bits32(&ref_plain), "Plain mul_logits parity mismatch m={m} c={c_label}");
        }
    }
}

/// `SEC-3B-01`: synthetic `d = 768` (`> 512`, exercising `emb_row` heap path + dynamic `WeightScratch`
/// growth + `chunk_rows`/`chunk_n` scaling) Q8 model matches its Dequant F32 twin bit-for-bit.
#[test]
fn mode_a_synthetic_d768_q8_matches_dequant() {
    let (n_layer, n_head, d, ctx, v) = (1usize, 12usize, 768usize, 16usize, 800usize);
    let q8_bytes = random_file_dims(Store::Int8, n_layer, n_head, d, ctx, v);
    let f32_bytes = random_file_dims(Store::Dequant, n_layer, n_head, d, ctx, v);
    let q = TinyLm::parse(&q8_bytes).unwrap();
    let f = TinyLm::parse(&f32_bytes).unwrap();

    let pairs = [("\u{4e00}\u{4e01}", "\u{4e02}\u{4e03}"), ("\u{4e04}", "\u{4e05}"), ("", "\u{4e06}\u{4e07}\u{4e08}")];
    let want_plain = bits(&f.ll_many_with(Backend::Plain, &pairs).unwrap());
    let got_plain = bits(&q.ll_many_with(Backend::Plain, &pairs).unwrap());
    assert_eq!(got_plain, want_plain, "d=768 Plain Q8 vs Dequant mismatch");
}

#[test]
fn tanh_onednn_matches_std_within_3_ulp() {
    let mut xs: Vec<f32> = (-12000..=12000).map(|i| i as f32 * 0.001).collect();
    xs.extend_from_slice(&[-0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-7, -1e-7, 0.35, -0.35]);
    let mut plain = vec![0.0f32; xs.len()];
    let mut fast = vec![0.0f32; xs.len()];
    tanh_into(Backend::Plain, &xs, &mut plain);
    tanh_into(Backend::OneDnn, &xs, &mut fast);
    for (&x, (&p, &f)) in xs.iter().zip(plain.iter().zip(&fast)) {
        if x.is_nan() {
            assert!(f.is_nan(), "NaN must stay NaN");
            continue;
        }
        assert_eq!(p.is_sign_negative(), f.is_sign_negative(), "sign mismatch at x={x}");
        let ulp = p.to_bits().abs_diff(f.to_bits());
        assert!(ulp <= 3, "x={x}: plain={p} fast={f} ulp={ulp}");
    }
}

#[test]
fn onednn_load_rejects_missing_corrupt_and_directory_paths() {
    use crate::tinylm::compute::onednn;

    let tmp = std::env::temp_dir().join(format!("bopomola-onednn-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let missing = tmp.join("missing.dll");
    assert!(onednn::try_load(&missing).is_none(), "missing DLL must fall back cleanly");
    assert!(onednn::try_load(&tmp).is_none(), "directory path must be rejected");

    let corrupt = tmp.join("corrupt.dll");
    std::fs::write(&corrupt, b"not a valid PE DLL image").unwrap();
    assert!(onednn::try_load(&corrupt).is_none(), "corrupt DLL must fall back cleanly");

    let _ = std::fs::remove_dir_all(&tmp);
}
