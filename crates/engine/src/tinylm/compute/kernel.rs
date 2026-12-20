use crate::tinylm::inference::mul_checked;
use crate::tinylm::Backend;

/// The kernels of `Backend::Plain` (docs/spec/semantic-rerank.md §2.4). Every one computes the same numbers, bit for bit:
/// - not transposed: c[i][j] takes a[i][p] * b[p][j] for p = 0, 1, ... in that order, one multiplication and one addition each (no FMA);
/// - transposed: c[i][j] += dot(a[i], b[j]) with `dot` as `scalar::dot` defines it (16 partial sums, a fixed merge order, a scalar tail).
///
/// The vector kernels only change how many elements one instruction handles, never the order of the operations on one element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tinylm) enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// The kernel this CPU runs, never chosen by the caller or the environment.
pub(in crate::tinylm) fn selected_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return Kernel::Avx512;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return Kernel::Avx2;
        }
    }
    Kernel::Scalar
}

/// The length precondition of every matrix product here, checked in release too: the vector kernels' loads
/// rely on it. `checked_mul`, so a product that wraps cannot pass.
pub(in crate::tinylm) fn check_gemm(a: &[f32], b: &[f32], c: &[f32], (m, k, n): (usize, usize, usize)) {
    assert!(
        m.checked_mul(k) == Some(a.len()) && k.checked_mul(n) == Some(b.len()) && m.checked_mul(n) == Some(c.len()),
        "gemm: matrix lengths do not match"
    );
}

/// c (m x n) += a (m x k) . b, with b (k x n), or b (n x k) transposed when `trans_b`. All row-major.
pub(in crate::tinylm) fn gemm(
    be: Backend,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
) {
    check_gemm(a, b, c, (m, k, n));
    match be {
        Backend::Plain => {
            let ran = gemm_kernel(selected_kernel(), a, b, c, (m, k, n), trans_b);
            assert!(ran, "the selected kernel is one this CPU has");
        }
    }
}

/// `check_gemm` for a product whose b is int8 rows plus one f32 scale per row (`gemm_q8`): b holds k * n bytes, and the scales are one per
/// row of b as stored, n when transposed (b is n x k), else k. In release too.
pub(in crate::tinylm) fn check_gemm_q8(
    a: &[f32],
    bq: &[u8],
    b_scale: &[f32],
    c: &[f32],
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
) {
    assert!(
        m.checked_mul(k) == Some(a.len())
            && k.checked_mul(n) == Some(bq.len())
            && m.checked_mul(n) == Some(c.len())
            && b_scale.len() == if trans_b { n } else { k },
        "gemm: matrix lengths do not match"
    );
}

/// Rows of int8 `q` (each `cols` bytes) restored into `out` as f32, row r times `scales[r]`: `(q as i8 as f32) * scale`, the one product the
/// export's dequantization defines (and what the f32 matrices of earlier builds held), computed once per element and never folded into another
/// product (docs/spec/semantic-rerank.md §2.4).
pub(in crate::tinylm) fn restore_rows(q: &[u8], scales: &[f32], cols: usize, out: &mut [f32]) {
    assert!(q.len() == out.len() && cols.checked_mul(scales.len()) == Some(q.len()), "restore: lengths do not match");
    if cols == 0 {
        return;
    }
    for ((row, o), s) in q.chunks_exact(cols).zip(out.chunks_exact_mut(cols)).zip(scales) {
        o.iter_mut().zip(row).for_each(|(o, &x)| *o = x as i8 as f32 * s);
    }
}

/// docs/spec/semantic-rerank.md §2.4: the portable product with an int8 b (the matrices are never expanded whole). A few rows of b at a time are
/// restored (`restore_rows`) into one heap tile of at most 128 KiB (`MAX_D` wide: never on the stack of a 512 KiB worker thread), then every row of a
/// goes through `gemm_kernel` against that tile: not transposed, 4 rows of b (as the vector kernels block them), so each c[i][j] still takes its
/// products with p in order; transposed, `32_768 / k` rows (1 to 32), each c[i][j] one independent dot product. Every element therefore sees the
/// same operations in the same order as the product with the expanded f32 b: the same bits on every kernel. False when this CPU lacks `kernel`.
pub(in crate::tinylm) fn gemm_q8(
    kernel: Kernel,
    a: &[f32],
    bq: &[u8],
    b_scale: &[f32],
    c: &mut [f32],
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
) -> bool {
    check_gemm_q8(a, bq, b_scale, c, (m, k, n), trans_b);
    if m == 0 {
        return true;
    }
    // (rows of b per tile, length of a row of b, rows of b)
    let (per, len, rows) = if trans_b { ((32_768 / k.max(1)).clamp(1, 32), k, n) } else { (4, n, k) };
    let mut tile = vec![0f32; per * len];
    for r0 in (0..rows).step_by(per) {
        let r1 = (r0 + per).min(rows);
        let t = &mut tile[..(r1 - r0) * len];
        restore_rows(&bq[r0 * len..r1 * len], &b_scale[r0..r1], len, t);
        for i in 0..m {
            let ran = if trans_b {
                gemm_kernel(kernel, &a[i * k..][..k], t, &mut c[i * n + r0..i * n + r1], (1, k, r1 - r0), true)
            } else {
                gemm_kernel(kernel, &a[i * k + r0..i * k + r1], t, &mut c[i * n..][..n], (1, r1 - r0, n), false)
            };
            if !ran {
                return false;
            }
        }
    }
    true
}

/// Runs one kernel; false (and nothing computed) when this CPU does not have it. The one place the vector kernels are called from: it
/// checks the lengths and, for the x86-64 kernels, the CPU feature itself, so no caller can run a vector kernel on a CPU without it
/// (the NEON kernel is compiled only where NEON is part of the build).
pub(in crate::tinylm) fn gemm_kernel(
    kernel: Kernel,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
) -> bool {
    check_gemm(a, b, c, (m, k, n));
    match kernel {
        Kernel::Scalar => scalar::gemm(a, b, c, (m, k, n), trans_b),
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return false;
            }
            // SAFETY: the CPU has AVX2 (checked on the line above).
            unsafe { x86::gemm_avx2(a, b, c, (m, k, n), trans_b) }
        }
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => {
            if !std::arch::is_x86_feature_detected!("avx512f") {
                return false;
            }
            // SAFETY: the CPU has AVX-512F (checked on the line above).
            unsafe { x86::gemm_avx512(a, b, c, (m, k, n), trans_b) }
        }
    }
    true
}

/// The reference kernel: plain Rust, the definition the vector kernels are compared with bit for bit, and what runs where no vector
/// kernel does: an x86-64 CPU without AVX2, aarch64 Windows, 32-bit x86, an aarch64 build without NEON. The compiler vectorizes it with
/// the target's baseline (SSE2, NEON).
mod scalar {
    /// dot(x, y): 16 partial sums over the whole blocks of 16 (element q goes to sum q mod 16), merged 16 -> 8 -> 4 -> 2 -> 1 by adding
    /// sum l + half to sum l, then the tail (fewer than 16 elements) summed in order and added last.
    #[inline]
    pub(super) fn dot(x: &[f32], y: &[f32]) -> f32 {
        let mut s = [0f32; 16];
        let (xc, yc) = (x.chunks_exact(16), y.chunks_exact(16));
        let (xr, yr) = (xc.remainder(), yc.remainder());
        for (cx, cy) in xc.zip(yc) {
            for l in 0..16 {
                s[l] += cx[l] * cy[l];
            }
        }
        for half in [8, 4, 2, 1] {
            for l in 0..half {
                s[l] += s[l + half];
            }
        }
        let mut t = 0f32;
        for (p, q) in xr.iter().zip(yr) {
            t += p * q;
        }
        s[0] + t
    }

    pub(super) fn gemm(a: &[f32], b: &[f32], c: &mut [f32], (m, k, n): (usize, usize, usize), trans_b: bool) {
        if trans_b {
            for i in 0..m {
                let ai = &a[i * k..][..k];
                for (j, cj) in c[i * n..][..n].iter_mut().enumerate() {
                    *cj += dot(ai, &b[j * k..][..k]);
                }
            }
        } else {
            for i in 0..m {
                for p in 0..k {
                    let av = a[i * k + p];
                    for (cj, bj) in c[i * n..][..n].iter_mut().zip(&b[p * n..][..n]) {
                        *cj += av * bj;
                    }
                }
            }
        }
    }
}

/// The AVX2 and AVX-512F kernels. Each is a safe `#[target_feature]` function: an intrinsic of a feature that is not enabled does not
/// compile. `unsafe` is only the unaligned loads and stores, each on a slice of exactly the vector's length (`chunks_exact`, or a
/// range of a checked slice), so no load or store can leave its slice; tails are scalar. No aligned access, no masked load, no pointer
/// arithmetic on the matrices, no `get_unchecked`, no FMA (it rounds once where the definition rounds twice).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// Rows of b per tile of the transposed product (32 rows of the model's width are 48 KiB; 128 rows measured no faster).
    const TILE: usize = 32;
    /// Rows of b per block of the product that is not transposed: a multiple of 4 (the row kernels take four rows at a time, so only the
    /// last block has single rows). 4 rows of the widest layer (1,536 columns) are 24 KiB and stay in the first-level cache while every
    /// row of c takes them. Measured on an i5-12600K (AVX2), 200 rows in one process: 4 rows 11.2-11.3 s, 8 rows 11.6-11.8 s, 16 rows
    /// 12.4-12.6 s, 32 rows 12.7-12.9 s; the old loop 40.1-41.7 s.
    const BLOCK: usize = 4;

    /// The 8 sums `v` merged as `scalar::dot` merges its sums 0..8: 8 -> 4 -> 2 -> 1.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn merge8(v: __m256) -> f32 {
        let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v)); // s[l] += s[l + 4]
        let d = _mm_add_ps(q, _mm_movehl_ps(q, q)); // s[l] += s[l + 2]
        _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d))) // s[0] += s[1]
    }

    #[inline]
    fn tail(xr: &[f32], yr: &[f32]) -> f32 {
        let mut t = 0f32;
        for (p, q) in xr.iter().zip(yr) {
            t += p * q;
        }
        t
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn dot_avx2(x: &[f32], y: &[f32]) -> f32 {
        let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps()); // sums 0..8 and 8..16
        let (xc, yc) = (x.chunks_exact(16), y.chunks_exact(16));
        let (xr, yr) = (xc.remainder(), yc.remainder());
        for (cx, cy) in xc.zip(yc) {
            let (x0, x1) = cx.split_at(8);
            let (y0, y1) = cy.split_at(8);
            // SAFETY: each of x0, x1, y0, y1 is a slice of exactly 8 f32; loadu reads 8 f32 and needs no alignment.
            let (a0, a1, b0, b1) = unsafe {
                (
                    _mm256_loadu_ps(x0.as_ptr()),
                    _mm256_loadu_ps(x1.as_ptr()),
                    _mm256_loadu_ps(y0.as_ptr()),
                    _mm256_loadu_ps(y1.as_ptr()),
                )
            };
            lo = _mm256_add_ps(lo, _mm256_mul_ps(a0, b0));
            hi = _mm256_add_ps(hi, _mm256_mul_ps(a1, b1));
        }
        merge8(_mm256_add_ps(lo, hi)) + tail(xr, yr) // s[l] += s[l + 8], then the rest of the merge, then the tail
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn dot_avx512(x: &[f32], y: &[f32]) -> f32 {
        let mut s = _mm512_setzero_ps(); // the 16 sums
        let (xc, yc) = (x.chunks_exact(16), y.chunks_exact(16));
        let (xr, yr) = (xc.remainder(), yc.remainder());
        for (cx, cy) in xc.zip(yc) {
            // SAFETY: cx and cy are slices of exactly 16 f32; loadu reads 16 f32 and needs no alignment.
            let (a, b) = unsafe { (_mm512_loadu_ps(cx.as_ptr()), _mm512_loadu_ps(cy.as_ptr())) };
            s = _mm512_add_ps(s, _mm512_mul_ps(a, b));
        }
        // the upper 8 sums with AVX-512F only (extractf32x8 would need AVX-512DQ)
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(s)));
        merge8(_mm256_add_ps(_mm512_castps512_ps256(s), hi)) + tail(xr, yr)
    }

    /// One row of the product that is not transposed: ci[j] takes ai[p] * b[p][j] for p in order, as the scalar kernel does; the
    /// rows of b are read front to back, four at a time.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn row_avx2(ai: &[f32], b: &[f32], ci: &mut [f32], n: usize) {
        const W: usize = 8;
        let whole = n - n % W;
        let (cv, ct) = ci.split_at_mut(whole);
        let mut p = 0;
        // four rows of b per pass over the row of c: each element still takes its products one at a time, p in order
        while p + 4 <= ai.len() {
            let (a0, a1, a2, a3) = (
                _mm256_set1_ps(ai[p]),
                _mm256_set1_ps(ai[p + 1]),
                _mm256_set1_ps(ai[p + 2]),
                _mm256_set1_ps(ai[p + 3]),
            );
            let (b0, b1, b2, b3) =
                (&b[p * n..][..n], &b[(p + 1) * n..][..n], &b[(p + 2) * n..][..n], &b[(p + 3) * n..][..n]);
            let rows = b0[..whole]
                .chunks_exact(W)
                .zip(b1[..whole].chunks_exact(W))
                .zip(b2[..whole].chunks_exact(W).zip(b3[..whole].chunks_exact(W)));
            for (cc, ((x0, x1), (x2, x3))) in cv.chunks_exact_mut(W).zip(rows) {
                // SAFETY: cc, x0, x1, x2 and x3 are slices of exactly 8 f32 (chunks_exact); the loads and the store need no alignment.
                unsafe {
                    let mut acc = _mm256_loadu_ps(cc.as_ptr());
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a0, _mm256_loadu_ps(x0.as_ptr())));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a1, _mm256_loadu_ps(x1.as_ptr())));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a2, _mm256_loadu_ps(x2.as_ptr())));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(a3, _mm256_loadu_ps(x3.as_ptr())));
                    _mm256_storeu_ps(cc.as_mut_ptr(), acc);
                }
            }
            for (q, cj) in ct.iter_mut().enumerate() {
                let j = whole + q;
                *cj += ai[p] * b0[j];
                *cj += ai[p + 1] * b1[j];
                *cj += ai[p + 2] * b2[j];
                *cj += ai[p + 3] * b3[j];
            }
            p += 4;
        }
        while p < ai.len() {
            let (av, va, brow) = (ai[p], _mm256_set1_ps(ai[p]), &b[p * n..][..n]);
            for (cc, x) in cv.chunks_exact_mut(W).zip(brow[..whole].chunks_exact(W)) {
                // SAFETY: cc and x are slices of exactly 8 f32 (chunks_exact).
                unsafe {
                    _mm256_storeu_ps(
                        cc.as_mut_ptr(),
                        _mm256_add_ps(_mm256_loadu_ps(cc.as_ptr()), _mm256_mul_ps(va, _mm256_loadu_ps(x.as_ptr()))),
                    )
                };
            }
            for (cj, bj) in ct.iter_mut().zip(&brow[whole..]) {
                *cj += av * bj;
            }
            p += 1;
        }
    }

    /// As `row_avx2` with 16-element vectors.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn row_avx512(ai: &[f32], b: &[f32], ci: &mut [f32], n: usize) {
        const W: usize = 16;
        let whole = n - n % W;
        let (cv, ct) = ci.split_at_mut(whole);
        let mut p = 0;
        // four rows of b per pass over the row of c: each element still takes its products one at a time, p in order
        while p + 4 <= ai.len() {
            let (a0, a1, a2, a3) = (
                _mm512_set1_ps(ai[p]),
                _mm512_set1_ps(ai[p + 1]),
                _mm512_set1_ps(ai[p + 2]),
                _mm512_set1_ps(ai[p + 3]),
            );
            let (b0, b1, b2, b3) =
                (&b[p * n..][..n], &b[(p + 1) * n..][..n], &b[(p + 2) * n..][..n], &b[(p + 3) * n..][..n]);
            let rows = b0[..whole]
                .chunks_exact(W)
                .zip(b1[..whole].chunks_exact(W))
                .zip(b2[..whole].chunks_exact(W).zip(b3[..whole].chunks_exact(W)));
            for (cc, ((x0, x1), (x2, x3))) in cv.chunks_exact_mut(W).zip(rows) {
                // SAFETY: cc, x0, x1, x2 and x3 are slices of exactly 16 f32 (chunks_exact); the loads and the store need no alignment.
                unsafe {
                    let mut acc = _mm512_loadu_ps(cc.as_ptr());
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(a0, _mm512_loadu_ps(x0.as_ptr())));
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(a1, _mm512_loadu_ps(x1.as_ptr())));
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(a2, _mm512_loadu_ps(x2.as_ptr())));
                    acc = _mm512_add_ps(acc, _mm512_mul_ps(a3, _mm512_loadu_ps(x3.as_ptr())));
                    _mm512_storeu_ps(cc.as_mut_ptr(), acc);
                }
            }
            for (q, cj) in ct.iter_mut().enumerate() {
                let j = whole + q;
                *cj += ai[p] * b0[j];
                *cj += ai[p + 1] * b1[j];
                *cj += ai[p + 2] * b2[j];
                *cj += ai[p + 3] * b3[j];
            }
            p += 4;
        }
        while p < ai.len() {
            let (av, va, brow) = (ai[p], _mm512_set1_ps(ai[p]), &b[p * n..][..n]);
            for (cc, x) in cv.chunks_exact_mut(W).zip(brow[..whole].chunks_exact(W)) {
                // SAFETY: cc and x are slices of exactly 16 f32 (chunks_exact).
                unsafe {
                    _mm512_storeu_ps(
                        cc.as_mut_ptr(),
                        _mm512_add_ps(_mm512_loadu_ps(cc.as_ptr()), _mm512_mul_ps(va, _mm512_loadu_ps(x.as_ptr()))),
                    )
                };
            }
            for (cj, bj) in ct.iter_mut().zip(&brow[whole..]) {
                *cj += av * bj;
            }
            p += 1;
        }
    }

    /// The caller has checked the lengths (`check_gemm`) and that the CPU has AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) fn gemm_avx2(a: &[f32], b: &[f32], c: &mut [f32], (m, k, n): (usize, usize, usize), trans_b: bool) {
        if trans_b {
            // tiles of rows of b stay in the cache while every row of a passes over them; each c[i][j] is one independent dot product
            for j0 in (0..n).step_by(TILE) {
                let j1 = (j0 + TILE).min(n);
                for i in 0..m {
                    let ai = &a[i * k..][..k];
                    for (j, cj) in (j0..j1).zip(&mut c[i * n + j0..i * n + j1]) {
                        *cj += dot_avx2(ai, &b[j * k..][..k]);
                    }
                }
            }
        } else {
            // blocks of BLOCK rows of b stay in the cache while every row of c takes them; an element still gets its products with p in order
            for p0 in (0..k).step_by(BLOCK) {
                let p1 = (p0 + BLOCK).min(k);
                for i in 0..m {
                    row_avx2(&a[i * k + p0..i * k + p1], &b[p0 * n..p1 * n], &mut c[i * n..][..n], n);
                }
            }
        }
    }

    /// The caller has checked the lengths (`check_gemm`) and that the CPU has AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) fn gemm_avx512(a: &[f32], b: &[f32], c: &mut [f32], (m, k, n): (usize, usize, usize), trans_b: bool) {
        if trans_b {
            // tiles of rows of b stay in the cache while every row of a passes over them; each c[i][j] is one independent dot product
            for j0 in (0..n).step_by(TILE) {
                let j1 = (j0 + TILE).min(n);
                for i in 0..m {
                    let ai = &a[i * k..][..k];
                    for (j, cj) in (j0..j1).zip(&mut c[i * n + j0..i * n + j1]) {
                        *cj += dot_avx512(ai, &b[j * k..][..k]);
                    }
                }
            }
        } else {
            // blocks of BLOCK rows of b stay in the cache while every row of c takes them; an element still gets its products with p in order
            for p0 in (0..k).step_by(BLOCK) {
                let p1 = (p0 + BLOCK).min(k);
                for i in 0..m {
                    row_avx512(&a[i * k + p0..i * k + p1], &b[p0 * n..p1 * n], &mut c[i * n..][..n], n);
                }
            }
        }
    }
}

/// y = tanh(x), elementwise.
pub(in crate::tinylm) fn tanh_into(be: Backend, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && x.len() < i32::MAX as usize, "tanh: lengths do not match");
    match be {
        Backend::Plain => y.iter_mut().zip(x).for_each(|(o, v)| *o = v.tanh()),
    }
}

/// y = exp(x), elementwise, out of place.
pub(in crate::tinylm) fn exp_into(be: Backend, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && x.len() < i32::MAX as usize, "exp: lengths do not match");
    match be {
        Backend::Plain => y.iter_mut().zip(x).for_each(|(o, v)| *o = v.exp()),
    }
}

/// Writes `rows` copies of `b` into `dst` (the bias; the product is then accumulated onto it).
pub(in crate::tinylm) fn bias_rows_into(b: &[f32], rows: usize, dst: &mut [f32]) {
    let width = b.len();
    assert_eq!(dst.len(), mul_checked(rows, width), "tinylm bias_rows_into length mismatch");
    for row in dst.chunks_exact_mut(width) {
        row.copy_from_slice(b);
    }
}

/// LayerNorm over the last axis into `dst`, eps 1e-5, as numpy: (x - mean) / sqrt(var + eps) * w + b.
pub(in crate::tinylm) fn layer_norm_into(x: &[f32], w: &[f32], b: &[f32], dst: &mut [f32]) {
    let d = w.len();
    assert_eq!(dst.len(), x.len(), "tinylm layer_norm_into length mismatch");
    assert_eq!(b.len(), d, "tinylm layer_norm_into bias length mismatch");
    assert!(d > 0 && x.len().is_multiple_of(d), "tinylm layer_norm_into shape mismatch");
    for (row, out_row) in x.chunks_exact(d).zip(dst.chunks_exact_mut(d)) {
        let mu = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((o, &v), (&w, &b)) in out_row.iter_mut().zip(row).zip(w.iter().zip(b)) {
            *o = ((v as f64 - mu) * inv) as f32 * w + b;
        }
    }
}

/// LayerNorm over the last axis returning a fresh `Vec` (used for small per-group slices).
pub(in crate::tinylm) fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    layer_norm_into(x, w, b, &mut out);
    out
}

/// GELU, tanh form: 0.5 x (1 + tanh(0.7978845608028654 (x + 0.044715 x^3))), using caller-provided
/// scratch buffers `u` and `t` of the same length as `x`.
pub(in crate::tinylm) fn gelu_into(be: Backend, x: &mut [f32], u: &mut [f32], t: &mut [f32]) {
    assert_eq!(u.len(), x.len(), "tinylm gelu_into u length mismatch");
    assert_eq!(t.len(), x.len(), "tinylm gelu_into t length mismatch");
    for (o, &v) in u.iter_mut().zip(x.iter()) {
        #[allow(clippy::excessive_precision)] // exact sqrt(2/pi) constant matching Python reference
        {
            *o = 0.797_884_560_802_865_4_f32 * (v + 0.044715_f32 * v * v * v);
        }
    }
    tanh_into(be, u, t);
    x.iter_mut().zip(t.iter()).for_each(|(v, t)| *v = 0.5 * *v * (1.0 + t));
}
