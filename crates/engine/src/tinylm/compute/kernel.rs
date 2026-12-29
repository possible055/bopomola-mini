use crate::tinylm::Backend;
use crate::tinylm::inference::{Q8_TILE_ROWS, mul_checked};

/// The kernels of `Backend::Plain` (docs/spec/semantic-rerank.md §2.4). Every one computes the same numbers, bit for bit:
/// - not transposed: c[i][j] takes a[i][p] * b[p][j] for p = 0, 1, ... in that order, one multiplication and one addition each (no FMA);
/// - transposed: c[i][j] += dot(a[i], b[j]) with `dot` as `tiled::dot16` defines it (16 partial sums, a fixed merge order, a scalar tail).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tinylm) enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

pub(in crate::tinylm) fn kernel_name(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::Scalar => "scalar",
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => "avx2",
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => "avx512",
    }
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

/// The length precondition of every matrix product here, checked in release too.
pub(in crate::tinylm) fn check_gemm(a: &[f32], b: &[f32], c: &[f32], (m, k, n): (usize, usize, usize)) {
    assert!(
        m.checked_mul(k) == Some(a.len()) && k.checked_mul(n) == Some(b.len()) && m.checked_mul(n) == Some(c.len()),
        "gemm: matrix lengths do not match"
    );
}

#[allow(clippy::too_many_arguments)]
pub(in crate::tinylm) fn check_gemm_strided(
    a: &[f32],
    a_off: usize,
    a_stride: usize,
    b: &[f32],
    b_stride: usize,
    c_len: usize,
    c_off: usize,
    c_stride: usize,
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
) {
    let (rows, cols) = if trans_b { (n, k) } else { (k, n) };
    assert!(
        b_stride >= cols
            && rows.checked_mul(b_stride) == Some(b.len())
            && (m == 0
                || (a_off.checked_add(k).is_some_and(|end| end <= a_stride)
                    && m.checked_mul(a_stride).is_some_and(|tot| tot <= a.len())
                    && c_off.checked_add(n).is_some_and(|end| end <= c_stride)
                    && m.checked_mul(c_stride).is_some_and(|tot| tot <= c_len))),
        "gemm: matrix lengths do not match"
    );
}

/// c (m x n) += a (m x k) . b, with b (k x n), or b (n x k) transposed when `trans_b`. All row-major.
#[cfg(test)]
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
        Backend::Plain | Backend::OneDnn | Backend::Int8 => {
            let ran = gemm_kernel(selected_kernel(), a, b, c, (m, k, n), trans_b);
            assert!(ran, "the selected kernel is one this CPU has");
        }
    }
}

/// `check_gemm` for a product whose b is int8 rows plus one f32 scale per row (`gemm_q8`).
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

#[inline(always)]
fn restore_rows_loop(q: &[u8], scales: &[f32], cols: usize, out: &mut [f32], stride: usize) {
    for ((row, o), &s) in q.chunks_exact(cols).zip(out.chunks_exact_mut(stride)).zip(scales) {
        let mut qc = row.chunks_exact(16);
        let mut oc = o[..cols].chunks_exact_mut(16);
        for (o16, q16) in oc.by_ref().zip(qc.by_ref()) {
            for l in 0..16 {
                o16[l] = (q16[l] as i8 as f32) * s;
            }
        }
        for (dst, &x) in oc.into_remainder().iter_mut().zip(qc.remainder()) {
            *dst = (x as i8 as f32) * s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn restore_rows_avx2(q: &[u8], scales: &[f32], cols: usize, out: &mut [f32], stride: usize) {
    restore_rows_loop(q, scales, cols, out, stride);
}

/// Rows of int8 `q` (each `cols` bytes) restored into `out` as f32, row r times `scales[r]`: `(q as i8 as f32) * scale`.
pub(in crate::tinylm) fn restore_rows(q: &[u8], scales: &[f32], cols: usize, out: &mut [f32]) {
    restore_rows_strided(q, scales, cols, out, cols);
}

pub(in crate::tinylm) fn restore_rows_strided(q: &[u8], scales: &[f32], cols: usize, out: &mut [f32], stride: usize) {
    assert!(
        stride >= cols
            && cols.checked_mul(scales.len()) == Some(q.len())
            && stride.checked_mul(scales.len()) == Some(out.len()),
        "restore: lengths do not match"
    );
    if cols == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2 (checked on the line above).
        unsafe { restore_rows_avx2(q, scales, cols, out, stride) };
        return;
    }
    restore_rows_loop(q, scales, cols, out, stride);
}

pub(in crate::tinylm) fn restore_rows_with(kernel: Kernel, q: &[u8], scales: &[f32], cols: usize, out: &mut [f32]) {
    if kernel == Kernel::Scalar {
        assert!(
            q.len() == out.len() && cols.checked_mul(scales.len()) == Some(q.len()),
            "restore: lengths do not match"
        );
        if cols != 0 {
            restore_rows_loop(q, scales, cols, out, cols);
        }
        return;
    }
    restore_rows(q, scales, cols, out);
}

/// Chunked int8 matrix product restoring `Q8_TILE_ROWS` rows of `b` at a time into `tile`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::tinylm) fn gemm_q8_with_tile(
    kernel: Kernel,
    a: &[f32],
    bq: &[u8],
    b_scale: &[f32],
    c: &mut [f32],
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
    tile: &mut [f32],
) -> bool {
    check_gemm_q8(a, bq, b_scale, c, (m, k, n), trans_b);
    if m == 0 || n == 0 {
        return true;
    }
    if k == 0 {
        if trans_b {
            return gemm_strided_kernel(kernel, a, 0, 0, &[], c, 0, n, (m, 0, n), true);
        }
        return true;
    }
    let (len, rows) = if trans_b { (k, n) } else { (n, k) };
    let per = Q8_TILE_ROWS.min(rows);
    assert!(tile.len() >= mul_checked(per, len), "gemm_q8: tile too small");
    for r0 in (0..rows).step_by(per) {
        let r1 = (r0 + per).min(rows);
        let chunk = r1 - r0;
        let t = &mut tile[..chunk * len];
        restore_rows(&bq[r0 * len..r1 * len], &b_scale[r0..r1], len, t);
        let ran = if trans_b {
            gemm_strided_kernel(kernel, a, 0, k, t, c, r0, n, (m, k, chunk), true)
        } else {
            gemm_strided_kernel(kernel, a, r0, k, t, c, 0, n, (m, chunk, n), false)
        };
        if !ran {
            return false;
        }
    }
    true
}

/// Portable int8 product with a heap-allocated 128-row FP32 restore tile.
#[cfg(test)]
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
    if m == 0 || n == 0 {
        return true;
    }
    if k == 0 {
        if trans_b {
            return gemm_strided_kernel(kernel, a, 0, 0, &[], c, 0, n, (m, 0, n), true);
        }
        return true;
    }
    let (len, rows) = if trans_b { (k, n) } else { (n, k) };
    let per = Q8_TILE_ROWS.min(rows);
    let mut tile = vec![0f32; mul_checked(per, len)];
    gemm_q8_with_tile(kernel, a, bq, b_scale, c, (m, k, n), trans_b, &mut tile)
}

/// Runs one strided kernel; false when this CPU does not have it.
#[allow(clippy::too_many_arguments)]
pub(in crate::tinylm) fn gemm_strided_kernel(
    kernel: Kernel,
    a: &[f32],
    a_off: usize,
    a_stride: usize,
    b: &[f32],
    c: &mut [f32],
    c_off: usize,
    c_stride: usize,
    dims: (usize, usize, usize),
    trans_b: bool,
) -> bool {
    let b_stride = if trans_b { dims.1 } else { dims.2 };
    check_gemm_strided(a, a_off, a_stride, b, b_stride, c.len(), c_off, c_stride, dims, trans_b);
    match kernel {
        Kernel::Scalar => tiled::gemm_strided(a, a_off, a_stride, b, c, c_off, c_stride, dims, trans_b),
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return false;
            }
            // SAFETY: the CPU has AVX2 (checked on the line above).
            unsafe { tiled::gemm_strided_avx2(a, a_off, a_stride, b, c, c_off, c_stride, dims, trans_b) }
        }
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => {
            if !std::arch::is_x86_feature_detected!("avx512f") {
                return false;
            }
            // SAFETY: the CPU has AVX-512F (checked on the line above).
            unsafe { tiled::gemm_strided_avx512(a, a_off, a_stride, b, c, c_off, c_stride, dims, trans_b) }
        }
    }
    true
}

/// Runs one contiguous kernel; false when this CPU does not have it.
pub(in crate::tinylm) fn gemm_kernel(
    kernel: Kernel,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    (m, k, n): (usize, usize, usize),
    trans_b: bool,
) -> bool {
    check_gemm(a, b, c, (m, k, n));
    gemm_strided_kernel(kernel, a, 0, k, b, c, 0, n, (m, k, n), trans_b)
}

/// Pure-Rust tiled GEMM compiled for Scalar, AVX2 (no FMA), and AVX-512F (no FMA).
/// All three execute the exact same IEEE-754 multiply/add and 16-lane merge order per output element.
mod tiled {
    use super::Q8_TILE_ROWS;

    #[inline(always)]
    fn merge16(mut s: [f32; 16]) -> f32 {
        for half in [8, 4, 2, 1] {
            for l in 0..half {
                s[l] += s[l + half];
            }
        }
        s[0]
    }

    #[inline(always)]
    fn dot16(x: &[f32], y: &[f32]) -> f32 {
        let mut s = [0f32; 16];
        let (xc, yc) = (x.chunks_exact(16), y.chunks_exact(16));
        let (xr, yr) = (xc.remainder(), yc.remainder());
        for (cx, cy) in xc.zip(yc) {
            for l in 0..16 {
                s[l] += cx[l] * cy[l];
            }
        }
        let mut t = 0f32;
        for (p, q) in xr.iter().zip(yr) {
            t += p * q;
        }
        merge16(s) + t
    }

    #[inline(always)]
    fn dot2x2_16(x0: &[f32], x1: &[f32], y0: &[f32], y1: &[f32]) -> (f32, f32, f32, f32) {
        let (mut s00, mut s01, mut s10, mut s11) = ([0f32; 16], [0f32; 16], [0f32; 16], [0f32; 16]);
        let (x0c, x1c) = (x0.chunks_exact(16), x1.chunks_exact(16));
        let (y0c, y1c) = (y0.chunks_exact(16), y1.chunks_exact(16));
        let (x0r, x1r, y0r, y1r) = (x0c.remainder(), x1c.remainder(), y0c.remainder(), y1c.remainder());
        for ((a0, a1), (b0, b1)) in x0c.zip(x1c).zip(y0c.zip(y1c)) {
            for l in 0..16 {
                let (va0, va1, vb0, vb1) = (a0[l], a1[l], b0[l], b1[l]);
                s00[l] += va0 * vb0;
                s01[l] += va0 * vb1;
                s10[l] += va1 * vb0;
                s11[l] += va1 * vb1;
            }
        }
        let (mut t00, mut t01, mut t10, mut t11) = (0f32, 0f32, 0f32, 0f32);
        for ((&va0, &va1), (&vb0, &vb1)) in x0r.iter().zip(x1r).zip(y0r.iter().zip(y1r)) {
            t00 += va0 * vb0;
            t01 += va0 * vb1;
            t10 += va1 * vb0;
            t11 += va1 * vb1;
        }
        (merge16(s00) + t00, merge16(s01) + t01, merge16(s10) + t10, merge16(s11) + t11)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn gemm_notrans_block(
        a: &[f32],
        a_off: usize,
        a_stride: usize,
        b: &[f32],
        c: &mut [f32],
        c_off: usize,
        c_stride: usize,
        m: usize,
        kb: usize,
        n: usize,
    ) {
        let whole_n = n - n % 16;
        let mut i = 0;
        while i + 4 <= m {
            let a0 = &a[i * a_stride + a_off..][..kb];
            let a1 = &a[(i + 1) * a_stride + a_off..][..kb];
            let a2 = &a[(i + 2) * a_stride + a_off..][..kb];
            let a3 = &a[(i + 3) * a_stride + a_off..][..kb];
            let (c_head, c_rest) = c[i * c_stride..].split_at_mut(c_stride);
            let (c1_row, c_rest) = c_rest.split_at_mut(c_stride);
            let (c2_row, c_rest) = c_rest.split_at_mut(c_stride);
            let c3_row = &mut c_rest[..c_stride];
            let c0 = &mut c_head[c_off..c_off + n];
            let c1 = &mut c1_row[c_off..c_off + n];
            let c2 = &mut c2_row[c_off..c_off + n];
            let c3 = &mut c3_row[c_off..c_off + n];

            let mut j = 0;
            while j < whole_n {
                let mut acc0 = [0f32; 16];
                let mut acc1 = [0f32; 16];
                let mut acc2 = [0f32; 16];
                let mut acc3 = [0f32; 16];
                acc0.copy_from_slice(&c0[j..j + 16]);
                acc1.copy_from_slice(&c1[j..j + 16]);
                acc2.copy_from_slice(&c2[j..j + 16]);
                acc3.copy_from_slice(&c3[j..j + 16]);
                for p in 0..kb {
                    let va0 = a0[p];
                    let va1 = a1[p];
                    let va2 = a2[p];
                    let va3 = a3[p];
                    let bp = &b[p * n + j..][..16];
                    for l in 0..16 {
                        let bv = bp[l];
                        acc0[l] += va0 * bv;
                        acc1[l] += va1 * bv;
                        acc2[l] += va2 * bv;
                        acc3[l] += va3 * bv;
                    }
                }
                c0[j..j + 16].copy_from_slice(&acc0);
                c1[j..j + 16].copy_from_slice(&acc1);
                c2[j..j + 16].copy_from_slice(&acc2);
                c3[j..j + 16].copy_from_slice(&acc3);
                j += 16;
            }
            if whole_n < n {
                for p in 0..kb {
                    let (va0, va1, va2, va3) = (a0[p], a1[p], a2[p], a3[p]);
                    let bp = &b[p * n + whole_n..p * n + n];
                    for (q, &bv) in bp.iter().enumerate() {
                        let col = whole_n + q;
                        c0[col] += va0 * bv;
                        c1[col] += va1 * bv;
                        c2[col] += va2 * bv;
                        c3[col] += va3 * bv;
                    }
                }
            }
            i += 4;
        }
        while i < m {
            let ai = &a[i * a_stride + a_off..][..kb];
            let ci = &mut c[i * c_stride + c_off..][..n];
            let mut j = 0;
            while j < whole_n {
                let mut acc = [0f32; 16];
                acc.copy_from_slice(&ci[j..j + 16]);
                for p in 0..kb {
                    let va = ai[p];
                    let bp = &b[p * n + j..][..16];
                    for l in 0..16 {
                        acc[l] += va * bp[l];
                    }
                }
                ci[j..j + 16].copy_from_slice(&acc);
                j += 16;
            }
            if whole_n < n {
                for p in 0..kb {
                    let va = ai[p];
                    for (cj, &bv) in ci[whole_n..].iter_mut().zip(&b[p * n + whole_n..p * n + n]) {
                        *cj += va * bv;
                    }
                }
            }
            i += 1;
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn gemm_strided_impl(
        a: &[f32],
        a_off: usize,
        a_stride: usize,
        b: &[f32],
        c: &mut [f32],
        c_off: usize,
        c_stride: usize,
        (m, k, n): (usize, usize, usize),
        trans_b: bool,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        if trans_b {
            const TILE: usize = 32;
            for j0 in (0..n).step_by(TILE) {
                let j1 = (j0 + TILE).min(n);
                let mut i = 0;
                while i + 2 <= m {
                    let a0 = &a[i * a_stride + a_off..][..k];
                    let a1 = &a[(i + 1) * a_stride + a_off..][..k];
                    let (r0, rest) = c[i * c_stride..].split_at_mut(c_stride);
                    let c0 = &mut r0[c_off..c_off + n];
                    let c1 = &mut rest[c_off..c_off + n];
                    let mut j = j0;
                    while j + 2 <= j1 {
                        let b0 = &b[j * k..][..k];
                        let b1 = &b[(j + 1) * k..][..k];
                        let (d00, d01, d10, d11) = dot2x2_16(a0, a1, b0, b1);
                        c0[j] += d00;
                        c0[j + 1] += d01;
                        c1[j] += d10;
                        c1[j + 1] += d11;
                        j += 2;
                    }
                    if j < j1 {
                        let bj = &b[j * k..][..k];
                        c0[j] += dot16(a0, bj);
                        c1[j] += dot16(a1, bj);
                    }
                    i += 2;
                }
                if i < m {
                    let ai = &a[i * a_stride + a_off..][..k];
                    let ci = &mut c[i * c_stride + c_off..][..n];
                    for (j, cj) in (j0..j1).zip(&mut ci[j0..j1]) {
                        *cj += dot16(ai, &b[j * k..][..k]);
                    }
                }
            }
        } else {
            for p0 in (0..k).step_by(Q8_TILE_ROWS) {
                let p1 = (p0 + Q8_TILE_ROWS).min(k);
                gemm_notrans_block(a, a_off + p0, a_stride, &b[p0 * n..p1 * n], c, c_off, c_stride, m, p1 - p0, n);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_strided(
        a: &[f32],
        a_off: usize,
        a_stride: usize,
        b: &[f32],
        c: &mut [f32],
        c_off: usize,
        c_stride: usize,
        dims: (usize, usize, usize),
        trans_b: bool,
    ) {
        gemm_strided_impl(a, a_off, a_stride, b, c, c_off, c_stride, dims, trans_b);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_strided_avx2(
        a: &[f32],
        a_off: usize,
        a_stride: usize,
        b: &[f32],
        c: &mut [f32],
        c_off: usize,
        c_stride: usize,
        dims: (usize, usize, usize),
        trans_b: bool,
    ) {
        gemm_strided_impl(a, a_off, a_stride, b, c, c_off, c_stride, dims, trans_b);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_strided_avx512(
        a: &[f32],
        a_off: usize,
        a_stride: usize,
        b: &[f32],
        c: &mut [f32],
        c_off: usize,
        c_stride: usize,
        dims: (usize, usize, usize),
        trans_b: bool,
    ) {
        gemm_strided_impl(a, a_off, a_stride, b, c, c_off, c_stride, dims, trans_b);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp_reduced(z: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let one = _mm256_set1_ps(1.0f32);
    let half = _mm256_set1_ps(0.5f32);
    let inv_ln2 = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let neg_ln2_hi = _mm256_set1_ps(-0.693_145_75_f32);
    let neg_ln2_lo = _mm256_set1_ps(-1.428_606_8e-6_f32);
    let c7 = _mm256_set1_ps(1.0f32 / 5040.0f32);
    let c6 = _mm256_set1_ps(1.0f32 / 720.0f32);
    let c5 = _mm256_set1_ps(1.0f32 / 120.0f32);
    let c4 = _mm256_set1_ps(1.0f32 / 24.0f32);
    let c3 = _mm256_set1_ps(1.0f32 / 6.0f32);
    let bias = _mm256_set1_epi32(127);
    let n = _mm256_round_ps(_mm256_mul_ps(z, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fmadd_ps(n, neg_ln2_hi, z);
    let r = _mm256_fmadd_ps(n, neg_ln2_lo, r);
    let pe = _mm256_fmadd_ps(c7, r, c6);
    let pe = _mm256_fmadd_ps(pe, r, c5);
    let pe = _mm256_fmadd_ps(pe, r, c4);
    let pe = _mm256_fmadd_ps(pe, r, c3);
    let pe = _mm256_fmadd_ps(pe, r, half);
    let pe = _mm256_fmadd_ps(pe, r, one);
    let pe = _mm256_fmadd_ps(pe, r, one);
    let ni = _mm256_cvtps_epi32(n);
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, bias), 23));
    _mm256_mul_ps(pe, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn logit_norm_avx2(z: &[f32]) -> (f32, f64) {
    use std::arch::x86_64::*;

    let mut maxima = _mm256_set1_ps(f32::NEG_INFINITY);
    let (chunks, tail) = z.as_chunks::<8>();
    for chunk in chunks {
        // SAFETY: each chunk holds exactly eight floats.
        maxima = _mm256_max_ps(maxima, unsafe { _mm256_loadu_ps(chunk.as_ptr()) });
    }
    // SAFETY: all eight lanes are initialized floats.
    let lanes: [f32; 8] = unsafe { std::mem::transmute(maxima) };
    let max = lanes.into_iter().chain(tail.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
    let shift = _mm256_set1_ps(max);
    let mut lo = _mm256_setzero_pd();
    let mut hi = _mm256_setzero_pd();
    for chunk in chunks {
        // SAFETY: each chunk holds exactly eight floats.
        let x = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        // At -88 the reduced exponent is -127, giving zero without wrapping the exponent bits.
        let delta = _mm256_max_ps(_mm256_set1_ps(-88.0), _mm256_sub_ps(x, shift));
        let e = exp_reduced(delta);
        lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(e)));
    }
    // SAFETY: all four lanes are initialized doubles.
    let sums: [f64; 4] = unsafe { std::mem::transmute(_mm256_add_pd(lo, hi)) };
    let sum = sums.into_iter().sum::<f64>() + tail.iter().map(|&x| f64::from((x - max).exp())).sum::<f64>();
    (max, sum.ln())
}

pub(in crate::tinylm) fn logit_norm(z: &[f32], fast: bool) -> (f32, f64) {
    #[cfg(target_arch = "x86_64")]
    if fast && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: both features required by logit_norm_avx2 were checked above.
        return unsafe { logit_norm_avx2(z) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = fast;
    let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = z.iter().map(|&x| f64::from((x - max).exp())).sum();
    (max, sum.ln())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn tanh_avx2_fma(x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_ps(-0.0f32);
    let split = _mm256_set1_ps(0.45f32);
    let clamp = _mm256_set1_ps(9.011f32);
    let neg_two = _mm256_set1_ps(-2.0f32);
    let one = _mm256_set1_ps(1.0f32);
    let s6 = _mm256_set1_ps(21_844.0f32 / 6_081_075.0f32);
    let s5 = _mm256_set1_ps(-1382.0f32 / 155_925.0f32);
    let s4 = _mm256_set1_ps(62.0f32 / 2835.0f32);
    let s3 = _mm256_set1_ps(-17.0f32 / 315.0f32);
    let s2 = _mm256_set1_ps(2.0f32 / 15.0f32);
    let s1 = _mm256_set1_ps(-1.0f32 / 3.0f32);

    let mut xc = x.chunks_exact(8);
    let mut yc = y.chunks_exact_mut(8);
    for (xi, yi) in xc.by_ref().zip(yc.by_ref()) {
        // SAFETY: `xi` is a slice of 8 `f32` (`chunks_exact(8)`).
        let vx = unsafe { _mm256_loadu_ps(xi.as_ptr()) };
        let sign = _mm256_and_ps(vx, sign_mask);
        let ax = _mm256_andnot_ps(sign_mask, vx);

        // Small branch (|x| <= 0.45): odd Taylor polynomial avoids 1 - exp(-2|x|) cancellation.
        let x2 = _mm256_mul_ps(ax, ax);
        let x3 = _mm256_mul_ps(x2, ax);
        let ps = _mm256_fmadd_ps(s6, x2, s5);
        let ps = _mm256_fmadd_ps(ps, x2, s4);
        let ps = _mm256_fmadd_ps(ps, x2, s3);
        let ps = _mm256_fmadd_ps(ps, x2, s2);
        let ps = _mm256_fmadd_ps(ps, x2, s1);
        let small = _mm256_fmadd_ps(x3, ps, ax);

        // Large branch (|x| > 0.45): tanh(|x|) = (1 - exp(-2|x|)) / (1 + exp(-2|x|)).
        // Keeping `ax` as the second operand of `vminps` preserves NaN while clamping +Inf to 9.011.
        let t = _mm256_min_ps(clamp, ax);
        let z = _mm256_mul_ps(neg_two, t);
        let e = exp_reduced(z);
        let large = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));

        let is_small = _mm256_cmp_ps::<_CMP_LE_OQ>(ax, split);
        let mag = _mm256_blendv_ps(large, small, is_small);
        let out = _mm256_or_ps(mag, sign);
        // SAFETY: `yi` is a slice of 8 `f32` (`chunks_exact_mut(8)`).
        unsafe { _mm256_storeu_ps(yi.as_mut_ptr(), out) };
    }
    for (o, &v) in yc.into_remainder().iter_mut().zip(xc.remainder()) {
        *o = v.tanh();
    }
}

/// y = tanh(x), elementwise.
pub(in crate::tinylm) fn tanh_into(be: Backend, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && x.len() < i32::MAX as usize, "tanh: lengths do not match");
    match be {
        Backend::Plain => y.iter_mut().zip(x).for_each(|(o, v)| *o = v.tanh()),
        Backend::OneDnn | Backend::Int8 => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: the CPU has AVX2 and FMA (checked on the line above).
                unsafe { tanh_avx2_fma(x, y) };
                return;
            }
            y.iter_mut().zip(x).for_each(|(o, v)| *o = v.tanh());
        }
    }
}

/// y = exp(x), elementwise, out of place.
pub(in crate::tinylm) fn exp_into(be: Backend, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len() && x.len() < i32::MAX as usize, "exp: lengths do not match");
    match be {
        Backend::Plain | Backend::OneDnn | Backend::Int8 => y.iter_mut().zip(x).for_each(|(o, v)| *o = v.exp()),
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
