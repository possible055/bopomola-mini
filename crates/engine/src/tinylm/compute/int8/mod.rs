mod cache;

use self::cache::Cache;
pub(in crate::tinylm) use self::cache::packet_buffer;
use crate::tinylm::{ActiveBackend, BackendFallback, TinyLm, TinyLmError, cancel};
use std::arch::x86_64::*;
use std::path::Path;

const K: usize = 128;
// Keep 128-wide weight packets; only single-pass AVX2 reranking uses 32-wide activation scales.
const RERANK_GROUPS: usize = K / 32;
const N: usize = 16;
const M: usize = 4;
const TILES_PER_BATCH: usize = 8;
type Pair = [__m256i; 2];
type Digits = [[i32; K / 4]; M];

#[repr(C)]
#[derive(Clone, Copy)]
pub(in crate::tinylm) struct Packet {
    w: [Pair; K / 4],
    corr: Pair,
}

#[derive(Clone, Copy)]
pub(in crate::tinylm) enum Isa {
    Avx2,
    AvxVnni,
    Avx512,
}

impl Isa {
    fn detect() -> Option<Self> {
        if !is_x86_feature_detected!("avx2") {
            return None;
        }
        if is_x86_feature_detected!("avxvnni") {
            Some(Self::AvxVnni)
        } else if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
            Some(Self::Avx512)
        } else {
            Some(Self::Avx2)
        }
    }

    #[cfg(feature = "bench-isa")]
    pub(in crate::tinylm) fn supported(self) -> bool {
        match self {
            Self::Avx2 => is_x86_feature_detected!("avx2"),
            Self::AvxVnni => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni"),
            Self::Avx512 => {
                is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("avx512vnni")
                    && is_x86_feature_detected!("avx512vl")
            }
        }
    }
}

pub(in crate::tinylm) struct Packed {
    cache: Cache,
    isa: Isa,
}

impl Packed {
    pub(in crate::tinylm) fn load(model: &TinyLm, dir: Option<&Path>) -> Result<Self, BackendFallback> {
        let isa = Isa::detect().ok_or(BackendFallback::UnsupportedCpu)?;
        Ok(Self { isa, cache: Cache::open(model, dir)? })
    }

    #[cfg(feature = "bench-isa")]
    pub(in crate::tinylm) fn load_with_isa(
        model: &TinyLm,
        dir: Option<&Path>,
        isa: Option<Isa>,
    ) -> Result<Self, BackendFallback> {
        let isa = match isa {
            Some(req) if req.supported() => req,
            Some(_) => return Err(BackendFallback::UnsupportedCpu),
            None => Isa::detect().ok_or(BackendFallback::UnsupportedCpu)?,
        };
        Ok(Self { isa, cache: Cache::open(model, dir)? })
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn force_avx2(&mut self) {
        assert!(is_x86_feature_detected!("avx2"));
        self.isa = Isa::Avx2;
    }

    pub(in crate::tinylm) fn active(&self) -> ActiveBackend {
        match self.isa {
            Isa::Avx2 => ActiveBackend::Avx2,
            Isa::AvxVnni => ActiveBackend::AvxVnni,
            Isa::Avx512 => ActiveBackend::Avx512Vnni,
        }
    }

    pub(in crate::tinylm) fn name(&self) -> &'static str {
        match self.isa {
            Isa::Avx2 => "avx2-int8",
            Isa::AvxVnni => "avxvnni",
            Isa::Avx512 => "avx512vnni",
        }
    }

    pub(in crate::tinylm) fn linear<const AVX2_PASSES: usize>(
        &self,
        packets: &[Packet],
        a: &[f32],
        scales: &[f32],
        c: &mut [f32],
        dims: (usize, usize, usize),
    ) -> Result<(), TinyLmError> {
        // SAFETY: a Packed instance is constructed only after Isa::detect.
        unsafe {
            match self.isa {
                Isa::Avx2 if AVX2_PASSES == 1 => linear::<1, RERANK_GROUPS>(Isa::Avx2, a, scales, c, dims, packets),
                _ => linear::<2, 1>(self.isa, a, scales, c, dims, packets),
            }
        }
    }

    pub(in crate::tinylm) fn logits<const RERANK: bool>(
        &self,
        a: &[f32],
        scales: &[f32],
        c: &mut [f32],
        m: usize,
        start: usize,
        packets: &[Packet],
    ) -> Result<(), TinyLmError> {
        // SAFETY: a Packed instance is constructed only after Isa::detect.
        unsafe {
            match self.isa {
                Isa::Avx2 if RERANK => fused_head::<1, RERANK_GROUPS, true>(Isa::Avx2, a, scales, c, m, start, packets),
                _ => fused_head::<2, 1, RERANK>(self.isa, a, scales, c, m, start, packets),
            }
        }
    }
}

#[target_feature(enable = "avx2")]
fn avx2_dot<const ROWS: usize>(x: &Digits, weights: &[Pair], start: usize) -> [Pair; M] {
    let mut acc = [[_mm256_setzero_si256(); 2]; M];
    let ones = _mm256_set1_epi16(1);
    for (p, weights) in weights.iter().enumerate() {
        // Unsigned |w| includes 128. Signed activations never reach -128, so each pair fits i16 (2 * 128 * 127).
        let magnitudes = [_mm256_abs_epi8(weights[0]), _mm256_abs_epi8(weights[1])];
        for (row, digits) in acc.iter_mut().zip(x).take(ROWS) {
            let a = _mm256_set1_epi32(digits[start + p]);
            for h in 0..2 {
                let signed = _mm256_sign_epi8(a, weights[h]);
                let pairs = _mm256_maddubs_epi16(magnitudes[h], signed);
                row[h] = _mm256_add_epi32(row[h], _mm256_madd_epi16(pairs, ones));
            }
        }
    }
    acc
}

macro_rules! dot {
    ($name:ident, $features:literal, $op:ident) => {
        #[target_feature(enable=$features)]
        fn $name(x: &Digits, packet: &Packet) -> [Pair; M] {
            let mut acc = [packet.corr; M];
            for (p, weights) in packet.w.iter().enumerate() {
                for (row, digits) in acc.iter_mut().zip(x) {
                    let a = _mm256_set1_epi32(digits[p]);
                    for (dst, &w) in row.iter_mut().zip(weights) {
                        *dst = $op(*dst, a, w);
                    }
                }
            }
            acc
        }
    };
}
dot!(avx_dot, "avx2,avxvnni", _mm256_dpbusd_avx_epi32);
dot!(avx512_dot, "avx2,avx512vnni,avx512vl", _mm256_dpbusd_epi32);

#[target_feature(enable = "avx2")]
unsafe fn product<const GROUPS: usize>(
    isa: Isa,
    blocks: &[Block<GROUPS>],
    packet: &Packet,
    rows: usize,
) -> [[__m256; 2]; M] {
    // SAFETY: the caller selected the ISA; only single-pass AVX2 uses 32-wide groups.
    unsafe {
        match (isa, rows) {
            (Isa::Avx2, 1) => product_rows::<1, GROUPS>(isa, blocks, packet),
            (Isa::Avx2, 2) => product_rows::<2, GROUPS>(isa, blocks, packet),
            (Isa::Avx2, 3) => product_rows::<3, GROUPS>(isa, blocks, packet),
            _ => product_rows::<M, GROUPS>(isa, blocks, packet),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn product_rows<const ROWS: usize, const GROUPS: usize>(
    isa: Isa,
    blocks: &[Block<GROUPS>],
    packet: &Packet,
) -> [[__m256; 2]; M] {
    let mut sums = [[_mm256_setzero_ps(); 2]; M];
    let words_per_group = K / 4 / GROUPS;
    for block in blocks {
        for (group, scales) in block.scale.iter().enumerate() {
            let start = group * words_per_group;
            // SAFETY: the caller passes the ISA selected for this model by Isa::detect.
            let acc = unsafe {
                match isa {
                    Isa::Avx2 => avx2_dot::<ROWS>(&block.digits, &packet.w[start..start + words_per_group], start),
                    Isa::AvxVnni => avx_dot(&block.digits, packet),
                    Isa::Avx512 => avx512_dot(&block.digits, packet),
                }
            };
            for ((row, values), &factor) in sums.iter_mut().zip(acc).zip(scales).take(ROWS) {
                let s = _mm256_set1_ps(factor);
                for (out, v) in row.iter_mut().zip(values) {
                    *out = _mm256_add_ps(*out, _mm256_mul_ps(s, _mm256_cvtepi32_ps(v)));
                }
            }
        }
    }
    sums
}

struct Block<const GROUPS: usize> {
    digits: Digits,
    scale: [[f32; M]; GROUPS],
}

impl<const GROUPS: usize> Block<GROUPS> {
    const ZERO: Self = Self { digits: [[0; K / 4]; M], scale: [[0.0; M]; GROUPS] };
}

#[target_feature(enable = "avx2")]
fn encode<const GROUPS: usize>(
    isa: Isa,
    input: &[f32],
    scales: &[f32],
    blocks: &mut [Block<GROUPS>],
    r: usize,
) -> Result<(), TinyLmError> {
    let mut rem = [_mm256_setzero_ps(); K / 8];
    assert!(input.len() == K && scales.len() == K);
    for ((xs, ss), dst) in input.chunks_exact(8).zip(scales.chunks_exact(8)).zip(&mut rem) {
        // SAFETY: both chunks hold eight floats.
        *dst = unsafe { _mm256_mul_ps(_mm256_loadu_ps(xs.as_ptr()), _mm256_loadu_ps(ss.as_ptr())) };
    }
    let offset = match isa {
        Isa::Avx2 => _mm_setzero_si128(),
        Isa::AvxVnni | Isa::Avx512 => _mm_set1_epi8(-128),
    };
    let abs = _mm256_set1_epi32(i32::MAX);
    let words_per_group = K / 4 / GROUPS;
    for (group, rem) in rem.chunks_exact_mut(K / 8 / GROUPS).enumerate() {
        let start = group * words_per_group;
        for block in blocks.iter_mut() {
            let mut max_bits = _mm256_setzero_si256();
            for &v in rem.iter() {
                max_bits = _mm256_max_epi32(max_bits, _mm256_and_si256(_mm256_castps_si256(v), abs));
            }
            // SAFETY: the vector contains eight nonnegative IEEE-754 bit patterns.
            let lanes: [u32; 8] = unsafe { std::mem::transmute(max_bits) };
            let peak = f32::from_bits(lanes.into_iter().max().unwrap());

            let scale = peak / 127.0;
            let inv = if peak == 0.0 { 0.0 } else { 127.0 / peak };
            if !peak.is_finite() || !inv.is_finite() {
                return Err(TinyLmError::Format);
            }
            block.scale[group][r] = scale;
            let factor = _mm256_set1_ps(inv);
            let dequant = _mm256_set1_ps(scale);
            for (xs, words) in
                rem.chunks_exact_mut(2).zip(block.digits[r][start..start + words_per_group].chunks_exact_mut(4))
            {
                let mut halves = [_mm_setzero_si128(); 2];
                for (dst, x) in halves.iter_mut().zip(xs) {
                    let q =
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(*x, factor));
                    *x = _mm256_sub_ps(*x, _mm256_mul_ps(q, dequant));
                    let ints = _mm256_cvttps_epi32(q);
                    *dst = _mm_packs_epi32(_mm256_castsi256_si128(ints), _mm256_extracti128_si256::<1>(ints));
                }
                let bytes = _mm_xor_si128(_mm_packs_epi16(halves[0], halves[1]), offset);
                // SAFETY: four consecutive i32 words store the 16 packed bytes.
                unsafe { _mm_storeu_si128(words.as_mut_ptr().cast(), bytes) };
            }
        }
    }
    Ok(())
}

#[target_feature(enable = "avx2")]
unsafe fn linear<const PASSES: usize, const GROUPS: usize>(
    isa: Isa,
    a: &[f32],
    scales: &[f32],
    c: &mut [f32],
    (m, k, n): (usize, usize, usize),
    panels: &[Packet],
) -> Result<(), TinyLmError> {
    assert_eq!((a.len(), scales.len(), c.len(), panels.len()), (m * k, k, m * n, k / K * (n / N)));
    let mut storage = [const { Block::<GROUPS>::ZERO }; TILES_PER_BATCH];
    let batch = storage.len() / PASSES * M;
    for row in (0..m).step_by(batch) {
        let m = (m - row).min(batch);
        let a = &a[row * k..];
        let c = &mut c[row * n..];
        let blocks = &mut storage[..m.div_ceil(M) * PASSES];
        for p in (0..k).step_by(K) {
            cancel::check()?;
            for i in 0..m {
                let start = i / M * PASSES;
                encode(isa, &a[i * k + p..][..K], &scales[p..][..K], &mut blocks[start..start + PASSES], i % M)?;
            }
            for j in (0..n).step_by(N) {
                let panel = &panels[p / K * (n / N) + j / N];
                for (tile, group) in blocks.chunks_exact(PASSES).enumerate() {
                    let rows = (m - tile * M).min(M);
                    // SAFETY: the caller checked the selected ISA.
                    let sums = unsafe { product(isa, group, panel, rows) };
                    for (r, pair) in sums.iter().enumerate().take(rows) {
                        let start = (tile * M + r) * n + j;
                        for (dst, &sum) in c[start..start + N].chunks_exact_mut(8).zip(pair) {
                            // SAFETY: each chunk holds exactly eight writable f32 values.
                            unsafe {
                                _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_add_ps(_mm256_loadu_ps(dst.as_ptr()), sum))
                            };
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[target_feature(enable = "avx2")]
unsafe fn fused_head<const PASSES: usize, const GROUPS: usize, const OVERWRITE: bool>(
    isa: Isa,
    a: &[f32],
    scales: &[f32],
    c: &mut [f32],
    m: usize,
    start_col: usize,
    packed: &[Packet],
) -> Result<(), TinyLmError> {
    let n = scales.len();
    let cols = packed.len() / 4;
    assert_eq!(packed.len(), 4 * cols);
    let mut storage = [const { Block::<GROUPS>::ZERO }; 4 * TILES_PER_BATCH];
    let batch = storage.len() / (4 * PASSES) * M;
    for row in (0..m).step_by(batch) {
        let m = (m - row).min(batch);
        let a = &a[row * 512..];
        let c = &mut c[row * n..];
        let blocks = &mut storage[..4 * m.div_ceil(M) * PASSES];
        for (tile, items) in blocks.chunks_exact_mut(4 * PASSES).enumerate() {
            for (p, group) in items.chunks_exact_mut(PASSES).enumerate() {
                for r in 0..(m - tile * M).min(M) {
                    let start = (tile * M + r) * 512 + p * K;
                    encode(isa, &a[start..start + K], &[1.0; K], group, r)?;
                }
            }
        }
        for j in (start_col..n.min(start_col + cols * N)).step_by(N) {
            if j % 128 == 0 {
                cancel::check()?;
            }
            for (tile, items) in blocks.chunks_exact(4 * PASSES).enumerate() {
                let rows = (m - tile * M).min(M);
                let mut totals = [[_mm256_setzero_ps(); 2]; M];
                for (p, group) in items.chunks_exact(PASSES).enumerate() {
                    let w = &packed[p * cols + (j - start_col) / N];
                    // SAFETY: the caller checked the selected ISA.
                    let sums = unsafe { product(isa, group, w, rows) };
                    for r in 0..M {
                        for h in 0..2 {
                            totals[r][h] = _mm256_add_ps(totals[r][h], sums[r][h]);
                        }
                    }
                }
                for (r, pair) in totals.iter().enumerate().take(rows) {
                    let offset = (tile * M + r) * n + j;
                    let width = (n - j).min(N);
                    let dst = &mut c[offset..offset + width];
                    let scale = &scales[j..j + width];
                    if width == N {
                        for ((out, s), &v) in dst.chunks_exact_mut(8).zip(scale.chunks_exact(8)).zip(pair) {
                            // SAFETY: both chunks contain eight floats, and out is exclusively borrowed.
                            unsafe {
                                let value = _mm256_mul_ps(v, _mm256_loadu_ps(s.as_ptr()));
                                let value =
                                    if OVERWRITE { value } else { _mm256_add_ps(_mm256_loadu_ps(out.as_ptr()), value) };
                                _mm256_storeu_ps(out.as_mut_ptr(), value);
                            }
                        }
                    } else {
                        // SAFETY: two consecutive f32 vectors have 16 initialized lanes.
                        let row: [f32; N] = unsafe { std::mem::transmute(*pair) };
                        for ((out, &s), v) in dst.iter_mut().zip(scale).zip(row) {
                            let value = v * s;
                            *out = if OVERWRITE { value } else { *out + value };
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn avx2_matches_signed_scalar_at_pair_limits() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let mut weights = [[[0i8; 4]; N]; K / 4];
    for (p, group) in weights.iter_mut().enumerate() {
        for (j, lane) in group.iter_mut().enumerate() {
            *lane = match j {
                0 => [i8::MIN; 4],
                1 => [i8::MAX; 4],
                _ => [i8::MIN, 0, (p * N + j) as i8, i8::MAX],
            };
        }
    }
    // SAFETY: the arrays contain exactly the packet's integer lanes in storage order.
    let packet = unsafe {
        Packet {
            w: std::mem::transmute::<[[[i8; 4]; N]; K / 4], [Pair; K / 4]>(weights),
            corr: std::mem::transmute::<[i32; N], Pair>([321; N]),
        }
    };
    let mut input = [0.0; (M + 1) * K];
    input[..K].fill(127.0);
    input[K..2 * K].fill(-127.0);
    for (i, x) in input[3 * K..].iter_mut().enumerate() {
        *x = match i % 4 {
            0 => 127.0,
            1 => -127.0,
            _ => (i % 255) as f32 - 127.0,
        };
    }
    let mut output = [0.5; (M + 1) * N];
    // SAFETY: AVX2 was checked above, independently of the preferred ISA.
    unsafe { linear::<2, 1>(Isa::Avx2, &input, &[1.0; K], &mut output, (M + 1, K, N), std::slice::from_ref(&packet)) }
        .unwrap();
    for (row, scores) in input.chunks_exact(K).zip(output.chunks_exact(N)) {
        for (j, &score) in scores.iter().enumerate() {
            let sum: f32 = row.iter().enumerate().map(|(k, &x)| x * f32::from(weights[k / 4][j][k % 4])).sum();
            assert_eq!(score, 0.5 + sum);
        }
    }

    let mut row = [0.0; K];
    for (chunk, factor) in row.chunks_exact_mut(32).zip([1.0, 0.0, 0.25, 0.0625]) {
        chunk[0] = 127.0 * factor;
        chunk[1] = -5.75 * factor;
        chunk[2] = 2.25 * factor;
    }
    let expected: [f32; N] = std::array::from_fn(|j| {
        [1.0, 0.0, 0.25, 0.0625]
            .into_iter()
            .enumerate()
            .map(|(g, scale)| {
                let w = weights[g * 8][j];
                scale * (127.0 * f32::from(w[0]) - 6.0 * f32::from(w[1]) + 2.0 * f32::from(w[2]))
            })
            .sum()
    });
    let packets: [Packet; 4] = std::array::from_fn(|_| Packet { w: packet.w, corr: packet.corr });
    let mut scores = [0.5; N];
    let mut logits = [0.5; N - 1];
    // SAFETY: AVX2 was checked above.
    unsafe {
        linear::<1, RERANK_GROUPS>(Isa::Avx2, &row, &[1.0; K], &mut scores, (1, K, N), &packets[..1]).unwrap();
        fused_head::<1, RERANK_GROUPS, false>(Isa::Avx2, &row.repeat(4), &[0.25; N - 1], &mut logits, 1, 0, &packets)
            .unwrap();
    }
    assert_eq!(scores, expected.map(|x| x + 0.5));
    assert_eq!(logits, scores[..N - 1]);

    let wide: [Packet; 8] = std::array::from_fn(|_| Packet { w: packet.w, corr: packet.corr });
    for rows in [33, 34, 35] {
        let mut input = vec![0.0; rows * 4 * K];
        for (r, row) in input.chunks_exact_mut(4 * K).enumerate() {
            let base = r % 4 * K;
            row[base] = 127.0;
            row[base + 3] = (r + 1) as f32;
        }
        let mut scores = vec![0.5; rows * N];
        let mut logits = vec![0.5; rows * (N - 1)];
        let mut fresh = vec![f32::NAN; rows * (2 * N - 1)];
        let mut pred_scores = vec![0.5; rows * N];
        let mut pred_logits = vec![0.5; rows * (N - 1)];
        // SAFETY: AVX2 was checked above.
        unsafe {
            linear::<1, RERANK_GROUPS>(Isa::Avx2, &input, &[1.0; 4 * K], &mut scores, (rows, 4 * K, N), &packets)
                .unwrap();
            fused_head::<1, RERANK_GROUPS, false>(Isa::Avx2, &input, &[1.0; N - 1], &mut logits, rows, 0, &packets)
                .unwrap();
            fused_head::<1, RERANK_GROUPS, true>(Isa::Avx2, &input, &[0.25; 2 * N - 1], &mut fresh, rows, 0, &wide)
                .unwrap();
        }
        for (r, row) in input.chunks_exact_mut(4 * K).enumerate() {
            row[r % 4 * K + 3] += 0.25;
        }
        // SAFETY: AVX2 was checked above.
        unsafe {
            linear::<2, 1>(Isa::Avx2, &input, &[1.0; 4 * K], &mut pred_scores, (rows, 4 * K, N), &packets).unwrap();
            fused_head::<2, 1, false>(Isa::Avx2, &input, &[1.0; N - 1], &mut pred_logits, rows, 0, &packets).unwrap();
        }
        for (r, row) in scores.chunks_exact(N).enumerate() {
            for (j, &score) in row.iter().enumerate() {
                let w = weights[0][j];
                let dot = 127.0 * f32::from(w[0]) + (r + 1) as f32 * f32::from(w[3]);
                assert_eq!(score, 0.5 + dot);
                assert_eq!(pred_scores[r * N + j], 0.5 + dot + 0.25 * f32::from(w[3]));
            }
            assert_eq!(&logits[r * (N - 1)..][..N - 1], &row[..N - 1]);
            assert_eq!(&pred_logits[r * (N - 1)..][..N - 1], &pred_scores[r * N..][..N - 1]);
            for (j, &value) in fresh[r * (2 * N - 1)..][..2 * N - 1].iter().enumerate() {
                assert_eq!(value, (row[j % N] - 0.5) * 0.25);
            }
        }
    }
}
