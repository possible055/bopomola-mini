const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

fn compress(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    #[cfg(target_arch = "x86_64")]
    if x86::available() {
        // SAFETY: `available` checked every feature the function enables.
        return unsafe { x86::compress(h, blocks) };
    }
    compress_scalar(h, blocks);
}

fn compress_scalar(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = *h;
        for (&k, &wi) in K.iter().zip(&w) {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(wi);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let t2 = s0.wrapping_add((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(v[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::K;
    use std::arch::x86_64::*;

    pub(super) fn available() -> bool {
        std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
    }

    #[inline]
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    fn load(x: &[u32; 4]) -> __m128i {
        // SAFETY: the reference covers the 16 bytes read; the load is unaligned.
        unsafe { _mm_loadu_si128(x.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    fn store(x: &mut [u32; 4], v: __m128i) {
        // SAFETY: the reference covers the 16 bytes written and is exclusive; the store is unaligned.
        unsafe { _mm_storeu_si128(x.as_mut_ptr().cast(), v) }
    }

    #[inline]
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    fn load_be(x: &[u8; 16]) -> __m128i {
        // SAFETY: the reference covers the 16 bytes read; the load is unaligned.
        let bytes = unsafe { _mm_loadu_si128(x.as_ptr().cast()) };
        _mm_shuffle_epi8(bytes, _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203))
    }

    /// The SHA instructions keep the state as (a b e f) and (c d g h); `w` is a ring of the last 16 schedule words.
    #[target_feature(enable = "sha,ssse3,sse4.1")]
    pub(super) fn compress(h: &mut [u32; 8], blocks: &[[u8; 64]]) {
        let (k, _) = K.as_chunks::<4>();
        let (state, _) = h.as_chunks_mut::<4>();
        let badc = _mm_shuffle_epi32::<0xB1>(load(&state[0]));
        let hgfe = _mm_shuffle_epi32::<0x1B>(load(&state[1]));
        let mut abef = _mm_alignr_epi8::<8>(badc, hgfe);
        let mut cdgh = _mm_blend_epi16::<0xF0>(hgfe, badc);
        for block in blocks {
            let (b, _) = block.as_chunks::<16>();
            let mut w = [load_be(&b[0]), load_be(&b[1]), load_be(&b[2]), load_be(&b[3])];
            let (abef0, cdgh0) = (abef, cdgh);
            for (r, k) in k.iter().enumerate() {
                let i = r % 4;
                if r >= 4 {
                    let (w1, w2, w3) = (w[(i + 1) % 4], w[(i + 2) % 4], w[(i + 3) % 4]);
                    let x = _mm_add_epi32(_mm_sha256msg1_epu32(w[i], w1), _mm_alignr_epi8::<4>(w3, w2));
                    w[i] = _mm_sha256msg2_epu32(x, w3);
                }
                let wk = _mm_add_epi32(w[i], load(k));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk));
            }
            abef = _mm_add_epi32(abef, abef0);
            cdgh = _mm_add_epi32(cdgh, cdgh0);
        }
        let feba = _mm_shuffle_epi32::<0x1B>(abef);
        let dchg = _mm_shuffle_epi32::<0xB1>(cdgh);
        store(&mut state[0], _mm_blend_epi16::<0xF0>(feba, dchg));
        store(&mut state[1], _mm_alignr_epi8::<8>(dchg, feba));
    }
}

/// Streaming SHA-256 (FIPS 180-4); the workspace has no hashing crate.
/// Accumulates byte count in `u64` with checked bit-length conversion for 32-bit (`i686`) safety.
pub(crate) struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    pub(crate) fn new() -> Self {
        Self {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.checked_add(data.len() as u64).expect("SHA-256 input length overflow");
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                compress(&mut self.h, std::slice::from_ref(&self.buf));
                self.buf_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<64>();
        compress(&mut self.h, chunks);
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub(crate) fn finish(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.checked_mul(8).expect("SHA-256 bit length overflow");
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            compress(&mut self.h, std::slice::from_ref(&self.buf));
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut self.h, std::slice::from_ref(&self.buf));
        let mut out = [0u8; 32];
        for (o, x) in out.chunks_exact_mut(4).zip(self.h) {
            o.copy_from_slice(&x.to_be_bytes());
        }
        out
    }

    pub(crate) fn finish_hex(self) -> String {
        self.finish().iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// SHA-256 as lowercase hex (FIPS 180-4); the workspace has no hashing crate.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut s = Sha256::new();
    s.update(data);
    s.finish_hex()
}

/// SHA-256 (FIPS 180-4), the 32 bytes.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    sha256_zeroed(data, 0..0)
}

/// SHA-256 of `data` with the bytes at `zero` read as zeros, without copying `data`: the content hash of a `lexicon-core.sjlx` (its hash
/// field zeroed; docs/spec/lexicon-binary.md §3).
pub(crate) fn sha256_zeroed(data: &[u8], zero: std::ops::Range<usize>) -> [u8; 32] {
    let mut s = Sha256::new();
    let z0 = zero.start.min(data.len());
    let z1 = zero.end.min(data.len());
    if z0 >= z1 {
        s.update(data);
    } else {
        const ZEROS: [u8; 64] = [0u8; 64];
        s.update(&data[..z0]);
        let mut rem = z1 - z0;
        while rem > 0 {
            let take = rem.min(ZEROS.len());
            s.update(&ZEROS[..take]);
            rem -= take;
        }
        s.update(&data[z1..]);
    }
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_kernels_give_the_standard_digest() {
        let mut block = [0u8; 64];
        block[..4].copy_from_slice(b"abc\x80");
        block[63] = 24;
        let want = [0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad];
        let mut scalar = Sha256::new().h;
        compress_scalar(&mut scalar, &[block]);
        assert_eq!(scalar, want);

        let bytes: Vec<u8> = (0..64 * 9 + 1).map(|i| (i * i / 7) as u8).collect();
        let (blocks, _) = bytes[1..].as_chunks::<64>();
        for n in 0..=blocks.len() {
            let (mut fast, mut scalar) = (want, want);
            compress(&mut fast, &blocks[..n]);
            compress_scalar(&mut scalar, &blocks[..n]);
            assert_eq!(fast, scalar, "{n} blocks");
        }
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
