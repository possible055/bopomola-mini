use crate::tinylm::compute::kernel::{
    bias_rows_into, gelu_into, gemm, gemm_kernel, gemm_q8, layer_norm_into, restore_rows, selected_kernel,
};
use crate::tinylm::compute::rowpool;
use crate::tinylm::inference::{ensure_len, mul_checked, Scratch};
use crate::tinylm::load::TinyLm;
use crate::tinylm::trace;
use crate::tinylm::weights::{Matrix, Weights};
use crate::tinylm::Backend;

impl TinyLm {
    /// Writes the final-LayerNorm hidden states (B * T rows of d) of the padded batch `ids` (B * T)
    /// with real lengths `lens` into `scratch.ln[..ids.len() * d]`.
    /// Attention only runs for real positions and only looks backwards (the causal mask); padded rows are never read.
    pub(in crate::tinylm) fn hidden(&self, be: Backend, ids: &[u32], lens: &[usize], t: usize, scratch: &mut Scratch) {
        let (d, h) = (self.d, self.n_head);
        let (dh, rows) = (d / h, ids.len());
        let rd = mul_checked(rows, d);
        let big_need = mul_checked(12, rd);
        let x = ensure_len(&mut scratch.x, rd);
        let ln = ensure_len(&mut scratch.ln, rd);
        let proj = ensure_len(&mut scratch.proj, rd);
        let big = ensure_len(&mut scratch.big, big_need);

        let t_emb = trace::start();
        let mut e = vec![0f32; d];
        for (r, &id) in ids.iter().enumerate() {
            self.emb_row(id as usize, &mut e);
            let p = &self.pos[r % t * d..][..d];
            x[r * d..(r + 1) * d].iter_mut().zip(e.iter().zip(p)).for_each(|(o, (a, b))| *o = a + b);
        }
        if t_emb.is_some() {
            let dt = trace::elapsed_us(t_emb);
            trace::record(|st| st.emb_us += dt);
        }
        let scale = (dh as f32).sqrt();
        let mut s = vec![0f32; t];
        let (seg0, rest) = big.split_at_mut(mul_checked(4, rd));
        let (fc1, tanh_buf) = rest.split_at_mut(mul_checked(4, rd));
        for l in &self.layers {
            {
                let (qkv, att) = seg0.split_at_mut(mul_checked(3, rd));
                bias_rows_into(&l.qkv_b, rows, qkv);
                let t_ln = trace::start();
                layer_norm_into(x, &l.ln1_w, &l.ln1_b, ln);
                if t_ln.is_some() {
                    let dt = trace::elapsed_us(t_ln);
                    trace::record(|st| st.layernorm_us += dt);
                }
                self.mul(be, ln, &l.qkv_w, qkv, (rows, d, 3 * d), false);
                let t_att = trace::start();
                att.fill(0.0);
                for (b, &len) in lens.iter().enumerate() {
                    for hd in 0..h {
                        for ti in 0..len {
                            let q = &qkv[(b * t + ti) * 3 * d + hd * dh..][..dh];
                            for tj in 0..=ti {
                                let k = &qkv[(b * t + tj) * 3 * d + d + hd * dh..][..dh];
                                s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                            }
                            let m = s[..=ti].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            // Scalar exp on both paths: at most ctx values per row, where a vForce call per row costs more than it saves.
                            s[..=ti].iter_mut().for_each(|e| *e = (*e - m).exp());
                            let sum: f32 = s[..=ti].iter().sum();
                            let o = &mut att[(b * t + ti) * d + hd * dh..][..dh];
                            for tj in 0..=ti {
                                let v = &qkv[(b * t + tj) * 3 * d + 2 * d + hd * dh..][..dh];
                                o.iter_mut().zip(v).for_each(|(o, v)| *o += s[tj] / sum * v);
                            }
                        }
                    }
                }
                if t_att.is_some() {
                    let dt = trace::elapsed_us(t_att);
                    trace::record(|st| st.attn_us += dt);
                }
                bias_rows_into(&l.proj_b, rows, proj);
                self.mul(be, att, &l.proj_w, proj, (rows, d, d), false);
                x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
            }
            bias_rows_into(&l.fc1_b, rows, fc1);
            let t_ln2 = trace::start();
            layer_norm_into(x, &l.ln2_w, &l.ln2_b, ln);
            if t_ln2.is_some() {
                let dt = trace::elapsed_us(t_ln2);
                trace::record(|st| st.layernorm_us += dt);
            }
            self.mul(be, ln, &l.fc1_w, fc1, (rows, d, 4 * d), false);
            let t_gelu = trace::start();
            gelu_into(be, fc1, seg0, tanh_buf);
            if t_gelu.is_some() {
                let dt = trace::elapsed_us(t_gelu);
                trace::record(|st| st.gelu_us += dt);
            }
            bias_rows_into(&l.fc2_b, rows, proj);
            self.mul(be, fc1, &l.fc2_w, proj, (rows, 4 * d, d), false);
            x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
        }
        let t_lnf = trace::start();
        layer_norm_into(x, &self.lnf_w, &self.lnf_b, ln);
        if t_lnf.is_some() {
            let dt = trace::elapsed_us(t_lnf);
            trace::record(|st| st.layernorm_us += dt);
        }
    }

    /// Row `id` of the embedding (d values) into `out`. An int8 embedding reads just that one row
    /// (`d` bytes) via positioned I/O and restores it (`SEC-09`, `SEC-3B-01`).
    pub(in crate::tinylm) fn emb_row(&self, id: usize, out: &mut [f32]) {
        let d = self.d;
        match &self.emb.w {
            Weights::F32(w) => out.copy_from_slice(&w[id * d..][..d]),
            Weights::Q8 { at, scales } => {
                let off = at
                    .checked_add(mul_checked(id, d))
                    .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                if d <= 512 {
                    let mut row_q = [0u8; 512];
                    let dst = &mut row_q[..d];
                    self.raw.read_exact_at(off, dst);
                    restore_rows(dst, &scales[id..id + 1], d, out);
                } else {
                    let mut row_q = vec![0u8; d];
                    self.raw.read_exact_at(off, &mut row_q);
                    restore_rows(&row_q, &scales[id..id + 1], d, out);
                }
            }
        }
    }

    /// c (m x n) += a (m x k) . w, as `gemm` with the matrix `w` (k x n, or n x k transposed when `trans_b`).
    /// Mode A unified streaming (`SEC-3B-01`, `SEC-3B-05`): reads Q8 bytes via positioned I/O into
    /// `WeightScratchSlot::q_buf` (reclaimed by `trim_memory()`), restores column blocks into `w_f32` on Apple
    /// Accelerate (`mul_cols`; a split f32 matrix goes through it too and an unsplit one makes the same single `gemm` call, so
    /// the two forms give the same bits), or runs
    /// unchanged `gemm_q8`/`rowpool::gemm_q8` on `Backend::Plain`.
    pub(in crate::tinylm) fn mul(
        &self,
        be: Backend,
        a: &[f32],
        w: &Matrix,
        c: &mut [f32],
        dims: (usize, usize, usize),
        trans_b: bool,
    ) {
        match &w.w {
            Weights::F32(b) => gemm(be, a, b, c, dims, trans_b),
            Weights::Q8 { at, scales } => {
                let n_elems = mul_checked(w.rows, w.cols);
                if let Some(map) = self.raw.mapped() {
                    let q = map
                        .get(*at..at.checked_add(n_elems).unwrap_or(usize::MAX))
                        .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                    return self.mul_mapped(be, a, q, scales, c, dims, trans_b);
                }
                let mut loan = self.borrow_weight_scratch();
                let ws = loan.as_mut();
                let q = ws.q_buf.ensure_len(n_elems);
                let t_io = trace::start();
                self.raw.read_exact_at(*at, q);
                if t_io.is_some() {
                    let dt = trace::elapsed_us(t_io);
                    trace::record(|st| {
                        st.linear_q8_read_us += dt;
                        st.linear_q8_read_bytes += n_elems as u64;
                    });
                }
                let t_gemm = trace::start();
                let ran = match rowpool::current() {
                    Some(pool) if !trans_b && be == Backend::Plain => {
                        pool.gemm_q8(selected_kernel(), a, q, scales, c, dims)
                    }
                    _ => gemm_q8(selected_kernel(), a, q, scales, c, dims, trans_b),
                };
                if t_gemm.is_some() {
                    let dt = trace::elapsed_us(t_gemm);
                    trace::record(|st| {
                        st.linear_gemm_us += dt;
                        st.linear_gemm_calls += 1;
                    });
                }
                // In release too: a kernel that did not run would leave `c` at the bias and pass it on as the result.
                assert!(ran, "the selected kernel is one this CPU has");
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mul_mapped(
        &self,
        be: Backend,
        a: &[f32],
        q: &[u8],
        scales: &[f32],
        c: &mut [f32],
        dims: (usize, usize, usize),
        trans_b: bool,
    ) {
        // docs/spec/semantic-rerank.md §2.4: the not-transposed product splits by rows when this thread is in a pool's scope, on the portable
        // path only.
        let t_gemm = trace::start();
        let ran = match rowpool::current() {
            Some(pool) if !trans_b && be == Backend::Plain => pool.gemm_q8(selected_kernel(), a, q, scales, c, dims),
            _ => gemm_q8(selected_kernel(), a, q, scales, c, dims, trans_b),
        };
        if t_gemm.is_some() {
            let dt = trace::elapsed_us(t_gemm);
            trace::record(|st| {
                st.linear_gemm_us += dt;
                st.linear_gemm_calls += 1;
            });
        }
        // In release too: a kernel that did not run would leave `c` at the bias and pass it on as the result.
        assert!(ran, "the selected kernel is one this CPU has");
    }

    fn mul_logits_mapped(&self, _be: Backend, a: &[f32], c: &mut [f32], dims: (usize, usize, usize)) {
        let w = &self.emb;
        let n_elems = mul_checked(w.rows, w.cols);
        let q_of = |at: usize| -> &[u8] {
            let map = self.raw.mapped().expect("mul_logits_mapped on a mapped model");
            map.get(at..at.saturating_add(n_elems)).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG))
        };
        match &w.w {
            Weights::F32(b) => {
                let t_g = trace::start();
                gemm(Backend::Plain, a, b, c, dims, true);
                if t_g.is_some() {
                    let dt = trace::elapsed_us(t_g);
                    trace::record(|st| st.logits_gemm_us += dt);
                }
            }
            Weights::Q8 { at, scales } => {
                let t_g = trace::start();
                let ran = gemm_q8(selected_kernel(), a, q_of(*at), scales, c, dims, true);
                if t_g.is_some() {
                    let dt = trace::elapsed_us(t_g);
                    trace::record(|st| st.logits_gemm_us += dt);
                }
                assert!(ran, "the selected kernel is one this CPU has");
            }
        }
    }

    /// Logits matrix product `c (m x V) += a (m x d) . emb^T`.
    pub(in crate::tinylm) fn mul_logits(&self, be: Backend, a: &[f32], c: &mut [f32], dims: (usize, usize, usize)) {
        if self.raw.mapped().is_some() {
            return self.mul_logits_mapped(be, a, c, dims);
        }
        // Portable / Backend::Plain path: stream Q8 `emb` in `per`-aligned chunks with inner `per`-row
        // tiles directly into `c` (zero `c_chunk`, 0 ULP bit-identical to `gemm_q8`, `SEC-3B-05`).
        match &self.emb.w {
            Weights::F32(b) => gemm(Backend::Plain, a, b, c, dims, true),
            Weights::Q8 { at, scales } => {
                let (m, k, n) = dims;
                assert!(
                    m.checked_mul(k) == Some(a.len())
                        && m.checked_mul(n) == Some(c.len())
                        && self.emb.rows == n
                        && self.emb.cols == k
                        && scales.len() == n,
                    "gemm: matrix lengths do not match"
                );
                if m == 0 || n == 0 {
                    return;
                }
                let kernel = selected_kernel();
                let per = (32_768 / k.max(1)).clamp(1, 32);
                let chunk_rows_raw = ((512usize << 10) / k.max(1)).clamp(per, 1024);
                let chunk_rows = (chunk_rows_raw / per) * per;
                let mut loan = self.borrow_weight_scratch();
                let q_buf = loan.as_mut().q_buf.ensure_len(mul_checked(chunk_rows, k));
                let mut tile = vec![0f32; mul_checked(per, k)];
                for chunk0 in (0..n).step_by(chunk_rows) {
                    let cur_rows = (n - chunk0).min(chunk_rows);
                    let q_chunk = &mut q_buf[..mul_checked(cur_rows, k)];
                    let off = at
                        .checked_add(mul_checked(chunk0, k))
                        .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                    let t_io = trace::start();
                    self.raw.read_exact_at(off, q_chunk);
                    if t_io.is_some() {
                        let dt = trace::elapsed_us(t_io);
                        let bytes = q_chunk.len() as u64;
                        trace::record(|st| {
                            st.logits_q8_read_us += dt;
                            st.logits_q8_read_bytes += bytes;
                        });
                    }
                    let t_g = trace::start();
                    for local_r0 in (0..cur_rows).step_by(per) {
                        let local_r1 = (local_r0 + per).min(cur_rows);
                        let r0 = chunk0 + local_r0;
                        let r1 = chunk0 + local_r1;
                        let rows_in_tile = local_r1 - local_r0;
                        let t = &mut tile[..rows_in_tile * k];
                        restore_rows(&q_chunk[local_r0 * k..local_r1 * k], &scales[r0..r1], k, t);
                        for i in 0..m {
                            let ran = gemm_kernel(
                                kernel,
                                &a[i * k..][..k],
                                t,
                                &mut c[i * n + r0..i * n + r1],
                                (1, k, rows_in_tile),
                                true,
                            );
                            assert!(ran, "the selected kernel is one this CPU has");
                        }
                    }
                    if t_g.is_some() {
                        let dt = trace::elapsed_us(t_g);
                        trace::record(|st| st.logits_gemm_us += dt);
                    }
                }
            }
        }
    }
}
