use super::dual::{Dual, MIN_ROWS};
use super::scratch::{ScratchBuf, ScratchBufU8};
use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::{
    bias_rows_into, check_gemm_q8, gelu_into, gemm_kernel, gemm_strided_kernel, kernel_name, layer_norm_into,
    restore_rows_strided, restore_rows_with, selected_kernel,
};
use crate::tinylm::compute::onednn::{Columns, linear_stride};
use crate::tinylm::inference::{Q8_TILE_ROWS, Scratch, ensure_len, mul_checked};
use crate::tinylm::load::TinyLm;
use crate::tinylm::trace;
use crate::tinylm::weights::{Matrix, Weights};
use crate::tinylm::{Backend, TinyLmError};

impl TinyLm {
    fn logits_chunk<'a>(&'a self, buf: &'a mut ScratchBufU8, off: usize, len: usize) -> &'a [u8] {
        if let Some(map) = self.raw.mapped() {
            return map
                .get(off..off.saturating_add(len))
                .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
        }
        let bytes = buf.ensure_len(len);
        let t = trace::start();
        self.raw.read_exact_at(off, bytes);
        if t.is_some() {
            let elapsed = trace::elapsed_us(t);
            trace::record(|st| {
                st.logits_q8_read_us += elapsed;
                st.logits_q8_read_bytes += len as u64;
            });
        }
        bytes
    }

    pub(super) fn replay_logit(
        &self,
        be: Backend,
        hidden: &[f32],
        (row, m): (usize, usize),
        target: usize,
        (ln, big): (&mut ScratchBuf, &mut ScratchBuf),
    ) -> Result<f32, TinyLmError> {
        cancel::check()?;
        let Weights::Q8 { at, scales } = &self.emb.w else { return Err(TinyLmError::Format) };
        let (k, n) = (self.d, self.v);
        let base = target / Q8_TILE_ROWS * Q8_TILE_ROWS;
        let count = (n - base).min(Q8_TILE_ROWS);
        let mut loan = self.borrow_weight_scratch();
        let ws = loan.as_mut();
        let q = self.logits_chunk(&mut ws.q_buf, *at + base * k, mul_checked(count, k));
        let t = trace::start();
        let tile = ws.f32_tile.ensure_len(q.len());
        let kernel = self.plain_kernel();
        let restore = if be == Backend::OneDnn { selected_kernel() } else { kernel };
        restore_rows_with(restore, q, &scales[base..base + count], k, tile);

        // GEMV and GEMM may round differently. Keep the original height, strides and row position.
        let a = ensure_len(ln, mul_checked(m, k));
        a.fill(0.);
        a[row * k..][..k].copy_from_slice(hidden);
        let c = ensure_len(big, mul_checked(m, n));
        for dst in c.chunks_exact_mut(n) {
            dst[base..base + count].fill(0.);
        }
        if be == Backend::OneDnn {
            let od = self.runtime.onednn().ok_or(TinyLmError::Format)?;
            od.sgemm_strided(a, 0, k, tile, k, &mut Columns::new(c, n), base, (m, k, count), true);
        } else {
            let ran = gemm_strided_kernel(kernel, a, 0, k, tile, c, base, n, (m, k, count), true);
            assert!(ran, "the selected kernel is one this CPU has");
        }
        if t.is_some() {
            let elapsed = trace::elapsed_us(t);
            trace::record(|st| st.logits_gemm_us += elapsed);
        }
        Ok(c[row * n + target])
    }

    /// Writes the final-LayerNorm hidden states (B * T rows of d) of the padded batch `ids` (B * T)
    /// with real lengths `lens` into `scratch.ln[..ids.len() * d]`.
    /// Attention only runs for real positions and only looks backwards (the causal mask); padded rows are never read.
    pub(in crate::tinylm) fn hidden(
        &self,
        be: Backend,
        ids: &[u32],
        lens: &[usize],
        t: usize,
        scratch: &mut Scratch,
    ) -> Result<(), TinyLmError> {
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
            cancel::check()?;
            {
                let (qkv, att) = seg0.split_at_mut(mul_checked(3, rd));
                bias_rows_into(&l.qkv_b, rows, qkv);
                let t_ln = trace::start();
                layer_norm_into(x, &l.ln1_w, &l.ln1_b, ln);
                if t_ln.is_some() {
                    let dt = trace::elapsed_us(t_ln);
                    trace::record(|st| st.layernorm_us += dt);
                }
                self.mul(be, ln, &l.qkv_w, qkv, (rows, d, 3 * d))?;
                cancel::check()?;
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
                cancel::check()?;
                bias_rows_into(&l.proj_b, rows, proj);
                self.mul(be, att, &l.proj_w, proj, (rows, d, d))?;
                x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
            }
            cancel::check()?;
            bias_rows_into(&l.fc1_b, rows, fc1);
            let t_ln2 = trace::start();
            layer_norm_into(x, &l.ln2_w, &l.ln2_b, ln);
            if t_ln2.is_some() {
                let dt = trace::elapsed_us(t_ln2);
                trace::record(|st| st.layernorm_us += dt);
            }
            self.mul(be, ln, &l.fc1_w, fc1, (rows, d, 4 * d))?;
            cancel::check()?;
            let t_gelu = trace::start();
            Self::gelu(be, fc1, seg0, tanh_buf)?;
            if t_gelu.is_some() {
                let dt = trace::elapsed_us(t_gelu);
                trace::record(|st| st.gelu_us += dt);
            }
            cancel::check()?;
            bias_rows_into(&l.fc2_b, rows, proj);
            self.mul(be, fc1, &l.fc2_w, proj, (rows, 4 * d, d))?;
            x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
        }
        let t_lnf = trace::start();
        layer_norm_into(x, &self.lnf_w, &self.lnf_b, ln);
        if t_lnf.is_some() {
            let dt = trace::elapsed_us(t_lnf);
            trace::record(|st| st.layernorm_us += dt);
        }
        Ok(())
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
                let kernel = self.plain_kernel();
                if d <= 512 {
                    let mut row_q = [0u8; 512];
                    let dst = &mut row_q[..d];
                    self.raw.read_exact_at(off, dst);
                    restore_rows_with(kernel, dst, &scales[id..id + 1], d, out);
                } else {
                    let mut row_q = vec![0u8; d];
                    self.raw.read_exact_at(off, &mut row_q);
                    restore_rows_with(kernel, &row_q, &scales[id..id + 1], d, out);
                }
            }
        }
    }

    pub(in crate::tinylm) fn mul(
        &self,
        be: Backend,
        a: &[f32],
        w: &Matrix,
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
    ) -> Result<(), TinyLmError> {
        self.mul_with_worker::<2>(be, a, w, c, (m, k, n), None)
    }

    pub(in crate::tinylm) fn mul_with_worker<const AVX2_PASSES: usize>(
        &self,
        be: Backend,
        a: &[f32],
        w: &Matrix,
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
        dual: Option<&mut Dual<'_>>,
    ) -> Result<(), TinyLmError> {
        let dual = dual.filter(|_| m >= MIN_ROWS);
        let (at, scales) = match &w.w {
            Weights::Q8 { at, scales } => (*at, scales),
            Weights::F32(b) => return self.f32_product(be, a, b, c, (m, k, n), false, dual),
        };
        if be == Backend::Int8 {
            #[cfg(target_arch = "x86_64")]
            if let crate::tinylm::compute::backend::Runtime::Int8(weights) = &self.runtime {
                return weights.with_linear(self, at, |packets| {
                    let t = trace::start();
                    if let Some(worker) = dual {
                        worker.rows(a, c, (m, k, n), |a, c, rows| {
                            weights.linear::<AVX2_PASSES>(packets, a, scales, c, (rows, k, n))
                        })?;
                        trace::record(|st| st.dual_linear_calls += 1);
                    } else {
                        weights.linear::<AVX2_PASSES>(packets, a, scales, c, (m, k, n))?;
                    }
                    trace::record(|st| {
                        st.kernel = weights.name();
                        st.linear_gemm_us += trace::elapsed_us(t);
                        st.linear_gemm_calls += 1;
                    });
                    Ok(())
                });
            }
            return Err(TinyLmError::Format);
        }
        let n_elems = mul_checked(w.rows, w.cols);
        let mapped = self.raw.mapped();
        let mut loan = self.borrow_weight_scratch();
        let ws = loan.as_mut();
        let q: &[u8] = if let Some(map) = mapped {
            map.get(at..at.saturating_add(n_elems)).unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG))
        } else {
            let q = ws.q_buf.ensure_len(n_elems);
            let t_io = trace::start();
            self.raw.read_exact_at(at, q);
            if t_io.is_some() {
                let dt = trace::elapsed_us(t_io);
                trace::record(|st| {
                    st.linear_q8_read_us += dt;
                    st.linear_q8_read_bytes += n_elems as u64;
                });
            }
            q
        };
        let t_gemm = trace::start();
        let od = if be == Backend::OneDnn { Some(self.runtime.onednn().ok_or(TinyLmError::Format)?) } else { None };
        let kernel = self.plain_kernel();
        check_gemm_q8(a, q, scales, c, (m, k, n), false);
        if let Some(worker) = dual.filter(|_| n >= 2 && n % 2 == 0) {
            worker.linear(od, kernel, a, q, scales, c, &mut ws.f32_tile, (m, k, n))?;
            trace::record(|st| st.dual_linear_calls += 1);
        } else if m > 0 && n > 0 {
            let stride = if od.is_some() { linear_stride(m, n) } else { n };
            for p0 in (0..k).step_by(Q8_TILE_ROWS) {
                cancel::check()?;
                let p1 = (p0 + Q8_TILE_ROWS).min(k);
                let kb = p1 - p0;
                let tile = ws.f32_tile.ensure_len(mul_checked(kb, stride));
                if let Some(od) = od {
                    restore_rows_strided(&q[p0 * n..p1 * n], &scales[p0..p1], n, tile, stride);
                    od.sgemm_strided(a, p0, k, tile, stride, &mut Columns::new(c, n), 0, (m, kb, n), false);
                } else {
                    restore_rows_with(kernel, &q[p0 * n..p1 * n], &scales[p0..p1], n, tile);
                    let ran = gemm_strided_kernel(kernel, a, p0, k, tile, c, 0, n, (m, kb, n), false);
                    assert!(ran, "the selected kernel is one this CPU has");
                }
            }
        }
        if t_gemm.is_some() {
            let dt = trace::elapsed_us(t_gemm);
            let active_kernel = if od.is_some() { "onednn" } else { kernel_name(kernel) };
            trace::record(|st| {
                st.kernel = active_kernel;
                st.linear_gemm_us += dt;
                st.linear_gemm_calls += 1;
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn f32_product(
        &self,
        be: Backend,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        (m, k, n): (usize, usize, usize),
        transpose: bool,
        dual: Option<&mut Dual<'_>>,
    ) -> Result<(), TinyLmError> {
        let od = if be == Backend::OneDnn { Some(self.runtime.onednn().ok_or(TinyLmError::Format)?) } else { None };
        let kernel = self.plain_kernel();
        let run = |a: &[f32], c: &mut [f32], rows| {
            if let Some(od) = od {
                od.sgemm_strided(
                    a,
                    0,
                    k,
                    b,
                    if transpose { k } else { n },
                    &mut Columns::new(c, n),
                    0,
                    (rows, k, n),
                    transpose,
                );
            } else {
                let ran = gemm_kernel(kernel, a, b, c, (rows, k, n), transpose);
                assert!(ran, "the selected kernel is one this CPU has");
            }
            Ok(())
        };
        if let Some(worker) = dual { worker.rows(a, c, (m, k, n), run) } else { run(a, c, m) }
    }

    pub(super) fn gelu(be: Backend, x: &mut [f32], u: &mut [f32], t: &mut [f32]) -> Result<(), TinyLmError> {
        if !cancel::active() {
            gelu_into(be, x, u, t);
            return Ok(());
        }
        assert_eq!(u.len(), x.len());
        assert_eq!(t.len(), x.len());
        for start in (0..x.len()).step_by(65536) {
            cancel::check()?;
            let end = (start + 65536).min(x.len());
            gelu_into(be, &mut x[start..end], &mut u[start..end], &mut t[start..end]);
        }
        Ok(())
    }

    /// Logits matrix product `c (m x V) += a (m x d) . emb^T`.
    pub(in crate::tinylm) fn mul_logits(
        &self,
        be: Backend,
        a: &[f32],
        c: &mut [f32],
        dims: (usize, usize, usize),
    ) -> Result<(), TinyLmError> {
        self.mul_logits_with_worker::<false>(be, a, c, dims, None)
    }

    pub(in crate::tinylm) fn mul_logits_with_worker<const RERANK: bool>(
        &self,
        be: Backend,
        a: &[f32],
        c: &mut [f32],
        dims: (usize, usize, usize),
        dual: Option<&mut Dual<'_>>,
    ) -> Result<(), TinyLmError> {
        cancel::check()?;
        if RERANK && be != Backend::Int8 {
            c.fill(0.0);
        }
        let mut dual = dual.filter(|_| dims.0 >= MIN_ROWS);
        match &self.emb.w {
            Weights::F32(b) => {
                let t_g = trace::start();
                self.f32_product(be, a, b, c, dims, true, dual)?;
                if t_g.is_some() {
                    let dt = trace::elapsed_us(t_g);
                    trace::record(|st| st.logits_gemm_us += dt);
                }
            }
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
                    return Ok(());
                }
                if be == Backend::Int8 {
                    #[cfg(target_arch = "x86_64")]
                    if let crate::tinylm::compute::backend::Runtime::Int8(weights) = &self.runtime {
                        return weights.for_each_head(self, |start, packets| {
                            let t = trace::start();
                            if let Some(worker) = dual.as_deref() {
                                worker.rows(a, c, dims, |a, c, rows| {
                                    weights.logits::<RERANK>(a, scales, c, rows, start, packets)
                                })?;
                                trace::record(|st| st.dual_logits_calls += 1);
                            } else {
                                weights.logits::<RERANK>(a, scales, c, m, start, packets)?;
                            }
                            trace::record(|st| st.logits_gemm_us += trace::elapsed_us(t));
                            Ok(())
                        });
                    }
                    return Err(TinyLmError::Format);
                }
                let od =
                    if be == Backend::OneDnn { Some(self.runtime.onednn().ok_or(TinyLmError::Format)?) } else { None };
                let kernel = self.plain_kernel();
                let restore_kernel = if od.is_some() { selected_kernel() } else { kernel };
                let per = Q8_TILE_ROWS;
                let chunk_rows = if self.raw.mapped().is_some() && od.is_some() && dual.is_some() {
                    n
                } else {
                    let limit = ((512usize << 10) / k.max(1)).clamp(per, 1024);
                    (limit / per) * per
                };
                let mut loan = self.borrow_weight_scratch();
                let ws = loan.as_mut();
                for chunk0 in (0..n).step_by(chunk_rows) {
                    cancel::check()?;
                    let cur_rows = (n - chunk0).min(chunk_rows);
                    let len = mul_checked(cur_rows, k);
                    let off = at
                        .checked_add(mul_checked(chunk0, k))
                        .unwrap_or_else(|| panic!("{}", crate::block_cache::IO_PANIC_MSG));
                    let q_chunk = self.logits_chunk(&mut ws.q_buf, off, len);
                    let t_g = trace::start();
                    if let Some(worker) = dual.as_deref_mut().filter(|_| cur_rows >= 2 * per) {
                        worker.logits(
                            od,
                            kernel,
                            a,
                            q_chunk,
                            &scales[chunk0..chunk0 + cur_rows],
                            c,
                            &mut ws.f32_tile,
                            dims,
                            chunk0,
                        )?;
                        trace::record(|st| st.dual_logits_calls += 1);
                    } else {
                        for local_r0 in (0..cur_rows).step_by(per) {
                            cancel::check()?;
                            let local_r1 = (local_r0 + per).min(cur_rows);
                            let r0 = chunk0 + local_r0;
                            let r1 = chunk0 + local_r1;
                            let rows_in_tile = local_r1 - local_r0;
                            let t = ws.f32_tile.ensure_len(mul_checked(rows_in_tile, k));
                            restore_rows_with(
                                restore_kernel,
                                &q_chunk[local_r0 * k..local_r1 * k],
                                &scales[r0..r1],
                                k,
                                t,
                            );
                            if let Some(od) = od {
                                od.sgemm_strided(
                                    a,
                                    0,
                                    k,
                                    t,
                                    k,
                                    &mut Columns::new(c, n),
                                    r0,
                                    (m, k, rows_in_tile),
                                    true,
                                );
                            } else {
                                let ran = gemm_strided_kernel(kernel, a, 0, k, t, c, r0, n, (m, k, rows_in_tile), true);
                                assert!(ran, "the selected kernel is one this CPU has");
                            }
                        }
                    }
                    if t_g.is_some() {
                        let dt = trace::elapsed_us(t_g);
                        trace::record(|st| st.logits_gemm_us += dt);
                    }
                }
            }
        }
        Ok(())
    }
}
