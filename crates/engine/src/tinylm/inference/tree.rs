use super::dual::Dual;
use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::{bias_rows_into, layer_norm_into, logit_norm};
use crate::tinylm::inference::{Scratch, ensure_len, mul_checked};
use crate::tinylm::load::TinyLm;
use crate::tinylm::trace;
use crate::tinylm::{ActiveBackend, Backend, LN10, MAX_CTX, TinyLmError};
use std::collections::HashMap;

const AVX2_RERANK_PASSES: usize = 1;
// Keep each split on a full SIMD vector so only the final chunk can use the scalar tanh tail.
const GELU_BLOCK: usize = 1024;

struct TreeNode {
    parent: Option<usize>,
    depth: usize,
    tok: u32,
    logits_row: Option<usize>,
}

struct PrefixTree {
    nodes: Vec<TreeNode>,
    anc_off: Vec<usize>,
    anc_flat: Vec<usize>,
    scored_nodes: Vec<usize>,
    cand_edges: Vec<Vec<(usize, usize)>>,
}

fn build_prefix_tree(seqs: &[(Vec<u32>, usize)]) -> PrefixTree {
    let mut nodes: Vec<TreeNode> = Vec::new();
    let mut lookup: HashMap<(u32, u32), usize> = HashMap::new();
    let mut scored_nodes: Vec<usize> = Vec::new();
    let mut cand_edges = Vec::with_capacity(seqs.len());

    for (q, st) in seqs {
        if q.len() <= *st {
            cand_edges.push(Vec::new());
            continue;
        }
        let mut edges = Vec::with_capacity(q.len() - st);
        let mut parent: Option<usize> = None;
        for pos in 0..q.len() - 1 {
            let tok = q[pos];
            let key = (parent.map_or(u32::MAX, |p| p as u32), tok);
            let ni = match lookup.get(&key) {
                Some(&idx) => idx,
                None => {
                    let idx = nodes.len();
                    nodes.push(TreeNode { parent, depth: pos, tok, logits_row: None });
                    lookup.insert(key, idx);
                    idx
                }
            };
            if pos + 1 >= *st {
                let lrow = match nodes[ni].logits_row {
                    Some(r) => r,
                    None => {
                        let r = scored_nodes.len();
                        nodes[ni].logits_row = Some(r);
                        scored_nodes.push(ni);
                        r
                    }
                };
                edges.push((lrow, q[pos + 1] as usize));
            }
            parent = Some(ni);
        }
        cand_edges.push(edges);
    }

    let n_nodes = nodes.len();
    let mut anc_off = Vec::with_capacity(n_nodes + 1);
    let mut anc_flat = Vec::new();
    for ni in 0..n_nodes {
        anc_off.push(anc_flat.len());
        let len = nodes[ni].depth + 1;
        let start = anc_flat.len();
        anc_flat.resize(start + len, 0);
        let mut cur = ni;
        for slot in (0..len).rev() {
            anc_flat[start + slot] = cur;
            if let Some(p) = nodes[cur].parent {
                cur = p;
            }
        }
    }
    anc_off.push(anc_flat.len());

    PrefixTree { nodes, anc_off, anc_flat, scored_nodes, cand_edges }
}

fn layer_norm(dual: Option<&Dual<'_>>, x: &[f32], w: &[f32], b: &[f32], dst: &mut [f32]) -> Result<(), TinyLmError> {
    Dual::map_rows(dual, dst, w.len(), |start, out| {
        layer_norm_into(&x[start * w.len()..][..out.len()], w, b, out);
        Ok(())
    })
}

impl TinyLm {
    pub(in crate::tinylm) fn prefix_tree_ll(
        &self,
        be: Backend,
        seqs: &[(Vec<u32>, usize)],
        scratch: &mut Scratch,
        between_passes: impl FnOnce(),
    ) -> Result<Vec<f64>, TinyLmError> {
        let tree = build_prefix_tree(seqs);
        let n_nodes = tree.nodes.len();
        let n_scored = tree.scored_nodes.len();
        if n_nodes == 0 || n_scored == 0 {
            return Ok(vec![0.0; seqs.len()]);
        }

        let (d, h) = (self.d, self.n_head);
        let dh = d / h;
        let scale = (dh as f32).sqrt();
        let rd = mul_checked(n_nodes, d);
        let big_need = mul_checked(8, rd);

        // The tree does not need the prediction path's K/V buffer.
        let mut dual = Dual::borrow(&self.worker, &mut scratch.kv, n_nodes);
        let t_p1 = trace::start();
        let x = ensure_len(&mut scratch.x, rd);
        let ln = ensure_len(&mut scratch.ln, rd);
        let proj = ensure_len(&mut scratch.proj, rd);
        let big = ensure_len(&mut scratch.big, big_need);

        let t_emb = trace::start();
        let mut emb_tmp = vec![0f32; d];
        for (ni, node) in tree.nodes.iter().enumerate() {
            self.emb_row(node.tok as usize, &mut emb_tmp);
            let p = &self.pos[node.depth * d..][..d];
            x[ni * d..(ni + 1) * d].iter_mut().zip(emb_tmp.iter().zip(p)).for_each(|(o, (a, b))| *o = a + b);
        }
        if t_emb.is_some() {
            let dt = trace::elapsed_us(t_emb);
            trace::record(|st| st.emb_us += dt);
        }

        let (seg0, fc1) = big.split_at_mut(mul_checked(4, rd));

        for l in &self.layers {
            cancel::check()?;
            {
                let (qkv, att) = seg0.split_at_mut(mul_checked(3, rd));
                bias_rows_into(&l.qkv_b, n_nodes, qkv);
                let t_ln = trace::start();
                layer_norm(dual.as_ref(), x, &l.ln1_w, &l.ln1_b, ln)?;
                if t_ln.is_some() {
                    let dt = trace::elapsed_us(t_ln);
                    trace::record(|st| st.layernorm_us += dt);
                }
                self.mul_with_worker::<AVX2_RERANK_PASSES>(be, ln, &l.qkv_w, qkv, (n_nodes, d, 3 * d), dual.as_mut())?;
                cancel::check()?;

                let t_att = trace::start();
                Dual::map_rows(dual.as_ref(), att, d, |start, att| {
                    let mut s = [0f32; MAX_CTX];
                    att.fill(0.0);
                    for hd in 0..h {
                        let hd_off = hd * dh;
                        for (i, row) in att.chunks_exact_mut(d).enumerate() {
                            let ni = start + i;
                            let chain = &tree.anc_flat[tree.anc_off[ni]..tree.anc_off[ni + 1]];
                            let q = &qkv[ni * 3 * d + hd_off..][..dh];
                            for (tj, &aj) in chain.iter().enumerate() {
                                let k = &qkv[aj * 3 * d + d + hd_off..][..dh];
                                s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                            }
                            let len = chain.len();
                            let m = s[..len].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            s[..len].iter_mut().for_each(|e| *e = (*e - m).exp());
                            let sum: f32 = s[..len].iter().sum();
                            let o = &mut row[hd_off..][..dh];
                            for (tj, &aj) in chain.iter().enumerate() {
                                let v = &qkv[aj * 3 * d + 2 * d + hd_off..][..dh];
                                o.iter_mut().zip(v).for_each(|(o, v)| *o += s[tj] / sum * v);
                            }
                        }
                    }
                    Ok(())
                })?;
                if t_att.is_some() {
                    let dt = trace::elapsed_us(t_att);
                    trace::record(|st| st.attn_us += dt);
                }
                cancel::check()?;
                bias_rows_into(&l.proj_b, n_nodes, proj);
                self.mul_with_worker::<AVX2_RERANK_PASSES>(be, att, &l.proj_w, proj, (n_nodes, d, d), dual.as_mut())?;
                x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
            }
            cancel::check()?;
            bias_rows_into(&l.fc1_b, n_nodes, fc1);
            let t_ln2 = trace::start();
            layer_norm(dual.as_ref(), x, &l.ln2_w, &l.ln2_b, ln)?;
            if t_ln2.is_some() {
                let dt = trace::elapsed_us(t_ln2);
                trace::record(|st| st.layernorm_us += dt);
            }
            self.mul_with_worker::<AVX2_RERANK_PASSES>(be, ln, &l.fc1_w, fc1, (n_nodes, d, 4 * d), dual.as_mut())?;
            cancel::check()?;
            let t_gelu = trace::start();
            Dual::map_rows(dual.as_ref(), fc1, GELU_BLOCK, |_, part| {
                let mut u = [0f32; GELU_BLOCK];
                let mut t = [0f32; GELU_BLOCK];
                for chunk in part.chunks_mut(GELU_BLOCK) {
                    let len = chunk.len();
                    Self::gelu(be, chunk, &mut u[..len], &mut t[..len])?;
                }
                Ok(())
            })?;
            if t_gelu.is_some() {
                let dt = trace::elapsed_us(t_gelu);
                trace::record(|st| st.gelu_us += dt);
            }
            cancel::check()?;
            bias_rows_into(&l.fc2_b, n_nodes, proj);
            self.mul_with_worker::<AVX2_RERANK_PASSES>(be, fc1, &l.fc2_w, proj, (n_nodes, 4 * d, d), dual.as_mut())?;
            x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
        }

        let rows_need = mul_checked(n_scored, d);
        let scored_x = &mut proj[..rows_need];
        for (lrow, &ni) in tree.scored_nodes.iter().enumerate() {
            scored_x[lrow * d..(lrow + 1) * d].copy_from_slice(&x[ni * d..(ni + 1) * d]);
        }
        let logits_in = ensure_len(&mut scratch.rows, rows_need);
        let t_lnf = trace::start();
        layer_norm(dual.as_ref(), scored_x, &self.lnf_w, &self.lnf_b, logits_in)?;
        if t_lnf.is_some() {
            let dt = trace::elapsed_us(t_lnf);
            trace::record(|st| st.layernorm_us += dt);
        }
        if t_p1.is_some() {
            let dt = trace::elapsed_us(t_p1);
            trace::record(|st| {
                st.path = "prefix_tree";
                st.forward_calls += 1;
                st.n_cands += seqs.len();
                st.prefix_rows += n_nodes;
                st.pass1_us += dt;
            });
        }

        between_passes();
        cancel::check()?;

        let t_p3 = trace::start();
        let v = self.v;
        let logits_need = mul_checked(n_scored, v);
        let logits = ensure_len(&mut scratch.big, logits_need);
        self.mul_logits_with_worker::<true>(be, logits_in, logits, (n_scored, d, v), dual.as_mut())?;

        let t_sm = trace::start();
        // Two-pass VNNI scores must match the prediction path's scalar normalization.
        let fast = be == Backend::Int8 && self.active_backend() == ActiveBackend::Avx2;
        let mut norms = vec![(0f32, 0f64); n_scored];
        Dual::map_rows(dual.as_ref(), &mut norms, 1, |start, out| {
            let input = &logits[start * v..];
            for (z, norm) in input.chunks_exact(v).zip(out) {
                cancel::check()?;
                *norm = logit_norm(z, fast);
            }
            Ok(())
        })?;
        let mut ll = Vec::with_capacity(seqs.len());
        for edges in tree.cand_edges {
            let mut score = 0.0f64;
            for (row, target) in edges {
                let (m, log_sum) = norms[row];
                score += (f64::from(logits[row * v + target] - m) - log_sum) / LN10;
            }
            ll.push(score);
        }
        if t_p3.is_some() {
            let dt_sm = trace::elapsed_us(t_sm);
            let dt_p3 = trace::elapsed_us(t_p3);
            trace::record(|st| {
                st.logits_rows += n_scored;
                st.softmax_us += dt_sm;
                st.pass3_logits_us += dt_p3;
            });
        }
        Ok(ll)
    }
}
