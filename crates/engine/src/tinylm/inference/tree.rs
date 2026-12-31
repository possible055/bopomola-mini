use super::dual::Dual;
use super::scratch::ScratchBuf;
use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::{bias_rows_into, layer_norm_into, logit_norm};
use crate::tinylm::inference::{Scratch, ensure_len, mul_checked};
use crate::tinylm::load::TinyLm;
use crate::tinylm::trace;
use crate::tinylm::weights::Weights;
use crate::tinylm::{ActiveBackend, Backend, LN10, MAX_CTX, RerankContext, TOPK, TinyLmError};
use std::collections::HashMap;
use std::sync::Arc;

const AVX2_RERANK_PASSES: usize = 1;
// Keep each split on a full SIMD vector so only the final chunk can use the scalar tanh tail.
const GELU_BLOCK: usize = 1024;
const MAX_STRETCHES: usize = crate::engine::MAX_SYLLABLES / 2;
const MAX_SCORE_TOKENS: usize = 64 * TOPK;
const CACHE_BYTES: usize = (8 << 20) - MAX_STRETCHES * (MAX_SCORE_TOKENS * size_of::<u32>() + TOPK * size_of::<f64>());
const CACHE_ROWS: usize = 128;
const CACHE_MAX_AGE: u8 = 3;

struct TreeNode {
    parent: Option<usize>,
    depth: usize,
    tok: u32,
    logits_row: Option<usize>,
    fresh: Option<usize>,
}

impl TreeNode {
    fn previous_index(&self, previous: &[CachedRow], matched: &[Option<usize>]) -> Option<usize> {
        let parent = match self.parent {
            Some(i) => Some(matched[i]?),
            None => None,
        };
        previous.iter().position(|r| r.parent == parent && r.data.token == self.tok)
    }
}

struct CachedRow {
    age: u8,
    parent: Option<usize>,
    data: Arc<RowData>,
    recent: [(u32, f32); TOPK],
    next: usize,
}

struct RowData {
    token: u32,
    kv: Box<[f32]>,
    // Store the normalized input and original row geometry for Q8, full logits for F32.
    batch: (usize, usize),
    projection: Box<[f32]>,
    norm: (f32, f64),
}

impl CachedRow {
    fn reuse(&self, parent: Option<usize>, age: u8) -> Self {
        Self { parent, age, data: self.data.clone(), recent: self.recent, next: self.next }
    }

    fn remember(&mut self, target: usize, value: f32) {
        self.recent[self.next] = (target as u32, value);
        self.next = (self.next + 1) % TOPK;
    }

    fn target(
        &mut self,
        model: &TinyLm,
        be: Backend,
        target: usize,
        workspace: (&mut ScratchBuf, &mut ScratchBuf),
    ) -> Result<f32, TinyLmError> {
        if matches!(model.emb.w, Weights::F32(_)) {
            return Ok(self.data.projection[target]);
        }
        if let Some((_, value)) = self.recent.iter().find(|(t, _)| *t as usize == target) {
            return Ok(*value);
        }
        let value = if be == Backend::Int8 {
            match &model.runtime {
                #[cfg(target_arch = "x86_64")]
                crate::tinylm::compute::backend::Runtime::Int8(weights) => {
                    weights.target_logit(model, &self.data.projection, target)?
                }
                _ => return Err(TinyLmError::Format),
            }
        } else {
            model.replay_logit(be, &self.data.projection, self.data.batch, target, workspace)?
        };
        self.remember(target, value);
        Ok(value)
    }
}

impl Drop for CachedRow {
    fn drop(&mut self) {
        self.recent.fill((0, 0.0));
        std::hint::black_box(self);
    }
}

impl Drop for RowData {
    fn drop(&mut self) {
        self.token = 0;
        self.kv.fill(0.0);
        self.projection.fill(0.0);
        self.norm = (0.0, 0.0);
        std::hint::black_box(self);
    }
}

struct StretchScores {
    sequences: Vec<(Vec<u32>, usize)>,
    ll: Vec<f64>,
    rows: usize,
}

impl Drop for StretchScores {
    fn drop(&mut self) {
        for (tokens, start) in &mut self.sequences {
            tokens.fill(0);
            *start = 0;
        }
        self.ll.fill(0.0);
        std::hint::black_box(self);
    }
}

pub(super) struct TreeCache {
    pub(super) epoch: u64,
    isa: &'static str,
    backend: Backend,
    rows: Vec<CachedRow>,
    stretches: Vec<Option<StretchScores>>,
}

impl TreeCache {
    fn prepare<'a>(cache: &'a mut Option<Self>, epoch: u64, isa: &'static str, backend: Backend) -> &'a mut Self {
        if cache.as_ref().is_none_or(|c| c.epoch != epoch || c.isa != isa || c.backend != backend) {
            *cache = Some(Self { epoch, isa, backend, rows: Vec::new(), stretches: Vec::new() });
        }
        cache.as_mut().expect("initialized cache")
    }
}

struct PrefixTree {
    nodes: Vec<TreeNode>,
    anc_off: Vec<usize>,
    anc_flat: Vec<usize>,
    scored_nodes: Vec<usize>,
    cand_edges: Vec<Vec<(usize, usize)>>,
}

impl PrefixTree {
    fn reuse(&mut self, model: &TinyLm, previous: &[CachedRow], enabled: bool) -> (Vec<usize>, Vec<CachedRow>) {
        let kv_len = model.layers.len() * 2 * model.d;
        let mut budget = CACHE_BYTES / size_of::<f32>();
        let limit = if enabled { CACHE_ROWS } else { 0 };
        let mut keep = self.nodes.len().min(limit);
        let mut rows = Vec::with_capacity(limit);
        let mut remap = vec![None; previous.len()];
        let mut matched = Vec::with_capacity(keep);
        let mut fresh = Vec::with_capacity(self.nodes.len());
        for (ni, node) in self.nodes.iter_mut().enumerate() {
            let mut hit = None;
            if ni < keep {
                let old = node.previous_index(previous, &matched);
                let scored = node.logits_row.is_some() || old.is_some_and(|i| !previous[i].data.projection.is_empty());
                // Keep the same prefix eviction policy for dense and sparse rows.
                let cost = kv_len + if scored { model.v } else { 0 };
                if cost <= budget {
                    budget -= cost;
                    hit = old;
                } else {
                    keep = ni;
                }
            }
            if let Some(idx) = hit {
                remap[idx] = Some(ni);
            }
            if let Some(idx) = hit.filter(|&i| node.logits_row.is_none() || !previous[i].data.projection.is_empty()) {
                rows.push(previous[idx].reuse(node.parent, 0));
            } else {
                node.fresh = Some(fresh.len());
                fresh.push(ni);
                if ni < keep {
                    rows.push(CachedRow {
                        age: 0,
                        recent: [(u32::MAX, 0.0); TOPK],
                        next: 0,
                        parent: node.parent,
                        data: Arc::new(RowData {
                            token: node.tok,
                            kv: vec![0.0; kv_len].into_boxed_slice(),
                            batch: (0, 0),
                            projection: Box::default(),
                            norm: (0.0, 0.0),
                        }),
                    });
                }
            }
            if ni < keep {
                matched.push(hit);
            }
        }
        // Rows are parent-first. Keep older branches only if their complete prefix survived.
        for (i, row) in previous.iter().enumerate() {
            if rows.len() == limit || keep < self.nodes.len() {
                break;
            }
            if remap[i].is_some() || row.age >= CACHE_MAX_AGE {
                continue;
            }
            let parent = match row.parent {
                Some(p) if remap[p].is_none() => continue,
                Some(p) => remap[p],
                None => None,
            };
            let cost = row.data.kv.len() + if row.data.projection.is_empty() { 0 } else { model.v };
            if cost > budget {
                continue;
            }
            budget -= cost;
            remap[i] = Some(rows.len());
            rows.push(row.reuse(parent, row.age + 1));
        }
        (fresh, rows)
    }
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
                    nodes.push(TreeNode { parent, depth: pos, tok, logits_row: None, fresh: None });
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
        context: RerankContext,
        between_passes: impl FnOnce(),
    ) -> Result<Vec<f64>, TinyLmError> {
        cancel::check()?;
        let mut cache = context.epoch.map(|e| TreeCache::prepare(&mut scratch.tree, e, self.active_isa_name(), be));
        let mut scores_slot = None;
        if let (Some(cache), Some((index, count))) = (cache.as_mut(), context.stretch) {
            cache.stretches.truncate(count);
            if index < MAX_STRETCHES
                && count > 1
                && seqs.iter().map(|(q, _)| q.len()).sum::<usize>() <= MAX_SCORE_TOKENS
            {
                if let Some(Some(saved)) = cache.stretches.get(index)
                    && saved.sequences == seqs
                {
                    trace::record(|st| {
                        st.path = "stretch_scores";
                        st.kernel = self.active_isa_name();
                        st.n_cands += seqs.len();
                        st.cached_prefix_hit_rows += saved.rows;
                    });
                    return Ok(saved.ll.clone());
                }
                scores_slot = Some(index);
            }
        }
        let mut tree = build_prefix_tree(seqs);
        if tree.scored_nodes.is_empty() {
            return Ok(vec![0.0; seqs.len()]);
        }

        let t_p1 = trace::start();
        // Do not consume a completed prefix when a newer key cancels this pass.
        let previous = cache.as_ref().map_or(&[][..], |c| c.rows.as_slice());
        let (fresh, mut cached) = tree.reuse(self, previous, cache.is_some());
        // Reuse the previous pass's workspace before the new forward pass overwrites it.
        let mut reused = Vec::new();
        for &(row, target) in tree.cand_edges.iter().flatten() {
            let i = tree.scored_nodes[row];
            if tree.nodes[i].fresh.is_none() {
                reused.push(cached[i].target(self, be, target, (&mut scratch.ln, &mut scratch.big))?);
            }
        }
        let n_nodes = fresh.len();
        let mut n_scored = 0;
        for &ni in &tree.scored_nodes {
            if tree.nodes[ni].fresh.is_some() {
                tree.nodes[ni].logits_row = Some(n_scored);
                n_scored += 1;
            }
        }
        let (d, h) = (self.d, self.n_head);
        let dh = d / h;
        let scale = (dh as f32).sqrt();
        let rd = mul_checked(n_nodes, d);
        let big_need = mul_checked(4, rd);

        // The tree does not need the prediction path's K/V buffer.
        let mut dual = Dual::borrow(&self.worker, &mut scratch.kv, n_nodes);
        let x = ensure_len(&mut scratch.x, rd);
        let ln = ensure_len(&mut scratch.ln, rd);
        let big = ensure_len(&mut scratch.big, big_need);

        let t_emb = trace::start();
        for (i, &ni) in fresh.iter().enumerate() {
            let node = &tree.nodes[ni];
            let emb_tmp = &mut ln[..d];
            self.emb_row(node.tok as usize, emb_tmp);
            let p = &self.pos[node.depth * d..][..d];
            x[i * d..(i + 1) * d].iter_mut().zip(emb_tmp.iter().zip(p)).for_each(|(o, (a, b))| *o = a + b);
        }
        if t_emb.is_some() {
            let dt = trace::elapsed_us(t_emb);
            trace::record(|st| st.emb_us += dt);
        }

        // Attention and the MLP run sequentially. Both use four rows of scratch per node.

        for (layer, l) in self.layers.iter().enumerate() {
            if n_nodes == 0 {
                break;
            }
            cancel::check()?;
            {
                let (qkv, att) = big.split_at_mut(mul_checked(3, rd));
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
                let offset = layer * 2 * d;
                for (i, &ni) in fresh.iter().enumerate() {
                    if let Some(row) = cached.get_mut(ni) {
                        let row = Arc::get_mut(&mut row.data).expect("fresh row");
                        row.kv[offset..][..2 * d].copy_from_slice(&qkv[i * 3 * d + d..][..2 * d]);
                    }
                }
                let kv: Vec<_> = tree
                    .nodes
                    .iter()
                    .enumerate()
                    .map(|(ni, node)| match node.fresh {
                        Some(i) => &qkv[i * 3 * d + d..][..2 * d],
                        None => &cached[ni].data.kv[offset..][..2 * d],
                    })
                    .collect();
                Dual::map_rows(dual.as_ref(), att, d, |start, att| {
                    let mut s = [0f32; MAX_CTX];
                    att.fill(0.0);
                    for hd in 0..h {
                        let hd_off = hd * dh;
                        for (i, row) in att.chunks_exact_mut(d).enumerate() {
                            let ni = fresh[start + i];
                            let chain = &tree.anc_flat[tree.anc_off[ni]..tree.anc_off[ni + 1]];
                            let q = &qkv[(start + i) * 3 * d + hd_off..][..dh];
                            for (tj, &aj) in chain.iter().enumerate() {
                                let k = &kv[aj][hd_off..][..dh];
                                s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                            }
                            let len = chain.len();
                            let m = s[..len].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            s[..len].iter_mut().for_each(|e| *e = (*e - m).exp());
                            let sum: f32 = s[..len].iter().sum();
                            let o = &mut row[hd_off..][..dh];
                            for (tj, &aj) in chain.iter().enumerate() {
                                let v = &kv[aj][d + hd_off..][..dh];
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
                let proj = &mut *ln;
                bias_rows_into(&l.proj_b, n_nodes, proj);
                self.mul_with_worker::<AVX2_RERANK_PASSES>(be, att, &l.proj_w, proj, (n_nodes, d, d), dual.as_mut())?;
                x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
            }
            cancel::check()?;
            let fc1 = &mut *big;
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
            let proj = &mut *ln;
            bias_rows_into(&l.fc2_b, n_nodes, proj);
            self.mul_with_worker::<AVX2_RERANK_PASSES>(be, fc1, &l.fc2_w, proj, (n_nodes, 4 * d, d), dual.as_mut())?;
            x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
        }

        let rows_need = mul_checked(n_scored, d);
        let scored_x = &mut big[..rows_need];
        for &ni in &tree.scored_nodes {
            if let (Some(i), Some(row)) = (tree.nodes[ni].fresh, tree.nodes[ni].logits_row) {
                scored_x[row * d..][..d].copy_from_slice(&x[i * d..][..d]);
            }
        }
        let logits_in = &mut ln[..rows_need];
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
                st.forward_calls += u32::from(n_nodes > 0);
                st.kernel = self.active_isa_name();
                st.n_cands += seqs.len();
                st.prefix_rows += n_nodes;
                st.cached_prefix_hit_rows += tree.nodes.len() - n_nodes;
                st.pass1_us += dt;
            });
        }

        between_passes();
        cancel::check()?;

        let t_p3 = trace::start();
        let v = self.v;
        let logits_need = mul_checked(n_scored, v);
        let storage = &mut scratch.big.storage;
        storage.reserve_exact(logits_need.saturating_sub(storage.len()));
        let logits = ensure_len(&mut scratch.big, logits_need);
        if n_scored > 0 {
            self.mul_logits_with_worker::<true>(be, logits_in, logits, (n_scored, d, v), dual.as_mut())?;
        }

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
        for &ni in &tree.scored_nodes {
            let node = &tree.nodes[ni];
            if node.fresh.is_some()
                && let Some(r) = cached.get_mut(ni)
            {
                let row = node.logits_row.expect("scored node");
                let r = Arc::get_mut(&mut r.data).expect("fresh row");
                r.projection = match self.emb.w {
                    Weights::Q8 { .. } => logits_in[row * d..][..d].into(),
                    Weights::F32(_) => logits[row * v..][..v].into(),
                };
                r.batch = (row, n_scored);
                r.norm = norms[row];
            }
        }
        let mut reused = reused.into_iter();
        let mut ll = Vec::with_capacity(seqs.len());
        for edges in tree.cand_edges {
            let mut score = 0.0f64;
            for (row, target) in edges {
                let ni = tree.scored_nodes[row];
                let node = &tree.nodes[ni];
                let (value, (m, log_sum)) = if let Some(r) = cached.get_mut(ni) {
                    let value = if node.fresh.is_some() {
                        let z = logits[node.logits_row.expect("fresh node") * v + target];
                        r.remember(target, z);
                        z
                    } else {
                        reused.next().expect("one saved logit per reused edge")
                    };
                    (value, r.data.norm)
                } else {
                    let k = node.logits_row.expect("uncached node");
                    (logits[k * v + target], norms[k])
                };
                score += (f64::from(value - m) - log_sum) / LN10;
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
        if let Some(cache) = cache {
            cancel::check()?;
            cache.rows = cached;
            if let Some(i) = scores_slot {
                if cache.stretches.len() <= i {
                    cache.stretches.resize_with(i + 1, || None);
                }
                cache.stretches[i] =
                    Some(StretchScores { sequences: seqs.to_vec(), ll: ll.clone(), rows: tree.nodes.len() });
            }
        }
        Ok(ll)
    }
}
