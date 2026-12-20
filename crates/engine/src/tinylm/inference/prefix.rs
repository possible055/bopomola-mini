use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::{bias_rows_into, exp_into, gelu_into, layer_norm, layer_norm_into};
use crate::tinylm::inference::{ensure_len, mul_checked, pc, Scratch};
use crate::tinylm::load::TinyLm;
use crate::tinylm::trace;
use crate::tinylm::{Backend, TinyLmError, BATCH, LN10, ONE_PASS_MAX};

/// ITEM-E §3.2 (rev 6.5): minimum saved prefix rows for the shared prefix-KV and shared first-token logits split.
pub(in crate::tinylm) const MIN_SAVED_PREFIX_ROWS: usize = 32;

/// docs/spec/prediction.md §3.3 step 8: how many first rows of each group's prefix are the kept prefix's (`PredCache::toks`, `len` of them),
/// where each group's other rows go in `scratch.kv` (packed in group order), and how many those are.
fn pred_hits(groups: &[PrefixGroup], scratch: &mut Scratch) -> (Vec<usize>, Vec<usize>, usize) {
    let kept_len = pc(&mut scratch.pred).len;
    let kept = &pc(&mut scratch.pred).toks.ensure_len(kept_len)[..kept_len];
    let hit: Vec<usize> =
        groups.iter().map(|g| g.prefix.iter().zip(kept).take_while(|(a, b)| **a == b.to_bits()).count()).collect();
    let mut kv_off = Vec::with_capacity(groups.len());
    let mut r_new = 0usize;
    for (g, &n) in groups.iter().zip(&hit) {
        kv_off.push(r_new);
        r_new += g.prefix.len() - n;
    }
    (hit, kv_off, r_new)
}

/// The group whose prefix the call keeps: the longest (the first of equal ones), unless it is all kept rows already (then the kept prefix stays,
/// whatever its length).
fn kept_group(groups: &[PrefixGroup], hit: &[usize]) -> Option<usize> {
    let gi = (0..groups.len()).rev().max_by_key(|&gi| groups[gi].prefix.len())?;
    (hit[gi] < groups[gi].prefix.len()).then_some(gi)
}

/// After Pass 2: the kept group's new K/V rows (in `scratch.kv`) and tokens become the kept prefix (`pass1_cached` wrote their residuals and set the
/// kept length to 0); its first `hit` rows are the kept ones already.
#[allow(clippy::too_many_arguments)]
fn keep_pred_prefix(
    groups: &[PrefixGroup],
    hit: &[usize],
    kv_off: &[usize],
    r_kv: usize,
    nl: usize,
    d: usize,
    ctx: usize,
    scratch: &mut Scratch,
) {
    let Some(gi) = kept_group(groups, hit) else { return };
    let (g, n, off) = (&groups[gi], hit[gi], kv_off[gi]);
    let len = g.prefix.len();
    let (rd_kv, ctx_d) = (mul_checked(r_kv, d), mul_checked(ctx, d));
    let kv_buf = &scratch.kv.ensure_len(mul_checked(nl, mul_checked(2, rd_kv)))[..];
    let kept = pc(&mut scratch.pred).kv.ensure_len(mul_checked(nl, mul_checked(2, ctx_d)));
    for li in 0..nl {
        for (src, dst) in [(li * 2 * rd_kv, li * 2 * ctx_d), (li * 2 * rd_kv + rd_kv, li * 2 * ctx_d + ctx_d)] {
            kept[dst + n * d..dst + len * d].copy_from_slice(&kv_buf[src + off * d..src + (off + len - n) * d]);
        }
    }
    let toks = pc(&mut scratch.pred).toks.ensure_len(ctx);
    for (t, &id) in toks.iter_mut().zip(&g.prefix) {
        *t = f32::from_bits(id);
    }
    pc(&mut scratch.pred).len = len;
}

/// One effective-prefix group for `rerank_ll` (ITEM-E §3.1): all non-empty candidates whose
/// truncated `[BOS] + k_eff` prefix (`&seq[..st]`) is identical.
pub(in crate::tinylm) struct PrefixGroup {
    /// Truncated prefix tokens `[BOS] + k_eff` (length >= 1).
    pub(in crate::tinylm) prefix: Vec<u32>,
    /// Indices into `seqs` (and the returned `ll` vector) belonging to this group, in input order.
    pub(in crate::tinylm) members: Vec<usize>,
}

/// Groups non-empty sequences (`q.len() > st`) by exact truncated prefix `&q[..st]` in
/// deterministic first-seen order (ITEM-E §3.1). Empty candidates (`q.len() <= st`) are omitted.
pub(in crate::tinylm) fn group_by_effective_prefix(seqs: &[(Vec<u32>, usize)]) -> Vec<PrefixGroup> {
    let mut groups: Vec<PrefixGroup> = Vec::new();
    for (idx, (q, st)) in seqs.iter().enumerate() {
        if q.len() <= *st {
            continue;
        }
        let prefix = &q[..*st];
        if let Some(g) = groups.iter_mut().find(|g| g.prefix.as_slice() == prefix) {
            g.members.push(idx);
        } else {
            groups.push(PrefixGroup { prefix: prefix.to_vec(), members: vec![idx] });
        }
    }
    groups
}

/// Prefix rows saved across `groups` by running each shared prefix `[BOS] + k_eff` (including
/// `[BOS]`, after per-candidate truncation to `ctx - 1 - |c|`) once instead of once per member
/// (ITEM-E §3.2 rev 6.5).
pub(in crate::tinylm) fn saved_prefix_rows(groups: &[PrefixGroup]) -> usize {
    groups.iter().map(|g| g.members.len().saturating_sub(1) * g.prefix.len()).sum()
}

impl TinyLm {
    /// The body of `rerank_ll_with_hook` on a scratch the caller holds (the rerank jobs' shared one, or the prediction row's own, `ll_pred_at`).
    /// `pred_cache`: the prediction row's call, which reuses the prefix its last call kept in the scratch (`pass1_cached`) and so takes the split
    /// path whatever the prefix rows it saves, except under the Apple small-model gate.
    pub(in crate::tinylm) fn shared_prefix_ll(
        &self,
        be: Backend,
        seqs: &[(Vec<u32>, usize)],
        scratch: &mut Scratch,
        pred_cache: bool,
        between_passes: impl FnOnce(),
    ) -> Result<Vec<f64>, TinyLmError> {
        let groups = group_by_effective_prefix(seqs);
        let pred_cache = pred_cache && scratch.pred.is_some();
        let short_prefix = saved_prefix_rows(&groups) < MIN_SAVED_PREFIX_ROWS && !pred_cache;
        if short_prefix {
            // Up to `ONE_PASS_MAX` sequences (the prediction row's `PREDICT_MAX`) in one batch: 9 in chunks of `BATCH` would read every weight a second
            // time for the 9th alone. The scratch grows to fit (`ensure_len`).
            if seqs.len() <= ONE_PASS_MAX {
                return self.ll_batch(be, seqs, scratch);
            }
            let mut out = Vec::with_capacity(seqs.len());
            for chunk in seqs.chunks(BATCH) {
                out.extend(self.ll_batch(be, chunk, scratch)?);
            }
            return Ok(out);
        }
        #[cfg(test)]
        prefix_kv_counter::inc();

        let (d, h) = (self.d, self.n_head);
        let dh = d / h;
        let scale = (dh as f32).sqrt();

        // Pack every group's prefix contiguously (zero PAD rows).
        let mut pre_spans: Vec<(usize, usize)> = Vec::with_capacity(groups.len());
        let mut r_pre = 0usize;
        for g in &groups {
            let len = g.prefix.len();
            pre_spans.push((r_pre, len));
            r_pre += len;
        }

        // Pack every non-empty candidate's suffix but its final token (zero PAD): Pass 3 reads rows `0..suf_len - 1` only, and the final token's row
        // feeds nothing else (causal attention), so it is not computed. A one-character candidate has no row; with none at all Pass 2 is skipped.
        struct SuffixItem {
            cand_idx: usize,
            group_idx: usize,
            suf_off: usize,
            suf_len: usize,
        }
        let mut suf_items: Vec<SuffixItem> = Vec::with_capacity(seqs.len());
        let mut r_suf = 0usize;
        let mut max_seq_len = 0usize;
        for (gi, g) in groups.iter().enumerate() {
            let pre_len = g.prefix.len();
            for &cand_idx in &g.members {
                let seq_len = seqs[cand_idx].0.len();
                let suf_len = seq_len - pre_len;
                suf_items.push(SuffixItem { cand_idx, group_idx: gi, suf_off: r_suf, suf_len });
                r_suf += suf_len - 1;
                max_seq_len = max_seq_len.max(seq_len);
            }
        }

        // Where each group's prefix K/V rows are. The prediction row's call (docs/spec/prediction.md §3.3 step 8) reads a group's first `hit` rows
        // from the prefix its last call kept (`PredCache::kv`); `scratch.kv` holds only the other rows, `r_kv` of them, a group's from `kv_off`.
        // Otherwise `hit` is 0 and `scratch.kv` holds every prefix row, a group's from its prefix offset.
        let (hit, kv_off, r_kv) = if pred_cache {
            pred_hits(&groups, scratch)
        } else {
            (vec![0; groups.len()], pre_spans.iter().map(|&(off, _)| off).collect(), r_pre)
        };

        // Pass 1 (§3.2): Prefix forward pass + single-call prefix K/V into `scratch.kv`.
        let rd_pre = mul_checked(r_pre, d);
        let big_need_pre = mul_checked(12, rd_pre);
        let rd_kv = mul_checked(r_kv, d);
        let kv_layer_stride = mul_checked(2, rd_kv);
        let kv_need = mul_checked(self.layers.len(), kv_layer_stride);

        let t_p1 = trace::start();
        let mut emb_tmp = vec![0f32; d];
        let mut s = vec![0f32; max_seq_len];
        let last_pre_lnf = if pred_cache {
            self.pass1_cached(be, &groups, &hit, &kv_off, scratch, max_seq_len)?
        } else {
            let x_pre = ensure_len(&mut scratch.x, rd_pre);
            let ln_pre = ensure_len(&mut scratch.ln, rd_pre);
            let proj_pre = ensure_len(&mut scratch.proj, rd_pre);
            let big_pre = ensure_len(&mut scratch.big, big_need_pre);
            let kv_buf = ensure_len(&mut scratch.kv, kv_need);

            let t_emb = trace::start();
            for (g, &(pre_off, pre_len)) in groups.iter().zip(&pre_spans) {
                for ti in 0..pre_len {
                    self.emb_row(g.prefix[ti] as usize, &mut emb_tmp);
                    let p = &self.pos[ti * d..][..d];
                    let r = pre_off + ti;
                    x_pre[r * d..(r + 1) * d].iter_mut().zip(emb_tmp.iter().zip(p)).for_each(|(o, (a, b))| *o = a + b);
                }
            }
            if t_emb.is_some() {
                let dt = trace::elapsed_us(t_emb);
                trace::record(|st| st.emb_us += dt);
            }

            let (seg0, rest) = big_pre.split_at_mut(mul_checked(4, rd_pre));
            let (fc1, tanh_buf) = rest.split_at_mut(mul_checked(4, rd_pre));

            for (li, l) in self.layers.iter().enumerate() {
                cancel::check()?;
                {
                    let (qkv_pre, att_pre) = seg0.split_at_mut(mul_checked(3, rd_pre));
                    bias_rows_into(&l.qkv_b, r_pre, qkv_pre);
                    let t_ln = trace::start();
                    layer_norm_into(x_pre, &l.ln1_w, &l.ln1_b, ln_pre);
                    if t_ln.is_some() {
                        let dt = trace::elapsed_us(t_ln);
                        trace::record(|st| st.layernorm_us += dt);
                    }
                    self.mul(be, ln_pre, &l.qkv_w, qkv_pre, (r_pre, d, 3 * d))?;
                    cancel::check()?;

                    let kv_base = mul_checked(li, kv_layer_stride);
                    let (k_layer, v_layer) = kv_buf[kv_base..kv_base + kv_layer_stride].split_at_mut(rd_pre);
                    for (ri, row) in qkv_pre.chunks_exact(3 * d).enumerate() {
                        let dst = ri * d;
                        k_layer[dst..dst + d].copy_from_slice(&row[d..2 * d]);
                        v_layer[dst..dst + d].copy_from_slice(&row[2 * d..3 * d]);
                    }

                    let t_att = trace::start();
                    att_pre.fill(0.0);
                    for &(pre_off, pre_len) in &pre_spans {
                        for hd in 0..h {
                            for ti in 0..pre_len {
                                let q = &qkv_pre[(pre_off + ti) * 3 * d + hd * dh..][..dh];
                                for tj in 0..=ti {
                                    let k = &qkv_pre[(pre_off + tj) * 3 * d + d + hd * dh..][..dh];
                                    s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                                }
                                let m = s[..=ti].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                // Scalar exp on both paths: identical to `hidden()`.
                                s[..=ti].iter_mut().for_each(|e| *e = (*e - m).exp());
                                let sum: f32 = s[..=ti].iter().sum();
                                let o = &mut att_pre[(pre_off + ti) * d + hd * dh..][..dh];
                                for tj in 0..=ti {
                                    let v = &qkv_pre[(pre_off + tj) * 3 * d + 2 * d + hd * dh..][..dh];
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
                    bias_rows_into(&l.proj_b, r_pre, proj_pre);
                    self.mul(be, att_pre, &l.proj_w, proj_pre, (r_pre, d, d))?;
                    x_pre.iter_mut().zip(proj_pre.iter()).for_each(|(a, b)| *a += b);
                }
                cancel::check()?;
                bias_rows_into(&l.fc1_b, r_pre, fc1);
                let t_ln2 = trace::start();
                layer_norm_into(x_pre, &l.ln2_w, &l.ln2_b, ln_pre);
                if t_ln2.is_some() {
                    let dt = trace::elapsed_us(t_ln2);
                    trace::record(|st| st.layernorm_us += dt);
                }
                self.mul(be, ln_pre, &l.fc1_w, fc1, (r_pre, d, 4 * d))?;
                cancel::check()?;
                let t_gelu = trace::start();
                Self::gelu(be, fc1, seg0, tanh_buf)?;
                if t_gelu.is_some() {
                    let dt = trace::elapsed_us(t_gelu);
                    trace::record(|st| st.gelu_us += dt);
                }
                cancel::check()?;
                bias_rows_into(&l.fc2_b, r_pre, proj_pre);
                self.mul(be, fc1, &l.fc2_w, proj_pre, (r_pre, 4 * d, d))?;
                x_pre.iter_mut().zip(proj_pre.iter()).for_each(|(a, b)| *a += b);
            }

            // Final LayerNorm of each group's last prefix position (`p = st - 1`) for §3.3 shared logits.
            // Kept as a small local Vec (`groups.len() * d`) so Pass 2 can reuse `scratch.ln`.
            let mut last_pre_x = Vec::with_capacity(mul_checked(groups.len(), d));
            for &(pre_off, pre_len) in &pre_spans {
                let last_r = pre_off + pre_len - 1;
                last_pre_x.extend_from_slice(&x_pre[last_r * d..(last_r + 1) * d]);
            }
            layer_norm(&last_pre_x, &self.lnf_w, &self.lnf_b)
        };
        if t_p1.is_some() {
            let dt = trace::elapsed_us(t_p1);
            let saved = saved_prefix_rows(&groups);
            let hit_sum: usize = hit.iter().sum();
            trace::record(|st| {
                st.path = if pred_cache { "pred_cached" } else { "shared_prefix" };
                st.forward_calls += 1;
                st.n_cands += seqs.len();
                st.n_groups += groups.len();
                st.prefix_rows += r_pre;
                st.suffix_rows += r_suf;
                st.cached_prefix_hit_rows += hit_sum;
                st.saved_prefix_rows += saved;
                st.pass1_us += dt;
            });
        }

        between_passes();
        cancel::check()?;

        // Pass 2 (§3.2): Suffix forward pass using prefix K, V in `scratch.kv`.
        let t_p2 = trace::start();
        let rd_suf = mul_checked(r_suf, d);
        let big_need_suf = mul_checked(12, rd_suf);
        if r_suf > 0 {
            let x_suf = ensure_len(&mut scratch.x, rd_suf);
            let ln_suf = ensure_len(&mut scratch.ln, rd_suf);
            let proj_suf = ensure_len(&mut scratch.proj, rd_suf);
            let big_suf = ensure_len(&mut scratch.big, big_need_suf);
            let kv_buf = &scratch.kv[..kv_need];
            let (ctx_d, kept_stride) = (mul_checked(self.ctx, d), mul_checked(2, mul_checked(self.ctx, d)));
            let kept: &[f32] = if pred_cache {
                pc(&mut scratch.pred).kv.ensure_len(mul_checked(self.layers.len(), kept_stride))
            } else {
                &[]
            };

            let t_emb = trace::start();
            for item in &suf_items {
                let pre_len = pre_spans[item.group_idx].1;
                let seq = &seqs[item.cand_idx].0;
                for rel in 0..item.suf_len - 1 {
                    let abs_pos = pre_len + rel;
                    self.emb_row(seq[abs_pos] as usize, &mut emb_tmp);
                    let p = &self.pos[abs_pos * d..][..d];
                    let r = item.suf_off + rel;
                    x_suf[r * d..(r + 1) * d].iter_mut().zip(emb_tmp.iter().zip(p)).for_each(|(o, (a, b))| *o = a + b);
                }
            }
            if t_emb.is_some() {
                let dt = trace::elapsed_us(t_emb);
                trace::record(|st| st.emb_us += dt);
            }

            let (seg0, rest) = big_suf.split_at_mut(mul_checked(4, rd_suf));
            let (fc1, tanh_buf) = rest.split_at_mut(mul_checked(4, rd_suf));

            for (li, l) in self.layers.iter().enumerate() {
                cancel::check()?;
                {
                    let (qkv_suf, att_suf) = seg0.split_at_mut(mul_checked(3, rd_suf));
                    bias_rows_into(&l.qkv_b, r_suf, qkv_suf);
                    let t_ln = trace::start();
                    layer_norm_into(x_suf, &l.ln1_w, &l.ln1_b, ln_suf);
                    if t_ln.is_some() {
                        let dt = trace::elapsed_us(t_ln);
                        trace::record(|st| st.layernorm_us += dt);
                    }
                    self.mul(be, ln_suf, &l.qkv_w, qkv_suf, (r_suf, d, 3 * d))?;
                    cancel::check()?;

                    let kv_base = mul_checked(li, kv_layer_stride);
                    let (k_pre, v_pre) = kv_buf[kv_base..kv_base + kv_layer_stride].split_at(rd_kv);
                    let (k_kept, v_kept): (&[f32], &[f32]) = if pred_cache {
                        kept[li * kept_stride..(li + 1) * kept_stride].split_at(ctx_d)
                    } else {
                        (&[], &[])
                    };
                    let t_att = trace::start();
                    att_suf.fill(0.0);
                    for item in &suf_items {
                        let (n, off, pre_len) =
                            (hit[item.group_idx], kv_off[item.group_idx], pre_spans[item.group_idx].1);
                        let (suf_off, suf_len) = (item.suf_off, item.suf_len);
                        for hd in 0..h {
                            for rel in 0..suf_len - 1 {
                                let abs_ti = pre_len + rel;
                                let q = &qkv_suf[(suf_off + rel) * 3 * d + hd * dh..][..dh];
                                for tj in 0..n {
                                    let k = &k_kept[tj * d + hd * dh..][..dh];
                                    s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                                }
                                for tj in n..pre_len {
                                    let k = &k_pre[(off + tj - n) * d + hd * dh..][..dh];
                                    s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                                }
                                for rj in 0..=rel {
                                    let k = &qkv_suf[(suf_off + rj) * 3 * d + d + hd * dh..][..dh];
                                    s[pre_len + rj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                                }
                                let m = s[..=abs_ti].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                // Scalar exp on both paths: identical to `hidden()`.
                                s[..=abs_ti].iter_mut().for_each(|e| *e = (*e - m).exp());
                                let sum: f32 = s[..=abs_ti].iter().sum();
                                let o = &mut att_suf[(suf_off + rel) * d + hd * dh..][..dh];
                                for tj in 0..n {
                                    let v = &v_kept[tj * d + hd * dh..][..dh];
                                    o.iter_mut().zip(v).for_each(|(o, v)| *o += s[tj] / sum * v);
                                }
                                for tj in n..pre_len {
                                    let v = &v_pre[(off + tj - n) * d + hd * dh..][..dh];
                                    o.iter_mut().zip(v).for_each(|(o, v)| *o += s[tj] / sum * v);
                                }
                                for rj in 0..=rel {
                                    let v = &qkv_suf[(suf_off + rj) * 3 * d + 2 * d + hd * dh..][..dh];
                                    o.iter_mut().zip(v).for_each(|(o, v)| *o += s[pre_len + rj] / sum * v);
                                }
                            }
                        }
                    }
                    if t_att.is_some() {
                        let dt = trace::elapsed_us(t_att);
                        trace::record(|st| st.attn_us += dt);
                    }
                    cancel::check()?;
                    bias_rows_into(&l.proj_b, r_suf, proj_suf);
                    self.mul(be, att_suf, &l.proj_w, proj_suf, (r_suf, d, d))?;
                    x_suf.iter_mut().zip(proj_suf.iter()).for_each(|(a, b)| *a += b);
                }
                cancel::check()?;
                bias_rows_into(&l.fc1_b, r_suf, fc1);
                let t_ln2 = trace::start();
                layer_norm_into(x_suf, &l.ln2_w, &l.ln2_b, ln_suf);
                if t_ln2.is_some() {
                    let dt = trace::elapsed_us(t_ln2);
                    trace::record(|st| st.layernorm_us += dt);
                }
                self.mul(be, ln_suf, &l.fc1_w, fc1, (r_suf, d, 4 * d))?;
                cancel::check()?;
                let t_gelu = trace::start();
                Self::gelu(be, fc1, seg0, tanh_buf)?;
                if t_gelu.is_some() {
                    let dt = trace::elapsed_us(t_gelu);
                    trace::record(|st| st.gelu_us += dt);
                }
                cancel::check()?;
                bias_rows_into(&l.fc2_b, r_suf, proj_suf);
                self.mul(be, fc1, &l.fc2_w, proj_suf, (r_suf, 4 * d, d))?;
                x_suf.iter_mut().zip(proj_suf.iter()).for_each(|(a, b)| *a += b);
            }
            let t_lnf = trace::start();
            layer_norm_into(x_suf, &self.lnf_w, &self.lnf_b, ln_suf);
            if t_lnf.is_some() {
                let dt = trace::elapsed_us(t_lnf);
                trace::record(|st| st.layernorm_us += dt);
            }
        }
        if t_p2.is_some() {
            let dt = trace::elapsed_us(t_p2);
            trace::record(|st| st.pass2_us += dt);
        }
        // Pass 2 has read the kept rows: now the call's prefix may replace them.
        if pred_cache {
            keep_pred_prefix(&groups, &hit, &kv_off, r_kv, self.layers.len(), d, self.ctx, scratch);
        }

        // Pass 3 (§3.3): One combined `mul_logits` for shared first-token rows + remaining suffix rows.
        let rem_rows_cap = r_suf;
        let total_rows = groups.len() + rem_rows_cap;
        let rows_need = mul_checked(total_rows, d);
        let logits_in = ensure_len(&mut scratch.rows, rows_need);
        let lnf_suf = &scratch.ln[..rd_suf];
        let mut off = 0usize;
        logits_in[off..off + last_pre_lnf.len()].copy_from_slice(&last_pre_lnf);
        off += last_pre_lnf.len();
        let mut rem_targets: Vec<(usize, usize)> = Vec::with_capacity(rem_rows_cap);
        for item in &suf_items {
            let pre_len = pre_spans[item.group_idx].1;
            let seq = &seqs[item.cand_idx].0;
            for rel in 0..item.suf_len - 1 {
                let r = item.suf_off + rel;
                logits_in[off..off + d].copy_from_slice(&lnf_suf[r * d..(r + 1) * d]);
                off += d;
                rem_targets.push((item.cand_idx, seq[pre_len + rel + 1] as usize));
            }
        }
        assert_eq!(off, rows_need, "tinylm rows cursor mismatch");
        assert_eq!(groups.len() + rem_targets.len(), total_rows, "tinylm total_rows mismatch");

        cancel::check()?;
        let t_p3 = trace::start();
        let v = self.v;
        let logits_need = mul_checked(total_rows, v);
        let logits = ensure_len(&mut scratch.big, logits_need);
        logits.fill(0.0);
        self.mul_logits(be, logits_in, logits, (total_rows, d, v))?;
        let t_sm = trace::start();
        let (mut ll, mut e) = (vec![0f64; seqs.len()], vec![0f32; v]);
        let (shared_logits, rem_logits) = logits.split_at_mut(mul_checked(groups.len(), v));
        // §3.3: compute max, exp, and f64 log_sum once per group for `p = st - 1` (first candidate char).
        for (z, g) in shared_logits.chunks_exact_mut(v).zip(&groups) {
            cancel::check()?;
            let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            // Capture every member's `z[first_tok] - m` before mutating `z` in place (matches `ll_batch` bit-for-bit).
            let zts: Vec<(usize, f32)> = g
                .members
                .iter()
                .map(|&cand_idx| {
                    let (q, st) = &seqs[cand_idx];
                    (cand_idx, z[q[*st] as usize] - m)
                })
                .collect();
            z.iter_mut().for_each(|x| *x -= m);
            exp_into(be, z, &mut e);
            let sum: f64 = e.iter().map(|&x| x as f64).sum();
            let log_sum = sum.ln();
            for (cand_idx, zt) in zts {
                ll[cand_idx] += (zt as f64 - log_sum) / LN10;
            }
        }
        // Remaining suffix positions (`p = st ..= seq.len() - 2`), added in ascending order per candidate.
        for (z, &(cand_idx, target)) in rem_logits.chunks_exact_mut(v).zip(&rem_targets) {
            cancel::check()?;
            let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let zt = z[target] - m;
            z.iter_mut().for_each(|x| *x -= m);
            exp_into(be, z, &mut e);
            let sum: f64 = e.iter().map(|&x| x as f64).sum();
            ll[cand_idx] += (zt as f64 - sum.ln()) / LN10;
        }
        if t_p3.is_some() {
            let dt_sm = trace::elapsed_us(t_sm);
            let dt_p3 = trace::elapsed_us(t_p3);
            trace::record(|st| {
                st.logits_rows += total_rows;
                st.softmax_us += dt_sm;
                st.pass3_logits_us += dt_p3;
            });
        }
        Ok(ll)
    }

    /// docs/spec/prediction.md §3.3 step 8: Pass 1 of the prediction row with the prefix its last call kept (`PredCache::kv`). A group's first
    /// `hit` rows are the kept rows (same tokens at the same absolute positions: the same numbers); only its rows `hit..` are computed, into
    /// `scratch.kv` from `kv_off`, attending to the kept rows then to the new ones, in Pass 1's order of every sum (the weights' products are
    /// row-independent, `APPLE_PREFIX_KV_MIN_D`). Returns the final LayerNorm of each group's last prefix row, as Pass 1 does. When the call will keep
    /// its prefix (`kept_group`), the kept length is set to 0 first and the new rows' residuals are written; `keep_pred_prefix` finishes after Pass 2.
    fn pass1_cached(
        &self,
        be: Backend,
        groups: &[PrefixGroup],
        hit: &[usize],
        kv_off: &[usize],
        scratch: &mut Scratch,
        max_seq_len: usize,
    ) -> Result<Vec<f32>, TinyLmError> {
        let (d, h, nl, ctx) = (self.d, self.n_head, self.layers.len(), self.ctx);
        let dh = d / h;
        let scale = (dh as f32).sqrt();
        let r_new: usize = groups.iter().zip(hit).map(|(g, &n)| g.prefix.len() - n).sum();
        let rd_new = mul_checked(r_new, d);
        let kv_layer_stride = mul_checked(2, rd_new);
        let (ctx_d, kept_stride) = (mul_checked(ctx, d), mul_checked(2, mul_checked(ctx, d)));
        #[cfg(test)]
        prefix_kv_counter::PRED_NEW_ROWS.with(|c| c.set(r_new));

        if r_new > 0 {
            let x = ensure_len(&mut scratch.x, rd_new);
            let ln = ensure_len(&mut scratch.ln, rd_new);
            let proj = ensure_len(&mut scratch.proj, rd_new);
            let big = ensure_len(&mut scratch.big, mul_checked(12, rd_new));
            let kv_buf = ensure_len(&mut scratch.kv, mul_checked(nl, kv_layer_stride));
            let kept: &[f32] = pc(&mut scratch.pred).kv.ensure_len(mul_checked(nl, kept_stride));
            let t_emb = trace::start();
            let mut emb_tmp = vec![0f32; d];
            for (gi, g) in groups.iter().enumerate() {
                for ti in hit[gi]..g.prefix.len() {
                    self.emb_row(g.prefix[ti] as usize, &mut emb_tmp);
                    let p = &self.pos[ti * d..][..d];
                    let r = kv_off[gi] + ti - hit[gi];
                    x[r * d..(r + 1) * d].iter_mut().zip(emb_tmp.iter().zip(p)).for_each(|(o, (a, b))| *o = a + b);
                }
            }
            if t_emb.is_some() {
                let dt = trace::elapsed_us(t_emb);
                trace::record(|st| st.emb_us += dt);
            }
            let mut s = vec![0f32; max_seq_len];
            let (seg0, rest) = big.split_at_mut(mul_checked(4, rd_new));
            let (fc1, tanh_buf) = rest.split_at_mut(mul_checked(4, rd_new));
            for (li, l) in self.layers.iter().enumerate() {
                {
                    let (qkv, att) = seg0.split_at_mut(mul_checked(3, rd_new));
                    bias_rows_into(&l.qkv_b, r_new, qkv);
                    let t_ln = trace::start();
                    layer_norm_into(x, &l.ln1_w, &l.ln1_b, ln);
                    if t_ln.is_some() {
                        let dt = trace::elapsed_us(t_ln);
                        trace::record(|st| st.layernorm_us += dt);
                    }
                    self.mul(be, ln, &l.qkv_w, qkv, (r_new, d, 3 * d))?;
                    let kv_base = mul_checked(li, kv_layer_stride);
                    let (k_new, v_new) = kv_buf[kv_base..kv_base + kv_layer_stride].split_at_mut(rd_new);
                    for (ri, row) in qkv.chunks_exact(3 * d).enumerate() {
                        k_new[ri * d..(ri + 1) * d].copy_from_slice(&row[d..2 * d]);
                        v_new[ri * d..(ri + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
                    }
                    let (k_kept, v_kept) = kept[li * kept_stride..(li + 1) * kept_stride].split_at(ctx_d);
                    let t_att = trace::start();
                    att.fill(0.0);
                    for (gi, g) in groups.iter().enumerate() {
                        let (n, off) = (hit[gi], kv_off[gi]);
                        for hd in 0..h {
                            for ti in n..g.prefix.len() {
                                let q = &qkv[(off + ti - n) * 3 * d + hd * dh..][..dh];
                                for tj in 0..n {
                                    let k = &k_kept[tj * d + hd * dh..][..dh];
                                    s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                                }
                                for tj in n..=ti {
                                    let k = &k_new[(off + tj - n) * d + hd * dh..][..dh];
                                    s[tj] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / scale;
                                }
                                let m = s[..=ti].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                // Scalar exp on both paths: identical to `hidden()`.
                                s[..=ti].iter_mut().for_each(|e| *e = (*e - m).exp());
                                let sum: f32 = s[..=ti].iter().sum();
                                let o = &mut att[(off + ti - n) * d + hd * dh..][..dh];
                                for tj in 0..n {
                                    let v = &v_kept[tj * d + hd * dh..][..dh];
                                    o.iter_mut().zip(v).for_each(|(o, v)| *o += s[tj] / sum * v);
                                }
                                for tj in n..=ti {
                                    let v = &v_new[(off + tj - n) * d + hd * dh..][..dh];
                                    o.iter_mut().zip(v).for_each(|(o, v)| *o += s[tj] / sum * v);
                                }
                            }
                        }
                    }
                    if t_att.is_some() {
                        let dt = trace::elapsed_us(t_att);
                        trace::record(|st| st.attn_us += dt);
                    }
                    bias_rows_into(&l.proj_b, r_new, proj);
                    self.mul(be, att, &l.proj_w, proj, (r_new, d, d))?;
                    x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
                }
                bias_rows_into(&l.fc1_b, r_new, fc1);
                let t_ln2 = trace::start();
                layer_norm_into(x, &l.ln2_w, &l.ln2_b, ln);
                if t_ln2.is_some() {
                    let dt = trace::elapsed_us(t_ln2);
                    trace::record(|st| st.layernorm_us += dt);
                }
                self.mul(be, ln, &l.fc1_w, fc1, (r_new, d, 4 * d))?;
                let t_gelu = trace::start();
                gelu_into(be, fc1, seg0, tanh_buf);
                if t_gelu.is_some() {
                    let dt = trace::elapsed_us(t_gelu);
                    trace::record(|st| st.gelu_us += dt);
                }
                bias_rows_into(&l.fc2_b, r_new, proj);
                self.mul(be, fc1, &l.fc2_w, proj, (r_new, 4 * d, d))?;
                x.iter_mut().zip(proj.iter()).for_each(|(a, b)| *a += b);
            }
        }

        // The residual of a row after the last layer: a kept row, or a row just computed.
        let x_new = &scratch.x.ensure_len(rd_new)[..rd_new];
        let c = pc(&mut scratch.pred);
        let kept_x = c.x.ensure_len(ctx_d);
        let mut last_pre_x = Vec::with_capacity(mul_checked(groups.len(), d));
        for (gi, g) in groups.iter().enumerate() {
            let ti = g.prefix.len() - 1;
            if ti < hit[gi] {
                last_pre_x.extend_from_slice(&kept_x[ti * d..(ti + 1) * d]);
            } else {
                let r = kv_off[gi] + ti - hit[gi];
                last_pre_x.extend_from_slice(&x_new[r * d..(r + 1) * d]);
            }
        }
        // Pass 2 still reads the kept K/V rows, which `keep_pred_prefix` replaces after it; the kept length is 0 until then, so a call that stops
        // in between (a panic, a poisoned lock) leaves nothing half kept.
        if let Some(gi) = kept_group(groups, hit) {
            c.len = 0;
            let (n, off) = (hit[gi], kv_off[gi]);
            for ti in n..groups[gi].prefix.len() {
                let r = off + ti - n;
                kept_x[ti * d..(ti + 1) * d].copy_from_slice(&x_new[r * d..(r + 1) * d]);
            }
        }
        Ok(layer_norm(&last_pre_x, &self.lnf_w, &self.lnf_b))
    }
}

/// Test-only (ITEM-E §5 #3 rev 6.4): thread-local counter of invocations that actually enter
/// the §3.2/§3.3 shared prefix-KV + shared first-token logits path (not `pub`, not in `PurgeableStats`).
#[cfg(test)]
pub(in crate::tinylm) mod prefix_kv_counter {
    use std::cell::Cell;

    std::thread_local! {
        static SHARED_PATH_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub(in crate::tinylm) fn inc() {
        SHARED_PATH_CALLS.with(|c| c.set(c.get() + 1));
    }

    pub(in crate::tinylm) fn count() -> usize {
        SHARED_PATH_CALLS.with(|c| c.get())
    }

    std::thread_local! {
        /// The prefix rows the row's last `pass1_cached` computed (the rest came from the kept prefix).
        pub(in crate::tinylm) static PRED_NEW_ROWS: Cell<usize> = const { Cell::new(usize::MAX) };
        /// The last released `PredCache`: its written token slots, and how many were not zero by then.
        pub(in crate::tinylm) static PRED_DROPPED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    }
}
