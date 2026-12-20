use crate::tinylm::cancel;
use crate::tinylm::compute::kernel::exp_into;
use crate::tinylm::inference::{ensure_len, mul_checked, Scratch, ScratchLoan};
use crate::tinylm::load::TinyLm;
use crate::tinylm::trace;
use crate::tinylm::{Backend, TinyLmError, BATCH, BOS, LN10, PAD, SEP_CHAR, UNK};

impl TinyLm {
    /// LL of each (k, c): the sum over the characters of c of log10 P(c_i | [BOS] + k + c_<i), as `tinylm.ll_many`
    /// (characters outside the table are UNK; the oldest characters of k are dropped when [BOS] + k + c exceeds the context, so the
    /// model sees the last min(|k|, ctx - 1 - |c|) characters of k;
    /// a c longer than ctx - 1 characters is an error; an empty c is 0).
    pub fn ll_many(&self, items: &[(&str, &str)]) -> Result<Vec<f64>, TinyLmError> {
        self.ll_many_with(Backend::DEFAULT, items)
    }

    /// The token sequence `ll_many` scores for (k, c): ([BOS] + k + c, index of the first token of c). A version 6 boundary-format model reads
    /// `SEP_CHAR` in k (and only in k) as [SEP], id V - 1; every character outside the table, a candidate's NUL included, is UNK. The oldest
    /// tokens of k are dropped when the whole exceeds the context; a c longer than ctx - 1 is `TooLong`.
    pub fn sequence(&self, k: &str, c: &str) -> Result<(Vec<u32>, usize), TinyLmError> {
        let sep = self.boundary_k.map(|_| (self.v - 1) as u32);
        let id = |c: char| self.ids.get(&c).copied().unwrap_or(UNK);
        let c: Vec<u32> = c.chars().map(id).collect();
        if c.len() > self.ctx - 1 {
            return Err(TinyLmError::TooLong);
        }
        let k: Vec<u32> = k
            .chars()
            .map(|ch| match sep {
                Some(sep) if ch == SEP_CHAR => sep,
                _ => id(ch),
            })
            .collect();
        let k = &k[k.len().saturating_sub(self.ctx - 1 - c.len())..];
        Ok(([&[BOS], k, &c[..]].concat(), 1 + k.len()))
    }

    pub fn ll_many_with(&self, be: Backend, items: &[(&str, &str)]) -> Result<Vec<f64>, TinyLmError> {
        let mut out = Vec::with_capacity(items.len());
        let mut loan: Option<ScratchLoan<'_>> = None;
        for chunk in items.chunks(BATCH) {
            let seqs = chunk.iter().map(|(k, c)| self.sequence(k, c)).collect::<Result<Vec<_>, _>>()?;
            // SEC-11: no scored position (every c empty): every LL is 0 without running the model or creating Scratch.
            if seqs.iter().all(|(q, st)| q.len() <= *st) {
                out.resize(out.len() + seqs.len(), 0.0);
                continue;
            }
            let scratch = loan.get_or_insert_with(|| self.borrow_scratch()).as_mut();
            out.extend(self.ll_batch(be, &seqs, scratch)?);
        }
        Ok(out)
    }

    /// One right-padded batch: the hidden states, then the logits of only the positions that predict a token of c.
    pub(in crate::tinylm) fn ll_batch(
        &self,
        be: Backend,
        seqs: &[(Vec<u32>, usize)],
        scratch: &mut Scratch,
    ) -> Result<Vec<f64>, TinyLmError> {
        // SEC-11: no scored position (every c empty): every LL is 0, as the products over zero rows would give, without running the model
        // (no matrix restored or pinned, no m = 0 product).
        if seqs.iter().all(|(q, st)| q.len() <= *st) {
            return Ok(vec![0.0; seqs.len()]);
        }
        let (d, t) = (self.d, seqs.iter().map(|(q, _)| q.len()).max().unwrap());
        let mut ids = vec![PAD; mul_checked(seqs.len(), t)];
        for (b, (q, _)) in seqs.iter().enumerate() {
            ids[b * t..b * t + q.len()].copy_from_slice(q);
        }
        let lens: Vec<usize> = seqs.iter().map(|(q, _)| q.len()).collect();
        let t_p1 = trace::start();
        self.hidden(be, &ids, &lens, t, scratch)?;
        if t_p1.is_some() {
            let dt = trace::elapsed_us(t_p1);
            trace::record(|st| {
                st.path = "batch";
                st.forward_calls += 1;
                st.n_cands += seqs.len();
                st.prefix_rows += ids.len();
                st.pass1_us += dt;
            });
        }
        // Final-LayerNorm hidden states are in `scratch.ln[..ids.len() * d]`.
        // Position p of sequence b predicts token p + 1; the scored ones are p = st - 1 ..= len - 2.
        let total_rows: usize = seqs.iter().map(|(q, st)| q.len().saturating_sub(*st)).sum();
        let rows_need = mul_checked(total_rows, d);
        let rows = ensure_len(&mut scratch.rows, rows_need);
        let x = &scratch.ln[..mul_checked(ids.len(), d)];
        let mut targets = Vec::with_capacity(total_rows);
        let mut off = 0usize;
        for (b, (q, st)) in seqs.iter().enumerate() {
            for p in st - 1..q.len() - 1 {
                let src = mul_checked(b * t + p, d);
                rows[off..off + d].copy_from_slice(&x[src..src + d]);
                off += d;
                targets.push((b, q[p + 1] as usize));
            }
        }
        assert_eq!(off, rows_need, "tinylm rows cursor mismatch");
        assert_eq!(targets.len(), total_rows, "tinylm targets count mismatch");
        let v = self.v;
        cancel::check()?;
        let logits_need = mul_checked(total_rows, v);
        let logits = ensure_len(&mut scratch.big, logits_need);
        logits.fill(0.0);
        let t_p3 = trace::start();
        self.mul_logits(be, rows, logits, (total_rows, d, v))?;
        let t_sm = trace::start();
        let (mut ll, mut e) = (vec![0f64; seqs.len()], vec![0f32; v]);
        for (z, &(b, target)) in logits.chunks_exact_mut(v).zip(&targets) {
            cancel::check()?;
            let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let zt = z[target] - m;
            z.iter_mut().for_each(|x| *x -= m);
            exp_into(be, z, &mut e);
            let sum: f64 = e.iter().map(|&x| x as f64).sum();
            ll[b] += (zt as f64 - sum.ln()) / LN10;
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
}
