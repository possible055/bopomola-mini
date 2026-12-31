// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use super::{Ctx, Hit, Index, Lm, Profile, run};
#[cfg(test)]
use super::{HashSet, U32View};

#[derive(Default, Clone, Copy)]
pub(crate) struct PrefixTabHead {
    pub(super) n: i64,
    pub(super) all: [f64; 2],
    pub(super) nocls: [f64; 2],
    pub(super) cls: [f64; 2],
}

impl PrefixTabHead {
    pub(crate) fn to_le(self) -> [u8; 56] {
        let mut b = [0; 56];
        b[..8].copy_from_slice(&self.n.to_le_bytes());
        for (at, x) in b[8..].as_chunks_mut::<8>().0.iter_mut().zip(self.all.iter().chain(&self.nocls).chain(&self.cls))
        {
            *at = x.to_bits().to_le_bytes();
        }
        b
    }
    pub(crate) fn from_le(b: &[u8; 56]) -> PrefixTabHead {
        let x = |i: usize| f64::from_bits(crate::le64(b, 8 + 8 * i));
        PrefixTabHead { n: crate::le64(b, 0) as i64, all: [x(0), x(1)], nocls: [x(2), x(3)], cls: [x(4), x(5)] }
    }
    pub(crate) fn is_sound(&self, words: usize) -> bool {
        (0..=words as i64).contains(&self.n)
            && self.all.iter().chain(&self.nocls).chain(&self.cls).all(|x| x.is_finite())
    }

    /// One word joins (`plus`) or leaves the prefix: its `pb` for both profiles and its class term. `e` is the per-class `emit` sum the caller keeps.
    #[inline]
    pub(crate) fn put(
        &mut self,
        plus: bool,
        pb: [f64; 2],
        class: Option<(usize, f64)>,
        e: &mut impl FnMut(usize, f64),
    ) {
        let s = if plus { 1.0 } else { -1.0 };
        self.n += s as i64;
        for i in 0..2 {
            self.all[i] += s * pb[i];
            match class {
                Some(_) => self.cls[i] += s * pb[i],
                None => self.nocls[i] += s * pb[i],
            }
        }
        if let Some((cw, em)) = class {
            e(cw, s * em);
        }
    }
}

pub(crate) const MAX_DIGIT_WORDS_CACHE: usize = 4;

pub(crate) struct StartTotals {
    cx: Ctx,
    tot: Box<[[f64; 2]]>,
    rows: Option<run::StartRows>,
}

impl StartTotals {
    pub(super) fn row(&self, cx: Ctx, pid: u32, prof: usize) -> Option<(usize, &[u32])> {
        self.rows.as_ref().filter(|_| cx == self.cx)?.row(pid, prof)
    }

    #[inline]
    pub(crate) fn get(&self, cx: Ctx, pid: u32, prof: usize) -> Option<f64> {
        if cx != self.cx {
            return None;
        }
        self.tot.get(pid as usize).map(|t| t[prof])
    }
}

impl Index {
    pub(crate) fn start_totals(&self, lm: &Lm) -> &StartTotals {
        self.starts.get_or_init(|| self.build_start_totals(lm))
    }

    fn build_start_totals(&self, lm: &Lm) -> StartTotals {
        let cx = lm.context_of("<s>");
        let mut tot = vec![[0.0f64; 2]; self.n_pids()].into_boxed_slice();
        let ctx = lm.plain_ctx(cx);
        let pcs = ctx.pc_row();
        let sv = lm.startup_view();
        let (b, ents, lv) = (self.core.order.load_view(), self.ents_startup_view(), self.lex.startup_view());
        let word = |h: Hit| lv.word_by_wix(h.0.wix);
        let walk = run::StartWalk::new(self, &b, ents.view());
        let scores = [Profile::Chat, Profile::Formal].map(|p| lm.scores(lm.scoring(p), cx));
        let mut rows = run::StartFill::new(self.n_pids());
        // The word at hand: its live entries, best first; per prefix the score of the first of them, and the first one the list shows.
        let (mut live, mut best, mut shown) = (Vec::new(), Vec::<(u32, f64)>::new(), Vec::<(u32, u32, f64)>::new());
        let mut edges = 0;
        for (wid, k) in sv.seen(&ctx) {
            edges += 1;
            walk.entries(wid, &mut live);
            best.clear();
            shown.clear();
            for &(at, lp, left_out) in &live {
                for &pid in walk.pids(at) {
                    if best.iter().all(|b| b.0 != pid) {
                        best.push((pid, lp));
                    }
                    if !left_out && shown.iter().all(|b| b.0 != pid) {
                        shown.push((pid, at, lp));
                    }
                }
            }
            if best.is_empty() {
                continue;
            }
            let class = pcs.as_ref().and_then(|row| sv.class_emit(Some(wid)).map(|(cw, emit)| (row[cw], emit)));
            for &(pid, lp) in &best {
                let pbs = sv.unigram_back_both(Some(wid), lp);
                for (t, pb) in tot[pid as usize].iter_mut().zip(pbs) {
                    *t += ctx.seen_term(k, pb, class.map_or(pb, |(pc, emit)| ctx.mixed(pb, pc, emit)));
                }
            }
            for &(pid, at, lp) in &shown {
                let p = sv.unigram_back_both(Some(wid), lp).map(|pb| run::seen_p(&ctx, k, pb));
                rows.add(&walk, &word, &scores, pid, at, lp, p);
            }
        }
        StartTotals { cx, tot, rows: (edges == ctx.degree()).then(|| rows.done()) }
    }

    #[cfg(test)]
    pub(crate) fn prefixes(&self) -> Vec<Vec<char>> {
        let first = |h: Hit| {
            self.hsyl_ids(h)
                .first()
                .and_then(|s| self.syl(s))
                .expect("a listed reading has only zhuyin syllables")
                .chars
                .clone()
        };
        let syls: HashSet<Vec<char>> = self
            .core
            .ents
            .iter()
            .map(|e| Hit(e, false))
            .chain(self.layer.iter().flat_map(|l| l.ents.iter().map(|e| Hit(e, true))))
            .map(first)
            .collect();
        let mut v: Vec<Vec<char>> = syls.iter().flat_map(|s| (1..=s.len()).map(|j| s[..j].to_vec())).collect();
        v.sort();
        v.dedup();
        v
    }

    #[cfg(test)]
    pub(crate) fn test_core_cached(&self) -> bool {
        matches!(self.core.rd_to_lex.all(), U32View::Cached { .. })
    }

    #[cfg(test)]
    pub(crate) fn order_bytes(&self) -> [Vec<(&'static str, usize)>; 2] {
        let by_wix = self.layer.as_ref().map_or(0, |l| l.by_wix.heap());
        [
            self.core.order.res.field_bytes(),
            self.order.field_bytes().into_iter().chain([("layer entries by word", by_wix)]).collect(),
        ]
    }
}
