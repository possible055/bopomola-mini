// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/run.rs (Apache-2.0) for Mini.
use super::row::{Best, order};
use super::{
    Bytes, Ent, EntsView, FirstUnits, Found, Hit, IN_LAYER, Index, IndexLayer, LEFT_OUT, LayerSweep, OrderSweep,
    Ordering, PlainCtx, START_K, Scores, Tables, WordBuf,
};

pub(in crate::predict) struct StartRows {
    n: Box<[u32]>,
    places: Box<[u32]>,
}

impl StartRows {
    pub(in crate::predict) fn row(&self, pid: u32, prof: usize) -> Option<(usize, &[u32])> {
        let n = *self.n.get(pid as usize)? as usize;
        let at = (2 * pid as usize + prof) * START_K;
        Some((n, &self.places[at..at + n.min(START_K)]))
    }
}

pub(in crate::predict) struct StartWalk<'a, B: Bytes> {
    pub(in crate::predict) idx: &'a Index,
    pub(in crate::predict) b: &'a B,
    pub(in crate::predict) ents: EntsView<'a>,
    layer: Option<LayerSweep<'a>>,
    order: OrderSweep<'a>,
    first: FirstUnits,
}

impl<'a, B: Bytes> StartWalk<'a, B> {
    pub(in crate::predict) fn new(idx: &'a Index, b: &'a B, ents: EntsView<'a>) -> StartWalk<'a, B> {
        StartWalk {
            idx,
            b,
            ents,
            layer: idx.layer.as_ref().map(IndexLayer::sweep),
            order: idx.order.sweep(),
            first: idx.first_units(),
        }
    }

    fn tables(&self) -> &'a Tables {
        &self.idx.core.order
    }

    pub(in crate::predict) fn entries(&self, wid: u32, out: &mut Vec<(u32, f64, bool)>) {
        out.clear();
        if let Some(live) = self.order.over(wid) {
            out.extend(live.map(|e| (e.at & !LEFT_OUT, e.lp, e.at & LEFT_OUT != 0)));
            return;
        }
        let t = self.tables();
        let r = t.rec_in(self.b, wid);
        match r.at.find() {
            Found::None => {}
            Found::One(place) => out.push((place, r.lp, false)),
            Found::Several(l) => out.extend(t.several(self.b, l).map(|(place, lp)| (place, lp, false))),
        }
    }

    pub(in crate::predict) fn pids(&self, at: u32) -> &[u32] {
        let units = if at & IN_LAYER == 0 {
            self.first.of_core(self.tables(), at)
        } else {
            self.first.under(self.idx.order.sid_at.partition_point(|&a| a <= at & !IN_LAYER) as u16 - 1)
        };
        &units[..units.len() - 1]
    }

    fn hit(&self, at: u32) -> Hit {
        match &self.layer {
            Some(l) if at & IN_LAYER != 0 => {
                Hit(l.ents.view().get(self.order.rx.get((at & !IN_LAYER) as usize) as usize), true)
            }
            _ => Hit(self.ents.get(self.tables().pos_in(self.b, at) as usize), false),
        }
    }
}

pub(in crate::predict) struct StartFill {
    n: Vec<u32>,
    best: Vec<Best>,
    len: Vec<u8>,
}

impl StartFill {
    pub(in crate::predict) fn new(prefixes: usize) -> StartFill {
        const { assert!(START_K <= u8::MAX as usize) };
        let none = Best {
            s: f64::NEG_INFINITY,
            at: 0,
            h: Hit(Ent { lp: 0.0, wid: u32::MAX, wix: u32::MAX, rd: 0, wlen: 0 }, false),
        };
        StartFill { n: vec![0; prefixes], best: vec![none; prefixes * 2 * START_K], len: vec![0; prefixes * 2] }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::predict) fn add<'w, B: Bytes>(
        &mut self,
        w: &StartWalk<'_, B>,
        word: &impl Fn(Hit) -> WordBuf<'w>,
        scores: &[Scores<'_>; 2],
        pid: u32,
        at: u32,
        lp: f64,
        p: [f64; 2],
    ) {
        self.n[pid as usize] += 1;
        let mut hit = None;
        for (prof, p) in p.into_iter().enumerate() {
            let slot = 2 * pid as usize + prof;
            let (len, v) = (self.len[slot] as usize, &mut self.best[slot * START_K..(slot + 1) * START_K]);
            let floor = if len < START_K { f64::NEG_INFINITY } else { v[START_K - 1].s };
            if scores[prof].term_most(p, lp) < floor {
                continue;
            }
            let s = scores[prof].term(p, lp);
            if s < floor {
                continue;
            }
            let new = Best { s, at, h: *hit.get_or_insert_with(|| w.hit(at)) };
            // The walk gives each word once.
            let to = v[..len].partition_point(|x| order(w.idx, word, x, &new) == Ordering::Less);
            if to < START_K {
                let end = (len + 1).min(START_K);
                v.copy_within(to..end - 1, to + 1);
                v[to] = new;
                self.len[slot] = end as u8;
            }
        }
    }

    pub(in crate::predict) fn done(self) -> StartRows {
        StartRows { n: self.n.into(), places: self.best.iter().map(|b| b.at).collect() }
    }
}

#[inline]
pub(in crate::predict) fn seen_p(ctx: &PlainCtx<'_>, k: u32, pb: f64) -> f64 {
    ctx.kept(k) + ctx.back * pb
}
