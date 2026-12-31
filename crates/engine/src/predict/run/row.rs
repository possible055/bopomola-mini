// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/run.rs (Apache-2.0) for Mini.
use super::{
    BinaryHeap, Ctx, Ent, Found, HashSet, Hit, IN_LAYER, Index, LEFT_OUT, LEN_MOST, Lm, Ordering, Profile, Query,
    RangeInclusive, Rec, Row, RowBuf, START_K, Scores, Scoring, SideFields, Sids, Span, UB_BLOCK, Unit, Window,
    WordBuf, bit, pow10,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct Runs {
    pub(super) core: (u32, u32),
    pub(super) layer: (u32, u32),
}

impl Runs {
    #[inline]
    pub(super) fn has(&self, at: u32) -> bool {
        let (r, i) = if at & IN_LAYER != 0 { (self.layer, at & !IN_LAYER) } else { (self.core, at) };
        r.0 <= i && i < r.1
    }
}

fn point(mut a: u32, mut z: u32, below: impl Fn(u32) -> bool) -> u32 {
    while a < z {
        let m = a + (z - a) / 2;
        if below(m) {
            a = m + 1;
        } else {
            z = m;
        }
    }
    a
}

fn run_of(units: &[Unit], sids: &Sids, sid_at: &[u32], syl_at: impl Fn(u32, usize) -> u16) -> (u32, u32) {
    let s = sids.taken_by(&units[0]);
    let (mut a, mut z) = (sid_at[s.start], sid_at[s.end]);
    for (k, u) in units.iter().enumerate().skip(1) {
        let s = sids.taken_by(u);
        if a >= z || s.is_empty() {
            return (a, a);
        }
        let (lo, hi) = (s.start as u16 + 1, s.end as u16 + 1);
        a = point(a, z, |i| syl_at(i, k) < lo);
        z = point(a, z, |i| syl_at(i, k) < hi);
    }
    (a, z)
}

impl Index {
    pub(super) fn runs(&self, units: &[Unit]) -> Option<Runs> {
        let (t, o) = (&self.core.order, &self.order);
        let core = run_of(units, &t.res.sids, &t.res.sid_at, |i, k| {
            if k == 1 {
                return t.second(i);
            }
            let e = self.core.ents.get(t.pos_in(t.bytes(), i) as usize);
            let r = self.core.rd_to_lex.get(e.rd as usize);
            self.lex.reading_syl_ids(r as usize).iter().nth(k).map_or(0, |s| t.res.sids.of_syllable(s) + 1)
        });
        let layer = self.layer.as_ref().map_or((0, 0), |l| {
            run_of(units, &o.sids, &o.sid_at, |i, k| {
                if k == 1 {
                    return o.second.get(i as usize);
                }
                let e = l.ents.get(o.rx.get(i as usize) as usize);
                self.lex
                    .reading_syl_ids(l.rd_to_lex.get(e.rd as usize) as usize)
                    .iter()
                    .nth(k)
                    .map_or(0, |s| o.sids.of_syllable(s) + 1)
            })
        });
        (core.0 < core.1 || layer.0 < layer.1).then_some(Runs { core, layer })
    }

    pub(super) fn id_runs(&self, u: &Unit, out: &mut Vec<(u32, u32)>, mut stop: impl FnMut() -> bool) {
        out.clear();
        let start = &self.core.order.res.char_start;
        let (mut a, mut b) = (self.core.order.first_chars(u), self.order.first_chars(u));
        while let Some(c) = [a.first(), b.first()].into_iter().flatten().min().copied() {
            if stop() {
                return;
            }
            a = a.strip_prefix(&[c]).unwrap_or(a);
            b = b.strip_prefix(&[c]).unwrap_or(b);
            let (s, e) = (start[c as usize], start[c as usize + 1]);
            match out.last_mut() {
                Some(l) if l.1 == s => l.1 = e,
                _ => out.push((s, e)),
            }
        }
    }

    pub(super) fn hit_at(&self, at: u32) -> Hit {
        match &self.layer {
            Some(l) if at & IN_LAYER != 0 => {
                Hit(l.ents.get(self.order.rx.get((at & !IN_LAYER) as usize) as usize), true)
            }
            _ => Hit(self.core.ents.get(self.core.order.pos_in(self.core.order.bytes(), at) as usize), false),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Best {
    pub(super) s: f64,
    pub(super) at: u32,
    pub(super) h: Hit,
}

impl Index {
    /// The order of a tier: (-score, word length, reading, word). `word` reads an entry's word.
    pub(in crate::predict) fn tier_order<'w>(
        &self,
        word: &impl Fn(Hit) -> WordBuf<'w>,
        a: (f64, Hit),
        b: (f64, Hit),
    ) -> Ordering {
        b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then_with(|| {
            let (x, y) = (a.1, b.1);
            // The numbers of the words are in byte order inside the core's part only.
            let by_word = || if !x.1 && !y.1 { x.0.wix.cmp(&y.0.wix) } else { word(x).cmp(&word(y)) };
            x.0.wlen.cmp(&y.0.wlen).then_with(|| self.rk(x).cmp(&self.rk(y))).then_with(by_word)
        })
    }
}

pub(super) fn order<'w>(idx: &Index, word: &impl Fn(Hit) -> WordBuf<'w>, a: &Best, b: &Best) -> Ordering {
    idx.tier_order(word, (a.s, a.h), (b.s, b.h))
}

pub(super) struct Top {
    pub(super) k: usize,
    pub(super) v: Vec<Best>,
}

impl Top {
    pub(super) fn new(k: usize) -> Top {
        Top { k, v: Vec::with_capacity(k.min(64) + 1) }
    }
    /// What a score must reach to enter; an equal one may.
    #[inline]
    pub(super) fn floor(&self) -> f64 {
        if self.v.len() < self.k { f64::NEG_INFINITY } else { self.v[self.k - 1].s }
    }
    pub(super) fn push<'w>(&mut self, idx: &Index, word: &impl Fn(Hit) -> WordBuf<'w>, new: Best) {
        // Another reading of a word already here: the better of the two stays.
        if let Some(j) = self.v.iter().position(|x| x.h.0.wix == new.h.0.wix) {
            if order(idx, word, &new, &self.v[j]) != Ordering::Less {
                return;
            }
            self.v.remove(j);
        }
        let at = self.v.partition_point(|x| order(idx, word, x, &new) == Ordering::Less);
        if at < self.k {
            self.v.insert(at, new);
            self.v.truncate(self.k);
        }
    }
}

#[derive(Default)]
pub(crate) struct RunScratch {
    pub(super) row: RowBuf,
    pub(super) rec: Window,
    pub(super) ub: Window,
    pub(super) s2: Window,
    pub(super) ids: Vec<(u32, u32)>,
    pub(super) queue: BinaryHeap<(u16, u32)>,
    pub(super) words: HashSet<u32>,
}

const BLOCK: u32 = 1 << 30;

pub(super) fn slot(lm: &Lm, cfg: Scoring) -> Option<usize> {
    let p = cfg.profile?;
    (cfg.lam.to_bits() == lm.scoring(p).lam.to_bits()).then_some(usize::from(p == Profile::Formal))
}

const RUN_K: usize = 1024;

impl Query<'_> {
    pub(super) fn is_run(&self) -> bool {
        (1..=RUN_K).contains(&self.limit) && Span::of(self.units, self.mode) == Span::Run
    }

    pub(super) fn finish(&self, row: Row) -> Row {
        if self.cancel.is_stale() { Vec::new() } else { row }
    }
}

pub(super) struct Seen {
    pub(super) top: Vec<Best>,
    pub(super) n: usize,
    pub(super) ids: Vec<u32>,
}

impl Index {
    pub(in crate::predict) fn row_run(
        &self,
        lm: &Lm,
        cfg: Scoring,
        v: &str,
        q: &Query<'_>,
        sc: &mut RunScratch,
    ) -> Option<Row> {
        let prof = slot(lm, cfg).filter(|_| q.is_run())?;
        let cx = lm.context_of(v);
        let scores = lm.scores(cfg, cx);
        if scores.ctx.back.is_nan() || scores.ctx.back <= 0.0 {
            return None;
        }
        let Some(runs) = self.runs(q.units) else { return Some(Vec::new()) };
        let seen = self
            .start_row(lm, cfg, cx, prof, q, q.limit)
            .unwrap_or_else(|| self.seen_row(&scores, q, &runs, q.limit, &[], sc));
        let mut out: Row = seen.top.iter().map(|b| (b.h, b.s, 0)).collect();
        if seen.n < q.limit {
            out.extend(
                self.unseen_words(
                    &scores,
                    prof,
                    q,
                    &runs,
                    q.limit - seen.n,
                    |e| e.wid != u32::MAX && seen.ids.contains(&e.wid),
                    sc,
                )
                .into_iter()
                .map(|b| (b.h, b.s, 1)),
            );
        }
        Some(q.finish(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn unseen_words(
        &self,
        scores: &Scores<'_>,
        prof: usize,
        q: &Query<'_>,
        runs: &Runs,
        k: usize,
        skip: impl Fn(&Ent) -> bool,
        sc: &mut RunScratch,
    ) -> Vec<Best> {
        // The bounds leave out what the context's weight adds to every score alike.
        let shift = scores.term(scores.ctx.back, 0.0);
        self.other_words(
            prof,
            q,
            runs,
            k,
            shift,
            |e, side| scores.term(scores.unseen(side, pow10(e.lp)), e.lp),
            skip,
            sc,
        )
    }

    pub(in crate::predict) fn left_out(&self, h: Hit) -> bool {
        self.excl.has_word(h.0.wix) && self.excl.contains(h.0.wix, self.lex_reading(h) as u32)
    }

    #[inline]
    pub(super) fn side_of(&self, e: &Ent) -> Option<SideFields> {
        let t = &self.core.order;
        (e.wid != u32::MAX).then(|| t.rec_in(t.bytes(), e.wid).side)
    }

    pub(super) fn start_row(
        &self,
        lm: &Lm,
        cfg: Scoring,
        cx: Ctx,
        prof: usize,
        q: &Query<'_>,
        k: usize,
    ) -> Option<Seen> {
        let [u] = q.units else { return None };
        if u.done || q.max_chars.is_some() || k > START_K {
            return None;
        }
        let (n, places) = self.starts.get()?.row(cx, self.pid(&u.chars)?, prof)?;
        let hits = places.iter().map(|&at| (at, self.hit_at(at)));
        let top: Vec<Best> =
            hits.map(|(at, h)| Best { s: lm.word_by_id(cfg, cx, Some(h.0.wid), h.0.lp), at, h }).take(k).collect();
        let ids = top.iter().map(|b| b.h.0.wid).collect();
        Some(Seen { top, n, ids })
    }

    /// The first tier: the best `k` words of the context's row with an entry in the runs; `skip` are model ids that are not to count, ascending.
    pub(super) fn seen_row(
        &self,
        scores: &Scores<'_>,
        q: &Query<'_>,
        runs: &Runs,
        k: usize,
        skip: &[u32],
        sc: &mut RunScratch,
    ) -> Seen {
        let t = &self.core.order;
        let word = |h: Hit| self.hword(h);
        let (mut top, mut n, mut ids) = (Top::new(k), 0, Vec::new());
        if scores.ctx.degree() == 0 {
            return Seen { top: top.v, n, ids };
        }
        let mut poll = q.cancel.poll();
        self.id_runs(&q.units[0], &mut sc.ids, &mut poll);
        sc.rec.reset();
        let window = &mut sc.rec;
        scores.ctx.walk(&sc.ids, &mut sc.row, poll, |wid, count| {
            if !skip.is_empty() && skip.binary_search(&wid).is_ok() {
                return;
            }
            let r = t.rec(window, wid);
            let (at, lp, p10) = if let Some(mut live) = self.order.over(wid) {
                match live.find(|e| e.at & LEFT_OUT == 0 && runs.has(e.at)) {
                    Some(e) => (e.at, e.lp, pow10(e.lp)),
                    None => return,
                }
            } else {
                let found = match r.at.find() {
                    Found::None => None,
                    Found::One(place) => Some((place, r.lp)).filter(|x| runs.has(x.0)),
                    Found::Several(l) => t.several(t.bytes(), l).find(|x| runs.has(x.0)),
                };
                let Some((place, lp)) = found else { return };
                (place, lp, pow10(lp))
            };
            // A word over the length limit is in no tier. The record has the length but for the longest words and those only the packs have.
            if q.max_chars.is_some_and(|most| r.at.length().unwrap_or_else(|| self.hit_at(at).0.wlen as usize) > most) {
                return;
            }
            n += 1;
            if ids.len() < k {
                ids.push(wid);
            }
            let (p, floor) = (scores.seen(count, &r.side, p10), top.floor());
            if scores.term_most(p, lp) < floor {
                return;
            }
            let s = scores.term(p, lp);
            if s >= floor {
                top.push(self, &word, Best { s, at, h: self.hit_at(at) });
            }
        });
        Seen { top: top.v, n, ids }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn other_words(
        &self,
        prof: usize,
        q: &Query<'_>,
        runs: &Runs,
        k: usize,
        shift: f64,
        score: impl Fn(&Ent, Option<&SideFields>) -> f64,
        skip: impl Fn(&Ent) -> bool,
        sc: &mut RunScratch,
    ) -> Vec<Best> {
        let (t, o) = (&self.core.order, &self.order);
        let word = |h: Hit| self.hword(h);
        let mut top = Top::new(k);
        let reach = |code: u16| shift + t.res.scale[prof].value(code);
        sc.ub.reset();
        sc.s2.reset();
        sc.queue.clear();
        for (r, most, part) in [(runs.core, &t.res.ub_most, 0), (runs.layer, &o.ub_most, IN_LAYER)] {
            if r.0 < r.1 {
                let (a, z) = (r.0 as usize / UB_BLOCK, (r.1 as usize - 1) / UB_BLOCK);
                sc.queue.extend(q.cancel.scan(a..=z).map(|g| (most[g][prof], part | BLOCK | g as u32)));
            }
        }
        let mut poll = q.cancel.poll();
        while let Some((code, item)) = sc.queue.pop() {
            if poll() {
                return Vec::new();
            }
            // Only a bound strictly below the last place ends the search: an equal score still has its place by length, reading and word.
            if reach(code) < top.floor() {
                break;
            }
            let (part, i) = (item & IN_LAYER, item & !(IN_LAYER | BLOCK));
            if item & BLOCK != 0 {
                let r = if part != 0 { runs.layer } else { runs.core };
                for j in (i * UB_BLOCK as u32).max(r.0)..((i + 1) * UB_BLOCK as u32).min(r.1) {
                    if poll() {
                        return Vec::new();
                    }
                    // Too long by what is beside the place: the entry need not be read. (The longest words are only known to be long.)
                    if q.max_chars.is_some_and(|most| {
                        part == 0 && t.length_and_second(&mut sc.s2, j).0 > most.min(LEN_MOST as usize)
                    }) {
                        continue;
                    }
                    let code = if part != 0 { o.ub.get(j as usize)[prof] } else { t.bound(&mut sc.ub, j, prof) };
                    if reach(code) >= top.floor() {
                        sc.queue.push((code, part | j));
                    }
                }
                continue;
            }
            let h = match &self.layer {
                Some(l) if part != 0 => Hit(l.ents.get(o.rx.get(i as usize) as usize), true),
                l => {
                    let pos = t.pos_in(t.bytes(), i);
                    if l.as_ref().is_some_and(|l| bit(&l.dead_ents, pos)) {
                        continue;
                    }
                    Hit(self.core.ents.get(pos as usize), false)
                }
            };
            let e = &h.0;
            if q.max_chars.is_some_and(|most| e.wlen as usize > most) || skip(e) || self.left_out(h) {
                continue;
            }
            let s = score(e, self.side_of(e).as_ref());
            if s >= top.floor() {
                top.push(self, &word, Best { s, at: part | i, h });
            }
        }
        top.v
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Spot {
    at: u32,
    pub(crate) lp: f64,
    pub(crate) len: usize,
}

impl Index {
    pub(crate) fn hit_of(&self, s: &Spot) -> Hit {
        self.hit_at(s.at)
    }

    fn best_spot(&self, wid: u32, r: &Rec, len: &RangeInclusive<usize>, takes: impl Fn(u32) -> bool) -> Option<Spot> {
        let t = &self.core.order;
        let (at, lp) = if let Some(live) = self.order.over(wid) {
            let mut best = None::<(u32, f64)>;
            for e in live.map(|e| (e.at & !LEFT_OUT, e.lp)).filter(|e| takes(e.0)) {
                match best {
                    None => best = Some(e),
                    Some(b) if b.1.to_bits() != e.1.to_bits() => break,
                    Some(b) if b.0 & IN_LAYER != 0 && e.0 & IN_LAYER == 0 => best = Some(e),
                    Some(_) => {}
                }
            }
            best?
        } else {
            match r.at.find() {
                Found::None => None,
                Found::One(place) => Some((place, r.lp)).filter(|x| takes(x.0)),
                Found::Several(l) => t.several(t.bytes(), l).find(|x| takes(x.0)),
            }?
        };
        // The record has the length but for the longest words, and a word only the packs have has no record of one.
        let n = r.at.length().unwrap_or_else(|| self.hit_at(at).0.wlen as usize);
        len.contains(&n).then_some(Spot { at, lp, len: n })
    }

    pub(in crate::predict) fn best_entry(&self, wid: u32, sc: &mut RunScratch) -> Option<(Hit, SideFields)> {
        let r = self.core.order.rec(&mut sc.rec, wid);
        Some((self.hit_of(&self.best_spot(wid, &r, &(0..=usize::MAX), |_| true)?), r.side))
    }

    pub(crate) fn continuation(
        &self,
        scores: &Scores<'_>,
        wid: u32,
        k: u32,
        len: &RangeInclusive<usize>,
        sc: &mut RunScratch,
    ) -> Option<(f64, Spot)> {
        let r = self.core.order.rec(&mut sc.rec, wid);
        self.scored_spot(scores, wid, k, &r, len, |_| true)
    }

    fn scored_spot(
        &self,
        scores: &Scores<'_>,
        wid: u32,
        k: u32,
        r: &Rec,
        len: &RangeInclusive<usize>,
        takes: impl Fn(u32) -> bool,
    ) -> Option<(f64, Spot)> {
        let s = self.best_spot(wid, r, len, takes)?;
        Some((scores.term(scores.seen(k, &r.side, pow10(s.lp)), s.lp), s))
    }

    pub(crate) fn seen_under(
        &self,
        scores: &Scores<'_>,
        bodies: &[u32],
        len: RangeInclusive<usize>,
        syl_body: impl Fn(usize) -> Option<u32>,
        sc: &mut RunScratch,
        mut f: impl FnMut(u32, u32, f64, Spot),
    ) {
        let (t, o) = (&self.core.order, &self.order);
        if scores.ctx.degree() == 0 {
            return;
        }
        // The places the syllables take, and the first characters of their words.
        let (mut places, mut chars) = (Vec::<(u32, u32)>::new(), vec![0u64; t.res.char_start.len().div_ceil(64)]);
        let mut take = |sids: &Sids, sid_at: &[u32], s: usize, part: u32, first: &[u16]| {
            let sid = sids.of_syllable(s as u32) as usize;
            if sid_at[sid] < sid_at[sid + 1] {
                places.push((sid_at[sid] | part, sid_at[sid + 1] | part));
                first.iter().for_each(|&c| chars[c as usize / 64] |= 1 << (c % 64));
            }
        };
        let core = self.core.syls.len();
        for s in 0..self.lex.syl_names().len() {
            if self.syl(s as u32).is_none() || !syl_body(s).is_some_and(|b| bodies.binary_search(&b).is_ok()) {
                continue;
            }
            if s < core {
                take(
                    &t.res.sids,
                    &t.res.sid_at,
                    s,
                    0,
                    t.group_chars(t.res.prefixes.len() + t.res.sids.of_syllable(s as u32) as usize),
                );
            }
            take(
                &o.sids,
                &o.sid_at,
                s,
                IN_LAYER,
                o.group_chars(o.prefixes.len() + o.sids.of_syllable(s as u32) as usize),
            );
        }
        sc.ids.clear();
        for (block, mut mask) in chars.into_iter().enumerate() {
            while mask != 0 {
                let c = block * 64 + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let (s, e) = (t.res.char_start[c], t.res.char_start[c + 1]);
                match sc.ids.last_mut() {
                    Some(l) if l.1 == s => l.1 = e,
                    _ => sc.ids.push((s, e)),
                }
            }
        }
        places.sort_unstable();
        places.dedup_by(|next, prev| {
            if next.0 > prev.1 {
                return false;
            }
            prev.1 = prev.1.max(next.1);
            true
        });
        sc.rec.reset();
        let window = &mut sc.rec;
        let takes = |at: u32| {
            let i = places.partition_point(|&(_, end)| end <= at);
            places.get(i).is_some_and(|&(start, _)| start <= at)
        };
        let visit = |wid, k| {
            if k != 0 {
                let r = t.rec(window, wid);
                if let Some((s, spot)) = self.scored_spot(scores, wid, k, &r, &len, takes) {
                    f(wid, k, s, spot);
                }
            }
        };
        scores.ctx.walk(&sc.ids, &mut sc.row, || false, visit);
    }
}
