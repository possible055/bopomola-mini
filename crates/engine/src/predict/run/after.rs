// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/run.rs (Apache-2.0) for Mini.
use super::super::{ScanCancel, ScanScratch};
use super::row::{Best, Runs, Top, slot};
use super::{
    DigitSums, DigitTable, DigitWordRef, DigitWords, Ent, FirstUnits, Followers, Found, HashSet, Hit, IN_LAYER, Index,
    IndexLayer, LEFT_OUT, LayerSweep, LexStartupView, Lm, LoadView, Mode, PrefixTabHead, Query, Row, RunScratch,
    START_K, Scores, Scoring, SideFields, Span, Unit, WordBuf, bit, compat_in, known_order, pid_in, pow10,
};

pub(crate) struct UnitSums {
    pub(crate) all: f64,
    pub(crate) nocls: f64,
    pub(crate) cls: f64,
    pub(crate) classes: Vec<(u16, f64, f64)>,
    pub(crate) gone: [f64; 3],
}

pub(crate) struct Ratio;

impl Ratio {
    pub(crate) const MOST: f64 = 100.0;

    pub(crate) fn holds(total: f64, away: f64) -> bool {
        // Not `>`: a total that is no number, or not above 0, does not hold either.
        total > 0.0 && (total + 2.0 * away) / total <= Ratio::MOST
    }
}

impl Index {
    pub(crate) fn unit_sums(&self, u: &Unit, prof: usize, classes: bool) -> Option<UnitSums> {
        let (t, o) = (&self.core.order, &self.order);
        let g = t.group(u);
        let core = g.map(|g| t.head(g));
        let change = o.sums.get(self.unit_number(u)?);
        let delta = change.map(|i| o.sums.delta[i]);
        if core.map_or(0, |h| h.n) + delta.map_or(0, |h| h.n) <= 0 {
            return None;
        }
        let sum = |f: fn(&PrefixTabHead) -> &[f64; 2]| match (&core, &delta) {
            (Some(a), Some(b)) => f(a)[prof] + f(b)[prof],
            (Some(a), None) | (None, Some(a)) => f(a)[prof],
            (None, None) => 0.0,
        };
        let mut out = UnitSums {
            all: sum(|h| &h.all),
            nocls: sum(|h| &h.nocls),
            cls: sum(|h| &h.cls),
            classes: Vec::new(),
            gone: [0.0; 3],
        };
        if let Some(x) = change.filter(|_| u.done).map(|i| o.sums.gone[i - o.sums.open]) {
            out.gone = [x.all[prof], x.nocls[prof], x.cls[prof]];
        }
        if classes {
            let of_core = g.map_or(Vec::new(), |g| t.classes(g));
            let of_layer: Vec<(u16, f64, f64)> = change.map_or(Vec::new(), |i| o.sums.classes(i).collect());
            let (mut a, mut b) = (of_core.iter().peekable(), of_layer.iter().peekable());
            while let Some(cw) = [a.peek().map(|x| x.0), b.peek().map(|x| x.0)].into_iter().flatten().min() {
                let (x, y) = (a.next_if(|x| x.0 == cw), b.next_if(|x| x.0 == cw));
                let gone = y.map_or(0.0, |y| y.2);
                match (x, y) {
                    (Some(x), Some(y)) => out.classes.push((cw, x.1 + y.1, gone)),
                    (Some(x), None) => out.classes.push((cw, x.1, gone)),
                    (None, Some(y)) => out.classes.push((cw, y.1, gone)),
                    (None, None) => unreachable!("one of them has the class"),
                }
            }
        }
        Some(out)
    }

    pub(crate) fn seen_under_unit(
        &self,
        scores: &Scores<'_>,
        u: &Unit,
        sc: &mut RunScratch,
        kept: Option<&[(u32, u32)]>,
        mut f: impl FnMut(u32, u32, f64, &SideFields),
    ) {
        let t = &self.core.order;
        if scores.ctx.degree() == 0 {
            return;
        }
        let Some(runs) = self.runs(std::slice::from_ref(u)) else { return };
        sc.rec.reset();
        let mut visit = |wid, k| {
            if k == 0 {
                return;
            }
            let r = t.rec(&mut sc.rec, wid);
            let lp = if let Some(mut live) = self.order.over(wid) {
                live.find(|e| runs.has(e.at & !LEFT_OUT)).map(|e| e.lp)
            } else {
                match r.at.find() {
                    Found::None => None,
                    Found::One(place) => runs.has(place).then_some(r.lp),
                    Found::Several(l) => t.several(t.bytes(), l).find(|x| runs.has(x.0)).map(|x| x.1),
                }
            };
            if let Some(lp) = lp {
                f(wid, k, lp, &r.side);
            }
        };
        if let Some(kept) = kept {
            for &(wid, k) in kept {
                visit(wid, k);
            }
        } else {
            self.id_runs(u, &mut sc.ids, || false);
            scores.ctx.walk(&sc.ids, &mut sc.row, || false, visit);
        }
    }

    pub(in crate::predict) fn entries(&self, units: &[Unit], mode: Mode, scratch: &ScanScratch<'_>) -> Vec<Hit> {
        let cancel = scratch.cancel;
        let mut at = match Span::of(units, mode) {
            Span::Nothing => return Vec::new(),
            Span::Run => self.positions(units, cancel),
            Span::Each => match scratch.cuts.iter().find(|c| c.is(units, mode)) {
                Some(c) => c.positions.clone(),
                None => {
                    let Some(c) = self.cuts(vec![(units, mode)], cancel).pop() else { return Vec::new() };
                    c.positions
                }
            },
        };
        if cancel.is_stale() {
            return Vec::new();
        }
        at.sort_unstable();
        let (core, layer) = at.split_at(at.partition_point(|p| p & IN_LAYER == 0));
        let of_layer = |p: &u32| self.layer.as_ref().expect("its entry").ents.get((p & !IN_LAYER) as usize);
        let hits = self.in_order(core.iter().map(|&p| self.core.ents.get(p as usize)), layer.iter().map(of_layer));
        cancel.scan(hits).collect()
    }

    fn positions(&self, units: &[Unit], cancel: ScanCancel<'_>) -> Vec<u32> {
        let Some(runs) = self.runs(units) else { return Vec::new() };
        let (t, l) = (&self.core.order, self.layer.as_ref());
        let core = cancel
            .scan(runs.core.0..runs.core.1)
            .map(|i| t.pos_in(t.bytes(), i))
            .filter(|&p| !l.is_some_and(|l| bit(&l.dead_ents, p)));
        core.chain(cancel.scan(runs.layer.0..runs.layer.1).map(|i| self.order.rx.get(i as usize) | IN_LAYER)).collect()
    }

    pub(crate) fn n_pids(&self) -> usize {
        self.core.order.res.prefixes.len() + self.order.extra.len()
    }
    pub(crate) fn pid(&self, p: &[char]) -> Option<u32> {
        pid_in(&self.core.order, &self.order.extra, p)
    }
    pub(crate) fn n_units(&self) -> usize {
        self.n_pids() + self.order.sids.len()
    }
    pub(crate) fn unit_number(&self, u: &Unit) -> Option<usize> {
        if u.done {
            self.order.sids.find(&u.chars, u.tone).map(|s| self.n_pids() + s)
        } else {
            self.pid(&u.chars).map(|p| p as usize)
        }
    }

    pub(crate) fn word_units(&self) -> WordUnits<'_> {
        WordUnits {
            idx: self,
            b: self.core.order.load_view(),
            lv: self.lex.startup_view(),
            layer: self.layer.as_ref().map(IndexLayer::sweep),
            first: self.first_units(),
        }
    }
    pub(super) fn first_units(&self) -> FirstUnits {
        FirstUnits::of(&self.core.order, &self.order.sids, &self.order.extra)
    }

    pub(crate) fn takes(&self, u: &Unit) -> impl Fn(u32) -> bool + '_ {
        let (runs, unit) = (self.runs(std::slice::from_ref(u)), u.clone());
        let t = &self.core.order;
        move |wix| {
            let Some(runs) = runs else { return false };
            let core = wix < self.core.base.core_word_count() as u32
                && t.places(t.bytes(), t.word_in(t.bytes(), wix)).any(|i| {
                    runs.has(i) && !self.layer.as_ref().is_some_and(|l| bit(&l.dead_ents, t.pos_in(t.bytes(), i)))
                });
            core || self.layer.as_ref().is_some_and(|l| {
                l.of_wix(wix).any(|p| {
                    compat_in(
                        std::slice::from_ref(&unit),
                        Mode::P,
                        &self.hsyl_ids(Hit(l.ents.get(p as usize), true)),
                        |s| self.syl(s),
                    )
                })
            })
        }
    }

    pub(in crate::predict) fn core_of_wix<'a>(
        &'a self,
        wix: u32,
        bytes: &'a impl super::Bytes,
    ) -> impl Iterator<Item = u32> + 'a {
        let t = &self.core.order;
        let word = (wix < self.core.base.core_word_count() as u32).then(|| t.word_in(bytes, wix));
        word.into_iter()
            .flat_map(|w| t.places(bytes, w))
            .map(|i| t.pos_in(bytes, i))
            .filter(|&p| !self.layer.as_ref().is_some_and(|l| bit(&l.dead_ents, p)))
    }
}

pub(crate) struct WordUnits<'a> {
    idx: &'a Index,
    b: LoadView<'a>,
    lv: LexStartupView<'a>,
    layer: Option<LayerSweep<'a>>,
    first: FirstUnits,
}

impl WordUnits<'_> {
    pub(crate) fn of(&self, wix: u32, out: &mut Vec<u32>) {
        out.clear();
        let (idx, t) = (self.idx, &self.idx.core.order);
        let mut push = |units: &[u32]| {
            for &u in units {
                if !out.contains(&u) {
                    out.push(u);
                }
            }
        };
        if wix < idx.core.base.core_word_count() as u32 {
            for i in t.places(&self.b, t.word_in(&self.b, wix)) {
                if !idx.layer.as_ref().is_some_and(|l| bit(&l.dead_ents, t.pos_in(&self.b, i))) {
                    push(self.first.of_core(t, i));
                }
            }
        }
        if let Some(l) = &self.layer {
            for p in l.of_wix(wix) {
                let s = self
                    .lv
                    .reading_syl_ids(l.rd_to_lex.get(l.ents.view().get(p as usize).rd as usize) as usize)
                    .first()
                    .expect("a reading has a syllable");
                push(self.first.under(idx.order.sids.of_syllable(s)));
            }
        }
    }
}

pub(crate) struct AfterDigits {
    ranked: [Box<[u32]>; 2],
    start: [Box<[u32]>; 2],
    w_at: Box<[(u32, u32)]>,
    start_at: Box<[(u32, u32)]>,
    w_parts: Box<[WParts]>,
}

struct WParts {
    lp: f64,
    pb: [f64; 2],
    wix: u32,
    wlen: u32,
}

const P_ROW: u32 = 1 << 31;

impl AfterDigits {
    pub(crate) fn build(idx: &Index, lm: &Lm, table: &DigitTable, sums: &DigitSums, words: &DigitWords) -> AfterDigits {
        let (lv, b, ents) = (idx.lex.startup_view(), idx.core.order.load_view(), idx.core.ents.startup_view());
        let ents = ents.view();
        let sv = lm.startup_view();
        // The layer's places by position, and its entries by word.
        let o = &idx.order;
        let (layer, order) = (idx.layer.as_ref().map(IndexLayer::sweep), o.sweep());
        let dead: &[u64] = idx.layer.as_ref().map_or(&[], |l| &l.dead_ents);
        let of_layer = |i: u32| layer.as_ref().expect("its entry").ents.view().get(order.rx.get(i as usize) as usize);
        let mut by_wix: Vec<(u32, u32)> = (0..o.rx.len() as u32).map(|i| (of_layer(i).wix, i)).collect();
        by_wix.sort_unstable();
        let (t, core_words) = (&idx.core.order, idx.core.base.core_word_count() as u32);
        let rd = idx.core.rd_to_lex.startup_view();
        let places = |wix: u32, row: u32, out: &mut Vec<(u32, u32)>| {
            if wix < core_words {
                for i in t.places(&b, t.word_in(&b, wix)) {
                    let pos = t.pos_in(&b, i);
                    if !bit(dead, pos)
                        && !(idx.excl.has_word(wix)
                            && idx.excl.contains(wix, rd.get(ents.get(pos as usize).rd as usize)))
                    {
                        out.push((i, row));
                    }
                }
            }
            for &(_, i) in by_wix[by_wix.partition_point(|x| x.0 < wix)..].iter().take_while(|x| x.0 == wix) {
                if !idx.excl.contains(wix, layer.as_ref().expect("its entry").rd_to_lex.get(of_layer(i).rd as usize)) {
                    out.push((i | IN_LAYER, row));
                }
            }
        };
        let sorted = |rows: &mut dyn Iterator<Item = (Option<u32>, usize)>| -> Box<[(u32, u32)]> {
            let mut v = Vec::new();
            rows.for_each(|(wix, i)| wix.into_iter().for_each(|w| places(w, i as u32, &mut v)));
            v.sort_unstable();
            v.into()
        };
        let w_at = sorted(&mut (0..sums.w_rows()).map(|i| (sums.w_wix(i), i)));
        let start_at = sorted(&mut sums.start_run().map(|i| (sums.p_wix(i), i)));
        let w_parts = w_at
            .iter()
            .map(|&(at, _)| {
                let e = if at & IN_LAYER != 0 { of_layer(at & !IN_LAYER) } else { ents.get(t.pos_in(&b, at) as usize) };
                WParts {
                    lp: e.lp,
                    pb: sv.unigram_back_both((e.wid != u32::MAX).then_some(e.wid), e.lp),
                    wix: e.wix,
                    wlen: e.wlen,
                }
            })
            .collect();
        drop(lv);
        // The bare row at the sentence start by its definition: every word of its `P` rows, and every other `W` word, ranked by what `bare` gives it. Its
        // thousands of words are read past the block cache, as the whole of a load is.
        let q = table.after("<s>").0;
        let mut own: Vec<u32> = sums.start_run().filter_map(|i| sums.p_wix(i)).collect();
        own.sort_unstable();
        let mut start: [Vec<(f64, u32, String, DigitWordRef<'_>)>; 2] = Default::default();
        let mut offer = |row: u32, w: &str, info: DigitWordRef<'_>, p: [f64; 2]| {
            for (list, p) in start.iter_mut().zip(p) {
                let s = p.log10();
                let at = list.partition_point(|x| known_order((x.0, &x.2, &x.3), (s, w, &info)).is_lt());
                if at < START_K {
                    list.insert(at, (s, row, w.to_owned(), words.get(w).expect("just found")));
                    list.truncate(START_K);
                }
            }
        };
        let mut by_p: [Vec<(f64, u32)>; 2] = Default::default();
        let mut own_w = std::collections::HashMap::new();
        let mut row = 0;
        table.each_w_row(|w, n| {
            if let Some(info) = words.get(w) {
                let pb = sv.unigram_back_both(info.wid(), info.lp());
                for (v, pb) in by_p.iter_mut().zip(pb) {
                    v.push((table.p_after(None, n, 0, pb), row));
                }
                match sums.w_wix(row as usize).filter(|x| own.binary_search(x).is_ok()) {
                    Some(wix) => drop(own_w.insert(wix, n)),
                    None => offer(row, w, info, pb.map(|pb| table.p_after(q, n, 0, pb))),
                }
            }
            row += 1;
        });
        let mut row = 0;
        table.each_p_row(|w, np| {
            if let Some((wix, info)) =
                sums.start_run().contains(&row).then(|| sums.p_wix(row).zip(words.get(w))).flatten()
            {
                let nw = own_w.get(&wix).copied().unwrap_or(0);
                offer(
                    row as u32 | P_ROW,
                    w,
                    info,
                    sv.unigram_back_both(info.wid(), info.lp()).map(|pb| table.p_after(q, nw, np, pb)),
                );
            }
            row += 1;
        });
        let start = start.map(|l| l.iter().map(|x| x.1).collect());
        let ranked = by_p.map(|mut v| {
            v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            v.into_iter().map(|x| x.1).collect()
        });
        AfterDigits { ranked, start, w_at, start_at, w_parts }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bare<'a>(
        &self,
        lm: &Lm,
        table: &'a DigitTable,
        sums: &DigitSums,
        words: &'a DigitWords,
        cfg: Scoring,
        prof: usize,
        v: &str,
        query: &Query<'_>,
    ) -> Vec<(f64, u32, WordBuf<'a>, DigitWordRef<'a>)> {
        let (limit, cancel) = (query.limit, query.cancel);
        let (q, run) = table.after(v);
        let score = |nw: u64, np: u64, info: &DigitWordRef<'_>| {
            table.p_after(q, nw, np, lm.unigram_back(cfg, info.wid(), info.lp())).log10()
        };
        let mut out = Vec::new();
        // The words of the `P` rows of `v`, one by one; those of them that a `W` row has are not looked for again.
        let mut own = Vec::with_capacity(run.len());
        for i in cancel.scan(run) {
            let Some(wix) = sums.p_wix(i) else { continue };
            let (w, np) = table.p_row(i);
            let Some(info) = words.get(&w) else { continue };
            own.push(wix);
            out.push((score(table.w_count(&w).unwrap_or(0), np, &info), i as u32 | P_ROW, w, info));
        }
        if cancel.is_stale() {
            return Vec::new();
        }
        own.sort_unstable();
        // The other `W` words all take the same steps from `p_after(None, ..)`, so they come in the order of `ranked`, but for the last digits.
        let mut best: Vec<f64> = out.iter().map(|x| x.0).collect();
        best.sort_by(|a, b| b.total_cmp(a));
        best.truncate(limit);
        for &row in cancel.scan(&self.ranked[prof]) {
            if sums.w_wix(row as usize).is_none_or(|w| own.binary_search(&w).is_ok()) {
                continue;
            }
            let (w, nw) = table.w_row(row as usize);
            let Some(info) = words.get(&w) else { continue };
            let s = score(nw, 0, &info);
            if best.len() >= limit && best.last().is_some_and(|&last| s < last - 1e-9) {
                break;
            }
            let at = best.partition_point(|&x| x >= s);
            best.insert(at, s);
            best.truncate(limit);
            out.push((s, row, w, info));
        }
        if cancel.is_stale() {
            return Vec::new();
        }
        out.sort_by(|a, b| known_order((a.0, &a.2, &a.3), (b.0, &b.2, &b.3)));
        out.truncate(limit);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::predict) fn bare_row(
        &self,
        lm: &Lm,
        table: &DigitTable,
        sums: &DigitSums,
        words: &DigitWords,
        cfg: Scoring,
        v: &str,
        query: &Query<'_>,
    ) -> Option<Vec<(String, f64, Vec<String>)>> {
        let prof = slot(lm, cfg)?;
        let limit = query.limit;
        if limit == 0 {
            return Some(Vec::new());
        }
        if v == "<s>" && limit <= START_K {
            let (q, run) = table.after(v);
            return Some(
                self.start[prof]
                    .iter()
                    .take(limit)
                    .filter_map(|&row| {
                        let (w, nw, np) = if row & P_ROW != 0 {
                            let (w, np) = table.p_row((row & !P_ROW) as usize);
                            let nw = table.w_count(&w).unwrap_or(0);
                            (w, nw, np)
                        } else {
                            let (w, nw) = table.w_row(row as usize);
                            (w, nw, 0)
                        };
                        debug_assert!(row & P_ROW == 0 || run.contains(&((row & !P_ROW) as usize)));
                        let info = words.get(&w)?;
                        let p = table.p_after(q, nw, np, lm.unigram_back(cfg, info.wid(), info.lp()));
                        Some((w.to_string(), p.log10(), info.reading()))
                    })
                    .collect(),
            );
        }
        Some(
            self.bare(lm, table, sums, words, cfg, prof, v, query)
                .into_iter()
                .map(|(s, _, w, info)| (w.to_string(), s, info.reading()))
                .collect(),
        )
    }

    fn within(list: &[(u32, u32)], runs: &Runs) -> impl Iterator<Item = usize> + use<> {
        let part = |(a, z): (u32, u32), of: u32| {
            list.partition_point(|x| x.0 < a | of)..list.partition_point(|x| x.0 < z | of)
        };
        part(runs.core, 0).chain(part(runs.layer, IN_LAYER))
    }
}

impl Index {
    fn entries_of(
        &self,
        wix: u32,
        q: &Query<'_>,
        runs: &Runs,
        poll: &mut impl FnMut() -> bool,
        mut f: impl FnMut(u32, Hit),
    ) {
        let t = &self.core.order;
        if wix < self.core.base.core_word_count() as u32 {
            for i in t.places(t.bytes(), t.word_in(t.bytes(), wix)) {
                if poll() {
                    return;
                }
                if !runs.has(i) {
                    continue;
                }
                let pos = t.pos_in(t.bytes(), i);
                let h = Hit(self.core.ents.get(pos as usize), false);
                if !self.layer.as_ref().is_some_and(|l| bit(&l.dead_ents, pos)) && !self.left_out(h) {
                    f(i, h);
                }
            }
        }
        if let Some(l) = self.layer.as_ref().filter(|_| runs.layer.0 < runs.layer.1) {
            for p in l.of_wix(wix) {
                if poll() {
                    return;
                }
                let h = Hit(l.ents.get(p as usize), true);
                if compat_in(q.units, Mode::P, &self.hsyl_ids(h), |s| self.syl(s)) && !self.left_out(h) {
                    // The place is not looked for: nothing asks a layer entry of this tier for it.
                    f(IN_LAYER, h);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::predict) fn row_digits_run(
        &self,
        lm: &Lm,
        table: &DigitTable,
        sums: &DigitSums,
        after: &AfterDigits,
        cfg: Scoring,
        v: &str,
        q: &Query<'_>,
        sc: &mut RunScratch,
    ) -> Option<Row> {
        let prof = slot(lm, cfg).filter(|_| q.is_run())?;
        let Some(runs) = self.runs(q.units) else { return Some(Vec::new()) };
        let (qn, run) = table.after(v);
        let (blend, word) = (lm.blend(cfg), |h: Hit| self.hword(h));
        let term =
            |p: f64, lp: f64| if p > 0.0 { cfg.lam * p.log10() + (1.0 - cfg.lam) * lp } else { f64::NEG_INFINITY };
        let score = |e: &Ent, side: Option<&SideFields>, nw: u64, np: u64| {
            term(table.p_after(qn, nw, np, blend.pb(side, pow10(e.lp))), e.lp)
        };
        let fits = |e: &Ent| q.max_chars.is_none_or(|most| e.wlen as usize <= most);
        let mut top = Top::new(q.limit);
        sc.words.clear();
        let mut add = |at: u32, h: Hit, nw: u64, np: u64| {
            sc.words.insert(h.0.wix);
            let s = score(&h.0, self.side_of(&h.0).as_ref(), nw, np);
            if s >= top.floor() {
                top.push(self, &word, Best { s, at, h });
            }
        };
        // The words after `v` itself: at the sentence start by place, elsewhere one by one.
        let start = run == sums.start_run() && !run.is_empty();
        let mut own: Vec<(u32, u64)> = Vec::new();
        if start {
            for i in q.cancel.scan(AfterDigits::within(&after.start_at, &runs)) {
                let (at, row) = after.start_at[i];
                let h = self.hit_at(at);
                if fits(&h.0) {
                    let nw = after.w_row_at(at).map_or(0, |i| table.w_row_count(i as usize));
                    add(at, h, nw, table.p_row_count(row as usize));
                }
            }
        } else {
            own.extend(q.cancel.scan(run).filter_map(|i| Some((sums.p_wix(i)?, table.p_row_count(i)))));
            if q.cancel.is_stale() {
                return Some(Vec::new());
            }
            own.sort_unstable();
            let mut poll = q.cancel.poll();
            for &(wix, np) in &own {
                if poll() {
                    return Some(Vec::new());
                }
                let mut nw = None;
                self.entries_of(wix, q, &runs, &mut poll, |at, h| {
                    if fits(&h.0) {
                        let nw = *nw.get_or_insert_with(|| table.w_count(&self.hword(h)).unwrap_or(0));
                        add(at, h, nw, np);
                    }
                });
            }
        }
        // The other words after digits.
        for i in q.cancel.scan(AfterDigits::within(&after.w_at, &runs)) {
            let (at, row) = after.w_at[i];
            let seen = if start {
                after.start_at.binary_search_by_key(&at, |x| x.0).is_ok()
            } else {
                sums.w_wix(row as usize).is_some_and(|w| own.binary_search_by_key(&w, |x| x.0).is_ok())
            };
            if seen {
                continue;
            }
            let w = &after.w_parts[i];
            if q.max_chars.is_none_or(|most| w.wlen as usize <= most) {
                sc.words.insert(w.wix);
                let s = term(table.p_after(qn, table.w_row_count(row as usize), 0, w.pb[prof]), w.lp);
                if s >= top.floor() {
                    top.push(self, &word, Best { s, at, h: self.hit_at(at) });
                }
            }
        }
        let n = sc.words.len();
        let mut out: Row = top.v.iter().map(|b| (b.h, b.s, 0)).collect();
        if n < q.limit {
            // Every word after digits in the runs is in `words`; the others all lose the same.
            let words = std::mem::take(&mut sc.words);
            let shift = cfg.lam * table.p_after(qn, 0, 0, 1.0).log10();
            let rest = self.other_words(
                prof,
                q,
                &runs,
                q.limit - n,
                shift,
                |e, side| score(e, side, 0, 0),
                |e| words.contains(&e.wix),
                sc,
            );
            sc.words = words;
            out.extend(rest.into_iter().map(|b| (b.h, b.s, 1)));
        }
        Some(q.finish(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::predict) fn row_english_run(
        &self,
        lm: &Lm,
        f: &Followers,
        words: &DigitWords,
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
        let (blend, word) = (lm.blend(cfg), |h: Hit| self.hword(h));
        // The words of the table's row, one by one.
        let mut top = Top::new(q.limit);
        let (mut mine, mut ids) = (HashSet::new(), Vec::new());
        let mut poll = q.cancel.poll();
        for w in f.words() {
            if poll() {
                return Some(Vec::new());
            }
            let Some(wix) = words.wix(w) else { continue };
            self.entries_of(wix, q, &runs, &mut poll, |at, h| {
                let e = &h.0;
                if q.max_chars.is_some_and(|most| e.wlen as usize > most) {
                    return;
                }
                if mine.insert(wix) && e.wid != u32::MAX {
                    ids.push(e.wid);
                }
                let s = cfg.lam * f.p_w_given_e(w, blend.pb(self.side_of(e).as_ref(), pow10(e.lp))).log10()
                    + (1.0 - cfg.lam) * e.lp;
                if s >= top.floor() {
                    top.push(self, &word, Best { s, at, h });
                }
            });
        }
        if q.cancel.is_stale() {
            return Some(Vec::new());
        }
        ids.sort_unstable();
        let mut out: Row = top.v.iter().map(|b| (b.h, b.s, 0)).collect();
        if mine.len() >= q.limit {
            return Some(out);
        }
        // The words of the context's row without those. The sentence start's table is good for it when enough of its words are left.
        let k = q.limit - mine.len();
        let kept = self.start_row(lm, cfg, cx, prof, q, START_K).and_then(|mut s| {
            let mut both = 0;
            let ids: Vec<_> = q.cancel.scan(&ids).map(|&w| (w, w + 1)).collect();
            scores.ctx.walk(&ids, &mut sc.row, q.cancel.poll(), |_, _| both += 1);
            s.top.retain(|b| !mine.contains(&b.h.0.wix));
            s.n -= both;
            if s.top.len() < k.min(s.n) {
                return None;
            }
            s.top.truncate(k);
            s.ids = s.top.iter().map(|b| b.h.0.wid).collect();
            Some(s)
        });
        let seen = kept.unwrap_or_else(|| self.seen_row(&scores, q, &runs, k, &ids, sc));
        out.extend(seen.top.iter().map(|b| (b.h, b.s, 1)));
        if seen.n < k {
            let skip = |e: &Ent| mine.contains(&e.wix) || e.wid != u32::MAX && seen.ids.contains(&e.wid);
            out.extend(
                self.unseen_words(&scores, prof, q, &runs, k - seen.n, skip, sc).into_iter().map(|b| (b.h, b.s, 2)),
            );
        }
        Some(q.finish(out))
    }
}

impl AfterDigits {
    fn w_row_at(&self, at: u32) -> Option<u32> {
        self.w_at.binary_search_by_key(&at, |x| x.0).ok().map(|i| self.w_at[i].1)
    }
}
