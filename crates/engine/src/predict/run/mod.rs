// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/run.rs (Apache-2.0) for Mini.
use super::{
    DigitWordRef, DigitWords, Ent, EntsView, Hit, Index, IndexCore, IndexLayer, LayerSweep, Mode, PrefixTabHead, Query,
    Row, Span, Syl, Table, TableView, U32StartupView, U32s, Unit, compat_in, core_rk, known_order,
};
use crate::digits::{DigitSums, DigitTable};
use crate::english_next::Followers;
use crate::lm::row::RowBuf;
use crate::lm::{Ctx, Lm, PlainCtx, PredExcl, Profile, Scores, Scoring, SideFields, pow10};
use crate::predidx::order::{Bits, Bytes, Found, LEN_MOST, LoadView, Rec, Sids, Tables, UB_BLOCK, Window};
use crate::{LexStartupView, Lexicon, WordBuf};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::ops::RangeInclusive;

pub(super) const START_K: usize = crate::engine::PREDICT_SCAN;

pub(super) const IN_LAYER: u32 = 1 << 31;
const LEFT_OUT: u32 = 1 << 30;

#[inline]
pub(super) fn bit(b: &[u64], i: u32) -> bool {
    b.get(i as usize / 64).is_some_and(|w| w >> (i % 64) & 1 == 1)
}

pub(super) struct LayerOrder {
    pub(super) sids: Sids,
    pub(super) rx: U32s,
    pub(super) second: Table<u16>,
    ub: Table<[u16; 2]>,
    ub_most: Box<[[u16; 2]]>,
    pub(super) sid_at: Box<[u32]>,
    prefixes: Vec<Vec<char>>,
    extra: Vec<Vec<char>>,
    fc_off: Box<[u32]>,
    fc_list: Box<[u16]>,
    touched: Box<[u64]>,
    rank: Box<[u32]>,
    over_off: Table<u32>,
    over_at: Table<u32>,
    over_lp: Table<f64>,
    sums: Change,
}

#[derive(Default)]
struct Change {
    units: Box<[u32]>,
    delta: Box<[PrefixTabHead]>,
    off: Box<[u32]>,
    class: Box<[u16]>,
    emit: Box<[f64]>,
    open: usize,
    gone: Box<[PrefixTabHead]>,
    gone_emit: Box<[f64]>,
}

struct ChangeSums {
    at: Vec<u32>,
    sums: Vec<ChangeOf>,
}

#[derive(Default)]
struct ChangeOf {
    delta: PrefixTabHead,
    gone: PrefixTabHead,
    classes: Vec<(u16, f64, f64)>,
}

impl ChangeSums {
    fn new(units: usize) -> ChangeSums {
        ChangeSums { at: vec![0; units], sums: Vec::new() }
    }

    fn put(&mut self, unit: u32, plus: bool, pb: [f64; 2], class: Option<(usize, f64)>) {
        let at = &mut self.at[unit as usize];
        if *at == 0 {
            self.sums.push(ChangeOf::default());
            *at = self.sums.len() as u32;
        }
        let ChangeOf { delta, gone, classes } = &mut self.sums[*at as usize - 1];
        let mut add = |cw: usize, change: f64, taken: f64| {
            let i = classes.binary_search_by_key(&cw, |c| c.0 as usize).unwrap_or_else(|i| {
                classes.insert(i, (cw as u16, 0.0, 0.0));
                i
            });
            classes[i].1 += change;
            classes[i].2 += taken;
        };
        delta.put(plus, pb, class, &mut |cw, x| add(cw, x, 0.0));
        if !plus {
            gone.put(true, pb, class, &mut |cw, x| add(cw, 0.0, x));
        }
    }

    fn done(mut self, finished: u32) -> Change {
        let units: Vec<u32> = (0..self.at.len() as u32).filter(|&u| self.at[u as usize] != 0).collect();
        let open = units.partition_point(|&u| u < finished);
        // A class whose change came to 0 is left out, but for a syllable some of it was taken from.
        for &u in &units {
            self.sums[self.at[u as usize] as usize - 1].classes.retain(|c| c.1 != 0.0 || u >= finished && c.2 != 0.0);
        }
        let classes = |units: &[u32]| {
            units.iter().map(|&u| self.sums[self.at[u as usize] as usize - 1].classes.len()).sum::<usize>()
        };
        let (n, n_open) = (classes(&units), classes(&units[..open]));
        let (mut delta, mut gone, mut off) = (
            Vec::with_capacity(units.len()),
            Vec::with_capacity(units.len() - open),
            Vec::with_capacity(units.len() + 1),
        );
        let (mut class, mut emit, mut gone_emit) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n - n_open));
        off.push(0);
        for &u in &units {
            let s = std::mem::take(&mut self.sums[self.at[u as usize] as usize - 1]);
            delta.push(s.delta);
            class.extend(s.classes.iter().map(|c| c.0));
            emit.extend(s.classes.iter().map(|c| c.1));
            if u >= finished {
                gone.push(s.gone);
                gone_emit.extend(s.classes.iter().map(|c| c.2));
            }
            off.push(class.len() as u32);
        }
        Change {
            units: units.into(),
            delta: delta.into(),
            off: off.into(),
            class: class.into(),
            emit: emit.into(),
            open,
            gone: gone.into(),
            gone_emit: gone_emit.into(),
        }
    }
}

fn block_most(ub: &[[u16; 2]]) -> Box<[[u16; 2]]> {
    ub.chunks(UB_BLOCK).map(|c| c.iter().fold([0; 2], |m: [u16; 2], q| [m[0].max(q[0]), m[1].max(q[1])])).collect()
}

impl Change {
    fn from_image(
        s: &crate::packimg::Sections<'_>,
        finished: u32,
        units: usize,
        words: usize,
        classes: usize,
    ) -> Result<Change, crate::packimg::PackImgError> {
        use crate::packimg::{self as f, PackImgError as E};
        let of: Box<[u32]> = s.u32s(f::SUM_UNITS).collect();
        if of.windows(2).any(|w| w[0] >= w[1]) || of.last().is_some_and(|&u| u as usize >= units) {
            return Err(E::SumUnits);
        }
        let open = of.partition_point(|&u| u < finished);
        let (off, cls): (Box<[u32]>, _) = (s.u32s(f::SUM_OFF).collect(), s.bytes(f::SUM_CLS).as_chunks::<16>().0);
        if off.len() != of.len() + 1
            || off[0] != 0
            || off[of.len()] as usize != cls.len()
            || off.windows(2).any(|w| w[0] > w[1])
        {
            return Err(E::SumOffsets);
        }
        if s.len(f::SUM_DELTA) != of.len()
            || s.len(f::SUM_GONE) != of.len() - open
            || s.len(f::SUM_GONE_EMIT) != cls.len() - off[open] as usize
        {
            return Err(E::SumOffsets);
        }
        // A class is 16 bits with zeros after it.
        let class = |k: u32| crate::le64(&cls[k as usize], 0);
        if (0..cls.len() as u32).any(|k| class(k) >= classes.min(1 << 16) as u64)
            || off.windows(2).any(|w| (w[0] + 1..w[1]).any(|k| class(k - 1) >= class(k)))
        {
            return Err(E::SumClass);
        }
        let heads = |i: usize| -> Box<[PrefixTabHead]> {
            s.bytes(i).as_chunks::<56>().0.iter().map(PrefixTabHead::from_le).collect()
        };
        let (delta, gone) = (heads(f::SUM_DELTA), heads(f::SUM_GONE));
        let emit: Box<[f64]> = cls.iter().map(|c| f64::from_bits(crate::le64(c, 8))).collect();
        let gone_emit: Box<[f64]> = s.u64s(f::SUM_GONE_EMIT).map(f64::from_bits).collect();
        // A change can take more words away than it brings.
        let magnitude = |h: &PrefixTabHead| h.n.checked_abs().map(|n| PrefixTabHead { n, ..*h });
        if !delta.iter().all(|h| magnitude(h).is_some_and(|h| h.is_sound(words)))
            || !gone.iter().all(|h| h.is_sound(words))
            || !emit.iter().chain(&gone_emit).all(|x| x.is_finite())
        {
            return Err(E::SumValue);
        }
        Ok(Change {
            units: of,
            delta,
            class: cls.iter().map(|c| crate::le32(c, 0) as u16).collect(),
            off,
            emit,
            open,
            gone,
            gone_emit,
        })
    }

    fn get(&self, unit: usize) -> Option<usize> {
        self.units.binary_search(&(unit as u32)).ok()
    }
    fn classes(&self, i: usize) -> impl Iterator<Item = (u16, f64, f64)> + '_ {
        let first = self.off[self.open] as usize;
        (self.off[i] as usize..self.off[i + 1] as usize)
            .map(move |k| (self.class[k], self.emit[k], if i < self.open { 0.0 } else { self.gone_emit[k - first] }))
    }
    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.units.len() * 4
            + (self.delta.len() + self.gone.len()) * std::mem::size_of::<PrefixTabHead>()
            + self.off.len() * 4
            + self.class.len() * 2
            + (self.emit.len() + self.gone_emit.len()) * 8
    }
}

pub(super) struct FirstUnits {
    core: Vec<u16>,
    off: Vec<u32>,
    units: Vec<u32>,
}

impl FirstUnits {
    fn of(t: &Tables, sids: &Sids, extra: &[Vec<char>]) -> FirstUnits {
        let finished = (t.res.prefixes.len() + extra.len()) as u32;
        let (mut off, mut units) = (vec![0], Vec::new());
        for s in 0..sids.len() {
            let p = sids.symbols(s);
            // A syllable no entry starts with may have prefixes without a number.
            units.extend((1..=p.len()).filter_map(|j| pid_in(t, extra, &p[..j])));
            units.push(finished + s as u32);
            off.push(units.len() as u32);
        }
        let core = &t.res.sids;
        FirstUnits {
            core: (0..core.len())
                .map(|s| sids.find(core.symbols(s), core.tone(s)).expect("the core's syllables are among them") as u16)
                .collect(),
            off,
            units,
        }
    }

    fn under(&self, sid: u16) -> &[u32] {
        &self.units[self.off[sid as usize] as usize..self.off[sid as usize + 1] as usize]
    }
    fn of_core(&self, t: &Tables, place: u32) -> &[u32] {
        self.under(self.core[t.res.sid_at.partition_point(|&a| a <= place) - 1])
    }
}

fn pid_in(t: &Tables, extra: &[Vec<char>], p: &[char]) -> Option<u32> {
    let find = |v: &[Vec<char>]| v.binary_search_by(|k| k.as_slice().cmp(p)).ok();
    find(&t.res.prefixes).or_else(|| Some(t.res.prefixes.len() + find(extra)?)).map(|i| i as u32)
}

#[derive(Clone, Copy)]
struct Over {
    at: u32,
    lp: f64,
}

pub(super) struct OrderSweep<'a> {
    o: &'a LayerOrder,
    rx: U32StartupView<'a>,
    over_off: TableView<'a, u32>,
    over_at: TableView<'a, u32>,
    over_lp: TableView<'a, f64>,
}

impl OrderSweep<'_> {
    fn over(&self, wid: u32) -> Option<impl Iterator<Item = Over> + '_> {
        self.o.over_rank(wid).map(|r| {
            (self.over_off.get(r)..self.over_off.get(r + 1))
                .map(|i| Over { at: self.over_at.get(i as usize), lp: self.over_lp.get(i as usize) })
        })
    }
}

struct Seqs {
    sids: Vec<u16>,
    at: Vec<u32>,
}

impl Seqs {
    fn new(lv: &LexStartupView<'_>, sids: &Sids, readings: impl Iterator<Item = u32>) -> Seqs {
        let mut s = Seqs { sids: Vec::new(), at: vec![0] };
        for r in readings {
            s.sids.extend(lv.key_of(r as usize).iter().map(|x| sids.of_syllable(x)));
            s.at.push(s.sids.len() as u32);
        }
        s
    }
    #[inline]
    fn of(&self, rd: u32) -> &[u16] {
        &self.sids[self.at[rd as usize] as usize..self.at[rd as usize + 1] as usize]
    }
}

fn starts_of(firsts: impl DoubleEndedIterator<Item = u16> + ExactSizeIterator, sids: usize) -> Vec<u32> {
    let mut sid_at = vec![firsts.len() as u32; sids + 1];
    for (i, s) in firsts.enumerate().rev() {
        sid_at[s as usize] = i as u32;
    }
    (0..sids).rev().for_each(|s| sid_at[s] = sid_at[s].min(sid_at[s + 1]));
    sid_at
}

fn first_characters(
    t: &Tables,
    sids: &Sids,
    sid_at: &[u32],
    entries: impl Iterator<Item = (u16, u32)>,
) -> (Vec<Vec<char>>, Vec<u32>, Vec<u16>) {
    let mut chars = Bits::new(sids.len(), t.res.char_start.len() - 1);
    for (s, wid) in entries.filter(|e| e.1 != u32::MAX && e.1 >= 2) {
        chars.set(s as usize, t.res.char_start.partition_point(|&s| s <= wid) - 1);
    }
    let prefixes = sids.prefixes(|s| sid_at[s] < sid_at[s + 1]);
    let (mut fc_off, mut fc_list) = (Vec::with_capacity(prefixes.len() + sids.len() + 1), Vec::new());
    fc_off.push(0);
    for g in prefixes.iter().map(|p| sids.starting(p)).chain((0..sids.len()).map(|s| s..s + 1)) {
        fc_list.extend(chars.union(g));
        fc_off.push(fc_list.len() as u32);
    }
    (prefixes, fc_off, fc_list)
}

fn extra_prefixes(t: &Tables, prefixes: &[Vec<char>]) -> Vec<Vec<char>> {
    prefixes.iter().filter(|p| t.res.prefixes.binary_search(p).is_err()).cloned().collect()
}

/// A bit per word of a list of ascending model ids, and how many come before each 64.
fn marked(vocab: usize, ids: impl Iterator<Item = u32>) -> (Box<[u64]>, Box<[u32]>) {
    let mut touched = vec![0u64; vocab.div_ceil(64)].into_boxed_slice();
    ids.for_each(|w| touched[w as usize / 64] |= 1 << (w % 64));
    let rank = touched.iter().scan(0, |n, w| Some(std::mem::replace(n, *n + w.count_ones()))).collect();
    (touched, rank)
}

struct LiveOf<'a> {
    t: &'a Tables,
    b: &'a LoadView<'a>,
    cents: EntsView<'a>,
    core_rd: U32StartupView<'a>,
    core_words: u32,
    layer: Option<LayerSweep<'a>>,
    dead: &'a [u64],
    place: &'a [u32],
    excl: &'a PredExcl,
}

impl LiveOf<'_> {
    fn words(&self, lv: &LexStartupView<'_>, sv: &crate::lm::LmStartupView<'_>) -> Vec<(u32, u32)> {
        let ents = self.layer.as_ref().map(|l| l.ents.view());
        let mut words: Vec<(u32, u32)> = words_changed(ents, self.dead, &self.cents).map(|e| (e.wid, e.wix)).collect();
        words.extend(self.excl.words().map(|wix| (sv.word_id(&lv.word_by_wix(wix)).unwrap_or(u32::MAX), wix)));
        words.retain(|w| w.0 != u32::MAX);
        words.sort_unstable();
        words.dedup();
        words
    }

    fn entries(&self, wix: u32, live: &mut Vec<(u32, f64, u64)>) {
        live.clear();
        let out = |rd: u32| if self.excl.contains(wix, rd) { LEFT_OUT } else { 0 };
        if wix < self.core_words {
            for i in self.t.places(self.b, self.t.word_in(self.b, wix)) {
                let pos = self.t.pos_in(self.b, i);
                if !bit(self.dead, pos) {
                    let e = self.cents.get(pos as usize);
                    live.push((i | out(self.core_rd.get(e.rd as usize)), e.lp, core_rk(e.rd)));
                }
            }
        }
        if let Some(l) = &self.layer {
            for p in l.of_wix(wix) {
                let e = l.ents.view().get(p as usize);
                live.push((self.place[p as usize] | IN_LAYER | out(l.rd_to_lex.get(e.rd as usize)), e.lp, l.rk(e.rd)));
            }
        }
        // The order of the index for entries of one word: of two with one score, the one whose reading sorts first.
        live.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)));
    }
}

fn words_changed<'a>(
    ents: Option<EntsView<'a>>,
    dead: &'a [u64],
    core: &'a EntsView<'_>,
) -> impl Iterator<Item = Ent> + 'a {
    let bits = |w: u64| {
        std::iter::successors(Some(w), |b| Some(b & b.wrapping_sub(1)))
            .take_while(|&b| b != 0)
            .map(|b| b.trailing_zeros() as usize)
    };
    ents.into_iter()
        .flat_map(EntsView::iter)
        .chain(dead.iter().enumerate().flat_map(move |(k, &w)| bits(w).map(move |b| core.get(k * 64 + b))))
}

impl LayerOrder {
    pub(super) fn build(
        core: &IndexCore,
        layer: Option<&IndexLayer>,
        lex: &Lexicon,
        excl: &PredExcl,
        lm: &Lm,
    ) -> LayerOrder {
        let t = &core.order;
        let (lv, sv, b) = (lex.startup_view(), lm.startup_view(), t.load_view());
        let ents_view = core.ents.startup_view();
        let cents = ents_view.view();
        let (ents, syls, rd_to_lex, dead, by_wix): (&[Ent], &[Option<Syl>], &[u32], &[u64], &[(u32, u32)]) = match layer
        {
            Some(l) => (l.ents.built(), &l.syls, l.rd_to_lex.built(), &l.dead_ents, l.by_wix.built()),
            None => (&[], &[], &[], &[], &[]),
        };
        let sids = Sids::of(core.syls.iter().chain(syls).map(Option::as_ref), u16::MAX as usize - 1)
            .unwrap_or_else(|_| panic!("the packs have too many syllables"));

        // The layer's entries in reading order: as in the core, entries read the same stay in index order.
        let seqs = Seqs::new(&lv, &sids, rd_to_lex.iter().copied());
        let seq = |p: u32| seqs.of(ents[p as usize].rd);
        let mut rx: Box<[u32]> = (0..ents.len() as u32).collect();
        // The first four syllables in one number, 0 for none, settle nearly every comparison.
        let head: Vec<u64> = (0..ents.len() as u32)
            .map(|p| (0..4).fold(0, |k, i| k << 16 | seq(p).get(i).map_or(0, |&s| s as u64 + 1)))
            .collect();
        rx.sort_unstable_by(|&a, &b| {
            head[a as usize].cmp(&head[b as usize]).then_with(|| seq(a).cmp(seq(b))).then(a.cmp(&b))
        });
        drop(head);
        #[cfg(test)]
        assert!(
            rx.windows(2).all(|w| (seq(w[0]), w[0]) < (seq(w[1]), w[1])),
            "the layer's entries by all their syllables"
        );
        let mut place = vec![0u32; rx.len()];
        rx.iter().enumerate().for_each(|(i, &p)| place[p as usize] = i as u32);
        let sid_at = starts_of(rx.iter().map(|&p| seq(p)[0]), sids.len());
        let second = rx.iter().map(|&p| seq(p).get(1).map_or(0, |s| s + 1)).collect();
        let most = sv.class_most();
        let ub: Vec<[u16; 2]> = rx
            .iter()
            .map(|&p| {
                let e = &ents[p as usize];
                let u = sv.unseen_most((e.wid != u32::MAX).then_some(e.wid), e.lp, &most);
                [t.res.scale[0].code(u[0]), t.res.scale[1].code(u[1])]
            })
            .collect();
        let ub_most = block_most(&ub);

        let (prefixes, fc_off, fc_list) =
            first_characters(t, &sids, &sid_at, ents.iter().enumerate().map(|(p, e)| (seq(p as u32)[0], e.wid)));

        // The words the core's records do not answer for.
        let core_words = core.base.core_word_count() as u32;
        let of = LiveOf {
            t,
            b: &b,
            cents,
            core_rd: core.rd_to_lex.startup_view(),
            core_words,
            layer: layer.map(IndexLayer::sweep),
            dead,
            place: &place,
            excl,
        };
        let words = of.words(&lv, &sv);
        let (touched, rank) = marked(lm.vocab_len(), words.iter().map(|w| w.0));
        let (mut over_off, mut over_at, mut over_lp) = (Vec::with_capacity(words.len() + 1), Vec::new(), Vec::new());
        over_off.push(0);
        let mut live = Vec::new();
        for &(_, wix) in &words {
            of.entries(wix, &mut live);
            over_at.extend(live.iter().map(|x| x.0));
            over_lp.extend(live.iter().map(|x| x.1));
            over_off.push(over_at.len() as u32);
        }
        drop(of);
        // The sums: every word the layer has or took an entry of, with its best entry per unit before and after.
        let extra = extra_prefixes(t, &prefixes);
        let first = FirstUnits::of(t, &sids, &extra);
        let finished = (t.res.prefixes.len() + extra.len()) as u32;
        let mut sums = ChangeSums::new(finished as usize + sids.len());
        let mut of_layer: Vec<u32> = words_changed(Some(EntsView::Native(ents)), dead, &cents).map(|e| e.wix).collect();
        of_layer.sort_unstable();
        of_layer.dedup();
        // Per unit of a word its best score before and after. In which order the units come is all the same: each has its own sums.
        let mut best = Vec::<(u32, [Option<f64>; 2])>::new();
        // Entries come best first, but for the layer's after the core's.
        let better = |v: &mut Vec<(u32, [Option<f64>; 2])>, units: &[u32], when: usize, lp: f64| {
            for &u in units {
                let i = v.iter().position(|x| x.0 == u).unwrap_or_else(|| {
                    v.push((u, [None; 2]));
                    v.len() - 1
                });
                let of = &mut v[i].1[when];
                *of = Some(of.map_or(lp, |x| x.max(lp)));
            }
        };
        #[cfg(test)]
        let joins =
            change_by_list::joins(&of_layer, &(t, &b, &cents, dead), &(ents, by_wix, core_words), &first, seq, &sv);
        for wix in of_layer {
            best.clear();
            let mut wid = u32::MAX;
            if wix < core_words {
                for i in t.places(&b, t.word_in(&b, wix)) {
                    let pos = t.pos_in(&b, i);
                    let e = cents.get(pos as usize);
                    wid = e.wid;
                    let units = first.of_core(t, i);
                    better(&mut best, units, 0, e.lp);
                    if !bit(dead, pos) {
                        better(&mut best, units, 1, e.lp);
                    }
                }
            }
            for &(_, p) in by_wix[by_wix.partition_point(|x| x.0 < wix)..].iter().take_while(|x| x.0 == wix) {
                wid = ents[p as usize].wid;
                better(&mut best, first.under(seq(p)[0]), 1, ents[p as usize].lp);
            }
            let wid = (wid != u32::MAX).then_some(wid);
            // The same for every unit of the word: its class, and the back-off terms of a score, of which it has few.
            let class = sv.class_emit(wid);
            let mut last = None;
            let mut back = |lp: f64| match last {
                Some((of, pb)) if of == lp.to_bits() => pb,
                _ => last.insert((lp.to_bits(), sv.unigram_back_both(wid, lp))).1,
            };
            for &(u, [old, new]) in &best {
                if old.map(f64::to_bits) != new.map(f64::to_bits) {
                    for (lp, plus) in [old.map(|lp| (lp, false)), new.map(|lp| (lp, true))].into_iter().flatten() {
                        let pb = back(lp);
                        sums.put(u, plus, pb, class);
                    }
                }
            }
        }
        let sums = sums.done(finished);
        #[cfg(test)]
        change_by_list::check(joins, finished, lm.class_slots(), &sums);
        LayerOrder {
            sids,
            rx: U32s::Built(rx.into_vec()),
            second,
            ub: ub.into(),
            ub_most,
            sid_at: sid_at.into(),
            prefixes,
            extra,
            fc_off: fc_off.into(),
            fc_list: fc_list.into(),
            touched,
            rank,
            over_off: over_off.into(),
            over_at: over_at.into(),
            over_lp: over_lp.into(),
            sums,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_image(
        core: &IndexCore,
        layer: &IndexLayer,
        lex: &Lexicon,
        excl: &PredExcl,
        lm: &Lm,
        pack: &crate::packimg::PackImage,
        s: &crate::packimg::Sections<'_>,
    ) -> Result<LayerOrder, crate::packimg::PackImgError> {
        use crate::packimg::{self as f, PackImgError as E};
        let t = &core.order;
        let (lv, sv, b) = (lex.startup_view(), lm.startup_view(), t.load_view());
        let ents_view = core.ents.startup_view();
        let sweep = layer.sweep();
        let ents = sweep.ents.view();
        let n = ents.len();
        let sids = Sids::of(core.syls.iter().chain(&layer.syls).map(Option::as_ref), u16::MAX as usize - 1)
            .map_err(|_| E::Limits)?;
        if [f::RX, f::SECOND, f::UB].iter().any(|&i| s.len(i) != n) {
            return Err(E::OrderLen);
        }
        // The reading order: strictly ascending by (syllables, position), as many as there are entries, so every entry once.
        let seqs = Seqs::new(&lv, &sids, (0..layer.rd_to_lex.len()).map(|i| sweep.rd_to_lex.get(i)));
        let mut place = vec![0u32; n];
        let mut firsts = Vec::with_capacity(n);
        let mut last = None::<(&[u16], u32)>;
        for (i, (p, second)) in s.u32s(f::RX).zip(s.u16s(f::SECOND)).enumerate() {
            if p as usize >= n {
                return Err(E::ReadingOrder);
            }
            let seq = seqs.of(ents.get(p as usize).rd);
            if last.is_some_and(|x| x >= (seq, p)) {
                return Err(E::ReadingOrder);
            }
            if second != seq.get(1).map_or(0, |s| s + 1) {
                return Err(E::SecondSyllable);
            }
            last = Some((seq, p));
            place[p as usize] = i as u32;
            firsts.push(seq[0]);
        }
        let sid_at = starts_of(firsts.iter().copied(), sids.len());
        let (prefixes, fc_off, fc_list) =
            first_characters(t, &sids, &sid_at, ents.iter().map(|e| (seqs.of(e.rd)[0], e.wid)));
        if !s.u32s(f::FC_OFF).eq(fc_off.iter().copied()) || !s.u16s(f::FC_LIST).eq(fc_list.iter().copied()) {
            return Err(E::FirstChars);
        }
        let ub: Vec<[u16; 2]> = s
            .bytes(f::UB)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| [u16::from_le_bytes([x[0], x[1]]), u16::from_le_bytes([x[2], x[3]])])
            .collect();

        // The words the core's records do not answer for, each with all its live entries.
        let of = LiveOf {
            t,
            b: &b,
            cents: ents_view.view(),
            core_rd: core.rd_to_lex.startup_view(),
            core_words: core.base.core_word_count() as u32,
            layer: Some(layer.sweep()),
            dead: &layer.dead_ents,
            place: &place,
            excl,
        };
        let words = of.words(&lv, &sv);
        let (mut off, over) = (s.u32s(f::OVER_OFF), s.bytes(f::OVER_ENT).as_chunks::<16>().0);
        if !s.u32s(f::TOUCHED).eq(words.iter().map(|w| w.0)) || off.len() != words.len() + 1 || off.next() != Some(0) {
            return Err(E::Touched);
        }
        let (mut live, mut at) = (Vec::new(), 0usize);
        for (&(_, wix), end) in words.iter().zip(off) {
            of.entries(wix, &mut live);
            let same = |x: &[u8; 16], l: &(u32, f64, u64)| {
                (crate::le32(x, 0), crate::le32(x, 4), crate::le64(x, 8)) == (l.0, 0, l.1.to_bits())
            };
            if end as usize != at + live.len()
                || end as usize > over.len()
                || !over[at..end as usize].iter().zip(&live).all(|(x, l)| same(x, l))
            {
                return Err(E::Touched);
            }
            at = end as usize;
        }
        if at != over.len() {
            return Err(E::Touched);
        }
        drop(of);
        let (touched, rank) = marked(lm.vocab_len(), words.iter().map(|w| w.0));
        let extra = extra_prefixes(t, &prefixes);
        let finished = t.res.prefixes.len() + extra.len();
        let sums =
            Change::from_image(s, finished as u32, finished + sids.len(), core.ents.len() + n, lm.class_slots())?;
        let (off, n) = pack.tab(f::RX);
        let (over_at, over_n) = pack.tab(f::OVER_ENT);
        Ok(LayerOrder {
            sids,
            rx: U32s::Mapped { image: pack.image.clone(), off, n },
            second: Table::section(pack, f::SECOND),
            ub_most: block_most(&ub),
            ub: Table::section(pack, f::UB),
            sid_at: sid_at.into(),
            prefixes,
            extra,
            fc_off: fc_off.into(),
            fc_list: fc_list.into(),
            touched,
            rank,
            over_off: Table::section(pack, f::OVER_OFF),
            over_at: Table::Mapped { image: pack.image.clone(), off: over_at, n: over_n, stride: f::ELEM[f::OVER_ENT] },
            over_lp: Table::Mapped {
                image: pack.image.clone(),
                off: over_at + 8,
                n: over_n,
                stride: f::ELEM[f::OVER_ENT],
            },
            sums,
        })
    }

    pub(super) fn write_pack_image(&self, out: &mut crate::packimg::Out) {
        use crate::packimg as f;
        out.u32s(f::RX, self.rx.all().iter());
        out.u16s(f::SECOND, self.second.to_vec());
        out.u16s(f::UB, self.ub.to_vec().into_flattened());
        out.u32s(f::FC_OFF, self.fc_off.iter().copied());
        out.u16s(f::FC_LIST, self.fc_list.iter().copied());
        out.u32s(f::TOUCHED, (0..self.touched.len() as u32 * 64).filter(|&w| bit(&self.touched, w)));
        out.u32s(f::OVER_OFF, self.over_off.to_vec());
        for (at, lp) in self.over_at.to_vec().into_iter().zip(self.over_lp.to_vec()) {
            out.u32s(f::OVER_ENT, [at, 0]);
            out.u64s(f::OVER_ENT, [lp.to_bits()]);
        }
        let c = &self.sums;
        out.u32s(f::SUM_UNITS, c.units.iter().copied());
        c.delta.iter().for_each(|h| out.0[f::SUM_DELTA].extend_from_slice(&h.to_le()));
        out.u32s(f::SUM_OFF, c.off.iter().copied());
        for (&cw, x) in c.class.iter().zip(&c.emit) {
            out.u32s(f::SUM_CLS, [cw as u32, 0]);
            out.u64s(f::SUM_CLS, [x.to_bits()]);
        }
        c.gone.iter().for_each(|h| out.0[f::SUM_GONE].extend_from_slice(&h.to_le()));
        out.u64s(f::SUM_GONE_EMIT, c.gone_emit.iter().map(|x| x.to_bits()));
    }

    pub(super) fn same_as(&self, o: &LayerOrder) -> Result<(), String> {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let heads = |v: &[PrefixTabHead]| v.iter().map(|h| h.to_le()).collect::<Vec<_>>();
        let (a, c) = (&self.sums, &o.sums);
        let same = [
            ("sids", self.sids == o.sids),
            ("rx", self.rx.all().iter().eq(o.rx.all().iter())),
            ("second", self.second.to_vec() == o.second.to_vec()),
            ("ub", self.ub.to_vec() == o.ub.to_vec()),
            ("ub_most", self.ub_most == o.ub_most),
            ("sid_at", self.sid_at == o.sid_at),
            ("prefixes", self.prefixes == o.prefixes),
            ("extra", self.extra == o.extra),
            ("fc_off", self.fc_off == o.fc_off),
            ("fc_list", self.fc_list == o.fc_list),
            ("touched", self.touched == o.touched),
            ("rank", self.rank == o.rank),
            ("over_off", self.over_off.to_vec() == o.over_off.to_vec()),
            ("over_at", self.over_at.to_vec() == o.over_at.to_vec()),
            ("over_lp", bits(&self.over_lp.to_vec()) == bits(&o.over_lp.to_vec())),
            ("sums units", a.units == c.units && a.open == c.open),
            ("sums delta", heads(&a.delta) == heads(&c.delta)),
            ("sums off", a.off == c.off),
            ("sums class", a.class == c.class),
            ("sums emit", bits(&a.emit) == bits(&c.emit)),
            ("sums gone", heads(&a.gone) == heads(&c.gone)),
            ("sums gone_emit", bits(&a.gone_emit) == bits(&c.gone_emit)),
        ];
        same.iter().find(|x| !x.1).map_or(Ok(()), |x| Err(format!("layer order {}", x.0)))
    }

    fn first_chars(&self, u: &Unit) -> &[u16] {
        let g = if u.done {
            self.sids.find(&u.chars, u.tone).map(|s| self.prefixes.len() + s)
        } else {
            self.prefixes.binary_search_by(|p| p.as_slice().cmp(&u.chars)).ok()
        };
        g.map_or(&[], |g| self.group_chars(g))
    }
    fn group_chars(&self, g: usize) -> &[u16] {
        &self.fc_list[self.fc_off[g] as usize..self.fc_off[g + 1] as usize]
    }

    #[inline]
    fn over(&self, wid: u32) -> Option<impl Iterator<Item = Over> + '_> {
        self.over_rank(wid).map(|r| {
            (self.over_off.get(r)..self.over_off.get(r + 1))
                .map(|i| Over { at: self.over_at.get(i as usize), lp: self.over_lp.get(i as usize) })
        })
    }
    #[inline]
    fn over_rank(&self, wid: u32) -> Option<usize> {
        let (k, b) = (wid as usize / 64, wid % 64);
        let w = self.touched[k];
        (w >> b & 1 == 1).then(|| self.rank[k] as usize + (w & ((1 << b) - 1)).count_ones() as usize)
    }
    fn sweep(&self) -> OrderSweep<'_> {
        OrderSweep {
            o: self,
            rx: self.rx.startup_view(),
            over_off: self.over_off.startup_view(),
            over_at: self.over_at.startup_view(),
            over_lp: self.over_lp.startup_view(),
        }
    }

    #[cfg(test)]
    pub(super) fn field_bytes(&self) -> Vec<(&'static str, usize)> {
        let of = std::mem::size_of_val::<[u32]>;
        vec![
            ("layer order", self.rx.heap() + of(&self.sid_at) + self.second.heap()),
            ("layer bounds", self.ub.heap() + self.ub_most.len() * 4),
            (
                "layer first characters",
                of(&self.fc_off)
                    + self.fc_list.len() * 2
                    + self.prefixes.iter().map(|p| 24 + p.capacity() * 4).sum::<usize>(),
            ),
            ("layer sums", self.sums.bytes()),
            (
                "touched words",
                self.touched.len() * 8
                    + of(&self.rank)
                    + self.over_off.heap()
                    + self.over_at.heap()
                    + self.over_lp.heap(),
            ),
        ]
    }
}

#[cfg(test)]
mod change_by_list;

mod after;
mod row;
mod start;
pub(crate) use after::{AfterDigits, Ratio};
pub(crate) use row::{RunScratch, Spot};
pub(super) use start::{StartFill, StartRows, StartWalk, seen_p};
