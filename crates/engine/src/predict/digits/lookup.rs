use super::is_alphabet;
use super::legal::DigitCounts;
use crate::language::layout::Layout;
use crate::lm::{Lm, PlainCtx};
use crate::predict::lpz::PrefixTabHead;
use crate::predict::{Ent, Index, PSums, Unit};
use std::collections::HashMap;

pub(super) struct ModelScores {
    ids: Box<[u32]>,
    scaled: Box<[i32]>,
    exact: Box<[f64]>,
}

impl ModelScores {
    const SCALE: f64 = 100_000_000.0;

    fn new(mut rows: Vec<(u32, f64)>) -> Self {
        rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        rows.dedup_by_key(|r| r.0);
        let mut exact = Vec::new();
        let (ids, scaled): (Vec<_>, Vec<_>) = rows
            .into_iter()
            .map(|(id, lp)| {
                // Most lexicon scores have eight decimal places. Keep the original bits if scaling is not lossless.
                let code = (lp * Self::SCALE).round() as i32;
                if code < 0 && (f64::from(code) / Self::SCALE).to_bits() == lp.to_bits() {
                    (id, code)
                } else {
                    let index = i32::try_from(exact.len()).expect("too many digit model scores");
                    exact.push(lp);
                    (id, index)
                }
            })
            .unzip();
        Self { ids: ids.into(), scaled: scaled.into(), exact: exact.into() }
    }

    pub(super) fn seen_under_unit(&self, row: impl Iterator<Item = (u32, u32)>, mut visit: impl FnMut(u32, u32, f64)) {
        let mut at = 0;
        for (wid, count) in row {
            at = crate::gallop(at, self.ids.len(), |i| self.ids[i] < wid);
            let Some(&id) = self.ids.get(at) else { break };
            if id == wid {
                let code = self.scaled[at];
                let lp = if code < 0 { f64::from(code) / Self::SCALE } else { self.exact[code as usize] };
                visit(wid, count, lp);
                at += 1;
            }
        }
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        size_of_val(&*self.ids) + size_of_val(&*self.scaled) + size_of_val(&*self.exact)
    }
}

type Reading = (u32, Option<char>);

pub(super) struct Closed {
    head: PrefixTabHead,
    class_sums: Option<(Box<[u16]>, Box<[f64]>)>,
    scores: Option<Box<ModelScores>>,
    pub(super) wix: Box<[u32]>,
    pub(super) sum_nd: u64,
    pub(super) start_nv: u64,
    pub(super) start_seen: [f64; 2],
    pub(super) start_away: [f64; 2],
}

impl Closed {
    pub(super) fn seen_under_unit(
        &self,
        idx: &Index,
        u: &Unit,
        pid: u32,
        ctx: &PlainCtx<'_>,
        mut visit: impl FnMut(u32, u32, f64),
    ) {
        if let Some(scores) = &self.scores {
            scores.seen_under_unit(ctx.seen(), visit);
        } else {
            for (wid, k) in ctx.seen() {
                if let Some(lp) = idx.seen_lp(wid, &u.chars, pid, Some(u)) {
                    visit(wid, k, lp);
                }
            }
        }
    }

    pub(super) fn sums(&self, prof: usize, digit_ctx: bool) -> Option<PSums<'_>> {
        let classes = if digit_ctx {
            Default::default()
        } else {
            let (ids, values) = self.class_sums.as_ref()?;
            (ids.as_ref(), values.as_ref())
        };
        Some(PSums::from_unit(&self.head, prof, classes))
    }
}

#[derive(Default)]
pub(super) struct DigitLookup {
    pub(super) initial: HashMap<u32, ModelScores>,
    pub(super) closed: HashMap<Reading, Closed>,
}

impl DigitLookup {
    pub(super) fn build(idx: &Index, lm: &Lm, counts: &HashMap<u32, DigitCounts>, start_row: &[(u32, u32)]) -> Self {
        let Some(runs) = idx.core.first_runs() else { return Self::default() };
        let mut initial = HashMap::<u32, Vec<(u32, f64)>>::new();
        let mut overlay = HashMap::<Reading, Vec<Ent>>::new();
        let reading = |sid| {
            let s = idx.syl(sid).expect("indexed syllable");
            (idx.pid(&s.chars).expect("indexed reading"), s.tone)
        };
        if let Some(layer) = &idx.layer {
            let lex = idx.lex.startup_view();
            for &e in &layer.ents {
                let r = layer.rd_to_lex[e.rd as usize];
                let sid = lex.key_of(r as usize).first().expect("indexed reading");
                overlay.entry(reading(sid)).or_default().push(e);
            }
        }

        let sv = lm.startup_view();
        let start = lm.plain_ctx(lm.context_of("<s>"));
        let (m1, mu) = start.mix();
        let pc = start.cv.map(|_| (0..lm.class_slots()).map(|cw| start.pc(cw).unwrap()).collect::<Vec<_>>());
        let mut closed = HashMap::with_capacity(idx.core.syls.len());
        let mut dense = vec![0.0; lm.class_slots()];
        let digit = |&c| Layout::Standard.key_of_symbol(c).is_some_and(is_alphabet);
        let mut add_unit = |sid, mut rows: Vec<Ent>| {
            if rows.is_empty() {
                return;
            }
            let s = idx.syl(sid).expect("indexed syllable");
            let opener = digit(&s.chars[0]).then(|| initial.entry(idx.pid(&s.chars[..1]).unwrap()).or_default());
            // A plain tail absorbs a digit key, even when a late key rejoins a syllable.
            let plain_tail = s.chars.iter().any(digit);
            let mut scores = s.chars.iter().all(digit).then(Vec::new);
            rows.sort_unstable_by(|a, b| a.wix.cmp(&b.wix).then_with(|| b.lp.total_cmp(&a.lp)));
            rows.dedup_by_key(|e| e.wix);
            if let Some(list) = opener {
                list.extend(rows.iter().filter(|e| e.wid != u32::MAX).map(|e| (e.wid, e.lp)));
            }
            let mut head = PrefixTabHead::default();
            let mut wix = Vec::new();
            let (mut sum_nd, mut start_nv) = (0, 0);
            let (mut start_seen, mut start_away) = ([0.0; 2], [0.0; 2]);
            dense.fill(0.0);
            for e in rows {
                let wid = (e.wid != u32::MAX).then_some(e.wid);
                let pb = sv.unigram_back_both(wid, e.lp);
                let class = if plain_tail { sv.class_emit(wid) } else { None };
                if plain_tail && let Some(id) = wid {
                    if let Some(scores) = &mut scores {
                        scores.push((id, e.lp));
                    }
                    if let Ok(i) = start_row.binary_search_by_key(&id, |r| r.0) {
                        let kept = start.kept(start_row[i].1);
                        for (prof, p) in pb.into_iter().enumerate() {
                            let base =
                                class.zip(pc.as_ref()).map_or(p, |((cw, emit), row)| m1 * p + mu * row[cw] * emit);
                            start_seen[prof] += kept + start.back * (p - base);
                            start_away[prof] += base;
                        }
                    }
                }
                if let Some(c) = counts.get(&e.wix) {
                    sum_nd += c.nd;
                    start_nv += c.start;
                    wix.push(e.wix);
                }
                head.put(true, pb, class, &mut |cw, v| dense[cw] += v);
            }
            let class_sums = plain_tail.then(|| {
                let (classes, emits): (Vec<_>, Vec<_>) =
                    dense.iter().enumerate().filter_map(|(i, &v)| (v != 0.0).then_some((i as u16, v))).unzip();
                (classes.into(), emits.into())
            });
            closed.insert(
                reading(sid),
                Closed {
                    head,
                    class_sums,
                    scores: scores.map(|rows| Box::new(ModelScores::new(rows))),
                    wix: wix.into(),
                    sum_nd,
                    start_nv,
                    start_seen,
                    start_away,
                },
            );
        };
        let rd = idx.core.rd_to_lex.startup_view();
        let entries = idx.core.ents.startup(rd.mapping());
        for (sid, positions) in runs {
            let mut rows = overlay.remove(&reading(sid)).unwrap_or_default();
            rows.reserve(positions.len());
            for pos in positions.iter() {
                let i = pos as usize;
                if !idx.layer.as_ref().is_some_and(|l| l.dead_ents[i / 64] >> (i % 64) & 1 != 0) {
                    rows.push(entries.get(i));
                }
            }
            add_unit(sid, rows);
        }
        for rows in overlay.into_values() {
            let sid = idx.hsyl_ids(crate::predict::Hit(rows[0], true)).first().expect("layer reading");
            add_unit(sid, rows);
        }
        let initial = initial.into_iter().map(|(pid, rows)| (pid, ModelScores::new(rows))).collect();
        Self { initial, closed }
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.initial.capacity() * size_of::<(u32, ModelScores)>()
            + self.initial.values().map(ModelScores::bytes).sum::<usize>()
            + self.closed.capacity() * size_of::<(Reading, Closed)>()
            + self
                .closed
                .values()
                .map(|s| {
                    s.scores.as_deref().map_or(0, |row| size_of::<ModelScores>() + row.bytes())
                        + size_of_val(&*s.wix)
                        + s.class_sums.as_ref().map_or(0, |(ids, emits)| size_of_val(&**ids) + size_of_val(&**emits))
                })
                .sum::<usize>()
    }
}

#[test]
fn model_intersection_preserves_exact_scores() {
    let rows = vec![(5, -24.0), (3, -2.123456789), (2, -1.87654321), (3, -3.0), (8, -0.0)];
    let scores = ModelScores::new(rows);
    let mut seen = Vec::new();
    scores.seen_under_unit((1..=8).map(|i| (i, 2 * i)), |id, count, lp| seen.push((id, count, lp.to_bits())));
    let expected = [(2, -1.87654321_f64), (3, -2.123456789), (5, -24.0), (8, -0.0)];
    assert_eq!(seen, expected.map(|(id, lp)| (id, 2 * id, lp.to_bits())));
}
