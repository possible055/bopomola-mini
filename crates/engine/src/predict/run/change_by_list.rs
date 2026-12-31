// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/run/change_by_list.rs (Apache-2.0) for Mini.
use super::*;

pub(super) type Join = (u32, bool, [f64; 2], Option<(usize, f64)>);

/// The parts, in the order of the words: per word its best score in each unit before and after, in two lists, and the units of both in order.
#[allow(clippy::type_complexity)]
pub(super) fn joins<'s>(
    of_layer: &[u32],
    &(t, b, cents, dead): &(&Tables, &crate::predidx::order::LoadView<'_>, &EntsView<'_>, &[u64]),
    &(ents, by_wix, core_words): &(&[Ent], &[(u32, u32)], u32),
    first: &FirstUnits,
    seq: impl Fn(u32) -> &'s [u16],
    sv: &crate::lm::LmStartupView<'_>,
) -> Vec<Join> {
    let mut joins = Vec::new();
    let (mut before, mut after) = (Vec::<(u32, f64)>::new(), Vec::<(u32, f64)>::new());
    // Entries come best first, but for the layer's after the core's.
    let better = |v: &mut Vec<(u32, f64)>, units: &[u32], lp: f64| {
        for &u in units {
            match v.iter_mut().find(|x| x.0 == u) {
                Some(x) => x.1 = x.1.max(lp),
                None => v.push((u, lp)),
            }
        }
    };
    for &wix in of_layer {
        before.clear();
        after.clear();
        let mut wid = u32::MAX;
        if wix < core_words {
            for i in t.places(b, t.word_in(b, wix)) {
                let pos = t.pos_in(b, i);
                let e = cents.get(pos as usize);
                wid = e.wid;
                better(&mut before, first.of_core(t, i), e.lp);
                if !bit(dead, pos) {
                    better(&mut after, first.of_core(t, i), e.lp);
                }
            }
        }
        for &(_, p) in by_wix[by_wix.partition_point(|x| x.0 < wix)..].iter().take_while(|x| x.0 == wix) {
            wid = ents[p as usize].wid;
            better(&mut after, first.under(seq(p)[0]), ents[p as usize].lp);
        }
        let wid = (wid != u32::MAX).then_some(wid);
        let mut both: Vec<u32> = before.iter().chain(&after).map(|x| x.0).collect();
        both.sort_unstable();
        both.dedup();
        for u in both {
            let of = |v: &[(u32, f64)]| v.iter().find(|x| x.0 == u).map(|x| x.1);
            let (old, new) = (of(&before), of(&after));
            if old.map(f64::to_bits) != new.map(f64::to_bits) {
                joins.extend(
                    [old.map(|lp| (lp, false)), new.map(|lp| (lp, true))]
                        .into_iter()
                        .flatten()
                        .map(|(lp, plus)| (u, plus, sv.unigram_back_both(wid, lp), sv.class_emit(wid))),
                );
            }
        }
    }
    joins
}

fn of(joins: &[Join], finished: u32, slots: usize) -> Change {
    let by_unit = || joins.chunk_by(|a, b| a.0 == b.0);
    let n = by_unit().count();
    let open = by_unit().take_while(|c| c[0].0 < finished).count();
    let (mut units, mut delta, mut off, mut gone) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n + 1), Vec::with_capacity(n - open));
    let (mut class, mut emit, mut gone_emit) = (Vec::new(), Vec::new(), Vec::new());
    off.push(0);
    let mut dense = vec![(0.0, 0.0); slots];
    for of in by_unit() {
        let (mut d, mut g) = (PrefixTabHead::default(), PrefixTabHead::default());
        dense.fill((0.0, 0.0));
        for &(_, plus, pb, c) in of {
            d.put(plus, pb, c, &mut |cw, x| dense[cw].0 += x);
            if !plus {
                g.put(true, pb, c, &mut |cw, x| dense[cw].1 += x);
            }
        }
        let done = of[0].0 >= finished;
        units.push(of[0].0);
        delta.push(d);
        for (cw, x) in dense.iter().enumerate().filter(|(_, x)| x.0 != 0.0 || done && x.1 != 0.0) {
            class.push(cw as u16);
            emit.push(x.0);
            if done {
                gone_emit.push(x.1);
            }
        }
        if done {
            gone.push(g);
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

pub(super) fn check(mut joins: Vec<Join>, finished: u32, slots: usize, got: &Change) {
    joins.sort_by_key(|j| j.0);
    let want = of(&joins, finished, slots);
    let heads = |v: &[PrefixTabHead]| v.iter().map(|h| h.to_le()).collect::<Vec<_>>();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(
        got.units == want.units && got.off == want.off && got.class == want.class && got.open == want.open,
        "units and classes"
    );
    assert!(heads(&got.delta) == heads(&want.delta) && heads(&got.gone) == heads(&want.gone), "sums");
    assert!(bits(&got.emit) == bits(&want.emit) && bits(&got.gone_emit) == bits(&want.gone_emit), "class sums");
}
