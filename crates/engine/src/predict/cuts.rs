// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/cuts.rs (Apache-2.0) for Mini.
use super::run::{IN_LAYER, bit};
use super::{Hit, Index, Mode, ScanCancel, Unit, compat_in};
use crate::predidx::order::{LEN_MOST, Sids, Window};

pub(super) struct Cut {
    units: Vec<Unit>,
    mode: Mode,
    pub(super) positions: Vec<u32>,
}

impl Cut {
    pub(super) fn is(&self, units: &[Unit], mode: Mode) -> bool {
        self.mode == mode && self.units == units
    }
}

type Set = u64;

fn set(queries: &[&mut Cut], holds: impl Fn(&[Unit]) -> bool) -> Set {
    queries.iter().enumerate().map(|(i, c)| Set::from(holds(&c.units)) << i).sum()
}

fn takers(queries: &[&mut Cut], sids: &Sids, k: usize) -> Vec<Set> {
    let mut of = vec![0; sids.len()];
    for (i, c) in queries.iter().enumerate() {
        if let Some(u) = c.units.get(k) {
            sids.starting(&u.chars).filter(|&s| !u.done || sids.tone(s) == u.tone).for_each(|s| of[s] |= 1 << i);
        }
    }
    of
}

impl Index {
    pub(super) fn cuts(&self, queries: Vec<(&[Unit], Mode)>, cancel: ScanCancel<'_>) -> Vec<Cut> {
        let mut cuts: Vec<Cut> = queries
            .into_iter()
            .map(|(units, mode)| Cut { units: units.to_vec(), mode, positions: Vec::new() })
            .collect();
        cuts.sort_by(|a, b| a.units[0].chars.cmp(&b.units[0].chars));
        for same_first in cuts.chunk_by_mut(|a, b| a.units[0].chars == b.units[0].chars) {
            for some in same_first.chunks_mut(Set::BITS as usize) {
                self.pass(&mut some.iter_mut().collect::<Vec<_>>(), cancel);
                if cancel.is_stale() {
                    return Vec::new();
                }
            }
        }
        cuts
    }

    fn pass(&self, queries: &mut [&mut Cut], cancel: ScanCancel<'_>) {
        let (t, o) = (&self.core.order, &self.order);
        let first = queries[0].units[0].chars.clone();
        let alone = set(queries, |units| units.len() == 1);
        let mapped = self.core.ents.is_mapped();
        // A file's words are as long as their readings (checked at load); a core made from text may hold others, which the reading then decides.
        let of_length: Vec<Set> = (0..=LEN_MOST as usize)
            .map(|n| set(queries, |units| !mapped || units.len().min(LEN_MOST as usize) == n))
            .collect();
        let settled = set(queries, |units| mapped && units.len() <= 2);
        // For each part: per first syllable, and per second syllable's number plus one (0: none).
        let sets = |sids: &Sids| -> [Vec<Set>; 2] {
            [takers(queries, sids, 0), std::iter::once(alone).chain(takers(queries, sids, 1)).collect()]
        };
        let (core, layer) = (sets(&t.res.sids), sets(&o.sids));
        let mut put = |at: u32, hit: &dyn Fn() -> Hit, mut fit: Set, settled: Set| {
            let entry = std::cell::OnceCell::new();
            while fit != 0 {
                let one = fit.isolate_lowest_one();
                let c = &mut queries[one.trailing_zeros() as usize];
                // From the third syllable on only the reading tells.
                if one & settled != 0
                    || compat_in(&c.units, c.mode, &self.hsyl_ids(*entry.get_or_init(hit)), |s| self.syl(s))
                {
                    c.positions.push(at);
                }
                fit ^= one;
            }
        };
        let mut window = Window::default();
        let mut poll = cancel.poll();
        for s in t.res.sids.starting(&first).filter(|&s| core[0][s] != 0) {
            for place in t.res.sid_at[s]..t.res.sid_at[s + 1] {
                if poll() {
                    return;
                }
                let (length, second) = t.length_and_second(&mut window, place);
                let fit = core[0][s] & core[1][second as usize] & of_length[length];
                if fit != 0 {
                    let pos = t.pos_in(t.bytes(), place);
                    if !self.layer.as_ref().is_some_and(|l| bit(&l.dead_ents, pos)) {
                        put(pos, &|| Hit(self.core.ents.get(pos as usize), false), fit, settled);
                    }
                }
            }
        }
        let Some(l) = &self.layer else { return };
        for s in o.sids.starting(&first).filter(|&s| layer[0][s] != 0) {
            for place in o.sid_at[s] as usize..o.sid_at[s + 1] as usize {
                if poll() {
                    return;
                }
                let (pos, fit) = (o.rx.get(place), layer[0][s] & layer[1][o.second.get(place) as usize]);
                put(pos | IN_LAYER, &|| Hit(l.ents.get(pos as usize), true), fit, 0);
            }
        }
    }
}
