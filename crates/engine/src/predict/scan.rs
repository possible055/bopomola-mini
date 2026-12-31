// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict/scan.rs (Apache-2.0) for Mini.
use super::*;

pub(crate) struct Scan<'i> {
    idx: &'i Index,
    hits: Vec<Hit>,
    under: HashMap<Vec<char>, Vec<u32>>,
}

impl<'i> Scan<'i> {
    pub(crate) fn new(idx: &'i Index) -> Scan<'i> {
        let live = |i: usize| idx.layer.as_ref().is_none_or(|l| l.dead_ents[i / 64] >> (i % 64) & 1 == 0);
        let core = idx.core.ents.iter().enumerate().filter(|x| live(x.0)).map(|x| Hit(x.1, false));
        let mut hits: Vec<Hit> =
            core.chain(idx.layer.iter().flat_map(|l| l.ents.iter().map(|e| Hit(e, true)))).collect();
        let word = |h: Hit| idx.hword(h);
        hits.sort_by(|a, b| idx.tier_order(&word, (a.0.lp, *a), (b.0.lp, *b)));
        let mut under: HashMap<Vec<char>, Vec<u32>> = HashMap::new();
        for (i, h) in hits.iter().enumerate() {
            let chars = &idx
                .hsyl_ids(*h)
                .first()
                .and_then(|s| idx.syl(s))
                .expect("a listed reading has only zhuyin syllables")
                .chars;
            (1..=chars.len()).for_each(|j| under.entry(chars[..j].to_vec()).or_default().push(i as u32));
        }
        Scan { idx, hits, under }
    }

    fn entries<'s>(&'s self, units: &'s [Unit], mode: Mode) -> impl Iterator<Item = Hit> + 's {
        let of = units.first().and_then(|u| self.under.get(&u.chars)).into_iter().flatten();
        of.map(|&i| self.hits[i as usize])
            .filter(move |&h| compat_in(units, mode, &self.idx.hsyl_ids(h), |s| self.idx.syl(s)))
    }

    pub(crate) fn words(&self, units: &[Unit]) -> Vec<Hit> {
        let mut seen = HashSet::new();
        self.entries(units, Mode::P).filter(|h| seen.insert(h.0.wix)).collect()
    }

    fn row(&self, q: &Query<'_>, mut score: impl FnMut(Hit, usize) -> Option<(usize, f64)>) -> Row {
        let (mut seen, mut n) = (HashSet::new(), [0usize; 3]);
        let mut row: Row = Vec::new();
        for h in self.entries(q.units, q.mode) {
            if q.max_chars.is_some_and(|most| h.0.wlen as usize > most) || self.idx.left_out(h) || !seen.insert(h.0.wix)
            {
                continue;
            }
            // A tier after enough words of the ones before it is not in the row.
            let last = (0..2).find(|&t| n[..=t].iter().sum::<usize>() >= q.limit).unwrap_or(2);
            if let Some((t, s)) = score(h, last) {
                n[t] += 1;
                row.push((h, s, t));
            }
        }
        let word = |h: Hit| self.idx.hword(h);
        row.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| self.idx.tier_order(&word, (a.1, a.0), (b.1, b.0))));
        row.truncate(q.limit);
        row
    }

    pub(super) fn general(&self, lm: &Lm, cfg: Scoring, v: &str, q: &Query<'_>) -> Row {
        self.row(q, score_general(lm, cfg, v, &Default::default()))
    }
}
