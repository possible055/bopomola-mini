// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use crate::predict::{
    CappedLexicon, Ent, Ents, EntsStartupView, HashSet, IndexCore, KeyIds, Lexicon, Lm, Ordering, Syl, Table,
    TableView, U32StartupView, U32s, parse_syl, places_of_wix, syl_in,
};

/// The layer's part of the index: the readings whose entries the lexicon's layer holds (the core readings it replaces and its own), the same
/// 24-byte entries, with `wix` in the one numbering over both parts.
pub(in crate::predict) struct IndexLayer {
    pub(in crate::predict) ents: Ents,
    /// The syllables only the layer has, from the lexicon's id `core.syls.len()` on.
    pub(in crate::predict) syls: Vec<Option<Syl>>,
    /// Layer reading number (text order among the layer's readings) -> the lexicon's reading index.
    pub(in crate::predict) rd_to_lex: U32s,
    /// Per layer reading number: how many core reading numbers sort before it (its place among the core's readings).
    pub(in crate::predict) ins: U32s,
    /// One bit per core reading number: the layer replaces that reading, so the core's entries of it are skipped.
    pub(in crate::predict) dead: Vec<u64>,
    pub(in crate::predict) dead_ents: Vec<u64>,
    pub(in crate::predict) toneless: HashSet<Vec<char>>,
    pub(in crate::predict) by_wix: Table<(u32, u32)>,
}

pub(in crate::predict) struct LayerSweep<'a> {
    pub(in crate::predict) ents: EntsStartupView<'a>,
    pub(in crate::predict) rd_to_lex: U32StartupView<'a>,
    pub(in crate::predict) ins: U32StartupView<'a>,
    pub(in crate::predict) by_wix: TableView<'a, (u32, u32)>,
}

impl LayerSweep<'_> {
    pub(in crate::predict) fn of_wix(&self, wix: u32) -> impl Iterator<Item = u32> + '_ {
        places_of_wix(self.by_wix.len(), wix, |i| self.by_wix.get(i))
    }
    pub(in crate::predict) fn rk(&self, rd: u32) -> u64 {
        layer_rk(self.ins.get(rd as usize), rd)
    }
}

#[inline]
pub(in crate::predict) fn core_rk(rd: u32) -> u64 {
    (rd as u64) << 32 | u32::MAX as u64
}

/// `Index::rk` of the layer's reading `rd`, which has `ins` readings of the core before it.
#[inline]
fn layer_rk(ins: u32, rd: u32) -> u64 {
    (ins as u64) << 32 | rd as u64
}

/// The index order of two entries of the layer: score, word length, reading, then the word's bytes (the `wix` of the layer's words is not in byte
/// order against the core's).
pub(in crate::predict) fn layer_ent_order(lv: &crate::LexStartupView<'_>, a: &Ent, b: &Ent) -> Ordering {
    b.lp.partial_cmp(&a.lp)
        .unwrap_or(Ordering::Equal)
        .then(a.wlen.cmp(&b.wlen))
        .then(a.rd.cmp(&b.rd))
        .then_with(|| lv.word_by_wix(a.wix).cmp(&lv.word_by_wix(b.wix)))
}

impl IndexLayer {
    #[inline]
    pub(in crate::predict) fn rk(&self, rd: u32) -> u64 {
        layer_rk(self.ins.get(rd as usize), rd)
    }

    pub(in crate::predict) fn sweep(&self) -> LayerSweep<'_> {
        LayerSweep {
            ents: self.ents.startup_view(),
            rd_to_lex: self.rd_to_lex.startup_view(),
            ins: self.ins.startup_view(),
            by_wix: self.by_wix.startup_view(),
        }
    }

    pub(in crate::predict) fn new(core: &IndexCore, capped: &CappedLexicon, lm: &Lm) -> IndexLayer {
        let lex = &**capped.base();
        let lv = lex.startup_view();
        let (syls, rank) = IndexLayer::syllables(core, lex);
        let syl = |s: u32| syl_in(&core.syls, &syls, s);
        let by_text =
            |a: &KeyIds<'_>, b: &KeyIds<'_>| a.iter().map(|s| rank[s as usize]).cmp(b.iter().map(|s| rank[s as usize]));
        let mut kept: Vec<usize> =
            lex.layer_readings().filter(|&r| lv.key_of(r).iter().all(|s| syl(s).is_some())).collect();
        kept.sort_by(|&a, &b| by_text(&lv.key_of(a), &lv.key_of(b)));
        #[cfg(test)]
        {
            let names = lex.syl_names();
            let text = |r: usize| lv.key_of(r).iter().map(|s| names[s as usize].as_str()).collect::<Vec<_>>();
            assert!(
                kept.windows(2).all(|w| text(w[0]) <= text(w[1])),
                "the layer's readings by the names of their syllables"
            );
        }
        let n_core = core.rd_to_lex.len();
        // Temporarily map `core.rd_to_lex` if file-backed so `gallop` never touches `BlockCache`.
        let rd_view = core.rd_to_lex.startup_view();
        let core_key = |i: usize| lv.reading_syl_ids(rd_view.get(i) as usize);
        let (mut rd_to_lex, mut ents, mut ins, mut dead) =
            (Vec::new(), Vec::new(), Vec::new(), vec![0u64; n_core.div_ceil(64)]);
        let sv = lm.startup_view();
        let mut lo = 0;
        for (rd, &r) in kept.iter().enumerate() {
            // Its place among the core's readings; a core reading with the same text is the one the layer replaces.
            // The layer's readings are in text order, so each place is at or after the last one.
            let k = lv.key_of(r);
            lo = crate::gallop(lo, n_core, |i| by_text(&core_key(i), &k) == Ordering::Less);
            if lo < n_core && by_text(&core_key(lo), &k) == Ordering::Equal {
                dead[lo / 64] |= 1 << (lo % 64);
            }
            ins.push(lo as u32);
            rd_to_lex.push(r as u32);
            for e in capped.main_list_with_view(&lv, r, &sv) {
                let word = lv.str_at(e.off, e.len);
                ents.push(Ent {
                    lp: e.score,
                    wid: sv.word_id(&word).unwrap_or(u32::MAX),
                    wix: lv.find_wix(&word).expect("an entry's word"),
                    rd: rd as u32,
                    wlen: word.chars().count() as u32,
                });
            }
        }
        drop(rd_view);
        drop(sv);
        ents.sort_by(|a, b| layer_ent_order(&lv, a, b));
        ents.shrink_to_fit();
        rd_to_lex.shrink_to_fit();
        ins.shrink_to_fit();
        let (dead_ents, toneless) = IndexLayer::derived(core, &dead, &syls);
        let mut by_wix: Vec<(u32, u32)> = ents.iter().enumerate().map(|(i, e)| (e.wix, i as u32)).collect();
        by_wix.sort_unstable();
        IndexLayer {
            ents: Ents::Built(ents),
            syls,
            rd_to_lex: U32s::Built(rd_to_lex),
            ins: U32s::Built(ins),
            dead,
            dead_ents,
            toneless,
            by_wix: by_wix.into(),
        }
    }

    pub(in crate::predict) fn syllables(core: &IndexCore, lex: &Lexicon) -> (Vec<Option<Syl>>, Vec<u32>) {
        let names = lex.syl_names();
        let syls = names[core.syls.len()..].iter().map(|s| parse_syl(s)).collect();
        let mut by_name: Vec<u32> = (0..names.len() as u32).collect();
        by_name.sort_unstable_by_key(|&i| names[i as usize].as_str());
        let mut rank = vec![0u32; names.len()];
        by_name.iter().enumerate().for_each(|(k, &i)| rank[i as usize] = k as u32);
        (syls, rank)
    }

    pub(in crate::predict) fn derived(
        core: &IndexCore,
        dead: &[u64],
        syls: &[Option<Syl>],
    ) -> (Vec<u64>, HashSet<Vec<char>>) {
        let mut dead_ents = vec![0u64; core.ents.len().div_ceil(64)];
        for (i, e) in core.ents.startup_view().view().iter().enumerate() {
            dead_ents[i / 64] |= (dead[e.rd as usize / 64] >> (e.rd % 64) & 1) << (i % 64);
        }
        let mut toneless: HashSet<Vec<char>> = syls.iter().flatten().map(|s| s.chars.clone()).collect();
        toneless.shrink_to_fit();
        (dead_ents, toneless)
    }

    pub(in crate::predict) fn of_wix(&self, wix: u32) -> impl Iterator<Item = u32> + '_ {
        places_of_wix(self.by_wix.len(), wix, |i| self.by_wix.get(i))
    }

    pub(in crate::predict) fn same_as(&self, o: &IndexLayer) -> Result<(), String> {
        fn eq<T: PartialEq>(name: &str, a: T, b: T) -> Result<(), String> {
            if a == b { Ok(()) } else { Err(format!("layer {name}")) }
        }
        let ents =
            |l: &IndexLayer| l.ents.iter().map(|e| (e.lp.to_bits(), e.wid, e.wix, e.rd, e.wlen)).collect::<Vec<_>>();
        eq("ents", ents(self), ents(o))?;
        eq("syls", &self.syls, &o.syls)?;
        let all = |t: &U32s| t.all().iter().collect::<Vec<u32>>();
        eq("rd_to_lex", all(&self.rd_to_lex), all(&o.rd_to_lex))?;
        eq("ins", all(&self.ins), all(&o.ins))?;
        eq("dead", &self.dead, &o.dead)?;
        eq("dead_ents", &self.dead_ents, &o.dead_ents)?;
        eq("toneless", &self.toneless, &o.toneless)?;
        eq("by_wix", self.by_wix.to_vec(), o.by_wix.to_vec())
    }
}
