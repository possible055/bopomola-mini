// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use super::layer::layer_ent_order;
use crate::predict::{
    Arc, CappedLexicon, ENT_BYTES, Elem, Ent, Ents, EntsView, Index, IndexCore, IndexLayer, KeyIds, Lm, Ordering,
    Table, U32s, run, syl_in,
};

impl IndexLayer {
    fn from_image(
        core: &IndexCore,
        capped: &CappedLexicon,
        lm: &Lm,
        pack: &crate::packimg::PackImage,
        s: &crate::packimg::Sections<'_>,
    ) -> Result<IndexLayer, crate::packimg::PackImgError> {
        use crate::packimg::{self as f, PackImgError as E};
        let lex = capped.base();
        let (lv, sv) = (lex.startup_view(), lm.startup_view());
        let (syls, rank) = IndexLayer::syllables(core, lex);
        let by_text =
            |a: &KeyIds<'_>, b: &KeyIds<'_>| a.iter().map(|s| rank[s as usize]).cmp(b.iter().map(|s| rank[s as usize]));
        let listed = |r: usize| lv.key_of(r).iter().all(|s| syl_in(&core.syls, &syls, s).is_some());
        // The readings: the layer's that can be listed, by their text, each with its place among the core's.
        let (n_core, rd_view) = (core.rd_to_lex.len(), core.rd_to_lex.startup_view());
        let core_key = |i: usize| lv.reading_syl_ids(rd_view.get(i) as usize);
        let readings: Vec<usize> = s.u32s(f::IDX_RD_TO_LEX).map(|r| r as usize).collect();
        if s.len(f::IDX_INS) != readings.len() || readings.len() != lex.layer_readings().filter(|&r| listed(r)).count()
        {
            return Err(E::IndexReadings);
        }
        let mut dead = vec![0u64; n_core.div_ceil(64)];
        for (k, (&r, at)) in readings.iter().zip(s.u32s(f::IDX_INS)).enumerate() {
            let at = at as usize;
            if r >= lex.n_readings() || !lex.in_layer(r) || !listed(r) || at > n_core {
                return Err(E::IndexReadings);
            }
            let key = lv.key_of(r);
            if k > 0 && by_text(&lv.key_of(readings[k - 1]), &key) != Ordering::Less
                || at > 0 && by_text(&core_key(at - 1), &key) != Ordering::Less
            {
                return Err(E::IndexReadings);
            }
            match (at < n_core).then(|| by_text(&core_key(at), &key)) {
                Some(Ordering::Less) => return Err(E::IndexReadings),
                Some(Ordering::Equal) => dead[at / 64] |= 1 << (at % 64),
                _ => {}
            }
        }
        drop(rd_view);
        // The entries: their fields in range, the order of the index, the model's number of each word.
        let ents = EntsView::Le(s.bytes(f::IDX_ENTS).as_chunks::<ENT_BYTES>().0);
        let n_words = lex.core_word_count() + lex.layer_words();
        if ents.iter().any(|e| e.wix as usize >= n_words || e.rd as usize >= readings.len() || !e.lp.is_finite()) {
            return Err(E::IndexEnts);
        }
        let mut words: Vec<(u32, u32, u32)> = ents.iter().map(|e| (e.wix, 0, 0)).collect();
        words.sort_unstable();
        words.dedup();
        for x in &mut words {
            let w = lv.word_by_wix(x.0);
            (x.1, x.2) = (sv.word_id(&w).unwrap_or(u32::MAX), w.chars().count() as u32);
        }
        let mut ends = vec![0u32; readings.len() + 1];
        let mut prev = None::<Ent>;
        for e in ents.iter() {
            let x = words[words.binary_search_by_key(&e.wix, |x| x.0).expect("a word of the entries")];
            if (e.wid, e.wlen) != (x.1, x.2) || prev.is_some_and(|p| layer_ent_order(&lv, &p, &e) == Ordering::Greater)
            {
                return Err(E::IndexEnts);
            }
            ends[e.rd as usize + 1] += 1;
            prev = Some(e);
        }
        drop(words);
        // Per reading the words of the lexicon under it, each as often.
        (1..ends.len()).for_each(|i| ends[i] += ends[i - 1]);
        let (starts, mut at, mut of_rd) = (ends.clone(), ends, vec![0u32; ents.len()]);
        for (pos, e) in ents.iter().enumerate() {
            of_rd[at[e.rd as usize] as usize] = pos as u32;
            at[e.rd as usize] += 1;
        }
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for (k, &r) in readings.iter().enumerate() {
            got.clear();
            want.clear();
            got.extend(of_rd[starts[k] as usize..starts[k + 1] as usize].iter().map(|&pos| {
                let entry = ents.get(pos as usize);
                (lv.word_by_wix(entry.wix), entry.lp.to_bits())
            }));
            want.extend(
                capped
                    .main_list_with_view(&lv, r, &sv)
                    .into_iter()
                    .map(|entry| (lv.str_at(entry.off, entry.len), entry.score.to_bits())),
            );
            if got != want {
                got.sort_unstable();
                want.sort_unstable();
                if got != want {
                    return Err(E::IndexEnts);
                }
            }
        }
        // Pairs that ascend strictly and each say the word of their entry are the entries' own, each once.
        let by_wix = s.bytes(f::IDX_BY_WIX).as_chunks::<8>().0;
        let pair = |i: usize| <(u32, u32)>::of_le(&by_wix[i]);
        if by_wix.len() != ents.len()
            || (0..by_wix.len()).any(|i| {
                pair(i).1 as usize >= ents.len()
                    || ents.get(pair(i).1 as usize).wix != pair(i).0
                    || i > 0 && pair(i - 1) >= pair(i)
            })
        {
            return Err(E::IndexByWix);
        }
        let (dead_ents, toneless) = IndexLayer::derived(core, &dead, &syls);
        let u32s = |i: usize| {
            let (off, n) = pack.tab(i);
            U32s::Mapped { image: pack.image.clone(), off, n }
        };
        let (off, n) = pack.tab(f::IDX_ENTS);
        Ok(IndexLayer {
            ents: Ents::Mapped { image: pack.image.clone(), off, n },
            syls,
            rd_to_lex: u32s(f::IDX_RD_TO_LEX),
            ins: u32s(f::IDX_INS),
            dead,
            dead_ents,
            toneless,
            by_wix: Table::section(pack, f::IDX_BY_WIX),
        })
    }
}

impl Index {
    pub(crate) fn write_pack_image(&self, out: &mut crate::packimg::Out) {
        use crate::packimg as f;
        let l = self.layer.as_ref().expect("an index with a layer");
        l.ents.iter().for_each(|e| out.0[f::IDX_ENTS].extend_from_slice(&e.to_le()));
        out.u32s(f::IDX_RD_TO_LEX, l.rd_to_lex.all().iter());
        out.u32s(f::IDX_INS, l.ins.all().iter());
        out.u32s(f::IDX_BY_WIX, l.by_wix.to_vec().into_iter().flat_map(|x| [x.0, x.1]));
        self.order.write_pack_image(out);
    }

    pub(crate) fn from_pack_image(
        core: Arc<IndexCore>,
        capped: &CappedLexicon,
        lm: &Lm,
        pack: &crate::packimg::PackImage,
        s: &crate::packimg::Sections<'_>,
    ) -> Result<Index, crate::packimg::PackImgError> {
        let (lex, excl) = (capped.base().clone(), capped.pred_excl().clone());
        let layer = IndexLayer::from_image(&core, capped, lm, pack, s)?;
        let order = run::LayerOrder::from_image(&core, &layer, &lex, &excl, lm, pack, s)?;
        Ok(Index { core, layer: Some(layer), lex, excl, order, starts: Default::default() })
    }
}
