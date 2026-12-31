// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predict.rs (Apache-2.0) for Mini.
use crate::predict::{
    Arc, CompactDigitWords, Ent, Ents, HashSet, Lexicon, Lm, Ordering, Syl, U32s, ent_order, parse_syl,
};
#[cfg(test)]
use crate::predict::{KeyIds, PrefixTabHead, WordBuf};

pub(crate) struct SylTables {
    pub(crate) syls: Vec<Option<Syl>>,
    rank: Vec<u32>,
}

impl SylTables {
    pub(crate) fn new(base: &Lexicon) -> SylTables {
        let names = base.syllables();
        let syls: Vec<Option<Syl>> = names.iter().map(|s| parse_syl(s)).collect();
        let mut by_name: Vec<u32> = (0..names.len() as u32).collect();
        by_name.sort_unstable_by_key(|&i| names[i as usize].as_str());
        let mut rank = vec![0u32; names.len()];
        for (k, &i) in by_name.iter().enumerate() {
            rank[i as usize] = k as u32;
        }
        SylTables { syls, rank }
    }
    pub(crate) fn listed_view(&self, base: &crate::LexStartupView<'_>, r: u32) -> bool {
        base.reading_syl_ids(r as usize).iter().all(|s| self.syls.get(s as usize).is_some_and(Option::is_some))
    }
    pub(crate) fn reading_cmp_view(&self, base: &crate::LexStartupView<'_>, a: u32, b: u32) -> Ordering {
        let ka = base.reading_syl_ids(a as usize);
        let kb = base.reading_syl_ids(b as usize);
        ka.iter()
            .map(|s| self.rank.get(s as usize).copied().unwrap_or(u32::MAX))
            .cmp(kb.iter().map(|s| self.rank.get(s as usize).copied().unwrap_or(u32::MAX)))
    }
}

pub struct IndexCore {
    pub(in crate::predict) base: Arc<Lexicon>,
    pub(in crate::predict) ents: Ents,
    /// Indexed by the lexicon's syllable id; `None` for a syllable with no zhuyin character (the four bare tones).
    pub(in crate::predict) syls: Vec<Option<Syl>>,
    /// Reading number `rd` (text order, readings with a `None` syllable left out) -> the lexicon's reading index.
    pub(in crate::predict) rd_to_lex: U32s,
    pub(in crate::predict) toneless: HashSet<Vec<char>>,
    /// `digit_words` of this part alone, per word set (`Index::digit_words_shared`'s key).
    pub(in crate::predict) words: std::sync::Mutex<Vec<((usize, u64, u64), Arc<CompactDigitWords>)>>,
    pub(in crate::predict) order: crate::predidx::order::Tables,
}

impl IndexCore {
    pub(crate) fn new(
        base: Arc<Lexicon>,
        list: impl Fn(&crate::LexStartupView<'_>, &crate::lm::LmStartupView<'_>, usize) -> Vec<crate::Ent>,
        lm: &Lm,
    ) -> Result<IndexCore, crate::predidx::PredidxError> {
        let t = SylTables::new(&base);
        let lv = base.startup_view();
        let sv = lm.startup_view();
        let mut rd_to_lex: Vec<u32> = (0..base.reading_count() as u32).filter(|&r| t.listed_view(&lv, r)).collect();
        rd_to_lex.sort_unstable_by(|&a, &b| t.reading_cmp_view(&lv, a, b));
        let mut lex_to_rd = vec![u32::MAX; base.reading_count()];
        for (k, &r) in rd_to_lex.iter().enumerate() {
            lex_to_rd[r as usize] = k as u32;
        }
        let mut ents: Vec<Ent> = Vec::with_capacity(base.main_ents());
        for (r, &rd) in lex_to_rd.iter().enumerate() {
            if rd == u32::MAX {
                continue;
            }
            for e in list(&lv, &sv, r) {
                let word = lv.str_at(e.off, e.len);
                let wix = lv.find_wix(&word).expect("every word of a main reading is in by_word");
                ents.push(Ent {
                    lp: e.score,
                    wid: sv.word_id(&word).unwrap_or(u32::MAX),
                    wix,
                    rd,
                    wlen: word.chars().count() as u32,
                });
            }
        }
        ents.shrink_to_fit();
        // `wix` order is the word's byte order.
        ents.sort_by(ent_order);
        let ents_tbl = Ents::Built(ents);
        let rd_tbl = U32s::Built(rd_to_lex);
        let order = crate::predidx::order::Tables::built(&crate::predidx::order::Src {
            ents: ents_tbl.view(),
            rd_to_lex: rd_tbl.all(),
            syls: &t.syls,
            base: &lv,
            lm,
            sv: &sv,
        })?;
        drop(lv);
        drop(sv);
        Ok(IndexCore::assemble(base, ents_tbl, t.syls, rd_tbl, order))
    }

    pub(crate) fn assemble(
        base: Arc<Lexicon>,
        ents: Ents,
        syls: Vec<Option<Syl>>,
        rd_to_lex: U32s,
        order: crate::predidx::order::Tables,
    ) -> IndexCore {
        let toneless: HashSet<Vec<char>> = syls.iter().flatten().map(|s| s.chars.clone()).collect();
        IndexCore { base, ents, syls, rd_to_lex, toneless, words: Default::default(), order }
    }

    /// Whether this index is backed by a `BlockFile` + `BlockCache` `predidx-core.sjpi`.
    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        matches!(&self.ents, Ents::Mapped { image, .. } if image.is_block_cached())
    }

    /// Where the three large tables came from: `mmap` (a file-backed `predidx-core.sjpi` via `BlockFile` + `BlockCache`;
    /// `"mmap"` label preserved for CLI/eval/test compatibility) or `text` (built at load time).
    pub fn source(&self) -> &'static str {
        if matches!(self.ents, Ents::Mapped { .. }) { "mmap" } else { "text" }
    }

    pub(crate) fn check_derived(&self, lm: &Lm) -> Result<(), crate::predidx::PredidxError> {
        let (lv, sv, ents) = (self.base.startup_view(), lm.startup_view(), self.ents.startup_view());
        let src = crate::predidx::order::Src {
            ents: ents.view(),
            rd_to_lex: self.rd_to_lex.all(),
            syls: &self.syls,
            base: &lv,
            lm,
            sv: &sv,
        };
        crate::predidx::order::check_derived(&self.order.sections(), &self.order.res, &src)
    }

    #[cfg(test)]
    pub(crate) fn check_derived_of(
        &self,
        s: &crate::predidx::order::Sections,
        lm: &Lm,
    ) -> Result<(), crate::predidx::PredidxError> {
        let (lv, sv) = (self.base.startup_view(), lm.startup_view());
        let src = crate::predidx::order::Src {
            ents: self.ents.view(),
            rd_to_lex: self.rd_to_lex.all(),
            syls: &self.syls,
            base: &lv,
            lm,
            sv: &sv,
        };
        crate::predidx::order::check_derived(s, &self.order.res, &src)
    }

    #[cfg(test)]
    pub(crate) fn sums_by_bucket(&self, lm: &Lm) -> Vec<(Vec<char>, PrefixTabHead, Vec<(u16, f64)>)> {
        let mut buckets: std::collections::BTreeMap<Vec<char>, Vec<Ent>> = Default::default();
        for e in self.ents.iter() {
            let chars = &self
                .syl_ids(&e)
                .first()
                .and_then(|s| self.syls[s as usize].as_ref())
                .expect("a listed reading has only zhuyin syllables")
                .chars;
            (1..=chars.len()).for_each(|j| buckets.entry(chars[..j].to_vec()).or_default().push(e));
        }
        let of = |(key, bucket): (Vec<char>, Vec<Ent>)| {
            let (mut head, mut classes, mut seen) =
                (PrefixTabHead::default(), vec![0.0; lm.class_slots()], HashSet::new());
            for e in bucket.iter().filter(|e| seen.insert(e.wix)) {
                let wid = (e.wid != u32::MAX).then_some(e.wid);
                head.put(true, lm.unigram_back_both(wid, e.lp), lm.class_emit(wid), &mut |cw, v| classes[cw] += v);
            }
            (key, head, classes.into_iter().enumerate().filter(|x| x.1 != 0.0).map(|(cw, x)| (cw as u16, x)).collect())
        };
        buckets.into_iter().map(of).collect()
    }

    pub(crate) fn order(&self) -> &crate::predidx::order::Tables {
        &self.order
    }

    pub(crate) fn tables(&self) -> (&Ents, &U32s) {
        (&self.ents, &self.rd_to_lex)
    }

    #[cfg(test)]
    pub(in crate::predict) fn word(&self, e: &Ent) -> WordBuf<'_> {
        self.base.word_by_wix(e.wix)
    }

    /// Whether `o` is this part field by field (scores and sums bit for bit; the `words` cache, made at run time, aside): the first field
    /// that differs.
    #[cfg(test)]
    pub(crate) fn same_as(&self, o: &IndexCore) -> Result<(), String> {
        fn eq<T: PartialEq>(name: &str, a: T, b: T) -> Result<(), String> {
            if a == b { Ok(()) } else { Err(name.to_string()) }
        }
        let ent = |e: Ent| (e.lp.to_bits(), e.wid, e.wix, e.rd, e.wlen);
        eq("ents.len", self.ents.len(), o.ents.len())?;
        if let Some(i) = self.ents.iter().zip(o.ents.iter()).position(|(a, b)| ent(a) != ent(b)) {
            return Err(format!("ents[{i}]"));
        }
        let all = |t: &U32s| t.all().iter().collect::<Vec<u32>>();
        eq("rd_to_lex", all(&self.rd_to_lex), all(&o.rd_to_lex))?;
        eq("syls", &self.syls, &o.syls)?;
        eq("toneless", &self.toneless, &o.toneless)?;
        let (a, b) = (self.order.sections(), o.order.sections());
        eq("order.at", a.at, b.at)?;
        eq("order.bytes", a.bytes, b.bytes)?;
        eq("order.res", &self.order.res, &o.order.res)
    }

    /// The syllable ids of the entry's reading.
    #[cfg(test)]
    pub(in crate::predict) fn syl_ids(&self, e: &Ent) -> KeyIds<'_> {
        self.base.reading_syl_ids(self.rd_to_lex.get(e.rd as usize) as usize)
    }
}
