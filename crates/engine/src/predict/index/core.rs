use crate::lm::Lm;
use crate::predict::digits::CompactDigitWords;
#[cfg(test)]
use crate::predict::index::storage::ENT_BYTES;
use crate::predict::index::storage::{buckets, ent_order, Ent, Ents, Prefixes, SylTables, U32s};
use crate::predict::lpz::LpzCore;
#[cfg(test)]
use crate::predict::lpz::PrefixTabHead;
use crate::predict::Syl;
#[cfg(test)]
use crate::KeyIds;
use crate::{Lexicon, WordBuf};
use std::collections::HashSet;
use std::sync::Arc;

/// The core's part of the index (`CappedCore` holds it): the entries of the lexicon's core, independent of the enabled packs and shared by every
/// index over the same capped core. Lexicon entries sorted by (-lp, word length, reading, word) and bucketed by every prefix of the first syllable's
/// characters (predict.py `Index`). Entries with a syllable that has no zhuyin character are left out. Words and readings are read from the shared
/// lexicon (`base`, the core's view), not copied.
///
/// The three large tables (`ents`, `rd_to_lex`, `by_prefix`) are built here (`new`) or read in place from a mapped `predidx-core.sjpi`
/// (`predidx::load`, docs/spec/prediction-index-binary.md); the rest is built at load time either way.
pub struct IndexCore {
    pub(in crate::predict) base: Arc<Lexicon>,
    pub(in crate::predict) ents: Ents,
    /// Indexed by the lexicon's syllable id; `None` for a syllable with no zhuyin character (the four bare tones).
    pub(in crate::predict) syls: Vec<Option<Syl>>,
    /// Reading number `rd` (text order, readings with a `None` syllable left out) -> the lexicon's reading index.
    pub(in crate::predict) rd_to_lex: U32s,
    pub(in crate::predict) by_prefix: Prefixes,
    pub(in crate::predict) toneless: HashSet<Vec<char>>,
    /// `digit_words` of this part alone, per word set (`Index::digit_words_shared`'s key).
    pub(in crate::predict) words: std::sync::Mutex<Vec<((usize, u64, u64), Arc<CompactDigitWords>)>>,
    /// What the sums of `lp_z` over a prefix's words are read from (contract slowkey-1 §1.2).
    pub(in crate::predict) lpz: LpzCore,
}

impl IndexCore {
    /// The part of the core of `base` (a lexicon without a layer); `list(base, r)` gives reading `r`'s entries as main caps them (`CappedLexicon::main_list`).
    pub(crate) fn new(
        base: Arc<Lexicon>,
        list: impl Fn(&crate::LexStartupView<'_>, usize) -> Vec<crate::Ent>,
        lm: &Lm,
    ) -> IndexCore {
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
        for (r, &rd) in lex_to_rd.iter().enumerate().take(base.reading_count()) {
            if rd == u32::MAX {
                continue;
            }
            for e in list(&lv, r) {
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
        let by_prefix = Prefixes::from_buckets(buckets(&ents, |e| {
            t.first_chars_view(&lv, rd_to_lex[e.rd as usize]).expect("a listed reading has only zhuyin syllables")
        }));
        let ents_tbl = Ents::Built(ents);
        let rd_tbl = U32s::Built(rd_to_lex);
        let lpz = LpzCore::build_from_with_view(&lv, ents_tbl.view(), &t.syls, rd_tbl.all(), by_prefix.view(), lm, &sv);
        drop(lv);
        drop(sv);
        IndexCore::assemble_with_lpz(base, ents_tbl, t.syls, rd_tbl, by_prefix, lpz)
    }

    /// Assembles an `IndexCore` from already-computed `lpz` tables without reading any bytes from `ents`, `rd_to_lex`, or `by_prefix`
    /// (used by `predidx::open` after `TempMapped` is unmapped into `BlockFile` so `BlockCache` is not populated during load).
    pub(crate) fn assemble_with_lpz(
        base: Arc<Lexicon>,
        ents: Ents,
        syls: Vec<Option<Syl>>,
        rd_to_lex: U32s,
        by_prefix: Prefixes,
        lpz: LpzCore,
    ) -> IndexCore {
        let toneless: HashSet<Vec<char>> = syls.iter().flatten().map(|s| s.chars.clone()).collect();
        IndexCore { base, ents, syls, rd_to_lex, by_prefix, toneless, words: Default::default(), lpz }
    }

    /// Whether this index is backed by a `BlockFile` + `BlockCache` `predidx-core.sjpi`.
    #[cfg(test)]
    pub(crate) fn is_block_cached(&self) -> bool {
        matches!(&self.ents, Ents::Mapped { image, .. } if image.is_block_cached())
    }

    /// Where the three large tables came from: `mmap` (a file-backed `predidx-core.sjpi` via `BlockFile` + `BlockCache`;
    /// `"mmap"` label preserved for CLI/eval/test compatibility) or `text` (built at load time).
    pub fn source(&self) -> &'static str {
        if matches!(self.ents, Ents::Mapped { .. }) {
            "mmap"
        } else {
            "text"
        }
    }

    /// The three large tables, for `predidx::encode`.
    pub(crate) fn tables(&self) -> (&Ents, &U32s, &Prefixes) {
        (&self.ents, &self.rd_to_lex, &self.by_prefix)
    }

    pub(in crate::predict) fn word(&self, e: &Ent) -> WordBuf<'_> {
        self.base.word_by_wix(e.wix)
    }

    /// The heap bytes of each field (the step-0 sum of the predidx contract; `core_size` prints it), each with `map` when it is read from a
    /// mapped file instead. A `HashMap`'s share is hashbrown's layout: buckets = the next power of two of capacity·8/7, one control byte each
    /// plus the group's 16. `by_prefix` was a `HashMap<Vec<char>, Vec<u32>>` when step 0 was measured (4.83 MiB with the map's own share);
    /// it is the flat table now, which is what is counted here.
    #[cfg(test)]
    pub(crate) fn field_bytes(&self) -> Vec<(&'static str, usize, &'static str)> {
        fn buckets(cap: usize) -> usize {
            if cap == 0 {
                0
            } else {
                (cap * 8 / 7).next_power_of_two().max(4)
            }
        }
        let u32s = |t: &U32s| match t {
            U32s::Built(v) => (v.capacity() * 4, "heap"),
            U32s::Mapped { n, .. } => (n * 4, "map"),
        };
        let ents = match &self.ents {
            Ents::Built(v) => (v.capacity() * ENT_BYTES, "heap"),
            Ents::Mapped { n, .. } => (n * ENT_BYTES, "map"),
        };
        let (rd, p) = (u32s(&self.rd_to_lex), &self.by_prefix);
        let by_prefix = (u32s(&p.chars).0 + u32s(&p.tab).0 + u32s(&p.pos).0, u32s(&p.pos).1);
        let syls = self.syls.capacity() * std::mem::size_of::<Option<Syl>>()
            + self.syls.iter().flatten().map(|s| s.chars.capacity() * 4).sum::<usize>();
        let toneless = buckets(self.toneless.capacity()) * (std::mem::size_of::<Vec<char>>() + 1)
            + 16
            + self.toneless.iter().map(|k| k.capacity() * 4).sum::<usize>();
        let cache = self.words.lock().unwrap();
        let words = cache.iter().map(|(_, m)| m.heap_bytes()).sum::<usize>();
        let c = &self.lpz;
        let lpz = c.tabs.len() * std::mem::size_of::<PrefixTabHead>()
            + c.tab_off.len() * 4
            + c.ecw.len() * 2
            + c.ev.len() * 8
            + c.ids.keys().map(|k| k.capacity() * 4 + 24 + 8).sum::<usize>()
            + c.parent.len() * 4
            + c.depth.len() * 2
            + c.leaf_by_wid.len() * 2
            + c.pos_by_wid.len() * 4
            + c.first_by_wix.len() * 4
            + c.chain.len() * 8
            + c.chain_leaf.len() * 2;
        vec![
            ("ents", ents.0, ents.1),
            ("rd_to_lex", rd.0, rd.1),
            ("by_prefix", by_prefix.0, by_prefix.1),
            ("syls", syls, "heap"),
            ("toneless", toneless, "heap"),
            ("lpz", lpz, "heap"),
            ("words", words, "heap"),
        ]
    }

    /// Whether `o` is this part field by field (scores and sums bit for bit; the `words` cache, made at run time, aside): the first field
    /// that differs.
    #[cfg(test)]
    pub(crate) fn same_as(&self, o: &IndexCore) -> Result<(), String> {
        fn eq<T: PartialEq>(name: &str, a: T, b: T) -> Result<(), String> {
            if a == b {
                Ok(())
            } else {
                Err(name.to_string())
            }
        }
        let ent = |e: Ent| (e.lp.to_bits(), e.wid, e.wix, e.rd, e.wlen);
        eq("ents.len", self.ents.len(), o.ents.len())?;
        if let Some(i) = self.ents.iter().zip(o.ents.iter()).position(|(a, b)| ent(a) != ent(b)) {
            return Err(format!("ents[{i}]"));
        }
        let all = |t: &U32s| t.all().iter().collect::<Vec<u32>>();
        eq("rd_to_lex", all(&self.rd_to_lex), all(&o.rd_to_lex))?;
        eq("by_prefix.chars", all(&self.by_prefix.chars), all(&o.by_prefix.chars))?;
        eq("by_prefix.tab", all(&self.by_prefix.tab), all(&o.by_prefix.tab))?;
        eq("by_prefix.pos", all(&self.by_prefix.pos), all(&o.by_prefix.pos))?;
        eq("syls", &self.syls, &o.syls)?;
        eq("toneless", &self.toneless, &o.toneless)?;
        let (a, b) = (&self.lpz, &o.lpz);
        eq("lpz.ids", &a.ids, &b.ids)?;
        eq("lpz.parent", &a.parent, &b.parent)?;
        eq("lpz.depth", &a.depth, &b.depth)?;
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        let tab = |t: &PrefixTabHead| (t.n, bits(&t.all), bits(&t.nocls), bits(&t.cls));
        eq("lpz.tabs", a.tabs.iter().map(tab).collect::<Vec<_>>(), b.tabs.iter().map(tab).collect::<Vec<_>>())?;
        eq("lpz.tab_off", &a.tab_off, &b.tab_off)?;
        eq("lpz.ecw", &a.ecw, &b.ecw)?;
        eq("lpz.ev", bits(&a.ev), bits(&b.ev))?;
        eq("lpz.leaf_by_wid", &a.leaf_by_wid, &b.leaf_by_wid)?;
        eq("lpz.pos_by_wid", &a.pos_by_wid, &b.pos_by_wid)?;
        eq("lpz.first_by_wix", &a.first_by_wix, &b.first_by_wix)?;
        eq("lpz.chain", &a.chain, &b.chain)?;
        eq("lpz.chain_leaf", &a.chain_leaf, &b.chain_leaf)?;
        eq("lpz.fast", a.fast, b.fast)
    }

    /// Step 0: (entries, readings listed, prefixes, total bucket length).
    #[cfg(test)]
    pub(crate) fn field_counts(&self) -> (usize, usize, usize, usize) {
        (self.ents.len(), self.rd_to_lex.len(), self.by_prefix.len(), self.by_prefix.pos.len())
    }

    /// The syllable ids of the entry's reading.
    #[cfg(test)]
    pub(in crate::predict) fn syl_ids(&self, e: &Ent) -> KeyIds<'_> {
        self.base.reading_syl_ids(self.rd_to_lex.get(e.rd as usize) as usize)
    }
}

/// An entry of the index (a copy: the core's may be decoded from a mapped file) and whether it is the layer's.
#[derive(Clone, Copy)]
pub(crate) struct Hit(pub(in crate::predict) Ent, pub(in crate::predict) bool);

/// Bitmask over `LpzCore` full-syllable leaf indices matching a Flypy first-syllable body filter.
pub(crate) struct FirstBodyLeafMask {
    pub(super) words: Vec<u64>,
}

impl FirstBodyLeafMask {
    #[inline]
    pub(super) fn contains(&self, leaf: u16) -> bool {
        let i = leaf as usize;
        self.words.get(i / 64).is_some_and(|w| (w >> (i % 64)) & 1 != 0)
    }
}
