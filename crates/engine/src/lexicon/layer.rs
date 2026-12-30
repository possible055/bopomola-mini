use super::{
    Core, Ent, Error, KeyIds, Lexicon, MANUAL_TAG, ManualSet, NEXT_LEXICON_ID, OverlayLayer, WordBuf, gallop,
    overlay_row, search,
};
use crate::{lm, tone3};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

/// The rows of the enabled packs over a `Core` (docs/spec/lexicon-and-packs.md §1.1): every reading whose entry list differs from the core's
/// (it holds a pack row, or a core entry there has the string of a pack word, which the cap then treats differently) is kept whole here, sorted as
/// the lexicon built from one text sorts it. Nothing in the core is copied but the entries of those readings. The evaluation CLI's
/// `--extra-overlay` rows join the packs' rows here.
#[derive(PartialEq)]
pub(crate) struct Layer {
    /// The syllables only the packs have (ids continue the core's `syl_names`; the colloquial syllables of the core are a separate number
    /// space, `Core::colloq_syls`), and every syllable name (the core's, then these) when there is one.
    pub(crate) syl_ids: HashMap<String, u32>,
    pub(crate) syl_names: Vec<String>,
    pub(super) key_pool: LayerKeys,
    /// The readings only the packs have, sorted by syllable ids; `start` is an offset into `ents`.
    pub(super) readings: Vec<LayerReading>,
    /// The core readings this layer replaces: (core reading index, start in `ents`, entry count), sorted by reading index; their entries come first in `ents`.
    pub(crate) over: Vec<(u32, u32, u32)>,
    /// One bit per core reading: it is in `over`.
    pub(crate) over_bits: Vec<u64>,
    /// Entries of `over`'s readings, then of `readings`. `off` below the core's pool length points into the core's pool, else into `words`.
    pub(crate) ents: Vec<Ent>,
    /// Only replaced readings can contain copies. New readings omit their all-`u32::MAX` suffix.
    pub(crate) src: Vec<u32>,
    pub(crate) words: String,
    /// by_word winners (entry positions in the view's numbering) of every word whose winner the layer decides, sorted by word bytes.
    pub(crate) by_word: Vec<u32>,
    /// One bit per word of `by_word` (the layer's own table): `is_overlay_only` of the word (the colloquial term's k).
    pub(crate) overlay_bits: Vec<u64>,
    /// One bit per word of `by_word` (the layer's own table): `f & ROW_PACK != 0` (pack rows, excluding `--extra-overlay`).
    pub(crate) pack_bits: Vec<u64>,
    /// The words of the layer's rows that the core has too (rare: the pack builders keep their words out of every always-on layer), each
    /// with its `flags`.
    pub(crate) hit: HashMap<String, u8>,
    /// Per entry of `ents` that is a layer row (0 for a copy): what the cap needs to know of the row's word (docs/spec/decoder.md §2.5),
    /// by string, so every row of a word carries the same bits: `ROW_EXEMPT` (a row of the word is of the packs whose unseen words keep their
    /// score), `ROW_FORCED` (a row of the word of those packs is tagged `lm::PACK_OOV_TAG`; the tag means nothing on any other row, as in
    /// `CappedLexicon::with_packs`) and `ROW_PACK` (a row of the word is a pack row, as opposed to an `--extra-overlay` row).
    pub(crate) flags: Vec<u8>,
    /// Whether a row reads one syllable (the reading table then cannot be the core's).
    pub(crate) single: bool,
    /// One bit per index of the core's `by_word`: this layer's `by_word` has that word (so a core word the layer leaves alone is answered by
    /// the core's table alone, at the cost of this bit).
    pub(crate) over_words: Vec<u64>,
    /// A filter over the keys of `readings` (one bit per `key_hash`, `FILTER_BITS` bits): a span that is no core reading and misses here is no
    /// reading at all, without the search. Most spans the decoder tries are no reading.
    pub(crate) filter: Vec<u64>,
}

#[derive(PartialEq)]
pub(super) struct LayerReading {
    pub(super) key_off: u32,
    pub(super) start: u32,
}

#[derive(PartialEq)]
pub(super) enum LayerKeys {
    Narrow(Vec<u16>),
    Wide(Vec<[u8; 4]>),
}

impl LayerKeys {
    pub(super) fn new(syllables: usize, capacity: usize) -> Self {
        if syllables <= u16::MAX as usize + 1 {
            Self::Narrow(Vec::with_capacity(capacity))
        } else {
            Self::Wide(Vec::with_capacity(capacity))
        }
    }

    pub(super) fn extend(&mut self, ids: &[u32]) {
        match self {
            Self::Narrow(v) => v.extend(ids.iter().map(|&id| u16::try_from(id).expect("narrow syllable id"))),
            Self::Wide(v) => v.extend(ids.iter().map(|id| id.to_le_bytes())),
        }
    }

    pub(super) fn ids(&self) -> KeyIds<'_> {
        match self {
            Self::Narrow(v) => KeyIds::Narrow(v),
            Self::Wide(v) => KeyIds::Slice(v),
        }
    }
}

impl Layer {
    #[inline]
    pub(super) fn key_of(&self, i: usize) -> KeyIds<'_> {
        let start = self.readings[i].key_off as usize;
        let end = self.readings.get(i + 1).map_or_else(|| self.key_pool.ids().len(), |r| r.key_off as usize);
        match &self.key_pool {
            LayerKeys::Narrow(v) => KeyIds::Narrow(&v[start..end]),
            LayerKeys::Wide(v) => KeyIds::Slice(&v[start..end]),
        }
    }

    pub(super) fn find(&self, ids: &[u32]) -> Option<usize> {
        if !bit(&self.filter, key_hash(ids)) {
            return None;
        }
        search(self.readings.len(), |i| self.key_of(i).cmp_ids(ids)).ok()
    }

    #[inline]
    pub(super) fn source(&self, i: usize) -> Option<usize> {
        self.src.get(i).filter(|&&p| p != u32::MAX).map(|&p| p as usize)
    }
}

pub(crate) const ROW_EXEMPT: u8 = 1;
pub(crate) const ROW_FORCED: u8 = 2;
pub(crate) const ROW_PACK: u8 = 4;

pub(super) const FILTER_BITS: usize = 1 << 19;

/// FNV-1a over the syllable ids, folded to `FILTER_BITS`.
pub(crate) fn key_hash(ids: &[u32]) -> usize {
    let mut h: u64 = 0xcbf29ce484222325;
    for &i in ids {
        h = (h ^ i as u64).wrapping_mul(0x100000001b3);
    }
    (h ^ (h >> 29)) as usize % FILTER_BITS
}

pub(crate) fn bit(bits: &[u64], p: usize) -> bool {
    bits[p / 64] >> (p % 64) & 1 == 1
}

impl Lexicon {
    /// The lexicon of a core alone (no layer).
    pub(crate) fn over(core: Arc<Core>) -> Lexicon {
        Lexicon {
            id: NEXT_LEXICON_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            max_len: core.max_len,
            manual: Arc::new(core.manual.clone()),
            core,
            layer: None,
            tol: OnceLock::new(),
            toneless: OnceLock::new(),
        }
    }

    /// Unique instance identity of this lexicon (used by `PatternIndex` to reject lookups against another lexicon).
    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// This lexicon without its layer (the same core, shared; no rerank-protect rows).
    pub fn core_view(&self) -> Lexicon {
        Lexicon::over(self.core.clone())
    }

    /// Whether `other` is built on the same core (the same allocation).
    pub fn same_core(&self, other: &Lexicon) -> bool {
        Arc::ptr_eq(&self.core, &other.core)
    }

    /// This lexicon's core with the rows of `text` over it as a layer (the enabled packs' rows, then the evaluation-only extra rows: the
    /// text that follows names-add.tsv when the lexicon is parsed from one text). Any layer `self` has is left out; an empty `text` gives the
    /// core alone. The result reads exactly as `parse_with_variants` on the core's text followed by `text` does, errors included
    /// (`OverlayDuplicate` before `BadOverlayRow`). The rerank-protect rows are not carried over (`with_protected` runs on the result).
    pub fn with_layer(&self, text: &str) -> Result<Lexicon, Error> {
        self.with_layer_exempt(text, 0)
    }

    /// `with_layer`, where the first `exempt` bytes of `text` are the rows of the packs the cap exempts (`engine::PACK_OOV`, read first): the
    /// layer remembers which words those are and which are forced, so the capped lexicon and the colloquial word set are built from the
    /// layer alone and nobody keeps the text. Every row of `text` is a pack row.
    pub fn with_layer_exempt(&self, text: &str, exempt: usize) -> Result<Lexicon, Error> {
        // `line` is a slice of `text`, so its address gives its offset.
        let mut b = LayerBuilder::new(self);
        for l in text.lines() {
            let kind = if (l.as_ptr() as usize - text.as_ptr() as usize) < exempt {
                OverlayLayer::PackOov
            } else {
                OverlayLayer::PackOther
            };
            b.feed(l, kind)?;
        }
        b.finish()
    }

    /// The layer of the texts of `parts`, in this order, each with the kind of its rows (`PackOov`, `PackOther`, and `Extra` for the evaluation
    /// CLI's `--extra-overlay` rows, which are overlay words to the cap but not pack rows).
    pub(crate) fn with_layer_parts(&self, parts: &[(&str, OverlayLayer)]) -> Result<Lexicon, Error> {
        let mut b = LayerBuilder::new(self);
        for &(t, k) in parts {
            for l in t.lines() {
                b.feed(l, k)?;
            }
        }
        b.finish()
    }

    /// Streaming builder for a layer over `self` (used by `engine` to feed pack files line by line without holding concatenated pack text).
    pub(crate) fn layer_builder(&self) -> LayerBuilder<'_> {
        LayerBuilder::new(self)
    }
}

/// Incremental builder for a lexicon layer (`Lexicon::with_layer_exempt`, `with_layer_parts`, and the engine's streaming pack loader).
/// Preserves exact `OverlayDuplicate`-before-`BadOverlayRow` precedence, immediate `LayerColloqRow { row }` (1-based), and 0-row `core_view()`.
pub(crate) struct LayerBuilder<'a> {
    lex: &'a Lexicon,
    at: usize,
    layer: Option<Layer>,
    rows: Vec<(u32, u32, Ent)>,
    keys: Vec<u32>,
    row_flags: Vec<u8>,
    bad_row: Option<Error>,
    manual: Option<ManualSet>,
    new_names: Vec<String>,
}

impl<'a> LayerBuilder<'a> {
    fn new(lex: &'a Lexicon) -> LayerBuilder<'a> {
        LayerBuilder {
            lex,
            at: 0,
            layer: None,
            rows: Vec::new(),
            keys: Vec::new(),
            row_flags: Vec::new(),
            bad_row: None,
            manual: None,
            new_names: Vec::new(),
        }
    }

    pub(crate) fn feed(&mut self, line: &str, kind: OverlayLayer) -> Result<(), Error> {
        let at = self.at;
        self.at += 1;
        if self.bad_row.is_some() {
            return Ok(());
        }
        let core = &self.lex.core;
        let cw = core.pool_len() as u32;
        let l = self.layer.get_or_insert_with(|| Layer {
            syl_ids: HashMap::new(),
            syl_names: Vec::new(),
            key_pool: LayerKeys::Narrow(Vec::new()),
            readings: Vec::new(),
            over: Vec::new(),
            over_bits: vec![0; core.n_readings().div_ceil(64)],
            ents: Vec::new(),
            src: Vec::new(),
            words: String::new(),
            by_word: Vec::new(),
            overlay_bits: Vec::new(),
            pack_bits: Vec::new(),
            hit: HashMap::new(),
            flags: Vec::new(),
            single: false,
            over_words: vec![0; core.n_words().div_ceil(64)],
            filter: vec![0; FILTER_BITS / 64],
        });
        let Some((r, w, score, tag)) = overlay_row(line) else {
            self.bad_row = Some(Error::BadOverlayRow { line_len: line.chars().count() });
            return Ok(());
        };
        // A colloquial row (docs/spec/lexicon-and-packs.md §1.5) belongs to the core: the layer does not hold them.
        if tag == tone3::COLLOQ_TAG {
            return Err(Error::LayerColloqRow { row: at + 1 });
        }
        let key_off = self.keys.len() as u32;
        for syl in r.split('-') {
            let id = match core.syl_ids.get(syl).or_else(|| l.syl_ids.get(syl)) {
                Some(&i) => i,
                None => {
                    let i = (core.syl_names.len() + self.new_names.len()) as u32;
                    l.syl_ids.insert(syl.to_string(), i);
                    self.new_names.push(syl.to_string());
                    i
                }
            };
            self.keys.push(id);
        }
        self.rows.push((
            key_off,
            self.keys.len() as u32 - key_off,
            Ent { off: cw + l.words.len() as u32, len: w.len() as u32, score },
        ));
        self.row_flags.push(match kind {
            OverlayLayer::PackOov => ROW_PACK | ROW_EXEMPT | if tag == lm::PACK_OOV_TAG { ROW_FORCED } else { 0 },
            OverlayLayer::PackOther => ROW_PACK,
            _ => 0,
        });
        l.single |= self.keys.len() as u32 - key_off == 1;
        l.words.push_str(w);
        if tag == MANUAL_TAG {
            self.manual.get_or_insert_with(|| core.manual.clone()).push(w, r);
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<Lexicon, Error> {
        let Some(mut l) = self.layer else {
            return Ok(self.lex.core_view());
        };
        let core = &self.lex.core;
        let cv = core.startup_view();
        let (n, cw) = (core.n_ents(), core.pool_len() as u32);
        let (rows, keys, row_flags, bad_row, new_names) =
            (self.rows, self.keys, self.row_flags, self.bad_row, self.new_names);
        let manual = self.manual.unwrap_or_else(|| core.manual.clone());
        let key = |i: u32| {
            let r = &rows[i as usize];
            &keys[r.0 as usize..(r.0 + r.1) as usize]
        };
        let lwords = std::mem::take(&mut l.words);
        let lword_at = |e: &Ent| -> &str {
            if e.len == 0 { "" } else { &lwords[(e.off - cw) as usize..(e.off - cw + e.len) as usize] }
        };
        let str_at = |e: &Ent| -> WordBuf<'_> {
            if e.off < cw || e.len == 0 {
                cv.pool_str(e.off, e.len)
            } else {
                WordBuf::Borrowed(&lwords[(e.off - cw) as usize..(e.off - cw + e.len) as usize])
            }
        };
        // Rows grouped by reading (stable: file order inside a group); a group is a core reading the layer replaces, or a reading of its own.
        let mut order: Vec<u32> = (0..rows.len() as u32).collect();
        order.sort_by(|&a, &b| key(a).cmp(key(b)));
        let mut over: std::collections::BTreeMap<usize, Vec<u32>> = std::collections::BTreeMap::new();
        let mut fresh: Vec<&[u32]> = Vec::new();
        // The groups come in the order of the core's readings, so each is looked for from where the last one was found (`gallop`).
        let (mut s, mut rp) = (0, 0);
        while s < order.len() {
            let mut e = s + 1;
            while e < order.len() && key(order[e]) == key(order[s]) {
                e += 1;
            }
            let k = key(order[s]);
            rp = gallop(rp, core.n_readings(), |i| cv.key_of(&cv.reading(i)).cmp_ids(k).is_lt());
            if rp < core.n_readings() && cv.key_of(&cv.reading(rp)).cmp_ids(k).is_eq() {
                over.insert(rp, order[s..e].to_vec());
            } else {
                fresh.push(&order[s..e]);
            }
            s = e;
        }
        // The rows by word (stable: file order inside a word), as runs of one word each; the core's by_word is walked alongside.
        let word = |i: u32| lword_at(&rows[i as usize].2);
        let mut by_w: Vec<u32> = (0..rows.len() as u32).collect();
        by_w.sort_by(|&a, &b| word(a).cmp(word(b)));
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut s = 0;
        while s < by_w.len() {
            let mut e = s + 1;
            while e < by_w.len() && word(by_w[e]) == word(by_w[s]) {
                e += 1;
            }
            runs.push((s, e));
            s = e;
        }
        // A pack word the core has too: the cap goes by string, so every core reading that holds it is the layer's as well (docs/spec/lexicon-and-packs.md §1.4).
        let mut hit: HashSet<&str> = HashSet::new();
        let mut wp = 0;
        for &(s, _) in &runs {
            let w = word(by_w[s]);
            wp = gallop(wp, core.n_words(), |i| cv.cmp_word_bytes(cv.by_word_at(i) as usize, w.as_bytes()).is_lt());
            if wp < core.n_words() && cv.cmp_word_bytes(cv.by_word_at(wp) as usize, w.as_bytes()).is_eq() {
                hit.insert(w);
            }
        }
        if !hit.is_empty() {
            cv.scan_main_readings_for_words(&hit, |r, _, _, _| {
                over.entry(r).or_default();
            });
        }
        // The first pack row (file order) that repeats an earlier row of its reading.
        let mut dup: Option<u32> = None;
        let mut row_pos = vec![0u32; rows.len()];
        let by_score = |a: &(Ent, u32, u32), b: &(Ent, u32, u32)| {
            b.0.score.partial_cmp(&a.0.score).unwrap_or(std::cmp::Ordering::Equal)
        };
        // One reading's rows in file order, (entry, core position or MAX, row or MAX): checked for a repeat, then the stable sort the lexicon gives
        // every reading. The variant-order step has nothing to redo: both spellings of a row are core rows of its reading, and a layer row with
        // the same (reading, word) is a repeat, so the core's scores stand.
        let mut put = |l: &mut Layer, mut list: Vec<(Ent, u32, u32)>, dup: &mut Option<u32>| {
            for q in 0..list.len() {
                let f = list[q].2;
                if f != u32::MAX && list[..q].iter().any(|x| str_at(&x.0) == str_at(&list[q].0)) {
                    *dup = Some(dup.map_or(f, |d| d.min(f)));
                    break;
                }
            }
            list.sort_by(by_score);
            for (e, src, row) in list {
                if row != u32::MAX {
                    row_pos[row as usize] = (n + l.ents.len()) as u32;
                }
                l.ents.push(e);
                l.src.push(src);
            }
        };
        for (&r, packed) in &over {
            let mut list: Vec<(Ent, u32, u32)> = cv.range(r).map(|p| (cv.ent(p), p as u32, u32::MAX)).collect();
            // Back to file order (the pool grows in file order), what the one-text parse sorts from. The entries are already best first, so
            // only a score that is not a number can make the stable sort below answer differently without this.
            list.sort_by_key(|x| x.0.off);
            list.extend(packed.iter().map(|&i| (rows[i as usize].2, u32::MAX, i)));
            let start = l.ents.len() as u32;
            put(&mut l, list, &mut dup);
            l.over.push((r as u32, start, l.ents.len() as u32 - start));
            l.over_bits[r / 64] |= 1 << (r % 64);
        }
        let mut max_len = core.max_len;
        let n_keys = fresh.iter().map(|g| key(g[0]).len()).sum();
        l.key_pool = LayerKeys::new(core.syl_names.len() + new_names.len(), n_keys);
        l.readings.reserve_exact(fresh.len());
        for g in fresh {
            let k = key(g[0]);
            l.readings.push(LayerReading { key_off: l.key_pool.ids().len() as u32, start: l.ents.len() as u32 });
            l.key_pool.extend(k);
            let h = key_hash(k);
            l.filter[h / 64] |= 1 << (h % 64);
            max_len = max_len.max(k.len());
            put(&mut l, g.iter().map(|&i| (rows[i as usize].2, u32::MAX, i)).collect(), &mut dup);
        }
        drop(put);
        if let Some(f) = dup {
            return Err(Error::OverlayDuplicate { word_len: str_at(&rows[f as usize].2).chars().count() });
        }
        if let Some(e) = bad_row {
            return Err(e);
        }
        // The cap's bits per word (every row of a word carries them), and by_word. A word the core has too is worked out over all its entries;
        // any other pack word over its own rows (the first maximum in file order); a copied core winner keeps winning from its new position.
        l.flags = vec![0; l.ents.len()];
        let score_of = |i: u32| l.ents[row_pos[i as usize] as usize - n].score;
        let mut pack_winners: Vec<u32> = Vec::new(); // in word order, as the runs are
        for &(s, e) in &runs {
            let (w, f) = (word(by_w[s]), by_w[s..e].iter().fold(0, |f, &i| f | row_flags[i as usize]));
            by_w[s..e].iter().for_each(|&i| l.flags[row_pos[i as usize] as usize - n] = f);
            if hit.contains(w) {
                l.hit.insert(w.to_string(), f);
            } else {
                let best = by_w[s + 1..e].iter().fold(by_w[s], |b, &i| if score_of(i) > score_of(b) { i } else { b });
                pack_winners.push(row_pos[best as usize]);
            }
        }
        let redo = hit;
        // The core's words the layer's table answers for: a copied core winner, or a word of both parts. Each has its bit in `over_words`
        // (set for every copied entry's word: `winner` falls back to the core's table when the layer has no row for it).
        let mut others: Vec<u32> = Vec::new();
        let mut over_words = std::mem::take(&mut l.over_words);
        for (i, &src) in l.src.iter().enumerate().filter(|&(_, &s)| s != u32::MAX) {
            let w = cv.word(src as usize);
            let at = cv.word_index(&w).expect("a core entry's word");
            over_words[at / 64] |= 1 << (at % 64);
            if cv.by_word_at(at) == src && !redo.contains(&*w) {
                others.push((n + i) as u32);
            }
        }
        for w in &redo {
            let at = cv.word_index(w).expect("a word of both parts");
            over_words[at / 64] |= 1 << (at % 64);
        }
        l.over_words = over_words;
        if !redo.is_empty() {
            // (pool offset, score, position): the first maximum in file order wins.
            let mut all: HashMap<&str, Vec<(u32, f64, u32)>> = HashMap::new();
            cv.scan_main_readings_for_words(&redo, |r, p, e, w| {
                if !bit(&l.over_bits, r) {
                    all.entry(w).or_default().push((e.off, e.score, p as u32));
                }
            });
            for (i, e) in l.ents.iter().enumerate() {
                if let Some(&w) = redo.get(&*str_at(e)) {
                    all.entry(w).or_default().push((e.off, e.score, (n + i) as u32));
                }
            }
            for v in all.values_mut() {
                v.sort_by_key(|x| x.0);
                let mut cur = v[0];
                for x in &v[1..] {
                    if x.1 > cur.1 {
                        cur = *x;
                    }
                }
                others.push(cur.2);
            }
        }
        // One table sorted by word: the pack words' winners are in order already, the others are few; no word is in both lists.
        let at = |p: u32| if (p as usize) < n { cv.word(p as usize) } else { str_at(&l.ents[p as usize - n]) };
        others.sort_by(|&a, &b| at(a).cmp(&at(b)));
        let mut winners: Vec<u32> = Vec::with_capacity(pack_winners.len() + others.len());
        let (mut a, mut b) = (pack_winners.iter().copied().peekable(), others.iter().copied().peekable());
        while let (Some(&x), Some(&y)) = (a.peek(), b.peek()) {
            winners.push(if at(x) < at(y) { a.next() } else { b.next() }.unwrap());
        }
        winners.extend(a);
        winners.extend(b);
        // `is_overlay_only` of each word of the table (the colloquial term's k): a word with a pack row counts unless the core has a base row of it;
        // any other word (a copy of a core winner, or a word of `--extra-overlay` rows alone) is as the core has it.
        let mut obits = vec![0u64; winners.len() / 64 + 1];
        let mut pbits = vec![0u64; winners.len() / 64 + 1];
        for (j, &p) in winners.iter().enumerate() {
            let w = at(p);
            let f = if p as usize >= n && l.src[p as usize - n] == u32::MAX {
                l.flags[p as usize - n]
            } else {
                l.hit.get(&*w).copied().unwrap_or(0)
            };
            if f & ROW_PACK != 0 {
                pbits[j / 64] |= 1 << (j % 64);
            }
            if if f & ROW_PACK != 0 { !cv.in_base(&w) } else { cv.is_overlay_only(&w) } {
                obits[j / 64] |= 1 << (j % 64);
            }
        }
        drop(cv);
        l.overlay_bits = obits;
        l.pack_bits = pbits;
        l.by_word = winners;
        l.words = lwords;
        if !new_names.is_empty() {
            l.syl_names = core.syl_names.iter().cloned().chain(new_names).collect();
        }
        l.ents.shrink_to_fit();
        l.src.truncate(l.readings.first().map_or(l.ents.len(), |r| r.start as usize));
        l.src.shrink_to_fit();
        l.words.shrink_to_fit();
        l.over.shrink_to_fit();
        l.by_word.shrink_to_fit();
        l.flags.shrink_to_fit();
        l.hit.shrink_to_fit();
        l.syl_names.shrink_to_fit();
        l.syl_ids.shrink_to_fit();
        Ok(Lexicon {
            id: NEXT_LEXICON_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            max_len,
            core: self.lex.core.clone(),
            layer: Some(l),
            manual: Arc::new(manual),
            tol: OnceLock::new(),
            toneless: OnceLock::new(),
        })
    }
}
