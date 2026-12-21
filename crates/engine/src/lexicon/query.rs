use super::binary::digits;
use super::{
    bit, key_hash, partition, search, Ent, KeyIds, Keys, Layer, LexStartupView, Lexicon, ManualSet, Reading, Syls,
    VariantRow, WordBuf,
};
use crate::{flypy, learn};
use std::sync::Arc;

impl Lexicon {
    /// How many entries the layer holds (0 without one), and of them how many are copies of core entries.
    pub fn layer_stats(&self) -> (usize, usize, usize, usize) {
        self.layer.as_ref().map_or((0, 0, 0, 0), |l| {
            (l.ents.len(), l.src.iter().filter(|&&s| s != u32::MAX).count(), l.over.len(), l.readings.len())
        })
    }

    /// The variant-order rows this lexicon was built with (empty without a table).
    pub fn variant_rows(&self) -> impl Iterator<Item = &VariantRow> {
        self.core.variants.iter().map(|(_, v)| v)
    }

    /// The variant-order rows with their reading index.
    pub(crate) fn variants(&self) -> &[(usize, VariantRow)] {
        &self.core.variants
    }

    /// The `manual` words of the overlay this lexicon was built with, plus the rerank-protect words `with_protected` added (empty without
    /// either).
    pub fn manual(&self) -> &Arc<ManualSet> {
        &self.manual
    }

    /// The rerank-protect rows (`data/lexicon/rerank-protect.tsv`, docs/spec/lexicon-and-packs.md §2.12) join the set `manual()` returns,
    /// so the rerank mask (`tinylm::manual_mask`) protects them like the manual words; no score and no entry changes, and a base word is
    /// allowed. Rows are `word<TAB>reading<TAB>note` with the syllables space-separated; `#` lines and blank lines are skipped. A row that is
    /// not three fields, not all Han characters, not one character per syllable, or whose (reading, word) is in no layer of this lexicon is
    /// an error naming the line: a mistyped protect word must not quietly protect nothing.
    pub fn with_protected(mut self, text: &str) -> Result<Lexicon, String> {
        let mut rows = Vec::new();
        for (i, l) in text.lines().enumerate() {
            if l.trim().is_empty() || l.starts_with('#') {
                continue;
            }
            let n = i + 1;
            let f: Vec<&str> = l.split('\t').collect();
            let [w, reading, _] = f[..] else { return Err(format!("line {n}: expected word<TAB>reading<TAB>note")) };
            let syls: Syls = reading.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
            if w.is_empty() || !w.chars().all(learn::is_han) {
                return Err(format!("line {n}: the word is not all Han characters"));
            }
            if w.chars().count() != syls.len() {
                return Err(format!("line {n}: the word's length differs from its syllable count"));
            }
            if !self.has(&syls, w) {
                return Err(format!("line {n}: the lexicon has no entry for this word under this reading"));
            }
            rows.push((w.to_string(), syls.join("-")));
        }
        let manual = Arc::make_mut(&mut self.manual);
        rows.iter().for_each(|(w, r)| manual.push(w, r));
        Ok(self)
    }

    /// How many entry positions the core has: positions from here on are the layer's.
    pub(crate) fn core_ents(&self) -> usize {
        self.core.n_ents()
    }
    /// The layer's entries (file scores, each reading best first) and, per entry, the core position it copies (`u32::MAX`: a pack row).
    pub(crate) fn layer_ents(&self) -> (&[Ent], &[u32]) {
        self.layer.as_ref().map_or((&[][..], &[][..]), |l| (&l.ents, &l.src))
    }
    /// Per layer entry (the index into `layer_ents`), what the cap needs of it: whether its word is a word of a layer row, and the
    /// `ROW_*` bits of that word. A copied core entry gets them only when a layer row has its string.
    pub(crate) fn layer_cap_class(&self, i: usize, word: &str) -> (bool, u8) {
        let l = self.layer.as_ref().expect("a layer");
        if l.src[i] == u32::MAX {
            (true, l.flags[i])
        } else {
            l.hit.get(word).map_or((false, 0), |&f| (true, f))
        }
    }
    /// The words of the layer's rows (one per row).
    pub fn layer_row_words(&self) -> impl Iterator<Item = &str> + '_ {
        let cw = self.core.pool_len() as u32;
        self.layer.iter().flat_map(move |l| {
            l.ents.iter().zip(&l.src).filter(|(_, &s)| s == u32::MAX).map(move |(e, _)| {
                if e.len == 0 {
                    ""
                } else {
                    &l.words[(e.off - cw) as usize..(e.off - cw + e.len) as usize]
                }
            })
        })
    }
    /// How many distinct words of the layer's rows the core has too (the pack builders keep it at 0).
    pub fn layer_shared_words(&self) -> usize {
        self.layer.as_ref().map_or(0, |l| l.hit.len())
    }
    /// Whether a row of the layer reads one syllable.
    pub fn layer_has_single(&self) -> bool {
        self.layer.as_ref().is_some_and(|l| l.single)
    }
    /// The core's entry at position `p` (`p < core_ents()`; file score, each reading best first), decoded from the image.
    #[cfg(test)]
    pub(crate) fn core_ent(&self, p: usize) -> Ent {
        self.core.ent(p)
    }
    /// Where this lexicon's core came from: `mmap` (a mapped `lexicon-core.sjlx`) or `text` (built from the text files).
    pub fn core_source(&self) -> &'static str {
        if self.core.is_mapped() {
            "mmap"
        } else {
            "text"
        }
    }
    /// The digit table of a core mapped from a `lexicon-core.sjlx` (docs/spec/lexicon-binary.md §5): `Some(table)` read in place from the file
    /// (`Some(None)`: the file holds no table, so the digit feature is off), `None` for a core built from the text (the caller reads
    /// `digits.tsv` itself).
    pub(crate) fn core_digit_table(&self) -> Option<Option<digits::DigitTable>> {
        self.core.is_mapped().then(|| digits::DigitTable::of_core(self.core.clone()))
    }
    pub(crate) fn core_curated_mask(&self) -> Option<crate::lm::CapMask> {
        self.core.is_mapped().then(|| super::binary::derived::read_curated_mask(&self.core))
    }
    pub(crate) fn core_base_mass(&self) -> Option<crate::language::zhuyin::reading::BaseMass> {
        self.core.is_mapped().then(|| super::binary::derived::read_base_mass(&self.core))
    }
    /// The content hash in the header of the `lexicon-core.sjlx` this lexicon's core was opened from; `None` for a core built from the text
    /// (its in-memory image has no hash). What `predidx-core.sjpi` is bound to.
    pub(crate) fn core_image_hash(&self) -> Option<[u8; 32]> {
        self.core.image_hash
    }
    /// The reading indices whose entries are the layer's: the core readings it replaces, then its own.
    pub(crate) fn layer_readings(&self) -> impl Iterator<Item = usize> + '_ {
        let rc = self.core.n_readings();
        self.layer.iter().flat_map(move |l| l.over.iter().map(|o| o.0 as usize).chain(rc..rc + l.readings.len()))
    }
    /// Whether the layer holds the entries of reading `r`.
    pub(crate) fn in_layer(&self, r: usize) -> bool {
        self.layer.as_ref().is_some_and(|l| r >= self.core.n_readings() || bit(&l.over_bits, r))
    }
    pub(crate) fn has_layer(&self) -> bool {
        self.layer.is_some()
    }
    pub(crate) fn ent(&self, p: usize) -> Ent {
        let n = self.core.n_ents();
        if p < n {
            self.core.ent(p)
        } else {
            self.layer.as_ref().expect("a layer entry position").ents[p - n]
        }
    }
    /// The string at a pool offset: the core's pool, or the layer's past its end.
    pub(crate) fn str_at(&self, off: u32, len: u32) -> WordBuf<'_> {
        if len == 0 {
            return WordBuf::Borrowed("");
        }
        let cw = self.core.pool_len() as u32;
        if off < cw {
            self.core.pool_str(off, len)
        } else {
            WordBuf::Borrowed(
                &self.layer.as_ref().expect("a layer string offset").words
                    [(off - cw) as usize..(off - cw + len) as usize],
            )
        }
    }
    pub(crate) fn word(&self, p: usize) -> WordBuf<'_> {
        let e = self.ent(p);
        self.str_at(e.off, e.len)
    }
    pub(crate) fn n_readings(&self) -> usize {
        self.core.n_readings() + self.layer.as_ref().map_or(0, |l| l.readings.len())
    }
    #[inline]
    pub(crate) fn key_of(&self, r: usize) -> KeyIds<'_> {
        self.keys().key_of(r)
    }
    /// The keys of this lexicon's readings, for a loop that reads many (`Keys`).
    #[inline]
    pub(crate) fn keys(&self) -> Keys<'_> {
        Keys {
            bytes: &self.core.bytes,
            readings: self.core.readings,
            key_pool: self.core.key_pool,
            layer: self.layer.as_ref(),
        }
    }
    pub(crate) fn syl_names(&self) -> &[String] {
        match &self.layer {
            Some(l) if !l.syl_names.is_empty() => &l.syl_names,
            _ => &self.core.syl_names,
        }
    }
    /// Syllable ids; unknown syllables map to u32::MAX, which no reading contains.
    pub(crate) fn ids(&self, syls: &[String]) -> Vec<u32> {
        syls.iter().map(|s| self.syl_id(s).unwrap_or(u32::MAX)).collect()
    }
    pub(crate) fn find(&self, ids: &[u32]) -> Option<usize> {
        if let Some(r) = self.core.find(ids) {
            return Some(r);
        }
        let l = self.layer.as_ref().filter(|l| bit(&l.filter, key_hash(ids)))?;
        let at = |x: &Reading| KeyIds::Slice(&l.key_pool[x.key_off as usize..(x.key_off + x.key_len) as usize]);
        l.readings.binary_search_by(|x| at(x).cmp_ids(ids)).ok().map(|i| self.core.n_readings() + i)
    }
    pub(crate) fn range(&self, r: usize) -> std::ops::Range<usize> {
        let (c, n) = (&self.core, self.core.n_ents());
        match &self.layer {
            Some(l) if r >= c.n_readings() => {
                let i = r - c.n_readings();
                n + l.readings[i].start as usize..n + l.readings.get(i + 1).map_or(l.ents.len(), |x| x.start as usize)
            }
            Some(l) if bit(&l.over_bits, r) => {
                let (_, s, k) = l.over[l.over.binary_search_by_key(&(r as u32), |o| o.0).expect("a replaced reading")];
                n + s as usize..n + (s + k) as usize
            }
            _ => c.range(r),
        }
    }
    /// The entry positions of the colloquial rows under the typed reading `syls` (docs/spec/decoder.md §8.7); `None` when it has none. The one way to them:
    /// the caller is who knows the switch (`Engine::set_tone3`, `--no-tone3`).
    pub(crate) fn colloq_range(&self, syls: &[String]) -> Option<std::ops::Range<usize>> {
        if self.core.n_colloq() == 0 {
            return None;
        }
        let c = &self.core;
        // The core's own two syllable numberings: a syllable that only a pack has is no syllable of a colloquial row.
        let ids: Vec<u32> = syls
            .iter()
            .map(|s| c.syl_ids.get(s).or_else(|| c.colloq_syls.get(s)).copied().unwrap_or(u32::MAX))
            .collect();
        let i = search(c.n_colloq(), |i| c.key_of(&c.colloq_reading(i)).cmp_ids(&ids)).ok()?;
        Some(c.colloq_range_of(i))
    }
    /// Lazy scheme-independent toneless index for Double Pinyin (`Layout::Flypy`), built once on first lookup.
    pub fn toneless(&self) -> &flypy::TonelessIndex {
        self.toneless.get_or_init(|| flypy::TonelessIndex::build(self))
    }
    pub(crate) fn reading_key_names(&self, r: usize) -> Vec<String> {
        let names = self.syl_names();
        self.key_of(r).iter().map(|s| names[s as usize].clone()).collect()
    }
    pub(crate) fn n_colloq(&self) -> usize {
        self.core.n_colloq()
    }
    pub(crate) fn colloq_entry(&self, i: usize) -> (Vec<String>, std::ops::Range<usize>) {
        let c = &self.core;
        let name = |s: u32| {
            c.syl_names
                .get(s as usize)
                .cloned()
                .or_else(|| c.colloq_syls.iter().find(|&(_, &id)| id == s).map(|(n, _)| n.clone()))
                .expect("a colloquial syllable")
        };
        let key = c.key_of(&c.colloq_reading(i)).iter().map(name).collect();
        (key, c.colloq_range_of(i))
    }
    #[inline]
    pub(crate) fn source_range(&self, sid: flypy::TonelessSourceId) -> std::ops::Range<usize> {
        if sid.is_colloq() {
            self.core.colloq_range_of(sid.id())
        } else {
            self.range(sid.id())
        }
    }
    #[inline]
    pub(crate) fn source_reading(&self, sid: flypy::TonelessSourceId) -> Vec<String> {
        if sid.is_colloq() {
            self.colloq_entry(sid.id()).0
        } else {
            self.reading_key_names(sid.id())
        }
    }
    /// Whether `w` came in through overlay-add.tsv or an enabled pack and mcbpmf-data.txt lacks it: the words the colloquial term's k counts
    /// (`colloquial::Colloquial::k`). Sandhi, names and `--extra-overlay` rows do not count. The layer's own table first, then the core's.
    pub fn is_overlay_only(&self, w: &str) -> bool {
        if let Some(l) = &self.layer {
            if let Ok(j) = l.by_word.binary_search_by(|&p| self.word(p as usize).as_str().cmp(w)) {
                return bit(&l.overlay_bits, j);
            }
        }
        self.core.is_overlay_only(w)
    }
    /// The colloquial rows as (the syllables of the reading, the word), by the readings' text; the pack-layer tests compare them (by the syllables' text, the
    /// two syllable numberings of the colloquial readings being the core's own) and keep the packs' words off them.
    #[doc(hidden)]
    pub fn colloq_rows(&self) -> Vec<(Vec<String>, String)> {
        let c = &self.core;
        let name = |s: u32| {
            c.syl_names
                .get(s as usize)
                .cloned()
                .or_else(|| c.colloq_syls.iter().find(|&(_, &i)| i == s).map(|(n, _)| n.clone()))
                .expect("a colloquial syllable")
        };
        let mut rows: Vec<(Vec<String>, String)> = self
            .colloq_ranges()
            .enumerate()
            .flat_map(|(i, range)| {
                let key: Vec<String> = c.key_of(&c.colloq_reading(i)).iter().map(name).collect();
                range.map(move |p| (key.clone(), self.word(p).to_string()))
            })
            .collect();
        // By the readings' text (the readings are in the order of their syllable numbers, which differ by design); a reading's own rows keep their order.
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }
    /// The entry ranges of all colloquial readings (for `CappedLexicon`, which caps their words like any other).
    pub(crate) fn colloq_ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        let c = &self.core;
        (0..c.n_colloq()).map(move |i| c.colloq_range_of(i))
    }
    /// `entries` with the colloquial rows of `key` too when `colloq` (the switch on), in one list, best first (a tie keeps the plain entry first).
    pub fn entries_with(&self, key: &[String], colloq: bool) -> Vec<(WordBuf<'_>, f64)> {
        let mut out = self.entries(key);
        if let Some(r) = self.colloq_range(key).filter(|_| colloq) {
            out.extend(r.map(|p| (self.word(p), self.ent(p).score)));
            out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        }
        out
    }
    /// `has` with the colloquial rows of `key` too when `colloq`.
    pub fn has_with(&self, key: &[String], word: &str, colloq: bool) -> bool {
        self.has(key, word)
            || (colloq && self.colloq_range(key).is_some_and(|r| r.into_iter().any(|p| self.word(p) == word)))
    }
    pub(crate) fn reading_entries(&self, r: usize) -> impl Iterator<Item = (WordBuf<'_>, f64)> {
        self.range(r).map(|p| (self.word(p), self.ent(p).score))
    }
    /// Pattern/pinyin lookup: entries `(word, file score)` of the exact reading `syls`, best first; empty when absent.
    pub fn words_of(&self, syls: &[String]) -> Vec<(WordBuf<'_>, f64)> {
        self.find(&self.ids(syls)).map(|r| self.reading_entries(r).collect()).unwrap_or_default()
    }
    /// Pattern/pinyin lookup: calls `f` once for every reading of the lexicon with its syllables and the file score of its best entry.
    pub fn each_reading(&self, mut f: impl FnMut(&[&str], f64)) {
        let names = self.syl_names();
        let mut syls: Vec<&str> = Vec::new();
        for r in 0..self.n_readings() {
            let Some(p) = self.range(r).next() else { continue };
            syls.clear();
            syls.extend(self.key_of(r).iter().map(|i| names[i as usize].as_str()));
            f(&syls, self.ent(p).score);
        }
    }
    /// Entry position of the by_word winner.
    fn winner(&self, w: &str) -> Option<usize> {
        let c = &self.core;
        let mine = |l: &Layer| {
            l.by_word.binary_search_by(|&p| self.word(p as usize).as_str().cmp(w)).ok().map(|i| l.by_word[i] as usize)
        };
        match (c.word_index(w), &self.layer) {
            // The bit is set for every copied core entry's word; the layer's table has it only when a copy (or a row) is the winner.
            (Ok(i), Some(l)) if bit(&l.over_words, i) => mine(l).or(Some(c.by_word_at(i) as usize)),
            (Ok(i), _) => Some(c.by_word_at(i) as usize),
            (Err(_), l) => l.as_ref().and_then(mine),
        }
    }
    pub(crate) fn core_find_wix(&self, w: &str) -> Option<u32> {
        self.core.word_index(w).ok().map(|i| i as u32)
    }
    /// Whether `word` has a pack row (`ROW_PACK`) in this lexicon's layer (excludes `--extra-overlay`).
    pub fn is_pack_word(&self, word: &str) -> bool {
        let Some(l) = &self.layer else { return false };
        l.by_word
            .binary_search_by(|&p| self.word(p as usize).as_str().cmp(word))
            .ok()
            .is_some_and(|j| bit(&l.pack_bits, j))
    }
    /// Read-only accessors of the prediction index (`predict::Index`), which shares this lexicon's words and readings.
    /// The `by_word` index of `w`, one numbering over both parts: the core's words first (their rank among the distinct words by bytes), then the
    /// layer's own words (the layer's `by_word` index after the core's count). A dense number per distinct word, equal for equal words.
    pub(crate) fn find_wix(&self, w: &str) -> Option<u32> {
        let c = &self.core;
        if let Ok(i) = c.word_index(w) {
            return Some(i as u32);
        }
        let l = self.layer.as_ref()?;
        l.by_word.binary_search_by(|&p| self.word(p as usize).as_str().cmp(w)).ok().map(|i| (c.n_words() + i) as u32)
    }
    pub(crate) fn word_by_wix(&self, wix: u32) -> WordBuf<'_> {
        let (c, wix) = (&self.core, wix as usize);
        match &self.layer {
            Some(l) if wix >= c.n_words() => self.word(l.by_word[wix - c.n_words()] as usize),
            _ => c.word(c.by_word_at(wix) as usize),
        }
    }
    #[inline]
    pub(crate) fn reading_syl_ids(&self, r: usize) -> KeyIds<'_> {
        self.key_of(r)
    }
    /// The number of distinct words of the core (the length of the core's word bits, `CapMask`).
    pub(crate) fn core_word_count(&self) -> usize {
        self.core.n_words()
    }
    pub(crate) fn main_ents(&self) -> usize {
        self.core.main_ents
    }
    fn reading_of(&self, p: usize) -> usize {
        let (c, n) = (&self.core, self.core.n_ents());
        if p < n {
            return partition(c.n_readings(), |i| c.reading(i).start as usize <= p) - 1;
        }
        let (l, q) = (self.layer.as_ref().expect("a layer entry position"), (p - n) as u32);
        if q < l.readings.first().map_or(l.ents.len() as u32, |r| r.start) {
            l.over[l.over.partition_point(|o| o.1 <= q) - 1].0 as usize
        } else {
            c.n_readings() + l.readings.partition_point(|r| r.start <= q) - 1
        }
    }
    /// Transient non-`Send`/non-`Sync` direct view over this lexicon's core (`TempMapped` when
    /// `CoreBytes::Cached`, unmapped immediately on `Drop`) for one-shot startup/build sweeps.
    pub(crate) fn startup_view(&self) -> LexStartupView<'_> {
        LexStartupView { lex: self, core: self.core.startup_view() }
    }

    /// The one-syllable readings: (syllable id, entry positions).
    pub(crate) fn single_readings(&self) -> Vec<(u32, std::ops::Range<usize>)> {
        let lv = self.startup_view();
        lv.single_readings()
    }
    /// The word and the file score of the entry at `p`.
    pub(crate) fn entry(&self, p: usize) -> (WordBuf<'_>, f64) {
        (self.word(p), self.ent(p).score)
    }

    /// Whether `syl` is a syllable of some reading (an interned one; `ids` maps any other to `u32::MAX`).
    pub fn has_syllable(&self, syl: &str) -> bool {
        self.syl_id(syl).is_some()
    }

    /// The interned id of `syl`, `None` for a syllable of no reading (the core's, then the layer's).
    pub fn syl_id(&self, syl: &str) -> Option<u32> {
        self.core.syl_ids.get(syl).or_else(|| self.layer.as_ref().and_then(|l| l.syl_ids.get(syl))).copied()
    }

    /// Whether the lexicon has a one-syllable entry under `syl`: what `finish_syllable` calls "the lexicon has this syllable".
    pub fn has_single(&self, syl: &str) -> bool {
        self.syl_id(syl).is_some_and(|id| self.find(&[id]).is_some())
    }

    /// Every interned syllable (any reading of any entry).
    pub fn syllables(&self) -> &[String] {
        self.syl_names()
    }

    /// How many readings; `reading_syllables(r)` lists them, the core's first (sorted by syllable ids), then the readings only the layer has.
    /// Nothing may depend on that order (docs/spec/lexicon-and-packs.md §1.3).
    pub fn reading_count(&self) -> usize {
        self.n_readings()
    }
    /// The syllables of reading `r` (`0..reading_count()`), for the exhaustive clean-typing test of docs/spec/english-mixed.md §13.1.
    #[doc(hidden)]
    pub fn reading_syllables(&self, r: usize) -> Vec<&str> {
        self.key_of(r).iter().map(|i| self.syl_names()[i as usize].as_str()).collect()
    }
    /// Sorted (word, score) list of one reading; empty when the reading is unknown.
    pub fn entries(&self, key: &[String]) -> Vec<(WordBuf<'_>, f64)> {
        self.find(&self.ids(key)).map(|r| self.reading_entries(r).collect()).unwrap_or_default()
    }
    /// Whether `word` is an entry of the reading `key`: the one lexicon-membership test of new-word B (the engine's
    /// rules and refresh, and the decoder's "the lexicon has it" filter), so the three cannot drift apart.
    pub fn has(&self, key: &[String], word: &str) -> bool {
        self.find(&self.ids(key)).is_some_and(|r| self.range(r).any(|p| self.word(p) == word))
    }
    /// Whether any reading has `word`.
    pub fn has_word(&self, word: &str) -> bool {
        self.winner(word).is_some()
    }
    /// by_word[word]: the winning reading and score.
    pub fn word_info(&self, word: &str) -> Option<(Syls, f64)> {
        let p = self.winner(word)?;
        Some((
            self.key_of(self.reading_of(p)).iter().map(|i| self.syl_names()[i as usize].clone()).collect(),
            self.ent(p).score,
        ))
    }

    /// Score of the row (`syl`, `word`) of the one-syllable reading `syl`: the largest over duplicate rows (a reading's entries are sorted
    /// best first), before any demotion or learning; `None` when the lexicon has no such row. The reading term's s(r, w) (`reading::ReadingDecode`).
    pub fn syllable_score(&self, syl: &str, word: &str) -> Option<f64> {
        let r = self.find(&[self.syl_id(syl)?])?;
        self.reading_entries(r).find(|(w, _)| w == word).map(|(_, s)| s)
    }

    /// The highest score of `word` under any of its readings (the by_word winner's), `None` for a word the lexicon lacks. The reading
    /// term's max over r' of s(r', w).
    pub fn best_word_score(&self, word: &str) -> Option<f64> {
        self.winner(word).map(|p| self.ent(p).score)
    }

    /// Best word segmentation as (start, end) char spans; strict `>` keeps the first best.
    fn segment_spans(&self, chars: &[char]) -> Option<Vec<(usize, usize)>> {
        let n = chars.len();
        let mut best = vec![(f64::NEG_INFINITY, 0usize); n + 1];
        best[0] = (0.0, 0);
        for i in 1..=n {
            for l in 1..=self.max_len.min(i) {
                let w: String = chars[i - l..i].iter().collect();
                if let Some(p) = self.winner(&w) {
                    let ws = self.ent(p).score;
                    if best[i - l].0 > f64::NEG_INFINITY {
                        let s = best[i - l].0 + ws;
                        if s > best[i].0 {
                            best[i] = (s, i - l);
                        }
                    }
                }
            }
        }
        if best[n].0 == f64::NEG_INFINITY {
            return None;
        }
        let (mut out, mut i) = (Vec::new(), n);
        while i > 0 {
            let j = best[i].1;
            out.push((j, i));
            i = j;
        }
        out.reverse();
        Some(out)
    }

    pub fn to_syllables(&self, text: &str) -> Option<Syls> {
        let chars: Vec<char> = text.chars().collect();
        let spans = self.segment_spans(&chars)?;
        let mut out = Vec::new();
        for (j, i) in spans {
            let w: String = chars[j..i].iter().collect();
            out.extend(self.word_info(&w).unwrap().0);
        }
        Some(out)
    }

    /// Words of the answer sentence with their readings (eval.py segment_words).
    pub fn segment_words(&self, text: &str) -> Option<Vec<(String, Syls)>> {
        let syls = self.to_syllables(text)?;
        let chars: Vec<char> = text.chars().collect();
        let mut pos = 0;
        Some(
            self.segment_spans(&chars)?
                .into_iter()
                .map(|(j, i)| {
                    let w: String = chars[j..i].iter().collect();
                    let r = (w, syls[pos..pos + (i - j)].to_vec());
                    pos += i - j;
                    r
                })
                .collect(),
        )
    }

    pub(crate) fn best_score(&self, key: &[String]) -> f64 {
        let r = self.find(&self.ids(key)).expect("reading missing");
        self.ent(self.range(r).start).score
    }
    /// dict(by_reading[key])[word]: last duplicate wins.
    pub(crate) fn word_score(&self, key: &[String], word: &str) -> f64 {
        let r = self.find(&self.ids(key)).expect("reading missing");
        self.range(r)
            .rev()
            .find(|&p| self.word(p) == word)
            .map(|p| self.ent(p).score)
            .expect("learner word missing from reading")
    }
}
