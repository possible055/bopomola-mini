use super::{Core, CoreParts, Error, Lexicon, ManualSet, VariantOrder, VariantRow, VARIANT_GAP};
use crate::tone3;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reading {
    pub(crate) key_off: u32,
    pub(crate) key_len: u32,
    pub(crate) start: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ent {
    pub(crate) off: u32,
    pub(crate) len: u32,
    pub(crate) score: f64,
}

/// File-order row while parsing: an `Ent` plus where its reading ids sit in the key pool.
pub(crate) struct Raw {
    pub(crate) ent: Ent,
    pub(crate) key_off: u32,
    pub(crate) key_len: u32,
}

/// Where an overlay row comes from (`Builder::feed_overlay`, and the parts of a layer, `Lexicon::with_layer_parts`): only `Overlay`, `PackOov`
/// and `PackOther` rows count for `Lexicon::is_overlay_only`. `PackOov` is a row of an enabled `PACK_OOV` pack (the text `engine::read_packs_split`
/// reads first), `PackOther` one of any other pack.
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OverlayLayer {
    Overlay,
    Sandhi,
    Names,
    PackOov,
    PackOther,
    Extra,
}

pub(crate) const SRC_BASE: u8 = 1;
pub(crate) const SRC_OVL_PACK: u8 = 2;

/// Streaming lexicon builder: `feed_base` once, `feed_overlay` per layer in file order (each text can be dropped right after), then `finish`.
/// Feeding the layers one by one is the same as feeding their concatenation.
#[derive(Default)]
pub(crate) struct Builder {
    syl_ids: HashMap<String, u32>,
    syl_names: Vec<String>,
    key_pool: Vec<u32>,
    raw: Vec<Raw>,
    words: String,
    /// `SRC_*` flags of each row of `raw`.
    src: Vec<u8>,
    base_n: usize,
    /// Length of `words` after the base rows (`finish_base`): a row whose string starts below it is a base row (`Core::base_pool`).
    base_pool: u32,
    /// The base score error, reported first (`parse` returned it before reading any overlay row).
    bad_base: Option<Error>,
    /// A bad overlay row stops reading the overlay (later layers too) but is reported only if no earlier row is a duplicate.
    bad_row: Option<Error>,
    manual: ManualSet,
    /// The colloquial rows (reading, word, score, counts for `is_overlay_only`) in file order, put in after everything else (`finish`).
    colloq: Vec<(String, String, f64, bool)>,
}

impl Builder {
    fn push(&mut self, reading: &str, word: &str, score: f64, src: u8) {
        let key_off = self.key_pool.len() as u32;
        for s in reading.split('-') {
            let id = match self.syl_ids.get(s) {
                Some(&i) => i,
                None => {
                    let i = self.syl_names.len() as u32;
                    self.syl_names.push(s.to_string());
                    self.syl_ids.insert(s.to_string(), i);
                    i
                }
            };
            self.key_pool.push(id);
        }
        let ent = Ent { off: self.words.len() as u32, len: word.len() as u32, score };
        self.words.push_str(word);
        self.raw.push(Raw { ent, key_off, key_len: self.key_pool.len() as u32 - key_off });
        self.src.push(src);
    }

    pub(crate) fn feed_base_line(&mut self, line: &str) {
        if self.bad_base.is_some() || matches!(line.chars().next(), Some('#') | Some('_')) {
            return;
        }
        let mut it = line.split_whitespace();
        let (Some(reading), Some(word), Some(score), None) = (it.next(), it.next(), it.next(), it.next()) else {
            return;
        };
        if word.chars().count() != reading.split('-').count() {
            return;
        }
        // A score that is not a finite number (`parse` takes `NaN` and `inf`) is refused like any other bad score: the image check refuses
        // it too (docs/spec/lexicon-binary.md §4, invariant 16), and a NaN is no total order for the sorts below.
        let Some(score) = score.parse::<f64>().ok().filter(|s| s.is_finite()) else {
            self.bad_base = Some(Error::BadScore { token_len: score.chars().count() });
            return;
        };
        self.push(reading, word, score, SRC_BASE);
    }

    pub(crate) fn finish_base(&mut self) {
        self.base_n = self.raw.len();
        self.base_pool = self.words.len() as u32;
    }

    /// The rows of mcbpmf-data.txt (`reading word score`, whitespace separated; `#` / `_` lines, other field counts and rows without one
    /// syllable per character are skipped).
    pub(crate) fn feed_base(&mut self, text: &str) {
        for line in text.lines() {
            self.feed_base_line(line);
            if self.bad_base.is_some() {
                break;
            }
        }
        self.finish_base();
    }

    /// One row `reading\tword\tscore\ttag` of a layer; nothing once a bad base score or a bad overlay row has been seen.
    pub(crate) fn feed_overlay_line(&mut self, line: &str, layer: OverlayLayer) {
        if self.bad_base.is_some() || self.bad_row.is_some() {
            return;
        }
        let counts = matches!(layer, OverlayLayer::Overlay | OverlayLayer::PackOov | OverlayLayer::PackOther);
        // The rows carry `tone3::DELTA_NEUTRAL`; the evaluation CLI's `--neutral-delta` moves them with the constant (0.0 otherwise).
        let shift = tone3::DELTA_NEUTRAL - tone3::neutral_delta();
        match overlay_row(line) {
            Some((r, w, s, tag)) if tag == tone3::COLLOQ_TAG => {
                self.colloq.push((r.to_string(), w.to_string(), s + shift, counts))
            }
            Some((r, w, s, tag)) => {
                self.push(r, w, s, if counts { SRC_OVL_PACK } else { 0 });
                if tag == MANUAL_TAG {
                    self.manual.push(w, r);
                }
            }
            None => self.bad_row = Some(Error::BadOverlayRow { line_len: line.chars().count() }),
        }
    }

    /// Overlay rows of one layer, appended in file order.
    pub(crate) fn feed_overlay(&mut self, text: &str, layer: OverlayLayer) {
        for line in text.lines() {
            self.feed_overlay_line(line, layer);
        }
    }
}

/// (reading, word, score, tag) of an overlay row. The pack text's cross-pack dedupe (`engine::read_packs_split`) parses with this too, so it and
/// the layer agree on what one row is.
pub(crate) fn overlay_row(line: &str) -> Option<(&str, &str, f64, &str)> {
    let mut it = line.split('\t');
    let (Some(r), Some(w), Some(s), Some(tag), None) = (it.next(), it.next(), it.next(), it.next(), it.next()) else {
        return None;
    };
    // A score that is not a finite number makes the row a bad row (as in `Builder::feed_base_line`).
    Some((r, w, s.parse::<f64>().ok().filter(|s| s.is_finite())?, tag))
}

/// The tag of the rows `ManualSet` collects (tools/build_overlay.py puts overlay-manual.tsv in with it).
pub(crate) const MANUAL_TAG: &str = "manual";

impl Lexicon {
    pub fn parse(text: &str) -> Result<Lexicon, Error> {
        Self::parse_with(text, None)
    }

    /// Parsed from one text in layers, each with the kind of its rows (which of them count for `is_overlay_only`): the lexicon the pack layer is
    /// compared with in the tests (`parse_with_variants` takes every overlay row as an `OverlayLayer::Overlay` row).
    #[doc(hidden)]
    pub fn parse_layers(
        base: &str,
        layers: &[(&str, OverlayLayer)],
        variants: Option<&VariantOrder>,
    ) -> Result<Lexicon, Error> {
        let mut b = Builder::default();
        b.feed_base(base);
        for &(text, layer) in layers {
            b.feed_overlay(text, layer);
        }
        b.finish(variants, apply_variant_order)
    }

    /// Base parse, then overlay rows `reading\tword\tscore\ttag` appended in file order, then one stable sort.
    pub fn parse_with(text: &str, overlay: Option<&str>) -> Result<Lexicon, Error> {
        Self::parse_with_variants(text, overlay, None)
    }

    /// `parse_with`, then the variant-order rows (docs/spec/decoder.md §2.3): before sorting, under each row's reading the score of
    /// `less` becomes min(its score, `more`'s score - `VARIANT_GAP`). A row naming a spelling the lexicon lacks under that reading is an error.
    pub fn parse_with_variants(
        text: &str,
        overlay: Option<&str>,
        variants: Option<&VariantOrder>,
    ) -> Result<Lexicon, Error> {
        Self::parse_applying(text, overlay, variants, apply_variant_order)
    }

    /// `parse_with_variants` with the variant-order step given, so a test can build the lexicon with the step as it was written before.
    pub(crate) fn parse_applying(
        text: &str,
        overlay: Option<&str>,
        variants: Option<&VariantOrder>,
        apply: ApplyVariants,
    ) -> Result<Lexicon, Error> {
        let mut b = Builder::default();
        b.feed_base(text);
        b.feed_overlay(overlay.unwrap_or(""), OverlayLayer::Overlay);
        b.finish(variants, apply)
    }
}

/// The variant-order step of `Builder::finish`: the rows of the table applied to the file-order rows (`raw`) in table order.
pub(crate) type ApplyVariants =
    fn(&mut [Raw], &str, &[u32], &HashMap<String, u32>, &[(usize, VariantRow)]) -> Result<(), Error>;

pub(crate) fn apply_variant_order(
    raw: &mut [Raw],
    words: &str,
    key_pool: &[u32],
    syl_ids: &HashMap<String, u32>,
    var_rows: &[(usize, VariantRow)],
) -> Result<(), Error> {
    // One pass over the rows collects, per distinct reading a variant row names, the rows under it (file order); the rows are then
    // applied in table order, reading the scores as the earlier rows left them. (An unknown syllable is reported when its row's turn comes.)
    let var_ids: Vec<Option<Vec<u32>>> =
        var_rows.iter().map(|(_, v)| v.reading.iter().map(|s| syl_ids.get(s).copied()).collect()).collect();
    let mut bucket_of: HashMap<&[u32], usize> = HashMap::new();
    for ids in var_ids.iter().flatten() {
        let next = bucket_of.len();
        bucket_of.entry(ids.as_slice()).or_insert(next);
    }
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); bucket_of.len()];
    if !bucket_of.is_empty() {
        for (f, r) in raw.iter().enumerate() {
            if let Some(&bi) = bucket_of.get(&key_pool[r.key_off as usize..(r.key_off + r.key_len) as usize]) {
                buckets[bi].push(f);
            }
        }
    }
    for ((line, v), ids) in var_rows.iter().zip(&var_ids) {
        let bad = Error::BadVariantOrder { line: *line };
        let Some(ids) = ids else { return Err(bad) };
        let rows = &buckets[bucket_of[ids.as_slice()]];
        let at = |w: &str| -> Vec<usize> {
            rows.iter()
                .copied()
                .filter(|&f| {
                    let r = &raw[f];
                    r.ent.len as usize == w.len() && &words[r.ent.off as usize..(r.ent.off + r.ent.len) as usize] == w
                })
                .collect()
        };
        let (less, more) = (at(&v.less), at(&v.more));
        let top = more.iter().map(|&f| raw[f].ent.score).fold(f64::NEG_INFINITY, f64::max);
        if less.is_empty() || more.is_empty() {
            return Err(bad);
        }
        for f in less {
            raw[f].ent.score = raw[f].ent.score.min(top - VARIANT_GAP);
        }
    }
    Ok(())
}

/// The step as it was before the one-pass rewrite (every variant row scanned all rows twice), kept for the test that builds both ways.
#[cfg(test)]
pub(crate) fn apply_variant_order_scanning(
    raw: &mut [Raw],
    words: &str,
    key_pool: &[u32],
    syl_ids: &HashMap<String, u32>,
    var_rows: &[(usize, VariantRow)],
) -> Result<(), Error> {
    let n = raw.len();
    for (line, v) in var_rows {
        let bad = Error::BadVariantOrder { line: *line };
        let ids: Vec<u32> =
            v.reading.iter().map(|s| syl_ids.get(s).copied().ok_or(bad.clone())).collect::<Result<_, _>>()?;
        let at = |w: &str| -> Vec<usize> {
            (0..n)
                .filter(|&f| {
                    let r = &raw[f];
                    r.ent.len as usize == w.len()
                        && &words[r.ent.off as usize..(r.ent.off + r.ent.len) as usize] == w
                        && key_pool[r.key_off as usize..(r.key_off + r.key_len) as usize] == ids[..]
                })
                .collect()
        };
        let (less, more) = (at(&v.less), at(&v.more));
        let top = more.iter().map(|&f| raw[f].ent.score).fold(f64::NEG_INFINITY, f64::max);
        if less.is_empty() || more.is_empty() {
            return Err(bad);
        }
        for f in less {
            raw[f].ent.score = raw[f].ent.score.min(top - VARIANT_GAP);
        }
    }
    Ok(())
}

impl Builder {
    pub(crate) fn finish(self, variants: Option<&VariantOrder>, apply: ApplyVariants) -> Result<Lexicon, Error> {
        let Builder {
            syl_ids,
            syl_names,
            key_pool,
            mut raw,
            words,
            src,
            base_n,
            base_pool,
            bad_base,
            bad_row,
            manual,
            colloq: colloq_rows,
        } = self;
        if let Some(e) = bad_base {
            return Err(e);
        }
        let n = raw.len();
        // What the colloquial rows will add (the rows whose word has one character per syllable, the readings they sit under), so `ents`,
        // `words`, `fkeys` and `colloq` are allocated once at their final size instead of growing past it.
        let (colloq_ents, colloq_word_bytes, colloq_fkeys, colloq_readings) = {
            let (mut cnt, mut wbytes, mut fklen, mut rc) = (0usize, 0usize, 0usize, 0usize);
            let mut seen: HashSet<&str> = HashSet::new();
            for (r, w, _, _) in &colloq_rows {
                let klen = r.split('-').count();
                if w.chars().count() == klen {
                    cnt += 1;
                    wbytes += w.len();
                    if seen.insert(r.as_str()) {
                        rc += 1;
                        fklen += klen;
                    }
                }
            }
            (cnt, wbytes, fklen, rc)
        };
        // Variant order, on the file-order rows, before by_word and the per-reading sort read the scores.
        apply(&mut raw, &words, &key_pool, &syl_ids, variants.map_or(&[][..], |v| &v.rows[..]))?;
        let key = |f: u32| {
            let r = &raw[f as usize];
            &key_pool[r.key_off as usize..(r.key_off + r.key_len) as usize]
        };
        let word = |f: u32| {
            let e = &raw[f as usize].ent;
            &words[e.off as usize..(e.off + e.len) as usize]
        };
        // by_word: per distinct word, the first row in file order holding the maximum (strict `>` replaces).
        let mut widx: Vec<u32> = (0..n as u32).collect();
        widx.sort_by(|&a, &b| word(a).cmp(word(b)));
        let nw = (0..n).filter(|&i| i == 0 || word(widx[i]) != word(widx[i - 1])).count();
        let mut winners: Vec<u32> = Vec::with_capacity(nw);
        // Per distinct word (`by_word` index `wi`): the bit of `overlay_only` (some overlay or pack row, no base row) and of "has a base row".
        let mut overlay_bits = vec![0u64; nw / 64 + 1];
        let mut base_bits = vec![0u64; nw / 64 + 1];
        let mut i = 0;
        while i < n {
            let mut cur = widx[i];
            let mut flags = src[cur as usize];
            let mut j = i + 1;
            while j < n && word(widx[j]) == word(cur) {
                flags |= src[widx[j] as usize];
                if raw[widx[j] as usize].ent.score > raw[cur as usize].ent.score {
                    cur = widx[j];
                }
                j += 1;
            }
            let wi = winners.len();
            if flags & SRC_BASE != 0 {
                base_bits[wi >> 6] |= 1 << (wi & 63);
            } else if flags & SRC_OVL_PACK != 0 {
                overlay_bits[wi >> 6] |= 1 << (wi & 63);
            }
            winners.push(cur);
            i = j;
        }
        drop(widx);
        drop(src);

        // Group rows by reading (stable: file order kept inside a group).
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by(|&a, &b| key(a).cmp(key(b)));
        let mut dup: Option<u32> = None;
        let (reading_count, main_fkeys) = {
            let (mut rc, mut fk) = (0usize, 0usize);
            for p in 0..n {
                if p == 0 || key(order[p]) != key(order[p - 1]) {
                    rc += 1;
                    fk += key(order[p]).len();
                }
            }
            (rc, fk)
        };
        let mut readings: Vec<Reading> = Vec::with_capacity(reading_count);
        let mut fkeys: Vec<u32> = Vec::with_capacity(main_fkeys + colloq_fkeys);
        let mut max_len = 0;
        let mut s = 0;
        while s < n {
            let mut e = s + 1;
            while e < n && key(order[e]) == key(order[s]) {
                e += 1;
            }
            // An overlay row repeating any earlier row of the same reading (base or overlay) is a duplicate.
            for p in s..e {
                let f = order[p];
                if f as usize >= base_n && (s..p).any(|q| word(order[q]) == word(f)) {
                    dup = Some(dup.map_or(f, |d| d.min(f)));
                    break;
                }
            }
            order[s..e].sort_by(|&a, &b| {
                raw[b as usize].ent.score.partial_cmp(&raw[a as usize].ent.score).unwrap_or(std::cmp::Ordering::Equal)
            });
            let k = key(order[s]);
            readings.push(Reading { key_off: fkeys.len() as u32, key_len: k.len() as u32, start: s as u32 });
            fkeys.extend_from_slice(k);
            max_len = max_len.max(k.len());
            s = e;
        }
        drop(key_pool);
        if let Some(f) = dup {
            return Err(Error::OverlayDuplicate { word_len: word(f).chars().count() });
        }
        if let Some(e) = bad_row {
            return Err(e);
        }
        if n == 0 {
            return Err(Error::EmptyLexicon);
        }
        let mut pos = vec![0u32; n];
        for (p, &f) in order.iter().enumerate() {
            pos[f as usize] = p as u32;
        }
        let by_word: Vec<u32> = winners.iter().map(|&f| pos[f as usize]).collect();
        drop(winners);
        drop(pos);
        let mut ents: Vec<Ent> = Vec::with_capacity(n + colloq_ents);
        ents.extend(order.iter().map(|&f| raw[f as usize].ent));
        drop(order);
        drop(raw);
        let main_ents = ents.len();
        overlay_bits.truncate(by_word.len() / 64 + 1);
        // The colloquial-tagged rows of overlay-add.tsv and the packs count for `overlay_only` too, unless the base has the word.
        let mut overlay_extra: Vec<Box<str>> = Vec::new();
        {
            let at = |p: u32| {
                let e = &ents[p as usize];
                &words[e.off as usize..(e.off + e.len) as usize]
            };
            for (_, w, _, _) in colloq_rows.iter().filter(|r| r.3) {
                match by_word.binary_search_by(|&p| at(p).cmp(w.as_str())) {
                    Ok(wi) => {
                        if base_bits[wi >> 6] >> (wi & 63) & 1 == 0 {
                            overlay_bits[wi >> 6] |= 1 << (wi & 63);
                        }
                    }
                    Err(_) => overlay_extra.push(w.as_str().into()),
                }
            }
        }
        drop(base_bits);
        overlay_extra.sort();
        overlay_extra.dedup();
        let (mut fkeys, mut words) = (fkeys, words);
        words.reserve_exact(colloq_word_bytes);
        // The colloquial rows: their own syllable numbers after the lexicon's, their readings sorted by key (file order kept under one), best score first.
        let mut colloq_syls: HashMap<String, u32> = HashMap::new();
        let mut rows: Vec<(Vec<u32>, Ent)> = Vec::with_capacity(colloq_ents);
        for (reading, word, score) in colloq_rows.iter().map(|(r, w, s, _)| (r.as_str(), w.as_str(), *s)) {
            let mut key = Vec::new();
            for s in reading.split('-') {
                let next = (syl_names.len() + colloq_syls.len()) as u32;
                key.push(syl_ids.get(s).copied().unwrap_or_else(|| *colloq_syls.entry(s.to_string()).or_insert(next)));
            }
            if word.chars().count() != key.len() {
                continue;
            }
            rows.push((key, Ent { off: words.len() as u32, len: word.len() as u32, score }));
            words.push_str(word);
        }
        drop(colloq_rows);
        rows.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.score.partial_cmp(&a.1.score).unwrap_or(std::cmp::Ordering::Equal)));
        let mut colloq: Vec<Reading> = Vec::with_capacity(colloq_readings);
        for (i, (key, ent)) in rows.iter().enumerate() {
            if i == 0 || rows[i - 1].0 != *key {
                colloq.push(Reading {
                    key_off: fkeys.len() as u32,
                    key_len: key.len() as u32,
                    start: ents.len() as u32,
                });
                fkeys.extend_from_slice(key);
            }
            ents.push(*ent);
        }
        drop(rows);
        let mut core = CoreParts {
            max_len,
            syl_ids,
            syl_names,
            key_pool: fkeys,
            readings,
            ents,
            words,
            by_word,
            manual,
            variants: Vec::new(),
            colloq,
            colloq_syls,
            main_ents,
            overlay_bits,
            overlay_extra: overlay_extra.into_boxed_slice(),
            base_pool,
            digits: Default::default(),
            curated_bits: Vec::new(),
            pred_excl: Vec::new(),
            base_mass: Vec::new(),
        };
        core.variants = variants
            .map_or(&[][..], |v| &v.rows[..])
            .iter()
            .filter_map(|(_, v)| Some((core.find(&core.ids(&v.reading))?, v.clone())))
            .collect();
        Ok(Lexicon::over(Arc::new(Core::from_parts(core)?)))
    }
}
