use super::{strip_tone, FirstKeyBodies, FlySeg, MAX_COMBOS};
use crate::language::zhuyin::fuzzy;
use crate::Lexicon;
use std::collections::{BTreeMap, HashMap};

/// Compact reading reference inside `TonelessIndex`: bit 31 separates colloquial readings
/// from standard core/layer readings.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TonelessSourceId(u32);

const COLLOQ_FLAG: u32 = 1 << 31;

impl TonelessSourceId {
    #[inline]
    pub fn new(id: usize, colloq: bool) -> Self {
        debug_assert!(id < COLLOQ_FLAG as usize);
        Self((id as u32) | if colloq { COLLOQ_FLAG } else { 0 })
    }
    #[inline]
    pub fn id(self) -> usize {
        (self.0 & !COLLOQ_FLAG) as usize
    }
    #[inline]
    pub fn is_colloq(self) -> bool {
        (self.0 & COLLOQ_FLAG) != 0
    }
}

#[derive(Clone, Copy)]
struct Bucket {
    key_off: u32,
    key_len: u32,
    reading_off: u32,
    reading_len: u32,
}

/// Lazy, scheme-independent CSR index mapping toneless Bopomofo body sequences to every matching
/// toned `Lexicon` reading (plus fuzzy-sound body equivalents). Shared safely across engines
/// using different Double Pinyin schemes via `Arc<Lexicon>`.
pub struct TonelessIndex {
    body_names: Vec<String>,
    body_map: HashMap<String, u32>,
    syl_to_body: Vec<u32>,
    key_pool: Vec<u32>,
    buckets: Vec<Bucket>,
    readings: Vec<TonelessSourceId>,
    max_std_len: usize,
    max_any_len: usize,
    /// Per fuzzy-sound mask `1..16`, lists the other lexicon `body_id`s equivalent under `FUZZY_PAIRS`.
    fuzzy_alts: [HashMap<u32, Vec<u32>>; 16],
}

fn fuzzy_canonical(body: &str, mask: u32) -> String {
    let mut out = String::with_capacity(body.len());
    for c in body.chars() {
        let mapped = (0..4)
            .find(|&bit| mask & (1 << bit) != 0 && fuzzy::FUZZY_PAIRS[bit].1 == c)
            .map_or(c, |bit| fuzzy::FUZZY_PAIRS[bit].0);
        out.push(mapped);
    }
    out
}

impl TonelessIndex {
    const MAX_COMBO_PROBES: usize = MAX_COMBOS * 32;

    /// Builds the scheme-independent toneless index from `lex`. Called once lazily on first lookup.
    pub fn build(lex: &Lexicon) -> Self {
        let mut body_names: Vec<String> = Vec::new();
        let mut body_map: HashMap<String, u32> = HashMap::new();
        let mut intern_body = |b: &str| -> u32 {
            if let Some(&id) = body_map.get(b) {
                return id;
            }
            let id = u32::try_from(body_names.len()).expect("toneless body count fits u32");
            body_names.push(b.to_string());
            body_map.insert(b.to_string(), id);
            id
        };

        let syl_names = lex.syl_names();
        let mut syl_to_body = Vec::with_capacity(syl_names.len());
        for s in syl_names {
            syl_to_body.push(intern_body(strip_tone(s)));
        }
        let n_colloq = lex.n_colloq();
        let mut colloq_keys: Vec<(Vec<u32>, TonelessSourceId)> = Vec::with_capacity(n_colloq);
        let mut max_colloq_len = 0usize;
        for c in 0..n_colloq {
            let (syls, _) = lex.colloq_entry(c);
            max_colloq_len = max_colloq_len.max(syls.len());
            let mut body_ids = Vec::with_capacity(syls.len());
            for s in &syls {
                body_ids.push(intern_body(strip_tone(s)));
            }
            colloq_keys.push((body_ids, TonelessSourceId::new(c, true)));
        }
        let max_std_len = lex.max_len;
        let max_any_len = max_std_len.max(max_colloq_len);

        let n_readings = lex.n_readings();
        let mut grouped: BTreeMap<Vec<u32>, Vec<TonelessSourceId>> = BTreeMap::new();
        for r in 0..n_readings {
            let mut body_ids = Vec::with_capacity(lex.key_of(r).len());
            for sid in lex.key_of(r).iter() {
                body_ids.push(syl_to_body[sid as usize]);
            }
            grouped.entry(body_ids).or_default().push(TonelessSourceId::new(r, false));
        }
        for (body_ids, sid) in colloq_keys {
            grouped.entry(body_ids).or_default().push(sid);
        }

        let mut key_pool = Vec::new();
        let mut buckets = Vec::with_capacity(grouped.len());
        let mut readings = Vec::new();
        for (k, rids) in grouped {
            let key_off = u32::try_from(key_pool.len()).expect("toneless key pool fits u32");
            let key_len = u32::try_from(k.len()).expect("reading length fits u32");
            key_pool.extend_from_slice(&k);
            let reading_off = u32::try_from(readings.len()).expect("toneless reading list fits u32");
            let reading_len = u32::try_from(rids.len()).expect("toneless bucket count fits u32");
            readings.extend_from_slice(&rids);
            buckets.push(Bucket { key_off, key_len, reading_off, reading_len });
        }

        let mut fuzzy_alts: [HashMap<u32, Vec<u32>>; 16] = std::array::from_fn(|_| HashMap::new());
        for (mask_idx, table) in fuzzy_alts.iter_mut().enumerate().skip(1) {
            let mask = mask_idx as u32;
            let mut classes: HashMap<String, Vec<u32>> = HashMap::new();
            for (id, name) in body_names.iter().enumerate() {
                classes.entry(fuzzy_canonical(name, mask)).or_default().push(id as u32);
            }
            for members in classes.into_values() {
                if members.len() < 2 {
                    continue;
                }
                for &id in &members {
                    let alts: Vec<u32> = members.iter().copied().filter(|&m| m != id).collect();
                    table.insert(id, alts);
                }
            }
        }

        TonelessIndex {
            body_names,
            body_map,
            syl_to_body,
            key_pool,
            buckets,
            readings,
            max_std_len,
            max_any_len,
            fuzzy_alts,
        }
    }

    #[inline]
    pub fn max_len(&self, colloq: bool) -> usize {
        if colloq {
            self.max_any_len
        } else {
            self.max_std_len
        }
    }

    #[inline]
    pub fn body_id(&self, body: &str) -> Option<u32> {
        self.body_map.get(body).copied()
    }

    #[inline]
    pub fn body_name(&self, id: u32) -> &str {
        &self.body_names[id as usize]
    }

    #[inline]
    pub fn syl_body(&self, syl_id: usize) -> Option<u32> {
        self.syl_to_body.get(syl_id).copied()
    }

    #[inline]
    fn bucket_key(&self, b: &Bucket) -> &[u32] {
        let s = b.key_off as usize;
        &self.key_pool[s..s + b.key_len as usize]
    }

    /// Iterates every indexed bucket whose key begins with `prefix`, in sorted key order.
    pub fn find_prefix_buckets<'a>(
        &'a self,
        prefix: &'a [u32],
    ) -> impl Iterator<Item = (&'a [u32], &'a [TonelessSourceId])> {
        let i = if prefix.is_empty() { 0 } else { self.buckets.partition_point(|b| self.bucket_key(b) < prefix) };
        self.buckets[i..].iter().map_while(move |b| {
            let key = self.bucket_key(b);
            key.starts_with(prefix).then(|| {
                let s = b.reading_off as usize;
                (key, &self.readings[s..s + b.reading_len as usize])
            })
        })
    }

    /// Returns whether any indexed bucket key begins with `prefix`.
    pub fn has_prefix(&self, prefix: &[u32]) -> bool {
        if prefix.is_empty() {
            return !self.buckets.is_empty();
        }
        let i = self.buckets.partition_point(|b| self.bucket_key(b) < prefix);
        self.buckets.get(i).is_some_and(|b| self.bucket_key(b).starts_with(prefix))
    }

    /// Returns every lexicon reading matching the toneless `body_ids` sequence.
    pub fn find_exact(&self, body_ids: &[u32]) -> &[TonelessSourceId] {
        let Ok(i) = self.buckets.binary_search_by(|b| self.bucket_key(b).cmp(body_ids)) else {
            return &[];
        };
        let b = &self.buckets[i];
        let s = b.reading_off as usize;
        &self.readings[s..s + b.reading_len as usize]
    }

    /// Fuzzy-sound body alternatives of `body_id` under bits 0..3 (`fuzzy::FUZZY_SOUND`).
    #[inline]
    pub fn fuzzy_body_alts(&self, body_id: u32, sound_mask: u32) -> &[u32] {
        let idx = (sound_mask & fuzzy::FUZZY_SOUND) as usize;
        if idx == 0 {
            return &[];
        }
        self.fuzzy_alts[idx].get(&body_id).map_or(&[], Vec::as_slice)
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_combos(
        &self,
        per_seg: &[Vec<u32>],
        step: usize,
        lo: usize,
        hi: usize,
        exact_last: bool,
        scratch: &mut Vec<u32>,
        out: &mut Vec<Vec<u32>>,
        probes: &mut usize,
    ) {
        if out.len() >= MAX_COMBOS || *probes >= Self::MAX_COMBO_PROBES || lo >= hi {
            return;
        }
        let start = if self.buckets[lo].key_len as usize == step { lo + 1 } else { lo };
        if start >= hi {
            return;
        }
        let last = per_seg.len() - 1;
        for &id in &per_seg[step] {
            if out.len() >= MAX_COMBOS || *probes >= Self::MAX_COMBO_PROBES {
                break;
            }
            *probes += 1;
            let sub_lo = start + self.buckets[start..hi].partition_point(|b| self.bucket_key(b)[step] < id);
            let sub_hi = sub_lo + self.buckets[sub_lo..hi].partition_point(|b| self.bucket_key(b)[step] <= id);
            if sub_lo >= sub_hi {
                continue;
            }
            scratch.push(id);
            if step == last {
                if !exact_last || self.buckets[sub_lo].key_len as usize == per_seg.len() {
                    out.push(scratch.clone());
                }
            } else {
                self.dfs_combos(per_seg, step + 1, sub_lo, sub_hi, exact_last, scratch, out, probes);
            }
            scratch.pop();
        }
    }

    fn segs_to_body_ids(&self, segs: &[FlySeg], extra_cap: usize) -> Option<Vec<Vec<u32>>> {
        let mut per_seg: Vec<Vec<u32>> = Vec::with_capacity(segs.len() + extra_cap);
        for seg in segs {
            let bodies = seg.bodies();
            let mut ids = Vec::with_capacity(bodies.len());
            for &b in bodies {
                if let Some(id) = self.body_id(b) {
                    ids.push(id);
                }
            }
            if ids.is_empty() {
                return None;
            }
            per_seg.push(ids);
        }
        Some(per_seg)
    }

    fn span_combos_with(&self, segs: &[FlySeg], exact_last: bool) -> Vec<Vec<u32>> {
        if segs.is_empty() || u32::try_from(segs.len()).is_err() {
            return Vec::new();
        }
        let Some(per_seg) = self.segs_to_body_ids(segs, 0) else {
            return Vec::new();
        };
        if per_seg.iter().all(|v| v.len() == 1) {
            let single: Vec<u32> = per_seg.into_iter().map(|v| v[0]).collect();
            let keep = if exact_last { !self.find_exact(&single).is_empty() } else { self.has_prefix(&single) };
            return if keep { vec![single] } else { Vec::new() };
        }
        let mut out = Vec::new();
        let mut scratch = Vec::with_capacity(segs.len());
        let mut probes = 0usize;
        self.dfs_combos(&per_seg, 0, 0, self.buckets.len(), exact_last, &mut scratch, &mut out, &mut probes);
        out
    }

    /// Converts a sequence of `Full` Flypy segments into every indexed lexicon `body_id` combination
    /// (capped at `MAX_COMBOS = 256`), pruning incompatible prefixes before capping matches.
    pub fn span_body_combos(&self, segs: &[FlySeg]) -> Vec<Vec<u32>> {
        self.span_combos_with(segs, true)
    }

    /// Converts a sequence of `Full` Flypy segments into every `body_id` prefix present in the index
    /// (capped at `MAX_COMBOS = 256`, allowing prefixes that only exist inside longer multi-syllable words).
    pub fn span_prefix_combos(&self, segs: &[FlySeg]) -> Vec<Vec<u32>> {
        self.span_combos_with(segs, false)
    }

    fn span_trailing_combos_with(
        &self,
        segs: &[FlySeg],
        tail_key: char,
        fkb: &FirstKeyBodies,
        exact_last: bool,
    ) -> Vec<Vec<u32>> {
        let tail_bodies = fkb.get(tail_key);
        if tail_bodies.is_empty() || u32::try_from(segs.len() + 1).is_err() {
            return Vec::new();
        }
        let Some(mut per_seg) = self.segs_to_body_ids(segs, 1) else {
            return Vec::new();
        };
        per_seg.push(tail_bodies.to_vec());
        let mut out = Vec::new();
        let mut scratch = Vec::with_capacity(per_seg.len());
        let mut probes = 0usize;
        self.dfs_combos(&per_seg, 0, 0, self.buckets.len(), exact_last, &mut scratch, &mut out, &mut probes);
        out
    }

    /// Returns indexed exact `(segs.len() + 1)`-syllable `body_id` sequences ending in a syllable reachable from `tail_key`.
    pub fn span_trailing_exact_combos(&self, segs: &[FlySeg], tail_key: char, fkb: &FirstKeyBodies) -> Vec<Vec<u32>> {
        self.span_trailing_combos_with(segs, tail_key, fkb, true)
    }

    /// Returns indexed prefix `body_id` sequences matching `segs` followed by a syllable reachable from `tail_key`.
    pub fn span_trailing_prefix_combos(&self, segs: &[FlySeg], tail_key: char, fkb: &FirstKeyBodies) -> Vec<Vec<u32>> {
        self.span_trailing_combos_with(segs, tail_key, fkb, false)
    }

    /// Returns whether `reading` has exact length `segs.len() + 1`, matches `segs`, and its final syllable is reachable from `tail_key`.
    pub fn reading_matches_segs_and_tail(
        &self,
        reading: &[String],
        segs: &[FlySeg],
        tail_key: char,
        fkb: &FirstKeyBodies,
    ) -> bool {
        reading.len() == segs.len() + 1
            && reading_matches_segs(&reading[..segs.len()], segs)
            && self
                .body_id(strip_tone(&reading[segs.len()]))
                .is_some_and(|b| fkb.get(tail_key).binary_search(&b).is_ok())
    }

    /// Returns whether `reading` is strictly longer than `segs` (plus optional `tail_key`) and shares that prefix.
    pub fn reading_has_prefix_segs(
        &self,
        reading: &[String],
        segs: &[FlySeg],
        tail_key: Option<char>,
        fkb: &FirstKeyBodies,
    ) -> bool {
        let min_len = segs.len() + usize::from(tail_key.is_some());
        if reading.len() <= min_len || !reading_matches_segs(&reading[..segs.len()], segs) {
            return false;
        }
        match tail_key {
            Some(k) => {
                self.body_id(strip_tone(&reading[segs.len()])).is_some_and(|b| fkb.get(k).binary_search(&b).is_ok())
            }
            None => true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_fuzzy_combos(
        &self,
        per_seg: &[(Vec<u32>, Vec<u32>)],
        step: usize,
        lo: usize,
        hi: usize,
        last_fuzzy_pos: usize,
        used: bool,
        scratch: &mut Vec<u32>,
        out: &mut Vec<Vec<u32>>,
        probes: &mut usize,
    ) {
        if out.len() >= MAX_COMBOS || *probes >= Self::MAX_COMBO_PROBES || lo >= hi {
            return;
        }
        let start = if self.buckets[lo].key_len as usize == step { lo + 1 } else { lo };
        if start >= hi {
            return;
        }
        let last = per_seg.len() - 1;
        let (exact_ids, fuzzy_ids) = &per_seg[step];
        let branches: [(&[u32], bool); 2] = [
            if used || step < last_fuzzy_pos { (exact_ids.as_slice(), used) } else { (&[], used) },
            if !used { (fuzzy_ids.as_slice(), true) } else { (&[], true) },
        ];
        for (ids, next_used) in branches {
            for &id in ids {
                if out.len() >= MAX_COMBOS || *probes >= Self::MAX_COMBO_PROBES {
                    return;
                }
                *probes += 1;
                let sub_lo = start + self.buckets[start..hi].partition_point(|b| self.bucket_key(b)[step] < id);
                let sub_hi = sub_lo + self.buckets[sub_lo..hi].partition_point(|b| self.bucket_key(b)[step] <= id);
                if sub_lo >= sub_hi {
                    continue;
                }
                scratch.push(id);
                if step == last {
                    if self.buckets[sub_lo].key_len as usize == per_seg.len() {
                        out.push(scratch.clone());
                    }
                } else {
                    self.dfs_fuzzy_combos(
                        per_seg,
                        step + 1,
                        sub_lo,
                        sub_hi,
                        last_fuzzy_pos,
                        next_used,
                        scratch,
                        out,
                        probes,
                    );
                }
                scratch.pop();
            }
        }
    }

    /// One-syllable-at-a-time fuzzy-sound variants of `segs` present in the index (capped at `MAX_COMBOS = 256`),
    /// pruning unindexed prefixes at each step without truncating prefixes before matching later fuzzy syllables.
    pub fn span_fuzzy_indexed(&self, segs: &[FlySeg], sound_mask: u32) -> Vec<Vec<u32>> {
        let mask = sound_mask & fuzzy::FUZZY_SOUND;
        if mask == 0 || segs.is_empty() || u32::try_from(segs.len()).is_err() {
            return Vec::new();
        }
        let mut per_seg: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(segs.len());
        for seg in segs {
            let mut exact_ids = Vec::with_capacity(seg.bodies().len());
            for &b in seg.bodies() {
                if let Some(id) = self.body_id(b) {
                    exact_ids.push(id);
                }
            }
            if exact_ids.is_empty() {
                return Vec::new();
            }
            exact_ids.sort_unstable();
            exact_ids.dedup();
            let mut fuzzy_ids = Vec::new();
            for &eid in &exact_ids {
                for &alt in self.fuzzy_body_alts(eid, mask) {
                    if !exact_ids.contains(&alt) {
                        fuzzy_ids.push(alt);
                    }
                }
            }
            fuzzy_ids.sort_unstable();
            fuzzy_ids.dedup();
            per_seg.push((exact_ids, fuzzy_ids));
        }
        let Some(last_fuzzy_pos) = per_seg.iter().rposition(|(_, f)| !f.is_empty()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut scratch = Vec::with_capacity(segs.len());
        let mut probes = 0usize;
        self.dfs_fuzzy_combos(
            &per_seg,
            0,
            0,
            self.buckets.len(),
            last_fuzzy_pos,
            false,
            &mut scratch,
            &mut out,
            &mut probes,
        );
        out.sort_unstable();
        out
    }

    /// One-syllable-at-a-time fuzzy-sound variants of `exact_combo` (capped at `MAX_COMBOS = 256`).
    pub fn span_fuzzy_combos(&self, exact_combo: &[u32], sound_mask: u32) -> Vec<Vec<u32>> {
        let mask = sound_mask & fuzzy::FUZZY_SOUND;
        if mask == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        'expand: for pos in 0..exact_combo.len() {
            for &alt in self.fuzzy_body_alts(exact_combo[pos], mask) {
                if out.len() >= MAX_COMBOS {
                    break 'expand;
                }
                let mut v = exact_combo.to_vec();
                v[pos] = alt;
                if !out.contains(&v) {
                    out.push(v);
                }
            }
        }
        out
    }

    /// Converts a toned reading (`&[String]`) to toneless `body_id`s if every syllable is indexed.
    pub fn reading_bodies(&self, reading: &[String]) -> Option<Vec<u32>> {
        reading.iter().map(|s| self.body_id(strip_tone(s))).collect()
    }
}

/// Returns whether a toned reading matches every segment in `segs` (ignoring tone).
pub fn reading_matches_segs(reading: &[String], segs: &[FlySeg]) -> bool {
    reading.len() == segs.len() && reading.iter().zip(segs).all(|(syl, seg)| seg.bodies().contains(&strip_tone(syl)))
}

/// One candidate item surfaced by Flypy candidate list builders (`Lexicon` or `CappedLexicon`).
#[derive(Clone, PartialEq)]
pub struct TonelessCand {
    pub word: String,
    pub span_len: usize,
    pub reading: Vec<String>,
    pub score: f64,
    pub learned_new: bool,
}

/// Borrowed view of a decoded Flypy word passed to candidate completion builders.
/// R2: holds user candidate surfaces/readings, so never derives `Debug`.
pub struct FlypyDecodedSlice<'a> {
    pub word: &'a str,
    pub span_len: usize,
    pub reading: &'a [String],
    pub lp: f64,
    pub delta: f64,
}

/// One trailing-key or phrase-prefix completion candidate for Double Pinyin (`Layout::Flypy`).
/// R2: holds user candidate surfaces/readings, so never derives `Debug`.
#[derive(Clone)]
pub struct FlypyCompletion {
    pub word: String,
    pub span_len: usize,
    pub reading: Vec<String>,
    pub score: f64,
    pub learned_weight: f64,
    pub learned_new: bool,
    pub exact_trailing: bool,
    pub is_lexicon_word: bool,
}

impl FlypyCompletion {
    /// Display priority: learned entries first (by weight), then descending score, shorter span, and byte order.
    pub fn cmp_rank(&self, other: &Self) -> std::cmp::Ordering {
        (other.learned_weight > 0.0)
            .cmp(&(self.learned_weight > 0.0))
            .then_with(|| other.learned_weight.total_cmp(&self.learned_weight))
            .then_with(|| other.score.total_cmp(&self.score))
            .then_with(|| self.span_len.cmp(&other.span_len))
            .then_with(|| self.word.cmp(&other.word))
    }
}
