//! Pattern input for the pinyin front end (`pinyin/`, docs/spec/pinyin.md §2): each position of the input is a `Unit` that stands for a set of
//! lexicon syllables (a toneless syllable, or an initial-only abbreviation), and the decoder reads a span of positions through every
//! lexicon reading whose syllables match the span's units one by one (`lm::decode_segment_pattern`). Nothing here runs for zhuyin input.
//!
//! Adapted from `alstonhsiao/BopoMola-pinyin` by Alston Hsiao (Apache-2.0).
use crate::Lexicon;
use std::collections::HashMap;

/// Readings of at most this many syllables are indexed; a longer lexicon word cannot be reached through pattern input.
pub const MAX_PATTERN_LEN: usize = 6;

/// The tone marks a lexicon syllable may end with (the first tone has none).
pub const TONE_MARKS: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];

/// At most this many lookup keys (the cartesian product of the units' possible first symbols) are visited per `PatternIndex::matching`
/// call; the keys are enumerated with each unit's first-listed symbol first, so the exact reading of `Unit::AnyOf` units is never cut.
pub const MAX_KEYS: usize = 64;

/// One position of pattern input. Holds user input readings, so `Debug` prints only the variant shape.
#[derive(Clone, PartialEq)]
pub enum Unit {
    /// A complete syllable as toneless Bopomofo (`"ㄒㄧ"`): matches every lexicon syllable equal to it once its tone mark is removed.
    Full(String),
    /// An initial-only abbreviation: matches every lexicon syllable whose first Bopomofo symbol is one of these (`['ㄙ', 'ㄕ']` for `s`).
    Abbr(Vec<char>),
    /// A set of toneless Bopomofo syllables, each with a log10 penalty (0 for the syllable as typed): matches every lexicon syllable
    /// equal to one of them once its tone mark is removed, and a matching reading takes that member's penalty. The pinyin front end uses
    /// it for typo alternatives (`ㄇㄧㄣ` 0, `ㄇㄧㄥ` 1.0) and for an unfinished last syllable (every syllable the typed prefix starts).
    /// List the members best first; members no lexicon syllable has are ignored, and a repeated member keeps its smallest penalty.
    AnyOf(Vec<(String, f64)>),
}

impl std::fmt::Debug for Unit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unit::Full(_) => f.write_str("Unit::Full(..)"),
            Unit::Abbr(v) => write!(f, "Unit::Abbr(len={})", v.len()),
            Unit::AnyOf(v) => write!(f, "Unit::AnyOf(len={})", v.len()),
        }
    }
}

/// Hashable exact key for a `Unit` (uses `f64::to_bits()` for penalties), for composition-scoped span/DP caches.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum UnitKey {
    Full(String),
    Abbr(Vec<char>),
    AnyOf(Vec<(String, u64)>),
}

/// One word of a pattern-decoded path, keeping the exact toned Bopomofo lexicon reading that won during decoding.
/// Holds input text: no `Debug`.
#[derive(Clone)]
pub(crate) struct PatternWord {
    pub word: String,
    pub lp: f64,
    pub delta: f64,
    pub syllables: usize,
    pub reading: Vec<String>,
}

/// One path returned by `Engine::decode_pattern_paths`. Holds input text: no `Debug`.
pub(crate) struct PatternPath {
    pub text: String,
    pub score: f64,
    /// Words of the path covering the input units, each with its winning toned reading.
    pub words: Vec<PatternWord>,
    /// True when any word along the path received a learned boost.
    pub boosted: bool,
}

impl UnitKey {
    pub(crate) fn of(u: &Unit) -> Self {
        match u {
            Unit::Full(s) => Self::Full(s.clone()),
            Unit::Abbr(v) => Self::Abbr(v.clone()),
            Unit::AnyOf(m) => Self::AnyOf(m.iter().map(|(s, p)| (s.clone(), p.to_bits())).collect()),
        }
    }
}

/// `syl` without its trailing tone mark (one of `TONE_MARKS`), if it has one.
pub fn toneless(syl: &str) -> &str {
    syl.strip_suffix(TONE_MARKS).unwrap_or(syl)
}

pub(crate) fn is_bopomofo(c: char) -> bool {
    matches!(c, '\u{3105}'..='\u{3129}')
}

/// The `Unit::AnyOf` penalty sum for a toned Bopomofo `reading` against `units`, or `None` when lengths differ or any position does
/// not match (`Full`: exact toneless syllable, pen 0; `Abbr`: first char in set, pen 0; `AnyOf`: smallest matching member penalty).
pub(crate) fn reading_unit_penalty(reading: &[String], units: &[Unit]) -> Option<f64> {
    if reading.len() != units.len() {
        return None;
    }
    let mut pen = 0.0;
    for (syl, u) in reading.iter().zip(units) {
        match u {
            Unit::Full(t) => {
                if toneless(syl) != t {
                    return None;
                }
            }
            Unit::Abbr(set) => {
                let first = syl.chars().next()?;
                if !set.contains(&first) {
                    return None;
                }
            }
            Unit::AnyOf(members) => {
                let t = toneless(syl);
                let best = members.iter().filter(|(m, _)| m == t).map(|(_, p)| *p).reduce(f64::min)?;
                pen += best;
            }
        }
    }
    Some(pen)
}

const BOPO_BASE: u32 = '\u{3105}' as u32;
const BOPO_END: u32 = '\u{3129}' as u32;

#[inline]
pub(super) fn sym_id(c: char) -> Option<u8> {
    let u = c as u32;
    (BOPO_BASE..=BOPO_END).contains(&u).then(|| (u - BOPO_BASE) as u8)
}

#[inline]
fn pack_firsts(syms: &[u8]) -> u64 {
    let mut k = syms.len() as u64;
    for &s in syms {
        k = (k << 6) | (s as u64);
    }
    k
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct TonelessKey {
    pub(super) len: u8,
    ids: [u16; MAX_PATTERN_LEN],
}

#[derive(Clone, Copy)]
struct FirstEntry {
    r: u32,
    score: f64,
    tids: [u16; MAX_PATTERN_LEN],
}

/// The lexicon's readings indexed for pattern lookup. Built once per lexicon; immutable afterwards.
pub struct PatternIndex {
    /// Identity of the `Lexicon` this index was built from; rejects lookups passed a different lexicon.
    lex_id: u64,
    /// Toneless syllable (`toneless(name)` of every `Some` syllable) -> its `(first_sym_id, toneless_id)` (dense from 0, first-seen order).
    toneless_ids: HashMap<String, (u8, u16)>,
    /// Flat CSR by packed first-symbol key (`pack_firsts`): sorted keys, offsets (`len = first_keys.len() + 1`), and contiguous entries
    /// ordered within each bucket by `(score desc, r asc)` with inline toneless ids so filtered scans stay in L1 cache.
    first_keys: Vec<u64>,
    first_offs: Vec<u32>,
    first_entries: Vec<FirstEntry>,
    /// Flat CSR by exact toneless-id sequence (`TonelessKey`): sorted keys, offsets, and contiguous `(r, score)` ordered by `(score desc, r asc)`.
    /// Used for O(log N) direct lookup whenever a query span has no `Unit::Abbr` and few `(tid, pen)` combinations.
    pub(super) toneless_keys: Vec<TonelessKey>,
    toneless_offs: Vec<u32>,
    toneless_entries: Vec<(u32, f64)>,
}

impl PatternIndex {
    /// Builds the index from `lex`: `syl` and `toneless_ids` from `lex.syl_names()`; flat CSR `by_first` and `by_toneless` from every
    /// reading `r` in `0..lex.n_readings()` with a non-empty `lex.range(r)` (best score `lex.ent(lex.range(r).start).score`) and its
    /// syllable ids `lex.key_of(r)`; skip readings longer than `MAX_PATTERN_LEN` or with a syllable whose `syl` entry is `None`.
    pub fn new(lex: &Lexicon) -> PatternIndex {
        let names = lex.syl_names();
        let mut syl: Vec<Option<(u8, u16)>> = Vec::with_capacity(names.len());
        let mut toneless_ids: HashMap<String, (u8, u16)> = HashMap::new();
        for name in names {
            let entry = name.chars().next().and_then(sym_id).map(|first| {
                let t = toneless(name);
                match toneless_ids.get(t) {
                    Some(&v) => v,
                    None => {
                        let id = u16::try_from(toneless_ids.len()).expect("toneless syllable count fits u16");
                        let v = (first, id);
                        toneless_ids.insert(t.to_string(), v);
                        v
                    }
                }
            });
            syl.push(entry);
        }

        let n_readings = lex.n_readings();
        let mut first_rows: Vec<(u64, FirstEntry)> = Vec::with_capacity(n_readings);
        let mut toneless_rows: Vec<(TonelessKey, u32, f64)> = Vec::with_capacity(n_readings);
        let keys = lex.keys();
        for r in 0..n_readings {
            let range = lex.range(r);
            if range.is_empty() {
                continue;
            }
            let key_ids = keys.key_of(r);
            let len = key_ids.len();
            if len == 0 || len > MAX_PATTERN_LEN {
                continue;
            }
            let mut syms = [0u8; MAX_PATTERN_LEN];
            let mut tids = [0u16; MAX_PATTERN_LEN];
            let mut ok = true;
            for (k, sid) in key_ids.iter().enumerate() {
                match syl.get(sid as usize).copied().flatten() {
                    Some((first, tid)) => {
                        syms[k] = first;
                        tids[k] = tid;
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let score = lex.ent(range.start).score;
            let r32 = r as u32;
            first_rows.push((pack_firsts(&syms[..len]), FirstEntry { r: r32, score, tids }));
            toneless_rows.push((TonelessKey { len: len as u8, ids: tids }, r32, score));
        }

        // Sort by (key asc, score desc, r asc) to preserve exact reading-index order on score ties.
        first_rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.score.partial_cmp(&a.1.score).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.1.r.cmp(&b.1.r))
        });
        let mut first_keys: Vec<u64> = Vec::new();
        let mut first_offs: Vec<u32> = Vec::new();
        let mut first_entries: Vec<FirstEntry> = Vec::with_capacity(first_rows.len());
        for (k, e) in first_rows {
            if first_keys.last().copied() != Some(k) {
                first_keys.push(k);
                first_offs.push(first_entries.len() as u32);
            }
            first_entries.push(e);
        }
        first_offs.push(first_entries.len() as u32);

        toneless_rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.1.cmp(&b.1))
        });
        let mut toneless_keys: Vec<TonelessKey> = Vec::new();
        let mut toneless_offs: Vec<u32> = Vec::new();
        let mut toneless_entries: Vec<(u32, f64)> = Vec::with_capacity(toneless_rows.len());
        for (k, r, sc) in toneless_rows {
            if toneless_keys.last().copied() != Some(k) {
                toneless_keys.push(k);
                toneless_offs.push(toneless_entries.len() as u32);
            }
            toneless_entries.push((r, sc));
        }
        toneless_offs.push(toneless_entries.len() as u32);

        PatternIndex {
            lex_id: lex.id(),
            toneless_ids,
            first_keys,
            first_offs,
            first_entries,
            toneless_keys,
            toneless_offs,
            toneless_entries,
        }
    }

    /// True when this index was built from `lex`.
    #[inline]
    pub(crate) fn matches_lexicon(&self, lex: &Lexicon) -> bool {
        self.lex_id == lex.id()
    }

    #[inline]
    fn first_bucket(&self, key: u64) -> Option<&[FirstEntry]> {
        let i = self.first_keys.binary_search(&key).ok()?;
        let s = self.first_offs[i] as usize;
        let e = self.first_offs[i + 1] as usize;
        Some(&self.first_entries[s..e])
    }

    #[inline]
    fn toneless_bucket(&self, key: &TonelessKey) -> Option<&[(u32, f64)]> {
        let i = self.toneless_keys.binary_search(key).ok()?;
        let s = self.toneless_offs[i] as usize;
        let e = self.toneless_offs[i + 1] as usize;
        Some(&self.toneless_entries[s..e])
    }

    /// True when some lexicon syllable has this toneless form (`"ㄒㄧ"`); the front end uses it to tell a full syllable from an
    /// abbreviation.
    pub fn has_toneless(&self, toneless: &str) -> bool {
        self.toneless_ids.contains_key(toneless)
    }

    /// The readings matching `units` position by position (a reading of exactly `units.len()` syllables; position `k` matches
    /// `Unit::Full(t)` when the syllable's toneless id equals `t`'s id, `Unit::Abbr(set)` when its first symbol is in `set`,
    /// `Unit::AnyOf(members)` when its toneless id is one of the members'), as reading indices, best first, at most `cap`. Empty when
    /// `units` is empty, longer than `MAX_PATTERN_LEN`, a `Full` unit is no known toneless syllable, an `AnyOf` unit has no known member,
    /// or nothing matches. The order is that of `matching_scored`.
    pub fn matching(&self, lex: &Lexicon, units: &[Unit], cap: usize) -> Vec<usize> {
        self.matching_scored(lex, units, cap).into_iter().map(|(r, _)| r).collect()
    }

    /// The first-symbol lookup keys (non-tolerant exact/abbr combinations first, then tolerant alternatives, at most `MAX_KEYS`)
    /// for `units`, or empty when `units` is empty, longer than `MAX_PATTERN_LEN`, or any position has no valid symbol in this index.
    pub(crate) fn pattern_keys(&self, units: &[Unit]) -> Vec<Vec<char>> {
        let Some((_, firsts)) = self.resolve_units(units) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for_each_key_sym(&firsts, |syms| {
            out.push(syms.iter().map(|&s| char::from_u32(BOPO_BASE + s as u32).unwrap()).collect());
        });
        out
    }

    fn resolve_units(&self, units: &[Unit]) -> Option<(Vec<Option<Vec<(u8, u16, f64)>>>, Vec<Vec<(u8, bool)>>)> {
        let n = units.len();
        if n == 0 || n > MAX_PATTERN_LEN {
            return None;
        }
        let mut want: Vec<Option<Vec<(u8, u16, f64)>>> = Vec::with_capacity(n);
        let mut firsts: Vec<Vec<(u8, bool)>> = Vec::with_capacity(n);
        for u in units {
            let (ids, syms) = match u {
                Unit::Full(t) => {
                    let &(first, tid) = self.toneless_ids.get(t.as_str())?;
                    (Some(vec![(first, tid, 0.0)]), vec![(first, true)])
                }
                Unit::Abbr(set) => {
                    let mut syms: Vec<(u8, bool)> = Vec::with_capacity(set.len());
                    for &c in set {
                        if let Some(s) = sym_id(c) {
                            if !syms.iter().any(|&(x, _)| x == s) {
                                syms.push((s, true));
                            }
                        }
                    }
                    (None, syms)
                }
                Unit::AnyOf(members) => {
                    let mut ids: Vec<(u8, u16, f64)> = Vec::with_capacity(members.len());
                    let mut sym_pens = [(0u8, 0.0f64); 37];
                    let mut sym_len = 0usize;
                    let mut base_pen = f64::INFINITY;
                    for (t, pen) in members {
                        let Some(&(first, tid)) = self.toneless_ids.get(t.as_str()) else {
                            continue;
                        };
                        match ids.iter_mut().find(|(_, id, _)| *id == tid) {
                            Some(m) => m.2 = m.2.min(*pen),
                            None => ids.push((first, tid, *pen)),
                        }
                        if *pen < base_pen {
                            base_pen = *pen;
                        }
                        match sym_pens[..sym_len].iter_mut().find(|(s, _)| *s == first) {
                            Some(sp) => sp.1 = sp.1.min(*pen),
                            None => {
                                sym_pens[sym_len] = (first, *pen);
                                sym_len += 1;
                            }
                        }
                    }
                    let syms: Vec<(u8, bool)> = sym_pens[..sym_len].iter().map(|&(s, p)| (s, p <= base_pen)).collect();
                    (Some(ids), syms)
                }
            };
            if syms.is_empty() {
                return None;
            }
            want.push(ids);
            firsts.push(syms);
        }
        Some((want, firsts))
    }

    /// `matching` with each reading's penalty: (reading index, sum of the penalties of the `AnyOf` members its syllables matched; 0
    /// without `AnyOf` units). Ordered by the reading's best score minus its penalty, descending (stable: ties keep the order of the
    /// lookup keys, then of the index), at most `cap`. Returns empty when `lex` is not the lexicon this index was built from.
    pub fn matching_scored(&self, lex: &Lexicon, units: &[Unit], cap: usize) -> Vec<(usize, f64)> {
        if cap == 0 || !self.matches_lexicon(lex) {
            return Vec::new();
        }
        let Some((want, firsts)) = self.resolve_units(units) else {
            return Vec::new();
        };
        let n = units.len();
        let has_abbr = want.iter().any(Option::is_none);
        let constrained = want.iter().any(Option::is_some);
        // (reading, adjusted score, penalty)
        let mut hits: Vec<(usize, f64, f64)> = Vec::new();
        for_each_key_sym(&firsts, |key_syms| {
            // Fast exact path: when no position is an Abbr and the matching (tid, pen) combinations for this key_syms are <= 16,
            // probe `by_toneless` directly instead of scanning the full `by_first` bucket.
            let mut used_toneless = false;
            if !has_abbr {
                let mut counts = [0usize; MAX_PATTERN_LEN];
                let mut prod = 1usize;
                for k in 0..n {
                    let s = key_syms[k];
                    let c = want[k].as_ref().unwrap().iter().filter(|&&(fs, _, _)| fs == s).count();
                    counts[k] = c;
                    prod = prod.saturating_mul(c);
                }
                if prod == 1 {
                    used_toneless = true;
                    let mut ids = [0u16; MAX_PATTERN_LEN];
                    let mut pen = 0.0;
                    for k in 0..n {
                        let s = key_syms[k];
                        let &(_, tid, p) = want[k].as_ref().unwrap().iter().find(|&&(fs, _, _)| fs == s).unwrap();
                        ids[k] = tid;
                        pen += p;
                    }
                    if let Some(bucket) = self.toneless_bucket(&TonelessKey { len: n as u8, ids }) {
                        for &(r, score) in bucket.iter().take(cap) {
                            hits.push((r as usize, score - pen, pen));
                        }
                    }
                } else if prod > 1 && prod <= 16 {
                    used_toneless = true;
                    // Collect matching toneless buckets, order by (base_score desc, r asc) to reproduce exact `by_first`
                    // scan order, then stable-sort by adjusted score desc and truncate to `cap`.
                    let mut per_pos: [Vec<(u16, f64)>; MAX_PATTERN_LEN] = Default::default();
                    for k in 0..n {
                        let s = key_syms[k];
                        per_pos[k] = want[k]
                            .as_ref()
                            .unwrap()
                            .iter()
                            .filter(|&&(fs, _, _)| fs == s)
                            .map(|&(_, tid, p)| (tid, p))
                            .collect();
                    }
                    let mut sub_digit = [0usize; MAX_PATTERN_LEN];
                    // (r, base_score, adj_score, pen)
                    let mut cand: Vec<(u32, f64, f64, f64)> = Vec::new();
                    'sub: loop {
                        let mut ids = [0u16; MAX_PATTERN_LEN];
                        let mut pen = 0.0;
                        for k in 0..n {
                            let (tid, p) = per_pos[k][sub_digit[k]];
                            ids[k] = tid;
                            pen += p;
                        }
                        if let Some(bucket) = self.toneless_bucket(&TonelessKey { len: n as u8, ids }) {
                            for &(r, score) in bucket.iter().take(cap) {
                                cand.push((r, score, score - pen, pen));
                            }
                        }
                        let mut k = n;
                        loop {
                            if k == 0 {
                                break 'sub;
                            }
                            k -= 1;
                            sub_digit[k] += 1;
                            if sub_digit[k] < per_pos[k].len() {
                                break;
                            }
                            sub_digit[k] = 0;
                        }
                    }
                    if !cand.is_empty() {
                        cand.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0))
                        });
                        cand.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
                        cand.truncate(cap);
                        for (r, _, adj, pen) in cand {
                            hits.push((r as usize, adj, pen));
                        }
                    }
                }
            }

            if !used_toneless {
                if let Some(bucket) = self.first_bucket(pack_firsts(&key_syms[..n])) {
                    let mut local: Vec<(usize, f64, f64)> = Vec::new();
                    let mut floor = f64::NEG_INFINITY;
                    for e in bucket {
                        if local.len() >= cap && e.score <= floor {
                            break;
                        }
                        let pen = if constrained {
                            let mut total = 0.0;
                            let mut matched = true;
                            for (k, w) in want.iter().enumerate().take(n) {
                                if let Some(ids) = w {
                                    let got = e.tids[k];
                                    match ids.iter().find(|&&(_, id, _)| id == got) {
                                        Some(&(_, _, p)) => total += p,
                                        None => {
                                            matched = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if !matched {
                                continue;
                            }
                            total
                        } else {
                            0.0
                        };
                        local.push((e.r as usize, e.score - pen, pen));
                        if local.len() >= cap {
                            local.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                            local.truncate(cap);
                            floor = local[cap - 1].1;
                        }
                    }
                    hits.extend(local);
                }
            }
        });
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(cap);
        hits.into_iter().map(|(r, _, pen)| (r, pen)).collect()
    }
}

/// Visits up to `MAX_KEYS` packed first-symbol slices from `firsts` without heap allocation:
/// pass 1 visits every combination whose positions all use a primary (`bool == true`: exact/abbr/least-penalized)
/// symbol in odometer order; pass 2 fills any remaining quota with combinations using at least one tolerant symbol.
fn for_each_key_sym(firsts: &[Vec<(u8, bool)>], mut visit: impl FnMut(&[u8])) {
    let n = firsts.len();
    let mut visited = 0usize;
    let mut prim_syms = [[0u8; 37]; MAX_PATTERN_LEN];
    let mut prim_len = [0usize; MAX_PATTERN_LEN];
    let mut any_secondary = false;
    let mut all_have_prim = true;
    for k in 0..n {
        let mut pl = 0usize;
        for &(s, is_prim) in &firsts[k] {
            if is_prim {
                prim_syms[k][pl] = s;
                pl += 1;
            } else {
                any_secondary = true;
            }
        }
        prim_len[k] = pl;
        if pl == 0 {
            all_have_prim = false;
        }
    }
    // Pass 1: primary (non-tolerant) combinations only.
    if all_have_prim {
        let mut digit = [0usize; MAX_PATTERN_LEN];
        let mut ks = [0u8; MAX_PATTERN_LEN];
        'prim: loop {
            for k in 0..n {
                ks[k] = prim_syms[k][digit[k]];
            }
            visit(&ks[..n]);
            visited += 1;
            if visited == MAX_KEYS {
                return;
            }
            let mut k = n;
            loop {
                if k == 0 {
                    break 'prim;
                }
                k -= 1;
                digit[k] += 1;
                if digit[k] < prim_len[k] {
                    break;
                }
                digit[k] = 0;
            }
        }
    }
    // Pass 2: tolerant combinations (at least one non-primary position) with remaining budget.
    if any_secondary {
        let mut digit = [0usize; MAX_PATTERN_LEN];
        let mut ks = [0u8; MAX_PATTERN_LEN];
        'all: loop {
            if !(0..n).all(|k| firsts[k][digit[k]].1) {
                for k in 0..n {
                    ks[k] = firsts[k][digit[k]].0;
                }
                visit(&ks[..n]);
                visited += 1;
                if visited == MAX_KEYS {
                    return;
                }
            }
            let mut k = n;
            loop {
                if k == 0 {
                    break 'all;
                }
                k -= 1;
                digit[k] += 1;
                if digit[k] < firsts[k].len() {
                    break;
                }
                digit[k] = 0;
            }
        }
    }
}
