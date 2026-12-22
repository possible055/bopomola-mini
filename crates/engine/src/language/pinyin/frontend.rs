//! A pinyin line in, candidates out, through an engine's own lexicon and models (`Engine::decode_pattern`, `pattern_words`,
//! `rerank_pattern`). Adapted from `alstonhsiao/BopoMola-pinyin` by Alston Hsiao (Apache-2.0).
use super::abbr::abbr_symbols;
use super::segment::{MAX_SYLLABLE, segmentations_tail};
use super::tolerant::{completions, typo_variants};
use super::zhuyin::{syllables, to_zhuyin};
use crate::language::pattern::{PatternIndex, PatternWord, Unit};
use std::cell::RefCell;
use std::collections::HashMap;

/// Segmentations tried per line.
pub const SEGMENTATIONS: usize = 8;
/// Segmentations generated before they are ranked and cut to `SEGMENTATIONS`.
pub const SEGMENTATIONS_RANKED: usize = 64;

/// One candidate decoded from a segmentation of the input, with word segmentation and learned-boost flag
/// for pinyin-mode learning (`engine/pinyin_mode.rs`). Holds input text: no `Debug`.
pub(crate) struct DecodedPath {
    pub score: f64,
    pub text: String,
    /// Words of the path, each carrying its winning toned Bopomofo lexicon reading.
    pub words: Vec<PatternWord>,
    /// Byte spans `(start, end)` in `normalize(line)` for each piece.
    pub byte_spans: Vec<(usize, usize)>,
    pub boosted: bool,
}

/// A lexicon word for the start of the input together with its winning toned Bopomofo lexicon reading.
/// Holds input text: no `Debug`.
#[derive(Clone)]
pub(crate) struct PrefixWordReading {
    pub word: String,
    pub letters: usize,
    pub reading: Vec<String>,
}

/// Byte spans `(start, end)` of each piece in `norm` (walking `norm`, skipping `'` and whitespace before each piece).
pub(crate) fn piece_byte_spans(norm: &str, pieces: &[String]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut pos = 0usize;
    for piece in pieces {
        let rest = norm[pos..].trim_start_matches(|c: char| c == '\'' || c.is_whitespace());
        let start = norm.len() - rest.len();
        let end = start + piece.len();
        out.push((start, end));
        pos = end;
    }
    out
}

/// The pinyin front end's settings and the syllable inventory of one lexicon. Holds no engine: every call takes the engine to decode with,
/// so the engine may own its front end (pinyin mode) or the front end may sit next to an engine (the `pinyin` crate's `Decoder`).
pub struct Frontend {
    /// N-best paths decoded per segmentation (`Engine::decode_pattern`).
    pub k: usize,
    /// Move the small model's choice to the front (`Engine::rerank_pattern`; nothing happens where the engine makes no rerank jobs).
    pub rerank: bool,
    /// Read every complete syllable through its typo alternatives too (`tolerant::typo_variants`). On by default.
    pub fuzzy: bool,
    /// Let the last piece of the line be an unfinished syllable (`tolerant::completions`). On by default.
    pub partial: bool,
    /// Every pinyin spelling with a lexicon syllable (`zhuyin::syllables` filtered by the pattern index), for `completions`.
    inventory: Vec<String>,
    /// Persistent cache of `(piece_len, piece_bytes, fuzzy, tail) -> unit_of(...)` across keystrokes for this index.
    unit_cache: RefCell<HashMap<(u8, [u8; MAX_SYLLABLE], bool, bool), Option<(Unit, Kind)>>>,
}

/// What a piece of a segmentation was read as, for ranking segmentations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A complete syllable (possibly with typo alternatives, or, last in the line, longer syllables it starts).
    Full,
    /// An unfinished last syllable that is no complete one.
    Partial,
    /// An initial-only abbreviation.
    Abbr,
}

/// The unit for one piece: a complete syllable (`Unit::Full`, or `Unit::AnyOf` with its typo alternatives when `fuzzy`, plus with
/// `tail` the syllables it starts, `completions`), an unfinished last syllable (`tail` only: `Unit::AnyOf` of its completions), or an
/// abbreviation (`Unit::Abbr`). Members are toneless Bopomofo the index knows, each once at its lowest penalty, the typed syllable first.
/// `None` when the piece is none of these.
fn unit_of(index: &PatternIndex, inventory: &[String], piece: &str, fuzzy: bool, tail: bool) -> Option<(Unit, Kind)> {
    let add = |members: &mut Vec<(String, f64)>, py: &str, pen: f64| {
        if let Some(z) = to_zhuyin(py).filter(|z| index.has_toneless(z)) {
            match members.iter_mut().find(|(m, _)| *m == z) {
                Some(m) => m.1 = m.1.min(pen),
                None => members.push((z, pen)),
            }
        }
    };
    let mut members: Vec<(String, f64)> = Vec::new();
    add(&mut members, piece, 0.0);
    let exact = !members.is_empty();
    if exact && fuzzy {
        for (py, pen) in typo_variants(piece) {
            add(&mut members, &py, pen);
        }
    }
    if tail {
        for (py, pen) in completions(piece, inventory, exact) {
            add(&mut members, &py, pen);
        }
    }
    match (members.len(), exact) {
        (0, _) => abbr_symbols(piece).map(|set| (Unit::Abbr(set), Kind::Abbr)),
        (1, true) => Some((Unit::Full(members.remove(0).0), Kind::Full)),
        (_, true) => Some((Unit::AnyOf(members), Kind::Full)),
        (_, false) => Some((Unit::AnyOf(members), Kind::Partial)),
    }
}

/// Trim, lowercase, `ü` -> `v`, keep only a-z, `'` and whitespace.
pub fn normalize(line: &str) -> String {
    let line = line.trim().to_lowercase().replace('ü', "v");
    line.chars().filter(|c| c.is_ascii_lowercase() || *c == '\'' || c.is_whitespace()).collect()
}

impl Frontend {
    /// A front end for the lexicon `index` was built from: the inventory is every `zhuyin::syllables` spelling whose toneless Bopomofo
    /// the index has. `fuzzy` and `partial` start on.
    pub fn new(index: &PatternIndex, k: usize, rerank: bool) -> Frontend {
        let inventory =
            syllables().into_iter().filter(|py| to_zhuyin(py).is_some_and(|z| index.has_toneless(&z))).collect();
        Frontend { k, rerank, fuzzy: true, partial: true, inventory, unit_cache: RefCell::new(HashMap::new()) }
    }

    fn read_unit(&self, index: &PatternIndex, p: &str, tail: bool) -> Option<(Unit, Kind)> {
        const UNIT_CACHE_CAP: usize = 4096;
        let bytes = p.as_bytes();
        if bytes.len() > MAX_SYLLABLE {
            return None;
        }
        let mut buf = [0u8; MAX_SYLLABLE];
        buf[..bytes.len()].copy_from_slice(bytes);
        let key = (bytes.len() as u8, buf, self.fuzzy, tail);
        if let Some(hit) = self.unit_cache.borrow().get(&key) {
            return hit.clone();
        }
        let got = unit_of(index, &self.inventory, p, self.fuzzy, tail);
        let mut cache = self.unit_cache.borrow_mut();
        if cache.len() >= UNIT_CACHE_CAP {
            cache.retain(|_, v| v.is_some());
            if cache.len() >= UNIT_CACHE_CAP {
                cache.clear();
            }
        }
        cache.insert(key, got.clone());
        got
    }

    /// True when `piece` is accepted as a complete syllable or abbreviation (`tail == false`), not an unfinished tail only.
    pub(crate) fn is_finished_piece(&self, index: &PatternIndex, piece: &str) -> bool {
        self.read_unit(index, piece, false).is_some()
    }

    /// True when `piece` is accepted as an unfinished trailing piece (`tail == true`).
    pub(crate) fn is_tail_piece(&self, index: &PatternIndex, piece: &str) -> bool {
        self.partial && self.read_unit(index, piece, true).is_some()
    }

    /// The segmentations of an already-normalized `norm` line, as (pieces, units), best first, at most `SEGMENTATIONS`.
    pub(crate) fn ranked_norm(&self, index: &PatternIndex, norm: &str) -> Vec<(Vec<String>, Vec<Unit>)> {
        let partial = self.partial;
        let is_piece = |p: &str| self.read_unit(index, p, false).is_some();
        let is_tail = |p: &str| partial && self.read_unit(index, p, true).is_some();
        let mut ranked: Vec<((usize, usize, usize), Vec<String>, Vec<Unit>)> =
            segmentations_tail(norm, &is_piece, &is_tail, SEGMENTATIONS_RANKED)
                .into_iter()
                .map(|seg| {
                    let n = seg.len();
                    let read_all: Vec<(Unit, Kind)> = seg
                        .iter()
                        .enumerate()
                        .map(|(i, p)| {
                            self.read_unit(index, p, partial && i + 1 == n).expect("the segmenter accepted this piece")
                        })
                        .collect();
                    let abbrs = read_all.iter().filter(|(_, k)| *k == Kind::Abbr).count();
                    let partials = read_all.iter().filter(|(_, k)| *k == Kind::Partial).count();
                    let units = read_all.into_iter().map(|(u, _)| u).collect();
                    ((n, abbrs, partials), seg, units)
                })
                .collect();
        ranked.sort_by_key(|(rank, _, _)| *rank);
        // Never pad the beam budget with extra-abbreviation splits (`abbrs > best_abbrs`) or
        // long-sentence combinatorial vowel splits (`ji+a`, `mi+an`, `ha+o`). Same-length
        // ambiguities (`fangan` -> `fang'an` vs `fan'gan`) always have `n == best_n`; short inputs
        // (`best_n <= 4`) also keep `n == best_n + 1` (e.g. `xian` vs `xi'an`).
        if let Some(&((best_n, best_abbrs, _), _, _)) = ranked.first() {
            let max_n = if best_n > 4 { best_n } else { best_n + 1 };
            ranked.retain(|&((n, abbrs, _), _, _)| abbrs <= best_abbrs && n <= max_n);
        }
        let seg_cap = if ranked.first().is_some_and(|&((n, _, _), _, _)| n >= 7) { 2 } else { SEGMENTATIONS };
        ranked.truncate(seg_cap);
        ranked.into_iter().map(|(_, pieces, units)| (pieces, units)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tolerant::{DELTA_EXTEND, DELTA_NG, DELTA_PARTIAL};
    use super::*;
    use std::path::Path;
    use std::sync::OnceLock;

    fn index() -> &'static (PatternIndex, Vec<String>) {
        static I: OnceLock<(PatternIndex, Vec<String>)> = OnceLock::new();
        I.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon");
            let lex = crate::assets::load_lexicon(&dir).expect("lexicon");
            let index = PatternIndex::new(&lex);
            let inventory = Frontend::new(&index, 1, false).inventory;
            (index, inventory)
        })
    }

    fn unit(piece: &str, fuzzy: bool, tail: bool) -> Option<(Unit, Kind)> {
        let (index, inventory) = index();
        unit_of(index, inventory, piece, fuzzy, tail)
    }

    #[test]
    fn complete_syllables_and_typos() {
        assert_eq!(unit("min", false, false), Some((Unit::Full("ㄇㄧㄣ".into()), Kind::Full)));
        assert_eq!(
            unit("min", true, false),
            Some((Unit::AnyOf(vec![("ㄇㄧㄣ".into(), 0.0), ("ㄇㄧㄥ".into(), DELTA_NG)]), Kind::Full))
        );
        // No rule applies: still a plain `Full`.
        assert_eq!(unit("guo", true, false), Some((Unit::Full("ㄍㄨㄛ".into()), Kind::Full)));
        // Abbreviations are never fuzzy or unfinished.
        assert_eq!(unit("x", true, true), Some((Unit::Abbr(vec!['ㄒ']), Kind::Abbr)));
        assert_eq!(unit("zh", true, true), Some((Unit::Abbr(vec!['ㄓ']), Kind::Abbr)));
    }

    #[test]
    fn unfinished_last_syllable() {
        // Only the last piece may be unfinished.
        assert_eq!(unit("zhon", true, false), None);
        assert_eq!(
            unit("zhon", true, true),
            Some((Unit::AnyOf(vec![("ㄓㄨㄥ".into(), DELTA_PARTIAL)]), Kind::Partial))
        );
        // A complete syllable that starts longer ones: itself first at no penalty, then its completions.
        let Some((Unit::AnyOf(m), Kind::Full)) = unit("qi", false, true) else { panic!("qi as the last piece") };
        assert_eq!(m[0], ("ㄑㄧ".to_string(), 0.0));
        assert!(m.contains(&("ㄑㄧㄥ".to_string(), DELTA_EXTEND)) && m.contains(&("ㄑㄧㄢ".to_string(), DELTA_EXTEND)));
        // `min` is both a typo of `ming` and its prefix: the smaller penalty wins.
        let Some((Unit::AnyOf(m), _)) = unit("min", true, true) else { panic!("min as the last piece") };
        assert!(m.contains(&("ㄇㄧㄥ".to_string(), DELTA_NG.min(DELTA_EXTEND))));
        assert_eq!(m.iter().filter(|(z, _)| z == "ㄇㄧㄥ").count(), 1);
    }

    #[test]
    fn unit_cache_stays_bounded_on_invalid_substrings() {
        let (idx, _) = index();
        let front = Frontend::new(idx, 8, false);
        // Feed > 4,500 distinct invalid 4-letter substrings across repeated lookups.
        let mut count = 0usize;
        'outer: for a in b'q'..=b'z' {
            for b in b'q'..=b'z' {
                for c in b'q'..=b'z' {
                    for d in b'q'..=b'z' {
                        let s = [a, b, c, d];
                        let p = std::str::from_utf8(&s).unwrap();
                        assert!(front.read_unit(idx, p, false).is_none());
                        count += 1;
                        if count >= 4600 {
                            break 'outer;
                        }
                    }
                }
            }
        }
        assert!(
            front.unit_cache.borrow().len() <= 4096,
            "unit_cache grew unbounded: {}",
            front.unit_cache.borrow().len()
        );
    }
}
