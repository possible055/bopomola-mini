//! Typing tolerance (docs/spec/pinyin.md §2): which other syllables a typed pinyin piece may stand for, with a log10 penalty each.
//!
//! Two kinds, both turned into `crate::pattern::Unit::AnyOf` by `super::decode`:
//! - Typos of a complete syllable (`typo_variants`): the confusions common among Taiwanese Mandarin speakers, one rule per pair below.
//!   Every complete syllable of the line gets them; the penalty keeps the typed syllable ahead whenever its reading makes sense.
//! - An unfinished last syllable (`completions`): while typing, the input usually ends in a prefix of a syllable (`zhon`, `qi`, `xia`);
//!   it stands for every syllable that starts with it.
//!
//! Every rule and penalty lives here; the penalties are in the decoder's log10 units (`crate::lm`; the zhuyin path's fuzzy-sound penalty
//! `crate::fuzzy::DELTA_SOUND` is 2.5).

/// Penalty of a z/zh, c/ch or s/sh confusion.
pub const DELTA_RETROFLEX: f64 = 2.75;
/// Penalty of an n/l confusion.
pub const DELTA_NL: f64 = 2.0;
/// Penalty of an f/h confusion.
pub const DELTA_FH: f64 = 2.0;
/// Penalty of a missing or extra final g (in/ing, en/eng, an/ang, so ian/iang and uan/uang too).
pub const DELTA_NG: f64 = 1.5;
/// Penalty of reading an unfinished last piece that is no complete syllable as a longer one (`zhon` as `zhong`).
pub const DELTA_PARTIAL: f64 = 0.5;
/// Penalty of reading a last piece that is itself a complete syllable as a longer one (`qi` as `qing`, `ji` as `jian`): much more
/// than `DELTA_PARTIAL`, so complete, correctly typed input keeps its exact reading (`nianji` 年紀, not 年間).
pub const DELTA_EXTEND: f64 = 2.5;
/// Extra penalty (on top of `DELTA_PARTIAL` or `DELTA_EXTEND`) for an unfinished last piece missing its medial u or i (`ha` as `hua…`, `ba` as `bia…`).
pub const DELTA_MEDIAL: f64 = 1.0;

/// Initial confusions: (one spelling, the other, penalty); each applies in both directions.
pub const INITIAL_PAIRS: [(&str, &str, f64); 5] = [
    ("z", "zh", DELTA_RETROFLEX),
    ("c", "ch", DELTA_RETROFLEX),
    ("s", "sh", DELTA_RETROFLEX),
    ("n", "l", DELTA_NL),
    ("f", "h", DELTA_FH),
];

/// Final confusions, as suffixes of the final: (without g, with g, penalty); each applies in both directions.
pub const FINAL_PAIRS: [(&str, &str, f64); 3] =
    [("in", "ing", DELTA_NG), ("en", "eng", DELTA_NG), ("an", "ang", DELTA_NG)];

/// The typo alternatives of the complete pinyin syllable `py` (lowercase, `v` for ü): every combination of at most one initial rule
/// and at most one final rule from `INITIAL_PAIRS` and `FINAL_PAIRS`, except `py` itself, as (spelling, sum of the rules' penalties),
/// lowest penalty first (stable). Spellings that are no pinyin syllable are not filtered here (the caller keeps what the lexicon has).
pub fn typo_variants(py: &str) -> Vec<(String, f64)> {
    let (init, fin) = super::zhuyin::split_initial(py);
    let mut inits: Vec<(&str, f64)> = vec![(init, 0.0)];
    for (a, b, pen) in INITIAL_PAIRS {
        if init == a {
            inits.push((b, pen));
        } else if init == b {
            inits.push((a, pen));
        }
    }
    let mut fins: Vec<(String, f64)> = vec![(fin.to_string(), 0.0)];
    for (a, b, pen) in FINAL_PAIRS {
        if let Some(stem) = fin.strip_suffix(b) {
            fins.push((format!("{stem}{a}"), pen));
        } else if let Some(stem) = fin.strip_suffix(a) {
            fins.push((format!("{stem}{b}"), pen));
        }
    }
    let mut out: Vec<(String, f64)> = Vec::new();
    for (i, ip) in &inits {
        for (f, fp) in &fins {
            let sp = format!("{i}{f}");
            if sp != py && !out.iter().any(|(s, _)| *s == sp) {
                out.push((sp, ip + fp));
            }
        }
    }
    out.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Whether `piece` has a vowel letter (a e i o u v); a piece without one is an abbreviation, never an unfinished syllable.
pub fn has_vowel(piece: &str) -> bool {
    piece.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'v'))
}

/// The syllables of `inventory` (pinyin spellings) an unfinished last piece `prefix` may become, as (spelling, penalty), in
/// `inventory` order within each group: those that start with `prefix` and are longer (`DELTA_PARTIAL`, or `DELTA_EXTEND` when
/// `complete`: `prefix` is itself a complete syllable), then those that start with `prefix` with a medial `u` or `i` inserted after its
/// initial (that plus `DELTA_MEDIAL`; only when the piece's final does not already start with u, i or v). Empty when `prefix` has no
/// vowel letter.
pub fn completions(prefix: &str, inventory: &[String], complete: bool) -> Vec<(String, f64)> {
    if !has_vowel(prefix) {
        return Vec::new();
    }
    let base = if complete { DELTA_EXTEND } else { DELTA_PARTIAL };
    let mut out: Vec<(String, f64)> = inventory
        .iter()
        .filter(|s| s.len() > prefix.len() && s.starts_with(prefix))
        .map(|s| (s.clone(), base))
        .collect();
    let (init, fin) = super::zhuyin::split_initial(prefix);
    if !init.is_empty() && !fin.starts_with(['u', 'i', 'v']) {
        for medial in ["u", "i"] {
            let longer = format!("{init}{medial}{fin}");
            for s in inventory.iter().filter(|s| s.starts_with(&longer)) {
                if !out.iter().any(|(o, _)| o == s) {
                    out.push((s.clone(), base + DELTA_MEDIAL));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spellings(v: &[(String, f64)]) -> Vec<&str> {
        v.iter().map(|(s, _)| s.as_str()).collect()
    }

    #[test]
    fn typo_variants_initials_and_finals() {
        let v = typo_variants("min");
        assert_eq!(v, [("ming".to_string(), DELTA_NG)]);
        let v = typo_variants("zhang");
        assert_eq!(spellings(&v), ["zhan", "zang", "zan"]);
        assert_eq!(v[2].1, DELTA_RETROFLEX + DELTA_NG);
        assert_eq!(spellings(&typo_variants("si")), ["shi"]);
        assert_eq!(spellings(&typo_variants("zhi")), ["zi"]);
        assert_eq!(spellings(&typo_variants("ni")), ["li"]);
        assert_eq!(spellings(&typo_variants("fu")), ["hu"]);
        assert_eq!(spellings(&typo_variants("jian")), ["jiang"]);
        assert_eq!(spellings(&typo_variants("ying")), ["yin"]);
        assert_eq!(spellings(&typo_variants("wen")), ["weng"]);
        // No rule applies.
        assert!(typo_variants("guo").is_empty());
        assert!(typo_variants("a").is_empty());
        // The variants never include the syllable itself and are lowest penalty first.
        for py in ["shang", "lian", "cheng", "fen", "nong"] {
            let v = typo_variants(py);
            assert!(v.iter().all(|(s, _)| s != py), "{py}: {v:?}");
            assert!(v.windows(2).all(|w| w[0].1 <= w[1].1), "{py}: {v:?}");
        }
    }

    #[test]
    fn completions_of_unfinished_syllables() {
        let inv = super::super::zhuyin::syllables();
        let zhon = completions("zhon", &inv, false);
        // (The raw inventory over-accepts, e.g. `zhiong` through a missing medial; the decoder keeps only syllables the lexicon has.)
        assert_eq!(zhon[0], ("zhong".to_string(), DELTA_PARTIAL));
        // `qi` is a complete syllable: its longer syllables cost `DELTA_EXTEND`.
        let qi = completions("qi", &inv, true);
        for s in ["qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu"] {
            assert!(qi.iter().any(|(x, p)| x == s && *p == DELTA_EXTEND), "{s} not in {qi:?}");
        }
        assert!(!qi.iter().any(|(x, _)| x == "qi"));
        // A missing medial: `ha` may be `hua…` (喜歡 while typing `xihuan`).
        let ha = completions("ha", &inv, true);
        assert!(ha.iter().any(|(x, p)| x == "hai" && *p == DELTA_EXTEND));
        assert!(ha.iter().any(|(x, p)| x == "huan" && *p == DELTA_EXTEND + DELTA_MEDIAL));
        let bia = completions("bia", &inv, false);
        assert!(bia.iter().any(|(x, p)| x == "bian" && *p == DELTA_PARTIAL));
        // No medial is inserted when the final already starts with one, nor for a syllable without an initial.
        assert!(completions("xu", &inv, true).iter().all(|(x, _)| x.starts_with("xu")));
        assert!(completions("a", &inv, true).iter().all(|(x, _)| x.starts_with('a')));
        // No vowel: an abbreviation, not an unfinished syllable.
        assert!(completions("zh", &inv, false).is_empty());
        assert!(completions("x", &inv, false).is_empty());
        // A complete syllable nothing extends.
        assert!(completions("zhuang", &inv, true).is_empty());
    }
}
