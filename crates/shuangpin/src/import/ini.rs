//! Clean-room Apache-2.0 parser for Fcitx5 `libime` Double Pinyin `.ini` / `sp.dat` files.
//!
//! Line-oriented, zero regex, zero nesting, strict fail-closed:
//! - Enforces `SCHEME_MAX_LINES` (2048) and `SCHEME_MAX_LINE_BYTES` (512).
//! - `#` comments are recognized only at the start of a line (after optional spaces/tabs).
//! - Rejects lines before a section header, unknown sections, duplicate sections, lines without `=`,
//!   duplicate LHS keys within a section, and multiple directives in `[零声母标识]`.
//! - `[零声母标识]` checks case-sensitive `=O*`, `=OO`, `=O` before accepting a single lowercase
//!   ASCII fixed carrier key (`=o`, `=a`, etc.).

use std::collections::{BTreeMap, BTreeSet};

use crate::pinyin_table::{
    is_valid_final, lookup_pinyin_syllable, normalize_pinyin_token, pinyin_initial_to_bopo, CANONICAL_SYLLABLES,
    MANDARIN_INITIALS,
};
use crate::scheme::{check_line_limits, SchemeError, ShuangpinScheme};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    SchemeMeta,
    ZeroInitial,
    Initials,
    Finals,
    Syllables,
}

#[derive(Clone, Copy)]
enum IniZeroMode {
    /// `=O*`: both fixed `'o'` prefix (`o + final_key`) and direct (`1-char doubled`, `2-char verbatim`, `3-char first + final_key`).
    OStar,
    /// `=OO`: direct only (`1-char doubled`, `2-char verbatim`, `3-char first + final_key`).
    DoubleO,
    /// `=O`: fixed `'o'` prefix (`o + final_key`).
    SingleO,
    /// `=o`, `=a`, etc. (lowercase single ASCII letter): fixed carrier key.
    Fixed(char),
}

fn parse_ini_first_key(raw: &str) -> Result<char, SchemeError> {
    let mut it = raw.chars();
    let c = it.next().ok_or(SchemeError::Invalid)?;
    if it.next().is_some() || !c.is_ascii_alphabetic() {
        return Err(SchemeError::Invalid);
    }
    Ok(c.to_ascii_lowercase())
}

fn parse_ini_second_key(raw: &str) -> Result<char, SchemeError> {
    let mut it = raw.chars();
    let c = it.next().ok_or(SchemeError::Invalid)?;
    if it.next().is_some() {
        return Err(SchemeError::Invalid);
    }
    let lower = c.to_ascii_lowercase();
    if lower.is_ascii_lowercase() || lower == ';' {
        Ok(lower)
    } else {
        Err(SchemeError::Invalid)
    }
}

fn parse_ini_pair(raw: &str) -> Result<(char, char), SchemeError> {
    let mut it = raw.chars();
    let c1 = it.next().ok_or(SchemeError::Invalid)?;
    let c2 = it.next().ok_or(SchemeError::Invalid)?;
    if it.next().is_some() {
        return Err(SchemeError::Invalid);
    }
    let k1 = c1.to_ascii_lowercase();
    let k2 = c2.to_ascii_lowercase();
    if !k1.is_ascii_lowercase() || !(k2.is_ascii_lowercase() || k2 == ';') {
        return Err(SchemeError::Invalid);
    }
    Ok((k1, k2))
}

pub(crate) fn parse_ini(text: &str) -> Result<ShuangpinScheme, SchemeError> {
    let lines = check_line_limits(text)?;

    let mut seen_sections: BTreeSet<Section> = BTreeSet::new();
    let mut cur_section: Option<Section> = None;

    let mut meta_keys: BTreeSet<String> = BTreeSet::new();
    let mut zero_mode: Option<IniZeroMode> = None;
    let mut py_init_to_key: BTreeMap<String, char> = BTreeMap::new();
    let mut key_to_bopo: BTreeMap<char, &'static str> = BTreeMap::new();
    let mut zero_starts: BTreeSet<char> = BTreeSet::new();
    let mut fin_to_key: BTreeMap<String, char> = BTreeMap::new();
    let mut syl_overrides: BTreeMap<&'static str, Vec<(char, char)>> = BTreeMap::new();

    for line in lines {
        let trimmed = line.trim_matches(|c| c == ' ' || c == '\t');
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let sec = match trimmed {
                "[方案]" => Section::SchemeMeta,
                "[零声母标识]" => Section::ZeroInitial,
                "[声母]" => Section::Initials,
                "[韵母]" => Section::Finals,
                "[音节]" => Section::Syllables,
                _ => return Err(SchemeError::Invalid),
            };
            if !seen_sections.insert(sec) {
                return Err(SchemeError::Invalid); // duplicate section
            }
            cur_section = Some(sec);
            continue;
        }

        let Some(sec) = cur_section else {
            return Err(SchemeError::Invalid); // content before any section header
        };
        let Some((lhs_raw, rhs_raw)) = trimmed.split_once('=') else {
            return Err(SchemeError::Invalid); // missing '='
        };
        let lhs = lhs_raw.trim_matches(|c| c == ' ' || c == '\t');
        let rhs = rhs_raw.trim_matches(|c| c == ' ' || c == '\t');

        match sec {
            Section::SchemeMeta => {
                if lhs.is_empty() || !meta_keys.insert(lhs.to_string()) {
                    return Err(SchemeError::Invalid);
                }
                // Metadata value verified by raw text hygiene and discarded.
            }
            Section::ZeroInitial => {
                if !lhs.is_empty() || zero_mode.is_some() {
                    return Err(SchemeError::Invalid);
                }
                let mode = if rhs == "O*" {
                    IniZeroMode::OStar
                } else if rhs == "OO" {
                    IniZeroMode::DoubleO
                } else if rhs == "O" {
                    IniZeroMode::SingleO
                } else {
                    let mut it = rhs.chars();
                    let c = it.next().ok_or(SchemeError::Invalid)?;
                    if it.next().is_some() || !c.is_ascii_lowercase() {
                        return Err(SchemeError::Invalid);
                    }
                    IniZeroMode::Fixed(c)
                };
                zero_mode = Some(mode);
            }
            Section::Initials => {
                let py = normalize_pinyin_token(lhs).ok_or(SchemeError::Invalid)?;
                let key = parse_ini_first_key(rhs)?;
                if py_init_to_key.insert(py.clone(), key).is_some() {
                    return Err(SchemeError::Invalid); // duplicate LHS
                }
                if py == "y" || py == "w" {
                    zero_starts.insert(key);
                } else if let Some(bopo) = pinyin_initial_to_bopo(&py) {
                    if let Some(prev) = key_to_bopo.insert(key, bopo) {
                        if prev != bopo {
                            return Err(SchemeError::Invalid);
                        }
                    }
                } else {
                    return Err(SchemeError::Invalid);
                }
            }
            Section::Finals => {
                let fin = normalize_pinyin_token(lhs).ok_or(SchemeError::Invalid)?;
                if !is_valid_final(&fin) {
                    return Err(SchemeError::Invalid);
                }
                let key = parse_ini_second_key(rhs)?;
                if fin_to_key.insert(fin, key).is_some() {
                    return Err(SchemeError::Invalid); // duplicate LHS
                }
            }
            Section::Syllables => {
                let syl = lookup_pinyin_syllable(lhs).ok_or(SchemeError::Invalid)?;
                let mut pairs_for_syl = Vec::new();
                for part in rhs.split(',') {
                    let p = parse_ini_pair(part.trim_matches(|c| c == ' ' || c == '\t'))?;
                    if pairs_for_syl.contains(&p) || pairs_for_syl.len() >= 2 {
                        return Err(SchemeError::Invalid);
                    }
                    pairs_for_syl.push(p);
                }
                if pairs_for_syl.is_empty() {
                    return Err(SchemeError::Invalid);
                }
                if syl_overrides.insert(syl.pinyin, pairs_for_syl.clone()).is_some() {
                    return Err(SchemeError::Invalid); // duplicate LHS
                }
                if syl.is_zero {
                    for (k1, _) in pairs_for_syl {
                        zero_starts.insert(k1);
                    }
                }
            }
        }
    }

    // If `[零声母标识]` section was explicitly present, it must contain its directive line.
    if seen_sections.contains(&Section::ZeroInitial) && zero_mode.is_none() {
        return Err(SchemeError::Invalid);
    }

    // Default omitted single-letter consonant initials (b..s), y/w, and single-letter finals (a, o, e, i, u).
    for &(py, bopo) in &MANDARIN_INITIALS {
        if py.len() == 1 && !py_init_to_key.contains_key(py) {
            let key = py.as_bytes()[0] as char;
            py_init_to_key.insert(py.to_string(), key);
            if let Some(prev) = key_to_bopo.insert(key, bopo) {
                if prev != bopo {
                    return Err(SchemeError::Invalid);
                }
            }
        }
    }
    for yw in ["y", "w"] {
        if !py_init_to_key.contains_key(yw) {
            let key = yw.as_bytes()[0] as char;
            py_init_to_key.insert(yw.to_string(), key);
            zero_starts.insert(key);
        }
    }
    for single_fin in ["a", "o", "e", "i", "u"] {
        fin_to_key.entry(single_fin.to_string()).or_insert(single_fin.as_bytes()[0] as char);
    }

    let lookup_final = |fin: &str| -> Option<char> {
        if let Some(&k) = fin_to_key.get(fin) {
            return Some(k);
        }
        match fin {
            "ue" => fin_to_key.get("ve").copied(),
            "ve" => fin_to_key.get("ue").copied(),
            "van" => fin_to_key.get("uan").copied(),
            "uan" => fin_to_key.get("van").copied(),
            "vn" => fin_to_key.get("un").copied(),
            "un" => fin_to_key.get("vn").copied(),
            "iong" => fin_to_key.get("ong").copied(),
            "ong" => fin_to_key.get("iong").copied(),
            _ => None,
        }
    };

    let mut pairs = Vec::with_capacity(430);
    for syl in &CANONICAL_SYLLABLES {
        if let Some(ov_list) = syl_overrides.get(syl.pinyin) {
            for &pair in ov_list {
                for &body in syl.bodies {
                    pairs.push((pair, body));
                }
            }
        }
        let push_pair = |pairs: &mut Vec<((char, char), &'static str)>, pair: (char, char)| {
            for &body in syl.bodies {
                pairs.push((pair, body));
            }
        };
        if syl.initial.is_empty() {
            let direct_pair =
                |pinyin: &str, final_py: &str, zero_starts: &mut BTreeSet<char>| -> Option<(char, char)> {
                    let b = pinyin.as_bytes();
                    let k1 = b[0] as char;
                    zero_starts.insert(k1);
                    match b.len() {
                        1 => Some((k1, k1)),
                        2 => Some((k1, b[1] as char)),
                        _ => lookup_final(final_py).map(|k2| (k1, k2)),
                    }
                };
            match zero_mode {
                Some(IniZeroMode::Fixed(fk)) => {
                    zero_starts.insert(fk);
                    if let Some(k2) = lookup_final(syl.final_py) {
                        push_pair(&mut pairs, (fk, k2));
                    }
                }
                Some(IniZeroMode::SingleO) => {
                    zero_starts.insert('o');
                    if let Some(k2) = lookup_final(syl.final_py) {
                        push_pair(&mut pairs, ('o', k2));
                    }
                }
                Some(IniZeroMode::DoubleO) => {
                    if let Some(pair) = direct_pair(syl.pinyin, syl.final_py, &mut zero_starts) {
                        push_pair(&mut pairs, pair);
                    }
                }
                Some(IniZeroMode::OStar) => {
                    zero_starts.insert('o');
                    if let Some(k2) = lookup_final(syl.final_py) {
                        push_pair(&mut pairs, ('o', k2));
                    }
                    if let Some(pair) = direct_pair(syl.pinyin, syl.final_py, &mut zero_starts) {
                        push_pair(&mut pairs, pair);
                    }
                }
                None => {}
            }
        } else if let (Some(k1), Some(k2)) = (py_init_to_key.get(syl.initial).copied(), lookup_final(syl.final_py)) {
            push_pair(&mut pairs, (k1, k2));
        }
    }

    ShuangpinScheme::finalize(pairs, key_to_bopo, zero_starts)
}
