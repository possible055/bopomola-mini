//! Data-driven Double Pinyin (`ShuangpinScheme`) representation, built-in Microsoft (0) and
//! GB/T 34947-2017 (1) tables, shared security hygiene envelope, strict format auto-detection,
//! and invariant-enforcing finalizer.
//!
//! R2 (docs/spec/privacy.md): `SchemeError` is a fieldless unit enum and `ShuangpinScheme` holds
//! only compile-time `&'static str` references and fixed-size arrays — zero untrusted metadata
//! strings or user bytes are retained or formatted.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::import::ini::parse_ini;
use super::import::json::parse_json;
use super::import::rime::{is_block_scalar_header, parse_rime, split_yaml_mapping, strip_unquoted_yaml_comment};
use super::pinyin_table::{intern_body, intern_initial_bopo, CANONICAL_SYLLABLES};

/// Maximum raw input size accepted by custom scheme import / validation (64 KiB, checked pre-BOM).
pub const SCHEME_MAX_BYTES: usize = 64 * 1024;
/// Maximum line count for line-oriented scheme formats (Fcitx5 INI and Rime YAML).
pub const SCHEME_MAX_LINES: usize = 2048;
/// Maximum byte length per line (excluding CR/LF) for line-oriented formats (INI and YAML).
pub const SCHEME_MAX_LINE_BYTES: usize = 512;
/// Maximum distinct 2-key pairs (`26` first keys × `27` second keys `'a'..='z'` + `';'`).
pub const MAX_PAIRS: usize = 26 * 27;
/// Maximum distinct toneless Bopomofo bodies mapped to a single 2-key pair.
pub const MAX_BODIES_PER_PAIR: usize = 2;

/// Built-in Microsoft Double Pinyin (`scheme_id = 0`, default).
pub const SCHEME_ID_MICROSOFT: u32 = 0;
/// Built-in GB/T 34947-2017 Double Pinyin (`scheme_id = 1`).
pub const SCHEME_ID_GB: u32 = 1;

static NEXT_SCHEME_GEN: AtomicU64 = AtomicU64::new(1);

/// Fieldless error returned when validating or compiling a Double Pinyin scheme.
/// Never carries user input or untrusted file text (Privacy R2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SchemeError {
    Invalid,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PairBodies {
    len: u8,
    bodies: [&'static str; MAX_BODIES_PER_PAIR],
}

impl PairBodies {
    const EMPTY: Self = Self { len: 0, bodies: ["", ""] };

    #[inline]
    fn as_slice(&self) -> &[&'static str] {
        &self.bodies[..self.len as usize]
    }
}

/// Immutable, validated Double Pinyin scheme table.
/// Holds only `&'static str` references and primitive arrays (no `Debug` impl, no heap strings).
pub struct ShuangpinScheme {
    gen: u64,
    pairs: [[PairBodies; 27]; 26],
    initials: [Option<&'static str>; 26],
    zero_starts: [bool; 26],
}

#[inline]
pub(crate) fn first_key_idx(c: char) -> Option<usize> {
    let lower = c.to_ascii_lowercase();
    if lower.is_ascii_lowercase() {
        Some((lower as u8 - b'a') as usize)
    } else {
        None
    }
}

#[inline]
pub(crate) fn second_key_idx(c: char) -> Option<usize> {
    let lower = c.to_ascii_lowercase();
    if lower.is_ascii_lowercase() {
        Some((lower as u8 - b'a') as usize)
    } else if lower == ';' {
        Some(26)
    } else {
        None
    }
}

#[inline]
pub(crate) fn idx_to_second_key(idx: usize) -> char {
    if idx < 26 {
        (b'a' + idx as u8) as char
    } else {
        ';'
    }
}

/// Shared scalar hygiene gate applied to both raw UTF-8 input (`raw_input = true`) and
/// decoded / unescaped JSON and YAML strings (`raw_input = false`).
pub(crate) fn check_text_hygiene(s: &str, raw_input: bool) -> Result<(), SchemeError> {
    let bytes = s.as_bytes();
    if raw_input {
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'\r' && bytes.get(i + 1) != Some(&b'\n') {
                return Err(SchemeError::Invalid);
            }
        }
    }
    for c in s.chars() {
        let cp = c as u32;
        if raw_input {
            if cp < 0x20 && !matches!(c, '\t' | '\n' | '\r') {
                return Err(SchemeError::Invalid);
            }
        } else if cp < 0x20 {
            return Err(SchemeError::Invalid);
        }
        if cp == 0x7F
            || (0x0080..=0x009F).contains(&cp)
            || (0x2028..=0x2029).contains(&cp)
            || cp == 0x061C
            || cp == 0x180E
            || (0x200B..=0x200F).contains(&cp)
            || (0x202A..=0x202E).contains(&cp)
            || (0x2060..=0x2064).contains(&cp)
            || (0x2066..=0x2069).contains(&cp)
            || cp == 0xFEFF
        {
            return Err(SchemeError::Invalid);
        }
    }
    Ok(())
}

/// Splits a line-oriented text (Fcitx5 INI or Rime YAML) enforcing `SCHEME_MAX_LINES` and
/// `SCHEME_MAX_LINE_BYTES` (excluding CR/LF line endings; trailing newline at EOF is not an extra line).
pub(crate) fn check_line_limits(text: &str) -> Result<Vec<&str>, SchemeError> {
    let mut lines = Vec::new();
    for line in text.lines() {
        if line.len() > SCHEME_MAX_LINE_BYTES {
            return Err(SchemeError::Invalid);
        }
        lines.push(line);
        if lines.len() > SCHEME_MAX_LINES {
            return Err(SchemeError::Invalid);
        }
    }
    Ok(lines)
}

/// Checks whether the first non-empty, non-`#`-comment line is a known Fcitx5 INI section header.
fn is_ini_header(text: &str) -> bool {
    for line in text.lines() {
        let trimmed = line.trim_matches([' ', '\t']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        return matches!(trimmed, "[方案]" | "[零声母标识]" | "[声母]" | "[韵母]" | "[音节]");
    }
    false
}

/// Checks whether a validated line-oriented file contains a top-level `speller:` (or quoted
/// `"speller":` / `'speller':`) key outside block scalars and comments, sharing key parsing
/// with `import::rime`.
fn looks_like_rime_yaml(text: &str) -> bool {
    let mut in_block: Option<usize> = None;
    for line in text.lines() {
        let indent = line.bytes().take_while(|&b| b == b' ').count();
        let trimmed = line.trim_matches([' ', '\t']);
        if let Some(parent_indent) = in_block {
            if trimmed.is_empty() {
                continue;
            }
            if indent > parent_indent {
                continue;
            }
            in_block = None;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "-" || trimmed.starts_with("- ") || trimmed.starts_with("-\t") {
            let item_trimmed = trimmed[1..].trim_start_matches([' ', '\t']);
            if is_block_scalar_header(item_trimmed) {
                in_block = Some(indent);
            }
            continue;
        }
        if let Ok(Some((key, val))) = split_yaml_mapping(trimmed) {
            if !line.starts_with(' ')
                && !line.starts_with('\t')
                && key == "speller"
                && strip_unquoted_yaml_comment(val).is_empty()
            {
                return true;
            }
            if is_block_scalar_header(val) {
                in_block = Some(indent);
            }
        }
    }
    false
}

impl ShuangpinScheme {
    /// Returns the built-in scheme for `scheme_id` (`0` Microsoft Double Pinyin, `1` GB/T 34947-2017).
    pub fn builtin(scheme_id: u32) -> Result<Arc<Self>, SchemeError> {
        match scheme_id {
            SCHEME_ID_MICROSOFT => Ok(Self::builtin_microsoft()),
            SCHEME_ID_GB => Ok(Self::builtin_gb()),
            _ => Err(SchemeError::Invalid),
        }
    }

    /// Cached built-in Microsoft Double Pinyin (`scheme_id = 0`, 414 bodies, 422 pairs).
    pub fn builtin_microsoft() -> Arc<Self> {
        static MS: OnceLock<Arc<ShuangpinScheme>> = OnceLock::new();
        Arc::clone(MS.get_or_init(|| Arc::new(build_microsoft())))
    }

    /// Cached built-in GB/T 34947-2017 Double Pinyin (`scheme_id = 1`, 414 bodies, 412 pairs).
    pub fn builtin_gb() -> Arc<Self> {
        static GB: OnceLock<Arc<ShuangpinScheme>> = OnceLock::new();
        Arc::clone(GB.get_or_init(|| Arc::new(build_gb())))
    }

    /// Auto-detects and validates a custom Double Pinyin scheme from raw bytes (<= 64 KiB).
    /// Supports vChewing Dualpin Config JSON, Shanjie Native JSON (`shanjie.shuangpin.v1`),
    /// Fcitx5 `libime` INI, and Rime `double_pinyin_*.schema.yaml` restricted subset.
    /// Strict exclusive dispatch: never falls back from one format to another on parse failure.
    pub fn from_bytes(data: &[u8]) -> Result<Self, SchemeError> {
        if data.is_empty() || data.len() > SCHEME_MAX_BYTES {
            return Err(SchemeError::Invalid);
        }
        let stripped = data.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(data);
        let text = std::str::from_utf8(stripped).map_err(|_| SchemeError::Invalid)?;
        check_text_hygiene(text, true)?;

        let trimmed_start = text.trim_start_matches([' ', '\t', '\n', '\r']);
        if trimmed_start.is_empty() {
            return Err(SchemeError::Invalid);
        }
        if trimmed_start.starts_with('{') {
            return parse_json(text);
        }
        if is_ini_header(text) {
            return parse_ini(text);
        }
        if looks_like_rime_yaml(text) {
            return parse_rime(text);
        }
        Err(SchemeError::Invalid)
    }

    /// Final invariant gate shared by all built-in and imported schemes.
    pub(crate) fn finalize(
        pair_entries: Vec<((char, char), &'static str)>,
        initial_entries: BTreeMap<char, &'static str>,
        zero_entries: BTreeSet<char>,
    ) -> Result<Self, SchemeError> {
        let mut initials = [None; 26];
        for (k, bopo) in initial_entries {
            let idx = first_key_idx(k).ok_or(SchemeError::Invalid)?;
            if !k.is_ascii_lowercase() {
                return Err(SchemeError::Invalid);
            }
            let interned = intern_initial_bopo(bopo).ok_or(SchemeError::Invalid)?;
            if initials[idx].is_some() {
                return Err(SchemeError::Invalid);
            }
            initials[idx] = Some(interned);
        }

        let mut zero_starts = [false; 26];
        for k in zero_entries {
            let idx = first_key_idx(k).ok_or(SchemeError::Invalid)?;
            if !k.is_ascii_lowercase() {
                return Err(SchemeError::Invalid);
            }
            // Disjointness invariant: I ∩ Z = ∅ (fail-closed).
            if initials[idx].is_some() {
                return Err(SchemeError::Invalid);
            }
            zero_starts[idx] = true;
        }

        let mut pairs = [[PairBodies::EMPTY; 27]; 26];
        let mut distinct_pairs = 0usize;
        for ((k1, k2), raw_body) in pair_entries {
            if !k1.is_ascii_lowercase() || !(k2.is_ascii_lowercase() || k2 == ';') {
                return Err(SchemeError::Invalid);
            }
            let i1 = first_key_idx(k1).ok_or(SchemeError::Invalid)?;
            let i2 = second_key_idx(k2).ok_or(SchemeError::Invalid)?;
            let body = intern_body(raw_body).ok_or(SchemeError::Invalid)?;
            let slot = &mut pairs[i1][i2];
            let cur_len = slot.len as usize;
            if slot.bodies[..cur_len].contains(&body) {
                continue;
            }
            if cur_len >= MAX_BODIES_PER_PAIR {
                return Err(SchemeError::Invalid);
            }
            if cur_len == 0 {
                distinct_pairs += 1;
            }
            slot.bodies[cur_len] = body;
            slot.len = (cur_len + 1) as u8;
        }

        if distinct_pairs == 0 || distinct_pairs > MAX_PAIRS {
            return Err(SchemeError::Invalid);
        }

        // Canonicalize body order within each multi-body pair for deterministic equality across formats.
        for row in &mut pairs {
            for slot in row.iter_mut() {
                if slot.len == 2 && slot.bodies[0] > slot.bodies[1] {
                    slot.bodies.swap(0, 1);
                }
            }
        }

        let gen = NEXT_SCHEME_GEN.fetch_add(1, Ordering::Relaxed);
        Ok(Self { gen, pairs, initials, zero_starts })
    }

    /// Monotonic scheme generation identifier (included in `TonelessCacheTag`).
    #[inline]
    pub fn gen(&self) -> u64 {
        self.gen
    }

    /// Maps a single key to its Mandarin Bopomofo initial glyph (`ㄅ..ㄙ`), or `None` for zero-starts / unused keys.
    #[inline]
    pub fn initial_bopo(&self, c: char) -> Option<&'static str> {
        let idx = first_key_idx(c)?;
        self.initials[idx]
    }

    /// Returns whether `c` is a valid zero-initial first key (`Z`).
    #[inline]
    pub fn is_zero_start(&self, c: char) -> bool {
        first_key_idx(c).is_some_and(|idx| self.zero_starts[idx])
    }

    /// Maps a 2-key pair `(first, second)` to its toneless Bopomofo body(ies).
    #[inline]
    pub fn parse_syllable(&self, first: char, second: char) -> Option<&[&'static str]> {
        let i1 = first_key_idx(first)?;
        let i2 = second_key_idx(second)?;
        let slot = &self.pairs[i1][i2];
        if slot.len == 0 {
            None
        } else {
            Some(slot.as_slice())
        }
    }

    /// Returns whether this scheme accepts `';'` as the second key after `first`.
    #[inline]
    pub fn accepts_semicolon_after(&self, first: char) -> bool {
        self.parse_syllable(first, ';').is_some()
    }

    /// Exact structural equality over `(pairs, initials, zero_starts)`, ignoring `gen`.
    pub fn equivalent_to(&self, other: &Self) -> bool {
        self.initials == other.initials && self.zero_starts == other.zero_starts && self.pairs == other.pairs
    }

    /// Number of active 2-key pairs in this scheme.
    pub fn pair_count(&self) -> usize {
        self.pairs.iter().flat_map(|r| r.iter()).filter(|s| s.len > 0).count()
    }

    /// Maximum distinct bodies mapped to any single pair in this scheme.
    pub fn max_bodies_per_pair(&self) -> usize {
        self.pairs.iter().flat_map(|r| r.iter()).map(|s| s.len as usize).max().unwrap_or(0)
    }

    /// Number of unique canonical Bopomofo bodies covered by this scheme.
    pub fn unique_body_count(&self) -> usize {
        let mut set = BTreeSet::new();
        for row in &self.pairs {
            for slot in row {
                for &b in slot.as_slice() {
                    set.insert(b);
                }
            }
        }
        set.len()
    }

    /// Iterates every active `((k1, k2), bodies)` pair in sorted key order.
    pub fn iter_pairs(&self) -> impl Iterator<Item = ((char, char), &[&'static str])> {
        self.pairs.iter().enumerate().flat_map(|(i1, row)| {
            let k1 = (b'a' + i1 as u8) as char;
            row.iter().enumerate().filter_map(move |(i2, slot)| {
                if slot.len == 0 {
                    None
                } else {
                    Some(((k1, idx_to_second_key(i2)), slot.as_slice()))
                }
            })
        })
    }

    /// Iterates active `(key, initial_bopo)` mappings in sorted key order.
    pub fn iter_initials(&self) -> impl Iterator<Item = (char, &'static str)> + '_ {
        self.initials.iter().enumerate().filter_map(|(i, b)| b.map(|s| ((b'a' + i as u8) as char, s)))
    }

    /// Iterates active zero-start keys in sorted order.
    pub fn iter_zero_starts(&self) -> impl Iterator<Item = char> + '_ {
        self.zero_starts.iter().enumerate().filter_map(|(i, &on)| on.then_some((b'a' + i as u8) as char))
    }
}

fn std_initial_key(py: &str) -> char {
    match py {
        "zh" => 'v',
        "ch" => 'i',
        "sh" => 'u',
        _ => py.as_bytes()[0] as char,
    }
}

fn build_microsoft() -> ShuangpinScheme {
    let mut initials = BTreeMap::new();
    let mut zero_starts = BTreeSet::new();
    zero_starts.insert('o');
    zero_starts.insert('y');
    zero_starts.insert('w');

    let mut pairs = Vec::with_capacity(430);
    for syl in &CANONICAL_SYLLABLES {
        let k1 = if syl.initial.is_empty() {
            'o'
        } else {
            let k = std_initial_key(syl.initial);
            if !syl.is_zero {
                initials.insert(k, syl.initial_bopo);
            }
            k
        };
        let k2 = match syl.final_py {
            "a" => 'a',
            "o" | "uo" => 'o',
            "e" => 'e',
            "i" => 'i',
            "u" => 'u',
            "iu" => 'q',
            "ia" | "ua" => 'w',
            "er" | "uan" | "van" => 'r',
            "ue" => 't',
            "uai" | "v" => 'y',
            "un" | "vn" => 'p',
            "ong" | "iong" => 's',
            "iang" | "uang" => 'd',
            "en" => 'f',
            "eng" => 'g',
            "ang" => 'h',
            "an" => 'j',
            "ao" => 'k',
            "ai" => 'l',
            "ing" => ';',
            "ei" => 'z',
            "ie" => 'x',
            "iao" => 'c',
            "ui" | "ve" => 'v',
            "ou" => 'b',
            "in" => 'n',
            "ian" => 'm',
            _ => unreachable!("all canonical finals are mapped in Microsoft Double Pinyin"),
        };
        for &body in syl.bodies {
            pairs.push(((k1, k2), body));
        }
    }

    // 10 non-colliding üe / ü compatibility aliases (matching upstream Microsoft Double Pinyin):
    // nve/lve on 't', jue/que/xue/yue on 'v', and ju/qu/xu/yu on 'y'.
    for ((k1, k2), body) in [
        (('n', 't'), "ㄋㄩㄝ"),
        (('l', 't'), "ㄌㄩㄝ"),
        (('j', 'v'), "ㄐㄩㄝ"),
        (('q', 'v'), "ㄑㄩㄝ"),
        (('x', 'v'), "ㄒㄩㄝ"),
        (('y', 'v'), "ㄩㄝ"),
        (('j', 'y'), "ㄐㄩ"),
        (('q', 'y'), "ㄑㄩ"),
        (('x', 'y'), "ㄒㄩ"),
        (('y', 'y'), "ㄩ"),
    ] {
        pairs.push(((k1, k2), body));
    }

    ShuangpinScheme::finalize(pairs, initials, zero_starts).expect("built-in Microsoft Double Pinyin is valid")
}

fn build_gb() -> ShuangpinScheme {
    let mut initials = BTreeMap::new();
    let mut zero_starts = BTreeSet::new();
    zero_starts.insert('a');
    zero_starts.insert('y');
    zero_starts.insert('w');

    let mut pairs = Vec::with_capacity(420);
    for syl in &CANONICAL_SYLLABLES {
        let k1 = if syl.initial.is_empty() {
            'a'
        } else {
            let k = std_initial_key(syl.initial);
            if !syl.is_zero {
                initials.insert(k, syl.initial_bopo);
            }
            k
        };
        let k2 = match syl.final_py {
            "a" => 'a',
            "o" | "uo" => 'o',
            "e" => 'e',
            "i" => 'i',
            "u" => 'u',
            "ia" | "ua" => 'q',
            "uan" | "van" => 'w',
            "en" => 'r',
            "ie" => 't',
            "iu" | "uai" => 'y',
            "ou" => 'p',
            "ong" | "iong" => 's',
            "ian" => 'd',
            "an" => 'f',
            "ang" => 'g',
            "eng" => 'h',
            "ing" => 'j',
            "ai" => 'k',
            "er" | "in" => 'l',
            "un" | "vn" => 'z',
            "ue" | "ve" => 'x',
            "ao" => 'c',
            "ui" | "v" => 'v',
            "ei" => 'b',
            "iang" | "uang" => 'n',
            "iao" => 'm',
            _ => unreachable!("all canonical finals are mapped in GB/T 34947-2017"),
        };
        for &body in syl.bodies {
            pairs.push(((k1, k2), body));
        }
    }

    ShuangpinScheme::finalize(pairs, initials, zero_starts).expect("built-in GB/T 34947-2017 is valid")
}
