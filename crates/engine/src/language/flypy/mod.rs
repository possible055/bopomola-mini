//! Data-driven Double Pinyin (`Layout::Flypy`, C ABI `layout = 2`) phonology engine,
//! built-in Microsoft Double Pinyin (`0`) and GB/T 34947-2017 (`1`) schemes, clean-room
//! multi-format custom scheme import, greedy 2-key segmentation, scheme-independent
//! `TonelessIndex`, and per-engine `FirstKeyBodies`.
//!
//! R2 (docs/spec/privacy.md): `FlySeg`, `FlypyDecodedSlice`, `FlypyCompletion`, and
//! `ShuangpinScheme` never derive `Debug` or format user keystrokes into errors/logs.

pub use bopomola_shuangpin::{
    pinyin_table, SchemeError, ShuangpinScheme, MAX_BODIES_PER_PAIR, MAX_PAIRS, SCHEME_ID_GB, SCHEME_ID_MICROSOFT,
    SCHEME_MAX_BYTES, SCHEME_MAX_LINES, SCHEME_MAX_LINE_BYTES,
};

/// Maximum body-ID combinations expanded in any single `TonelessIndex` span / trailing / fuzzy loop.
pub const MAX_COMBOS: usize = 256;

/// Mandarin Bopomofo tone marks stripped to obtain a toneless syllable body.
const TONE_MARKS: [char; 4] = ['ˊ', 'ˇ', 'ˋ', '˙'];

/// Strips Mandarin tone marks from a lexicon syllable (e.g. `"ㄏㄠˇ"` -> `"ㄏㄠ"`).
#[inline]
pub fn strip_tone(syl: &str) -> &str {
    syl.trim_matches(TONE_MARKS)
}

/// One parsed element of an unconfirmed Double Pinyin buffer.
/// R2: holds user keystrokes, so never derives `Debug`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FlySeg {
    /// Complete 2-key Double Pinyin syllable, e.g. `ni` -> `["ㄋㄧ"]` or `oe` -> `["ㄜ", "ㄝ"]`.
    Full { first: char, second: char, bodies: [&'static str; MAX_BODIES_PER_PAIR], body_len: u8 },
    /// Trailing single consonant key waiting for its final (`n` -> `"ㄋ"`).
    Initial { key: char, initial: &'static str },
    /// Trailing single zero-initial key (e.g. `o`, `y`, `w` in Microsoft; `a`, `y`, `w` in GB/T) waiting for its second key.
    ZeroStart { key: char },
    /// Invalid pair or trailing key that does not form a valid syllable under the active scheme.
    Raw { first: char, second: Option<char> },
}

impl FlySeg {
    /// Number of ASCII keys consumed by this segment (1 or 2).
    #[inline]
    pub fn len_keys(&self) -> usize {
        match self {
            Self::Full { .. } | Self::Raw { second: Some(_), .. } => 2,
            Self::Initial { .. } | Self::ZeroStart { .. } | Self::Raw { second: None, .. } => 1,
        }
    }

    #[inline]
    pub fn first_key(&self) -> char {
        match *self {
            Self::Full { first, .. } | Self::Raw { first, .. } => first,
            Self::Initial { key, .. } | Self::ZeroStart { key } => key,
        }
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full { .. })
    }

    #[inline]
    pub fn bodies(&self) -> &[&'static str] {
        match self {
            Self::Full { bodies, body_len, .. } => &bodies[..*body_len as usize],
            _ => &[],
        }
    }

    pub fn push_raw_to(&self, out: &mut String) {
        match *self {
            Self::Full { first, second, .. } => {
                out.push(first);
                out.push(second);
            }
            Self::Initial { key, .. } | Self::ZeroStart { key } => out.push(key),
            Self::Raw { first, second } => {
                out.push(first);
                if let Some(s) = second {
                    out.push(s);
                }
            }
        }
    }
}

/// Greedy left-to-right 2-key Double Pinyin segmentation using `scheme`.
pub fn segment_with(scheme: &ShuangpinScheme, buf: &str) -> Vec<FlySeg> {
    let chars: Vec<char> = buf.chars().map(|c| c.to_ascii_lowercase()).collect();
    let mut out = Vec::with_capacity(chars.len().div_ceil(2));
    let mut i = 0;
    while i < chars.len() {
        let a = chars[i];
        if i + 1 < chars.len() {
            let b = chars[i + 1];
            if let Some(slice) = scheme.parse_syllable(a, b) {
                let mut bodies = ["", ""];
                let len = slice.len().min(MAX_BODIES_PER_PAIR);
                bodies[..len].copy_from_slice(&slice[..len]);
                out.push(FlySeg::Full { first: a, second: b, bodies, body_len: len as u8 });
            } else {
                out.push(FlySeg::Raw { first: a, second: Some(b) });
            }
            i += 2;
        } else {
            if let Some(initial) = scheme.initial_bopo(a) {
                out.push(FlySeg::Initial { key: a, initial });
            } else if scheme.is_zero_start(a) {
                out.push(FlySeg::ZeroStart { key: a });
            } else {
                out.push(FlySeg::Raw { first: a, second: None });
            }
            i += 1;
        }
    }
    out
}

/// Convenience helper segmenting with the default built-in Microsoft Double Pinyin scheme (`0`).
pub fn segment(buf: &str) -> Vec<FlySeg> {
    segment_with(&ShuangpinScheme::builtin_microsoft(), buf)
}

/// Leading count of complete 2-key syllables before any incomplete or invalid segment.
pub fn valid_prefix_len(segs: &[FlySeg]) -> usize {
    segs.iter().take_while(|s| s.is_full()).count()
}

/// Per-engine table mapping each first key `'a'..='z'` to every sorted lexicon `body_id`
/// reachable via `scheme.parse_syllable(key, second)` across all 27 second keys (`'a'..='z'` + `';'`).
pub struct FirstKeyBodies {
    keys: [Vec<u32>; 26],
}

impl FirstKeyBodies {
    /// Builds the per-engine `FirstKeyBodies` table for `(tl, scheme)`.
    pub fn build(tl: &TonelessIndex, scheme: &ShuangpinScheme) -> Self {
        let keys = std::array::from_fn(|idx| {
            let first = (b'a' + idx as u8) as char;
            let mut ids = Vec::new();
            for second in ('a'..='z').chain(std::iter::once(';')) {
                if let Some(bodies) = scheme.parse_syllable(first, second) {
                    for &b in bodies {
                        if let Some(id) = tl.body_id(b) {
                            ids.push(id);
                        }
                    }
                }
            }
            ids.sort_unstable();
            ids.dedup();
            ids
        });
        Self { keys }
    }

    #[inline]
    pub fn get(&self, key: char) -> &[u32] {
        let lower = key.to_ascii_lowercase();
        if !lower.is_ascii_lowercase() {
            return &[];
        }
        &self.keys[(lower as u8 - b'a') as usize]
    }
}

mod index;
#[cfg(test)]
mod tests;

pub use index::*;
