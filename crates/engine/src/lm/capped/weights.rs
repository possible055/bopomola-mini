// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0) for Mini's startup demotion checks.
use crate::Lexicon;
use crate::storage::sha256::sha256_hex;
use std::collections::{HashMap, HashSet};

/// Python `f"{x:g}"` for a number in [0, 1] (6 significant digits, no trailing zeros): `1`, `0.5`, `0.123457`, `1e-05`.
pub(in crate::lm) fn fmt_g(x: f64) -> String {
    let e = format!("{x:.5e}");
    let (m, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
    };
    if exp < -4 { format!("{}e-{:02}", trim(m), -exp) } else { trim(&format!("{:.*}", (5 - exp) as usize, x)) }
}

/// Demotion table (docs/spec/decoder.md §2.4): `reading<TAB>word<TAB>delta<TAB>
/// category<TAB>source` rows. A word under a reading (syllables joined by `-`), or under `*` (every
/// reading), loses `delta` from its term score in decoding. A specific reading wins over `*`.
/// Only the format is checked here; `CappedLexicon::new` and `Demote::check` also require every row to
/// name an entry of the lexicon. The strict rules are mirrored by `load_demote` in reference/proto/lm.py.
#[derive(Clone, Default)]
pub struct Demote {
    /// (reading or "*", word, delta), in file order.
    pub(in crate::lm) rows: Vec<(String, String, f64)>,
}

/// Characters a field may not start or end with (the same set in lm.py): no stray whitespace.
pub(crate) const DEMOTE_EDGE: [char; 6] = [' ', '\t', '\r', '\x0b', '\x0c', '\u{a0}'];

/// `[0-9]+` or `[0-9]+.[0-9]+`, ASCII only (Python's `float` would also take `2_0`, other scripts' digits, ` 2`, `1e1`).
fn plain_decimal(s: &str) -> bool {
    let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    match s.split_once('.') {
        Some((a, b)) => digits(a) && digits(b),
        None => digits(s),
    }
}

impl Demote {
    /// `None` on a malformed row: not 5 non-empty fields, a field with surrounding whitespace, delta not
    /// a plain decimal that is finite and positive, a repeated (reading, word) key. Lines end at `\n`
    /// with an optional `\r` before it; empty lines and `#` lines are skipped.
    pub fn parse(text: &str) -> Option<Demote> {
        let mut rows: Vec<(String, String, f64)> = Vec::new();
        for line in text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split('\t').collect();
            let [reading, word, delta, category, source] = f[..] else { return None };
            let edge = |s: &str| s.is_empty() || s.starts_with(DEMOTE_EDGE) || s.ends_with(DEMOTE_EDGE);
            if [reading, word, delta, category, source].into_iter().any(edge) || !plain_decimal(delta) {
                return None;
            }
            let delta: f64 = delta.parse().ok().filter(|d: &f64| d.is_finite() && *d > 0.0)?;
            if rows.iter().any(|(r, w, _)| r == reading && w == word) {
                return None;
            }
            rows.push((reading.to_string(), word.to_string(), delta));
        }
        Some(Demote { rows })
    }

    /// The table's rows as entry positions: `(position, delta)` sorted by position, a specific reading overriding `*`, and per row whether it
    /// named an entry. Only one part of the lexicon is looked at: the positions `scan` (for `*` rows) and the readings whose entries are the
    /// layer's (`layer` true) or the core's (false). `word_at` gives the word at a position of that part.
    pub(super) fn resolve<W: std::borrow::Borrow<str>>(
        &self,
        base: &crate::LexStartupView<'_>,
        word_at: impl Fn(usize) -> W,
        scan: std::ops::Range<usize>,
        layer: bool,
    ) -> (Vec<(usize, f64)>, Vec<bool>) {
        let mut at: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
        let mut found = vec![false; self.rows.len()];
        let stars: HashMap<&str, (usize, f64)> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, (r, _, _))| r == "*")
            .map(|(i, (_, w, d))| (w.as_str(), (i, *d)))
            .collect();
        if !stars.is_empty() {
            for p in scan {
                let w = word_at(p);
                if let Some(&(i, d)) = stars.get(w.borrow()) {
                    at.insert(p, d);
                    found[i] = true;
                }
            }
        }
        for (i, (reading, word, d)) in self.rows.iter().enumerate().filter(|(_, (r, _, _))| r != "*") {
            let syls: Vec<String> = reading.split('-').map(str::to_string).collect();
            let Some(r) = base.find(&base.lex().ids(&syls)) else { continue };
            if base.lex().in_layer(r) != layer {
                continue;
            }
            for p in base.range(r) {
                if word_at(p).borrow() == word {
                    at.insert(p, *d);
                    found[i] = true;
                }
            }
        }
        (at.into_iter().collect(), found)
    }

    /// Whether every row names an entry of `lex` (what `Engine::new` requires of demote.tsv).
    pub fn check(&self, lex: &Lexicon) -> bool {
        let lv = lex.startup_view();
        self.rows.iter().all(|(reading, word, _)| {
            if reading == "*" {
                lv.has_word(word)
            } else {
                lv.has(&reading.split('-').map(str::to_string).collect::<Vec<_>>(), word)
            }
        })
    }
}

/// docs/spec/decoder.md §4.8: what one use of a row of `word-boost.tsv` adds to the word's term on a decoder path (log10, the n-gram score's
/// scale; one value for every row). Selected by the SCHOOL-1 contract §2.4 (revision 8): the value of the grid {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}
/// that puts the most of the school check set's B rows first in the shipping chat setting, measured with `shanjie-eval --word-boost V`
/// (22 rows: 4 without the table, 10 at 2.0; n-gram alone 17 at 2.0, the rest lost to the rerank and the colloquial term).
pub const WORD_BOOST: f64 = 2.0;

/// One row of `word-boost.tsv` as `WordBoost::parse_rows` reads it: its line in the file (from 1), the word, the reading's syllables and
/// whether the layer column says `school-list` (else `base`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordBoostRow {
    pub line: usize,
    pub word: String,
    pub syls: Vec<String>,
    pub school: bool,
}

/// The word-boost table (docs/spec/decoder.md §4.8; `data/lexicon/word-boost.tsv`), loaded and checked against the layers by
/// `engine::load_word_boost`: the (reading, word) pairs in effect and the SHA-256 of the file's bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordBoost {
    pub(in crate::lm) rows: Vec<(Vec<String>, String)>,
    pub(in crate::lm) sha256: String,
    /// One summary-line mark per file the rows came from, in order, without the leading `+`: `wb:<sha8>` for `word-boost.tsv`, `pb:<pack>:<sha8>`
    /// for a pack's table (docs/spec/decoder.md §4.8).
    pub(in crate::lm) marks: Vec<String>,
}

impl WordBoost {
    /// The rows of the file's text, format only: `word<TAB>reading<TAB>layer<TAB>note`, the reading's syllables separated by one space,
    /// the layer `base` or `school-list`; `#` lines and blank lines are skipped. An error names the line: a row that is not four fields, a
    /// word that is not all Han characters, a reading with an empty syllable or not one syllable per character, a layer that is neither
    /// name, or a (reading, word) that an earlier row has.
    pub fn parse_rows(text: &str) -> Result<Vec<WordBoostRow>, String> {
        let mut rows: Vec<WordBoostRow> = Vec::new();
        let mut seen: HashSet<(Vec<String>, String)> = HashSet::new();
        for (i, l) in text.lines().enumerate() {
            if l.trim().is_empty() || l.starts_with('#') {
                continue;
            }
            let line = i + 1;
            let f: Vec<&str> = l.split('\t').collect();
            let [word, reading, layer, _] = f[..] else {
                return Err(format!("line {line}: expected word<TAB>reading<TAB>layer<TAB>note"));
            };
            if word.is_empty() || !word.chars().all(crate::learn::is_han) {
                return Err(format!("line {line}: the word is not all Han characters"));
            }
            let syls: Vec<String> = reading.split(' ').map(String::from).collect();
            if syls.iter().any(|s| s.is_empty() || s.contains(char::is_whitespace) || s.contains('-')) {
                return Err(format!("line {line}: the reading is not syllables separated by one space"));
            }
            if word.chars().count() != syls.len() {
                return Err(format!("line {line}: the word's length differs from its syllable count"));
            }
            let school = match layer {
                "base" => false,
                "school-list" => true,
                _ => return Err(format!("line {line}: the layer is neither base nor school-list")),
            };
            if !seen.insert((syls.clone(), word.to_string())) {
                return Err(format!("line {line}: this word under this reading is in an earlier row"));
            }
            rows.push(WordBoostRow { line, word: word.to_string(), syls, school });
        }
        Ok(rows)
    }

    /// The table of `rows` (those in effect) read from the file whose bytes are `text`.
    pub fn new(rows: impl IntoIterator<Item = WordBoostRow>, text: &str) -> WordBoost {
        WordBoost::labeled(rows, text, "wb")
    }

    /// `new` for a file whose mark is `<label>:<sha8>` (`pb:<pack>` for a pack's table).
    pub fn labeled(rows: impl IntoIterator<Item = WordBoostRow>, text: &str, label: &str) -> WordBoost {
        Self::from_digest(rows, sha256_hex(text.as_bytes()), label)
    }

    pub(crate) fn from_digest(rows: impl IntoIterator<Item = WordBoostRow>, sha256: String, label: &str) -> WordBoost {
        WordBoost {
            rows: rows.into_iter().map(|r| (r.syls, r.word)).collect(),
            marks: vec![format!("{label}:{}", &sha256[..8])],
            sha256,
        }
    }

    /// The tables in `parts` as one: their rows and marks in order (the caller has checked that no (reading, word) is in two of them). Its
    /// `sha256` is the hash of the parts' hashes, so it names the combination; nothing reads a file's bytes back from it.
    pub fn merged<'a>(parts: impl IntoIterator<Item = &'a WordBoost>) -> WordBoost {
        let parts: Vec<&WordBoost> = parts.into_iter().collect();
        WordBoost {
            rows: parts.iter().flat_map(|p| p.rows.iter().cloned()).collect(),
            sha256: sha256_hex(parts.iter().map(|p| p.sha256.as_str()).collect::<String>().as_bytes()),
            marks: parts.iter().flat_map(|p| p.marks.iter().cloned()).collect(),
        }
    }

    /// The (syllables, word) pairs in effect.
    pub fn rows(&self) -> &[(Vec<String>, String)] {
        &self.rows
    }

    /// The SHA-256 (hex) of the file the table was read from.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// How many rows are in effect.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}
