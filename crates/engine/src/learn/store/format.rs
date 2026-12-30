use crate::learn::{
    EN_PREFIX, FINE_SEP, GLOBAL, NEWWORD, NEWWORD_MAX, NEWWORD_MIN, NEXT_PREFIX, PUNCT_PREFIX, Record, SENTINEL,
    context_key, is_han, is_single, single_key_ok,
};
use std::fmt::Write as _;

pub const FILE: &str = "learning.tsv";
pub const TMP: &str = "learning.tsv.tmp";
pub const CORRUPT: &str = "learning.tsv.corrupt";
pub const PREV: &str = "learning.tsv.prev";
pub const HEADER: &str = "#shanjie-learning v1";
pub const MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Lines appended since the last full rewrite that force the next write to be a full rewrite (docs/spec/learning.md §10.3):
/// bounds how many superseded lines the file and the load carry. Each re-picked span appends at most
/// 3 lines (taught, displaced, global), each new word learned, used or halved one (new-word B); one Enter can carry
/// several.
pub const JOURNAL_MAX: usize = 1024;
/// Fewest faded records that make a full rewrite keep the replaced file as `PREV`; they must also be at least half of it.
pub const PREV_MIN: usize = 10;

/// Latest accepted day (9999-12-31 as days since 1970-01-01); earlier than 0 is rejected too.
const MAX_DAY: i64 = 2_932_896;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    /// Any I/O failure (creating the directory, writing, renaming, deleting other than ENOENT).
    Io,
    /// The directory exists but is not owned by this user.
    Ownership,
}

/// What `open` found, for tests and for the shell's status display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opened {
    /// No file yet: start empty.
    Fresh,
    /// Loaded; `skipped` bad lines were ignored.
    Loaded { skipped: usize },
    /// Header wrong, not a regular file, or over MAX_BYTES: renamed to CORRUPT (when it was a file),
    /// start empty.
    Corrupt,
}

/// The five-field lines of the valid records, appended to `buf`.
pub(super) fn lines(records: &[Record], buf: &mut String) {
    for r in records.iter().filter(|r| valid(r)) {
        let _ = writeln!(buf, "{}\t{}\t{}\t{}\t{}", r.context, r.reading.join("-"), r.word, r.weight, r.day);
    }
}

fn clean(s: &str) -> bool {
    !s.is_empty() && !s.chars().any(char::is_control)
}

/// A legal context key for `r` (docs/spec/learning.md §5.3): `GLOBAL` for words of 2+ characters; one or two Han
/// characters (a single-character word only with exactly two); `NEXT_PREFIX` plus a clean,
/// non-empty reading (`$` when nothing follows) for words of 2+ characters (sentence-start key), and for a single-character word
/// only when that reading is a syllable's (rule 10: not `$`, not the English/digit classes; `single_key_ok`), or the mid key of two syllables
/// or the fine key of three (docs/spec/learning.md §7.1, `learn::mid_key`, `learn::fine_key`). A bare "^" is
/// never legal: sentence-start records live under the synthetic keys. A new-word record (context exactly
/// `NEWWORD`, docs/spec/learning.md §8.3) needs a word of NEWWORD_MIN..=NEWWORD_MAX Han characters and one syllable per
/// character; the single-character rules above are not relaxed for it.
fn legal_context(r: &Record) -> bool {
    let c = r.context.as_str();
    if c == GLOBAL {
        return !is_single(&r.word);
    }
    if c == NEWWORD {
        let n = r.word.chars().count();
        return (NEWWORD_MIN..=NEWWORD_MAX).contains(&n) && r.word.chars().all(is_han) && r.reading.len() == n;
    }
    // docs/spec/learning.md §4.4: `^en:` plus the English part of a mixed word in lower case (`[a-z][a-z0-9]{0,15}`); the word is that English
    // part in any case and then one Han character per syllable, and no syllable is a token's reading.
    if let Some(en) = c.strip_prefix(EN_PREFIX) {
        let e = en.as_bytes();
        let english = (1..=16).contains(&e.len())
            && e[0].is_ascii_lowercase()
            && e.iter().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
        return english
            && r.word.get(..en.len()).is_some_and(|head| head.eq_ignore_ascii_case(en))
            && r.word[en.len()..].chars().count() == r.reading.len()
            && r.word[en.len()..].chars().all(is_han)
            && r.reading.iter().all(|s| !s.starts_with(PUNCT_PREFIX));
    }
    if let Some(next) = c.strip_prefix(NEXT_PREFIX) {
        // A mid or fine key (docs/spec/learning.md §7.1): a single character only, and exactly the well-formed shape (`single_key_ok`); it holds a control character, so `clean` would refuse it.
        if next.contains(FINE_SEP) {
            return is_single(&r.word) && single_key_ok(c);
        }
        return clean(next) && (!is_single(&r.word) || single_key_ok(c));
    }
    c != SENTINEL && context_key(c) == c && (!is_single(&r.word) || single_key_ok(c))
}

/// Whether `r` survives a write and a read unchanged; the one rule for both directions. A record under
/// an illegal context key (`legal_context`) is invalid: skipped at load, so it counts toward nothing
/// (capacity, has_reading, words_of, is_empty) and is absent after the first full rewrite. This is the
/// one place that migrates the records written before docs/spec/learning.md §5.3 (single character under "^" or the
/// global key) and before docs/spec/learning.md §5.3 (single character under a one-character key, every bare "^").
fn valid(r: &Record) -> bool {
    legal_context(r)
        && !r.reading.is_empty()
        && r.reading.iter().all(|s| clean(s) && !s.contains('-'))
        && clean(&r.word)
        && r.weight.is_finite()
        && r.weight >= 0.0
        && (0..=MAX_DAY).contains(&r.day)
}

pub(super) fn parse(line: &str) -> Option<Record> {
    let f: Vec<&str> = line.split('\t').collect();
    let &[context, reading, word, weight, day] = f.as_slice() else { return None };
    let r = Record {
        context: context.to_string(),
        reading: reading.split('-').map(str::to_string).collect(),
        word: word.to_string(),
        weight: weight.parse().ok()?,
        day: day.parse().ok()?,
    };
    valid(&r).then_some(r)
}
