//! S4 learning from candidate-window re-picks (docs/spec/learning.md §5.1).
//!
//! Records hold only the five fields of docs/spec/learning.md §10.1: context key, reading,
//! word, weight, day.
//!

pub mod store;
#[cfg(test)]
mod tests;

/// Han characters kept as context (docs/spec/learning.md §2.1).
pub const MAX_CONTEXT: usize = 2;
/// Context key when no Han character precedes the span (sentence start, after punctuation or ASCII,
/// or no readable left context). Distinct from the global key "". The context key of a span, never a record's:
/// learning and lookup replace it by `next_key` (docs/spec/learning.md §5.3), and `learn_store` drops records that hold it.
pub const SENTINEL: &str = "^";
/// Prefix of the synthetic context keys (docs/spec/learning.md §5.3): at sentence start (`SENTINEL`) a word is learned
/// and looked up under `^>` plus the reading of the syllable right after it, `^>$` when nothing follows.
/// These keys never take part in the last-character level. A one-character word is learned under them only for a
/// syllable reading, not `^>$` or the English/digit classes (rule 10, `single_key_ok`).
pub const NEXT_PREFIX: &str = "^>";
/// Between the syllables of a mid or fine key (`mid_key`, `fine_key`). A control character: no syllable reading holds one, no existing key shape has one, and an older
/// build without the mid and fine keys drops such a record at load (its `learn_store::clean` refuses control characters in a key).
pub const FINE_SEP: char = '\u{1f}';
/// docs/spec/keys-and-composition.md §8.2: punctuation in the composition is a one-cell token under this reserved reading prefix (`_punct_，`); the
/// lexicon has no such reading. An English word kept in the composition (docs/spec/english-mixed.md §4.4, §5.2) is one too (`_punct_rust`).
pub const PUNCT_PREFIX: &str = "_punct_";
/// The reading every English token counts as in a sentence-start key.
const ENGLISH_NEXT: &str = "_punct_en";
/// The reading every digit-string token counts as in a sentence-start key.
const DIGIT_NEXT: &str = "_punct_num";
/// The global key (docs/spec/learning.md §5.4): created only after ≥ 2 distinct full keys learned the same (reading, word).
pub const GLOBAL: &str = "";
/// Half-life in days: one teach stays effective about two weeks; words in
/// regular use keep being refreshed.
pub const HALF_LIFE_DAYS: f64 = 14.0;
/// A record boosts decoding only from this weight up (docs/spec/learning.md §6.2).
pub const ACTIVE: f64 = 0.5;
/// Records decayed below this are dropped on load and on a full rewrite (docs/spec/learning.md §5.6): about 60 days unused, so a
/// repeated teach still has room to accumulate, while long-dead entries do not linger on disk.
pub const PRUNE_FLOOR: f64 = 0.05;
/// At most this many records; the lowest weights go first (docs/spec/learning.md §5.6). New words (`NEWWORD`) are counted apart.
pub const CAPACITY: usize = 50_000;

// ---- New-word B (docs/spec/learning.md §8) ----

/// Context field of a new-word record (docs/spec/learning.md §8.3): a sentinel distinct from the sentence-start keys (`NEXT_PREFIX`) and
/// the global "". Neither `context_key` nor `record_key` returns it, so the S4 lookups never match it; versions
/// without new-word B skip these lines at load, because their `legal_context` requires `context_key(c) == c` and
/// `context_key("#")` is "^".
pub const NEWWORD: &str = "#";
/// Syllables (= characters) of a learned new word (docs/spec/learning.md §8.2).
pub const NEWWORD_MIN: usize = 2;
pub const NEWWORD_MAX: usize = 4;
/// At most this many new-word records, trimmed lowest weight first apart from `CAPACITY` (docs/spec/learning.md §8.3): in memory at every
/// new-word learn (`learn_new`), on load and at every full rewrite (`prune`).
pub const NEWWORD_CAP: usize = 2_000;
/// Characters that split a run of re-picked single characters (docs/spec/learning.md §8.2): high-frequency function characters. Table T1,
/// the one the pre-study simulation used (picked after looking at dev, so in sample). It was not swept in this slice:
/// docs/spec/learning.md §15.3 keeps T1 and leaves other tables out of scope.
pub const NEWWORD_BREAK: &str = "的了是在再嗎呢吧啊喔耶囉啦欸也而就和或與及跟你我他她它們這那有沒要會很都還又給把被讓";
/// A run made only of these is never learned (docs/spec/learning.md §8.2): numbers, codes and amounts.
pub const NEWWORD_DIGITS: &str = "〇零一二三四五六七八九十百千萬億兩壹貳參肆伍陸柒捌玖拾佰仟";
/// Entry score (log10) of a new word of decayed weight w: `S_MIN + (S_MAX - S_MIN) * w / (w + 1)` (docs/spec/learning.md §8.4).
/// Chosen by the docs/spec/learning.md §15.3 sweep: of [-5,-3], [-4,-2] and [-3,-1], every range passed the
/// veto, net >= 0 and class (i) = 0 in all four cvtune/wikitune x chat/formal cells; [-3,-1] has the largest summed net
/// (190 against 186 and 181). Never tuned on the dev sets.
pub const NEWWORD_S_MIN: f64 = -3.0;
pub const NEWWORD_S_MAX: f64 = -1.0;
/// docs/spec/learning.md §8.2 item 2: a run is not learned when the best lexicon word under its reading scores above
/// this (log10, the file score before capping and demotion), so a learned word never covers a strong lexicon word. -6.5
/// sits above every wiki-sourced row of overlay-add.tsv ([-7.67, -6.61]) and the base's three count-less modes (-7.47,
/// -7.17, -7.04), which therefore do not block, and below the manual overlay rows (-6.29 to -5.43), the whole names
/// layer (-5.54 to -3.75) and the eight base words the 2026-10-10 sweep saw covered (lowest 工黨 -6.09), which do. Chosen
/// after looking at those 16 rows (in sample); the cvtune and formal sweep of docs/spec/learning.md §15.3 is its first test.
pub const NEWWORD_SHADOW: f64 = -6.5;
/// docs/spec/learning.md §8.2 item 5 (variant B, on after a measurement): a run
/// learned under docs/spec/learning.md §8.2 also teaches each contiguous sub-span of NEWWORD_MIN..=NEWWORD_MAX characters that holds a
/// re-picked character, is not all NEWWORD_DIGITS and whose reading has no lexicon word at all. Off: rule A only.
pub const NEWWORD_SUBSPANS: bool = true;

/// docs/spec/learning.md §8.4: the entry score of a new word of decayed weight `w`.
pub fn newword_score(w: f64) -> f64 {
    NEWWORD_S_MIN + (NEWWORD_S_MAX - NEWWORD_S_MIN) * (w / (w + 1.0))
}

pub fn is_han(c: char) -> bool {
    matches!(c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF | 0x2A700..=0x2EBEF
        | 0x30000..=0x3134F | 0x2F800..=0x2FA1F | 0x3007)
}

/// docs/spec/learning.md §2.1: the last ≤ 2 consecutive Han characters at the end of `prefix`, stopping at any non-Han
/// character; `SENTINEL` when there is none. Shared by learning and decoding.
pub fn context_key(prefix: &str) -> String {
    let tail: Vec<char> = prefix.chars().rev().take_while(|&c| is_han(c)).take(MAX_CONTEXT).collect();
    if tail.is_empty() { SENTINEL.to_string() } else { tail.into_iter().rev().collect() }
}

/// The last `n` characters of `s` (by `chars()`, never a byte slice: docs/spec/semantic-rerank.md §5.2).
pub fn last_chars(s: &str, n: usize) -> String {
    s.chars().skip(s.chars().count().saturating_sub(n)).collect()
}

/// docs/spec/english-mixed.md §4.4, §5.2 as docs/spec/english-mixed.md §2, §3.1 widens it: the English text of a token reading (`_punct_rust` -> `rust`, `_punct_gta6` -> `gta6`):
/// the text after `PUNCT_PREFIX`, non-empty, every character in `[A-Za-z0-9,.;/-]`, and not a lone character of the digit alphabet (that is
/// a digit-string token, `digit_of`). No punctuation mark, tone symbol or space unit is one.
pub fn english_of(reading: &str) -> Option<&str> {
    let w = reading.strip_prefix(PUNCT_PREFIX)?;
    let text = !w.is_empty() && w.chars().all(crate::language::layout::is_english_char);
    (text && digit_of(reading).is_none()).then_some(w)
}

/// The key of a digit-string token (`_punct_2` -> `2`, also `.` `/` `-`; docs/spec/english-mixed.md §7.1): the text after `PUNCT_PREFIX`
/// is exactly one character of the digit alphabet. No other token is one: single marks are `[ ] \\ ' = \``, Shift marks are full-width,
/// English tokens are letters, a space unit is a space and the tone-key marks of rule 22a are tone symbols.
pub fn digit_of(reading: &str) -> Option<char> {
    let mut cs = reading.strip_prefix(PUNCT_PREFIX)?.chars();
    let (c, None) = (cs.next()?, cs.next()) else { return None };
    crate::digits::is_alphabet(c).then_some(c)
}

/// docs/spec/english-mixed.md §5.4: a space unit, the token a Space types after an English token (`_punct_ `).
pub fn is_space_unit(reading: &str) -> bool {
    reading.strip_prefix(PUNCT_PREFIX) == Some(" ")
}

/// The one test "English token or space unit": the two kinds of unit that count as one kind of neighbour (sentence-start key,
/// `next_key`) and that a Space types a space after (`Engine::breaks_with_space`).
pub fn english_or_space(reading: &str) -> bool {
    english_of(reading).is_some() || is_space_unit(reading)
}

/// The key a word under `SENTINEL` is learned and looked up with; `next` is the reading of the syllable
/// right after the word (`None`: the word ends the composition). An English token or a space unit after the word counts as
/// one kind of neighbour, not as the word it holds (docs/spec/english-mixed.md §5.5): `^>_punct_en`. Every sentence-start key comes through here.
pub fn next_key(next: Option<&str>) -> String {
    let next = if next.is_some_and(english_or_space) {
        Some(ENGLISH_NEXT)
    } else if next.is_some_and(|r| digit_of(r).is_some()) {
        Some(DIGIT_NEXT) // docs/spec/english-mixed.md §7.4: a digit string counts as one kind of neighbour, whichever digit it is
    } else {
        next
    };
    format!("{NEXT_PREFIX}{}", next.unwrap_or("$"))
}

/// A syllable reading that may stand inside a mid or fine key: not empty, not `$`, not an English token, a space unit, a digit string or punctuation
/// (every one of them is a `_punct_` reading), no control character.
fn key_syllable_ok(s: &str) -> bool {
    !s.is_empty() && !s.starts_with(PUNCT_PREFIX) && s != "$" && !s.chars().any(char::is_control)
}

/// docs/spec/learning.md §7.1: the mid key, the key of a sentence-start single character, `^>` plus the
/// next two syllables joined by `FINE_SEP`. `None` when one of the two is missing, or is an English token, a space unit, a digit string or punctuation
/// (every one of them is a `_punct_` reading): no mid key then, only the coarse one (`next_key`; punctuation stops only the mid and fine keys, so a punctuation mark
/// right after the word keeps its coarse key `^>_punct_，`, while English and digits stop every layer). The text of the key is a fixed format.
pub fn mid_key(a: Option<&str>, b: Option<&str>) -> Option<String> {
    let (a, b) = (a?, b?);
    (key_syllable_ok(a) && key_syllable_ok(b)).then(|| format!("{NEXT_PREFIX}{a}{FINE_SEP}{b}"))
}

/// Whether `key` is exactly a well-formed `mid_key`: `^>`, a syllable, `FINE_SEP`, a syllable.
pub fn is_mid_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix(NEXT_PREFIX) else { return false };
    let mut it = rest.split(FINE_SEP);
    matches!((it.next(), it.next(), it.next()), (Some(a), Some(b), None) if mid_key(Some(a), Some(b)).is_some_and(|k| k == key))
}

/// docs/spec/learning.md §7.1: the fine key, `^>` plus the next three syllables joined by `FINE_SEP`; `c` is the third one, and `None` means the
/// composition ends after the second (the key ends in `$`), so the caller passes `None` only for a position past the end of the composition. `None` when `a`
/// or `b` is missing or any syllable that is there is not a plain one (`mid_key`): a layer that is not recorded means no longer layer is.
pub fn fine_key(a: Option<&str>, b: Option<&str>, c: Option<&str>) -> Option<String> {
    let mid = mid_key(a, b)?;
    match c {
        None => Some(format!("{mid}{FINE_SEP}$")),
        Some(c) => key_syllable_ok(c).then(|| format!("{mid}{FINE_SEP}{c}")),
    }
}

/// Whether `key` is exactly a well-formed `fine_key`: `^>`, a syllable, `FINE_SEP`, a syllable, `FINE_SEP`, a syllable or `$`.
pub fn is_fine_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix(NEXT_PREFIX) else { return false };
    let mut it = rest.split(FINE_SEP);
    match (it.next(), it.next(), it.next(), it.next()) {
        (Some(a), Some(b), Some(c), None) => {
            fine_key(Some(a), Some(b), (c != "$").then_some(c)).is_some_and(|k| k == key)
        }
        _ => false,
    }
}

/// The one place a span's context key becomes the key records are learned and looked up under (sentence-start key): `^`
/// becomes `next_key(next)`, every other key is kept. Decoding, the commit and the prediction row all call it.
pub fn record_key(context: String, next: Option<&str>) -> String {
    if context == SENTINEL { next_key(next) } else { context }
}

/// Which lookup level answered (docs/spec/learning.md §6.1, §5.4): decides the boost size (`lm::LEARN_EPS` or the smaller global one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Exact,
    LastChar,
    Global,
}

/// docs/spec/learning.md §4.4: the key prefix of a pick from the prediction row of an open English run (`^en:k` for Shift+K): the prefix and
/// the English part in lower case. Only that row's order reads these records (`Learner::en_weight`): no decode, window, ordinary row or
/// rerank weight looks a context up that starts with it, and they never count toward the global level.
pub const EN_PREFIX: &str = "^en:";

/// A one-character word: no global level, no last-character level, learned only under a full two-character
/// context (docs/spec/learning.md §5.3) or at sentence start under `^>` plus the next syllable's reading (rule 10, `single_key_ok`).
pub fn is_single(word: &str) -> bool {
    word.chars().count() == 1
}

/// Exactly `MAX_CONTEXT` Han characters: the key a one-character word is learned under after Han text (two-character context).
pub fn is_full_context(key: &str) -> bool {
    key.chars().count() == MAX_CONTEXT && key.chars().all(is_han)
}

/// The keys a one-character word is learned and kept under, the one test `teach` and `learn_store::valid` share: a full
/// two-Han-character key (two-character context), or at sentence start `^>` plus the reading of the syllable right after it (rule 10, the coarse key) or
/// plus the readings of the next two (the mid key, `mid_key`) or three (the fine key, `fine_key`).
/// Not `^>$` (nothing follows), not the English/space or digit neighbour classes (`^>_punct_en`, `^>_punct_num`: one
/// teach would boost the word before any English word or any number, not only before the same reading), not bare `^`. A punctuation mark after the word is a plain
/// coarse key (`^>_punct_，`: the coarse layer only lifts and the reranker gates it); only the mid and fine keys refuse punctuation.
pub fn single_key_ok(key: &str) -> bool {
    is_full_context(key)
        || is_mid_key(key)
        || is_fine_key(key)
        || key
            .strip_prefix(NEXT_PREFIX)
            .is_some_and(|next| !matches!(next, "" | "$" | ENGLISH_NEXT | DIGIT_NEXT) && !next.contains(FINE_SEP))
}

/// One learned record (docs/spec/learning.md §5.1, §10.1). `day` is the local calendar day as days since 1970-01-01.
/// No `Debug`: it holds learned words (docs/spec/c-abi.md §7, types holding input text).
#[derive(Clone, PartialEq)]
pub struct Record {
    pub context: String,
    pub reading: Vec<String>,
    pub word: String,
    pub weight: f64,
    pub day: i64,
}

/// Local calendar day as days since 1970-01-01 (the `Record::day` unit).
pub fn local_day() -> i64 {
    // SAFETY: `GetLocalTime` fills the whole struct and cannot fail.
    let st = unsafe {
        let mut st: windows_sys::Win32::Foundation::SYSTEMTIME = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut st);
        st
    };
    days_from_civil(st.wYear as i64, st.wMonth as i64, st.wDay as i64)
}

/// Days from 1970-01-01 to the proleptic Gregorian date (Howard Hinnant's `days_from_civil`).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Weight of `r` on `today`: halves every `HALF_LIFE_DAYS`; a clock that went back never grows it.
pub(crate) fn decayed(r: &Record, today: i64) -> f64 {
    r.weight * 0.5f64.powf((today - r.day).max(0) as f64 / HALF_LIFE_DAYS)
}

/// First Bopomofo symbol of each syllable of `reading` (for pattern lookup in `Layout::Pinyin`); `None` when empty,
/// longer than `MAX_PATTERN_LEN`, or any syllable does not start with a Bopomofo letter.
fn reading_firsts(reading: &[String]) -> Option<Vec<char>> {
    if reading.is_empty() || reading.len() > crate::pattern::MAX_PATTERN_LEN {
        return None;
    }
    let mut out = Vec::with_capacity(reading.len());
    for s in reading {
        let c = s.chars().next()?;
        if !crate::pattern::is_bopomofo(c) {
            return None;
        }
        out.push(c);
    }
    Some(out)
}

fn ctx_bucket(context: &str) -> Option<Option<char>> {
    if context == SENTINEL || context == GLOBAL || context == NEWWORD || context.starts_with(EN_PREFIX) {
        None
    } else if context.strip_prefix(NEXT_PREFIX) == Some("$") {
        Some(None)
    } else if context.starts_with(NEXT_PREFIX) {
        None
    } else {
        Some(Some(context.chars().next_back()?))
    }
}

fn push_ctx_idx(
    sentence_end: &mut Vec<usize>,
    by_last_han: &mut std::collections::HashMap<char, Vec<usize>>,
    context: &str,
    idx: usize,
) {
    match ctx_bucket(context) {
        Some(None) => sentence_end.push(idx),
        Some(Some(ch)) => by_last_han.entry(ch).or_default().push(idx),
        None => {}
    }
}

/// In-memory learning model (docs/spec/learning.md §1). `index` maps a reading (exact syllable sequence, preserving
/// syllable boundaries) to its record positions so decoding can ask "does this reading have any record" in one hash lookup.
/// `by_first` groups the reading keys in `index` by each syllable's first Bopomofo symbol so pattern decoding (`Layout::Pinyin`)
/// finds learned readings matching a pattern span in O(1) per key.
/// `by_last_han` and `sentence_end` index records by context bucket for O(bucket) Flypy completion recall.
///
/// R2: holds context strings and candidate words/readings, so never derives `Debug`.
#[derive(Default)]
pub struct Learner {
    records: Vec<Record>,
    index: std::collections::HashMap<Vec<String>, Vec<usize>>,
    by_first: std::collections::HashMap<Vec<char>, Vec<Vec<String>>>,
    by_last_han: std::collections::HashMap<char, Vec<usize>>,
    sentence_end: Vec<usize>,
    /// How many records are new words (`NEWWORD`): with none, decoding skips the new-word lookups entirely.
    new_count: usize,
    /// Monotonic mutation counter for composition-scoped decoder cache invalidation.
    generation: u64,
}

impl Learner {
    pub fn from_records(records: Vec<Record>) -> Learner {
        let mut l = Learner {
            records,
            index: Default::default(),
            by_first: Default::default(),
            by_last_han: Default::default(),
            sentence_end: Vec::new(),
            new_count: 0,
            generation: 0,
        };
        l.reindex();
        l
    }
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }
    fn reindex(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.index.clear();
        self.by_first.clear();
        self.by_last_han.clear();
        self.sentence_end.clear();
        for (i, r) in self.records.iter().enumerate() {
            let rk = r.reading.clone();
            let bucket = self.index.entry(rk.clone()).or_default();
            if bucket.is_empty()
                && let Some(firsts) = reading_firsts(&r.reading)
            {
                self.by_first.entry(firsts).or_default().push(rk);
            }
            bucket.push(i);
            push_ctx_idx(&mut self.sentence_end, &mut self.by_last_han, &r.context, i);
        }
        self.new_count = self.records.iter().filter(|r| r.context == NEWWORD).count();
    }
    /// Pattern lookup (`Layout::Pinyin`): every learned reading whose first symbols appear in `keys` and whose syllables match
    /// `units`, with its `Unit::AnyOf` penalty sum. Empty when the learner has no matching entries.
    pub(crate) fn matching_readings(
        &self,
        keys: &[Vec<char>],
        units: &[crate::pattern::Unit],
    ) -> Vec<(Vec<String>, f64)> {
        if self.by_first.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for key in keys {
            let Some(rkeys) = self.by_first.get(key.as_slice()) else {
                continue;
            };
            for rk in rkeys {
                let Some(ix) = self.index.get(rk.as_slice()) else { continue };
                let Some(&first_idx) = ix.first() else { continue };
                let reading = &self.records[first_idx].reading;
                if let Some(pen) = crate::pattern::reading_unit_penalty(reading, units) {
                    out.push((reading.clone(), pen));
                }
            }
        }
        out
    }
    fn remove_ctx_index(&mut self, i: usize, last: usize) {
        match ctx_bucket(&self.records[i].context) {
            Some(None) => self.sentence_end.retain(|&j| j != i),
            Some(Some(ch)) => {
                let empty = self.by_last_han.get_mut(&ch).is_some_and(|b| {
                    b.retain(|&j| j != i);
                    b.is_empty()
                });
                if empty {
                    self.by_last_han.remove(&ch);
                }
            }
            None => {}
        }
        if i != last {
            match ctx_bucket(&self.records[last].context) {
                Some(None) => {
                    *self.sentence_end.iter_mut().find(|j| **j == last).expect("ctx indexed") = i;
                }
                Some(Some(ch)) => {
                    let b = self.by_last_han.get_mut(&ch).expect("ctx indexed");
                    *b.iter_mut().find(|j| **j == last).expect("ctx indexed") = i;
                }
                None => {}
            }
        }
    }
    /// True when any new-word record exists.
    pub fn has_new_words(&self) -> bool {
        self.new_count > 0
    }
    /// docs/spec/learning.md §8.4: new words of `reading` with decayed weight ≥ `ACTIVE`, heaviest first (ties by word).
    pub fn new_words(&self, reading: &[String], today: i64) -> Vec<(&str, f64)> {
        let mut v = self.new_words_weighed(reading, today);
        v.retain(|x| x.1 >= ACTIVE);
        v
    }
    /// Every new word of `reading` whatever its weight, heaviest first: what the candidate window lists, so ⌘⌫ can
    /// reach any record still on disk.
    pub fn new_words_all(&self, reading: &[String], today: i64) -> Vec<&str> {
        self.new_words_weighed(reading, today).into_iter().map(|x| x.0).collect()
    }
    /// The new words of `reading` with their decayed weights, heaviest first (ties by word).
    fn new_words_weighed(&self, reading: &[String], today: i64) -> Vec<(&str, f64)> {
        if self.new_count == 0 {
            return Vec::new();
        }
        let mut v: Vec<(&str, f64)> = self.new_records(reading).map(|r| (r.word.as_str(), decayed(r, today))).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }
    fn new_records(&self, reading: &[String]) -> impl Iterator<Item = &Record> {
        self.index.get(reading).into_iter().flatten().map(|&i| &self.records[i]).filter(|r| r.context == NEWWORD)
    }
    /// Decayed weight of the new word (reading, word), whatever it is (docs/spec/learning.md §8.4: a fixed new word scores from its record
    /// without the `ACTIVE` threshold); `None` without a record.
    pub fn new_word_weight(&self, reading: &[String], word: &str, today: i64) -> Option<f64> {
        if self.new_count == 0 {
            return None;
        }
        self.find(NEWWORD, reading, word).map(|i| decayed(&self.records[i], today))
    }
    /// Day of the new word (reading, word)'s record; `None` without one.
    pub fn new_word_day(&self, reading: &[String], word: &str) -> Option<i64> {
        if self.new_count == 0 {
            return None;
        }
        self.find(NEWWORD, reading, word).map(|i| self.records[i].day)
    }
    /// docs/spec/learning.md §8.2 item 3: learn (or strengthen by 1 after decay) the new word (reading, word); returns the record.
    /// Past `NEWWORD_CAP` the lowest new words go at once, as `prune` would trim them (docs/spec/learning.md §8.3), so appends between full
    /// rewrites never grow the new words in memory past the cap (the returned record can be among those dropped).
    pub fn learn_new(&mut self, reading: &[String], word: &str, today: i64) -> Record {
        let r = self.bump(NEWWORD, reading, word, today, 1.0);
        if self.new_count > NEWWORD_CAP {
            let w: Vec<f64> = self.records.iter().map(|r| decayed(r, today)).collect();
            let mut new: Vec<usize> = (0..w.len()).filter(|&i| self.records[i].context == NEWWORD).collect();
            let drop = over_cap(&mut new, NEWWORD_CAP, &w).to_vec();
            self.remove_at(drop);
        }
        r
    }
    /// docs/spec/learning.md §8.5 "used": +1 after decay. `None` without a record: a use never creates one. The caller counts a word at
    /// most once per local day (the engine passes only records not dated today).
    pub fn use_new(&mut self, reading: &[String], word: &str, today: i64) -> Option<Record> {
        self.find(NEWWORD, reading, word)?;
        Some(self.bump(NEWWORD, reading, word, today, 1.0))
    }
    /// docs/spec/learning.md §8.5 "re-picked away": halve the decayed weight; `None` without a record.
    pub fn halve_new(&mut self, reading: &[String], word: &str, today: i64) -> Option<Record> {
        let i = self.find(NEWWORD, reading, word)?;
        let r = &mut self.records[i];
        r.weight = decayed(r, today) * 0.5;
        r.day = today;
        let out = r.clone();
        self.generation = self.generation.wrapping_add(1);
        Some(out)
    }
    pub fn records(&self) -> &[Record] {
        &self.records
    }
    /// Each distinct reading with the positions (in `records`) of the records that have it, in no particular order: a scan over readings visits each
    /// once (docs/spec/prediction.md §3.3 step 8, `Engine::pred_gate`). Reads only.
    pub fn by_reading(&self) -> impl Iterator<Item = (&[String], &[usize])> {
        self.index.iter().map(|(r, ix)| (r.as_slice(), ix.as_slice()))
    }
    /// Active-bucket records matching `learn_ctx` (`^>$` for sentence start, else records sharing the last Han character).
    pub fn context_records(&self, learn_ctx: &str) -> impl Iterator<Item = &Record> {
        let slice: &[usize] = match ctx_bucket(learn_ctx) {
            Some(None) => self.sentence_end.as_slice(),
            Some(Some(ch)) => self.by_last_han.get(&ch).map_or(&[], Vec::as_slice),
            None => &[],
        };
        slice.iter().map(|&i| &self.records[i])
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    /// True when any record (under any key) exists for `reading`.
    pub fn has_reading(&self, reading: &[String]) -> bool {
        !self.index.is_empty() && self.index.contains_key(reading)
    }
    /// Every record of `NEWWORD` (`(reading, word, decayed_weight)`), filtered to weight ≥ `ACTIVE`
    /// when `active_only` is set, sorted heaviest first (ties by word). Used by toneless decoders.
    pub fn new_word_entries(&self, today: i64, active_only: bool) -> Vec<(&[String], &str, f64)> {
        if self.new_count == 0 {
            return Vec::new();
        }
        let mut v: Vec<(&[String], &str, f64)> = self
            .records
            .iter()
            .filter(|r| r.context == NEWWORD)
            .filter_map(|r| {
                let w = decayed(r, today);
                (!active_only || w >= ACTIVE).then_some((r.reading.as_slice(), r.word.as_str(), w))
            })
            .collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(b.1)));
        v
    }
    /// Sentence-start contexts (`^>...`) recorded under `reading`, sorted and deduplicated.
    pub fn sentence_start_contexts(&self, reading: &[String]) -> Vec<&str> {
        let mut v: Vec<&str> = self
            .index
            .get(reading)
            .map(|ix| {
                ix.iter().map(|&i| self.records[i].context.as_str()).filter(|c| c.starts_with(NEXT_PREFIX)).collect()
            })
            .unwrap_or_default();
        v.sort_unstable();
        v.dedup();
        v
    }
    /// Every word recorded for `reading` under any key (decoding enumerates these beyond PER_KEY).
    pub fn words_of(&self, reading: &[String]) -> Vec<&str> {
        let mut v: Vec<&str> = self
            .index
            .get(reading)
            .map(|ix| ix.iter().map(|&i| self.records[i].word.as_str()).collect())
            .unwrap_or_default();
        v.sort_unstable();
        v.dedup();
        v
    }
    fn find(&self, context: &str, reading: &[String], word: &str) -> Option<usize> {
        self.index
            .get(reading)?
            .iter()
            .copied()
            .find(|&i| self.records[i].context == context && self.records[i].word == word)
    }
    /// Adds `delta` to the decayed weight of (context, reading, word), creating the record if needed;
    /// returns the record as it now is.
    fn bump(&mut self, context: &str, reading: &[String], word: &str, today: i64, delta: f64) -> Record {
        self.generation = self.generation.wrapping_add(1);
        match self.find(context, reading, word) {
            Some(i) => {
                let r = &mut self.records[i];
                r.weight = decayed(r, today) + delta;
                r.day = today;
                r.clone()
            }
            None => {
                let idx = self.records.len();
                let rk = reading.to_vec();
                let bucket = self.index.entry(rk.clone()).or_default();
                if bucket.is_empty()
                    && let Some(firsts) = reading_firsts(reading)
                {
                    self.by_first.entry(firsts).or_default().push(rk);
                }
                bucket.push(idx);
                push_ctx_idx(&mut self.sentence_end, &mut self.by_last_han, context, idx);
                self.new_count += (context == NEWWORD) as usize;
                let r = Record {
                    context: context.to_string(),
                    reading: reading.to_vec(),
                    word: word.to_string(),
                    weight: delta,
                    day: today,
                };
                self.records.push(r.clone());
                r
            }
        }
    }
    /// Halves the decayed weight of (context, reading, word) if it has a record; returns the record as it now is.
    /// A re-pick halves the displaced word under the keys it is committed with and, when different, under the keys
    /// it was picked with (docs/spec/learning.md §5.5; a sentence-start single character has up to three, docs/spec/learning.md §7.1).
    pub fn halve(&mut self, context: &str, reading: &[String], word: &str, today: i64) -> Option<Record> {
        let i = self.find(context, reading, word)?;
        self.generation = self.generation.wrapping_add(1);
        let r = &mut self.records[i];
        r.weight = decayed(r, today) * 0.5;
        r.day = today;
        Some(r.clone())
    }
    /// One re-pick at commit (docs/spec/learning.md §4.1, §5.1): `context` is a full key from `context_key`, `displaced` the
    /// word shown before the pick (its weight halves if it had a record under this key). Returns the
    /// records it changed, as they now are (displaced, taught, global; at most 3): what an append
    /// writes (docs/spec/learning.md §10.3).
    pub fn teach(&mut self, context: &str, reading: &[String], word: &str, displaced: &str, today: i64) -> Vec<Record> {
        // The bare "^" is never a record key (docs/spec/learning.md §5.3; memory matches the disk, where `valid` drops it).
        // docs/spec/learning.md §5.3, §7.1: a single character learns only under a full two-character Han context or a
        // sentence-start key `^>` plus a syllable reading (not "^", not a one-character key, not `^>$` or the
        // English/digit classes); see `single_key_ok`.
        if context == SENTINEL || (is_single(word) && !single_key_ok(context)) {
            return Vec::new();
        }
        let mut touched = Vec::with_capacity(3);
        touched.extend(self.halve(context, reading, displaced, today));
        touched.push(self.bump(context, reading, word, today, 1.0));
        if is_single(word) {
            return touched; // never globalizes (docs/spec/learning.md §5.3)
        }
        // docs/spec/learning.md §5.4 globalize: ≥ 2 distinct full keys with an active record. All sentence-start keys (`NEXT_PREFIX`)
        // count as one key, as the single "^" once did. A new-word record is never a context (docs/spec/learning.md §8.3).
        let Some(ix) = self.index.get(reading) else { return touched };
        let keys: std::collections::HashSet<&str> = ix
            .iter()
            .map(|&i| &self.records[i])
            .filter(|r| {
                r.word == word
                    && r.context != GLOBAL
                    && r.context != NEWWORD
                    && !r.context.starts_with(EN_PREFIX)
                    && decayed(r, today) >= ACTIVE
            })
            .map(|r| if r.context.starts_with(NEXT_PREFIX) { NEXT_PREFIX } else { r.context.as_str() })
            .collect();
        if keys.len() >= 2 {
            let prev = self.find(GLOBAL, reading, word).map(|i| self.records[i].clone());
            let have = prev.as_ref().map_or(0.0, |r| decayed(r, today));
            let now = self.bump(GLOBAL, reading, word, today, (1.0 - have).max(0.0));
            // A global already at full weight today is unchanged: nothing to append for it.
            if prev.as_ref() != Some(&now) {
                touched.push(now);
            }
        }
        touched
    }
    /// docs/spec/learning.md §4.4: one pick from the row of an open English run, at the commit: weight + 1 under the `EN_PREFIX` key `context`.
    /// Nothing is halved and nothing globalizes. Returns the record as it now is.
    pub fn teach_en(&mut self, context: &str, reading: &[String], word: &str, today: i64) -> Record {
        debug_assert!(context.starts_with(EN_PREFIX));
        self.bump(context, reading, word, today, 1.0)
    }
    /// The decayed weight of the `EN_PREFIX` record (context, reading, word) when it is active (`ACTIVE`), else 0: what orders the row of an
    /// open English run.
    pub fn en_weight(&self, context: &str, reading: &[String], word: &str, today: i64) -> f64 {
        self.find(context, reading, word)
            .map(|i| decayed(&self.records[i], today))
            .filter(|&w| w >= ACTIVE)
            .unwrap_or(0.0)
    }
    /// Words with an active record for `reading` reachable from `context` by the docs/spec/learning.md §6.1 lookup order
    /// (exact, last character, global), with their decayed weight, and the level that answered. The
    /// first level that has any usable record answers; a word found by several records of that level
    /// keeps the highest weight. Single characters skip the last-character level (docs/spec/learning.md §5.3); a
    /// single-character record under any key but `single_key_ok`'s cannot exist (the single-character rules: teach
    /// does not make one, and load drops old ones). A synthetic key (`NEXT_PREFIX`) has no
    /// last-character level, like "^".
    pub fn lookup(&self, context: &str, reading: &[String], today: i64) -> (Level, Vec<(&str, f64)>) {
        let Some(ix) = self.index.get(reading) else { return (Level::Global, Vec::new()) };
        let last = context
            .chars()
            .next_back()
            .filter(|_| context != SENTINEL && context != GLOBAL && !context.starts_with(NEXT_PREFIX));
        let levels: [(Level, &dyn Fn(&str) -> bool); 3] = [
            (Level::Exact, &|c| c == context),
            (Level::LastChar, &|c| {
                last.is_some_and(|l| {
                    c != SENTINEL
                        && c != GLOBAL
                        && !c.starts_with(NEXT_PREFIX)
                        && !c.starts_with(EN_PREFIX)
                        && c.ends_with(l)
                })
            }),
            (Level::Global, &|c| c == GLOBAL),
        ];
        for (lv, level) in levels {
            // No last-character level for single characters. Single-character records under any
            // key but `single_key_ok`'s do not exist: teach never makes them and load drops old ones.
            let single_barred = lv == Level::LastChar;
            let mut hits: Vec<(&str, f64)> = Vec::new();
            for &i in ix {
                let r = &self.records[i];
                let w = decayed(r, today);
                if w < ACTIVE || !level(&r.context) || (single_barred && is_single(&r.word)) {
                    continue;
                }
                match hits.iter_mut().find(|h| h.0 == r.word) {
                    Some(h) => h.1 = h.1.max(w),
                    None => hits.push((r.word.as_str(), w)),
                }
            }
            if !hits.is_empty() {
                hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(b.0)));
                return (lv, hits);
            }
        }
        (Level::Global, Vec::new())
    }
    fn remove_batch(&mut self, drop: &[usize]) {
        // Apply the same swaps, then remap each bucket once without changing its tie order.
        let mut source: Vec<_> = (0..self.records.len()).collect();
        let mut dest = vec![usize::MAX; source.len()];
        for &i in drop {
            source.swap_remove(i);
            self.new_count -= usize::from(self.records.swap_remove(i).context == NEWWORD);
        }
        for (i, old) in source.into_iter().enumerate() {
            dest[old] = i;
        }
        let remap = |bucket: &mut Vec<usize>| {
            bucket.retain_mut(|i| {
                *i = dest[*i];
                *i != usize::MAX
            });
            !bucket.is_empty()
        };
        self.index.retain(|_, bucket| remap(bucket));
        self.by_first.retain(|_, readings| {
            readings.retain(|r| self.index.contains_key(r));
            !readings.is_empty()
        });
        self.by_last_han.retain(|_, bucket| remap(bucket));
        remap(&mut self.sentence_end);
    }

    fn remove_at(&mut self, mut drop: Vec<usize>) {
        if drop.is_empty() {
            return;
        }
        self.generation = self.generation.wrapping_add(1);
        // Highest first: whatever sits last is never a later victim.
        drop.sort_unstable_by(|a, b| b.cmp(a));
        let mut budget = self.records.len().saturating_mul(4);
        for (n, &i) in drop.iter().enumerate() {
            if budget == 0 {
                return self.remove_batch(&drop[n..]);
            }
            let last = self.records.len() - 1;
            for pos in [i, last] {
                let cost = match ctx_bucket(&self.records[pos].context) {
                    Some(None) => self.sentence_end.len(),
                    Some(Some(ch)) => self.by_last_han[&ch].len(),
                    None => 0,
                };
                budget = budget.saturating_sub(cost + 1);
            }
            self.new_count -= (self.records[i].context == NEWWORD) as usize;
            let key = self.records[i].reading.clone();
            let bucket = self.index.get_mut(key.as_slice()).expect("indexed");
            budget = budget.saturating_sub(bucket.len());
            bucket.retain(|&j| j != i);
            if bucket.is_empty() {
                self.index.remove(key.as_slice());
                if let Some(firsts) = reading_firsts(&key)
                    && let Some(rkeys) = self.by_first.get_mut(&firsts)
                {
                    budget = budget.saturating_sub(rkeys.len());
                    rkeys.retain(|rk| rk != &key);
                    if rkeys.is_empty() {
                        self.by_first.remove(&firsts);
                    }
                }
            }
            if i != last {
                let moved = self.index.get_mut(self.records[last].reading.as_slice()).expect("indexed");
                budget = budget.saturating_sub(moved.len());
                *moved.iter_mut().find(|j| **j == last).expect("indexed") = i;
            }
            self.remove_ctx_index(i, last);
            self.records.swap_remove(i);
        }
    }
    /// docs/spec/learning.md §9.1: removes every record of (reading, word) under every key, including SENTINEL and GLOBAL.
    pub fn forget(&mut self, reading: &[String], word: &str) {
        let drop = self
            .index
            .get(reading)
            .map_or(Vec::new(), |ix| ix.iter().copied().filter(|&i| self.records[i].word == word).collect());
        self.remove_at(drop);
    }
    /// docs/spec/learning.md §5.6: drop below PRUNE_FLOOR once decayed to `today`, then trim to CAPACITY (lowest first;
    /// among equal weights the later record goes first). New words are trimmed to NEWWORD_CAP the same way, apart
    /// from the S4 records (docs/spec/learning.md §8.3).
    pub fn prune(&mut self, today: i64) {
        let w: Vec<f64> = self.records.iter().map(|r| decayed(r, today)).collect();
        let (live, mut drop): (Vec<usize>, Vec<usize>) = (0..w.len()).partition(|&i| w[i] >= PRUNE_FLOOR);
        let (mut new, mut old): (Vec<usize>, Vec<usize>) =
            live.into_iter().partition(|&i| self.records[i].context == NEWWORD);
        drop.extend_from_slice(over_cap(&mut old, CAPACITY, &w));
        drop.extend_from_slice(over_cap(&mut new, NEWWORD_CAP, &w));
        self.remove_at(drop);
    }
    pub fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.records.clear();
        self.index.clear();
        self.by_first.clear();
        self.by_last_han.clear();
        self.sentence_end.clear();
        self.new_count = 0;
    }
}

/// The records of `live` past the `cap` heaviest (decayed weights `w`; among equal weights the later record goes
/// first); empty when `live` fits. A partition, not a sort: on a full store a save trims about one record.
fn over_cap<'a>(live: &'a mut [usize], cap: usize, w: &[f64]) -> &'a [usize] {
    if live.len() <= cap {
        return &[];
    }
    live.select_nth_unstable_by(cap, |&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
    &live[cap..]
}
