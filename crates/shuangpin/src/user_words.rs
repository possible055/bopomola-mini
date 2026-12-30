use crate::keys::TONE_MARKS;
use crate::pinyin_table::CANONICAL_BODIES;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

pub const FILE_NAME: &str = "user-words.tsv";
const HEADER: &str = "#shanjie-userwords v1";
const HEADER_PREFIX: &str = "#shanjie-userwords v";
pub const MAX_BYTES: usize = 1 << 20;
pub const MAX_WORDS: usize = 5_000;
/// Every word of a reading is one more entry for each path of the beam at each key.
pub const MAX_PER_READING: usize = 32;
pub const WORD_MIN: usize = 2;
pub const WORD_MAX: usize = 8;

/// A word the user added, with one syllable for each character. User text, so never `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct Entry {
    pub reading: Vec<String>,
    pub word: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryError {
    Word,
    Count {
        chars: usize,
        syllables: usize,
    },
    /// Position of the first syllable that does not exist.
    Syllable(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertError {
    Duplicate,
    ReadingFull,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileError {
    /// Written by a later version.
    Newer,
    Invalid,
}

/// The character a word stores for `c`. A compatibility ideograph looks the same as an ordinary character, so the two the lexicon has become
/// that character; the twelve in the block without a decomposition stay, and the others are refused.
fn stored_char(c: char) -> Option<char> {
    match c as u32 {
        0xFA0C => Some('\u{5140}'),
        0xFA0D => Some('\u{55C0}'),
        0xFA0E | 0xFA0F | 0xFA11 | 0xFA13 | 0xFA14 | 0xFA1F | 0xFA21 | 0xFA23 | 0xFA24 | 0xFA27..=0xFA29 => Some(c),
        0x3007 | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0x20000..=0x2A6DF | 0x2A700..=0x2EBEF | 0x30000..=0x3134F => {
            Some(c)
        }
        _ => None,
    }
}

/// The toneless body of a syllable, `None` when it is not a Mandarin syllable with at most one tone mark at its end.
fn body_of(syllable: &str) -> Option<&'static str> {
    let body = TONE_MARKS[1..].iter().find_map(|m| syllable.strip_suffix(m)).unwrap_or(syllable);
    CANONICAL_BODIES.binary_search(&body).ok().map(|i| CANONICAL_BODIES[i])
}

impl Entry {
    /// `reading` has its syllables separated by one space.
    pub fn new(reading: &str, word: &str) -> Result<Entry, EntryError> {
        let word: String = word.chars().map(stored_char).collect::<Option<_>>().ok_or(EntryError::Word)?;
        let chars = word.chars().count();
        if !(WORD_MIN..=WORD_MAX).contains(&chars) {
            return Err(EntryError::Word);
        }
        let reading: Vec<String> = reading.split(' ').filter(|s| !s.is_empty()).map(String::from).collect();
        if let Some(i) = reading.iter().position(|s| body_of(s).is_none()) {
            return Err(EntryError::Syllable(i));
        }
        if reading.len() != chars {
            return Err(EntryError::Count { chars, syllables: reading.len() });
        }
        Ok(Entry { reading, word })
    }
}

/// The words the user added, oldest first.
pub struct UserWords {
    list: Vec<Entry>,
    /// Positions in `list` of each reading, oldest first.
    by_reading: HashMap<Vec<String>, Vec<usize>>,
    /// Position of the first word of each reading, by the toneless body of the reading's first syllable.
    by_first_body: HashMap<&'static str, Vec<usize>>,
    max_len: usize,
    generation: u64,
}

pub struct Parsed {
    pub words: UserWords,
    /// 1-based number of the first line that was not loaded.
    pub bad_line: Option<usize>,
}

fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Default for UserWords {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            by_reading: HashMap::new(),
            by_first_body: HashMap::new(),
            max_len: 0,
            generation: next_generation(),
        }
    }
}

impl UserWords {
    /// Reads a file, leaving out the lines that are not valid. A byte order mark and CR line ends are accepted.
    pub fn parse(bytes: &[u8]) -> Result<Parsed, FileError> {
        let text = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
        let mut lines = text.split(|&b| b == b'\n').map(|l| l.strip_suffix(b"\r").unwrap_or(l));
        let header = lines.next().unwrap_or_default();
        if header != HEADER.as_bytes() {
            let version = header.strip_prefix(HEADER_PREFIX.as_bytes()).unwrap_or_default();
            let newer = !version.is_empty() && version.iter().all(u8::is_ascii_digit);
            return Err(if newer { FileError::Newer } else { FileError::Invalid });
        }
        let mut words = UserWords::default();
        let mut bad_line = None;
        for (i, line) in lines.enumerate().filter(|(_, l)| !l.is_empty()) {
            let entry = std::str::from_utf8(line)
                .ok()
                .and_then(|l| l.split_once('\t'))
                .and_then(|(reading, word)| Entry::new(reading, word).ok());
            let loaded = entry.is_some_and(|e| matches!(words.insert(e), Ok(()) | Err(InsertError::Duplicate)));
            if !loaded && bad_line.is_none() {
                bad_line = Some(i + 2);
            }
        }
        Ok(Parsed { words, bad_line })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = format!("{HEADER}\n");
        for e in &self.list {
            out.push_str(&e.reading.join(" "));
            out.push('\t');
            out.push_str(&e.word);
            out.push('\n');
        }
        out.into_bytes()
    }

    pub fn insert(&mut self, entry: Entry) -> Result<(), InsertError> {
        if self.has(&entry.reading, &entry.word) {
            return Err(InsertError::Duplicate);
        }
        if self.list.len() >= MAX_WORDS {
            return Err(InsertError::Full);
        }
        if self.by_reading.get(&entry.reading).is_some_and(|at| at.len() >= MAX_PER_READING) {
            return Err(InsertError::ReadingFull);
        }
        self.push(entry);
        Ok(())
    }

    fn push(&mut self, entry: Entry) {
        let at = self.by_reading.entry(entry.reading.clone()).or_default();
        if at.is_empty()
            && let Some(body) = body_of(&entry.reading[0])
        {
            self.by_first_body.entry(body).or_default().push(self.list.len());
        }
        at.push(self.list.len());
        self.max_len = self.max_len.max(entry.reading.len());
        self.list.push(entry);
        self.generation = next_generation();
    }

    /// Whether the word was in the list.
    pub fn remove(&mut self, reading: &[String], word: &str) -> bool {
        if !self.has(reading, word) {
            return false;
        }
        for e in std::mem::take(self).list {
            if e.reading != reading || e.word != word {
                self.push(e);
            }
        }
        true
    }

    /// Every word, oldest first.
    pub fn entries(&self) -> &[Entry] {
        &self.list
    }

    /// Positions in `entries` of the words of `reading`, newest first.
    pub fn of_reading(&self, reading: &[String]) -> impl Iterator<Item = usize> + '_ {
        self.by_reading.get(reading).into_iter().flatten().rev().copied()
    }

    /// The words of `reading`, newest first.
    pub fn words(&self, reading: &[String]) -> impl Iterator<Item = &str> {
        self.of_reading(reading).map(|i| self.list[i].word.as_str())
    }

    /// The readings whose first syllable is `body` in any tone.
    pub fn readings_from(&self, body: &str) -> impl Iterator<Item = &[String]> {
        self.by_first_body.get(body).into_iter().flatten().map(|&i| self.list[i].reading.as_slice())
    }

    pub fn has(&self, reading: &[String], word: &str) -> bool {
        self.words(reading).any(|w| w == word)
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Length of the longest word, 0 without one.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Different for every content this process has had; never 0.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(parsed: &Parsed) -> Vec<(String, &str)> {
        parsed.words.entries().iter().map(|e| (e.reading.join(" "), e.word.as_str())).collect()
    }

    #[test]
    fn files_load_their_valid_lines_and_name_the_first_bad_one() {
        let ok = "#shanjie-userwords v1\nㄌㄧㄣˊ ㄩˋ ㄊㄧㄥˊ\t林郁庭\nㄊㄧㄢ ㄕㄤ˙\t天上\n";
        let two = vec![("ㄌㄧㄣˊ ㄩˋ ㄊㄧㄥˊ".to_string(), "林郁庭"), ("ㄊㄧㄢ ㄕㄤ˙".to_string(), "天上")];
        for text in
            [ok.to_string(), format!("\u{FEFF}{}", ok.replace('\n', "\r\n")), format!("{ok}\nㄊㄧㄢ ㄕㄤ˙\t天上")]
        {
            let parsed = UserWords::parse(text.as_bytes()).ok().unwrap();
            assert_eq!((words(&parsed), parsed.bad_line), (two.clone(), None));
            assert_eq!(parsed.words.to_bytes(), ok.as_bytes());
        }
        for bad in
            ["ㄌㄧㄣˊ\t林", "ㄌㄧㄣˊ ㄩˋ\t林a", "ㄌㄧㄣˊ\t林郁", "ㄌㄧㄣˊ ㄅㄨㄥˋ\t林郁", "ㄌㄧㄣˊ ˋㄩ\t林郁", "林郁"]
        {
            let text = ok.replacen("ㄊㄧㄢ", &format!("{bad}\nㄊㄧㄢ"), 1);
            let parsed = UserWords::parse(text.as_bytes()).ok().unwrap();
            assert_eq!((words(&parsed), parsed.bad_line), (two.clone(), Some(3)), "{bad}");
        }
        for (header, want) in [
            ("#shanjie-userwords v2\n", FileError::Newer),
            ("#shanjie-userwords v1x\n", FileError::Invalid),
            ("", FileError::Invalid),
        ] {
            assert_eq!(UserWords::parse(header.as_bytes()).err(), Some(want));
        }
    }

    #[test]
    fn entries_are_checked_and_limited() {
        let err = |reading: &str, word: &str| Entry::new(reading, word).err();
        assert_eq!(err("ㄌㄧㄣˊ ㄅㄨㄥˋ", "林郁"), Some(EntryError::Syllable(1)));
        assert_eq!(err("ㄌㄧㄣˊ ㄩˋ", "林郁庭"), Some(EntryError::Count { chars: 3, syllables: 2 }));
        assert_eq!(err("ㄌㄧㄣˊ", "林"), Some(EntryError::Word));
        assert_eq!(err("ㄌㄧㄣˊ ㄌㄜˋ", "\u{F9F4}樂"), Some(EntryError::Word), "a compatibility ideograph");
        assert_eq!(Entry::new("ㄨˋ ㄌㄧˋ", "\u{FA0C}立").ok().unwrap().word, "\u{5140}立");

        let mut list = UserWords::default();
        let nth = |i: u32| format!("林{}", char::from_u32(0x4E00 + i).unwrap());
        for i in 0..MAX_PER_READING as u32 {
            list.insert(Entry::new("ㄌㄧㄣˊ ㄩˋ", &nth(i)).ok().unwrap()).unwrap();
        }
        let more = |word: &str| Entry::new("ㄌㄧㄣˊ ㄩˋ", word).ok().unwrap();
        assert_eq!(list.insert(more(&nth(0))), Err(InsertError::Duplicate));
        assert_eq!(list.insert(more("林郁")), Err(InsertError::ReadingFull));
        let reading = more("林郁").reading;
        assert!(list.remove(&reading, &nth(3)) && !list.remove(&reading, &nth(3)));
        list.insert(more("林郁")).unwrap();
        let newest: Vec<&str> = list.of_reading(&reading).take(2).map(|i| list.entries()[i].word.as_str()).collect();
        assert_eq!(newest, ["林郁", nth(31).as_str()]);
        assert_eq!(list.readings_from("ㄌㄧㄣ").count(), 1);
    }
}
