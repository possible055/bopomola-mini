use crate::language::zhuyin::fuzzy::{FUZZY_ADJACENT, FUZZY_SOUND};

/// Initial (21), medial (3), final (13) symbols in the layout's column order.
pub(crate) const SYMBOLS: &str = "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦ";
pub(crate) const KEYS_STANDARD: &str = "1qaz2wsxedcrfv5tgbyhnujm8ik,9ol.0p;/-";
pub(crate) const KEYS_ETEN: &str = "bpmfdtnlvkhg7c,./j;'sexuaorwiqzy890-=";
/// Tone marks for tone 1..5 (tone 1 is unmarked).
pub(crate) const TONE_MARKS: [&str; 5] = ["", "ˊ", "ˇ", "ˋ", "˙"];
pub(crate) const TONE_KEYS_STANDARD: [char; 4] = ['6', '3', '4', '7'];
pub(crate) const TONE_KEYS_ETEN: [char; 4] = ['2', '3', '4', '1'];
/// Standard-layout keys that type a Zhuyin symbol in Chinese and a punctuation mark in English.
pub(crate) const DUAL_PUNCT_STANDARD: [char; 5] = [',', '.', ';', '/', '-'];

/// The characters an English run or token holds; any other character ends the run.
pub(crate) fn is_english_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || DUAL_PUNCT_STANDARD.contains(&c)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Standard,
    Eten,
    Flypy,
    /// Toneless continuous Hanyu Pinyin (`docs/spec/pinyin.md`).
    Pinyin,
}

impl Layout {
    fn keys(self) -> &'static str {
        match self {
            Layout::Standard => KEYS_STANDARD,
            Layout::Eten => KEYS_ETEN,
            Layout::Flypy | Layout::Pinyin => "",
        }
    }
    fn tone_keys(self) -> &'static [char; 4] {
        match self {
            Layout::Standard => &TONE_KEYS_STANDARD,
            Layout::Eten => &TONE_KEYS_ETEN,
            Layout::Flypy | Layout::Pinyin => &['\0'; 4],
        }
    }
    /// (column 0 initial / 1 medial / 2 final, symbol) of an unshifted key.
    pub fn symbol_of(self, key: char) -> Option<(usize, char)> {
        let i = self.keys().chars().position(|c| c == key)?;
        let sym = SYMBOLS.chars().nth(i)?;
        Some((
            if i < 21 {
                0
            } else if i < 24 {
                1
            } else {
                2
            },
            sym,
        ))
    }
    /// Tone index 1..=4 (marks ˊˇˋ˙) of an unshifted key; space is handled by the caller.
    pub(crate) fn tone_of(self, key: char) -> Option<usize> {
        self.tone_keys().iter().position(|&c| c == key).map(|i| i + 1)
    }
    /// Mark (ˊˇˋ˙) of a tone key; `None` for any other key (Space, tone 1, is the caller's).
    pub(crate) fn key_tone_mark(self, key: char) -> Option<char> {
        self.tone_of(key).and_then(|i| TONE_MARKS[i].chars().next())
    }
    /// Inverse of `symbol_of`, for building key presses from a reading.
    pub fn key_of_symbol(self, sym: char) -> Option<char> {
        let i = SYMBOLS.chars().position(|c| c == sym)?;
        self.keys().chars().nth(i)
    }
    /// Key of a tone mark (ˊˇˋ˙); `None` for anything else (tone 1 uses the space bar, and layouts without tone keys return `None`).
    pub fn key_of_tone(self, mark: char) -> Option<char> {
        let i = TONE_MARKS[1..].iter().position(|m| m.starts_with(mark))?;
        let k = self.tone_keys()[i];
        (k != '\0').then_some(k)
    }
}

/// The fuzzy flags the decoder, the window and the learning guard read (docs/spec/decoder.md §6.1): the Eten layout has no standard
/// keyboard rows, so it never reads the adjacent-key bit; Double Pinyin (`Layout::Flypy`) only applies the four sound pairs (`FUZZY_SOUND`);
/// every other bit, and the standard layout, as set.
pub fn effective_fuzzy_for(layout: Layout, flags: u32) -> u32 {
    match layout {
        Layout::Standard => flags,
        Layout::Eten => flags & !FUZZY_ADJACENT,
        Layout::Flypy => flags & FUZZY_SOUND,
        Layout::Pinyin => 0,
    }
}
