use crate::flypy::{FirstKeyBodies, FlySeg, TonelessIndex, reading_matches_segs, strip_tone};
use crate::learn::{Learner, newword_score};
pub use bopomola_shuangpin::user_words::{
    Entry, FILE_NAME, FileError, MAX_BYTES, MAX_PER_READING, UserWords, WORD_MIN,
};

/// The score (log10, as in the lexicon) of a word of the user, one the lexicon has below it included. Upstream measured it: every added word
/// could be typed at -1.5, and -1.0 broke more correct sentences.
pub const SCORE: f64 = -1.5;

/// The words of the user as a decode reads them, with what learning knows of the same words.
#[derive(Clone, Copy)]
pub struct User<'a> {
    pub words: &'a UserWords,
    pub learner: &'a Learner,
    pub today: i64,
}

/// Whether two readings are the same without tones.
pub fn same_sound(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| strip_tone(x) == strip_tone(y))
}

/// A word of the user that fits what was typed in Double Pinyin, which has no tones.
pub struct Typed<'a> {
    /// Its position in `UserWords::entries`.
    pub at: usize,
    pub reading: &'a [String],
    pub word: &'a str,
    pub score: f64,
}

impl<'a> User<'a> {
    /// `SCORE`, or the score of the same word learned by the engine when that is higher.
    pub fn score_of(&self, reading: &[String], word: &str) -> f64 {
        self.learner.new_word_weight(reading, word, self.today).map_or(SCORE, |w| newword_score(w).max(SCORE))
    }

    /// The words of `reading` with their scores, newest first.
    pub fn of_reading(&self, reading: &[String]) -> Vec<(&'a str, f64)> {
        self.words.words(reading).map(|w| (w, self.score_of(reading, w))).collect()
    }

    /// The newest words for exactly `segs` that a decode tries.
    pub fn tried(&self, segs: &[FlySeg]) -> Vec<Typed<'a>> {
        self.fitting(segs, MAX_PER_READING, |r| reading_matches_segs(r, segs))
    }

    /// All of the words for exactly `segs`.
    pub fn listed(&self, segs: &[FlySeg]) -> Vec<Typed<'a>> {
        self.fitting(segs, usize::MAX, |r| reading_matches_segs(r, segs))
    }

    /// The newest words for `segs` and one more syllable, of which only the first key is typed.
    pub fn with_tail(&self, segs: &[FlySeg], key: char, tl: &TonelessIndex, fkb: &FirstKeyBodies) -> Vec<Typed<'a>> {
        self.fitting(segs, MAX_PER_READING, |r| tl.reading_matches_segs_and_tail(r, segs, key, fkb))
    }

    /// The newest words that go on after `segs` and the syllable of `key`.
    pub fn longer(
        &self,
        segs: &[FlySeg],
        key: Option<char>,
        tl: &TonelessIndex,
        fkb: &FirstKeyBodies,
    ) -> Vec<Typed<'a>> {
        self.fitting(segs, MAX_PER_READING, |r| tl.reading_has_prefix_segs(r, segs, key, fkb))
    }

    /// The best score of the words that sound like `reading`.
    pub fn best(&self, reading: &[String]) -> Option<f64> {
        let entries = self.words.entries();
        self.words
            .readings_from(strip_tone(reading.first()?))
            .filter(|r| same_sound(r, reading))
            .flat_map(|r| self.words.of_reading(r))
            .map(|i| self.score_of(&entries[i].reading, &entries[i].word))
            .reduce(f64::max)
    }

    fn fitting(&self, segs: &[FlySeg], limit: usize, fits: impl Fn(&[String]) -> bool) -> Vec<Typed<'a>> {
        let words = self.words;
        let entries = words.entries();
        let bodies = segs.first().map_or(&[][..], FlySeg::bodies);
        let mut at: Vec<usize> = bodies
            .iter()
            .flat_map(|b| words.readings_from(b))
            .filter(|r| fits(r))
            .flat_map(|r| words.of_reading(r))
            .collect();
        at.sort_unstable_by(|a, b| b.cmp(a));
        at.truncate(limit);
        at.into_iter()
            .map(|i| {
                let e = &entries[i];
                Typed { at: i, reading: &e.reading, word: &e.word, score: self.score_of(&e.reading, &e.word) }
            })
            .collect()
    }
}
