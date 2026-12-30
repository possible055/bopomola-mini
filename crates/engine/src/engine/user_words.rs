use super::Engine;
use super::composition::Pred;
use super::jobs::next_generation;
use crate::learn::Learner;
use crate::lm::{DecodedTonelessWord, DecodedWord};
use crate::user_words::{User, UserWords, WORD_MIN};
use std::sync::Arc;

/// A word on a path and where it stands: its first syllable, the word, and its reading where the keys leave that open (Double Pinyin; else none).
pub(in crate::engine) type Placed<'a> = (usize, &'a str, &'a [String]);

fn placed<'a>(words: impl Iterator<Item = (&'a str, usize, &'a [String])>) -> Vec<Placed<'a>> {
    let mut next = 0;
    words
        .map(|(word, syllables, reading)| {
            let from = next;
            next += syllables;
            (from, word, reading)
        })
        .collect()
}

pub(in crate::engine) fn placed_of<'a>(path: &'a [DecodedWord]) -> Vec<Placed<'a>> {
    placed(path.iter().map(|w| (w.0.as_str(), w.3, &[][..])))
}

pub(in crate::engine) fn placed_of_toneless<'a>(path: &'a [DecodedTonelessWord<'_>]) -> Vec<Placed<'a>> {
    placed(path.iter().map(|(w, reading)| (w.0.as_str(), w.3, &reading[..])))
}

/// Whether a path has every one of `own`, the words of the user on the first path, at the same place. The rerank chooses only among such
/// paths, so it changes what stands beside a word of the user and never the word.
pub(in crate::engine) fn keeps<'a>(own: &[Placed<'a>], path: impl FnOnce() -> Vec<Placed<'a>>) -> bool {
    own.is_empty() || {
        let path = path();
        own.iter().all(|w| path.contains(w))
    }
}

/// `None` without a word, so that everything is as if there were no such list.
pub(in crate::engine) fn used(words: &UserWords) -> Option<&UserWords> {
    (!words.is_empty()).then_some(words)
}

impl Engine {
    /// Replaces the words of the user. Like `set_learning_read`, it leaves what is on the screen: the next decode reads them.
    pub(crate) fn set_user_words(&mut self, words: Arc<UserWords>) {
        if self.user_words.generation() == words.generation() {
            return;
        }
        self.user_words = words;
        self.drop_derived();
    }

    /// Drops every decode, job and prediction made from words that are read no more.
    pub(in crate::engine) fn drop_derived(&mut self) {
        self.clear_decode_caches();
        self.invalidate();
        self.pred_owed = false;
        self.pred_job = None;
        self.pred_gen = next_generation();
        self.pred_live.store(self.pred_gen, std::sync::atomic::Ordering::Relaxed);
    }

    /// The learner that decoding reads: the empty one while `set_learning_read` hides what was learned. The words of the user are no learned
    /// record: they are read in every program.
    pub(in crate::engine) fn decode_learner(&self) -> &Learner {
        if self.learning_read { &self.learner } else { &self.no_learner }
    }

    pub(in crate::engine) fn user(&self, today: i64) -> Option<User<'_>> {
        Some(User { words: used(&self.user_words)?, learner: self.decode_learner(), today })
    }

    pub(in crate::engine) fn is_user_word(&self, reading: &[String], word: &str) -> bool {
        self.user_words.has(reading, word)
    }

    pub(in crate::engine) fn user_lp(&self, reading: &[String], word: &str, today: i64) -> Option<f64> {
        self.user(today).filter(|u| u.words.has(reading, word)).map(|u| u.score_of(reading, word))
    }

    /// What a word scores where nothing was taught: `row`, its score in the lexicon, or as a word of the user when that is more.
    pub(in crate::engine) fn untaught_lp(
        &self,
        reading: &[String],
        word: &str,
        row: Option<f64>,
        today: i64,
    ) -> Option<f64> {
        self.user_lp(reading, word, today).into_iter().chain(row).reduce(f64::max)
    }

    /// Those of `path` that are words of the user. `typed`: the syllables of the path, for one that has no readings.
    pub(in crate::engine) fn own_words<'a>(&self, mut path: Vec<Placed<'a>>, typed: &[String]) -> Vec<Placed<'a>> {
        path.retain(|&(from, word, reading)| {
            let typed = typed.get(from..from + word.chars().count());
            Some(reading).filter(|r| !r.is_empty()).or(typed).is_some_and(|r| self.is_user_word(r, word))
        });
        path
    }

    /// The items of a prediction row stand before everything else in the window it opens with, so the words of the user over the typed syllables
    /// go in among them: behind what was learned, before the first item that starts no earlier. The word added last comes first.
    pub(in crate::engine) fn user_words_into_row(&self, rows: &mut Vec<Pred>, longest: usize) {
        let Some(user) = used(&self.user_words).filter(|_| !rows.is_empty()) else { return };
        for l in (WORD_MIN..=user.max_len().min(longest).min(self.cursor)).rev() {
            let start = self.cursor - l;
            let key = &self.syls[start..self.cursor];
            let own: Vec<&str> =
                user.words(key).filter(|w| !rows.iter().any(|p| p.weight > 0.0 && p.word == *w)).collect();
            rows.retain(|p| p.reading.len() != l || !own.contains(&p.word.as_str()));
            let at = rows.iter().position(|p| p.weight <= 0.0 && p.start >= start).unwrap_or(rows.len());
            let item = |w: &str| Pred {
                word: w.to_string(),
                reading: key.to_vec(),
                start,
                key: String::new(),
                weight: 0.0,
                from_next: false,
            };
            rows.splice(at..at, own.into_iter().map(item));
        }
    }
}
