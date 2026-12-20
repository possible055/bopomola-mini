use crate::lm::Lm;
use std::collections::HashSet;

/// The last `RECUR_CHARS` Unicode scalar values of the left context are what the recurrence set is built from (docs/spec/decoder.md §4.6: the long-context set and the chat sets were measured with 64).
pub const RECUR_CHARS: usize = 64;
/// The weight (log10, the n-gram score's scale) of one recurring adjacent pair on a path. The long-context set's two halves chose 2 and 3, and the
/// typo reports are 0/0 at 2 (docs/spec/decoder.md §4.6).
pub const RECUR_BETA: f64 = 2.0;
/// The extra weight (log10, the n-gram score's scale) of one recurring pair on the n-gram score of a semantic correction pool candidate
/// (docs/spec/semantic-rerank.md §3.1.1); with the decoder's `RECUR_BETA` a pair weighs 4 there. The exploration slice recur-rerank (research
/// repository) measured 2 on both long-context development sets.
pub const POOL_RECUR_GAMMA: f64 = 2.0;
/// The pool weight applies only when the left context holds at least this many Unicode scalar values after the `RECUR_CHARS` cut
/// (docs/spec/semantic-rerank.md §3.1.1): at 32 the typo reports were row for row unchanged in the same exploration slice.
pub const POOL_RECUR_MIN_CHARS: usize = 32;

/// The adjacent character pairs of the left context's last `RECUR_CHARS` characters (both characters Han), and how many scalar values that cut
/// held. Private fields, no `Debug`/`Display`, no read access to either: what is observable is the number of pairs (`len`) and the pool weight of one
/// string (`pool_bonus`). `Default` is the empty set of a context of 0 characters.
#[derive(Default)]
pub struct RecurGrams {
    pub(in crate::lm) pairs: HashSet<(char, char)>,
    /// The scalar values of the context after the `RECUR_CHARS` cut (0 to `RECUR_CHARS`); `pool_bonus` compares it with `POOL_RECUR_MIN_CHARS`.
    chars: usize,
}

impl RecurGrams {
    /// The pairs of `text`'s last `RECUR_CHARS` characters of which both characters are Han (`learn::is_han`, the test `context_key` uses).
    pub fn from_text(text: &str) -> RecurGrams {
        let cs: Vec<char> = text.chars().rev().take(RECUR_CHARS).collect::<Vec<_>>().into_iter().rev().collect();
        let han = crate::learn::is_han;
        RecurGrams {
            pairs: cs.windows(2).filter(|w| han(w[0]) && han(w[1])).map(|w| (w[0], w[1])).collect(),
            chars: cs.len(),
        }
    }
    /// docs/spec/semantic-rerank.md §3.1.1: what a pool candidate whose shown text is `surface` gains on its n-gram score,
    /// `POOL_RECUR_GAMMA` times the positions of `surface` whose adjacent pair is in the set, when the context held at least `POOL_RECUR_MIN_CHARS`
    /// scalar values after the cut; else 0 (an empty set gives 0 too).
    pub fn pool_bonus(&self, surface: &str) -> f64 {
        if self.chars < POOL_RECUR_MIN_CHARS {
            return 0.0;
        }
        POOL_RECUR_GAMMA * self.hits(surface) as f64
    }
    pub fn len(&self) -> usize {
        self.pairs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
    /// Adjacent pairs of `s` in the set.
    pub(super) fn hits(&self, s: &str) -> usize {
        let mut it = s.chars();
        let Some(mut p) = it.next() else { return 0 };
        it.filter(|&c| {
            let hit = self.pairs.contains(&(p, c));
            p = c;
            hit
        })
        .count()
    }
}

/// docs/spec/decoder.md §4.3: the word that conditions the first word of a composition with no fixed word on its left.
/// `left` is the stored context (`context_key` result, at most 2 Han characters, "" for none). Tries
/// the whole of `left`, then its last character; the first one with bigram history in the model wins.
/// None: `<s>`. A word without history still has a class (S2k), so it could condition through the class
/// term; it is not used, because S2k phase one was measured with this rule (a change is a new experiment).
pub fn history<'a>(left: &'a str, lm: &Lm) -> &'a str {
    let last = left.char_indices().next_back().map_or(0, |(i, _)| i);
    [left, &left[last..]].into_iter().find(|w| !w.is_empty() && lm.ctx_of(lm.word_id(w)).idx.is_some()).unwrap_or("<s>")
}
