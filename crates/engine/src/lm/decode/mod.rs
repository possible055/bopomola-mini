mod beam;
mod history;
mod pattern;
mod pool;
mod toneless;
mod toneless_span;
mod zhuyin;

pub use beam::{decode, decode_from, decode_from_fuzzy_scored};
pub use history::{POOL_RECUR_GAMMA, POOL_RECUR_MIN_CHARS, RECUR_BETA, RECUR_CHARS, RecurGrams, history};
pub use pattern::{DELTA_ABBR, PATTERN_READINGS, PATTERN_WORDS, PATTERN_WORDS_PENALIZED, decode_segment_pattern};
pub(crate) use pattern::{PatternDecodeCache, decode_segment_pattern_cached, decode_segment_pattern_flagged};
pub(in crate::lm) use pool::Source;
pub use pool::{Sinit, SinitLayer, pool_order, rerank_pool, rerank_pool_among};
pub use toneless::decode_segment_toneless;
pub(crate) use toneless::{TonelessDecodeCache, decode_segment_toneless_cached};
pub(crate) use toneless_span::flypy_sstart_layer;
pub use toneless_span::{DecodedTonelessWord, ScoredToneless, toneless_to_scored};
pub(in crate::lm) use toneless_span::{
    TonelessItem, TonelessScore, TonelessScoreCfg, TonelessScoreEnv, cmp_bg_hit, newword_toneless_item,
    toneless_span_items, top_k_sorted,
};
pub use zhuyin::decode_segment_fuzzy;
pub(crate) use zhuyin::{ZhuyinDecodeCache, decode_segment_fuzzy_cached};

use crate::Error;
use crate::learn::Learner;
use crate::lm::{CappedLexicon, Ctx, Lm, Scoring};
use crate::trigram::TriCtx;
use crate::user_words::{User, UserWords};

fn beam_indices<T>(candidates: &[T], limit: usize, score: impl Fn(&T) -> f64) -> Vec<usize> {
    if limit == 0 {
        return Vec::new();
    }
    let mut order: Vec<_> = (0..candidates.len()).collect();
    top_k_sorted(&mut order, limit, |&i, &j| {
        score(&candidates[j]).partial_cmp(&score(&candidates[i])).unwrap_or(std::cmp::Ordering::Equal).then(i.cmp(&j))
    });
    order
}

/// How a decoded segment ends: the sentence end, or the transition into a fixed word on its right.
#[derive(Clone, Copy)]
pub enum End<'a> {
    Eos,
    /// `delta` is the fixed word's demotion (0.0 for none).
    Next {
        word: &'a str,
        lp: f64,
        delta: f64,
    },
}

/// A word of a decoded path: the text, the lp it was scored with, its demotion delta, the count of syllables it covers (`.3`), the
/// fuzzy-sound marker (`.4`, docs/spec/decoder.md §6.5): the word was read through the fuzzy-sound alternative of a span
/// with no unknown syllable. The decoder sets the marker from the word's `Source`, never from the delta or the scores, and a learning
/// boost does not take it off. And the SINIT marker (`.5`, docs/spec/learning.md §7.2): a sentence-start single character
/// (rule 10) the decoder matched under `Sinit::Lift`: `Some((lp0, gain))`, the lp the word has without the lift and how much the lift added to the
/// path's score (the word's term lifted minus unlifted, 0 when its lp was not below its reading's best). Its recorded lp (`.1`) is lifted to its
/// reading's best, above its own best lp without being a learned boost. The engine turns a path with the marker into the path the `Sinit::Off`
/// decode would have (lp0, score minus the gain) before it enters the pool (`Engine::sinit_unlift`).
/// And the mixed-word marker (`.6`, docs/spec/decoder.md §4.7): the word is the Han part of a mixed word, put out through the edge of `MixedEdges`. Its
/// recorded lp is the whole score of the edge (the best ordinary path over its syllables plus the bonus) and its delta 0: it has no word term of its own.
pub type DecodedWord<'a> = (crate::WordBuf<'a>, f64, f64, usize, bool, Option<(f64, f64)>, bool);

/// docs/spec/decoder.md §4.7: what the edge of a mixed word adds to the score of the best ordinary path over the same syllables (log10, the unit of the lexicon
/// scores). Chosen on the grid {0.5, 1, 2, 3, 4, 6} by the two scans of docs/spec/english-mixed.md §14; always above 0, so the edge never ties with that path.
pub const MIXED_BONUS: f64 = 2.0;

/// docs/spec/decoder.md §4.7: the mixed words that may start the segment: each (the syllables its Han part covers from the segment's start, the Han part), and
/// the bonus (`MIXED_BONUS`; another value only from the engine's evaluation hook). The caller decides that the segment stands right behind the English part.
pub type MixedEdges<'e, 'a> = (&'e [(usize, &'a str)], f64);

/// Mixed-word edges for toneless Flypy decoding: `(syllable_count, han_part, toned_reading)` and bonus (`MIXED_BONUS`).
pub type TonelessMixedEdges<'e, 'a> = (&'e [(usize, &'a str, &'a [String])], f64);

/// A path: total score and its words.
pub type Scored<'a> = (f64, Vec<DecodedWord<'a>>);

/// A path with a fuzzy word is a fuzzy path.
pub fn fuzzy_path(ws: &[DecodedWord]) -> bool {
    ws.iter().any(|w| w.4)
}

pub(super) struct Hyp<'a> {
    pub(super) score: f64,
    pub(super) surface: String,
    pub(super) words: Vec<DecodedWord<'a>>,
    /// Cached lexicon positions parallel to `words` when Zhuyin prefix DP caching is active (`None` if any word is a non-lexicon fresh new word).
    pub(super) word_pos: Vec<Option<usize>>,
    /// Pattern mode only: `Lexicon` reading index of each word in `words` (empty in non-pattern decode).
    pub(super) word_readings: Vec<usize>,
    /// The two history words (docs/spec/decoder.md §3.4): `prev` the one before `last`, `None` when unknown.
    pub(super) prev: Option<u32>,
    pub(super) last: Option<u32>,
    pub(super) ctx: Ctx,
    /// The stored trigram context (`prev`, `last`), looked up once per hypothesis; always `None` when the table is not in use.
    pub(super) tri: Option<TriCtx>,
    /// True when any word along this path received a learned boost (`was_boosted`).
    pub(super) boosted: bool,
}

/// Learned boost (docs/spec/learning.md §5.3, §6.1, §6.2): which records may boost is decided by `Learner::lookup` (single
/// characters only at the exact full two-character key, or at sentence start under `^>` plus the next syllable's reading, rule 10). A learned word scores
/// `best of its reading + eps * w / (w + 1)`, eps being 6.0 (V1) or 10.0 (V2) at the exact and last-character
/// levels and `LEARN_EPS_GLOBAL` (0, `Learn::eps_global`) at the global level, for weight `w`
/// (so a heavier record outranks a lighter one: a re-pick halves the displaced word), never
/// less than its own score. The boost enters the score only through `(1 - lambda) * lp` and the
/// backoff term, so the bigram's liking for the common word survives a small value. Measured on the
/// mirror run of eval/learn/cases.tsv (core/tests/engine_learn.rs, 2026-10-05; same-context sentences
/// that follow a re-pick of the pair's other word, key reachable): 2.0 learned 4 of 10, 4.0 learned
/// 8 of 10, 6.0 and 8.0 learned 9 of 10 (smallest value that gets there). The unlearned
/// remainder is a 3-syllable word winning over the taught 2-syllable one.
/// Not for a rule 10 record (a single character at sentence start, docs/spec/learning.md §7): with a semantic correction job the decode that
/// builds the pool ignores it (`Sinit::Off`) and a second one only finds the learned path (`Sinit::Lift`; the preference is the job's `EPS_SINIT_FINE` / `EPS_SINIT_MID` / `EPS_SINIT_COARSE` term);
/// without a job it has no effect at all (rule 10).
pub const LEARN_EPS: f64 = 6.0;
/// Boost size for the global level only (docs/spec/learning.md §5.4): enough to break a near tie, not to override a confident
/// language model. 0 switches the level off (docs/spec/learning.md §6.2, §13.1): with the word-class
/// term (S2k) every value tried from 0.1 to 0.5 turned at least one correct common sentence wrong, because
/// the class model leaves some of them near ties (`global_eps_table`). Global records are still written.
pub const LEARN_EPS_GLOBAL: f64 = 0.0;
/// docs/spec/learning.md §7.4, the fine key's learning term in the semantic correction's fused score (the key is `^>` plus the next
/// three syllables, or two and `$`): `EPS_SINIT_FINE * (b_i - b_0)` with `b_i = w / (w + 1)` of the sentence-start single character candidate `i` starts with; both signs
/// (a learned anchor is also held against a better-scoring unlearned candidate). 4: the size of the fine key (offline projections over the first candidates only, no colloquial term; a single size 4 had learned the teach-once rows, error report rows 31 and 163 and 代你保管), kept
/// for the key that tells 代你保管 from 帶你保護自己. Shared by the three strengths (learning is
/// not the strength of the semantic correction). Without a rerank job a rule 10 record has no effect.
pub const EPS_SINIT_FINE: f64 = 4.0;
/// The mid key's learning term (`^>` plus the next two syllables), used only when the stretch has no fine-key record: `EPS_SINIT_MID * max(b_i - b_0, 0)`, and only for a
/// candidate the rerank model scores above the anchor (`ll_i > ll_0`), else 0. 4: the size of the fine key, gated by the model because two
/// syllables do not tell 代你保管 from 帶你保護自己.
pub const EPS_SINIT_MID: f64 = 4.0;
/// The coarse key's learning term (`^>` plus the next syllable), used only when the stretch has no mid- or fine-key record: `EPS_SINIT_COARSE * max(b_i - b_0, 0)`,
/// and only for a candidate the rerank model scores above the anchor (`ll_i > ll_0`), else 0. 2: the same projections; the coarse key alone does not
/// tell 再加一 from 在家睡覺 (a confirmation run), so it only lifts where the model already leans the same way, and half the mid size.
pub const EPS_SINIT_COARSE: f64 = 2.0;

/// What decoding needs to apply learning: the learner, the text just before the segment (only its
/// last two characters matter) and today's day number. The decoded path borrows new words (new-word B) from the
/// learner, so the learner lives as long as the lexicon borrow of the result.
#[derive(Clone, Copy)]
pub struct Learn<'a> {
    pub learner: &'a Learner,
    pub before: &'a str,
    /// The first syllable right of the segment (`None`: the segment ends the composition). A word that
    /// ends the segment is followed by it; under the sentence-start key the reading of the next syllable
    /// is part of the key (sentence-start key).
    pub after: Option<&'a str>,
    pub today: i64,
    /// ε of the global level: `LEARN_EPS_GLOBAL` in production; the integration tests sweep it through
    /// `Engine::set_eps_global` (a feature or cfg(test) cannot reach integration tests, and it is one
    /// float read per hypothesis key).
    pub eps_global: f64,
    /// What a rule 10 record does (SINIT): `Sinit::Off` for every decode that builds a result (with a rerank job or without: the record has no effect
    /// without a job), `Sinit::Lift` for the second decode that finds the learned path.
    pub sinit: Sinit,
    /// The words the user added, `None` without one.
    pub user: Option<&'a UserWords>,
}

impl<'a> Learn<'a> {
    pub fn user(&self) -> Option<User<'a>> {
        Some(User { words: self.user?, learner: self.learner, today: self.today })
    }
}

/// lm.decode generalized to a segment: `start` is the word before the segment (`<s>` for a sentence),
/// `end` the closing term. Best first; `Err(NoPath)` when nothing covers the segment. `scoring` is a `Scoring` (from
/// `Lm::scoring`) or a bare lambda.
pub fn decode_segment<'a>(
    lex: &'a CappedLexicon,
    syls: &[String],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
) -> Result<Vec<Scored<'a>>, Error> {
    decode_segment_learned(lex, syls, lm, scoring, start, end, beam, None, true)
}

/// `decode_segment` with learning (docs/spec/learning.md §6.2). With `learn` `None`, or a learner without a record for a
/// span's reading, the arithmetic is exactly that of the unlearned decoder. New words (docs/spec/learning.md §8.4) are
/// enumerated on their reading whatever the context, after the lexicon's entries, scored `newword_score` of their
/// decayed weight (no S4 boost, no demotion; the model sees them like a pack word it never saw), unless the
/// lexicon already has that word under that reading. `demote` switches the
/// lexicon's demotion table on (a delta is subtracted from the word's term, after learning; lp, the
/// backoff and the entries tried are unchanged) or off (bit-identical to a lexicon without the table).
///
/// Trigram level (a profile whose table is loaded, docs/spec/decoder.md §3.4): the state is the last two words, so paths
/// are recombined on (surface, previous word, last word). `start` is the history (u, v) of the first word: `<s>` is (`<s>`, `<s>`),
/// any other word is (unknown, that word), so the first word is scored by the bigram alone. The closing term uses the table too:
/// `Eos` and `End::Next` are scored from (second last word, last word); a segment of one word has the start word as the second last,
/// except that a one-word segment with an unknown start (`start` is not `<s>`) closes with the bigram (slice A2 (b'): u is unknown there too).
/// A learned-boosted entry skips both the Kneser-Ney substitution and the table (the learned-boost exception of docs/spec/decoder.md §3.3: the table's
/// back-off weight would shrink the boost the same way).
#[allow(clippy::too_many_arguments)]
pub fn decode_segment_learned<'a>(
    lex: &'a CappedLexicon,
    syls: &[String],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
) -> Result<Vec<Scored<'a>>, Error> {
    decode_segment_fuzzy(
        lex,
        syls,
        lm,
        scoring,
        start,
        end,
        beam,
        learn,
        demote,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        None,
        None,
    )
}
