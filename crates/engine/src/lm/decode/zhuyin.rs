use super::beam::decode_segment_impl;
use super::history::RecurGrams;
use super::{End, Learn, MixedEdges, Scored, Sinit};
use crate::Error;
use crate::lm::{CappedLexicon, Ctx, Lm, Profile, Scoring};
use crate::trigram::TriCtx;

/// `decode_segment_learned` with fuzzy input (docs/spec/decoder.md §6.2). `fuzzy` holds the sound-pair bits 0-3: a
/// word may also be read through one syllable replaced by its fuzzy-sound alternative, scored `delta_sound` lower (the engine and the app
/// always pass `fuzzy::DELTA_SOUND`; another value is for the evaluation CLI, docs/spec/decoder.md §6.1). A syllable the lexicon does not have is
/// read through its adjacent-key alternatives (`fuzzy::DELTA_ADJACENT` lower), whatever bits 0-4 say: the switch only decides
/// whether such a syllable is accepted when typed. Bit 5 (docs/spec/decoder.md §6) changes which table: with it alone the one-symbol
/// alternatives (`fuzzy::DELTA_ONE_SYM` lower, up to `fuzzy::ONE_SYM_SINGLE_TOTAL` words for a syllable alone), with it and bit 4 the adjacent ones first
/// and the one-symbol ones they do not hold after them. Without bit 5 the one-symbol table is never read. With `fuzzy` 0 and only known syllables the
/// arithmetic is exactly that of `decode_segment_learned` before this existed.
#[allow(clippy::too_many_arguments)]
pub fn decode_segment_fuzzy<'a>(
    lex: &'a CappedLexicon,
    syls: &[String],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
    fuzzy: u32,
    delta_sound: f64,
    recur: Option<&RecurGrams>,
    tone3: Option<(&[crate::tone3::Pos], f64)>,
    mixed: Option<MixedEdges<'_, 'a>>,
) -> Result<Vec<Scored<'a>>, Error> {
    Ok(decode_segment_impl(
        lex,
        syls,
        lm,
        scoring,
        start,
        end,
        beam,
        learn,
        demote,
        fuzzy,
        delta_sound,
        recur,
        tone3,
        mixed,
        None,
        None,
    )?
    .into_iter()
    .map(|(s, _, _)| s)
    .collect())
}

/// Composition-scoped prefix DP cache for Zhuyin (`decode_segment_fuzzy`).
/// Holds user input/candidate strings: never derives `Debug` (R2).
#[derive(PartialEq, Eq)]
pub(super) struct ZhuyinCacheTag {
    pub(super) capped_ptr: usize,
    pub(super) lex_ptr: usize,
    pub(super) lm_ptr: usize,
    pub(super) lam_bits: u64,
    pub(super) profile: Option<Profile>,
    pub(super) start: String,
    pub(super) beam: usize,
    pub(super) demote: bool,
    pub(super) boost: Option<(usize, usize, u64)>,
    pub(super) reading_active: bool,
    pub(super) fuzzy: u32,
    pub(super) delta_sound_bits: u64,
    pub(super) recur: Option<(usize, u64)>,
    pub(super) tone3_delta_bits: Option<u64>,
    pub(super) neutral_delta_bits: u64,
    pub(super) learn_present: bool,
    pub(super) learn_ptr: usize,
    pub(super) before_tail: String,
    pub(super) learn_today: i64,
    pub(super) learn_eps_bits: u64,
    pub(super) learn_gen: u64,
    /// 0 without words of the user.
    pub(super) user_gen: u64,
    pub(super) sinit: Sinit,
}

/// Source reference for a cached Zhuyin DP word: either a lexicon entry position or a word of the user or learned new word
/// resolved back to `&'a str` from `learn.user` or `learn.learner.new_words(&syls[start..start + l], learn.today)`.
pub(super) enum CachedWordRef {
    Lex(usize),
    Fresh { start: usize, word: String },
}

/// `(word_ref, lp, delta, syllables, sound, sinit_mark)`
pub(super) type CachedZhuyinWord = (CachedWordRef, f64, f64, usize, bool, Option<(f64, f64)>);

pub(in crate::lm) struct CachedZhuyinHyp {
    pub(super) score: f64,
    pub(super) surface: String,
    pub(super) words: Vec<CachedZhuyinWord>,
    pub(super) prev: Option<u32>,
    pub(super) last: Option<u32>,
    pub(super) ctx: Ctx,
    pub(super) tri: Option<TriCtx>,
    pub(super) boosted: bool,
}

#[derive(Default)]
pub(crate) struct ZhuyinDecodeCache {
    pub(super) tag: Option<ZhuyinCacheTag>,
    pub(super) after: Option<String>,
    /// Full `(syllable, tone3::Pos)` sequence from the last cached decode (`len == old_n >= cols.len()`).
    pub(super) syls: Vec<(String, Option<crate::tone3::Pos>)>,
    /// Cached DP columns `1..=cols.len()` (index `c` holds column `c + 1`).
    pub(in crate::lm) cols: Vec<Vec<CachedZhuyinHyp>>,
    /// Per-column lookahead depth (`0`, `1`, or `3`) into `syls[col..]` / `after` when `sentence_start` ran.
    pub(super) lookahead: Vec<u8>,
}

impl ZhuyinDecodeCache {
    pub(crate) fn clear(&mut self) {
        self.tag = None;
        self.after = None;
        self.syls.clear();
        self.cols.clear();
        self.lookahead.clear();
    }
}

/// Lossless composition-cached equivalent of `decode_segment_fuzzy`: reuses DP prefix columns across
/// incremental keystrokes and returns bit-for-bit identical scores and paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_segment_fuzzy_cached<'a>(
    lex: &'a CappedLexicon,
    syls: &[String],
    lm: &Lm,
    scoring: impl Into<Scoring>,
    start: &str,
    end: End<'_>,
    beam: usize,
    learn: Option<&Learn<'a>>,
    demote: bool,
    fuzzy: u32,
    delta_sound: f64,
    recur: Option<&RecurGrams>,
    recur_gen: u64,
    tone3: Option<(&[crate::tone3::Pos], f64)>,
    mixed: Option<MixedEdges<'_, 'a>>,
    cache: &mut ZhuyinDecodeCache,
) -> Result<Vec<Scored<'a>>, Error> {
    Ok(decode_segment_impl(
        lex,
        syls,
        lm,
        scoring,
        start,
        end,
        beam,
        learn,
        demote,
        fuzzy,
        delta_sound,
        recur,
        tone3,
        mixed,
        None,
        Some((cache, recur_gen)),
    )?
    .into_iter()
    .map(|(s, _, _)| s)
    .collect())
}
