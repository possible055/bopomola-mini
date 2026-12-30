use super::{Scored, fuzzy_path};

/// The fuzzy-sound rule of the semantic correction (docs/spec/decoder.md §6.5), the one function the engine's rerank job
/// and the evaluation CLI both use. From the decoder's n-best (one path per surface): `None` when the n-gram first path is a fuzzy path
/// (a rescue: no rerank, the segment shows the n-gram first) or `topk` is 0 (nothing to rerank), otherwise the indices into the n-best of
/// the first `topk` paths that are not fuzzy paths, in n-best order (all of them if fewer; the n-gram first is the first). Without a
/// fuzzy-sound bit no word is a fuzzy word, so this is the first `topk` indices, as before.
pub fn rerank_pool(best: &[Scored<'_>], topk: usize) -> Option<Vec<usize>> {
    rerank_pool_among(best, topk, |_| true)
}

/// `rerank_pool` of the paths that `may` allows, by their index; the first path must be one of them.
pub fn rerank_pool_among(best: &[Scored<'_>], topk: usize, may: impl Fn(usize) -> bool) -> Option<Vec<usize>> {
    if fuzzy_path(&best.first()?.1) {
        return None;
    }
    let pool: Vec<usize> =
        best.iter().enumerate().filter(|&(i, (_, ws))| !fuzzy_path(ws) && may(i)).map(|(i, _)| i).take(topk).collect();
    (!pool.is_empty()).then_some(pool)
}

/// The longest layer of sentence-start records a stretch hits (docs/spec/learning.md §7.4): the stretch uses that layer only, the three never add up.
/// `Coarse` is also the default (no `b`, no term).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SinitLayer {
    #[default]
    Coarse,
    Mid,
    Fine,
}

/// What the decoder does with a sentence-start single character it finds a record for (rule 10, docs/spec/learning.md §7.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sinit {
    /// A job runs and this decode only finds the best path that starts with the learned character (docs/spec/learning.md §7.3): the character's lp is lifted to
    /// the best lp of its reading (never lower than its own) and it is scored by the ordinary path (`prob_tri`), the word carrying the SINIT marker
    /// (`DecodedWord`). The score of a path is still its `Sinit::Off` score plus the marker's gain; the engine unlifts it before use.
    Lift,
    /// Rule 10 records are ignored: the entry is scored as if it had none. Every decode that builds a result is this one (with a job: the pool, the n-gram
    /// scores, the anchor and the display before the rerank, docs/spec/learning.md §7.2; without a job the record has no effect, docs/spec/learning.md §7.6).
    Off,
}

/// docs/spec/semantic-rerank.md §3.1.1: the order of a semantic correction pool after the context recurrence weight. `ng` are the pool's n-gram
/// scores and `bonus` each candidate's `RecurGrams::pool_bonus`, both in the decoder's order; `masked` is `tinylm::manual_mask` of that same order
/// (made with the decoder's first candidate as the base; a missing entry is false). `None` (keep the pool as it is) when there are fewer than two
/// candidates, every bonus is 0, the two lists differ in length, any `ng + bonus` is not finite, or the new first candidate is masked (the weight
/// never puts a candidate that takes out a manual or protected word first). Else the indices into the decoder's order, best first (`ng + bonus`
/// descending, ties in the decoder's order: `f64::total_cmp`, then the index, a total order), and the scores `ng + bonus` in that order. The
/// engine's rerank job and the evaluation CLI both call this one function.
pub fn pool_order(ng: &[f64], bonus: &[f64], masked: &[bool]) -> Option<(Vec<usize>, Vec<f64>)> {
    if ng.len() < 2 || ng.len() != bonus.len() || bonus.iter().all(|&b| b == 0.0) {
        return None;
    }
    let s: Vec<f64> = ng.iter().zip(bonus).map(|(a, b)| a + b).collect();
    if !s.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    if masked.get(order[0]) == Some(&true) {
        return None;
    }
    let scores = order.iter().map(|&i| s[i]).collect();
    Some((order, scores))
}

/// One reading a span's words are looked up under (fuzzy input, docs/spec/decoder.md §6.2).
pub(in crate::lm) struct Source {
    /// The entry positions of the reading in the lexicon (`None`: the typed reading is no lexicon reading).
    pub(in crate::lm) range: Option<std::ops::Range<usize>>,
    /// The colloquial rows of the typed reading (docs/spec/decoder.md §8.7): entries like the typed reading's, read only with the switch on; no new words.
    pub(in crate::lm) colloq: bool,
    /// Taken off the score of every word of this source (`fuzzy::DELTA_*`; 0 for the exact reading).
    pub(in crate::lm) pen: f64,
    /// The reading's syllables when it is a tolerant one (what learning is looked up under); `None` for the typed one.
    pub(in crate::lm) names: Option<Vec<String>>,
    /// The fuzzy-word marker (docs/spec/decoder.md §6.5): a tolerant source of a span with no unknown syllable, i.e. a fuzzy-sound
    /// alternative. An adjacent-key or one-symbol source (a span with an unknown syllable) and the typed reading are not.
    pub(in crate::lm) sound: bool,
    /// A tolerant source's words (entry positions), already chosen; unused for the exact one.
    pub(in crate::lm) picked: Vec<usize>,
    /// Pattern mode only: extra entry positions kept because the learner has records for them (usable only when the path's
    /// context hits a learned record, `extra = true`). Always empty in zhuyin mode.
    pub(in crate::lm) extra_picked: Vec<usize>,
    /// Pattern mode only: best lexicon score across matching readings with penalty <= this source's, so a learned word under
    /// a lower-scoring tone reading can outrank a higher-scoring tone reading of the same toneless span. `None` in zhuyin mode.
    pub(in crate::lm) span_best: Option<f64>,
    /// Pattern mode only: reading index in `Lexicon` (`base.key_of(r)` gives its toned Bopomofo syllables). `None` in zhuyin mode.
    pub(in crate::lm) reading_idx: Option<usize>,
}
