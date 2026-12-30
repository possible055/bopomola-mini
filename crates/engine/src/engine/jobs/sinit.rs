use crate::ManualSet;
use crate::colloquial::Colloquial;
use crate::engine::jobs::rerank::JobWord;
use crate::lm::{DecodedWord, RecurGrams, Scored, SinitLayer, fuzzy_path, pool_order};
use crate::tinylm::{RerankLevel, TinyLm, manual_mask};

/// docs/spec/learning.md §7.4: `b` of a path, the weight of the learned sentence-start character it starts with (the literal first character of its
/// text, whatever words the path cuts it into); 0 when it starts with none.
pub(in crate::engine) fn sinit_b(path: &[DecodedWord], chars: &[(char, f64)]) -> f64 {
    let first = path.first().and_then(|w| w.0.chars().next());
    first.and_then(|c| chars.iter().find(|x| x.0 == c)).map_or(0.0, |x| x.1)
}

/// What `sinit_swap` did to a pool.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::engine) enum Swap {
    /// The lifted n-best has no path without a fuzzy word that starts with a learned character: nothing to put in, the pool is as it was.
    Missing,
    /// The first such path is in the pool already (a path with the same text).
    Kept,
    /// That path was not in the pool: it was added to `best` and replaced the pool's last path.
    In,
}

/// A path of a `Sinit::Lift` decode as the unlifted decode (`Sinit::Off`) would have it: the lifted word back to the lp it has without the lift
/// and the score without what the lift added to it (the word's marker holds both, `DecodedWord`). The marker stays on the word.
pub(in crate::engine) fn sinit_unlift<'a>(path: &Scored<'a>) -> Scored<'a> {
    let gain: f64 = path.1.iter().filter_map(|w| w.5).map(|m| m.1).sum();
    (
        path.0 - gain,
        path.1
            .iter()
            .map(|(w, lp, delta, n, fuzzy, mark, mixed)| {
                (w.clone(), mark.map_or(*lp, |m| m.0), *delta, *n, *fuzzy, *mark, *mixed)
            })
            .collect(),
    )
}

pub(in crate::engine) fn text_of(path: &[DecodedWord]) -> String {
    path.iter().map(|w| w.0.as_str()).collect()
}

/// docs/spec/learning.md §7.3: makes sure the pool (`rerank_pool`'s indices into the unlifted n-best `best`, two paths at least) holds the best path that
/// starts with a learned sentence-start character and has no fuzzy word, found in `lifted`, the n-best of the decode that lifts the learned
/// characters (the lift only finds it; the path comes into `best` unlifted, with the score and the lps of the unlifted decode, `sinit_unlift`).
/// A path outside the pool takes the place of the pool's last path, never of the first: the pool has two paths at least, so its last one is not
/// the n-gram's first.
pub(in crate::engine) fn sinit_swap<'a>(
    best: &mut Vec<Scored<'a>>,
    lifted: &[Scored<'a>],
    pool: &mut [usize],
    chars: &[(char, f64)],
) -> Swap {
    match lifted.iter().find(|(_, ws)| !fuzzy_path(ws) && sinit_b(ws, chars) > 0.0) {
        None => Swap::Missing,
        Some((_, ws)) if pool.iter().any(|&i| text_of(&best[i].1) == text_of(ws)) => Swap::Kept,
        Some(path) => {
            best.push(sinit_unlift(path));
            *pool.last_mut().expect("a pool has two paths") = best.len() - 1;
            Swap::In
        }
    }
}

pub(in crate::engine) fn sinit_b_toneless(path: &[crate::lm::DecodedTonelessWord<'_>], chars: &[(char, f64)]) -> f64 {
    let first = path.first().and_then(|(w, _)| w.0.chars().next());
    first.and_then(|c| chars.iter().find(|x| x.0 == c)).map_or(0.0, |x| x.1)
}

pub(in crate::engine) fn sinit_unlift_toneless<'a>(
    path: &crate::lm::ScoredToneless<'a>,
) -> crate::lm::ScoredToneless<'a> {
    let gain: f64 = path.1.iter().filter_map(|(w, _)| w.5).map(|m| m.1).sum();
    (
        path.0 - gain,
        path.1
            .iter()
            .map(|(w, r)| ((w.0.clone(), w.5.map_or(w.1, |m| m.0), w.2, w.3, w.4, w.5, w.6), r.clone()))
            .collect(),
    )
}

pub(in crate::engine) fn text_of_toneless(path: &[crate::lm::DecodedTonelessWord<'_>]) -> String {
    path.iter().map(|(w, _)| w.0.as_str()).collect()
}

pub(in crate::engine) fn sinit_swap_toneless<'a>(
    best: &mut Vec<crate::lm::ScoredToneless<'a>>,
    lifted: &[crate::lm::ScoredToneless<'a>],
    pool: &mut [usize],
    chars: &[(char, f64)],
) -> Swap {
    match lifted.iter().find(|(_, ws)| !ws.iter().any(|(w, _)| w.4) && sinit_b_toneless(ws, chars) > 0.0) {
        None => Swap::Missing,
        Some((_, ws)) if pool.iter().any(|&i| text_of_toneless(&best[i].1) == text_of_toneless(ws)) => Swap::Kept,
        Some(path) => {
            best.push(sinit_unlift_toneless(path));
            *pool.last_mut().expect("a pool has two paths") = best.len() - 1;
            Swap::In
        }
    }
}

/// docs/spec/decoder.md §7 and docs/spec/semantic-rerank.md §3.1.1: what a job's stretch keeps of its pool `cands` (the decoder's order, after
/// `sinit_swap`) with the n-gram scores `ng`: the manual mask with `cands[0]` (the decoder's first) as the base (`used`, the readings that path used, is
/// asked for only when `manual` has words; `alone`: no text touches the stretch), each candidate's pool weight (`RecurGrams::pool_bonus`; all 0 without `recur`), and `lm::pool_order` of the
/// three (empty: not reordered).
pub(in crate::engine) fn pool_lists(
    cands: &[&str],
    ng: &[f64],
    used: impl FnOnce() -> Vec<String>,
    (manual, alone): (&ManualSet, bool),
    recur: Option<&RecurGrams>,
    mixed: Option<&str>,
) -> (Vec<bool>, Vec<f64>, Vec<usize>) {
    let mut masked =
        if manual.is_empty() { vec![false; cands.len()] } else { manual_mask(&used(), cands, manual, alone) };
    // docs/spec/decoder.md §7: the Han part of a mixed word the decoder's first path took through the edge (it starts the stretch) is protected for this job
    // only, by the rule of `manual_mask`: a candidate that does not hold it there cannot be chosen.
    if let Some(han) = mixed {
        masked.iter_mut().zip(cands).for_each(|(m, c)| *m |= !c.starts_with(han));
    }
    let bonus: Vec<f64> = cands.iter().map(|c| recur.map_or(0.0, |r| r.pool_bonus(c))).collect();
    let order = pool_order(ng, &bonus, &masked).map_or_else(Vec::new, |(o, _)| o);
    (masked, bonus, order)
}

/// Whether the text beside a stretch makes it part of a sentence, which punctuation and nothing do not. Spaces are passed over.
pub(in crate::engine) fn touches(beside: Option<char>) -> bool {
    beside.is_some_and(char::is_alphanumeric)
}

/// What the sentence-start single-character learning (SINIT, docs/spec/learning.md §7) did in the current decode, counted for the
/// evaluation replay only (`Engine::sinit_stats`): reset with the job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SinitStats {
    /// Stretches sent to the semantic correction that have a rule 10 record for their first syllable under the key the stretch starts with.
    pub stretches: usize,
    /// Of those, the stretches whose pool got a learned path swapped in (docs/spec/learning.md §7.3; the path comes from the lifted decode, unlifted).
    pub swaps: usize,
    /// Of those, the stretches whose lifted n-best has no non-fuzzy path starting with a learned character (nothing to swap in).
    pub missing: usize,
    /// Stretches where the lift brought the n-gram's first-second margin under tau, from tau or more. Always 0 now:
    /// the pool and its scores are the unlifted decode's, so the lift cannot open the gate (kept so the replay's `sinit:` line has its five numbers).
    pub tau_opened: usize,
}

/// One free stretch of a rerank job (docs/spec/semantic-rerank.md §6.1). Owned data only. Every per-candidate list is in the decoder's order
/// (the pool after `sinit_swap`); `order` says how the rerank sees them.
pub(in crate::engine) struct Stretch {
    /// Index in `Engine::path` of the stretch's first word.
    pub(in crate::engine) at: usize,
    /// The first `TOPK` paths of the n-best: (word, lp, demotion delta, syllables, SINIT marker), as `path` holds them. `paths[0]` is what `path` holds at
    /// `at..at + len` when the job is made; apply checks that it still does (docs/spec/semantic-rerank.md §6.2).
    pub(in crate::engine) paths: Vec<Vec<JobWord>>,
    /// Their n-gram scores (the decoder's, without `bonus`).
    pub(in crate::engine) ng: Vec<f64>,
    /// docs/spec/semantic-rerank.md §3.1.1: each path's context recurrence weight on the pool (`RecurGrams::pool_bonus` of its text; all 0 when the
    /// term does not apply). Numbers made from the recurrence set when the job is made; the set itself never goes into a job.
    pub(in crate::engine) bonus: Vec<f64>,
    /// `lm::pool_order` of `ng`, `bonus` and `masked`: the index in `paths` of the rerank's k-th candidate. Empty: the rerank sees the decoder's order.
    pub(in crate::engine) order: Vec<usize>,
    /// `tinylm::manual_mask` of the paths with `paths[0]` as the base (docs/spec/decoder.md §7), made once when the job is made.
    pub(in crate::engine) masked: Vec<bool>,
    /// Precomputed `broken_curated_counts` in decoder order (zero at `view[0]`).
    pub(in crate::engine) broken_curated: Vec<u16>,
    /// Their SINIT weights `b_i = w / (w + 1)` (docs/spec/learning.md §7.4): the record weight of the sentence-start single character the candidate starts with, else 0,
    /// of the records of `layer`. All 0 for almost every stretch.
    pub(in crate::engine) b: Vec<f64>,
    /// The longest layer the stretch has a record under (fine `^>` plus the next three syllables, mid the next two, coarse the next one), so `b` is that layer's
    /// (docs/spec/learning.md §7.4; the layers are never added).
    pub(in crate::engine) layer: SinitLayer,
    /// Index in `paths` currently shown in `Engine::path` (`0` normally; non-zero when `refresh_lm` tentatively
    /// reused a previous rerank choice to prevent X→Y→X flicker while the new rerank runs).
    pub(in crate::engine) shown: usize,
    /// The shown text between the previous stretch of the job (or the composition's start) and this one: fixed words, and the
    /// n-gram text of stretches left out of the job.
    pub(in crate::engine) gap: String,
    pub(in crate::engine) omit_eos: bool,
}

/// Given previously displayed words `(start_syl, end_syl, word)` covering `[0..prev_total)` (only called when
/// the previous display incorporated a rerank choice), returns the index in `top` whose prefix over
/// `[start..stop.min(prev_total))` matches the previously displayed text, preferring `0` when `top[0]` matches.
pub(in crate::engine) fn pick_tentative_shown(
    prev: &[(usize, usize, String)],
    start: usize,
    stop: usize,
    prev_total: usize,
    top: &[&Scored<'_>],
) -> usize {
    let prefix_end = stop.min(prev_total);
    if prefix_end <= start || top.len() < 2 {
        return 0;
    }
    let mut prev_text = String::new();
    let mut covered = start;
    for (ws, we, w) in prev {
        if *we <= start {
            continue;
        }
        if *ws >= prefix_end {
            break;
        }
        if *ws != covered {
            return 0;
        }
        if *we > prefix_end {
            let need = prefix_end - covered;
            if w.chars().count() != *we - *ws {
                return 0;
            }
            prev_text.extend(w.chars().take(need));
            covered = prefix_end;
            break;
        }
        prev_text.push_str(w);
        covered = *we;
    }
    if covered != prefix_end || prev_text.is_empty() {
        return 0;
    }
    let want_len = prefix_end - start;
    let matches_prefix = |ws: &[crate::lm::DecodedWord<'_>]| -> bool {
        let mut s = 0usize;
        let mut text = String::new();
        for w in ws {
            if s >= want_len {
                break;
            }
            if s + w.3 > want_len {
                let need = want_len - s;
                if w.0.chars().count() != w.3 {
                    return false;
                }
                text.extend(w.0.chars().take(need));
                s = want_len;
                break;
            }
            text.push_str(&w.0);
            s += w.3;
        }
        s == want_len && text == prev_text
    };
    if matches_prefix(&top[0].1) {
        return 0;
    }
    for (idx, (_, ws)) in top.iter().enumerate().skip(1) {
        if matches_prefix(ws) {
            return idx;
        }
    }
    0
}

/// PROP-3AB-RERANK-PRED (docs/spec/semantic-rerank.md §6.1): whether `RerankJob::run` is sure to keep the stretch's first path without running the
/// small model and with no side effect: the pool is in the decoder's order (a reordered pool scores `ng + bonus` with another anchor) and
/// `TinyLm::stretch_skips_confident` holds for its scores, SINIT weights and candidates.
pub(in crate::engine) fn stretch_is_confident_noop(
    s: &Stretch,
    model: &TinyLm,
    params: (f64, f64, f64),
    colloquial: Option<&Colloquial>,
    level: RerankLevel,
) -> bool {
    if s.shown != 0 || !s.order.is_empty() {
        return false;
    }
    let char_lens: Vec<usize> = s.paths.iter().map(|p| p.iter().map(|w| w.0.chars().count()).sum()).collect();
    let words: Vec<Vec<&str>> = match colloquial {
        Some(_) => s.paths.iter().map(|p| p.iter().map(|w| w.0.as_str()).collect()).collect(),
        None => Vec::new(),
    };
    model.stretch_skips_confident(&s.ng, &s.b, &char_lens, params, colloquial.map(|co| (co, words.as_slice())), level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WordBuf;
    use crate::tinylm::tests::fixtures::{Store, random_file_with_vocab};

    #[test]
    fn stretch_is_confident_noop_returns_false_when_shown_is_nonzero() {
        let model = TinyLm::parse(&random_file_with_vocab(Store::Int8, 1, 2, 16, 32, &['我', '們', '你', '好'], 1))
            .expect("toy tinylm");
        let params = (1.0, 2.0, 0.0);
        let mut s = Stretch {
            at: 0,
            paths: vec![
                vec![("我們".to_string(), 0.0, 0.0, 2, false, false)],
                vec![("你好".to_string(), 0.0, 0.0, 2, false, false)],
            ],
            ng: vec![0.0, -5.0],
            bonus: vec![0.0, 0.0],
            order: Vec::new(),
            masked: vec![false, false],
            broken_curated: Vec::new(),
            b: vec![0.0, 0.0],
            layer: SinitLayer::Coarse,
            shown: 0,
            gap: String::new(),
            omit_eos: false,
        };
        assert!(stretch_is_confident_noop(&s, &model, params, None, RerankLevel::Standard));
        s.shown = 1;
        assert!(!stretch_is_confident_noop(&s, &model, params, None, RerankLevel::Standard));
    }

    #[test]
    fn pick_tentative_shown_matches_prefix_across_word_boundary() {
        let dw = |w: &'static str, n: usize| (WordBuf::from(w), 0.0, 0.0, n, false, None, false);
        let prev = vec![(0, 2, "他知".to_string()), (2, 3, "道".to_string())];
        let p0 = (-1.0, vec![dw("他", 1), dw("只", 1), dw("道理", 2)]);
        let p1 = (-2.0, vec![dw("他", 1), dw("知", 1), dw("道理", 2)]);
        let top = [&p0, &p1];
        assert_eq!(pick_tentative_shown(&prev, 0, 4, 3, &top), 1);

        let mixed = (-2.0, vec![dw("他", 1), dw("知", 1), dw("ab道", 2)]);
        let top_mixed = [&p0, &mixed];
        assert_eq!(pick_tentative_shown(&prev, 0, 4, 3, &top_mixed), 0);
    }
}
