use crate::ManualSet;
use crate::engine::jobs::{Choice, JobWord, Stretch, pool_lists};
use crate::engine::*;
use crate::learn::SENTINEL;
use crate::lm::{CappedLexicon, RecurGrams, SinitLayer};
use crate::tinylm::tests::fixtures::{Store, random_file_v6, random_file_with_vocab};
use crate::tinylm::{RerankLevel, TinyLm, manual_mask};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

#[cfg(test)]
mod pool_recur_tests {
    use super::*;
    use crate::lm::EPS_SINIT_FINE;

    const VOCAB: &[char] = &['我', '們', '你', '好', '都', '他', '照', '趙', '兆', '甲', '去', '人', '的', '嗎', '丙'];

    fn toy() -> Arc<TinyLm> {
        static MODEL: OnceLock<Arc<TinyLm>> = OnceLock::new();
        Arc::clone(MODEL.get_or_init(|| {
            for seed in 1u64..=10_000 {
                let m = TinyLm::parse(&random_file_with_vocab(Store::Int8, 1, 2, 16, 32, VOCAB, seed)).unwrap();
                let ll0 = m.ll_many(&[("", "我們"), ("", "你好"), ("", "我好")]).unwrap();
                let ll1 = m.ll_many(&[("", "我們好"), ("", "我都好"), ("", "我們他")]).unwrap();
                let ll2 = m.ll_many(&[("", "我好"), ("", "他去"), ("", "你好")]).unwrap();
                let ll3 = m.ll_many(&[("我們", "的嗎"), ("我們", "人去"), ("你好", "人去"), ("你好", "的嗎")]).unwrap();
                let ll4 = m.ll_many(&[("", "我們他去"), ("", "我們你好")]).unwrap();
                let alpha = 10.0 / (ll2[0] - ll2[2]);
                if ll0[2] > ll0[0]
                    && ll0[2] > ll0[1]
                    && ll1[1] > ll1[0]
                    && ll1[1] > ll1[2]
                    && (ll2[0] - ll2[2]).abs() > 0.05
                    && (-1.0 + alpha * ll2[0]) > (-2.0 + alpha * ll2[1])
                    && ll3[0] > ll3[1]
                    && ll3[2] > ll3[3]
                    && ll4[0] != ll4[1]
                {
                    return Arc::new(m);
                }
            }
            panic!("failed to construct deterministic toy TinyLm meeting test premises");
        }))
    }
    /// The recurrence set of `pairs` behind 32 ASCII letters: a context of at least `POOL_RECUR_MIN_CHARS` scalar values.
    fn grams(pairs: &str) -> RecurGrams {
        RecurGrams::from_text(&format!("{}{pairs}", "a".repeat(32)))
    }
    /// The toy model's LL of each text under the empty key (what a job with no left text scores with).
    fn ll(texts: &[&str]) -> Vec<f64> {
        toy().ll_many(&texts.iter().map(|t| ("", *t)).collect::<Vec<_>>()).unwrap()
    }
    #[allow(clippy::too_many_arguments)]
    fn stretch(
        texts: &[&str],
        ng: &[f64],
        b: &[f64],
        layer: SinitLayer,
        used: &[&str],
        manual: &ManualSet,
        g: Option<&RecurGrams>,
    ) -> Stretch {
        let (masked, bonus, order) =
            pool_lists(texts, ng, || used.iter().map(|s| s.to_string()).collect(), manual, g, None);
        Stretch {
            at: 0,
            paths: texts.iter().map(|t| vec![(t.to_string(), 0.0, 0.0, t.chars().count(), false, false)]).collect(),
            ng: ng.to_vec(),
            bonus,
            order,
            masked,
            broken_curated: Vec::new(),
            b: b.to_vec(),
            layer,
            shown: 0,
            gap: String::new(),
        }
    }
    /// docs/spec/decoder.md §7: the Han part of a mixed word the decoder's first path took protects itself for the one job: the candidates that do not
    /// start with it are masked (so is one that holds it elsewhere), and without it (`None`: the same texts with no English part before them) none is.
    #[test]
    fn the_mixed_word_masks_for_its_job_only() {
        let (cands, ng, manual) = (["恤是", "敘事", "續恤", "恤事"], [0.0, -1.0, -2.0, -3.0], ManualSet::default());
        assert_eq!(pool_lists(&cands, &ng, Vec::new, &manual, None, Some("恤")).0, [false, true, true, false]);
        assert_eq!(pool_lists(&cands, &ng, Vec::new, &manual, None, None).0, [false; 4]);
    }
    fn job(s: Stretch, params: (f64, f64, f64)) -> RerankJob {
        let model = toy();
        RerankJob {
            generation: 1,
            pending: crate::tinylm::RerankPending::new(&model),
            model,
            params,
            colloquial: None,
            level: RerankLevel::Standard,
            eps_sinit: 1.0,
            left: String::new(),
            external_left_bytes: 0,
            stretches: vec![s],
        }
    }
    fn none() -> ManualSet {
        ManualSet::default()
    }

    /// The pool 我們, 你好, 我好 (n-gram -1, -2, -3) with 你好 recurring: 你好 gains 2 and leads. The accessors keep the decoder's order; `pool_order` is
    /// the permutation. When sure (margin 1 against tau 0.5) the rerank keeps its first, 你好 (paths index 1); never sure, the candidate whose fused score
    /// wins by delta is chosen and mapped back to its paths index.
    #[test]
    fn a_reordered_pool_keeps_its_first_when_sure_and_takes_a_winner_by_delta() {
        let texts = ["我們", "你好", "我好"];
        let g = grams("你好");
        let make = |params| {
            job(stretch(&texts, &[-1.0, -2.0, -3.0], &[0.0; 3], SinitLayer::Coarse, &[], &none(), Some(&g)), params)
        };
        let j = make((0.0, 0.5, 0.0));
        assert_eq!(j.pool_order(), [vec![1, 0, 2]]);
        assert_eq!(j.pool_bonus(), [vec![0.0, 2.0, 0.0]]);
        assert_eq!(j.ng_scores(), [vec![-1.0, -2.0, -3.0]], "the decoder's scores, in its order");
        assert_eq!(j.candidates(), [texts.map(String::from).to_vec()]);
        assert_eq!(j.sinit_weights(), [vec![0.0; 3]]);
        assert_eq!(j.run().picks(), [1], "sure: the reordered first, not paths[0]");
        // Never sure: 我好 (paths 2) wins when its LL is the highest of the three and alpha makes the gain larger than every n-gram gap.
        let l = ll(&texts);
        assert!(l[2] > l[0] && l[2] > l[1], "premise: the toy model likes 我好 best {l:?}");
        let alpha = 10.0 / (l[2] - l[0].max(l[1]));
        assert_eq!(make((alpha, f64::INFINITY, 1.0)).run().picks(), [2], "by delta, mapped back to its paths index");
        // A delta it does not reach: the reordered first, 你好.
        let gain = (-3.0 + alpha * l[2]) - (0.0 + alpha * l[1]);
        assert_eq!(make((alpha, f64::INFINITY, gain + 1.0)).run().picks(), [1]);
        // Without the set nothing is reordered: the same job picks among the decoder's order (sure keeps paths[0]).
        let plain = job(
            stretch(&texts, &[-1.0, -2.0, -3.0], &[0.0; 3], SinitLayer::Coarse, &[], &none(), None),
            (0.0, 0.5, 0.0),
        );
        assert_eq!(
            (plain.pool_order(), plain.pool_bonus(), plain.run().picks()),
            (vec![vec![]], vec![vec![0.0; 3]], vec![0])
        );
    }

    #[test]
    fn run_cancellable_aborts_when_stale_and_matches_run_when_live() {
        use std::sync::atomic::{AtomicU64, Ordering};

        // Dedicated model instance so parallel tests sharing `toy()` do not affect `rerank_pending()`.
        let model = Arc::new(TinyLm::parse(&random_file_with_vocab(Store::Int8, 1, 2, 16, 32, VOCAB, 1)).unwrap());
        let texts = ["我們", "你好", "我好"];
        let s = stretch(&texts, &[-1.0, -2.0, -3.0], &[0.0; 3], SinitLayer::Coarse, &[], &none(), None);
        let j = RerankJob {
            generation: 1,
            pending: crate::tinylm::RerankPending::new(&model),
            model: Arc::clone(&model),
            params: (1.0, f64::INFINITY, 0.0),
            colloquial: None,
            level: RerankLevel::Standard,
            eps_sinit: 1.0,
            left: String::new(),
            external_left_bytes: 0,
            stretches: vec![s],
        };
        assert!(model.rerank_pending(), "pending before first run");

        let live = Arc::new(AtomicU64::new(2));
        match j.run_cancellable(Arc::clone(&live), 1) {
            RerankOutcome::Cancelled(_) => {}
            RerankOutcome::Completed(_) => panic!("expected cancellation when live != expected"),
        }
        assert!(!model.rerank_pending(), "RerankPending must be released after cancellation");

        live.store(5, Ordering::Release);
        let completed = match j.run_cancellable(Arc::clone(&live), 5) {
            RerankOutcome::Completed(res) => res,
            RerankOutcome::Cancelled(_) => panic!("expected completion when live == expected"),
        };
        let baseline = j.run();
        assert_eq!(completed.picks(), baseline.picks());
        assert_eq!(completed.keys(), baseline.keys());
        assert_eq!(completed.sinit_diag(), baseline.sinit_diag());
        assert!(!model.rerank_pending());
    }

    /// The mask is the decoder's, permuted with the order: 我們好 (holds the manual word 我們), 我都好 (does not: masked), 我們他 (holds it, gains 2 from
    /// 們他 and leads). Without the manual word the toy model's favourite 我都好 is chosen; with it, it never is.
    #[test]
    fn the_mask_follows_the_order() {
        let texts = ["我們好", "我都好", "我們他"];
        let used = ["ㄨㄛˇ", "ㄇㄣ˙", "ㄏㄠˇ"];
        let manual = ManualSet::from_pairs([("我們", "ㄨㄛˇ-ㄇㄣ˙")]);
        let g = grams("們他");
        let l = ll(&texts);
        assert!(l[1] > l[0] && l[1] > l[2], "premise: the toy model likes 我都好 best {l:?}");
        let alpha = 10.0 / (l[1] - l[0].max(l[2]));
        let run = |manual: &ManualSet| {
            let j = job(
                stretch(&texts, &[-1.0, -1.5, -2.0], &[0.0; 3], SinitLayer::Coarse, &used, manual, Some(&g)),
                (alpha, f64::INFINITY, 0.0),
            );
            (j.pool_order(), j.run().picks())
        };
        assert_eq!(run(&none()), (vec![vec![2, 0, 1]], vec![1]), "premise: unmasked, 我都好 wins");
        let (order, picks) = run(&manual);
        assert_eq!(order, [vec![2, 0, 1]]);
        assert_ne!(picks, [1], "the masked candidate is never chosen after the reorder");
    }

    /// The learning term takes the reordered first as the anchor: 照甲 (learned, b 0.5), 趙甲, 兆甲 with 趙甲 recurring (it leads, b 0). Sure (margin 1.5
    /// against tau 1), so only a taught candidate may replace it: 照甲 is taught relative to the anchor (term EPS_SINIT_FINE * 0.5 = 2) and wins
    /// (-1 + 2 against 0.5); the anchor did not hold the learning, so nothing is overturned; `sinit_diag` reads the reordered lists.
    #[test]
    fn the_learning_term_follows_the_order() {
        let texts = ["照甲", "趙甲", "兆甲"];
        assert_eq!(EPS_SINIT_FINE * 0.5, 2.0);
        let g = grams("趙甲");
        let j = job(
            stretch(&texts, &[-1.0, -1.5, -5.0], &[0.5, 0.0, 0.0], SinitLayer::Fine, &[], &none(), Some(&g)),
            (0.0, 1.0, 0.0),
        );
        assert_eq!(j.pool_order(), [vec![1, 0, 2]]);
        assert_eq!(j.sinit_weights(), [vec![0.5, 0.0, 0.0]], "the decoder's order");
        let r = j.run();
        assert_eq!(r.picks(), [0]);
        assert_eq!(r.sinit_overturned(), 0);
        let d = r.sinit_diag();
        assert!(
            d.len() == 1 && (d[0].0 - 1.5).abs() < 1e-12 && d[0].1 == 0.0,
            "(ng'[0] - ng'[1], alpha * ...) of the learned candidate at position 1: {d:?}"
        );
    }

    /// A learned path `sinit_swap` put last (你好, b 0.5) leads after the reorder (你好 recurring). Sure: it is kept (paths index 2), nothing overturned,
    /// `sinit_diag` is its own (0, 0). Never sure with alpha favouring 我好 (paths[0], b 0; the coarse layer adds no term): 我好 is chosen and the
    /// learned anchor is overturned.
    #[test]
    fn a_swapped_in_learned_path_that_leads_is_the_anchor() {
        let texts = ["我好", "他去", "你好"];
        let g = grams("你好");
        let make = |params| {
            job(
                stretch(&texts, &[-1.0, -2.0, -2.5], &[0.0, 0.0, 0.5], SinitLayer::Coarse, &[], &none(), Some(&g)),
                params,
            )
        };
        let j = make((0.0, 0.4, 0.0));
        assert_eq!(j.pool_order(), [vec![2, 0, 1]]);
        let r = j.run();
        assert_eq!((r.picks(), r.sinit_overturned(), r.sinit_diag()), (vec![2], 0, vec![(0.0, 0.0)]));
        let l = ll(&texts);
        assert!(l[0] != l[2], "premise: the toy model tells 我好 from 你好 {l:?}");
        let alpha = 10.0 / (l[0] - l[2]);
        assert!((-1.0 + alpha * l[0]) > (-2.0 + alpha * l[1]), "premise: 我好 beats 他去 too");
        let r = make((alpha, f64::INFINITY, 0.0)).run();
        assert_eq!((r.picks(), r.sinit_overturned()), (vec![0], 1));
        let d = r.sinit_diag();
        assert!(d.len() == 1 && d[0].0 == 0.0 && d[0].1 == 0.0, "the anchor is the learned candidate: {d:?}");
    }

    /// A small model error (a candidate over its context: `TooLong`) keeps paths[0], the decoder's first, even when the pool was reordered.
    #[test]
    fn a_small_model_error_keeps_the_decoders_first() {
        let long = "丙".repeat(toy().ctx() + 1);
        let texts = ["甲乙", long.as_str()];
        let j = job(
            stretch(&texts, &[-1.0, -2.0], &[0.0; 2], SinitLayer::Coarse, &[], &none(), Some(&grams("丙丙"))),
            (0.0, f64::INFINITY, 0.0),
        );
        assert_eq!(j.pool_order(), [vec![1, 0]], "premise: the long candidate leads");
        assert_eq!(j.run().picks(), [0]);
    }

    /// The decoder's first 我們好 holds the manual word 我們; 我都好 does not and would lead on its recurring 我都: the pool is not reordered, and the job
    /// chooses as the job without the set does.
    #[test]
    fn the_weight_never_puts_a_masked_candidate_first() {
        let texts = ["我們好", "我都好", "我們他"];
        let used = ["ㄨㄛˇ", "ㄇㄣ˙", "ㄏㄠˇ"];
        let manual = ManualSet::from_pairs([("我們", "ㄨㄛˇ-ㄇㄣ˙")]);
        let g = grams("我都");
        let ng = [-1.0, -1.5, -2.0];
        let unmasked =
            job(stretch(&texts, &ng, &[0.0; 3], SinitLayer::Coarse, &used, &none(), Some(&g)), (0.5, 2.0, 0.0));
        assert_eq!(unmasked.pool_order(), [vec![1, 0, 2]], "premise: without the manual word 我都好 would lead");
        for params in [(0.5, 2.0, 0.0), (5.0, f64::INFINITY, 0.0), (-5.0, f64::INFINITY, 0.0)] {
            let with = job(stretch(&texts, &ng, &[0.0; 3], SinitLayer::Coarse, &used, &manual, Some(&g)), params);
            let without = job(stretch(&texts, &ng, &[0.0; 3], SinitLayer::Coarse, &used, &manual, None), params);
            assert_eq!(with.pool_order(), [Vec::<usize>::new()]);
            assert_eq!(with.run().picks(), without.run().picks(), "{params:?}");
        }
    }

    /// Two stretches: the first one's choice is the second one's key (`context_key` of the text before it). Stretch 1 is 我們 / 你好 (n-gram -1, -2; 你好
    /// recurs and leads with the weight), stretch 2 is 人去 / 的嗎 (no recurring pair, tied n-gram scores). Never sure, alpha 1, delta 0: with the weight
    /// stretch 1 keeps 你好 (paths 1), its key 你好 makes the toy model prefer 人去 (paths 0); without it stretch 1 keeps 我們 (paths 0) and the key 我們
    /// makes it prefer 的嗎 (paths 1). `apply_rerank` splices the paths indices right to left into an engine whose path holds the decoder's first words.
    #[test]
    fn the_first_stretchs_reordered_choice_is_the_second_ones_key() {
        let toy = toy();
        let ll = |k: &str, t: &str| toy.ll_many(&[(k, t)]).unwrap()[0];
        assert!(
            ll("我們", "的嗎") > ll("我們", "人去") && ll("你好", "人去") > ll("你好", "的嗎"),
            "premise: the key flips the toy model's choice"
        );
        let run = |g: Option<&RecurGrams>| {
            let mut e = Engine::with_lexicon(Arc::new(Lexicon::parse("ㄅㄚ 爸 -1.0\n").unwrap()), Layout::Standard);
            let word = |w: &str| PathWord {
                word: w.to_string(),
                lp: 0.0,
                sinit: false,
                is_punct: false,
                delta: 0.0,
                syllables: 2,
                mixed: false,
            };
            e.path = vec![word("我們"), word("人去")];
            e.display = "我們人去".to_string();
            let mut s1 = stretch(&["我們", "你好"], &[-1.0, -2.0], &[0.0; 2], SinitLayer::Coarse, &[], &none(), g);
            let mut s2 = stretch(&["人去", "的嗎"], &[-1.0, -1.0], &[0.0; 2], SinitLayer::Coarse, &[], &none(), g);
            (s1.at, s2.at) = (0, 1);
            let mut j = job(s1, (1.0, f64::INFINITY, 0.0));
            j.stretches.push(s2);
            j.generation = e.generation;
            let (orders, r) = (j.pool_order(), j.run());
            let (picks, keys) = (r.picks(), r.keys());
            let shown = e.apply_rerank(r).unwrap().map(|o| o.preedit);
            (orders, picks, keys, shown, e.display.clone())
        };
        let g = grams("你好");
        let (orders, picks, keys, shown, display) = run(Some(&g));
        assert_eq!(orders, [vec![1, 0], vec![]], "only stretch 1 is reordered");
        assert_eq!((picks, keys), (vec![1, 0], vec![SENTINEL.to_string(), "你好".to_string()]));
        assert_eq!((shown.as_deref(), display.as_str()), (Some("你好人去"), "你好人去"));
        let (orders, picks, keys, shown, display) = run(None);
        assert_eq!(orders, [Vec::<usize>::new(), vec![]]);
        assert_eq!(
            (picks, keys),
            (vec![0, 1], vec![SENTINEL.to_string(), "我們".to_string()]),
            "premise: without the weight both stretches choose otherwise"
        );
        assert_eq!((shown.as_deref(), display.as_str()), (Some("我們的嗎"), "我們的嗎"));
    }

    /// docs/spec/privacy.md §5.2: the context recurrence set never goes into a rerank job, only the numbers made from it (`Stretch::bonus`, `order`). The
    /// patterns name every field of `RerankJob` and `Stretch` with its type, so adding a field (a `RecurGrams`, a pointer to one, its length) stops compiling
    /// here until this list and the privacy rule are read again.
    #[test]
    fn a_job_holds_no_recurrence_set() {
        fn job_fields(j: RerankJob) {
            let RerankJob {
                generation,
                model,
                params,
                colloquial,
                level,
                eps_sinit,
                left,
                external_left_bytes,
                stretches,
                pending,
            } = j;
            let _: usize = external_left_bytes;
            let _: (
                u64,
                Arc<TinyLm>,
                (f64, f64, f64),
                Option<Arc<Colloquial>>,
                RerankLevel,
                f64,
                String,
                Vec<Stretch>,
            ) = (generation, model, params, colloquial, level, eps_sinit, left, stretches);
            // `pending` counts the job in its model; it holds the model and a flag, no text.
            let _: crate::tinylm::RerankPending = pending;
        }
        fn stretch_fields(s: Stretch) {
            let Stretch { at, paths, ng, bonus, order, masked, broken_curated, b, layer, shown, gap } = s;
            let _: (
                usize,
                Vec<Vec<JobWord>>,
                Vec<f64>,
                Vec<f64>,
                Vec<usize>,
                Vec<bool>,
                Vec<u16>,
                Vec<f64>,
                SinitLayer,
                usize,
                String,
            ) = (at, paths, ng, bonus, order, masked, broken_curated, b, layer, shown, gap);
        }
        let _ = (job_fields, stretch_fields);
    }

    /// The mask's base is the decoder's first D (我們他去, holds the manual word 我們), not the reordered first R (我們你好, holds 我們 and the manual word
    /// 你好, which D does not): D is not masked, and when D's fused score beats R's by delta D is chosen. A mask made with R as the base (the exploration
    /// patch's) masks D, so this test fails for it.
    #[test]
    fn the_mask_is_made_with_the_decoders_first() {
        let (d, r) = ("我們他去", "我們你好");
        let used = ["ㄨㄛˇ", "ㄇㄣ˙", "ㄋㄧˇ", "ㄏㄠˇ"];
        let manual = ManualSet::from_pairs([("我們", "ㄨㄛˇ-ㄇㄣ˙"), ("你好", "ㄋㄧˇ-ㄏㄠˇ")]);
        let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            manual_mask(&strs(&used), &[r, d], &manual),
            [false, true],
            "premise: with R as the base D is masked"
        );
        let l = ll(&[d, r]);
        assert!(l[0] != l[1], "premise: the toy model tells D from R {l:?}");
        // R leads by 1 after its gain of 2; D's fused score beats it by 9 >= delta 0.5.
        let alpha = 10.0 / (l[0] - l[1]);
        let j = job(
            stretch(&[d, r], &[-1.0, -2.0], &[0.0; 2], SinitLayer::Coarse, &used, &manual, Some(&grams("你好"))),
            (alpha, f64::INFINITY, 0.5),
        );
        assert_eq!(j.pool_order(), [vec![1, 0]]);
        assert_eq!(j.stretches[0].masked, [false, false], "D is not masked");
        assert_eq!(j.run().picks(), [0], "D is chosen");
    }

    /// When `pool_order` reorders the pool so `view[0]` (paths[1]) becomes the rerank anchor, `stretch_broken_curated`
    /// computes `broken_curated_counts` using `view[0]`'s word segmentation as the anchor (`broken_curated[view[0]] == 0`)
    /// and penalizes `paths[0]` if `paths[0]` splits a curated span present in `view[0]`.
    #[test]
    fn broken_curated_uses_reordered_view0_as_anchor() {
        let mut lm_bytes = b"SJLM0001".to_vec();
        lm_bytes.extend(4u32.to_le_bytes());
        lm_bytes.extend(10u64.to_le_bytes());
        lm_bytes.extend(4u64.to_le_bytes());
        lm_bytes.extend(0.75f64.to_le_bytes());
        for w in ["<s>", "</s>", "a", "b"] {
            lm_bytes.extend((w.len() as u16).to_le_bytes());
            lm_bytes.extend(w.as_bytes());
        }
        for u in [0u64, 0, 6, 4] {
            lm_bytes.extend(u.to_le_bytes());
        }
        lm_bytes.extend(2u32.to_le_bytes());
        for c in [0u32, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        for t in [5u64, 4] {
            lm_bytes.extend(t.to_le_bytes());
        }
        for o in [0u32, 2, 3] {
            lm_bytes.extend(o.to_le_bytes());
        }
        lm_bytes.extend(3u32.to_le_bytes());
        for n in [2u32, 3, 1] {
            lm_bytes.extend(n.to_le_bytes());
        }
        for c in [3u32, 2, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        let lm = Lm::parse(&lm_bytes).unwrap();
        let lex = Arc::new(
            Lexicon::parse(
                "ㄋㄧˇ 你 -2.0\nㄏㄠˇ 好 -2.0\nㄋㄧˇ-ㄏㄠˇ 你好 -2.0\nㄨㄛˇ 我 -2.0\nㄨㄛˇ-ㄏㄠˇ 我好 -2.0\n",
            )
            .unwrap(),
        );
        let mut cap = crate::lm::CapMask::new(&lex);
        let colloq: HashSet<&str> = HashSet::new();
        cap.feed_line(&lex, &colloq, "ㄋㄧˇ-ㄏㄠˇ\t你好\t-2.0\tslang", false);
        cap.feed_line(&lex, &colloq, "ㄨㄛˇ-ㄏㄠˇ\t我好\t-2.0\tslang", false);
        let core = Arc::new(crate::lm::CappedCore::with_word_masks(&lex, &cap, &lm, None));
        let capped = CappedLexicon::layered(lex, core, &lm, None).unwrap();

        let l = ll(&["你好", "我好"]);
        assert!((l[0] - l[1]).abs() > 0.05, "premise: toy model clearly distinguishes 你好 and 我好 {l:?}");
        // Pick `split_surf` (higher LL, paths[0], segmented as 2 single chars) and `cur_word` (lower LL, paths[1], curated 2-char word).
        let (split_words, split_surf, cur_words, cur_surf) = if l[0] > l[1] {
            (["你", "好"], "你好", "我好", "我好")
        } else {
            (["我", "好"], "我好", "你好", "你好")
        };
        let (ll_split, ll_cur) = (l[0].max(l[1]), l[0].min(l[1]));
        let ng = [-1.0, -2.0];
        let g = grams(cur_surf);
        let (_, bonus, order) = pool_lists(&[split_surf, cur_surf], &ng, Vec::new, &none(), Some(&g), None);
        assert_eq!(order, vec![1, 0], "premise: {cur_surf} (paths[1]) leads after pool_order");

        let word_paths = vec![split_words.to_vec(), vec![cur_words]];
        let bc = stretch_broken_curated(&word_paths, &order, &capped);
        assert_eq!(
            bc,
            vec![1, 0],
            "decoder-order broken_curated: view[0]=paths[1] has 0, paths[0] splits {cur_words} so 1"
        );

        // Choose alpha so split_surf beats cur_surf by ~1.0 without GAMMA_SPLIT (gain 2.0 > ng' gap 1.0),
        // but loses by ~2.0 once GAMMA_SPLIT = 3.0 is subtracted (2.0 - 1.0 - 3.0 = -2.0 < 0).
        let alpha = 2.0 / (ll_split - ll_cur);
        let mut s_no_pen =
            stretch(&[split_surf, cur_surf], &ng, &[0.0, 0.0], SinitLayer::Coarse, &[], &none(), Some(&g));
        s_no_pen.paths = vec![
            split_words.iter().map(|&w| (w.into(), 0.0, 0.0, 1, false, false)).collect(),
            vec![(cur_words.into(), 0.0, 0.0, 2, false, false)],
        ];
        assert_eq!(s_no_pen.bonus, bonus);
        assert_eq!(
            job(s_no_pen, (alpha, f64::INFINITY, 0.0)).run().picks(),
            [0],
            "premise: without penalty, paths[0] overturns view[0]"
        );

        let mut s_with_pen =
            stretch(&[split_surf, cur_surf], &ng, &[0.0, 0.0], SinitLayer::Coarse, &[], &none(), Some(&g));
        s_with_pen.paths = vec![
            split_words.iter().map(|&w| (w.into(), 0.0, 0.0, 1, false, false)).collect(),
            vec![(cur_words.into(), 0.0, 0.0, 2, false, false)],
        ];
        s_with_pen.broken_curated = bc;
        assert_eq!(
            job(s_with_pen, (alpha, f64::INFINITY, 0.0)).run().picks(),
            [1],
            "with broken_curated, view[0] (paths[1]) is protected"
        );
    }
}

mod async_rerank_tests {
    use super::*;

    fn toy_tinylm() -> Arc<TinyLm> {
        Arc::new(
            TinyLm::parse(&random_file_with_vocab(Store::Int8, 1, 2, 16, 32, &['你', '好', '匿', '號', '霓', '嗎'], 1))
                .unwrap(),
        )
    }

    fn context_engine(layout: Layout, model: Arc<TinyLm>) -> Engine {
        let lex = Arc::new(Lexicon::parse("ㄋㄧˇ 你 -1.0\nㄋㄧˇ 妳 -1.2\nㄏㄠˇ 好 -1.0\n").unwrap());
        let bytes = crate::lm::tests::lm_bytes(&["<s>", "</s>", "x"], &[0, 1, 1], &[]);
        let lm = Arc::new(Lm::parse(&bytes).unwrap());
        let capped = Arc::new(CappedLexicon::with_packs(lex.clone(), "", "", &lm, None).unwrap());
        let mut e = Engine::with_lexicon(lex, layout);
        e.set_lm(lm, capped);
        e.set_tinylm(Some(model));
        e.set_rerank(true).unwrap();
        e
    }

    fn type_keys(e: &mut Engine, keys: &str) -> Output {
        let mut out = None;
        for ch in keys.chars() {
            out = Some(e.key(Key::ch(ch, 0)).unwrap());
        }
        out.unwrap()
    }

    fn check_context(e: &mut Engine, map: &HashMap<char, char>, expected: &str) {
        let mut job = e.take_rerank_job().unwrap();
        let candidates = job.candidates();
        job.normalize_external_context(map);
        assert_eq!(job.run().keys(), [expected]);
        assert_eq!(job.candidates(), candidates);
    }

    #[test]
    fn rerank_normalizes_only_document_text_after_partial_picks_and_backspace() {
        let map = HashMap::from([('𠀀', '號'), ('妳', '你')]);
        for layout in [Layout::Pinyin, Layout::Flypy] {
            let mut e = context_engine(layout, toy_tinylm());
            e.set_left_context("前𠀀");
            let mut out = type_keys(&mut e, "nininini");
            for expected in ["號妳", "妳妳"] {
                let i = out.candidates.iter().position(|w| w == "妳").unwrap();
                out = e.pick(i).unwrap().unwrap();
                check_context(&mut e, &map, expected);
            }
            for _ in 0..5 {
                e.key(Key::new(KeyKind::Backspace)).unwrap();
            }
            type_keys(&mut e, "nini");
            check_context(&mut e, &map, "號妳");
        }
    }

    #[test]
    fn rerank_excludes_auto_commits_as_the_document_prefix_shrinks() {
        let model = TinyLm::parse(&random_file_v6(Store::Int8, 1, 2, 16, 64, 12, 4, 1)).unwrap();
        let mut e = context_engine(Layout::Standard, Arc::new(model));
        let vocabulary = e.rerank_vocabulary().unwrap();
        assert!(vocabulary.contains('\0') && vocabulary.contains('一') && !vocabulary.contains('好'));
        e.set_key_scheme(1).unwrap().unwrap();
        e.set_left_context("前𠀀好好");
        type_keys(&mut e, &"cl3".repeat(MS_MAX_SYLLABLES));
        let map = HashMap::from([('𠀀', '一'), ('好', '丁')]);
        for expected in ["一丁丁好", "丁丁好好"] {
            assert_eq!(type_keys(&mut e, "su3").commit, "好");
            check_context(&mut e, &map, expected);
        }
        e.reset(ResetMode::Discard);
        e.set_left_context("𠀀好");
        type_keys(&mut e, "su3su3");
        check_context(&mut e, &map, "一丁");
    }

    #[test]
    fn flypy_apply_rerank_syncs_candidates_and_space_commits_reranked_text() {
        let mut lm_bytes = b"SJLM0001".to_vec();
        lm_bytes.extend(4u32.to_le_bytes());
        lm_bytes.extend(10u64.to_le_bytes());
        lm_bytes.extend(4u64.to_le_bytes());
        lm_bytes.extend(0.75f64.to_le_bytes());
        for w in ["<s>", "</s>", "a", "b"] {
            lm_bytes.extend((w.len() as u16).to_le_bytes());
            lm_bytes.extend(w.as_bytes());
        }
        for u in [0u64, 0, 6, 4] {
            lm_bytes.extend(u.to_le_bytes());
        }
        lm_bytes.extend(2u32.to_le_bytes());
        for c in [0u32, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        for t in [5u64, 4] {
            lm_bytes.extend(t.to_le_bytes());
        }
        for o in [0u32, 2, 3] {
            lm_bytes.extend(o.to_le_bytes());
        }
        lm_bytes.extend(3u32.to_le_bytes());
        for n in [2u32, 3, 1] {
            lm_bytes.extend(n.to_le_bytes());
        }
        for c in [3u32, 2, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        let lm = Arc::new(Lm::parse(&lm_bytes).unwrap());

        let lex_text = "\
ㄋㄧˇ 你 -1.5
ㄏㄠˇ 好 -1.4
ㄋㄧˇ-ㄏㄠˇ 你好 -1.8
ㄋㄧˋ-ㄏㄠˋ 匿號 -2.5
";
        let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
        let capped = Arc::new(CappedLexicon::with_packs(lex.clone(), "", "", &lm, None).unwrap());
        let mut e = Engine::with_lexicon(lex, Layout::Flypy);
        e.set_lm(lm, capped);
        e.set_demote(false).unwrap();

        for ch in ['n', 'i', 'h', 'k'] {
            e.key(Key::ch(ch, 0)).unwrap();
        }
        assert_eq!(e.shown().0, "你好");

        // Simulate partial cand_meta[0].span_len < total_span to confirm unconditional candidate sync.
        e.flypy.cand_meta[0].is_whole_sentence = false;
        e.flypy.cand_meta[0].span_len = 1;

        let res = RerankResult {
            generation: e.generation,
            choices: vec![Choice {
                at: 0,
                expect: vec!["你好".to_string()],
                pick: 1,
                shown: 0,
                words: vec![("匿號".to_string(), -2.5, 0.0, 2, false, false)],
                overturned: false,
                sinit_diag: None,
                key: String::new(),
            }],
            trace: None,
        };
        let applied = e.apply_rerank(res).unwrap().expect("rerank applies on page 0 item 0");
        assert_eq!(applied.preedit, "匿號");
        assert_eq!(applied.selected, Some(0));
        assert_eq!(applied.candidates.first().map(String::as_str), Some("匿號"));
        assert_eq!(applied.candidates.iter().filter(|w| w.as_str() == "匿號").count(), 1);
        assert!(applied.candidates[1..].iter().any(|w| w == "你好"));

        let committed = e.key(Key::new(KeyKind::Space)).unwrap();
        assert_eq!(committed.commit, "匿號");
        assert!(committed.preedit.is_empty());
    }

    #[test]
    fn flypy_rerank_respects_demote_flag() {
        let mut lm_bytes = b"SJLM0001".to_vec();
        lm_bytes.extend(4u32.to_le_bytes());
        lm_bytes.extend(10u64.to_le_bytes());
        lm_bytes.extend(4u64.to_le_bytes());
        lm_bytes.extend(0.75f64.to_le_bytes());
        for w in ["<s>", "</s>", "a", "b"] {
            lm_bytes.extend((w.len() as u16).to_le_bytes());
            lm_bytes.extend(w.as_bytes());
        }
        for u in [0u64, 0, 6, 4] {
            lm_bytes.extend(u.to_le_bytes());
        }
        lm_bytes.extend(2u32.to_le_bytes());
        for c in [0u32, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        for t in [5u64, 4] {
            lm_bytes.extend(t.to_le_bytes());
        }
        for o in [0u32, 2, 3] {
            lm_bytes.extend(o.to_le_bytes());
        }
        lm_bytes.extend(3u32.to_le_bytes());
        for n in [2u32, 3, 1] {
            lm_bytes.extend(n.to_le_bytes());
        }
        for c in [3u32, 2, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        let lm = Arc::new(Lm::parse(&lm_bytes).unwrap());
        let lex_text = "\
ㄋㄧˇ 你 -1.5
ㄏㄠˇ 好 -1.4
ㄋㄧˇ-ㄏㄠˇ 你好 -1.8
ㄋㄧˋ-ㄏㄠˋ 匿號 -2.5
";
        let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
        let capped = Arc::new(CappedLexicon::with_packs(lex.clone(), "", "", &lm, None).unwrap());
        let tinylm = toy_tinylm();

        let mut e = Engine::with_lexicon(lex, Layout::Flypy);
        e.set_lm(lm, capped);
        e.tinylm = Some(tinylm);
        e.set_rerank(true).unwrap();

        e.set_demote(false).unwrap();
        for ch in ['n', 'i', 'h', 'k'] {
            e.key(Key::ch(ch, 0)).unwrap();
        }
        assert!(e.take_rerank_job().is_none(), "demotion off must suppress Flypy rerank job");

        e.set_demote(true).unwrap();
        assert!(e.take_rerank_job().is_some(), "demotion on creates Flypy rerank job");
    }

    #[test]
    fn flypy_rerank_applies_two_pass_sinit_learning() {
        let mut lm_bytes = b"SJLM0001".to_vec();
        lm_bytes.extend(4u32.to_le_bytes());
        lm_bytes.extend(10u64.to_le_bytes());
        lm_bytes.extend(4u64.to_le_bytes());
        lm_bytes.extend(0.75f64.to_le_bytes());
        for w in ["<s>", "</s>", "a", "b"] {
            lm_bytes.extend((w.len() as u16).to_le_bytes());
            lm_bytes.extend(w.as_bytes());
        }
        for u in [0u64, 0, 6, 4] {
            lm_bytes.extend(u.to_le_bytes());
        }
        lm_bytes.extend(2u32.to_le_bytes());
        for c in [0u32, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        for t in [5u64, 4] {
            lm_bytes.extend(t.to_le_bytes());
        }
        for o in [0u32, 2, 3] {
            lm_bytes.extend(o.to_le_bytes());
        }
        lm_bytes.extend(3u32.to_le_bytes());
        for n in [2u32, 3, 1] {
            lm_bytes.extend(n.to_le_bytes());
        }
        for c in [3u32, 2, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        let lm = Arc::new(Lm::parse(&lm_bytes).unwrap());
        // Enough 1-syllable alternatives for ㄋㄧ + ㄏㄠ so the SINIT single char "霓" falls outside
        // the unlifted TOPK pool and must be swapped in by the second pass.
        let lex_text = "\
ㄋㄧˇ 你 -1.0
ㄋㄧˋ 逆 -1.1
ㄋㄧˊ 尼 -1.2
ㄋㄧ 妮 -1.3
ㄋㄧˇ 擬 -1.4
ㄋㄧˋ 匿 -1.5
ㄋㄧˊ 泥 -1.6
ㄋㄧˇ 妳 -1.7
ㄋㄧˋ 膩 -1.8
ㄋㄧˊ 霓 -4.5
ㄏㄠˇ 好 -1.0
ㄇㄚ 嗎 -1.0
";
        let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
        let capped = Arc::new(CappedLexicon::with_packs(lex.clone(), "", "", &lm, None).unwrap());
        let tinylm = toy_tinylm();

        let mut e = Engine::with_lexicon(lex, Layout::Flypy);
        e.set_lm(lm, capped);
        e.tinylm = Some(tinylm);
        e.set_rerank(true).unwrap();
        e.set_demote(true).unwrap();
        e.set_learning(true);
        e.set_today(Some(100));

        // Teach sentence-start single char "霓" under fine (`^>ㄏㄠˇ\u{1f}ㄇㄚ\u{1f}$`),
        // mid (`^>ㄏㄠˇ\u{1f}ㄇㄚ`), and coarse (`^>ㄏㄠˇ`) keys.
        let coarse = crate::learn::record_key("^".to_string(), Some("ㄏㄠˇ"));
        assert_eq!(e.learner.teach(&coarse, &["ㄋㄧˊ".into()], "霓", "你", 100).len(), 1);
        let mid = crate::learn::mid_key(Some("ㄏㄠˇ"), Some("ㄇㄚ")).unwrap();
        assert_eq!(e.learner.teach(&mid, &["ㄋㄧˊ".into()], "霓", "你", 100).len(), 1);
        let fine = crate::learn::fine_key(Some("ㄏㄠˇ"), Some("ㄇㄚ"), None).unwrap();
        assert_eq!(e.learner.teach(&fine, &["ㄋㄧˊ".into()], "霓", "你", 100).len(), 1);

        for ch in ['n', 'i', 'h', 'k', 'm', 'a'] {
            e.key(Key::ch(ch, 0)).unwrap();
        }
        let stats = e.sinit_stats();
        assert_eq!(stats.stretches, 1);
        assert_eq!(stats.swaps, 1);
        let job = e.take_rerank_job().expect("Flypy SINIT rerank job created");
        assert_eq!(job.stretches[0].layer, SinitLayer::Fine);
        let cands = job.candidates();
        assert_ne!(cands[0][0], "霓好嗎", "pool[0] stays the unlifted n-gram first");
        let idx = cands[0].iter().position(|w| w == "霓好嗎").expect("learned path swapped into pool");
        let weights = job.sinit_weights();
        assert!(weights[0][idx] > 0.0, "swapped candidate gets non-zero SINIT weight b");
    }

    #[test]
    fn pinyin_async_rerank_promotes_index_ge_4_and_preserves_sentence_data_and_guards() {
        let mut lm_bytes = b"SJLM0001".to_vec();
        lm_bytes.extend(4u32.to_le_bytes());
        lm_bytes.extend(10u64.to_le_bytes());
        lm_bytes.extend(4u64.to_le_bytes());
        lm_bytes.extend(0.75f64.to_le_bytes());
        for w in ["<s>", "</s>", "a", "b"] {
            lm_bytes.extend((w.len() as u16).to_le_bytes());
            lm_bytes.extend(w.as_bytes());
        }
        for u in [0u64, 0, 6, 4] {
            lm_bytes.extend(u.to_le_bytes());
        }
        lm_bytes.extend(2u32.to_le_bytes());
        for c in [0u32, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        for t in [5u64, 4] {
            lm_bytes.extend(t.to_le_bytes());
        }
        for o in [0u32, 2, 3] {
            lm_bytes.extend(o.to_le_bytes());
        }
        lm_bytes.extend(3u32.to_le_bytes());
        for n in [2u32, 3, 1] {
            lm_bytes.extend(n.to_le_bytes());
        }
        for c in [3u32, 2, 2] {
            lm_bytes.extend(c.to_le_bytes());
        }
        let lm = Arc::new(Lm::parse(&lm_bytes).unwrap());
        let lex_text = "\
ㄋㄧˇ-ㄏㄠˇ 你好 -1.0
ㄋㄧˇ-ㄏㄠˇ 擬好 -1.2
ㄋㄧˋ-ㄏㄠˋ 匿號 -1.4
ㄋㄧˊ-ㄏㄠˊ 泥嚎 -1.6
ㄋㄧˇ-ㄏㄠˊ 你豪 -1.8
ㄋㄧˊ-ㄏㄠˇ 妮好 -2.0
ㄋㄧˊ-ㄏㄠˇ 霓好 -2.2
ㄋㄧˇ 你 -2.5
ㄏㄠˇ 好 -2.5
";
        let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
        let capped = Arc::new(CappedLexicon::with_packs(lex.clone(), "", "", &lm, None).unwrap());
        let tinylm = toy_tinylm();

        let mut e = Engine::with_lexicon(lex, Layout::Pinyin);
        e.set_lm(lm, capped);
        e.tinylm = Some(tinylm);
        e.set_rerank(true).unwrap();
        e.set_demote(true).unwrap();
        e.set_learning(true);
        e.set_today(Some(20_000));

        for ch in ['n', 'i', 'h', 'a', 'o'] {
            e.key(Key::ch(ch, 0)).unwrap();
        }
        assert!(
            e.pinyin.rerank_pool.len() >= 6,
            "expected >= 6 candidates in rerank_pool, got {}",
            e.pinyin.rerank_pool.len()
        );
        let job = e.take_rerank_job().expect("Pinyin async RerankJob created");
        let generation = job.generation;
        let expect: Vec<String> = e.path.iter().map(|p| p.word.clone()).collect();
        let target_idx = 5usize; // >= PINYIN_SENTENCES (4)
        let target_text = e.pinyin.rerank_pool[target_idx].0.clone();
        let target_words: Vec<JobWord> = e.pinyin.rerank_pool[target_idx]
            .1
            .words
            .iter()
            .map(|pw| (pw.word.clone(), pw.lp, pw.delta, pw.syllables, false, false))
            .collect();

        // Moved selection rejects apply_rerank cleanly.
        e.key(Key::new(KeyKind::Down)).unwrap();
        let moved_res = RerankResult {
            generation,
            choices: vec![Choice {
                at: 0,
                expect: expect.clone(),
                pick: target_idx,
                shown: 0,
                words: target_words.clone(),
                overturned: false,
                sinit_diag: None,
                key: String::new(),
            }],
            trace: None,
        };
        assert!(e.apply_rerank(moved_res).unwrap().is_none(), "moved selection must reject apply_rerank");

        // Stale generation rejects apply_rerank cleanly.
        e.key(Key::new(KeyKind::Up)).unwrap();
        let stale_res = RerankResult {
            generation: generation.wrapping_sub(1),
            choices: vec![Choice {
                at: 0,
                expect: expect.clone(),
                pick: target_idx,
                shown: 0,
                words: target_words.clone(),
                overturned: false,
                sinit_diag: None,
                key: String::new(),
            }],
            trace: None,
        };
        assert!(e.apply_rerank(stale_res).unwrap().is_none(), "stale generation must reject apply_rerank");

        // Valid apply_rerank promoting index 5 (>= 4) puts it at candidates[0], dedupes, and preserves SentenceData for learning diff.
        let ok_res = RerankResult {
            generation,
            choices: vec![Choice {
                at: 0,
                expect: expect.clone(),
                pick: target_idx,
                shown: 0,
                words: target_words.clone(),
                overturned: false,
                sinit_diag: None,
                key: String::new(),
            }],
            trace: None,
        };
        let out = e.apply_rerank(ok_res).unwrap().expect("valid apply_rerank returns updated Output");
        assert_eq!(out.candidates[0], target_text);
        let uniq: HashSet<&String> = out.candidates.iter().collect();
        assert_eq!(uniq.len(), out.candidates.len(), "candidates must stay duplicate-free after rerank");

        // Re-applying a second result with the same generation must return None without re-rotating rerank_pool or mutating path.
        let dup_res = RerankResult {
            generation,
            choices: vec![Choice {
                at: 0,
                expect,
                pick: target_idx,
                shown: 0,
                words: target_words,
                overturned: false,
                sinit_diag: None,
                key: String::new(),
            }],
            trace: None,
        };
        assert!(e.apply_rerank(dup_res).unwrap().is_none(), "duplicate apply_rerank must be SHANJIE_NO_CHANGE");
        assert_eq!(e.pinyin.rerank_pool[0].0, target_text, "duplicate apply_rerank must not re-rotate rerank_pool");

        // Picking sentence #2 after rerank diffs against promoted sentence #0 using its preserved SentenceData.
        let picked_second = out.candidates[1].clone();
        let commit = e.key(Key::ch('2', 0)).unwrap();
        assert_eq!(commit.commit, picked_second);
        assert!(
            e.learner().records().iter().any(|r| r.word == picked_second),
            "learning diff must succeed after promoting index >= 4"
        );

        // Learning guard suppresses RerankJob and increments guard_skips when boosted path is top-1.
        let skips_before = e.guard_skips();
        e.set_learn_guard(true);
        for ch in ['n', 'i', 'h', 'a', 'o'] {
            e.key(Key::ch(ch, 0)).unwrap();
        }
        assert!(e.take_rerank_job().is_none(), "learn_guard must suppress RerankJob when learned path leads");
        assert!(e.guard_skips() > skips_before, "guard_skips must increment");

        // Typing a key yielding no multi-candidate sentences (or backspacing empty) invalidates any prior RerankJob.
        e.key(Key::new(KeyKind::Esc)).unwrap();
        e.set_learn_guard(false);
        for ch in ['n', 'i', 'h', 'a', 'o'] {
            e.key(Key::ch(ch, 0)).unwrap();
        }
        // Append unsegmentable letters -> < 2 sentences -> prior job invalidated.
        e.key(Key::ch('q', 0)).unwrap();
        e.key(Key::ch('q', 0)).unwrap();
        assert!(e.take_rerank_job().is_none(), "key yielding < 2 sentences must invalidate prior RerankJob");
    }
}
