use super::fixtures::{MIA, Store, mia, random_file, random_file_with_vocab, rnd, strs, test_cands, tiny_colloquial};
use crate::ManualSet;
use crate::learn::SENTINEL;
use crate::lm::{Profile, SinitLayer};
use crate::tinylm::{
    Learning, MAX_DELTA, RerankLevel, TOPK, TinyLm, TinyLmError, broken_curated_counts, manual_mask, pick, pick_masked,
    pick_masked_penalized,
};

/// docs/spec/decoder.md §7, test 1: when the first candidate holds a manual word on its syllables, the candidates that do not hold it
/// there are masked; a manual word the first candidate does not hold protects nothing; the word on other syllables of the stretch is not "held".
#[test]
fn manual_mask_masks_what_takes_the_word_out() {
    let syl = strs(&MIA);
    assert_eq!(manual_mask(&syl, &["米雅歌", "米亞哥", "米雅歌"], &mia(), true), [false, true, false]);
    assert_eq!(
        manual_mask(&syl, &["米雅歌", "米亞哥"], &ManualSet::default(), true),
        [false, false],
        "no manual word, nothing masked"
    );
    assert_eq!(
        manual_mask(&syl, &["米亞哥", "米雅歌", "米亞歌"], &mia(), true),
        [false; 3],
        "the first does not hold it: nothing protected"
    );
    assert_eq!(
        manual_mask(
            &strs(&["ㄇㄧˇ", "ㄧㄚˇ", "ㄍㄜ", "ㄇㄧˇ", "ㄧㄚˇ", "ㄍㄜ"]),
            &["米雅歌米亞哥", "米亞哥米雅歌", "米雅歌米雅歌"],
            &mia(),
            true
        ),
        [false, true, false],
        "holding the word at the other place (the second candidate) is not holding it at the protected one"
    );
    assert_eq!(
        manual_mask(&strs(&["ㄇㄧˇ", "ㄧㄚˇ", "ㄍㄜ"]), &["米雅歌"], &mia(), true),
        [false],
        "a single candidate"
    );
    assert_eq!(manual_mask(&[], &[], &mia(), true), Vec::<bool>::new());
    // the same characters over other syllables are not the manual word
    assert_eq!(manual_mask(&strs(&["ㄇㄧˇ", "ㄧㄚˋ", "ㄍㄜ"]), &["米雅歌", "米亞哥"], &mia(), true), [false, false]);
}

/// Test 2: ng [0, -0.5, -3] with tau 2: the gate (0.5 < 2) and every score are those of the whole list, candidate 1 would win (-0.5 against -5 and -4) and is
/// masked, so the better of candidates 0 and 2 is chosen (2: -4 against -5); without the mask candidate 1 is chosen.
#[test]
fn a_masked_candidate_cannot_win_but_still_counts_for_the_gate() {
    let (ng, ll) = ([0.0, -0.5, -3.0], [-5.0, 0.0, -1.0]);
    assert_eq!(pick(&ng, &ll, 1.0, 2.0, 0.0), 1, "premise: unmasked, candidate 1 is chosen");
    assert_eq!(pick_masked(&ng, &ll, 1.0, 2.0, 0.0, &[false, true, false], &[]), 2);
    assert_eq!(
        pick_masked(&ng, &[-1.0, 0.0, -9.0], 1.0, 2.0, 0.0, &[false, true, false], &[]),
        0,
        "the better of 0 and 2"
    );
    assert_eq!(pick_masked(&ng, &ll, 1.0, 2.0, 0.0, &[false, false, false], &[]), 1, "no mask is `pick`");
    // the gate uses the unmasked second place: ng[0] - ng[1] = 3 >= tau keeps the first although candidate 1 is masked and candidate 2 would win
    assert_eq!(pick_masked(&[0.0, -3.0, -3.5], &[-9.0, 0.0, 0.0], 1.0, 2.0, 0.0, &[false, true, false], &[]), 0);
    // delta still applies to the best unmasked candidate
    assert_eq!(pick_masked(&ng, &ll, 1.0, 2.0, 1.5, &[false, true, false], &[]), 0, "gain 1 below delta 1.5");
    let toy = TinyLm::parse(&random_file_with_vocab(
        Store::Int8,
        1,
        2,
        16,
        32,
        &['米', '雅', '歌', '亞', '哥'],
        0x2545_f491_4f6c_dd1du64,
    ))
    .unwrap();
    let cands = ["米雅歌", "米亞哥", "米雅歌"];
    let (a, b) = toy
        .rerank(
            &[0.0, -0.5, -3.0],
            &cands,
            "",
            (100.0, f64::INFINITY, 0.0),
            &manual_mask(&strs(&MIA), &cands, &mia(), true),
            &Default::default(),
        )
        .unwrap();
    let (c, _) = toy
        .rerank(
            &[0.0, -0.5, -3.0],
            &cands,
            "",
            (100.0, f64::INFINITY, 0.0),
            &manual_mask(&strs(&MIA), &cands, &ManualSet::default(), true),
            &Default::default(),
        )
        .unwrap();
    let ll = b.unwrap();
    assert_eq!(c, pick(&[0.0, -0.5, -3.0], &ll, 100.0, f64::INFINITY, 0.0));
    assert_eq!(a, pick_masked(&[0.0, -0.5, -3.0], &ll, 100.0, f64::INFINITY, 0.0, &[false, true, false], &[]));
    assert_ne!(a, 1, "the masked candidate is never chosen");
}

/// `pick_masked` as it was before the SINIT learning term: the reference that an empty or all-zero `learn` must equal bit for bit in result.
fn pick_before_sinit(ng: &[f64], ll: &[f64], alpha: f64, tau: f64, delta: f64, masked: &[bool]) -> usize {
    if ng.len() < 2 || ng[0] - ng[1] >= tau {
        return 0;
    }
    let s0 = ng[0] + alpha * ll[0];
    let (mut best, mut best_s) = (0, s0);
    for i in 1..ng.len() {
        if masked.get(i) == Some(&true) {
            continue;
        }
        let s = ng[i] + alpha * ll[i];
        if s > best_s {
            (best, best_s) = (i, s);
        }
    }
    if best_s - s0 >= delta { best } else { 0 }
}

/// docs/spec/learning.md §13.4: with `learn` empty, all 0, or any constant (the term is relative to the first candidate), the choice is the one before the term,
/// on 1_000 random lists with random masks, gates and thresholds (the LCG of the other tests); most of them choose something other than the first.
#[test]
fn a_zero_or_constant_learning_term_changes_nothing() {
    let mut st = 11u64;
    let (mut moved, mut gated) = (0, 0);
    for _ in 0..1_000 {
        let n = 2 + (((rnd(&mut st, 1.0) + 1.0) * 3.0) as usize).min(5);
        let ng: Vec<f64> = (0..n).map(|_| rnd(&mut st, 3.0) as f64).collect();
        let ll: Vec<f64> = (0..n).map(|_| rnd(&mut st, 5.0) as f64).collect();
        let masked: Vec<bool> = (0..n).map(|i| i > 0 && rnd(&mut st, 1.0) > 0.5).collect();
        let alpha = 0.3 + (rnd(&mut st, 1.0) + 1.0) as f64 * 0.35;
        let tau = [0.5, 2.0, f64::INFINITY][(((rnd(&mut st, 1.0) + 1.0) * 1.5) as usize).min(2)];
        let delta = [0.0, 0.25, 1.0][(((rnd(&mut st, 1.0) + 1.0) * 1.5) as usize).min(2)];
        let want = pick_before_sinit(&ng, &ll, alpha, tau, delta, &masked);
        moved += usize::from(want != 0);
        gated += usize::from(ng[0] - ng[1] >= tau);
        for learn in [Vec::new(), vec![0.0; n], vec![2.0; n], vec![0.5; n]] {
            assert_eq!(
                pick_masked(&ng, &ll, alpha, tau, delta, &masked, &learn),
                want,
                "{ng:?} {ll:?} {masked:?} {learn:?}"
            );
        }
        assert_eq!(pick(&ng, &ll, alpha, tau, delta), pick_before_sinit(&ng, &ll, alpha, tau, delta, &[]));
    }
    assert!(
        moved > 150 && gated > 150,
        "premise: the lists move the choice ({moved}) and meet the gate ({gated}) often"
    );
}

/// docs/spec/learning.md §7.4 and §7.5. The learning term is relative to the first candidate: the same constant on every candidate changes nothing, and a taught
/// candidate gains its difference. Where the n-gram is sure (margin 3 >= tau 2) and candidate 2 is taught, candidate 1 (no learning, the better
/// small-model score) is out: the result is 0 or 2, never 1; candidate 2 still has to win by delta; a masked taught candidate opens nothing; and
/// where the margin is under tau everyone competes with the learning term added.
#[test]
fn the_learning_term_is_relative_and_a_taught_candidate_opens_the_gate() {
    let (ng, ll) = ([0.0, -3.0, -3.2], [-5.0, 0.0, -1.0]);
    let pick = |learn: &[f64], delta: f64, masked: &[bool]| pick_masked(&ng, &ll, 1.0, 2.0, delta, masked, learn);
    assert_eq!(pick(&[], 0.0, &[]), 0, "premise: no learning, the margin keeps the first");
    assert_eq!(
        pick(&[0.0, 0.0, 1.0], 0.0, &[]),
        2,
        "taught candidate 2: -3.2 - 1 + 1 beats -5, candidate 1 (-3, the better score) is out"
    );
    assert_eq!(pick(&[3.0, 3.0, 4.0], 0.0, &[]), 2, "a constant on every candidate changes nothing");
    assert_eq!(pick(&[0.0, 0.0, 0.5], 0.0, &[]), 2);
    assert_eq!(pick(&[0.0, 0.0, 0.5], 2.0, &[]), 0, "candidate 2 gains 1.3 over the first, under delta 2");
    assert_eq!(pick(&[0.0, 0.0, 0.5], 1.0, &[]), 2, "and over delta 1");
    assert_eq!(
        pick(&[0.0, 0.0, 1.0], 0.0, &[false, false, true]),
        0,
        "a masked taught candidate cannot win and opens nothing"
    );
    assert_eq!(pick(&[0.0, 1.0, 0.0], 0.0, &[]), 1, "taught candidate 1 is the one the gate lets through");
    assert_eq!(
        pick(&[0.5, 0.5, 0.0], 0.0, &[]),
        0,
        "the first taught and the rest not: nothing is above it, the gate keeps the first"
    );
    // under tau (margin 1): everyone competes, the learning term is added to the taught
    let ng_close = [0.0, -1.0, -1.2];
    assert_eq!(pick_masked(&ng_close, &ll, 1.0, 2.0, 0.0, &[], &[0.0, 0.0, 1.0]), 1, "-1 beats -1.2 - 1 + 1");
    assert_eq!(pick_masked(&ng_close, &ll, 1.0, 2.0, 0.0, &[], &[0.0, 0.0, 3.0]), 2, "-1.2 - 1 + 3 beats -1");
}

/// docs/spec/learning.md §7.4 and §7.5. The fine layer: `EPS_SINIT_FINE * (b_i - b_0)`, both signs, whatever the small model says. The mid layer:
/// `EPS_SINIT_MID * max(b_i - b_0, 0)`, and only where `ll_i > ll_0` (equal is 0 too); the coarse layer the same with `EPS_SINIT_COARSE`; a taught anchor against an
/// unlearned candidate is 0 (it only lifts). A `Learning` has one layer, so the layers never add (that the engine hands over the longest one is `engine_learn.rs`,
/// `sinit_the_job_reads_the_longest_layer_that_has_a_record`). `scale` multiplies all three; no `b` is no term.
#[test]
fn the_learning_term_is_the_fine_layer_or_the_gated_mid_or_coarse_layer() {
    use SinitLayer::{Coarse, Fine, Mid};
    let ll = [-5.0, -4.0, -5.0, -6.0];
    let term = |layer: SinitLayer, b: &[f64]| Learning { layer, b: b.to_vec(), scale: 1.0 }.term(&ll);
    assert_eq!(
        term(Fine, &[0.0, 0.5, 0.5, 0.5]),
        [0.0, 2.0, 2.0, 2.0],
        "fine: 4 * (b_i - b_0), the model's scores do not matter"
    );
    assert_eq!(
        term(Fine, &[0.5, 0.0, 0.25, 0.0]),
        [0.0, -2.0, -1.0, -2.0],
        "fine: a learned anchor is held against the others, both signs"
    );
    assert_eq!(
        term(Mid, &[0.0, 0.5, 0.5, 0.5]),
        [0.0, 2.0, 0.0, 0.0],
        "mid: 4 * b_i only for ll_i > ll_0 (candidate 2 ties, candidate 3 is lower)"
    );
    assert_eq!(term(Coarse, &[0.0, 0.5, 0.5, 0.5]), [0.0, 1.0, 0.0, 0.0], "coarse: 2 * b_i only for ll_i > ll_0");
    for layer in [Mid, Coarse] {
        assert_eq!(
            term(layer, &[0.5, 0.0, 0.25, 0.0]),
            [0.0; 4],
            "{layer:?}: a learned anchor lifts nothing and presses nothing"
        );
    }
    assert_eq!(term(Mid, &[0.25, 0.5, 0.0, 0.0]), [0.0, 1.0, 0.0, 0.0], "mid: max(b_i - b_0, 0)");
    assert_eq!(term(Coarse, &[0.25, 0.5, 0.0, 0.0]), [0.0, 0.5, 0.0, 0.0], "coarse: max(b_i - b_0, 0)");
    let low = [-4.0, -5.0, -4.0, -6.0]; // ll_i <= ll_0 for every candidate
    for layer in [Mid, Coarse] {
        assert_eq!(
            Learning { layer, b: vec![0.0, 1.0, 1.0, 1.0], scale: 1.0 }.term(&low),
            [0.0; 4],
            "{layer:?}: 0 when ll_i <= ll_0"
        );
    }
    assert_eq!(
        Learning { layer: Fine, b: vec![0.0, 1.0, 1.0, 1.0], scale: 1.0 }.term(&low),
        [0.0, 4.0, 4.0, 4.0],
        "fine is not gated"
    );
    for layer in [Fine, Mid, Coarse] {
        assert_eq!(
            Learning { layer, b: vec![0.0, 0.5], scale: 0.0 }.term(&[-5.0, -4.0]),
            [0.0, 0.0],
            "{layer:?}: scale 0 is no learning"
        );
    }
    assert_eq!(Learning { layer: Fine, b: vec![0.0, 0.5], scale: 3.0 }.term(&[-5.0, -4.0]), [0.0, 6.0]);
    assert_eq!(Learning { layer: Mid, b: vec![0.0, 0.5], scale: 3.0 }.term(&[-5.0, -4.0]), [0.0, 6.0]);
    assert_eq!(Learning { layer: Coarse, b: vec![0.0, 0.5], scale: 3.0 }.term(&[-5.0, -4.0]), [0.0, 3.0]);
    assert_eq!(Learning::default().term(&ll), [0.0; 4]);
    assert_eq!(
        Learning { layer: Coarse, b: vec![0.0, 0.5], scale: 1.0 }.term(&[-5.0, -4.0, -9.0]),
        [0.0, 1.0, 0.0],
        "a short `b` is 0 for the rest"
    );
    // end to end through `pick_masked`. N-gram sure (margin 3 >= tau 2): a taught candidate 2 is let through by any layer (the gated ones because the model
    // scores it above the anchor).
    let (ng, ll3) = ([0.0, -3.0, -3.2], [-5.0, 0.0, -1.0]);
    let go = |l: Learning, ng: &[f64], ll: &[f64]| pick_masked(ng, ll, 1.0, 2.0, 0.0, &[], &l.term(ll));
    for layer in [Fine, Mid, Coarse] {
        assert_eq!(go(Learning { layer, b: vec![0.0, 0.0, 0.5], scale: 1.0 }, &ng, &ll3), 2, "{layer:?}");
    }
    // the model scores the taught candidate 2 below the anchor: the gated terms are 0, so the sure n-gram keeps the first; the fine term still lets it through
    let ll_low = [-1.0, 0.0, -1.5];
    for layer in [Mid, Coarse] {
        assert_eq!(
            go(Learning { layer, b: vec![0.0, 0.0, 1.0], scale: 1.0 }, &ng, &ll_low),
            0,
            "{layer:?}: gated by the model"
        );
    }
    assert_eq!(
        go(Learning { layer: Fine, b: vec![0.0, 0.0, 1.0], scale: 1.0 }, &ng, &ll_low),
        2,
        "fine: not gated, -3.2 - 1.5 + 4 against -1"
    );
    // margin under tau: a taught anchor (b_0 = 0.5) against an unlearned candidate 1 the model likes better. Fine holds it (the other sign), the others do not.
    let (ng_close, ll_pref) = ([0.0, -0.5], [-1.0, 0.5]);
    for layer in [Mid, Coarse] {
        assert_eq!(
            go(Learning { layer, b: vec![0.5, 0.0], scale: 1.0 }, &ng_close, &ll_pref),
            1,
            "{layer:?}: only lifts, the unlearned candidate wins on the model"
        );
    }
    assert_eq!(
        go(Learning { layer: Fine, b: vec![0.5, 0.0], scale: 1.0 }, &ng_close, &ll_pref),
        0,
        "fine: the learned anchor is held, -0.5 + 0.5 - 2 against -1"
    );
}

/// Test 3: another candidate that holds the same manual word at the same place may be chosen, and can beat the first.
#[test]
fn another_candidate_holding_the_word_can_win() {
    let syl = strs(&["ㄇㄧˇ", "ㄧㄚˇ", "ㄍㄜ", "ㄏㄠˇ"]);
    let mask = manual_mask(&syl, &["米雅歌好", "米亞哥好", "米雅歌號"], &mia(), true);
    assert_eq!(mask, [false, true, false]);
    assert_eq!(
        pick_masked(&[0.0, -0.5, -1.0], &[-5.0, 0.0, -1.0], 1.0, 2.0, 0.0, &mask, &[]),
        2,
        "candidate 2 holds the word and scores higher than 0"
    );
}

/// Test 4: only `manual` rows make a `ManualSet`; a word of another tag (`names`) is not protected and the rerank may still replace it.
#[test]
fn only_manual_tagged_rows_are_protected() {
    let base = "ㄇㄧˇ 米 -3.0\nㄧㄚˇ 雅 -3.0\nㄍㄜ 歌 -3.0\n";
    let overlay = "ㄇㄧˇ-ㄧㄚˇ-ㄍㄜ\t米雅歌\t-5.0\tnames\nㄇㄧˇ-ㄧㄚˇ-ㄍㄜ\t咪雅歌\t-5.0\tmanual\n";
    let lex = crate::Lexicon::parse_with(base, Some(overlay)).unwrap();
    assert_eq!(lex.manual().len(), 1);
    let set = lex.manual();
    let syl = strs(&MIA);
    assert_eq!(manual_mask(&syl, &["咪雅歌", "咪亞哥"], set, true), [false, true], "the manual row protects");
    assert_eq!(manual_mask(&syl, &["米雅歌", "米亞哥"], set, true), [false, false], "the names row does not");
    assert_eq!(
        pick_masked(
            &[0.0, -0.5],
            &[-5.0, 0.0],
            1.0,
            2.0,
            0.0,
            &manual_mask(&syl, &["米雅歌", "米亞哥"], set, true),
            &[]
        ),
        1,
        "so it is replaced"
    );
    assert!(
        crate::Lexicon::parse_with(base, Some("ㄇㄧˇ-ㄧㄚˇ-ㄍㄜ\t米雅\t-5.0\tmanual\n")).unwrap().manual().is_empty(),
        "a word that is not one character per syllable is not kept"
    );
}

/// A row marked `whole` protects its word only where the word stands alone; a plain row of the same word protects it everywhere.
#[test]
fn whole_rows_protect_a_word_typed_alone() {
    let lex = |rows: &str| crate::Lexicon::parse("ㄇㄧˇ-ㄧㄚˇ-ㄍㄜ 米雅歌 -3.0\n").unwrap().with_protected(rows);
    let (row, syl) = ("米雅歌\tㄇㄧˇ ㄧㄚˇ ㄍㄜ\tnote", strs(&MIA));
    let twice = [&syl[..], &syl[..]].concat();
    let whole = lex(&format!("{row}\twhole\n")).unwrap();
    let set = whole.manual();
    assert_eq!(manual_mask(&syl, &["米雅歌", "米亞哥"], set, true), [false, true]);
    assert_eq!(manual_mask(&syl, &["米雅歌", "米亞哥"], set, false), [false, false], "text beside it");
    assert_eq!(manual_mask(&twice, &["米雅歌米雅歌", "米亞哥米雅歌"], set, true), [false, false], "a longer stretch");
    let both = lex(&format!("{row}\twhole\n{row}\n")).unwrap();
    assert_eq!(manual_mask(&syl, &["米雅歌", "米亞哥"], both.manual(), false), [false, true]);
    assert!(lex(&format!("{row}\tWhole\n")).is_err(), "another mark");
}

/// `rerank` is the rule the CLI measured: the key reaches the model as k (a Han key changes the LLs, and they are exactly
/// ll_many's with that k); the engine's SENTINEL is the empty k; fewer than two candidates run nothing; only the first TOPK
/// are scored; the choice is `pick` with the profile's alpha, tau and delta (a nonzero delta: tests/tinylm_tiny.rs
/// `rerank_uses_the_files_delta`).
#[test]
fn rerank_is_the_measured_rule() {
    let m = TinyLm::parse(&random_file(false)).unwrap();
    let cands: Vec<String> = (0..10)
        .map(|i| (0..4).map(|j| char::from_u32(0x4e00 + ((i * 7 + j * 3) % 110) as u32).unwrap()).collect())
        .collect();
    let cands: Vec<&str> = cands.iter().map(String::as_str).collect();
    let ng: Vec<f64> = (0..10).map(|i| -0.05 * i as f64).collect();
    let with = |k: &str| m.ll_many(&cands[..TOPK].iter().map(|c| (k, *c)).collect::<Vec<_>>()).unwrap();
    let key = "\u{4e01}\u{4e02}";
    let chat = m.alpha_tau_delta(Profile::Chat);
    let (chosen, ll) = m.rerank(&ng, &cands, key, chat, &[], &Default::default()).unwrap();
    let ll = ll.unwrap();
    assert_eq!(ll, with(key));
    assert_ne!(ll, with(""), "the key is the model's context");
    assert_eq!(m.alpha_tau_delta(Profile::Chat), (0.7, 2.0, 0.0), "a version 1 file");
    assert_eq!(chosen, pick(&ng[..TOPK], &ll, 0.7, 2.0, 0.0));
    assert_eq!(
        m.rerank(&ng, &cands, SENTINEL, chat, &[], &Default::default()).unwrap().1.unwrap(),
        with(""),
        "SENTINEL is the empty k"
    );
    assert_eq!(m.ll_pred(&cands[..TOPK], SENTINEL).unwrap().unwrap(), with(""), "ll_pred: SENTINEL is the empty k too");
    assert_eq!(m.rerank(&ng[..1], &cands[..1], key, chat, &[], &Default::default()).unwrap(), (0, None));
    // params the header check would refuse are refused here too, even when fewer than two candidates would run nothing
    for bad in [
        (f64::NAN, 2.0, 0.0),
        (f64::INFINITY, 2.0, 0.0),
        (0.7, f64::NAN, 0.0),
        (0.7, 2.0, -0.25),
        (0.7, 2.0, f64::NAN),
        (0.7, 2.0, MAX_DELTA + 1.0),
    ] {
        assert_eq!(
            m.rerank(&ng, &cands, key, bad, &[], &Default::default()).unwrap_err(),
            TinyLmError::Format,
            "{bad:?}"
        );
        assert_eq!(
            m.rerank(&ng[..1], &cands[..1], key, bad, &[], &Default::default()).unwrap_err(),
            TinyLmError::Format,
            "{bad:?}"
        );
    }
    assert!(
        m.rerank(&ng, &cands, key, (0.7, f64::INFINITY, 0.0), &[], &Default::default()).is_ok(),
        "an infinite tau is allowed: no threshold"
    );
}

#[test]
fn rerank_confident_skip_and_with_ll_equivalence() {
    let m = TinyLm::parse(&random_file(false)).unwrap();
    let owned = test_cands(4);
    let cands: Vec<&str> = owned.iter().map(String::as_str).collect();
    let chat = m.alpha_tau_delta(Profile::Chat); // (0.7, 2.0, 0.0)
    let ng = [0.0, -2.5, -3.0, -4.0];
    let key = "\u{4e01}\u{4e02}";

    assert_eq!(m.rerank(&ng, &cands, key, chat, &[], &Default::default()).unwrap(), (0, None));
    let (chosen, ll) = m.rerank_with_ll(&ng, &cands, key, chat, &[], &Default::default()).unwrap();
    let ll = ll.expect("rerank_with_ll must always score ll when n >= 2");
    assert_eq!(chosen, 0);
    assert_eq!(ll, m.ll_many(&cands.iter().map(|c| (key, *c)).collect::<Vec<_>>()).unwrap());

    let tau = chat.1;
    assert_eq!(m.rerank(&[0.0, -tau, -5.0], &cands[..3], "", chat, &[], &Default::default()).unwrap(), (0, None));
    assert!(
        m.rerank(&[0.0, -(tau - 1e-9), -5.0], &cands[..3], "", chat, &[], &Default::default()).unwrap().1.is_some()
    );
    assert!(m.rerank(&[f64::NAN, -5.0], &cands[..2], "", chat, &[], &Default::default()).unwrap().1.is_some());
    assert!(m.rerank(&[0.0, f64::NAN], &cands[..2], "", chat, &[], &Default::default()).unwrap().1.is_some());
    assert!(
        m.rerank(&[0.0, -10.0], &cands[..2], "", (0.7, f64::INFINITY, 0.0), &[], &Default::default())
            .unwrap()
            .1
            .is_some()
    );
    assert_eq!(
        m.rerank(&[0.0, -2.5, -3.0], &cands[..3], "", chat, &[false, true, false], &Default::default()).unwrap(),
        (0, None)
    );
    assert!(
        m.rerank(&[0.0, -1.5, -3.0], &cands[..3], "", chat, &[false, true, false], &Default::default())
            .unwrap()
            .1
            .is_some()
    );
}

#[test]
fn rerank_too_long_and_format_checked_before_skip() {
    let m = TinyLm::parse(&random_file(false)).unwrap();
    let long = "\u{4e00}".repeat(m.ctx);
    let short = "\u{4e00}\u{4e01}";
    let chat = m.alpha_tau_delta(Profile::Chat);
    let mut ng_confident = [0.0; 10];
    for (i, v) in ng_confident.iter_mut().enumerate().skip(1) {
        *v = -5.0 * i as f64;
    }

    // TooLong on candidate 0 or candidate 1 even when confident and no SINIT.
    assert_eq!(
        m.rerank(&ng_confident[..2], &[&long, short], "", chat, &[], &Default::default()).unwrap_err(),
        TinyLmError::TooLong
    );
    assert_eq!(
        m.rerank(&ng_confident[..2], &[short, &long], "", chat, &[], &Default::default()).unwrap_err(),
        TinyLmError::TooLong
    );

    // Candidate past TOPK (index TOPK) is outside `cands[..n]`, so it does not trigger TooLong and skips normally.
    let mut nine = vec![short; TOPK + 1];
    nine[TOPK] = &long;
    assert_eq!(m.rerank(&ng_confident, &nine, "", chat, &[], &Default::default()).unwrap(), (0, None));

    // Invalid params still return Format even when confident.
    for bad in [
        (f64::NAN, 2.0, 0.0),
        (f64::INFINITY, 2.0, 0.0),
        (0.7, f64::NAN, 0.0),
        (0.7, 2.0, -0.25),
        (0.7, 2.0, f64::NAN),
        (0.7, 2.0, MAX_DELTA + 1.0),
    ] {
        assert_eq!(
            m.rerank(&ng_confident[..2], &[short, short], "", bad, &[], &Default::default()).unwrap_err(),
            TinyLmError::Format
        );
    }
}

#[test]
fn rerank_sinit_nonzero_b_does_not_skip() {
    let m = TinyLm::parse(&random_file(false)).unwrap();
    let owned = test_cands(3);
    let cands: Vec<&str> = owned.iter().map(String::as_str).collect();
    let chat = m.alpha_tau_delta(Profile::Chat);
    let ng = [0.0, -5.0, -6.0];

    for layer in [SinitLayer::Fine, SinitLayer::Mid, SinitLayer::Coarse] {
        for b in [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.0, 0.0, f64::NAN]] {
            let learn = Learning { layer, scale: 1.0, b };
            assert!(
                m.rerank(&ng, &cands, "", chat, &[], &learn).unwrap().1.is_some(),
                "{layer:?} must not skip with non-zero b"
            );
        }
    }

    // Non-zero entry past `n` (cands.len()) is outside `b[..n]`, so it still skips.
    let learn_past_n = Learning { layer: SinitLayer::Fine, scale: 1.0, b: vec![0.0, 0.0, 0.0, 1.0] };
    assert_eq!(m.rerank(&ng, &cands, "", chat, &[], &learn_past_n).unwrap(), (0, None));
}

#[test]
fn rerank_colloquial_skip_eff_tau_too_long_sinit_and_with_ll() {
    let co = tiny_colloquial("skip");
    let mut m = TinyLm::parse(&random_file(false)).unwrap();
    // Make plain.tau (4.0) differ from colloquial::cell(Standard).1 (2.0).
    m.chat[RerankLevel::Standard as usize].1 = 4.0;
    let owned = test_cands(2);
    let cands: Vec<&str> = owned.iter().map(String::as_str).collect();
    let words_finite = [vec!["a"], vec!["b"]];
    let words_nonfinite = [vec!["a"], vec!["unk"]];

    // Finite col uses cell.tau = 2.0.
    assert_eq!(
        m.rerank_colloquial(
            &[0.0, -2.0],
            &cands,
            &words_finite,
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default()
        )
        .unwrap(),
        (0, None)
    );
    assert!(
        m.rerank_colloquial(
            &[0.0, -(2.0 - 1e-9)],
            &cands,
            &words_finite,
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default()
        )
        .unwrap()
        .1
        .is_some()
    );

    // Non-finite col falls back to plain.tau = 4.0.
    assert!(
        m.rerank_colloquial(
            &[0.0, -2.5],
            &cands,
            &words_nonfinite,
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default()
        )
        .unwrap()
        .1
        .is_some()
    );
    assert_eq!(
        m.rerank_colloquial(
            &[0.0, -4.0],
            &cands,
            &words_nonfinite,
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default()
        )
        .unwrap(),
        (0, None)
    );

    // rerank_colloquial_with_ll forces ll even when confident.
    let (chosen, ll) = m
        .rerank_colloquial_with_ll(
            &[0.0, -2.5],
            &cands,
            &words_finite,
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default(),
        )
        .unwrap();
    assert_eq!(chosen, 0);
    assert!(ll.is_some());

    // n < 2 returns (0, None); TooLong checked before skip; SINIT prevents skip.
    assert_eq!(
        m.rerank_colloquial(
            &[0.0, -5.0],
            &cands,
            &words_finite[..1],
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default()
        )
        .unwrap(),
        (0, None)
    );
    let long = "\u{4e00}".repeat(m.ctx);
    assert_eq!(
        m.rerank_colloquial(
            &[0.0, -10.0],
            &[cands[0], &long],
            &words_finite,
            "",
            &co,
            RerankLevel::Standard,
            &[],
            &Default::default()
        )
        .unwrap_err(),
        TinyLmError::TooLong
    );
    let learn = Learning { layer: SinitLayer::Fine, scale: 1.0, b: vec![0.0, 1.0] };
    assert!(
        m.rerank_colloquial(&[0.0, -5.0], &cands, &words_finite, "", &co, RerankLevel::Standard, &[], &learn)
            .unwrap()
            .1
            .is_some()
    );
}

/// PROP-3AB-RERANK-PRED: `stretch_skips_confident` says "skip" exactly when `rerank` / `rerank_colloquial` return `Ok((0, None))` (no forward pass),
/// over gaps at and around tau, NaN and infinite scores, tau = +inf, non-zero / NaN / short / past-n weights, non-finite col and fewer words than
/// scores; and it never says "skip" for a `TooLong` candidate or invalid params.
#[test]
fn stretch_skips_confident_matches_rerank_inner() {
    let co = tiny_colloquial("parity");
    let mut m = TinyLm::parse(&random_file(false)).unwrap();
    m.chat[RerankLevel::Standard as usize].1 = 4.0; // plain tau 4.0, the colloquial cell's tau 2.0
    let owned = test_cands(3);
    let cands: Vec<&str> = owned.iter().map(String::as_str).collect();
    let lens: Vec<usize> = cands.iter().map(|c| c.chars().count()).collect();
    let chat = m.params(Profile::Chat, RerankLevel::Standard);
    let ngs: [&[f64]; 10] = [
        &[0.0, -2.0, -3.0],
        &[0.0, -(2.0 - 1e-9), -3.0],
        &[0.0, -4.0, -5.0],
        &[0.0, -(4.0 - 1e-9), -5.0],
        &[0.0, -10.0, -11.0],
        &[f64::NAN, -5.0, -6.0],
        &[0.0, f64::NAN, -6.0],
        &[0.0, f64::NEG_INFINITY, -6.0],
        &[0.0],
        &[0.0, -10.0],
    ];
    let bs: [&[f64]; 7] = [
        &[],
        &[0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, 0.5, 0.0],
        &[0.0, 0.0, f64::NAN],
        &[0.0, 0.0, 0.0, 1.0],
        &[0.0],
    ];
    let (finite, nonfinite, short) =
        ([vec!["a"], vec!["b"], vec!["a"]], [vec!["a"], vec!["unk"], vec!["b"]], [vec!["a"]]);
    let wordsets: [&[Vec<&str>]; 3] = [&finite, &nonfinite, &short];
    let mut skips = 0;
    for ng in ngs {
        for b in bs {
            let learn = Learning { layer: SinitLayer::Fine, scale: 1.0, b: b.to_vec() };
            for params in [chat, (0.7, f64::INFINITY, 0.0), (0.7, 0.0, 0.0)] {
                let want = matches!(m.rerank(ng, &cands, "", params, &[], &learn), Ok((0, None)));
                assert_eq!(
                    m.stretch_skips_confident(ng, b, &lens, params, None, RerankLevel::Standard),
                    want,
                    "plain {ng:?} {b:?} {params:?}"
                );
                skips += usize::from(want);
            }
            for words in wordsets {
                let want = matches!(
                    m.rerank_colloquial(ng, &cands, words, "", &co, RerankLevel::Standard, &[], &learn),
                    Ok((0, None))
                );
                let got = m.stretch_skips_confident(ng, b, &lens, chat, Some((&co, words)), RerankLevel::Standard);
                assert_eq!(got, want, "colloquial {ng:?} {b:?} {words:?}");
                skips += usize::from(want);
            }
        }
    }
    assert!(skips > 20, "the grid has skips to compare: {skips}");
    // TooLong and invalid params are the job's: never a skip, even when confident.
    let long = "\u{4e00}".repeat(m.ctx);
    let too_long = [2, long.chars().count()];
    assert!(!m.stretch_skips_confident(&[0.0, -10.0], &[], &too_long, chat, None, RerankLevel::Standard));
    assert!(!m.stretch_skips_confident(
        &[0.0, -10.0],
        &[],
        &too_long,
        chat,
        Some((&co, &finite[..2])),
        RerankLevel::Standard
    ));
    for bad in [(f64::NAN, 2.0, 0.0), (0.7, f64::NAN, 0.0), (0.7, 2.0, -0.25), (0.7, 2.0, MAX_DELTA + 1.0)] {
        assert!(!m.stretch_skips_confident(&[0.0, -10.0], &[], &lens, bad, None, RerankLevel::Standard), "{bad:?}");
    }
}

#[test]
fn broken_curated_counts_handles_spans_merges_splits_and_unicode() {
    let curated = |w: &str| matches!(w, "台北" | "醫學" | "中心" | "我" | "𠀀𠀁" | "𠀀");
    assert_eq!(broken_curated_counts::<&str, &[&str]>(&[], curated), Vec::<u16>::new());
    assert_eq!(broken_curated_counts(&[vec!["台北"]], curated), vec![0]);

    // Single-char curated word ("我", "𠀀") is ignored even if curated.
    assert_eq!(broken_curated_counts(&[vec!["我", "𠀀"], vec!["我𠀀"]], curated), vec![0, 0]);

    // Anchor has "台北" [0, 2) and "中心" [2, 4).
    // Cand 1: same-span homophone replacement -> 0.
    // Cand 2: superset merge -> 0.
    // Cand 3: 2-way split of "台北" -> 1.
    // Cand 4: 2-way split of both -> 2.
    // Cand 5: misaligned overlapping split ("台" [0,1), "北中" [1,3), "心" [3,4)) -> breaks both -> 2.
    let paths = vec![
        vec!["台北", "中心"],
        vec!["臺北", "忠信"],
        vec!["台北中心"],
        vec!["台", "北", "中心"],
        vec!["台", "北", "中", "心"],
        vec!["台", "北中", "心"],
    ];
    assert_eq!(broken_curated_counts(&paths, curated), vec![0, 0, 0, 1, 2, 2]);

    // 3-way split & Unicode astral scalar value count (4-byte chars).
    let curated3 = |w: &str| matches!(w, "台大醫" | "𠀀𠀁");
    let u_paths = vec![
        vec!["台大醫", "𠀀𠀁"],
        vec!["台", "大", "醫", "𠀀𠀁"],
        vec!["台大醫", "𠀀", "𠀁"],
        vec!["台", "大", "醫", "𠀀", "𠀁"],
    ];
    assert_eq!(broken_curated_counts(&u_paths, curated3), vec![0, 1, 1, 2]);
}

#[test]
fn pick_masked_penalized_enforces_gamma_split_and_preserves_masks_and_sinit() {
    // Gain 1.4 * 2.0 - 0.1 = 2.7 < GAMMA_SPLIT (3.0) -> rejected.
    assert_eq!(pick_masked_penalized(&[0.0, -0.1], &[0.0, 2.0], 1.4, 2.0, 0.0, &[], &[], &[0, 1]), 0);
    // Gain 1.4 * 2.5 - 0.1 = 3.4 >= GAMMA_SPLIT (3.0) with delta 0.0 -> accepted.
    assert_eq!(pick_masked_penalized(&[0.0, -0.1], &[0.0, 2.5], 1.4, 2.0, 0.0, &[], &[], &[0, 1]), 1);
    // With delta 0.5: 3.4 - 3.0 = 0.4 < 0.5 -> rejected; gain 3.5 >= 3.0 + 0.5 -> accepted.
    assert_eq!(pick_masked_penalized(&[0.0, -0.1], &[0.0, 2.5], 1.4, 2.0, 0.5, &[], &[], &[0, 1]), 0);
    assert_eq!(pick_masked_penalized(&[0.0, -0.0], &[0.0, 2.5], 1.4, 2.0, 0.5, &[], &[], &[0, 1]), 1);
    // Multiple broken spans stack linearly (2 * 3.0 = 6.0).
    assert_eq!(pick_masked_penalized(&[0.0, -0.1], &[0.0, 4.0], 1.4, 2.0, 0.0, &[], &[], &[0, 2]), 0);

    // manual_mask still blocks masked candidates even when unpenalized; unmasked candidate still faces GAMMA_SPLIT.
    let ng = [0.0, -0.1, -0.1];
    let ll = [0.0, 3.0, 2.0];
    assert_eq!(pick_masked_penalized(&ng, &ll, 1.4, 2.0, 0.0, &[false, true, false], &[], &[0, 0, 1]), 0);
    assert_eq!(pick_masked_penalized(&ng, &[0.0, 3.0, 2.5], 1.4, 2.0, 0.0, &[false, true, false], &[], &[0, 0, 1]), 2);

    // SINIT taught(i) gate: ng[0] - ng[1] >= tau (sure), candidate 1 is taught (learn[1] > learn[0]).
    // SINIT opens the gate, but GAMMA_SPLIT = 3.0 still applies to candidate 1's score.
    assert_eq!(pick_masked_penalized(&[0.0, -3.0], &[-2.0, 0.0], 1.0, 2.0, 0.0, &[], &[0.0, 2.5], &[0, 1]), 0);
    assert_eq!(pick_masked_penalized(&[0.0, -3.0], &[-2.0, 0.0], 1.0, 2.0, 0.0, &[], &[0.0, 4.5], &[0, 1]), 1);
}
