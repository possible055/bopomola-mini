use super::colloquial::*;
use crate::lm::Lm;
use crate::tinylm::{pick, pick_masked, RerankLevel};
use std::sync::Arc;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

/// The `.sjtl` header's chat standard triple of the 會意 SJ-SR-10-31M file (the fallback of a col that is not finite; the same triple the 會意 SJ-SR-8-15M
/// file had): not one of the three cells.
const HEADER_STANDARD: (f64, f64, f64) = (0.3, 2.0, 0.25);

#[test]
fn sigmoid_does_not_overflow() {
    close(sigmoid(0.0), 0.5);
    close(sigmoid(2.0), 1.0 / (1.0 + (-2.0f64).exp()));
    assert_eq!(sigmoid(2000.0), 1.0);
    assert_eq!(sigmoid(-2000.0), 0.0);
    assert!(sigmoid(-800.0).is_finite() && sigmoid(800.0).is_finite());
}

/// The term is a difference to the anchor: col_0 drops out, a candidate equal to the anchor gets nothing, and the gate reads ll_0.
#[test]
fn fuse_is_relative_to_the_anchor_and_gated_by_ll_0() {
    let (ll, col) = ([-10.0, -9.0, -12.0], [-5.0, -4.0, -3.0]);
    let k = MU / STANDARD.0;
    let eff = fuse(&ll, &col, STANDARD.0);
    close(eff[0], -10.0);
    close(eff[1], -9.0 + sigmoid(1.0) * k * 1.0);
    close(eff[2], -12.0 + sigmoid(-2.0) * k * 2.0);
    // adding a constant to every col changes nothing (relative to the anchor)
    let shifted = fuse(&ll, &col.map(|c| c + 100.0), STANDARD.0);
    for (a, b) in eff.iter().zip(&shifted) {
        close(*a, *b);
    }
    // an extreme gap saturates the gate instead of overflowing
    let eff = fuse(&[-1.0, -5000.0], &[0.0, 40.0], STANDARD.0);
    assert!(eff.iter().all(|x| x.is_finite()));
}

/// The registered cell decides, not the header triple: with ng [-10.0, -10.3] and ll [-5.0, -4.2], candidate 1 gains 1.4 * 0.8 - 0.3 = 0.82 at the
/// standard alpha 1.4 (delta 0 takes it) but 1.2 * 0.8 - 0.3 = 0.66 at the conservative cell (below its delta 1) and 0.3 * 0.8 - 0.3 = -0.06 at the
/// header's alpha 0.3. With ll [-5.0, -3.8] the conservative gain is 1.2 * 1.2 - 0.3 = 1.14, which its delta 1 takes.
#[test]
fn fused_pick_uses_the_registered_cell() {
    assert_eq!(
        fused_pick(&[-10.0, -10.3], &[-5.0, -4.2], &[0.0, 0.0], STANDARD, &[], &[]),
        1,
        "alpha 1.4: gain 0.82 >= delta 0"
    );
    assert_eq!(
        fused_pick(&[-10.0, -10.3], &[-5.0, -4.2], &[0.0, 0.0], CONSERVATIVE, &[], &[]),
        0,
        "gain 0.66 < delta 1"
    );
    assert_eq!(
        fused_pick(&[-10.0, -10.3], &[-5.0, -3.8], &[0.0, 0.0], CONSERVATIVE, &[], &[]),
        1,
        "gain 1.14 >= delta 1"
    );
    assert_eq!(
        pick(&[-10.0, -10.3], &[-5.0, -4.2], HEADER_STANDARD.0, HEADER_STANDARD.1, HEADER_STANDARD.2),
        0,
        "premise: the header triple keeps the first"
    );
    assert_eq!(
        fused_pick(&[-10.0, -10.3], &[-5.0, -4.8], &[0.0, 0.0], STANDARD, &[], &[]),
        0,
        "gain 1.4 * 0.2 - 0.3 < delta 0"
    );
    // tau: an n-gram margin of 2 or more keeps the first whatever the small model says
    assert_eq!(fused_pick(&[-10.0, -12.0], &[-50.0, 0.0], &[0.0, 0.0], STANDARD, &[], &[]), 0);
    assert_eq!(fused_pick(&[-10.0, -11.9], &[-50.0, 0.0], &[0.0, 0.0], STANDARD, &[], &[]), 1);
}

/// docs/spec/learning.md §7.4 and §7.5 in the fused routes. `learn` empty or all 0 is the pick before the term (the plain `pick` over `fuse`); where the n-gram
/// is sure (margin 3 >= tau 2) and candidate 2 is taught, candidate 1 (the better small-model score) cannot be chosen in `fused_pick`, in
/// `guarded_pick`'s fused route, or in its plain fallback (a col that is not finite), and candidate 2 still has to win by delta.
#[test]
fn the_learning_term_reaches_every_route_and_a_taught_candidate_opens_the_gate() {
    let (ng, ll, col) = ([0.0, -3.0, -3.2], [-5.0, 0.0, -1.0], [0.0, 0.0, 0.0]);
    let (plain, cell) = ((1.0, 2.0, 0.0), (1.0, 2.0, 0.0));
    let learn = [0.0, 0.0, 1.0];
    let nan = [0.0, f64::NAN, 0.0];
    assert_eq!(fused_pick(&ng, &ll, &col, cell, &[], &[]), 0, "premise: the margin keeps the first");
    assert_eq!(fused_pick(&ng, &ll, &col, cell, &[], &[0.0; 3]), 0, "all 0 is no term");
    assert_eq!(fused_pick(&ng, &ll, &col, cell, &[], &learn), 2);
    assert_eq!(
        fused_pick(&ng, &ll, &col, (1.0, 2.0, 2.0), &[], &[0.0, 0.0, 0.5]),
        0,
        "delta 2: gain 1.3 is not enough"
    );
    assert_eq!(fused_pick(&ng, &ll, &col, (1.0, 2.0, 1.0), &[], &[0.0, 0.0, 0.5]), 2, "delta 1: it is");
    assert_eq!(guarded_pick(&ng, &ll, &col, cell, plain, &[], &learn), 2, "the fused route");
    assert_eq!(guarded_pick(&ng, &ll, &nan, cell, plain, &[], &[]), 0, "premise: the fallback keeps the first");
    assert_eq!(
        guarded_pick(&ng, &ll, &nan, cell, plain, &[], &learn),
        2,
        "the fallback route (plain pick) has the term too"
    );
    assert_eq!(
        guarded_pick(&ng, &ll, &nan, cell, plain, &[false, false, true], &learn),
        0,
        "a masked taught candidate opens nothing"
    );
    // the term is as `pick_masked` has it on the fused scores
    let eff = fuse(&ll, &[0.0, -2.0, 1.0], 0.7);
    assert_eq!(
        fused_pick(&ng, &ll, &[0.0, -2.0, 1.0], (0.7, 2.0, 0.0), &[], &[0.0, 0.0, 1.0]),
        pick_masked(&ng, &eff, 0.7, 2.0, 0.0, &[], &[0.0, 0.0, 1.0])
    );
}

/// A col that is +inf, -inf or NaN (the anchor's or another candidate's) must not decide: the plain pick with the given triple is used.
/// With ng [-10.0, -10.3], ll [-5.0, -3.8] the plain (header) triple (0.3, 2, 0.25) keeps candidate 0; a +inf col would make the fused score of
/// candidate 1 infinite (and a -inf anchor col makes col_1 - col_0 infinite) and so pick it.
#[test]
fn non_finite_col_falls_back_to_the_plain_pick() {
    let (ng, ll, plain) = ([-10.0, -10.3], [-5.0, -3.8], HEADER_STANDARD);
    assert_eq!(fused_pick(&ng, &ll, &[0.0, f64::INFINITY], STANDARD, &[], &[]), 1, "premise: unguarded, +inf decides");
    assert_eq!(guarded_pick(&ng, &ll, &[0.0, f64::INFINITY], STANDARD, plain, &[], &[]), 0);
    assert_eq!(guarded_pick(&ng, &ll, &[f64::NEG_INFINITY, 0.0], STANDARD, plain, &[], &[]), 0, "-inf anchor");
    assert_eq!(guarded_pick(&ng, &ll, &[0.0, f64::NAN], STANDARD, plain, &[], &[]), 0);
    assert_eq!(
        guarded_pick(&ng, &ll, &[0.0, 0.0], STANDARD, plain, &[], &[]),
        fused_pick(&ng, &ll, &[0.0, 0.0], STANDARD, &[], &[]),
        "finite cols: the term as before"
    );
}

/// docs/spec/semantic-rerank.md §4.4: each level's `fused_pick` uses its own (alpha, tau, delta). With no colloquial or channel term (equal col) a
/// candidate gains alpha * dll - dng over candidate 0. List 1 (dng 1.0, dll 0.6) gains 0.84 - 1.0 < 0 at the standard (and aggressive) alpha 1.4 and
/// 0.72 - 1.0 < 0 at the conservative alpha 1.2: no level takes it; list 2 (dng 0.4, dll 0.8) gains 0.72, which the standard delta 0
/// takes and the conservative delta 1 does not (0.56); list 3 (dng 1.9, dll 5) gains 5.1 and 4.1: all take it. The aggressive cell is the standard
/// one (docs/spec/semantic-rerank.md §4.4), so those two rows are equal.
#[test]
fn each_level_picks_with_its_own_cell() {
    let lists = [([0.0, -1.0], [0.0, 0.6]), ([0.0, -0.4], [0.0, 0.8]), ([0.0, -1.9], [0.0, 5.0])];
    let by_level = |l| lists.map(|(ng, ll)| fused_pick(&ng, &ll, &[0.0; 2], cell(l), &[], &[]));
    assert_eq!(by_level(RerankLevel::Standard), [0, 1, 1]);
    assert_eq!(by_level(RerankLevel::Conservative), [0, 0, 1]);
    assert_eq!(by_level(RerankLevel::Aggressive), [0, 1, 1]);
    assert_eq!(STANDARD, (1.4, 2.0, 0.0));
    assert_eq!(CONSERVATIVE, (1.2, 2.0, 1.0));
    assert_eq!(AGGRESSIVE, STANDARD);
    assert_eq!(
        [cell(RerankLevel::Standard), cell(RerankLevel::Conservative), cell(RerankLevel::Aggressive)],
        [STANDARD, CONSERVATIVE, AGGRESSIVE]
    );
}

/// The colloquial term weighs the same in the fused score at every alpha (s = ng + alpha * ll + g * MU * dcol), so the coefficient in ll_eff is
/// MU / alpha of the level's alpha. With ng [0, -0.5] and ll equal (gate 0.5) candidate 1 gains -0.5 + 0.25 * dcol: it passes a level's delta at
/// dcol = 2 + 4 * delta, whatever the level's alpha (a divisor from another level's alpha moves the threshold); each cell is checked just below
/// and just above.
#[test]
fn the_term_weighs_the_same_at_every_alpha() {
    let (ng, ll) = ([0.0, -0.5], [-5.0, -5.0]);
    for cell in [STANDARD, CONSERVATIVE, AGGRESSIVE] {
        let col_at = 2.0 + 4.0 * cell.2;
        let c = |col: f64| fused_pick(&ng, &ll, &[0.0, col], cell, &[], &[]);
        assert_eq!([c(col_at - 0.2), c(col_at + 0.2)], [0, 1], "the colloquial term {cell:?}");
    }
    // fuse itself: the coefficient is MU / alpha with the alpha given
    let eff = fuse(&[-5.0, -5.0], &[0.0, 10.0], 1.0);
    close(eff[1], -5.0 + sigmoid(0.0) * (MU / 1.0) * 10.0);
}

/// docs/spec/decoder.md §7, test 5: the mask holds in `guarded_pick`'s fallback too. A non-finite col makes the plain `pick` decide (here with
/// triple (1, 2, 0): candidate 1 scores -0.5 against -5 and wins, candidate 2 -4 would win without candidate 1); the fallback never goes to a masked candidate,
/// and the fused path (finite cols) masks the same way.
#[test]
fn the_fallback_does_not_fall_back_to_a_masked_candidate() {
    let (ng, ll, plain) = ([0.0, -0.5, -3.0], [-5.0, 0.0, -1.0], (1.0, 2.0, 0.0));
    let nan = [0.0, f64::NAN, 0.0];
    assert_eq!(
        guarded_pick(&ng, &ll, &nan, STANDARD, plain, &[], &[]),
        1,
        "premise: unmasked, the fallback takes candidate 1"
    );
    assert_eq!(guarded_pick(&ng, &ll, &nan, STANDARD, plain, &[false, true, false], &[]), 2);
    assert_eq!(
        guarded_pick(&ng, &[-1.0, 0.0, -9.0], &nan, STANDARD, plain, &[false, true, false], &[]),
        0,
        "back to the first when it is the best left"
    );
    let (finite, ll) = ([0.0; 3], [-5.0, 0.0, -0.5]);
    assert_eq!(fused_pick(&ng, &ll, &finite, STANDARD, &[], &[]), 1, "premise: the fused path takes candidate 1 too");
    assert_eq!(
        guarded_pick(&ng, &ll, &finite, STANDARD, plain, &[false, true, false], &[]),
        2,
        "the fused path masks as well"
    );
}

/// The level's header triple is the fallback of a non-finite col, whatever the level's cell is.
#[test]
fn the_fallback_is_the_plain_pick_whatever_the_cell() {
    let (ng, ll) = ([-10.0, -10.3], [-5.0, -3.8]);
    for cell in [STANDARD, CONSERVATIVE, AGGRESSIVE] {
        assert_eq!(guarded_pick(&ng, &ll, &[0.0, f64::NAN], cell, (0.3, 2.0, 0.25), &[], &[]), 0);
        assert_eq!(
            guarded_pick(&ng, &ll, &[0.0, f64::NAN], cell, (0.5, 2.0, 0.25), &[], &[]),
            1,
            "the plain triple decides: gain 0.5 * 1.2 - 0.3 = 0.3"
        );
    }
}

#[test]
fn colloquial_table_maps_sjlm() {
    let mut model = b"SJLM0001".to_vec();
    model.extend(4u32.to_le_bytes());
    model.extend(10u64.to_le_bytes());
    model.extend(4u64.to_le_bytes());
    model.extend(0.75f64.to_le_bytes());
    for w in ["<s>", "</s>", "你", "好"] {
        model.extend((w.len() as u16).to_le_bytes());
        model.extend(w.as_bytes());
    }
    for u in [0u64, 0, 6, 4] {
        model.extend(u.to_le_bytes());
    }
    model.extend(2u32.to_le_bytes());
    for c in [0u32, 2] {
        model.extend(c.to_le_bytes());
    }
    for t in [5u64, 4] {
        model.extend(t.to_le_bytes());
    }
    for o in [0u32, 2, 3] {
        model.extend(o.to_le_bytes());
    }
    model.extend(3u32.to_le_bytes());
    for n in [2u32, 3, 1] {
        model.extend(n.to_le_bytes());
    }
    for c in [3u32, 2, 2] {
        model.extend(c.to_le_bytes());
    }

    let dir = std::env::temp_dir().join(format!("shanjie-colloquial-mmap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("colloquial.sjlm");
    std::fs::write(&path, &model).unwrap();

    let table = ColloquialTable::load(&path).unwrap();
    assert!(table.is_mapped(), "ColloquialTable::load must map .sjlm");
    assert_eq!(table.n1, 15.0, "n1 = N + V + 1 = 10 + 4 + 1");

    let mem_lm = Lm::parse(&model).unwrap();
    let expected_n1 = (mem_lm.total() + mem_lm.identity().1 as u64) as f64;
    assert_eq!(table.n1.to_bits(), expected_n1.to_bits());

    let colloq =
        Colloquial::with_table(Arc::new(table), "ㄋㄧˇ 你 -1.0\nㄏㄠˇ 好 -2.0\n", std::io::empty(), None).unwrap();
    let pb_ni = (mem_lm.count("你") + 1) as f64 / expected_n1;
    let pb_hao = (mem_lm.count("好") + 1) as f64 / expected_n1;
    let expected_lc =
        mem_lm.prob("<s>", "你", pb_ni).log10() + mem_lm.prob("你", "好", pb_hao).log10() + mem_lm.eos(1.0, "好");
    assert_eq!(colloq.lc(&["你", "好"]).to_bits(), expected_lc.to_bits());

    drop(colloq);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn fused_and_guarded_pick_penalized_apply_gamma_split_including_non_finite_fallback() {
    let (ng, col_eq) = ([0.0, -0.1], [0.0, 0.0]);
    // Fused chat standard (1.4, 2.0, 0.0): ll gain 2.0 -> 2.8 - 0.1 = 2.7 < 3.0 -> rejected; gain 2.5 -> 3.4 >= 3.0 -> accepted.
    assert_eq!(fused_pick_penalized(&ng, &[0.0, 2.0], &col_eq, STANDARD, &[], &[], &[0, 1]), 0);
    assert_eq!(fused_pick_penalized(&ng, &[0.0, 2.5], &col_eq, STANDARD, &[], &[], &[0, 1]), 1);
    // Delta 0.5 on cell: 3.4 - 3.0 = 0.4 < 0.5 -> rejected; 3.5 >= 3.5 -> accepted.
    assert_eq!(fused_pick_penalized(&ng, &[0.0, 2.5], &col_eq, (1.4, 2.0, 0.5), &[], &[], &[0, 1]), 0);
    assert_eq!(fused_pick_penalized(&[0.0, 0.0], &[0.0, 2.5], &col_eq, (1.4, 2.0, 0.5), &[], &[], &[0, 1]), 1);

    // Guarded finite path matches fused_pick_penalized.
    let plain = (1.0, 2.0, 0.5);
    assert_eq!(guarded_pick_penalized(&ng, &[0.0, 2.0], &col_eq, STANDARD, plain, &[], &[], &[0, 1]), 0);
    assert_eq!(guarded_pick_penalized(&ng, &[0.0, 2.5], &col_eq, STANDARD, plain, &[], &[], &[0, 1]), 1);

    // Guarded non-finite `col` fallback: uses `plain` (alpha=1.0, delta=0.5) AND still applies GAMMA_SPLIT = 3.0!
    // Without broken penalty: 1.0 * 3.1 - 0.1 = 3.0 >= 0.5 -> 1. With broken=1: 3.0 - 3.0 = 0.0 < 0.5 -> 0.
    for bad_col in [&[0.0, f64::NAN], &[f64::NEG_INFINITY, 0.0], &[0.0, f64::INFINITY]] {
        assert_eq!(guarded_pick_penalized(&ng, &[0.0, 3.1], bad_col, STANDARD, plain, &[], &[], &[0, 0]), 1);
        assert_eq!(guarded_pick_penalized(&ng, &[0.0, 3.1], bad_col, STANDARD, plain, &[], &[], &[0, 1]), 0);
        assert_eq!(guarded_pick_penalized(&ng, &[0.0, 3.6], bad_col, STANDARD, plain, &[], &[], &[0, 1]), 1);
    }

    // manual_mask + SINIT taught(i) preserved in both fused and fallback routes.
    assert_eq!(
        guarded_pick_penalized(
            &[0.0, -3.0, -3.0],
            &[-2.0, 0.0, 0.0],
            &[0.0, f64::NAN, 0.0],
            STANDARD,
            (1.0, 2.0, 0.0),
            &[false, true, false],
            &[0.0, 5.0, 2.5],
            &[0, 0, 1]
        ),
        0
    );
    assert_eq!(
        guarded_pick_penalized(
            &[0.0, -3.0, -3.0],
            &[-2.0, 0.0, 0.0],
            &[0.0, f64::NAN, 0.0],
            STANDARD,
            (1.0, 2.0, 0.0),
            &[false, true, false],
            &[0.0, 5.0, 4.5],
            &[0, 0, 1]
        ),
        2
    );
}

#[test]
fn colloquial_table_v2_parity_and_u64_max_no_overflow() {
    let words = ["<s>", "</s>", "你", "好"];
    let uni = [0u64, 0, 6, 4];
    let ctxs: &[(u32, u64, &[(u32, u32)])] = &[(0, 5, &[(2, 3), (3, 2)]), (2, 4, &[(1, 2), (3, 2)])];
    let v1_bytes = crate::lm::tests::lm_bytes(&words, &uni, ctxs);
    let v2_bytes = crate::lm::tests::lm_v2_bytes(&words, &uni, ctxs);

    let dir = std::env::temp_dir().join(format!("shanjie-colloquial-v2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p1 = dir.join("colloq-v1.sjlm");
    let p2 = dir.join("colloq-v2.sjlm");
    std::fs::write(&p1, &v1_bytes).unwrap();
    std::fs::write(&p2, &v2_bytes).unwrap();

    let t1 = Arc::new(ColloquialTable::load(&p1).unwrap());
    let t2 = Arc::new(ColloquialTable::load(&p2).unwrap());
    assert!(t2.is_mapped());
    assert_eq!(t2.lm().index_source(), "mmap");
    assert_eq!(t2.lm().index_bytes(), ([("voff", 0), ("ctx_back", 0)], 0));
    assert_eq!(t2.n1.to_bits(), t1.n1.to_bits());

    let base_lex = "ㄋㄧˇ 你 -1.0\nㄏㄠˇ 好 -2.0\n";
    let mut c1 = Colloquial::with_table(t1, base_lex, std::io::empty(), None).unwrap();
    let mut c2 = Colloquial::with_table(t2, base_lex, std::io::empty(), None).unwrap();
    for (fu, usu) in [(false, false), (true, false), (false, true)] {
        c1.set_first_unigram(fu);
        c2.set_first_unigram(fu);
        c1.set_unseen_start_unigram(usu);
        c2.set_unseen_start_unigram(usu);
        for split in [&["你", "好"][..], &["好", "你"][..], &["未知", "好"][..]] {
            assert_eq!(c2.lc(split).to_bits(), c1.lc(split).to_bits(), "lc mismatch fu={fu} usu={usu} split={split:?}");
            assert_eq!(
                c2.col(split).to_bits(),
                c1.col(split).to_bits(),
                "col mismatch fu={fu} usu={usu} split={split:?}"
            );
        }
    }

    // SEC-SJLM2-10: u64::MAX total N and u64::MAX unigram count must never overflow u64 addition.
    let max_v2 = crate::lm::tests::lm_v2_bytes_full(&words, &[0, 0, u64::MAX, 4], u64::MAX, 10, 0.75, ctxs);
    let p_max = dir.join("colloq-max.sjlm");
    std::fs::write(&p_max, &max_v2).unwrap();
    let t_max = Arc::new(ColloquialTable::load(&p_max).unwrap());
    assert!(t_max.n1.is_finite() && t_max.n1 > 0.0);
    let c_max = Colloquial::with_table(t_max, base_lex, std::io::empty(), None).unwrap();
    let lc_val = c_max.lc(&["你", "好"]);
    assert!(lc_val.is_finite(), "lc with u64::MAX N and count must stay finite, got {lc_val}");

    drop(c1);
    drop(c2);
    drop(c_max);
    std::fs::remove_dir_all(&dir).unwrap();
}
