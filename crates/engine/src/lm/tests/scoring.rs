use super::fixtures::{class_p, classed, tiny, tiny_classes};
use crate::Lexicon;
use crate::lm::model::{KN_MAGIC, KN_N};
use crate::lm::*;
use crate::storage::sha256::{sha256, sha256_hex};
use std::sync::Arc;

/// Python `f"{x:g}"` (the summary line's beta).
#[test]
fn fmt_g_matches_python() {
    for (x, want) in [
        (1.0, "1"),
        (0.5, "0.5"),
        (0.0, "0"),
        (0.25, "0.25"),
        (0.75, "0.75"),
        (0.123456789, "0.123457"),
        (0.0001, "0.0001"),
        (0.00001234, "1.234e-05"),
        (1e-5, "1e-05"),
        (0.999999999, "1"),
    ] {
        assert_eq!(fmt_g(x), want, "{x}");
    }
}

#[test]
fn scores_follow_the_formulas() {
    let lm = Lm::parse(&tiny()).unwrap();
    let back = 1.0 - ((3.0 - 0.75) + (2.0 - 0.75)) / 5.0;
    // seen bigram, unseen next word, context without entries, unknown word
    assert_eq!(lm.prob("<s>", "a", 0.1), (3.0 - 0.75) / 5.0 + back * 0.1);
    assert_eq!(lm.prob("a", "b", 0.1), (1.0 - (2.0 - 0.75) / 4.0) * 0.1);
    assert_eq!(lm.prob("b", "a", 0.1), 0.1);
    assert_eq!(lm.prob("zzz", "qqq", 0.1), 0.1);
    let p_eos: f64 = 4.0 / 10.0;
    assert_eq!(lm.eos(0.5, "a"), 0.5 * ((2.0 - 0.75) / 4.0 + (1.0 - (2.0 - 0.75) / 4.0) * p_eos).log10());
    assert_eq!(lm.eos(0.5, "b"), 0.5 * p_eos.log10());
    assert_eq!((lm.count("a"), lm.count("<s>"), lm.count("zzz"), lm.total()), (6, 0, 0, 10));
}

/// S2k 4.2 on the tiny model: kept bigrams are untouched; every other pair (also `b`, which has no
/// context entry) gets the class term, `back` being 1 there; a word without a class or without an id keeps `back * pb`.
#[test]
fn class_term_applies_to_unkept_pairs_only() {
    let lm = classed();
    let back_a = 1.0 - (2.0 - 0.75) / 4.0;
    assert_eq!(
        lm.prob("<s>", "a", 0.1),
        (3.0 - 0.75) / 5.0 + (1.0 - (3.0 - 0.75 + 2.0 - 0.75) / 5.0) * 0.1,
        "kept bigram unchanged"
    );
    assert_eq!(lm.prob("a", "b", 0.1), class_p(back_a, 0.1, 0, 1, 0.4), "context without this entry: back * class mix");
    assert_eq!(lm.prob("b", "a", 0.1), class_p(1.0, 0.1, 1, 0, 0.6), "context without entries: back is 1");
    assert_ne!(lm.prob("b", "a", 0.1), 0.1);
    assert_eq!(lm.prob("zzz", "a", 0.1), 0.1, "unknown previous word");
    assert_eq!(lm.prob("b", "qqq", 0.1), 0.1, "unknown word");
    let p_eos: f64 = 4.0 / 10.0;
    assert_eq!(lm.eos(0.5, "a"), 0.5 * ((2.0 - 0.75) / 4.0 + back_a * p_eos).log10(), "kept </s> unchanged");
    assert_eq!(lm.eos(0.5, "b"), 0.5 * class_p(1.0, p_eos, 1, 4, 1.0).log10(), "eos goes through the class term");
    assert_eq!(lm.word(0.5, "b", "a", -1.0), 0.5 * class_p(1.0, 10f64.powf(-1.0), 1, 0, 0.6).log10() + -0.5);
    let c = lm.context_of("b");
    assert_eq!(
        lm.word_by_id(0.5, c, lm.word_id("a"), -1.0),
        lm.word(0.5, "b", "a", -1.0),
        "word_by_id is the same function"
    );
    // A model without classes is the old arithmetic (--no-classes).
    let plain = Lm::parse(&tiny()).unwrap();
    assert_eq!(plain.prob("b", "a", 0.1), 0.1);
}

/// The decoder's word terms and both closing terms (sentence end, a fixed next word) use the class term.
#[test]
fn decoder_goes_through_the_class_term() {
    let lm = classed();
    let lex = Arc::new(Lexicon::parse(TINY_LEX).unwrap());
    let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
    let syls = ["ㄅ".to_string()];
    let run = |end| decode_segment_learned(&capped, &syls, &lm, 0.5, "<s>", end, 64, None, true).unwrap();
    let score = |v: &[Scored], w: &str| v.iter().find(|(_, ws)| ws[0].0 == w).unwrap().0;
    let eos = run(End::Eos);
    assert_eq!(score(&eos, "b"), lm.word(0.5, "<s>", "b", -2.0) + lm.eos(0.5, "b"));
    assert_eq!(score(&eos, "a"), lm.word(0.5, "<s>", "a", -1.0) + lm.eos(0.5, "a"));
    let next = run(End::Next { word: "a", lp: -1.0, delta: 0.0 });
    assert_eq!(score(&next, "b"), lm.word(0.5, "<s>", "b", -2.0) + lm.word(0.5, "b", "a", -1.0));
    // Starting from `b` (no context entry): the first word itself is class-scored.
    let from_b = decode_segment_learned(&capped, &syls, &lm, 0.5, "b", End::Eos, 64, None, true).unwrap();
    assert_eq!(score(&from_b, "a"), lm.word(0.5, "b", "a", -1.0) + lm.eos(0.5, "a"));
}

/// `with_reading` adds LAMBDA * max(t, -CAP) to the score of a single-character word's path, so a rare reading can lose the first place; the sandhi
/// reading of 一 costs nothing; a lexicon without it, or with `set_reading_active(false)`, is the decoder as it was.
#[test]
fn reading_decode_adds_the_term_to_the_path_score() {
    use crate::reading::{CAP, LAMBDA};
    let lm = Lm::parse(&tiny()).unwrap();
    // a: best reading x, rare reading y (t -1.1); b has only y; 乙 reads ㄧˊ rarely (t -5.5, clipped to -CAP); 一 reads ㄧˊ as a sandhi reading.
    let text = "x a -0.1\ny a -1.2\ny b -1.5\nㄧ 一 -0.1\nㄧˊ 一 -3.0\nㄧ 乙 -0.5\nㄧˊ 乙 -6.0\n";
    let capped = || {
        let (lex, rd) = crate::reading::test_support::built(text, None, "");
        (CappedLexicon::new(Arc::new(lex), "", &lm, Some(&Demote::parse("").unwrap())).unwrap(), rd)
    };
    let (off, on) = (capped().0, {
        let (c, rd) = capped();
        c.with_reading(rd)
    });
    let run = |c: &CappedLexicon, s: &str| -> Vec<(f64, String)> {
        decode_segment_learned(c, &[s.to_string()], &lm, 0.5, "<s>", End::Eos, 64, None, true)
            .unwrap()
            .into_iter()
            .map(|(sc, ws)| (sc, ws[0].0.to_string()))
            .collect()
    };
    let score = |v: &[(f64, String)], w: &str| v.iter().find(|(_, x)| x == w).unwrap().0;
    let (o, n) = (run(&off, "y"), run(&on, "y"));
    assert_eq!(o[0].1, "a", "premise: without the term the common reading's word wins");
    assert_eq!(n[0].1, "b", "the rare reading of a loses the first place");
    assert!((score(&n, "a") - (score(&o, "a") + LAMBDA * -1.1)).abs() < 1e-9);
    assert!((score(&n, "b") - score(&o, "b")).abs() < 1e-12, "b's only reading: its own best, 0");
    let (o, n) = (run(&off, "ㄧˊ"), run(&on, "ㄧˊ"));
    assert!((score(&n, "一") - score(&o, "一")).abs() < 1e-12, "the sandhi reading is free");
    assert!((score(&n, "乙") - (score(&o, "乙") - LAMBDA * CAP)).abs() < 1e-9, "clipped at -CAP");
    // the switch alone changes nothing about a reading with no single-character word, or a word the lexicon has one reading of
    assert_eq!(
        run(&off, "x").iter().map(|r| r.0.to_bits()).collect::<Vec<_>>(),
        run(&on, "x").iter().map(|r| r.0.to_bits()).collect::<Vec<_>>()
    );
    // the evaluation switch: off, every score is bit for bit the decoder without a table; on again, the term is back
    on.set_reading_active(false);
    let bits = |c: &CappedLexicon| run(c, "y").iter().map(|r| (r.0.to_bits(), r.1.clone())).collect::<Vec<_>>();
    assert_eq!(bits(&on), bits(&off));
    on.set_reading_active(true);
    assert_ne!(bits(&on), bits(&off));
}

/// `RecurGrams::from_text` keeps only pairs of two Han characters out of the last `RECUR_CHARS` scalar values.
#[test]
fn recur_grams_hold_the_han_pairs_of_the_last_64_chars() {
    let n = |t: &str| RecurGrams::from_text(t).len();
    assert!(RecurGrams::from_text("").is_empty());
    assert!(RecurGrams::from_text("甲").is_empty());
    assert_eq!(n("甲乙"), 1);
    // ASCII, digits, punctuation and an emoji break the pairs; a 4-byte Han character (U+20000) is one character.
    assert_eq!(n("甲a乙丙1丁，戊😀己\u{20000}庚"), 3, "乙丙, 己𠀀 and 𠀀庚");
    // Only the last 64 characters are read: 64 distinct Han characters give at most 63 pairs, a first one outside them is not a pair.
    let han: String = (0..70).map(|i| char::from_u32(0x4E00 + i).unwrap()).collect();
    assert_eq!(n(&han), 63);
    let g = RecurGrams::from_text(&han);
    assert!(!g.pairs.contains(&('\u{4E00}', '\u{4E01}')) && g.pairs.contains(&('\u{4E06}', '\u{4E07}')));
}

/// docs/spec/semantic-rerank.md §3.1.1: the pool weight is `POOL_RECUR_GAMMA` per recurring position of the string, only for a context of at least
/// `POOL_RECUR_MIN_CHARS` scalar values after the `RECUR_CHARS` cut (counted in scalar values: an emoji of five is five); an empty set gives 0.
#[test]
fn pool_bonus_needs_32_scalar_values_and_counts_positions() {
    let ctx = |n: usize| RecurGrams::from_text(&format!("{}甲乙", "a".repeat(n - 2)));
    assert_eq!((POOL_RECUR_GAMMA, POOL_RECUR_MIN_CHARS), (2.0, 32));
    assert_eq!(ctx(31).pool_bonus("甲乙"), 0.0, "31 scalar values");
    assert_eq!(ctx(32).pool_bonus("甲乙"), POOL_RECUR_GAMMA);
    assert_eq!(ctx(32).pool_bonus("甲乙甲乙"), 2.0 * POOL_RECUR_GAMMA, "two positions (乙甲 is not in the set)");
    assert_eq!(ctx(32).pool_bonus("丙丁"), 0.0);
    assert_eq!(ctx(32).pool_bonus(""), 0.0);
    // A long text: only the last 64 count, and they are 64 >= 32.
    assert_eq!(
        RecurGrams::from_text(&format!("甲乙{}", "丙".repeat(70))).pool_bonus("甲乙"),
        0.0,
        "the pair was cut off"
    );
    assert_eq!(
        RecurGrams::from_text(&format!("甲乙{}", "a".repeat(62))).pool_bonus("甲乙"),
        POOL_RECUR_GAMMA,
        "64 after the cut"
    );
    // An empty set, however long the context.
    let ascii = RecurGrams::from_text(&"a".repeat(40));
    assert!(ascii.is_empty());
    assert_eq!(ascii.pool_bonus("甲乙"), 0.0);
    assert_eq!(RecurGrams::default().pool_bonus("甲乙"), 0.0);
    // Scalar values, not grapheme clusters: a family emoji (man ZWJ woman ZWJ girl) is five.
    let fam = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
    assert_eq!(fam.chars().count(), 5);
    assert_eq!(RecurGrams::from_text(&format!("甲乙{}", fam.repeat(6))).pool_bonus("甲乙"), POOL_RECUR_GAMMA, "2 + 30");
    assert_eq!(RecurGrams::from_text(&format!("甲乙{}aaaa", fam.repeat(5))).pool_bonus("甲乙"), 0.0, "2 + 29");
}

/// `pool_order`: by `ng + bonus` descending, ties in the decoder's order; `None` for every case the pool stays as it is, never a panic.
#[test]
fn pool_order_sorts_stably_and_refuses_what_it_cannot_order() {
    assert_eq!(pool_order(&[-1.0, -2.0, -3.0], &[0.0, 2.0, 0.0], &[]), Some((vec![1, 0, 2], vec![0.0, -1.0, -3.0])));
    // Ties keep the decoder's order (2 and 0 tie at -1, 1 and 3 at -2).
    assert_eq!(pool_order(&[-1.0, -2.0, -3.0, -2.0], &[0.0, 0.0, 2.0, 0.0], &[]).unwrap().0, [0, 2, 1, 3]);
    // A weight that leaves the order as it is still gives the new scores.
    assert_eq!(pool_order(&[-1.0, -2.0], &[2.0, 0.0], &[]), Some((vec![0, 1], vec![1.0, -2.0])));
    assert_eq!(pool_order(&[-1.0, -2.0], &[0.0, 0.0], &[]), None, "every weight 0");
    assert_eq!(pool_order(&[-1.0, -2.0], &[-0.0, 0.0], &[]), None, "-0 is 0");
    assert_eq!(pool_order(&[-1.0], &[2.0], &[]), None, "one candidate");
    assert_eq!(pool_order(&[], &[], &[]), None);
    assert_eq!(pool_order(&[-1.0, -2.0], &[0.0, 2.0, 0.0], &[]), None, "lengths differ");
    assert_eq!(pool_order(&[-1.0, -2.0, -3.0], &[0.0, 2.0], &[]), None, "lengths differ");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(pool_order(&[-1.0, bad, -3.0], &[0.0, 2.0, 0.0], &[]), None, "ng {bad}");
        assert_eq!(pool_order(&[-1.0, -2.0, -3.0], &[0.0, bad, 0.0], &[]), None, "bonus {bad}");
    }
    assert_eq!(pool_order(&[f64::MAX, -2.0], &[f64::MAX, 0.0], &[]), None, "overflows to infinity");
    // The new first is masked: not reordered. A masked candidate elsewhere does not matter.
    assert_eq!(pool_order(&[-1.0, -2.0, -3.0], &[0.0, 2.0, 0.0], &[false, true, false]), None);
    assert_eq!(pool_order(&[-1.0, -2.0, -3.0], &[0.0, 2.0, 0.0], &[false, false, true]).unwrap().0, [1, 0, 2]);
    assert_eq!(
        pool_order(&[-1.0, -2.0, -3.0], &[0.0, 2.0, 0.0], &[false]).unwrap().0,
        [1, 0, 2],
        "a missing entry is false"
    );
}

/// The recurrence term: a pair inside a word or across a word boundary of the path counts, the first word of a segment has no boundary,
/// and `None` or an empty set is bit for bit the decoder without the argument.
#[test]
fn recurrence_term_reorders_homophones_and_none_is_the_old_decode() {
    let lm = Lm::parse(&tiny()).unwrap();
    let decode = |lex: &str, syls: &[&str], g: Option<&RecurGrams>| {
        let lex = Arc::new(Lexicon::parse(lex).unwrap());
        let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
        let syls: Vec<String> = syls.iter().map(|s| s.to_string()).collect();
        let r = decode_segment_fuzzy(
            &capped,
            &syls,
            &lm,
            0.5,
            "<s>",
            End::Eos,
            64,
            None,
            true,
            0,
            crate::fuzzy::DELTA_SOUND,
            g,
            None,
            None,
        )
        .unwrap();
        r.into_iter()
            .map(|(s, ws)| {
                (s, ws.iter().map(|w| w.0.to_string()).collect::<String>(), ws.iter().map(|w| w.2).sum::<f64>())
            })
            .collect::<Vec<_>>()
    };
    let text = |r: &[(f64, String, f64)]| -> Vec<String> { r.iter().map(|x| x.1.clone()).collect() };
    // Inside a word: two two-syllable homophones of equal score.
    let within = "ㄧ-ㄨ 甲丙 -1.0\nㄧ-ㄨ 乙丁 -1.0\n";
    let (a, b) = (RecurGrams::from_text("乙丁"), RecurGrams::from_text("甲丙"));
    assert_eq!(text(&decode(within, &["ㄧ", "ㄨ"], Some(&a)))[0], "乙丁");
    assert_eq!(text(&decode(within, &["ㄧ", "ㄨ"], Some(&b)))[0], "甲丙");
    // A pair counts at every position it stands: 乙丁乙丁 gains two RECUR_BETA (丁乙 is not in the set).
    let twice = decode(within, &["ㄧ", "ㄨ", "ㄧ", "ㄨ"], Some(&a));
    let plain = decode(within, &["ㄧ", "ㄨ", "ㄧ", "ㄨ"], None);
    assert_eq!(twice[0].1, "乙丁乙丁");
    let gain = twice[0].0 - plain.iter().find(|x| x.1 == "乙丁乙丁").unwrap().0;
    assert!((gain - 2.0 * RECUR_BETA).abs() < 1e-9, "two positions, two RECUR_BETA: {gain}");
    // Across a boundary only: one-syllable words, the pair (乙, 丙) joins two words.
    let across = "ㄧ 甲 -1.0\nㄧ 乙 -1.0\nㄨ 丙 -1.0\nㄨ 丁 -1.0\n";
    let g = RecurGrams::from_text("乙丙");
    let r = decode(across, &["ㄧ", "ㄨ"], Some(&g));
    assert_eq!(text(&r)[0], "乙丙");
    let plain = decode(across, &["ㄧ", "ㄨ"], None);
    let gain = r[0].0 - plain.iter().find(|x| x.1 == "乙丙").unwrap().0;
    assert!((gain - RECUR_BETA).abs() < 1e-9, "one pair, one RECUR_BETA: {gain}");
    // The path's delta holds the gain (what `Engine::total_score` and the rerank job read).
    assert!((r[0].2 + RECUR_BETA).abs() < 1e-9);
    // The first word of the segment has nothing on its left: a pair (乙, 丙) does not help 丙 alone, nor 乙 count a left neighbour.
    let single = "ㄨ 丙 -1.0\nㄨ 丁 -1.0\n";
    let before = decode(single, &["ㄨ"], None);
    let after = decode(single, &["ㄨ"], Some(&RecurGrams::from_text("乙丙")));
    assert_eq!(
        before.iter().map(|r| r.0.to_bits()).collect::<Vec<_>>(),
        after.iter().map(|r| r.0.to_bits()).collect::<Vec<_>>()
    );
    // None and an empty set: the old arithmetic, bit for bit.
    let bits =
        |r: &[(f64, String, f64)]| r.iter().map(|(s, w, d)| (s.to_bits(), w.clone(), d.to_bits())).collect::<Vec<_>>();
    let old = bits(&decode(across, &["ㄧ", "ㄨ"], None));
    assert_eq!(old, bits(&decode(across, &["ㄧ", "ㄨ"], Some(&RecurGrams::from_text("")))));
    assert_eq!(old, bits(&decode(across, &["ㄧ", "ㄨ"], Some(&RecurGrams::from_text("乙")))));
    // The old entry point is the same decode.
    let lex = Arc::new(Lexicon::parse(across).unwrap());
    let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
    let syls = ["ㄧ".to_string(), "ㄨ".to_string()];
    let wrapped = decode_segment_learned(&capped, &syls, &lm, 0.5, "<s>", End::Eos, 64, None, true).unwrap();
    let wrapped: Vec<_> = wrapped
        .into_iter()
        .map(|(s, ws)| (s, ws.iter().map(|w| w.0.to_string()).collect::<String>(), ws.iter().map(|w| w.2).sum::<f64>()))
        .collect();
    assert_eq!(old, bits(&wrapped));
}

/// A table of `rows` (word, reading with spaces) over `lex_text`, at `value` (`None`: no table at all). -> the n-best as (score, text, summed delta).
fn boosted(
    lex_text: &str,
    rows: &[(&str, &str)],
    value: Option<f64>,
    syls: &[&str],
    beam: usize,
    fuzzy: u32,
) -> Vec<(f64, String, f64)> {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
    let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
    let text: String = rows.iter().map(|(w, r)| format!("{w}\t{r}\tbase\tn\n")).collect();
    let capped = match value {
        Some(v) => {
            let c = capped.with_word_boost(&WordBoost::new(WordBoost::parse_rows(&text).unwrap(), &text));
            c.set_word_boost(true, v);
            c
        }
        None => capped,
    };
    let syls: Vec<String> = syls.iter().map(|s| s.to_string()).collect();
    let r = decode_segment_fuzzy(
        &capped,
        &syls,
        &lm,
        0.5,
        "<s>",
        End::Eos,
        beam,
        None,
        true,
        fuzzy,
        crate::fuzzy::DELTA_SOUND,
        None,
        None,
        None,
    )
    .unwrap();
    r.into_iter()
        .map(|(s, ws)| (s, ws.iter().map(|w| w.0.to_string()).collect::<String>(), ws.iter().map(|w| w.2).sum::<f64>()))
        .collect()
}

/// docs/spec/decoder.md §4.8: each use of a table row on a path adds the value once, in the word's delta; a word that is not in the table, or
/// the table's word under another reading, gains nothing; no table, the switch off and the value 0 are the same decode bit for bit.
#[test]
fn word_boost_adds_the_value_per_use_and_only_to_the_table_rows() {
    let lex = "ㄧ-ㄨ 甲丙 -1.0\nㄧ-ㄨ 乙丁 -1.5\nㄨ-ㄧ 乙丁 -1.0\nㄨ-ㄧ 丙甲 -1.0\n";
    let rows = [("乙丁", "ㄧ ㄨ")];
    let score =
        |r: &[(f64, String, f64)], t: &str| r.iter().find(|x| x.1 == t).unwrap_or_else(|| panic!("no path {t}")).0;
    let plain = boosted(lex, &rows, None, &["ㄧ", "ㄨ"], 64, 0);
    assert_eq!(plain[0].1, "甲丙", "premise: the table's word is second");
    let on = boosted(lex, &rows, Some(1.5), &["ㄧ", "ㄨ"], 64, 0);
    assert_eq!(on[0].1, "乙丁");
    assert!((score(&on, "乙丁") - score(&plain, "乙丁") - 1.5).abs() < 1e-9, "one use, one value");
    assert_eq!(score(&on, "甲丙").to_bits(), score(&plain, "甲丙").to_bits(), "a word that is not in the table");
    assert!((on[0].2 + 1.5).abs() < 1e-9, "the path's delta holds the gain (what total_score and the rerank job read)");
    // Twice on one path: two values.
    let (p2, o2) = (
        boosted(lex, &rows, None, &["ㄧ", "ㄨ", "ㄧ", "ㄨ"], 64, 0),
        boosted(lex, &rows, Some(1.5), &["ㄧ", "ㄨ", "ㄧ", "ㄨ"], 64, 0),
    );
    assert!((score(&o2, "乙丁乙丁") - score(&p2, "乙丁乙丁") - 3.0).abs() < 1e-9);
    // The same word under the reading the table does not name.
    let (pr, or) =
        (boosted(lex, &rows, None, &["ㄨ", "ㄧ"], 64, 0), boosted(lex, &rows, Some(1.5), &["ㄨ", "ㄧ"], 64, 0));
    assert_eq!(pr, or, "ㄨ-ㄧ 乙丁 is not the row");
    // No table, the switch off, the value 0, a table of other words: the old decode, bit for bit.
    let bits =
        |r: Vec<(f64, String, f64)>| r.into_iter().map(|(s, w, d)| (s.to_bits(), w, d.to_bits())).collect::<Vec<_>>();
    let old = bits(plain);
    assert_eq!(old, bits(boosted(lex, &rows, Some(0.0), &["ㄧ", "ㄨ"], 64, 0)));
    assert_eq!(old, bits(boosted(lex, &[("丙甲", "ㄨ ㄧ")], Some(1.5), &["ㄧ", "ㄨ"], 64, 0)));
    let lm = Lm::parse(&tiny()).unwrap();
    let capped =
        CappedLexicon::new(Arc::new(Lexicon::parse(lex).unwrap()), "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
    let text = "乙丁\tㄧ ㄨ\tbase\tn\n";
    let capped = capped.with_word_boost(&WordBoost::new(WordBoost::parse_rows(text).unwrap(), text));
    capped.set_word_boost(false, 1.5);
    assert_eq!(capped.word_boost_tag(), None, "off: no mark");
    let syls = ["ㄧ".to_string(), "ㄨ".to_string()];
    let off = decode_segment_fuzzy(
        &capped,
        &syls,
        &lm,
        0.5,
        "<s>",
        End::Eos,
        64,
        None,
        true,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        old,
        bits(
            off.into_iter()
                .map(|(s, ws)| (
                    s,
                    ws.iter().map(|w| w.0.to_string()).collect::<String>(),
                    ws.iter().map(|w| w.2).sum::<f64>()
                ))
                .collect()
        )
    );
    // The mark: the file's hash, and the value only off the default.
    let sha8 = &sha256_hex(text.as_bytes())[..8];
    capped.set_word_boost(true, WORD_BOOST);
    assert_eq!(capped.word_boost_tag(), Some(format!("+wb:{sha8}")));
    capped.set_word_boost(true, 1.25);
    assert_eq!(capped.word_boost_tag(), Some(format!("+wb:{sha8}:b1.25")));
}

/// The boost is in the beam (docs/spec/decoder.md §4.8), not added to finished paths: with a beam of 1 the first step keeps only the better of
/// 甲 and 乙, so without the table 乙丙 is never built; with 乙 boosted past 甲 it is the path kept, and 甲丙 the one pruned. A wide beam has both.
#[test]
fn word_boost_changes_what_the_beam_prunes() {
    let lex = "ㄧ 甲 -1.0\nㄧ 乙 -2.0\nㄨ 丙 -1.0\n";
    let rows = [("乙", "ㄧ")];
    let texts = |r: Vec<(f64, String, f64)>| r.into_iter().map(|x| x.1).collect::<Vec<_>>();
    assert_eq!(
        texts(boosted(lex, &rows, None, &["ㄧ", "ㄨ"], 1, 0)),
        ["甲丙"],
        "premise: 乙 is pruned at the first step"
    );
    assert_eq!(
        texts(boosted(lex, &rows, Some(3.0), &["ㄧ", "ㄨ"], 1, 0)),
        ["乙丙"],
        "boosted in the beam: 乙 survives and 甲 is pruned"
    );
    assert_eq!(texts(boosted(lex, &rows, Some(3.0), &["ㄧ", "ㄨ"], 64, 0)), ["乙丙", "甲丙"]);
    assert_eq!(texts(boosted(lex, &rows, None, &["ㄧ", "ㄨ"], 64, 0)), ["甲丙", "乙丙"]);
}

/// A path that reaches a table row through a fuzzy-sound reading gains the value too (the entry is matched under its lexicon reading, ㄗ, not the
/// typed ㄓ): its delta is the sound penalty minus the value. A row under the typed reading's spelling of another word gains nothing.
#[test]
fn word_boost_reaches_a_row_through_a_fuzzy_reading() {
    let lex = "ㄓ 甲 -1.0\nㄗ 乙 -1.0\n";
    let get = |r: &[(f64, String, f64)], t: &str| {
        r.iter().find(|x| x.1 == t).unwrap_or_else(|| panic!("no path {t}")).clone()
    };
    let plain = boosted(lex, &[("乙", "ㄗ")], None, &["ㄓ"], 64, 0b0010);
    let on = boosted(lex, &[("乙", "ㄗ")], Some(1.0), &["ㄓ"], 64, 0b0010);
    assert!(
        (get(&plain, "乙").2 - crate::fuzzy::DELTA_SOUND).abs() < 1e-12,
        "premise: 乙 is read through the sound alternative"
    );
    assert!((get(&on, "乙").2 - (crate::fuzzy::DELTA_SOUND - 1.0)).abs() < 1e-12);
    assert!((get(&on, "乙").0 - get(&plain, "乙").0 - 1.0).abs() < 1e-9);
    assert_eq!(get(&on, "甲"), get(&plain, "甲"));
}

/// A learned word that is also a table row gets both: the learned lift on its lp and the boost in its delta (docs/spec/decoder.md §4.8).
#[test]
fn word_boost_adds_to_a_learned_word() {
    use crate::learn::{Learner, context_key};
    let lm = Lm::parse(&tiny()).unwrap();
    let text = "乙\tㄧ\tbase\tn\n";
    let build = |v: Option<f64>| {
        let c = CappedLexicon::new(
            Arc::new(Lexicon::parse("ㄧ 甲 -1.0\nㄧ 乙 -3.0\n").unwrap()),
            "",
            &lm,
            Some(&Demote::parse("").unwrap()),
        )
        .unwrap();
        match v {
            Some(v) => {
                let c = c.with_word_boost(&WordBoost::new(WordBoost::parse_rows(text).unwrap(), text));
                c.set_word_boost(true, v);
                c
            }
            None => c,
        }
    };
    let reading = vec!["ㄧ".to_string()];
    let (before, today) = ("我們", 20_000);
    let mut learner = Learner::from_records(Vec::new());
    assert!(
        !learner.teach(&context_key(before), &reading, "乙", "甲", today).is_empty(),
        "premise: a context record for 乙"
    );
    let learn = Learn {
        learner: &learner,
        before,
        after: None,
        today,
        eps_global: LEARN_EPS_GLOBAL,
        sinit: Sinit::Off,
        user: None,
    };
    let (plain, on) = (build(None), build(Some(1.0)));
    let run = |c: &CappedLexicon| {
        let nb = decode_segment_learned(c, &reading, &lm, 0.5, "<s>", End::Eos, 64, Some(&learn), true).unwrap();
        nb.iter().find(|(_, ws)| ws[0].0 == "乙").map(|(s, ws)| (*s, ws[0].1, ws[0].2)).unwrap()
    };
    let ((s0, lp0, d0), (s1, lp1, d1)) = (run(&plain), run(&on));
    assert!(lp0 > -1.0, "premise: 乙 is lifted above its reading's best ({lp0})");
    assert_eq!((lp0.to_bits(), d0), (lp1.to_bits(), 0.0), "the learned lp is the same with the table");
    assert!((d1 + 1.0).abs() < 1e-12 && (s1 - s0 - 1.0).abs() < 1e-9, "and the boost is added to it: {s0} {s1} {d1}");
}

/// `WordBoost::parse_rows`: comments and blank lines are skipped; each kind of bad row is an error naming its line.
#[test]
fn word_boost_rows_are_checked_and_errors_name_the_line() {
    let ok = WordBoost::parse_rows("# c\n\n甲乙\tㄧ ㄨ\tbase\tnote\n甲乙\tㄨ ㄧ\tschool-list\t\n").unwrap();
    assert_eq!(
        ok.iter().map(|r| (r.line, r.word.as_str(), r.syls.join("-"), r.school)).collect::<Vec<_>>(),
        [(3, "甲乙", "ㄧ-ㄨ".to_string(), false), (4, "甲乙", "ㄨ-ㄧ".to_string(), true)]
    );
    for (text, line, what) in [
        ("甲乙\tㄧ ㄨ\tbase\n", 1, "three fields"),
        ("# c\n甲乙\tㄧ ㄨ\tbase\tn\textra\n", 2, "five fields"),
        ("甲a\tㄧ ㄨ\tbase\tn\n", 1, "not all Han"),
        ("\tㄧ\tbase\tn\n", 1, "empty word"),
        ("甲乙\tㄧ\tbase\tn\n", 1, "length differs from the syllables"),
        ("甲乙\tㄧ  ㄨ\tbase\tn\n", 1, "two spaces"),
        ("甲乙\tㄧ-ㄨ\tbase\tn\n", 1, "hyphen-joined reading"),
        ("甲乙\t ㄧ ㄨ\tbase\tn\n", 1, "leading space"),
        ("甲乙\tㄧ ㄨ\tnames\tn\n", 1, "layer names"),
        ("甲乙\tㄧ ㄨ\tstore\tn\n", 1, "layer store"),
        ("甲乙\tㄧ ㄨ\t\tn\n", 1, "empty layer"),
        ("甲乙\tㄧ ㄨ\tbase\tn\n\n甲乙\tㄧ ㄨ\tbase\tn\n", 3, "duplicate key"),
        ("甲乙\tㄧ ㄨ\tbase\tn\n甲乙\tㄧ ㄨ\tschool-list\tn\n", 2, "duplicate key in another layer"),
    ] {
        let err = WordBoost::parse_rows(text).err().unwrap_or_else(|| panic!("{what}: accepted"));
        assert!(err.starts_with(&format!("line {line}:")), "{what}: {err}");
    }
}

/// 4.3: classes.sjc must be this model's (SHA-256), with the right magic and exact length; the parse never panics.
#[test]
fn class_file_must_match_the_model() {
    let model = tiny();
    let good = tiny_classes(&model);
    assert!(Lm::parse_with_classes(&model, &good).is_ok());
    let mut other = model.clone();
    other[8] = 5; // another vocabulary size: another model, same everything else
    assert_eq!(
        Lm::parse_with_classes(&model, &tiny_classes(&other)).err(),
        Some(LmError::Format),
        "another model's hash"
    );
    let mut magic = good.clone();
    magic[7] = b'2';
    let mut trailing = good.clone();
    trailing.push(0);
    let mut bad_class = good.clone();
    let at = 8 + 32 + 4 + 8 + 4;
    bad_class[at..at + 2].copy_from_slice(&5u16.to_le_bytes()); // class 5 is outside K + 3
    // Numbers the hash cannot vouch for: mu outside [0, 1], a negative emission, a NaN in P(d|c).
    let v = u32::from_le_bytes(good[52..56].try_into().unwrap()) as usize;
    let mut bad_mu = good.clone();
    bad_mu[44..52].copy_from_slice(&1.5f64.to_le_bytes());
    let mut bad_emit = good.clone();
    bad_emit[56 + 2 * v..56 + 2 * v + 8].copy_from_slice(&(-0.1f64).to_le_bytes());
    let mut bad_pc = good.clone();
    let n = bad_pc.len();
    bad_pc[n - 8..].copy_from_slice(&f64::NAN.to_le_bytes());
    for (name, bytes) in [
        ("magic", &magic),
        ("trailing byte", &trailing),
        ("short", &good[..good.len() - 1].to_vec()),
        ("class out of range", &bad_class),
        ("empty", &vec![]),
        ("mu 1.5", &bad_mu),
        ("negative emit", &bad_emit),
        ("NaN in Pc", &bad_pc),
    ] {
        assert_eq!(Lm::parse_with_classes(&model, bytes).err(), Some(LmError::Format), "{name}");
    }
}

/// 4.3 on disk: `Lm::load` needs classes.sjc beside the model; `load_without_classes` does not.
#[test]
fn load_needs_the_class_file_beside_the_model() {
    let dir = std::env::temp_dir().join(format!("shanjie-lm-classes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (m, c) = (dir.join("tiny.sjlm"), dir.join("classes.sjc"));
    std::fs::write(&m, tiny()).unwrap();
    assert_eq!(Lm::load(&m).err(), Some(LmError::Io), "no classes.sjc");
    assert!(Lm::load_without_classes(&m).is_ok());
    std::fs::write(&c, tiny_classes(&tiny())).unwrap();
    assert_eq!(Lm::load(&m).unwrap().prob("b", "a", 0.1), classed().prob("b", "a", 0.1), "file round trip");
    std::fs::remove_dir_all(dir).unwrap();
}

/// docs/spec/decoder.md §4.3 on the tiny model (history only for `<s>` and `a`): whole, then last character, else `<s>`.
#[test]
fn history_prefers_whole_then_last_char_then_sentence_start() {
    let lm = Lm::parse(&tiny()).unwrap();
    assert_eq!(history("", &lm), "<s>");
    assert_eq!(history("a", &lm), "a");
    assert_eq!(history("ba", &lm), "a");
    assert_eq!(history("ab", &lm), "<s>");
    assert_eq!(history("b", &lm), "<s>");
    assert_eq!(history("zz", &lm), "<s>");
}

const TINY_LEX: &str = "ㄅ a -1.0\nㄆ a -1.0\nㄅ b -2.0\nㄆ b -2.0\n";

/// Word "a" under two readings, word "b" under both too; "a" is the better word everywhere.
fn capped_with(table: &str, lm: &Lm) -> Option<CappedLexicon> {
    let lex = Arc::new(Lexicon::parse(TINY_LEX).unwrap());
    CappedLexicon::new(lex, "", lm, Some(&Demote::parse(table).unwrap()))
}

fn scores(lex: &CappedLexicon, lm: &Lm, reading: &str, demote: bool) -> Vec<(String, f64)> {
    let syls = [reading.to_string()];
    decode_segment_learned(lex, &syls, lm, 0.5, "<s>", End::Eos, 64, None, demote)
        .unwrap()
        .into_iter()
        .map(|(s, ws)| (ws.iter().map(|w| w.0.as_str()).collect(), s))
        .collect()
}

fn score_of(v: &[(String, f64)], w: &str) -> f64 {
    v.iter().find(|(x, _)| x == w).unwrap().1
}

/// docs/spec/decoder.md §2.4: delta applies only under the listed reading (the same
/// word under another reading keeps its score, bit for bit); `*` applies under every reading; a
/// specific reading wins over `*`; the unlisted word is untouched.
#[test]
fn delta_applies_only_under_the_listed_reading() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = capped_with("ㄅ\ta\t5.0\treading\tt\n*\tb\t0.25\treading\tt\nㄅ\tb\t1.0\treading\tt\n", &lm).unwrap();
    let (on_b, off_b) = (scores(&lex, &lm, "ㄅ", true), scores(&lex, &lm, "ㄅ", false));
    let (on_p, off_p) = (scores(&lex, &lm, "ㄆ", true), scores(&lex, &lm, "ㄆ", false));
    // The standard reading ㄆ of "a" is not charged.
    assert_eq!(score_of(&on_p, "a").to_bits(), score_of(&off_p, "a").to_bits());
    // ㄅ: "a" loses 5.0, "b" loses the specific 1.0 (not the `*` 0.25).
    assert!((score_of(&off_b, "a") - score_of(&on_b, "a") - 5.0).abs() < 1e-12);
    assert!((score_of(&off_b, "b") - score_of(&on_b, "b") - 1.0).abs() < 1e-12);
    // ㄆ: "b" has only the `*` row.
    assert!((score_of(&off_p, "b") - score_of(&on_p, "b") - 0.25).abs() < 1e-12);
    assert_eq!(on_b[0].0, "b", "demoted 'a' no longer first under ㄅ");
    assert_eq!(on_p[0].0, "a", "still first under ㄆ");
    // A fixed word finds its delta from the same entry.
    let key = |s: &str| [s.to_string()];
    assert_eq!(lex.best_lp_delta(&key("ㄅ"), "a"), Some((-1.0, 5.0)));
    assert_eq!(lex.best_lp_delta(&key("ㄆ"), "a"), Some((-1.0, 0.0)));
    assert_eq!(lex.best_lp_delta(&key("ㄆ"), "b"), Some((-2.0, 0.25)));
    assert_eq!(lex.best_lp_delta(&key("ㄆ"), "zz"), None);
}

/// docs/spec/decoder.md §3.4: a row naming no lexicon entry fails the load (a reading typed with a space
/// instead of `-`, a reading the lexicon lacks, a word absent under that reading, a `*` word the
/// lexicon lacks), and `Demote::check` (what `Engine::new` runs) says the same.
#[test]
fn rows_must_name_a_lexicon_entry() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse("ㄅ-ㄆ ab -1.0\nㄅ a -1.0\n").unwrap());
    let new = |t: &str| {
        let d = Demote::parse(t).unwrap();
        let (built, checked) = (CappedLexicon::new(lex.clone(), "", &lm, Some(&d)).is_some(), d.check(&lex));
        assert_eq!(built, checked);
        built
    };
    assert!(new("ㄅ-ㄆ\tab\t1\treading\ts\n"));
    assert!(new("*\tab\t1\treading\ts\n"));
    assert!(!new("ㄅ ㄆ\tab\t1\treading\ts\n"), "a mistyped reading");
    assert!(!new("ㄆ-ㄆ\tab\t1\treading\ts\n"), "a reading the lexicon lacks");
    assert!(!new("ㄅ\tab\t1\treading\ts\n"), "a word absent under that reading");
    assert!(!new("*\tzz\t1\treading\ts\n"), "a `*` word the lexicon lacks");
    assert!(new(""));
}

#[test]
fn demote_table_parsing() {
    assert!(Demote::parse("# c\n\nㄅ-ㄆ\tab\t2.5\treading\ts\n*\tab\t0.5\treading\ts\n").is_some());
    assert!(Demote::parse("ㄅ\ta\t2\treading\ts\r\n\r\n").is_some(), "CRLF and a blank line");
    for bad in [
        "ㄅ\ta\t1\treading\n",
        "ㄅ\ta\t1\treading\ts\textra\n",
        "ㄅ\ta\t0\treading\ts\n",
        "ㄅ\ta\t0.0\treading\ts\n",
        "ㄅ\ta\t-1\treading\ts\n",
        "ㄅ\ta\tinf\treading\ts\n",
        "ㄅ\ta\tnan\treading\ts\n",
        "ㄅ\ta\tx\treading\ts\n",
        "ㄅ\ta\t2_0\treading\ts\n",
        "ㄅ\ta\t 2\treading\ts\n",
        "ㄅ\ta\t2 \treading\ts\n",
        "ㄅ\ta\t+2\treading\ts\n",
        "ㄅ\ta\t1e1\treading\ts\n",
        "ㄅ\ta\t.5\treading\ts\n",
        "ㄅ\ta\t2.\treading\ts\n",
        "ㄅ\ta\t２\treading\ts\n",
        "ㄅ\ta\t٢\treading\ts\n",
        " ㄅ\ta\t1\treading\ts\n",
        "ㄅ\ta \t1\treading\ts\n",
        "ㄅ\ta\t1\t\ts\n",
        "ㄅ\ta\t1\treading\ts \n",
        "ㄅ\ta\t1\treading\ts\nㄅ\ta\t2\treading\ts\n",
    ] {
        assert!(Demote::parse(bad).is_none(), "{bad:?}");
    }
}

#[test]
fn malformed_files_are_rejected() {
    let good = tiny();
    let mut trailing = good.clone();
    trailing.push(0);
    let mut magic = good.clone();
    magic[7] = b'2';
    assert!(Lm::parse(&trailing).err() == Some(LmError::Format));
    assert!(Lm::parse(&magic).err() == Some(LmError::Format));
    assert!(Lm::parse(&good[..good.len() - 1]).err() == Some(LmError::Format));
    assert!(Lm::parse(&[]).err() == Some(LmError::Format));
}

#[test]
fn startup_view_unigram_back_both_bit_exact() {
    // Synthetic check with non-power-of-2 chat beta (0.65) and formal beta (0.75) on values where
    // `(beta * np1) / total` differs by 1 ULP from `beta * (np1 / total)` (e.g. np1 = 19, 23).
    let raw = tiny();
    let mut lm = Lm::parse(&raw).unwrap();
    let v = lm.v;
    let mut kn_bytes = vec![0u8; KN_N + 4 * v];
    kn_bytes[..8].copy_from_slice(KN_MAGIC);
    kn_bytes[8..12].copy_from_slice(&(v as u32).to_le_bytes());
    kn_bytes[12..44].copy_from_slice(&sha256(&raw));
    kn_bytes[44..48].copy_from_slice(&1u32.to_le_bytes());
    kn_bytes[48..56].copy_from_slice(&0.65f64.to_le_bytes());
    let mut n_vals = vec![0u32; v];
    let mut total = 0u64;
    for (i, slot) in n_vals.iter_mut().enumerate().skip(2) {
        let n = if i == 2 {
            18
        } else if i == 3 {
            22
        } else {
            (i as u32) * 7 + 5
        };
        *slot = n;
        total += n as u64 + 1;
        kn_bytes[KN_N + 4 * i..KN_N + 4 * i + 4].copy_from_slice(&n.to_le_bytes());
    }
    // Bump total slightly inside legal range? total must equal sum of unique class reps <= sum(N');
    // keep exact sum, and add an extra synthetic check directly on shipped kn.sjkn below.
    kn_bytes[56..64].copy_from_slice(&total.to_le_bytes());
    lm.add_kn(&kn_bytes).unwrap();
    let sv = lm.startup_view();
    for lp in [-1.25f64, -3.5, -6.75] {
        for id in 0..v as u32 {
            assert_eq!(
                sv.unigram_back_both(Some(id), lp).map(f64::to_bits),
                lm.unigram_back_both(Some(id), lp).map(f64::to_bits),
                "1-ULP mismatch for id={id} lp={lp}"
            );
        }
        assert_eq!(sv.unigram_back_both(None, lp).map(f64::to_bits), lm.unigram_back_both(None, lp).map(f64::to_bits),);
    }

    // Also check across the full shipped model + kn.sjkn when present.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let shipped = root.join("data/lm/bigram.sjlm");
    if shipped.is_file() {
        let lm = Lm::load_for_profile(&shipped, Profile::Chat).unwrap();
        let sv = lm.startup_view();
        for id in (2..lm.v as u32).step_by(17) {
            let got = sv.unigram_back_both(Some(id), -3.25).map(f64::to_bits);
            let want = lm.unigram_back_both(Some(id), -3.25).map(f64::to_bits);
            assert_eq!(got, want, "shipped kn.sjkn 1-ULP mismatch at id={id}");
        }
    }
}
