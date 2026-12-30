use super::fixtures::{lm_bytes, tiny};
use crate::learn::NEXT_PREFIX;
use crate::lm::*;
use crate::{Error, Lexicon};
use std::sync::Arc;

#[test]
fn paths_ending_in_the_same_word_keep_distinct_trigram_scores() {
    let model = tiny();
    let mut lm = Lm::parse(&model).unwrap();
    let tri = test_tri(&model, 0.75, &[((2, 3), 6, &[(3, 6)]), ((3, 3), 6, &[(2, 6)])]);
    lm.add_tri_for(Profile::Formal, tri).unwrap();
    let lex = Arc::new(Lexicon::parse("ㄅ a -1\nㄅ b -1\nㄆ b -1\nㄇ a -1\n").unwrap());
    let capped = CappedLexicon::new(lex, "", &lm, None).unwrap();
    let out = decode(&capped, &["ㄅ".into(), "ㄆ".into(), "ㄇ".into()], &lm, Profile::Formal, 2).unwrap();
    let cfg = lm.scoring(Profile::Formal);
    let score = |first| {
        lm.word3(cfg, Some("<s>"), "<s>", first, -1.0)
            + lm.word3(cfg, Some("<s>"), first, "b", -1.0)
            + lm.word3(cfg, Some(first), "b", "a", -1.0)
            + lm.eos3(cfg, Some("b"), "a")
    };
    assert_eq!(out.len(), 2);
    for ((actual, words), first) in out.iter().zip(["b", "a"]) {
        assert_eq!(words, &[first, "b", "a"]);
        assert_eq!(*actual, score(first));
    }
}

/// docs/spec/decoder.md §4.1: one path per (surface, last word). `下來分析` has two segmentations. After
/// two syllables `下來` alone (-0.66) beats `下 | 來` (-1.24), so a decoder that keeps one path per surface
/// drops `下 | 來`; but `來 -> 分析` is a seen bigram and `下來 -> 分析` is not, so with `分析` the dropped path wins
/// (-2.76 against -3.66). The n-best still lists the surface once.
#[test]
fn keeps_the_path_whose_last_word_scores_the_next_word_better() {
    // ids: <s> </s> 下 下來 來 分析
    let words = ["<s>", "</s>", "下", "下來", "來", "分析"];
    let model =
        lm_bytes(&words, &[0, 0, 4, 5, 6, 8], &[(0, 9, &[(2, 4), (3, 5)]), (2, 6, &[(4, 6)]), (4, 8, &[(5, 8)])]);
    let lm = Lm::parse(&model).unwrap();
    let lex = Arc::new(
        Lexicon::parse("ㄒㄧㄚˋ 下 -1.0\nㄌㄞˊ 來 -1.0\nㄒㄧㄚˋ-ㄌㄞˊ 下來 -1.0\nㄈㄣ-ㄒㄧ 分析 -3.0\n").unwrap(),
    );
    let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
    let w = |v, x, lp| lm.word(0.5, v, x, lp);
    // The premise, straight from the model: the merge in the old rule would keep `下來`, and then lose.
    let (split, joined) = (w("<s>", "下", -1.0) + w("下", "來", -1.0), w("<s>", "下來", -1.0));
    assert!(joined > split, "{joined} {split}");
    let (split_all, joined_all) = (split + w("來", "分析", -3.0), joined + w("下來", "分析", -3.0));
    assert!(split_all > joined_all, "{split_all} {joined_all}");
    let syls: Vec<String> = ["ㄒㄧㄚˋ", "ㄌㄞˊ", "ㄈㄣ", "ㄒㄧ"].iter().map(|s| s.to_string()).collect();
    let out = decode_segment_learned(&capped, &syls, &lm, 0.5, "<s>", End::Eos, 64, None, true).unwrap();
    assert_eq!(out.len(), 1, "the surface is listed once");
    let words: Vec<&str> = out[0].1.iter().map(|x| x.0.as_str()).collect();
    assert_eq!(words, ["下", "來", "分析"]);
    assert_eq!(out[0].0, split_all + lm.eos(0.5, "分析"));
}

/// docs/spec/decoder.md §4.4: `下來` and `下 | 來` end in different words, so both paths reach the end of
/// `ㄒㄧㄚˋ ㄌㄞˊ`; the n-best lists the surface once, with the better of the two closed scores.
#[test]
fn n_best_lists_a_surface_reached_by_two_last_words_once() {
    let words = ["<s>", "</s>", "下", "下來", "來", "分析"];
    let model =
        lm_bytes(&words, &[0, 0, 4, 5, 6, 8], &[(0, 9, &[(2, 4), (3, 5)]), (2, 6, &[(4, 6)]), (4, 8, &[(5, 8)])]);
    let lm = Lm::parse(&model).unwrap();
    let lex = Arc::new(Lexicon::parse("ㄒㄧㄚˋ 下 -1.0\nㄌㄞˊ 來 -1.0\nㄒㄧㄚˋ-ㄌㄞˊ 下來 -1.0\n").unwrap());
    let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse("").unwrap())).unwrap();
    let w = |v, x, lp| lm.word(0.5, v, x, lp);
    let split = w("<s>", "下", -1.0) + w("下", "來", -1.0) + lm.eos(0.5, "來");
    let joined = w("<s>", "下來", -1.0) + lm.eos(0.5, "下來");
    let syls: Vec<String> = ["ㄒㄧㄚˋ", "ㄌㄞˊ"].iter().map(|s| s.to_string()).collect();
    let out = decode_segment_learned(&capped, &syls, &lm, 0.5, "<s>", End::Eos, 64, None, true).unwrap();
    assert_eq!(out.len(), 1, "two paths, one surface");
    assert_eq!(out[0].0, split.max(joined));
}

#[test]
fn decode_segment_pattern_matches_fuzzy_when_toneless_is_unique() {
    use crate::pattern::{PatternIndex, Unit};
    let words = ["<s>", "</s>", "下", "下來", "來", "分析"];
    let model =
        lm_bytes(&words, &[0, 0, 4, 5, 6, 8], &[(0, 9, &[(2, 4), (3, 5)]), (2, 6, &[(4, 6)]), (4, 8, &[(5, 8)])]);
    let lm = Lm::parse(&model).unwrap();
    let lex_text = "\
ㄒㄧㄚˋ 下 -1.0
ㄒㄧㄚˋ 嚇 -2.0
ㄌㄞˊ 來 -1.0
ㄒㄧㄚˋ-ㄌㄞˊ 下來 -1.0
ㄈㄣ-ㄒㄧ 分析 -3.0
ㄈㄣ 分 -1.5
ㄒㄧ 析 -1.5
";
    let (lex_raw, rd) = crate::reading::test_support::built(lex_text, None, "");
    let lex = Arc::new(lex_raw);
    let index = PatternIndex::new(&lex);
    let capped = CappedLexicon::new(lex, "", &lm, None).unwrap().with_reading(rd);
    let syls: Vec<String> = ["ㄒㄧㄚˋ", "ㄌㄞˊ", "ㄈㄣ", "ㄒㄧ"].iter().map(|s| s.to_string()).collect();
    let units = [
        Unit::Full("ㄒㄧㄚ".to_string()),
        Unit::Full("ㄌㄞ".to_string()),
        Unit::Full("ㄈㄣ".to_string()),
        Unit::Full("ㄒㄧ".to_string()),
    ];
    let fz = decode_segment_fuzzy(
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
    let pt = decode_segment_pattern(&capped, &index, &units, &lm, 0.5, "<s>", End::Eos, 64, None, true).unwrap();
    let surface = |ws: &[DecodedWord]| ws.iter().map(|w| w.0.as_str()).collect::<String>();
    assert_eq!(pt.len(), fz.len(), "same number of n-best paths");
    for ((ps, pw), (fs, fw)) in pt.iter().zip(&fz) {
        assert_eq!(surface(pw), surface(fw));
        assert!((ps - fs).abs() < 1e-9, "score mismatch for {}: pattern {ps} vs fuzzy {fs}", surface(pw));
    }
}

#[test]
fn decode_segment_pattern_decodes_abbr_span() {
    use crate::pattern::{PatternIndex, Unit};
    let lm = Lm::parse(&tiny()).unwrap();
    let lex_text = "\
ㄒㄧˇ-ㄏㄨㄢ 喜歡 -1.0
ㄒㄧˇ 洗 -2.0
ㄏㄨㄢ 歡 -2.0
ㄕˋ-ㄅㄨˊ-ㄕˋ 是不是 -1.0
";
    let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
    let index = PatternIndex::new(&lex);
    let capped = CappedLexicon::new(lex, "", &lm, None).unwrap();

    let units = [Unit::Full("ㄒㄧ".to_string()), Unit::Abbr(vec!['ㄏ'])];
    let out = decode_segment_pattern(&capped, &index, &units, &lm, 0.5, "<s>", End::Eos, 64, None, true).unwrap();
    let top: String = out[0].1.iter().map(|w| w.0.as_str()).collect();
    assert_eq!(top, "喜歡");

    let abbr_only = [Unit::Abbr(vec!['ㄙ', 'ㄕ']), Unit::Abbr(vec!['ㄅ']), Unit::Abbr(vec!['ㄙ', 'ㄕ'])];
    let out = decode_segment_pattern(&capped, &index, &abbr_only, &lm, 0.5, "<s>", End::Eos, 64, None, true).unwrap();
    let top: String = out[0].1.iter().map(|w| w.0.as_str()).collect();
    assert_eq!(top, "是不是");
}

#[test]
fn decode_segment_pattern_no_match_returns_same_error_as_zhuyin() {
    use crate::pattern::{PatternIndex, Unit};
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse("ㄒㄧㄚˋ 下 -1.0\n").unwrap());
    let index = PatternIndex::new(&lex);
    let capped = CappedLexicon::new(lex, "", &lm, None).unwrap();

    let pat_err = decode_segment_pattern(
        &capped,
        &index,
        &[Unit::Full("ㄇㄚ".to_string())],
        &lm,
        0.5,
        "<s>",
        End::Eos,
        64,
        None,
        true,
    )
    .unwrap_err();
    let zhu_err = decode_segment_fuzzy(
        &capped,
        &["ㄇㄚ".to_string()],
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
    .unwrap_err();
    assert_eq!(pat_err, Error::NoPath { len: 1 });
    assert_eq!(pat_err, zhu_err);
}

#[test]
fn decode_segment_pattern_rejects_mismatched_index_and_keeps_undemoted_reading() {
    use crate::pattern::{PatternIndex, Unit};
    let lm = Lm::parse(&tiny()).unwrap();
    let lex_a = Arc::new(Lexicon::parse("ㄋㄧˇ 你 -1.0\n").unwrap());
    let lex_b = Arc::new(Lexicon::parse("ㄏㄠˇ 好 -1.0\n").unwrap());
    let idx_a = PatternIndex::new(&lex_a);
    let capped_b = CappedLexicon::new(lex_b, "", &lm, None).unwrap();
    // Passing lex_a's PatternIndex with lex_b's CappedLexicon must return NoPath, never wrong words.
    assert_eq!(
        decode_segment_pattern(
            &capped_b,
            &idx_a,
            &[Unit::Full("ㄋㄧ".into())],
            &lm,
            0.5,
            "<s>",
            End::Eos,
            32,
            None,
            true
        )
        .unwrap_err(),
        Error::NoPath { len: 1 }
    );

    // Same word under two toned readings: higher raw-score reading is demoted (-5.0), lower raw-score reading is not.
    // Pattern decoding must preserve the undemoted reading and return its exact toned reading as the winner.
    let lex_d = Arc::new(Lexicon::parse("ㄨㄟˊ 為 -1.0\nㄨㄟˋ 為 -2.0\nㄨㄟˇ 偉 -3.0\n").unwrap());
    let idx_d = PatternIndex::new(&lex_d);
    let dem = Demote::parse("ㄨㄟˊ\t為\t5.0\ttest\ttest\n").unwrap();
    let capped_d = CappedLexicon::new(lex_d, "", &lm, Some(&dem)).unwrap();
    let out = decode_segment_pattern_flagged(
        &capped_d,
        &idx_d,
        &[Unit::Full("ㄨㄟ".into())],
        &lm,
        0.5,
        "<s>",
        End::Eos,
        32,
        None,
        true,
    )
    .unwrap();
    assert_eq!(out[0].0.1[0].0, "為");
    assert_eq!(out[0].2, vec![vec!["ㄨㄟˋ".to_string()]], "undemoted reading must win and be preserved");
    // Cached path must produce the exact same winner and toned reading.
    let mut cache = PatternDecodeCache::default();
    let out_c = decode_segment_pattern_cached(
        &capped_d,
        &idx_d,
        &[Unit::Full("ㄨㄟ".into())],
        &lm,
        0.5,
        "<s>",
        32,
        None,
        true,
        &mut cache,
    )
    .unwrap();
    assert_eq!(out_c[0].0.1[0].0, "為");
    assert_eq!(out_c[0].2, vec![vec!["ㄨㄟˋ".to_string()]]);
}

#[test]
fn pattern_sources_shares_word_quota_and_preserves_unlearned_reading() {
    use crate::pattern::{PatternIndex, Unit};
    let lm = Lm::parse(&tiny()).unwrap();
    // 1. Per-word quota: 4 mutually non-dominated penalized readings of 甲 must share 1 slot of PATTERN_WORDS_PENALIZED (4),
    // leaving room for 乙 under the same penalized reading.
    let lex_q = Arc::new(
        Lexicon::parse(concat!(
            "ㄙ 斯 -1.0\n",
            "ㄕ 甲 -1.0\n",
            "ㄕˊ 甲 -2.0\n",
            "ㄕˇ 甲 -3.0\n",
            "ㄕˋ 甲 -4.0\n",
            "ㄕˋ 乙 -5.0\n",
        ))
        .unwrap(),
    );
    let idx_q = PatternIndex::new(&lex_q);
    let dem_q =
        Demote::parse(
            concat!("ㄕ\t甲\t3.0\ttest\ttest\n", "ㄕˊ\t甲\t2.0\ttest\ttest\n", "ㄕˇ\t甲\t1.0\ttest\ttest\n",),
        )
        .unwrap();
    let capped_q = CappedLexicon::new(lex_q, "", &lm, Some(&dem_q)).unwrap();
    let units_q = [Unit::AnyOf(vec![("ㄙ".into(), 0.0), ("ㄕ".into(), 2.75)])];
    let out_q = decode_segment_pattern(&capped_q, &idx_q, &units_q, &lm, 0.5, "<s>", End::Eos, 32, None, true).unwrap();
    let surfs: Vec<String> = out_q.iter().map(|(_, ws)| ws.iter().map(|w| w.0.as_str()).collect()).collect();
    assert!(
        surfs.contains(&"乙".to_string()),
        "4 Pareto readings of 甲 must not evict 乙 from PATTERN_WORDS_PENALIZED: {surfs:?}"
    );

    // 2. Learning branch preservation: when reading 1 has a learning record (`has_reading`), reading 2 of the same word
    // must NOT be pruned by raw-score Pareto dominance before context-dependent `prob_learned` vs `prob_tri` scoring.
    let lex_l = Arc::new(Lexicon::parse("ㄨㄟˊ 為 -5.0\nㄨㄟˋ 為 -5.1\n").unwrap());
    let idx_l = PatternIndex::new(&lex_l);
    let capped_l = CappedLexicon::new(lex_l, "", &lm, None).unwrap();
    let mut learner = crate::learn::Learner::default();
    learner.teach("我的", &["ㄨㄟˊ".to_string()], "為", "", 20_000);
    let learn = Learn {
        learner: &learner,
        before: "我的",
        after: None,
        today: 20_000,
        eps_global: 1.0,
        sinit: Sinit::Off,
        user: None,
    };
    let srcs = capped_l.pattern_sources(&idx_l, &[Unit::Full("ㄨㄟ".into())], Some(&learn), true);
    let readings: Vec<Vec<String>> = srcs.into_iter().filter_map(|s| s.names).collect();
    assert!(
        readings.contains(&vec!["ㄨㄟˊ".to_string()]) && readings.contains(&vec!["ㄨㄟˋ".to_string()]),
        "both learned and unlearned readings must survive into beam scoring: {readings:?}"
    );
}

fn assert_scored_bits_eq(a: &[Scored<'_>], b: &[Scored<'_>], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: n-best length mismatch");
    for (i, ((sa, wa), (sb, wb))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(sa.to_bits(), sb.to_bits(), "{label}: path {i} score mismatch ({sa} vs {sb})");
        assert_eq!(wa.len(), wb.len(), "{label}: path {i} word count mismatch");
        for (j, (xa, xb)) in wa.iter().zip(wb.iter()).enumerate() {
            assert_eq!(xa.0, xb.0, "{label}: path {i} word {j} text mismatch");
            assert_eq!(xa.1.to_bits(), xb.1.to_bits(), "{label}: path {i} word {j} lp mismatch");
            assert_eq!(xa.2.to_bits(), xb.2.to_bits(), "{label}: path {i} word {j} delta mismatch");
            assert_eq!(xa.3, xb.3, "{label}: path {i} word {j} len mismatch");
            assert_eq!(xa.4, xb.4, "{label}: path {i} word {j} sound mismatch");
            assert_eq!(
                xa.5.map(|(x, y)| (x.to_bits(), y.to_bits())),
                xb.5.map(|(x, y)| (x.to_bits(), y.to_bits())),
                "{label}: path {i} word {j} sinit_mark mismatch"
            );
            assert_eq!(xa.6, xb.6, "{label}: path {i} word {j} mixed mismatch");
        }
    }
}

#[test]
fn one_syllable_preserves_paths_after_capping_reorders_pack_and_polyphonic_words() {
    use crate::pattern::{PatternIndex, Unit};
    let words = ["<s>", "</s>", "乙", "甲", "甲乙"];
    let lm = Lm::parse(&lm_bytes(&words, &[0, 4, 9, 1, 6], &[(0, 10, &[(2, 5), (3, 1), (4, 4)])])).unwrap();
    let text = "ㄚ 甲 -1.0\nㄚ 乙 -1.2\nㄚ 甲 -3.0\nㄚ 甲乙 -3.5\nㄅ 甲 -0.5\nㄚ-ㄅ 乙甲 -2.0\n";
    let lex = Arc::new(Lexicon::parse(text).unwrap());
    let index = PatternIndex::new(&lex);
    let build = || {
        let overlay = "ㄚ\t甲\t-1.0\twikt\nㄚ\t乙\t-1.2\tacg-oov\n";
        CappedLexicon::with_packs(lex.clone(), overlay, "ㄚ\t乙\t-1.2\tacg-oov\n", &lm, None)
            .unwrap()
            .with_reading(crate::reading::ReadingDecode::new(&lex, text))
    };
    let direct = build();
    let cached = build().with_one_syllable(&lm);
    let syls = ["ㄚ".to_owned(), "ㄅ".to_owned()];
    assert_eq!(cached.entries(&syls[..1])[0].0, "乙");
    let units = syls.clone().map(Unit::Full);
    for active in [true, false] {
        direct.set_reading_active(active);
        cached.set_reading_active(active);
        for n in 1..=2 {
            let zhuyin =
                |lex| decode_segment_learned(lex, &syls[..n], &lm, 0.5, "<s>", End::Eos, 12, None, true).unwrap();
            let pattern = |lex| {
                decode_segment_pattern(lex, &index, &units[..n], &lm, 0.5, "<s>", End::Eos, 12, None, true).unwrap()
            };
            assert_scored_bits_eq(&zhuyin(&direct), &zhuyin(&cached), "zhuyin");
            assert_scored_bits_eq(&pattern(&direct), &pattern(&cached), "pattern");
        }
    }
}

#[test]
fn zhuyin_decode_cache_matches_uncached_across_edits_tone3_learn_and_sinit() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(
        Lexicon::parse(concat!(
            "ㄨㄛˇ 我 -1.0\n",
            "ㄨㄛˇ 握 -3.0\n",
            "ㄨㄛˊ 沃 -2.5\n",
            "ㄒㄧㄤˇ 想 -1.2\n",
            "ㄒㄧㄤˊ 詳 -2.2\n",
            "ㄏㄠˇ 好 -1.1\n",
            "ㄏㄠˊ 豪 -2.4\n",
            "ㄉㄜ˙ 的 -0.8\n",
            "ㄉㄜˊ 得 -1.8\n",
            "ㄇㄚ˙ 嗎 -1.5\n",
            "ㄇㄚ 媽 -2.0\n",
            "ㄋㄧˇ 你 -1.0\n",
            "ㄋㄧˇ 擬 -3.2\n",
            "ㄙㄢ 三 -2.0\n",
            "ㄙㄢ-ㄒㄧ 3C -1.3\n",
            "ㄨㄛˇ-ㄒㄧㄤˇ 我想 -1.6\n",
            "ㄋㄧˇ-ㄏㄠˇ 你好 -1.4\n",
        ))
        .unwrap(),
    );
    let dem = Demote::parse("ㄨㄛˇ\t我\t0.5\ttest\ttest\n").unwrap();
    let capped = CappedLexicon::new(Arc::clone(&lex), "", &lm, Some(&dem)).unwrap();
    let mut cache = ZhuyinDecodeCache::default();

    let check = |cache: &mut ZhuyinDecodeCache,
                 syls: &[&str],
                 start: &str,
                 end: End<'_>,
                 learn: Option<&Learn<'_>>,
                 demote: bool,
                 fuzzy: u32,
                 recur: Option<(&RecurGrams, u64)>,
                 use_t3: bool,
                 label: &str| {
        let sv: Vec<String> = syls.iter().map(|s| (*s).to_string()).collect();
        let t3_vec = use_t3.then(|| crate::tone3::positions(&sv, &lex, true));
        let t3 = t3_vec.as_deref().map(|t| (t, crate::tone3::DELTA_TONE3));
        let rec_ref = recur.map(|(r, _)| r);
        let rec_gen = recur.map_or(0, |(_, g)| g);
        let uncached = decode_segment_fuzzy(
            &capped,
            &sv,
            &lm,
            0.5,
            start,
            end,
            12,
            learn,
            demote,
            fuzzy,
            crate::fuzzy::DELTA_SOUND,
            rec_ref,
            t3,
            None,
        )
        .unwrap();
        let cached = decode_segment_fuzzy_cached(
            &capped,
            &sv,
            &lm,
            0.5,
            start,
            end,
            12,
            learn,
            demote,
            fuzzy,
            crate::fuzzy::DELTA_SOUND,
            rec_ref,
            rec_gen,
            t3,
            None,
            cache,
        )
        .unwrap();
        assert_scored_bits_eq(&uncached, &cached, label);
    };

    // 1. Incremental typing with tone3 sandhi flipping on adjacent 3rd tones, then backspace & edit.
    let seq = ["ㄨㄛˇ", "ㄒㄧㄤˇ", "ㄏㄠˇ", "ㄉㄜ˙", "ㄋㄧˇ", "ㄇㄚ˙"];
    for k in 1..=seq.len() {
        check(&mut cache, &seq[..k], "<s>", End::Eos, None, true, 0, None, true, &format!("inc-{k}"));
    }
    // Same prefix with changed End::Next (reuses all DP columns, only closing changes).
    check(
        &mut cache,
        &seq,
        "<s>",
        End::Next { word: "好", lp: -1.1, delta: 0.0 },
        None,
        true,
        0,
        None,
        true,
        "end-next",
    );
    // Backspace & middle replacement.
    check(&mut cache, &seq[..3], "<s>", End::Eos, None, true, 0, None, true, "backspace-3");
    check(&mut cache, &["ㄨㄛˇ", "ㄋㄧˇ", "ㄏㄠˇ", "ㄇㄚ˙"], "<s>", End::Eos, None, true, 0, None, true, "mid-edit");

    // 2. Learning: sentence-start coarse/mid/fine lookahead, Sinit::Off vs Lift, after change,
    // non-Han word ("3C") resetting context_key to SENTINEL mid-sentence, fresh new word, and forget (learn_gen).
    let mut learner = crate::learn::Learner::default();
    let today = 20_000;
    learner.teach(&format!("{NEXT_PREFIX}ㄒㄧㄤˇ"), &["ㄨㄛˇ".into()], "握", "我", today);
    learner.teach(&format!("{NEXT_PREFIX}ㄒㄧㄤˇ\u{1f}ㄏㄠˇ\u{1f}ㄉㄜ˙"), &["ㄨㄛˇ".into()], "握", "我", today);
    learner.teach(&format!("{NEXT_PREFIX}ㄏㄠˇ"), &["ㄋㄧˇ".into()], "擬", "你", today);
    for sinit in [Sinit::Off, Sinit::Lift] {
        for k in 1..=5 {
            let ln = Learn { learner: &learner, before: "", after: None, today, eps_global: 1.0, sinit, user: None };
            check(
                &mut cache,
                &seq[..k],
                "<s>",
                End::Eos,
                Some(&ln),
                true,
                0,
                None,
                true,
                &format!("sstart-{sinit:?}-{k}"),
            );
        }
        let ln_a =
            Learn { learner: &learner, before: "", after: Some("ㄉㄜ˙"), today, eps_global: 1.0, sinit, user: None };
        check(
            &mut cache,
            &seq[..3],
            "<s>",
            End::Eos,
            Some(&ln_a),
            true,
            0,
            None,
            true,
            &format!("sstart-after1-{sinit:?}"),
        );
        let ln_b =
            Learn { learner: &learner, before: "", after: Some("ㄇㄚ˙"), today, eps_global: 1.0, sinit, user: None };
        check(
            &mut cache,
            &seq[..3],
            "<s>",
            End::Eos,
            Some(&ln_b),
            true,
            0,
            None,
            true,
            &format!("sstart-after2-{sinit:?}"),
        );
    }

    // Mid-sentence non-Han word ("3C") resets context_key to SENTINEL even when `before` is Han.
    let non_han_seq = ["ㄨㄛˇ", "ㄙㄢ", "ㄒㄧ", "ㄋㄧˇ", "ㄏㄠˇ"];
    for k in [1, 2, 3, 4, 5] {
        if k == 2 {
            continue;
        }
        let ln = Learn {
            learner: &learner,
            before: "好",
            after: None,
            today,
            eps_global: 1.0,
            sinit: Sinit::Lift,
            user: None,
        };
        check(&mut cache, &non_han_seq[..k], "好", End::Eos, Some(&ln), true, 0, None, false, &format!("non-han-{k}"));
    }

    // Fresh non-lexicon new word + forget invalidating via learn_gen; columns holding a fresh word must stay cached.
    learner.learn_new(&["ㄋㄧˇ".into(), "ㄇㄚ˙".into()], "你嗎", today);
    let nw_seq = ["ㄨㄛˇ", "ㄋㄧˇ", "ㄇㄚ˙", "ㄏㄠˇ"];
    for k in 1..=nw_seq.len() {
        let ln =
            Learn { learner: &learner, before: "", after: None, today, eps_global: 1.0, sinit: Sinit::Off, user: None };
        check(&mut cache, &nw_seq[..k], "<s>", End::Eos, Some(&ln), true, 0, None, false, &format!("newword-{k}"));
    }
    assert_eq!(
        cache.cols.len(),
        nw_seq.len(),
        "ZhuyinDecodeCache must keep caching columns that contain fresh new words"
    );
    learner.forget(&["ㄋㄧˇ".into(), "ㄇㄚ˙".into()], "你嗎");
    let ln_after_forget =
        Learn { learner: &learner, before: "", after: None, today, eps_global: 1.0, sinit: Sinit::Off, user: None };
    check(&mut cache, &nw_seq, "<s>", End::Eos, Some(&ln_after_forget), true, 0, None, false, "after-forget");

    // 3. RecurGrams with same len() but bumped recur_gen, plus demote & fuzzy toggles.
    let r1 = RecurGrams::from_text("我想");
    let r2 = RecurGrams::from_text("你好");
    assert_eq!(r1.len(), r2.len());
    check(&mut cache, &seq[..4], "<s>", End::Eos, None, true, 0, Some((&r1, 1)), true, "recur-1");
    check(&mut cache, &seq[..4], "<s>", End::Eos, None, true, 0, Some((&r2, 2)), true, "recur-2");
    check(&mut cache, &seq[..4], "<s>", End::Eos, None, false, 0, Some((&r2, 2)), true, "demote-off");
    check(&mut cache, &seq[..4], "<s>", End::Eos, None, true, 1, Some((&r2, 2)), true, "fuzzy-1");
}
