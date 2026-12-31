use super::fixtures::tiny;
use crate::learn::{Learner, NEXT_PREFIX};
use crate::lm::decode::toneless_span_items;
use crate::lm::*;
use crate::{Error, Lexicon};
use std::sync::Arc;

#[test]
fn flypy_toneless_decode_and_candidates_respect_tones_learn_fuzzy_and_newwords() {
    let text = "\
ㄋㄧˇ 你 -1.5
ㄋㄧˋ 逆 -3.2
ㄏㄠˇ 好 -1.4
ㄏㄠˋ 號 -3.0
ㄋㄧˇ-ㄏㄠˇ 你好 -1.8
ㄋㄧˋ-ㄏㄠˋ 匿號 -5.5
ㄓㄨㄥ 中 -6.5
ㄗㄨㄥ 宗 -1.0
";
    let lex = Arc::new(crate::Lexicon::parse(text).unwrap());
    let lm = Lm::parse(&tiny()).unwrap();
    let capped = CappedLexicon::with_packs(lex, "", "", &lm, None).unwrap();

    let ms = crate::flypy::ShuangpinScheme::builtin_microsoft();
    let fkb = crate::flypy::FirstKeyBodies::build(capped.base.toneless(), &ms);
    let segs = crate::flypy::segment_with(&ms, "nihk");
    let paths = decode_segment_toneless(
        &capped,
        &segs,
        &lm,
        lm.scoring(Profile::Chat),
        "<s>",
        End::Eos,
        crate::BEAM_S1,
        None,
        false,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!((paths[0].1[0].0).0, "你好");
    assert_eq!(paths[0].1[0].1, vec!["ㄋㄧˇ".to_string(), "ㄏㄠˇ".to_string()]);

    // Mixed-word edge ("值" under ["ㄓˊ"]) beats a higher-unigram homophone ("直") on toneless "vi".
    let mixed_lex_text = "\
ㄓˊ 直 -0.5
ㄓˊ 值 -3.0
";
    let mixed_lex = Arc::new(crate::Lexicon::parse(mixed_lex_text).unwrap());
    let mixed_capped = CappedLexicon::with_packs(mixed_lex, "", "", &lm, None).unwrap();
    let vi_segs = crate::flypy::segment("vi");
    let plain_vi = decode_segment_toneless(
        &mixed_capped,
        &vi_segs,
        &lm,
        lm.scoring(Profile::Chat),
        "<s>",
        End::Eos,
        crate::BEAM_S1,
        None,
        false,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!((plain_vi[0].1[0].0).0, "直");
    assert!(!(plain_vi[0].1[0].0).6);
    let r_val = vec!["ㄓˊ".to_string()];
    let edges = [(1usize, "值", r_val.as_slice())];
    let mixed_vi = decode_segment_toneless(
        &mixed_capped,
        &vi_segs,
        &lm,
        lm.scoring(Profile::Chat),
        "<s>",
        End::Eos,
        crate::BEAM_S1,
        None,
        false,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        Some((edges.as_slice(), MIXED_BONUS)),
    )
    .unwrap();
    assert_eq!((mixed_vi[0].1[0].0).0, "值");
    assert!((mixed_vi[0].1[0].0).6, "mixed-word edge marker must be set");
    assert_eq!(mixed_vi[0].1[0].1, r_val);

    // Cross-tone learning under ["ㄋㄧˋ", "ㄏㄠˋ"] with context "他" boosts "匿號" above "你好".
    let mut learner = Learner::default();
    learner.teach("他", &["ㄋㄧˋ".into(), "ㄏㄠˋ".into()], "匿號", "你好", 100);
    let learn = Learn {
        learner: &learner,
        before: "他",
        after: None,
        today: 100,
        eps_global: crate::lm::LEARN_EPS_GLOBAL,
        sinit: Sinit::Off,
        user: None,
    };
    let learned_paths = decode_segment_toneless(
        &capped,
        &segs,
        &lm,
        lm.scoring(Profile::Chat),
        "<s>",
        End::Eos,
        crate::BEAM_S1,
        Some(&learn),
        false,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!((learned_paths[0].1[0].0).0, "匿號");

    // New word ("你號" under ["ㄋㄧˇ", "ㄏㄠˋ"]) appears in candidates and decode when active.
    let mut new_learner = Learner::default();
    new_learner.learn_new(&["ㄋㄧˇ".into(), "ㄏㄠˋ".into()], "你號", 100);
    let new_entries = new_learner.new_word_entries(100, false);
    let cands = capped.toneless_candidates(
        &segs,
        None,
        &fkb,
        &lm,
        Profile::Chat,
        "",
        Some((&new_learner, 100, 0.0)),
        false,
        0,
        crate::fuzzy::DELTA_SOUND,
        false,
        &new_entries,
        None,
    );
    assert!(cands.iter().any(|c| c.word == "你好" && c.span_len == 2));
    assert!(cands.iter().any(|c| c.word == "你號" && c.learned_new && c.span_len == 2));
    assert!(cands.iter().any(|c| c.word == "你" && c.span_len == 1));

    // Fuzzy-sound rescue: "vs" (ㄓㄨㄥ) finds "宗" (ㄗㄨㄥ) when bit 1 (ㄓ/ㄗ) is on.
    let f_segs = crate::flypy::segment("vs");
    let f_paths = decode_segment_toneless(
        &capped,
        &f_segs,
        &lm,
        lm.scoring(Profile::Chat),
        "<s>",
        End::Eos,
        crate::BEAM_S1,
        None,
        false,
        1 << 1,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!((f_paths[0].1[0].0).0, "宗");
    assert!((f_paths[0].1[0].0).4, "fuzzy-sound marker set on rescue word");

    // Incomplete single key 'n' shows initial candidates.
    let icands = capped.toneless_candidates(
        &[],
        Some('n'),
        &fkb,
        &lm,
        Profile::Chat,
        "",
        None,
        false,
        0,
        crate::fuzzy::DELTA_SOUND,
        false,
        &[],
        None,
    );
    assert!(icands.iter().any(|c| c.word == "你" && c.span_len == 1));
}

#[test]
fn flypy_sstart_layer_splits_on_fine_sep_and_respects_end_marker() {
    let segs2 = crate::flypy::segment("hkma"); // ㄏㄠ, ㄇㄚ
    let segs3 = crate::flypy::segment("hkmabj"); // ㄏㄠ, ㄇㄚ, ㄅㄢ

    let coarse = crate::learn::record_key(crate::learn::SENTINEL.to_string(), Some("ㄏㄠˇ"));
    let mid = crate::learn::mid_key(Some("ㄏㄠˇ"), Some("ㄇㄚ")).unwrap();
    let fine_eos = crate::learn::fine_key(Some("ㄏㄠˇ"), Some("ㄇㄚ"), None).unwrap();
    let fine_3 = crate::learn::fine_key(Some("ㄏㄠˇ"), Some("ㄇㄚ"), Some("ㄅㄢ")).unwrap();

    fn rest(k: &str) -> &str {
        &k[crate::learn::NEXT_PREFIX.len()..]
    }
    assert_eq!(flypy_sstart_layer(rest(&coarse), &segs2, None), Some(SinitLayer::Coarse));
    assert_eq!(flypy_sstart_layer(rest(&mid), &segs2, None), Some(SinitLayer::Mid));
    assert_eq!(flypy_sstart_layer(rest(&fine_eos), &segs2, None), Some(SinitLayer::Fine));
    assert_eq!(flypy_sstart_layer(rest(&fine_eos), &segs2, Some("ㄅㄢ")), None);
    assert_eq!(flypy_sstart_layer(rest(&fine_eos), &segs3, None), None);
    assert_eq!(flypy_sstart_layer(rest(&fine_3), &segs3, None), Some(SinitLayer::Fine));
}

#[test]
fn flypy_toneless_fuzzy_sound_ties_break_deterministically_across_per_key_cap() {
    // Build PER_KEY + 4 single-char words across "ㄗㄨㄥ" and "ㄗㄨㄥˇ" with identical score -2.0
    // so ties straddle the PER_KEY cap after HashMap collection.
    let mut lex_text = String::from("ㄓㄨㄥ 中 -10.0\n");
    let words: Vec<String> = ('a'..='z').take(crate::PER_KEY + 4).map(|c| c.to_string()).collect();
    for (i, w) in words.iter().enumerate() {
        let r = if i % 2 == 0 { "ㄗㄨㄥ" } else { "ㄗㄨㄥˇ" };
        lex_text.push_str(&format!("{r} {w} -2.0\n"));
    }
    let lex = Arc::new(crate::Lexicon::parse(&lex_text).unwrap());
    let lm = Lm::parse(&tiny()).unwrap();
    let capped = CappedLexicon::with_packs(lex, "", "", &lm, None).unwrap();
    let segs = crate::flypy::segment("vs");

    let mut first_order: Option<Vec<String>> = None;
    for _ in 0..8 {
        let items = toneless_span_items(
            &capped,
            vec![],
            &segs,
            1,
            None,
            &[],
            &[],
            1 << 1,
            crate::fuzzy::DELTA_SOUND,
            false,
            Some(crate::PER_KEY),
        );
        let got: Vec<String> = items.into_iter().map(|it| it.word.to_string()).collect();
        assert_eq!(got.len(), crate::PER_KEY);
        assert_eq!(got, words[..crate::PER_KEY].to_vec());
        if let Some(prev) = &first_order {
            assert_eq!(prev, &got);
        } else {
            first_order = Some(got);
        }
    }
}

fn assert_toneless_bits_eq(a: &[ScoredToneless<'_>], b: &[ScoredToneless<'_>], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: n-best length mismatch");
    for (i, ((sa, wa), (sb, wb))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(sa.to_bits(), sb.to_bits(), "{label}: path {i} score mismatch ({sa} vs {sb})");
        assert_eq!(wa.len(), wb.len(), "{label}: path {i} word count mismatch");
        for (j, ((xa, ra), (xb, rb))) in wa.iter().zip(wb.iter()).enumerate() {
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
            assert_eq!(ra, rb, "{label}: path {i} word {j} reading mismatch");
        }
    }
}

#[test]
fn toneless_decode_cache_matches_uncached_across_incremental_learn_and_nopath() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(
        Lexicon::parse(concat!(
            "ㄋㄧˇ 你 -1.0\n",
            "ㄋㄧˇ 擬 -3.0\n",
            "ㄏㄠˇ 好 -1.1\n",
            "ㄏㄠˋ 號 -2.5\n",
            "ㄋㄧˇ-ㄏㄠˇ 你好 -1.2\n",
            "ㄨㄛˇ 我 -1.0\n",
            "ㄒㄧㄤˇ 想 -1.3\n",
            "ㄨㄛˇ-ㄒㄧㄤˇ 我想 -1.4\n",
            "ㄇㄚ˙ 嗎 -1.5\n",
            "ㄗㄨㄥ 宗 -1.8\n",
            "ㄓㄨㄥ 中 -1.2\n",
        ))
        .unwrap(),
    );
    let dem = Demote::parse("ㄋㄧˇ\t你\t0.6\ttest\ttest\n").unwrap();
    let capped = CappedLexicon::new(Arc::clone(&lex), "", &lm, Some(&dem)).unwrap();
    let mut cache = TonelessDecodeCache::default();

    let check = |cache: &mut TonelessDecodeCache,
                 segs: &[crate::flypy::FlySeg],
                 start: &str,
                 end: End<'_>,
                 learn: Option<&Learn<'_>>,
                 demote: bool,
                 fuzzy: u32,
                 recur: Option<(&RecurGrams, u64)>,
                 colloq: bool,
                 label: &str| {
        let rec_ref = recur.map(|(r, _)| r);
        let rec_gen = recur.map_or(0, |(_, g)| g);
        let uncached = decode_segment_toneless(
            &capped,
            segs,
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
            colloq,
            None,
        );
        let cached = decode_segment_toneless_cached(
            &capped,
            segs,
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
            1,
            colloq,
            None,
            cache,
        );
        match (uncached, cached) {
            (Ok(a), Ok(b)) => assert_toneless_bits_eq(&a, &b, label),
            (Err(ea), Err(eb)) => assert_eq!(ea, eb, "{label}: error mismatch"),
            (a, b) => panic!("{label}: ok/err mismatch ({:?} vs {:?})", a.is_ok(), b.is_ok()),
        }
    };

    // 1. Incremental typing + repeated same-length refresh (odd trailing key) + backspace.
    let segs = crate::flypy::segment("nihkwoxdma"); // ni hk wo xd ma -> ㄋㄧ ㄏㄠ ㄨㄛ ㄒㄧㄤ ㄇㄚ
    assert_eq!(segs.len(), 5);
    for k in 1..=segs.len() {
        check(&mut cache, &segs[..k], "<s>", End::Eos, None, true, 0, None, false, &format!("flypy-inc-{k}"));
        // Odd trailing key repeats the exact same `segs[..k]` (reuse_k == k fast path).
        check(&mut cache, &segs[..k], "<s>", End::Eos, None, true, 0, None, false, &format!("flypy-odd-{k}"));
    }
    check(&mut cache, &segs[..3], "<s>", End::Eos, None, true, 0, None, false, "flypy-bs-3");

    // 2. NoPath on trailing unmapped segment followed by prefix fallback (`n - 1` cache hit).
    let with_nopath = crate::flypy::segment("nihkdi"); // di -> ㄉㄧ (not in tiny lex -> NoPath)
    check(&mut cache, &with_nopath, "<s>", End::Eos, None, true, 0, None, false, "flypy-nopath");
    check(&mut cache, &with_nopath[..2], "<s>", End::Eos, None, true, 0, None, false, "flypy-nopath-fallback");

    // 3. Learning: sentence-start coarse/mid/fine lookahead, Sinit::Off vs Lift, after change, fresh new word, forget.
    let mut learner = crate::learn::Learner::default();
    let today = 20_000;
    learner.teach(&format!("{NEXT_PREFIX}ㄏㄠˇ"), &["ㄋㄧˇ".into()], "擬", "你", today);
    learner.teach(&format!("{NEXT_PREFIX}ㄏㄠˇ\u{1f}ㄨㄛˇ\u{1f}ㄒㄧㄤˇ"), &["ㄋㄧˇ".into()], "擬", "你", today);
    for sinit in [Sinit::Off, Sinit::Lift] {
        for k in 1..=segs.len() {
            let ln = Learn { learner: &learner, before: "", after: None, today, eps_global: 1.0, sinit, user: None };
            check(
                &mut cache,
                &segs[..k],
                "<s>",
                End::Eos,
                Some(&ln),
                true,
                0,
                None,
                false,
                &format!("flypy-sstart-{sinit:?}-{k}"),
            );
        }
        let ln_a =
            Learn { learner: &learner, before: "", after: Some("ㄨㄛˇ"), today, eps_global: 1.0, sinit, user: None };
        check(
            &mut cache,
            &segs[..2],
            "<s>",
            End::Eos,
            Some(&ln_a),
            true,
            0,
            None,
            false,
            &format!("flypy-after1-{sinit:?}"),
        );
        let ln_b =
            Learn { learner: &learner, before: "", after: Some("ㄇㄚ˙"), today, eps_global: 1.0, sinit, user: None };
        check(
            &mut cache,
            &segs[..2],
            "<s>",
            End::Eos,
            Some(&ln_b),
            true,
            0,
            None,
            false,
            &format!("flypy-after2-{sinit:?}"),
        );
    }

    learner.learn_new(&["ㄋㄧˇ".into(), "ㄏㄠˋ".into()], "你號", today);
    let ln_nw =
        Learn { learner: &learner, before: "", after: None, today, eps_global: 1.0, sinit: Sinit::Off, user: None };
    check(&mut cache, &segs[..4], "<s>", End::Eos, Some(&ln_nw), true, 0, None, false, "flypy-newword");
    learner.forget(&["ㄋㄧˇ".into(), "ㄏㄠˋ".into()], "你號");
    let ln_fg =
        Learn { learner: &learner, before: "", after: None, today, eps_global: 1.0, sinit: Sinit::Off, user: None };
    check(&mut cache, &segs[..4], "<s>", End::Eos, Some(&ln_fg), true, 0, None, false, "flypy-after-forget");

    // 4. Fuzzy sound, colloq, demote, RecurGrams with bumped recur_gen.
    let vs_segs = crate::flypy::segment("nihkvs"); // vs -> ㄓㄨㄥ (fuzzy bit 1 rescues ㄗㄨㄥ 宗)
    let r1 = RecurGrams::from_text("你好");
    let r2 = RecurGrams::from_text("我想");
    check(&mut cache, &vs_segs, "<s>", End::Eos, None, true, 0, Some((&r1, 1)), false, "flypy-fuzzy0");
    check(&mut cache, &vs_segs, "<s>", End::Eos, None, true, 1, Some((&r1, 1)), false, "flypy-fuzzy1");
    check(&mut cache, &vs_segs, "<s>", End::Eos, None, true, 1, Some((&r2, 2)), true, "flypy-colloq-recur2");
    check(&mut cache, &vs_segs, "<s>", End::Eos, None, false, 1, Some((&r2, 2)), true, "flypy-demote-off");

    // 5. Repeated `NoPath` growth on unmapped syllables must return `NoPath` cleanly without slice panics.
    let tiny_lex = Arc::new(Lexicon::parse("ㄚ 啊 -1.0\n").unwrap());
    let tiny_capped = CappedLexicon::new(tiny_lex, "", &lm, None).unwrap();
    let mut zcache = ZhuyinDecodeCache::default();
    assert_eq!(
        decode_segment_fuzzy_cached(
            &tiny_capped,
            &["ㄋㄧˇ".into()],
            &lm,
            0.5,
            "<s>",
            End::Eos,
            12,
            None,
            true,
            0,
            crate::fuzzy::DELTA_SOUND,
            None,
            0,
            None,
            None,
            &mut zcache
        )
        .unwrap_err(),
        Error::NoPath { len: 1 }
    );
    assert_eq!(
        decode_segment_fuzzy_cached(
            &tiny_capped,
            &["ㄋㄧˇ".into(), "ㄏㄠˇ".into()],
            &lm,
            0.5,
            "<s>",
            End::Eos,
            12,
            None,
            true,
            0,
            crate::fuzzy::DELTA_SOUND,
            None,
            0,
            None,
            None,
            &mut zcache
        )
        .unwrap_err(),
        Error::NoPath { len: 2 }
    );
    let mut tcache = TonelessDecodeCache::default();
    assert_eq!(
        decode_segment_toneless_cached(
            &tiny_capped,
            &segs[..1],
            &lm,
            0.5,
            "<s>",
            End::Eos,
            12,
            None,
            true,
            0,
            crate::fuzzy::DELTA_SOUND,
            None,
            0,
            1,
            false,
            None,
            &mut tcache
        )
        .unwrap_err(),
        Error::NoPath { len: 1 }
    );
    assert_eq!(
        decode_segment_toneless_cached(
            &tiny_capped,
            &segs[..2],
            &lm,
            0.5,
            "<s>",
            End::Eos,
            12,
            None,
            true,
            0,
            crate::fuzzy::DELTA_SOUND,
            None,
            0,
            1,
            false,
            None,
            &mut tcache
        )
        .unwrap_err(),
        Error::NoPath { len: 2 }
    );

    // 6. Exact-score tie order preservation with beam = 1:
    // Items arrive in raw-score order: 乙(-1.0 - 3.5 = -4.5), 甲(-2.0 - 3.5 = -5.5), 丙(-4.0), 甲(-4.0).
    // Because 甲's merge key was seen before 丙, updating 甲 in place to -4.0 must beat 丙 in stable sort.
    let tie_lex = Arc::new(
        Lexicon::parse(concat!("ㄋㄧ 乙 -1.0\n", "ㄋㄧ 甲 -2.0\n", "ㄋㄧˊ 丙 -4.0\n", "ㄋㄧˇ 甲 -4.0\n",)).unwrap(),
    );
    let tie_dem = Demote::parse("ㄋㄧ\t乙\t3.5\ttest\ttest\nㄋㄧ\t甲\t3.5\ttest\ttest\n").unwrap();
    let tie_capped = CappedLexicon::new(tie_lex, "", &lm, Some(&tie_dem)).unwrap();
    let ni = crate::flypy::segment("ni");
    let tie_uncached = decode_segment_toneless(
        &tie_capped,
        &ni,
        &lm,
        0.0,
        "<s>",
        End::Eos,
        1,
        None,
        true,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!(tie_uncached[0].1[0].0.0, "甲", "first-seen tie order must keep 甲 ahead of 丙");
    let mut tie_cache = TonelessDecodeCache::default();
    let tie_cached = decode_segment_toneless_cached(
        &tie_capped,
        &ni,
        &lm,
        0.0,
        "<s>",
        End::Eos,
        1,
        None,
        true,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        0,
        1,
        false,
        None,
        &mut tie_cache,
    )
    .unwrap();
    assert_toneless_bits_eq(&tie_uncached, &tie_cached, "flypy-beam1-tie-order");

    // 7. Mixed edges bypass the cache without polluting cached plain prefix columns.
    let mixed_r = vec!["ㄋㄧˇ".to_string(), "ㄏㄠˇ".to_string()];
    let mixed_edges = [(2usize, "你號", mixed_r.as_slice())];
    let mixed_uncached = decode_segment_toneless(
        &capped,
        &segs[..2],
        &lm,
        0.5,
        "<s>",
        End::Eos,
        12,
        None,
        true,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        false,
        Some((&mixed_edges, MIXED_BONUS)),
    )
    .unwrap();
    let mixed_cached = decode_segment_toneless_cached(
        &capped,
        &segs[..2],
        &lm,
        0.5,
        "<s>",
        End::Eos,
        12,
        None,
        true,
        0,
        crate::fuzzy::DELTA_SOUND,
        None,
        0,
        1,
        false,
        Some((&mixed_edges, MIXED_BONUS)),
        &mut cache,
    )
    .unwrap();
    assert_toneless_bits_eq(&mixed_uncached, &mixed_cached, "flypy-mixed-bypass");
    assert!((mixed_cached[0].1[0].0).6);
    check(&mut cache, &segs[..3], "<s>", End::Eos, None, true, 0, None, false, "flypy-after-mixed-bypass");
}

#[test]
fn flypy_lm_decode_reads_colloquial_word_length_when_colloq_is_on() {
    // The general lexicon only has one-syllable words; the colloquial table has the two-syllable `你好`.
    let lex = Arc::new(
        crate::Lexicon::parse_layers(
            "ㄋㄧˇ 你 -1.0\n",
            &[("ㄋㄧˇ-ㄏㄠ˙\t你好\t-1.5\tcolloq\n", crate::OverlayLayer::Extra)],
            None,
        )
        .unwrap(),
    );
    let lm = Lm::parse(&tiny()).unwrap();
    let capped = CappedLexicon::with_packs(lex, "", "", &lm, None).unwrap();
    let segs = crate::flypy::segment("nihk");
    let run = |colloq: bool| {
        decode_segment_toneless(
            &capped,
            &segs,
            &lm,
            lm.scoring(Profile::Chat),
            "<s>",
            End::Eos,
            crate::BEAM_S1,
            None,
            false,
            0,
            crate::fuzzy::DELTA_SOUND,
            None,
            colloq,
            None,
        )
    };
    let on = run(true).unwrap();
    assert_eq!(on[0].1.len(), 1);
    assert_eq!((on[0].1[0].0).0, "你好");
    assert!(run(false).is_err(), "colloq off: `hk` has no general-lexicon reading");
}

#[test]
fn flypy_candidate_window_spans_colloquial_word_length_when_colloq_is_on() {
    // A five-syllable colloquial word, longer than `NEWWORD_MAX` and than anything in the general lexicon.
    let lex = Arc::new(
        crate::Lexicon::parse_layers(
            "ㄋㄧˇ 你 -1.0\n",
            &[("ㄋㄧˇ-ㄋㄧˇ-ㄋㄧˇ-ㄋㄧˇ-ㄋㄧˇ\t你你你你你\t-1.5\tcolloq\n", crate::OverlayLayer::Extra)],
            None,
        )
        .unwrap(),
    );
    let lm = Lm::parse(&tiny()).unwrap();
    let capped = CappedLexicon::with_packs(lex, "", "", &lm, None).unwrap();
    let ms = crate::flypy::ShuangpinScheme::builtin_microsoft();
    let fkb = crate::flypy::FirstKeyBodies::build(capped.base.toneless(), &ms);
    let segs = crate::flypy::segment_with(&ms, &"ni".repeat(5));
    let cands = |colloq: bool| {
        capped.toneless_candidates(
            &segs,
            None,
            &fkb,
            &lm,
            Profile::Chat,
            "",
            None,
            false,
            0,
            crate::fuzzy::DELTA_SOUND,
            colloq,
            &[],
            None,
        )
    };
    assert!(cands(true).iter().any(|c| c.word == "你你你你你" && c.span_len == 5));
    assert!(!cands(false).iter().any(|c| c.span_len == 5));
}

#[test]
fn first_body_recall_keeps_secondary_readings_and_layer_words_but_not_unrelated_homographs() {
    let lex = Lexicon::parse("ㄏㄤˊ 行 -1\nㄒㄧㄥˊ 行 -3\nㄏㄤˊ-ㄌㄧㄝˋ 行列 -2\nㄒㄧㄥˊ-ㄉㄨㄥˋ 行動 -2\n").unwrap();
    let pack = "ㄒㄧㄥˊ-ㄓㄨㄤˋ\t形狀\t-2\tacg\n";
    let lex = Arc::new(lex.with_layer(pack).unwrap());
    let lm = Lm::parse(&super::fixtures::lm_bytes(
        &["<s>", "</s>", "形狀", "行", "行列", "行動"],
        &[0, 0, 3, 5, 5, 3],
        &[(0, 10, &[(2, 1), (3, 3), (4, 4), (5, 2)])],
    ))
    .unwrap();
    let capped = CappedLexicon::with_packs(lex, pack, pack, &lm, None).unwrap();
    let idx = capped.predict_index(&lm);
    let scores = lm.scores(lm.scoring(Profile::Chat), lm.context_of("<s>"));
    let tl = capped.base().toneless();
    let mut hits = Vec::new();
    idx.seen_under(
        &scores,
        &[tl.body_id("ㄒㄧㄥ").unwrap()],
        1..=2,
        |s| tl.syl_body(s),
        &mut crate::predict::run::RunScratch::default(),
        |id, count, _, spot| {
            assert_eq!(idx.reading_names(idx.hit_of(&spot))[0], "ㄒㄧㄥˊ");
            hits.push((id, count));
        },
    );
    hits.sort_unstable();
    assert_eq!(hits, [(2, 1), (3, 3), (5, 2)]);
}

#[test]
fn flypy_completions_finds_trailing_match_beyond_256_prefixes() {
    let ms = crate::flypy::ShuangpinScheme::builtin_microsoft();
    let mut lines = String::new();
    for mask in 0u16..512 {
        let mut syls = Vec::with_capacity(11);
        for bit in 0..9 {
            syls.push(if (mask >> (8 - bit)) & 1 == 0 { "ㄌㄨㄢ" } else { "ㄌㄩㄢ" });
        }
        if mask < 256 {
            syls.push("ㄋㄧˇ");
            lines.push_str(&format!("{} {} -2.0\n", syls.join("-"), "甲".repeat(10)));
            syls.push("ㄚ");
            lines.push_str(&format!("{} {} -2.5\n", syls.join("-"), "乙".repeat(11)));
        } else if mask == 256 {
            syls.push("ㄏㄠˇ");
            lines.push_str(&format!("{} {} -1.0\n", syls.join("-"), "標".repeat(10)));
            syls.push("ㄚ");
            lines.push_str(&format!("{} {} -1.5\n", syls.join("-"), "長".repeat(11)));
        }
    }
    let lex = Arc::new(crate::Lexicon::parse(&lines).unwrap());
    let lm = Lm::parse(&tiny()).unwrap();
    let capped = CappedLexicon::with_packs(lex, "", "", &lm, None).unwrap();
    let fkb = crate::flypy::FirstKeyBodies::build(capped.base.toneless(), &ms);
    let segs = crate::flypy::segment_with(&ms, &"lr".repeat(9));
    let prefix_reading: Vec<String> =
        std::iter::once("ㄌㄩㄢ".to_string()).chain(std::iter::repeat_n("ㄌㄨㄢ".to_string(), 8)).collect();
    let decoded = [crate::flypy::FlypyDecodedSlice {
        word: "前九字詞語前九字詞",
        span_len: 9,
        reading: &prefix_reading,
        lp: -1.0,
        delta: 0.0,
    }];
    let comps = capped.flypy_completions(
        &segs,
        Some('h'),
        &fkb,
        &decoded,
        &lm,
        Profile::Chat,
        "",
        None,
        false,
        false,
        &[],
        None,
        true,
    );
    let found_words: Vec<(&str, bool)> = comps.iter().map(|c| (c.word.as_str(), c.exact_trailing)).collect();
    assert!(
        comps.iter().any(|c| c.word == "標".repeat(10) && c.exact_trailing),
        "257th prefix trailing exact completion must be found: {found_words:?}"
    );
    assert!(
        comps.iter().any(|c| c.word == "長".repeat(11) && !c.exact_trailing),
        "257th prefix trailing long-prefix completion must be found: {found_words:?}"
    );
}
