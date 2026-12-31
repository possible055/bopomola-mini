use super::*;
use crate::Lexicon;
use crate::language::zhuyin::fuzzy;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn repo_lexicon() -> std::sync::Arc<Lexicon> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon");
    crate::engine::load_lexicon(&dir).expect("data/lexicon should load")
}

#[test]
fn strip_tone_handles_all_marks() {
    assert_eq!(strip_tone("ㄋㄧˇ"), "ㄋㄧ");
    assert_eq!(strip_tone("ㄏㄠˇ"), "ㄏㄠ");
    assert_eq!(strip_tone("ㄇㄚ˙"), "ㄇㄚ");
    assert_eq!(strip_tone("˙ㄇㄚ"), "ㄇㄚ");
    assert_eq!(strip_tone("ㄓ"), "ㄓ");
    assert_eq!(strip_tone("ㄌㄞˊ"), "ㄌㄞ");
    assert_eq!(strip_tone("ㄨㄛˋ"), "ㄨㄛ");
}

#[test]
fn builtin_microsoft_and_gb_cover_all_414_canonical_syllables() {
    let ms = ShuangpinScheme::builtin_microsoft();
    let gb = ShuangpinScheme::builtin_gb();

    assert_eq!(ms.unique_body_count(), 414);
    assert_eq!(ms.pair_count(), 422);
    assert_eq!(ms.max_bodies_per_pair(), 2);
    assert_eq!(ms.parse_syllable('b', ';'), Some(["ㄅㄧㄥ"].as_slice()));
    assert_eq!(ms.parse_syllable('o', 'e'), Some(["ㄜ", "ㄝ"].as_slice()));
    assert_eq!(ms.parse_syllable('l', 'r'), Some(["ㄌㄨㄢ", "ㄌㄩㄢ"].as_slice()));
    assert!(ms.is_zero_start('o') && ms.is_zero_start('y') && ms.is_zero_start('w'));
    assert!(!ms.is_zero_start('a'));

    assert_eq!(gb.unique_body_count(), 414);
    assert_eq!(gb.pair_count(), 412);
    assert_eq!(gb.max_bodies_per_pair(), 2);
    assert_eq!(gb.parse_syllable('b', ';'), None);
    assert_eq!(gb.parse_syllable('b', 'j'), Some(["ㄅㄧㄥ"].as_slice()));
    assert_eq!(gb.parse_syllable('a', 'e'), Some(["ㄜ", "ㄝ"].as_slice()));
    assert_eq!(gb.parse_syllable('l', 'w'), Some(["ㄌㄨㄢ", "ㄌㄩㄢ"].as_slice()));
    assert!(gb.is_zero_start('a') && gb.is_zero_start('y') && gb.is_zero_start('w'));
    assert!(!gb.is_zero_start('o'));

    // Verify I ∩ Z = ∅ for both built-in schemes.
    for s in [&ms, &gb] {
        for c in 'a'..='z' {
            assert!(!(s.initial_bopo(c).is_some() && s.is_zero_start(c)), "I ∩ Z violation on {c}");
        }
    }
    // Verify Microsoft's 10 compat aliases.
    for ((a, b), body) in [
        (('n', 't'), "ㄋㄩㄝ"),
        (('l', 't'), "ㄌㄩㄝ"),
        (('j', 'v'), "ㄐㄩㄝ"),
        (('q', 'v'), "ㄑㄩㄝ"),
        (('x', 'v'), "ㄒㄩㄝ"),
        (('y', 'v'), "ㄩㄝ"),
        (('j', 'y'), "ㄐㄩ"),
        (('q', 'y'), "ㄑㄩ"),
        (('x', 'y'), "ㄒㄩ"),
        (('y', 'y'), "ㄩ"),
    ] {
        assert_eq!(ms.parse_syllable(a, b), Some([body].as_slice()));
    }
}

#[test]
fn segment_microsoft_and_gb_edge_cases() {
    let ms = ShuangpinScheme::builtin_microsoft();
    let segs = segment_with(&ms, "nihk");
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].bodies(), &["ㄋㄧ"]);
    assert_eq!(segs[1].bodies(), &["ㄏㄠ"]);

    // Semicolon second key in Microsoft: b; -> ㄅㄧㄥ
    let semi = segment_with(&ms, "b;");
    assert_eq!(semi.len(), 1);
    assert_eq!(semi[0].bodies(), &["ㄅㄧㄥ"]);

    let partial = segment_with(&ms, "jnT");
    assert_eq!(partial.len(), 2);
    assert_eq!(partial[0].bodies(), &["ㄐㄧㄣ"]);
    assert!(matches!(partial[1], FlySeg::Initial { key: 't', initial: "ㄊ" }));

    let zero = segment_with(&ms, "o");
    assert_eq!(zero.len(), 1);
    assert!(matches!(zero[0], FlySeg::ZeroStart { key: 'o' }));

    let invalid = segment_with(&ms, "fq");
    assert_eq!(invalid.len(), 1);
    assert!(matches!(invalid[0], FlySeg::Raw { first: 'f', second: Some('q') }));
    assert_eq!(valid_prefix_len(&invalid), 0);

    let mixed = segment_with(&ms, "nifq");
    assert_eq!(valid_prefix_len(&mixed), 1);

    // Dual readings in Microsoft: oe -> [ㄜ, ㄝ], lr -> [ㄌㄨㄢ, ㄌㄩㄢ]
    let dual = segment_with(&ms, "oelr");
    assert_eq!(dual[0].bodies(), &["ㄜ", "ㄝ"]);
    assert_eq!(dual[1].bodies(), &["ㄌㄨㄢ", "ㄌㄩㄢ"]);

    // GB/T 34947-2017: nihc -> 你好 (c=ao in GB/T), ae -> [ㄜ, ㄝ], lw -> [ㄌㄨㄢ, ㄌㄩㄢ], b; -> Raw
    let gb = ShuangpinScheme::builtin_gb();
    let gb_segs = segment_with(&gb, "aelwb;");
    assert_eq!(gb_segs[0].bodies(), &["ㄜ", "ㄝ"]);
    assert_eq!(gb_segs[1].bodies(), &["ㄌㄨㄢ", "ㄌㄩㄢ"]);
    assert!(matches!(gb_segs[2], FlySeg::Raw { first: 'b', second: Some(';') }));
}

#[test]
fn small_lexicon_toneless_index_first_key_bodies_includes_semicolon() {
    let text = "\
ㄋㄧˇ 你 -1.5
ㄋㄧˋ 逆 -3.0
ㄋㄧˇ-ㄏㄠˇ 你好 -2.0
ㄋㄧˋ-ㄏㄠˋ 匿號 -5.5
ㄅㄧㄥ 冰 -1.2
ㄓㄨㄥ 中 -1.0
ㄗㄨㄥ 宗 -2.0
ㄈㄣ 分 -1.8
ㄈㄥ 風 -1.9
";
    let lex = Lexicon::parse(text).unwrap();
    let idx = TonelessIndex::build(&lex);
    let ms = ShuangpinScheme::builtin_microsoft();
    let fkb = FirstKeyBodies::build(&idx, &ms);

    let ni = idx.body_id("ㄋㄧ").unwrap();
    let hao = idx.body_id("ㄏㄠ").unwrap();
    let bing = idx.body_id("ㄅㄧㄥ").unwrap();
    assert_eq!(idx.find_exact(&[ni, hao]).len(), 2);

    let combos = idx.span_body_combos(&segment_with(&ms, "nihk"));
    assert_eq!(combos, vec![vec![ni, hao]]);

    // FirstKeyBodies for 'b' in Microsoft MUST include ㄅㄧㄥ (reachable via `b;`).
    assert!(fkb.get('b').contains(&bing));
    assert!(fkb.get('n').contains(&ni));

    // Fuzzy pairs: bit 0 = ㄣ/ㄥ, bit 1 = ㄓ/ㄗ
    let fen = idx.body_id("ㄈㄣ").unwrap();
    let feng = idx.body_id("ㄈㄥ").unwrap();
    assert_eq!(idx.fuzzy_body_alts(fen, 1 << 0), &[feng]);
    assert_eq!(idx.fuzzy_body_alts(fen, 1 << 1), &[] as &[u32]);

    let zhong = idx.body_id("ㄓㄨㄥ").unwrap();
    let zong = idx.body_id("ㄗㄨㄥ").unwrap();
    assert_eq!(idx.fuzzy_body_alts(zhong, 1 << 1), &[zong]);
}

#[test]
fn builtin_tables_cover_data_lexicon_mandarin_syllables() {
    let lex = repo_lexicon();
    let lex_bodies: BTreeSet<&str> = lex.syl_names().iter().map(|s| strip_tone(s)).collect();
    let bare_zhuyin: BTreeSet<&str> =
        ["", "ㄅ", "ㄆ", "ㄇ", "ㄈ", "ㄉ", "ㄊ", "ㄋ", "ㄌ", "ㄍ", "ㄎ", "ㄏ", "ㄐ", "ㄑ", "ㄒ", "ㄧㄜ"]
            .into_iter()
            .collect();

    let idx = TonelessIndex::build(&lex);
    for scheme in [ShuangpinScheme::builtin_microsoft(), ShuangpinScheme::builtin_gb()] {
        let table_bodies: BTreeSet<&str> = scheme.iter_pairs().flat_map(|(_, bs)| bs.iter().copied()).collect();
        let uncovered: BTreeSet<_> =
            lex_bodies.difference(&table_bodies).copied().filter(|b| !bare_zhuyin.contains(b)).collect();
        assert_eq!(uncovered, BTreeSet::from(["ㄉㄣ", "ㄋㄨㄟ", "ㄌㄛ"]));
        let fkb = FirstKeyBodies::build(&idx, &scheme);
        let b_bodies = fkb.get('b');
        assert!(!b_bodies.is_empty());
        assert!(b_bodies.iter().all(|&id| idx.body_name(id) != "ㄅ"));
    }
}

#[test]
fn span_body_combos_and_fuzzy_prune_unindexed_prefixes() {
    let long_reading = vec!["ㄚ"; 25].join("-");
    let long_word = "測".repeat(25);
    let text = format!(
        "\
ㄜˋ 餓 -1.0
ㄝ 耶 -2.0
{long_reading} {long_word} -5.0
ㄓㄨㄥ-ㄍㄨㄛˇ 中國 -1.2
ㄗㄨㄥ 宗 -1.5
ㄍㄨㄛˇ 果 -1.4
"
    );
    let lex = Lexicon::parse(&text).unwrap();
    assert_eq!(lex.max_len, 25);
    let idx = TonelessIndex::build(&lex);
    let ms = ShuangpinScheme::builtin_microsoft();

    let e25 = segment_with(&ms, &"oe".repeat(25));
    assert!(idx.span_body_combos(&e25).is_empty());
    assert!(idx.span_fuzzy_indexed(&e25, fuzzy::FUZZY_SOUND).is_empty());

    let zhong = idx.body_id("ㄓㄨㄥ").unwrap();
    let guo = idx.body_id("ㄍㄨㄛ").unwrap();
    let zsgo = segment_with(&ms, "zsgo");
    assert!(idx.span_body_combos(&zsgo).is_empty());
    assert_eq!(idx.span_fuzzy_indexed(&zsgo, 1 << 1), vec![vec![zhong, guo]]);
}

#[test]
fn toneless_index_handles_reading_longer_than_255_syllables() {
    let long_reading = vec!["ㄚ"; 256].join("-");
    let long_word = "測".repeat(256);
    let text = format!("ㄋㄧˇ 你 -1.5\n{long_reading} {long_word} -5.0\n");
    let lex = Lexicon::parse(&text).unwrap();
    assert_eq!(lex.max_len, 256);
    let idx = TonelessIndex::build(&lex);
    let ms = ShuangpinScheme::builtin_microsoft();
    let ni = idx.body_id("ㄋㄧ").unwrap();
    let a = idx.body_id("ㄚ").unwrap();
    assert_eq!(idx.span_body_combos(&segment_with(&ms, "ni")), vec![vec![ni]]);
    assert_eq!(idx.span_body_combos(&segment_with(&ms, &"oa".repeat(256))), vec![vec![a; 256]]);
}

#[test]
fn prefix_and_trailing_index_helpers_cover_unindexed_prefixes_and_tails() {
    let text = "\
ㄋㄧˇ 你 -1.5
ㄋㄧˇ-ㄏㄠˇ 你好 -2.0
ㄋㄧˇ-ㄏㄠˇ-ㄇㄚ 你好嗎 -3.0
ㄇㄟˊ 沒 -1.5
ㄇㄟˊ-ㄍㄨㄢ-ㄒㄧˋ 沒關係 -2.5
ㄨㄛˇ 我 -1.4
ㄨㄛˇ-ㄧㄠˋ 我要 -2.2
ㄨㄛˇ-ㄞˋ 我愛 -2.4
";
    let lex = Lexicon::parse(text).unwrap();
    let idx = TonelessIndex::build(&lex);
    let ms = ShuangpinScheme::builtin_microsoft();
    let fkb = FirstKeyBodies::build(&idx, &ms);

    // `mzgr` ("ㄇㄟ-ㄍㄨㄢ") in Microsoft Double Pinyin has no exact 2-syllable entry.
    let mzgr = segment_with(&ms, "mzgr");
    assert!(idx.span_body_combos(&mzgr).is_empty());
    let pcombos = idx.span_prefix_combos(&mzgr);
    assert_eq!(pcombos.len(), 1);
    let prefix_hits: Vec<Vec<u32>> = idx.find_prefix_buckets(&pcombos[0]).map(|(k, _)| k.to_vec()).collect();
    assert_eq!(prefix_hits.len(), 1);

    // Trailing exact & prefix combos for Initial ('h') and ZeroStart ('y', 'o').
    let ni = segment_with(&ms, "ni");
    let nih_exact = idx.span_trailing_exact_combos(&ni, 'h', &fkb);
    assert_eq!(nih_exact.len(), 1);
    assert_eq!(idx.find_exact(&nih_exact[0]).len(), 1);
    let nih_pref = idx.span_trailing_prefix_combos(&ni, 'h', &fkb);
    assert_eq!(nih_pref.len(), 1);
    assert_eq!(idx.find_prefix_buckets(&nih_pref[0]).count(), 2);

    let wo = segment_with(&ms, "wo");
    assert_eq!(idx.span_trailing_exact_combos(&wo, 'y', &fkb).len(), 1);
    assert_eq!(idx.span_trailing_exact_combos(&wo, 'o', &fkb).len(), 1);

    let r_nihk = vec!["ㄋㄧˇ".into(), "ㄏㄠˇ".into()];
    let r_nihkma = vec!["ㄋㄧˇ".into(), "ㄏㄠˇ".into(), "ㄇㄚ".into()];
    assert!(idx.reading_matches_segs_and_tail(&r_nihk, &ni, 'h', &fkb));
    assert!(!idx.reading_matches_segs_and_tail(&r_nihkma, &ni, 'h', &fkb));
    assert!(!idx.reading_matches_segs_and_tail(&r_nihk, &ni, 't', &fkb));
    assert!(idx.reading_has_prefix_segs(&r_nihkma, &ni, Some('h'), &fkb));
    assert!(!idx.reading_has_prefix_segs(&r_nihk, &ni, Some('h'), &fkb));
    assert!(idx.reading_has_prefix_segs(&r_nihk, &ni, None, &fkb));
    assert!(idx.reading_has_prefix_segs(&r_nihkma, &ni, None, &fkb));
}

#[test]
fn exact_query_prunes_incompatible_prefixes_before_capping() {
    let ms = ShuangpinScheme::builtin_microsoft();
    // 256 prefixes of `lr`×9 followed by `ni`, plus 1 (the 257th in DFS order) followed by `hk`.
    let mut lines = String::new();
    for mask in 0u16..512 {
        let mut syls = Vec::with_capacity(10);
        for bit in 0..9 {
            syls.push(if (mask >> (8 - bit)) & 1 == 0 { "ㄌㄨㄢ" } else { "ㄌㄩㄢ" });
        }
        if mask < 256 {
            syls.push("ㄋㄧˇ");
            lines.push_str(&format!("{} {} -2.0\n", syls.join("-"), "甲".repeat(10)));
        } else if mask == 256 {
            syls.push("ㄏㄠˇ");
            lines.push_str(&format!("{} {} -1.0\n", syls.join("-"), "標".repeat(10)));
        }
    }
    let lex = Lexicon::parse(&lines).unwrap();
    let idx = TonelessIndex::build(&lex);
    let segs = segment_with(&ms, &"lr".repeat(9).chars().chain("hk".chars()).collect::<String>());
    let combos = idx.span_body_combos(&segs);
    assert_eq!(combos.len(), 1, "257th prefix matching `hk` must not be dropped by step-8 truncation");
    assert_eq!(idx.find_exact(&combos[0]).len(), 1);
}

#[test]
fn fuzzy_query_finds_match_beyond_256_prefixes() {
    let ms = ShuangpinScheme::builtin_microsoft();
    let mut lines = String::from("ㄗㄨㄥ 宗 -1.5\n");
    for mask in 0u16..512 {
        let mut syls = Vec::with_capacity(10);
        for bit in 0..9 {
            syls.push(if (mask >> (8 - bit)) & 1 == 0 { "ㄌㄨㄢ" } else { "ㄌㄩㄢ" });
        }
        if mask < 256 {
            syls.push("ㄋㄧˇ");
            lines.push_str(&format!("{} {} -2.0\n", syls.join("-"), "甲".repeat(10)));
        } else if mask == 256 {
            syls.push("ㄓㄨㄥ");
            lines.push_str(&format!("{} {} -1.0\n", syls.join("-"), "標".repeat(10)));
        }
    }
    let lex = Lexicon::parse(&lines).unwrap();
    let idx = TonelessIndex::build(&lex);
    let zhong = idx.body_id("ㄓㄨㄥ").unwrap();
    let segs = segment_with(&ms, &"lr".repeat(9).chars().chain("zs".chars()).collect::<String>());
    let fcombos = idx.span_fuzzy_indexed(&segs, 1 << 1);
    assert_eq!(fcombos.len(), 1, "257th prefix matching fuzzy last syllable must not be dropped");
    assert_eq!(fcombos[0].last().copied(), Some(zhong));
}

#[test]
fn trailing_queries_find_match_beyond_256_prefixes() {
    let ms = ShuangpinScheme::builtin_microsoft();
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
    let lex = Lexicon::parse(&lines).unwrap();
    let idx = TonelessIndex::build(&lex);
    let fkb = FirstKeyBodies::build(&idx, &ms);
    let hao = idx.body_id("ㄏㄠ").unwrap();
    let segs = segment_with(&ms, &"lr".repeat(9));

    let exact = idx.span_trailing_exact_combos(&segs, 'h', &fkb);
    assert_eq!(exact.len(), 1, "257th prefix matching trailing exact `h` must be found");
    assert_eq!(exact[0].last().copied(), Some(hao));

    let pref = idx.span_trailing_prefix_combos(&segs, 'h', &fkb);
    assert_eq!(pref.len(), 1, "257th prefix matching trailing prefix `h` must be found");
    assert_eq!(pref[0].last().copied(), Some(hao));
}

#[test]
fn toneless_index_handles_65536_readings_in_one_bucket_and_65537_bodies() {
    // #8: 65,535 and 65,536 distinct toned readings mapping to one toneless 7-syllable bucket (`5^7 = 78,125`).
    let tones = ["ㄚ", "ㄚˊ", "ㄚˇ", "ㄚˋ", "ㄚ˙"];
    let mut text_65535 = String::with_capacity(65536 * 32);
    for idx in 0..65_536usize {
        let mut n = idx;
        let mut syls = [""; 7];
        for pos in (0..7).rev() {
            syls[pos] = tones[n % 5];
            n /= 5;
        }
        let row = format!(
            "{}-{}-{}-{}-{}-{}-{} 測試詞語七字組 -1.0\n",
            syls[0], syls[1], syls[2], syls[3], syls[4], syls[5], syls[6]
        );
        if idx < 65_535 {
            text_65535.push_str(&row);
        } else {
            let lex_65535 = Lexicon::parse(&text_65535).unwrap();
            let tl_65535 = TonelessIndex::build(&lex_65535);
            let a = tl_65535.body_id("ㄚ").unwrap();
            assert_eq!(tl_65535.find_exact(&[a; 7]).len(), 65_535);
            text_65535.push_str(&row);
        }
    }
    let lex_65536 = Lexicon::parse(&text_65535).unwrap();
    let tl_65536 = TonelessIndex::build(&lex_65536);
    let a = tl_65536.body_id("ㄚ").unwrap();
    assert_eq!(tl_65536.find_exact(&[a; 7]).len(), 65_536);

    // #7: > 65,536 distinct toneless bodies across base + layer must index without panicking.
    let base = Lexicon::parse("ㄋㄧˇ 你 -1.0\n").unwrap();
    let mut layer_rows = String::with_capacity(65_537 * 16);
    for i in 0..65_537usize {
        layer_rows.push_str(&format!("b{i}\t詞\t-1.0\tlayer\n"));
    }
    layer_rows.push_str("b2000-b0\t詞語\t-1.0\tlayer\n");
    let layered = base.with_layer_parts(&[(&layer_rows, crate::OverlayLayer::Extra)]).unwrap();
    let tl_wide = TonelessIndex::build(&layered);
    assert!(tl_wide.body_id("b65536").is_some());
    let first = tl_wide.body_id("b2000").unwrap();
    let tail = tl_wide.body_id("b0").unwrap();
    let prefix = [first];
    let keys: Vec<_> = tl_wide.find_prefix_buckets(&prefix).map(|(key, _)| key).collect();
    assert_eq!(keys, [prefix.as_slice(), &[first, tail]]);
}
