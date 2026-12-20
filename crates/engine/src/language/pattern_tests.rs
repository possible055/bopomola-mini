use super::pattern::*;
use crate::Lexicon;
use std::path::Path;

fn sample_lex() -> Lexicon {
    Lexicon::parse(concat!(
        "ㄒㄧㄥ-ㄑㄧˊ 星期 -2.0\n",
        "ㄒㄧㄥ-ㄑㄧ 興起 -5.0\n",
        "ㄒㄧㄥˇ-ㄑㄧˇ 醒起 -6.0\n",
        "ㄒㄧˇ-ㄏㄨㄢ 喜歡 -1.5\n",
        "ㄒㄧˇ-ㄏㄨㄢ 喜歡 -4.0\n",
        "ㄒㄧˋ-ㄏㄠˋ 戲號 -3.0\n",
        "ㄒㄧㄥ-ㄏㄨㄛˇ 星火 -2.5\n",
        "ㄕˋ-ㄅㄨˊ-ㄕˋ 是不是 -1.2\n",
        "ㄙ-ㄅㄨˋ-ㄙ 思不思 -3.5\n",
        "ㄕˊ-ㄅㄚ-ㄙㄨㄟˋ 十八歲 -2.2\n",
        "ㄙˋ-ㄅㄞˇ-ㄕˊ 四百十 -2.2\n",
        "ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ 六字詞語測試 -1.8\n",
        "ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ 七字詞語超長測 -0.5\n",
        "a 甲 -0.1\n",
        "ˊ 乙 -0.2\n",
        "ㄒㄧ-a 丙丁 -0.3\n",
    ))
    .unwrap()
}

fn reading_syls(lex: &Lexicon, r: usize) -> Vec<String> {
    let names = lex.syl_names();
    lex.key_of(r).iter().map(|id| names[id as usize].clone()).collect()
}

fn reading_top_word(lex: &Lexicon, r: usize) -> String {
    let syls = reading_syls(lex, r);
    lex.words_of(&syls)[0].0.to_string()
}

#[test]
fn toneless_strips_one_mark() {
    assert_eq!(toneless("ㄒㄧㄥ"), "ㄒㄧㄥ");
    assert_eq!(toneless("ㄑㄧˊ"), "ㄑㄧ");
    assert_eq!(toneless("ㄉㄜ˙"), "ㄉㄜ");
}

#[test]
fn has_toneless_checks_bopomofo_syllables() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    assert!(idx.has_toneless("ㄒㄧㄥ"));
    assert!(idx.has_toneless("ㄑㄧ"));
    assert!(idx.has_toneless("ㄒㄧ"));
    assert!(idx.has_toneless("ㄏㄨㄢ"));
    assert!(idx.has_toneless("ㄅㄚ"));
    // Toned form is not a toneless key; unknown syllables and non-Bopomofo keys are absent.
    assert!(!idx.has_toneless("ㄑㄧˊ"));
    assert!(!idx.has_toneless("ㄅㄩ"));
    assert!(!idx.has_toneless(""));
    assert!(!idx.has_toneless("a"));
    assert!(!idx.has_toneless("ˊ"));
}

#[test]
fn matching_all_full_units() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    let res = idx.matching(&lex, &[Unit::Full("ㄒㄧㄥ".into()), Unit::Full("ㄑㄧ".into())], 10);
    let words: Vec<String> = res.iter().map(|&r| reading_top_word(&lex, r)).collect();
    assert_eq!(words, ["星期", "興起", "醒起"]);
    // A Full unit matches only the exact toneless syllable, not another syllable with the same initial.
    let res2 = idx.matching(&lex, &[Unit::Full("ㄒㄧ".into()), Unit::Full("ㄏㄨㄢ".into())], 10);
    let words2: Vec<String> = res2.iter().map(|&r| reading_top_word(&lex, r)).collect();
    assert_eq!(words2, ["喜歡"]);
}

#[test]
fn matching_abbr_units_including_two_symbol_sets() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    let units = [Unit::Abbr(vec!['ㄙ', 'ㄕ']), Unit::Abbr(vec!['ㄅ']), Unit::Abbr(vec!['ㄙ', 'ㄕ'])];
    let res = idx.matching(&lex, &units, 10);
    let words: Vec<String> = res.iter().map(|&r| reading_top_word(&lex, r)).collect();
    // Best-score-first across all four keys: -1.2 (是不是), -2.2 (四百十, 十八歲), -3.5 (思不思).
    assert_eq!(words[0], "是不是");
    assert_eq!(words[3], "思不思");
    assert_eq!(words.len(), 4);
    assert!(words.contains(&"四百十".to_string()) && words.contains(&"十八歲".to_string()));
    // Duplicate symbols inside an Abbr set do not produce duplicate readings.
    let dedup = idx.matching(&lex, &[Unit::Abbr(vec!['ㄕ', 'ㄕ']), Unit::Abbr(vec!['ㄅ']), Unit::Abbr(vec!['ㄕ'])], 10);
    let dedup_words: Vec<String> = dedup.iter().map(|&r| reading_top_word(&lex, r)).collect();
    assert_eq!(dedup_words, ["是不是"]);
    // Empty Abbr set matches nothing.
    assert!(idx.matching(&lex, &[Unit::Abbr(vec![])], 10).is_empty());
}

#[test]
fn matching_mixed_full_and_abbr() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    let res = idx.matching(&lex, &[Unit::Full("ㄒㄧ".into()), Unit::Abbr(vec!['ㄏ'])], 10);
    let words: Vec<String> = res.iter().map(|&r| reading_top_word(&lex, r)).collect();
    // 喜歡 (-1.5) and 戲號 (-3.0) match; 星火 (ㄒㄧㄥ-ㄏㄨㄛˇ, -2.5) is filtered out by Full("ㄒㄧ").
    assert_eq!(words, ["喜歡", "戲號"]);
}

#[test]
fn matching_best_score_order_and_ties() {
    let lex = Lexicon::parse(concat!(
        "ㄅㄚ-ㄅㄚ 甲乙 -2.0\n",
        "ㄅㄚ-ㄅㄚ 丙丁 -1.0\n",
        "ㄅㄚˊ-ㄅㄚˊ 戊己 -1.0\n",
        "ㄅㄚˇ-ㄅㄚˇ 庚辛 -3.0\n",
        "ㄅㄚˋ-ㄅㄚˋ 壬癸 -0.5\n",
    ))
    .unwrap();
    let idx = PatternIndex::new(&lex);
    let res = idx.matching(&lex, &[Unit::Full("ㄅㄚ".into()), Unit::Full("ㄅㄚ".into())], 10);
    assert_eq!(res.len(), 4);
    // Scores: -0.5 (ㄅㄚˋ-ㄅㄚˋ), -1.0 (ㄅㄚ-ㄅㄚ and ㄅㄚˊ-ㄅㄚˊ, tied -> reading index order), -3.0 (ㄅㄚˇ-ㄅㄚˇ).
    assert_eq!(reading_top_word(&lex, res[0]), "壬癸");
    assert!(res[1] < res[2], "ties within a key keep reading order: {res:?}");
    assert_eq!(reading_top_word(&lex, res[3]), "庚辛");
}

#[test]
fn matching_respects_cap() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    let full_units = [Unit::Full("ㄒㄧㄥ".into()), Unit::Full("ㄑㄧ".into())];
    assert!(idx.matching(&lex, &full_units, 0).is_empty());
    let top1 = idx.matching(&lex, &full_units, 1);
    assert_eq!(top1.iter().map(|&r| reading_top_word(&lex, r)).collect::<Vec<_>>(), ["星期"]);
    let top2 = idx.matching(&lex, &full_units, 2);
    assert_eq!(top2.iter().map(|&r| reading_top_word(&lex, r)).collect::<Vec<_>>(), ["星期", "興起"]);

    // Cap across multiple cartesian keys keeps the global top `cap`.
    let abbr_units = [Unit::Abbr(vec!['ㄙ', 'ㄕ']), Unit::Abbr(vec!['ㄅ']), Unit::Abbr(vec!['ㄙ', 'ㄕ'])];
    let abbr_top2 = idx.matching(&lex, &abbr_units, 2);
    assert_eq!(abbr_top2.len(), 2);
    assert_eq!(reading_top_word(&lex, abbr_top2[0]), "是不是");
    assert!(["四百十", "十八歲"].contains(&reading_top_word(&lex, abbr_top2[1]).as_str()));
}

#[test]
fn matching_empty_unknown_full_and_overlong() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    // Empty units.
    assert!(idx.matching(&lex, &[], 10).is_empty());
    // Full unit that is no known toneless syllable.
    assert!(idx.matching(&lex, &[Unit::Full("ㄅㄩ".into())], 10).is_empty());
    assert!(idx.matching(&lex, &[Unit::Full("ㄒㄧㄥ".into()), Unit::Full("ㄅㄩ".into())], 10).is_empty());
    // Length == MAX_PATTERN_LEN (6) is indexed and found.
    let six: Vec<Unit> = (0..MAX_PATTERN_LEN).map(|_| Unit::Full("ㄅㄚ".into())).collect();
    let res6 = idx.matching(&lex, &six, 10);
    assert_eq!(res6.iter().map(|&r| reading_top_word(&lex, r)).collect::<Vec<_>>(), ["六字詞語測試"]);
    // Length > MAX_PATTERN_LEN (7) is not indexed and returns empty.
    assert!(idx.toneless_keys.iter().all(|k| (k.len as usize) <= MAX_PATTERN_LEN));
    let seven: Vec<Unit> = (0..=MAX_PATTERN_LEN).map(|_| Unit::Full("ㄅㄚ".into())).collect();
    assert!(idx.matching(&lex, &seven, 10).is_empty());
    // Readings containing non-Bopomofo syllables are skipped.
    assert!(idx.matching(&lex, &[Unit::Full("ㄒㄧ".into()), Unit::Abbr(vec!['a'])], 10).is_empty());
}

#[test]
fn matching_any_of_applies_member_penalties() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    let any = |m: &[(&str, f64)]| Unit::AnyOf(m.iter().map(|(t, p)| (t.to_string(), *p)).collect());
    // ㄒㄧ exact, ㄒㄧㄥ as a typo alternative: 喜歡 (-1.5, pen 0) before 星火 (-2.5, pen 1) is out (ㄏㄨㄛ is not ㄏㄨㄢ).
    let units = [any(&[("ㄒㄧ", 0.0), ("ㄒㄧㄥ", 1.0)]), Unit::Abbr(vec!['ㄏ'])];
    let res = idx.matching_scored(&lex, &units, 10);
    let got: Vec<(String, f64)> = res.iter().map(|&(r, p)| (reading_top_word(&lex, r), p)).collect();
    // Adjusted: 喜歡 -1.5, 戲號 -3.0, 星火 -2.5 - 1.0 = -3.5.
    assert_eq!(got, [("喜歡".to_string(), 0.0), ("戲號".to_string(), 0.0), ("星火".to_string(), 1.0)]);
    // Every reading of ㄒㄧㄥ takes the member's penalty; the order among them is unchanged.
    let units = [any(&[("ㄒㄧ", 0.0), ("ㄒㄧㄥ", 3.0)]), any(&[("ㄑㄧ", 0.0)])];
    let words: Vec<String> = idx.matching(&lex, &units, 10).iter().map(|&r| reading_top_word(&lex, r)).collect();
    assert_eq!(words, ["星期", "興起", "醒起"]);
    let res = idx.matching_scored(&lex, &units, 10);
    assert!(res.iter().all(|&(_, p)| p == 3.0));
    // Unknown members are ignored; a set with no known member matches nothing; a repeated member keeps its smallest penalty.
    assert!(idx.matching(&lex, &[any(&[("ㄅㄩ", 0.0)])], 10).is_empty());
    assert!(idx.matching(&lex, &[any(&[])], 10).is_empty());
    let units = [any(&[("ㄅㄩ", 0.0), ("ㄒㄧㄥ", 2.0), ("ㄒㄧㄥ", 0.5)]), Unit::Full("ㄑㄧ".into())];
    let res = idx.matching_scored(&lex, &units, 10);
    assert_eq!(res.len(), 3);
    assert!(res.iter().all(|&(_, p)| p == 0.5));
}

#[test]
fn matching_any_of_across_first_symbols_and_cap() {
    let lex = sample_lex();
    let idx = PatternIndex::new(&lex);
    // ㄙ and ㄕ members (a z/zh-style typo set) reach both buckets; the penalty decides the order.
    let s_or_sh = Unit::AnyOf(vec![("ㄙ".into(), 0.0), ("ㄕ".into(), 1.0)]);
    let units = [s_or_sh.clone(), Unit::Abbr(vec!['ㄅ']), s_or_sh];
    let res = idx.matching_scored(&lex, &units, 10);
    let got: Vec<(String, f64)> = res.iter().map(|&(r, p)| (reading_top_word(&lex, r), p)).collect();
    // 是不是 -1.2 - 2 = -3.2, 思不思 -3.5, 十八歲 does not match (ㄙㄨㄟ is not ㄙ), 四百十 -2.2 - 1 = -3.2.
    assert_eq!(got.len(), 3);
    assert_eq!(got[2], ("思不思".to_string(), 0.0));
    assert!(got[..2].contains(&("是不是".to_string(), 2.0)) && got[..2].contains(&("四百十".to_string(), 1.0)));
    let top1 = idx.matching_scored(&lex, &units, 1);
    assert_eq!(top1.len(), 1);
    // The key product is capped.
    let wide = Unit::AnyOf(vec![("ㄅㄚ".into(), 0.0), ("ㄒㄧ".into(), 0.1), ("ㄕ".into(), 0.1)]);
    let many: Vec<Unit> = (0..MAX_PATTERN_LEN).map(|_| wide.clone()).collect();
    let res = idx.matching(&lex, &many, 10);
    // 3^6 = 729 keys > MAX_KEYS, but the all-first-member key (ㄅ x 6) is visited first.
    assert_eq!(res.iter().map(|&r| reading_top_word(&lex, r)).collect::<Vec<_>>(), ["六字詞語測試"]);
}

#[test]
fn real_lexicon_xingqi_and_shibushi() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon");
    if !dir.join("mcbpmf-data.txt").exists() && !dir.join("lexicon-core.sjlx").exists() {
        return;
    }
    let lex = crate::engine::load_lexicon(&dir).expect("load real lexicon");
    let idx = PatternIndex::new(&lex);
    let reading_has_word = |r: usize, want: &str| -> bool {
        let names = lex.syl_names();
        let syls: Vec<String> = lex.key_of(r).iter().map(|id| names[id as usize].clone()).collect();
        lex.words_of(&syls).iter().any(|(w, _)| *w == want)
    };

    let xq = idx.matching(&lex, &[Unit::Full("ㄒㄧㄥ".into()), Unit::Full("ㄑㄧ".into())], 32);
    assert!(xq.iter().any(|&r| reading_has_word(r, "星期")), "星期 not found in {xq:?}");

    let sbs =
        idx.matching(&lex, &[Unit::Abbr(vec!['ㄕ', 'ㄙ']), Unit::Abbr(vec!['ㄅ']), Unit::Abbr(vec!['ㄕ', 'ㄙ'])], 128);
    assert!(sbs.iter().any(|&r| reading_has_word(r, "是不是")), "是不是 not found in {sbs:?}");
}

#[test]
fn sym_id_handles_standalone_tones_without_underflow_and_unit_debug_redacts() {
    for tone in TONE_MARKS {
        assert_eq!(sym_id(tone), None, "tone {tone} must not underflow");
    }
    assert_eq!(sym_id('ㄅ'), Some(0));
    assert_eq!(sym_id('ㄩ'), Some(36));
    assert_eq!(sym_id('a'), None);
    let lex = Lexicon::parse("ˇ 聲調 -1.0\nˊ 二聲 -1.0\nㄅㄚ 八 -1.0\n").unwrap();
    let idx = PatternIndex::new(&lex);
    assert!(idx.has_toneless("ㄅㄚ"));
    assert!(!idx.has_toneless("ˇ"));
    // Unit::Debug never leaks readings.
    let full = format!("{:?}", Unit::Full("ㄒㄧㄥ".into()));
    let abbr = format!("{:?}", Unit::Abbr(vec!['ㄙ', 'ㄕ']));
    let any = format!("{:?}", Unit::AnyOf(vec![("ㄇㄧㄣ".into(), 0.0), ("ㄇㄧㄥ".into(), 1.5)]));
    assert!(!full.contains("ㄒㄧㄥ"), "Unit::Full leaked reading: {full}");
    assert!(!abbr.contains('ㄙ') && !abbr.contains('ㄕ'), "Unit::Abbr leaked symbol: {abbr}");
    assert!(!any.contains("ㄇㄧㄣ") && !any.contains("ㄇㄧㄥ"), "Unit::AnyOf leaked reading: {any}");
}

#[test]
fn pattern_index_rejects_mismatched_lexicon() {
    let lex_a = Lexicon::parse("ㄋㄧˇ 你 -1.0\n").unwrap();
    let lex_b = Lexicon::parse("ㄏㄠˇ 好 -1.0\n").unwrap();
    let idx_a = PatternIndex::new(&lex_a);
    assert_eq!(idx_a.matching(&lex_a, &[Unit::Full("ㄋㄧ".into())], 10).len(), 1);
    assert!(idx_a.matching(&lex_b, &[Unit::Full("ㄋㄧ".into())], 10).is_empty());
    assert!(idx_a.matching_scored(&lex_b, &[Unit::Full("ㄋㄧ".into())], 10).is_empty());
}

#[test]
fn exact_and_abbr_keys_precede_tolerant_under_max_keys_cap() {
    // Reproduces s'si'si'si'si'e where total cartesian product is 2 * 2^4 * 5 = 160 > MAX_KEYS (64):
    // the exact key [ㄕ, ㄙ, ㄙ, ㄙ, ㄙ, ㄜ] must be visited before tolerant alternatives consume the 64-key budget.
    let lex = Lexicon::parse(concat!(
        "ㄕˋ-ㄙ-ㄙ-ㄙ-ㄙ-ㄜˋ 目標六字測試 -1.0\n",
        "ㄙ-ㄙ-ㄙ-ㄙ-ㄙ-ㄜ 另一六字測試 -2.0\n",
        "ㄕ 師 -1.0\n",
        "ㄙ 斯 -1.0\n",
        "ㄜ 額 -1.0\n",
        "ㄅㄚ 八 -1.0\n",
        "ㄆㄚ 趴 -1.0\n",
        "ㄇㄚ 媽 -1.0\n",
        "ㄈㄚ 發 -1.0\n",
    ))
    .unwrap();
    let idx = PatternIndex::new(&lex);
    let mid = Unit::AnyOf(vec![("ㄙ".into(), 0.0), ("ㄕ".into(), 2.75)]);
    let tail = Unit::AnyOf(vec![
        ("ㄜ".into(), 0.0),
        ("ㄅㄚ".into(), 2.5),
        ("ㄆㄚ".into(), 2.5),
        ("ㄇㄚ".into(), 2.5),
        ("ㄈㄚ".into(), 2.5),
    ]);
    let units = [Unit::Abbr(vec!['ㄙ', 'ㄕ']), mid.clone(), mid.clone(), mid.clone(), mid, tail];
    let keys = idx.pattern_keys(&units);
    assert_eq!(keys.len(), MAX_KEYS);
    assert!(
        keys.contains(&vec!['ㄕ', 'ㄙ', 'ㄙ', 'ㄙ', 'ㄙ', 'ㄜ']),
        "exact abbr+primary key missing from pattern_keys"
    );
    let hits = idx.matching_scored(&lex, &units, 10);
    let words: Vec<String> = hits.iter().map(|&(r, _)| reading_top_word(&lex, r)).collect();
    assert!(words.contains(&"目標六字測試".to_string()), "exact match dropped by MAX_KEYS cap: {words:?}");
}
