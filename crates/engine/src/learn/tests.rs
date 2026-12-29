use super::*;

/// docs/spec/learning.md §4.3, §5.4: a record under an `EN_PREFIX` key is one teach of weight 1 and never a key of the global level: with it and one
/// ordinary key there is no global record (two ordinary keys make one); no lookup from another context returns it, and pruning keeps it.
#[test]
fn an_en_record_is_no_context_of_the_global_level() {
    let reading = vec!["ㄕㄨ".to_string()];
    let mut l = Learner::default();
    let r = l.teach_en("^en:k", &reading, "K書", 100);
    assert!(r.context == "^en:k" && r.weight == 1.0 && l.records().len() == 1);
    assert_eq!(l.en_weight("^en:k", &reading, "K書", 100), 1.0);
    assert_eq!(l.en_weight("^en:k", &reading, "K書", 100 + 28), 0.0, "below ACTIVE after two half-lives");
    l.teach("去唱", &reading, "K書", "", 100);
    assert!(l.records().iter().all(|r| r.context != GLOBAL), "one ordinary key and the en key: not global");
    for key in ["去唱", "唱", "^>$", "^>ㄕㄨ", "k", "^en:ok"] {
        let (_, hits) = l.lookup(key, &reading, 100);
        assert!(key == "去唱" || key == "唱" || hits.is_empty(), "{key}");
    }
    l.teach("要去", &reading, "K書", "", 100);
    assert_eq!(l.records().iter().filter(|r| r.context == GLOBAL).count(), 1, "control: two ordinary keys globalize");
    l.prune(100);
    assert_eq!(l.records().iter().filter(|r| r.context.starts_with(EN_PREFIX)).count(), 1);
    assert_eq!(l.en_weight("^en:k", &reading, "K書", 100), 1.0);
}

/// docs/spec/learning.md §7.1: the mid key holds two syllable readings; none when one is missing or is English, a space unit, digits or
/// punctuation (any `_punct_` reading), `$` or empty. `is_mid_key` accepts exactly what `mid_key` makes, and `single_key_ok` takes it next to the coarse and
/// the fine key but not the shapes between.
#[test]
fn the_mid_key_is_two_syllables_and_nothing_else() {
    let mk = mid_key(Some("ㄐㄧㄢˋ"), Some("ㄧˋ")).unwrap();
    assert_eq!(mk, format!("^>ㄐㄧㄢˋ{FINE_SEP}ㄧˋ"), "the mid key text");
    assert!(is_mid_key(&mk) && !is_fine_key(&mk) && single_key_ok(&mk));
    assert_eq!(mid_key(None, Some("ㄧˋ")), None);
    assert_eq!(mid_key(Some("ㄐㄧㄢˋ"), None), None, "the composition ends after one syllable");
    for bad in ["_punct_rust", "_punct_7", "_punct_ ", "_punct_，", "$", "", "ㄧ\u{7}"] {
        assert_eq!(mid_key(Some(bad), Some("ㄧˋ")), None, "{bad:?} first");
        assert_eq!(mid_key(Some("ㄧˋ"), Some(bad)), None, "{bad:?} second");
    }
    for not in [
        "^>ㄐㄧㄢˋ",
        "^>",
        "^>ㄐㄧㄢˋ\u{1f}",
        "^>\u{1f}ㄧˋ",
        "ㄐㄧㄢˋ\u{1f}ㄧˋ",
        "^>ㄐㄧㄢˋ\u{1f}$",
        "^>ㄐㄧㄢˋ\u{1f}_punct_en",
    ] {
        assert!(!is_mid_key(not) && (not == "^>ㄐㄧㄢˋ" || !single_key_ok(not)), "{not:?}");
    }
    assert!(
        single_key_ok("^>ㄐㄧㄢˋ")
            && !single_key_ok("^>$")
            && !single_key_ok("^>_punct_en")
            && !single_key_ok("^>_punct_num")
            && single_key_ok("他們")
    );
}

/// docs/spec/learning.md §7.1: the fine key holds three syllable readings, or two and `$` when the composition ends (`c` is `None`); none when `a` or `b` is missing, or
/// any syllable that is there is English, a space unit, digits, punctuation, `$` or empty. `is_fine_key` accepts exactly what `fine_key` makes.
#[test]
fn the_fine_key_is_three_syllables_or_two_and_the_end() {
    let (a, b, c) = (Some("ㄐㄧㄢˋ"), Some("ㄧˋ"), Some("ㄏㄨㄟˋ"));
    let fk = fine_key(a, b, c).unwrap();
    assert_eq!(fk, format!("^>ㄐㄧㄢˋ{FINE_SEP}ㄧˋ{FINE_SEP}ㄏㄨㄟˋ"));
    assert!(is_fine_key(&fk) && !is_mid_key(&fk) && single_key_ok(&fk));
    let end = fine_key(a, b, None).unwrap();
    assert_eq!(end, format!("^>ㄐㄧㄢˋ{FINE_SEP}ㄧˋ{FINE_SEP}$"));
    assert!(is_fine_key(&end) && single_key_ok(&end));
    assert_eq!(fine_key(None, b, c), None);
    assert_eq!(fine_key(a, None, c), None, "the composition ends after one syllable");
    assert_eq!(fine_key(a, None, None), None);
    for bad in ["_punct_rust", "_punct_7", "_punct_ ", "_punct_，", "$", "", "ㄧ\u{7}"] {
        assert_eq!(fine_key(Some(bad), b, c), None, "{bad:?} first");
        assert_eq!(fine_key(a, Some(bad), c), None, "{bad:?} second");
        assert_eq!(fine_key(a, b, Some(bad)), None, "{bad:?} third");
    }
    for not in [
        "^>ㄐㄧㄢˋ\u{1f}ㄧˋ\u{1f}",
        "^>ㄐㄧㄢˋ\u{1f}ㄧˋ\u{1f}_punct_en",
        "^>ㄐㄧㄢˋ\u{1f}ㄧˋ\u{1f}$\u{1f}ㄍㄜˋ",
        "^>ㄐㄧㄢˋ\u{1f}ㄧˋ\u{1f}ㄍㄜˋ\u{1f}ㄍㄜˋ",
        "^>ㄐㄧㄢˋ\u{1f}$\u{1f}ㄍㄜˋ",
        "^>\u{1f}ㄧˋ\u{1f}ㄍㄜˋ",
        "^>ㄐㄧㄢˋ\u{1f}ㄧˋ\u{1f}ㄍ\u{7}",
        "ㄐㄧㄢˋ\u{1f}ㄧˋ\u{1f}ㄍㄜˋ",
        "^>$\u{1f}ㄧˋ\u{1f}ㄍㄜˋ",
    ] {
        assert!(!is_fine_key(not) && !single_key_ok(not), "{not:?}");
    }
}

/// docs/spec/learning.md §7.1: a sentence-start single character taught is a coarse record and (with the syllables) a mid and a fine one; `teach` on the mid and the fine key keeps
/// and halves like the coarse key, never globalizes.
#[test]
fn teach_takes_the_mid_and_fine_keys_for_a_single_character() {
    let zai = vec!["ㄗㄞˋ".to_string()];
    let (mk, fk) =
        (mid_key(Some("ㄐㄧㄚ"), Some("ㄧˋ")).unwrap(), fine_key(Some("ㄐㄧㄚ"), Some("ㄧˋ"), None).unwrap());
    let mut l = Learner::default();
    for k in [&mk, &fk] {
        assert_eq!(l.teach(k, &zai, "再", "在", 20_000).len(), 1);
    }
    assert_eq!(l.teach("^>ㄐㄧㄚ", &zai, "再", "在", 20_000).len(), 1);
    assert_eq!(l.records().len(), 3);
    for k in [&mk, &fk] {
        let (lv, hits) = l.lookup(k, &zai, 20_000);
        assert!(lv == Level::Exact && hits == [("再", 1.0)]);
        assert!(l.teach(k, &zai, "在", "再", 20_000).len() == 2, "the displaced 再 is halved under the key");
        assert_eq!(l.lookup(k, &zai, 20_000).1, [("在", 1.0), ("再", 0.5)], "再 at 0.5 is still active");
    }
    l.forget(&zai, "再");
    assert!(l.records().iter().all(|r| r.word != "再"), "forget removes all three keys");
    assert!(l.teach("^>ㄐㄧㄚ\u{1f}", &zai, "再", "在", 20_000).is_empty(), "a malformed mid key is not taught");
    assert!(
        l.teach("^>ㄐㄧㄚ\u{1f}ㄧˋ\u{1f}", &zai, "再", "在", 20_000).is_empty(),
        "a malformed fine key is not taught"
    );
}

#[test]
fn context_key_is_the_han_tail() {
    assert_eq!(context_key("管把"), "管把");
    assert_eq!(context_key("我們今天"), "今天");
    assert_eq!(context_key("他"), "他");
    assert_eq!(context_key(""), SENTINEL);
    assert_eq!(context_key("ab\t中"), "中");
    assert_eq!(context_key("x\r國"), "國");
    assert_eq!(context_key("「中」"), SENTINEL);
    assert_eq!(context_key("好😀"), SENTINEL);
    assert_eq!(context_key("吃飯了。"), SENTINEL);
    assert_ne!(SENTINEL, GLOBAL);
}

fn rd(s: &str) -> Vec<String> {
    s.split(' ').map(String::from).collect()
}

/// docs/spec/learning.md §8.3: a "#" record answers no S4 lookup level (exact, last character, global) for any context key
/// decoding can ask with (`context_key` never returns "#").
#[test]
fn new_words_never_answer_a_context_lookup() {
    let mut l = Learner::default();
    let r = rd("ㄅㄢˇ ㄎㄨㄥˋ");
    l.learn_new(&r, "版控", 20_000);
    for ctx in ["要進", "進", SENTINEL, GLOBAL, "加入"] {
        assert!(l.lookup(ctx, &r, 20_000).1.is_empty(), "{ctx}");
    }
    assert_eq!(l.new_words(&r, 20_000), vec![("版控", 1.0)]);
}

/// docs/spec/learning.md §8.3: S4's globalization counts full contexts; "#" is never one, so one S4 teach next to a new-word
/// record of the same (reading, word) makes no global record.
#[test]
fn globalization_does_not_count_the_new_word_record() {
    let mut l = Learner::default();
    let r = rd("ㄅㄢˇ ㄎㄨㄥˋ");
    l.learn_new(&r, "版控", 20_000);
    l.teach("要進", &r, "版控", "板控", 20_000);
    assert!(!l.records().iter().any(|x| x.context == GLOBAL), "a global record from one context");
    l.teach("加入", &r, "版控", "板控", 20_000);
    assert!(l.records().iter().any(|x| x.context == GLOBAL), "two real contexts still globalize");
}

/// docs/spec/learning.md §8.4 threshold, docs/spec/learning.md §8.5 once a day and halving.
#[test]
fn new_word_weights() {
    let mut l = Learner::default();
    let r = rd("ㄅㄢˇ ㄎㄨㄥˋ");
    assert!(l.use_new(&r, "版控", 20_000).is_none(), "a use never creates a record");
    l.learn_new(&r, "版控", 20_000);
    assert_eq!(l.new_word_day(&r, "版控"), Some(20_000));
    let u = l.use_new(&r, "版控", 20_014).unwrap();
    assert_eq!((u.weight, u.day), (1.5, 20_014), "decayed 14 days, plus one");
    let h = l.halve_new(&r, "版控", 20_014).unwrap();
    assert_eq!(h.weight, 0.75);
    l.halve_new(&r, "版控", 20_014);
    assert!(l.new_words(&r, 20_014).is_empty(), "under ACTIVE: not enumerated");
    assert_eq!(l.new_words_all(&r, 20_014), vec!["版控"], "still listed for the window");
    assert!(l.new_word_weight(&r, "版控", 20_014).is_some());
    assert_eq!(newword_score(0.0), NEWWORD_S_MIN);
    assert!(newword_score(1e9) < NEWWORD_S_MAX && newword_score(1.0) == (NEWWORD_S_MIN + NEWWORD_S_MAX) / 2.0);
    l.forget(&r, "版控");
    assert!(!l.has_new_words());
}

/// docs/spec/learning.md §8.3: learning a new word past NEWWORD_CAP drops the lowest new word from memory at
/// once (appends between full rewrites never call `prune`); S4 records are not counted or touched.
#[test]
fn learning_past_the_cap_trims_new_words_in_memory() {
    let mut recs: Vec<Record> = (0..NEWWORD_CAP)
        .map(|i| Record {
            context: NEWWORD.into(),
            reading: rd("ㄅㄢˇ ㄎㄨㄥˋ"),
            word: format!("版{}", char::from_u32(0x4e00 + i as u32).unwrap()),
            weight: 2.0,
            day: 20_000,
        })
        .collect();
    recs[7].weight = 0.6;
    let low = recs[7].word.clone();
    recs.push(Record {
        context: "要進".into(), reading: rd("ㄅㄢˇ"), word: "版".into(), weight: 0.2, day: 20_000
    });
    let mut l = Learner::from_records(recs);
    l.learn_new(&rd("ㄆㄞˋ ㄍㄨㄥ"), "派工", 20_000);
    let new: Vec<&Record> = l.records().iter().filter(|r| r.context == NEWWORD).collect();
    assert_eq!(new.len(), NEWWORD_CAP);
    assert!(!new.iter().any(|r| r.word == low), "the lowest new word went");
    assert!(new.iter().any(|r| r.word == "派工"));
    assert_eq!(l.records().len(), NEWWORD_CAP + 1, "the S4 record stays");
    assert!(l.has_new_words());
    assert_eq!(l.new_words(&rd("ㄆㄞˋ ㄍㄨㄥ"), 20_000), vec![("派工", 1.0)], "index rebuilt");
}

/// The Windows `local_day` conversion, checked on every platform: epoch, leap day, a century non-leap year, the 2000 leap year.
#[test]
fn days_from_civil_known_dates() {
    assert_eq!(days_from_civil(1970, 1, 1), 0);
    assert_eq!(days_from_civil(1969, 12, 31), -1);
    assert_eq!(days_from_civil(2000, 2, 29), 11_016);
    assert_eq!(days_from_civil(2000, 3, 1), 11_017);
    assert_eq!(days_from_civil(2100, 3, 1) - days_from_civil(2100, 2, 28), 1);
    assert_eq!(days_from_civil(2026, 11, 6), 20_763);
    assert_eq!(days_from_civil(9999, 12, 31), 2_932_896);
}

#[test]
fn matching_readings_tracks_add_forget_and_clear() {
    use crate::pattern::Unit;
    let mut l = Learner::default();
    let r1 = rd("ㄕˋ ㄧㄢˊ");
    let r2 = rd("ㄕˊ ㄧㄢˋ");
    l.teach("^>$", &r1, "誓言", "", 20_000);
    l.teach("^>$", &r2, "實驗", "", 20_000);
    let keys = vec![vec!['ㄕ', 'ㄧ']];
    let units = [Unit::Full("ㄕ".into()), Unit::Full("ㄧㄢ".into())];
    let got = l.matching_readings(&keys, &units);
    assert_eq!(got.len(), 2);
    // AnyOf typo penalty is summed per matching syllable.
    let typo = [Unit::AnyOf(vec![("ㄙ".into(), 0.0), ("ㄕ".into(), 2.75)]), Unit::Full("ㄧㄢ".into())];
    let got_typo = l.matching_readings(&keys, &typo);
    assert!(got_typo.iter().all(|(_, p)| (*p - 2.75).abs() < 1e-9));
    // Forgetting one reading leaves the other; forgetting both empties by_first.
    l.forget(&r1, "誓言");
    assert_eq!(l.matching_readings(&keys, &units).len(), 1);
    l.forget(&r2, "實驗");
    assert!(l.matching_readings(&keys, &units).is_empty());
    assert!(l.by_first.is_empty());
    l.teach("^>$", &r1, "誓言", "", 20_000);
    l.clear();
    assert!(l.by_first.is_empty());
}

#[test]
fn reading_index_preserves_syllable_boundaries() {
    use crate::pattern::Unit;
    // A single-syllable field containing a literal space must never collide with a two-syllable reading.
    let single_with_space = Record {
        context: "^>$".into(),
        reading: vec!["ㄋㄧˇ ㄏㄠˇ".into()],
        word: "甲乙".into(),
        weight: 2.0,
        day: 20_000,
    };
    let two_syl = Record {
        context: "^>$".into(),
        reading: vec!["ㄋㄧˇ".into(), "ㄏㄠˇ".into()],
        word: "你好".into(),
        weight: 2.0,
        day: 20_000,
    };
    for records in [vec![single_with_space.clone(), two_syl.clone()], vec![two_syl, single_with_space]] {
        let l = Learner::from_records(records);
        let got = l.matching_readings(&[vec!['ㄋ', 'ㄏ']], &[Unit::Full("ㄋㄧ".into()), Unit::Full("ㄏㄠ".into())]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, vec!["ㄋㄧˇ", "ㄏㄠˇ"]);
        assert_eq!(l.words_of(&["ㄋㄧˇ".into(), "ㄏㄠˇ".into()]), vec!["你好"]);
        assert_eq!(l.words_of(&["ㄋㄧˇ ㄏㄠˇ".into()]), vec!["甲乙"]);
    }
}

#[test]
fn gen_increments_on_halve_new_and_ignores_miss() {
    let mut l = Learner::default();
    let r = vec!["ㄋㄧˇ".to_string(), "ㄏㄠˋ".to_string()];
    let g0 = l.generation();
    assert!(l.halve_new(&r, "你號", 20_000).is_none());
    assert_eq!(l.generation(), g0);
    l.learn_new(&r, "你號", 20_000);
    let g1 = l.generation();
    assert_ne!(g1, g0);
    assert!(l.halve_new(&r, "你號", 20_000).is_some());
    let g2 = l.generation();
    assert_ne!(g2, g1);
}

#[test]
fn bulk_prune_keeps_the_same_record_and_lookup_order_as_single_removals() {
    let records: Vec<_> = (0..120)
        .map(|i| Record {
            context: [NEWWORD, "^>$", "這個", "那個", "今天"][i % 5].into(),
            reading: rd(["ㄋㄧˇ", "ㄋㄧˊ", "ㄋㄧˋ", "ㄊㄚ", "ㄏㄠˇ", "ㄅㄚ"][i % 6]),
            word: i.to_string(),
            weight: 1.0,
            day: if i % 3 == 1 { 1000 } else { 1 },
        })
        .collect();
    let mut single = Learner::from_records(records.clone());
    let mut bulk = Learner::from_records(records);
    for i in (0..120).rev().filter(|i| i % 3 != 1) {
        single.remove_at(vec![i]);
    }
    bulk.prune(1000);
    assert!(bulk.records == single.records);
    assert!(bulk.index == single.index && bulk.by_first == single.by_first);
    assert!(bulk.sentence_end == single.sentence_end && bulk.by_last_han == single.by_last_han);
    assert_eq!(bulk.new_count, single.new_count);
}

#[test]
fn context_records_stays_consistent_across_teach_forget_prune_and_clear() {
    let mut l = Learner::default();
    l.teach("^>$", &rd("ㄐㄧㄣ ㄊㄧㄢ ㄊㄧㄢ ㄑㄧˋ"), "今天天氣", "", 100);
    l.teach("^>ㄏㄠˇ", &rd("ㄋㄧˇ"), "你", "擬", 100);
    l.teach("我是", &rd("ㄏㄞˊ"), "還", "好", 100);
    l.teach("一個", &rd("ㄏㄠˇ"), "好", "號", 100);
    l.teach("那個", &rd("ㄐㄧㄣ ㄊㄧㄢ"), "今天", "", 100);
    l.learn_new(&rd("ㄅㄢˇ ㄎㄨㄥ"), "板空", 100);
    // Trailing fresher records sit at the end so forgetting/pruning earlier entries exercises `i != last` swap-repointing.
    l.teach("這個", &rd("ㄏㄠˇ ㄔ"), "好吃", "", 190);
    l.teach("^>$", &rd("ㄇㄧㄥˊ ㄊㄧㄢ"), "明天", "", 190);

    let check = |ln: &Learner| {
        for ctx in ["^>$", "我是", "一個", "那個", "這個", "沒有"] {
            let mut got: Vec<(&str, &str)> =
                ln.context_records(ctx).map(|r| (r.context.as_str(), r.word.as_str())).collect();
            got.sort_unstable();
            let mut want: Vec<(&str, &str)> = match ctx_bucket(ctx) {
                Some(None) => ln
                    .records()
                    .iter()
                    .filter(|r| r.context == "^>$")
                    .map(|r| (r.context.as_str(), r.word.as_str()))
                    .collect(),
                Some(Some(ch)) => ln
                    .records()
                    .iter()
                    .filter(|r| ctx_bucket(&r.context) == Some(Some(ch)))
                    .map(|r| (r.context.as_str(), r.word.as_str()))
                    .collect(),
                None => Vec::new(),
            };
            want.sort_unstable();
            assert_eq!(got, want, "ctx={ctx}");
        }
    };

    check(&l);
    let before_forget = l.records().len();
    l.forget(&rd("ㄏㄞˊ"), "還");
    assert_eq!(l.records().len(), before_forget - 1);
    check(&l);
    let before_prune = l.records().len();
    l.prune(200);
    assert!(!l.records().is_empty() && l.records().len() < before_prune);
    check(&l);
    l.clear();
    check(&l);
    assert_eq!(l.context_records("^>$").count(), 0);
    assert_eq!(l.context_records("那個").count(), 0);
}
