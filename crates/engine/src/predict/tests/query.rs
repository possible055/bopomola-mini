use crate::Lexicon;
use crate::lm::tests::lm_bytes;
use crate::lm::{CappedLexicon, Lm};
use crate::predict::{
    Ent, Ents, Index, Mode, PagedF64, PagedU32, ScanScratch, Unit, compat_words, predict_capped,
    predict_capped_with_scratch, predict_english_capped, units_of,
};
use std::collections::HashSet;
use std::sync::Arc;

fn data_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn lm() -> Lm {
    let words = ["<s>", "</s>", "八", "北", "大", "媽", "播"];
    Lm::parse(&lm_bytes(&words, &[0, 0, 6, 5, 4, 3, 2], &[(0, 6, &[(2, 3), (5, 1)]), (2, 3, &[(5, 2)])])).unwrap()
}

fn toy(text: &str, lm: &Lm) -> Index {
    let capped = CappedLexicon::new(Arc::new(Lexicon::parse(text).unwrap()), "", lm, None).unwrap();
    Index::new(&capped, lm)
}

fn words(idx: &Index) -> Vec<String> {
    idx.ents.iter().map(|e| idx.word(&e).to_string()).collect()
}

/// `rd_to_lex` lists readings by the byte order of their `-`-joined text, none of them with a bare-tone syllable, and `ents`,
/// `by_prefix` and `toneless` hold nothing of the left-out ones.
fn check_reading_order(idx: &Index) {
    let joined = |r: u32| idx.base.reading_syllables(r as usize).join("-");
    let rds: Vec<u32> = idx.rd_to_lex.all().iter().collect();
    assert!(rds.windows(2).all(|w| joined(w[0]) < joined(w[1])), "rd_to_lex is not in the order of the joined text");
    let kept: HashSet<u32> = rds.iter().copied().collect();
    for r in 0..idx.base.reading_count() as u32 {
        let bare = idx.base.reading_syl_ids(r as usize).iter().any(|s| idx.syls[s as usize].is_none());
        assert_eq!(kept.contains(&r), !bare, "reading {}", joined(r));
    }
    assert!(idx.ents.iter().all(|e| kept.contains(&idx.rd_to_lex.get(e.rd as usize))));
    assert!(idx.ents.iter().all(|e| idx.syl_ids(&e).iter().all(|s| idx.syls[s as usize].is_some())));
    assert!(!idx.toneless.contains(&Vec::new()));
    // The build route: a `Vec`, exactly allocated. (The mapped route's own check is `predidx`'s round trip: a view as long as the section.)
    let Ents::Built(v) = &idx.ents else { panic!("an index built here holds its entries on the heap") };
    assert_eq!(v.capacity(), v.len());
}

const _: () = assert!(std::mem::size_of::<Ent>() == 24 && std::mem::align_of::<Ent>() == 8);

#[test]
fn reading_numbers_follow_the_joined_text_and_bare_tones_are_left_out() {
    let lm = lm();
    // "ㄅ" < "ㄅ-ㄚ" < "ㄅㄚ" < "ㄅㄚˋ": the `-` sorts below every syllable character, so a shorter key is not always first;
    // the neutral tone's mark `˙` (U+02D9) leads its syllable and sorts below the zhuyin letters.
    let idx = toy(
        "ㄅㄚˋ 爸 -1.5\nㄅㄚ 把 -1.0\nㄅ-ㄚ 甲乙 -1.0\nㄅ 不 -1.0\nˇ 嗯 -1.0\nㄅ-ˇ 把嗯 -1.0\nˊ-ㄅㄚ 嗯爸 -1.0\n˙ㄅㄚ 吧 -3.0\nㄅㄚ-ㄅㄚ 爸爸 -1.0\n",
        &lm,
    );
    check_reading_order(&idx);
    let order: Vec<String> =
        idx.rd_to_lex.all().iter().map(|r| idx.base.reading_syllables(r as usize).join("-")).collect();
    assert_eq!(order, ["˙ㄅㄚ", "ㄅ", "ㄅ-ㄚ", "ㄅㄚ", "ㄅㄚ-ㄅㄚ", "ㄅㄚˋ"]);
    let left_out = ["嗯", "把嗯", "嗯爸"];
    assert!(words(&idx).iter().all(|w| !left_out.contains(&w.as_str())));
    let units = units_of("ㄅ");
    let first = idx.entries(&units, Mode::P, &ScanScratch::default());
    let scanned = crate::predict::scan::Scan::new(&idx).words(&units);
    assert!(compat_words(&idx, &units).into_iter().map(|x| x.0).eq(scanned.into_iter().map(|h| idx.hword(h))));
    assert!(!first.is_empty() && first.iter().all(|h| !left_out.contains(&idx.hword(*h).as_str())));
    assert!(!idx.has_toneless_syllable(&['ˇ']) && !idx.has_toneless_syllable(&['ˊ']));
    assert!(idx.has_toneless_syllable(&['ㄅ', 'ㄚ']) && idx.has_toneless_syllable(&['ㄅ']));
}

#[test]
fn a_300_character_word_and_equal_scores_break_ties_by_length_reading_then_word_bytes() {
    let lm = lm();
    let long_reading = vec!["ㄅ"; 300].join("-");
    let long_word = "戊".repeat(300);
    let text = format!(
        "ㄅㄚ 乙 -1.0\nㄅㄚ 甲 -1.0\nㄅㄚ 丙 -1.0\nㄅㄚˋ 丁 -1.0\n{long_reading} {long_word} -1.0\nㄅ 不 -2.0\n"
    );
    let idx = toy(&text, &lm);
    // Same score: shorter word first; then the reading in text order (ㄅㄚ before ㄅㄚˋ, though 丁 sorts below the words of ㄅㄚ);
    // then the word's bytes (丙 U+4E19 < 乙 U+4E59 < 甲 U+7532).
    assert_eq!(words(&idx), ["丙", "乙", "甲", "丁", long_word.as_str(), "不"]);
    assert_eq!(idx.ents.get(4).wlen, 300);
    let order: Vec<String> = compat_words(&idx, &units_of("ㄅ")).into_iter().map(|x| x.0.to_string()).collect();
    assert_eq!(order, ["丙", "乙", "甲", "丁", long_word.as_str(), "不"]);
    check_reading_order(&idx);
}

#[test]
fn the_shipped_lexicon_numbers_readings_in_text_order() {
    let (dir, packs) = (data_root().join("data/lexicon"), data_root().join("data/packs"));
    let mask = 31;
    let (lex, pack_text) = crate::engine::load_lexicon_packs(&dir, Some((&packs, mask))).unwrap();
    let overlay = crate::engine::capping_overlay(&dir, &pack_text).unwrap();
    let demote = crate::lm::Demote::parse(&std::fs::read_to_string(dir.join("demote.tsv")).unwrap()).unwrap();
    let lm = Lm::load(&data_root().join("data/lm/bigram.sjlm")).unwrap();
    let oov = crate::engine::read_packs_detailed(&packs, mask & crate::engine::PACK_OOV).unwrap();
    let capped = CappedLexicon::with_packs(lex, &overlay, &oov, &lm, Some(&demote)).unwrap();
    let idx = Index::new(&capped, &lm);
    check_reading_order(&idx);
    let left_out = idx.base.reading_count() - idx.rd_to_lex.len();
    assert_eq!(left_out, 4, "the four bare-tone readings");
}

#[test]
fn the_digit_words_of_a_replaced_reading_are_found_by_word_number() {
    let lm = lm();
    let (base, pack) = ("ㄅㄚ 八 -3\nㄅㄚˊ 八 -3.5\nㄅㄚˊ 拔 -3\nㄇㄚ 媽 -3\n", "ㄅㄚ\t㐀\t-4\tacg\n");
    let core = Arc::new(Lexicon::parse(base).unwrap());
    let one = Arc::new(Lexicon::parse_with(base, Some(pack)).unwrap());
    let layered = Arc::new(core.with_layer(pack).unwrap());
    let cap = |l: &Arc<Lexicon>| CappedLexicon::with_packs(l.clone(), pack, "", &lm, None).unwrap();
    let (ca, cb) = (cap(&one), cap(&layered));
    let (ia, ib) = (ca.predict_index(&lm), cb.predict_index(&lm));
    let l = ib.layer.as_ref().expect("premise: a layer");
    let ba = ib.core.ents.iter().find(|e| ib.core.word(e) == "八" && e.wlen == 1).expect("premise: 八 in the core");
    assert!(
        l.dead[ba.rd as usize / 64] >> (ba.rd % 64) & 1 == 1,
        "premise: the best core entry of 八 is in the replaced reading"
    );
    assert_eq!(
        ib.core.ents.iter().filter(|e| ib.core.word(e) == "八").count(),
        2,
        "premise: the core has another entry of 八"
    );
    let set: HashSet<&str> = ["八", "拔", "媽", "㐀", "無"].into_iter().collect();
    let (wa, wb) = (ia.digit_words(&set), ib.digit_words_shared(&set));
    assert_eq!(wa.rows().len(), 4);
    assert_eq!(wa.rows(), wb.rows());
}

#[test]
fn paged_u32_cross_page_boundaries() {
    let p = PagedU32::PAGE_LEN;
    for len in [0, 1, p - 1, p, p + 1, 2 * p + 7] {
        let mut a = PagedU32::new(len, 42);
        assert_eq!(a.len(), len);
        let mut idxs: Vec<usize> =
            [0, 1, p.saturating_sub(1), p, p + 1, len.saturating_sub(1)].into_iter().filter(|&i| i < len).collect();
        idxs.sort_unstable();
        idxs.dedup();
        for &i in &idxs {
            assert_eq!(a.get(i), 42);
            a.set(i, i as u32);
            a.add_assign(i, 7);
            assert_eq!(a.get(i), i as u32 + 7);
        }
        let b = PagedU32::from_iter_len(len, (0..len as u32).map(|x| x.wrapping_mul(3).wrapping_add(1)));
        assert_eq!(b.len(), len);
        for &i in &idxs {
            assert_eq!(b.get(i), (i as u32).wrapping_mul(3).wrapping_add(1));
        }
    }
}

#[test]
fn digit_words_shared_sharded_matches_hashset_and_shares_cache() {
    let lm = lm();
    let (base, pack) = ("ㄅㄚ 八 -3\nㄅㄚˊ 八 -3.5\nㄅㄚˊ 拔 -3\nㄇㄚ 媽 -3\n", "ㄅㄚ\t㐀\t-4\tacg\n");
    let core = Arc::new(Lexicon::parse(base).unwrap());
    let layered = Arc::new(core.with_layer(pack).unwrap());
    let cap = CappedLexicon::with_packs(layered, pack, "", &lm, None).unwrap();
    let idx = cap.predict_index(&lm);
    let list = ["八", "拔", "媽", "㐀", "無", "八"];
    let set: HashSet<&str> = list.iter().copied().collect();
    let mut sharded = crate::digits::ShardedWords::new();
    for w in list {
        sharded.insert(w);
    }
    assert_eq!(sharded.len(), set.len());
    for w in ["八", "拔", "媽", "㐀", "無", "他"] {
        assert_eq!(sharded.contains(w), set.contains(w));
    }
    let ws = idx.digit_words_shared_sharded(&sharded);
    assert_eq!(idx.core.words.lock().unwrap().len(), 1);
    let wh = idx.digit_words_shared(&set);
    assert_eq!(idx.core.words.lock().unwrap().len(), 1, "sharded and HashSet share the exact same cache key");
    assert_eq!(ws.rows(), wh.rows());
}

/// `CappedLexicon::legal` skips the readings whose syllables all have a Han entry already: a reading without one must not count its syllables
/// as done, and a layer reading is kept for the one syllable the core has no Han entry for.
#[test]
fn legal_skips_only_readings_that_add_nothing() {
    let lm = lm();
    let core = Arc::new(Lexicon::parse("ㄅ ㄅ -1\nㄅ-ㄅ 八八 -2\nㄆ ㄆ -1\nㄇㄚ 媽 -3\n").unwrap());
    let han = |lex: Arc<Lexicon>, pack: &str| {
        let cap = CappedLexicon::with_packs(lex, pack, "", &lm, None).unwrap();
        let legal = cap.legal(&lm);
        ["ㄅ", "ㄆ", "ㄇㄚ"].map(|s| legal.has_han_syllable(s))
    };
    assert_eq!(han(core.clone(), ""), [true, false, true]);
    let pack = "ㄅ-ㄆ\t八爬\t-4\tacg\n";
    assert_eq!(han(Arc::new(core.with_layer(pack).unwrap()), pack), [true, true, true]);
}

#[test]
fn index_core_words_scans_unlocked_and_recovers_from_poison() {
    let lm = lm();
    let base = "ㄅㄚ 八 -3\nㄅㄚˊ 拔 -3\nㄇㄚ 媽 -3\n";
    let core = Arc::new(Lexicon::parse(base).unwrap());
    let cap = CappedLexicon::with_packs(core, "", "", &lm, None).unwrap();
    let idx = cap.predict_index(&lm);

    let words = ["八", "拔"];
    let checked = std::cell::Cell::new(0);
    let iter = words.iter().copied().inspect(|_| {
        assert!(idx.core.words.try_lock().is_ok(), "the word set is read outside the cache lock");
        checked.set(checked.get() + 1);
    });
    let dw = idx.digit_words_shared_with(words.len(), iter, |w| {
        assert!(idx.core.words.try_lock().is_ok(), "IndexCore::words lock must be dropped before scanning cpart.ents");
        words.contains(&w)
    });
    assert_eq!(checked.get(), 2 * words.len(), "both the cache key and the cache miss read the word set");
    assert_eq!(dw.rows().len(), 2);

    // Poison `self.core.words` and verify subsequent calls recover and clear poison.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = idx.core.words.lock().unwrap();
        panic!("synthetic words cache poison");
    }));
    assert!(idx.core.words.is_poisoned());
    let set: HashSet<&str> = ["媽"].into_iter().collect();
    let dw2 = idx.digit_words_shared(&set);
    assert!(!idx.core.words.is_poisoned(), "digit_words_shared_with must call clear_poison()");
    assert_eq!(dw2.rows().len(), 1);
}

#[test]
fn predict_lazy_pred_ctx_skips_when_no_candidate_needs_lm() {
    let lm = lm();
    let base = "ㄅㄚ-ㄇㄚ 八媽 -3\nㄅㄚ-ㄅㄚ 八八 -3.5\nㄇㄚ 媽 -3\n";
    let core = Arc::new(Lexicon::parse(base).unwrap());
    let cap = CappedLexicon::with_packs(core, "", "", &lm, None).unwrap();
    let idx = cap.predict_index(&lm);
    let et = crate::english_next::EnglishTable::parse("E\tapi\t10\nW\tapi\t媽\t5\n").unwrap();
    let fol = et.get("api").unwrap();
    let dw = idx.digit_words_shared(&et.all_words());

    let u_empty = [Unit { chars: vec!['ㄆ'], done: false, tone: None }];
    let u_ba = [Unit { chars: vec!['ㄅ', 'ㄚ'], done: false, tone: None }];
    let u_ba_incompat =
        [Unit { chars: vec!['ㄅ', 'ㄚ'], done: true, tone: None }, Unit { chars: vec!['ㄆ'], done: false, tone: None }];
    let u_ma = [Unit { chars: vec!['ㄇ', 'ㄚ'], done: true, tone: None }];

    // 1. Empty bucket: never calls `lm.pred_ctx`.
    let _ = crate::lm::take_pred_ctx_calls_for_test();
    assert!(predict_capped(idx, &lm, 0.5, "<s>", &u_empty, Mode::P, 10, None).is_empty());
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);

    // 2. Non-empty bucket (`ㄅㄚ` has 2-char words) excluded by `max_chars = Some(1)`: 0 `pred_ctx` calls.
    assert!(predict_capped(idx, &lm, 0.5, "<s>", &u_ba, Mode::P, 10, Some(1)).is_empty());
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);

    // 3. Non-empty bucket (`ㄅㄚ`) where no entry matches the 2nd unit (`ㄆ`): 0 `pred_ctx` calls.
    assert!(predict_capped(idx, &lm, 0.5, "<s>", &u_ba_incompat, Mode::P, 10, None).is_empty());
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);

    // 4. `predict_english_capped`: non-empty bucket excluded by `max_chars` -> 0 `pred_ctx` calls.
    assert!(predict_english_capped(idx, &lm, fol, &dw, 0.5, "<s>", &u_ba, Mode::P, 10, Some(1)).is_empty());
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);

    // 5. `predict_english_capped`: compatible entry (`媽`) is in `fol` -> scored via `fol`, 0 `pred_ctx` calls.
    let eng_rows = predict_english_capped(idx, &lm, fol, &dw, 0.5, "<s>", &u_ma, Mode::P, 10, None);
    assert_eq!(eng_rows.len(), 1);
    assert_eq!(eng_rows[0].0, "媽");
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);

    let mut scratch = ScanScratch::default();
    let query = |scratch: &mut ScanScratch<'_>| {
        predict_capped_with_scratch(idx, &lm, 0.5, "<s>", &u_ba, Mode::P, 10, None, scratch)
    };
    let rows = query(&mut scratch);
    assert_eq!(rows.len(), 2);
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 1);
    assert!(scratch.fallback.get().is_some());
    assert_eq!(query(&mut scratch), rows);
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);

    let live = std::sync::atomic::AtomicU64::new(2);
    let mut stale = ScanScratch::for_job(&live, 1);
    assert!(query(&mut stale).is_empty());
    assert!(stale.fallback.get().is_none());
    assert_eq!(crate::lm::take_pred_ctx_calls_for_test(), 0);
}

/// D8 (docs/spec/prediction.md §2.6): the `(word, reading)` of a `refill` row is left out of the zhuyin prediction list before the
/// word dedupe, so the word's other readings still list it once; a `refill-pred` row and the homophones of the left-out reading stay.
#[test]
fn refill_readings_are_left_out_before_the_word_dedupe() {
    let lm = lm();
    // 北's refill reading scores above its own ㄅㄟˇ, so under ㄅ the scan meets it first.
    let base = "ㄅㄟˇ 北 -6.0\nㄅㄛˋ 北 -2.0\nㄅㄛˋ 播 -4.0\nㄅㄛˋ 薄 -4.5\nㄉㄚˋ 大 -3.0\nㄉㄞˋ 大 -2.5\n";
    let overlay = "ㄅㄛˋ\t北\t-2.0\trefill\nㄉㄞˋ\t大\t-2.5\trefill-pred\n";
    let cap = CappedLexicon::with_packs(Arc::new(Lexicon::parse(base).unwrap()), overlay, "", &lm, None).unwrap();
    let idx = cap.predict_index(&lm);
    let unit = |c: &[char], done: bool, tone: Option<char>| Unit { chars: c.to_vec(), done, tone };
    let readings_of = |rows: &[(String, f64, bool, Vec<String>)], w: &str| {
        rows.iter().filter(|r| r.0 == w).map(|r| r.3.join("-")).collect::<Vec<_>>()
    };
    let scan = crate::predict::scan::Scan::new(idx);
    for mode in [Mode::P, Mode::PA] {
        let run = |u: &[Unit]| {
            for profile in [crate::lm::Profile::Chat, crate::lm::Profile::Formal] {
                let cfg = lm.scoring(profile);
                for limit in [1, 10] {
                    let q =
                        crate::predict::Query { units: u, mode, limit, max_chars: None, cancel: Default::default() };
                    let indexed = idx.row_run(&lm, cfg, "<s>", &q, &mut Default::default()).expect("single-unit run");
                    let reference = scan.general(&lm, cfg, "<s>", &q);
                    let item = |(h, score, tier): (crate::predict::Hit, f64, usize)| {
                        (h.0.wix, h.0.rd, h.1, score.to_bits(), tier)
                    };
                    assert!(indexed.into_iter().map(item).eq(reference.into_iter().map(item)));
                }
            }
            predict_capped(idx, &lm, 0.5, "<s>", u, mode, 10, None)
        };
        // A single unfinished unit (the bucket fast path) and a finished toned one.
        let b = run(&[unit(&['ㄅ'], false, None)]);
        assert_eq!(readings_of(&b, "北"), ["ㄅㄟˇ"], "listed once, by the reading that is not left out");
        assert_eq!(readings_of(&b, "播"), ["ㄅㄛˋ"]);
        let bo = run(&[unit(&['ㄅ', 'ㄛ'], true, Some('ˋ'))]);
        assert!(readings_of(&bo, "北").is_empty());
        assert_eq!(
            (readings_of(&bo, "播").len(), readings_of(&bo, "薄").len()),
            (1, 1),
            "the reading's other words stay"
        );
        let d = run(&[unit(&['ㄉ'], false, None)]);
        assert_eq!(readings_of(&d, "大"), ["ㄉㄞˋ"], "a refill-pred reading is predicted");
    }
    // With no refill row the index lists the same entries and 北 by its best reading: only the list changes, never the index.
    let plain = CappedLexicon::with_packs(Arc::new(Lexicon::parse(base).unwrap()), "", "", &lm, None).unwrap();
    let pidx = plain.predict_index(&lm);
    assert_eq!(pidx.ents.len(), idx.ents.len());
    let b = predict_capped(pidx, &lm, 0.5, "<s>", &[unit(&['ㄅ'], false, None)], Mode::P, 10, None);
    assert_eq!(readings_of(&b, "北"), ["ㄅㄛˋ"]);
}

#[test]
fn paged_f64_multi_page_and_empty_prefix_tab_guards() {
    let len = PagedF64::PAGE_LEN * 2 + 5;
    let mut p = PagedF64::new(len);
    assert_eq!(p.pages.len(), 3);
    let probes = [0usize, PagedF64::PAGE_LEN - 1, PagedF64::PAGE_LEN, PagedF64::PAGE_LEN + 7, len - 1];
    for &idx in &probes {
        assert_eq!(p.get(idx), 0.0);
        p.add_assign(idx, (idx as f64) + 0.25);
    }
    for &idx in &probes {
        assert_eq!(p.get(idx).to_bits(), ((idx as f64) + 0.25).to_bits());
    }
    // Zero-length `PagedF64` allocates no pages.
    let empty = PagedF64::new(0);
    assert!(empty.pages.is_empty());

    let lm = lm();
    let idx = toy("ㄅ 八 -1\n", &lm);
    for chars in [Vec::new(), vec!['ㄆ'; 999]] {
        let unit = Unit { chars, done: false, tone: None };
        for profile in 0..=1 {
            assert!(idx.unit_sums(&unit, profile, true).is_none());
        }
    }
}

/// SEC-3A-05: `CompactDigitWords` stores `Arc<Lexicon>` matching pack-layer syllables so
/// pack-only syllables never panic OOB in `Index::digit_words` or `digit_words_shared`,
/// preserves full `u64` `rk`, and produces identical `rows()`.
#[test]
fn compact_digit_words_handles_pack_only_syllables_and_matches_shared() {
    let lm = lm();
    let core = Arc::new(Lexicon::parse("ㄅㄚ 八 -3\nㄇㄚ 媽 -3\n").unwrap());
    // Pack introduces a brand-new syllable `ㄆㄧㄚ` (id >= core.syllables().len()) and overrides `八` under it.
    let pack = "ㄆㄧㄚ\t啪\t-2.5\tacg\nㄆㄧㄚ-ㄅㄚ\t啪八\t-2.0\tacg\n";
    let layered = Arc::new(core.with_layer(pack).unwrap());
    assert!(layered.syllables().len() > core.syllables().len(), "premise: pack adds a new syllable");
    let core_capped = Arc::new(crate::lm::CappedCore::build(&core, "", "", &lm, None, None));
    let capped = CappedLexicon::layered(layered.clone(), core_capped, &lm, None).unwrap();
    let idx = capped.predict_index(&lm);

    let want: HashSet<String> = ["八", "媽", "啪", "啪八"].into_iter().map(String::from).collect();
    let dw_direct = idx.digit_words(&want);
    let dw_shared = idx.digit_words_shared(&want);
    assert_eq!(dw_direct.rows(), dw_shared.rows(), "direct and shared CompactDigitWords must match bit-for-bit");
    assert_eq!(dw_direct.rows().len(), 4);
    assert!(dw_direct.rows().iter().any(|r| r.0 == "啪" && r.4 == ["ㄆㄧㄚ"]));
    assert!(dw_direct.rows().iter().any(|r| r.0 == "啪八" && r.4 == ["ㄆㄧㄚ", "ㄅㄚ"]));
}

/// Regression: text-built lexicon words whose UTF-8 byte length exceeds `u16::MAX` (e.g. 16,384
/// 4-byte characters = 65,536 bytes) spill into `CompactDigitWords::overflow` without panicking
/// on either `digit_words` or `digit_words_shared`.
#[test]
fn compact_digit_words_handles_over_u16_word_via_overflow() {
    let lm = lm();
    let n_chars = 16_384usize;
    let long_syls = std::iter::repeat_n("ㄅ", n_chars).collect::<Vec<_>>().join("-");
    let long_word: String = std::iter::repeat_n('\u{20000}', n_chars).collect();
    assert_eq!(long_word.len(), 65_536);
    let text = format!("ㄅㄚ 八 -3\n{long_syls} {long_word} -4\n");
    let core = Arc::new(Lexicon::parse(&text).unwrap());
    let core_capped = Arc::new(crate::lm::CappedCore::build(&core, "", "", &lm, None, None));
    let capped = CappedLexicon::layered(core.clone(), core_capped, &lm, None).unwrap();
    let idx = capped.predict_index(&lm);

    let want: HashSet<String> = ["八".to_string(), long_word.clone()].into_iter().collect();
    let dw_direct = idx.digit_words(&want);
    let dw_shared = idx.digit_words_shared(&want);
    assert_eq!(dw_direct.rows(), dw_shared.rows());
    assert_eq!(dw_direct.rows().len(), 2);
    assert!(dw_direct.wix("八").is_some());
    assert!(dw_direct.wix(&long_word).is_some());
    assert_eq!(dw_direct.core.entries.len(), 1);
    assert_eq!(dw_direct.core.overflow.len(), 1);
}
