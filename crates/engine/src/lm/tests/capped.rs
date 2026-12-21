use super::fixtures::{tiny, tiny_classes, tiny_kn, tiny_tri};
use crate::lm::test_tri as tri_bytes;
use crate::lm::*;
use crate::storage::backing::MappedBytes;
use crate::{Lexicon, PER_KEY};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The words of the n-best of one typed syllable with their fuzzy markers: (word, delta, fuzzy), best path first.
fn marked(lex_text: &str, demote: &str, syl: &str, flags: u32) -> Vec<(String, f64, bool)> {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse(lex_text).unwrap());
    let capped = CappedLexicon::new(lex, "", &lm, Some(&Demote::parse(demote).unwrap())).unwrap();
    decode_from_fuzzy_scored(
        &capped,
        &[syl.to_string()],
        &lm,
        Profile::Chat,
        64,
        "<s>",
        true,
        flags,
        crate::fuzzy::DELTA_SOUND,
        None,
        None,
    )
    .unwrap()
    .into_iter()
    .map(|(_, ws)| (ws[0].0.to_string(), ws[0].2, ws[0].4))
    .collect()
}

/// docs/spec/decoder.md §6.5, the marker. (a) A word of the typed reading is no fuzzy word whatever its demotion: here the demotion is
/// exactly the sound penalty (2.5), so a marker inferred from the delta would take it for one. (c) The same word under the fuzzy-sound
/// alternative reading is one (and carries that same delta).
#[test]
fn marker_a_typed_reading_word_with_the_sound_penalty_as_its_demotion_is_not_fuzzy_and_a_sound_alternative_is() {
    assert_eq!(crate::fuzzy::DELTA_SOUND, 2.5, "premise: the demotion below equals the sound penalty");
    let v = marked("ㄓ a -1.0\nㄗ b -1.0\n", "ㄓ\ta\t2.5\treading\tt\n", "ㄓ", 0b0010);
    let get = |w: &str| v.iter().find(|x| x.0 == w).unwrap_or_else(|| panic!("no path {w}: {v:?}")).clone();
    assert_eq!(get("a"), ("a".to_string(), 2.5, false), "(a) demoted, typed reading");
    assert_eq!(get("b"), ("b".to_string(), 2.5, true), "(c) the sound alternative");
}

/// docs/spec/decoder.md §6.5 (b): a word read through the adjacent-key alternative of a syllable the lexicon lacks (it too carries a penalty, 2) is
/// no fuzzy word, with the sound pairs on or off.
#[test]
fn marker_an_adjacent_key_word_is_not_fuzzy() {
    for flags in [0b10000, 0b11111] {
        let v = marked("ㄉ b -1.0\n", "", "ㄅ", flags);
        assert_eq!(v, [("b".to_string(), crate::fuzzy::DELTA_ADJACENT, false)], "flags {flags}");
    }
}

/// The decoder's tolerant words (`CappedLexicon::sources`) and the candidate window's (`Lexicon::tolerant_words`) come
/// from one function. Here fourteen words stand under the alternative ㄓ of the typed ㄗ (and one, the typed reading's own, under ㄗ):
/// the window lists the fourteen, best first, and the decoder takes the same words in the same order up to its `PER_KEY` cap; the
/// typed reading's word is in neither.
#[test]
fn the_decoder_and_the_window_list_the_same_tolerant_words() {
    let chars: Vec<char> = (0..14).map(|i| char::from_u32(0x4e00 + i).unwrap()).collect();
    let mut text: String =
        chars.iter().enumerate().map(|(i, c)| format!("ㄓ {c} -{}\n", 1.0 + i as f64 / 10.0)).collect();
    text.push_str("ㄗ 乙 -1.0\nㄓ 乙 -1.5\n");
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse(&text).unwrap());
    let capped = CappedLexicon::new(lex.clone(), "", &lm, None).unwrap();
    let syls = vec!["ㄗ".to_string()];
    let window: Vec<String> = lex.tolerant_words(&syls, 0b0010, &[]).into_iter().map(|(w, _)| w.to_string()).collect();
    assert_eq!(window.len(), 14, "the window lists every tolerant word: {window:?}");
    assert!(!window.iter().any(|w| w == "乙"), "a word of the typed reading is not a tolerant one");
    let picked: Vec<String> = capped
        .sources(&lex.ids(&syls), &syls, 0b0010, crate::fuzzy::DELTA_SOUND, None)
        .iter()
        .flat_map(|src| src.picked.iter().map(|&p| capped.word_of(&capped.cent(p)).to_string()))
        .collect();
    assert_eq!(picked, window[..PER_KEY], "the decoder takes the window's best PER_KEY, in the same order");
}

/// The pool rule on hand-made n-bests: a fuzzy first path is a skip; otherwise the first `topk` paths without a fuzzy word, in order.
#[test]
fn rerank_pool_takes_the_first_non_fuzzy_paths_and_skips_a_fuzzy_first() {
    let path = |f: bool| {
        (
            0.0,
            vec![
                (crate::WordBuf::Borrowed("x"), 0.0, 0.0, 1, false, None, false),
                (crate::WordBuf::Borrowed("y"), 0.0, 0.0, 1, f, None, false),
            ],
        )
    };
    let nb = |fz: &[bool]| fz.iter().map(|&f| path(f)).collect::<Vec<Scored>>();
    assert_eq!(rerank_pool(&nb(&[false, true, false, false, true, false]), 3), Some(vec![0, 2, 3]));
    assert_eq!(rerank_pool(&nb(&[false, true, false]), 8), Some(vec![0, 2]), "fewer than topk: all of them");
    assert_eq!(rerank_pool(&nb(&[true, false, false]), 8), None, "fuzzy first: no rerank");
    assert_eq!(rerank_pool(&nb(&[false, false, false, false]), 2), Some(vec![0, 1]));
    assert_eq!(rerank_pool(&[], 8), None);
    assert_eq!(rerank_pool(&nb(&[false, false]), 0), None, "topk 0: no rerank, not an empty pool");
}

#[test]
fn load_opts_maps_all_ngram_files() {
    let dir = std::env::temp_dir().join(format!("shanjie-lm-all-mmap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let m = dir.join("bigram.sjlm");
    let c = dir.join("classes.sjc");
    let k = dir.join("kn.sjkn");
    let tf = dir.join("trigram.sjt3");
    let tc = dir.join("trigram-chat.sjt3");

    let model = tiny();
    let classes = tiny_classes(&model);
    let kn = tiny_kn(&model);
    let tri_f = tiny_tri(&model);
    let tri_c = tri_bytes(&model, 0.75, &[((0, 0), 6, &[(3, 6)])]);

    std::fs::write(&m, &model).unwrap();
    std::fs::write(&c, &classes).unwrap();
    std::fs::write(&k, &kn).unwrap();
    std::fs::write(&tf, &tri_f).unwrap();
    std::fs::write(&tc, &tri_c).unwrap();

    let lm = Lm::load_opts(&m, true, true, &[Profile::Chat, Profile::Formal]).unwrap();
    assert!(lm.is_mapped(), "bigram.sjlm must be mapped");
    assert_eq!(lm.classes_is_mapped(), Some(true), "classes.sjc must be mapped");
    assert_eq!(lm.kn_is_mapped(), Some(true), "kn.sjkn must be mapped");
    assert_eq!(lm.tri_is_mapped(Profile::Formal), Some(true), "trigram.sjt3 must be mapped");
    assert_eq!(lm.tri_is_mapped(Profile::Chat), Some(true), "trigram-chat.sjt3 must be mapped");
    assert_eq!(lm.identity().1, 4 + 1, "identity().1 must stay V + 1");

    let mut mem = Lm::parse_with_classes(&model, &classes).unwrap();
    mem.add_kn(&kn).unwrap();
    mem.add_tri_for(Profile::Formal, tri_f).unwrap();
    mem.add_tri_for(Profile::Chat, tri_c).unwrap();
    assert!(!mem.is_mapped());
    assert_eq!(mem.classes_is_mapped(), Some(false));
    assert_eq!(mem.kn_is_mapped(), Some(false));
    assert_eq!(mem.tri_is_mapped(Profile::Formal), Some(false));
    assert_eq!(mem.tri_is_mapped(Profile::Chat), Some(false));

    assert_eq!(lm.sha256(), mem.sha256());
    assert_eq!(lm.identity(), mem.identity());
    assert_eq!(lm.kn_sha256(), mem.kn_sha256());
    assert_eq!(lm.kn_tag(Profile::Chat), mem.kn_tag(Profile::Chat));
    assert_eq!(lm.kn_tag(Profile::Formal), mem.kn_tag(Profile::Formal));
    assert_eq!(lm.tri_tag(Profile::Chat), mem.tri_tag(Profile::Chat));
    assert_eq!(lm.tri_tag(Profile::Formal), mem.tri_tag(Profile::Formal));
    for w in ["<s>", "</s>", "a", "b", "zzz"] {
        assert_eq!(lm.word_id(w), mem.word_id(w));
        assert_eq!(lm.count(w), mem.count(w));
        let s1: Vec<u32> = lm.successor_ids(w).iter().collect();
        let s2: Vec<u32> = mem.successor_ids(w).iter().collect();
        assert_eq!(s1, s2);
    }
    for profile in [Profile::Chat, Profile::Formal] {
        let cfg = lm.scoring(profile);
        for u in [None, Some("<s>"), Some("a"), Some("b")] {
            for v in ["<s>", "a", "b", "zzz"] {
                for w in ["a", "b", "<s>", "</s>", "zzz"] {
                    assert_eq!(lm.has_bigram(v, w), mem.has_bigram(v, w));
                    assert_eq!(lm.prob(v, w, 0.1).to_bits(), mem.prob(v, w, 0.1).to_bits());
                    assert_eq!(lm.word(0.5, v, w, -1.0).to_bits(), mem.word(0.5, v, w, -1.0).to_bits());
                    assert_eq!(lm.word3(cfg, u, v, w, -1.0).to_bits(), mem.word3(cfg, u, v, w, -1.0).to_bits());
                }
                assert_eq!(lm.eos(0.5, v).to_bits(), mem.eos(0.5, v).to_bits());
                assert_eq!(lm.eos3(cfg, u, v).to_bits(), mem.eos3(cfg, u, v).to_bits());
            }
        }
    }
    drop(lm);
    drop(mem);

    // Error priority checks: remove side files cleanly first.
    let _ = std::fs::remove_file(&tf);
    let _ = std::fs::remove_file(&tc);
    let _ = std::fs::remove_file(&k);

    // 0-byte .sjlm without classes -> Format; 0-byte .sjlm + classes == true + missing classes.sjc -> Io.
    std::fs::write(&m, []).unwrap();
    assert_eq!(Lm::load_opts(&m, false, false, &[]).err(), Some(LmError::Format), "0-byte model without classes");
    assert_eq!(Lm::load_opts(&m, true, false, &[]).err(), Some(LmError::Format), "0-byte model with classes present");
    std::fs::remove_file(&c).unwrap();
    assert_eq!(
        Lm::load_opts(&m, true, false, &[]).err(),
        Some(LmError::Io),
        "0-byte model + classes == true + missing classes.sjc"
    );

    // Truncated and bad-magic .sjlm -> Format.
    std::fs::write(&m, &model[..model.len() - 1]).unwrap();
    assert_eq!(Lm::load_opts(&m, false, false, &[]).err(), Some(LmError::Format), "truncated model");
    let mut bad_magic = model.clone();
    bad_magic[7] = b'2';
    std::fs::write(&m, &bad_magic).unwrap();
    assert_eq!(Lm::load_opts(&m, false, false, &[]).err(), Some(LmError::Format), "bad magic model");

    // Restore valid .sjlm: missing classes.sjc -> Io, 0-byte classes.sjc -> Format.
    std::fs::write(&m, &model).unwrap();
    assert_eq!(Lm::load_opts(&m, true, false, &[]).err(), Some(LmError::Io), "missing classes.sjc");
    std::fs::write(&c, []).unwrap();
    assert_eq!(Lm::load_opts(&m, true, false, &[]).err(), Some(LmError::Format), "0-byte classes.sjc");

    // Restore valid classes.sjc: 0-byte kn.sjkn -> KnSide.
    std::fs::write(&c, &classes).unwrap();
    std::fs::write(&k, []).unwrap();
    assert_eq!(Lm::load_opts(&m, true, true, &[]).err(), Some(LmError::KnSide), "0-byte kn.sjkn");
    std::fs::remove_file(&k).unwrap();

    // Directory paths for kn.sjkn -> KnSide, classes.sjc -> Io, model -> Io.
    std::fs::create_dir(&k).unwrap();
    assert_eq!(Lm::load_opts(&m, true, true, &[]).err(), Some(LmError::KnSide), "directory kn.sjkn");
    std::fs::remove_dir(&k).unwrap();

    std::fs::remove_file(&c).unwrap();
    std::fs::create_dir(&c).unwrap();
    assert_eq!(Lm::load_opts(&m, true, false, &[]).err(), Some(LmError::Io), "directory classes.sjc");
    std::fs::remove_dir(&c).unwrap();

    std::fs::remove_file(&m).unwrap();
    std::fs::create_dir(&m).unwrap();
    assert_eq!(Lm::load_opts(&m, false, false, &[]).err(), Some(LmError::Io), "directory model");
    std::fs::remove_dir(&m).unwrap();

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn malformed_header_huge_vocab_returns_format_without_oom() {
    let mut buf = b"SJLM0001".to_vec();
    buf.extend(u32::MAX.to_le_bytes());
    buf.extend(1u64.to_le_bytes());
    buf.extend(0u64.to_le_bytes());
    buf.extend(0.75f64.to_le_bytes());
    assert_eq!(buf.len(), 36);
    assert_eq!(Lm::parse(&buf).err(), Some(LmError::Format));
}

#[test]
fn successors_bounds_and_search() {
    let empty_raw = MappedBytes::Mem(Vec::new());
    let empty = Successors { raw: &empty_raw, off: 0, len: 0, low24: false };
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.get(0), None);
    assert_eq!(empty.get(usize::MAX / 4), None);
    assert_eq!(empty.get(usize::MAX), None);
    assert_eq!(empty.binary_search(&10), Err(0));
    assert_eq!(empty.iter().collect::<Vec<_>>(), Vec::<u32>::new());

    let mut bytes = Vec::new();
    for x in [2u32, 5, 9, 14] {
        bytes.extend(x.to_le_bytes());
    }
    let raw = MappedBytes::Mem(bytes);
    let s = Successors { raw: &raw, off: 0, len: 4, low24: false };
    assert_eq!(s.len(), 4);
    assert!(!s.is_empty());
    assert_eq!(s.get(0), Some(2));
    assert_eq!(s.get(1), Some(5));
    assert_eq!(s.get(2), Some(9));
    assert_eq!(s.get(3), Some(14));
    assert_eq!(s.get(4), None);
    assert_eq!(s.get(usize::MAX / 4), None);
    assert_eq!(s.get(usize::MAX), None);
    assert_eq!(s.binary_search(&1), Err(0));
    assert_eq!(s.binary_search(&2), Ok(0));
    assert_eq!(s.binary_search(&6), Err(2));
    assert_eq!(s.binary_search(&9), Ok(2));
    assert_eq!(s.binary_search(&14), Ok(3));
    assert_eq!(s.binary_search(&20), Err(4));
    assert_eq!(s.iter().collect::<Vec<_>>(), vec![2, 5, 9, 14]);
}
// ---- ITEM-F4 / ITEM-G1: the engine's capped lexicon (a capped core from the files' words as bits, the pack layer capped over it) against `with_packs` (the text) ----

fn ones(bits: &[u64]) -> u32 {
    bits.iter().map(|b| b.count_ones()).sum()
}

/// What the two capped lexicons answer, the scores bit for bit: every reading's capped entries and each word's demotion and forced mark, the colloquial
/// readings' words with the switch on, the lists `readings` gives, the forced words and `is_overlay_only` of every word. The two are laid out differently
/// (the layered one keeps its pack entries apart from the core's), so entry positions are not compared, only what is asked of them.
fn assert_same_capped(a: &CappedLexicon, b: &CappedLexicon, lm: &Lm, what: &str) {
    let keys: Vec<Vec<String>> = (0..a.base().reading_count())
        .map(|r| a.base().reading_syllables(r).into_iter().map(String::from).collect())
        .collect();
    let mut words: HashSet<String> = HashSet::new();
    for k in &keys {
        let bits =
            |c: &CappedLexicon| c.entries(k).into_iter().map(|(w, s)| (w.to_string(), s.to_bits())).collect::<Vec<_>>();
        assert_eq!(bits(a), bits(b), "{what}: capped entries of {k:?}");
        for (w, _) in a.entries(k) {
            let d = |c: &CappedLexicon| c.best_lp_delta(k, &w).map(|(s, d)| (s.to_bits(), d.to_bits()));
            assert_eq!(
                (d(a), a.is_pack(&w)),
                (d(b), b.is_pack(&w)),
                "{what}: demotion or forced mark of {w} under {k:?}"
            );
            words.insert(w.to_string());
        }
    }
    // The colloquial rows are capped like any other word: asked for with the switch on, under every reading that has one.
    for k in &keys {
        for (w, _) in a.base().entries_with(k, true) {
            let d = |c: &CappedLexicon| c.best_lp_delta_with(k, &w, true).map(|(s, d)| (s.to_bits(), d.to_bits()));
            assert_eq!(d(a), d(b), "{what}: colloquial-switch score of {w} under {k:?}");
            words.insert(w.to_string());
        }
    }
    assert_eq!(
        a.packs.iter().map(|&(o, l)| a.base().str_at(o, l)).collect::<Vec<_>>(),
        b.packs.iter().map(|&(o, l)| b.base().str_at(o, l)).collect::<Vec<_>>(),
        "{what}: forced words"
    );
    for w in &words {
        assert_eq!(a.base().is_overlay_only(w), b.base().is_overlay_only(w), "{what}: is_overlay_only of {w}");
    }
    let list = |c: &CappedLexicon| {
        c.readings(lm)
            .map(|(k, v)| (k.join("-"), v.into_iter().map(|(w, s)| (w.to_string(), s.to_bits())).collect::<Vec<_>>()))
            .collect::<HashMap<_, _>>()
    };
    assert_eq!(list(a), list(b), "{what}: readings()");
}

/// A small lexicon with the cases the shipped data has none of: a word only a colloquial row has (no index), a pack word the model never saw, a word of the
/// core that a pack row has too, and overlay files with `\r\n` line ends and a two-field row whose word is its last field (so a `\r` left on it would hide
/// the word). The one-text lexicon with the packs' rows in it (`with_packs`) and the core's lexicon with the packs' rows as a layer, capped from the files'
/// words as bits (`capped_core_streamed`) and by `layered`, answer alike. (The packs may not hold a colloquial row: `pack_layer.rs`.)
#[test]
fn word_masks_equal_the_text_on_colloquial_words_and_crlf_files() {
    let c = crate::tone3::COLLOQ_TAG;
    let base = "x a -0.1\ny b -0.1\nx-y ab -0.2\nz c -0.1\n";
    let overlay = vec!["y-x\tab\t-0.1\t0".to_string(), format!("x\t只\t-0.1\t{c}"), format!("y\ta\t-0.3\t{c}")];
    let names = vec!["x\t名\t-0.5\t0".to_string(), "z\tc".to_string()];
    let oov = vec!["x\t占\t-0.5\tacg-oov".to_string(), "y\t站\t-0.5\tacg".to_string()];
    let other = vec!["y\t甲\t-0.5\t0".to_string(), "x\tb\t-0.05\t0".to_string()];
    let text = |ls: &[String]| ls.iter().map(|l| format!("{l}\n")).collect::<String>();
    // The lexicon takes the rows (a two-field line is no overlay row); the capping reads the files.
    let rows = |ls: &[String]| text(&ls.iter().filter(|l| l.split('\t').count() == 4).cloned().collect::<Vec<_>>());
    let core_builder = || {
        let mut b = crate::Builder::default();
        b.feed_base(base);
        b.feed_overlay(&rows(&overlay), crate::OverlayLayer::Overlay);
        b.feed_overlay(&rows(&names), crate::OverlayLayer::Names);
        b
    };
    let mut one = core_builder();
    one.feed_overlay(&text(&oov), crate::OverlayLayer::PackOov);
    one.feed_overlay(&text(&other), crate::OverlayLayer::PackOther);
    let one = Arc::new(one.finish(None, crate::apply_variant_order).unwrap());
    let core = core_builder().finish(None, crate::apply_variant_order).unwrap();
    let (pack_rows, oov_rows) = (text(&oov) + &text(&other), text(&oov));
    let layered = Arc::new(core.with_layer_exempt(&pack_rows, oov_rows.len()).unwrap());
    assert!(
        layered.find_wix("只").is_none() && layered.find_wix("占").is_some(),
        "premise: a colloquial-only word has no index, a pack word has one"
    );

    let lm = Lm::parse(&tiny()).unwrap();
    let overlay_text = text(&overlay) + &text(&names) + &pack_rows;
    let old = CappedLexicon::with_packs(one.clone(), &overlay_text, &oov_rows, &lm, None).unwrap();
    let dir = std::env::temp_dir().join(format!("shanjie-wordmasks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let crlf = |ls: &[String]| ls.iter().map(|l| format!("{l}\r\n")).collect::<String>();
    std::fs::write(dir.join("overlay-add.tsv"), crlf(&overlay)).unwrap();
    std::fs::write(dir.join("names-add.tsv"), crlf(&names)).unwrap();
    let capped_core = crate::engine::capped_core_streamed(&core, &dir, &lm, None);
    let _ = std::fs::remove_dir_all(&dir);
    let new = CappedLexicon::layered(layered.clone(), Arc::new(capped_core.unwrap()), &lm, None).unwrap();
    assert_same_capped(&old, &new, &lm, "colloquial words, crlf");
    // the cases are in play: the capping changed scores; the forced word is kept apart and the unseen pack word is not capped
    assert_ne!(
        (0..old.core.ents.len()).map(|p| old.core.ents.get(p).score.to_bits()).collect::<Vec<_>>(),
        (0..one.core_ents()).map(|p| one.core_ent(p).score.to_bits()).collect::<Vec<_>>(),
        "capped"
    );
    // measured: the overlay words at entry positions (the words of the overlay, names and pack files, over every entry that holds one; the colloquial rows included)
    assert!(
        ones(&old.core.overlay_bits) == 12 && ones(&old.core.pack_bits) == 2,
        "overlay {} pack {}",
        ones(&old.core.overlay_bits),
        ones(&old.core.pack_bits)
    );
    assert!(old.is_pack("占") && !old.is_pack("站") && new.is_pack("占") && !new.is_pack("站"));
    let rows_c = old.base.colloq_ranges().flatten().count();
    assert_eq!(rows_c, 2, "the colloquial entries: 只, a");
    // what the layer remembers of its rows: two words of the exempt packs (占, 站), four pack words in all (and 甲, b of the other pack), one forced
    let l = layered.layer.as_ref().unwrap();
    let flagged = |bit: u8| {
        l.ents
            .iter()
            .zip(&l.src)
            .zip(&l.flags)
            .filter(|((_, s), f)| **s == u32::MAX && **f & bit != 0)
            .map(|((e, _), _)| layered.str_at(e.off, e.len))
            .collect::<HashSet<_>>()
            .len()
    };
    assert_eq!((flagged(crate::ROW_EXEMPT), flagged(crate::ROW_PACK), flagged(crate::ROW_FORCED)), (2, 4, 1));
    // a missing file is a failed load, not an empty set
    assert!(crate::engine::stream_capping_word_bits(&core, &dir).is_err());
}

/// A `refill` row (docs/spec/lexicon-and-packs.md §1.4) does not make its word an overlay word, on the text path (`CappedCore::build`)
/// and on the streamed path (`feed_line` → `with_word_masks`) alike; the same row under any other tag does.
#[test]
fn refill_rows_do_not_make_overlay_words() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse("ㄊㄞˊ-ㄅㄟˇ 台北 -2.0\nㄊㄞˊ 台 -3.0\nㄅㄟˇ 北 -3.0\n").unwrap());
    let colloq: HashSet<&str> = HashSet::new();
    let none = CappedCore::build(&lex, "", "", &lm, None, None).serialized_cap_bits();
    for (tag, capped) in [(REFILL_TAG, false), (REFILL_PRED_TAG, false), ("manual", true)] {
        let row = format!("ㄅㄛˋ\t北\t-6.8\t{tag}");
        let text = CappedCore::build(&lex, &format!("{row}\n"), "", &lm, None, None);
        let mut cap = CapMask::new(&lex);
        cap.feed_line(&lex, &colloq, &row, false);
        let streamed = CappedCore::with_word_masks(&lex, &cap, &lm, None);
        let bits = text.serialized_cap_bits();
        assert_eq!(bits, streamed.serialized_cap_bits(), "{tag}");
        assert_eq!(bits != none, capped, "{tag}");
    }
    // A refill row never clears the bit another source's row of the word sets, whichever comes first, on both paths.
    let manual_only = CappedCore::build(&lex, "ㄅㄟˇ\t北\t-3.0\tmanual\n", "", &lm, None, None).serialized_cap_bits();
    for tag in ["manual", "wikt", "zhwiki", "names", "slang"] {
        let other = format!("ㄅㄟˇ\t北\t-3.0\t{tag}");
        let refill = format!("ㄅㄛˋ\t北\t-6.8\t{REFILL_TAG}");
        for rows in [[other.as_str(), refill.as_str()], [refill.as_str(), other.as_str()]] {
            let text = CappedCore::build(&lex, &format!("{}\n{}\n", rows[0], rows[1]), "", &lm, None, None);
            let mut cap = CapMask::new(&lex);
            rows.iter().for_each(|r| cap.feed_line(&lex, &colloq, r, tag == "names"));
            let streamed = CappedCore::with_word_masks(&lex, &cap, &lm, None);
            assert_eq!(text.serialized_cap_bits(), manual_only, "{tag} {rows:?}");
            assert_eq!(streamed.serialized_cap_bits(), manual_only, "{tag} {rows:?}");
        }
    }
}

/// The readings the zhuyin prediction list leaves out (`PredExcl`, docs/spec/prediction.md §2.6) come out the same on the text path
/// (`CappedCore::build`), the streamed path (`feed_line` → `with_word_masks`) and the mapped path (`feed_curated_line_view` →
/// `set_curated`): only `REFILL_TAG` rows, keyed by word and the lexicon's reading index, excluded from the capping bits.
#[test]
fn pred_excl_is_the_same_on_every_load_path() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex =
        Lexicon::parse("ㄅㄟˇ 北 -3.0\nㄅㄛˋ 北 -6.8\nㄅㄛˋ 播 -4.0\nㄉㄚˋ 大 -3.0\nㄉㄞˋ 大 -3.5\nㄊㄞˊ 台 -3.0\n")
            .unwrap();
    let rows = [
        "ㄅㄛˋ\t北\t-6.8\trefill",
        "ㄉㄞˋ\t大\t-3.5\trefill-pred",
        "ㄊㄞˊ\t台\t-3.0\tmanual",
        "ㄇㄚ\t北\t-6.8\trefill",
    ];
    let text = CappedCore::build(&lex, &(rows.join("\n") + "\n"), "", &lm, None, None);
    let lv = lex.startup_view();
    let want =
        PredExcl::new(vec![(lv.find_wix("北").unwrap(), lv.find(&[lex.syl_id("ㄅㄛˋ").unwrap()]).unwrap() as u32)]);
    assert_eq!(*text.pred_excl, want, "one pair: the refill-pred row and the row naming no entry (ㄇㄚ) add none");
    assert_eq!(want.len(), 1);
    let colloq: HashSet<&str> = HashSet::new();
    let mut cap = CapMask::new(&lex);
    rows.iter().for_each(|r| cap.feed_line(&lex, &colloq, r, false));
    assert_eq!(*CappedCore::with_word_masks(&lex, &cap, &lm, None).pred_excl, want);
    let mut mapped = CapMask::new(&lex);
    let mut none = None;
    rows.iter().for_each(|r| mapped.feed_curated_line_view(&lv, &mut none, r, false));
    let mut core = CappedCore::with_word_masks(&lex, &CapMask::new(&lex), &lm, None);
    assert_eq!(*core.pred_excl, PredExcl::default());
    let bits = core.serialized_cap_bits();
    core.set_curated(&mapped);
    assert_eq!(*core.pred_excl, want);
    assert_eq!(core.serialized_cap_bits(), bits, "the exclusions are no capping bits");
    let w = lv.find_wix("北").unwrap();
    assert!(want.has_word(w) && !want.contains(w, lv.find(&[lex.syl_id("ㄅㄟˇ").unwrap()]).unwrap() as u32));
    assert!(!want.has_word(lv.find_wix("播").unwrap()) && !want.has_word(u32::MAX));
    // Index path: pred_excl stored in lexicon-core.sjlx matches bit for bit without overlay text on disk.
    let dir = std::env::temp_dir().join(format!("shanjie-predexcl-idx-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mcbpmf-data.txt"), "ㄅㄟˇ 北 -3.0\nㄅㄛˋ 播 -4.0\nㄉㄚˋ 大 -3.0\n").unwrap();
    std::fs::write(
        dir.join("overlay-add.tsv"),
        "ㄅㄛˋ\t北\t-6.8\trefill\nㄉㄞˋ\t大\t-3.5\trefill-pred\nㄊㄞˊ\t台\t-3.0\tmanual\n",
    )
    .unwrap();
    for f in ["sandhi-add.tsv", "names-add.tsv", "variant-order.tsv", "rerank-protect.tsv"] {
        std::fs::write(dir.join(f), "").unwrap();
    }
    let image = crate::lexbin::build_image(&dir).unwrap();
    let bin = dir.join(crate::engine::LEXICON_BIN_FILE);
    crate::lexbin::write_atomic(&bin, &image).unwrap();
    std::fs::remove_file(dir.join("overlay-add.tsv")).unwrap();
    std::fs::remove_file(dir.join("names-add.tsv")).unwrap();
    let (mapped_lex, _) = crate::engine::load_lexicon_packs_detailed(&dir, None).unwrap();
    assert_eq!(mapped_lex.core_source(), "mmap");
    let from_idx = crate::engine::load_curated_mask(&mapped_lex, &dir, true).unwrap();
    let mlv = mapped_lex.startup_view();
    let want_idx = PredExcl::new(vec![(
        mlv.find_wix("北").unwrap(),
        mlv.find(&[mapped_lex.syl_id("ㄅㄛˋ").unwrap()]).unwrap() as u32,
    )]);
    let mut idx_core = CappedCore::with_word_masks(&mapped_lex, &CapMask::new(&mapped_lex), &lm, None);
    idx_core.set_curated(&from_idx);
    assert_eq!(*idx_core.pred_excl, want_idx);
    drop(mlv);
    drop((idx_core, mapped_lex));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn curated_bits_do_not_change_the_capped_core() {
    let lm = Lm::parse(&tiny()).unwrap();
    let lex = Arc::new(Lexicon::parse("ㄊㄞˊ-ㄅㄟˇ 台北 -2.0\nㄊㄞˊ 台 -3.0\nㄅㄟˇ 北 -3.0\n").unwrap());
    let overlay = "ㄊㄞˊ-ㄅㄟˇ\t台北\t-2.5\tslang\n";
    let colloq: HashSet<&str> = HashSet::new();
    let mut cap = CapMask::new(&lex);
    cap.feed_line(&lex, &colloq, "ㄊㄞˊ-ㄅㄟˇ\t台北\t-2.5\tslang", false);
    let without = CappedCore::build(&lex, overlay, "", &lm, None, None);
    let with_curated = CappedCore::build_with_curated(&lex, overlay, "", &lm, None, None, Some(&cap));
    let via_masks = CappedCore::with_word_masks(&lex, &cap, &lm, None);
    without.same_as(&with_curated).unwrap();
    without.same_as(&via_masks).unwrap();
    // Empty curated_bits on CappedLexicon::new / with_packs_ceil(..., None) is safe and returns false.
    let plain = CappedLexicon::new(lex.clone(), overlay, &lm, None).unwrap();
    assert!(!plain.is_curated("台北"));
    let with_cur = CappedLexicon::with_packs_ceil_curated(lex, overlay, "", &lm, None, None, Some(&cap)).unwrap();
    assert!(with_cur.is_curated("台北"));
}
