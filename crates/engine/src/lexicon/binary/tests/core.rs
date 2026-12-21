use super::*;
use crate::lexicon::{le64, Ent, Error, VariantRow};
use crate::storage::sha256::{sha256, sha256_zeroed};
use std::sync::Arc;

#[test]
fn the_hash_with_a_zeroed_range_is_the_hash_of_a_zeroed_copy() {
    for len in [0usize, 1, 55, 56, 63, 64, 65, 119, 120, 128, 200, 544, 575, 576, 577, 688, 700, 719, 720, 721, 800] {
        let data: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
        for zero in [
            0..0,
            0..len.min(10),
            len / 2..(len / 2 + 40).min(len),
            HASH_AT.min(len)..(HASH_AT + 32).min(len),
            len.saturating_sub(3)..len,
        ] {
            let mut copy = data.clone();
            copy[zero.clone()].fill(0);
            assert_eq!(sha256_zeroed(&data, zero.clone()), sha256(&copy), "length {len}, zeroed {zero:?}");
        }
    }
}

/// The image of a text-built core passes every check, reads back to the same tables, and encodes to the same bytes; the core built from the text
/// and the core decoded from its image answer every query the same.
#[test]
fn an_image_round_trips_and_the_text_core_passes_the_same_checks() {
    let l = small();
    l.core.validate().unwrap();
    let bare = encode(l.core.to_parts(), &l.core.meta);
    assert_eq!(
        encode_unhashed(l.core.to_parts(), &l.core.meta),
        &*l.core.image(),
        "the text core's own image is the encoding of its tables"
    );
    assert!(
        l.core.image()[HASH_AT..HASH_AT + 32].iter().all(|&c| c == 0)
            && bare[HEADER_LEN..] == l.core.image()[HEADER_LEN..],
        "the in-memory image differs from the hashed bare encoding only in the hash"
    );
    assert_eq!(
        check_image(&bare),
        Err(LexbinError::CuratedBits),
        "shippable image check rejects a bare image without derived sections"
    );
    let b = image_of(&l);
    let core = parse(CoreBytes::Owned(b.clone().into_boxed_slice().into())).unwrap();
    assert_eq!(encode(core.to_parts(), &core.meta), b, "serialize(parse(f)) == f");
    let m = Lexicon::over(Arc::new(core));
    for r in 0..l.reading_count() {
        let k: Vec<String> = l.reading_syllables(r).iter().map(|s| s.to_string()).collect();
        for c in [false, true] {
            assert_eq!(
                l.entries_with(&k, c).iter().map(|(w, s)| (w.to_string(), s.to_bits())).collect::<Vec<_>>(),
                m.entries_with(&k, c).iter().map(|(w, s)| (w.to_string(), s.to_bits())).collect::<Vec<_>>()
            );
        }
    }
    assert_eq!(l.colloq_rows(), m.colloq_rows());
    assert!(m.has_with(&["ㄗㄚ˙".to_string()], "咋", true) && !m.has_with(&["ㄗㄚ˙".to_string()], "咋", false));
    assert_eq!(m.variant_rows().map(|v| v.less.clone()).collect::<Vec<_>>(), ["打", "巴"], "the table's order");
    assert_eq!(m.word_info("八").map(|(k, s)| (k, s.to_bits())), Some((vec!["ㄅㄚ".to_string()], (-3.0f64).to_bits())));
    assert!(m.is_overlay_only("叭") && !m.is_overlay_only("八"));
    assert_eq!(*m.manual(), *l.manual());
}

#[test]
fn container_cases() {
    use LexbinError as E;
    assert_eq!(raw_case(|b| b.truncate(HEADER_LEN - 1)), Err(E::Size), "shorter than the header");
    assert_eq!(check_image(&vec![0u8; MAX_FILE as usize + 1]), Err(E::Size), "over the cap");
    assert_eq!(raw_case(|b| b[0] = b'X'), Err(E::Magic));
    assert_eq!(raw_case(|b| put32(b, 8, 1)), Err(E::Version), "a file of version 1");
    assert_eq!(raw_case(|b| put32(b, 8, 2)), Err(E::Version), "a file of version 2");
    assert_eq!(raw_case(|b| put32(b, 8, 4)), Err(E::Version));
    // A version 1 file is `Version` however small it is (its header was 544 bytes): the version is read before the header's length is asked for.
    assert_eq!(
        raw_case(|b| {
            put32(b, 8, 1);
            b.truncate(544);
        }),
        Err(E::Version),
        "a version 1 file shorter than this version's header"
    );
    assert_eq!(raw_case(|b| b.truncate(11)), Err(E::Size), "shorter than the magic and the version");
    assert_eq!(raw_case(|b| put32(b, 12, 65)), Err(E::Header), "tool string over 64 bytes");
    assert_eq!(raw_case(|b| b[TOOL_AT] = 0x80), Err(E::Header), "tool string not ASCII");
    assert_eq!(raw_case(|b| b[TOOL_AT + 63] = b'x'), Err(E::Header), "tool padding not zero");
    assert_eq!(raw_case(|b| put32(b, NAMES_AT, 2)), Err(E::Header), "names flag 2");
    assert_eq!(raw_case(|b| b[NAMES_AT + 4] = 1), Err(E::Header), "reserved after the names flag");
    assert_eq!(raw_case(|b| put64(b, DELTA_AT, f64::NAN.to_bits())), Err(E::Header), "neutral delta NaN");
    assert_eq!(raw_case(|b| put64(b, DELTA_AT, (-1.0f64).to_bits())), Err(E::Header), "neutral delta negative");
    assert_eq!(raw_case(|b| b[BASE_POOL_AT + 4] = 1), Err(E::Header), "reserved after base_pool");
    let at = |i: usize| SEGS_AT + i * 16;
    assert_eq!(
        raw_case(|b| put64(b, at(SEG_READINGS), sg(SEG_READINGS).0 as u64 + 8)),
        Err(E::Layout),
        "a section moved (a gap)"
    );
    assert_eq!(
        raw_case(|b| put64(b, at(SEG_READINGS), sg(SEG_READINGS).0 as u64 - 8)),
        Err(E::Layout),
        "a section moved (an overlap)"
    );
    assert_eq!(
        raw_case(|b| put64(b, at(SEG_READINGS) + 8, sg(SEG_READINGS).1 as u64 + 1)),
        Err(E::Layout),
        "a length that is no whole number of elements"
    );
    assert_eq!(raw_case(|b| put64(b, at(SEG_WORDS) + 8, u64::MAX)), Err(E::Layout), "a length that overflows");
    assert_eq!(raw_case(|b| put64(b, at(SEG_OVERLAY_EXTRA), u64::MAX - 3)), Err(E::Layout), "an offset past the end");
    assert_eq!(raw_case(|b| b.extend_from_slice(&[0; 8])), Err(E::Layout), "bytes after the last section");
    // `main_ents` two values long, the sections after it moved by 8: every other part of the layout holds.
    let main_ents_16 = |b: &mut Vec<u8>| {
        let (o, l) = seg(b, SEG_MAIN_ENTS);
        b.splice(o + l..o + l, [0u8; 8]);
        put64(b, at(SEG_MAIN_ENTS) + 8, 16);
        for i in SEG_MAIN_ENTS + 1..NSEG {
            let off = le64(b, at(i));
            put64(b, at(i), off + 8);
        }
    };
    assert_eq!(raw_case(main_ents_16), Err(E::Layout), "a main_ents section of 16 bytes");
    let (off, len) = seg(&image_of(&small()), SEG_SYL_NAMES);
    assert!((off + len) % 8 != 0, "premise: the syllable names end off an 8-byte boundary");
    assert_eq!(raw_case(|b| b[off + len] = 1), Err(E::Layout), "a padding byte that is not zero");
    let mut b = image_of(&small());
    let words = seg(&b, SEG_WORDS).0;
    b[words] ^= 1;
    assert_eq!(check_image(&b), Err(E::Hash), "a changed byte, the hash not recomputed");
}

#[test]
fn syllable_cases() {
    use LexbinError as E;
    assert_eq!(parts_case(|p| p.syl_names[0] = String::new()), Err(E::SylNames), "empty");
    assert_eq!(parts_case(|p| p.syl_names[0] = "ㄅ-ㄚ".into()), Err(E::SylNames), "a '-'");
    assert_eq!(parts_case(|p| p.syl_names[0] = "ㄅ".repeat(11)), Err(E::SylNames), "33 bytes");
    assert_eq!(parts_case(|p| p.syl_names[0] = "ㄅ\u{1}".into()), Err(E::SylNames), "a control character");
    assert_eq!(parts_case(|p| p.syl_names[1] = p.syl_names[0].clone()), Err(E::SylNames), "a repeated name");
    assert_eq!(raw_case(|b| b[sg(SEG_SYL_NAMES).0 + 4] = 0xff), Err(E::SylNames), "not UTF-8");
    assert_eq!(raw_case(|b| put32(b, sg(SEG_SYL_NAMES).0, 1 << 30)), Err(E::SylNames), "a length past the section");
    assert_eq!(parts_case(|p| p.syl_names.clear()), Err(E::SylNames), "no syllable");
    let s = small().core.syl_names.len() as u32;
    assert_eq!(
        parts_case(|p| {
            p.colloq_syls.insert("ㄅㄚ".into(), s + 1);
        }),
        Err(E::ColloqSyls),
        "a colloquial name that is a syllable name"
    );
    assert_eq!(
        parts_case(|p| {
            p.colloq_syls.insert("ㄗ-ㄚ".into(), s + 1);
        }),
        Err(E::ColloqSyls),
        "a colloquial name with a '-'"
    );
    // Two equal colloquial names: the second name's bytes made the first's (both 8 bytes).
    let mut p = small().core.to_parts();
    p.colloq_syls.insert("ㄘㄚ˙".into(), s + 1);
    let mut b = encode(p, &small().core.meta);
    let off = seg(&b, SEG_COLLOQ_NAMES).0;
    let first = b[off + 4..off + 4 + "ㄗㄚ˙".len()].to_vec();
    assert_eq!(first.len(), "ㄘㄚ˙".len(), "premise: the two names are as long");
    b[off + 8 + first.len()..off + 8 + 2 * first.len()].copy_from_slice(&first);
    rehash(&mut b);
    assert_eq!(check_image(&b), Err(E::ColloqSyls), "a repeated colloquial name");
    // `MAX_SYLS` names in all, counted while decoding: one more is refused before the names past the cap are read or a map is built.
    let more = |p: &mut CoreParts, n: usize| p.syl_names.extend((0..n).map(|i| format!("x{i}")));
    let (s0, c0) = (small().core.syl_names.len(), small().core.colloq_syls.len());
    assert!(c0 > 0, "premise: the small lexicon has colloquial names");
    decode_case(|p| more(p, MAX_SYLS - s0 - c0)).unwrap();
    assert_eq!(decode_case(|p| more(p, MAX_SYLS - s0 + 1)), Err(E::SylNames), "one syllable name past the cap");
    assert_eq!(
        decode_case(|p| more(p, MAX_SYLS - s0 - c0 + 1)),
        Err(E::ColloqSyls),
        "the colloquial names past the cap"
    );
    // Invariant 7 needs 4,294,967,295 names to break: `validate` compares S + C with u32::MAX in u64, so the sum cannot wrap.
}

#[test]
fn key_and_reading_cases() {
    use LexbinError as E;
    let l = small();
    let (s, c) = (l.core.syl_names.len() as u32, l.core.colloq_syls.len() as u32);
    assert_eq!(
        parts_case(|p| {
            let i = p.readings.last().unwrap().key_off as usize;
            p.key_pool[i] = s;
        }),
        Err(E::KeyIds),
        "a main key id not under S"
    );
    assert_eq!(
        parts_case(|p| {
            let i = p.colloq.last().unwrap().key_off as usize;
            p.key_pool[i] = s + c;
        }),
        Err(E::KeyIds),
        "a colloquial key id not under S + C"
    );
    assert_eq!(parts_case(|p| p.readings[9].key_len = 0), Err(E::KeyLen), "an empty key");
    assert_eq!(parts_case(|p| p.readings[9].key_len = 65), Err(E::KeyLen), "a key of 65");
    assert_eq!(parts_case(|p| p.readings[1].key_off += 1), Err(E::KeyPool), "a key that does not follow the last");
    assert_eq!(parts_case(|p| p.key_pool.push(0)), Err(E::KeyPool), "keys that do not fill the pool");
    assert_eq!(
        parts_case(|p| {
            let (a, b) = (ri(p, &["ㄆㄚ"]), ri(p, &["ㄉㄚ"]));
            let (x, y) = (p.readings[a].key_off as usize, p.readings[b].key_off as usize);
            p.key_pool.swap(x, y);
        }),
        Err(E::KeyOrder),
        "two keys out of order"
    );
    assert_eq!(parts_case(|p| p.readings[0].start = 1), Err(E::Readings), "the first start not 0");
    assert_eq!(
        parts_case(|p| p.readings[2].start = p.readings[1].start),
        Err(E::Readings),
        "a start not after the last"
    );
    assert_eq!(
        parts_case(|p| p.readings[9].start = p.main_ents as u32),
        Err(E::Readings),
        "the last start not under main_ents"
    );
    assert_eq!(parts_case(|p| p.main_ents = p.ents.len() + 1), Err(E::Readings), "main_ents past the entries");
    assert_eq!(
        raw_case(|b| put64(b, sg(SEG_MAIN_ENTS).0, u64::MAX)),
        Err(E::Readings),
        "main_ents past the entries (u64)"
    );
    assert_eq!(parts_case(|p| p.colloq[0].start -= 1), Err(E::Colloq), "the first colloquial start not main_ents");
    assert_eq!(
        parts_case(|p| p.colloq[1].start = p.ents.len() as u32),
        Err(E::Colloq),
        "the last colloquial start past the entries"
    );
    assert_eq!(
        parts_case(|p| {
            let keep = p.colloq[0].key_off as usize;
            p.key_pool.truncate(keep);
            p.colloq.clear();
            p.colloq_syls.clear();
        }),
        Err(E::Colloq),
        "no colloquial reading, but entries after main_ents"
    );
}

/// docs/spec/lexicon-binary.md §4: keys compare by their decoded numbers, never by their little-endian bytes. Syllable 1 is before syllable 256
/// by number and after it by bytes (01 00 00 00 against 00 01 00 00): the numeric order is accepted and found, the byte order refused.
#[test]
fn keys_are_ordered_by_number_not_by_bytes() {
    let base: String = (0..300).map(|i| format!("s{i} 字 -{}\n", 1 + i % 7)).collect();
    let l = Lexicon::parse(&base).unwrap();
    let b = image_of(&l);
    let core = parse(CoreBytes::Owned(b.clone().into_boxed_slice().into())).unwrap();
    let m = Lexicon::over(Arc::new(core));
    for i in 0..300 {
        assert_eq!(m.entries(&[format!("s{i}")]).len(), 1, "s{i} found");
    }
    let mut p = shippable_parts(&l);
    let (a, z) = (ri(&p, &["s1"]), ri(&p, &["s256"]));
    assert!(
        a < z && p.key_of(&p.readings[a]) == [1] && p.key_of(&p.readings[z]) == [256],
        "premise: by number s1 (id 1) is before s256 (id 256)"
    );
    assert!(1u32.to_le_bytes() > 256u32.to_le_bytes(), "premise: by bytes 1 is after 256");
    // The byte order: the keys of s1 and s256 swapped, so the readings are sorted by bytes there and not by number.
    let (x, y) = (p.readings[a].key_off as usize, p.readings[z].key_off as usize);
    p.key_pool.swap(x, y);
    assert_eq!(check_image(&encode(p, &l.core.meta)), Err(LexbinError::KeyOrder));
}

#[test]
fn entry_cases() {
    use LexbinError as E;
    assert_eq!(raw_case(|b| b[sg(SEG_WORDS).0] = 0xff), Err(E::PoolUtf8), "the pool is not UTF-8");
    assert_eq!(parts_case(|p| p.ents[1].len = 0), Err(E::Entry), "an empty entry");
    assert_eq!(parts_case(|p| p.ents[1].off = p.words.len() as u32), Err(E::Entry), "an entry past the pool");
    assert_eq!(parts_case(|p| p.ents[1].off = u32::MAX), Err(E::Entry), "an entry past the pool (u32 overflow)");
    assert_eq!(parts_case(|p| p.ents[0].off += 1), Err(E::Entry), "an entry off a character boundary");
    assert_eq!(parts_case(|p| p.ents[0].len -= 1), Err(E::Entry), "an entry ending off a character boundary");
    assert_eq!(parts_case(|p| p.ents[0].score = f64::NAN), Err(E::Entry), "a NaN score");
    assert_eq!(parts_case(|p| p.ents[0].score = f64::INFINITY), Err(E::Entry), "an infinite score");
    assert_eq!(parts_case(|p| p.ents[1].score = -1.0), Err(E::ScoreOrder), "scores rising inside a reading");
    assert_eq!(
        parts_case(|p| p.ents[p.colloq[0].start as usize + 1].score = 0.0),
        Err(E::ScoreOrder),
        "scores rising inside a colloquial reading"
    );
    // Invariant 18: the colloquial 咋 made 你好 (two characters, one syllable), then the main entry 你 likewise.
    let at = |p: &CoreParts, w: &str| {
        p.ents.iter().find(|e| &p.words[e.off as usize..(e.off + e.len) as usize] == w).copied().unwrap()
    };
    assert_eq!(
        parts_case(|p| {
            let e = at(p, "你好");
            let i = p.ents.len() - 1;
            p.ents[i] = Ent { score: p.ents[i].score, ..e };
        }),
        Err(E::WordLen),
        "a colloquial word of two characters on one syllable"
    );
    assert_eq!(
        parts_case(|p| {
            let (e, i) = (at(p, "你好"), p.readings[ri(p, &["ㄋㄧˇ"])].start as usize);
            p.ents[i] = Ent { score: p.ents[i].score, ..e };
        }),
        Err(E::WordLen),
        "a main word of two characters on one syllable"
    );
    assert_eq!(parts_case(|p| p.base_pool = p.words.len() as u32 + 1), Err(E::BasePool));
}

#[test]
fn by_word_cases() {
    use LexbinError as E;
    assert_eq!(parts_case(|p| p.by_word[0] = p.main_ents as u32), Err(E::ByWordRange), "a colloquial entry");
    assert_eq!(parts_case(|p| p.by_word.swap(0, 1)), Err(E::ByWordOrder));
    assert_eq!(
        parts_case(|p| {
            let w = p.by_word[0];
            p.by_word[1] = w;
        }),
        Err(E::ByWordOrder),
        "a repeated word"
    );
    assert_eq!(
        parts_case(|p| {
            p.by_word.remove(3);
            let w = p.by_word.len();
            p.overlay_bits.truncate(w / 64 + 1);
            p.overlay_bits[w / 64] &= (1u64 << (w % 64)) - 1;
        }),
        Err(E::ByWordMissing)
    );
    let p = small().core.to_parts();
    let word =
        |q: u32| &p.words[p.ents[q as usize].off as usize..(p.ents[q as usize].off + p.ents[q as usize].len) as usize];
    let i = p.by_word.iter().position(|&q| word(q) == "八").unwrap();
    let low = (0..p.main_ents as u32).find(|&q| word(q) == "八" && q != p.by_word[i]).unwrap();
    assert!(p.ents[low as usize].score < p.ents[p.by_word[i] as usize].score, "premise: the other 八 scores lower");
    assert_eq!(parts_case(|p| p.by_word[i] = low), Err(E::ByWordWinner), "a by_word entry that is not the word's best");
}

#[test]
fn bit_extra_variant_and_manual_cases() {
    use LexbinError as E;
    assert_eq!(parts_case(|p| p.overlay_bits.push(0)), Err(E::OverlayBits), "one word too many");
    assert_eq!(parts_case(|p| p.overlay_bits[0] |= 1 << 40), Err(E::OverlayBits), "a bit past the words");
    assert_eq!(parts_case(|p| p.overlay_extra = vec!["".into()].into()), Err(E::OverlayExtra), "an empty word");
    assert_eq!(
        parts_case(|p| p.overlay_extra = vec!["b".into(), "a".into()].into()),
        Err(E::OverlayExtra),
        "out of order"
    );
    assert_eq!(parts_case(|p| p.overlay_extra = vec!["八".into()].into()), Err(E::OverlayExtra), "a word of by_word");
    assert_eq!(
        parts_case(|p| p.overlay_extra = (0..=MAX_OVERLAY_EXTRA).map(|i| format!("x{i:05}").into()).collect()),
        Err(E::OverlayExtra),
        "too many"
    );
    parts_case(|p| p.overlay_extra = vec!["丁".into(), "乙".into()].into()).unwrap();
    let row = |r: &str, less: &str, more: &str| VariantRow {
        reading: vec![r.to_string()],
        less: less.into(),
        more: more.into(),
    };
    let n = small().core.readings.n;
    assert_eq!(
        parts_case(|p| p.variants.push((n, row("ㄅㄚ", "吧", "八")))),
        Err(E::Variants),
        "a reading index past the readings"
    );
    assert_eq!(
        parts_case(|p| p.variants[0].1.reading = vec!["ㄇㄚ".into()]),
        Err(E::Variants),
        "a reading that is not the index's"
    );
    assert_eq!(parts_case(|p| p.variants[0].1.more = p.variants[0].1.less.clone()), Err(E::Variants), "less = more");
    assert_eq!(parts_case(|p| p.variants[0].1.less = "怕".into()), Err(E::Variants), "a word not under the reading");
    assert_eq!(
        parts_case(|p| {
            let v = p.variants[0].clone();
            p.variants.push(v);
        }),
        Err(E::Variants),
        "a repeated (reading, less)"
    );
    assert_eq!(
        parts_case(|p| {
            let r = ri(p, &["ㄅㄚ"]);
            p.variants.push((r, row("ㄅㄚ", "吧", "巴")));
        }),
        Err(E::Variants),
        "a chain (巴 is a row's less)"
    );
    assert_eq!(
        parts_case(|p| {
            let v = p.variants[0].clone();
            p.variants = vec![v; MAX_VARIANTS + 1];
        }),
        Err(E::Variants),
        "too many"
    );
    assert_eq!(
        raw_case(|b| {
            let (o, l) = sg(SEG_VARIANTS);
            b[o + l - 1] = 0xff;
        }),
        Err(E::Variants),
        "not UTF-8"
    );
    let m = |w: &str, r: &[&str]| {
        (w.chars().collect::<Vec<char>>(), r.iter().map(|s| s.to_string()).collect::<Vec<String>>())
    };
    assert_eq!(
        parts_case(|p| p.manual.words.push(m("叭叭", &["ㄅㄚ"]))),
        Err(E::Manual),
        "characters and syllables differ"
    );
    assert_eq!(parts_case(|p| p.manual.words.push(m("叭", &["ㄅㄨ"]))), Err(E::Manual), "an unknown syllable");
    assert_eq!(parts_case(|p| p.manual.words.push(m("怕", &["ㄅㄚ"]))), Err(E::Manual), "no such entry");
    assert_eq!(parts_case(|p| p.manual.words = vec![m("叭", &["ㄅㄚ"]); MAX_MANUAL + 1]), Err(E::Manual), "too many");
    let w = small().core.by_word.n;
    let cw = w.div_ceil(64);
    parts_case(|p| {
        p.curated_bits = vec![0; cw];
        p.pred_excl = vec![(0, 0)];
        p.base_mass = vec![(0, '八' as u32, f64::INFINITY, 400.0, 1.0)];
    })
    .unwrap();
    assert_eq!(
        parts_case(|p| {
            p.curated_bits.clear();
            p.pred_excl.clear();
            p.base_mass.clear();
        }),
        Err(E::CuratedBits),
        "all derived sections empty"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits.clear();
            p.pred_excl = vec![(0, 0)];
        }),
        Err(E::CuratedBits),
        "pred_excl without curated_bits"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits.clear();
            p.base_mass = vec![(0, '八' as u32, 1.0, 0.0, 1.0)];
        }),
        Err(E::CuratedBits),
        "base_mass without curated_bits"
    );
    assert_eq!(parts_case(|p| p.curated_bits = vec![0; cw + 1]), Err(E::CuratedBits), "curated_bits too long");
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.curated_bits[cw - 1] |= 1u64 << (w % 64);
        }),
        Err(E::CuratedBits),
        "curated_bits trailing bit"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.pred_excl = vec![(w as u32, 0)];
        }),
        Err(E::PredExcl),
        "pred_excl wix out of range"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.pred_excl = vec![(0, n as u32)];
        }),
        Err(E::PredExcl),
        "pred_excl reading out of range"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.pred_excl = vec![(1, 0), (1, 0)];
        }),
        Err(E::PredExcl),
        "pred_excl duplicate"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(p.syl_names.len() as u32, '八' as u32, 1.0, 0.0, 1.0)];
        }),
        Err(E::BaseMass),
        "base_mass syl out of range"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(0, 0xD800, 1.0, 0.0, 1.0)];
        }),
        Err(E::BaseMass),
        "base_mass invalid char"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(0, '八' as u32, 1.0, 0.0, 1.0), (0, '八' as u32, 1.0, 0.0, 1.0)];
        }),
        Err(E::BaseMass),
        "base_mass duplicate"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(0, '八' as u32, f64::NAN, 0.0, 1.0)];
        }),
        Err(E::BaseMass),
        "base_mass NaN plain"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(0, '八' as u32, -0.1, 0.0, 1.0)];
        }),
        Err(E::BaseMass),
        "base_mass negative plain"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(0, '八' as u32, 1.0, f64::INFINITY, 1.0)];
        }),
        Err(E::BaseMass),
        "base_mass non-finite top"
    );
    assert_eq!(
        parts_case(|p| {
            p.curated_bits = vec![0; cw];
            p.base_mass = vec![(0, '八' as u32, 1.0, 0.0, f64::INFINITY)];
        }),
        Err(E::BaseMass),
        "base_mass non-finite shifted"
    );
    assert_eq!(
        raw_case(|b| {
            let (o, _) = sg(SEG_MANUAL);
            put32(b, o, 1 << 30);
        }),
        Err(E::Manual),
        "a length past the section"
    );
    // The string caps hold while decoding, before a reading is split into syllables or a word into characters: a 1 MiB reading of '-' would
    // otherwise be a million strings.
    let dashes = |n: usize| vec![String::new(); n + 1];
    assert_eq!(
        decode_case(|p| p.manual.words.push((vec!['叭'], dashes(1 << 20)))),
        Err(E::Manual),
        "a 1 MiB manual reading"
    );
    assert_eq!(
        decode_case(|p| p.manual.words.push((vec!['叭'], dashes(MAX_KEY_LEN)))),
        Err(E::Manual),
        "a manual reading of 65 syllables (65 bytes)"
    );
    assert_eq!(
        decode_case(|p| p.manual.words.push((vec!['a'; MAX_KEY_LEN + 1], vec!["ㄅㄚ".into()]))),
        Err(E::Manual),
        "a manual word of 65 characters"
    );
    assert_eq!(
        decode_case(|p| p.manual.words.push((vec!['叭'; 100], vec!["ㄅㄚ".into()]))),
        Err(E::Manual),
        "a manual word of 300 bytes"
    );
    assert_eq!(decode_case(|p| p.variants[0].1.reading = dashes(1 << 20)), Err(E::Variants), "a 1 MiB variant reading");
    assert_eq!(
        decode_case(|p| p.variants[0].1.reading = dashes(MAX_KEY_LEN)),
        Err(E::Variants),
        "a variant reading of 65 syllables"
    );
    assert_eq!(
        decode_case(|p| p.variants[0].1.less = "a".repeat(MAX_WORD_BYTES + 1)),
        Err(E::Variants),
        "a variant word past the cap"
    );
    decode_case(|p| {
        p.manual.words.push((vec!['叭'; MAX_KEY_LEN], vec!["x".repeat(MAX_SYL_BYTES); MAX_KEY_LEN]));
        p.variants[0].1.more = "a".repeat(MAX_WORD_BYTES);
    })
    .unwrap();
}

/// docs/spec/lexicon-binary.md §4.3: text past a cap of the image (`manual`, `variants`, `overlay_extra`, the syllable names) builds no core:
/// an error, never a panic.
#[test]
fn text_past_a_cap_is_an_error() {
    let cjk = |i: usize| char::from_u32(0x4e00 + i as u32).unwrap();
    let n = 4200;
    let base: String = (0..n).map(|i| format!("ㄅㄚ {} -3\n", cjk(i))).collect::<String>() + "ㄅㄚ 龘 -2\n";
    let manual: String = (0..n).map(|i| format!("ㄇㄚ\t{}\t-5\tmanual\n", cjk(i))).collect();
    assert_eq!(
        Lexicon::parse_layers(&base, &[(&manual, OverlayLayer::Overlay)], None).err(),
        Some(Error::LexiconCap(LexbinError::Manual)),
        "4,200 manual rows"
    );
    let variants: String = (0..n).map(|i| format!("ㄅㄚ\t{}\t龘\tx\n", cjk(i))).collect();
    assert_eq!(
        Lexicon::parse_layers(&base, &[], Some(&VariantOrder::parse(&variants).unwrap())).err(),
        Some(Error::LexiconCap(LexbinError::Variants)),
        "4,200 variant rows"
    );
    let extra: String = (0..n).map(|i| format!("ㄇㄚ\t{0}{0}\t-5\tcolloq\n", cjk(i))).collect();
    assert_eq!(
        Lexicon::parse_layers(&base, &[(&extra, OverlayLayer::Overlay)], None).err(),
        Some(Error::LexiconCap(LexbinError::OverlayExtra)),
        "4,200 overlay_extra words"
    );
    let syls: String = (0..MAX_SYLS).map(|i| format!("x{i} 八 -3\n")).collect();
    assert_eq!(
        Lexicon::parse_layers(&(syls + "ㄅㄚ 八 -3\n"), &[], None).err(),
        Some(Error::LexiconCap(LexbinError::SylNames)),
        "MAX_SYLS + 1 syllable names"
    );
}
