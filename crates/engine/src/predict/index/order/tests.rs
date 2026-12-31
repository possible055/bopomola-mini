// Adapted from Nanako0129/BopoMola v1.4.0 core/src/predidx/order/tests.rs (Apache-2.0) for Mini.
use super::super::tests::{BASE, OVERLAY, Parts, Rng, Toy, put32, put64, seg, toy, toy_lm_plain, toy_lm_with, toy_of};
use super::super::{Bind, SEG_ORDER};
use super::*;
use crate::lm::Profile;
use crate::predict::IndexCore;

fn odd_text() -> String {
    let long = |n: usize| (vec!["ㄇㄚ"; n].join("-"), "馬".repeat(n));
    let ((r31, w31), (r32, w32)) = (long(31), long(32));
    format!(
        "{BASE}ㄅㄚ˙ 吧 -3.3\n˙ㄅㄚ 罷 -3.2\n{r31} {w31} -7\n{r32} {w32} -7\nㄈㄚ 琺 -5\nㄈㄚˋ 琺 -4.5\nㄇㄚ-ㄆㄧ 馬皮 -5\nㄇㄚ-ㄆㄧˊ 馬脾 -5\nㄅㄚ-ㄇㄚ 八馬 -5\nㄇㄚˇ-ㄇㄚ 馬媽 -5.5\n"
    )
}

fn against_the_definitions(idx: &IndexCore, base: &crate::Lexicon, lm: &Lm) {
    let (ents, rd) = idx.tables();
    let ents: Vec<Ent> = ents.iter().collect();
    let (t, res) = (idx.order().sections(), &idx.order().res);
    let sec = |i: usize| &t.bytes[t.at[i].0..t.at[i].0 + t.at[i].1];
    let (lv, sv) = (base.startup_view(), lm.startup_view());
    let syls_of = |e: &Ent| -> Vec<(Vec<char>, Option<char>)> {
        base.reading_syllables(rd.get(e.rd as usize) as usize)
            .iter()
            .map(|s| crate::predict::parse_syl(s).map(|y| (y.chars, y.tone)).unwrap())
            .collect()
    };
    let keys: Vec<_> = ents.iter().map(syls_of).collect();
    let mut order: Vec<usize> = (0..ents.len()).collect();
    order.sort_by(|&a, &b| keys[a].cmp(&keys[b]).then(a.cmp(&b)));
    let mut place = vec![0u32; ents.len()];
    let all: Vec<(Vec<char>, Option<char>)> = {
        let mut v: Vec<_> =
            base.syllables().iter().filter_map(|s| crate::predict::parse_syl(s)).map(|y| (y.chars, y.tone)).collect();
        v.sort();
        v.dedup();
        v
    };
    assert!(
        (0..res.sids.len()).map(|s| (res.sids.symbols(s).to_vec(), res.sids.keys[s].2)).eq(all.iter().cloned()),
        "syllables differ"
    );
    assert!(
        all.iter().enumerate().all(|(i, k)| res.sids.find(&k.0, k.1) == Some(i))
            && res.sids.find(&['x'], None).is_none()
    );
    for (i, &pos) in order.iter().enumerate() {
        place[pos] = i as u32;
        assert_eq!(le32(sec(RX), 4 * i) as usize, pos, "rx[{i}]");
        let second = keys[pos].get(1).map_or(0, |y| all.binary_search(y).unwrap() + 1);
        assert_eq!(le16(sec(S2), 2 * i) as usize, second | (ents[pos].wlen.min(31) as usize * 2048), "s2[{i}]");
    }
    let read = |at: At| -> Vec<(u32, Option<u64>)> {
        match at.find() {
            Found::None => vec![],
            Found::One(p) => vec![(p, None)],
            Found::Several(k) => (le32(sec(MULTI_OFF), 4 * k as usize)..le32(sec(MULTI_OFF), 4 * k as usize + 4))
                .map(|j| (le32(sec(MULTI), 12 * j as usize), Some(le64(sec(MULTI), 12 * j as usize + 4))))
                .collect(),
        }
    };
    let mut ids = vec![At::NONE; lm.vocab_len()];
    for wix in 0..base.core_word_count() as u32 {
        let of: Vec<usize> = (0..ents.len()).filter(|&p| ents[p].wix == wix).collect();
        let at = At(le32(sec(WORD_AT), 4 * wix as usize));
        let got = read(at);
        assert_eq!(
            got.iter().map(|x| x.0).collect::<Vec<_>>(),
            of.iter().map(|&p| place[p]).collect::<Vec<_>>(),
            "word {wix}"
        );
        got.iter()
            .zip(&of)
            .filter_map(|(x, &p)| x.1.map(|c| (c, p)))
            .for_each(|(c, p)| assert_eq!(c, ents[p].lp.to_bits()));
        let Some(&best) = of.first() else { continue };
        assert_eq!(at.len(), ents[best].wlen.min(31));
        if ents[best].wid != u32::MAX {
            ids[ents[best].wid as usize] = at;
            let r = Rec::from_le(sec(REC)[26 * ents[best].wid as usize..][..26].try_into().unwrap());
            assert_eq!(r.lp.to_bits(), if of.len() == 1 { ents[best].lp.to_bits() } else { 0 });
        }
    }
    let kn = lm.kn_sha256().is_some();
    for (id, &at) in ids.iter().enumerate() {
        let r = Rec::from_le(sec(REC)[26 * id..][..26].try_into().unwrap());
        assert_eq!(r.at, at, "record {id}");
        let class = lm.class_emit(Some(id as u32));
        assert_eq!((r.side.class != 0xFFFF).then_some((r.side.class as usize, r.side.emit)), class);
        assert_eq!(r.side.np1 != 0, kn);
    }
    let mut vocab: Vec<_> = lm.test_contexts_by_kind(lm.vocab_len()).into_iter().flatten().collect();
    vocab.sort_unstable();
    assert_eq!(vocab.len() + 2, lm.vocab_len());
    let contexts: Vec<_> = ["<s>", "no such word"].into_iter().chain(vocab.iter().map(String::as_str)).collect();
    let most = sv.class_most();
    for (i, &pos) in order.iter().enumerate() {
        let (e, w) = (&ents[pos], (ents[pos].wid != u32::MAX).then_some(ents[pos].wid));
        for (k, p) in [Profile::Chat, Profile::Formal].into_iter().enumerate() {
            let q = le16(sec(UB), 4 * i + 2 * k);
            let bound = res.scale[k].value(q);
            let exact = lm.unseen_most_of(lm.unigram_back_both(w, e.lp), lm.class_emit(w), e.lp, &most)[k];
            assert!(bound >= exact && bound <= exact + 3.0 * res.scale[k].step, "bound {i}: {bound} for {exact}");
            assert!(res.ub_most[i / UB_BLOCK][k] >= q);
            for &v in &contexts {
                let s = lm.pred_ctx(v).word_by_id_found(lm, lm.scoring(p), w, None, e.lp);
                assert!(
                    s <= bound + p.lambda() * lm.plain_ctx(lm.context_of(v)).back.log10(),
                    "entry {i}: {s} over {bound}"
                );
            }
        }
    }
    for (b, m) in res.ub_most.iter().enumerate() {
        let of = |k: usize| {
            (b * UB_BLOCK..((b + 1) * UB_BLOCK).min(ents.len())).map(|i| le16(sec(UB), 4 * i + 2 * k)).max().unwrap()
        };
        assert_eq!(*m, [of(0), of(1)]);
    }
    let mut prefixes: Vec<Vec<char>> =
        keys.iter().flat_map(|k| (1..=k[0].0.len()).map(|j| k[0].0[..j].to_vec())).collect();
    prefixes.sort();
    prefixes.dedup();
    assert!(res.prefixes == prefixes, "first-syllable prefixes differ");
    let mut chars: Vec<Option<char>> = vocab.iter().map(|word| word.chars().next()).collect();
    chars.dedup();
    assert_eq!(res.char_start.len(), chars.len() + 1);
    for g in 0..prefixes.len() + all.len() {
        let inside = |pos: usize| {
            if g < prefixes.len() {
                keys[pos][0].0.starts_with(&prefixes[g])
            } else {
                keys[pos][0] == all[g - prefixes.len()]
            }
        };
        let (mut head, mut classes, mut met, mut fc) =
            (PrefixTabHead::default(), vec![0.0; lm.class_slots()], Vec::new(), Vec::new());
        for (_, e) in ents.iter().enumerate().filter(|(pos, _)| inside(*pos)) {
            if met.contains(&e.wix) {
                continue;
            }
            met.push(e.wix);
            let w = (e.wid != u32::MAX).then_some(e.wid);
            head.put(true, lm.unigram_back_both(w, e.lp), lm.class_emit(w), &mut |cw, x| classes[cw] += x);
            if w.is_some() {
                let c = lv.word_by_wix(e.wix).chars().next();
                fc.push(chars.iter().position(|x| *x == c).unwrap() as u16);
            }
        }
        assert_eq!(sec(SUM_HEAD)[56 * g..56 * g + 56], head.to_le(), "sums of group {g}");
        let (a, z) = (le32(sec(SUM_OFF), 4 * g) as usize, le32(sec(SUM_OFF), 4 * g + 4) as usize);
        let got: Vec<(u16, u64)> =
            (a..z).map(|j| (le16(sec(SUM_CLS), 10 * j), le64(sec(SUM_CLS), 10 * j + 2))).collect();
        assert_eq!(
            got,
            classes
                .iter()
                .enumerate()
                .filter(|c| *c.1 != 0.0)
                .map(|(cw, x)| (cw as u16, x.to_bits()))
                .collect::<Vec<_>>()
        );
        fc.sort_unstable();
        fc.dedup();
        assert_eq!(
            res.fc_list[res.fc_off[g] as usize..res.fc_off[g + 1] as usize],
            fc,
            "first characters of group {g}"
        );
        if g >= prefixes.len() {
            let s = g - prefixes.len();
            assert_eq!(
                (res.sid_at[s]..res.sid_at[s + 1]).map(|i| order[i as usize]).collect::<Vec<_>>(),
                order.iter().copied().filter(|&p| inside(p)).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn every_section_holds_what_its_definition_says() {
    for (name, text, lm) in [
        ("order-toy", BASE.to_string(), toy_lm_with(2)),
        ("order-odd", odd_text(), toy_lm_with(2)),
        ("order-plain", odd_text(), toy_lm_plain()),
    ] {
        let t = toy_of(name, &text, lm);
        against_the_definitions(&t.built, &t.base, &t.lm);
        against_the_old_tables(&t.built, &t.lm);
        t.built.check_derived(&t.lm).unwrap();
        if name != "order-toy" {
            let res = &t.built.order().res;
            let sid = |c: &str, tone| res.sids.find(&c.chars().collect::<Vec<_>>(), tone).unwrap();
            let entries = |s: usize| res.sid_at[s + 1] - res.sid_at[s];
            assert_eq!(
                (entries(sid("ㄅㄚ", Some('˙'))), entries(sid("ㄆㄧ", None))),
                (2, 0),
                "two spellings of a syllable, a syllable no word starts with"
            );
            let s = t.built.order().sections();
            let at = |w: &str| At(le32(&s.bytes, s.at[WORD_AT].0 + 4 * t.base.find_wix(w).unwrap() as usize));
            assert_eq!((at(&"馬".repeat(31)).len(), at(&"馬".repeat(32)).len(), at("八馬").len()), (31, 31, 2));
            assert!(
                t.lm.word_id("琺").is_none() && matches!(at("琺").find(), Found::Several(_)),
                "two readings without a model id"
            );
        }
    }
}

#[test]
fn random_small_lexicons_hold_what_the_definitions_say() {
    let mut rng = Rng(0x05de_0001);
    let syls = ["ㄅㄚ", "ㄅㄚˋ", "ㄅㄞ", "ㄅ", "ㄇㄚ", "ㄇㄚ˙", "ㄉㄧㄚ", "ㄉㄧ", "ㄉㄚˇ"];
    let words = ["八", "媽", "馬", "大", "打", "的", "巴", "叭", "一", "丁"];
    for k in 0..40 {
        let mut rows = std::collections::BTreeMap::new();
        for _ in 0..5 + rng.below(60) {
            let n = 1 + rng.below(3);
            let pick = |rng: &mut Rng, from: &[&str]| from[rng.below(from.len())].to_string();
            let (r, w): (Vec<String>, Vec<String>) =
                (0..n).map(|_| (pick(&mut rng, &syls), pick(&mut rng, &words))).unzip();
            let (r, w) = (r.join("-"), w.concat());
            if !BASE.contains(&format!("{r} {w} ")) && !OVERLAY.contains(&format!("{r}\t{w}\t")) {
                rows.insert((r, w), 2 + rng.below(4));
            }
        }
        let lm = if k % 2 == 0 { toy_lm_with(2) } else { toy_lm_plain() };
        let t = toy_of(
            &format!("order-random-{k}"),
            &format!("{BASE}{}", rows.into_iter().map(|((r, w), lp)| format!("{r} {w} -{lp}\n")).collect::<String>()),
            lm,
        );
        against_the_definitions(&t.built, &t.base, &t.lm);
        t.built.check_derived(&t.lm).unwrap();
    }
}

pub(in super::super) fn against_the_old_tables(idx: &IndexCore, lm: &Lm) {
    let (t, res) = (idx.order().sections(), &idx.order().res);
    let sec = |i: usize| &t.bytes[t.at[i].0..t.at[i].0 + t.at[i].1];
    let old = idx.sums_by_bucket(lm);
    assert!(res.prefixes.iter().eq(old.iter().map(|x| &x.0)), "prefix keys differ");
    for (g, (_, head, classes)) in old.iter().enumerate() {
        assert_eq!(sec(SUM_HEAD)[56 * g..56 * g + 56], head.to_le(), "group {g}");
        let (a, z) = (le32(sec(SUM_OFF), 4 * g) as usize, le32(sec(SUM_OFF), 4 * g + 4) as usize);
        assert_eq!(
            (a..z).map(|j| (le16(sec(SUM_CLS), 10 * j), le64(sec(SUM_CLS), 10 * j + 2))).collect::<Vec<_>>(),
            classes.iter().map(|c| (c.0, c.1.to_bits())).collect::<Vec<_>>(),
            "group {g}"
        );
    }
}

fn bad(t: &Toy, section: usize, f: impl FnOnce(&mut [u8])) -> Option<E> {
    t.raw(|b| {
        let (off, len) = seg(b, SEG_ORDER + section);
        f(&mut b[off..off + len]);
    })
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn a_bad_file_for_every_check() {
    let t = toy_of("order-bad", &odd_text(), toy_lm_with(2));
    let s = t.built.order().sections();
    let sec = |i: usize| s.bytes[s.at[i].0..s.at[i].0 + s.at[i].1].to_vec();
    let swap = |b: &mut [u8], i: usize, j: usize, n: usize| (0..n).for_each(|k| b.swap(i * n + k, j * n + k));
    let n = s.at[RX].1 / 4;
    assert_eq!(bad(&t, REC, |_| ()), None, "the unchanged file loads");

    for i in [REC, WORD_AT, RX, UB, S2] {
        let mut p = Parts::of(&t.built, &t.capped);
        let cut = p.order.at[i];
        p.order.at[i].1 = cut.1 - ELEM[i];
        assert_eq!(t.load(p.image(&Bind::of(&t.base, &t.lm))).err(), Some(E::OrderLen), "section {i}");
    }
    for pos in [n as u32, u32::MAX] {
        assert_eq!(bad(&t, RX, |b| put32(b, 0, pos)), Some(E::OrderRange));
    }
    assert_eq!(
        bad(&t, RX, |b| {
            let v = le32(b, 0);
            put32(b, 4, v)
        }),
        Some(E::ReadingOrder)
    );
    assert_eq!(bad(&t, RX, |b| swap(b, 0, n - 1, 4)), Some(E::ReadingOrder));
    let (rx, s2) = (sec(RX), sec(S2));
    let ents = t.built.tables().0;
    let rd = |i: usize| ents.get(le32(&rx, 4 * i) as usize).rd;
    let same = (1..n).find(|&i| rd(i - 1) == rd(i)).expect("premise: a reading with two entries");
    assert_eq!(
        bad(&t, RX, |b| swap(b, same - 1, same, 4)),
        Some(E::ReadingOrder),
        "the entries of a reading out of index order"
    );
    for i in [0, n / 2, n - 1] {
        assert_eq!(bad(&t, S2, |b| put16(b, 2 * i, le16(&s2, 2 * i) ^ 1)), Some(E::SecondSyllable));
        assert_eq!(bad(&t, S2, |b| put16(b, 2 * i, le16(&s2, 2 * i) ^ 1 << 11)), Some(E::SecondSyllable));
    }
    assert_eq!(bad(&t, WORD_AT, |b| b.fill(0)), Some(E::WordAt));
    let word_at = sec(WORD_AT);
    let wix = |w: &str| t.base.find_wix(w).unwrap() as usize;
    let (one, two) = (wix("媽"), wix("琺"));
    let (Found::One(place), Found::Several(list)) =
        (At(le32(&word_at, 4 * one)).find(), At(le32(&word_at, 4 * two)).find())
    else {
        panic!("premise: 媽 has one entry, 琺 two")
    };
    for v in [le32(&word_at, 4 * one) + 1, n as u32 | 1 << 26, le32(&word_at, 4 * one) ^ 1 << 26] {
        assert_eq!(bad(&t, WORD_AT, |b| put32(b, 4 * one, v)), Some(E::WordAt), "{v:x} for {place}");
    }
    assert_eq!(
        bad(&t, WORD_AT, |b| put32(b, 4 * two, u32::MAX)),
        Some(E::WordLists),
        "a word with entries said to have none"
    );
    assert_eq!(
        bad(&t, WORD_AT, |b| put32(b, 4 * two, le32(&word_at, 4 * two) + 1)),
        Some(E::WordLists),
        "a list out of turn"
    );
    let off = sec(MULTI_OFF);
    let at = le32(&off, 4 * list as usize) as usize;
    assert_eq!(bad(&t, MULTI, |b| swap(b, at, at + 1, 12)), Some(E::WordLists), "not best first");
    assert_eq!(
        bad(&t, MULTI, |b| b.copy_within(12 * at..12 * at + 12, 12 * at + 12)),
        Some(E::WordLists),
        "one entry twice, another missing"
    );
    assert_eq!(bad(&t, MULTI, |b| put32(b, 12 * at, n as u32)), Some(E::WordAt));
    for byte in 4..12 {
        assert_eq!(bad(&t, MULTI, |b| b[12 * at + byte] ^= 1), Some(E::EntryScore), "byte {byte} of a list's score");
    }
    assert_eq!(bad(&t, MULTI_OFF, |b| put32(b, 0, 1)), Some(E::WordLists));
    for offset in [0, u32::MAX] {
        assert_eq!(bad(&t, MULTI_OFF, |b| put32(b, 4, offset)), Some(E::WordLists));
    }
    assert_eq!(bad(&t, REC, |b| b.fill(0)), Some(E::RecordAt));
    let rec = sec(REC);
    let id = t.lm.word_id("媽").unwrap() as usize;
    assert_eq!(
        bad(&t, REC, |b| put32(b, 26 * id, le32(&rec, 26 * id) ^ 1 << 26)),
        Some(E::RecordAt),
        "a length one off"
    );
    assert_eq!(bad(&t, REC, |b| put32(b, 26 * id, u32::MAX)), Some(E::RecordAt), "none for a word with an entry");
    assert_eq!(bad(&t, REC, |b| put32(b, 0, le32(&rec, 26 * id))), Some(E::RecordAt), "an entry for the marker `<s>`");
    for byte in 10..18 {
        assert_eq!(bad(&t, REC, |b| b[26 * id + byte] ^= 1), Some(E::EntryScore), "byte {byte} of a record's score");
        assert_eq!(
            bad(&t, REC, |b| b[byte] ^= 1 << 7),
            Some(E::EntryScore),
            "a score for a word without an entry, byte {byte}"
        );
    }
    let several = t.lm.word_id("打").unwrap() as usize;
    assert_eq!(
        bad(&t, REC, |b| put16(b, 26 * several + 10, 1)),
        Some(E::EntryScore),
        "a score where the list has them"
    );
    for at in [4, 8, 18, 25] {
        assert_eq!(bad(&t, REC, |b| b[26 * id + at] ^= 1), Some(E::RecordSide), "byte {at}");
    }
    let starts = sec(CHAR_START);
    for (i, v) in
        [(1, le32(&starts, 4) + 1), (0, 0), (0, 1), (0, 3), (starts.len() / 4 - 1, t.lm.vocab_len() as u32 - 1)]
    {
        assert_eq!(bad(&t, CHAR_START, |b| put32(b, 4 * i, v)), Some(E::CharStart), "start {i} at {v}");
    }
    let list = sec(FC_LIST);
    assert_eq!(bad(&t, FC_LIST, |b| put16(b, 0, le16(&list, 0) + 1)), Some(E::FirstChars));
    for more in [true, false] {
        let mut p = Parts::of(&t.built, &t.capped);
        let fc: Vec<u8> = if more { [&list[..], &[0, 0]].concat() } else { list[..list.len() - 2].to_vec() };
        let at = p.order.bytes.len();
        p.order.bytes.extend(&fc);
        p.order.at[FC_LIST] = (at, fc.len());
        let last = p.order.at[FC_OFF].0 + p.order.at[FC_OFF].1 - 4;
        let v = list.len() as u32 / 2;
        for o in (p.order.at[FC_OFF].0..=last).step_by(4).filter(|&o| le32(&s.bytes, o) == v) {
            put32(&mut p.order.bytes, o, if more { v + 1 } else { v - 1 });
        }
        assert_eq!(t.load(p.image(&Bind::of(&t.base, &t.lm))).err(), Some(E::FirstChars), "more: {more}");
    }
    assert_eq!(bad(&t, FC_OFF, |b| put32(b, 0, 1)), Some(E::FirstChars));
    assert_eq!(bad(&t, SUM_OFF, |b| put32(b, 0, 1)), Some(E::SumOffsets));
    assert_eq!(bad(&t, SUM_OFF, |b| put32(b, 4, u32::MAX)), Some(E::SumOffsets));
    let end = s.at[SUM_OFF].1 - 4;
    assert_eq!(
        bad(&t, SUM_OFF, |b| {
            let v = le32(b, end);
            put32(b, end, v - 1)
        }),
        Some(E::SumOffsets)
    );
    assert_eq!(
        bad(&t, SUM_CLS, |b| put16(b, 0, t.lm.class_slots() as u16)),
        Some(E::SumClass),
        "as many as there are classes"
    );
    assert_eq!(bad(&t, SUM_CLS, |b| b[2..10].copy_from_slice(&f64::NAN.to_le_bytes())), Some(E::SumValue));
    for score in [f64::NAN, f64::INFINITY] {
        assert_eq!(bad(&t, SUM_HEAD, |b| put64(b, 8, score.to_bits())), Some(E::SumValue));
    }
    assert_eq!(bad(&t, SUM_HEAD, |b| b[..8].copy_from_slice(&(n as u64 + 1).to_le_bytes())), Some(E::SumValue));
    assert_eq!(bad(&t, UB, |b| put16(b, 0, 0)), None);
    let src_check = |f: &dyn Fn(&mut Sections)| {
        let mut s = t.built.order().sections();
        f(&mut s);
        t.built.check_derived_of(&s, &t.lm).err()
    };
    assert_eq!(src_check(&|_| ()), None);
    assert_eq!(
        src_check(&|s| {
            let at = s.at[UB].0;
            let v = le16(&s.bytes, at);
            put16(&mut s.bytes, at, v - 1)
        }),
        Some(E::BoundValue)
    );
    assert_eq!(
        src_check(&|s| {
            let at = s.at[SUM_HEAD].0 + 8;
            s.bytes[at] ^= 1
        }),
        Some(E::SumValue)
    );
    assert_eq!(
        src_check(&|s| {
            let at = s.at[SUM_CLS].0 + 2;
            s.bytes[at] ^= 1
        }),
        Some(E::SumValue)
    );
}

#[test]
fn groups_of_first_characters_are_whole() {
    let words = ["<s>", "</s>", "八", "八馬", "大", "打", "打大", "馬"];
    let lm = Lm::parse(&crate::lm::tests::lm_bytes(&words, &[2; 8], &[(0, 1, &[(2, 1)])])).unwrap();
    let t = toy_of("order-groups", &odd_text(), lm);
    assert_eq!(*t.built.order().res.char_start, [2, 4, 5, 7, 8]);
    against_the_definitions(&t.built, &t.base, &t.lm);
    for starts in [vec![2, 3, 4, 5, 7, 8], vec![2, 5, 7, 8], vec![2, 4, 5, 8], vec![2, 4, 5, 7], vec![2]] {
        let mut p = Parts::of(&t.built, &t.capped);
        let at = p.order.bytes.len();
        p.order.bytes.extend(starts.iter().flat_map(|x: &u32| x.to_le_bytes()));
        p.order.at[CHAR_START] = (at, 4 * starts.len());
        assert_eq!(t.load(p.image(&Bind::of(&t.base, &t.lm))).err(), Some(E::CharStart), "{starts:?}");
    }
}

#[test]
fn more_syllables_than_the_numbers_hold_are_refused() {
    let syl = |i: u32| Some(Syl { chars: vec![char::from_u32(0x4E00 + i).unwrap()], tone: None });
    assert_eq!(Sids::new(&(0..2047).map(syl).collect::<Vec<_>>()).unwrap().len(), 2047);
    assert_eq!(Sids::new(&(0..2048).map(syl).collect::<Vec<_>>()).err(), Some(E::Limits));
    assert_eq!(s2_of(Some(2046), 40), u16::MAX);
    for at in [At::new(Found::Several(At::LOW - 1), 99), At::new(Found::One(At::LOW - 1), 31)] {
        assert_ne!(at, At::NONE);
        assert_ne!(at.find(), Found::None);
    }
    assert_eq!((At::NONE.find(), At::new(Found::None, 3)), (Found::None, At::NONE));
}

#[test]
fn a_file_built_in_memory_and_one_read_back_are_one() {
    let t = toy("order-same");
    let loaded = t.load(t.image.clone()).unwrap();
    let (a, b) = (t.built.order().sections(), loaded.index().unwrap().order().sections());
    assert_eq!((a.bytes, a.at, a.scale), (b.bytes, b.at, b.scale));
}
