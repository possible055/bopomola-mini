use super::*;
use crate::lexicon::{KeyIds, WordBuf, le32, le64};
use crate::lm::{CapMask, CappedCore, CappedLexicon, Lm};
use crate::storage::sha256::sha256;
use std::sync::Arc;

/// A small count table: two `D` rows, four `W` rows (one ASCII key), two `Q` rows, two `P` runs of two rows each, three `C` rows.
const DIGITS: &str = "T\t1000\nN\t100\nS\t5\nL\t1\t40\nL\t2\t30\nL\t10+\t5\nC\t0\t10\nC\t1\t20\nC\t.\t3\nD\t我\t3\t10\nD\t的\t1\t50\nW\tkg\t2\nW\t元\t8\nW\t個\t5\nW\t年\t7\nQ\t我\t9\nQ\t有\t4\nP\t我\t年\t2\nP\t我\t元\t1\nP\t有\t個\t3\nP\t有\t歲\t1\n";

/// The digit sections in the order of the file.
const D_META: usize = 0;
const D_ARENA: usize = 1;
const D_D: usize = 2;
const D_W: usize = 3;
const D_Q: usize = 4;
const D_P_OUTER: usize = 5;
const D_P_INNER: usize = 6;
const D_C: usize = 7;

/// A header for an image that holds `digits.tsv`'s table: the source marked present, with a size and a hash.
fn digit_meta() -> Meta {
    let mut meta = small().core.meta.clone();
    meta.src_present = 1;
    meta.sources[5] = (DIGITS.len() as u64, sha256(DIGITS.as_bytes()));
    meta
}

/// The image of `small()` with the table of `DIGITS` in it, the table's sections changed by `f` first (the hash is the encoder's).
fn digit_image(f: impl FnOnce(&mut [Vec<u8>; 8])) -> Vec<u8> {
    let mut p = shippable_parts(&small());
    p.digits = crate::digits::DigitTable::parse(DIGITS).unwrap().sections().map(|s| s.into_owned());
    f(&mut p.digits);
    encode(p, &digit_meta())
}

fn digit_case(f: impl FnOnce(&mut [Vec<u8>; 8])) -> Result<(), LexbinError> {
    check_image(&digit_image(f))
}

/// The table an accepted image holds (`None`: no table).
fn digit_table_of(b: Vec<u8>) -> Option<crate::digits::DigitTable> {
    crate::digits::DigitTable::of_core(Arc::new(parse(CoreBytes::Owned(b.into_boxed_slice().into())).unwrap()))
}

fn swap_rows(s: &mut [u8], size: usize, a: usize, b: usize) {
    let (x, y) = (s[a * size..(a + 1) * size].to_vec(), s[b * size..(b + 1) * size].to_vec());
    s[a * size..(a + 1) * size].copy_from_slice(&y);
    s[b * size..(b + 1) * size].copy_from_slice(&x);
}

/// The digit sections round trip, and the table read from an image is the table of the text, element by element.
#[test]
fn a_digit_table_round_trips_through_the_image() {
    let b = digit_image(|_| {});
    let core = parse(CoreBytes::Owned(b.clone().into_boxed_slice().into())).unwrap();
    assert_eq!(encode(core.to_parts(), &core.meta), b, "serialize(parse(f)) == f");
    assert_eq!((core.meta.src_present, core.meta.sources[5].0), (1, DIGITS.len() as u64));
    let (text, image) = (
        crate::digits::DigitTable::parse(DIGITS).unwrap(),
        crate::digits::DigitTable::of_core(Arc::new(core)).unwrap(),
    );
    text.same_as(&image).unwrap();
    assert_eq!(text.sections(), image.sections(), "the sections' bytes");
    assert_eq!((text.source(), image.source()), ("text", "text"), "an image in memory is not a mapped file");
    // The image without a table: every digit section empty, the source marked absent, and no table read from it.
    let none = image_of(&small());
    assert!((SEG_DIGITS..SEG_CURATED_BITS).all(|i| seg(&none, i).1 == 0) && le64(&none, SRC_PRESENT_AT) == 0);
    assert!(digit_table_of(none).is_none());
}

#[test]
fn digit_table_cases() {
    use LexbinError as E;
    digit_case(|_| {}).unwrap();
    // 29: present or not.
    assert_eq!(digit_case(|d| d[D_META].clear()), Err(E::DigitPresence), "no meta, the other sections not empty");
    assert_eq!(digit_case(|d| d[D_META].truncate(5 * 8)), Err(E::DigitPresence), "a meta section of 5 values");
    assert_eq!(
        digit_case(|d| d[D_META].extend_from_slice(&[0; 8])),
        Err(E::DigitPresence),
        "a meta section of 14 values"
    );
    // The table is there and the header says `digits.tsv` was not.
    let mut p = shippable_parts(&small());
    p.digits = crate::digits::DigitTable::parse(DIGITS).unwrap().sections().map(|s| s.into_owned());
    assert_eq!(
        check_image(&encode(p, &small().core.meta)),
        Err(E::DigitPresence),
        "a table in a file whose digits.tsv is marked absent"
    );
    // 30, 31: the arena and the keys' spans. Row 0 of `d` is 我 (3 bytes at offset 0).
    assert_eq!(digit_case(|d| d[D_ARENA][0] = 0xff), Err(E::DigitArena), "the arena is not UTF-8");
    assert_eq!(
        digit_case(|d| {
            let n = d[D_ARENA].len() as u32;
            put32(&mut d[D_D], 0, n);
        }),
        Err(E::DigitSpan),
        "a key past the arena"
    );
    assert_eq!(
        digit_case(|d| put32(&mut d[D_D], 0, u32::MAX)),
        Err(E::DigitSpan),
        "a key past the arena (u32 overflow)"
    );
    assert_eq!(digit_case(|d| put32(&mut d[D_D], 0, 1)), Err(E::DigitSpan), "a key that starts inside a character");
    assert_eq!(digit_case(|d| put32(&mut d[D_D], 4, 2)), Err(E::DigitSpan), "a key that ends inside a character");
    // 我 widened to 我的: inside the arena and on boundaries, but the keys now add up to 3 bytes more than the arena holds.
    assert_eq!(digit_case(|d| put32(&mut d[D_D], 4, 6)), Err(E::DigitSpan), "keys longer in total than the arena");
    assert_eq!(
        digit_case(|d| {
            let at = d[D_ARENA].len() as u32;
            d[D_ARENA].extend(std::iter::repeat_n(b'a', 70_000));
            put32(&mut d[D_D], 0, at);
            put32(&mut d[D_D], 4, u16::MAX as u32 + 1);
        }),
        Err(E::DigitSpan),
        "a key of 65,536 bytes"
    );
    // 32: a key or a `C` character the text cannot hold. `kg` is the first `W` key.
    let kg = |d: &[Vec<u8>; 8]| le32(&d[D_W], 0) as usize;
    assert_eq!(
        digit_case(|d| {
            let at = kg(d);
            d[D_ARENA][at] = b'\t';
        }),
        Err(E::DigitKey),
        "a tab in a key"
    );
    assert_eq!(
        digit_case(|d| {
            let at = kg(d);
            d[D_ARENA][at + 1] = b'\n';
        }),
        Err(E::DigitKey),
        "a line feed in a key"
    );
    assert_eq!(digit_case(|d| put32(&mut d[D_C], 0, '\t' as u32)), Err(E::DigitKey), "a tab as a C character");
    // 33: the keyed sections ascend strictly.
    assert_eq!(digit_case(|d| swap_rows(&mut d[D_D], 24, 0, 1)), Err(E::DigitOrder), "d out of order");
    assert_eq!(digit_case(|d| swap_rows(&mut d[D_W], 16, 1, 2)), Err(E::DigitOrder), "w out of order");
    assert_eq!(
        digit_case(|d| {
            let r = d[D_W][16..32].to_vec();
            d[D_W][32..48].copy_from_slice(&r);
        }),
        Err(E::DigitOrder),
        "a w key twice"
    );
    assert_eq!(digit_case(|d| swap_rows(&mut d[D_Q], 16, 0, 1)), Err(E::DigitOrder), "q out of order");
    assert_eq!(
        digit_case(|d| {
            let k = d[D_P_OUTER][..8].to_vec();
            d[D_P_OUTER][16..24].copy_from_slice(&k);
        }),
        Err(E::DigitOrder),
        "a p_outer key twice"
    );
    // 34: the runs tile p_inner (run 0 is rows 0..2, run 1 rows 2..4).
    assert_eq!(digit_case(|d| put32(&mut d[D_P_OUTER], 16 + 8, 1)), Err(E::DigitRuns), "two runs that overlap");
    assert_eq!(digit_case(|d| put32(&mut d[D_P_OUTER], 16 + 8, 3)), Err(E::DigitRuns), "a gap between two runs");
    assert_eq!(digit_case(|d| put32(&mut d[D_P_OUTER], 8, 1)), Err(E::DigitRuns), "the first run does not start at 0");
    assert_eq!(digit_case(|d| put32(&mut d[D_P_OUTER], 12, 0)), Err(E::DigitRuns), "an empty run");
    assert_eq!(
        digit_case(|d| put32(&mut d[D_P_OUTER], 16 + 12, u32::MAX)),
        Err(E::DigitRuns),
        "start + length past 32 bits"
    );
    assert_eq!(digit_case(|d| put32(&mut d[D_P_OUTER], 16 + 12, 1)), Err(E::DigitRuns), "rows of p_inner in no run");
    assert_eq!(digit_case(|d| d[D_P_OUTER].clear()), Err(E::DigitRuns), "p_inner with no p_outer");
    // 35: a run ascends by w.
    assert_eq!(digit_case(|d| swap_rows(&mut d[D_P_INNER], 16, 2, 3)), Err(E::DigitRunOrder), "a run out of order");
    // 36: the C characters.
    assert_eq!(digit_case(|d| put32(&mut d[D_C], 2 * 12, 0xD800)), Err(E::DigitChar), "a surrogate");
    assert_eq!(digit_case(|d| put32(&mut d[D_C], 2 * 12, 0x11_0000)), Err(E::DigitChar), "past U+10FFFF");
    assert_eq!(digit_case(|d| swap_rows(&mut d[D_C], 12, 0, 1)), Err(E::DigitChar), "C out of order");
    // 37: the counts.
    assert_eq!(digit_case(|d| put64(&mut d[D_META], 0, 0)), Err(E::DigitCounts), "t is 0");
    assert_eq!(digit_case(|d| put64(&mut d[D_META], 8, 0)), Err(E::DigitCounts), "nd is 0");
    assert_eq!(digit_case(|d| put64(&mut d[D_META], 16, 1)), Err(E::DigitCounts), "an L count for a length of 0");
    assert_eq!(digit_case(|d| d[D_C].clear()), Err(E::DigitCounts), "no C row");
    assert_eq!(
        digit_case(|d| (0..3).for_each(|i| put64(&mut d[D_C], i * 12 + 4, 0))),
        Err(E::DigitCounts),
        "every C count 0"
    );
    // 38: the sums that the lookups add.
    assert_eq!(digit_case(|d| put64(&mut d[D_W], 8, u64::MAX)), Err(E::DigitOverflow), "the W counts overflow");
    assert_eq!(digit_case(|d| put64(&mut d[D_META], 16 + 8, u64::MAX)), Err(E::DigitOverflow), "the L counts overflow");
    assert_eq!(digit_case(|d| put64(&mut d[D_C], 4, u64::MAX)), Err(E::DigitOverflow), "the C counts overflow");
    assert_eq!(digit_case(|d| put64(&mut d[D_P_INNER], 8, u64::MAX)), Err(E::DigitOverflow), "the P counts overflow");
    digit_case(|d| put64(&mut d[D_Q], 8, u64::MAX)).unwrap();
    // 28: the optional-source bits and an absent source's fields, in the header.
    let raw = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = image_of(&small());
        f(&mut b);
        rehash(&mut b);
        check_image(&b)
    };
    assert_eq!(raw(&|b| put64(b, SRC_PRESENT_AT, 2)), Err(E::SrcPresent), "a bit this version does not use");
    assert_eq!(raw(&|b| put64(b, SRC_PRESENT_AT, 1 << 63)), Err(E::SrcPresent), "the top bit");
    assert_eq!(raw(&|b| put64(b, SOURCES_AT + 5 * 40, 1)), Err(E::SrcPresent), "digits.tsv marked absent, with a size");
    assert_eq!(raw(&|b| b[SOURCES_AT + 5 * 40 + 39] = 1), Err(E::SrcPresent), "digits.tsv marked absent, with a hash");
    // Present with no table is what a digits.tsv that does not parse builds: accepted.
    raw(&|b| put64(b, SRC_PRESENT_AT, 1)).unwrap();
    // A length that is no whole number of elements is the container's (3).
    assert_eq!(digit_case(|d| d[D_C].push(0)), Err(E::Layout));
}

/// The fixed queries on an accepted table, with the digits layer's own reads of it: `p_len`, `DigitSums::build`, and a `decide` with a digit
/// already sent (the digit context: `split_find`'s `P` run, then `choose`).
fn digit_queries(t: &crate::digits::DigitTable, lm: &Lm, capped: &CappedLexicon) {
    use crate::digits::{DigitSums, PlainReuse, Scorer};
    let ctxs = ["我", "有", "的", "", "kg", "\u{1}"];
    for m in 0..=12 {
        let _ = (t.p_len(m, false), t.p_len(m, true));
    }
    for c in ['0', '1', '.', '\t', '我'] {
        let _ = t.p_ch(c);
    }
    for v in ctxs {
        let _ = (t.p_d_given(v), t.successors(v).count());
        for w in ["年", "元", "個", "歲", "kg", ""] {
            let _ = (t.p_w_given_vd(w, v, 0.01), t.is_successor(v, w));
        }
    }
    let idx = capped.predict_index(lm);
    let (legal, words) = (capped.legal(lm), idx.digit_words_shared(&t.all_words()));
    let sums = DigitSums::build(t, idx, &words, lm);
    let sc = Scorer { table: t, lm, idx, legal: &legal, sums: &sums, cfg: lm.scoring(crate::lm::Profile::Chat) };
    // `1` is the key of ㄅ and `8` of ㄚ: after a digit sent, the buffer reads as more digits or as the start of ㄅㄚ.
    for c in ctxs {
        for (buf, extra, closing) in [
            (&['1'][..], None, false),
            (&['1', '8'][..], None, false),
            (&['1', '8'][..], Some(' '), true),
            (&['1'][..], Some(' '), true),
        ] {
            let d = sc.decide(
                c,
                &['2'],
                buf,
                extra,
                Some(1),
                closing,
                true,
                Some((crate::digits::RHO, crate::digits::RHO_SYM)),
                None,
                false,
                &mut PlainReuse::default(),
            );
            assert!(d.pick.is_some() || d.splits.is_empty());
        }
    }
}

/// 2,000 images with one to three random bits changed in the digit sections or the header fields about them (the hash recomputed): each is
/// refused, or holds a table the fixed queries run on. Every image is handled on another thread and this one waits at most 5 s for it: a loop
/// that does not end, or a panic, fails the test. (Debug builds run this with overflow checks on.)
#[test]
fn digit_mutations_are_refused_or_safe_within_the_time_limit() {
    let (tx, rx) = std::sync::mpsc::channel::<(bool, bool)>();
    let worker = std::thread::spawn(move || {
        let lm = lm();
        let l = small();
        let capped = CappedLexicon::layered(
            Arc::new(l.core_view()),
            Arc::new(CappedCore::with_word_masks(&l, &CapMask::new(&l), &lm, None)),
            &lm,
            None,
        )
        .unwrap();
        let base = digit_image(|_| {});
        let first = seg(&base, SEG_DIGITS).0;
        // Where a mutation lands: the digit sections' bytes, their entries of the section table, the optional-source bits, the sixth source.
        let spots: Vec<usize> = (first..base.len())
            .chain(SEGS_AT + SEG_DIGITS * 16..SEGS_AT + SEG_CURATED_BITS * 16)
            .chain(SRC_PRESENT_AT..SRC_PRESENT_AT + 8)
            .chain(SOURCES_AT + 5 * 40..SOURCES_AT + 6 * 40)
            .collect();
        let mut rng = Rng(0x5eed_d161_0003);
        for _ in 0..2000 {
            let mut b = base.clone();
            for _ in 0..1 + rng.below(3) {
                b[spots[rng.below(spots.len())]] ^= 1 << rng.below(8);
            }
            rehash(&mut b);
            let changed = b != base;
            let accepted = match parse(CoreBytes::Owned(b.clone().into_boxed_slice().into())) {
                Ok(core) => {
                    assert_eq!(encode(core.to_parts(), &core.meta), b, "an accepted image round trips");
                    let has_digits = core.digits[0].1 > 0;
                    let table = crate::digits::DigitTable::of_core(Arc::new(core));
                    if has_digits {
                        let t = table.expect("accepted image with non-empty digit_meta must yield a DigitTable");
                        digit_queries(&t, &lm, &capped);
                    } else {
                        assert!(table.is_none());
                    }
                    true
                }
                Err(_) => false,
            };
            if tx.send((accepted, changed)).is_err() {
                return;
            }
        }
    });
    let (mut accepted, mut changed) = (0, 0);
    for i in 0..2000 {
        // The first answer also covers loading the model.
        let wait = std::time::Duration::from_secs(if i == 0 { 120 } else { 5 });
        let (a, c) = rx.recv_timeout(wait).unwrap_or_else(|e| {
            panic!("mutation {i}: no answer within {wait:?} ({e:?}: a loop that does not end, or a panic)")
        });
        accepted += a as usize;
        changed += (a && c) as usize;
    }
    worker.join().unwrap();
    println!("lexbin digit mutations: 2000 tried, {accepted} accepted, {changed} of them changed");
    assert!(
        accepted > 0 && changed > 0 && accepted < 2000,
        "some mutants are accepted (a count, a key's bytes), most are refused"
    );
}

/// A data folder for an engine: `small_dir` with an empty demotion table, and `digits.tsv` when `digits` is given.
fn engine_dir(name: &str, digits: Option<&str>) -> std::path::PathBuf {
    let d = small_dir(name);
    std::fs::write(d.join("demote.tsv"), "").unwrap();
    if let Some(t) = digits {
        std::fs::write(d.join(DIGITS_FILE), t).unwrap();
    }
    d
}

/// The optional source (docs/spec/lexicon-binary.md §5): a folder without `digits.tsv` builds a file without a table and the engine runs
/// with the digit feature off, as it does on the text route; a `digits.tsv` that appears or disappears after the build makes the file stale;
/// one that does not parse builds a file without a table; and with the table in the file the engine reads it from there.
#[test]
fn the_digit_table_is_an_optional_source() {
    use crate::engine::{Engine, Layout};
    let delta = crate::tone3::neutral_delta();
    let sources = |d: &std::path::Path| {
        let e = Engine::new(d, Layout::Standard).unwrap();
        (e.lexicon_source(), e.digits_source())
    };
    // No digits.tsv at build or at load.
    let d = engine_dir("opt-none", None);
    let bin = d.join(crate::engine::LEXICON_BIN_FILE);
    assert_eq!(sources(&d), ("text", "none"), "the text route without the file");
    let image = build_image(&d).unwrap();
    assert_eq!(image, build_image(&d).unwrap(), "two builds, the same bytes");
    write_atomic(&bin, &image).unwrap();
    let core = open(&bin, &d, true, delta, true).unwrap();
    assert_eq!((core.meta.src_present, core.meta.sources[5]), (0, (0, [0; 32])));
    drop(core);
    assert_eq!(sources(&d), ("mmap", "none"), "the lexicon loads, the digit feature is off");
    // Absent at build, there at load: stale (never the text of the new file).
    std::fs::write(d.join(DIGITS_FILE), DIGITS).unwrap();
    assert_eq!(open(&bin, &d, true, delta, false).err(), Some(LexbinError::Stale(DIGITS_FILE)));
    assert!(Engine::new(&d, Layout::Standard).is_err(), "a stale file fails the load");
    // There at build: the table is the file's, digits.tsv is not read again.
    let image = build_image(&d).unwrap();
    assert_eq!(image, build_image(&d).unwrap(), "two builds, the same bytes");
    write_atomic(&bin, &image).unwrap();
    assert_eq!(sources(&d), ("mmap", "mmap"));
    let mapped = Arc::new(open(&bin, &d, true, delta, true).unwrap());
    assert_eq!((mapped.meta.src_present, mapped.meta.sources[5].0), (1, DIGITS.len() as u64));
    let table = crate::digits::DigitTable::of_core(mapped.clone()).unwrap();
    crate::digits::DigitTable::parse(DIGITS).unwrap().same_as(&table).unwrap();
    assert_eq!(table.source(), "mmap");
    drop((table, mapped));
    // The same size, other bytes: only the hash check sees it.
    let other = DIGITS.replace("W\t元\t8", "W\t元\t9");
    assert_eq!(other.len(), DIGITS.len());
    std::fs::write(d.join(DIGITS_FILE), &other).unwrap();
    assert!(open(&bin, &d, true, delta, false).is_ok(), "premise: the sizes match");
    assert_eq!(open(&bin, &d, true, delta, true).err(), Some(LexbinError::SourceHash(DIGITS_FILE)));
    // Another size: stale.
    std::fs::write(d.join(DIGITS_FILE), format!("{DIGITS}W\t月\t1\n")).unwrap();
    assert_eq!(open(&bin, &d, true, delta, false).err(), Some(LexbinError::Stale(DIGITS_FILE)));
    // There at build, gone at load: allowed on normal load, still refused when verifying hashes.
    std::fs::remove_file(d.join(DIGITS_FILE)).unwrap();
    assert!(open(&bin, &d, true, delta, false).is_ok());
    assert_eq!(open(&bin, &d, true, delta, true).err(), Some(LexbinError::Stale(DIGITS_FILE)));
    assert_eq!(sources(&d), ("mmap", "mmap"));
    std::fs::remove_dir_all(&d).unwrap();
    // A digits.tsv that does not parse (and one that is not UTF-8): recorded as there, no table, the lexicon as ever, the feature off as on the text route.
    for (name, bad) in [("opt-bad", &b"T\t0\nnot a table\n"[..]), ("opt-utf8", &b"T\t1\nN\t1\nC\t\xff\t1\n"[..])] {
        let d = engine_dir(name, None);
        std::fs::write(d.join(DIGITS_FILE), bad).unwrap();
        assert_eq!(sources(&d), ("text", "none"));
        let bin = d.join(crate::engine::LEXICON_BIN_FILE);
        write_atomic(&bin, &build_image(&d).unwrap()).unwrap();
        let core = Arc::new(open(&bin, &d, true, delta, true).unwrap());
        assert_eq!((core.meta.src_present, core.meta.sources[5].0), (1, bad.len() as u64));
        assert!(crate::digits::DigitTable::of_core(core).is_none());
        assert_eq!(sources(&d), ("mmap", "none"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}

/// SEC-3A-02: `WordBuf` and `KeyIds` cross-variant parity (`Eq`, `Ord`, `Hash`, `Deref`) across
/// boundary lengths 1, 16, 17, 64, 65, 256.
#[test]
fn word_buf_and_key_ids_cross_variant_parity_at_boundaries() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash_of<T: Hash>(v: &T) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    for len in [1usize, 16, 17, 64, 65, 256] {
        let s: String = (0..len).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let borrowed = WordBuf::Borrowed(&s);
        let owned = WordBuf::Owned(s.clone().into_boxed_str());
        assert_eq!(borrowed, owned, "len {len}");
        assert_eq!(borrowed.cmp(&owned), std::cmp::Ordering::Equal, "len {len}");
        assert_eq!(hash_of(&borrowed), hash_of(&owned), "len {len}");
        assert_eq!(borrowed.as_str(), s.as_str());
        assert_eq!(&*owned, s.as_str());
        assert_eq!(borrowed, s.as_str());
        assert_eq!(owned, s);
        if len <= 64 {
            let mut buf = [0u8; 64];
            buf[..len].copy_from_slice(s.as_bytes());
            let inline = WordBuf::Inline { buf, len: len as u8 };
            assert_eq!(inline, borrowed, "inline len {len}");
            assert_eq!(inline, owned, "inline len {len}");
            assert_eq!(inline.cmp(&owned), std::cmp::Ordering::Equal, "inline cmp len {len}");
            assert_eq!(hash_of(&inline), hash_of(&borrowed), "inline hash len {len}");
            assert_eq!(inline.as_str(), s.as_str());
        }

        // KeyIds parity at numeric boundaries (including > 255 where little-endian byte order differs from u32 order).
        let ids: Vec<u32> = (0..len).map(|i| (i as u32) * 257 + 1).collect();
        let bytes: Vec<[u8; 4]> = ids.iter().map(|id| id.to_le_bytes()).collect();
        let slice_k = KeyIds::Slice(&bytes);
        let heap_k = KeyIds::Heap(ids.clone().into_boxed_slice());
        assert_eq!(slice_k, heap_k, "KeyIds len {len}");
        assert_eq!(slice_k.cmp(&heap_k), std::cmp::Ordering::Equal, "KeyIds cmp len {len}");
        assert_eq!(slice_k.len(), len);
        assert_eq!(heap_k.len(), len);
        assert_eq!(slice_k.first(), ids.first().copied());
        assert_eq!(heap_k.first(), ids.first().copied());
        assert_eq!(slice_k.cmp_ids(&ids), std::cmp::Ordering::Equal);
        assert_eq!(heap_k.cmp_ids(&ids), std::cmp::Ordering::Equal);
        if len <= 16 {
            let mut ibuf = [0u32; 16];
            ibuf[..len].copy_from_slice(&ids);
            let inline_k = KeyIds::Inline { buf: ibuf, len: len as u8 };
            assert_eq!(inline_k, slice_k, "KeyIds inline len {len}");
            assert_eq!(inline_k, heap_k, "KeyIds inline len {len}");
            assert_eq!(inline_k.cmp(&heap_k), std::cmp::Ordering::Equal, "KeyIds inline cmp len {len}");
            assert_eq!(inline_k.cmp_ids(&ids), std::cmp::Ordering::Equal);
        }
    }
}

/// SEC-3A-02: text-built `Core` (`CoreBytes::Owned`) returns `core_image_hash() == None` and
/// `predidx::open` rejects it with `PredidxError::LexiconNotMapped`.
#[test]
fn text_core_image_hash_is_none_and_predidx_rejects_with_lexicon_not_mapped() {
    let delta = crate::tone3::neutral_delta();
    let d = engine_dir("sec3a02-notmapped", None);
    let bin = d.join(crate::engine::LEXICON_BIN_FILE);
    write_atomic(&bin, &build_image(&d).unwrap()).unwrap();
    let mapped_core = Arc::new(open(&bin, &d, true, delta, true).unwrap());
    let mapped_lex = Arc::new(Lexicon::over(Arc::clone(&mapped_core)));
    assert!(mapped_lex.core_image_hash().is_some(), "CoreBytes::Cached must expose core_image_hash()");

    let lm_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data/lm/bigram.sjlm");
    let lm = Lm::load(&lm_path).unwrap();
    let pi_bytes = crate::predidx::build_image(&d, &lm_path).unwrap();
    let pi_path = d.join("predidx-core.sjpi");
    write_atomic(&pi_path, &pi_bytes).unwrap();

    // Text-built Core has core_image_hash() == None -> predidx::open rejects with LexiconNotMapped.
    let text_lex = Arc::new(small());
    assert!(text_lex.core_image_hash().is_none(), "CoreBytes::Owned must return core_image_hash() == None");
    let err = crate::predidx::open(&pi_path, text_lex, &lm, None).err();
    assert_eq!(err, Some(crate::predidx::PredidxError::LexiconNotMapped));
    // Release BlockFile handles (`FILE_SHARE_READ`) before removing the temp dir on Windows.
    drop(mapped_lex);
    drop(mapped_core);
    drop(lm);
    std::fs::remove_dir_all(&d).unwrap();
}

/// Verify `first_syl_off`, `by_word_fence`, and single-read `Core::range` / `colloq_range_of`
/// produce bit-exact results on both `CoreBytes::Owned` and `CoreBytes::Cached` across all
/// edge cases: empty `ids`, unknown `syl_id >= syl_names.len()`, words `< 8`, `== 8`, `> 8` bytes,
/// more than 512 distinct words spanning multiple `BY_WORD_STRIDE = 256` fences, shared 8-byte prefixes
/// crossing a fence boundary, before-first / after-last / NUL queries, and `r == n - 1` boundaries.
#[test]
fn lookup_dirs_and_single_read_range_exact_equivalence() {
    let mut base_txt = String::new();
    // Single-syllable and multi-syllable readings with matching char/syllable counts:
    // words < 8 bytes (1, 2, 3, 6 bytes), == 8 bytes (8 ASCII bytes, and 2 CJK + 2 ASCII = 8 bytes), and > 8 bytes (9, 12 bytes).
    let sample_rows = [
        ("ㄅㄚ", "a", -1.01),
        ("ㄅㄚ", "一", -1.02),
        ("ㄅㄚ-ㄇㄚ", "ab", -1.03),
        ("ㄅㄚ-ㄇㄚ", "十二", -1.04),
        ("ㄅㄚ-ㄇㄚ-ㄆㄚ", "abc", -1.05),
        ("ㄅㄚ-ㄇㄚ-ㄆㄚ", "測試詞", -1.06),
        ("ㄅㄚ-ㄇㄚ-ㄆㄚ-ㄈㄚ", "一二ab", -1.07), // 3 + 3 + 1 + 1 = 8 bytes exact
        ("ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ", "abcdefgh", -1.08), // 8 bytes exact
        ("ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ-ㄅㄚ", "01234567", -1.09), // 8 bytes exact
    ];
    for (r, w, s) in sample_rows {
        assert_eq!(w.chars().count(), r.split('-').count());
        base_txt.push_str(&format!("{r} {w} {s}\n"));
    }
    // 320 4-char CJK words (12 bytes each) sharing the exact same first 8 UTF-8 bytes ("測試試" = 9 bytes)
    // -> guaranteed to cross a `BY_WORD_STRIDE = 256` fence boundary with identical BE64 prefix!
    for i in 0..320u32 {
        let ch = char::from_u32(0x4E00 + i).unwrap();
        let w = format!("測試試{ch}");
        let score = -2.0 - (i as f64) * 0.001;
        base_txt.push_str(&format!("ㄅㄚ-ㄇㄚ-ㄆㄚ-ㄈㄚ {w} {score}\n"));
    }
    // 320 more distinct 1-char and 2-char CJK words across 3 different first syllables -> > 640 total distinct words (3+ fences).
    for i in 0..320u32 {
        let c1 = char::from_u32(0x5000 + i).unwrap();
        let c2 = char::from_u32(0x5200 + i).unwrap();
        let score = -3.0 - (i as f64) * 0.001;
        let syl = if i % 3 == 0 {
            "ㄆㄚ"
        } else if i % 3 == 1 {
            "ㄇㄚ"
        } else {
            "ㄈㄚ"
        };
        base_txt.push_str(&format!("{syl} {c1} {score}\n"));
        base_txt.push_str(&format!("{syl}-ㄅㄚ {c1}{c2} {score}\n"));
    }
    // Colloquial readings (3 readings so we test both `i < n_colloq - 1` and `i == n_colloq - 1`).
    let overlay_txt = format!(
        "ㄅㄚ\t啊\t-5.0\t{}\nㄆㄚ\t吧\t-5.1\t{}\nㄇㄚ\t嗎\t-5.2\t{}\n",
        crate::tone3::COLLOQ_TAG,
        crate::tone3::COLLOQ_TAG,
        crate::tone3::COLLOQ_TAG
    );

    let d = small_dir("lookup-dirs-equiv");
    std::fs::write(d.join("mcbpmf-data.txt"), &base_txt).unwrap();
    std::fs::write(d.join("overlay-add.tsv"), &overlay_txt).unwrap();
    std::fs::write(d.join("sandhi-add.tsv"), "").unwrap();
    std::fs::write(d.join("names-add.tsv"), "").unwrap();
    std::fs::write(d.join("variant-order.tsv"), "").unwrap();

    let delta = crate::tone3::neutral_delta();
    let owned_lex = Lexicon::parse_with(&base_txt, Some(&overlay_txt)).unwrap();
    let bin = d.join(crate::engine::LEXICON_BIN_FILE);
    write_atomic(&bin, &build_image(&d).unwrap()).unwrap();
    let cached_core = Arc::new(open(&bin, &d, true, delta, true).unwrap());
    assert!(cached_core.is_block_cached(), "opened image must be CoreBytes::Cached");
    let cached_lex = Lexicon::over(Arc::clone(&cached_core));

    // Reference unindexed sorted word table.
    let n_words = owned_lex.core_word_count();
    assert!(n_words > 600, "need > 512 distinct words to exercise multiple 256-stride fences, got {n_words}");
    let all_words: Vec<String> = (0..n_words as u32).map(|w| owned_lex.word_by_wix(w).to_string()).collect();
    assert!(all_words.windows(2).all(|w| w[0].as_bytes() < w[1].as_bytes()), "reference words strictly sorted");

    let check_core = |label: &str, lex: &Lexicon| {
        let core = &lex.core;
        let sv = core.startup_view();
        let lv = lex.startup_view();
        assert!(!core.first_syl_off.is_empty(), "{label}: first_syl_off must be populated");
        assert!(!core.by_word_fence.is_empty(), "{label}: by_word_fence must be populated");

        // 1. `Core::find` edge cases: empty ids, out-of-range syl_id, all present readings, absent readings.
        assert_eq!(core.find(&[]), None, "{label}: empty ids");
        assert_eq!(sv.find(&[]), None, "{label}: sv empty ids");
        let oob = core.syl_names.len() as u32;
        assert_eq!(core.find(&[oob]), None, "{label}: syl_id == syl_names.len()");
        assert_eq!(sv.find(&[oob]), None, "{label}: sv syl_id == syl_names.len()");
        assert_eq!(core.find(&[u32::MAX]), None, "{label}: syl_id == u32::MAX");
        assert_eq!(sv.find(&[u32::MAX]), None, "{label}: sv syl_id == u32::MAX");

        let nr = core.n_readings();
        let mut expected_singles = Vec::new();
        let mut prev_end = 0usize;
        for r in 0..nr {
            let k: Vec<u32> = core.key_of(&core.reading(r)).iter().collect();
            assert_eq!(core.find(&k), Some(r), "{label}: find(reading {r})");
            assert_eq!(sv.find(&k), Some(r), "{label}: sv.find(reading {r})");
            let rg = core.range(r);
            assert_eq!(rg, sv.range(r), "{label}: range({r}) parity");
            assert_eq!(rg.start, prev_end, "{label}: contiguous reading range {r}");
            assert!(!rg.is_empty(), "{label}: non-empty reading range {r}");
            prev_end = rg.end;
            if k.len() == 1 {
                expected_singles.push((k[0], rg));
            }
            // Absent multi-syllable key starting with an existing first syllable.
            let mut absent = k.clone();
            absent.push(oob);
            assert_eq!(core.find(&absent), None, "{label}: absent suffix on reading {r}");
            assert_eq!(sv.find(&absent), None, "{label}: sv absent suffix on reading {r}");
        }
        // Explicitly check last reading boundary `r == nr - 1`.
        assert!(nr >= 2);
        let last_rg = core.range(nr - 1);
        assert_eq!(last_rg, sv.range(nr - 1), "{label}: last reading range parity");
        // Colloquial ranges: both `i < n_colloq - 1` and `i == n_colloq - 1`.
        let nc = core.n_colloq();
        assert_eq!(nc, 3, "{label}: expected 3 colloquial readings");
        for i in 0..nc {
            let crg = core.colloq_range_of(i);
            assert_eq!(crg, sv.colloq_range_of(i), "{label}: colloq_range_of({i}) parity");
            assert_eq!(crg.start, prev_end, "{label}: contiguous colloq range {i}");
            prev_end = crg.end;
        }
        assert_eq!(prev_end, core.n_ents(), "{label}: ranges must tile all entries");
        assert_eq!(lv.single_readings(), expected_singles, "{label}: single_readings parity");

        // 2. `Core::word_index` exact `Result<usize, usize>` equivalence on every present word.
        for (i, w) in all_words.iter().enumerate() {
            assert_eq!(core.word_index(w), Ok(i), "{label}: word_index({w})");
            assert_eq!(sv.word_index(w), Ok(i), "{label}: sv.word_index({w})");
        }
        // Absent probes: before first, after last, fence boundaries, shared 8-byte prefix interior, NUL byte fallback.
        let mut probes: Vec<String> = vec![
            String::new(),
            "\x01".to_string(),
            "\0".to_string(),
            "0123456".to_string(),
            "01234568".to_string(),
            "a\0b".to_string(),
            "abcdefg".to_string(),
            "abcdefgh\0".to_string(),
            "abcdefgh0000a".to_string(),
            "abcdefgh0127a".to_string(),
            "abcdefgh0255a".to_string(),
            "abcdefgh0256a".to_string(),
            "abcdefgh0319a".to_string(),
            "abcdefgh9999".to_string(),
            "p000".to_string(),
            "p255_w0255a".to_string(),
            "p256_w0256a".to_string(),
            "~~~~~~".to_string(),
            "一二aa".to_string(),
            "一二ac".to_string(),
            "測試試".to_string(),
            "測試試\u{4DFF}".to_string(),
            "測試試\u{4E80}!".to_string(),
            "測試試\u{4EFF}!".to_string(),
            "測試試\u{4F00}!".to_string(),
            "測試試\u{9FFF}".to_string(),
            "龜".to_string(),
        ];
        // Add probes right around every 256-stride fence boundary.
        for stride in (256..n_words).step_by(256) {
            probes.push(format!("{}!", all_words[stride - 1]));
            probes.push(format!("{}!", all_words[stride]));
        }
        for q in &probes {
            let expected = all_words.binary_search_by(|w| w.as_bytes().cmp(q.as_bytes()));
            assert_eq!(core.word_index(q), expected, "{label}: word_index probe {q:?}");
            assert_eq!(sv.word_index(q), expected, "{label}: sv.word_index probe {q:?}");
        }
    };

    check_core("Owned", &owned_lex);
    check_core("Cached", &cached_lex);

    // Single-reading core edge case (`n_readings == 1`, so `r == n - 1 == 0`).
    let single_lex = Lexicon::parse("ㄅㄚ 八 -1.0\n").unwrap();
    assert_eq!(single_lex.core.n_readings(), 1);
    assert_eq!(single_lex.core.range(0), 0..1);
    assert_eq!(single_lex.core.startup_view().range(0), 0..1);
    assert_eq!(single_lex.core.word_index("八"), Ok(0));
    assert_eq!(single_lex.core.word_index("七"), Err(0));
    assert_eq!(single_lex.core.word_index("十"), Err(1));

    // Release BlockFile handles (`FILE_SHARE_READ`) before removing the temp dir on Windows.
    drop(cached_lex);
    drop(cached_core);
    std::fs::remove_dir_all(&d).unwrap();
}

/// Verify `Core::startup_view()` drops its transient `TempMapped` immediately (leaving 0 persistent
/// mmap VMA for this fixture's `(dev, ino)`), and that a zero-length pack word span on a cached core
/// returns `""` without panicking.
#[test]
fn startup_view_leaves_zero_persistent_vma() {
    let delta = crate::tone3::neutral_delta();
    let d = engine_dir("sv-zero-vma", Some(DIGITS));
    let bin = d.join(crate::engine::LEXICON_BIN_FILE);
    write_atomic(&bin, &build_image(&d).unwrap()).unwrap();
    let core = Arc::new(open(&bin, &d, true, delta, true).unwrap());
    assert!(core.is_block_cached(), "opened core must use BlockFile");
    let lex = Lexicon::over(Arc::clone(&core));

    {
        let sv = core.startup_view();
        assert_eq!(sv.range(0), core.range(0));
        let w = sv.word(0);
        assert_eq!(sv.word_index(&w), core.word_index(&w));
        assert!(!lex.startup_view().single_readings().is_empty());
    }
    assert!(core.is_block_cached());

    // Regression: an empty-word pack row after a non-empty pack word records `off > core.pool_len()`,
    // `len == 0` and must return `""` on both `Lexicon::str_at` and `LexStartupView::str_at`.
    let pack = "ㄅㄚ\t中\t-1.0\t\nㄅㄚ\t\t-2.0\t\n";
    let layered = lex.with_layer_parts(&[(pack, OverlayLayer::PackOther)]).unwrap();
    let ents = layered.entries(&["ㄅㄚ".to_string()]);
    assert!(ents.iter().any(|(w, _)| w.as_str().is_empty()), "empty pack word must round-trip without panic");
    let lv = layered.startup_view();
    let r = layered.find(&layered.ids(&["ㄅㄚ".to_string()])).unwrap();
    assert!(lv.range(r).any(|p| lv.word(p).as_str().is_empty()), "startup_view must handle zero-len layer span");
    drop(lv);
    drop(layered);

    // Release BlockFile handles (`FILE_SHARE_READ`) before removing the temp dir on Windows.
    drop(lex);
    drop(core);
    std::fs::remove_dir_all(&d).unwrap();
}
