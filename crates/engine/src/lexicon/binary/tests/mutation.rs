use super::*;
use crate::lexicon::le32;
use crate::lm::{CapMask, CappedCore, CappedLexicon, Lm};
use std::sync::Arc;

/// Every lookup of the lexicon over an accepted core: each reading's entries with the colloquial rows on and off, membership, each word's
/// by_word answers, the colloquial ranges, the syllables and the manual set.
fn sweep(l: &Lexicon) {
    let _ = (l.syllables().len(), l.manual().len(), l.colloq_rows().len(), l.variant_rows().count());
    for r in 0..l.reading_count() {
        let k: Vec<String> = l.reading_syllables(r).iter().map(|s| s.to_string()).collect();
        for c in [false, true] {
            for (w, _) in l.entries_with(&k, c) {
                let _ = (
                    l.has_with(&k, &w, c),
                    l.has_word(&w),
                    l.word_info(&w),
                    l.is_overlay_only(&w),
                    l.best_word_score(&w),
                );
            }
        }
        let _ = l.colloq_range(&k);
    }
}

/// `sweep`, then what the engine builds over the core: the capped core, the capped lexicon and its prediction index, and a pack layer over it.
fn surface(l: &Lexicon, lm: &Lm) {
    sweep(l);
    let core = Arc::new(CappedCore::with_word_masks(l, &CapMask::new(l), lm, None));
    if let Some(c) = CappedLexicon::layered(Arc::new(l.core_view()), core.clone(), lm, None) {
        let _ = c.predict_index(lm);
        let _ = c.readings(lm).count();
    }
    if let Ok(layered) = l.with_layer("ㄅㄚ\t叭叭\t-1\tacg\nㄆㄧㄚ\t啪\t-5\tacg\nㄅㄚ-ㄇㄚ\t八馬\t-2\tacg\n")
    {
        sweep(&layered);
        if let Some(c) = CappedLexicon::layered(Arc::new(layered), core, lm, None) {
            let _ = c.predict_index(lm);
        }
    }
}

/// 2,000 images of `small()` with one to three random bits changed (the hash recomputed): each is refused or reads safely.
#[test]
fn random_byte_mutations_are_refused_or_safe() {
    let base = image_of(&small());
    let mut rng = Rng(0x5eed_1e8b_0001);
    let (mut accepted, mut changed) = (0, 0);
    for _ in 0..2000 {
        let mut b = base.clone();
        for _ in 0..1 + rng.below(3) {
            let i = rng.below(b.len());
            b[i] ^= 1 << rng.below(8);
        }
        rehash(&mut b);
        if let Ok(core) = parse(CoreBytes::Owned(b.clone().into_boxed_slice().into())) {
            accepted += 1;
            changed += (b != base) as usize;
            assert_eq!(encode(core.to_parts(), &core.meta), b, "an accepted image round trips");
            sweep(&Lexicon::over(Arc::new(core)));
        }
    }
    println!("lexbin random mutations: 2000 tried, {accepted} accepted, {changed} of them changed");
}

/// Structure-aware mutations: a count, an offset, a reading start, a key length or a by_word entry set to a value near a boundary; every
/// accepted image round trips and the whole query surface runs over it (the capped core, the prediction index, a pack layer).
#[test]
fn structured_mutations_are_refused_or_safe() {
    let lm = lm();
    let base = image_of(&small());
    let mut rng = Rng(0x5eed_1e8b_0002);
    // The entries' third field is the low half of the score's bits.
    let fields: [(usize, usize, usize); 6] = [
        (SEG_READINGS, 12, 3),
        (SEG_COLLOQ, 12, 3),
        (SEG_ENTS, 16, 3),
        (SEG_BY_WORD, 4, 1),
        (SEG_KEY_POOL, 4, 1),
        (SEG_MAIN_ENTS, 8, 1),
    ];
    let (mut accepted, mut changed) = (0, 0);
    for _ in 0..600 {
        let mut b = base.clone();
        let (s, size, nfield) = fields[rng.below(fields.len())];
        let (off, len) = seg(&b, s);
        let n = len / size;
        let at = off + rng.below(n) * size + rng.below(nfield) * 4;
        let cur = le32(&b, at);
        // Every mutant changes a byte: a value equal to the current one is drawn again.
        let mut v = cur;
        while v == cur {
            v = [
                0,
                1,
                2,
                cur.wrapping_sub(1),
                cur.wrapping_add(1),
                n as u32,
                n as u32 + 1,
                rng.below(64) as u32,
                u32::MAX,
            ][rng.below(9)];
        }
        put32(&mut b, at, v);
        rehash(&mut b);
        if let Ok(core) = parse(CoreBytes::Owned(b.clone().into_boxed_slice().into())) {
            accepted += 1;
            changed += (b != base) as usize;
            assert_eq!(encode(core.to_parts(), &core.meta), b, "an accepted image round trips");
            surface(&Lexicon::over(Arc::new(core)), &lm);
        }
    }
    assert!(changed == accepted && accepted > 0, "every accepted mutant changed a byte, and some are accepted");
    println!("lexbin structured mutations: 600 tried, {accepted} accepted, {changed} of them changed");
}

#[test]
fn a_stale_file_or_other_settings_are_refused() {
    let d = small_dir("stale");
    let image = build_image(&d).unwrap();
    let bin = d.join(crate::engine::LEXICON_BIN_FILE);
    write_atomic(&bin, &image).unwrap();
    let delta = crate::tone3::neutral_delta();
    assert!(open(&bin, &d, true, delta, true).unwrap().is_mapped());
    assert_eq!(open(&bin, &d, false, delta, false).err(), Some(LexbinError::Settings), "--no-names");
    assert_eq!(open(&bin, &d, true, delta + 1.0, false).err(), Some(LexbinError::Settings), "another neutral delta");
    // The engine's loader maps the file in the data directory, and refuses it when a source file's size changed (never the text route instead).
    assert_eq!(crate::engine::load_lexicon_packs_detailed(&d, None).unwrap().0.core_source(), "mmap");
    std::fs::write(d.join("sandhi-add.tsv"), "ㄅㄚ\t捌\t-6\t0\nㄅㄚ\t扒\t-7\t0\n").unwrap();
    assert_eq!(open(&bin, &d, true, delta, false).err(), Some(LexbinError::Stale("sandhi-add.tsv")));
    assert!(crate::engine::load_lexicon_packs_detailed(&d, None).is_err(), "a stale file fails the load");
    // The same size, other bytes: only the evaluation CLI's hash check sees it.
    std::fs::write(d.join("sandhi-add.tsv"), "ㄅㄚ\t捌\t-7\t0\n").unwrap();
    assert!(open(&bin, &d, true, delta, false).is_ok(), "premise: the sizes match");
    assert_eq!(open(&bin, &d, true, delta, true).err(), Some(LexbinError::SourceHash("sandhi-add.tsv")));
    // Missing source file: allowed on normal load, refused when verifying hashes.
    std::fs::remove_file(d.join("sandhi-add.tsv")).unwrap();
    assert!(open(&bin, &d, true, delta, false).is_ok());
    assert_eq!(crate::engine::load_lexicon_packs_detailed(&d, None).unwrap().0.core_source(), "mmap");
    assert_eq!(open(&bin, &d, true, delta, true).err(), Some(LexbinError::Stale("sandhi-add.tsv")));
    std::fs::write(d.join("sandhi-add.tsv"), "ㄅㄚ\t捌\t-6\t0\n").unwrap();
    // An image without derived sections (`CURATED_BITS` empty) is refused identically by `check_image` and `open`.
    let mut bare = open(&bin, &d, true, delta, false).unwrap().to_parts();
    bare.curated_bits.clear();
    bare.pred_excl.clear();
    bare.base_mass.clear();
    let bare_bytes = encode(bare, &open(&bin, &d, true, delta, false).unwrap().meta);
    assert_eq!(check_image(&bare_bytes), Err(LexbinError::CuratedBits));
    let bare_bin = d.join("bare.sjlx");
    write_atomic(&bare_bin, &bare_bytes).unwrap();
    assert_eq!(open(&bare_bin, &d, true, delta, false).err(), Some(LexbinError::CuratedBits));
    std::fs::remove_file(&bare_bin).unwrap();
    // Without the file the text route.
    std::fs::remove_file(&bin).unwrap();
    assert_eq!(crate::engine::load_lexicon_packs_detailed(&d, None).unwrap().0.core_source(), "text");
    std::fs::remove_dir_all(&d).unwrap();
}

fn shipped() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("data/lexicon")
}

/// docs/spec/lexicon-binary.md §8: the shipped core built from the text and mapped from its image are the same, field by field (the scores bit
/// for bit); the image passes every check, round trips, and is built the same twice; the text core passes the same `validate`.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "builds the shipped lexicon three times: the release core job and make test-rust run it"
)]
fn the_shipped_core_mapped_equals_the_core_built_from_the_text() {
    let dir = shipped();
    let text = crate::engine::load_lexicon_core_text(&dir, true).unwrap();
    text.core.validate().unwrap();
    let image = build_image(&dir).unwrap();
    assert_eq!(image, build_image(&dir).unwrap(), "two builds, the same bytes");
    println!("lexbin: the shipped image is {} bytes", image.len());
    let names = [
        "syl_names",
        "colloq_syl_names",
        "key_pool",
        "readings",
        "ents",
        "words",
        "by_word",
        "manual",
        "variants",
        "colloq",
        "main_ents",
        "overlay_bits",
        "overlay_extra",
        "digit_meta",
        "digit_arena",
        "digit_d",
        "digit_w",
        "digit_q",
        "digit_p_outer",
        "digit_p_inner",
        "digit_c",
        "curated_bits",
        "pred_excl",
        "base_mass",
    ];
    for (name, (off, len)) in names.iter().zip(container(&image).unwrap()) {
        println!("lexbin: section {name} at {off}, {len} bytes");
    }
    assert!((image.len() as u64) * 2 <= MAX_FILE, "the cap stays at least twice the shipped file");
    let d = scratch("shipped");
    let bin = d.join(crate::engine::LEXICON_BIN_FILE);
    write_atomic(&bin, &image).unwrap();
    let mapped = Arc::new(open(&bin, &dir, true, crate::tone3::neutral_delta(), true).unwrap());
    assert!(mapped.is_mapped());
    assert_eq!(encode(mapped.to_parts(), &mapped.meta), image, "serialize(parse(f)) == f");
    let (a, b) = (text.core.to_parts(), mapped.to_parts());
    assert_eq!(a.syl_names, b.syl_names);
    assert_eq!(a.syl_ids, b.syl_ids);
    assert_eq!(a.colloq_syls, b.colloq_syls);
    assert_eq!(a.key_pool, b.key_pool);
    assert_eq!(a.readings, b.readings);
    assert_eq!(a.colloq, b.colloq);
    assert_eq!(
        a.ents.iter().map(|e| (e.off, e.len, e.score.to_bits())).collect::<Vec<_>>(),
        b.ents.iter().map(|e| (e.off, e.len, e.score.to_bits())).collect::<Vec<_>>()
    );
    assert_eq!(a.words, b.words);
    assert_eq!(a.by_word, b.by_word);
    assert_eq!(a.manual, b.manual);
    assert_eq!(a.variants, b.variants);
    assert_eq!((a.main_ents, a.max_len, a.base_pool), (b.main_ents, b.max_len, b.base_pool));
    assert_eq!(a.overlay_bits, b.overlay_bits);
    assert_eq!(a.overlay_extra, b.overlay_extra);
    // The text core's own image holds no digit table (the engine reads digits.tsv itself on the text route): it ends where the file's digit sections start.
    let first_digit = container(&image).unwrap()[SEG_DIGITS].0;
    assert_eq!(
        text.core.image()[HEADER_LEN..],
        image[HEADER_LEN..first_digit],
        "the lexicon tables' bytes are the same"
    );
    // The digit table: built from the text, written into the file and read back mapped, it is the same element by element (each key as the
    // string its span gives, each count by value, the sum of the C counts), and the same bytes section by section.
    let from_text = crate::digits::DigitTable::parse(&std::fs::read_to_string(dir.join(DIGITS_FILE)).unwrap()).unwrap();
    let from_file = crate::digits::DigitTable::of_core(mapped.clone()).unwrap();
    assert_eq!((from_text.source(), from_file.source()), ("text", "mmap"));
    from_text.same_as(&from_file).unwrap();
    assert_eq!(from_text.sections(), from_file.sections(), "the digit sections' bytes");
    assert_eq!(
        (mapped.meta.src_present, mapped.meta.sources[5].0),
        (1, std::fs::metadata(dir.join(DIGITS_FILE)).unwrap().len())
    );
    println!(
        "lexbin: the digit table is {} bytes in the file",
        from_file.sections().iter().map(|s| s.len()).sum::<usize>()
    );
    // Speed first (docs/spec/c-abi.md §5.6): the same checks on the mapping it then keeps; the same image, tables and digit table.
    let kept = Arc::new(
        super::super::open(&bin, &dir, true, crate::tone3::neutral_delta(), true, crate::engine::AssetMode::SpeedFirst)
            .unwrap(),
    );
    assert!(kept.is_mapped() && !kept.is_block_cached(), "speed first keeps the file mapped, not block-cached");
    assert!(mapped.is_block_cached(), "memory first reads through BlockFile");
    assert_eq!(encode(kept.to_parts(), &kept.meta), image, "speed first: serialize(parse(f)) == f");
    assert_eq!(&*kept.image(), &*mapped.image(), "the two modes read the same image");
    crate::digits::DigitTable::of_core(kept.clone()).unwrap().same_as(&from_file).unwrap();
    let text_cur = crate::engine::load_curated_mask(&text, &dir, true).unwrap();
    let mapped_lex = Lexicon::over(mapped.clone());
    let mapped_cur = crate::engine::load_curated_mask(&mapped_lex, &dir, true).unwrap();
    assert_eq!(text_cur.curated_bits, mapped_cur.curated_bits, "curated_bits parity");
    let mut text_pe = text_cur.pred_excl;
    text_pe.sort_unstable();
    text_pe.dedup();
    assert_eq!(text_pe, mapped_cur.pred_excl, "pred_excl parity");
    drop((mapped_lex, from_file, mapped, kept));
    std::fs::remove_dir_all(&d).unwrap();
}
