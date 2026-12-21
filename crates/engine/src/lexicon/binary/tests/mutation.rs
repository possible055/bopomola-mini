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
