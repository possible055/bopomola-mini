use super::index::*;
use crate::lm::tests::lm_bytes;
use crate::lm::{Lm, LmError};
use crate::storage::backing::AssetMode;
use crate::storage::sha256::sha256;
use crate::{le32, le64};
use std::path::Path;

/// Vocab `<s> </s> a b`; contexts `<s>` (total 5: a 3, b 2) and `a` (total 4: `</s>` 2). V + 1 is odd, so the image has padding.
fn model() -> Vec<u8> {
    lm_bytes(&["<s>", "</s>", "a", "b"], &[0, 0, 6, 4], &[(0, 5, &[(2, 3), (3, 2)]), (2, 4, &[(1, 2)])])
}

/// The same vocabulary and contexts with other counts: another model with the same V and C.
fn other_model() -> Vec<u8> {
    lm_bytes(&["<s>", "</s>", "a", "b"], &[0, 0, 5, 5], &[(0, 6, &[(2, 3), (3, 2)]), (2, 4, &[(1, 3)])])
}

fn image(m: &[u8]) -> Vec<u8> {
    Lm::parse(m).unwrap().index_image().unwrap()
}

/// Why `idx` is refused for the model `m` (`None`: it is accepted). Any error that is not about the index fails the test.
fn refusal(m: &[u8], idx: &[u8]) -> Option<LmIdxError> {
    match Lm::parse_indexed(m, idx) {
        Ok(_) => None,
        Err(LmError::Index(e)) => Some(e),
        Err(e) => panic!("not an index error: {e:?}"),
    }
}

/// The image of `model()` changed by `f`.
fn case(f: impl FnOnce(&mut Vec<u8>)) -> Option<LmIdxError> {
    let m = model();
    let mut b = image(&m);
    f(&mut b);
    refusal(&m, &b)
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("shanjie-lmidx-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The model's words and contexts answer the same from the built tables and from an image, and the image is the layout the spec gives.
#[test]
fn an_image_round_trips_and_reads_like_the_built_tables() {
    let m = model();
    let built = Lm::parse(&m).unwrap();
    let b = built.index_image().unwrap();
    assert_eq!(b, built.index_image().unwrap(), "two encodings, the same bytes");
    // The header, 5 offsets, 4 bytes of padding, 2 weights.
    assert_eq!((b.len(), le64(&b, V_AT), le64(&b, C_AT)), (HEADER_LEN + 20 + 4 + 16, 4, 2));
    assert_eq!((le64(&b, VOFF_AT), le64(&b, VOFF_AT + 8), le64(&b, BACK_AT), le64(&b, BACK_AT + 8)), (96, 20, 120, 16));
    assert_eq!(b[SHA_AT..SHA_AT + 32], sha256(&m));
    assert!(b.len() as u64 <= max_len(m.len() as u64));
    let view = Lm::parse_indexed(&m, &b).unwrap();
    assert!(view.index_is_view() && !built.index_is_view());
    assert_eq!(
        (built.index_source(), view.index_source()),
        ("text", "text"),
        "an image in memory is not a mapped file"
    );
    built.index_same_as(&view).unwrap();
    assert_eq!(view.index_image().unwrap(), b, "serialize(load(f)) == f");
    assert_eq!((view.sha256(), view.identity()), (built.sha256(), built.identity()));
    for w in ["<s>", "</s>", "a", "b", "", "aa", "c", "\u{1}"] {
        assert_eq!(view.word_id(w), built.word_id(w), "word_id {w:?}");
        for v in ["<s>", "a", "b", "zz"] {
            assert_eq!(view.prob(v, w, 0.125).to_bits(), built.prob(v, w, 0.125).to_bits(), "prob {v:?} {w:?}");
            assert_eq!(view.has_bigram(v, w), built.has_bigram(v, w));
        }
    }
    assert_eq!(view.word_ids(["a", "b", "c", "a"].into_iter()), built.word_ids(["a", "b", "c", "a"].into_iter()));
}

#[test]
fn index_file_cases() {
    use LmIdxError as E;
    assert_eq!(case(|_| {}), None);
    // (1) the header, with the model's hash and V.
    assert_eq!(case(|b| b.truncate(11)), Some(E::Size), "shorter than the magic and the version");
    assert_eq!(case(|b| b[0] = b'X'), Some(E::Magic));
    assert_eq!(case(|b| put32(b, 8, 2)), Some(E::Version));
    assert_eq!(
        case(|b| {
            put32(b, 8, 2);
            b.truncate(40);
        }),
        Some(E::Version),
        "another version, however short"
    );
    assert_eq!(case(|b| b.truncate(HEADER_LEN - 1)), Some(E::Size), "shorter than the header");
    assert_eq!(case(|b| b[12] = 1), Some(E::Header), "a reserved byte");
    assert_eq!(case(|b| b[SHA_AT + 31] ^= 1), Some(E::ModelHash));
    assert_eq!(
        refusal(&model(), &image(&other_model())),
        Some(E::ModelHash),
        "built from another model with the same V and C"
    );
    assert_eq!(refusal(&other_model(), &image(&model())), Some(E::ModelHash));
    // The model hash is compared before anything about the tables: a file of another model with other tables too is still `ModelHash`.
    let mut both = image(&other_model());
    put32(&mut both, HEADER_LEN, 7);
    assert_eq!(refusal(&model(), &both), Some(E::ModelHash));
    assert_eq!(case(|b| put64(b, V_AT, 5)), Some(E::Vocab));
    assert_eq!(case(|b| put64(b, V_AT, 3)), Some(E::Vocab));
    assert_eq!(case(|b| put64(b, VOFF_AT, 104)), Some(E::VoffLayout), "the offsets moved");
    assert_eq!(case(|b| put64(b, VOFF_AT + 8, 28)), Some(E::VoffLayout), "the offsets' length 8 bytes more");
    assert_eq!(case(|b| put64(b, VOFF_AT + 8, 16)), Some(E::VoffLayout), "one offset short");
    assert_eq!(case(|b| put64(b, VOFF_AT + 8, u64::MAX)), Some(E::VoffLayout), "a length that overflows");
    assert_eq!(case(|b| b.truncate(HEADER_LEN + 16)), Some(E::VoffLayout), "the file ends inside the offsets");
    // (2) the offsets: each is where the model's record starts, the last where the unigram counts start.
    let at = |i: usize| HEADER_LEN + 4 * i;
    for i in 0..=4 {
        assert_eq!(
            case(|b| {
                let x = le32(b, at(i));
                put32(b, at(i), x + 1);
            }),
            Some(E::Voff),
            "offset {i} one more"
        );
        assert_eq!(case(|b| put32(b, at(i), u32::MAX)), Some(E::Voff), "offset {i} past the model's end");
        assert_eq!(case(|b| put32(b, at(i), 0)), Some(E::Voff), "offset {i} zero");
    }
    assert_eq!(
        case(|b| {
            let (x, y) = (le32(b, at(2)), le32(b, at(3)));
            put32(b, at(2), y);
            put32(b, at(3), x);
        }),
        Some(E::Voff),
        "two offsets swapped"
    );
    // (3) C and the weights' section.
    assert_eq!(case(|b| put64(b, C_AT, 3)), Some(E::Contexts));
    assert_eq!(case(|b| put64(b, C_AT, 1)), Some(E::Contexts));
    assert_eq!(case(|b| put64(b, BACK_AT, 128)), Some(E::BackLayout), "the weights moved");
    assert_eq!(case(|b| put64(b, BACK_AT + 8, 24)), Some(E::BackLayout), "the weights' length 8 bytes more");
    assert_eq!(
        case(|b| {
            put64(b, BACK_AT + 8, 24);
            b.extend_from_slice(&[0; 8]);
        }),
        Some(E::BackLayout),
        "the length and the file 8 bytes more"
    );
    assert_eq!(case(|b| put64(b, BACK_AT + 8, u64::MAX)), Some(E::BackLayout), "a length that overflows");
    for i in 116..120 {
        assert_eq!(case(|b| b[i] = 1), Some(E::BackLayout), "padding byte {i} not zero");
    }
    assert_eq!(case(|b| b.push(0)), Some(E::BackLayout), "a byte after the weights");
    assert_eq!(case(|b| b.truncate(b.len() - 8)), Some(E::BackLayout), "the file ends before the last weight");
    assert_eq!(case(|b| b.truncate(120)), Some(E::BackLayout), "no weights");
    // (4) the weights, by their bits.
    for i in 0..2 {
        for bit in [0, 31, 52, 63] {
            assert_eq!(
                case(|b| {
                    let x = le64(b, 120 + 8 * i);
                    put64(b, 120 + 8 * i, x ^ (1 << bit));
                }),
                Some(E::CtxBack),
                "weight {i}, bit {bit}"
            );
        }
    }
    assert_eq!(
        case(|b| {
            let (x, y) = (le64(b, 120), le64(b, 128));
            put64(b, 120, y);
            put64(b, 128, x);
        }),
        Some(E::CtxBack),
        "two weights swapped"
    );
    // A model the parser refuses is the model's error, with or without an index.
    let m = model();
    assert_eq!(
        Lm::parse_indexed(&m[..m.len() - 1], &image(&m)).err(),
        Some(LmError::Index(E::ModelHash)),
        "a cut model is another model"
    );
    assert_eq!(Lm::parse_indexed(b"SJLM0001", &image(&m)).err(), Some(LmError::Format));
}

/// The file holds no byte a load does not check against the model or the layout: every image of `model()` with one bit changed is refused.
#[test]
fn every_single_bit_change_is_refused() {
    let m = model();
    let base = image(&m);
    for i in 0..base.len() {
        for bit in 0..8 {
            let mut b = base.clone();
            b[i] ^= 1 << bit;
            assert!(refusal(&m, &b).is_some(), "byte {i}, bit {bit}: accepted");
        }
    }
    println!("lmidx single-bit changes: {} tried, all refused", base.len() * 8);
}

/// Who reads the file (docs/spec/models.md §2.4): `load_indexed` (and `load_indexed_for_profile`, the same parse) alone. `Beside` takes `<model>.sjli` when there is one and builds the tables
/// when there is none; a file that is there and fails is an error, never the built tables. `load_opts` (every other load, the colloquial
/// table's among them) never reads one, whatever sits beside the model.
#[test]
fn only_load_indexed_reads_the_file_beside_the_model() {
    use crate::lm::LmIdxFrom::{Beside, File, Image};
    let d = scratch("beside");
    let (main, colloq) = (d.join("bigram.sjlm"), d.join("colloquial.sjlm"));
    std::fs::write(&main, model()).unwrap();
    std::fs::write(&colloq, other_model()).unwrap();
    let plain = |p: &Path| Lm::load_opts(p, false, false, &[]);
    let source = |r: Result<Lm, LmError>| r.map(|lm| lm.index_source());
    assert_eq!(source(Lm::load_plain_indexed(&main, Beside)), Ok("text"), "no file: built");
    let (side, image) = (d.join("bigram.sjli"), build_image(&main).unwrap());
    assert_eq!(image, build_image(&main).unwrap(), "two builds, the same bytes");
    crate::lexbin::write_atomic(&side, &image).unwrap();
    check_file(&main, &side).unwrap();
    assert_eq!(source(Lm::load_plain_indexed(&main, Beside)), Ok("mmap"));
    assert_eq!(source(Lm::load_plain_indexed(&main, File(&side))), Ok("mmap"));
    assert_eq!(source(Lm::load_plain_indexed(&main, Image(image.clone()))), Ok("text"));
    assert_eq!(source(plain(&main)), Ok("text"), "load_opts never reads it");
    Lm::load_plain_indexed(&main, Beside).unwrap().index_same_as(&plain(&main).unwrap()).unwrap();
    // The colloquial table, in the same folder as a valid bigram.sjli, and with a broken colloquial.sjli beside it: loaded as ever, from the heap.
    let table = || crate::colloquial::ColloquialTable::load(&colloq).map(|t| t.lm().index_source());
    assert_eq!(table().ok(), Some("text"));
    std::fs::write(d.join("colloquial.sjli"), b"not an index").unwrap();
    assert_eq!(table().ok(), Some("text"));
    assert_eq!(source(plain(&colloq)), Ok("text"));
    assert_eq!(
        source(Lm::load_plain_indexed(&colloq, Beside)),
        Err(LmError::Index(LmIdxError::Magic)),
        "the one entry that reads it refuses it"
    );
    // A file bound to another model, named for the main model: refused, not replaced by the built tables.
    assert_eq!(source(Lm::load_plain_indexed(&colloq, File(&side))), Err(LmError::Index(LmIdxError::ModelHash)));
    assert!(check_file(&colloq, &side).unwrap_err().contains("ModelHash"));
    // The build never reads the file beside the model: a stale one there changes nothing.
    crate::lexbin::write_atomic(&side, &build_image(&colloq).unwrap()).unwrap();
    assert_eq!(
        source(Lm::load_plain_indexed(&main, Beside)),
        Err(LmError::Index(LmIdxError::ModelHash)),
        "stale: an error"
    );
    assert_eq!(build_image(&main).unwrap(), image, "the build with a stale file beside the model");
    // Sizes and files that cannot be opened.
    std::fs::write(&side, b"").unwrap();
    assert_eq!(source(Lm::load_plain_indexed(&main, Beside)), Err(LmError::Index(LmIdxError::Size)), "empty");
    std::fs::write(&side, vec![0u8; model().len() + 129]).unwrap();
    assert_eq!(
        source(Lm::load_plain_indexed(&main, Beside)),
        Err(LmError::Index(LmIdxError::Size)),
        "longer than any index of this model"
    );
    std::fs::remove_file(&side).unwrap();
    assert_eq!(
        source(Lm::load_plain_indexed(&main, File(&side))),
        Err(LmError::Index(LmIdxError::Io)),
        "a named file must be there"
    );
    assert!(
        LmError::Index(LmIdxError::Voff).to_string().contains(".sjli")
            && LmError::Index(LmIdxError::Voff).to_string().contains("Voff")
    );
    // A valid model whose own filename ends in `.sjli`: `side == path`, so `Beside` treats it as no side index and builds heap tables.
    let self_sjli = d.join("model.sjli");
    std::fs::write(&self_sjli, model()).unwrap();
    assert_eq!(source(Lm::load_plain_indexed(&self_sjli, Beside)), Ok("text"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn dense_model_matches_sparse_scores_and_rejects_invalid_embedded_tables() {
    use crate::lm::LmIdxFrom::{Beside, File, Image};
    let words = ["<s>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"];
    let mut uni = [0u64; 18];
    uni[2] = 300;
    uni[3] = 4;
    let edges: Vec<_> = (2..18).map(|i| (i, 1)).collect();
    let sparse = lm_bytes(&words, &uni, &[(0, 20, &edges), (2, 400, &[(1, 300), (3, 4)])]);
    let reference = Lm::parse(&sparse).unwrap();
    let mut dense = b"SJLM0002".to_vec();
    dense.extend([18u32, 2, 18, 0].into_iter().flat_map(u32::to_le_bytes));
    dense.extend(20u64.to_le_bytes());
    dense.extend(4u64.to_le_bytes());
    dense.extend(0.75f64.to_le_bytes());
    dense.extend([23u32, 1, 1, 1, 1].into_iter().flat_map(u32::to_le_bytes));
    dense.resize(96, 0);
    dense.extend([0u32, 3].into_iter().chain(7..=23).flat_map(u32::to_le_bytes));
    dense.extend(words.concat().as_bytes());
    dense.extend([0, 0, 255, 4]);
    dense.extend([0; 14]);
    dense.extend(2u32.to_le_bytes());
    dense.extend(300u64.to_le_bytes());
    dense.extend([0u32, 16, 16].into_iter().chain([18; 16]).flat_map(u32::to_le_bytes));
    dense.extend([20, 0, 255]);
    dense.extend([0; 15]);
    dense.extend(2u32.to_le_bytes());
    dense.extend(400u64.to_le_bytes());
    dense.extend((2u32..18).map(|id| id | 1 << 24).flat_map(u32::to_le_bytes));
    dense.extend([1u32 | 255 << 24, 3 | 4 << 24, 16, 300, 0].into_iter().flat_map(u32::to_le_bytes));
    dense.extend(0.8f64.to_le_bytes());
    let dir = scratch("dense");
    let path = dir.join("bigram.sjlm");
    std::fs::write(&path, &dense).unwrap();
    std::fs::write(path.with_extension("sjli"), b"obsolete").unwrap();
    let mapped = Lm::load_plain_indexed(&path, Beside).unwrap();
    assert_eq!(mapped.index_source(), "mmap");
    let mut text = String::from("ㄧ-ㄧ 一一 -1.0\n");
    for c in "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸零".chars() {
        text.push_str(&format!("ㄧ {c} -1.0\n"));
    }
    let lex = std::sync::Arc::new(crate::Lexicon::parse(&text).unwrap());
    let mut mask = crate::lm::CapMask::new(&lex);
    mask.feed_line(&lex, &std::collections::HashSet::<&str>::new(), "ㄧ-ㄧ\t一一\t-1.0\tslang", false);
    for (lm, count, split) in [(&reference, crate::PER_KEY, 1), (&mapped, 20, 0)] {
        let cap = crate::lm::CappedLexicon::with_packs_ceil_curated(lex.clone(), "", "", lm, None, None, Some(&mask))
            .unwrap();
        let paths = crate::lm::decode_segment_learned(
            &cap,
            &["ㄧ".into()],
            lm,
            lm.scoring(crate::lm::Profile::Chat),
            "<s>",
            crate::lm::End::Eos,
            64,
            None,
            true,
        )
        .unwrap();
        assert_eq!(paths.len(), count);
        assert_eq!(
            cap.broken_curated_counts(&[&["一一"][..], &["一", "一"], &["一", "二"], &["二二"]]),
            [0, split, 1, 0]
        );
    }
    let whole = Lm::load_opts_mode(&path, false, false, &[], AssetMode::SpeedFirst).unwrap();
    for lm in [Lm::parse(&dense).unwrap(), mapped, whole] {
        assert_eq!(lm.identity(), reference.identity());
        let startup = lm.startup_view();
        for word in words.into_iter().chain(["missing"]) {
            assert_eq!(lm.word_id(word), reference.word_id(word));
            assert_eq!(startup.count(word), reference.count(word));
            assert_eq!(lm.count(word), reference.count(word));
            let successors = lm.successor_ids(word);
            let expected = reference.successor_ids(word);
            assert!(successors.iter().eq(expected.iter()));
            assert!(
                lm.plain_ctx(lm.context_of(word)).seen().eq(reference.plain_ctx(reference.context_of(word)).seen())
            );
            let pred = lm.pred_ctx(word);
            for next in words {
                let id = reference.word_id(next).unwrap();
                let found = pred.find_succ(&lm, id);
                assert_eq!(found.map(|(i, _)| i), expected.binary_search(&id).ok());
                assert_eq!(successors.binary_search(&id), expected.binary_search(&id));
                assert_eq!(lm.prob(word, next, 0.2).to_bits(), reference.prob(word, next, 0.2).to_bits());
                assert_eq!(
                    pred.word_by_id_found(&lm, 0.5.into(), Some(id), found, -1.0).to_bits(),
                    reference.word(0.5, word, next, -1.0).to_bits()
                );
            }
        }
    }
    let unsupported = Some(LmError::Index(LmIdxError::UnsupportedModel));
    assert_eq!(Lm::parse_indexed(&dense, &[]).err(), unsupported);
    assert_eq!(Lm::load_plain_indexed(&path, File(&dir.join("missing"))).err(), unsupported);
    assert_eq!(Lm::load_plain_indexed(&path, Image(vec![])).err(), unsupported);
    assert!(build_image(&path).unwrap_err().contains("UnsupportedModel"));
    for i in [20, 68, 96, dense.len() - 20, dense.len() - 12, dense.len() - 1] {
        let mut invalid = dense.clone();
        invalid[i] ^= 1;
        assert_eq!(Lm::parse(&invalid).err(), Some(LmError::Format), "byte {i}");
    }
    assert_eq!(Lm::parse(&dense[..dense.len() - 1]).err(), Some(LmError::Format));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dense_model_searches_each_successor_run_and_streams_counts_across_pages() {
    const N: u32 = 2048;
    let words: Vec<_> = (2..N + 2).map(|i| format!("{i:04}")).collect();
    let mut dense = b"SJLM0002".to_vec();
    dense.extend([N + 2, N, (N - 1) * 16 + N, 0].into_iter().flat_map(u32::to_le_bytes));
    dense.extend([10_000_000u64, 4].into_iter().flat_map(u64::to_le_bytes));
    dense.extend(0.75f64.to_le_bytes());
    dense.extend([7 + 4 * N, N, N, N - 1 + N / 2, N].into_iter().flat_map(u32::to_le_bytes));
    dense.resize(96, 0);
    dense.extend([0, 3].into_iter().chain((0..=N).map(|i| 7 + 4 * i)).flat_map(u32::to_le_bytes));
    dense.extend(b"<s></s>");
    dense.extend(words.concat().as_bytes());
    dense.extend([0, 0]);
    dense.extend([255; N as usize]);
    dense.extend((2..N + 2).flat_map(u32::to_le_bytes));
    dense.extend((2..N + 2).flat_map(|i| (1000 + i as u64).to_le_bytes()));
    let last = (N - 1) * 16;
    dense.extend([0, 0].into_iter().chain((0..N).map(|i| 16 * i)).chain([last + N]).flat_map(u32::to_le_bytes));
    dense.extend([0, 0]);
    dense.extend([255; N as usize]);
    dense.extend((2..N + 2).flat_map(u32::to_le_bytes));
    let totals = (2..N + 1).map(|i| 1000 + i as u64).chain([3_000_000]);
    dense.extend(totals.clone().flat_map(u64::to_le_bytes));
    let edges = (0..N - 1)
        .flat_map(|i| (2..18).map(move |w| (w, if w == 2 { 300 + i } else { 1 })))
        .chain((2..N + 2).map(|w| (w, if w % 2 == 0 { 300 + w } else { 1 })));
    dense.extend(edges.clone().flat_map(|(w, k)| (w | k.min(255) << 24).to_le_bytes()));
    let overflows = edges.clone().enumerate().filter(|(_, (_, k))| *k >= 255);
    dense.extend(overflows.clone().flat_map(|(i, _)| (i as u32).to_le_bytes()));
    dense.extend(overflows.flat_map(|(_, (_, k))| k.to_le_bytes()));
    dense.extend((2..N + 2).flat_map(u32::to_le_bytes));
    let mut edges = edges;
    for (i, total) in totals.enumerate() {
        let degree = if i == N as usize - 1 { N } else { 16 };
        let kept: f64 = edges.by_ref().take(degree as usize).map(|(_, k)| k as f64 - 0.75).sum();
        dense.extend((1.0 - kept / total as f64).to_le_bytes());
    }
    let dir = scratch("dense-pages");
    let path = dir.join("bigram.sjlm");
    std::fs::write(&path, &dense).unwrap();
    for mode in [AssetMode::MemoryFirst, AssetMode::SpeedFirst] {
        let lm = Lm::load_opts_mode(&path, false, false, &[], mode).unwrap();
        for (i, word) in words.iter().enumerate() {
            assert_eq!(lm.word_id(word), Some(i as u32 + 2));
            assert_eq!(lm.count(word), 1002 + i as u64);
        }
        assert_eq!(lm.word_id("1024a"), None);
        for (i, word) in words[..words.len() - 1].iter().enumerate() {
            let total = 1002.0 + i as f64;
            assert_eq!(lm.prob(word, "0002", 0.0), (299.25 + i as f64) / total);
            assert_eq!(lm.prob(word, "0018", 1.0), 1.0 - (303.0 + i as f64) / total);
        }
        let word = words.last().unwrap();
        let ctx = lm.context_of(word);
        let pred = lm.pred_ctx(word);
        let plain = lm.plain_ctx(ctx);
        assert_eq!(
            plain.seen_in(&[(3, 5), (1023, 1026), (2048, 2055)]).collect::<Vec<_>>(),
            [(3, 1), (4, 304), (1023, 1), (1024, 1324), (1025, 1), (2048, 2348), (2049, 1)]
        );
        let mut seen = plain.seen();
        for w in 2..N + 2 {
            let count = if w % 2 == 0 { 300 + w } else { 1 };
            assert_eq!(seen.next(), Some((w, count)));
            assert_eq!(pred.find_succ(&lm, w), Some(((w - 2) as usize, count)));
            assert_eq!(lm.find_successor(ctx, w), Some(((last + w - 2) as usize, count)));
        }
        assert_eq!(seen.next(), None);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
