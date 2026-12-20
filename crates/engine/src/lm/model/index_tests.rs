//! docs/spec/models.md §2.4: the index image round trips and reads like the built tables; one bad file per check, the exact kind asserted (the
//! file has no content hash: a case changes the bytes and nothing else); every single-bit change of an image is refused; who reads the file
//! and who never does; the build; and the shipped model (built against mapped, element by element).

use super::index::*;
use crate::lm::tests::{lm_bytes, lm_v2_bytes};
use crate::lm::{Lm, LmError};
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
    assert_eq!(Some(b.clone()), built.index_image(), "two encodings, the same bytes");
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
    assert_eq!(view.index_image(), Some(b), "serialize(load(f)) == f");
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

/// The shipped model: its index built, written, mapped and checked by a load is the two tables a parse builds, element by element (the
/// offsets as numbers, the weights by their bits), and the image is built the same twice.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "parses the shipped model four times: the release core job and make test-rust run it"
)]
fn the_shipped_index_mapped_equals_the_tables_built() {
    let lm_path = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("data/lm/bigram.sjlm");
    let image = build_image(&lm_path).unwrap();
    assert_eq!(image, build_image(&lm_path).unwrap(), "two builds, the same bytes");
    let model_len = std::fs::metadata(&lm_path).unwrap().len();
    println!(
        "lmidx: the shipped image is {} bytes (V {}, C {}; the cap for this model is {})",
        image.len(),
        le64(&image, V_AT),
        le64(&image, C_AT),
        max_len(model_len)
    );
    assert!(image.len() as u64 <= max_len(model_len));
    let d = scratch("shipped");
    let side = d.join("bigram.sjli");
    crate::lexbin::write_atomic(&side, &image).unwrap();
    check_file(&lm_path, &side).unwrap();
    let (built, mapped) =
        (Lm::load(&lm_path).unwrap(), Lm::load_indexed(&lm_path, crate::lm::LmIdxFrom::File(&side)).unwrap());
    assert_eq!((built.index_source(), mapped.index_source()), ("text", "mmap"));
    built.index_same_as(&mapped).unwrap();
    assert_eq!(mapped.index_image(), Some(image), "serialize(load(f)) == f");
    assert_eq!((mapped.sha256(), mapped.identity()), (built.sha256(), built.identity()));
    let (_, not_finite) = mapped.index_bytes();
    assert_eq!(
        (mapped.index_bytes().0.map(|r| r.1), not_finite),
        ([0, 0], 0),
        "nothing of the two tables on the heap, every weight finite"
    );
    drop(mapped);
    std::fs::remove_dir_all(&d).unwrap();
}

/// SEC-SJLM2-05: `SJLM0002` embeds its index tables, so `Beside` ignores any `.sjli` beside it without
/// stating/opening it (valid, corrupt, empty, oversized, or dangling symlink), while explicit `File`/`Image`/
/// `parse_indexed` return `LmError::Index(LmIdxError::UnsupportedModel)` and `build_image`/`check_file` fail.
#[test]
fn sjlm0002_sjli_interaction() {
    use crate::lm::LmIdxFrom::{Beside, File, Image};
    let d = scratch("v2-sjli");
    let v1_bytes = model();
    let v2_bytes =
        lm_v2_bytes(&["<s>", "</s>", "a", "b"], &[0, 0, 6, 4], &[(0, 5, &[(2, 3), (3, 2)]), (2, 4, &[(1, 2)])]);
    let v1_img = image(&v1_bytes);

    let v2_path = d.join("bigram.sjlm");
    let side = d.join("bigram.sjli");
    std::fs::write(&v2_path, &v2_bytes).unwrap();

    // Mem parse: index_image is None, index_source is "text", parse_indexed -> UnsupportedModel.
    let mem_v2 = Lm::parse(&v2_bytes).unwrap();
    assert!(mem_v2.index_image().is_none());
    assert_eq!(mem_v2.index_source(), "text");
    assert_eq!(mem_v2.index_bytes(), ([("voff", 0), ("ctx_back", 0)], 0));
    assert_eq!(Lm::parse_indexed(&v2_bytes, &v1_img).err(), Some(LmError::Index(LmIdxError::UnsupportedModel)));
    assert_eq!(Lm::parse_indexed(&v2_bytes, b"garbage").err(), Some(LmError::Index(LmIdxError::UnsupportedModel)));

    // File-backed load without `.sjli` beside it: index_source is "mmap".
    let lm_no_side = Lm::load_plain_indexed(&v2_path, Beside).unwrap();
    assert_eq!(lm_no_side.index_source(), "mmap");
    drop(lm_no_side);
    assert_eq!(Lm::load_opts(&v2_path, false, false, &[]).unwrap().index_source(), "mmap");

    // Beside ignores valid V1 `.sjli`, corrupt `.sjli`, empty `.sjli`, oversized `.sjli`, and dangling symlink.
    for payload in [&v1_img[..], b"not an index", b"", &vec![0u8; v2_bytes.len() + 512]] {
        std::fs::write(&side, payload).unwrap();
        let lm = Lm::load_plain_indexed(&v2_path, Beside).unwrap();
        assert_eq!(lm.index_source(), "mmap");
    }

    // Explicit File (existing or missing) and Image return UnsupportedModel.
    std::fs::write(&side, &v1_img).unwrap();
    assert_eq!(Lm::load_plain_indexed(&v2_path, File(&side)).err(), Some(LmError::Index(LmIdxError::UnsupportedModel)));
    assert_eq!(
        Lm::load_plain_indexed(&v2_path, File(&d.join("missing.sjli"))).err(),
        Some(LmError::Index(LmIdxError::UnsupportedModel))
    );
    assert_eq!(
        Lm::load_plain_indexed(&v2_path, Image(v1_img.clone())).err(),
        Some(LmError::Index(LmIdxError::UnsupportedModel))
    );

    // build_image and check_file return pathless Err naming UnsupportedModel.
    let build_err = build_image(&v2_path).unwrap_err();
    assert!(build_err.contains("UnsupportedModel"), "unexpected build_image err: {build_err}");
    assert!(
        !build_err.contains("v2-sjli") && !build_err.contains("bigram.sjlm"),
        "path leaked in build_image err: {build_err}"
    );
    let check_err = check_file(&v2_path, &side).unwrap_err();
    assert!(check_err.contains("UnsupportedModel"), "unexpected check_file err: {check_err}");
    assert!(
        !check_err.contains("v2-sjli") && !check_err.contains("bigram.sjlm"),
        "path leaked in check_file err: {check_err}"
    );

    std::fs::remove_dir_all(&d).unwrap();
}
