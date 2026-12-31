mod core;
mod digits;
mod mutation;

use super::*;
use crate::lexicon::{Core, CoreBytes, CoreParts, Lexicon, OverlayLayer, VariantOrder};
use crate::lm::Lm;
use std::path::Path;

/// `super::open` in memory-first mode, the mode every test here is about unless it names the other (docs/spec/c-abi.md §5.6).
fn open(path: &Path, data_dir: &Path, names: bool, neutral_delta: f64, verify_hashes: bool) -> R<Core> {
    super::open(path, data_dir, names, neutral_delta, verify_hashes, crate::engine::AssetMode::MemoryFirst)
}

const BASE: &str = "ㄅㄚ 八 -3\nㄅㄚ 巴 -3.5\nㄅㄚ 吧 -4\nㄇㄚ 媽 -3\nㄇㄚ 馬 -3.2\nㄅㄚ-ㄇㄚ 巴媽 -5\nㄅㄚ-ㄅㄚ 爸爸 -4\nㄆㄚ 怕 -3.3\nㄉㄚ 大 -2.9\nㄉㄚ 打 -3.1\nㄇㄚ˙ 嗎 -3\n";
const OVERLAY: &str = "ㄅㄚ\t叭\t-4.5\tmanual\nㄇㄚ\t八\t-6\twikt\nㄋㄧˇ-ㄏㄠˇ\t你好\t-4\tmanual\nㄋㄧˇ\t你\t-3\t0\nㄏㄠˇ\t好\t-3\t0\nㄗㄚ˙\t咋\t-5\tcolloq\nㄇㄚ\t嘛\t-5\tcolloq\nㄇㄚ\t麼\t-5.5\tcolloq\n";
/// Two rows, the second's reading before the first's: the rows stay in the table's order.
const VARIANTS: &str = "ㄉㄚ\t打\t大\tx\nㄅㄚ\t巴\t八\tx\n";

fn small() -> Lexicon {
    Lexicon::parse_layers(BASE, &[(OVERLAY, OverlayLayer::Overlay)], Some(&VariantOrder::parse(VARIANTS).unwrap()))
        .unwrap()
}

fn shippable_parts(l: &Lexicon) -> CoreParts {
    let mut p = l.core.to_parts();
    p.curated_bits = vec![0; p.by_word.len().div_ceil(64)];
    p
}

fn image_of(l: &Lexicon) -> Vec<u8> {
    encode(shippable_parts(l), &l.core.meta)
}

fn rehash(b: &mut [u8]) {
    let h = content_hash(b);
    b[HASH_AT..HASH_AT + 32].copy_from_slice(&h);
}

/// The image of `small()` changed by `f` at the byte level, its hash recomputed.
fn raw_case(f: impl FnOnce(&mut Vec<u8>)) -> Result<(), LexbinError> {
    let mut b = image_of(&small());
    f(&mut b);
    if b.len() >= HASH_AT + 32 {
        rehash(&mut b);
    }
    check_image(&b)
}

/// The tables of `small()` changed by `f`, encoded (the hash is the encoder's).
fn parts_case(f: impl FnOnce(&mut CoreParts)) -> Result<(), LexbinError> {
    let l = small();
    let mut p = shippable_parts(&l);
    f(&mut p);
    check_image(&encode(p, &l.core.meta))
}

/// `parts_case`, `decode` only: what decoding alone refuses (the caps counted before anything is allocated past them), `validate` not run.
fn decode_case(f: impl FnOnce(&mut CoreParts)) -> Result<(), LexbinError> {
    let l = small();
    let mut p = l.core.to_parts();
    f(&mut p);
    decode(CoreBytes::Owned(encode(p, &l.core.meta).into_boxed_slice().into())).map(|_| ())
}

fn seg(b: &[u8], i: usize) -> (usize, usize) {
    container(b).unwrap()[i]
}

/// Section `i` of `small()`'s image (for the byte-level cases, which change a copy of it).
fn sg(i: usize) -> (usize, usize) {
    seg(&image_of(&small()), i)
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// The reading index of `key` in the parts.
fn ri(p: &CoreParts, key: &[&str]) -> usize {
    p.find(&p.ids(&key.iter().map(|s| s.to_string()).collect::<Vec<_>>())).unwrap()
}

/// xorshift64*: fixed seeds, the same mutations every run.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn lm() -> Lm {
    Lm::load(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("data/lm/bigram.sjlm"),
    )
    .expect("data/lm/bigram.sjlm")
}

fn scratch(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("shanjie-lexbin-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A data directory with the small lexicon's text files (and an empty rerank-protect list, which the loader reads).
fn small_dir(name: &str) -> std::path::PathBuf {
    let d = scratch(name);
    for (f, t) in [
        ("mcbpmf-data.txt", BASE),
        ("overlay-add.tsv", OVERLAY),
        ("sandhi-add.tsv", "ㄅㄚ\t捌\t-6\t0\n"),
        ("names-add.tsv", "ㄉㄚ\t達\t-6\t0\n"),
        ("variant-order.tsv", VARIANTS),
        ("rerank-protect.tsv", ""),
    ] {
        std::fs::write(d.join(f), t).unwrap();
    }
    d
}

#[test]
fn default_pack_image_preserves_the_streamed_layer_and_rejects_stale_data() {
    use crate::assets::{LEXICON_BIN_FILE, LoadError, PACK_ACG, PACK_DEFAULT, load_lexicon_engine};
    use crate::engine::AssetMode;
    use std::fs;

    let root = small_dir("packimg");
    let dir = root.join("lexicon");
    let packs = root.join("packs");
    fs::create_dir(&dir).unwrap();
    fs::create_dir(&packs).unwrap();
    let acg = "ㄅㄚ\t扒\t-3.1\tacg-oov\nㄇㄚ-ㄅㄚ\t媽巴\t-5\t0\n";
    for (file, text) in [
        ("acg-add.tsv", acg),
        ("it-add.tsv", "ㄅㄚ\t扒\t-4\t0\nㄇㄚ-ㄅㄚ\t馬巴\t-4.5\t0\n"),
        ("meme-add.tsv", "ㄆㄚ\t媽\t-2\t0\n"),
        ("beauty-add.tsv", "ㄅㄚ-ㄇㄚ-ㄈㄚ\t八馬發\t-6\t0\n"),
        ("beauty-protect.tsv", "八馬發\tㄅㄚ ㄇㄚ ㄈㄚ\ttest\n"),
    ] {
        fs::write(packs.join(file), text).unwrap();
    }
    let image = build_image(&root).unwrap();
    write_atomic(&root.join(LEXICON_BIN_FILE), &image).unwrap();
    write_atomic(&dir.join(LEXICON_BIN_FILE), &image).unwrap();
    fs::write(dir.join("rerank-protect.tsv"), "").unwrap();
    let load = |mask, mode| load_lexicon_engine(None, &dir, Some((&packs, mask)), mode);
    let text = load(PACK_DEFAULT, AssetMode::MemoryFirst).unwrap();
    let path = dir.join(packimg::FILE);
    let mut bytes = packimg::build_image(&root, &packs, &path).unwrap();
    write_atomic(&path, &bytes).unwrap();
    for mode in [AssetMode::MemoryFirst, AssetMode::SpeedFirst] {
        let mapped = load(PACK_DEFAULT, mode).unwrap();
        for r in text.layer_readings() {
            let key = text.reading_key_names(r);
            assert_eq!(mapped.entries(&key), text.entries(&key));
        }
        assert_eq!(mapped.word_info("媽"), Some((vec!["ㄆㄚ".into()], -2.0)));
        assert_eq!(mapped.word_info("扒"), Some((vec!["ㄅㄚ".into()], -3.1)));
        assert_eq!(mapped.manual(), text.manual());
        assert!(mapped.is_pack_word("媽") && !mapped.is_overlay_only("媽"));
    }
    let model = root.join("bigram.sjlm");
    let lm_bytes = crate::lm::tests::lm_bytes(
        &["<s>", "</s>", "八", "媽", "扒", "馬"],
        &[0, 0, 6, 5, 4, 5],
        &[(0, 3, &[(2, 2), (3, 1)])],
    );
    let classes = crate::lm::test_classes(
        &crate::storage::sha256::sha256(&lm_bytes),
        2,
        0.3,
        &[3, 4, 0, 1, 0, 1],
        &[1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
        &[0.2; 25],
    );
    fs::write(&model, lm_bytes).unwrap();
    fs::write(root.join("classes.sjc"), classes).unwrap();
    fs::write(root.join("demote.tsv"), "").unwrap();
    let pred = root.join(crate::predidx::FILE);
    write_atomic(&pred, &crate::predidx::build_image(&root, &model).unwrap()).unwrap();
    let lm = Lm::load(&model).unwrap();
    let demote = crate::lm::Demote::parse("").unwrap();
    let cap = |lex: &std::sync::Arc<Lexicon>, mode| {
        let base = std::sync::Arc::new(lex.core_view());
        std::sync::Arc::new(crate::predidx::open_mode(&pred, base, &lm, Some(&demote), mode).unwrap())
    };
    let mut indexed = packimg::build(&root, &packs, &path, Some(&model)).unwrap();
    write_atomic(&path, &indexed).unwrap();
    for mode in [AssetMode::MemoryFirst, AssetMode::SpeedFirst] {
        let core = cap(&text, mode);
        let reference = crate::lm::CappedLexicon::layered(text.clone(), core.clone(), &lm, Some(&demote)).unwrap();
        let lex = load(PACK_DEFAULT, mode).unwrap();
        let mapped = packimg::load_model(&lex, &core, &lm, "", &demote).unwrap();
        assert!(mapped.layer_is_mapped());
        for keys in ["ㄅ", "ㄇㄚ ㄅ", "ㄆㄚ "] {
            let units = crate::predict::units_of(keys);
            let row = |index| crate::predict::predict(index, &lm, 0.5, "<s>", &units, crate::predict::Mode::P, 10);
            let expected = row(reference.predict_index(&lm));
            assert!(!expected.is_empty() && row(mapped.predict_index(&lm)) == expected);
        }
    }
    let (pos, size) = packimg::container(&indexed).unwrap()[packimg::IDX_ENTS];
    assert!(size > 0);
    indexed[pos] ^= 1;
    let digest = packimg::content_hash(&indexed);
    indexed[packimg::HASH_AT..packimg::HASH_AT + 32].copy_from_slice(&digest);
    write_atomic(&path, &indexed).unwrap();
    {
        let mode = AssetMode::MemoryFirst;
        let damaged = load(PACK_DEFAULT, mode).unwrap();
        assert!(matches!(
            packimg::load_model(&damaged, &cap(&damaged, mode), &lm, "", &demote),
            Err(packimg::PackImgError::IndexEnts)
        ));
    }
    drop(lm);
    write_atomic(&path, &bytes).unwrap();
    drop(text);
    let refusal = || match load(PACK_DEFAULT, AssetMode::MemoryFirst) {
        Err(LoadError::Parse { file, detail, .. }) if file == packimg::FILE => detail,
        _ => panic!("expected refusal of default pack image"),
    };
    fs::write(packs.join("acg-add.tsv"), acg.replace("-3.1", "-3.2")).unwrap();
    assert_eq!(refusal(), "different pack sources");
    assert_eq!(load(PACK_ACG, AssetMode::MemoryFirst).unwrap().best_word_score("扒"), Some(-3.2));
    fs::write(packs.join("acg-add.tsv"), acg).unwrap();
    fs::write(root.join("sandhi-add.tsv"), "ㄅㄚ\t捌\t-7\t0\n").unwrap();
    write_atomic(&dir.join(LEXICON_BIN_FILE), &build_image(&root).unwrap()).unwrap();
    assert_eq!(refusal(), "different core lexicon");
    bytes[80] ^= 1;
    write_atomic(&path, &bytes).unwrap();
    assert_eq!(refusal(), "damaged pack image");
    fs::remove_dir_all(root).unwrap();
}
