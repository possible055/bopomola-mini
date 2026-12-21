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
