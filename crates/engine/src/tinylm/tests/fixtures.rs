use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::ManualSet;
use crate::tinylm::rerank::colloquial::Colloquial;
use crate::tinylm::{
    FLAG_EOS, FLAG_SEP, HEADER_V5, HEADER_V6, HEADER_V7, MAGIC, MAGIC_V6, MAGIC_V7, TinyLm, VERSION, VERSION_V6,
    VERSION_V7,
};

/// Uniform in +-s from a fixed LCG.
pub(super) fn rnd(state: &mut u64, s: f32) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * s
}

/// How a random matrix is stored: f32, int8 rows plus f32 scales, or (`Dequant`) f32 holding exactly what the int8 form restores to, so an int8
/// file and its `Dequant` twin are the same model, one through the int8 path and one through the f32 path.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Store {
    F32,
    Int8,
    Dequant,
}

/// A random matrix as the file stores it.
pub(super) fn put_mat(b: &mut Vec<u8>, st: &mut u64, store: Store, r: usize, c: usize) {
    let w: Vec<f32> = (0..r * c).map(|_| rnd(st, 0.3)).collect();
    if store == Store::F32 {
        w.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
        return;
    }
    let scales: Vec<f32> =
        w.chunks(c).map(|row| row.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12) / 127.0).collect();
    let q: Vec<i8> =
        w.chunks(c).zip(&scales).flat_map(|(row, s)| row.iter().map(move |x| (x / s).round() as i8)).collect();
    if store == Store::Int8 {
        b.extend(q.iter().map(|&x| x as u8));
        scales.iter().for_each(|s| b.extend_from_slice(&s.to_le_bytes()));
    } else {
        for (row, s) in q.chunks(c).zip(&scales) {
            row.iter().for_each(|&x| b.extend_from_slice(&(x as f32 * s).to_le_bytes()));
        }
    }
}

/// A vector of `n` values near `g` (LayerNorm gains near 1, the rest near 0).
pub(super) fn put_vec(b: &mut Vec<u8>, st: &mut u64, n: usize, g: f32) {
    (0..n).for_each(|_| b.extend_from_slice(&(g + rnd(st, 0.1)).to_le_bytes()));
}

/// A random SJTL0001 file written the way export_sjtl.py lays it out (d = 64, 2 layers, 4 heads, V = 120): wide enough for
/// the two matrix paths to differ in summation order.
pub(in crate::tinylm) fn random_file(int8: bool) -> Vec<u8> {
    random_file_as(if int8 { Store::Int8 } else { Store::F32 })
}

pub(super) fn random_file_as(store: Store) -> Vec<u8> {
    random_file_dims(store, 2, 4, 64, 64, 120)
}

pub(super) fn random_file_dims(store: Store, n_layer: usize, n_head: usize, d: usize, ctx: usize, v: usize) -> Vec<u8> {
    let vocab: Vec<char> = (0..v - 3).map(|i| char::from_u32(0x4e00 + i as u32).unwrap()).collect();
    random_file_with_vocab(store, n_layer, n_head, d, ctx, &vocab, 0x2545_f491_4f6c_dd1du64)
}

pub(crate) fn random_file_with_vocab(
    store: Store,
    n_layer: usize,
    n_head: usize,
    d: usize,
    ctx: usize,
    vocab: &[char],
    seed: u64,
) -> Vec<u8> {
    let v = vocab.len() + 3;
    let mut st = seed;
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    for x in [VERSION, (store == Store::Int8) as u32, n_layer as u32, n_head as u32, d as u32, ctx as u32, v as u32] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in [0.7f64, 2.0, 0.7, 2.0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(&[7u8; 32]);
    for &ch in vocab {
        b.extend_from_slice(&(ch as u32).to_le_bytes());
    }
    put_mat(&mut b, &mut st, store, v, d);
    put_mat(&mut b, &mut st, store, ctx, d);
    put_vec(&mut b, &mut st, d, 1.0);
    put_vec(&mut b, &mut st, d, 0.0);
    for _ in 0..n_layer {
        put_vec(&mut b, &mut st, d, 1.0);
        put_vec(&mut b, &mut st, d, 0.0);
        put_mat(&mut b, &mut st, store, d, 3 * d);
        put_vec(&mut b, &mut st, 3 * d, 0.0);
        put_mat(&mut b, &mut st, store, d, d);
        put_vec(&mut b, &mut st, d, 0.0);
        put_vec(&mut b, &mut st, d, 1.0);
        put_vec(&mut b, &mut st, d, 0.0);
        put_mat(&mut b, &mut st, store, d, 4 * d);
        put_vec(&mut b, &mut st, 4 * d, 0.0);
        put_mat(&mut b, &mut st, store, 4 * d, d);
        put_vec(&mut b, &mut st, d, 0.0);
    }
    b
}

/// A random SJTL0006 boundary-format file (magic `SJTL0006`, version 6, header 256 bytes,
/// `flags = 1`, `left_len`, `boundary_k`, `V - 4` vocab chars + `[SEP]` at id `V - 1`,
/// 3 profile triples, all-zero KN SHA; ITEM-E §5 #3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn random_file_v6(
    store: Store,
    n_layer: usize,
    n_head: usize,
    d: usize,
    ctx: usize,
    v: usize,
    left_len: usize,
    boundary_k: usize,
) -> Vec<u8> {
    assert!(v >= 4 && ctx >= 3 && (1..=ctx - 2).contains(&left_len) && (1..=ctx - 2).contains(&boundary_k));
    let mut st = 0x6c62_272e_07bb_0142u64;
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC_V6);
    for x in [VERSION_V6, (store == Store::Int8) as u32, n_layer as u32, n_head as u32, d as u32, ctx as u32, v as u32]
    {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in [0.7f64, 2.0, 0.7, 2.0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(&[7u8; 32]); // ng_sha (end of HEADER = 100)
    for x in [0.0f64, 0.0] {
        b.extend_from_slice(&x.to_le_bytes()); // chat_delta, formal_delta (end of HEADER_V2 = 116)
    }
    // 4 extra triples: chat conservative/aggressive, formal conservative/aggressive (end of HEADER_V3 = 212)
    for x in [0.5f64, 2.0, 0.2, 0.9, 1.5, 0.0, 0.5, 2.0, 0.2, 0.9, 1.5, 0.0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(&[0u8; 32]); // all-zero kn_sha (end of HEADER_V4 = 244)
    for x in [left_len as u32, 1u32, boundary_k as u32] {
        b.extend_from_slice(&x.to_le_bytes()); // left_len, flags=1 (boundary), boundary_k (end of HEADER_V6 = 256)
    }
    assert_eq!(b.len(), HEADER_V6);
    (0..v - 4).for_each(|i| b.extend_from_slice(&(0x4e00 + i as u32).to_le_bytes()));
    put_mat(&mut b, &mut st, store, v, d);
    put_mat(&mut b, &mut st, store, ctx, d);
    put_vec(&mut b, &mut st, d, 1.0);
    put_vec(&mut b, &mut st, d, 0.0);
    for _ in 0..n_layer {
        put_vec(&mut b, &mut st, d, 1.0);
        put_vec(&mut b, &mut st, d, 0.0);
        put_mat(&mut b, &mut st, store, d, 3 * d);
        put_vec(&mut b, &mut st, 3 * d, 0.0);
        put_mat(&mut b, &mut st, store, d, d);
        put_vec(&mut b, &mut st, d, 0.0);
        put_vec(&mut b, &mut st, d, 1.0);
        put_vec(&mut b, &mut st, d, 0.0);
        put_mat(&mut b, &mut st, store, d, 4 * d);
        put_vec(&mut b, &mut st, 4 * d, 0.0);
        put_mat(&mut b, &mut st, store, 4 * d, d);
        put_vec(&mut b, &mut st, d, 0.0);
    }
    b
}

/// The 100 header bytes of a version 1 file of these sizes (wtype 0, one head).
pub(super) fn header_v1(n_layer: usize, d: usize, ctx: usize, v: usize) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    for x in [VERSION, 0, n_layer as u32, 1, d as u32, ctx as u32, v as u32] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in [0.7f64, 2.0, 0.7, 2.0] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(&[7u8; 32]);
    b
}

/// A file of exactly the length `parse` expects for these sizes, all tensors zero (finite), f32.
pub(super) fn zero_file(n_layer: usize, d: usize, ctx: usize, v: usize) -> Vec<u8> {
    let mut b = header_v1(n_layer, d, ctx, v);
    // From U+10000: 65,533 characters from U+4E00 would cross the surrogates.
    (0..v - 3).for_each(|i| b.extend_from_slice(&(0x10000 + i as u32).to_le_bytes()));
    // Per layer: four matrices (3 d^2 + d^2 + 4 d^2 + 4 d^2) and the vectors ln1 2d, qkv_b 3d, proj_b d, ln2 2d, fc1_b 4d, fc2_b d.
    let layer = 4 * (12 * d * d + 13 * d);
    b.resize(b.len() + 4 * (v * d + ctx * d + 2 * d) + n_layer * layer, 0);
    b
}

pub(super) fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// 米雅歌 as a manual word.
pub(super) fn mia() -> ManualSet {
    ManualSet::from_pairs([("米雅歌", "ㄇㄧˇ-ㄧㄚˇ-ㄍㄜ")])
}

pub(super) const MIA: [&str; 3] = ["ㄇㄧˇ", "ㄧㄚˇ", "ㄍㄜ"];

/// 20 (k, c) pairs over the random files' vocabulary (and a few characters outside it), keys of 0 to 39 characters.
pub(super) fn test_items() -> Vec<(String, String)> {
    (0..20)
        .map(|i| {
            let text = |n: usize, a: usize, b: usize| -> String {
                (0..n).map(|j| char::from_u32(0x4e00 + ((i * a + j * b) % 125) as u32).unwrap()).collect()
            };
            (text((i * 3) % 40, 31, 7), text(1 + i % 17, 13, 5))
        })
        .collect()
}

pub(super) fn as_pairs(items: &[(String, String)]) -> Vec<(&str, &str)> {
    items.iter().map(|(k, c)| (k.as_str(), c.as_str())).collect()
}

pub(super) fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub(super) fn test_cands(n: usize) -> Vec<String> {
    (0..n).map(|i| (0..4).map(|j| char::from_u32(0x4e00 + ((i * 7 + j * 3) % 110) as u32).unwrap()).collect()).collect()
}

/// A four-word colloquial table: "a" and "b" score finite at the start, any other word -inf (d = 0).
pub(super) fn tiny_colloquial(tag: &str) -> Colloquial {
    let dir = std::env::temp_dir().join(format!("shanjie-tinylm-colloq-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sjlm = dir.join("tiny.sjlm");
    let mut bytes = b"SJLM0001".to_vec();
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(10u64.to_le_bytes());
    bytes.extend(4u64.to_le_bytes());
    bytes.extend(0.0f64.to_le_bytes()); // d = 0 -> unknown word at start gives -inf col
    for w in ["<s>", "</s>", "a", "b"] {
        bytes.extend((w.len() as u16).to_le_bytes());
        bytes.extend(w.as_bytes());
    }
    for u in [0u64, 0, 6, 4] {
        bytes.extend(u.to_le_bytes());
    }
    bytes.extend(2u32.to_le_bytes());
    for c in [0u32, 2] {
        bytes.extend(c.to_le_bytes());
    }
    for t in [5u64, 4] {
        bytes.extend(t.to_le_bytes());
    }
    for o in [0u32, 2, 3] {
        bytes.extend(o.to_le_bytes());
    }
    bytes.extend(3u32.to_le_bytes());
    for n in [2u32, 3, 1] {
        bytes.extend(n.to_le_bytes());
    }
    for c in [3u32, 2, 2] {
        bytes.extend(c.to_le_bytes());
    }
    std::fs::write(&sjlm, &bytes).unwrap();
    let co = Colloquial::load(&sjlm, "", &b""[..], None).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    co
}

pub(super) fn shipped_sjtl() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().join("data/lm/tinylm.sjtl");
    assert!(p.is_file(), "missing model file {}: run scripts/fetch-models.ps1 first", p.display());
    p
}

pub(crate) fn boundary_model(text: &str) -> TinyLm {
    let vocab: BTreeSet<char> = text.chars().collect();
    let mut bytes = random_file_v6(Store::Int8, 2, 4, 64, 64, vocab.len() + 5, 62, 4);
    bytes[..8].copy_from_slice(MAGIC_V7);
    bytes[8..12].copy_from_slice(&VERSION_V7.to_le_bytes());
    bytes[HEADER_V5..HEADER_V5 + 4].copy_from_slice(&(FLAG_SEP | FLAG_EOS).to_le_bytes());
    // SJTL0007 reserves a vocabulary ID for EOS without storing a code point for it.
    let end = HEADER_V7 + 4 * vocab.len();
    bytes.drain(end..end + 4);
    for (slot, c) in bytes[HEADER_V7..end].chunks_exact_mut(4).zip(vocab) {
        slot.copy_from_slice(&(c as u32).to_le_bytes());
    }
    TinyLm::parse(&bytes).unwrap()
}
