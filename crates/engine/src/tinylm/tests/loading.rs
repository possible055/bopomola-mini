use std::path::Path;

use super::fixtures::{
    bits, header_v1, host_logits_backends, random_file, random_file_dims, shipped_sjtl, zero_file, Store,
};
use crate::lm::{Lm, Profile};
use crate::tinylm::load::sjtl_len;
use crate::tinylm::rerank::colloquial;
use crate::tinylm::{Backend, TinyLm, TinyLmError, HEADER, HEADER_V6, MAX_CTX, MAX_D, MAX_FILE, MAX_LAYERS, MAX_V};

/// docs/spec/semantic-rerank.md §2.2: a header past any bound is `Format` even when the length matches it; at the bound it parses
/// (so the length helper is right and only the bound rejects).
#[test]
fn header_bounds() {
    for (n_layer, d, ctx, v) in [(MAX_LAYERS, 4, 2, 3), (1, 4, MAX_CTX, 3), (1, 4, 2, MAX_V)] {
        assert!(TinyLm::parse(&zero_file(n_layer, d, ctx, v)).is_ok(), "at the bound");
    }
    for (n_layer, d, ctx, v) in
        [(MAX_LAYERS + 1, 4, 2, 3), (1, 4, MAX_CTX + 1, 3), (1, 4, 2, MAX_V + 1), (1, MAX_D + 1, 2, 3)]
    {
        assert_eq!(TinyLm::parse(&zero_file(n_layer, d, ctx, v)).err(), Some(TinyLmError::Format), "past the bound");
    }
}

/// a finite int8 scale that restores to inf (127 * f32::MAX) is `Format`; a length off by one byte is `Format`.
#[test]
fn restored_inf_and_length_off_by_one() {
    let good = random_file(true);
    assert!(TinyLm::parse(&good).is_ok());
    // The first matrix (emb, V 120 x d 64) follows the vocabulary; its scales follow its V * d int8 bytes.
    let scale0 = HEADER + 4 * (120 - 3) + 120 * 64;
    let mut b = good.clone();
    b[scale0..scale0 + 4].copy_from_slice(&f32::MAX.to_le_bytes());
    assert_eq!(TinyLm::parse(&b).err(), Some(TinyLmError::Format), "restored inf");
    let mut longer = good.clone();
    longer.push(0);
    assert_eq!(TinyLm::parse(&longer).err(), Some(TinyLmError::Format), "one byte more");
    assert_eq!(TinyLm::parse(&good[..good.len() - 1]).err(), Some(TinyLmError::Format), "one byte less");
}

/// `load` reads only a regular file of at most `MAX_FILE` bytes.
#[test]
fn load_needs_a_regular_file_within_the_cap() {
    let dir = std::env::temp_dir().join(format!("shanjie-tinylm-load-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ok = dir.join("ok.sjtl");
    std::fs::write(&ok, random_file(true)).unwrap();
    assert!(TinyLm::load(&ok).is_ok(), "control");
    assert_eq!(TinyLm::load(&dir).err(), Some(TinyLmError::Io), "a directory");
    // Sparse: no disk space used. Its content would also be a bad file, so only the cap can reject it as Format before reading.
    let big = dir.join("big.sjtl");
    std::fs::File::create(&big).unwrap().set_len(MAX_FILE + 1).unwrap();
    assert_eq!(TinyLm::load(&big).err(), Some(TinyLmError::Format), "over the cap");
    std::fs::remove_dir_all(dir).unwrap();
}

/// SEC-05: the security review's case, wtype 0 with 64 layers, d 2048, V 3, ctx 2, is 12,891,775,076 bytes; 32-bit usize arithmetic wraps
/// it to 6,873,188, under the cap, so a file of that many bytes would have passed the length check on i686. In checked u64 it cannot, on any
/// target; and the largest sizes the header bounds allow fit in u64.
#[test]
fn parse_rejects_32bit_want_overflow() {
    let want = sjtl_len(HEADER, 0, 64, 2048, 2, 3, false).unwrap();
    assert_eq!(want, 12_891_775_076);
    assert_eq!(want % (1u64 << 32), 6_873_188, "what a 32-bit usize would have compared");
    let mut b = header_v1(64, 2048, 2, 3);
    b.resize(6_873_188, 0);
    assert_eq!(TinyLm::parse(&b).err(), Some(TinyLmError::Format));
    assert!(sjtl_len(HEADER_V6, MAX_V, MAX_LAYERS, MAX_D, MAX_CTX, MAX_V, true).is_some());
    assert_eq!(
        sjtl_len(HEADER, usize::MAX, 1, 1, 2, 3, false),
        None,
        "4 * usize::MAX does not fit in u64 on a 64-bit host"
    );
    // the helper is the old formula where nothing wraps
    let (n_layer, d, ctx, v) = (2usize, 64usize, 64usize, 120usize);
    assert_eq!(sjtl_len(HEADER, v - 3, n_layer, d, ctx, v, true), Some(random_file(true).len() as u64));
    assert_eq!(sjtl_len(HEADER, v - 3, n_layer, d, ctx, v, false), Some(random_file(false).len() as u64));
}

/// SEC-08: a scale whose 127 multiple is finite but whose 128 multiple is not (-128 would restore to -inf) is `Format`, whether or not the row
/// holds a -128; the largest scale that passes is f32::MAX / 128, with a -128 in its row.
#[test]
fn parse_rejects_i8_min_scale_overflow() {
    let good = random_file(true);
    // the first matrix (emb, V 120 x d 64) follows the vocabulary; its first row is the first d bytes, its scales follow its V * d bytes
    let (row0, scale0) = (HEADER + 4 * (120 - 3), HEADER + 4 * (120 - 3) + 120 * 64);
    let s = f32::MAX / 127.5;
    assert!((127.0f32 * s).is_finite() && !(128.0f32 * s).is_finite(), "premise");
    for (with_min, scale) in [(false, s), (true, s), (true, -s)] {
        let mut b = good.clone();
        b[scale0..scale0 + 4].copy_from_slice(&scale.to_le_bytes());
        b[row0] = if with_min { 0x80 } else { 0x7f };
        assert_eq!(TinyLm::parse(&b).err(), Some(TinyLmError::Format), "{with_min} {scale}");
    }
    let mut b = good.clone();
    b[scale0..scale0 + 4].copy_from_slice(&(f32::MAX / 128.0).to_le_bytes());
    b[row0] = 0x80;
    assert!(TinyLm::parse(&b).is_ok(), "-128 * (f32::MAX / 128) is -f32::MAX, finite");
}

/// SEC-08: odd sizes put the scales at offsets that are not a multiple of 4 (read with `from_le_bytes`, never cast), from a slice that does not
/// start aligned either; the model loads (parse and the mapped `load`) and scores exactly as its `Dequant` twin.
#[test]
fn parse_accepts_unaligned_slice_and_odd_dims() {
    let (n_layer, n_head, d, ctx, v) = (1, 1, 3, 6, 5);
    let file = random_file_dims(Store::Int8, n_layer, n_head, d, ctx, v);
    let shifted = [&[0xaa][..], &file].concat();
    let a = TinyLm::parse(&shifted[1..]).unwrap();
    let f = TinyLm::parse(&random_file_dims(Store::Dequant, n_layer, n_head, d, ctx, v)).unwrap();
    let dir = std::env::temp_dir().join(format!("shanjie-tinylm-odd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("odd.sjtl");
    std::fs::write(&path, &file).unwrap();
    let mapped = TinyLm::load(&path).unwrap();
    let pairs = [("\u{4e00}\u{4e01}", "\u{4e01}"), ("", "\u{4e00}\u{9fff}"), ("\u{4e01}", "\u{4e00}\u{4e00}\u{4e01}")];
    for be in [Backend::Plain, Backend::DEFAULT] {
        let want = bits(&f.ll_many_with(be, &pairs).unwrap());
        assert_eq!(bits(&a.ll_many_with(be, &pairs).unwrap()), want, "{be:?} parse");
        assert_eq!(bits(&mapped.ll_many_with(be, &pairs).unwrap()), want, "{be:?} load");
    }
    drop(mapped); // Windows refuses to delete a mapped file
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Only the paired loader records the shipped model's identity for colloquial reranking.
#[test]
fn load_paired_preserves_colloquial_pairing() {
    let lm_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lm");
    let lm = Lm::load(&lm_dir.join("bigram.sjlm")).unwrap();
    let path = lm_dir.join("tinylm.sjtl");
    let m = TinyLm::load_paired(&path, &lm).unwrap();
    assert_eq!(m.file_sha256(), colloquial::PAIRED_TINYLM_SHA256);
    assert!(colloquial::applies(Profile::Chat, &m));
    assert!(TinyLm::load(&path).unwrap().file_sha256().is_empty(), "`load` pairs with nothing");
}

/// MEM-MODE-SWITCH-1 §2.1: the shipped model read speed first (kept mapped) gives the same bits as read
/// memory first (streamed) for the rerank and the prediction row, and again after a trim.
#[test]
fn speed_first_scores_match_memory_first_bit_for_bit() {
    let Some(path) = shipped_sjtl() else { return };
    let cands = [
        "\u{4eca}\u{5929}\u{5929}\u{6c23}\u{771f}\u{597d}",
        "\u{4eca}\u{5929}\u{5929}\u{5668}\u{771f}\u{597d}",
        "\u{91d1}\u{5929}\u{5929}\u{6c23}",
    ];
    let key = "\u{6211}\u{89ba}\u{5f97}";
    for lb in host_logits_backends() {
        let streamed = TinyLm::load_file_with_backend(&path, false, lb).unwrap();
        let mapped = TinyLm::load_mapped_with_backend(&path, false, lb).unwrap();
        assert!(mapped.is_mapped() && !mapped.is_file_backed(), "{lb:?}: speed first keeps the file mapped");
        assert!(streamed.is_file_backed() && !streamed.is_mapped(), "{lb:?}: memory first streams it");
        for round in 0..2 {
            for be in [Backend::DEFAULT, Backend::Plain] {
                let want = bits(&streamed.rerank_ll_with(be, &cands, key).unwrap());
                assert_eq!(
                    bits(&mapped.rerank_ll_with(be, &cands, key).unwrap()),
                    want,
                    "{lb:?} {be:?} round {round}: rerank"
                );
            }
            let want = streamed.ll_pred(&cands, key).map(|r| bits(&r.unwrap()));
            assert_eq!(
                mapped.ll_pred(&cands, key).map(|r| bits(&r.unwrap())),
                want,
                "{lb:?} round {round}: prediction row"
            );
            mapped.trim_memory();
            streamed.trim_memory();
        }
    }
}
