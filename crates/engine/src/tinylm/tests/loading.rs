use std::path::Path;

use super::fixtures::{Store, bits, header_v1, random_file, random_file_dims, shipped_sjtl, zero_file};
use crate::lm::{Lm, Profile};
use crate::tinylm::load::sjtl_len;
use crate::tinylm::rerank::colloquial;
use crate::tinylm::{Backend, HEADER, HEADER_V6, MAX_CTX, MAX_D, MAX_FILE, MAX_LAYERS, MAX_V, TinyLm, TinyLmError};

/// docs/spec/semantic-rerank.md §2.2: a header past any bound is `Format` even when the length matches it; at the bound it parses
/// (so the length helper is right and only the bound rejects).
#[test]
fn header_bounds() {
    for (n_layer, d, ctx, v) in [(MAX_LAYERS, 4, 2, 3), (1, 4, MAX_CTX, 3), (1, 4, 2, MAX_V)] {
        let model = TinyLm::parse(&zero_file(n_layer, d, ctx, v)).expect("at the bound");
        if v == MAX_V {
            assert_eq!(model.sequence("", "\u{1fffc}").unwrap(), (vec![2, 65535], 1));
        }
    }
    for (n_layer, d, ctx, v) in
        [(MAX_LAYERS + 1, 4, 2, 3), (1, 4, MAX_CTX + 1, 3), (1, 4, 2, MAX_V + 1), (1, MAX_D + 1, 2, 3)]
    {
        assert_eq!(TinyLm::parse(&zero_file(n_layer, d, ctx, v)).err(), Some(TinyLmError::Format), "past the bound");
    }
}

#[test]
fn vocabulary_preserves_file_order_and_rejects_duplicates() {
    let file = |vocab: &[char]| super::fixtures::random_file_with_vocab(Store::Int8, 1, 1, 4, 16, vocab, 1);
    let model = TinyLm::parse(&file(&['\u{20000}', '一', 'a', '\u{9fff}'])).unwrap();
    assert_eq!(model.sequence("a一", "\u{9fff}\u{20000}丁z").unwrap(), (vec![2, 5, 4, 6, 3, 1, 1], 3));
    for c in ['一', '\u{20000}'] {
        assert_eq!(TinyLm::parse(&file(&[c, 'a', c])).err(), Some(TinyLmError::Format));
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

#[test]
fn load_paired_uses_the_unified_bundle_without_legacy_colloquial_scores() {
    use crate::storage::backing::AssetMode;
    let lm_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lm");
    let lm = Lm::load(&lm_dir.join("bigram.sjlm")).unwrap();
    let path = lm_dir.join("tinylm.sjtl");
    let m = TinyLm::load_paired(&path, &lm).unwrap();
    let manifest = include_str!("../../../../../data/models.tsv");
    let expected = manifest.lines().find_map(|s| s.strip_prefix("tinylm.sjtl\t")).unwrap().split('\t').next().unwrap();
    assert_eq!(m.file_sha256(), expected);
    assert!(m.use_eos());
    assert!(!colloquial::applies(Profile::Chat, &m));
    assert_eq!(lm.scoring(Profile::Chat).lam, 0.75);
    assert_eq!(lm.scoring(Profile::Formal).lam, 0.75);
    assert_eq!(lm.tri_tag(Profile::Chat).unwrap(), lm.tri_tag(Profile::Formal).unwrap());
    let mapped = TinyLm::load_paired_mode(&path, &lm, AssetMode::SpeedFirst).unwrap();
    assert!(mapped.is_mapped() && !mapped.is_file_backed());
    assert_eq!(mapped.file_sha256(), expected);
    assert!(!colloquial::applies(Profile::Chat, &mapped));
    assert!(TinyLm::load(&path).unwrap().file_sha256().is_empty(), "`load` pairs with nothing");
}

/// MEM-MODE-SWITCH-1 §2.1: the shipped model read speed first (kept mapped) gives the same bits as read
/// memory first (streamed) for the rerank and the prediction row, and again after a trim.
#[test]
fn speed_first_scores_match_memory_first_bit_for_bit() {
    let path = shipped_sjtl();
    let cands = [
        "\u{4eca}\u{5929}\u{5929}\u{6c23}\u{771f}\u{597d}",
        "\u{4eca}\u{5929}\u{5929}\u{5668}\u{771f}\u{597d}",
        "\u{91d1}\u{5929}\u{5929}\u{6c23}",
    ];
    let key = "\u{6211}\u{89ba}\u{5f97}";
    let streamed = TinyLm::load_staged(&path, false).unwrap();
    let mapped = TinyLm::load_mapped(&path, false).unwrap();
    assert!(mapped.is_mapped() && !mapped.is_file_backed(), "speed first keeps the file mapped");
    assert!(streamed.is_file_backed() && !streamed.is_mapped(), "memory first streams it");
    for round in 0..2 {
        for be in [Backend::DEFAULT, Backend::Plain] {
            let want = bits(&streamed.rerank_ll_with(be, &cands, key).unwrap());
            assert_eq!(bits(&mapped.rerank_ll_with(be, &cands, key).unwrap()), want, "{be:?} round {round}: rerank");
        }
        let want = streamed.ll_pred(&cands, key).map(|r| bits(&r.unwrap()));
        assert_eq!(mapped.ll_pred(&cands, key).map(|r| bits(&r.unwrap())), want, "round {round}: prediction row");
        mapped.trim_memory();
        streamed.trim_memory();
    }
}

#[test]
fn backend_selection_respects_model_and_dll_availability() {
    use crate::tinylm::{BackendFallback, InferenceBackend};
    let missing = Path::new("missing-backend-test.dll");
    let load = |request| {
        let mut model = TinyLm::parse(&random_file(true)).unwrap();
        model.configure_backend(request);
        (model.logits_backend(), model.fallback)
    };
    assert_eq!(load(InferenceBackend::Rust), (Backend::Plain, None));
    let (onednn_backend, onednn_reason) = load(InferenceBackend::OneDnn(missing));
    assert_eq!(onednn_backend, Backend::Plain);
    assert!(matches!(onednn_reason, Some(BackendFallback::OneDnnUnavailable | BackendFallback::UnsupportedCpu)));
    let (backend, reason) = load(InferenceBackend::Int8 { cache_dir: None, fallback_dll: missing });
    assert_eq!(backend, Backend::Plain);
    assert!(matches!(reason, Some(BackendFallback::UnsupportedCpu | BackendFallback::UnsupportedModel)));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn packed_model_reopens_and_repairs_changed_bytes() {
    use crate::tinylm::{BackendFallback, InferenceBackend};
    use std::fs;
    use std::sync::{Arc, Barrier};
    let dir = std::env::temp_dir().join(format!("mini-packed-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("source.sjtl");
    let cache = dir.join("tinylm.sjtp");
    fs::write(&source, random_file_dims(Store::Int8, 1, 4, 512, 16, 2051)).unwrap();
    let dll = dir.join("absent.dll");
    let load = |mapped: bool, cache_dir: Option<&Path>| {
        let mut model =
            if mapped { TinyLm::load_mapped(&source, true) } else { TinyLm::load_staged(&source, true) }.unwrap();
        model.configure_backend(InferenceBackend::Int8 { cache_dir, fallback_dll: &dll });
        model
    };
    let missing = load(false, None);
    assert_eq!(missing.logits_backend(), Backend::Plain);
    let reason = missing.fallback;
    drop(missing);
    if reason == Some(BackendFallback::UnsupportedCpu) {
        assert!(!cache.exists());
    } else {
        assert_eq!(reason, Some(BackendFallback::CacheUnavailable));
        let gate = Arc::new(Barrier::new(2));
        let mut models = std::thread::scope(|scope| {
            let a = scope.spawn(|| {
                gate.wait();
                load(true, Some(&dir))
            });
            gate.wait();
            let b = load(false, Some(&dir));
            (a.join().unwrap(), b)
        });
        let scores = |m: &TinyLm| {
            assert_eq!(m.logits_backend(), Backend::Int8);
            assert_eq!(m.fallback, None);
            let words = ["一丁", "丁一", "丁"];
            let a = m.rerank_ll_with(Backend::Int8, &words, "一").unwrap();
            assert!(a.iter().all(|v| v.is_finite()));
            let b = m.ll_pred(&words, "一").unwrap().unwrap();
            m.trim_memory();
            assert_eq!(bits(&b), bits(&m.ll_pred(&words, "一").unwrap().unwrap()));
            bits(&a)
        };
        for model in [&models.0, &models.1] {
            let context = crate::tinylm::RerankContext { epoch: Some(model.pred_epoch()), ..Default::default() };
            for words in [["一丁", "一丂"], ["一丂", "一七"], ["一丁", "一七"]] {
                let expected = model.rerank_ll_with(Backend::Int8, &words, "丁").unwrap();
                let got = model.score_tree(Backend::Int8, &words, "丁", context, || {}).unwrap();
                assert_eq!(bits(&got), bits(&expected));
            }
        }
        let expected = scores(&models.0);
        check_packed_logits(&models.0);
        assert_eq!(expected, scores(&models.1));
        check_avx2_rerank_and_prediction(&models.0, &mut models.1);
        drop(models);
        let good = fs::read(&cache).unwrap();
        let mut damaged = good.clone();
        *damaged.last_mut().unwrap() ^= 1;
        fs::write(&cache, damaged).unwrap();
        assert_eq!(expected, scores(&load(false, Some(&dir))));
        assert!(fs::read(&cache).unwrap() == good);
        fs::write(&cache, b"short").unwrap();
        assert_eq!(expected, scores(&load(true, Some(&dir))));
        fs::remove_file(cache).unwrap();
    }
    fs::remove_file(source).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[cfg(target_arch = "x86_64")]
fn check_avx2_rerank_and_prediction(preferred: &TinyLm, avx2: &mut TinyLm) {
    use crate::tinylm::compute::backend::Runtime;
    use crate::tinylm::{ActiveBackend, RerankThreads};

    let Runtime::Int8(weights) = &mut avx2.runtime else { panic!("expected INT8") };
    weights.force_avx2();
    avx2.trim_memory();
    check_packed_logits(avx2);
    let words = ["一丁丂七丄丅丆万丈", "丁一", "丁"];
    let predict = |m: &TinyLm| bits(&m.ll_pred(&words, "一").unwrap().unwrap());
    let rerank = |m: &TinyLm| bits(&m.rerank_ll(&words, "一").unwrap().unwrap());
    let prediction = predict(preferred);
    let single = rerank(avx2);
    assert_ne!(single, prediction);
    if preferred.active_backend() != ActiveBackend::Avx2 {
        assert_eq!(rerank(preferred), prediction);
    }
    assert_eq!(predict(avx2), prediction);
    avx2.set_rerank_threads(RerankThreads::Dual);
    assert_eq!(avx2.rerank_threads(), Some(RerankThreads::Dual));
    assert_eq!(rerank(avx2), single);
    assert_eq!(predict(avx2), prediction);
}

#[cfg(target_arch = "x86_64")]
fn check_packed_logits(model: &TinyLm) {
    use crate::tinylm::weights::Weights;
    let Weights::Q8 { at, scales } = &model.emb.w else { panic!("expected Q8") };
    let (m, k, n) = (5, model.emb.cols, model.emb.rows);
    let w = model.raw.read_vec(*at, k * n);
    let mut input = vec![0.0; m * k];
    for (r, row) in input.chunks_exact_mut(k).enumerate().skip(1) {
        for (i, x) in row.iter_mut().enumerate() {
            *x = match i % 128 {
                0 => 127.0,
                1 => -127.0,
                _ => ((i * r) % 251) as f32 - 125.25,
            };
        }
    }
    let mut out = vec![0.5; m * n];
    let crate::tinylm::compute::backend::Runtime::Int8(packed) = &model.runtime else { panic!("expected INT8") };
    let mut dense = vec![0.0; m * n];
    model.mul_logits_with_worker::<true>(Backend::Int8, &input, &mut dense, (m, k, n), None).unwrap();
    for (row, scores) in input.chunks_exact(k).zip(dense.chunks_exact(n)) {
        for target in [0, 15, 16, n - 1] {
            let logit = packed.target_logit(model, row, target).unwrap();
            assert_eq!(logit.to_bits(), scores[target].to_bits());
        }
    }
    model.mul_logits(Backend::Int8, &input, &mut out, (m, k, n)).unwrap();
    for (row, scores) in input.chunks_exact(k).zip(out.chunks_exact(n)) {
        for ((weights, &scale), &score) in w.chunks_exact(k).zip(scales).zip(scores) {
            let sum: f32 = row.iter().zip(weights).map(|(&x, &q)| x * q as i8 as f32).sum();
            let expected = 0.5 + sum * scale;
            assert!((expected - score).abs() <= 1e-4, "{score} vs {expected}");
        }
    }
}
