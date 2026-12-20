use super::fixtures::{lm_v2_bytes, lm_v2_bytes_full, tiny};
use crate::lm::model::{LmLayout, KN_MAGIC, KN_N, MAX_VOCAB_V2, NO_CLASS};
use crate::lm::scoring::PredCtx;
use crate::lm::*;
use crate::storage::sha256::sha256;

#[test]
fn startup_view_unigram_back_both_bit_exact() {
    // Synthetic check with non-power-of-2 chat beta (0.65) and formal beta (0.75) on values where
    // `(beta * np1) / total` differs by 1 ULP from `beta * (np1 / total)` (e.g. np1 = 19, 23).
    let raw = tiny();
    let mut lm = Lm::parse(&raw).unwrap();
    let v = lm.v;
    let mut kn_bytes = vec![0u8; KN_N + 4 * v];
    kn_bytes[..8].copy_from_slice(b"SJKN0002");
    kn_bytes[8..12].copy_from_slice(&(v as u32).to_le_bytes());
    kn_bytes[12..44].copy_from_slice(&sha256(&raw));
    kn_bytes[44..48].copy_from_slice(&1u32.to_le_bytes());
    kn_bytes[48..56].copy_from_slice(&0.65f64.to_le_bytes());
    let mut n_vals = vec![0u32; v];
    let mut total = 0u64;
    for (i, slot) in n_vals.iter_mut().enumerate().skip(2) {
        let n = if i == 2 {
            18
        } else if i == 3 {
            22
        } else {
            (i as u32) * 7 + 5
        };
        *slot = n;
        total += n as u64 + 1;
        kn_bytes[KN_N + 4 * i..KN_N + 4 * i + 4].copy_from_slice(&n.to_le_bytes());
    }
    // Bump total slightly inside legal range? total must equal sum of unique class reps <= sum(N');
    // keep exact sum, and add an extra synthetic check directly on shipped kn.sjkn below.
    kn_bytes[56..64].copy_from_slice(&total.to_le_bytes());
    lm.add_kn(&kn_bytes).unwrap();
    let sv = lm.startup_view();
    for lp in [-1.25f64, -3.5, -6.75] {
        for id in 0..v as u32 {
            assert_eq!(
                sv.unigram_back_both(Some(id), lp).map(f64::to_bits),
                lm.unigram_back_both(Some(id), lp).map(f64::to_bits),
                "1-ULP mismatch for id={id} lp={lp}"
            );
        }
        assert_eq!(sv.unigram_back_both(None, lp).map(f64::to_bits), lm.unigram_back_both(None, lp).map(f64::to_bits),);
    }

    // Also check across the full shipped model + kn.sjkn when present.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let shipped = root.join("data/lm/bigram.sjlm");
    if shipped.is_file() {
        let lm = Lm::load_for_profile(&shipped, Profile::Chat).unwrap();
        let sv = lm.startup_view();
        for id in (2..lm.v as u32).step_by(17) {
            let got = sv.unigram_back_both(Some(id), -3.25).map(f64::to_bits);
            let want = lm.unigram_back_both(Some(id), -3.25).map(f64::to_bits);
            assert_eq!(got, want, "shipped kn.sjkn 1-ULP mismatch at id={id}");
        }
    }
}

#[test]
fn sjlm0002_synthetic_v1_v2_bit_exact_parity() {
    // Build V = 457 words (strictly ascending UTF-8, variable byte lengths) so sections are unaligned (% 4 != 0)
    // and span multiple 4 KiB BlockCache blocks (> 8 KiB) with `edges` crossing a 4096-byte boundary.
    let mut owned_words: Vec<String> = vec!["<s>".into(), "</s>".into()];
    for i in 0..450usize {
        if i % 3 == 0 {
            owned_words.push(format!("w{i:04}x"));
        } else {
            owned_words.push(format!("w{i:04}"));
        }
    }
    owned_words.extend(["a".into(), "中".into(), "中文".into(), "你".into(), "好".into()]);
    owned_words[2..].sort();
    let words: Vec<&str> = owned_words.iter().map(String::as_str).collect();
    let v = words.len();

    let mut uni = vec![0u64; v];
    for (i, u) in uni.iter_mut().enumerate().skip(2) {
        *u = match i {
            2 => 0,
            3 => 1,
            4 => 254,
            5 => 255,
            6 => 256,
            7 => 50_000,
            8 => u64::MAX,
            _ => ((i * 19) % 300) as u64,
        };
    }

    // Contexts covering deg = 0 (most words), deg = 1, deg = 2 with cnt_sum > u32::MAX,
    // deg = 15 (on-the-fly boundary), deg = 16 (hi_back boundary), deg = 300 (large degree + overflow counts).
    let e_bos: Vec<(u32, u32)> = vec![(2, 254), (3, 255), (4, 50_000)];
    let e_deg1: Vec<(u32, u32)> = vec![(1, 2)];
    let e_u32_sum: Vec<(u32, u32)> = vec![(2, 3_000_000_000), (3, 3_000_000_000)]; // sum = 6e9 > u32::MAX
    let e_deg15: Vec<(u32, u32)> = (0..15u32)
        .map(|k| {
            (
                2 + k * 2,
                if k == 0 {
                    1
                } else if k == 7 {
                    254
                } else if k == 8 {
                    255
                } else {
                    260 + k
                },
            )
        })
        .collect();
    let e_deg16: Vec<(u32, u32)> = (0..16u32).map(|k| (3 + k * 2, if k % 5 == 0 { 255 + k } else { 2 + k })).collect();
    let e_deg300: Vec<(u32, u32)> = (0..300u32)
        .map(|k| {
            (
                2 + k,
                if k % 17 == 0 {
                    1000 + k
                } else if k % 13 == 0 {
                    255
                } else {
                    (k % 253) + 1
                },
            )
        })
        .collect();
    let e_deg250: Vec<(u32, u32)> =
        (0..250u32).map(|k| (10 + k, if k % 11 == 0 { 500 + k } else { (k % 250) + 1 })).collect();
    let sum_u64 = |es: &[(u32, u32)]| es.iter().map(|e| e.1 as u64).sum::<u64>();
    let ctxs: Vec<(u32, u64, &[(u32, u32)])> = vec![
        (0, sum_u64(&e_bos) + 10, &e_bos),
        (2, 5, &e_deg1),
        (5, 7_000_000_000, &e_u32_sum),
        (10, sum_u64(&e_deg15) + 7, &e_deg15),
        (11, sum_u64(&e_deg16) + 9, &e_deg16),
        (12, sum_u64(&e_deg300) + 100, &e_deg300),
        (13, sum_u64(&e_deg250) + 50, &e_deg250),
        ((v - 2) as u32, 10, &e_deg1), // "你" has context; "中文" (v - 3) has deg = 0
    ];

    // Build V1 with matching N = 1_000_000, eos_total = 42, D = 0.75.
    let mut v1_bytes = b"SJLM0001".to_vec();
    v1_bytes.extend((v as u32).to_le_bytes());
    v1_bytes.extend(1_000_000u64.to_le_bytes());
    v1_bytes.extend(42u64.to_le_bytes());
    v1_bytes.extend(0.75f64.to_le_bytes());
    for w in &words {
        v1_bytes.extend((w.len() as u16).to_le_bytes());
        v1_bytes.extend(w.as_bytes());
    }
    uni.iter().for_each(|u| v1_bytes.extend(u.to_le_bytes()));
    v1_bytes.extend((ctxs.len() as u32).to_le_bytes());
    ctxs.iter().for_each(|c| v1_bytes.extend(c.0.to_le_bytes()));
    ctxs.iter().for_each(|c| v1_bytes.extend(c.1.to_le_bytes()));
    let mut off = 0u32;
    v1_bytes.extend(0u32.to_le_bytes());
    for c in &ctxs {
        off += c.2.len() as u32;
        v1_bytes.extend(off.to_le_bytes());
    }
    v1_bytes.extend(off.to_le_bytes());
    ctxs.iter().flat_map(|c| c.2).for_each(|e| v1_bytes.extend(e.0.to_le_bytes()));
    ctxs.iter().flat_map(|c| c.2).for_each(|e| v1_bytes.extend(e.1.to_le_bytes()));

    let v2_bytes = lm_v2_bytes_full(&words, &uni, 1_000_000, 42, 0.75, &ctxs);
    assert!(v2_bytes.len() > 4096 * 2, "must span multiple 4 KiB blocks");

    // Attach matching classes.sjc, kn.sjkn, trigram.sjt3 to both V1 and V2.
    let cls: Vec<u16> = (0..v).map(|i| if i < 2 || i % 3 == 0 { NO_CLASS } else { (i % 4) as u16 }).collect();
    let emit: Vec<f64> = (0..v).map(|i| if cls[i] == NO_CLASS { 0.0 } else { 0.1 + (i % 7) as f64 * 0.05 }).collect();
    let pc = vec![0.125f64; 7 * 7]; // K = 4 -> K3 = 7
    let v1_sha = sha256(&v1_bytes);
    let v2_sha = sha256(&v2_bytes);
    let v1_cls = test_classes(&v1_sha, 4, 0.2, &cls, &emit, &pc);
    let v2_cls = test_classes(&v2_sha, 4, 0.2, &cls, &emit, &pc);

    let build_kn = |model_sha: &[u8; 32]| {
        let mut kn = vec![0u8; KN_N + 4 * v];
        kn[..8].copy_from_slice(KN_MAGIC);
        kn[8..12].copy_from_slice(&(v as u32).to_le_bytes());
        kn[12..44].copy_from_slice(model_sha);
        kn[44..48].copy_from_slice(&1u32.to_le_bytes());
        kn[48..56].copy_from_slice(&0.65f64.to_le_bytes());
        let mut tot = 0u64;
        for i in 2..v {
            let n = (i % 20) as u32;
            tot += n as u64 + 1;
            kn[KN_N + 4 * i..KN_N + 4 * i + 4].copy_from_slice(&n.to_le_bytes());
        }
        kn[56..64].copy_from_slice(&tot.to_le_bytes());
        kn
    };
    let v1_kn = build_kn(&v1_sha);
    let v2_kn = build_kn(&v2_sha);
    let v1_tri = test_tri(&v1_bytes, 0.75, &[((0, 2), 10, &[(3, 4), (4, 3)])]);
    let v2_tri = test_tri(&v2_bytes, 0.75, &[((0, 2), 10, &[(3, 4), (4, 3)])]);

    let dir = std::env::temp_dir().join(format!("shanjie-sjlm2-parity-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let d1 = dir.join("v1");
    let d2 = dir.join("v2");
    std::fs::create_dir_all(&d1).unwrap();
    std::fs::create_dir_all(&d2).unwrap();
    std::fs::write(d1.join("bigram.sjlm"), &v1_bytes).unwrap();
    std::fs::write(d1.join("classes.sjc"), &v1_cls).unwrap();
    std::fs::write(d1.join("kn.sjkn"), &v1_kn).unwrap();
    std::fs::write(d1.join("trigram-chat.sjt3"), &v1_tri).unwrap();
    std::fs::write(d2.join("bigram.sjlm"), &v2_bytes).unwrap();
    std::fs::write(d2.join("classes.sjc"), &v2_cls).unwrap();
    std::fs::write(d2.join("kn.sjkn"), &v2_kn).unwrap();
    std::fs::write(d2.join("trigram-chat.sjt3"), &v2_tri).unwrap();

    let lm1_mem = {
        let mut m = Lm::parse_with_classes(&v1_bytes, &v1_cls).unwrap();
        m.add_kn(&v1_kn).unwrap();
        m.add_tri_for(Profile::Chat, v1_tri.clone()).unwrap();
        m
    };
    let lm2_mem = {
        let mut m = Lm::parse_with_classes(&v2_bytes, &v2_cls).unwrap();
        m.add_kn(&v2_kn).unwrap();
        m.add_tri_for(Profile::Chat, v2_tri.clone()).unwrap();
        m
    };
    let lm1_disk = Lm::load_opts(&d1.join("bigram.sjlm"), true, true, &[Profile::Chat]).unwrap();
    let lm2_disk = Lm::load_indexed(&d2.join("bigram.sjlm"), LmIdxFrom::Beside).unwrap();

    assert_eq!(lm2_mem.index_source(), "text");
    assert_eq!(lm2_disk.index_source(), "mmap");
    assert!(lm2_disk.lmidx_is_block_cached());
    assert!(lm2_mem.index_is_view() && lm2_disk.index_is_view());
    assert!(lm2_mem.index_image().is_none() && lm2_disk.index_image().is_none());
    assert_eq!(lm2_mem.index_bytes(), ([("voff", 0), ("ctx_back", 0)], 0));
    assert_eq!(lm2_disk.index_bytes(), ([("voff", 0), ("ctx_back", 0)], 0));
    assert_eq!(lm1_disk.identity(), lm2_disk.identity());

    // Compare lm1_disk against both lm2_mem and lm2_disk across every API.
    for (label, lm2) in [("mem", &lm2_mem), ("disk", &lm2_disk)] {
        // Confirm edges_off is unaligned (% 4 != 0) and edges span across a 4 KiB block boundary.
        if let LmLayout::V2 { edges_off, .. } = lm2.layout {
            assert_ne!(edges_off % 4, 0, "expected unaligned edges_off, got {edges_off}");
            assert_ne!(
                edges_off >> 12,
                (edges_off + 4 * lm2.e - 1) >> 12,
                "expected edges to straddle a 4 KiB block boundary"
            );
        }

        // Out-of-range ctx_of guard (SEC-SJLM2-02)
        let oob1 = lm1_disk.ctx_of(Some(v as u32));
        let oob2 = lm2.ctx_of(Some(v as u32));
        assert_eq!(
            (oob2.id, oob2.idx, oob2.lo, oob2.hi, oob2.tot, oob2.back_bits, oob2.cv),
            (None, None, 0, 0, 0, 1.0f64.to_bits(), NO_CLASS)
        );
        assert!(oob1 == oob2);
        assert!(lm2.ctx_of(Some(u32::MAX)) == oob2);

        // history() parity (SEC-SJLM2-03: empty context word with lo == hi must not win)
        assert_eq!(history("中文", &lm1_disk), "<s>");
        assert_eq!(history("中文", lm2), "<s>", "{label}: empty ctx must not be treated as history");
        assert_eq!(history("你", &lm1_disk), "你");
        assert_eq!(history("你", lm2), "你", "{label}: non-empty ctx must be history");
        assert_eq!(history("中你", lm2), "你", "{label}: falls back to last char with history");

        // All V words: word_id, count, ctx_of, PlainCtx::seen, Successors, prob, eos
        for (i, &w) in words.iter().enumerate() {
            assert_eq!(lm2.word_id(w), Some(i as u32), "{label} word_id({w})");
            assert_eq!(lm2.count(w), lm1_disk.count(w), "{label} count({w})");

            let c1 = lm1_disk.ctx_of(Some(i as u32));
            let c2 = lm2.ctx_of(Some(i as u32));
            assert_eq!(
                (c2.id, c2.idx.is_some(), c2.lo, c2.hi, c2.tot, c2.back_bits, c2.cv),
                (c1.id, c1.idx.is_some(), c1.lo, c1.hi, c1.tot, c1.back_bits, c1.cv),
                "{label} ctx_of({i})"
            );

            // PlainCtx::seen
            let seen1: Vec<(u32, u32)> = lm1_disk.plain_ctx(c1).seen().collect();
            let seen2: Vec<(u32, u32)> = lm2.plain_ctx(c2).seen().collect();
            assert_eq!(seen2, seen1, "{label} PlainCtx::seen({i})");

            // Successors
            let s1 = lm1_disk.successor_ids(w);
            let s2 = lm2.successor_ids(w);
            assert_eq!((s2.len(), s2.is_empty()), (s1.len(), s1.is_empty()));
            let v1s: Vec<u32> = s1.iter().collect();
            let v2s: Vec<u32> = s2.iter().collect();
            assert_eq!(v2s, v1s, "{label} successor_ids::iter({i})");
            for j in 0..s1.len().min(20) {
                assert_eq!(s2.get(j), s1.get(j));
                let key = s1.get(j).unwrap();
                assert_eq!(s2.binary_search(&key), s1.binary_search(&key));
            }
            assert_eq!(s2.binary_search(&999_999), s1.binary_search(&999_999));
        }
        for unknown in ["", "missing", "w9999", "不存在"] {
            assert_eq!(lm2.word_id(unknown), None);
            assert_eq!(lm2.count(unknown), 0);
        }

        // Scoring & PredCtx parity (including fallback path with succ = None, succ_cnt = None)
        let cfg_chat = lm2.scoring(Profile::Chat);
        for &vw in &["<s>", words[2], words[5], words[10], words[11], words[12], "中文", "unknown"] {
            let p1 = lm1_disk.pred_ctx(vw);
            let p2 = lm2.pred_ctx(vw);
            let p2_fallback = PredCtx { ctx: p2.ctx, succ: None, succ_cnt: None, pc_row: p2.pc_row.clone() };
            assert_eq!(lm2.eos(0.5, vw).to_bits(), lm1_disk.eos(0.5, vw).to_bits());
            for &ww in &["</s>", words[2], words[3], words[4], words[12], words[250], "unknown"] {
                assert_eq!(lm2.has_bigram(vw, ww), lm1_disk.has_bigram(vw, ww), "{label} has_bigram({vw}, {ww})");
                assert_eq!(lm2.prob(vw, ww, 0.05).to_bits(), lm1_disk.prob(vw, ww, 0.05).to_bits());
                assert_eq!(lm2.word(0.5, vw, ww, -2.5).to_bits(), lm1_disk.word(0.5, vw, ww, -2.5).to_bits());
                assert_eq!(
                    lm2.word3(cfg_chat, Some("<s>"), vw, ww, -2.5).to_bits(),
                    lm1_disk.word3(cfg_chat, Some("<s>"), vw, ww, -2.5).to_bits()
                );
                let wid = lm2.word_id(ww);
                let f1 = wid.and_then(|id| p1.find_succ(&lm1_disk, id));
                let f2 = wid.and_then(|id| p2.find_succ(lm2, id));
                let f2_fb = wid.and_then(|id| p2_fallback.find_succ(lm2, id));
                assert_eq!(f2, f1, "{label} PredCtx::find_succ({vw}, {ww})");
                assert_eq!(f2_fb, f1, "{label} PredCtx fallback find_succ({vw}, {ww})");
                assert_eq!(
                    p2.word_by_id_found(lm2, cfg_chat, wid, f2, -2.5).to_bits(),
                    p1.word_by_id_found(&lm1_disk, cfg_chat, wid, f1, -2.5).to_bits(),
                    "{label} PredCtx::word_by_id_found({vw}, {ww})"
                );
                assert_eq!(
                    p2_fallback.word_by_id_found(lm2, cfg_chat, wid, f2_fb, -2.5).to_bits(),
                    p1.word_by_id_found(&lm1_disk, cfg_chat, wid, f1, -2.5).to_bits(),
                    "{label} PredCtx fallback word_by_id_found({vw}, {ww})"
                );
            }
        }

        // LmStartupView + StartupWordIds parity (both slice path and BlockFile raw=None fallback path)
        let sv1 = lm1_disk.startup_view();
        let sv2 = lm2.startup_view();
        let sv2_fallback = LmStartupView { lm: lm2, raw: None, voff_img: None, classes: None, kn: None };
        let query_words: Vec<&str> = words.iter().copied().chain(["", "w0000a", "zzz", "<s>", "</s>"]).collect();
        for &w in &query_words {
            assert_eq!(sv2.word_id(w), sv1.word_id(w), "{label} sv.word_id({w})");
            assert_eq!(sv2.count(w), sv1.count(w), "{label} sv.count({w})");
            assert_eq!(sv2_fallback.word_id(w), sv1.word_id(w), "{label} sv_fb.word_id({w})");
            assert_eq!(sv2_fallback.count(w), sv1.count(w), "{label} sv_fb.count({w})");
        }
        let sw1: Vec<u32> = sv1.word_ids_iter(query_words.iter().copied()).collect();
        let sw2: Vec<u32> = sv2.word_ids_iter(query_words.iter().copied()).collect();
        let sw2_fb: Vec<u32> = sv2_fallback.word_ids_iter(query_words.iter().copied()).collect();
        assert_eq!(sw2, sw1, "{label} StartupWordIds");
        assert_eq!(sw2_fb, sw1, "{label} StartupWordIds fallback");

        // #[cfg(test)] WordIds and test_contexts_by_kind parity
        assert_eq!(lm2.word_ids(query_words.iter().copied()), lm1_disk.word_ids(query_words.iter().copied()));
        assert_eq!(lm2.test_contexts_by_kind(3), lm1_disk.test_contexts_by_kind(3));
    }

    // Also check Mem vs Disk V1 parity just in case.
    assert_eq!(lm1_mem.word_id("你"), lm2_mem.word_id("你"));
    drop(lm1_disk);
    drop(lm2_disk);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sjlm0002_negative_validation_cases() {
    // Base valid V2 model with V = 20, deg = 16 context (id 0 -> 2..18) with overflow uni, tot, cnt, and hi_back.
    let owned: Vec<String> = std::iter::once("<s>".to_string())
        .chain(std::iter::once("</s>".to_string()))
        .chain((0..18).map(|i| format!("w{i:02}")))
        .collect();
    let words: Vec<&str> = owned.iter().map(String::as_str).collect();
    let mut uni = vec![0u64; 20];
    uni[2] = 10;
    uni[3] = 255;
    uni[4] = 1000;
    let es16: Vec<(u32, u32)> = (0..16u32).map(|k| (2 + k, if k == 0 { 255 } else { 2 + k })).collect();
    let tot0: u64 = es16.iter().map(|e| e.1 as u64).sum::<u64>() + 5;
    let es1: Vec<(u32, u32)> = vec![(3, 2)];
    let base = lm_v2_bytes_full(&words, &uni, 1000, 10, 0.75, &[(0, tot0, &es16), (2, 5, &es1)]);
    let parsed = Lm::parse(&base).unwrap();
    let LmLayout::V2 {
        voff_off,
        vocab_off,
        uni_low_off,
        uni_ov_idx_off,
        uni_ov_val_off,
        ctx_off_off,
        tot_low_off,
        tot_ov_idx_off,
        tot_ov_val_off,
        edges_off,
        cnt_ov_idx_off,
        cnt_ov_val_off,
        hi_idx_off,
        hi_back_off,
        ..
    } = parsed.layout
    else {
        panic!("expected V2");
    };

    let put32 = |b: &mut [u8], at: usize, x: u32| b[at..at + 4].copy_from_slice(&x.to_le_bytes());
    let put64 = |b: &mut [u8], at: usize, x: u64| b[at..at + 8].copy_from_slice(&x.to_le_bytes());
    let bad = |label: &str, f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = base.clone();
        f(&mut b);
        assert_eq!(Lm::parse(&b).err(), Some(LmError::Format), "expected Format error for: {label}");
    };

    // 1-2: Truncated header & bad magic
    assert_eq!(Lm::parse(b"SJLM0002").err(), Some(LmError::Format));
    bad("header 95 bytes", &|b| b.truncate(95));
    bad("bad magic", &|b| b[7] = b'3');
    // 3-4: flags & reserved
    bad("flags != 0", &|b| put32(b, 20, 1));
    bad("reserved[0] != 0", &|b| b[68] = 1);
    bad("reserved[27] != 0", &|b| b[95] = 0x80);
    // 5-7: V and C bounds
    bad("V = 0", &|b| put32(b, 8, 0));
    bad("V = 1", &|b| put32(b, 8, 1));
    bad("V > MAX_VOCAB_V2", &|b| put32(b, 8, (MAX_VOCAB_V2 + 1) as u32));
    bad("C > V", &|b| put32(b, 12, 21));
    // 8-9: N and D
    bad("N = 0", &|b| put64(b, 24, 0));
    bad("D = 0.0", &|b| put64(b, 40, 0.0f64.to_bits()));
    bad("D = -0.5", &|b| put64(b, 40, (-0.5f64).to_bits()));
    bad("D = NaN", &|b| put64(b, 40, f64::NAN.to_bits()));
    bad("D = +inf", &|b| put64(b, 40, f64::INFINITY.to_bits()));
    bad("D = -inf", &|b| put64(b, 40, f64::NEG_INFINITY.to_bits()));
    // 10-14: Header counts & overflow
    bad("n_ov_uni > V", &|b| put32(b, 52, 21));
    bad("n_ov_tot > C", &|b| put32(b, 56, 3));
    bad("n_ov_cnt > E", &|b| put32(b, 60, 18));
    bad("n_hi_back > C", &|b| put32(b, 64, 3));
    bad("huge E size mismatch", &|b| put32(b, 16, u32::MAX));
    bad("huge vocab_bytes size mismatch", &|b| put32(b, 48, u32::MAX));
    // 15-16: Truncated body & trailing byte
    bad("truncated 1 byte", &|b| {
        b.pop();
    });
    bad("trailing 1 byte", &|b| b.push(0));
    // 17-20: voff invariants (SEC-SJLM2-01)
    bad("voff[0] != 0", &|b| put32(b, voff_off, 1));
    bad("voff[V] != vocab_bytes", &|b| put32(b, voff_off + 4 * 20, 1));
    bad("voff non-monotonic s > e", &|b| {
        let a = le_u32(b, voff_off + 4 * 3);
        let c = le_u32(b, voff_off + 4 * 4);
        put32(b, voff_off + 4 * 3, c);
        put32(b, voff_off + 4 * 4, a);
    });
    bad("voff[i] > vocab_bytes", &|b| put32(b, voff_off + 4 * 5, 9999));
    // 21-24: UTF-8, sentinels (SEC-SJLM2-09), vocab order
    bad("invalid UTF-8 in vocab", &|b| b[vocab_off + 7] = 0xFF);
    bad("vocab[0] != <s>", &|b| b[vocab_off + 1] = b'x');
    bad("vocab[1] != </s>", &|b| b[vocab_off + 4] = b'x');
    bad("vocab[2..] unsorted", &|b| {
        // Swap w00 and w01 bytes in vocab_data so w01 < w00 fails.
        let s2 = le_u32(b, voff_off + 8) as usize;
        let s3 = le_u32(b, voff_off + 12) as usize;
        let s4 = le_u32(b, voff_off + 16) as usize;
        let tmp = b[vocab_off + s2..vocab_off + s3].to_vec();
        let tmp2 = b[vocab_off + s3..vocab_off + s4].to_vec();
        b[vocab_off + s2..vocab_off + s3].copy_from_slice(&tmp2);
        b[vocab_off + s3..vocab_off + s4].copy_from_slice(&tmp);
    });
    bad("vocab[2..] duplicate", &|b| {
        let s2 = le_u32(b, voff_off + 8) as usize;
        let s3 = le_u32(b, voff_off + 12) as usize;
        let s4 = le_u32(b, voff_off + 16) as usize;
        let tmp = b[vocab_off + s2..vocab_off + s3].to_vec();
        b[vocab_off + s3..vocab_off + s4].copy_from_slice(&tmp);
    });
    // Duplicate sentinel "<s>" or "</s>" inside vocab[2..] (SEC-SJLM2-09)
    for dup in ["<s>", "</s>"] {
        let dup_v2 = lm_v2_bytes(&["<s>", "</s>", dup, "zzz"], &[0, 0, 1, 1], &[]);
        assert_eq!(Lm::parse(&dup_v2).err(), Some(LmError::Format), "duplicate sentinel {dup}");
    }
    // 25-27: unigram invariants
    bad("uni_low[0] != 0", &|b| b[uni_low_off] = 1);
    bad("uni_low[1] != 0", &|b| b[uni_low_off + 1] = 1);
    bad("uni_ov_idx mismatch", &|b| put32(b, uni_ov_idx_off, 5));
    bad("uni_ov_val < 255", &|b| put64(b, uni_ov_val_off, 254));
    bad("uni_low missing 255 -> unused uni_ov", &|b| b[uni_low_off + 3] = 10);
    // 28-30: ctx_off invariants (SEC-SJLM2-01 & </s> no edges)
    bad("ctx_off[0] != 0", &|b| put32(b, ctx_off_off, 1));
    bad("ctx_off[V] != E", &|b| put32(b, ctx_off_off + 4 * 20, 16));
    bad("ctx_off[1] != ctx_off[2] (</s> outgoing)", &|b| put32(b, ctx_off_off + 4, 15));
    bad("ctx_off lo > hi", &|b| put32(b, ctx_off_off + 4 * 3, 15));
    bad("ctx_off hi > E", &|b| put32(b, ctx_off_off + 4 * 10, 99));
    // 31-34: tot_low & tot_ov
    bad("empty ctx tot_low != 0", &|b| b[tot_low_off + 3] = 1);
    bad("non-empty ctx tot_low == 0", &|b| b[tot_low_off + 2] = 0);
    bad("tot_ov_idx mismatch", &|b| put32(b, tot_ov_idx_off, 2));
    bad("tot_ov_val < 255", &|b| put64(b, tot_ov_val_off, 254));
    // 35-40: edges & cnt_ov & sum > tot
    bad("edge next_id >= V", &|b| put32(b, edges_off + 4 * 16, 20 | (2 << 24)));
    bad("edge next_id duplicate", &|b| put32(b, edges_off + 4, 2 | (3 << 24)));
    bad("edge next_id descending", &|b| {
        let e0 = le_u32(b, edges_off);
        let e1 = le_u32(b, edges_off + 4);
        put32(b, edges_off, e1);
        put32(b, edges_off + 4, e0);
    });
    bad("edge cnt_low == 0", &|b| b[edges_off + 4 * 16 + 3] = 0);
    bad("cnt_ov_idx mismatch", &|b| put32(b, cnt_ov_idx_off, 1));
    bad("cnt_ov_val < 255", &|b| put32(b, cnt_ov_val_off, 254));
    bad("sum(count) > tot", &|b| b[tot_low_off + 2] = 1); // ctx 2 has count 2 > tot 1
                                                          // 41: non-finite back on deg < 16 (SEC-SJLM2-04: D = 1e308, deg = 2 -> kept_sum = -inf -> back = +inf)
    {
        let non_finite_deg2 =
            lm_v2_bytes_full(&["<s>", "</s>", "a", "b"], &[0, 0, 1, 1], 10, 1, 1e308, &[(0, 10, &[(2, 1), (3, 1)])]);
        assert_eq!(Lm::parse(&non_finite_deg2).err(), Some(LmError::Format), "non-finite back on deg < 16");
    }
    // 42-44: hi_idx, hi_back bit mismatch, header C mismatch
    bad("hi_idx mismatch", &|b| put32(b, hi_idx_off, 2));
    bad("hi_back 1-ULP off", &|b| {
        let bits = le_u64(b, hi_back_off);
        put64(b, hi_back_off, bits ^ 1);
    });
    bad("hi_back NaN", &|b| put64(b, hi_back_off, f64::NAN.to_bits()));
    bad("hi_back +inf", &|b| put64(b, hi_back_off, f64::INFINITY.to_bits()));
    bad("header C too high", &|b| put32(b, 12, 3));
    bad("header C too low", &|b| put32(b, 12, 1));

    // 45: Error precedence preserved (SEC-SJLM2-05): truncated V2 or 0-byte file + missing classes.sjc -> LmError::Io
    let dir = std::env::temp_dir().join(format!("shanjie-sjlm2-prec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let empty = dir.join("empty.sjlm");
    std::fs::write(&empty, b"").unwrap();
    assert_eq!(Lm::load(&empty).err(), Some(LmError::Io));
    assert_eq!(Lm::load_indexed(&empty, LmIdxFrom::Beside).err(), Some(LmError::Io));
    let trunc_v2 = dir.join("trunc.sjlm");
    std::fs::write(&trunc_v2, b"SJLM0002").unwrap();
    assert_eq!(Lm::load(&trunc_v2).err(), Some(LmError::Io));
    assert_eq!(Lm::load_indexed(&trunc_v2, LmIdxFrom::Beside).err(), Some(LmError::Io));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Exhaustive crate-internal V1 vs V2 parity check on real models (e.g. `bigram.sjlm` or `colloquial.sjlm`),
/// driven by `SHANJIE_V1_LM` and `SHANJIE_V2_LM` environment variables.
#[test]
#[ignore = "requires SHANJIE_V1_LM and SHANJIE_V2_LM env paths"]
fn real_v1_v2_parity_from_env() {
    let p1 = std::path::PathBuf::from(std::env::var_os("SHANJIE_V1_LM").expect("SHANJIE_V1_LM not set"));
    let p2 = std::path::PathBuf::from(std::env::var_os("SHANJIE_V2_LM").expect("SHANJIE_V2_LM not set"));
    let lm1 = Lm::load_opts(&p1, false, false, &[]).expect("load V1");
    let lm2 = Lm::load_opts(&p2, false, false, &[]).expect("load V2");
    assert!(matches!(lm1.layout, LmLayout::V1 { .. }), "SHANJIE_V1_LM must be SJLM0001");
    assert!(matches!(lm2.layout, LmLayout::V2 { .. }), "SHANJIE_V2_LM must be SJLM0002");

    assert_eq!(lm1.identity(), lm2.identity());
    assert_eq!((lm1.v, lm1.c, lm1.e), (lm2.v, lm2.c, lm2.e));
    assert_eq!(lm2.index_source(), "mmap");
    assert_eq!(lm2.index_bytes(), ([("voff", 0), ("ctx_back", 0)], 0));
    assert!(lm2.index_image().is_none());

    let sv1 = lm1.startup_view();
    let sv2 = lm2.startup_view();
    let mut all_words: Vec<String> = Vec::with_capacity(lm1.v);
    let mut pred_samples: Vec<(usize, usize)> = Vec::new(); // (id, deg)
    let mut max_deg = (0usize, 0usize);

    let mut buf1 = Vec::new();
    let mut buf2 = Vec::new();
    for id in 0..lm1.v {
        let (s1, e1) = lm1.word_byte_range(id);
        let (s2, e2) = lm2.word_byte_range(id);
        buf1.resize(e1 - s1, 0);
        buf2.resize(e2 - s2, 0);
        lm1.raw.read_exact_at(s1, &mut buf1);
        lm2.raw.read_exact_at(s2, &mut buf2);
        assert_eq!(buf2, buf1, "vocab bytes mismatch at id={id}");
        let w = std::str::from_utf8(&buf1).unwrap();

        assert_eq!(lm2.word_id(w), Some(id as u32), "word_id mismatch at id={id}");
        assert_eq!(lm1.word_id(w), Some(id as u32), "v1 word_id mismatch at id={id}");
        assert_eq!(sv2.word_id(w), Some(id as u32), "sv2.word_id mismatch at id={id}");
        assert_eq!(sv1.word_id(w), Some(id as u32), "sv1.word_id mismatch at id={id}");
        assert_eq!(lm2.uni(id), lm1.uni(id), "uni mismatch at id={id}");
        assert_eq!(sv2.count(w), sv1.count(w), "sv.count mismatch at id={id}");

        let c1 = lm1.ctx_of(Some(id as u32));
        let c2 = lm2.ctx_of(Some(id as u32));
        assert_eq!(
            (c2.id, c2.idx.is_some(), c2.lo, c2.hi, c2.tot, c2.back_bits, c2.cv),
            (c1.id, c1.idx.is_some(), c1.lo, c1.hi, c1.tot, c1.back_bits, c1.cv),
            "ctx_of mismatch at id={id}"
        );

        let deg = c1.hi - c1.lo;
        if deg > max_deg.1 {
            max_deg = (id, deg);
        }
        if id < 8
            || (deg == 15 && pred_samples.len() < 32)
            || (deg == 16 && pred_samples.len() < 48)
            || (deg >= 100 && pred_samples.len() < 64)
        {
            pred_samples.push((id, deg));
        }
        if c1.idx.is_some() {
            let pc1 = lm1.plain_ctx(c1);
            let pc2 = lm2.plain_ctx(c2);
            let mut i1 = pc1.seen();
            let mut i2 = pc2.seen();
            loop {
                match (i1.next(), i2.next()) {
                    (None, None) => break,
                    (a, b) => assert_eq!(b, a, "PlainCtx::seen mismatch at id={id}"),
                }
            }
        }
        all_words.push(w.to_owned());
    }
    pred_samples.push(max_deg);

    // StartupWordIds parity across all V words
    let mut sw1 = sv1.word_ids_iter(all_words.iter().map(String::as_str));
    let mut sw2 = sv2.word_ids_iter(all_words.iter().map(String::as_str));
    for id in 0..lm1.v {
        assert_eq!(sw2.next(), sw1.next(), "StartupWordIds mismatch at id={id}");
    }
    assert_eq!((sw1.next(), sw2.next()), (None, None));

    // PredCtx parity across sampled contexts (including <s>, deg = 0, 15, 16, >= 100, max_deg)
    let cfg = lm1.scoring(Profile::Chat);
    for &(id, _) in &pred_samples {
        let vw = &all_words[id];
        let p1 = lm1.pred_ctx(vw);
        let p2 = lm2.pred_ctx(vw);
        assert_eq!(p2.succ, p1.succ, "PredCtx::succ mismatch at id={id}");
        assert_eq!(p2.succ_cnt, p1.succ_cnt, "PredCtx::succ_cnt mismatch at id={id}");
        for probe_id in [1u32, 2, (lm1.v / 2) as u32, (lm1.v - 1) as u32] {
            let f1 = p1.find_succ(&lm1, probe_id);
            let f2 = p2.find_succ(&lm2, probe_id);
            assert_eq!(f2, f1, "PredCtx::find_succ mismatch at id={id} probe={probe_id}");
            assert_eq!(
                p2.word_by_id_found(&lm2, cfg, Some(probe_id), f2, -3.0).to_bits(),
                p1.word_by_id_found(&lm1, cfg, Some(probe_id), f1, -3.0).to_bits(),
                "PredCtx::word_by_id_found mismatch at id={id} probe={probe_id}"
            );
        }
    }
}
