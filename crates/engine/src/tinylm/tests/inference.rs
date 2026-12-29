use std::path::Path;

use super::fixtures::{Store, bits, random_file, random_file_dims, random_file_v6, shipped_bytes};
use crate::learn::SENTINEL;
use crate::tinylm::inference::prefix::{group_by_effective_prefix, prefix_kv_counter, saved_prefix_rows};
use crate::tinylm::trace::{self, TinyLmTraceStats};
use crate::tinylm::{BOS, Backend, PRED_KEY_MAX, RerankContext, SEP_CHAR, TinyLm, TinyLmError};

fn with_trace<R>(f: impl FnOnce() -> R) -> (R, TinyLmTraceStats) {
    trace::acquire();
    let (res, stats) = trace::scope(f);
    trace::release();
    (res, stats.expect("trace stats recorded"))
}

#[test]
fn dual_rerank_matches_single_across_threshold_and_partial_tiles() {
    use crate::tinylm::{BackendFallback, InferenceBackend, RerankThreads};

    let mut model = TinyLm::parse(&random_file_dims(Store::Int8, 1, 2, 34, 16, 387)).unwrap();
    model.configure_backend(InferenceBackend::OneDnn(Path::new("missing-backend-test.dll")));
    assert_eq!(model.fallback, Some(BackendFallback::OneDnnUnavailable));
    for n in [7, 8, 9] {
        let word = "一".repeat(n);
        let cands = [word.as_str(), "一丁"];
        model.set_rerank_threads(RerankThreads::Single);
        let expected = bits(&model.rerank_ll(&cands, "").unwrap().unwrap());
        let prediction = bits(&model.ll_pred(&cands, "").unwrap().unwrap());
        model.set_rerank_threads(RerankThreads::Dual);
        let (actual, stats) = with_trace(|| model.rerank_ll(&cands, "").unwrap().unwrap());
        assert_eq!(stats.prefix_rows, n);
        assert_eq!(stats.logits_rows, n);
        assert_eq!(stats.dual_linear_calls > 0, n >= 8);
        assert_eq!(stats.dual_logits_calls > 0, n >= 8);
        assert_eq!(bits(&actual), expected);
        model.trim_memory();
        let (pred, stats) = with_trace(|| model.ll_pred(&cands, "").unwrap().unwrap());
        assert_eq!(bits(&pred), prediction);
        assert_eq!((stats.dual_linear_calls, stats.dual_logits_calls), (0, 0));
    }
}

/// SEC-11: a batch with no scored position (every candidate empty) is all 0, as before, without running the model: no slab is pinned and no Scratch is created.
#[test]
fn ll_many_empty_candidates_short_circuits() {
    let m = TinyLm::parse(&random_file(true)).unwrap();
    for be in [Backend::Plain, Backend::DEFAULT] {
        assert_eq!(m.ll_many_with(be, &[("\u{4e01}\u{4e02}", ""), ("", "")]).unwrap(), [0.0, 0.0]);
        assert_eq!(m.rerank_ll_with(be, &["", ""], "\u{4e01}\u{4e02}").unwrap(), [0.0, 0.0]);
    }
    assert!(m.scratch.lock().unwrap().is_none(), "no Scratch was created for empty candidates");
    assert!(!m.has_weight_scratch(), "no WeightScratch was created for empty candidates");
    // a batch with one scored candidate still scores it, and the empty one stays 0
    let mixed = m.ll_many(&[("", ""), ("", "\u{4e00}")]).unwrap();
    assert_eq!(mixed[0], 0.0);
    assert!(mixed[1] < 0.0);
    assert!(m.scratch.lock().unwrap().is_some(), "Scratch initialized on first scored call");
}

/// ITEM-E §3.1 / §5 #3: candidates are grouped by their exact *truncated* prefix `&seq[..st]`
/// (`[BOS] + k_eff`), not raw `k`: long `k` splits different-length candidates into distinct
/// groups, while short `k` (no truncation) puts different-length candidates into one shared group.
#[test]
fn item_e_prefix_kv_grouping() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };

    // Small v1 model with ctx = 10 (ctx - 1 = 9)
    let m = TinyLm::parse(&random_file_dims(Store::F32, 1, 2, 16, 10, 40)).unwrap();
    let long_k = word(&[0, 1, 2, 3, 4, 5, 6, 7, 8]); // 9 chars
    let short_k = word(&[0, 1, 2]); // 3 chars
    let c1a = word(&[10]);
    let c1b = word(&[11]);
    let c2a = word(&[12, 13]);
    let c2b = word(&[14, 15]);
    let c3 = word(&[16, 17, 18]);
    let c4 = word(&[19, 20, 21, 22]);

    // 1. Long k + mixed candidate lengths -> grouped by truncated k_eff in first-seen order
    let seqs_long: Vec<_> = [c1a.as_str(), c2a.as_str(), c3.as_str(), c1b.as_str(), c2b.as_str()]
        .into_iter()
        .map(|c| m.sequence(&long_k, c).unwrap())
        .collect();
    let g_long = group_by_effective_prefix(&seqs_long);
    assert_eq!(g_long.len(), 3, "lengths 1, 2, 3 under full-length k must split into 3 groups");
    assert_eq!(g_long[0].members, vec![0, 3]);
    assert_eq!(g_long[1].members, vec![1, 4]);
    assert_eq!(g_long[2].members, vec![2]);
    assert_eq!(g_long[0].prefix, vec![BOS, 4, 5, 6, 7, 8, 9, 10, 11]); // k[1..9] (ids 1+3..8+3)
    assert_eq!(g_long[1].prefix, vec![BOS, 5, 6, 7, 8, 9, 10, 11]); // k[2..9]
    assert_eq!(g_long[2].prefix, vec![BOS, 6, 7, 8, 9, 10, 11]); // k[3..9]

    // 2. Short k (no truncation) + different candidate lengths 1, 2, 3, 4 -> one shared group
    let seqs_short: Vec<_> = [c1a.as_str(), c2a.as_str(), c3.as_str(), c4.as_str()]
        .into_iter()
        .map(|c| m.sequence(&short_k, c).unwrap())
        .collect();
    let g_short = group_by_effective_prefix(&seqs_short);
    assert_eq!(g_short.len(), 1, "untruncated short k must put all lengths into 1 shared group");
    assert_eq!(g_short[0].members, vec![0, 1, 2, 3]);
    assert_eq!(g_short[0].prefix, vec![BOS, 3, 4, 5]);

    // 3. Empty candidate omitted from groups; distinct truncated lengths stay singleton groups
    let seqs_empty: Vec<_> =
        ["", c1a.as_str(), c2a.as_str(), c3.as_str()].into_iter().map(|c| m.sequence(&long_k, c).unwrap()).collect();
    let g_empty = group_by_effective_prefix(&seqs_empty);
    assert_eq!(g_empty.len(), 3);
    assert_eq!(g_empty[0].members, vec![1]);
    assert_eq!(g_empty[1].members, vec![2]);
    assert_eq!(g_empty[2].members, vec![3]);

    // 4. v6 boundary model with SEP_CHAR: SEP maps to v - 1 and truncating past SEP splits groups
    let m6 = TinyLm::parse(&random_file_v6(Store::F32, 1, 2, 16, 10, 40, 8, 2)).unwrap();
    assert_eq!(m6.left_len(), Some(8));
    assert_eq!(m6.boundary_k(), Some(2));
    let k_sep: String = [ch(0), SEP_CHAR, ch(1), ch(2), ch(3), SEP_CHAR, ch(4), ch(5), ch(6)].into_iter().collect();
    let seqs_v6: Vec<_> =
        [c1a.as_str(), c3.as_str(), c1b.as_str()].into_iter().map(|c| m6.sequence(&k_sep, c).unwrap()).collect();
    let g_v6 = group_by_effective_prefix(&seqs_v6);
    assert_eq!(g_v6.len(), 2);
    assert_eq!(g_v6[0].members, vec![0, 2]);
    assert_eq!(g_v6[1].members, vec![1]);
    assert_eq!(g_v6[0].prefix, vec![BOS, 39, 4, 5, 6, 39, 7, 8, 9]); // starts with [SEP] (39)
    assert_eq!(g_v6[1].prefix, vec![BOS, 5, 6, 39, 7, 8, 9]); // truncated past first [SEP]
}

/// Prefix-tree `rerank_ll_with` matches per-candidate `ll_many_with` bit-for-bit across v1 & v6
/// models (`F32` & `Int8`, `d = 64` & `d = 256`), short & long keys, mixed/singleton/shared
/// groups, UNK, `[SEP]`, empty candidates, `ctx - 1` boundary, and `TooLong`.
#[test]
fn prefix_tree_matches_per_candidate_bit_for_bit() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };

    let check_model = |label: &str, m: &TinyLm, be: Backend, is_v6: bool| {
        let ctx = m.ctx();
        let short_k = word(&[0, 1, 2, 3, 4, 5, 6]);
        let long_k: String = (0..ctx - 1).map(|i| ch((i % 30) as u32)).collect();
        let unk_k: String = [ch(1), '\u{9fff}', ch(2), ch(3), '\u{9fff}', ch(4), ch(5), ch(6)].into_iter().collect();

        let c1a = word(&[10]);
        let c1b = word(&[11]);
        let c1c = word(&[12]);
        let c2a = word(&[10, 13]);
        let c2b = word(&[10, 14]);
        let c3a = word(&[10, 15, 16]);
        let c3b = word(&[11, 17, 18]);
        let c4a = word(&[10, 19, 20, 21]);
        let c_unk1: String = ['\u{9fff}', ch(10)].into_iter().collect();
        let c_unk2: String = [ch(10), '\u{9fff}', ch(11)].into_iter().collect();
        let c_max: String = (0..ctx - 1).map(|i| ch((20 + i % 30) as u32)).collect();

        let mut cases: Vec<(&str, String, Vec<String>)> = vec![
            (
                "short_k_shared",
                short_k.clone(),
                vec![c1a.clone(), c1b.clone(), c2a.clone(), c3a.clone(), c4a.clone(), c2b.clone()],
            ),
            (
                "long_k_mixed",
                long_k.clone(),
                vec![c1a.clone(), c2a.clone(), c1b.clone(), c3a.clone(), c2b.clone(), c4a.clone(), c1c.clone()],
            ),
            ("long_k_singletons", long_k.clone(), vec![c1a.clone(), c2a.clone(), c3a.clone(), c4a.clone()]),
            ("unk_and_shared_first", unk_k, vec![c1a.clone(), c2a.clone(), c2b.clone(), c_unk1, c_unk2]),
            ("empty_mixed", long_k.clone(), vec![String::new(), c1a.clone(), c1b.clone(), c2a.clone(), c2b.clone()]),
            ("all_empty", long_k.clone(), vec![String::new(), String::new()]),
            ("ctx_minus_1_boundary", long_k.clone(), vec![c_max, c2a.clone(), c2b.clone(), c3a.clone(), c3b.clone()]),
        ];

        if is_v6 {
            let k_sep_short: String =
                [ch(0), SEP_CHAR, ch(1), ch(2), ch(3), SEP_CHAR, ch(4), ch(5), ch(6), ch(7), ch(8)]
                    .into_iter()
                    .collect();
            let k_sep_long: String =
                (0..ctx - 1).map(|i| if i % 4 == 1 { SEP_CHAR } else { ch((i % 30) as u32) }).collect();
            let c_nul: String = [ch(10), SEP_CHAR, ch(11)].into_iter().collect();
            cases.push(("v6_sep_short", k_sep_short, vec![c1a.clone(), c2a.clone(), c3a.clone(), c_nul.clone()]));
            cases.push((
                "v6_sep_long",
                k_sep_long,
                vec![c1a.clone(), c1b.clone(), c2a.clone(), c2b.clone(), c3a.clone(), c_nul],
            ));
        }

        for (case_name, k, owned_cands) in &cases {
            let cands: Vec<&str> = owned_cands.iter().map(String::as_str).collect();
            let items: Vec<(&str, &str)> = cands.iter().map(|&c| (k.as_str(), c)).collect();
            let want = m.ll_many_with(be, &items).unwrap();
            let got = m.rerank_ll_with(be, &cands, k).unwrap();
            assert_eq!(bits(&got), bits(&want), "{label} [{be:?}] case={case_name} bit mismatch");
        }

        // TooLong error matches `ll_many_with`
        let too_long: String = (0..ctx).map(|i| ch((i % 20) as u32)).collect();
        assert_eq!(m.rerank_ll_with(be, &[c1a.as_str(), too_long.as_str()], &long_k), Err(TinyLmError::TooLong));

        // End-to-end `rerank` parity (including SENTINEL on v1 vs v6)
        if be == Backend::DEFAULT {
            let cands = [c1a.as_str(), c1b.as_str(), c2a.as_str(), c2b.as_str()];
            let ng = [0.0, -0.2, -0.4, -0.6];
            for key in [SENTINEL, short_k.as_str(), long_k.as_str()] {
                let (_, ll_got) =
                    m.rerank(&ng, &cands, key, (0.7, f64::INFINITY, 0.0), &[], &Default::default()).unwrap();
                let k_eff = if key == SENTINEL && m.left_len().is_none() { "" } else { key };
                let items: Vec<(&str, &str)> = cands.iter().map(|&c| (k_eff, c)).collect();
                let ll_want = m.ll_many_with(be, &items).unwrap();
                assert_eq!(bits(&ll_got.unwrap()), bits(&ll_want), "{label} rerank(key={key:?}) mismatch");
            }
        }
    };

    // Backend::Plain (all platforms): d = 64 (random_file for v1, random_file_v6 for v6) AND d = 256 random v1 & v6 models.
    let models_plain: [(&str, Vec<u8>, bool); 8] = [
        ("v1_f32_d64", random_file(false), false),
        ("v1_q8_d64", random_file(true), false),
        ("v6_f32_d64", random_file_v6(Store::F32, 2, 4, 64, 32, 120, 28, 4), true),
        ("v6_q8_d64", random_file_v6(Store::Int8, 2, 4, 64, 32, 120, 28, 4), true),
        ("v1_f32_d256", random_file_dims(Store::F32, 2, 4, 256, 32, 120), false),
        ("v1_q8_d256", random_file_dims(Store::Int8, 2, 4, 256, 32, 120), false),
        ("v6_f32_d256", random_file_v6(Store::F32, 2, 4, 256, 32, 120, 28, 4), true),
        ("v6_q8_d256", random_file_v6(Store::Int8, 2, 4, 256, 32, 120, 28, 4), true),
    ];
    for (name, bytes, is_v6) in &models_plain {
        let m_plain = TinyLm::parse(bytes).unwrap();
        check_model(&format!("{name}/plain"), &m_plain, Backend::Plain, *is_v6);
    }
}

/// ITEM-E §3.2 / §5 #3 (rev 6.5): directly verifies `saved_prefix_rows(&groups)` against
/// hand-computed examples (empty, all-singleton, `[BOS]`-only, `[BOS]` inclusion boundary,
/// multi-group truncated `long_k`, and empty candidate omission + v6 `[SEP]` truncation).
#[test]
fn item_e_saved_prefix_rows_formula() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };

    // 1. Empty groups -> 0
    assert_eq!(saved_prefix_rows(&[]), 0);

    let m = TinyLm::parse(&random_file_dims(Store::F32, 1, 2, 16, 40, 80)).unwrap();
    let long_k: String = (0..39).map(|i| ch((i % 35) as u32)).collect();

    // 2. All singleton groups -> 0
    let s1 = word(&[40]);
    let s2 = word(&[41, 42]);
    let s3 = word(&[43, 44, 45]);
    let seqs_single: Vec<_> =
        [s1.as_str(), s2.as_str(), s3.as_str()].into_iter().map(|c| m.sequence(&long_k, c).unwrap()).collect();
    let g_single = group_by_effective_prefix(&seqs_single);
    assert_eq!(g_single.len(), 3);
    assert_eq!(saved_prefix_rows(&g_single), 0);

    // 3. Empty k ([BOS] only, pre_len = 1) with 8 candidates -> (8 - 1) * 1 = 7 (dev302 common case)
    let bos_cands: Vec<String> = (40..48).map(|i| word(&[i])).collect();
    let seqs_bos: Vec<_> = bos_cands.iter().map(|c| m.sequence("", c).unwrap()).collect();
    let g_bos = group_by_effective_prefix(&seqs_bos);
    assert_eq!(g_bos.len(), 1);
    assert_eq!(g_bos[0].prefix, vec![BOS]);
    assert_eq!(g_bos[0].members.len(), 8);
    assert_eq!(saved_prefix_rows(&g_bos), 7);

    // 4. Single shared group: k len 7 (pre_len = 8) with 5 candidates -> (5 - 1) * 8 = 32 (omitting [BOS] would yield 28)
    let k7 = word(&[0, 1, 2, 3, 4, 5, 6]);
    let seqs_k7: Vec<_> = bos_cands[..5].iter().map(|c| m.sequence(&k7, c).unwrap()).collect();
    let g_k7 = group_by_effective_prefix(&seqs_k7);
    assert_eq!(g_k7.len(), 1);
    assert_eq!(g_k7[0].prefix.len(), 8);
    assert_eq!(g_k7[0].members.len(), 5);
    assert_eq!(saved_prefix_rows(&g_k7), 32);

    // 5. Multi-group with truncated long_k (ctx = 40, k len 39):
    //    2 cands len 23 (pre_len = 17 -> saved = 17) + 2 cands len 25 (pre_len = 15 -> saved = 15)
    //    + 1 singleton cand len 20 (saved = 0) -> 17 + 15 + 0 = 32 (omitting [BOS] -> 30; first-group-only -> 17).
    let c23a: String = (0..23).map(|i| ch((40 + i % 15) as u32)).collect();
    let c23b: String = (0..23).map(|i| ch((41 + i % 15) as u32)).collect();
    let c25a: String = (0..25).map(|i| ch((55 + i % 15) as u32)).collect();
    let c25b: String = (0..25).map(|i| ch((56 + i % 15) as u32)).collect();
    let c20: String = (0..20).map(|i| ch((42 + i % 15) as u32)).collect();
    let seqs_multi: Vec<_> = [c23a.as_str(), c23b.as_str(), c25a.as_str(), c25b.as_str(), c20.as_str()]
        .into_iter()
        .map(|c| m.sequence(&long_k, c).unwrap())
        .collect();
    let g_multi = group_by_effective_prefix(&seqs_multi);
    assert_eq!(g_multi.len(), 3);
    assert_eq!((g_multi[0].prefix.len(), g_multi[0].members.len()), (17, 2));
    assert_eq!((g_multi[1].prefix.len(), g_multi[1].members.len()), (15, 2));
    assert_eq!((g_multi[2].prefix.len(), g_multi[2].members.len()), (20, 1));
    assert_eq!(saved_prefix_rows(&g_multi), 32);

    // 6. Empty candidate omitted from groups + v6 [SEP] truncation counted accurately
    let m6 = TinyLm::parse(&random_file_v6(Store::F32, 1, 2, 16, 40, 80, 36, 4)).unwrap();
    let sep_id = 79u32; // V - 1 for v = 80
    let k_sep: String = (0..39).map(|i| if i == 23 { SEP_CHAR } else { ch((i % 30) as u32) }).collect();
    let seqs_v6: Vec<_> = ["", c23a.as_str(), c23b.as_str(), c25a.as_str()]
        .into_iter()
        .map(|c| m6.sequence(&k_sep, c).unwrap())
        .collect();
    let g_v6 = group_by_effective_prefix(&seqs_v6);
    assert_eq!(g_v6.len(), 2, "empty candidate must be omitted from PrefixGroups");
    assert_eq!(g_v6[0].members, vec![1, 2]);
    assert_eq!(g_v6[0].prefix.len(), 17);
    assert_eq!(g_v6[0].prefix[1], sep_id); // c23 keeps [SEP] at start of k_eff
    assert_eq!(g_v6[1].members, vec![3]);
    assert_eq!(g_v6[1].prefix.len(), 15);
    assert!(!g_v6[1].prefix.contains(&sep_id)); // c25 truncates past [SEP]
    assert_eq!(saved_prefix_rows(&g_v6), 17);
}

/// Verifies that `rerank_ll_with` routes through `prefix_tree`, merges duplicate prefix and
/// candidate nodes (`prefix_rows`), omits non-scored prefix rows from logits (`logits_rows`),
/// and matches `ll_many_with` bit-for-bit across empty, single-group, multi-group, and shared
/// candidate prefix inputs.
#[test]
fn prefix_tree_merges_nodes_and_omits_unscored_logits_rows() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };

    let k_empty = String::new();
    let cands_8: Vec<String> = (10..18).map(|i| word(&[i])).collect();

    let k_30: String = (0..30).map(|i| ch(i as u32)).collect();
    let cands_2 = vec![word(&[40]), word(&[41])];

    let k_7 = word(&[0, 1, 2, 3, 4, 5, 6]);
    let cands_5: Vec<String> = (40..45).map(|i| word(&[i])).collect();

    let k_39: String = (0..39).map(|i| ch((i % 35) as u32)).collect();
    let c23a: String = (0..23).map(|i| ch((40 + i) as u32)).collect();
    let c23b: String = (0..23).map(|i| ch((41 + i) as u32)).collect();
    let c25a: String = (0..25).map(|i| ch((60 + i) as u32)).collect();
    let c25b: String = (0..25).map(|i| ch((61 + i) as u32)).collect();
    let cands_multi = vec![c23a, c23b, c25a, c25b];

    let cands_shared = vec![word(&[40, 41, 42]), word(&[40, 41, 43]), word(&[40, 41, 42]), word(&[40, 41])];

    let cases: [(&str, &str, &[String], usize, usize); 5] = [
        ("empty_k_8_cands", &k_empty, &cands_8, 1, 1),
        ("long_k_2_cands", &k_30, &cands_2, 31, 1),
        ("short_k_5_cands", &k_7, &cands_5, 8, 1),
        ("truncated_multi_group", &k_39, &cands_multi, 123, 94),
        ("shared_cand_prefix", &k_7, &cands_shared, 10, 3),
    ];

    let d64_bytes = random_file_dims(Store::Int8, 2, 4, 64, 40, 120);
    let m = TinyLm::parse(&d64_bytes).unwrap();
    for &(case_name, k, owned_cands, want_nodes, want_logits) in &cases {
        let cands: Vec<&str> = owned_cands.iter().map(String::as_str).collect();
        let naive_rows: usize = cands.iter().map(|c| m.sequence(k, c).unwrap().0.len() - 1).sum();
        assert!(want_nodes < naive_rows, "case={case_name}: expected tree merging");
        let items: Vec<(&str, &str)> = cands.iter().map(|&c| (k, c)).collect();
        let want = m.ll_many_with(Backend::Plain, &items).unwrap();
        let (got, st) = with_trace(|| m.rerank_ll_with(Backend::Plain, &cands, k).unwrap());
        assert_eq!(bits(&got), bits(&want), "case={case_name} bit mismatch");
        assert_eq!(st.path, "prefix_tree", "case={case_name} path");
        assert_eq!(st.prefix_rows, want_nodes, "case={case_name} merged node count");
        assert_eq!(st.logits_rows, want_logits, "case={case_name} scored logits rows");
    }
}

#[test]
fn rerank_reuses_only_matching_live_prefixes_across_stretches() {
    use crate::tinylm::RerankPending;
    use std::sync::Arc;

    let m = Arc::new(TinyLm::parse(&random_file_dims(Store::Int8, 2, 4, 64, 16, 120)).unwrap());
    let first = ["一丁丂", "七丁丂"];
    let edited = ["七丁丄", "一丂丄"];
    let run = |epoch, cands: &[&str], key: &str| {
        let expected = m.rerank_ll_with(Backend::Plain, cands, key).unwrap();
        let context = RerankContext { epoch, ..Default::default() };
        let (got, stats) = with_trace(|| m.rerank_ll_at(cands, key, context).unwrap().unwrap());
        assert_eq!(bits(&got), bits(&expected));
        (stats.cached_prefix_hit_rows, stats.prefix_rows)
    };
    let pending = RerankPending::new(&m);
    let a = Some(pending.epoch());
    assert_eq!(run(a, &first, "丅"), (0, 6));
    assert_eq!(run(a, &first, "丆"), (1, 5));
    assert_eq!(run(a, &edited, "丅"), (5, 1));
    assert_eq!(run(a, &first, "丅"), (6, 0));
    assert_eq!(run(a, &first, "丆"), (6, 0));
    assert_eq!(run(a, &edited, "丆"), (5, 1));
    assert_eq!(run(a, &first, "丅"), (6, 0));
    for _ in 0..4 {
        assert_eq!(run(a, &edited, "丆"), (6, 0));
    }
    assert_eq!(run(a, &first, "丅"), (1, 5));
    let context = RerankContext { epoch: a, ..Default::default() };
    let live = Arc::new(std::sync::atomic::AtomicU64::new(1));
    let cancelled = crate::tinylm::cancel::scope(live.clone(), 1, || {
        m.score_tree(Backend::Plain, &edited, "丁", context, || live.store(2, std::sync::atomic::Ordering::Release))
    });
    assert_eq!(cancelled, Err(TinyLmError::Cancelled));
    assert_eq!(run(a, &first, "丅"), (6, 0));
    m.score_tree(Backend::Plain, &edited, "丆", context, || m.forget_pred_prefix()).unwrap();
    assert_eq!(run(a, &edited, "丆"), (0, 6));
    let new = RerankPending::new(&m);
    assert_eq!(run(Some(new.epoch()), &edited, "丆"), (0, 6));
    assert_eq!(run(Some(new.epoch()), &edited, "丆"), (6, 0));
    m.trim_memory();
    assert_eq!(run(Some(new.epoch()), &edited, "丆"), (0, 6));
}

#[test]
fn rerank_long_stretches_share_warmed_context_across_edits() {
    let model = TinyLm::parse(&random_file_v6(Store::Int8, 1, 2, 16, 64, 120, 62, 4)).unwrap();
    let text: String = (0..64).map(|i| char::from_u32(0x4e00 + i).unwrap()).collect();
    let left = model.key_for(&text);
    let key = model.key_for_len(&left, 2);
    assert_eq!(key, left.chars().skip(16).collect::<String>());
    assert_eq!(key, model.key_for_len(&left, 17));
    assert_eq!(model.key_for_len(&left, 18), left.chars().skip(32).collect::<String>());
    let second = model.key_for_len(&format!("{left}甲乙"), 2);
    assert_eq!(second, format!("{key}甲乙"));
    let epoch = model.pred_epoch();
    model.warm_rerank(&key, epoch).unwrap();
    let run = |before: &str, words: &[&str]| {
        let expected = model.rerank_ll_with(Backend::Plain, words, before).unwrap();
        let context = RerankContext { epoch: Some(model.pred_epoch()), ..Default::default() };
        let (actual, stats) = with_trace(|| model.rerank_ll_at(words, before, context).unwrap().unwrap());
        assert_eq!(bits(&actual), bits(&expected));
        (stats.cached_prefix_hit_rows, stats.prefix_rows)
    };
    let words = ["一丁", "七丂"];
    assert_eq!(run(&key, &words), (47, 2));
    assert_eq!(run(&second, &words), (47, 4));
    assert_eq!(run(&key, &["一", "七"]), (47, 0));
    assert_eq!(run(&second, &["一丁", "丄丂"]), (50, 1));
    assert_eq!(run(&key, &words), (49, 0));
    let segment = |i, text: &str| {
        let context = RerankContext { epoch: Some(model.pred_epoch()), stretch: Some((i, 6)), omit_eos: false };
        let (got, trace) = with_trace(|| model.rerank_ll_at(&words, text, context).unwrap().unwrap());
        let want = model.rerank_ll_with(Backend::Plain, &words, text).unwrap();
        assert_eq!(bits(&got), bits(&want));
        trace.path
    };
    for i in 0..6 {
        assert_eq!(segment(i, &format!("{key}{i}")), "prefix_tree");
    }
    assert_eq!(segment(0, &format!("{key}0")), "stretch_scores");
    assert_eq!(segment(0, &format!("{key}一")), "prefix_tree");
    model.forget_pred_prefix();
    model.warm_rerank(&key, epoch).unwrap();
    assert_eq!(run(&key, &words), (0, 49));
    assert_eq!(segment(0, &format!("{key}一")), "prefix_tree");
}

/// One-character candidates share one scored logits row at the end of their prefix, and nine
/// two-character candidates with an empty key share the single `[BOS]` root; both match
/// `ll_many_with` bit-for-bit.
#[test]
fn one_character_and_nine_empty_key_candidates_match_bit_for_bit() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };
    let k = word(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    let ones: Vec<String> = (20..24u32).map(|i| word(&[i])).collect();
    let nine: Vec<String> = (0..9u32).map(|i| word(&[30 + i, 31 + i])).collect();
    let check = |label: &str, bytes: &[u8], be: Backend| {
        let m = TinyLm::parse(bytes).unwrap();
        let cands: Vec<&str> = ones.iter().map(String::as_str).collect();
        let (got, st_ones) = with_trace(|| m.rerank_ll_with(be, &cands, &k).unwrap());
        let items: Vec<(&str, &str)> = cands.iter().map(|&c| (k.as_str(), c)).collect();
        let want = TinyLm::parse(bytes).unwrap().ll_many_with(be, &items).unwrap();
        assert_eq!(bits(&got), bits(&want), "{label}: one-character candidates mismatch");
        assert_eq!((st_ones.path, st_ones.prefix_rows, st_ones.logits_rows), ("prefix_tree", 13, 1), "{label}: ones");

        let cands: Vec<&str> = nine.iter().map(String::as_str).collect();
        let (got, st_nine) = with_trace(|| m.rerank_ll_with(be, &cands, "").unwrap());
        let items: Vec<(&str, &str)> = cands.iter().map(|&c| ("", c)).collect();
        let want = TinyLm::parse(bytes).unwrap().ll_many_with(be, &items).unwrap();
        assert_eq!(bits(&got), bits(&want), "{label}: nine candidates mismatch");
        assert_eq!((st_nine.path, st_nine.prefix_rows, st_nine.logits_rows), ("prefix_tree", 10, 10), "{label}: nine");
    };
    let bytes_d64 = random_file_dims(Store::Int8, 2, 4, 64, 16, 120);
    check("d64/plain", &bytes_d64, Backend::Plain);
    check("d64/default", &bytes_d64, Backend::DEFAULT);
}

#[test]
fn sjtl0007_scores_eos_only_for_closed_reranks() {
    use crate::tinylm::{Learning, RerankPending};
    use std::sync::Arc;

    let mut bytes = random_file_v6(Store::Int8, 1, 2, 16, 10, 40, 8, 2);
    let v6 = TinyLm::parse(&bytes).unwrap();
    bytes[..8].copy_from_slice(b"SJTL0007");
    bytes[8..12].copy_from_slice(&7u32.to_le_bytes());
    assert!(matches!(TinyLm::parse(&bytes), Err(TinyLmError::Format)));
    bytes[248..252].copy_from_slice(&3u32.to_le_bytes());
    let last_char = 256 + 4 * (40 - 5);
    bytes.drain(last_char..last_char + 4);
    let m = Arc::new(TinyLm::parse(&bytes).unwrap());
    assert_eq!(m.sequence("一\0", "丁").unwrap(), (vec![BOS, 3, 38, 4, 39], 3));
    assert_eq!(m.sequence("", "").unwrap(), (vec![BOS], 1));
    let before = "一".repeat(8);
    assert_eq!(m.key_for_len(&before, 2).chars().count(), 6);
    assert_eq!(m.key_for_pred(&before, 2).chars().count(), 7);
    assert_eq!(m.key_for_pred_chain(&before, 2).chars().count(), 7);

    let words = ["丁", "丂"];
    let items = [("一", "丁"), ("一", "丂")];
    let closed = m.ll_many(&items).unwrap();
    let open = v6.ll_many(&items).unwrap();
    assert!(closed.iter().zip(&open).all(|(a, b)| a < b));
    assert_eq!(m.ll_pred(&words, "一").unwrap().unwrap(), open);
    let pending = RerankPending::new(&m);
    let run = |cands: &[&str], omit_eos| {
        let context = RerankContext { epoch: Some(pending.epoch()), stretch: Some((0, 2)), omit_eos };
        m.rerank_inner(&[0.0, 0.0], cands, "一", (1.0, 1.0, 0.0), &[], &Learning::default(), &[], true, context)
    };
    for (omit_eos, expected) in [(true, &open), (false, &closed), (true, &open)] {
        assert_eq!(&run(&words, omit_eos).unwrap().1.unwrap(), expected);
    }
    let long = "丁".repeat(9);
    assert_eq!(run(&[&long, "丂"], true), Err(TinyLmError::TooLong));
    assert_eq!(m.sequence("", &long), Err(TinyLmError::TooLong));
    assert_eq!(m.ll_pred(&[&long], "").unwrap().unwrap(), v6.ll_many(&[("", &long)]).unwrap());
}

/// docs/spec/prediction.md §3.3 step 8: `key_for_pred` keeps a text of `PRED_KEY_MAX` characters or fewer whole and cuts a longer one's front by the
/// fewest whole `PRED_KEY_STEP`s that bring it to `PRED_KEY_MAX` or fewer, then applies the prediction-chain key policy.
#[test]
fn key_for_pred_cuts_the_front_by_whole_steps() {
    let m = TinyLm::parse(&random_file_v6(Store::Int8, 1, 2, 16, 64, 120, 62, 4)).unwrap();
    let text: String = (0..80u32).map(|i| char::from_u32(0x4e00 + i).unwrap()).collect();
    let head = |n: usize| text.chars().take(n).collect::<String>();
    for (len, cut) in [(10, 0), (55, 0), (56, 16), (71, 16), (72, 32), (80, 32)] {
        let before = head(len);
        let kept: String = before.chars().skip(cut).collect();
        assert!(kept.chars().count() <= PRED_KEY_MAX, "{len}");
        for n in [1, 2, 4, 9] {
            assert_eq!(m.key_for_pred(&before, n), m.key_for_pred_chain(&kept, n), "len {len} n {n}");
        }
    }
    // While the text grows from 56 to 71 characters, the key keeps its first character (the row's kept prefix stays a prefix of the next key).
    let first = |len: usize| m.key_for_pred(&head(len), 2).chars().next();
    assert!((56..=71).all(|len| first(len) == first(56)));
    assert_ne!(first(72), first(71));
}

/// docs/spec/prediction.md §3.3 step 8: the row's prefix cache. Calls whose keys grow, repeat, shrink, jump ahead and change give, bit for bit,
/// the LLs of a fresh scratch, computing only the rows the cache lacks; `trim_memory` drops the cache with the scratch.
#[test]
fn ll_pred_reuses_the_kept_prefix_bit_for_bit() {
    let m = TinyLm::parse(shipped_bytes()).unwrap();
    let fresh = TinyLm::parse(shipped_bytes()).unwrap();
    let text = "今天下午我們一起去公園散步然後再去吃晚餐好不好";
    let key = |n: usize| m.key_for_pred(&text.chars().take(n).collect::<String>(), 2);
    let cands = ["天氣", "我們", "一起", "公園", "晚餐"];
    let keys = [key(5), key(6), key(6), key(4), key(12), key(9), key(14), "完全不同的前文".to_string()];
    for (i, k) in keys.iter().enumerate() {
        let got = m.ll_pred(&cands, k).unwrap().unwrap();
        let new_rows = prefix_kv_counter::PRED_NEW_ROWS.with(|c| c.get());
        fresh.trim_memory();
        let want = fresh.ll_pred(&cands, k).unwrap().unwrap();
        assert_eq!(bits(&got), bits(&want), "call {i}: the kept prefix gives the fresh scratch's LLs");
        assert!(m.pred_kept_len() > 0, "call {i}: the call keeps its prefix");
        // Call 1 adds one character to call 0's key, call 2 repeats it and call 3 is a prefix of it: 1, 0 and 0 rows computed.
        match i {
            1 => assert_eq!(new_rows, 1, "call 1 computes only the new character's row"),
            2 | 3 => assert_eq!(new_rows, 0, "call {i}: the whole prefix is kept"),
            7 => assert!(new_rows > 1, "call 7: a different text computes its rows"),
            _ => {}
        }
    }
    m.trim_memory();
    assert!(
        !m.has_pred_scratch() && m.pred_kept_len() == 0,
        "trim_memory drops the kept prefix with the row's scratch"
    );
}

/// `ll_pred_at`: a stale call is `None` whatever its candidates are (empty or too long ones too), and a set larger than `PREDICT_MAX` is scored in
/// chunks: each candidate's LL in its order, with the working memory of one chunk.
#[test]
fn ll_pred_at_checks_the_epoch_first_and_scores_a_large_set_in_chunks() {
    let m = TinyLm::parse(shipped_bytes()).unwrap();
    let key = m.key_for_pred("今天下午我們一起去公園", 2);
    let long = "我".repeat(m.ctx);
    let planned = m.pred_epoch();
    m.forget_pred_prefix();
    for c in ["", long.as_str(), "天氣"] {
        assert!(m.ll_pred_at(&[c], &key, planned).is_none(), "stale, {} characters", c.chars().count());
    }
    assert_eq!(m.ll_pred(&[""], &key).unwrap().unwrap(), [0.0]);
    assert!(matches!(m.ll_pred(&[long.as_str()], &key), Some(Err(TinyLmError::TooLong))));

    let max = crate::predict::PREDICT_MAX;
    let (a, b): (Vec<char>, Vec<char>) = ("天我公晚你大".chars().collect(), "氣們園餐好家".chars().collect());
    let mut cands: Vec<String> = a.iter().flat_map(|x| b.iter().map(move |y| format!("{x}{y}"))).collect();
    cands[max..2 * max].fill(String::new()); // a chunk of empty candidates only
    let cands: Vec<&str> = cands.iter().map(String::as_str).collect();
    assert!(cands.len() > 3 * max, "premise");
    let big = || m.pred_scratch.lock().unwrap().as_ref().unwrap().big.len;
    m.trim_memory();
    m.ll_pred(&cands[..max], &key).unwrap().unwrap();
    let one = big();
    m.trim_memory();
    let all = m.ll_pred(&cands, &key).unwrap().unwrap();
    assert_eq!(big(), one, "the working memory of one chunk");
    assert_eq!(all.len(), cands.len());
    for (c, ll) in cands.iter().zip(&all) {
        assert_eq!(bits(&m.ll_pred(&[*c], &key).unwrap().unwrap()), bits(&[*ll]), "{c}");
    }
}

#[test]
fn cancel_between_passes_aborts_before_pass2_and_pass3() {
    use crate::tinylm::cancel;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let word = |ids: &[u32]| -> String { ids.iter().map(|&i| ch(i)).collect() };
    let m = TinyLm::parse(&random_file_dims(Store::Int8, 2, 2, 16, 40, 80)).unwrap();
    // 8-token prefix × 5 candidates -> 32 saved prefix rows (enters shared_prefix_ll Pass 1/2/3).
    let k7 = word(&[0, 1, 2, 3, 4, 5, 6]);
    let owned: Vec<String> = (40..45).map(|i| word(&[i, i + 10])).collect();
    let cands: Vec<&str> = owned.iter().map(String::as_str).collect();

    let live = Arc::new(AtomicU64::new(7));
    let live_hook = Arc::clone(&live);
    let (res, st) = with_trace(|| {
        cancel::scope(Arc::clone(&live), 7, || {
            m.rerank_ll_with_hook(Backend::Plain, &cands, &k7, || {
                live_hook.store(8, Ordering::Release);
            })
        })
    });

    assert_eq!(res, Err(TinyLmError::Cancelled));
    assert_eq!(st.path, "prefix_tree");
    assert_eq!(st.pass3_logits_us, 0, "Pass 3 must not run after cancellation between passes");
    assert_eq!(st.logits_rows, 0, "logits must not be computed after cancellation");

    // Subsequent uncancelled run on the same model and scratch matches baseline bit-for-bit.
    let items: Vec<(&str, &str)> = cands.iter().map(|&c| (k7.as_str(), c)).collect();
    let want = m.ll_many_with(Backend::Plain, &items).unwrap();
    let got =
        cancel::scope(Arc::new(AtomicU64::new(9)), 9, || m.rerank_ll_with_hook(Backend::Plain, &cands, &k7, || {}))
            .unwrap();
    assert_eq!(bits(&got), bits(&want));

    let wide = TinyLm::parse(&random_file_dims(Store::Int8, 1, 2, 128, 40, 80)).unwrap();
    let long: Vec<String> = (0..8).map(|i| word(&(i..i + 19).collect::<Vec<_>>())).collect();
    let candidates: Vec<_> = long.iter().map(String::as_str).collect();
    for prefix in ["", &k7] {
        let score = || wide.rerank_ll_with(Backend::Plain, &candidates, prefix).unwrap();
        let expected = score();
        let live = cancel::scope(Arc::new(AtomicU64::new(1)), 1, score);
        assert_eq!(bits(&live), bits(&expected));
    }
}

#[test]
fn prefix_tree_edge_cases_match_ll_many_bit_for_bit() {
    let ch = |i: u32| char::from_u32(0x4e00 + i).unwrap();
    let m = TinyLm::parse(&random_file_v6(Store::Int8, 2, 4, 64, 64, 120, 62, 4)).unwrap();

    // Repeated char truncation: 80x char0 context with 1..=7 char0 candidates creates overlapping
    // truncated prefixes whose scored nodes are encountered in decreasing depth order across candidates.
    let rep_char = ch(0);
    let rep_k: String = std::iter::repeat_n(rep_char, 80).collect();
    let rep_cands_owned: Vec<String> = (1..=7).map(|n| std::iter::repeat_n(rep_char, n).collect()).collect();
    let rep_cands: Vec<&str> = rep_cands_owned.iter().map(String::as_str).collect();
    let rep_items: Vec<(&str, &str)> = rep_cands.iter().map(|&c| (rep_k.as_str(), c)).collect();
    assert_eq!(
        bits(&m.rerank_ll_with(Backend::Plain, &rep_cands, &rep_k).unwrap()),
        bits(&m.ll_many_with(Backend::Plain, &rep_items).unwrap()),
        "repeated-char truncation summation order mismatch"
    );

    // Mixed edge cases: empty, duplicates, shared candidate prefixes, unknown chars, SEP_CHAR in key.
    let sep_k = format!("{}{}{}{}", ch(1), ch(2), SEP_CHAR, ch(3));
    let unk = '\u{9fff}';
    let shared_a = format!("{}{}{}", ch(10), ch(11), ch(12));
    let shared_b = format!("{}{}{}", ch(10), ch(11), ch(13));
    let shared_short = format!("{}{}", ch(10), ch(11));
    let with_unk = format!("{}{unk}{}", ch(10), ch(14));
    let edge_cands =
        ["", shared_a.as_str(), shared_b.as_str(), shared_a.as_str(), shared_short.as_str(), with_unk.as_str(), ""];
    let edge_items: Vec<(&str, &str)> = edge_cands.iter().map(|&c| (sep_k.as_str(), c)).collect();
    assert_eq!(
        bits(&m.rerank_ll_with(Backend::Plain, &edge_cands, &sep_k).unwrap()),
        bits(&m.ll_many_with(Backend::Plain, &edge_items).unwrap()),
        "edge cases mismatch"
    );

    let too_long: String = std::iter::repeat_n(ch(1), m.ctx()).collect();
    assert_eq!(
        m.rerank_ll_with(Backend::Plain, &[shared_a.as_str(), too_long.as_str()], &sep_k),
        Err(TinyLmError::TooLong)
    );
}
