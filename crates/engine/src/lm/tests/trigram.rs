use super::fixtures::{lm_bytes, tiny, tiny_tri};
use crate::lm::test_tri as tri_bytes;
use crate::lm::*;
use crate::storage::sha256::sha256;

/// docs/spec/decoder.md §3.4, acceptance 2: the four situations by hand (kept entry, stored context without the entry,
/// context not stored, u unknown), for a word and for the closing term. Without the back-off term `back3 * P2` the first two fail.
#[test]
fn trigram_terms_follow_the_formula() {
    let model = tiny();
    let mut lm = Lm::parse(&model).unwrap();
    lm.add_tri_for(Profile::Formal, tiny_tri(&model)).unwrap();
    let cfg = Scoring { lam: 0.5, profile: Some(Profile::Formal) };
    let (lp, d) = (-1.0, 0.75);
    let pb = pow10(lp);
    // kept entry: (<s>, <s>) -> a
    let back3 = 1.0 - ((3.0 - d) + (1.0 - d)) / 6.0;
    assert_eq!(
        lm.word3(cfg, Some("<s>"), "<s>", "a", lp),
        word_term(0.5, (3.0 - d) / 6.0 + back3 * lm.prob("<s>", "a", pb), lp)
    );
    // the context is stored, the entry is not: (<s>, a) -> a
    let back3 = 1.0 - (2.0 - d) / 4.0;
    assert_eq!(lm.word3(cfg, Some("<s>"), "a", "a", lp), word_term(0.5, back3 * lm.prob("a", "a", pb), lp));
    // the context is not stored: (b, a) -> a, and u unknown: (?, <s>) -> a; both are the bigram term, bit for bit
    assert_eq!(lm.word3(cfg, Some("b"), "a", "a", lp), lm.word(0.5, "a", "a", lp));
    assert_eq!(lm.word3(cfg, None, "<s>", "a", lp), lm.word(0.5, "<s>", "a", lp));
    assert_eq!(
        lm.word3(cfg, Some("zzz"), "<s>", "a", lp),
        lm.word(0.5, "<s>", "a", lp),
        "a word outside the vocabulary is unknown too"
    );
    // the closing term: (a, b) -> </s> is kept, (<s>, a) -> </s> is not
    let back3 = 1.0 - (1.0 - d) / 2.0;
    assert_eq!(lm.eos3(cfg, Some("a"), "b"), 0.5 * ((1.0 - d) / 2.0 + back3 * lm.prob("b", "</s>", lm.p_eos)).log10());
    let back3 = 1.0 - (2.0 - d) / 4.0;
    assert_eq!(lm.eos3(cfg, Some("<s>"), "a"), 0.5 * (back3 * lm.prob("a", "</s>", lm.p_eos)).log10());
    assert_eq!(lm.eos3(cfg, None, "b"), lm.eos(0.5, "b"));
    // a model without the table, or a bare lambda, is the bigram
    let off = Lm::parse(&model).unwrap();
    assert_eq!(off.word3(cfg, Some("<s>"), "<s>", "a", lp), lm.word(0.5, "<s>", "a", lp));
    assert_eq!(lm.word3(Scoring::from(0.5), Some("<s>"), "<s>", "a", lp), lm.word(0.5, "<s>", "a", lp));
    assert_eq!(lm.eos3(Scoring::from(0.5), Some("a"), "b"), lm.eos(0.5, "b"));
}

/// Slice A2 (e), the floor: P3 = max(formula, 0.5 * P2). (<s>, <s>) keeps a 6 of 6, so back3 = 1 - (6 - 0.75) / 6 = 0.125: a word the context did not
/// keep (b, and the closing term </s>) would get 0.125 * P2, and the floor lifts it to 0.5 * P2 (active); the kept word a gets 0.875 + 0.125 * P2, far above
/// the floor (inactive, the formula is unchanged). The cases above (back3 0.58 to 0.88) are floor-inactive too. The literal 0.5 is on purpose (a changed
/// constant must fail here).
#[test]
fn trigram_floor_lifts_only_what_falls_below_it() {
    let model = tiny();
    let mut lm = Lm::parse(&model).unwrap();
    lm.add_tri_for(Profile::Formal, tri_bytes(&model, 0.75, &[((0, 0), 6, &[(2, 6)])])).unwrap();
    let cfg = Scoring { lam: 0.5, profile: Some(Profile::Formal) };
    let (lp, d) = (-1.0, 0.75);
    let pb = pow10(lp);
    let back3 = 1.0 - (6.0 - d) / 6.0;
    // inactive: the kept word
    let formula = (6.0 - d) / 6.0 + back3 * lm.prob("<s>", "a", pb);
    assert!(formula > 0.5 * lm.prob("<s>", "a", pb), "premise: the floor is below the formula");
    assert_eq!(lm.word3(cfg, Some("<s>"), "<s>", "a", lp), word_term(0.5, formula, lp));
    // active: a word the context did not keep, and the closing term
    let below = back3 * lm.prob("<s>", "b", pb);
    assert!(below < 0.5 * lm.prob("<s>", "b", pb), "premise: the formula is below the floor");
    assert_eq!(lm.word3(cfg, Some("<s>"), "<s>", "b", lp), word_term(0.5, 0.5 * lm.prob("<s>", "b", pb), lp));
    assert_eq!(lm.eos3(cfg, Some("<s>"), "<s>"), 0.5 * (0.5 * lm.prob("<s>", "</s>", lm.p_eos)).log10());
    // context not stored: the bigram, bit for bit (no floor)
    assert_eq!(lm.word3(cfg, Some("a"), "<s>", "b", lp), lm.word(0.5, "<s>", "b", lp));
}

/// The setting each profile scores with: the profile's λ and the profile itself (which picks the Kneser-Ney β and the table), and its own
/// table when it has one (formal `trigram.sjt3`, chat `trigram-chat.sjt3`). One profile's table never switches the other on.
#[test]
fn scoring_follows_the_profile() {
    let model = tiny();
    let mut lm = Lm::parse(&model).unwrap();
    let sc = |lam, p| Scoring { lam, profile: Some(p) };
    let on = |lm: &Lm, p| lm.uses_tri(lm.scoring(p));
    assert_eq!(lm.scoring(Profile::Formal), sc(LAMBDA_FORMAL, Profile::Formal));
    assert_eq!(lm.scoring(Profile::Chat), sc(LAMBDA_CHAT, Profile::Chat));
    assert!(!on(&lm, Profile::Formal) && !on(&lm, Profile::Chat), "no table");
    lm.add_tri_for(Profile::Formal, tiny_tri(&model)).unwrap();
    assert!(on(&lm, Profile::Formal) && !on(&lm, Profile::Chat), "the formal table does not switch chat on");
    lm.add_tri_for(Profile::Chat, tiny_tri(&model)).unwrap();
    assert!(on(&lm, Profile::Formal) && on(&lm, Profile::Chat));
    let mut chat_only = Lm::parse(&model).unwrap();
    chat_only.add_tri_for(Profile::Chat, tiny_tri(&model)).unwrap();
    assert!(
        !on(&chat_only, Profile::Formal) && on(&chat_only, Profile::Chat),
        "the chat table does not switch formal on"
    );
    assert!(
        lm.tri_tag(Profile::Formal).unwrap().starts_with("+tri:") && lm.tri_tag(Profile::Formal).unwrap().len() == 13
    );
    assert_eq!(chat_only.tri_tag(Profile::Formal), None);
    assert_eq!(
        Scoring::from(0.5),
        Scoring { lam: 0.5, profile: None },
        "a bare lambda: the bigram with the side file as loaded"
    );
    assert!(!lm.uses_tri(Scoring::from(0.5)), "a bare lambda has no table");
}

/// Each profile scores with its own table: chat with a table that keeps (<s>,<s>) -> a and formal with one that keeps (<s>,<s>) -> b get
/// different word terms for the same words, and each equals the model that has only that table. A swapped lookup fails all three.
#[test]
fn each_profile_scores_with_its_own_table() {
    let model = tiny();
    let (chat_t, formal_t) =
        (tri_bytes(&model, 0.75, &[((0, 0), 6, &[(2, 6)])]), tri_bytes(&model, 0.75, &[((0, 0), 6, &[(3, 6)])]));
    let mut both = Lm::parse(&model).unwrap();
    both.add_tri_for(Profile::Chat, chat_t.clone()).unwrap();
    both.add_tri_for(Profile::Formal, formal_t.clone()).unwrap();
    let (mut chat_only, mut formal_only) = (Lm::parse(&model).unwrap(), Lm::parse(&model).unwrap());
    chat_only.add_tri_for(Profile::Chat, chat_t).unwrap();
    formal_only.add_tri_for(Profile::Formal, formal_t).unwrap();
    let (c, f) = (both.scoring(Profile::Chat), both.scoring(Profile::Formal));
    let term = |lm: &Lm, cfg, w| lm.word3(cfg, Some("<s>"), "<s>", w, -1.0).to_bits();
    for w in ["a", "b"] {
        assert_eq!(term(&both, c, w), term(&chat_only, chat_only.scoring(Profile::Chat), w), "chat {w}");
        assert_eq!(term(&both, f, w), term(&formal_only, formal_only.scoring(Profile::Formal), w), "formal {w}");
    }
    assert_ne!(
        term(&both, c, "a"),
        term(&both, Scoring { lam: LAMBDA_CHAT, ..f }, "a"),
        "the two tables score a differently"
    );
    assert_ne!(term(&both, c, "b"), term(&both, Scoring { lam: LAMBDA_CHAT, ..f }, "b"));
}

/// A table that is not exactly what the format and the model allow is `TriTable`, never read.
#[test]
fn bad_trigram_tables_are_refused() {
    let model = tiny();
    let good = tiny_tri(&model);
    assert!(Lm::parse(&model).unwrap().add_tri_for(Profile::Formal, good.clone()).is_ok());
    let patch = |at: usize, with: &[u8]| {
        let mut b = good.clone();
        b[at..at + with.len()].copy_from_slice(with);
        b
    };
    // Layout: head 60, key u64[3] at 60, total u64[3] at 84, off u32[4] at 108, next u32[4] at 124, count u32[4] at 140.
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("magic", patch(7, b"2")),
        ("V", patch(8, &5u32.to_le_bytes())),
        ("model hash", patch(20, &[0xAB])),
        ("D above 1", patch(12, &1.5f64.to_le_bytes())),
        ("D negative", patch(12, &(-0.1f64).to_le_bytes())),
        ("D NaN", patch(12, &f64::NAN.to_le_bytes())),
        ("D 0.5", patch(12, &0.5f64.to_le_bytes())),
        ("D 0.76", patch(12, &0.76f64.to_le_bytes())),
        ("short", good[..good.len() - 4].to_vec()),
        ("trailing byte", [good.as_slice(), &[0]].concat()),
        ("header only", good[..60].to_vec()),
        ("empty", vec![]),
        ("keys not ascending", patch(60, &9u64.to_le_bytes())),
        ("key out of range", patch(76, &16u64.to_le_bytes())),
        ("zero total", patch(84, &0u64.to_le_bytes())),
        ("counts above the total", patch(84, &3u64.to_le_bytes())), // context 0 keeps 3 + 1
        ("first offset", patch(108, &1u32.to_le_bytes())),
        ("last offset", patch(120, &3u32.to_le_bytes())),
        ("offsets decrease", patch(112, &4u32.to_le_bytes())),
        ("next id out of range", patch(124, &4u32.to_le_bytes())),
        ("next ids not ascending", patch(124, &3u32.to_le_bytes())),
    ];
    for (name, b) in cases {
        assert_eq!(Lm::parse(&model).unwrap().add_tri_for(Profile::Formal, b).err(), Some(LmError::TriTable), "{name}");
    }
    // Another model with the same V.
    let mut other = model.clone();
    other[20] ^= 1;
    assert_eq!(Lm::parse(&other).unwrap().add_tri_for(Profile::Formal, good).err(), Some(LmError::TriTable));
}

/// docs/spec/decoder.md §3.5: `load_opts` maps `trigram.sjt3` (the source kind is checked, not only the result), the mapped
/// table scores exactly like the same bytes in memory, and a file that is empty, cut short or has a bad magic is `TriTable` through the mapping.
#[test]
fn load_opts_maps_the_trigram_table() {
    let dir = std::env::temp_dir().join(format!("shanjie-lm-mmap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (m, t) = (dir.join("tiny.sjlm"), dir.join("trigram.sjt3"));
    let model = tiny();
    let good = tiny_tri(&model);
    std::fs::write(&m, &model).unwrap();
    let _ = std::fs::remove_file(&t);
    assert_eq!(
        Lm::load_opts(&m, false, true, &[Profile::Formal]).unwrap().tri_is_mapped(Profile::Formal),
        None,
        "no file: no table"
    );
    std::fs::write(&t, &good).unwrap();
    let mapped = Lm::load_opts(&m, false, true, &[Profile::Formal]).unwrap();
    assert_eq!(mapped.tri_is_mapped(Profile::Formal), Some(true), "load_opts must map the table, not read it");
    assert_eq!(Lm::load_opts(&m, false, true, &[]).unwrap().tri_is_mapped(Profile::Formal), None, "--no-tri: not read");
    assert_eq!(
        Lm::load_opts(&m, false, true, &[Profile::Chat]).unwrap().tri_is_mapped(Profile::Formal),
        None,
        "only the named profile's file is read"
    );
    let tc = dir.join("trigram-chat.sjt3");
    std::fs::write(&tc, &good).unwrap();
    let chat = Lm::load_opts(&m, false, true, &[Profile::Chat]).unwrap();
    assert_eq!(
        (chat.tri_is_mapped(Profile::Chat), chat.tri_is_mapped(Profile::Formal)),
        (Some(true), None),
        "chat maps trigram-chat.sjt3 only"
    );
    drop(chat);
    std::fs::remove_file(&tc).unwrap();
    let mut mem = Lm::parse(&model).unwrap();
    mem.add_tri_for(Profile::Formal, good.clone()).unwrap();
    assert_eq!(mem.tri_is_mapped(Profile::Formal), Some(false));
    assert_eq!(mapped.tri_tag(Profile::Formal), mem.tri_tag(Profile::Formal));
    let cfg = Scoring { lam: 0.5, profile: Some(Profile::Formal) };
    for u in [None, Some("<s>"), Some("a"), Some("b")] {
        for v in ["<s>", "a", "b"] {
            for w in ["a", "b", "<s>"] {
                assert_eq!(
                    mapped.word3(cfg, u, v, w, -1.0).to_bits(),
                    mem.word3(cfg, u, v, w, -1.0).to_bits(),
                    "{u:?} {v} {w}"
                );
            }
            assert_eq!(mapped.eos3(cfg, u, v).to_bits(), mem.eos3(cfg, u, v).to_bits(), "eos {u:?} {v}");
        }
    }
    drop(mapped); // the loop below rewrites the file in place: nothing may still map it
    let mut bad_magic = good.clone();
    bad_magic[7] = b'2';
    for (name, bytes) in [("empty", vec![]), ("truncated", good[..good.len() - 4].to_vec()), ("bad magic", bad_magic)] {
        std::fs::write(&t, &bytes).unwrap();
        assert_eq!(Lm::load_opts(&m, false, true, &[Profile::Formal]).err(), Some(LmError::TriTable), "{name}");
    }
    std::fs::remove_file(&t).unwrap();
    std::fs::create_dir(&t).unwrap();
    assert_eq!(Lm::load_opts(&m, false, true, &[Profile::Formal]).err(), Some(LmError::TriTable), "directory");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Build a synthetic valid bigram model with `v` vocabulary words (`<s>`, `</s>`, `w000002..`) for SJT30002 edge tests.
fn synth_lm_with_v(v: usize) -> Vec<u8> {
    let mut owned: Vec<String> = Vec::with_capacity(v);
    owned.push("<s>".to_string());
    owned.push("</s>".to_string());
    for i in 2..v {
        owned.push(format!("w{i:06}"));
    }
    let words: Vec<&str> = owned.iter().map(String::as_str).collect();
    let mut uni = vec![1u64; v];
    uni[0] = 0;
    uni[1] = 0;
    lm_bytes(&words, &uni, &[])
}

/// TRIGRAM-SLIM-2A: SJT30002 edge cases (`C==0`, `deg==0`, `count==0`, sparse & dense u, `total > u32::MAX`,
/// `deg >= 255`, `count >= 255`, `deg >= 16` pre-stored `hi_back`, multi-block `blk_starts`) match SJT30001 bit-for-bit.
#[test]
fn sjt30002_edge_cases_and_parity_with_v1() {
    let v = 300usize;
    let model = synth_lm_with_v(v);
    let sha = sha256(&model);

    // 1. C == 0 (both sparse and dense u)
    for dense in [false, true] {
        let v2 = crate::trigram::encode_v2_test(v as u32, 0.75, sha, &[], Some(dense));
        let mut lm = Lm::parse(&model).unwrap();
        lm.add_tri_for(Profile::Formal, v2).unwrap();
        assert_eq!(lm.tri_of_profile(Profile::Formal).unwrap().format_version(), 2);
        let cfg = lm.scoring(Profile::Formal);
        assert_eq!(
            lm.word3(cfg, Some("<s>"), "w000002", "w000003", -1.0),
            lm.word3(Scoring { lam: cfg.lam, profile: None }, Some("<s>"), "w000002", "w000003", -1.0)
        );
    }

    // 2. Rich edge-case table: > 64 contexts (spans 2 blocks), deg == 0, count == 0, deg == 16 (hi_back),
    // deg == 260 (deg overflow + hi_back), total > u32::MAX (64-bit tot_ov_val), count == 300 (cnt overflow).
    let big_tot: u64 = (1u64 << 33) + 12345;
    let deg16_entries: Vec<(u32, u32)> = (2..18)
        .map(|w| {
            (
                w,
                if w == 2 {
                    0
                } else if w == 3 {
                    300
                } else {
                    5
                },
            )
        })
        .collect();
    let deg260_entries: Vec<(u32, u32)> = (2..262).map(|w| (w, if w == 2 { 500 } else { 2 })).collect();
    let mut owned_rows: Vec<((u32, u32), u64, Vec<(u32, u32)>)> = vec![
        ((0, 0), 10, vec![]),                              // deg == 0
        ((0, 1), big_tot, vec![(2, 0), (3, 300), (4, 1)]), // 64-bit tot, count==0, cnt>=255
        ((0, 2), 1000, deg16_entries),                     // deg == 16 -> hi_back
        ((0, 3), big_tot, deg260_entries),                 // deg == 260 -> deg_ov + hi_back + 64-bit tot
    ];
    for k in 0..70u32 {
        owned_rows.push(((1 + (k / 10), 2 + (k % 10)), 255 + k as u64, vec![(2 + (k % 5), 1 + (k % 3))]));
    }
    let borrowed: Vec<((u32, u32), u64, &[(u32, u32)])> =
        owned_rows.iter().map(|(uv, t, es)| (*uv, *t, es.as_slice())).collect();

    let v1 = test_tri(&model, 0.75, &borrowed);
    let mut lm_v1 = Lm::parse(&model).unwrap();
    lm_v1.add_tri_for(Profile::Formal, v1).unwrap();
    assert_eq!(lm_v1.tri_of_profile(Profile::Formal).unwrap().format_version(), 1);

    for dense in [false, true] {
        let v2 = crate::trigram::encode_v2_test(v as u32, 0.75, sha, &borrowed, Some(dense));
        let mut lm_v2 = Lm::parse(&model).unwrap();
        lm_v2.add_tri_for(Profile::Formal, v2).unwrap();
        assert_eq!(lm_v2.tri_of_profile(Profile::Formal).unwrap().format_version(), 2);

        let cfg = lm_v1.scoring(Profile::Formal);
        let test_u = ["<s>", "</s>", "w000002", "w000007", "w000299"];
        let test_v = ["<s>", "</s>", "w000002", "w000003", "w000011", "w000299"];
        let test_w = ["w000002", "w000003", "w000004", "w000017", "w000260", "w000299"];
        for &u in &test_u {
            for &vv in &test_v {
                for &w in &test_w {
                    assert_eq!(
                        lm_v1.word3(cfg, Some(u), vv, w, -1.5).to_bits(),
                        lm_v2.word3(cfg, Some(u), vv, w, -1.5).to_bits(),
                        "dense={dense} u={u} v={vv} w={w}"
                    );
                }
                assert_eq!(
                    lm_v1.eos3(cfg, Some(u), vv).to_bits(),
                    lm_v2.eos3(cfg, Some(u), vv).to_bits(),
                    "eos dense={dense} u={u} v={vv}"
                );
            }
        }
    }
}

/// TRIGRAM-SLIM-2A: every SJT30002 header and body corruption invariant returns `LmError::TriTable`.
#[test]
fn bad_trigram_v2_tables_are_refused() {
    let v = 32usize;
    let model = synth_lm_with_v(v);
    let sha = sha256(&model);
    let deg16: Vec<(u32, u32)> = (2..18).map(|w| (w, if w == 2 { 300 } else { 2 })).collect();
    let rows: Vec<((u32, u32), u64, &[(u32, u32)])> =
        vec![((0, 0), 500, deg16.as_slice()), ((0, 2), 10, &[(2, 3), (4, 2)]), ((2, 3), 20, &[(5, 1)])];
    // Sparse layout (force_dense_u = Some(false)):
    // Header 88, u_id[2]=8 (88..96), u_off[3]=12 (96..108), v_u24[3]=9 (108..117),
    // tot_low[3]=3 (117..120), tot_ov_idx[1]=4 (120..124), tot_ov_val[1]=8 (124..132),
    // blk_starts[1]=4 (132..136), deg_low[3]=3 (136..139),
    // nxt_u24[19]=57 (139..196), cnt_low[19]=19 (196..215), cnt_ov_idx[1]=4 (215..219), cnt_ov_val[1]=4 (219..223),
    // hi_idx[1]=4 (223..227), hi_back[1]=8 (227..235).
    let good = crate::trigram::encode_v2_test(v as u32, 0.75, sha, &rows, Some(false));
    assert_eq!(good.len(), 235);
    assert!(Lm::parse(&model).unwrap().add_tri_for(Profile::Formal, good.clone()).is_ok());

    let patch = |at: usize, with: &[u8]| {
        let mut b = good.clone();
        b[at..at + with.len()].copy_from_slice(with);
        b
    };
    let mut hi_plus_1ulp = good.clone();
    let orig_bits = u64::from_le_bytes(good[227..235].try_into().unwrap());
    hi_plus_1ulp[227..235].copy_from_slice(&(orig_bits + 1).to_le_bytes());

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("bad magic", patch(7, b"3")),
        ("V mismatch", patch(8, &33u32.to_le_bytes())),
        ("D != 0.75", patch(12, &0.5f64.to_le_bytes())),
        ("D NaN", patch(12, &f64::NAN.to_le_bytes())),
        ("sha mismatch", patch(20, &[sha[0] ^ 1])),
        ("unknown flags bit", patch(60, &2u32.to_le_bytes())),
        ("reserved non-zero", patch(84, &1u32.to_le_bytes())),
        ("bad sparse U > C", patch(64, &4u32.to_le_bytes())),
        ("truncated", good[..good.len() - 1].to_vec()),
        ("trailing byte", [good.as_slice(), &[0]].concat()),
        ("header too short", good[..87].to_vec()),
        ("u_id not ascending", patch(92, &0u32.to_le_bytes())),
        ("u_id >= V", patch(92, &32u32.to_le_bytes())),
        ("u_off[0] != 0", patch(96, &1u32.to_le_bytes())),
        ("u_off empty sparse run", patch(100, &0u32.to_le_bytes())),
        ("v_u24 not ascending", patch(111, &[0, 0, 0])),
        ("v_u24 >= V", patch(111, &[32, 0, 0])),
        ("tot_low == 0", patch(118, &[0])),
        ("tot_ov_idx mismatch", patch(120, &1u32.to_le_bytes())),
        ("tot_ov_val < 255", patch(124, &254u64.to_le_bytes())),
        ("tot sum exceeded", patch(118, &[4])), // context 1 has counts 3 + 2 = 5 > 4
        ("blk_starts[0] != 0", patch(132, &1u32.to_le_bytes())),
        ("deg sum != E", patch(137, &[3])),
        ("next_u24 >= V", patch(193, &[32, 0, 0])),
        ("next_u24 not ascending", patch(142, &[2, 0, 0])),
        ("cnt_ov_idx mismatch", patch(215, &1u32.to_le_bytes())),
        ("cnt_ov_val < 255", patch(219, &254u32.to_le_bytes())),
        ("hi_idx mismatch", patch(223, &1u32.to_le_bytes())),
        ("hi_back 1 ULP off", hi_plus_1ulp),
        ("hi_back NaN", patch(227, &f64::NAN.to_le_bytes())),
    ];
    for (name, b) in cases {
        assert_eq!(Lm::parse(&model).unwrap().add_tri_for(Profile::Formal, b).err(), Some(LmError::TriTable), "{name}");
    }
}

/// TRIGRAM-SLIM-2A (A0a): `load_opts_lazy` maps only the active profile and leaves the inactive profile deferred until `ensure_tri`.
#[test]
fn load_opts_lazy_defers_inactive_profile() {
    let dir = std::env::temp_dir().join(format!("shanjie-lm-lazy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let m = dir.join("tiny.sjlm");
    let tc = dir.join("trigram-chat.sjt3");
    let tf = dir.join("trigram.sjt3");
    let model = tiny();
    let sha = sha256(&model);
    let good_c = crate::trigram::encode_v2_test(4, 0.75, sha, &[((0, 0), 4, &[(2, 4)])], Some(false));
    let good_f = crate::trigram::encode_v2_test(4, 0.75, sha, &[((0, 0), 4, &[(3, 4)])], Some(true));
    std::fs::write(&m, &model).unwrap();
    std::fs::write(&tc, &good_c).unwrap();
    // Write a corrupt formal table first: loading with Chat active must SUCCEED because formal is deferred!
    std::fs::write(&tf, b"not a table").unwrap();
    let lm = Lm::load_opts_lazy(&m, false, true, Profile::Chat).unwrap();
    assert_eq!(lm.tri_is_mapped(Profile::Chat), Some(true));
    assert!(lm.tri_loaded(Profile::Chat));
    assert!(!lm.tri_deferred_pending(Profile::Chat));
    assert!(!lm.tri_loaded(Profile::Formal));
    assert!(lm.tri_deferred_pending(Profile::Formal));
    assert_eq!(lm.ensure_tri(Profile::Formal), Err(LmError::TriTable));
    assert!(!lm.tri_deferred_pending(Profile::Formal));
    assert!(!lm.tri_loaded(Profile::Formal));
    drop(lm);

    // Replace formal with valid SJT30002: still deferred at load, then mapped on ensure_tri(Formal).
    std::fs::write(&tf, &good_f).unwrap();
    let lm = Lm::load_opts_lazy(&m, false, true, Profile::Chat).unwrap();
    assert!(lm.tri_deferred_pending(Profile::Formal));
    assert_eq!(lm.tri_is_mapped(Profile::Formal), None);
    assert_eq!(lm.ensure_tri(Profile::Formal), Ok(()));
    assert!(!lm.tri_deferred_pending(Profile::Formal));
    assert_eq!(lm.tri_is_mapped(Profile::Formal), Some(true));
    assert_eq!(lm.tri_of_profile(Profile::Formal).unwrap().format_version(), 2);
    drop(lm);
    let _ = std::fs::remove_dir_all(&dir);
}
