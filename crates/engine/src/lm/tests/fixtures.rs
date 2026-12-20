use crate::lm::model::{HEADER_V2_LEN, HI_BACK_MIN_DEG, KN_MAGIC, MAGIC_V2, MAX_VOCAB_V2};
use crate::lm::{test_classes, test_tri as tri_bytes, Lm};
use crate::storage::sha256::sha256;
use std::collections::HashMap;

/// Vocab `<s> </s> a b`; contexts `<s>` (total 5: a 3, b 2) and `a` (total 4: `</s>` 2).
pub(super) fn tiny() -> Vec<u8> {
    let mut b = b"SJLM0001".to_vec();
    b.extend(4u32.to_le_bytes());
    b.extend(10u64.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0.75f64.to_le_bytes());
    for w in ["<s>", "</s>", "a", "b"] {
        b.extend((w.len() as u16).to_le_bytes());
        b.extend(w.as_bytes());
    }
    for u in [0u64, 0, 6, 4] {
        b.extend(u.to_le_bytes());
    }
    b.extend(2u32.to_le_bytes());
    for c in [0u32, 2] {
        b.extend(c.to_le_bytes());
    }
    for t in [5u64, 4] {
        b.extend(t.to_le_bytes());
    }
    for o in [0u32, 2, 3] {
        b.extend(o.to_le_bytes());
    }
    b.extend(3u32.to_le_bytes());
    for n in [2u32, 3, 1] {
        b.extend(n.to_le_bytes());
    }
    for c in [3u32, 2, 2] {
        b.extend(c.to_le_bytes());
    }
    b
}

/// Classes of the tiny model (K 2, so 5 classes; `<s>` is 3 and `</s>` is 4): a 0, b 1. Emission a 0.6, b 0.4.
pub(super) const MU: f64 = 0.75;
pub(super) fn pc() -> Vec<f64> {
    (0..25).map(|i| 0.01 * (i + 1) as f64).collect()
}
pub(super) fn tiny_classes(model: &[u8]) -> Vec<u8> {
    test_classes(&sha256(model), 2, MU, &[3, 4, 0, 1], &[1.0, 1.0, 0.6, 0.4], &pc())
}
pub(super) fn classed() -> Lm {
    Lm::parse_with_classes(&tiny(), &tiny_classes(&tiny())).unwrap()
}
/// The class term as the spec writes it, with the operation order of lm.py.
pub(super) fn class_p(back: f64, pb: f64, cv: usize, cw: usize, emit: f64) -> f64 {
    back * ((1.0 - MU) * pb + MU * pc()[cv * 5 + cw] * emit)
}

/// A model file from vocabulary (ids from 0; `<s>`, `</s>`, then the words in byte order), unigram counts and
/// contexts `(id, total, [(next id, count)])` sorted by id. N 20, `</s>` total 4, D 0.75.
pub(crate) fn lm_bytes(words: &[&str], uni: &[u64], ctxs: &[(u32, u64, &[(u32, u32)])]) -> Vec<u8> {
    let mut b = b"SJLM0001".to_vec();
    b.extend((words.len() as u32).to_le_bytes());
    b.extend(20u64.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0.75f64.to_le_bytes());
    for w in words {
        b.extend((w.len() as u16).to_le_bytes());
        b.extend(w.as_bytes());
    }
    uni.iter().for_each(|u| b.extend(u.to_le_bytes()));
    b.extend((ctxs.len() as u32).to_le_bytes());
    ctxs.iter().for_each(|c| b.extend(c.0.to_le_bytes()));
    ctxs.iter().for_each(|c| b.extend(c.1.to_le_bytes()));
    let mut at = 0u32;
    b.extend(0u32.to_le_bytes());
    for c in ctxs {
        at += c.2.len() as u32;
        b.extend(at.to_le_bytes());
    }
    b.extend(at.to_le_bytes());
    ctxs.iter().flat_map(|c| c.2).for_each(|e| b.extend(e.0.to_le_bytes()));
    ctxs.iter().flat_map(|c| c.2).for_each(|e| b.extend(e.1.to_le_bytes()));
    b
}

/// The tiny model's table: (<s>,<s>) -> a 3, b 1 (total 6, two counts pruned); (<s>,a) -> b 2 (total 4); (a,b) -> </s> 1 (total 2).
pub(super) fn tiny_tri(model: &[u8]) -> Vec<u8> {
    tri_bytes(model, 0.75, &[((0, 0), 6, &[(2, 3), (3, 1)]), ((0, 2), 4, &[(3, 2)]), ((2, 3), 2, &[(1, 1)])])
}

pub(super) fn tiny_kn(model: &[u8]) -> Vec<u8> {
    let mut b = KN_MAGIC.to_vec();
    b.extend(4u32.to_le_bytes());
    b.extend(sha256(model));
    b.extend(1u32.to_le_bytes()); // theta
    b.extend(0.5f64.to_le_bytes()); // beta
    b.extend(5u64.to_le_bytes()); // sum of N' for ids 2..4: (1 + 1) + (2 + 1) = 5
    for n in [0u32, 0, 1, 2] {
        b.extend(n.to_le_bytes());
    }
    b
}

/// Dense `SJLM0002` v2.0 builder matching `tools/build_lm.py::pack_v2` bit-for-bit.
pub(crate) fn lm_v2_bytes_full(
    words: &[&str],
    uni: &[u64],
    n: u64,
    eos_total: u64,
    d: f64,
    ctxs: &[(u32, u64, &[(u32, u32)])],
) -> Vec<u8> {
    let v = words.len();
    assert!((2..=MAX_VOCAB_V2).contains(&v));
    assert_eq!(uni.len(), v);
    let mut by_ctx: HashMap<u32, (u64, &[(u32, u32)])> = HashMap::new();
    for &(cid, tot, es) in ctxs {
        if !es.is_empty() {
            by_ctx.insert(cid, (tot, es));
        }
    }

    // 1. Vocab
    let mut voff: Vec<u32> = Vec::with_capacity(v + 1);
    let mut vocab_data: Vec<u8> = Vec::new();
    voff.push(0);
    for w in words {
        vocab_data.extend_from_slice(w.as_bytes());
        voff.push(vocab_data.len() as u32);
    }
    let vocab_bytes = vocab_data.len() as u32;

    // 2. Unigram
    let mut uni_low = vec![0u8; v];
    let mut uni_ov_idx: Vec<u32> = Vec::new();
    let mut uni_ov_val: Vec<u64> = Vec::new();
    for (i, &c) in uni.iter().enumerate() {
        if c >= 255 {
            uni_low[i] = 255;
            uni_ov_idx.push(i as u32);
            uni_ov_val.push(c);
        } else {
            uni_low[i] = c as u8;
        }
    }

    // 3. Dense contexts, 4-byte packed edges, high-degree backoff (deg >= 16)
    let mut ctx_off: Vec<u32> = Vec::with_capacity(v + 1);
    let mut tot_low = vec![0u8; v];
    let mut tot_ov_idx: Vec<u32> = Vec::new();
    let mut tot_ov_val: Vec<u64> = Vec::new();
    let mut edges: Vec<u32> = Vec::new();
    let mut cnt_ov_idx: Vec<u32> = Vec::new();
    let mut cnt_ov_val: Vec<u32> = Vec::new();
    let mut hi_idx: Vec<u32> = Vec::new();
    let mut hi_back: Vec<f64> = Vec::new();

    let mut c_count = 0u32;
    for (vid, tot_slot) in tot_low.iter_mut().enumerate().take(v) {
        ctx_off.push(edges.len() as u32);
        let Some(&(tot, es)) = by_ctx.get(&(vid as u32)) else {
            continue;
        };
        c_count += 1;
        if tot >= 255 {
            *tot_slot = 255;
            tot_ov_idx.push(vid as u32);
            tot_ov_val.push(tot);
        } else {
            *tot_slot = tot as u8;
        }
        let mut kept_sum = 0.0f64;
        for &(wid, cnt) in es {
            let c_low = if cnt >= 255 { 255u32 } else { cnt };
            let e_idx = edges.len() as u32;
            edges.push((wid & 0x00FF_FFFF) | (c_low << 24));
            if cnt >= 255 {
                cnt_ov_idx.push(e_idx);
                cnt_ov_val.push(cnt);
            }
            kept_sum += (cnt as f64) - d;
        }
        if es.len() >= HI_BACK_MIN_DEG {
            hi_idx.push(vid as u32);
            hi_back.push(1.0 - kept_sum / (tot as f64));
        }
    }
    ctx_off.push(edges.len() as u32);

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC_V2);
    out.extend_from_slice(&(v as u32).to_le_bytes());
    out.extend_from_slice(&c_count.to_le_bytes());
    out.extend_from_slice(&(edges.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&eos_total.to_le_bytes());
    out.extend_from_slice(&d.to_le_bytes());
    out.extend_from_slice(&vocab_bytes.to_le_bytes());
    out.extend_from_slice(&(uni_ov_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&(tot_ov_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cnt_ov_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hi_idx.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 28]); // reserved
    assert_eq!(out.len(), HEADER_V2_LEN);

    voff.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    out.extend_from_slice(&vocab_data);
    out.extend_from_slice(&uni_low);
    uni_ov_idx.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    uni_ov_val.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    ctx_off.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    out.extend_from_slice(&tot_low);
    tot_ov_idx.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    tot_ov_val.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    edges.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    cnt_ov_idx.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    cnt_ov_val.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    hi_idx.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    hi_back.iter().for_each(|x| out.extend_from_slice(&x.to_bits().to_le_bytes()));
    out
}

pub(crate) fn lm_v2_bytes(words: &[&str], uni: &[u64], ctxs: &[(u32, u64, &[(u32, u32)])]) -> Vec<u8> {
    lm_v2_bytes_full(words, uni, 20, 4, 0.75, ctxs)
}
