use crate::lm::model::KN_MAGIC;
use crate::lm::{Lm, test_classes, test_tri as tri_bytes};
use crate::storage::sha256::sha256;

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
