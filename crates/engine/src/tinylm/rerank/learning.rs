use crate::lm::{EPS_SINIT_COARSE, EPS_SINIT_FINE, EPS_SINIT_MID, SinitLayer};

/// Soft margin (in `log10` units) subtracted per curated multi-character span from the rerank anchor
/// (`words[0]`) that a candidate splits (`broken_curated_counts`).
pub const GAMMA_SPLIT: f64 = 3.0;

/// docs/spec/learning.md §7.4: what the sentence-start learning gives one stretch of a rerank job. `layer`: the longest layer
/// (fine, mid, coarse) that has a record at the stretch's start; only that layer's `b` is used. `b[i]` is
/// `w / (w + 1)` of the layer's record of the first character of candidate `i` (a missing entry is 0). `scale` multiplies all three registered
/// constants: 1 in production, the tests' knob (`Engine::set_eps_sinit`; 0 is no learning). `Learning::default()` is no learning.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Learning {
    pub layer: SinitLayer,
    pub b: Vec<f64>,
    pub scale: f64,
}

impl Learning {
    /// The learning term of every candidate, relative to the first (the anchor's is 0), for the small model's log-likelihoods `ll`. Fine layer:
    /// `EPS_SINIT_FINE * (b_i - b_0)`, both signs. Mid layer: `EPS_SINIT_MID * max(b_i - b_0, 0)` and only where `ll_i > ll_0`, else 0. Coarse layer: the same with
    /// `EPS_SINIT_COARSE`. The layers are never added. The result goes to `pick_masked` (and `colloquial::fused_pick`, `guarded_pick`) as their `learn`.
    pub fn term(&self, ll: &[f64]) -> Vec<f64> {
        let b = |i: usize| self.b.get(i).copied().unwrap_or(0.0);
        let gated = |eps: f64, i: usize| if ll[i] > ll[0] { self.scale * eps * (b(i) - b(0)).max(0.0) } else { 0.0 };
        (0..ll.len())
            .map(|i| match self.layer {
                SinitLayer::Fine => self.scale * EPS_SINIT_FINE * (b(i) - b(0)),
                SinitLayer::Mid => gated(EPS_SINIT_MID, i),
                SinitLayer::Coarse => gated(EPS_SINIT_COARSE, i),
            })
            .collect()
    }
}

/// For each candidate path in `words` (with `words[0]` as the rerank anchor), count how many
/// curated multi-character word spans `[a, b)` (`b - a >= 2` Unicode scalar values, `is_curated(w)`)
/// from `words[0]` are NOT contained inside any single word span `[c, d)` (`c <= a && d >= b`) of
/// candidate `i`. `out[0]` is always `0`.
pub fn broken_curated_counts<W: AsRef<str>, P: AsRef<[W]>>(
    words: &[P],
    is_curated: impl FnMut(&str) -> bool,
) -> Vec<u16> {
    broken_counts(words, is_curated, false)
}

impl crate::lm::CappedLexicon {
    pub fn broken_curated_counts<W: AsRef<str>, P: AsRef<[W]>>(&self, words: &[P]) -> Vec<u16> {
        broken_counts(words, |word| self.is_curated(word), self.v2)
    }
}

fn broken_counts<W: AsRef<str>, P: AsRef<[W]>>(
    words: &[P],
    mut is_curated: impl FnMut(&str) -> bool,
    allow_same_text: bool,
) -> Vec<u16> {
    if words.len() < 2 {
        return vec![0; words.len()];
    }
    let mut cur_spans = Vec::new();
    let mut pos = 0usize;
    for w in words[0].as_ref() {
        let ws = w.as_ref();
        let len = ws.chars().count();
        if len >= 2 && is_curated(ws) {
            cur_spans.push((pos, pos + len, ws));
        }
        pos += len;
    }
    if cur_spans.is_empty() {
        return vec![0; words.len()];
    }
    let mut out = vec![0u16; words.len()];
    let mut cand_spans: Vec<(usize, usize)> = Vec::new();
    let mut surface = Vec::new();
    for (i, path) in words.iter().enumerate().skip(1) {
        cand_spans.clear();
        surface.clear();
        let mut cpos = 0usize;
        for w in path.as_ref() {
            let len = if allow_same_text {
                surface.extend(w.as_ref().chars());
                surface.len() - cpos
            } else {
                w.as_ref().chars().count()
            };
            cand_spans.push((cpos, cpos + len));
            cpos += len;
        }
        let mut broken = 0u16;
        for &(a, b, word) in &cur_spans {
            let same = surface.get(a..b).is_some_and(|span| span.iter().copied().eq(word.chars()));
            if !same && !cand_spans.iter().any(|&(c, d)| c <= a && d >= b) {
                broken = broken.saturating_add(1);
            }
        }
        out[i] = broken;
    }
    out
}
