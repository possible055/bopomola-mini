use crate::WordBuf;
use crate::language::layout::Layout;
use crate::learn::is_han;
use crate::lexicon::binary::digits::{COMP_MAX_PD, DigitTable, GAMMA, MAX_BUF, MAX_COMP_PREFIX_CHARS, RHO_COMP, THETA};
use crate::lm::{CappedLexicon, Ctx, Lm, PlainCtx, Profile, Scoring};
use crate::predict::digits::legal::{DigitSums, Legal, tone_mark_of_key};
use crate::predict::{Index, PSums, Unit, compat_words};
use std::collections::HashSet;
use std::sync::Weak;

/// One way to read the buffer: the first `m` keys are digits, the next `t` keys (plus an extra key, when there is one) are the tail.
pub struct Split {
    pub m: usize,
    pub t: usize,
    pub score: f64,
}

/// What one scoring call decided. `trace` of the engine keeps these.
pub struct Decision {
    pub splits: Vec<Split>,
    pub pick: Option<usize>,
}

/// The scorer over a table, a model, the prediction index and the legal tails.
pub struct Scorer<'a> {
    pub table: &'a DigitTable,
    pub lm: &'a Lm,
    pub idx: &'a Index,
    pub legal: &'a Legal,
    /// What the digit-context `lp_z` reads of `table` over `idx`.
    pub sums: &'a DigitSums,
    /// The profile's scoring: its Kneser-Ney beta is the one `lp_z` blends with (`Lm::unigram_back`).
    pub cfg: Scoring,
}

fn log10_sum(terms: impl Iterator<Item = f64>) -> Option<f64> {
    let mut s = 0.0;
    for (i, x) in terms.enumerate() {
        if x <= 0.0 {
            return None;
        }
        s = if i == 0 { x.log10() } else { s + x.log10() };
    }
    Some(s)
}

/// `Scorer::lp_z` in the word context `c` (no digit before): log10 of the sum, over the words compatible with `units` (candidate order), of the
/// model's P(w | c); and the word with the highest P(w | c) (the first of equals), which the English-or-Zhuyin comparison reads the reading term
/// of (docs/spec/english-mixed.md §16.3). Needs no digit table.
pub fn lp_z_words<'i>(lm: &Lm, idx: &'i Index, cfg: Scoring, c: &str, units: &[Unit]) -> (f64, Option<WordBuf<'i>>) {
    let ctx = lm.context_of(c);
    let (mut tot, mut best) = (0.0, None::<(WordBuf<'i>, f64)>);
    for (w, lp, wid) in compat_words(idx, units) {
        let p = lm.prob_back(ctx, wid, lm.unigram_back(cfg, wid, lp));
        tot += p;
        if best.as_ref().is_none_or(|(_, b)| p > *b) {
            best = Some((w, p));
        }
    }
    (if tot > 0.0 { tot.log10() } else { f64::NEG_INFINITY }, best.map(|(w, _)| w))
}

/// The successors of a word context that one symbol is compatible with, kept for the keys that follow in the same run (contract digits-plain-reuse
/// §1 step 1): the words compatible with `p` (a unit of two or more symbols that starts with that symbol) are among them, so `Scorer::split_find`
/// calls `seen_lp` for `p` on this list, in the order of `PlainCtx::seen`, instead of on the context's whole successor row (192,638 words for a sentence start).
///
/// The engine owns one (`Engine::d_reuse`) and empties it when a run opens (`new_run`), so no run reads the list of the run before it; the buffer itself
/// stays allocated from one run to the next (a sentence-start list is about 10,000 entries, and allocating it anew on the first key of every run cost about
/// 0.1 ms of that key on an M1). It is not part of `DigitCache`, which `PredJob` shares across threads. `bind` empties it when the model, the lexicon (packs) or the profile it was built under is
/// no longer the engine's; `clear` is the backspace to a unit of length 0. The list does not read the learner (it holds ids and counts of the model).
#[derive(Default)]
pub struct PlainReuse {
    /// `Some`: the context `kept` was filtered under; with `q` (one symbol) the prefix it was filtered for.
    built: Option<Ctx>,
    q: Vec<char>,
    /// `(model id, count)` of the successors compatible with `q`, as `PlainCtx::seen` gave them.
    pub(in crate::predict) kept: Vec<(u32, u32)>,
    owner: Option<(Weak<Lm>, Weak<CappedLexicon>, Profile)>,
    /// The switch (a test hook of the engine): off, `split_find` walks the whole row as it did before this step.
    off: bool,
    /// Calls that walked the kept list, and the longest list kept (reported by the tests and the probe).
    pub hits: u32,
    pub max_kept: usize,
}

impl PlainReuse {
    /// The list is dropped (the backspace to a unit of length 0); the buffer keeps its capacity.
    pub fn clear(&mut self) {
        self.built = None;
        self.q.clear();
        self.kept.clear();
    }

    /// A run opens: the list of the run before is dropped and the counts start again.
    pub fn new_run(&mut self) {
        self.clear();
        (self.hits, self.max_kept) = (0, 0);
    }

    /// The model, lexicon and profile of the engine now: when they are not those of the list, it goes (`Weak`, so a freed model's address cannot pass for a new one).
    pub fn bind(
        &mut self,
        lm: &std::sync::Arc<Lm>,
        capped: &std::sync::Arc<CappedLexicon>,
        profile: Profile,
        on: bool,
    ) {
        self.off = !on;
        let same = self.owner.as_ref().is_some_and(|(l, c, p)| {
            Weak::ptr_eq(l, &std::sync::Arc::downgrade(lm))
                && Weak::ptr_eq(c, &std::sync::Arc::downgrade(capped))
                && *p == profile
        });
        if !same {
            self.clear();
            self.owner = Some((std::sync::Arc::downgrade(lm), std::sync::Arc::downgrade(capped), profile));
        }
    }

    /// `p` is longer than the kept prefix and starts with it, in the context the list was built under.
    fn covers(&self, cx: Ctx, p: &[char]) -> bool {
        self.built == Some(cx) && p.len() > self.q.len() && p.starts_with(&self.q)
    }

    fn keep(&mut self, cx: Ctx, p: &[char], seen: &[(u32, u32, f64)]) {
        self.built = Some(cx);
        self.q.clear();
        self.q.extend_from_slice(p);
        self.kept.clear();
        self.kept.extend(seen.iter().map(|&(w, k, _)| (w, k)));
        self.max_kept = self.max_kept.max(self.kept.len());
    }
}

/// What `Scorer::split_find` found for one `lp_z`.
pub(in crate::predict) enum Found<'a> {
    Digit { sums: PSums<'a>, sum_nd: u64, sum_nv: u64, q: Option<u64> },
    Plain { sums: PSums<'a>, ctx: PlainCtx<'a>, seen: Vec<(u32, u32, f64)> },
}

/// Preceding Han context handed to `Scorer::decide` for A5 compound-word continuation at `d == 0` closing column-reordered splits.
pub struct CompCtx<'a> {
    /// Active capped lexicon (covers core + enabled packs).
    pub capped: &'a CappedLexicon,
    /// Trailing Han characters immediately before the cursor (at most `MAX_COMP_PREFIX_CHARS`, oldest first).
    pub trailing_han: Vec<char>,
    /// Syllables in the composition before the cursor (`&self.syls[..self.cursor]`).
    pub cursor_syls: &'a [String],
    /// For each `k` in `1..=trailing_han.len()`, whether the last `k` units before the cursor are non-punct Han units whose rendered display matches `trailing_han[len - k..]`.
    pub han_units_match: [bool; MAX_COMP_PREFIX_CHARS],
    /// Compound-continuation penalty (`RHO_COMP` by default, or overridden by `Engine::set_rho_comp`).
    pub rho_comp: f64,
}

impl CompCtx<'_> {
    /// Sum of capped in-word conditional probabilities `10^((comp_lp - prefix_lp).min(0.0))` across distinct 2–3 char lexicon compounds
    /// formed by `trailing_han` followed by a single-character Han entry of `units[0]`.
    fn p_comp_sum(&self, units: &[Unit]) -> f64 {
        if self.trailing_han.is_empty() || units.len() != 1 || !units[0].done {
            return 0.0;
        }
        let tail_syl: String = units[0].chars.iter().chain(units[0].tone.iter()).collect();
        let entries = self.capped.entries(std::slice::from_ref(&tail_syl));
        if entries.is_empty() {
            return 0.0;
        }
        let max_k = self.trailing_han.len().min(MAX_COMP_PREFIX_CHARS);
        let mut prefixes: Vec<(usize, String, f64, bool)> = Vec::with_capacity(max_k);
        for k in 1..=max_k {
            let prefix: String = self.trailing_han[self.trailing_han.len() - k..].iter().collect();
            if let Some(prefix_lp) = self.capped.base().best_word_score(&prefix) {
                prefixes.push((k, prefix, prefix_lp, self.han_units_match[k - 1]));
            }
        }
        if prefixes.is_empty() {
            return 0.0;
        }
        let mut seen_tail: HashSet<char> = HashSet::new();
        let mut sum = 0.0;
        for (w_tail, _) in entries {
            let mut cs = w_tail.chars();
            let (Some(ch), None) = (cs.next(), cs.next()) else { continue };
            if !is_han(ch) || !seen_tail.insert(ch) {
                continue;
            }
            for &(k, ref prefix, prefix_lp, units_match) in &prefixes {
                let comp = format!("{prefix}{w_tail}");
                let comp_lp = if units_match && self.cursor_syls.len() >= k {
                    let start = self.cursor_syls.len() - k;
                    let mut key: Vec<String> = Vec::with_capacity(k + 1);
                    key.extend_from_slice(&self.cursor_syls[start..]);
                    key.push(tail_syl.clone());
                    self.capped.best_lp(&key, &comp)
                } else {
                    self.capped.base().word_info(&comp).and_then(|(syls, _)| {
                        (syls.last().map(String::as_str) == Some(tail_syl.as_str()))
                            .then(|| self.capped.best_lp(&syls, &comp))
                            .flatten()
                    })
                };
                if let Some(comp_lp) = comp_lp {
                    sum += 10f64.powf((comp_lp - prefix_lp).min(0.0));
                }
            }
        }
        sum
    }
}

impl Scorer<'_> {
    /// lpD (docs/spec/english-mixed.md §7.3): 0 with no digit key; else log P(D | C) + log P_len(d | ended) + the log P_ch of the first d keys, in key order.
    pub(crate) fn lp_d(&self, c: &str, dkeys: &[char], ended: bool) -> f64 {
        if dkeys.is_empty() {
            return 0.0;
        }
        let terms = [self.table.p_d_given(c), self.table.p_len(dkeys.len(), ended)]
            .into_iter()
            .chain(dkeys.iter().map(|&k| self.table.p_ch(k)));
        log10_sum(terms).unwrap_or(f64::NEG_INFINITY)
    }

    /// lpZ: log of the sum, over the words compatible with the tail (candidate order), of P(w | C') with C' the word context `c` (no digit
    /// before: the model's probability, not `word_by_id`'s blend) or the digit context (c, D).
    pub(crate) fn lp_z(&self, c: &str, digit_ctx: bool, units: &[Unit]) -> f64 {
        self.lp_z_reusing(c, digit_ctx, units, None)
    }

    /// `lp_z`, with the kept successor list of the run (`PlainReuse`) when there is one: the same value bit for bit.
    pub(crate) fn lp_z_reusing(&self, c: &str, digit_ctx: bool, units: &[Unit], reuse: Option<&mut PlainReuse>) -> f64 {
        if let [u] = units
            && !u.chars.is_empty()
            && self.idx.lpz_fast()
            && let Some(score) = self.lp_z_run(c, digit_ctx, u, reuse)
        {
            return score;
        }
        self.lp_z_whole(c, digit_ctx, units)
    }

    fn lp_z_run(&self, c: &str, digit_ctx: bool, u: &Unit, reuse: Option<&mut PlainReuse>) -> Option<f64> {
        if !u.done {
            let p = &u.chars;
            return Some(if c == "<s>" && reuse.as_ref().is_none_or(|r| !r.off) {
                self.start_total(p, digit_ctx)
            } else {
                self.split_total(self.split_find(c, digit_ctx, p, reuse))
            });
        }
        let pid = self.idx.pid(&u.chars)?;
        let unit = self.sums.lookup.closed.get(&(pid, u.tone))?;
        let prof = usize::from(self.cfg.profile == Some(Profile::Formal));
        let sums = unit.sums(prof, digit_ctx)?;
        if digit_ctx {
            let found = if c == "<s>" {
                Found::Digit { sums, sum_nd: unit.sum_nd, sum_nv: unit.start_nv, q: self.table.q_count(c) }
            } else {
                self.digit_found(c, sums, unit.sum_nd, &unit.wix)
            };
            let score = self.split_total(Some(found));
            return score.is_finite().then_some(score);
        }
        let ctx = self.lm.plain_ctx(self.lm.context_of(c));
        let (mut seen, mut away) = (0.0, 0.0);
        if c == "<s>" {
            seen = unit.start_seen[prof];
            away = unit.start_away[prof];
        } else {
            unit.seen_under_unit(self.idx, u, pid, &ctx, |wid, k, lp| {
                let pb = self.lm.unigram_back(self.cfg, Some(wid), lp);
                let base = ctx.base(Some(wid), pb);
                seen += ctx.kept(k) + ctx.back * (pb - base);
                away += base;
            });
        }
        let total = Self::plain_total(&ctx, sums, seen);
        // Live entries already exclude replaced readings. Only the seen back-off terms are subtracted.
        (total > 0.0 && (total + 2.0 * ctx.back * away) / total <= 100.0).then(|| total.log10())
    }

    fn start_total(&self, p: &[char], digit_ctx: bool) -> f64 {
        let prof = usize::from(self.cfg.profile == Some(Profile::Formal));
        let Some(sums) = self.idx.prefix_sums(p, prof) else { return f64::NEG_INFINITY };
        let pid = self.idx.pid(p).expect("indexed prefix") as usize;
        if digit_ctx {
            self.split_total(Some(Found::Digit {
                sums,
                sum_nd: self.sums.sum_nd[pid],
                sum_nv: self.sums.start_nv[pid],
                q: self.table.q_count("<s>"),
            }))
        } else {
            let ctx = self.lm.plain_ctx(self.lm.context_of("<s>"));
            let tot = Self::plain_total(&ctx, sums, self.sums.start_seen[pid][prof]);
            if tot > 0.0 { tot.log10() } else { f64::NEG_INFINITY }
        }
    }

    fn digit_found<'a>(&self, c: &str, sums: PSums<'a>, sum_nd: u64, words: &[u32]) -> Found<'a> {
        let q = self.table.q_count(c);
        let mut sum_nv = 0;
        if q.is_some() {
            for i in self.table.p_run(c) {
                if words.binary_search(&self.sums.p_wix[i]).is_ok() {
                    sum_nv += self.table.p_n(i);
                }
            }
        }
        Found::Digit { sums, sum_nd, sum_nv, q }
    }

    /// The reference calculation and the path for tails without a precomputed sum.
    pub(crate) fn lp_z_whole(&self, c: &str, digit_ctx: bool, units: &[Unit]) -> f64 {
        if !digit_ctx {
            return lp_z_words(self.lm, self.idx, self.cfg, c, units).0;
        }
        let mut tot = 0.0;
        for (w, lp, wid) in compat_words(self.idx, units) {
            tot += self.table.p_w_given_vd(&w, c, self.lm.unigram_back(self.cfg, wid, lp));
        }
        if tot > 0.0 { tot.log10() } else { f64::NEG_INFINITY }
    }

    /// First half of `lp_z` for the unfinished unit `p` (docs/spec/english-mixed.md §7.3 "lpZ 的拆法"): the prefix's sums and the words of the
    /// context that are compatible with `p`. `None`: no word is compatible.
    ///
    /// Digit context: P(w) = (N(v,D->w) + g base(w)) / (q + g) with base(w) = (N(D->w) + g pb(w)) / (nd + g) (no `Q` row for `v`: P = base), so the
    /// sum needs Σ pb over the prefix's words (table), Σ N(D->w) over them (`DigitSums`) and Σ N(v,D->w) over the `P` run of `v` (the words found here).
    /// Plain context: the successors of the context with a count get (k - d) / tot + back pb, every other word back B(w) (`PlainCtx`), so the sum
    /// needs the successors found here and Σ B(w) over the prefix's words (table).
    ///
    /// Plain context with `reuse`: a prefix of one symbol is walked over the whole row and its list kept; a longer prefix that starts with the kept one is
    /// walked over that list (`PlainReuse`), which gives the same words in the same order with the same scores.
    pub(in crate::predict) fn split_find(
        &self,
        c: &str,
        digit_ctx: bool,
        p: &[char],
        reuse: Option<&mut PlainReuse>,
    ) -> Option<Found<'_>> {
        let prof = (self.cfg.profile == Some(Profile::Formal)) as usize;
        let sums = self.idx.prefix_sums(p, prof)?;
        let pid = self.idx.pid(p)?;
        if digit_ctx {
            let i = pid as usize;
            return Some(self.digit_found(c, sums, self.sums.sum_nd[i], &self.sums.prefix_words[i]));
        }
        let cx = self.lm.context_of(c);
        let ctx = self.lm.plain_ctx(cx);
        let (seen, _) = self.plain_seen(cx, &ctx, p, pid, reuse);
        Some(Found::Plain { sums, ctx, seen })
    }

    /// The seen words of the plain context compatible with `p`, with their scores, and whether they came from the kept list.
    fn plain_seen(
        &self,
        cx: Ctx,
        ctx: &PlainCtx<'_>,
        p: &[char],
        pid: u32,
        reuse: Option<&mut PlainReuse>,
    ) -> (Vec<(u32, u32, f64)>, bool) {
        let pick = |wid: u32, k: u32| self.idx.seen_lp(wid, p, pid, None).map(|lp| (wid, k, lp));
        let Some(r) = reuse.filter(|r| !r.off) else {
            return (ctx.seen().filter_map(|(w, k)| pick(w, k)).collect(), false);
        };
        if r.covers(cx, p) {
            r.hits += 1;
            return (r.kept.iter().filter_map(|&(w, k)| pick(w, k)).collect(), true);
        }
        let seen = match self.sums.lookup.initial.get(&pid) {
            Some(scores) => {
                let mut out = Vec::new();
                scores.seen_under_unit(ctx.seen(), |id, k, lp| out.push((id, k, lp)));
                out
            }
            None => ctx.seen().filter_map(|(w, k)| pick(w, k)).collect(),
        };
        if p.len() == 1 {
            r.keep(cx, p, &seen);
        }
        (seen, false)
    }

    /// Second half of `lp_z`: the value from what `split_find` found. The order of the additions (the Python baseline adds the same way):
    /// digit context: `sum_base` from Σ N(D->w) and Σ pb, then the `Q` row's formula; plain context: the seen words' terms in ascending model id,
    /// `all_b` (Σ B(w) over the prefix: Σ pb when the context has no class, else the words with no class, then `1 - mu` times the words with a class,
    /// then `mu` times the classes' Σ Pc emit in ascending class), then `seen + back * all_b`.
    pub(in crate::predict) fn split_total(&self, found: Option<Found<'_>>) -> f64 {
        let tot = match found {
            None => 0.0,
            Some(Found::Digit { sums, sum_nd, sum_nv, q, .. }) => {
                let nd = self.table.head.nd as f64;
                let sum_base = (sum_nd as f64 + GAMMA * sums.all) / (nd + GAMMA);
                match q {
                    None => sum_base,
                    Some(q) => (sum_nv as f64 + GAMMA * sum_base) / (q as f64 + GAMMA),
                }
            }
            Some(Found::Plain { sums, ctx, seen }) => {
                let mut tot_seen = 0.0;
                for (wid, k, lp) in seen {
                    let pb = self.lm.unigram_back(self.cfg, Some(wid), lp);
                    tot_seen += ctx.kept(k) + ctx.back * (pb - ctx.base(Some(wid), pb));
                }
                Self::plain_total(&ctx, sums, tot_seen)
            }
        };
        if tot > 0.0 { tot.log10() } else { f64::NEG_INFINITY }
    }

    fn plain_total(ctx: &PlainCtx<'_>, sums: PSums<'_>, tot_seen: f64) -> f64 {
        let all_b = if ctx.cv.is_some() {
            let (m1, mu) = ctx.mix();
            let mut part = 0.0;
            sums.classes(|cw, e| part += ctx.pc(cw).unwrap_or(0.0) * e);
            sums.nocls + m1 * sums.cls + mu * part
        } else {
            sums.all
        };
        tot_seen + ctx.back * all_b
    }

    /// The splits of `buf` (the keys in the buffer, the key just pressed included when it is an alphabet key) and the pick.
    /// `extra`: `None`, `Some(' ')`, or a non-alphabet symbol key (it always belongs to the tail). `emitted`: keys already flushed (digits).
    /// `prev_d`: digits displayed before this key (`None` at a run's first key). `closing`: the key just pressed is a tone key or Space,
    /// so a tail that ends in it closes a syllable. `complete`: tails that end in a tone key are allowed (false when only re-scoring the display).
    ///
    /// `reorder` is `Some((rho, rho_sym))` when the reversal guard is on (docs/spec/english-mixed.md §7.3): at a closing key (the tail ends in a tone key
    /// or Space) a tail that is not a legal tail in the order typed is tried once more with its symbol keys in column order (each column at most once,
    /// the closing key last); a legal result is one more split, scored `rho` lower (`rho_sym` when the run starts with `.` `/` `-`).
    ///
    /// `comp` (A5) and `zhuyin_first_d0` (B1) apply strictly inside the column-reordered closing fallback when `emitted.is_empty() && m == 0`.
    ///
    /// `reuse`: the run's kept successor list (`PlainReuse`, contract digits-plain-reuse §1 step 1); it changes how fast the plain-context split is found, not what it gives.
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &self,
        c: &str,
        emitted: &[char],
        buf: &[char],
        extra: Option<char>,
        prev_d: Option<usize>,
        closing: bool,
        complete: bool,
        reorder: Option<(f64, f64)>,
        comp: Option<&CompCtx<'_>>,
        zhuyin_first_d0: bool,
        reuse: &mut PlainReuse,
    ) -> Decision {
        let n = buf.len();
        let boundary = extra == Some(' ');
        struct Cand {
            m: usize,
            t: usize,
            units: Option<Vec<Unit>>,
            penalty: f64,
            p_comp_sum: f64,
        }
        let mut cands: Vec<Cand> = Vec::new();
        for m in (0..=n).rev() {
            let tail: Vec<char> = buf[m..].iter().copied().chain(extra).collect();
            if tail.is_empty() {
                cands.push(Cand { m, t: 0, units: None, penalty: 0.0, p_comp_sum: 0.0 });
            } else if tail.len() <= MAX_BUF {
                let ends_closed = tone_mark_of_key(*tail.last().unwrap_or(&'x')).is_some() || tail.last() == Some(&' ');
                if ends_closed && !complete {
                    continue;
                }
                let tu = self.legal.tail_units(&tail);
                if let Some(units) = tu {
                    cands.push(Cand { m, t: tail.len(), units: Some(units), penalty: 0.0, p_comp_sum: 0.0 });
                } else if let (Some((rho, rho_sym)), true) = (reorder, ends_closed) {
                    let tc = self.legal.tail_units_in_columns(&tail);
                    if let Some(units) = tc {
                        let sym = matches!(emitted.first().or(buf.first()), Some('.' | '/' | '-'));
                        let base_rho = if sym { rho_sym } else { rho };
                        if emitted.is_empty() && m == 0 {
                            let p_comp_sum = if self.table.p_d_given(c) < COMP_MAX_PD {
                                comp.map_or(0.0, |cc| cc.p_comp_sum(&units))
                            } else {
                                0.0
                            };
                            let penalty = if zhuyin_first_d0 {
                                0.0
                            } else if p_comp_sum > 0.0 {
                                base_rho.min(comp.map_or(RHO_COMP, |cc| cc.rho_comp))
                            } else {
                                base_rho
                            };
                            cands.push(Cand { m, t: tail.len(), units: Some(units), penalty, p_comp_sum });
                        } else {
                            cands.push(Cand {
                                m,
                                t: tail.len(),
                                units: Some(units),
                                penalty: base_rho,
                                p_comp_sum: 0.0,
                            });
                        }
                    }
                }
            }
        }
        if boundary {
            cands.push(Cand { m: n, t: 0, units: None, penalty: 0.0, p_comp_sum: 0.0 });
            // all digits, the space is a boundary (the t = 0 split of buf + space)
        }
        if cands.is_empty() {
            return Decision { splits: Vec::new(), pick: None };
        }
        let mut splits = Vec::with_capacity(cands.len());
        for Cand { m, t, units, penalty, p_comp_sum } in &cands {
            let digits: Vec<char> = emitted.iter().chain(&buf[..*m]).copied().collect();
            let lpd = self.lp_d(c, &digits, *t > 0 || boundary);
            let lpz = match units {
                Some(u) if *t > 0 => self.lp_z_reusing(c, !digits.is_empty(), u, Some(&mut *reuse)),
                _ => 0.0,
            };
            let lp_z_eff = if *p_comp_sum > 0.0 {
                if lpz.is_finite() { (10f64.powf(lpz) + *p_comp_sum).log10() } else { p_comp_sum.log10() }
            } else {
                lpz
            };
            splits.push(Split { m: *m, t: *t, score: lpd + lp_z_eff - penalty });
        }
        let pick = Self::choose(&splits, emitted.len(), prev_d, closing, closing || extra.is_some());
        Decision { splits, pick: Some(pick) }
    }

    /// The rejoin test of the digit tokens a run just made (docs/spec/english-mixed.md §7.4 "待歸鍵"), at the closing key of the syllable typed right behind
    /// them, with nothing of the engine's state: `ctx` is the run's context, `before` the run's digit keys before the late keys, `keys` the late keys
    /// (one or two, typed order), `pend_keys` the unfinished syllable's keys in column order, `closing` its tone key or `' '`. For each suffix of `keys`
    /// (the longer first) whose keys fill columns `pend_keys` leaves free and that, with the closing key, is a legal complete syllable: the score
    /// `S_z` (`lpZ + THETA - rho` when no digit stays in front, else `lpD(digits before, ended) + lpZ(digit context) - rho`; `rho_sym` when `before`
    /// plus `keys` start with `.` `/` `-`); the best (the longer one on a tie) is `take`. `merge`: the syllable as typed (late keys not taken) is no
    /// complete Han syllable (`s_d` is `None`), or `s_z` is strictly higher than `s_d` = `lpD(all the digit keys, ended) + lpZ(as typed, digit context)`.
    /// `(None, false, None, None)` when no suffix qualifies.
    #[allow(clippy::too_many_arguments)]
    pub fn late_decision(
        &self,
        ctx: &str,
        before: &[char],
        keys: &[char],
        pend_keys: &[char],
        closing: char,
        rho: f64,
        rho_sym: f64,
    ) -> (Option<usize>, bool, Option<f64>, Option<f64>) {
        let k = keys.len();
        let rho = if matches!(before.first().or(keys.first()), Some('.' | '/' | '-')) { rho_sym } else { rho };
        let mut cols0: [Option<char>; 3] = [None; 3];
        for &key in pend_keys {
            if let Some((c, _)) = Layout::Standard.symbol_of(key) {
                cols0[c] = Some(key);
            }
        }
        let mut best: Option<(usize, f64)> = None;
        for j in (1..=k).rev() {
            let mut cols = cols0;
            let mut ok = true;
            for &key in &keys[k - j..] {
                match Layout::Standard.symbol_of(key) {
                    Some((c, _)) if cols[c].is_none() => cols[c] = Some(key),
                    _ => ok = false,
                }
            }
            let z_keys: Vec<char> = cols.iter().flatten().copied().chain([closing]).collect();
            let Some(u_z) = self.legal.tail_units(&z_keys).filter(|_| ok) else { continue };
            let digits: Vec<char> = before.iter().chain(&keys[..k - j]).copied().collect();
            let s_z = if digits.is_empty() {
                self.lp_z(ctx, false, &u_z) + THETA
            } else {
                self.lp_d(ctx, &digits, true) + self.lp_z(ctx, true, &u_z)
            } - rho;
            if best.is_none_or(|(_, b)| s_z > b) {
                best = Some((j, s_z));
            }
        }
        let Some((take, s_z)) = best else { return (None, false, None, None) };
        let d_keys: Vec<char> = cols0.iter().flatten().copied().chain([closing]).collect();
        match self.legal.tail_units(&d_keys) {
            Some(u_d) => {
                let all: Vec<char> = before.iter().chain(keys).copied().collect();
                let s_d = self.lp_d(ctx, &all, true) + self.lp_z(ctx, true, &u_d);
                (Some(take), s_z > s_d, Some(s_z), Some(s_d))
            }
            None => (Some(take), true, Some(s_z), None),
        }
    }

    /// Rejoin test for a single stray duplicate digit key between two identical syllables (docs/spec/english-mixed.md §7.4, issue #382):
    /// `key` was emitted as a standalone digit token (`before` empty) right before a syllable that later typed `key` again in the same column,
    /// and the completed syllable matches the syllable immediately before the digit token. Compares absorbing `key` (`lpZ(ctx, u) + THETA - rho_dup`)
    /// against keeping `key` as a digit (`lpD(ctx, [key], true) + lpZ(digit_ctx, u)`).
    pub fn late_dup_decision(
        &self,
        ctx: &str,
        key: char,
        pend_keys: &[char],
        closing: char,
        rho_dup: f64,
    ) -> (bool, Option<f64>, Option<f64>) {
        let mut cols0: [Option<char>; 3] = [None; 3];
        for &k in pend_keys {
            if let Some((c, _)) = Layout::Standard.symbol_of(k) {
                cols0[c] = Some(k);
            }
        }
        let z_keys: Vec<char> = cols0.iter().flatten().copied().chain([closing]).collect();
        let Some(u) = self.legal.tail_units(&z_keys) else { return (false, None, None) };
        let s_z = self.lp_z(ctx, false, &u) + THETA - rho_dup;
        let s_d = self.lp_d(ctx, &[key], true) + self.lp_z(ctx, true, &u);
        (s_z > s_d, Some(s_z), Some(s_d))
    }

    /// The pick among scored splits (docs/spec/english-mixed.md §7.3). `final`: the key decides on the spot (a closing key, or a Zhuyin key
    /// outside the alphabet), so a pure-Zhuyin split with a tail gets theta. `closing`: theta against the all-digit split; else the best
    /// effective score, ties keeping the displayed digit count, else the larger tail.
    fn choose(out: &[Split], emitted: usize, prev_d: Option<usize>, closing: bool, is_final: bool) -> usize {
        let eff: Vec<f64> =
            out.iter().map(|s| s.score + if is_final && s.t > 0 && emitted + s.m == 0 { THETA } else { 0.0 }).collect();
        let zh: Vec<usize> = (0..out.len()).filter(|&i| out[i].t > 0).collect();
        let dg: Vec<usize> = (0..out.len()).filter(|&i| out[i].t == 0).collect();
        if closing && !zh.is_empty() && !dg.is_empty() {
            let mut best = zh[0];
            for &i in &zh[1..] {
                if eff[i] > eff[best] || (eff[i] == eff[best] && out[i].t > out[best].t) {
                    best = i;
                }
            }
            return if out[dg[0]].score > eff[best] { dg[0] } else { best };
        }
        let top = eff.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let tied: Vec<usize> = (0..out.len()).filter(|&i| eff[i] == top).collect();
        if let Some(&i) = tied.iter().find(|&&i| prev_d.is_some_and(|p| emitted + out[i].m == p)) {
            return i;
        }
        let mut best = tied[0];
        for &i in &tied[1..] {
            if out[i].t > out[best].t {
                best = i;
            }
        }
        best
    }
}
