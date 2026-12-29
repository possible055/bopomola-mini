use crate::Lexicon;
use crate::lm::{Lm, LmError, Profile};
use crate::storage::backing::AssetMode;
use crate::tinylm::rerank::learning::Learning;
use crate::tinylm::rerank::selection::pick_masked_penalized;
use crate::tinylm::{RerankContext, RerankLevel, TOPK, TinyLm, TinyLmError, valid_params};
use std::collections::HashSet;
use std::fmt;
use std::io::BufRead;
use std::path::Path;
use std::sync::Arc;

/// Weight of lc (P4d registered cell).
pub const MU: f64 = 0.5;
/// Softness of the gate g_i = sigmoid((ll_i - ll_0) / GATE_T) (P4d registered cell).
pub const GATE_T: f64 = 1.0;
/// gamma / mu: col = lc - GAMMA_PER_MU * k, i.e. gamma = mu / 2 (P4d: P4c's mu 0.5 cell).
pub const GAMMA_PER_MU: f64 = 0.5;
/// The fusion's (alpha, tau, delta) under the colloquial term at the standard strength: the chat cell confirmed for the 會意 SJ-SR-10-31M re-ranker
/// (BLP-20261012, confirm-blp1 on cjudge-3a; docs/spec/semantic-rerank.md §4.4). The three cells here are the chat fusion at each strength; the `.sjtl`
/// header's chat triples only back a col that is not finite.
pub const STANDARD: (f64, f64, f64) = (1.4, 2.0, 0.0);
/// The same at the conservative strength: selected on the chat tuning sets by the FUSE-2 rule (sr10-ship section 2a: S1 ctune and cvtune-clean-tw0
/// pooled, F 295 B 20 against the standard cell's F 422 B 78).
pub const CONSERVATIVE: (f64, f64, f64) = (1.2, 2.0, 1.0);
/// The same at the aggressive strength: the same cell as the standard one (docs/spec/semantic-rerank.md §4, "aggressive = the new standard").
pub const AGGRESSIVE: (f64, f64, f64) = (1.4, 2.0, 0.0);

/// The (alpha, tau, delta) of the fusion at `level` (docs/spec/semantic-rerank.md §4.4).
pub fn cell(level: RerankLevel) -> (f64, f64, f64) {
    match level {
        RerankLevel::Conservative => CONSERVATIVE,
        RerankLevel::Standard => STANDARD,
        RerankLevel::Aggressive => AGGRESSIVE,
    }
}

/// SHA-256 of the `.sjtl` the cells were measured with (會意 SJ-SR-10-31M: BLP-20261012 exported as int8 SJTL0006, left length 62, boundary K 4, with the
/// formal cells of docs/spec/semantic-rerank.md §4; data/tinylm.sjtl.sha256); the term applies to no other small model.
pub const PAIRED_TINYLM_SHA256: &str = "ee109fb284cbd5fea8db825752fec5b8a08deb6541d772dc682091e2c99c70d4";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColloquialError {
    /// The table file could not be read or is malformed.
    Table,
    /// A row of the base lexicon has a score that is not a number.
    Lexicon,
    /// `mcbpmf-data.txt` or `overlay-add.tsv` could not be read (an I/O error or text that is not UTF-8).
    Read,
}

impl fmt::Display for ColloquialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ColloquialError::Table => "cannot load the colloquial table (.sjlm)",
            ColloquialError::Lexicon => "mcbpmf-data.txt has a row whose score is not a number",
            ColloquialError::Read => "cannot read mcbpmf-data.txt or overlay-add.tsv",
        })
    }
}
impl std::error::Error for ColloquialError {}

/// The loaded table file, read-only afterwards: what engines share (`Engine::share`); the word sets of k are per engine (`Colloquial`).
pub struct ColloquialTable {
    lm: Lm,
    /// N + V + 1 of the table, V counting `<s>` and `</s>` (colloquial_ref.py `Table.n1`).
    pub(super) n1: f64,
}

impl ColloquialTable {
    /// The table at `path` read as a plain bigram (no classes, no Kneser-Ney, no trigram, whatever sits beside the file).
    pub fn load(path: &Path) -> Result<ColloquialTable, ColloquialError> {
        ColloquialTable::load_mode(path, AssetMode::MemoryFirst)
    }

    /// `load` in load mode `mode` (docs/spec/c-abi.md §5.6): with `AssetMode::SpeedFirst` the file is mapped whole for the table's life.
    pub fn load_mode(path: &Path, mode: AssetMode) -> Result<ColloquialTable, ColloquialError> {
        let lm = Lm::load_opts_mode(path, false, false, &[], mode).map_err(|_: LmError| ColloquialError::Table)?;
        // `Lm` has no vocabulary-size accessor: `identity().1` is V + 1 (the length of the word-offset table), so N + V + 1 is
        // N + identity().1.
        let n1 = lm.total() as f64 + lm.identity().1 as f64;
        Ok(ColloquialTable { lm, n1 })
    }

    #[cfg(test)]
    pub(crate) fn is_mapped(&self) -> bool {
        self.lm.is_mapped()
    }

    /// The table's model (`core_size` prints the bytes of its two built tables).
    #[cfg(test)]
    pub(crate) fn lm(&self) -> &Lm {
        &self.lm
    }
}

/// The words k counts: read off the lexicon the engine was built with (`Lexicon::is_overlay_only`), or a set built from the files
/// (`Colloquial::with_table`, tests and tools that have no lexicon).
enum OverlayMask {
    Bits(Arc<Lexicon>),
    Set(HashSet<String>),
}

pub struct Colloquial {
    table: Arc<ColloquialTable>,
    /// The words of overlay-add.tsv and of the packs the engine was built with (not names-add.tsv, not sandhi-add.tsv) that mcbpmf-data.txt
    /// lacks: the only words k counts, so the two full sets are never kept (keeping them cost about 10 MiB more peak RSS on a Mac, measured
    /// with 3 runs of `/usr/bin/time -l`).
    overlay_only: OverlayMask,
    /// SR-TW-C (research): the first word of a split scored by the table's unigram estimate instead of
    /// P(w | `<s>`). Off after `load` and in the engine; only the evaluation CLI's `--colloquial-first-unigram` turns it on.
    first_unigram: bool,
    /// SR-TW-M: the first word scored by the unigram estimate only when the table has no
    /// `<s>` bigram for it (a word seen at the start keeps P(w | `<s>`)). Off after `load`; the shipping setting turns it on
    /// (docs/spec/semantic-rerank.md §4.4): `Engine::load_colloquial` and the evaluation CLI's default, whose research flag
    /// `--colloquial-no-unseen-start-unigram` turns it off.
    unseen_start_unigram: bool,
}

impl Colloquial {
    /// The table at `table` read as a plain bigram (no classes, no Kneser-Ney, no trigram, whatever sits beside the file), and the set of
    /// k, with the filters of reference/proto/colloquial_ref.py `word_sets`: base rows (`base_text`,
    /// mcbpmf-data.txt) have three whitespace fields, no `#` / `_` first character, one syllable per character, and a numeric score (a row
    /// whose score is not a number is an error, as in the engine); overlay rows (`overlay`, overlay-add.tsv, read line by line, then
    /// `pack_rows`, the pack rows the engine was built with) are tab lines with exactly four fields.
    ///
    /// Memory: only the words that are in the overlay and not in the base are kept. The base words are a short-lived set that borrows
    /// from `base_text`, and the 17 MB overlay file is never held as text (peak RSS with the table: +27 to +30 MiB on a Mac before this,
    /// +16 to +21 MiB after; 3 runs each, `/usr/bin/time -l`).
    pub fn load(
        table: &Path,
        base_text: &str,
        overlay: impl BufRead,
        pack_rows: Option<&str>,
    ) -> Result<Colloquial, ColloquialError> {
        Colloquial::with_table(Arc::new(ColloquialTable::load(table)?), base_text, overlay, pack_rows)
    }

    /// `load` on a table already loaded: only the word sets of k are built (from `base_text`, `overlay` and `pack_rows`, as `load` reads them).
    pub fn with_table(
        table: Arc<ColloquialTable>,
        base_text: &str,
        overlay: impl BufRead,
        pack_rows: Option<&str>,
    ) -> Result<Colloquial, ColloquialError> {
        let mut base: HashSet<&str> = HashSet::new();
        for l in base_text.lines() {
            let f: Vec<&str> = l.split_whitespace().collect();
            if l.starts_with(['#', '_']) || f.len() != 3 || f[1].chars().count() != f[0].split('-').count() {
                continue;
            }
            f[2].parse::<f64>().map_err(|_| ColloquialError::Lexicon)?;
            base.insert(f[1]);
        }
        let mut overlay_only = HashSet::new();
        let take = |set: &mut HashSet<String>, l: &str| {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() == 4 && !base.contains(f[1]) {
                set.insert(f[1].to_string());
            }
        };
        for l in overlay.lines() {
            take(&mut overlay_only, &l.map_err(|_| ColloquialError::Read)?);
        }
        pack_rows.unwrap_or("").lines().for_each(|l| take(&mut overlay_only, l));
        Ok(Colloquial {
            table,
            overlay_only: OverlayMask::Set(overlay_only),
            first_unigram: false,
            unseen_start_unigram: false,
        })
    }

    /// `load` on a table already loaded, with the word sets of k read off `lex` (`Lexicon::is_overlay_only`): no file is read, so the lexicon
    /// must be the one the engine (or the evaluation CLI) runs on, built with the same packs.
    pub fn with_table_lexicon(table: Arc<ColloquialTable>, lex: Arc<Lexicon>) -> Colloquial {
        Colloquial { table, overlay_only: OverlayMask::Bits(lex), first_unigram: false, unseen_start_unigram: false }
    }

    /// `with_table_lexicon` on the table at `table`.
    pub fn load_with_lexicon(table: &Path, lex: Arc<Lexicon>) -> Result<Colloquial, ColloquialError> {
        Colloquial::load_with_lexicon_mode(table, lex, AssetMode::MemoryFirst)
    }

    /// `load_with_lexicon` with the table read in load mode `mode` (`ColloquialTable::load_mode`; the evaluation CLI's `--asset-mode`).
    pub fn load_with_lexicon_mode(
        table: &Path,
        lex: Arc<Lexicon>,
        mode: AssetMode,
    ) -> Result<Colloquial, ColloquialError> {
        Ok(Colloquial::with_table_lexicon(Arc::new(ColloquialTable::load_mode(table, mode)?), lex))
    }

    /// `load` with the base lexicon and the overlay read from `lexicon_dir` (`mcbpmf-data.txt`, `overlay-add.tsv`): the one place the engine
    /// (`Engine::load_colloquial`) and the evaluation CLI (`--colloquial-core`) build the word sets of k, so they cannot differ.
    /// `pack_rows` is the pack rows the caller's lexicon was built with.
    pub fn load_from_dir(
        table: &Path,
        lexicon_dir: &Path,
        pack_rows: Option<&str>,
    ) -> Result<Colloquial, ColloquialError> {
        let base = std::fs::read_to_string(lexicon_dir.join("mcbpmf-data.txt")).map_err(|_| ColloquialError::Read)?;
        let overlay = std::fs::File::open(lexicon_dir.join("overlay-add.tsv")).map_err(|_| ColloquialError::Read)?;
        Colloquial::load(table, &base, std::io::BufReader::new(overlay), pack_rows)
    }

    /// The loaded table file, to share with another engine's `Colloquial` (`with_table`).
    pub fn table(&self) -> &Arc<ColloquialTable> {
        &self.table
    }

    /// SHA-256 (hex) of the table file.
    pub fn sha256(&self) -> &str {
        self.table.lm.sha256()
    }

    /// Turn the SR-TW-C first-word estimate on or off (`first_unigram`; off after `load`).
    pub fn set_first_unigram(&mut self, on: bool) {
        self.first_unigram = on;
    }

    /// Whether the SR-TW-C first-word estimate is on.
    pub fn first_unigram(&self) -> bool {
        self.first_unigram
    }

    /// Turn the SR-TW-M first-word estimate on or off (`unseen_start_unigram`; off after `load`, on in the shipping setting).
    pub fn set_unseen_start_unigram(&mut self, on: bool) {
        self.unseen_start_unigram = on;
    }

    /// Whether the SR-TW-M first-word estimate is on.
    pub fn unseen_start_unigram(&self) -> bool {
        self.unseen_start_unigram
    }

    /// lc: sum of log10 P(w_i | w_{i-1}) from `<s>`, plus log10 P(`</s>` | w_k). P backs off to the table's own (c(w) + 1) / (N + V + 1)
    /// (0 for a word outside the table); the end term backs off to the table's end-of-sentence rate (`Lm::eos`, lam 1). With `first_unigram`
    /// the first word's term is that back-off estimate (c(w) + 1) / (N + V + 1) itself, not P(w | `<s>`); with `unseen_start_unigram` the same
    /// holds only for a first word the table has no `<s>` bigram for (`Lm::has_bigram`). The other terms are unchanged.
    pub fn lc<S: AsRef<str>>(&self, words: &[S]) -> f64 {
        let (lm, n1) = (&self.table.lm, self.table.n1);
        let (mut prev, mut tot) = ("<s>", 0.0);
        for (i, w) in words.iter().enumerate() {
            let w = w.as_ref();
            let pb = (lm.count(w) as f64 + 1.0) / n1;
            tot += if i == 0 && (self.first_unigram || (self.unseen_start_unigram && !lm.has_bigram(prev, w))) {
                pb
            } else {
                lm.prob(prev, w, pb)
            }
            .log10();
            prev = w;
        }
        tot + lm.eos(1.0, prev)
    }

    /// k: words of the split in the overlay set and not in the base lexicon, repeats counted.
    pub fn k<S: AsRef<str>>(&self, words: &[S]) -> usize {
        let only = |w: &str| match &self.overlay_only {
            OverlayMask::Bits(lex) => lex.is_overlay_only(w),
            OverlayMask::Set(set) => set.contains(w),
        };
        words.iter().filter(|w| only(w.as_ref())).count()
    }

    /// col = lc - GAMMA_PER_MU * k (the P4d colloquial score of one candidate's word split).
    pub fn col<S: AsRef<str>>(&self, words: &[S]) -> f64 {
        self.lc(words) - GAMMA_PER_MU * self.k(words) as f64
    }
}

/// 1 / (1 + e^-x) without overflow for large |x| (colloquial_ref.py `sigmoid`).
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// The fused small-model scores of one n-best list: ll_eff_i = ll_i + g_i * (MU / alpha) * (col_i - col_0) with
/// g_i = sigmoid((ll_i - ll_0) / GATE_T), `alpha` being the level's. The weight of the term in the fused score (alpha * ll_eff) is MU * g_i *
/// (col_i - col_0) whatever alpha is. Candidate 0 is the anchor (its own term is 0), and the gate reads ll_0, never ll_i alone.
pub fn fuse(ll: &[f64], col: &[f64], alpha: f64) -> Vec<f64> {
    (0..ll.len()).map(|i| ll[i] + sigmoid((ll[i] - ll[0]) / GATE_T) * (MU / alpha) * (col[i] - col[0])).collect()
}

/// Whether the term is used for a rerank (docs/spec/semantic-rerank.md §4, §4.4): the chat profile,
/// any of the three strengths (so no level parameter; each strength has its own `cell`) and the small model the registered cells were measured with (`PAIRED_TINYLM_SHA256`).
/// The fourth condition, a loaded table, is the caller having one. The engine (per job) and the evaluation CLI both decide with this function;
/// the CLI's `--tinylm-paired` (evaluation only) takes the model condition as met and keeps the profile one.
pub fn applies(profile: Profile, model: &TinyLm) -> bool {
    profile == Profile::Chat && model.file_sha256() == PAIRED_TINYLM_SHA256
}

/// The index `rerank_colloquial` chooses: `pick` over the fused scores with `cell`, the level's (alpha, tau, delta) (never the `.sjtl`
/// header's). `ng`, `ll` and `col` are the first candidates of one n-best list, in the n-gram order: ll_eff_i = `fuse`.
pub fn fused_pick(ng: &[f64], ll: &[f64], col: &[f64], cell: (f64, f64, f64), masked: &[bool], learn: &[f64]) -> usize {
    fused_pick_penalized(ng, ll, col, cell, masked, learn, &[])
}

/// Like [`fused_pick`], applying `GAMMA_SPLIT` penalty per broken curated span (`broken`).
#[allow(clippy::too_many_arguments)]
pub fn fused_pick_penalized(
    ng: &[f64],
    ll: &[f64],
    col: &[f64],
    cell: (f64, f64, f64),
    masked: &[bool],
    learn: &[f64],
    broken: &[u16],
) -> usize {
    let (alpha, tau, delta) = cell;
    pick_masked_penalized(ng, &fuse(ll, col, alpha), alpha, tau, delta, masked, learn, broken)
}

/// `fused_pick` with `cell`, unless a col is not finite (a word the table scores as log10 0, or a NaN): then no colloquial term at all, the plain
/// `pick` with `plain` (the `.sjtl` header's alpha, tau, delta of the same level), so an infinity or NaN never decides.
pub fn guarded_pick(
    ng: &[f64],
    ll: &[f64],
    col: &[f64],
    cell: (f64, f64, f64),
    plain: (f64, f64, f64),
    masked: &[bool],
    learn: &[f64],
) -> usize {
    guarded_pick_penalized(ng, ll, col, cell, plain, masked, learn, &[])
}

/// Like [`guarded_pick`], applying `GAMMA_SPLIT` penalty per broken curated span (`broken`) in both the fused path and the non-finite `col` fallback.
#[allow(clippy::too_many_arguments)]
pub fn guarded_pick_penalized(
    ng: &[f64],
    ll: &[f64],
    col: &[f64],
    cell: (f64, f64, f64),
    plain: (f64, f64, f64),
    masked: &[bool],
    learn: &[f64],
    broken: &[u16],
) -> usize {
    if col.iter().all(|c| c.is_finite()) {
        return fused_pick_penalized(ng, ll, col, cell, masked, learn, broken);
    }
    let (alpha, tau, delta) = plain;
    pick_masked_penalized(ng, ll, alpha, tau, delta, masked, learn, broken)
}

impl TinyLm {
    /// `rerank` with the colloquial term (docs/spec/semantic-rerank.md §4, §4.4): the same first `TOPK`
    /// candidates and `ll_many`, then col_i = `co.col(words[i])` for the word split of each candidate, ll_eff = `colloquial::fuse(ll, col, alpha)`, and
    /// `pick` with `colloquial::cell(level)`, the level's registered alpha, tau and delta, not the file's. A col that is not finite drops the term for this call: the plain `pick` with the file's chat triple of the same
    /// `level` (`colloquial::guarded_pick`). `masked` masks the candidates as in `rerank`, in the fused pick and in its fallback. The engine
    /// and the evaluation CLI both call this one function. Returns the chosen index and the raw LLs, as `rerank` does.
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_colloquial(
        &self,
        ng: &[f64],
        cands: &[&str],
        words: &[Vec<&str>],
        key: &str,
        co: &Colloquial,
        level: RerankLevel,
        masked: &[bool],
        learn: &Learning,
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_colloquial_inner(
            ng,
            cands,
            words,
            key,
            co,
            level,
            masked,
            learn,
            &[],
            true,
            RerankContext::default(),
        )
    }

    /// Like [`TinyLm::rerank_colloquial`], passing precomputed `broken_curated_counts` for anti-split soft margin (`GAMMA_SPLIT`).
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_colloquial_with_broken(
        &self,
        ng: &[f64],
        cands: &[&str],
        words: &[Vec<&str>],
        key: &str,
        co: &Colloquial,
        level: RerankLevel,
        masked: &[bool],
        learn: &Learning,
        broken: &[u16],
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_colloquial_inner(
            ng,
            cands,
            words,
            key,
            co,
            level,
            masked,
            learn,
            broken,
            true,
            RerankContext::default(),
        )
    }

    /// Like [`TinyLm::rerank_colloquial`], but never skips the forward pass on confident spans so callers such as `--tinylm-scores` always get `ll`.
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_colloquial_with_ll(
        &self,
        ng: &[f64],
        cands: &[&str],
        words: &[Vec<&str>],
        key: &str,
        co: &Colloquial,
        level: RerankLevel,
        masked: &[bool],
        learn: &Learning,
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_colloquial_inner(
            ng,
            cands,
            words,
            key,
            co,
            level,
            masked,
            learn,
            &[],
            false,
            RerankContext::default(),
        )
    }

    /// Like [`TinyLm::rerank_colloquial_with_ll`], passing precomputed `broken_curated_counts` for anti-split soft margin (`GAMMA_SPLIT`).
    #[allow(clippy::too_many_arguments)]
    pub fn rerank_colloquial_with_ll_broken(
        &self,
        ng: &[f64],
        cands: &[&str],
        words: &[Vec<&str>],
        key: &str,
        co: &Colloquial,
        level: RerankLevel,
        masked: &[bool],
        learn: &Learning,
        broken: &[u16],
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        self.rerank_colloquial_inner(
            ng,
            cands,
            words,
            key,
            co,
            level,
            masked,
            learn,
            broken,
            false,
            RerankContext::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rerank_colloquial_inner(
        &self,
        ng: &[f64],
        cands: &[&str],
        words: &[Vec<&str>],
        key: &str,
        co: &Colloquial,
        level: RerankLevel,
        masked: &[bool],
        learn: &Learning,
        broken: &[u16],
        skip_confident: bool,
        context: RerankContext,
    ) -> Result<(usize, Option<Vec<f64>>), TinyLmError> {
        let n = cands.len().min(ng.len()).min(words.len()).min(TOPK);
        if n < 2 {
            return Ok((0, None));
        }
        if cands[..n].iter().any(|c| c.chars().count() > self.max_rerank_cand_len()) {
            return Err(TinyLmError::TooLong);
        }
        let col: Vec<f64> = words[..n].iter().map(|w| co.col(w)).collect();
        let plain = self.params(Profile::Chat, level);
        let c = cell(level);
        let eff_tau = if col.iter().all(|c| c.is_finite()) { c.1 } else { plain.1 };
        if skip_confident && ng[0] - ng[1] >= eff_tau && !learn.b.iter().take(n).any(|&x| x != 0.0) {
            return Ok((0, None));
        }
        let Some(ll) = self.rerank_ll_at(&cands[..n], key, context)? else { return Ok((0, None)) };
        let term = learn.term(&ll);
        Ok((guarded_pick_penalized(&ng[..n], &ll, &col, c, plain, masked, &term, broken), Some(ll)))
    }

    /// PROP-3AB-RERANK-PRED (docs/spec/semantic-rerank.md §6.1): whether `rerank_inner` (`colloquial` `None`, with `params`) or
    /// `rerank_colloquial_inner` (`Some((co, words))`, at `level`) is sure to return `Ok((0, None))` without the forward pass for a stretch with
    /// n-gram scores `ng`, SINIT weights `b` and candidates of `char_lens` characters, so the engine need not make a job for it. The same `n`,
    /// gate and `eff_tau` as those two functions; `false` (make the job) for invalid `params` or an overlong candidate (`TooLong`
    /// stays the job's). The comparison is the functions' own `ng[0] - ng[1] >= eff_tau`: a NaN gap or any non-zero (or NaN) weight is never a
    /// skip, and tau = +inf skips only a gap of +inf (as `rerank_inner` does).
    pub(crate) fn stretch_skips_confident(
        &self,
        ng: &[f64],
        b: &[f64],
        char_lens: &[usize],
        params: (f64, f64, f64),
        colloquial: Option<(&Colloquial, &[Vec<&str>])>,
        level: RerankLevel,
    ) -> bool {
        if !valid_params(params) {
            return false;
        }
        let n = match colloquial {
            Some((_, words)) => ng.len().min(char_lens.len()).min(words.len()).min(TOPK),
            None => ng.len().min(char_lens.len()).min(TOPK),
        };
        if n < 2 {
            return true;
        }
        if char_lens[..n].iter().any(|&len| len > self.max_rerank_cand_len()) {
            return false;
        }
        let eff_tau = match colloquial {
            Some((co, words)) if words[..n].iter().all(|w| co.col(w).is_finite()) => cell(level).1,
            Some(_) => self.params(Profile::Chat, level).1,
            None => params.1,
        };
        b.iter().take(n).all(|&x| x == 0.0) && ng[0] - ng[1] >= eff_tau
    }
}
