use crate::digits::{
    Decision, DigitSums, DigitTable, DigitWords, Legal, MAX_BUF, MAX_COMP_PREFIX_CHARS, PlainReuse, Scorer,
};
use crate::engine::composition::{EN_WORD_KEY, LmState, Pred};
use crate::engine::{Engine, EngineError, Layout, Output};
use crate::learn::{PUNCT_PREFIX, context_key, digit_of, is_han};
use crate::lm::{Profile, history};
use std::path::Path;
use std::sync::Arc;

/// A run of digit-alphabet keys (docs/spec/english-mixed.md §7.1 "串").
#[derive(Clone)]
pub(in crate::engine) struct DRun {
    /// The history word of the text before the run (`lm::history(context_key(..))`, `<s>` for none), fixed when the run starts.
    pub ctx: String,
    /// Keys already tokens in the composition (they are digits).
    pub emitted: Vec<char>,
    /// Keys not yet tokens, at most `MAX_BUF`.
    pub buf: Vec<char>,
    /// How many of the buffered keys show as digits (the rest are the tail).
    pub m: usize,
}

/// The digit tokens a run just made, right before the cursor, that the syllable typed behind them may take back at its closing key
/// (docs/spec/english-mixed.md §7.4 "待歸鍵"). Lives for one key.
pub(in crate::engine) struct Late {
    /// The keys of those tokens in typed order (the last is next to the cursor): at most two, each in a column of its own.
    pub keys: Vec<char>,
    /// The run's digit keys before them (already tokens, or made by the same key).
    pub before: Vec<char>,
    /// The run's context.
    pub ctx: String,
    /// True when `before` is empty, `keys` has a single digit-row key, and the following syllable later typed that exact same key again
    /// (docs/spec/english-mixed.md §7.4, issue #382): eligible for same-syllable duplicate absorption at the closing key.
    pub dup: bool,
}

/// One rejoin test the engine made at a closing key, for the golden test of the inputs (test and tool hook): what it handed to `Scorer::late_decision` and got back.
#[derive(Clone, PartialEq)] // no Debug: holds input text (R2)
pub struct LateEvent {
    pub ctx: String,
    pub before: String,
    pub keys: String,
    pub pend: String,
    pub closing: char,
    pub rho: f64,
    pub rho_sym: f64,
    pub result: (Option<usize>, bool, Option<f64>, Option<f64>),
}

/// What is built once per (lexicon, model): the legal tails and the best entry of every word the table can name.
pub(in crate::engine) struct DigitCache {
    pub(in crate::engine) key: (usize, (u64, usize, usize)),
    pub legal: Legal,
    pub words: DigitWords,
    /// What the digit-context `lp_z` reads of the table over this index (contract slowkey-1 §1.2).
    pub sums: DigitSums,
}

/// The other reading of the digit keys that a window can end with (docs/spec/english-mixed.md §7.7).
pub(in crate::engine) enum DigitAlt {
    /// The syllable that just closed has these digit keys instead.
    Digits(String),
    /// The last `n` digit tokens could have been this syllable.
    Syllable { n: usize, syl: String },
}

/// One scoring call, for the golden test of the scores (test and tool hook).
#[derive(Clone, PartialEq)] // no Debug: holds input text (R2)
pub struct DigitEvent {
    pub ctx: String,
    pub buf: String,
    pub flush: usize,
    pub splits: Vec<(usize, usize, f64)>,
    pub choice: Option<(usize, usize)>,
    /// Scoring calls of this run (this one included) that walked the kept successor list instead of the context's row (contract digits-plain-reuse §1 step 1).
    pub reuse_hits: u32,
}

pub(in crate::engine) fn full_width(d: char) -> char {
    match d {
        '0'..='9' => char::from_u32('０' as u32 + (d as u32 - '0' as u32)).unwrap_or(d),
        '.' => '．',
        '/' => '／',
        '-' => '－',
        _ => d,
    }
}

/// Everything a scoring call needs, owned (so the engine can be changed while it is held).
pub(in crate::engine) struct DigitEnv {
    pub st: LmState,
    pub table: Arc<DigitTable>,
    pub cache: Arc<DigitCache>,
    pub profile: Profile,
    /// `Some((rho, rho_sym))` while the reversal guard is on: the tails read in column order and the rejoin of late keys (docs/spec/english-mixed.md §7.3, §7.4).
    pub reorder: Option<(f64, f64)>,
    /// False: the plain-context `lp_z` walks the whole successor row (test hook `Engine::set_digits_reuse`).
    pub reuse_on: bool,
}

impl DigitEnv {
    pub fn scorer(&self) -> Scorer<'_> {
        Scorer {
            table: &self.table,
            lm: &self.st.lm,
            idx: self.st.capped.predict_index(&self.st.lm),
            legal: &self.cache.legal,
            sums: &self.cache.sums,
            cfg: self.st.lm.scoring(self.profile),
        }
    }

    /// `r` as `decide` takes it: emptied when it was built under another model, lexicon or profile than this scoring call's.
    pub fn reuse<'r>(&self, r: &'r mut PlainReuse) -> &'r mut PlainReuse {
        r.bind(&self.st.lm, &self.st.capped, self.profile, self.reuse_on);
        r
    }
}

pub(in crate::engine) fn token_reading(k: char) -> String {
    format!("{PUNCT_PREFIX}{k}")
}

impl Engine {
    /// True when the open digit run is visually in S1 (unfinished Zhuyin tail only, no emitted or buffered digits shown).
    pub(in crate::engine) fn drun_is_s1(&self) -> bool {
        self.drun.as_ref().is_some_and(|r| r.emitted.is_empty() && r.m == 0 && self.pend.iter().any(Option::is_some))
    }

    /// docs/spec/english-mixed.md §1.2: the shared English-mixing switch, no abbreviation composer, the standard layout, and the two things the
    /// scores need (the table and a model). Without them every key is the key of the slice before.
    pub(in crate::engine) fn digits_active(&self) -> bool {
        self.english && !self.abbr && self.layout == Layout::Standard && self.digit_table.is_some() && self.lm.is_some()
    }

    /// Test and tool hook: the table (shared across engines), or none.
    #[doc(hidden)]
    pub fn set_digit_table(&mut self, table: Option<Arc<DigitTable>>) {
        self.catch_up_pred(); // docs/spec/prediction.md §12.4: the digit table is read by the row (`digits_active`, the digit queries) and the row stays; an owed row is computed first
        self.digit_table = table;
        self.digit_cache = None;
    }

    /// Test and tool hook: read `digits.tsv` at `path`; false (nothing changes) when it is missing or malformed.
    #[doc(hidden)]
    pub fn load_digits(&mut self, path: &Path) -> bool {
        let Some(t) = std::fs::read_to_string(path).ok().and_then(|t| DigitTable::parse(&t)) else { return false };
        self.set_digit_table(Some(Arc::new(t)));
        true
    }

    /// Test hook: the readings of the composition's units (`_punct_2` for a digit token).
    #[doc(hidden)]
    pub fn digits_syls(&self) -> Vec<String> {
        self.syls.clone()
    }

    /// Simulator hook: digit keys of the run after the latest `key()` that show as digits (the run's keys, flushed ones included;
    /// the run that key ended counts as it ended). 0 when no run was touched. Cleared at the start of every `key()`.
    #[doc(hidden)]
    pub fn digits_shown(&self) -> usize {
        self.d_shown
    }

    /// Simulator hook: the symbols of the open run's buffered keys in typing order (the keys the person typed for the unfinished
    /// syllable, whichever way they are shown); `None` without a run.
    #[doc(hidden)]
    pub fn digits_typed(&self) -> Option<Vec<char>> {
        self.drun.as_ref().map(|r| r.buf.iter().filter_map(|&k| Layout::Standard.symbol_of(k).map(|x| x.1)).collect())
    }

    /// Simulator hook: digit tokens that the latest `key()` put into the composition. Cleared at the start of every `key()`.
    #[doc(hidden)]
    pub fn digits_emitted(&self) -> usize {
        self.d_emitted
    }

    /// Test hook: whether the open run keeps the successor list of its first symbol for the keys that follow (default on; off, every plain-context `lp_z` walks the whole row).
    #[doc(hidden)]
    pub fn set_digits_reuse(&mut self, on: bool) {
        self.digit_reuse = on;
    }

    /// Test hook: how many scoring calls of the open run walked the kept list, and the longest list it kept; `None` without a run.
    #[doc(hidden)]
    pub fn digits_reuse_stats(&self) -> Option<(u32, usize)> {
        self.drun.as_ref().map(|_| (self.d_reuse.hits, self.d_reuse.max_kept))
    }

    /// Golden-test hook: record (and take) the scoring calls.
    #[doc(hidden)]
    pub fn set_digits_trace(&mut self, on: bool) {
        self.dtrace = on.then(Vec::new);
    }

    #[doc(hidden)]
    pub fn take_digits_trace(&mut self) -> Vec<DigitEvent> {
        self.dtrace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Test and tool hook: record (and take) the rejoin tests of the late tokens (what the engine handed to `Scorer::late_decision`, and what came back).
    #[doc(hidden)]
    pub fn set_late_trace(&mut self, on: bool) {
        self.ltrace = on.then(Vec::new);
    }

    #[doc(hidden)]
    pub fn take_late_trace(&mut self) -> Vec<LateEvent> {
        self.ltrace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Test hook: the keys of the late tokens the latest `key()` left (docs/spec/english-mixed.md §7.4), typed order; empty when there are none.
    #[doc(hidden)]
    pub fn late_keys(&self) -> String {
        self.late.as_ref().map(|l| l.keys.iter().collect()).unwrap_or_default()
    }

    /// Test and tool hook: `Scorer::late_decision` on the engine's model, table and lexicon (the golden test calls it with the golden's inputs).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn late_decision(
        &mut self,
        ctx: &str,
        before: &str,
        keys: &str,
        pend: &str,
        closing: char,
        rho: f64,
        rho_sym: f64,
    ) -> Option<(Option<usize>, bool, Option<f64>, Option<f64>)> {
        let denv = self.digit_env()?;
        let (b, k, p): (Vec<char>, Vec<char>, Vec<char>) =
            (before.chars().collect(), keys.chars().collect(), pend.chars().collect());
        Some(denv.scorer().late_decision(ctx, &b, &k, &p, closing, rho, rho_sym))
    }

    /// Tool hook (the reversal-digits measurement's `--rho`): the two penalties of `decide`'s column-order reading and of the rejoin test, which are the constants
    /// `digits::RHO` and `digits::RHO_SYM` in an engine nothing has set.
    #[doc(hidden)]
    pub fn set_reorder_penalty(&mut self, rho: f64, rho_sym: f64) {
        self.reorder = (rho, rho_sym);
    }

    /// Tool hook (`--rho-comp`): overrides `digits::RHO_COMP` for A5 compound-word continuation on this engine.
    #[doc(hidden)]
    pub fn set_rho_comp(&mut self, rho_comp: f64) {
        self.rho_comp = rho_comp;
    }

    /// Preceding Han prefix extraction for A5 compound continuation (`CompCtx`; only built when B1 `digit_reorder_zhuyin_first` is on): returns `(trailing_han, han_units_match)` when `text_before(cursor)`
    /// ends with `1..=MAX_COMP_PREFIX_CHARS` Han characters, or `None` when no Han character precedes the cursor.
    pub(in crate::engine) fn comp_prefix_match(&self) -> Option<(Vec<char>, [bool; MAX_COMP_PREFIX_CHARS])> {
        let chars: Vec<char> = self.display.chars().collect();
        let at = (0..self.cursor).map(|i| self.token_width(i)).sum::<usize>().min(chars.len());
        let prefix_text = self.text_before(self.cursor);
        let mut trailing_han: Vec<char> =
            prefix_text.chars().rev().take_while(|&c| is_han(c)).take(MAX_COMP_PREFIX_CHARS).collect();
        if trailing_han.is_empty() {
            return None;
        }
        trailing_han.reverse();
        let mut han_units_match = [false; MAX_COMP_PREFIX_CHARS];
        let len = trailing_han.len();
        for k in 1..=len {
            if self.cursor >= k
                && at >= k
                && (self.cursor - k..self.cursor).all(|i| !self.is_punct(i))
                && chars[at - k..at] == trailing_han[len - k..]
            {
                han_units_match[k - 1] = true;
            }
        }
        Some((trailing_han, han_units_match))
    }

    /// The table, the model and what is built from them (once per lexicon and model); `None` when the feature has no data.
    pub(in crate::engine) fn digit_env(&mut self) -> Option<DigitEnv> {
        let (st, table) = (self.lm.clone()?, self.digit_table.clone()?);
        let key = (Arc::as_ptr(&st.capped) as usize, st.lm.identity());
        let reorder = self.english_reversal_guard.then_some(self.reorder);
        if let Some(c) = self.digit_cache.clone().filter(|c| c.key == key) {
            return Some(DigitEnv { st, table, cache: c, profile: self.profile, reorder, reuse_on: self.digit_reuse });
        }
        let idx = st.capped.predict_index(&st.lm);
        let legal = st.capped.legal(&st.lm);
        let words = idx.digit_words_shared_sharded(&table.all_words_sharded());
        let sums = DigitSums::build(&table, idx, &words, &st.lm);
        let cache = Arc::new(DigitCache { key, legal, words, sums });
        self.digit_cache = Some(cache.clone());
        Some(DigitEnv { st, table, cache, profile: self.profile, reorder, reuse_on: self.digit_reuse })
    }

    /// The text before the cursor as the context sees it: the left context and the display up to the cursor.
    pub(in crate::engine) fn text_before(&self, units: usize) -> String {
        let chars: Vec<char> = self.display.chars().collect();
        let at = (0..units).map(|i| self.token_width(i)).sum::<usize>().min(chars.len());
        format!("{}{}", self.left, chars[..at].iter().collect::<String>())
    }

    /// `lm::history(context_key(text))` as an owned string (`<s>` for none).
    pub(in crate::engine) fn history_of(&self, st: &LmState, text: &str) -> String {
        let key = context_key(text);
        history(if key == crate::learn::SENTINEL { "" } else { &key }, &st.lm).to_string()
    }

    /// The run's context when it starts at the cursor.
    pub(in crate::engine) fn run_ctx(&self, st: &LmState) -> String {
        self.history_of(st, &self.text_before(self.cursor))
    }

    /// docs/spec/english-mixed.md §7.6: the history word `v` of the digit context at the cursor start, or `None` when the text before the cursor does not
    /// end in digits. An open run says so by its own counts and its `ctx`; without one, the digit tokens left of the cursor do, with the
    /// text before the first of them as the context.
    pub(in crate::engine) fn digit_pred_v(&self, st: &LmState) -> Option<String> {
        if !self.digits_active() {
            return None;
        }
        if let Some(r) = &self.drun {
            return (r.emitted.len() + r.m >= 1).then(|| r.ctx.clone());
        }
        let group = (0..self.cursor).rev().take_while(|&i| digit_of(&self.syls[i]).is_some()).count();
        (group > 0).then(|| self.history_of(st, &self.text_before(self.cursor - group)))
    }

    /// The keys as digit tokens at the cursor, one unit each. Returns what a unit that reaches `MAX_SYLLABLES` sent, if it did. The previous key's tail is not part
    /// of that commit (`take_commit` sends what `shown` shows, unfinished symbols included): it is dropped first, and every caller sets
    /// the tail it wants after this call (`set_pend_from`, `clear_pend`, or `apply_pred_at` which clears it).
    pub(in crate::engine) fn emit_tokens(&mut self, keys: &[char]) -> Result<String, EngineError> {
        if !keys.is_empty() {
            self.clear_pend();
        }
        let mut commit = String::new();
        for &k in keys {
            self.d_emitted += 1;
            commit.push_str(&self.insert_token(token_reading(k), Some(self.width_of(k).to_string()), None)?.commit);
        }
        Ok(commit)
    }

    /// The unfinished syllable is the keys `tail` (mirrored in the columns and the shadow); none clears it.
    pub(in crate::engine) fn set_pend_from(&mut self, tail: &[char]) {
        self.clear_pend();
        for &k in tail {
            if let Some((col, sym)) = Layout::Standard.symbol_of(k) {
                self.shadow_push(k, col);
                self.pend[col] = Some(sym);
            }
        }
    }

    pub(in crate::engine) fn trace(&mut self, run: &DRun, flush: usize, dec: &Decision) {
        if let Some(t) = &mut self.dtrace {
            t.push(DigitEvent {
                ctx: run.ctx.clone(),
                buf: run.buf.iter().collect(),
                flush,
                splits: dec.splits.iter().map(|s| (s.m, s.t, s.score)).collect(),
                choice: dec.pick.map(|i| (dec.splits[i].m, dec.splits[i].t)),
                reuse_hits: self.d_reuse.hits,
            });
        }
    }

    /// (m, t) of the pick; with no legal split at all (not reachable for a key of the alphabet) every key is a digit.
    pub(in crate::engine) fn picked(dec: &Decision, n: usize) -> (usize, usize) {
        dec.pick.map_or((n, 0), |i| (dec.splits[i].m, dec.splits[i].t))
    }

    /// The buffered keys become tokens and the run ends (a setting that ends English mixing, `reset(Commit)`, a boundary key). Returns what a
    /// unit that reaches `MAX_SYLLABLES` sent and whether there was a run.
    pub(in crate::engine) fn digit_flush(&mut self) -> Result<(String, bool), EngineError> {
        self.digit_end(false)
    }

    /// `digit_flush`, or (`by_screen`, docs/spec/english-mixed.md §7.5) the run ends as the screen shows it: the first `m` keys become tokens and the tail
    /// stays the unfinished syllable (`pend`); with no tail that is the same as flushing everything.
    pub(in crate::engine) fn digit_end(&mut self, by_screen: bool) -> Result<(String, bool), EngineError> {
        self.last_digits = None; // docs/spec/english-mixed.md §7.7: the other reading of a syllable that closed goes with a setting that ends the feature
        let Some(run) = self.drun.take() else { return Ok((String::new(), false)) };
        let m = if by_screen { run.m.min(run.buf.len()) } else { run.buf.len() };
        let commit = self.emit_tokens(&run.buf[..m])?;
        self.d_shown = run.emitted.len() + m;
        self.set_pend_from(&run.buf[m..]);
        self.pred_dirty = true;
        Ok((commit, true))
    }

    /// `set_english(false)` and `set_abbreviation(true)`: the flushed digits first in the commit, the row recomputed for what stands now.
    pub(in crate::engine) fn settle_with(&mut self, (commit, had_run): (String, bool)) -> Result<Output, EngineError> {
        if had_run {
            self.recompute_pred();
        } else if self.layout == Layout::Standard {
            self.pred.retain(|p| p.key != EN_WORD_KEY);
        }
        let mut o = self.settle_run()?;
        o.commit.insert_str(0, &commit);
        Ok(o)
    }

    /// A row item is chosen while a run is open (docs/spec/english-mixed.md §7.6): the buffered keys that show as digits become tokens (the item starts
    /// behind them), the tail is consumed like `pend`. Returns what a unit that reaches `MAX_SYLLABLES` sent.
    pub(in crate::engine) fn digit_pre_pick(&mut self, p: &mut Pred) -> Result<String, EngineError> {
        let Some(run) = self.drun.take() else { return Ok(String::new()) };
        let mut commit = String::new();
        if run.m > 0 {
            commit = self.emit_tokens(&run.buf[..run.m])?;
            p.start = self.cursor; // only the cursor start is queried while digits are buffered
            // The item was keyed under the word before the buffered digits; behind digit tokens that is SENTINEL (the digits are not
            // Han), which is how `recompute_pred` keys an item once they are tokens.
            p.key = context_key(&self.text_before(self.cursor));
        }
        self.d_shown = run.emitted.len() + run.m;
        Ok(commit)
    }

    /// docs/spec/english-mixed.md §7.7, the second form: the longest syllable (at most four keys, the last a tone key) that the digit tokens ending at
    /// `end` could be, as (tokens, syllable, its first word).
    pub(in crate::engine) fn digit_syllable_alt(&mut self, end: usize) -> Option<(usize, String, String)> {
        let env = self.digit_env()?;
        let keys: Vec<char> = (0..end)
            .rev()
            .map_while(|i| digit_of(&self.syls[i]))
            .take(MAX_BUF)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        for n in (2..=keys.len()).rev() {
            let tail = &keys[keys.len() - n..];
            let (body, last) = (&tail[..n - 1], tail[n - 1]);
            let Some(mark) = Layout::Standard.key_tone_mark(last) else { continue };
            let typed_syl = body
                .iter()
                .map(|&k| Layout::Standard.symbol_of(k).map(|x| x.1))
                .collect::<Option<String>>()
                .map(|mut s| {
                    s.push(mark);
                    s
                })
                .filter(|s| env.cache.legal.has_han_syllable(s));
            let syl = typed_syl.or_else(|| {
                self.english_reversal_guard
                    .then(|| env.cache.legal.tail_units_in_columns(tail))
                    .flatten()
                    .filter(|u| u.len() == 1)
                    .map(|u| u[0].chars.iter().chain(u[0].tone.iter()).collect::<String>())
                    .filter(|s| env.cache.legal.has_han_syllable(s))
            });
            if let Some(syl) = syl {
                // docs/spec/english-mixed.md §7.7: the entry that continues the text before the tokens. A word of the lexicon that the
                // last one or two Han characters and the entry make (its last syllable `syl`) wins, by the entry's in-word score
                // (`12點` then `0 1 4` gives 半 of 點半, not ㄅㄢˋ's first entry 辦); otherwise the bigram with the history word.
                let before = self.text_before(end - n);
                let han: Vec<char> = before
                    .chars()
                    .rev()
                    .take_while(|&c| is_han(c))
                    .take(MAX_COMP_PREFIX_CHARS)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let in_word = |w: &str| {
                    (1..=han.len()).rev().find_map(|k| {
                        let prefix: String = han[han.len() - k..].iter().collect();
                        let (syls, comp_lp) = self.lex.word_info(&format!("{prefix}{w}"))?;
                        (syls.last() == Some(&syl)).then_some(comp_lp - self.lex.best_word_score(&prefix)?)
                    })
                };
                let v = self.history_of(&env.st, &before);
                let lam = env.st.lm.scoring(self.profile).lam;
                let entries = self.lex.entries(std::slice::from_ref(&syl));
                let best = |score: &dyn Fn(&str, f64) -> Option<f64>| {
                    entries
                        .iter()
                        .filter_map(|(w, lp)| Some((score(w, *lp)?, w.as_str())))
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                        .map(|(_, w)| w.to_string())
                };
                let word = best(&|w, _| in_word(w)).or_else(|| best(&|w, lp| Some(env.st.lm.word(lam, &v, w, lp))))?;
                return Some((n, syl, word));
            }
        }
        None
    }

    /// The last item of a window (docs/spec/english-mixed.md §7.7) was chosen. Returns what a unit that reaches `MAX_SYLLABLES` sent.
    pub(in crate::engine) fn choose_digit_alt(&mut self, alt: DigitAlt, word: String) -> Result<String, EngineError> {
        self.pred_dirty = true;
        match alt {
            DigitAlt::Digits(keys) => {
                // The syllable before the cursor goes, its digit keys come in its place one unit each.
                self.cursor = self.cursor.saturating_sub(1);
                self.remove_syllable(self.cursor)?;
                let keys: Vec<char> = keys.chars().collect();
                self.emit_tokens(&keys)
            }
            DigitAlt::Syllable { n, syl } => {
                for _ in 0..n {
                    self.cursor = self.cursor.saturating_sub(1);
                    self.remove_syllable(self.cursor)?;
                }
                // Like the Chinese item of an English token's list: the word is fixed, nothing is learned.
                Ok(self.insert_token(syl, Some(word), None)?.commit)
            }
        }
    }
}
