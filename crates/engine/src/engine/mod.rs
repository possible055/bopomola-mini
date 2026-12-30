mod candidates;
mod composition;
mod dispatch;
mod english;
mod flypy;
mod jobs;
mod learning;
mod lifecycle;
mod pinyin;
mod settings;
#[cfg(test)]
mod tests;
mod user_words;
mod zhuyin;

pub use crate::assets::*;
#[allow(unused_imports)]
pub(crate) use crate::assets::{load_lexicon_core_text, stream_capping_word_bits};
pub use crate::language::layout::{Layout, effective_fuzzy_for};
pub(crate) use crate::language::pattern::{PatternPath, PatternWord};
pub use crate::storage::backing::AssetMode;
pub use crate::tinylm::RerankVocabulary;
pub(crate) use english::EnIndex;
pub use english::{AutoEvent, english_writing};
pub use jobs::{
    PredJob, PredResult, PredTrace, PreviousCandidates, RerankJob, RerankOutcome, RerankResult, RerankTrace,
    RerankWarmup, SinitStats, StretchTrace,
};
pub use pinyin::{PINYIN_K, PINYIN_MAX_LETTERS, PINYIN_SENTENCES, PINYIN_WORDS};
pub use zhuyin::{HALF_PUNCT_ALL_MASK, HALF_PUNCT_DEFAULT_MASK};

use crate::Lexicon;
use crate::colloquial::{Colloquial, ColloquialTable};
use crate::digits::DigitTable;
use crate::english_auto::{AutoTable, Params as AutoParams};
use crate::english_next::EnglishTable;
use crate::learn::Learner;
use crate::learn_store::LearnStore;
use crate::lm::{Lm, Profile, RecurGrams, TonelessDecodeCache, WordBoost, ZhuyinDecodeCache};
use crate::mixed::MixedTable;
use crate::tinylm::{RerankLevel, TinyLm};
use crate::user_words::UserWords;
use candidates::Cands;
use composition::{CapSnap, EnWords, Fixed, Held, LmState, PathWord, Pred, PredPreview, Shadow, UpRun};
use flypy::FlypyState;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use zhuyin::{DRun, DigitCache, DigitEvent, Late, LateEvent, PunctPopup, PunctUndo};

pub const MOD_SHIFT: u32 = 1;
pub const MOD_CONTROL: u32 = 2;
pub const MOD_OPTION: u32 = 4;
pub const MOD_COMMAND: u32 = 8;
pub const MOD_CAPSLOCK: u32 = 16;
/// Most units (syllables, punctuation, English / digit tokens, space units) a composition holds; the one that makes this many sends
/// everything (docs/spec/keys-and-composition.md §8.2). 128 since docs/spec/keys-and-composition.md §5: past the small model's window (`TinyLm::ctx`), the head of a
/// long free stretch is frozen (`cap_refreeze`) so the rerank still sees a stretch that fits.
pub const MAX_SYLLABLES: usize = 128;
pub const PAGE_SIZE: usize = 9;
/// Rows visible in the expanded grid (a-4: five, with a scroll bar).
pub const GRID_ROWS: usize = 5;
/// Columns and page size in the vertical 3-column expanded candidate window (Windows W8, `set_vertical_expand`).
pub const WIN_EXPAND_COLS: usize = 3;
pub const WIN_EXPAND_PAGE: usize = WIN_EXPAND_COLS * PAGE_SIZE;
/// docs/spec/prediction.md §3.1: at most this many items from the long starts (the decoded word starts)
/// go ahead of the cursor start's items; the rest of them follow. Chosen from a measured trade-off:
/// the first key keeps its own candidates, the second syllable still finds the long word.
pub const PREDICT_LONG_CAP: usize = 3;
/// docs/spec/prediction.md §3.1: decoded word starts this many syllables back are long starts too, and the positions
/// inside words this far back are queried last. Five is the chosen value; long names in the ACG pack were measured
/// at 4, 5 and 6.
pub const PREDICT_BACK: usize = 5;
/// Most unfinished units the abbreviation composer holds (docs/spec/prediction.md §6). The longest names in the ACG pack
/// are 10 characters and an abbreviation only helps up to the longest word. At this cap (or completed syllables plus units == 128),
/// with two or more units a key that would open a new unit is eaten with no change; with one unit the usual rules apply (rule 9).
pub const ABBR_MAX_UNITS: usize = 10;
/// Items in the prediction row.
pub use crate::predict::PREDICT_MAX;
/// Items asked of `predict` for a start that some learned record could match (docs/spec/prediction.md §3.3 step 1).
/// A taught situation's items sit in the first `PREDICT_MAX`, a variant of it up to this far. Any other start asks for
/// `PREDICT_MAX` only, so with an empty learner the row is the slice-1 row bit for bit. The added time of 27 over 9
/// is only measured as part of the whole row with a 50,000-record store, not by itself.
pub const PREDICT_SCAN: usize = 27;

/// Most characters an English run holds (docs/spec/english-mixed.md §4.1); the next one ends the run and starts another.
pub const ENGLISH_RUN_MAX: usize = 32;
/// docs/spec/english-mixed.md §2: the key record holds at most this many keys, so the record and the key or tone digit that reverts
/// it never exceed a run.
pub const ENGLISH_RECORD_MAX: usize = ENGLISH_RUN_MAX - 1;
/// docs/spec/english-mixed.md §6: the short words that can be typed in column order and whose one-tone syllable is in the lexicon, so no
/// trigger ever reverts them; the candidate list adds their lower and upper case at its end. Each was checked with `Lexicon::entries`
/// (test `english_short_is_as_documented`). `go`, `cp`, `so`, `to`, `do`, `hi`, `am`, `zi` and `cup` are not here: their syllable is
/// missing, so the space key reverts them.
pub const ENGLISH_SHORT: &[&str] = &["ai", "ui", "up", "co", "hp", "jp", "mp", "mp3", "np", "rm", "xl"];

/// Which trigger of the direct revert fired (docs/spec/english-mixed.md §3.2; tool hook `Engine::english_reverted`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Revert {
    /// (a) a key over the symbol already in its column.
    Overwrite,
    /// (b) a key in a column before one that is filled.
    Order,
    /// (c) a space or tone key that completes a syllable the lexicon lacks.
    Missing,
    /// The closing key of a syllable the lexicon has, read as English by the comparison of docs/spec/english-mixed.md §16.
    Auto,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KeyKind {
    Char = 1,
    Space,
    Enter,
    Backspace,
    Delete,
    Esc,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    Tab,
    /// Only the vertical candidate window takes these (docs/spec/macos-shell.md §8.6.2); the shell sends them
    /// only then. Anywhere else they pass through and change nothing.
    PageUp,
    PageDown,
    /// Right-hand numeric keypad character key (`0`-`9`, `.`, `+`, `-`, `*`, `/`, `=`; `NUMPAD-1`).
    Keypad,
}

impl KeyKind {
    /// ABI code (1..=16) to kind.
    pub fn from_code(code: u32) -> Option<KeyKind> {
        use KeyKind::*;
        [Char, Space, Enter, Backspace, Delete, Esc, Left, Right, Up, Down, Home, End, Tab, PageUp, PageDown, Keypad]
            .get((code as usize).checked_sub(1)?)
            .copied()
    }
}

/// Key event. `ch` is the keycap character without Shift for `Char`, or the keypad character for `Keypad`; ignored for other kinds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub kind: KeyKind,
    pub ch: char,
    pub modifiers: u32,
}

impl Key {
    pub fn new(kind: KeyKind) -> Key {
        Key { kind, ch: '\0', modifiers: 0 }
    }
    pub fn ch(ch: char, modifiers: u32) -> Key {
        Key { kind: KeyKind::Char, ch, modifiers }
    }
    pub fn keypad(ch: char, modifiers: u32) -> Key {
        Key { kind: KeyKind::Keypad, ch, modifiers }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ResetMode {
    Commit,
    Discard,
    /// The unfinished syllable goes first (every unit of the abbreviation composer, what Esc clears under rule 12), then as `Commit`
    /// (docs/spec/keys-and-composition.md §7.2; the shell's switch to English where the ASCII state cannot keep the composition, §9.2).
    CommitFinished,
}

/// The 11 `Ctrl+<symbol>` / `Ctrl+Shift+<symbol>` keys of full-width marks, on every layout.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum CtrlPunct {
    /// Taken under key scheme 1 only.
    #[default]
    Scheme,
    FullWidth,
    Pass,
}

/// The plain backtick on the Zhuyin layouts.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum BacktickKey {
    /// The leader under key scheme 1, `·` under 0.
    #[default]
    Scheme,
    Dot,
    Leader,
    /// Opens the two-level symbol table.
    Symbols,
}

/// What the shell needs after one key. Holds input text, so no `Debug`.
#[derive(Clone, PartialEq)]
pub struct Output {
    pub handled: bool,
    pub commit: String,
    pub preedit: String,
    pub cursor_utf16: u32,
    /// Collapsed: the current page, at most `PAGE_SIZE`. Expanded: the visible rows from `top`, at
    /// most `GRID_ROWS * PAGE_SIZE`.
    pub candidates: Vec<String>,
    /// Index within `candidates`; `None` when candidates are closed.
    pub selected: Option<usize>,
    /// 0 = collapsed single row; `PAGE_SIZE` = expanded (each row is one page).
    pub columns: u32,
    /// Position of `candidates[0]` in the whole list (what `Engine::pick` offsets from); 0 when closed.
    pub first: u32,
    /// Length of the whole list; 0 when closed.
    pub total: u32,
    /// docs/spec/macos-shell.md §8.6.2: 0 horizontal (or no candidates), 1 the vertical candidate window (fixed
    /// when it opened), 2 the vertical prediction row, entered or not (it follows the setting on every output, docs/spec/macos-shell.md §8.6.4).
    pub vertical: u32,
    /// docs/spec/english-mixed.md §4.6: the open English run in `preedit`, start and length in UTF-16 code units; both 0 when no run
    /// is open.
    pub english_run_utf16_start: u32,
    pub english_run_utf16_len: u32,
    /// docs/spec/windows-tip.md §3.10, §4.4: the active word/span in `preedit`, start and length in UTF-16 code units; both 0 when composition is empty.
    pub active_span_utf16_start: u32,
    pub active_span_utf16_len: u32,
    /// The letters of `SELECTION_LETTERS` pick the numbered candidates now, so the labels show them.
    pub letters: bool,
    /// `Engine::set_full_width`, or what `Shift+Space` has made of it since.
    pub full_width: bool,
}

impl Shared {
    pub(crate) fn tinylm(&self) -> Option<&TinyLm> {
        self.tinylm.as_deref()
    }

    pub fn tinylm_backend(&self) -> crate::tinylm::Backend {
        self.tinylm.as_ref().map_or(crate::tinylm::Backend::Plain, |t| t.logits_backend())
    }
}

/// What an engine hands over to build the next one without reading the model files again (docs/spec/c-abi.md §5.4, `Engine::share`,
/// `Engine::new_shared`): the loaded n-gram model (its `.sjlm` model, `.sjli` index, `classes.sjc`, `kn.sjkn` and the two trigram tables
/// `trigram*.sjt3` inside it are `BlockFile` handles read through the shared 4 KiB `BlockCache`, sharing O(1) FDs), the small model
/// (persistent read-only `mmap::Mapped`), the colloquial table (`BlockFile` + `BlockCache`), the always-on lexicon (`BlockFile` + `BlockCache`) and
/// prediction index (`BlockFile` + `BlockCache`), the reading table, the digit table and the English follower table, all `Arc`s, plus the
/// data folder. It owns no raw user text,
/// left context, composition, candidates, or learner data, and borrows nothing from the engine, so it outlives it. Model weights and
/// tables never change after creation; `TinyLm` holds only internal inference scratch buffers (`Mutex<Option<Scratch>>`,
/// docs/spec/privacy.md §5.2) and Apple purgeable-slab state.
pub struct Shared {
    pub(in crate::engine) data_dir: PathBuf,
    /// The source engine's load mode: an engine built from these parts keeps it.
    pub(in crate::engine) asset_mode: AssetMode,
    /// The always-on lexicon (no pack layer, no rerank-protect rows) and its capped entries (with the core's part of the prediction index and
    /// of the legal tails once built): the new engine puts its packs over them as a layer and reads none of the lexicon files again.
    pub(in crate::engine) lex_core: Arc<Lexicon>,
    pub(in crate::engine) capped_core: Arc<crate::lm::CappedCore>,
    pub(in crate::engine) lm: Arc<Lm>,
    pub(in crate::engine) tinylm: Option<Arc<TinyLm>>,
    pub(in crate::engine) colloquial: Option<Arc<ColloquialTable>>,
    pub(in crate::engine) reading: Option<Arc<crate::reading::ReadingDecode>>,
    /// Whether the source engine's packs hold a one-syllable row (`Lexicon::layer_has_single`): its reading table then counts those rows.
    pub(in crate::engine) src_pack_single: bool,
    pub(in crate::engine) digit_table: Option<Arc<DigitTable>>,
    pub(in crate::engine) en_table: Option<Arc<EnglishTable>>,
    pub(in crate::engine) auto_table: Option<Arc<AutoTable>>,
    /// The table of `word-boost.tsv` alone, as the source engine checked it against the lexicon files (docs/spec/decoder.md §4.8): reused when the
    /// file still holds the bytes it was read from. The pack tables are not kept: each engine reads those of its own packs.
    pub(in crate::engine) word_boost: Option<Arc<WordBoost>>,
}

impl Shared {
    /// The reading table the source engine decodes with (tests).
    pub fn reading_table(&self) -> Option<&Arc<crate::reading::ReadingDecode>> {
        self.reading.as_ref()
    }
}

/// The addresses `Engine::part_ptrs` reports (0 for a part the engine has none of).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartPtrs {
    pub lm: usize,
    pub tinylm: usize,
    pub colloquial: usize,
    pub reading: usize,
    pub digit_table: usize,
    pub en_table: usize,
}

pub struct Engine {
    pub(in crate::engine) lex: Arc<Lexicon>,
    /// How this engine reads its large bundled files (`AssetMode`); set when it is built, never changed.
    pub(in crate::engine) asset_mode: AssetMode,
    /// Where `new` read the data from; `None` for `with_lexicon` engines (they cannot `load_lm`).
    pub(in crate::engine) data_dir: Option<PathBuf>,
    /// Why the last `load_lm` refused the data folder's `predidx-core.sjpi` (`None`: it did not).
    pub(in crate::engine) predidx_error: Option<crate::predidx::PredidxError>,
    /// Why the last `load_lm` refused the model's index file (`None`: it did not).
    pub(in crate::engine) lmidx_error: Option<crate::lmidx::LmIdxError>,
    pub(in crate::engine) lm: Option<LmState>,
    pub(in crate::engine) profile: Profile,
    /// Whether the table applies (default on; `set_demote`).
    pub(in crate::engine) demote: bool,
    /// Words of the current best path with the lp each was scored with, whether the word is a
    /// punctuation token, and its demotion delta (LM mode only).
    pub(in crate::engine) path: Vec<PathWord>,
    /// Syllable spans `(start, end)` of decoded words and fixed tokens when no LM is loaded (`self.lm.is_none()`); kept separate
    /// from `path` so `new_word_spans`, `path_new_words`, `merged` and `freeze_outside` stay untouched.
    pub(in crate::engine) unigram_spans: Vec<(usize, usize)>,
    /// s3e: punctuation mark -> its alternatives (built-in default until `set_punctuation`).
    pub(in crate::engine) punct: HashMap<char, Vec<String>>,
    /// True once `set_punctuation` replaced `DEFAULT_PUNCT` with a caller-supplied table.
    pub(in crate::engine) punct_custom: bool,
    pub(in crate::engine) layout: Layout,
    pub(in crate::engine) syls: Vec<String>,
    pub(in crate::engine) cursor: usize,
    pub(in crate::engine) pend: [Option<char>; 3],
    /// Key scheme 1 (S1 tone key on an incomplete/lexicon-missing syllable): unconverted tone mark (1..=4) shown on `pend` while highlighting the segment.
    pub(in crate::engine) pend_tone: Option<usize>,
    /// Key scheme 1 rule 2b: plain backtick (`` ` ``) leader active, showing underlined `` ` `` at `cursor` until a follow-up symbol, `Enter`, `Esc`, or `Backspace`.
    pub(in crate::engine) backtick_leader: bool,
    /// Punctuation leader / candidate window for `Layout::Flypy` and `Layout::Pinyin` (issue #332).
    pub(in crate::engine) punct_popup: Option<PunctPopup>,
    /// docs/spec/prediction.md §6: with the abbreviation composer on, the unfinished units before `pend` (the last one),
    /// in typing order. Never empty units; non-empty only while `pend` is.
    pub(in crate::engine) pend_prev: Vec<[Option<char>; 3]>,
    pub(in crate::engine) fixed: Vec<Fixed>,
    pub(in crate::engine) display: String,
    pub(in crate::engine) cands: Option<Cands>,
    /// V3: the passive prediction row (empty = none) and, once Tab entered it, the selected item.
    pub(in crate::engine) pred: Vec<Pred>,
    pub(in crate::engine) pred_preview: Option<PredPreview>,
    /// Whether the row is computed at all (default on; `set_prediction`).
    pub(in crate::engine) predict_on: bool,
    /// Orientation the next candidate window opens with (default horizontal; `set_candidate_vertical`).
    pub(in crate::engine) cand_vertical: bool,
    /// docs/spec/keys-and-composition.md §6.1: under key scheme 0, Space and Down on a composition open the window over the range rule 15d
    /// takes under key scheme 1 (rightward from the cursor, the last unit at the end), with the shown item first (default off; `set_candidate_forward`).
    pub(in crate::engine) candidate_forward: bool,
    /// `SELECTION_LETTERS` pick like the digits (default off; `set_selection_letters`).
    pub(in crate::engine) selection_letters: bool,
    /// Rule 1m's 11 `Ctrl+<symbol>` / `Ctrl+Shift+<symbol>` keys (docs/spec/keys-and-composition.md §4.1.1; `set_ctrl_punct`).
    pub(in crate::engine) ctrl_punct: CtrlPunct,
    pub(in crate::engine) shift_punct_full: bool,
    pub(in crate::engine) backtick_key: BacktickKey,
    pub(in crate::engine) shift_letter_unit: bool,
    /// The full-width state (default off; `set_full_width`, `Shift+Space`). Read through `fw`.
    pub(in crate::engine) full_width: bool,
    /// docs/spec/keys-and-composition.md §4.1.4: what a plain Space does on a composition (0 the rules as they are, 1 commit and a space at the end, 2 a space unit);
    /// every key scheme, the Zhuyin layouts (`set_space_behavior`).
    pub(in crate::engine) space_behavior: u8,
    /// docs/spec/keys-and-composition.md §4.1.4: set while the digit layer sends its Space on (the original rules handle that Space).
    pub(in crate::engine) space_hold: bool,
    /// Set when `put_english` puts an English token in: tells `finish_syllable_then_pref_space` the close made English, even when the cap committed it.
    pub(in crate::engine) space_english: bool,
    /// Key scheme (`set_key_scheme`): 0 the rules of docs/spec/keys-and-composition.md §4.1 (default), 1 the `m` rows. A candidate window keeps the one it opened with (`Cands::ms`).
    pub(in crate::engine) key_scheme: u8,
    /// Vertical 3-column expand (`set_vertical_expand`, default false): latched at window open (`Cands::win_expand`).
    pub(in crate::engine) vertical_expand: bool,
    /// Punctuation layout (`set_punct_layout`): 0 Apple Zhuyin's (default), 1 McBopomofo's,
    /// 3 Pinyin/Shuangpin's (used only under `Layout::Flypy` / `Layout::Pinyin` with `key_scheme != 1`; falls back on Zhuyin layouts to 0).
    pub(in crate::engine) punct_layout: u8,
    /// Partial half-width punctuation mask (`set_half_punct`): bits 0..=26 (`HALF_PUNCT_ALL_MASK`), default 0 (off).
    pub(in crate::engine) half_punct_mask: u32,
    /// docs/spec/keys-and-composition.md §4.1.1 rule 16u: the run of Up presses in a composition under key scheme 1, set by each swap. Every key past rule 1 and
    /// 5q that is not Up clears it, and so does the third press (it opens the window); a call that is not a key is caught by `UpRun`'s check.
    pub(in crate::engine) up_run: Option<UpRun>,
    /// Whether a non-advancing symbol opens a new unfinished unit (default off; `set_abbreviation`, docs/spec/prediction.md §6).
    pub(in crate::engine) abbr: bool,
    /// Whether each prediction query skips candidates longer than its queried unit count (default off; `set_candidate_length_cap`, docs/spec/prediction.md §3.3).
    pub(in crate::engine) cand_len_cap: bool,
    /// Test hook: false queries `PREDICT_SCAN` at every start once the learner has records (no gate).
    pub(in crate::engine) scan_gate: bool,
    /// Set by the key rules that recompute the row; `key` recomputes after the rule ran.
    pub(in crate::engine) pred_dirty: bool,
    /// Whether the composition is in passive zero-key continuation mode after `apply_pred_at` (`PRED-CHAIN-2`).
    pub(in crate::engine) pred_chain: bool,
    /// docs/spec/prediction.md §12: the row is planned on the key path and computed elsewhere (`set_pred_async`, default off).
    pub(in crate::engine) pred_async: bool,
    /// docs/spec/prediction.md §3.3 step 8: the small model may order a row planned for another thread (`set_pred_model`, default off).
    pub(in crate::engine) pred_model: bool,
    /// docs/spec/prediction.md §12.3: renewed (from the process-wide counter, like `generation`) whenever something the row reads changes or the row is cleared, planned or applied.
    pub(in crate::engine) pred_gen: u64,
    /// `pred_gen` shared with the jobs in flight, so a stale job skips the small model (`PredJob::score_hits`).
    pub(in crate::engine) pred_live: Arc<std::sync::atomic::AtomicU64>,
    /// A job is owed for this generation. An exact English match may already be visible.
    pub(in crate::engine) pred_owed: bool,
    /// The job of the last plan, until `take_pred_job` or the next change.
    pub(in crate::engine) pred_job: Option<PredJob>,
    /// How many times a key, a pick or a setting had to compute an owed row itself (docs/spec/prediction.md §12.4); only counted, never read by the engine.
    pub(in crate::engine) pred_catch_ups: u64,
    /// S4: the Han tail (≤ 2 chars) of the text before the insertion point, from `set_left_context`.
    pub(in crate::engine) left: String,
    /// docs/spec/semantic-rerank.md §5.2: only what the small model or the English table can use, from the same text: its last L characters
    /// when the loaded small model declares L, else its trailing English word (and one space after it), else empty. Never returned over
    /// the C ABI, written, logged or sent anywhere; cleared with `left` (`clear_all`) and after a rule 22 pass-through.
    pub(in crate::engine) left_full: String,
    /// `left_full` holds the last L characters of a longer text (it was cut), so a word starting at its first character may be half
    /// of one.
    pub(in crate::engine) left_cut: bool,
    /// The context recurrence set (docs/spec/decoder.md §4.6): the Han pairs of the last `lm::RECUR_CHARS` characters of the
    /// text `set_left_context` was given, rebuilt (not added to) by every call, with the number of scalar values that cut held. This engine's own, passed
    /// to the decoder as an argument: never in a structure engines share (`Lm`, the lexicons), never in a `RerankJob` (a job carries only the pool
    /// weights `RecurGrams::pool_bonus` made from it and the order they give, docs/spec/semantic-rerank.md §3.1.1), never returned over the C ABI,
    /// written, logged or sent anywhere. Cleared with `left` (`clear_left`).
    pub(in crate::engine) recur: RecurGrams,
    /// Whether the decoder gets `recur` (default on, the App's behavior). Off only from `set_recur`, an evaluation switch for
    /// `shanjie-replay --no-recur`; not in shanjie.h. Off also turns the pool weight off.
    pub(in crate::engine) recur_on: bool,
    /// Whether the rerank jobs get the pool weight of docs/spec/semantic-rerank.md §3.1.1 (default on, the App's behavior). Off only from
    /// `set_pool_recur`, an evaluation switch for `shanjie-replay --no-pool-recur`; not in shanjie.h.
    pub(in crate::engine) pool_recur_on: bool,
    /// `set_left_context` ran since the last `key()`: the key that comes next may start a composition with that text. Taken by every `key()`;
    /// a key on an empty composition without it clears the left text first (`key`).
    pub(in crate::engine) left_fresh: bool,
    pub(in crate::engine) learning: bool,
    /// docs/spec/learning.md §3.2: whether decoding, candidate lists, prediction rows and rerank jobs read `self.learner`
    /// (default true; `set_learning_read`). Turning it off hides learned data without clearing memory or altering write paths.
    pub(in crate::engine) learning_read: bool,
    /// docs/spec/learning.md §8.1: learning was off at some point of this composition, so its commit learns no new word. Set by
    /// `set_learning(false)` while composing and by any key handled with learning off; cleared by `clear_all` and by
    /// the first key on an empty composition (`key`).
    pub(in crate::engine) paused: bool,
    /// Test hook: false turns new-word B's learning off (S4 alone), the baseline of `measure_newword`.
    pub(in crate::engine) newword: bool,
    /// Variant B of new-word learning (`NEWWORD_SUBSPANS`); a test hook switches it for measurement.
    pub(in crate::engine) subspans: bool,
    /// ε of the global learning level (docs/spec/learning.md §5.4); a test hook sweeps it.
    pub(in crate::engine) eps_global: f64,
    /// SINIT: the factor on the fused score's learning term sizes (`lm::EPS_SINIT_FINE`, `lm::EPS_SINIT_MID`, `lm::EPS_SINIT_COARSE`), 1; `set_eps_sinit` overrides it for the tests.
    pub(in crate::engine) eps_sinit: f64,
    /// What SINIT did in the current decode (`sinit_stats`); reset with the job in `invalidate`.
    pub(in crate::engine) sinit: SinitStats,
    pub(in crate::engine) learner: Learner,
    /// Always empty: what decoding reads instead of `learner` while `learning_read` is off.
    pub(in crate::engine) no_learner: Learner,
    /// The words the user added in the settings.
    pub(in crate::engine) user_words: Arc<UserWords>,
    pub(in crate::engine) store: Option<LearnStore>,
    /// docs/spec/learning.md §10.4 bit0: the last full rewrite failed. Set by a failed full rewrite; cleared only by a
    /// successful full rewrite or clear. While it is set, `must_rewrite` is set too.
    pub(in crate::engine) write_failed: bool,
    /// docs/spec/learning.md §10.3: the next write must be a full rewrite. Set before a forget or clear touches memory and
    /// before every full rewrite; cleared only when a full rewrite's rename (or a clear) succeeds, so
    /// a failure or a panic part way leaves it set.
    pub(in crate::engine) must_rewrite: bool,
    /// Records that faded from memory since the last full rewrite, so the file still has them.
    pub(in crate::engine) faded: usize,
    /// A forget or a clear since the last full rewrite: the next one deletes `learning.tsv.prev` and makes no new copy.
    pub(in crate::engine) forget_owed: bool,
    /// docs/spec/learning.md §10.3: day of the last successful full rewrite; `None` after open and after a clear, so the first
    /// write then, and the first write of each day, is a full rewrite.
    pub(in crate::engine) last_full: Option<i64>,
    /// docs/spec/learning.md §10.3: lines appended since the last full rewrite.
    pub(in crate::engine) appended: usize,
    /// Test-purpose clock (day number); `None` uses the local calendar day.
    pub(in crate::engine) today: Option<i64>,
    /// S7c-2a: the small character model, from `load_tinylm`; dropped when another n-gram model is loaded (its `.sjtl` names
    /// the n-gram model's hash).
    pub(in crate::engine) tinylm: Option<Arc<TinyLm>>,
    /// The colloquial table and the word sets of its k term (`load_colloquial`); independent of the n-gram and the small model.
    /// Whether a job uses it is decided per job in `refresh_lm`.
    pub(in crate::engine) colloquial: Option<Arc<Colloquial>>,
    /// Whether the decoder adds the reading term (docs/spec/decoder.md §5; default on, the App's behavior). Off only from
    /// `set_reading_decode`, an evaluation switch for `shanjie-replay --no-reading-decode`; not in shanjie.h.
    pub(in crate::engine) reading_decode: bool,
    /// The word-boost table (docs/spec/decoder.md §4.8), read when the engine is built (`word-boost.tsv` and the pack tables of the enabled packs, merged;
    /// `None`: no table, the feature is off) and given to the capped lexicon by every `load_lm`, which does not read the files again.
    pub(in crate::engine) word_boost: Option<Arc<WordBoost>>,
    /// `word-boost.tsv`'s table alone, what `share` hands over: a new engine merges the pack tables of its own packs into it.
    pub(in crate::engine) word_boost_file: Option<Arc<WordBoost>>,
    /// Evaluation only (`set_word_boost`, `shanjie-replay --no-word-boost` and `--word-boost V`; not in shanjie.h): whether the table applies
    /// (default on) and the value of one use of a row (default `lm::WORD_BOOST`).
    pub(in crate::engine) word_boost_on: bool,
    pub(in crate::engine) word_boost_value: f64,
    /// Whether rerank jobs are made (default off since S7c-2c, docs/spec/semantic-rerank.md §1.2; `set_rerank`).
    /// `load_tinylm` leaves it as it is.
    pub(in crate::engine) rerank_on: bool,
    /// Which (alpha, tau, delta) of the small model the jobs use (docs/spec/semantic-rerank.md §7; default standard;
    /// `set_rerank_level`). Kept across `load_tinylm` and `load_lm`, and remembered without a model; a version 1 or 2 file has only
    /// the standard triple, which every level then gets.
    pub(in crate::engine) rerank_level: RerankLevel,
    /// The learning guard (docs/spec/semantic-rerank.md §6.1) (default on, the app's behavior). Off only from `set_learn_guard`, an evaluation
    /// switch for `shanjie-replay --learn-guard` (docs/spec/evaluation.md §4.3); not in shanjie.h.
    pub(in crate::engine) learn_guard: bool,
    /// Stretches the guard kept out of the current decode's job (`guard_skips`); reset with the job in `invalidate`.
    pub(in crate::engine) guard_skips: usize,
    /// Stretches the fuzzy-sound rule kept out of the current decode's job (`fuzzy_skips`): their n-gram first path has a fuzzy word. Reset
    /// with the job in `invalidate`.
    pub(in crate::engine) fuzzy_skips: usize,
    /// Renewed when decoding or the host's rerank context policy changes.
    pub(in crate::engine) generation: u64,
    /// The job of the last refresh, until `take_rerank_job` or the next change.
    pub(in crate::engine) rerank_job: Option<RerankJob>,
    /// zhen-mixed: the switch (default off; `set_english`).
    pub(in crate::engine) english: bool,
    /// Show an unfinished syllable's raw key record (default off); parsing and key dispatch are unchanged.
    pub(in crate::engine) english_raw_preedit: bool,
    /// docs/spec/english-mixed.md §2, §3.1: the keycap that put the symbol now in each column of the unfinished syllable, with its arrival rank
    /// (zhen-reapply: with the reversal guard on a key can go into a column before a filled one, so every English text reads the keys in
    /// the order typed, not the column order; a key that replaces a column's key is the newest). Recorded only where `shadow_on`, so it
    /// always matches `pend`; empty (all `None`) otherwise. Cleared with `clear_pend`.
    pub(in crate::engine) shadow_key: [Option<Shadow>; 3],
    /// docs/spec/english-mixed.md §2: the key record: every Zhuyin key of the unfinished syllable in the order typed, the keys a later
    /// key replaced in its column included (at most `ENGLISH_RECORD_MAX`). The English text of every revert, Shift+letter and ASCII
    /// run. Recorded and cleared with the shadow; Backspace on the syllable resets it to the shadow's keys.
    pub(in crate::engine) typed: String,
    /// docs/spec/english-mixed.md §1.1, §1.2, §3.2: the triggers of the direct revert (a key over the same column: `set_english_overwrite`; a key out of
    /// column order and a tone key that makes a syllable the lexicon lacks: `set_english_key_order`). Both default on. The
    /// out-of-order trigger (b) fires only while `english_key_order` is on and `english_reversal_guard` is off.
    pub(in crate::engine) english_overwrite: bool,
    pub(in crate::engine) english_lower_first: bool,
    pub(in crate::engine) english_key_order: bool,
    /// docs/spec/english-mixed.md §1.1, §3.2: while on (default), a key in a column before a filled one is never English (trigger (b) does not fire,
    /// whatever `english_key_order` says): `set_english_reversal_guard`.
    pub(in crate::engine) english_reversal_guard: bool,
    /// docs/spec/keys-and-composition.md §9.3: the ASCII state (`set_ascii`), default off. A mode like a setting: `reset` and `clear_all` keep it.
    pub(in crate::engine) ascii: bool,
    /// Set by a choice from the candidate window (a digit alternative, a row item, a short word's English token) whose unit reached
    /// `MAX_SYLLABLES` and sent everything: the committed text, for the output of the key or pick that made it.
    pub(in crate::engine) commit_out: Option<String>,
    /// Whether and how the latest `key()` reverted to the raw keys, and whether it split an English run at a tone key (tool hooks
    /// `english_reverted`, `english_split`); cleared at the start of `key()` and nowhere else.
    pub(in crate::engine) reverted: Option<Revert>,
    pub(in crate::engine) split: bool,
    /// docs/spec/english-mixed.md §3.3, §4.2: what the unfinished syllable was before the revert (c) at a tone key that opened the
    /// English run (columns, shadow and key record), for the tone moved up; dropped by anything that changes the run.
    pub(in crate::engine) revert_point: Option<([Option<char>; 3], [Option<Shadow>; 3], String)>,
    /// docs/spec/english-mixed.md §6: the position and text of the syllable that was just made from a short word's keys, and what the
    /// current key saw of it (`ls_now`, like `ld_now`). Taken at the start of every `key()`; a key that changes nothing puts it back.
    pub(in crate::engine) last_short: Option<(usize, String)>,
    pub(in crate::engine) ls_now: Option<(usize, String)>,
    /// docs/spec/english-mixed.md §16: the core switch of the English-or-Zhuyin comparison (default on; nothing happens without the table and a model).
    pub(in crate::engine) auto_on: bool,
    pub(in crate::engine) auto_table: Option<Arc<AutoTable>>,
    pub(in crate::engine) auto_params: AutoParams,
    /// Of the unfinished syllable: keys replaced by the same keycap, whether the reversal guard took a key out of column order, and whether it is
    /// not a decision point at all (Esc brought it back as Zhuyin). They go with the shadow.
    pub(in crate::engine) pend_dup: u32,
    pub(in crate::engine) pend_rev: bool,
    pub(in crate::engine) pend_plain: bool,
    /// The token the comparison made at Space, for the Esc right after it: (position, the keys typed, the syllable they are today). Lives as `last_short` does.
    pub(in crate::engine) last_auto: Option<(usize, String, String)>,
    pub(in crate::engine) la_now: Option<(usize, String, String)>,
    pub(in crate::engine) last_punct_undo: Option<PunctUndo>,
    pub(in crate::engine) pu_now: Option<PunctUndo>,
    pub(in crate::engine) punct_insertion: Option<PunctUndo>,
    /// Tool hooks, cleared at every `key()`: (n_ow, n_dup, n_rev) when the key closed a syllable at a decision point; the comparison when one was made.
    pub(in crate::engine) auto_point: Option<(u32, u32, u32)>,
    pub(in crate::engine) auto_event: Option<AutoEvent>,
    /// Set by the arms of `dispatch` that change nothing (`Engine::nothing`, `mark_noop`), only when the arm runs in the outermost
    /// `dispatch` of the key (`depth` 1); `key()` reads it once, after the key, to give the short-word mark back. The one place that
    /// rule lives (docs/spec/english-mixed.md §6).
    pub(in crate::engine) noop: bool,
    /// Set by rule 1o when it eats the key (docs/spec/keys-and-composition.md §4.1): handled, and nothing changes. `key()` reads it once, after the key, to put back
    /// what it took at its top for the key to see (`late`, `last_digits`); the short-word marks come back through `noop`.
    pub(in crate::engine) eaten: bool,
    /// How many `dispatch` calls the running key is inside: a key that ends a run or a digit buffer first and then dispatches itself again
    /// calls `dispatch` a second time, and whatever the inner call does nothing about, the key as a whole changed something.
    pub(in crate::engine) depth: u32,
    /// Fuzzy input flags (`set_fuzzy`, default 0): bits 0-3 the sound pairs, bit 4 adjacent-key slips, bit 5 one-symbol slips; the decoder reads `effective_fuzzy`.
    pub(in crate::engine) fuzzy: u32,
    /// Third-tone and colloquial sandhi (`set_tone3`, default on; docs/spec/decoder.md §6.6): the switch handed to `tone3::positions`, and whether the `colloq` rows are read.
    pub(in crate::engine) tone3: bool,
    /// docs/spec/english-mixed.md §4.1: the English run being typed (Shift+letter starts it): letters shown at the cursor, not yet a
    /// unit. Empty = no run. Never together with an unfinished syllable or a window.
    pub(in crate::engine) run: String,
    /// docs/spec/english-mixed.md §4.4, §5.3: the run keeps its text as typed whatever ends it. Set for a run typed in the ASCII state
    /// (`set_ascii(1)`; `set_ascii(0)` switches the state off before it ends the run, so the mark is on the run) and for a run
    /// Backspace reopened from a token whose text the table did not write (the user picked it, or typed it in the ASCII state).
    /// False whenever there is no run.
    pub(in crate::engine) run_ascii: bool,
    /// Where the Shift+letter that opened `run` sits, when `english_lower_first` was on then (`run_as_shown`).
    pub(in crate::engine) run_lower: Option<usize>,
    /// docs/spec/english-mixed.md §3.3, §4.5, §5.3: the run was opened by a revert ((a), (b), (c)), or reopened from a token that has a
    /// Chinese item. Esc replays such a run as Zhuyin and its token carries the Chinese item of its characters. False whenever there
    /// is no run.
    pub(in crate::engine) run_rev: bool,
    /// Digits (docs/spec/english-mixed.md §7): the count table (`digits.tsv`, optional), what is built from it and the model once, the run
    /// of digit-alphabet keys being typed, the keys of the syllable that just closed (docs/spec/english-mixed.md §7.7; `ld_now` is what the current key saw), and
    /// the counters and trace of the simulator and the golden test. All idle unless `digits_active`.
    pub(in crate::engine) digit_table: Option<Arc<DigitTable>>,
    /// docs/spec/english-mixed.md §5.7: the mixed words (`mixed-words.tsv`, optional). `None`: no item is ever added.
    pub(in crate::engine) mixed: Option<Arc<MixedTable>>,
    /// docs/spec/decoder.md §4.7: the bonus of the mixed word's edge: `lm::MIXED_BONUS`, or the evaluation hook's value (`set_mixed_bonus`).
    pub(in crate::engine) mixed_bonus: f64,
    /// docs/spec/prediction.md §3.5: the English words the completions of an open run are taken from, in lower case with the count of the `E` row
    /// (`None`: only in the lists of official writings), sorted by the word; built at the first use from the English table (`auto_table`, when one is
    /// loaded) and those lists, dropped when the table changes.
    pub(in crate::engine) en_index: Option<Arc<EnIndex>>,
    /// Test hook (`set_english_complete`, default on): whether the row of an open run carries English completions.
    pub(in crate::engine) en_complete: bool,
    pub(in crate::engine) digit_cache: Option<Arc<DigitCache>>,
    /// Test hook (`set_digits_reuse`, default on): whether a run keeps the successor list of its first symbol (contract digits-plain-reuse §1 step 1).
    pub(in crate::engine) digit_reuse: bool,
    /// The successors of the open run's context that the first symbol of its buffer is compatible with, for the keys that add to the same unit
    /// (contract digits-plain-reuse §1 step 1). Emptied when a run opens; the buffer is kept from run to run.
    pub(in crate::engine) d_reuse: crate::digits::PlainReuse,
    /// English before Chinese (docs/spec/english-mixed.md §8): the count table (`english-next.tsv`, optional) and the best entry of every
    /// word it names, built once per (lexicon, model). Only the prediction row reads them.
    pub(in crate::engine) en_table: Option<Arc<EnglishTable>>,
    pub(in crate::engine) en_words: Option<Arc<EnWords>>,
    pub(in crate::engine) drun: Option<DRun>,
    pub(in crate::engine) last_digits: Option<String>,
    pub(in crate::engine) ld_now: Option<String>,
    pub(in crate::engine) d_shown: usize,
    pub(in crate::engine) d_emitted: usize,
    pub(in crate::engine) dtrace: Option<Vec<DigitEvent>>,
    /// docs/spec/english-mixed.md §7.4 "待歸鍵": the digit tokens a run just made that the syllable typed next may take back (`digit_layer::Late`). `late_in` is what the
    /// current key saw of `late` (taken at the start of every `key()`, like `ld_now`); the key puts back what it did not use: rule 9 (`late_keep`), or a key
    /// that changed nothing (not handled, nothing committed). Any other key leaves `late` empty.
    pub(in crate::engine) late: Option<Late>,
    pub(in crate::engine) late_in: Option<Late>,
    /// The two penalties of the column-order reading (`digits::RHO`, `digits::RHO_SYM`); the tool hook `set_reorder_penalty` changes them.
    pub(in crate::engine) reorder: (f64, f64),
    /// Opt-in B1 toggle (docs/spec/english-mixed.md §1.1, §7.3; default false): whole-run (`d == 0`) column-reordered closing syllables
    /// score with `penalty = 0.0` (`set_digit_reorder_zhuyin_first`).
    pub(in crate::engine) digit_reorder_zhuyin_first: bool,
    /// Penalty of A5 compound-word continuation (`digits::RHO_COMP`); the tool hook `set_rho_comp` changes it.
    pub(in crate::engine) rho_comp: f64,
    /// Test and tool hook: the rejoin tests made.
    pub(in crate::engine) ltrace: Option<Vec<LateEvent>>,
    /// docs/spec/keys-and-composition.md §5.3 step 3: the syllable ranges ⌘⌫ forgot an entry over in the latest `key()`; the head freeze leaves them alone, so
    /// a forget shows on screen at once. Cleared by `cap_snapshot`.
    pub(in crate::engine) forgot: Vec<(usize, usize)>,
    /// docs/spec/keys-and-composition.md §5.3 step 1: the state before the running key or pick, kept only while a stretch could pass the window (`cap_snapshot`);
    /// taken by `cap_freeze`.
    pub(in crate::engine) cap: Option<CapSnap>,
    /// The free stretches of the latest decode, as `refresh_lm` cut them: `[from, to)` in syllables (fixed words and an open English run
    /// bound them). One definition of a stretch for the rerank job and for `cap_refreeze`.
    pub(in crate::engine) free: Vec<(usize, usize)>,
    /// Test hook (`decodes`): how many times `refresh` decoded the composition.
    pub(in crate::engine) decodes: u64,
    /// State of the Double Pinyin (`Layout::Flypy`) frontend.
    pub(in crate::engine) flypy: FlypyState,
    /// Active Double Pinyin scheme (default built-in Microsoft Double Pinyin, `scheme_id = 0`).
    pub(in crate::engine) shuangpin_scheme: Arc<crate::flypy::ShuangpinScheme>,
    /// Per-engine `FirstKeyBodies` table paired with `shuangpin_scheme.gen()` (built lazily on first lookup / scheme switch).
    pub(in crate::engine) shuangpin_fkb: Option<(u64, Arc<crate::flypy::FirstKeyBodies>)>,
    /// Cached pattern index for the lexicon this engine decodes with (`pattern_index`), keyed by `Arc<Lexicon>` pointer identity.
    pub(in crate::engine) pattern_index: Option<(Arc<Lexicon>, Arc<crate::pattern::PatternIndex>)>,
    /// State of the toneless continuous Hanyu Pinyin (`Layout::Pinyin`) frontend.
    pub(in crate::engine) pinyin: pinyin::PinyinState,
    /// Composition-scoped lossless prefix DP caches for Zhuyin free stretches (cleared on `clear_all` / setting changes).
    pub(in crate::engine) zhuyin_caches: Vec<ZhuyinDecodeCache>,
    pub(in crate::engine) lift_caches: Vec<ZhuyinDecodeCache>,
    /// Composition-scoped lossless prefix DP cache for Double Pinyin (`Layout::Flypy`).
    pub(in crate::engine) flypy_cache: TonelessDecodeCache,
    /// Monotonic counter incremented whenever `self.recur` is rebuilt or cleared.
    pub(in crate::engine) recur_gen: u64,
    /// Whether the current `self.path` reflects a semantic rerank choice (used to prevent X→Y→X flicker in `refresh_lm`).
    pub(in crate::engine) prev_reranked: bool,
    pub(in crate::engine) held: Held,
}

/// docs/spec/privacy.md §5.2: a model shared with other engines (`ShanjieShared`) outlives this one: the prediction row's kept prefix goes now, and a
/// row job still out does not score.
impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(m) = &self.tinylm {
            m.forget_pred_prefix();
        }
    }
}
