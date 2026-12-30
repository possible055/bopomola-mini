use crate::engine::{GRID_ROWS, PAGE_SIZE, PatternWord};
use crate::language::pinyin::frontend::{Frontend, PrefixWordReading};
use crate::lm::PatternDecodeCache;
use crate::pattern::{PatternIndex, UnitKey};
use std::collections::HashSet;
use std::sync::Arc;

/// Whole-line sentences listed at most, before the prefix words.
pub const PINYIN_SENTENCES: usize = 4;
/// Lexicon words for the start of the letters listed at most (after the sentences).
pub const PINYIN_WORDS: usize = 45;
/// N-best paths decoded per segmentation (`Frontend::k`).
pub const PINYIN_K: usize = 16;
/// Letters (with `'`) the composition holds at most; a letter past it is eaten.
pub const PINYIN_MAX_LETTERS: usize = 48;

/// Decoding metadata kept on a whole-line sentence candidate so picking sentence 2..=4 (or a
/// reranked sentence promoted from the `<= TOPK` pool) can diff its words against sentence 1
/// using the exact winning toned Bopomofo lexicon readings. Holds input text: no `Debug`.
#[derive(Clone)]
pub(in crate::engine) struct SentenceData {
    pub(in crate::engine) words: Vec<PatternWord>,
    pub(in crate::engine) byte_spans: Vec<(usize, usize)>,
}

impl SentenceData {
    /// Expands `words` into `(b_start, b_end, word, reading, prefix_text)`.
    pub(in crate::engine) fn spans(&self) -> Vec<(usize, usize, &str, &[String], String)> {
        let mut out = Vec::with_capacity(self.words.len());
        let mut u = 0usize;
        let mut prefix = String::new();
        for pw in &self.words {
            if pw.syllables == 0 || u + pw.syllables > self.byte_spans.len() {
                break;
            }
            let b_start = self.byte_spans[u].0;
            let b_end = self.byte_spans[u + pw.syllables - 1].1;
            out.push((b_start, b_end, pw.word.as_str(), pw.reading.as_slice(), prefix.clone()));
            prefix.push_str(&pw.word);
            u += pw.syllables;
        }
        out
    }

    /// `(byte_end, word, reading)` of the sentence's first word, if any.
    pub(in crate::engine) fn first_word(&self) -> Option<(usize, &str, &[String])> {
        let pw = self.words.first()?;
        if pw.syllables == 0 || pw.syllables > self.byte_spans.len() {
            return None;
        }
        Some((self.byte_spans[pw.syllables - 1].1, pw.word.as_str(), pw.reading.as_slice()))
    }

    pub(in crate::engine) fn last_word_bytes(&self) -> Option<(usize, usize)> {
        let last = self.words.last()?.syllables;
        if last == 0 {
            return None;
        }
        let end: usize = self.words.iter().map(|word| word.syllables).sum();
        Some((self.byte_spans.get(end - last)?.0, self.byte_spans.get(end - 1)?.1))
    }
}

/// What picking a candidate does. Holds input text: no `Debug`.
#[derive(Clone)]
pub(in crate::engine) enum Cover {
    /// A whole-line sentence: replaces all the letters.
    Sentence(SentenceData),
    /// A word for the start of the letters: covers their first `letters` bytes, with its toned lexicon reading.
    Word { letters: usize, reading: Vec<String> },
}

/// One candidate. Holds input text: no `Debug`.
#[derive(Clone)]
pub(in crate::engine) struct Cand {
    pub(in crate::engine) text: String,
    pub(in crate::engine) cover: Cover,
}

/// Pending learning actions collected from one non-first pick in the current composition. Holds input text: no `Debug`.
pub(in crate::engine) struct PendingStep {
    /// Character length of `PinyinState::picked` right after this pick (`usize::MAX` for a final sentence pick).
    pub(in crate::engine) picked_end: usize,
    /// `(context_key, toned_reading, word)` to teach at commit.
    pub(in crate::engine) teaches: Vec<(String, Vec<String>, String)>,
    /// `(context_key, toned_reading, word)` to halve at commit (displaced words).
    pub(in crate::engine) halves: Vec<(String, Vec<String>, String)>,
}

/// Self-invalidating key for `PinyinState::prefix_cache` (captures every `Engine` field that `pattern_words_with_readings` reads).
#[derive(PartialEq, Eq)]
pub(in crate::engine) struct PrefixCacheTag {
    pub(in crate::engine) units: Vec<UnitKey>,
    pub(in crate::engine) spans: Vec<(usize, usize)>,
    pub(in crate::engine) capped_ptr: usize,
    pub(in crate::engine) left: String,
    pub(in crate::engine) today: i64,
    pub(in crate::engine) eps_global_bits: u64,
    pub(in crate::engine) learning_read: bool,
    pub(in crate::engine) learn_gen: u64,
}

/// The pinyin composition (`Layout::Pinyin`). Holds input text: no `Debug`.
#[derive(Default)]
pub(in crate::engine) struct PinyinState {
    /// Text picked so far (prefix words), not yet committed.
    pub(in crate::engine) picked: String,
    /// Byte offsets of picked words, including one shortened by Backspace.
    pub(in crate::engine) picked_word_starts: Vec<usize>,
    /// Pinyin not yet converted: only a-z and `'`.
    pub(in crate::engine) letters: String,
    /// Up to `TOPK` (8) distinct non-empty whole-line sentences from the latest n-gram decode,
    /// retained so async `apply_rerank` can promote any index `< TOPK` while preserving its `SentenceData`.
    pub(in crate::engine) rerank_pool: Vec<(String, SentenceData)>,
    /// Raw prefix words from the latest decode, retained so `apply_rerank` can rebuild deduped `cands`.
    pub(in crate::engine) prefix_words: Vec<PrefixWordReading>,
    /// Derived candidate list for `letters`: up to `PINYIN_SENTENCES` sentences from `rerank_pool`, then deduped `prefix_words`.
    pub(in crate::engine) cands: Vec<Cand>,
    /// Highlighted candidate in `cands` (0 when empty).
    pub(in crate::engine) sel: usize,
    /// First visible row while a horizontal list is expanded into `GRID_ROWS` rows. `None`: one row.
    pub(in crate::engine) grid_top: Option<usize>,
    /// Latched candidate orientation when `cands` opened (empty -> non-empty); kept until `cands` closes.
    pub(in crate::engine) cand_vertical: bool,
    /// Latched key scheme (`key_scheme == 1`) when `cands` opened; kept through the window-closing key.
    pub(in crate::engine) cand_ms: bool,
    /// Full left context for learning keys captured when the composition began (`Engine::left`), so picking a prefix word
    /// can build `base + picked` without TinyLM's `left_len` truncation affecting learning keys.
    pub(in crate::engine) base: String,
    /// Extended left context for TinyLM rerank jobs captured when the composition began (`Engine::left_full`, or `Engine::left` if empty).
    pub(in crate::engine) base_full: String,
    /// Pending learning steps from non-first picks in this composition; committed on commit, dropped on Esc, reset,
    /// `set_learning(false)`, `learning_clear()`, or Backspace deleting into the picked word.
    pub(in crate::engine) pending: Vec<PendingStep>,
    /// The front end and the pattern index it was built for; rebuilt when the engine's index changes.
    pub(in crate::engine) front: Option<(Arc<PatternIndex>, Frontend)>,
    /// Composition-scoped span & prefix-DP cache for `decode_segment_pattern_cached`.
    pub(in crate::engine) decode_cache: PatternDecodeCache,
    /// Cache key for the current `prefix_words`, including active context and settings.
    pub(in crate::engine) prefix_cache: Option<PrefixCacheTag>,
}

impl PinyinState {
    pub(in crate::engine) fn is_empty(&self) -> bool {
        self.picked.is_empty() && self.letters.is_empty()
    }

    pub(in crate::engine) fn has_cands(&self) -> bool {
        !self.cands.is_empty()
    }

    pub(in crate::engine) fn clear_pending(&mut self) {
        self.pending.clear();
    }

    pub(in crate::engine) fn clear_cache(&mut self) {
        self.decode_cache.clear();
        self.prefix_cache = None;
    }

    pub(in crate::engine) fn forget_units(&mut self) {
        if let Some((_, front)) = &mut self.front {
            front.forget_units();
        }
    }

    /// Release decode/prefix caches (freeing backing allocations) and optionally drop the
    /// lazily-built `Frontend` when another layout is active (`SEC-3A-03`).
    pub(in crate::engine) fn trim_caches(&mut self, drop_front: bool) {
        self.decode_cache = PatternDecodeCache::default();
        self.prefix_cache = None;
        if drop_front {
            self.front = None;
        }
    }

    /// Rebuilds the displayed candidate list (`<= PINYIN_SENTENCES` sentences from `rerank_pool`,
    /// followed by non-duplicate prefix words from `prefix_words`).
    pub(in crate::engine) fn rebuild_cands(&mut self) {
        self.cands.clear();
        let mut taken = HashSet::with_capacity(PINYIN_SENTENCES + self.prefix_words.len());
        for (text, data) in self.rerank_pool.iter().take(PINYIN_SENTENCES) {
            if !text.is_empty() && taken.insert(text.as_str()) {
                self.cands.push(Cand { text: text.clone(), cover: Cover::Sentence(data.clone()) });
            }
        }
        for w in &self.prefix_words {
            if taken.insert(w.word.as_str()) {
                self.cands.push(Cand {
                    text: w.word.clone(),
                    cover: Cover::Word { letters: w.letters, reading: w.reading.clone() },
                });
            }
        }
        if self.sel >= self.cands.len() {
            self.sel = 0;
        }
    }

    /// `(index of the first, number)` of the candidates on screen; `sel` is always one of them.
    pub(in crate::engine) fn visible(&self) -> (usize, usize) {
        let (top, rows) = self.grid_top.map_or((self.sel / PAGE_SIZE, 1), |top| (top, GRID_ROWS));
        let first = top * PAGE_SIZE;
        (first, self.cands.len().saturating_sub(first).min(rows * PAGE_SIZE))
    }

    /// Expands a horizontal list into the grid. Not in the ASCII state, where the keys keep their one-row meaning.
    pub(in crate::engine) fn expand(&mut self, ascii: bool) -> bool {
        let can = !ascii && !self.cand_vertical && self.has_cands() && self.grid_top.is_none();
        if can {
            self.grid_top = Some(self.sel / PAGE_SIZE);
        }
        can
    }

    /// Highlights candidate `i`, scrolling the grid by as few rows as show it.
    pub(in crate::engine) fn select(&mut self, i: usize) {
        self.sel = i;
        if let Some(top) = &mut self.grid_top {
            let row = i / PAGE_SIZE;
            *top = (*top).clamp((row + 1).saturating_sub(GRID_ROWS), row);
        }
    }

    /// Moves to the page before or after (`GRID_ROWS` rows while expanded) and highlights its first candidate.
    pub(in crate::engine) fn turn_page(&mut self, forward: bool) {
        let (top, rows) = self.grid_top.map_or((self.sel / PAGE_SIZE, 1), |top| (top, GRID_ROWS));
        let next = if forward { top + rows } else { top.saturating_sub(rows) };
        if next * PAGE_SIZE < self.cands.len() {
            self.sel = next * PAGE_SIZE;
            self.grid_top = self.grid_top.map(|_| next);
        }
    }

    /// Clears the composition (keeps the front end).
    pub(in crate::engine) fn clear(&mut self) {
        self.picked.clear();
        self.picked_word_starts.clear();
        self.letters.clear();
        self.rerank_pool.clear();
        self.prefix_words.clear();
        self.cands.clear();
        self.sel = 0;
        self.grid_top = None;
        self.cand_vertical = false;
        self.cand_ms = false;
        self.base.clear();
        self.base_full.clear();
        self.pending.clear();
        self.clear_cache();
    }
}

pub(in crate::engine) fn utf16_len(s: &str) -> u32 {
    s.encode_utf16().count() as u32
}
