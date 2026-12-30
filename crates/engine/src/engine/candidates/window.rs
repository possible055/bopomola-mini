use crate::engine::candidates::SymbolLevel;
use crate::engine::composition::{EN_WORD_KEY, Pred};
use crate::engine::english::english_writing;
use crate::engine::user_words::used;
use crate::engine::zhuyin::{DigitAlt, full_width};
use crate::engine::{Engine, GRID_ROWS, PAGE_SIZE, WIN_EXPAND_PAGE};
use crate::learn::{EN_PREFIX, Learner, NEWWORD_MAX, NEWWORD_MIN, PUNCT_PREFIX, digit_of, english_of, is_space_unit};
use std::collections::{HashMap, HashSet};

pub(in crate::engine) struct Cands {
    /// (word, length in syllables)
    pub(in crate::engine) list: Vec<(String, usize)>,
    pub(in crate::engine) sel: usize,
    pub(in crate::engine) expanded: bool,
    /// First visible grid row while expanded; keeps the selected row inside `GRID_ROWS`. Set to the
    /// selected page on expand, so the first row is the page the collapsed bar showed (docs/spec/macos-shell.md §8.4).
    pub(in crate::engine) top: usize,
    /// docs/spec/macos-shell.md §8.6.2: the orientation at the moment the window opened. A vertical window
    /// never expands; `first` is the list position of its first visible row.
    pub(in crate::engine) vertical: bool,
    pub(in crate::engine) first: usize,
    /// docs/spec/keys-and-composition.md §4.3: the window opened under key scheme 1 (`set_key_scheme`), fixed when it opened like `vertical`. A vertical one then
    /// moves by whole pages (`candidate_key_ms`), so `first` is always a multiple of `PAGE_SIZE` (or `WIN_EXPAND_PAGE` when 3-column expanded).
    pub(in crate::engine) ms: bool,
    /// Whether vertical 3-column expand (`set_vertical_expand`) was enabled when the window opened.
    pub(in crate::engine) win_expand: bool,
    /// docs/spec/english-mixed.md §6: the last two items are the lower and upper case of a short word (`ENGLISH_SHORT`) the syllable at
    /// this position was typed as; choosing one swaps that one syllable for an English token. Judged by the item's index, never by
    /// a length field.
    pub(in crate::engine) short: Option<(usize, String)>,
    /// Fuzzy input (docs/spec/decoder.md §6.2): list position -> the lexicon reading of a word that was found
    /// through a tolerant reading. Choosing such a word rewrites the span to that reading. Empty without fuzzy input.
    pub(in crate::engine) alt: HashMap<usize, Vec<String>>,
    /// docs/spec/english-mixed.md §3.3, §5.2: the window of an English token that a revert made (docs/spec/english-mixed.md §3.2); its last item is the
    /// Chinese syllable the keys typed, and this is that syllable's reading (the token's reading is replaced by it when it is chosen).
    pub(in crate::engine) zh: Option<String>,
    /// docs/spec/english-mixed.md §5.7: the list's mixed-word item, its first, as it stands in `list` (the writing, and the English
    /// token plus its syllables as the length). No lexicon item has that length (the candidate range stops at the token), so the
    /// pair names the item; a window that has it carries no prediction row items.
    pub(in crate::engine) mixed: Option<(String, usize)>,
    /// docs/spec/prediction.md §5: the prediction row's items the window opened with. They are the first `rows.len()`
    /// entries of `list` (the length field of a list entry cannot mark them). Choosing one whose
    /// reading is longer than or differs from the typed syllables is choosing it from the row; one over exactly those
    /// syllables is a re-pick (`choose`). They go with the window when it closes.
    pub(in crate::engine) rows: Vec<Pred>,
    /// docs/spec/english-mixed.md §7.7: the last item is not a lexicon entry but the other reading of digit keys (the digits of a syllable
    /// that just closed, or the syllable of the last digit tokens). Judged by the item's index, never by a length field.
    pub(in crate::engine) dalt: Option<DigitAlt>,
    /// contract win-fix-e §3.1: locked starting syllable index for `key_scheme == 1` (`None` uses the legacy cursor-left range).
    pub(in crate::engine) anchor_start: Option<usize>,
    /// The window lists the symbol table (`BacktickKey::Symbols`), not candidates of the composition.
    pub(in crate::engine) symbols: Option<SymbolLevel>,
}

impl Cands {
    pub(in crate::engine) fn new(list: Vec<(String, usize)>, vertical: bool, ms: bool, win_expand: bool) -> Cands {
        Cands {
            list,
            sel: 0,
            expanded: false,
            top: 0,
            vertical,
            first: 0,
            ms,
            win_expand,
            short: None,
            alt: HashMap::new(),
            zh: None,
            mixed: None,
            rows: Vec::new(),
            dalt: None,
            anchor_start: None,
            symbols: None,
        }
    }

    pub(in crate::engine) fn scroll(&mut self) {
        let row = self.sel / PAGE_SIZE;
        if row < self.top {
            self.top = row;
        } else if row >= self.top + GRID_ROWS {
            self.top = row + 1 - GRID_ROWS;
        }
    }

    /// After the list changed under an open window (a ⌘⌫ that removed or reordered items), with `sel` already set
    /// inside the new list: keep `first` within what ↑, ↓ and Page Down reach (the last row shows the last item).
    pub(in crate::engine) fn reclamped(mut self) -> Self {
        if self.vertical && self.expanded && self.list.len() <= PAGE_SIZE {
            self.expanded = false;
            self.first = 0;
        }
        let page = if self.vertical && self.expanded { WIN_EXPAND_PAGE } else { PAGE_SIZE };
        self.first = self.first.min(self.sel).min(self.list.len().saturating_sub(page));
        if self.sel >= self.first + page {
            self.first = self.sel + 1 - page;
        }
        if self.ms && self.vertical {
            self.first = self.sel / page * page; // whole pages (§4.3)
        }
        self.top = self.top.min(self.list.len().saturating_sub(1) / PAGE_SIZE);
        if !self.vertical && self.expanded {
            self.scroll();
        }
        self
    }

    /// (position of the first output candidate, how many are output).
    pub(in crate::engine) fn window(&self) -> (usize, usize) {
        let len = self.list.len();
        if self.vertical {
            let page = if self.expanded { WIN_EXPAND_PAGE } else { PAGE_SIZE };
            (self.first, (len - self.first).min(page))
        } else if self.expanded {
            let first = self.top * PAGE_SIZE;
            (first, (len - first).min(GRID_ROWS * PAGE_SIZE))
        } else {
            let first = self.sel / PAGE_SIZE * PAGE_SIZE;
            (first, (len - first).min(PAGE_SIZE))
        }
    }

    /// Maps a zero-based digit offset `d` (`0..9` for keys `'1'..='9'`) to the candidate list index on the visible page or expanded grid (`docs/spec/keys-and-composition.md` §4.1, §4.3).
    pub(in crate::engine) fn digit_index(&self, d: usize) -> Option<usize> {
        let (first, n) = self.window();
        let idx = if self.vertical && self.expanded {
            let col = (self.sel - first) / PAGE_SIZE;
            first + col * PAGE_SIZE + d
        } else if self.expanded {
            self.sel / PAGE_SIZE * PAGE_SIZE + d
        } else {
            first + d
        };
        (idx < first + n).then_some(idx)
    }
}

impl Engine {
    /// docs/spec/keys-and-composition.md §6.1 candidate range: readings ending at the cursor (or starting at 0 when the cursor is 0)
    /// when `anchor_start` is `None`, or starting at `start` rightward when `anchor_start` is `Some(start)` (`key_scheme == 1`).
    /// Punctuation bounds the run; an empty run lists nothing, so space and down are ignored.
    ///
    /// docs/spec/prediction.md §5: `rows` is the prediction row shown before this key; the lexicon window lists its items first.
    pub(in crate::engine) fn open_candidates_with_anchor(
        &mut self,
        rows: Vec<Pred>,
        anchor_start: Option<usize>,
        max_l_cap: Option<usize>,
    ) {
        let a = self.cursor;
        let avail = self.avail_for(anchor_start);
        let mut list = Vec::new();
        // docs/spec/keys-and-composition.md §8.3: right after punctuation (or punctuation first at cursor 0), list the typed mark,
        // then its alternatives.
        let touching = anchor_start.unwrap_or_else(|| if a == 0 { 0 } else { a - 1 });
        if avail == 0 && touching < self.syls.len() && self.is_punct(touching) {
            if is_space_unit(&self.syls[touching]) {
                return; // docs/spec/english-mixed.md §5.4: a space unit has no list
            }
            if let Some(word) = english_of(&self.syls[touching]) {
                // docs/spec/english-mixed.md §5.2: right after an English token, its writings starting from the text it has now;
                // the punctuation table is not asked. A token a revert made adds the Chinese item of the syllable it remembers.
                let f = self.fixed.iter().find(|f| f.start == touching);
                let mut list: Vec<(String, usize)> =
                    Self::english_writings(f.map_or(word, |f| f.word.as_str())).into_iter().map(|w| (w, 1)).collect();
                let zh = f.and_then(|f| f.zh.clone());
                let zh = zh.and_then(|syl| {
                    self.lex.entries(std::slice::from_ref(&syl)).first().map(|(w, _)| (w.to_string(), syl))
                });
                let mut c = Cands::new(Vec::new(), self.cand_vertical, self.key_scheme == 1, self.vertical_expand);
                if let Some((word, syl)) = zh {
                    list.push((word, 1));
                    c.zh = Some(syl);
                }
                c.list = list;
                c.anchor_start = anchor_start;
                self.cands = Some(c);
                return;
            }
            if let Some(d) = digit_of(&self.syls[touching]) {
                // docs/spec/english-mixed.md §7.4 (Down): the row of the digit context first, then the digit and its full-width form, then (docs/spec/english-mixed.md §7.7)
                // the syllable the last digit tokens could have been. The punctuation table is not asked.
                let mut list: Vec<(String, usize)> = rows.iter().map(|p| (p.word.clone(), p.reading.len())).collect();
                list.push((d.to_string(), 1));
                list.push((full_width(d).to_string(), 1));
                let mut c = Cands::new(Vec::new(), self.cand_vertical, self.key_scheme == 1, self.vertical_expand);
                if (anchor_start.is_none() || self.cursor == self.syls.len())
                    && let Some((n, syl, word)) = self.digit_syllable_alt(touching + 1)
                {
                    list.push((word, 1));
                    c.dalt = Some(DigitAlt::Syllable { n, syl });
                }
                c.list = list;
                c.rows = rows;
                c.anchor_start = anchor_start;
                self.cands = Some(c);
                return;
            }
            let typed = &self.syls[touching][PUNCT_PREFIX.len()..];
            let ms = self.key_scheme == 1;
            let from_half_punct =
                !ms && self.fixed.iter().any(|f| f.start == touching && f.end == touching + 1 && f.from_half_punct);
            for w in self.punct_candidates_for(typed, from_half_punct, ms, false) {
                list.push((w, 1));
            }
            let mut c = Cands::new(list, self.cand_vertical, ms, self.vertical_expand);
            c.anchor_start = anchor_start;
            self.cands = Some(c);
            return;
        }
        let mut rows = rows;
        rows.retain(|p| p.start < self.cursor);
        self.open_with_rows_for(rows, anchor_start, max_l_cap);
    }

    pub(in crate::engine) fn ms_down_anchor(&self) -> Option<usize> {
        if self.syls.is_empty() {
            None
        } else if self.cursor < self.syls.len() {
            Some(self.cursor)
        } else {
            Some(self.syls.len() - 1)
        }
    }

    /// The length of the run of syllables that touches the cursor and holds no punctuation (docs/spec/keys-and-composition.md §6.1).
    pub(in crate::engine) fn avail(&self) -> usize {
        if self.cursor == 0 {
            (0..self.syls.len()).take_while(|&i| !self.is_punct(i)).count()
        } else {
            (0..self.cursor).rev().take_while(|&i| !self.is_punct(i)).count()
        }
    }

    pub(in crate::engine) fn avail_for(&self, anchor_start: Option<usize>) -> usize {
        match anchor_start {
            None => self.avail(),
            Some(start) => (start..self.syls.len()).take_while(|&i| !self.is_punct(i)).count(),
        }
    }

    pub(in crate::engine) fn cand_span(&self, anchor_start: Option<usize>, l: usize) -> (usize, usize) {
        match anchor_start {
            Some(s) => (s, s.saturating_add(l).min(self.syls.len())),
            None => {
                if self.cursor == 0 {
                    (0, l.min(self.syls.len()))
                } else {
                    (self.cursor.saturating_sub(l), self.cursor)
                }
            }
        }
    }

    /// docs/spec/prediction.md §5: the window's list: the row's items in their order (the words of the user among them), then (without an unfinished
    /// syllable, which has no lexicon candidates) the lexicon's entries for the syllables before the cursor, longest
    /// first, minus the words already listed.
    pub(in crate::engine) fn window_list_for(
        &self,
        rows: Vec<Pred>,
        anchor_start: Option<usize>,
        max_l_cap: Option<usize>,
    ) -> (Vec<(String, usize)>, HashMap<usize, Vec<String>>, Vec<Pred>, Option<(String, usize)>) {
        // docs/spec/english-mixed.md §5.7: the mixed word is the first item of the list; the window then carries no row items (they are
        // told apart by being the first `rows.len()` entries), and no lexicon word has its text.
        let mixed = self.mixed_item();
        // docs/spec/english-mixed.md §4.3: the English word a split took apart follows it (or is first), told apart like the mixed word.
        let whole = self.whole_item();
        let mut rows = if mixed.is_some() || whole.is_some() { Vec::new() } else { rows };
        let unfinished = self.pend.iter().any(Option::is_some);
        let max_cap = max_l_cap.unwrap_or(usize::MAX).min(self.avail_for(anchor_start));
        if !unfinished && anchor_start.is_none() {
            self.user_words_into_row(&mut rows, max_cap);
        }
        let mut seen: HashSet<String> = rows.iter().map(|p| p.word.clone()).collect();
        let mut list: Vec<(String, usize)> = rows.iter().map(|p| (p.word.clone(), p.reading.len())).collect();
        list.extend(mixed.clone());
        list.extend(whole);
        if unfinished {
            self.variant_move_for(&mut list, &mut rows, anchor_start);
            return (list, HashMap::new(), rows, None);
        }
        let learner = self.read_learner();
        let user = used(&self.user_words);
        let today = if learner.is_some_and(Learner::has_new_words) { self.today() } else { 0 };
        for l in (1..=self.max_window_len().min(max_cap)).rev() {
            let (from, to) = self.cand_span(anchor_start, l);
            let key = &self.syls[from..to];
            // The words of the user come first among the same length, the one added last at the top.
            for w in user.into_iter().flat_map(|u| u.words(key)) {
                if seen.insert(w.to_string()) {
                    list.push((w.to_string(), l));
                }
            }
            let lexicon = self.lex.entries_with(key, self.colloq_on());
            // docs/spec/learning.md §8.4: new words first among the same length, so ⌘⌫ reaches them (any weight: a record
            // under ACTIVE is still on disk); one the lexicon has is listed where the lexicon puts it.
            let new = if (NEWWORD_MIN..=NEWWORD_MAX).contains(&l) {
                learner.map_or_else(Vec::new, |lr| lr.new_words_all(key, today))
            } else {
                Vec::new()
            };
            for w in new {
                if !lexicon.iter().any(|(x, _)| *x == w) && seen.insert(w.to_string()) {
                    list.push((w.to_string(), l));
                }
            }
            for (w, _) in lexicon {
                if seen.insert(w.to_string()) {
                    list.push((w.to_string(), l));
                }
            }
        }
        self.variant_move_for(&mut list, &mut rows, anchor_start);
        // Fuzzy input (docs/spec/decoder.md §6.2): after every exact word, the words found through one tolerant
        // syllable, longer readings first, each reading's by score. Nothing is added with the flags 0 and only known syllables.
        // Third-tone sandhi (docs/spec/decoder.md §6.6): the sandhi words of the same span after them, from the composition's position table.
        let mut alt = HashMap::new();
        let t3 = self.t3();
        for l in (1..=self.lex.max_len.min(max_cap)).rev() {
            let (from, to) = self.cand_span(anchor_start, l);
            let key = &self.syls[from..to];
            for (w, reading) in self.lex.tolerant_words(key, self.effective_fuzzy(), &t3[from..to]) {
                if seen.insert(w.to_string()) {
                    alt.insert(list.len(), reading);
                    list.push((w.to_string(), l));
                }
            }
        }
        (list, alt, rows, mixed)
    }

    /// docs/spec/english-mixed.md §5.7: with the cursor at the end and no unfinished syllable, an English token and then the syllables
    /// up to the cursor that the table has as one word: that word and its length (the token and the syllables). Only the readings as
    /// typed are looked up.
    pub(in crate::engine) fn mixed_item(&self) -> Option<(String, usize)> {
        let (a, k) = (self.cursor, self.avail());
        if a != self.syls.len() || k == 0 || a <= k || self.pend.iter().any(Option::is_some) {
            return None;
        }
        let english = english_of(&self.syls[a - k - 1])?;
        self.mixed.as_ref()?.get(english, &self.syls[a - k..a]).map(|w| (w.to_string(), k + 1))
    }

    /// docs/spec/english-mixed.md §4.3: with the cursor at the end and nothing unfinished, right behind the token and the one syllable a split at the
    /// closing key made of an English word: that word in its writing, and its length (the token and the syllable).
    pub(in crate::engine) fn whole_item(&self) -> Option<(String, usize)> {
        let a = self.cursor;
        if a != self.syls.len() || a < 2 || self.pend.iter().any(Option::is_some) {
            return None;
        }
        let (keys, syl) = self.fixed.iter().find(|f| f.start == a - 2 && f.end == a - 1)?.whole.as_ref()?;
        (self.syls[a - 1] == *syl).then(|| (english_writing(keys), 2))
    }

    /// docs/spec/prediction.md §5: a window that carries row items closes (as Esc) when the row's inputs change under it
    /// (prediction off, another profile); its items' keys and filter were made for the old decoding.
    pub(in crate::engine) fn close_row_window(&mut self) {
        if self.cands.as_ref().is_some_and(|c| !c.rows.is_empty()) {
            self.cands = None;
        }
    }

    /// Close an open candidate window carrying English-run row items when English mixing turns off or abbreviation turns on.
    pub(in crate::engine) fn close_english_row_window(&mut self) {
        if self
            .cands
            .as_ref()
            .is_some_and(|c| c.rows.iter().any(|p| p.key == EN_WORD_KEY || p.key.starts_with(EN_PREFIX)))
        {
            self.cands = None;
        }
    }

    /// CORE-ISSUE445: assemble `[rows..., deduped english_writings..., zh?]` for the English token at `touching`.
    pub(in crate::engine) fn english_run_cand_list(
        &self,
        touching: usize,
        rows: &[Pred],
    ) -> Option<(Vec<(String, usize)>, Option<String>)> {
        let raw_word = self.syls.get(touching).and_then(|s| english_of(s))?;
        let f = self.fixed.iter().find(|f| f.start == touching);
        let mut list: Vec<(String, usize)> = rows.iter().map(|p| (p.word.clone(), 1)).collect();
        for w in Self::english_writings(f.map_or(raw_word, |f| f.word.as_str())) {
            if !list.iter().any(|(existing, _)| *existing == w) {
                list.push((w, 1));
            }
        }
        let zh = f
            .and_then(|f| f.zh.clone())
            .and_then(|syl| self.lex.entries(std::slice::from_ref(&syl)).first().map(|(w, _)| (w.to_string(), syl)));
        let zh_syl = if let Some((word, syl)) = zh {
            list.push((word, 1));
            Some(syl)
        } else {
            None
        };
        Some((list, zh_syl))
    }

    pub(in crate::engine) fn open_english_run_candidates(&mut self, touching: usize, rows: Vec<Pred>) {
        let Some((list, zh)) = self.english_run_cand_list(touching, &rows) else { return };
        let mut c = Cands::new(list, self.cand_vertical, self.key_scheme == 1, self.vertical_expand);
        c.rows = rows;
        c.zh = zh;
        self.cands = Some(c);
    }

    /// Opens the window on `window_list_for`; an empty list opens nothing (and the row is gone, as before the prediction row).
    pub(in crate::engine) fn open_with_rows(&mut self, rows: Vec<Pred>) {
        self.open_with_rows_for(rows, None, None);
    }

    pub(in crate::engine) fn open_with_rows_for(
        &mut self,
        rows: Vec<Pred>,
        anchor_start: Option<usize>,
        max_l_cap: Option<usize>,
    ) {
        let (mut list, alt, rows, mixed) = self.window_list_for(rows, anchor_start, max_l_cap);
        let at_end = anchor_start.is_none() || self.cursor == self.syls.len();
        // docs/spec/english-mixed.md §7.7: right after a syllable the digit keys closed, its digits are the last item.
        let digits = self.ld_now.take().filter(|_| at_end && !list.is_empty());
        if let Some(keys) = &digits {
            list.push((keys.clone(), 1));
        }
        // docs/spec/english-mixed.md §6: right after the syllable made from a short word's keys, that word's lower and upper case close the
        // list. Only the one syllable at position `i`, whatever range the window lists.
        let short =
            self.ls_now.take().filter(|(i, _)| at_end && self.cursor == i + 1 && !list.is_empty() && digits.is_none());
        if let Some((_, word)) = &short {
            list.push((word.to_ascii_lowercase(), 1));
            list.push((word.to_ascii_uppercase(), 1));
        }
        if !list.is_empty() {
            let mut c = Cands::new(list, self.cand_vertical, self.key_scheme == 1, self.vertical_expand);
            c.alt = alt;
            c.rows = rows;
            c.mixed = mixed;
            c.dalt = digits.map(DigitAlt::Digits);
            c.short = short;
            c.anchor_start = anchor_start;
            self.cands = Some(c);
        }
    }
}
