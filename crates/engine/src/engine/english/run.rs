use super::index::{english_table, english_writing};
use crate::engine::composition::{EN_WORD_KEY, Pred};
use crate::engine::{
    ENGLISH_RUN_MAX, Engine, EngineError, Key, KeyKind, Layout, MOD_CAPSLOCK, MOD_SHIFT, Output, PREDICT_MAX,
};
use crate::language::layout::{TONE_KEYS_STANDARD, TONE_MARKS};
use crate::learn::{EN_PREFIX, Learner, PUNCT_PREFIX, english_of};
use std::borrow::Cow;

pub(in crate::engine) fn truncate_previous_ascii_word(run: &mut String) {
    let separator = |c: char| !c.is_ascii_alphanumeric() && c != '_';
    let word_end = run.trim_end_matches(separator).len();
    let start = run[..word_end].rfind(separator).map_or(0, |i| i + 1);
    run.truncate(start);
}

/// An English run as shown and sent. `at` is the Shift+letter that opened it with `set_english_lower_first`: lower case, unless the run
/// holds another upper-case letter (`API`). The run itself keeps the letter as typed, which is how the mixed-word table is asked.
pub(in crate::engine) fn run_as_shown(run: &str, at: Option<usize>) -> Cow<'_, str> {
    let upper = |b: &u8| b.is_ascii_uppercase();
    match at {
        Some(at) if run.as_bytes().get(at).is_some_and(upper) && run.bytes().filter(|b| upper(b)).count() == 1 => {
            Cow::Owned(run.to_ascii_lowercase())
        }
        _ => Cow::Borrowed(run),
    }
}

impl Engine {
    // (`english_writing` is a free function below the impl: the CLI asks it too.)
    /// The writings of an English word, in the order of the window (docs/spec/english-mixed.md §4.4, §5.2): as it stands, then lower case,
    /// Capitalised, UPPER (no repeat).
    pub(in crate::engine) fn english_writings(word: &str) -> Vec<String> {
        let lower = word.to_ascii_lowercase();
        let mut title = lower.clone();
        title[..1].make_ascii_uppercase();
        let mut list: Vec<String> = Vec::new();
        for w in [word.to_string(), lower.clone(), title, lower.to_ascii_uppercase()] {
            if !list.contains(&w) {
                list.push(w);
            }
        }
        list
    }

    /// The one place an English token goes in at the cursor: the unfinished syllable and the shadow go. `zh`: the Chinese syllable a
    /// revert remembers (docs/spec/english-mixed.md §3.2), the last item of the token's writings.
    pub(in crate::engine) fn put_english(
        &mut self,
        reading: String,
        word: String,
        zh: Option<String>,
    ) -> Result<String, EngineError> {
        self.space_english = true;
        self.clear_pend();
        self.pred_dirty = true;
        Ok(self.insert_token(reading, Some(word), zh)?.commit)
    }

    /// docs/spec/english-mixed.md §4.2, §4.3, §4.5: a tone key on the open run. The tail syllable of two or more symbols that the tone makes a
    /// lexicon syllable splits the run: the text before it becomes an English token and the tail a syllable. Anything else puts the
    /// digit on the run.
    pub(in crate::engine) fn run_tone(&mut self, c: char, tone: usize) -> Result<Output, EngineError> {
        let chars: Vec<char> = self.run.chars().collect();
        let mut tail: Vec<(usize, char)> = Vec::new();
        let mut above = 3;
        for ch in chars.iter().rev() {
            match Layout::Standard.symbol_of(*ch) {
                Some((col, sym)) if col < above && tail.len() < 3 => {
                    tail.push((col, sym));
                    above = col;
                }
                _ => break,
            }
        }
        let syl: String = tail.iter().rev().map(|&(_, sym)| sym).chain(TONE_MARKS[tone].chars()).collect();
        if tail.len() < 2 || self.lex.entries(std::slice::from_ref(&syl)).is_empty() {
            let commit = self.run_push(c)?;
            return Ok(self.view(true, commit));
        }
        let mut head = self.take_run_shown();
        head.truncate(chars.len() - tail.len());
        // docs/spec/english-mixed.md §4.4, §5.3: the head is a token in its writing, as typed when the run keeps its text (`end_run`).
        let writing = if std::mem::take(&mut self.run_ascii) { head.clone() } else { english_writing(&head) };
        self.run_rev = false;
        self.revert_point = None;
        self.split = true;
        let mut commit = if head.is_empty() {
            String::new()
        } else {
            self.put_english(format!("{PUNCT_PREFIX}{head}"), writing, None)?
        };
        self.pred_dirty = true;
        commit.push_str(&self.insert_token(syl, None, None)?.commit);
        Ok(self.view(true, commit))
    }

    /// The split `mixed_split` found: U becomes an English token, the syllable a finished syllable behind it, the run closes; the decoder
    /// then has the table's word behind the token as behind any other (`mixed_edges`).
    pub(in crate::engine) fn run_split(&mut self, u: String, syl: String, tone: usize) -> Result<Output, EngineError> {
        // docs/spec/english-mixed.md §4.3: the keys as an English word (a tone key that closed the run is one of them, Space is not).
        let mut keys = self.take_run_shown();
        keys.extend((tone > 0).then(|| TONE_KEYS_STANDARD[tone - 1]));
        let lower = keys.to_ascii_lowercase();
        let word = english_table().contains_key(&lower) || self.auto_table.as_ref().is_some_and(|t| t.has(&lower));
        self.run_rev = false;
        self.revert_point = None;
        self.split = true;
        let writing = english_writing(&u);
        let mut commit = self.put_english(format!("{PUNCT_PREFIX}{u}"), writing, None)?;
        commit.push_str(&self.insert_token(syl.clone(), None, None)?.commit);
        if word
            && self.cursor >= 2
            && let Some(f) = self.fixed.iter_mut().find(|f| f.end == self.cursor - 1 && f.start + 1 == self.cursor - 1)
        {
            f.whole = Some((keys, syl));
        }
        Ok(self.view(true, commit))
    }

    /// docs/spec/prediction.md §3.5: the row of an open letters-only English run (opened by Shift or by a revert, never in
    /// the ASCII state), with the cursor at the end. First the mixed words when the run was not opened by a revert and is 1 to 16
    /// upper-case letters U: the writings of the table's rows for U, those with a learned `^en:` record first by weight, the rest
    /// by count, then by writing. Then the English words that start with the run's letters and are longer, by count (those without
    /// one last), then by the word. `PREDICT_MAX` items in all, of which the completions get at least three (or all of them, when fewer).
    pub(in crate::engine) fn run_row(&mut self) -> Vec<Pred> {
        let u = self.run.clone();
        let letters = (1..=ENGLISH_RUN_MAX).contains(&u.len()) && u.bytes().all(|b| b.is_ascii_alphabetic());
        if !(letters && self.predict_on && self.english && !self.run_ascii && self.cursor == self.syls.len()) {
            return Vec::new();
        }
        let shown = self.run_shown().into_owned();
        self.run_row_for(&u, &shown, self.cursor)
    }

    /// `shown` is `u` as displayed: the completions continue it.
    pub(in crate::engine) fn run_row_for(&mut self, u: &str, shown: &str, start: usize) -> Vec<Pred> {
        let mut rows: Vec<Pred> = Vec::new();
        if let Some(table) =
            self.mixed.as_ref().filter(|_| !self.run_rev && u.len() <= 16 && u.bytes().all(|b| b.is_ascii_uppercase()))
        {
            let key = format!("{EN_PREFIX}{}", u.to_ascii_lowercase());
            let learner = self.read_learner();
            let today = if learner.is_none_or(Learner::is_empty) { 0 } else { self.today() };
            rows = table
                .of_english(u)
                .into_iter()
                .map(|(w, r, _)| Pred {
                    word: w.to_string(),
                    reading: r.to_vec(),
                    start,
                    weight: learner.map_or(0.0, |l| l.en_weight(&key, r, w, today)),
                    key: key.clone(),
                    from_next: false,
                })
                .collect();
            rows.sort_by(|a, b| b.weight.total_cmp(&a.weight)); // stable: `of_english` gives the count order
        }
        let mut words: Vec<Pred> = Vec::new();
        if self.en_complete {
            let index = self.english_index();
            let lower = u.to_ascii_lowercase();
            let mut hits: Vec<(&str, Option<u64>)> = index.completions(&lower).collect();
            // A count of `None` sorts last: `Some(n)` compares above it.
            let order = |a: &(&str, Option<u64>), b: &(&str, Option<u64>)| b.1.cmp(&a.1).then(a.0.cmp(b.0));
            if hits.len() > PREDICT_MAX {
                hits.select_nth_unstable_by(PREDICT_MAX - 1, order);
                hits.truncate(PREDICT_MAX);
            }
            hits.sort_by(order);
            let caps = u.len() >= 2 && u.bytes().take(2).all(|b| b.is_ascii_uppercase());
            words = hits
                .into_iter()
                .map(|(w, _)| {
                    let word = match english_table().get(w) {
                        Some(official) => official.to_string(),
                        None if caps => w.to_ascii_uppercase(),
                        None => format!("{shown}{}", w.get(u.len()..).unwrap_or("")),
                    };
                    Pred {
                        word,
                        reading: Vec::new(),
                        start,
                        weight: 0.0,
                        key: EN_WORD_KEY.to_string(),
                        from_next: false,
                    }
                })
                .collect();
        }
        rows.truncate(PREDICT_MAX - words.len().min(3));
        words.truncate(PREDICT_MAX - rows.len());
        rows.extend(words);
        rows
    }

    pub(in crate::engine) fn run_shown(&self) -> Cow<'_, str> {
        run_as_shown(&self.run, self.run_lower)
    }

    pub(in crate::engine) fn take_run_shown(&mut self) -> String {
        let shown = self.run_shown().into_owned();
        self.open_run(String::new());
        shown
    }

    /// A run no Shift+letter opened starts with `text`.
    pub(in crate::engine) fn open_run(&mut self, text: String) {
        self.run = text;
        self.run_lower = None;
    }

    /// Ends the run: its text becomes an English token at the cursor (reading `PUNCT_PREFIX` + the text as typed). Returns what the unit
    /// that reaches `MAX_SYLLABLES` sent, if it did. The token of a run a revert opened carries the Chinese item of its characters
    /// (docs/spec/english-mixed.md §3.3).
    pub(in crate::engine) fn end_run(&mut self) -> Result<String, EngineError> {
        self.clear_pred(); // docs/spec/prediction.md §3.5: the run's row goes with the run, whoever ends it (a key, a setting)
        let word = self.take_run_shown();
        // docs/spec/english-mixed.md §4.4: the token shows the word's writing; a run typed in the ASCII state stays as typed.
        let writing = if std::mem::take(&mut self.run_ascii) { word.clone() } else { english_writing(&word) };
        self.revert_point = None;
        let zh = if std::mem::take(&mut self.run_rev) { self.replay_chinese(&word) } else { None };
        self.put_english(format!("{PUNCT_PREFIX}{word}"), writing, zh)
    }

    /// A character on the run; the 33rd ends it and starts the next one. Returns what ending sent, if it sent anything.
    pub(in crate::engine) fn run_push(&mut self, c: char) -> Result<String, EngineError> {
        let commit = if self.run.len() == ENGLISH_RUN_MAX { self.end_run()? } else { String::new() };
        self.run_lower = self.run_lower.filter(|&at| at < self.run.len());
        self.run.push(c);
        self.run_ascii |= self.ascii;
        self.revert_point = None; // the run was changed: no tone moved up
        Ok(commit)
    }

    /// A setting that ends English mixing (`set_english(false)`, `set_abbreviation(true)`) keeps the run as a token.
    pub(in crate::engine) fn settle_run(&mut self) -> Result<Output, EngineError> {
        let commit = if self.run.is_empty() { String::new() } else { self.end_run()? };
        Ok(self.view(true, commit))
    }

    /// Shift+letter with English mixing on: the key record (every key is a Zhuyin key, and a run takes all of them, docs/spec/english-mixed.md §4.2) and
    /// `letter` open a run. An open window closes with it.
    pub(in crate::engine) fn start_run(&mut self, letter: char) -> Result<Output, EngineError> {
        let keep = std::mem::take(&mut self.typed);
        self.cands = None;
        self.clear_pend();
        self.open_run(keep);
        let commit = self.run_push(letter)?;
        self.run_lower = (self.english_lower_first && !self.ascii).then(|| self.run.len() - 1);
        self.pred_dirty = true; // docs/spec/prediction.md §3.5: the run's own row
        if self.run_divides() {
            self.refresh()?; // the run opened in front of units: they decode apart from it (docs/spec/english-mixed.md §4.7)
        }
        Ok(self.view(true, commit))
    }

    /// A run that closed without becoming a token (Esc, Backspace to empty): the composition decodes as one stretch again, since
    /// the split of docs/spec/english-mixed.md §4.7 holds only while the run is open. Nothing to do while letters are left.
    pub(in crate::engine) fn run_closed(&mut self) -> Result<(), EngineError> {
        if self.run.is_empty() && !self.syls.is_empty() {
            self.refresh()?;
        }
        Ok(())
    }

    /// docs/spec/english-mixed.md §4.2 (tone moved up): the run is a revert (c) at a tone key, not changed since, and `ch` is a Zhuyin key of a column that revert left
    /// free; when the columns with `ch` and that tone make a syllable of the lexicon, the Zhuyin comes back with `ch` in its column and the tone closes it. `None`
    /// (nothing done) when any of that is not so. Only with the reversal guard on; the caller checks it.
    pub(in crate::engine) fn tone_early(&mut self, ch: char) -> Result<Option<Output>, EngineError> {
        let Some((col, sym)) = Layout::Standard.symbol_of(ch) else { return Ok(None) };
        let Some((pend, shadow, record)) = &self.revert_point else { return Ok(None) };
        let (pend, shadow) = (*pend, *shadow);
        let Some(tone) = self.run.chars().last().and_then(|c| Layout::Standard.tone_of(c)) else { return Ok(None) };
        if pend[col].is_some() || self.run.chars().count() != record.chars().count() + 1 {
            return Ok(None);
        }
        let mut cols = pend;
        cols[col] = Some(sym);
        let mut syl: String = cols.iter().flatten().collect();
        syl.push_str(TONE_MARKS[tone]);
        if self.lex.entries(std::slice::from_ref(&syl)).is_empty() {
            return Ok(None);
        }
        self.run.clear();
        self.run_ascii = false;
        self.run_rev = false;
        self.revert_point = None;
        (self.pend, self.shadow_key) = (pend, shadow);
        self.typed = self.shadow_text(); // the keys a later key replaced are forgotten: the syllable is read as Zhuyin
        self.shadow_push(ch, col);
        self.pend[col] = Some(sym);
        self.finish_syllable(tone, Vec::new(), false).map(Some)
    }

    /// A key while the run is open (docs/spec/english-mixed.md §4.1, §4.2, §4.3, §4.5): letters and the Zhuyin keys that are not letters
    /// go on it, a tone key goes on it or splits it, Backspace and Esc take it off, Space ends it and is eaten, Down under Standard
    /// layout with a non-empty passive prediction row ends it and opens the merged candidate window (docs/spec/prediction.md §5), and every
    /// other key ends it and is then handled as it would be. Esc on a run a revert opened puts the Zhuyin replay of its characters in its place.
    pub(in crate::engine) fn run_key(&mut self, k: Key, old: Vec<Pred>) -> Result<Output, EngineError> {
        let m = k.modifiers;
        if self.english_reversal_guard
            && k.kind == KeyKind::Char
            && m == 0
            && let Some(o) = self.tone_early(k.ch)?
        {
            return Ok(o);
        }
        // docs/spec/english-mixed.md §4.3: Space or a tone key that closes a syllable of the mixed-word table behind upper-case letters splits the run.
        let closing = match k.kind {
            KeyKind::Space if m == 0 => Some(0),
            KeyKind::Char if m == 0 => Layout::Standard.tone_of(k.ch),
            _ => None,
        };
        if let Some((t, (u, syl))) = closing.and_then(|t| Some((t, self.mixed_split(t)?))) {
            return self.run_split(u, syl, t);
        }
        let caps_letter = self.key_scheme == 1 && m == (MOD_SHIFT | MOD_CAPSLOCK);
        if k.kind == KeyKind::Char && (m == 0 || m == MOD_SHIFT || caps_letter) && k.ch.is_ascii_alphabetic() {
            let c = if m == MOD_SHIFT { k.ch.to_ascii_uppercase() } else { k.ch.to_ascii_lowercase() };
            let commit = self.run_push(c)?;
            self.pred_dirty = true; // docs/spec/prediction.md §3.5: the run's row follows its letters
            return Ok(self.view(true, commit));
        }
        if k.kind == KeyKind::Char && m == 0 {
            if Layout::Standard.symbol_of(k.ch).is_some() {
                let commit = self.run_push(k.ch)?;
                return Ok(self.view(true, commit));
            }
            if let Some(tone) = Layout::Standard.tone_of(k.ch) {
                return self.run_tone(k.ch, tone);
            }
        }
        match k.kind {
            KeyKind::Backspace => {
                self.run.pop();
                self.run_ascii &= !self.run.is_empty();
                self.run_rev &= !self.run.is_empty();
                self.revert_point = None;
                self.pred_dirty = true;
                self.run_closed()?;
                self.handled()
            }
            KeyKind::Esc => {
                let text = std::mem::take(&mut self.run);
                self.run_ascii = false;
                self.revert_point = None;
                // docs/spec/english-mixed.md §4.5: a run a revert opened becomes the Zhuyin its characters replay to; any other run just goes.
                let replay = if std::mem::take(&mut self.run_rev) { self.replay(&text) } else { None };
                self.pred_dirty = true;
                let mut commit = String::new();
                if let Some(r) = replay {
                    for syl in r.done {
                        commit.push_str(&self.insert_token(syl, None, None)?.commit);
                        // rule 10
                    }
                    (self.pend, self.shadow_key, self.typed) = (r.pend, r.shadow, r.typed);
                    // docs/spec/english-mixed.md §16.1: Esc asked for the Zhuyin; the closing key of the syllable it left unfinished is not a decision point.
                    self.pend_plain = self.pend.iter().any(Option::is_some);
                }
                self.run_closed()?;
                Ok(self.view(true, commit))
            }
            KeyKind::Space => {
                // docs/spec/keys-and-composition.md §4.1.4: where `space_follows` the run, one press ends it and types the space (or commits).
                if m == 0
                    && let Some(r) = self.pref_space_after_run()
                {
                    return r;
                }
                let commit = self.end_run()?;
                Ok(self.view(true, commit))
            }
            KeyKind::Down if m == 0 && self.layout == Layout::Standard && !old.is_empty() => {
                self.end_run_open_candidates(old)
            }
            _ => self.end_run_then(k),
        }
    }

    /// CORE-ISSUE445 (docs/spec/prediction.md §5, docs/spec/english-mixed.md §4.2): under Standard layout, Down on an
    /// open English run with a non-empty prediction row ends the run into an English token and opens the candidate
    /// window carrying `[rows..., deduped english_writings..., zh?]` with item 0 selected.
    pub(in crate::engine) fn end_run_open_candidates(&mut self, mut rows: Vec<Pred>) -> Result<Output, EngineError> {
        let commit = self.end_run()?;
        self.pred_dirty = false;
        if self.cursor == 0 || english_of(&self.syls[self.cursor - 1]).is_none() {
            return Ok(self.view(true, commit));
        }
        let touching = self.cursor - 1;
        for p in &mut rows {
            p.start = touching;
        }
        self.open_english_run_candidates(touching, rows);
        Ok(self.view(true, commit))
    }

    /// Ends the run, then handles `k` on what is left; what ending sent goes first in this output. Enter that ended a run which
    /// sent everything stops there.
    pub(in crate::engine) fn end_run_then(&mut self, k: Key) -> Result<Output, EngineError> {
        let commit = self.end_run()?;
        if k.kind == KeyKind::Enter && !commit.is_empty() && self.syls.is_empty() {
            return Ok(self.view(true, commit));
        }
        // The row is recomputed now, before the key: `pred_dirty` would overwrite the candidates this key may open (Down).
        self.pred_dirty = false;
        self.recompute_pred();
        let mut o = self.dispatch(k)?;
        o.commit.insert_str(0, &commit);
        Ok(o)
    }
}
