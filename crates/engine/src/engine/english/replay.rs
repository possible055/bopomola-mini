use super::index::english_writing;
use crate::engine::composition::{Replay, Shadow};
use crate::engine::{ENGLISH_RECORD_MAX, Engine, EngineError, Layout, Output, Revert};
use crate::language::layout::{TONE_KEYS_STANDARD, TONE_MARKS};
use crate::learn::english_of;

impl Engine {
    /// Whether the latest `key()` reverted the unfinished syllable to its raw keys, and which trigger did (tool hook of zhen-revert
    /// docs/spec/english-mixed.md §13.3; the simulator asks after each key and never repeats the rule).
    #[doc(hidden)]
    pub fn english_reverted(&self) -> Option<Revert> {
        self.reverted
    }

    /// Whether the latest `key()` was a tone key that split an English run into an English token and a syllable (tool hook).
    #[doc(hidden)]
    pub fn english_split(&self) -> bool {
        self.split
    }

    /// The shadow in typed order (test and tool hook): the keycaps of the unfinished syllable's symbols.
    #[doc(hidden)]
    pub fn english_shadow(&self) -> String {
        self.shadow_text()
    }

    /// The key record (test and tool hook; docs/spec/english-mixed.md §2): every key of the unfinished syllable in the order typed.
    #[doc(hidden)]
    pub fn english_record(&self) -> &str {
        &self.typed
    }

    /// The Zhuyin replay of `keys` (test hook; docs/spec/english-mixed.md §2): the syllables it completes and the columns left.
    #[doc(hidden)]
    pub fn english_replay(&self, keys: &str) -> Option<(Vec<String>, [Option<char>; 3])> {
        self.replay(keys).map(|r| (r.done, r.pend))
    }

    /// The unfinished syllable's columns, for the typing simulator (tool hook; no letters, no tone).
    #[doc(hidden)]
    pub fn english_columns(&self) -> [Option<char>; 3] {
        self.pend
    }

    /// docs/spec/english-mixed.md §1.2: where the Zhuyin shadow and revert rules run: English mixing on,
    /// standard layout, and the abbreviation composer off.
    pub(in crate::engine) fn shadow_on(&self) -> bool {
        self.english && !self.abbr && self.layout == Layout::Standard
    }

    /// docs/spec/keys-and-composition.md §9.3: where the ASCII state is available (`set_ascii(1)` keeps the composition and the ASCII branch of
    /// `dispatch_key`/`dispatch_flypy` applies): the standard layout with the abbreviation composer off, or Flypy (`layout = 2`).
    pub(in crate::engine) fn ascii_on(&self) -> bool {
        (!self.abbr && self.layout == Layout::Standard) || self.layout == Layout::Flypy
    }

    pub(in crate::engine) fn clear_shadow(&mut self) {
        self.shadow_key = [None; 3];
        self.typed.clear();
        (self.pend_dup, self.pend_rev, self.pend_plain) = (0, false, false);
    }

    /// Where the reverts become possible with a syllable half typed (the switch turned on, the abbreviation composer off), the shadow
    /// catches up with the columns, so that it always matches them (docs/spec/english-mixed.md §2, §3.1): the keycap of a symbol is the one key.
    pub(in crate::engine) fn sync_shadow(&mut self) {
        if self.shadow_on() && self.pend_prev.is_empty() {
            for col in 0..3 {
                self.shadow_key[col] =
                    self.pend[col].and_then(|sym| self.layout.key_of_symbol(sym)).map(|k| (k, col as u8));
            }
            self.typed = self.shadow_text(); // docs/spec/english-mixed.md §3.1: the record is what the shadow knows
            (self.pend_dup, self.pend_rev) = (0, false);
        }
    }

    /// The keys of the unfinished syllable in the order typed (zhen-reapply).
    pub(in crate::engine) fn shadow_text(&self) -> String {
        let mut keys = self.shadow_key;
        keys.sort_by_key(|e| e.map_or(u16::MAX, |(_, rank)| rank as u16));
        keys.iter().flatten().map(|&(c, _)| c).collect()
    }

    /// `ch` as the entry of column `col`, one after the latest key: a key that replaces a column's key (overwrite off) is the newest,
    /// and the replaced key leaves the record with its symbol.
    pub(in crate::engine) fn shadow_entry(shadow: &[Option<Shadow>; 3], ch: char) -> Shadow {
        (ch, shadow.iter().flatten().map(|&(_, r)| r.saturating_add(1)).max().unwrap_or(0))
    }

    /// docs/spec/english-mixed.md §3.1: one Zhuyin key of the unfinished syllable now sits in column `col`.
    pub(in crate::engine) fn shadow_push(&mut self, ch: char, col: usize) {
        if self.shadow_on() {
            self.shadow_key[col] = Some(Self::shadow_entry(&self.shadow_key, ch));
            if self.typed.len() < ENGLISH_RECORD_MAX {
                self.typed.push(ch);
            }
        }
    }

    /// docs/spec/english-mixed.md §2 (Zhuyin replay): what `keys` make when typed from nothing with English mixing off: a Zhuyin key
    /// goes into its column (replacing what is there), a tone key completes the syllable when the lexicon has it and is ignored
    /// otherwise (rule 10; no adjacent-key acceptance). The shadow and the key record are those of the syllable left unfinished.
    /// `None`: a character that is neither (an upper-case letter, any other character), or a tone key before any Zhuyin key.
    pub(in crate::engine) fn replay(&self, keys: &str) -> Option<Replay> {
        let mut r = Replay::default();
        for ch in keys.chars() {
            if let Some((col, sym)) = Layout::Standard.symbol_of(ch) {
                let later = r.pend[col + 1..].iter().any(Option::is_some);
                r.dup += u32::from(r.shadow[col].is_some_and(|(key, _)| key == ch));
                r.rev |= r.pend[col].is_none() && later && self.english_key_order && self.english_reversal_guard;
                r.shadow[col] = Some(Self::shadow_entry(&r.shadow, ch));
                r.pend[col] = Some(sym);
                if r.typed.len() < ENGLISH_RECORD_MAX {
                    r.typed.push(ch);
                }
                continue;
            }
            let tone = Layout::Standard.tone_of(ch)?;
            let mut syl: String = r.pend.iter().flatten().collect();
            if syl.is_empty() {
                if r.done.is_empty() {
                    return None; // on an empty composition a tone key types its mark (rule 22a): not a replay
                }
                continue; // after a completed syllable a tone key does nothing
            }
            syl.push_str(TONE_MARKS[tone]);
            if !self.lex.entries(std::slice::from_ref(&syl)).is_empty() {
                r = Replay { done: std::mem::take(&mut r.done), ..Replay::default() };
                r.done.push(syl);
            }
        }
        Some(r)
    }

    /// docs/spec/english-mixed.md §2 (Chinese item): the one syllable the replay of `keys` makes (unfinished: with tone 1), when it
    /// makes exactly one and the lexicon has it.
    pub(in crate::engine) fn replay_chinese(&self, keys: &str) -> Option<String> {
        let r = self.replay(keys)?;
        let rest: String = r.pend.iter().flatten().collect();
        let syl = match (r.done.as_slice(), rest.is_empty()) {
            ([], false) => rest,
            ([one], true) => one.clone(),
            _ => return None,
        };
        (!self.lex.entries(std::slice::from_ref(&syl)).is_empty()).then_some(syl)
    }

    /// docs/spec/english-mixed.md §5.3: the English token at `at` goes and an English run opens there, holding its text without the last letter (a
    /// one-letter token just goes). The run opens before the removal, so the decode splits at it (docs/spec/english-mixed.md §4.7).
    pub(in crate::engine) fn reopen_token(&mut self, at: usize) -> Result<(), EngineError> {
        let typed = english_of(&self.syls[at]).unwrap_or_default();
        let word = self.fixed.iter().find(|f| f.start == at).map_or(typed, |f| f.word.as_str());
        // docs/spec/english-mixed.md §5.3: a writing the table put there goes back to what was typed, so taking a letter and typing
        // it again ends as the first time did (`ChatGPT` reopens as `Chatgp`, never `ChatGP`). Any other text is one the user chose
        // (picked from the list, or typed in the ASCII state): it reopens as it stands and the table leaves it alone when it ends.
        // docs/spec/english-mixed.md §5.7: so does the writing the mixed-word table put there.
        let by_table = word == english_writing(typed) || self.fixed.iter().any(|f| f.start == at && f.own.is_some());
        let mut letters = if by_table { typed.to_string() } else { word.to_string() };
        letters.pop();
        self.open_run(letters);
        self.run_ascii = (self.ascii || !by_table) && !self.run.is_empty();
        // docs/spec/english-mixed.md §5.3: a token with a Chinese item reopens as a run a revert opened.
        self.run_rev = !self.run.is_empty() && self.fixed.iter().any(|f| f.start == at && f.zh.is_some());
        self.revert_point = None;
        self.cursor = at;
        self.remove_syllable(at)?;
        self.pred_dirty = true;
        Ok(())
    }

    /// The first key of a new syllable: rule 14.
    pub(in crate::engine) fn start_syllable(&mut self, ch: char, col: usize, sym: char) {
        self.shadow_push(ch, col);
        self.pend[col] = Some(sym);
        self.pred_dirty = true;
    }

    /// The unfinished syllable goes and an English run holding `text` opens at the cursor (the output shows it with the run's
    /// underline). `point`: what the tone moved up brings back (docs/spec/english-mixed.md §4.2), for (c) at a tone key.
    pub(in crate::engine) fn revert_to(
        &mut self,
        kind: Revert,
        text: String,
        point: Option<([Option<char>; 3], [Option<Shadow>; 3], String)>,
    ) -> Result<Output, EngineError> {
        self.clear_pend();
        self.open_run(text);
        self.run_rev = true;
        self.revert_point = point;
        self.reverted = Some(kind);
        self.pred_dirty = true;
        if self.run_divides() {
            self.refresh()?; // the run opened in front of units: they decode apart from it (docs/spec/english-mixed.md §4.7)
        }
        Ok(self.view(true, String::new()))
    }

    /// Rule 9 with a trigger (a) or (b): the Zhuyin key `ch` (symbol `sym` for column `col`) does not go into the columns; the
    /// run is the key record and this key (docs/spec/english-mixed.md §3.2).
    pub(in crate::engine) fn revert_keys(&mut self, kind: Revert, ch: char) -> Result<Output, EngineError> {
        let text = format!("{}{ch}", self.typed);
        self.revert_to(kind, text, None)
    }

    /// Rule 10 with trigger (c): the syllable the lexicon lacks (and no adjacent key rescued it) reverts. Space (`tone` 0) needs only
    /// the mixing switch and ends the run at once, so one token comes out; a tone key needs the key-order switch and leaves the run open
    /// with the digit on it. `None`: not reverted, rule 10 ignores the key as it always did.
    pub(in crate::engine) fn revert_missing(&mut self, tone: usize) -> Result<Option<Output>, EngineError> {
        if !self.shadow_on() || (tone > 0 && !self.english_key_order) {
            return Ok(None);
        }
        let mut text = self.typed.clone();
        let point = (self.pend, self.shadow_key, text.clone());
        if tone == 0 {
            self.clear_pend();
            self.open_run(text);
            self.run_rev = true;
            self.reverted = Some(Revert::Missing);
            let commit = self.end_run()?;
            return Ok(Some(self.view(true, commit)));
        }
        text.push(TONE_KEYS_STANDARD[tone - 1]);
        self.revert_to(Revert::Missing, text, Some(point)).map(Some)
    }
}
