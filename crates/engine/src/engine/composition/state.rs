use crate::lm::{CappedLexicon, Lm};
use crate::predict::DigitWords;
use std::sync::Arc;

/// What `Engine::en_cache` builds: the best entry of every word of the English table, for one (lexicon, model, table).
pub(in crate::engine) struct EnWords {
    pub(in crate::engine) key: (usize, (u64, usize, usize)),
    pub(in crate::engine) words: DigitWords,
}

/// One word of the displayed best path.
#[derive(Clone)]
pub(in crate::engine) struct PathWord {
    pub(in crate::engine) word: String,
    pub(in crate::engine) lp: f64,
    /// The decoded word matched a rule 10 record (`DecodedWord.5` is set). Its lp is its own entry's: the pool is the unlifted decode (docs/spec/learning.md §7.2),
    /// so the marker is information about the path, not what the learning guard or `total_score` decide by.
    pub(in crate::engine) sinit: bool,
    pub(in crate::engine) is_punct: bool,
    pub(in crate::engine) delta: f64,
    /// Syllables the word covers (punctuation is 1).
    pub(in crate::engine) syllables: usize,
    /// The Han part of a mixed word, put out through the decoder's edge (`DecodedWord.6`, docs/spec/decoder.md §4.7): `lp` is the edge's whole score.
    pub(in crate::engine) mixed: bool,
}

/// docs/spec/prediction.md §3.5: the key of an English completion in the row of an open run (no record is ever kept under it).
pub(in crate::engine) const EN_WORD_KEY: &str = "^enword";

/// docs/spec/keys-and-composition.md §5.3: the window W (characters) when no small model is loaded, so the head freeze does not depend on one: the shipping
/// model's `ctx` 64 minus 3. With a model loaded W is its `ctx - 3`.
pub(in crate::engine) const CAP_WINDOW_NO_MODEL: usize = 61;
/// docs/spec/keys-and-composition.md §5.3: once a free stretch is longer than W the freeze goes on down to W - H characters, so a head that has left the
/// window is not decoded again and only about one key in H decodes twice (measured: with H = 0 almost every key past W froze one more word and
/// decoded twice, 26 ms against 13 to 17 expected).
pub(in crate::engine) const CAP_BUFFER: usize = 16;

/// docs/spec/keys-and-composition.md §5.3 step 3: a word that was not frozen before the key is not frozen when it ends less than this many syllables
/// before the longest common prefix of the syllables before and after the key, i.e. right at the edit. Typing in the middle of a long stretch
/// would otherwise freeze the syllable just typed as a single character on the next key (Home, ㄉㄧㄢˋ, ㄋㄠˇ showed 店腦), and a word of
/// several syllables could not form any more. Four is the longest word the typing is likely still completing (`PREDICT_BACK` is five for
/// the prediction row). Words that were already frozen are put back whatever their distance (release-then-refreeze, tests 3 and 4).
pub(in crate::engine) const CAP_EDGE: usize = 4;

/// What `cap_snapshot` keeps of the state before a key (docs/spec/keys-and-composition.md §5.3 step 1).
pub(in crate::engine) struct CapSnap {
    /// Each word of `path` with the syllables it covers.
    pub(in crate::engine) path: Vec<(String, usize)>,
    pub(in crate::engine) syls: Vec<String>,
    pub(in crate::engine) generation: u64,
    /// The ranges of the frozen words of the composition before the key (the pieces of a Backspace included).
    pub(in crate::engine) frozen: Vec<(usize, usize)>,
}

pub(in crate::engine) struct Fixed {
    pub(in crate::engine) start: usize,
    pub(in crate::engine) end: usize,
    pub(in crate::engine) word: String,
    /// S4: the text the span showed before the candidate pick, when the pick is a pending learn
    /// (chosen while learning was on, not punctuation). Learned at commit if still on and different.
    /// `Some("")` is a prediction pick (docs/spec/learning.md §4.3): nothing was displaced, so nothing halves.
    pub(in crate::engine) pre: Option<String>,
    /// The context key a prediction pick is recorded under, fixed when the row was built: re-decoding after the pick can
    /// change the text before the start, so the commit must not recompute it (docs/spec/learning.md §4.3). `None` for candidate picks.
    pub(in crate::engine) key: Option<String>,
    /// Fixed by the engine, not a setting (docs/spec/keys-and-composition.md §6.3): the words outside a candidate re-pick or a
    /// prediction pick (docs/spec/keys-and-composition.md §6.3), and the pieces a Backspace leaves of a deleted word (docs/spec/keys-and-composition.md §6.5). Never learned.
    /// Released when a newly typed syllable merges with it into a lexicon word (docs/spec/keys-and-composition.md §6.4; the merged word decodes
    /// freely since docs/spec/keys-and-composition.md §6.4) and when the candidate window's ⌘⌫ forgets an entry in effect over a span it overlaps
    /// (docs/spec/keys-and-composition.md §6.6); the Backspace pieces also when any syllable is typed (`split_off`, docs/spec/keys-and-composition.md §6.5).
    pub(in crate::engine) frozen: bool,
    /// A frozen single character a Backspace or Delete left of the word it deleted from (docs/spec/keys-and-composition.md §6.5). Any newly typed
    /// syllable drops all of these before it decodes (docs/spec/keys-and-composition.md §6.5); nothing else does.
    pub(in crate::engine) split_off: bool,
    /// The synthetic sentence-start keys the displaced word was shown under when this candidate pick was made, when the
    /// span's context key was `^`: `^>` + the next reading, and for a single character the mid and fine keys the syllables after it
    /// made then (docs/spec/learning.md §7.1). The commit halves the displaced word under each one that is not a key of the commit
    /// (the user may have typed on after the pick). Empty otherwise.
    pub(in crate::engine) pick_keys: Vec<String>,
    /// docs/spec/english-mixed.md §3.2 (docs/spec/english-mixed.md §3.3, §5.2): for an English token a revert made, the unfinished syllable (tone 1) the
    /// keys would have made when the lexicon has it, so the token can be turned back into that Chinese syllable. `None` for every other fixed word.
    pub(in crate::engine) zh: Option<String>,
    /// docs/spec/learning.md §8.5: the new words (reading, word) of the path this pick displaced, chosen while learning was on;
    /// each is halved at a commit with learning on.
    pub(in crate::engine) displaced_new: Vec<(Vec<String>, String)>,
    /// docs/spec/english-mixed.md §5.7: for an English token, the mixed word behind it. Default for every other fixed word.
    pub(in crate::engine) mixed: MixedMark,
    /// docs/spec/english-mixed.md §4.4: for an English token that shows the table's writing of the English part (the path shown takes the mixed word behind
    /// it), the text it had before: it comes back when the path no longer takes the mixed word. `None` for every other fixed word.
    pub(in crate::engine) own: Option<String>,
    /// docs/spec/english-mixed.md §4.3: for the token a split at the closing key made, when the keys of the run (with the tone key that closed it) are an
    /// English word the core knows: those keys and the syllable the split made. The window lists the word while that syllable alone stands
    /// behind the token with the cursor at the end (`mixed_sweep` drops it otherwise).
    pub(in crate::engine) whole: Option<(String, String)>,
    /// Partial half-width punctuation (`set_half_punct`): unit inserted via `half_punct_of`, so `open_candidates` expands it to its full-width alternatives.
    pub(in crate::engine) from_half_punct: bool,
}

/// docs/spec/english-mixed.md §5.7: the mixed word behind one English token.
#[derive(Clone, Copy, Default, PartialEq)]
pub(in crate::engine) struct MixedMark {
    /// The user chose the token's writing, or the English word a split took apart: the table's word is no candidate behind this token again.
    pub(in crate::engine) dead: bool,
    /// The syllables behind the token came from the row of the open English run with learning on (docs/spec/learning.md §4.3), this many: recorded at the
    /// commit when the text shown over the token and them is that row's writing. 0: no such pick.
    pub(in crate::engine) picked: usize,
}

impl Fixed {
    /// A word the engine fixed on its own (docs/spec/keys-and-composition.md §6.3): not learned, not a user choice.
    pub(in crate::engine) fn frozen(start: usize, end: usize, word: String) -> Self {
        Fixed {
            start,
            end,
            word,
            pre: None,
            key: None,
            pick_keys: Vec::new(),
            zh: None,
            frozen: true,
            split_off: false,
            displaced_new: Vec::new(),
            mixed: MixedMark::default(),
            own: None,
            whole: None,
            from_half_punct: false,
        }
    }
}

/// One item of the prediction row: the word, the compatible reading that scored it, and the syllable index where
/// the word starts.
pub(in crate::engine) struct Pred {
    pub(in crate::engine) word: String,
    pub(in crate::engine) reading: Vec<String>,
    pub(in crate::engine) start: usize,
    /// The start's context key (`context_key` of the left context and the display before the start).
    pub(in crate::engine) key: String,
    /// Decayed weight of the learned (key, reading, word) record at the start's context (0: not learned).
    pub(in crate::engine) weight: f64,
    /// Whether this item came from zero-key next-word prediction (`PGroup::Next`, `PRED-CHAIN-2`).
    pub(in crate::engine) from_next: bool,
}

/// docs/spec/keys-and-composition.md §4.1.1 rule 16u: what the first Up press of a run fixed. The run goes on only while the syllables and the cursor are
/// as the last press left them and the character before the cursor is the one it put there; anything else starts a new run.
pub(in crate::engine) struct UpRun {
    pub(in crate::engine) syls: Vec<String>,
    pub(in crate::engine) cursor: usize,
    /// The character shown at the first press, then the single characters of the syllable in §6.1 order.
    pub(in crate::engine) base: Vec<String>,
    /// The positions in `base` the next presses take (2, then 1, those that exist); empty: the next press opens the window.
    pub(in crate::engine) steps: Vec<usize>,
    /// The character the last press put before the cursor.
    pub(in crate::engine) shown: String,
}

/// Loaded bigram model and the capped lexicon built from it (decoding only).
#[derive(Clone)]
pub(in crate::engine) struct LmState {
    pub(in crate::engine) lm: Arc<Lm>,
    pub(in crate::engine) capped: Arc<CappedLexicon>,
}

/// docs/spec/english-mixed.md §2: a Zhuyin replay (`Engine::replay`): the syllables completed, then the unfinished syllable's columns,
/// shadow and key record.
#[derive(Default)]
pub(in crate::engine) struct Replay {
    pub(in crate::engine) done: Vec<String>,
    pub(in crate::engine) pend: [Option<char>; 3],
    pub(in crate::engine) shadow: [Option<Shadow>; 3],
    pub(in crate::engine) typed: String,
    /// docs/spec/english-mixed.md §16.1: the unfinished syllable's counts (`pend_dup`, `pend_rev`), as typing these keys counts them.
    pub(in crate::engine) dup: u32,
    pub(in crate::engine) rev: bool,
}

/// A shadow entry: the keycap and its arrival rank (see `Engine::shadow_key`).
pub(in crate::engine) type Shadow = (char, u8);

pub(in crate::engine) struct PredPreview {
    pub(in crate::engine) sel: usize,
    pub(in crate::engine) rerank: Option<crate::engine::RerankResult>,
}
