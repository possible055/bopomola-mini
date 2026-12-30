use crate::Lexicon;
use crate::engine::composition::Pred;
use crate::engine::english::{ENGLISH_FILES, EnIndex, english_table, english_table_of};
use crate::engine::jobs::{PCall, PGroup, PHit, PQuery, Swap, assemble_chain_row, sinit_b, sinit_swap};
use crate::engine::*;
use crate::english_auto::AutoTable;
use crate::learn::context_key;
use crate::lm::{Scored, history};
use crate::predict::{Mode, Unit};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[cfg(test)]
mod up_run_tests {
    use super::*;

    /// docs/spec/keys-and-composition.md §4.1.1 rule 16u: after a call that is not a key, the next Up goes on with the run only if the syllables, the cursor
    /// and the character before the cursor are what the last press left. Each case changes one of the three in the stored run (as a call that rewrote the
    /// composition would, with no key in between to clear it) and presses Up twice: a new run swaps on both presses, a run that went on would open the window
    /// on the second.
    #[test]
    fn a_changed_composition_starts_a_new_run() {
        let text: String = (0..30).map(|i| format!("ㄋㄧˇ {} -1.0\n", char::from_u32(0x4E00 + i).unwrap())).collect();
        let lex = Arc::new(Lexicon::parse(&text).unwrap());
        let l: Vec<String> = lex.entries(&["ㄋㄧˇ".to_string()]).into_iter().map(|(w, _)| w.to_string()).collect();
        let up = |e: &mut Engine| e.key(Key::new(KeyKind::Up)).unwrap();
        type Change = fn(&mut UpRun);
        let changes: [(&str, Change); 4] = [
            ("nothing", |_| {}),
            ("syllables", |r| r.syls.push("ㄋㄧˇ".to_string())),
            ("cursor", |r| r.cursor += 1),
            ("shown", |r| r.shown = "x".to_string()),
        ];
        for (name, change) in changes {
            let mut e = Engine::with_lexicon(lex.clone(), Layout::Standard);
            e.set_candidate_vertical(true).unwrap();
            e.set_key_scheme(1).unwrap();
            for c in ['s', 'u', '3'] {
                e.key(Key::ch(c, 0)).unwrap();
            }
            assert_eq!(up(&mut e).preedit, l[2], "{name}: the 1st press");
            change(e.up_run.as_mut().expect("a run after the 1st press"));
            assert_eq!(up(&mut e).preedit, l[1], "{name}: [l0, l1, l2][1] or [l2, l0, l1][2]");
            let o = up(&mut e);
            if name == "nothing" {
                assert!(
                    o.selected == Some(0) && o.candidates.first() == Some(&l[1]),
                    "nothing changed: the run goes on, the 3rd press opens"
                );
            } else {
                assert!(
                    o.selected.is_none() && o.preedit == l[0],
                    "{name}: a new run, its 2nd press swaps to [l2, l0, l1][1]"
                );
            }
        }
    }
}

#[cfg(test)]
mod variant_move_tests {
    use super::*;

    /// docs/spec/decoder.md §2.3: two row items under one reading, the less-typed one first. Untaught, the window step moves
    /// it behind the common one (rows follow); taught (a learned weight), it stays where learning put it.
    #[test]
    fn a_taught_less_typed_row_item_keeps_its_place() {
        let v = crate::VariantOrder::parse("ㄕ\t溼\t濕\tx\n").unwrap();
        let lex = Lexicon::parse_with_variants("ㄕ 濕 -1.0\nㄕ 溼 -2.0\n", None, Some(&v)).unwrap();
        let e = Engine::with_lexicon(Arc::new(lex), Layout::Standard);
        let pred = |w: &str, weight: f64| Pred {
            word: w.to_string(),
            reading: vec!["ㄕ".to_string()],
            start: 0,
            key: String::new(),
            weight,
            from_next: false,
        };
        for (weight, want) in [(0.0, ["濕", "溼"]), (1.0, ["溼", "濕"])] {
            let mut rows = vec![pred("溼", weight), pred("濕", 0.0)];
            let mut list: Vec<(String, usize)> = rows.iter().map(|p| (p.word.clone(), 1)).collect();
            e.variant_move_for(&mut list, &mut rows, None);
            assert_eq!(list.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), want, "weight {weight}: the list");
            assert_eq!(
                rows.iter().map(|p| p.word.as_str()).collect::<Vec<_>>(),
                want,
                "weight {weight}: rows follow the list"
            );
        }
    }
}

/// docs/spec/english-mixed.md §6, the one rule for the short-word mark: only a key that changed nothing as a whole gives it back. A key that
/// ends an English run (or a digit buffer) and then dispatches itself again has changed something, whatever the second call does nothing
/// about. The mark and a run never meet in typing (a run opens with a key that takes the mark), so the state is set by hand.
#[cfg(test)]
mod short_mark_tests {
    use super::*;

    fn engine() -> Engine {
        let mut e = Engine::with_lexicon(Arc::new(Lexicon::parse("ㄅㄚ 爸 -1.0\n").unwrap()), Layout::Standard);
        e.set_english(true).unwrap();
        e
    }

    #[test]
    fn a_key_that_ends_a_run_and_then_does_nothing_keeps_the_mark_taken() {
        let mut e = engine();
        e.key(Key::ch('w', MOD_SHIFT)).unwrap(); // the run `W`
        e.last_short = Some((0, "ai".to_string()));
        let o = e.key(Key::new(KeyKind::Up)).unwrap(); // ends the run (a token), then Up does nothing in the inner dispatch
        assert!(o.handled && e.syls.len() == 1, "premise: the run became a token");
        assert!(e.last_short.is_none(), "the key changed something: the mark is not given back");
        // The same Up on a composition with no run changes nothing: the mark is given back.
        e.last_short = Some((0, "ai".to_string()));
        e.key(Key::new(KeyKind::Up)).unwrap();
        assert!(e.last_short.is_some(), "a key that changed nothing gives the mark back");
    }

    #[test]
    fn the_up_key_of_an_open_digit_buffer_follows_the_same_rule() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
        let mut e = Engine::new(&root.join("data/lexicon"), Layout::Standard).unwrap();
        e.load_lm(&root.join("data/lm/bigram.sjlm")).unwrap();
        e.set_english(true).unwrap();
        e.key(Key::ch('1', 0)).unwrap();
        assert!(e.drun.is_some(), "premise: a digit buffer is open");
        e.last_short = Some((0, "ai".to_string()));
        e.key(Key::new(KeyKind::Up)).unwrap();
        assert!(e.drun.is_some() && e.last_short.is_some(), "Up in the buffer changes nothing: the mark stays");
    }
}

#[cfg(test)]
mod sinit_tests {
    use super::*;

    /// A path of one-character words `text`; `fuzzy` marks its last word as a fuzzy-sound one. `score` is its (unlifted) score.
    fn scored(text: &'static str, score: f64, fuzzy: bool) -> Scored<'static> {
        let n = text.chars().count();
        (
            score,
            text.char_indices()
                .enumerate()
                .map(|(i, (at, c))| {
                    (
                        crate::WordBuf::Borrowed(&text[at..at + c.len_utf8()]),
                        0.0,
                        0.0,
                        1,
                        fuzzy && i + 1 == n,
                        None,
                        false,
                    )
                })
                .collect(),
        )
    }
    fn path(text: &'static str, fuzzy: bool) -> Scored<'static> {
        scored(text, 0.0, fuzzy)
    }
    fn named(prefix: &str, i: usize) -> &'static str {
        Box::leak(format!("{prefix}{i}").into_boxed_str())
    }
    const LEARNED: [(char, f64); 1] = [('照', 0.5)];

    /// docs/spec/learning.md §7.4: `b` is the weight of the learned character the path's text starts with, however the path cuts its words.
    #[test]
    fn b_is_the_weight_of_the_first_character() {
        assert_eq!(sinit_b(&path("照建議", false).1, &LEARNED), 0.5);
        assert_eq!(sinit_b(&path("趙建議", false).1, &LEARNED), 0.0);
        assert_eq!(sinit_b(&path("建議照", false).1, &LEARNED), 0.0, "only the first character counts");
        assert_eq!(
            sinit_b(
                &[
                    (crate::WordBuf::Borrowed("照建"), 0.0, 0.0, 2, false, None, false),
                    (crate::WordBuf::Borrowed("議"), 0.0, 0.0, 1, false, None, false)
                ],
                &LEARNED
            ),
            0.5,
            "inside a two-character word"
        );
        assert_eq!(sinit_b(&[], &LEARNED), 0.0);
        assert_eq!(sinit_b(&path("照", false).1, &[]), 0.0);
    }

    /// docs/spec/learning.md §7.3 and §13.4: the best learned path of the lifted n-best that is not in the pool (compared by its text) comes into
    /// `best` as the unlifted path (lp0 of the lifted word, the unlifted score) and replaces the pool's last path, never the first; one already in the
    /// pool changes nothing; none in the lifted n-best (or only a fuzzy one) leaves the pool as it was.
    #[test]
    fn a_learned_path_outside_the_pool_takes_the_last_place() {
        let mut best: Vec<Scored> = (0..10).map(|i| path(named("趙", i), false)).collect();
        let mut pool: Vec<usize> = (0..8).collect();
        // The lifted n-best: its best learned path carries the lifted lp 0.0 and a score 2.0 above its unlifted -7.5 (lp0 -5.0 and the gain 2.0 in the marker).
        let mut learned = scored("照9", -5.5, false);
        learned.1[0] = (crate::WordBuf::Borrowed("照"), 0.0, 0.0, 1, false, Some((-5.0, 2.0)), false);
        let lifted = vec![path("趙0", false), learned.clone(), scored("照10", -9.0, false)];
        assert_eq!(sinit_swap(&mut best, &lifted, &mut pool, &LEARNED), Swap::In);
        assert_eq!(
            pool,
            [0, 1, 2, 3, 4, 5, 6, 10],
            "the best learned path, in the last place; the first is where it was"
        );
        assert_eq!(best.len(), 11, "the learned path is appended to the unlifted n-best");
        assert_eq!(
            (best[10].0, best[10].1[0].1, best[10].1[0].5),
            (-7.5, -5.0, Some((-5.0, 2.0))),
            "its score is the unlifted one and the lifted word has its own lp again"
        );
        assert_eq!(sinit_swap(&mut best, &lifted, &mut pool, &LEARNED), Swap::Kept, "now it is in the pool");
        assert_eq!(best.len(), 11);
        // a path of the same text in the unlifted pool is the learned path already
        let mut small = vec![0, 1];
        let mut two = vec![path("趙", false), path("照", false)];
        assert_eq!(sinit_swap(&mut two, &[path("趙", false), path("照", false)], &mut small, &LEARNED), Swap::Kept);
        let mut one = vec![path("趙", false), path("趙趙", false)];
        assert_eq!(sinit_swap(&mut one, &[path("趙", false)], &mut [0, 1], &LEARNED), Swap::Missing);
        let mut pool: Vec<usize> = (0..8).collect();
        let mut best: Vec<Scored> = (0..10).map(|i| path(named("趙", i), false)).collect();
        let none: Vec<Scored> = (0..10).map(|i| path(named("趙", i), false)).collect();
        assert_eq!(sinit_swap(&mut best, &none, &mut pool, &LEARNED), Swap::Missing);
        assert_eq!(pool, (0..8).collect::<Vec<_>>(), "no learned path in the lifted n-best: the pool is unchanged");
        let mut fuzzy_only: Vec<Scored> = (0..9).map(|i| path(named("趙", i), false)).collect();
        fuzzy_only.push(path("照9", true));
        assert_eq!(
            sinit_swap(&mut best, &fuzzy_only, &mut pool, &LEARNED),
            Swap::Missing,
            "a learned path with a fuzzy word is not a candidate"
        );
        assert_eq!(pool, (0..8).collect::<Vec<_>>());
        assert_eq!(best.len(), 10);
    }
}

#[cfg(test)]
mod en_index_tests {
    use super::*;

    /// The index as it was built before EnIndex (a map of cloned words, sorted into a Vec of Strings): the oracle.
    fn by_map(table: &AutoTable) -> Vec<(String, Option<u64>)> {
        let mut words: HashMap<String, Option<u64>> = english_table().keys().map(|w| (w.clone(), None)).collect();
        words.extend(
            table.words().filter(|(w, _)| w.as_bytes()[0].is_ascii_alphabetic()).map(|(w, n)| (w.to_string(), Some(n))),
        );
        for w in table.no_predict_words() {
            words.remove(w);
        }
        let mut v: Vec<(String, Option<u64>)> = words.into_iter().collect();
        v.sort();
        v
    }

    #[test]
    fn the_arena_index_lists_what_the_map_of_strings_listed() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/lexicon/english.tsv"),
        )
        .unwrap();
        let table = AutoTable::parse(&text).expect("the shipped english.tsv parses");
        let old = by_map(&table);
        let new = EnIndex::build(english_table().keys().map(String::as_str), Some(&table));
        let all: Vec<(String, Option<u64>)> =
            (0..new.items.len()).map(|i| new.get(i)).map(|(w, n)| (w.to_string(), n)).collect();
        assert!(all.len() > 100_000, "the shipped table is large: {}", all.len());
        assert!(all == old, "the same words and counts in the same order");
        let mut prefixes: Vec<String> = (b'a'..=b'z').map(|c| (c as char).to_string()).collect();
        prefixes
            .extend(b"amsz".iter().flat_map(|&c| (b'a'..=b'z').map(move |d| format!("{}{}", c as char, d as char))));
        for p in prefixes {
            let want: Vec<(&str, Option<u64>)> = old
                .iter()
                .filter(|(w, _)| w.starts_with(&p) && w.len() > p.len())
                .map(|(w, n)| (w.as_str(), *n))
                .collect();
            assert_eq!(new.completions(&p).collect::<Vec<_>>(), want, "prefix {p}");
        }
    }
}

#[cfg(test)]
mod english_table_tests {
    use super::*;

    #[test]
    fn the_table_loads_and_writes() {
        assert!(english_table().len() > 200);
        // Auto-recasing is disabled in BopoMola Mini: exact typed casing is preserved.
        for typed in [
            "nanako", "Cablate", "CABLATE", "chatgpt", "Chatgpt", "CHATGPT", "cHatgpt", "ChatGPT", "macos", "Macos",
            "rust", "Rust", "", "a", "gta6",
        ] {
            assert_eq!(english_writing(typed), typed, "{typed}");
        }
    }

    #[test]
    fn a_bad_table_is_refused() {
        assert!(english_table_of(&["# c\n\nChatGPT\nGitHub\n"]).is_ok());
        for bad in ["ChatGPT\nchatGPT\n", "npm\n", "AI\n", "GPT4\n", "Wi-Fi\n"] {
            assert!(english_table_of(&[bad]).is_err(), "{bad}");
            assert!(english_table_of(&["GitHub\n", bad]).is_err(), "{bad} in the second file");
        }
        // The same lower case in both files.
        assert!(english_table_of(&["ChatGPT\n", "Nanako\n"]).is_ok());
        assert!(english_table_of(&["ChatGPT\nNanako\n", "NaNaKo\n"]).is_err());
        // The shipped files, one at a time: each is well formed alone, and each adds lines the other lacks.
        let (a, b) = (english_table_of(&ENGLISH_FILES[..1]).unwrap(), english_table_of(&ENGLISH_FILES[1..]).unwrap());
        assert!(a.len() > 200 && b.len() >= 5 && a.len() + b.len() == english_table().len());
    }
}

/// The two measurement hooks, on the real lexicon and model (data/lm/bigram.sjlm; fails loudly without it, never skips).
#[cfg(test)]
mod measure_hook_tests {
    use super::*;
    use crate::predict::predict;

    fn engine() -> Engine {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut e = Engine::new(&root.join("data/lexicon"), Layout::Standard).unwrap();
        e.load_lm(&root.join("data/lm/bigram.sjlm")).expect("data/lm/bigram.sjlm and classes.sjc are required");
        e.set_abbreviation(true).unwrap();
        e
    }
    fn typ(e: &mut Engine, symbols: &str) {
        for c in symbols.chars() {
            e.key(Key::ch(Layout::Standard.key_of_symbol(c).unwrap(), 0)).unwrap();
        }
    }

    /// The units the abbreviation composer really makes (docs/spec/prediction.md §6): a symbol whose column advances joins the last
    /// unit, and a symbol in the same or an earlier column opens the next unit.
    #[test]
    fn pending_units_are_the_composers_units() {
        let mut e = engine();
        assert!(e.pending_units().is_empty(), "nothing unfinished");
        for (keys, want) in [
            ("ㄧㄍ", vec!["ㄧ", "ㄍ"]),
            ("ㄧㄑㄧ", vec!["ㄧ", "ㄑㄧ"]),
            ("ㄉㄚㄢ", vec!["ㄉㄚ", "ㄢ"]),
            ("ㄒㄧㄢ", vec!["ㄒㄧㄢ"]),
            ("ㄋㄔ", vec!["ㄋ", "ㄔ"]),
        ] {
            e.reset(ResetMode::Discard);
            typ(&mut e, keys);
            assert_eq!(e.pending_units(), want, "{keys}");
        }
        e.reset(ResetMode::Discard);
        assert!(e.pending_units().is_empty(), "after a reset");
    }

    /// After `reset` and `set_left_context` only the cursor start is queried, so for a single-cut input the row is one `predict` call of the hook's parts.
    #[test]
    fn predict_parts_give_the_engines_own_row() {
        let mut e = engine();
        let left = "我想喝一杯";
        for (keys, units, mode) in [("ㄋㄔ", vec!["ㄋ", "ㄔ"], Mode::PA), ("ㄋ", vec!["ㄋ"], Mode::P)] {
            e.reset(ResetMode::Discard);
            e.set_left_context(left);
            typ(&mut e, keys);
            let own: Vec<(String, Vec<String>)> = e.pred.iter().map(|p| (p.word.clone(), p.reading.clone())).collect();
            assert!(!own.is_empty(), "{keys}: the engine shows a row");
            let units: Vec<Unit> =
                units.iter().map(|u| Unit { chars: u.chars().collect(), done: false, tone: None }).collect();
            let got = e
                .with_predict_parts(|idx, lm, cfg| {
                    assert_eq!(cfg, lm.scoring(Profile::Chat));
                    predict(idx, lm, cfg, history(&context_key(left), lm), &units, mode, 9)
                })
                .unwrap();
            assert_eq!(got.into_iter().map(|(w, _, _, r)| (w, r)).collect::<Vec<_>>(), own, "{keys}");
        }
        let bare = Engine::with_lexicon(Arc::new(Lexicon::parse("ㄅㄚ 爸 -1.0\n").unwrap()), Layout::Standard);
        assert!(bare.with_predict_parts(|_, _, _| ()).is_none(), "no model, no parts");
    }
}

/// The fields of `Shared`, listed with their types: it holds the loaded model and tables and the data folder, never the left context, a composition,
/// the learner or the choice memory, nor raw user text (`Arc<TinyLm>` holds the reusable `f32` inference scratch buffer documented in
/// docs/spec/privacy.md §5.2). The pattern names every field, so adding one stops compiling here until the list (and docs/spec/privacy.md) is read again.
#[cfg(test)]
mod shared_fields {
    use super::*;

    #[test]
    fn shared_holds_only_models_tables_and_the_data_folder() {
        fn fields(s: Shared) {
            let Shared {
                data_dir,
                asset_mode,
                lex_core,
                capped_core,
                lm,
                tinylm,
                colloquial,
                reading,
                src_pack_single,
                digit_table,
                en_table,
                auto_table,
                word_boost,
            } = s;
            // The source engine's load mode: a setting, no user input.
            let _: AssetMode = asset_mode;
            let _: Option<Arc<AutoTable>> = auto_table;
            // The word-boost table: the rows of the data folder's word-boost.tsv and that file's hash, no user input.
            let _: Option<Arc<WordBoost>> = word_boost;
            // The always-on lexicon and its capped entries: built from the data folder's files, no user input.
            let _: (Arc<Lexicon>, Arc<crate::lm::CappedCore>) = (lex_core, capped_core);
            let _: (PathBuf, Arc<Lm>, Option<Arc<TinyLm>>, Option<Arc<ColloquialTable>>) =
                (data_dir, lm, tinylm, colloquial);
            let _: (
                Option<Arc<crate::reading::ReadingDecode>>,
                bool,
                Option<Arc<DigitTable>>,
                Option<Arc<EnglishTable>>,
            ) = (reading, src_pack_single, digit_table, en_table);
        }
        let _ = fields;
    }
}

#[test]
fn key_of_tone_returns_none_for_layouts_without_tone_keys() {
    for mark in ['ˊ', 'ˇ', 'ˋ', '˙'] {
        assert!(Layout::Standard.key_of_tone(mark).is_some());
        assert!(Layout::Eten.key_of_tone(mark).is_some());
        assert_eq!(Layout::Flypy.key_of_tone(mark), None);
        assert_eq!(Layout::Pinyin.key_of_tone(mark), None);
    }
    assert_eq!(Layout::Standard.key_of_tone('ˇ'), Some('3'));
    assert_eq!(Layout::Standard.key_of_tone('x'), None);
}

#[cfg(test)]
mod raw_backspace_tests {
    use super::*;

    fn engine(key_order: bool, guard: bool) -> Engine {
        let lex = Lexicon::parse("ㄋㄧˇ 你 -1\nㄍㄜ 歌 -1\nㄇㄛ 摸 -1\n").unwrap();
        let mut e = Engine::with_lexicon(Arc::new(lex), Layout::Standard);
        e.set_english(true).unwrap();
        e.set_english_overwrite(false).unwrap();
        e.set_english_key_order(key_order).unwrap();
        e.set_english_reversal_guard(guard).unwrap();
        e.set_english_raw_preedit(true).unwrap();
        e
    }

    fn typed(key_order: bool, guard: bool, keys: &str) -> Engine {
        let mut e = engine(key_order, guard);
        for c in keys.chars() {
            e.key(Key::ch(c, 0)).unwrap();
        }
        e
    }

    type State = ([Option<char>; 3], [Option<Shadow>; 3], String, u32, bool, bool);
    fn state(e: &Engine) -> State {
        (e.pend, e.shadow_key, e.typed.clone(), e.pend_dup, e.pend_rev, e.pend_plain)
    }

    /// docs/spec/english-mixed.md §17: each Backspace on the raw keys leaves the state typing the keys before it makes: columns, shadow
    /// with its ranks, record and the §16.1 counts (`pend_dup` from a key over its own key, `pend_rev` from a key before a filled column
    /// with the reversal guard on).
    #[test]
    fn backspace_on_raw_keys_is_typing_the_keys_before_it() {
        let mut checked = 0;
        for (key_order, guard) in [(false, false), (true, true), (true, false)] {
            for script in ["swift", "hello", "git", "eke", "sss", "usus", "ukus"] {
                let mut e = typed(key_order, guard, script);
                if !e.raw_preedit_shown() {
                    continue; // the keys reverted to English on the way (key order without the guard)
                }
                checked += 1;
                for n in (0..script.len()).rev() {
                    e.key(Key::new(KeyKind::Backspace)).unwrap();
                    let want = typed(key_order, guard, &script[..n]);
                    assert!(state(&e) == state(&want), "{script:?} cut to {n}, key order {key_order}, guard {guard}");
                    assert!(e.shown() == want.shown());
                }
                assert!(e.pend.iter().all(Option::is_none) && e.typed.is_empty());
            }
        }
        assert!(checked >= 18, "premise: the scripts stay unfinished syllables ({checked})");
        // The counts are really rebuilt, not reset: `sss` counts two repeats, `usus` a reversal with the guard on.
        let mut e = typed(false, false, "ssss");
        e.key(Key::new(KeyKind::Backspace)).unwrap();
        assert!(e.pend_dup == 2);
        let mut e = typed(true, true, "usuu");
        e.key(Key::new(KeyKind::Backspace)).unwrap();
        assert!(e.pend_rev && e.typed == "usu");
    }
}

#[cfg(test)]
mod punct_layout_3_tests {
    use super::*;
    use std::sync::Arc;

    fn tiny_lex() -> Arc<Lexicon> {
        Arc::new(Lexicon::parse("ㄋㄧˇ 你 -1.0\n").unwrap())
    }

    #[test]
    fn half_punct_full_handles_layout_3_and_zhuyin_fallbacks() {
        for layout in [Layout::Flypy, Layout::Pinyin] {
            let mut e = Engine::with_lexicon(tiny_lex(), layout);
            e.set_key_scheme(0).unwrap();
            e.set_punct_layout(3).unwrap();
            assert_eq!(e.half_punct_full('^'), Some(("……", Some("＾"))));
            assert_eq!(e.half_punct_full('_'), Some(("——", Some("＿"))));
            assert_eq!(e.half_punct_full('<'), Some(("《", Some("＜"))));
            assert_eq!(e.half_punct_full('>'), Some(("》", Some("＞"))));
            assert_eq!(e.half_punct_full('"'), Some(("＂", None)));
            assert_eq!(e.half_punct_full('\\'), Some(("、", None)));
            assert_eq!(e.half_punct_full('\''), Some(("、", None)));
            assert_eq!(e.half_punct_full('`'), Some(("·", Some("｀"))));
            assert_eq!(e.half_punct_full('='), Some(("＝", None)));
        }

        // Key scheme 0 + Zhuyin layout + punct_layout 3 falls back to layout 0.
        for layout in [Layout::Standard, Layout::Eten] {
            let mut e = Engine::with_lexicon(tiny_lex(), layout);
            e.set_key_scheme(0).unwrap();
            e.set_punct_layout(3).unwrap();
            assert_eq!(e.half_punct_full('^'), Some(("＾", None)));
            assert_eq!(e.half_punct_full('_'), Some(("＿", None)));
            assert_eq!(e.half_punct_full('<'), Some(("，", Some("＜"))));
            assert_eq!(e.half_punct_full('>'), Some(("。", Some("＞"))));
            assert_eq!(e.half_punct_full('"'), Some(("“", None)));
            assert_eq!(e.half_punct_full('\\'), Some(("、", None)));
            assert_eq!(e.half_punct_full('\''), Some(("‘", None)));
        }
    }

    #[test]
    fn assemble_chain_row_ranks_tinylm_scored_before_unscored() {
        let q = PQuery {
            group: PGroup::Next,
            start: 2,
            key: "明天".to_string(),
            shown: String::new(),
            before: "我想明天".to_string(),
            gate: false,
            weights: Some(Vec::new()),
            call: PCall::NextWord { u: None, v: "明天".to_string() },
            units: Vec::new(),
            mode: Mode::P,
            limit: 16,
            max_chars: None,
        };
        let hits = vec![vec![
            PHit { word: "無分高統計".to_string(), score: -0.1, is_succ: true, reading: vec!["ㄨˊ".into()] },
            PHit { word: "有分低".to_string(), score: -2.0, is_succ: true, reading: vec!["ㄧㄡˇ".into()] },
            PHit { word: "有分高".to_string(), score: -1.0, is_succ: true, reading: vec!["ㄧㄡˇ".into()] },
            PHit { word: "無分低統計".to_string(), score: -3.0, is_succ: true, reading: vec!["ㄨˊ".into()] },
        ]];
        let mut scores = HashMap::new();
        scores.insert((2usize, "有分低".to_string()), -5.0);
        scores.insert((2usize, "有分高".to_string()), -2.5);
        let row = assemble_chain_row(&[q], &hits, Some(&scores), &|_, _| 0.0);
        let words: Vec<&str> = row.iter().map(|p| p.word.as_str()).collect();
        assert_eq!(words, ["有分高", "有分低", "無分高統計", "無分低統計"]);
    }
}

#[cfg(test)]
mod learn_unwind_tests {
    use super::*;
    use crate::learn::Record;
    use crate::learn_store::{LearnStore, PREV, PREV_MIN};

    fn is_low_integrity_process() -> bool {
        std::process::Command::new("whoami")
            .arg("/groups")
            .output()
            .ok()
            .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("S-1-16-4096"))
    }

    #[test]
    fn learn_unwind_sets_status_and_must_rewrite_only_with_store() {
        let lex = Arc::new(Lexicon::parse("ㄋㄧˇ 你 -1.0\n").unwrap());
        let mut e = Engine::with_lexicon(lex, Layout::Standard);
        e.handle_learn_unwind(Ok(()));
        assert_eq!(e.learning_status(), 0);
        assert!(!e.must_rewrite);
        e.handle_learn_unwind(Err(Box::new("boom")));
        assert_eq!(e.learning_status(), 0);
        assert!(!e.must_rewrite);

        let dir = std::env::temp_dir().join(format!("bopomola-learn-unwind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (store, _, _) = match LearnStore::open(&dir) {
            Ok(v) => v,
            Err(_) if is_low_integrity_process() => {
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
            Err(err) => panic!("LearnStore::open failed at non-Low IL: {err:?}"),
        };
        e.store = Some(store);
        e.handle_learn_unwind(Ok(()));
        assert_eq!(e.learning_status(), 0);
        assert!(!e.must_rewrite);
        e.handle_learn_unwind(Err(Box::new("boom")));
        assert_eq!(e.learning_status(), 1);
        assert!(e.must_rewrite);

        let words = ["你好", "你們", "你的", "你是", "你在", "你有", "你要", "你會", "你說", "你看"];
        let faded = words.map(|w| Record {
            context: String::new(),
            reading: vec!["ㄋㄧˇ".into(), "ㄏㄠˇ".into()],
            word: w.into(),
            weight: 1.0,
            day: 20_000,
        });
        let previous = dir.join(PREV);
        e.set_today(Some(20_365));
        for (count, kept) in [(PREV_MIN - 1, false), (PREV_MIN, true)] {
            e.store.as_ref().unwrap().save(&faded[..count]).unwrap();
            e.learning_open(&dir).unwrap();
            assert!(e.learner().is_empty());
            e.rewrite(false);
            assert_eq!((e.learning_status(), previous.is_file()), (0, kept), "{count} records faded");
        }
        assert!(std::fs::read_to_string(&previous).unwrap().contains("你看"));
        e.rewrite(true);
        assert_eq!((e.learning_status(), previous.exists()), (0, false), "a forgotten word stays in no copy");
        drop(e);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
