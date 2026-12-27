use super::state::PathWord;
use crate::engine::Engine;
use crate::lm::Scored;
use std::cmp::Reverse;

/// The text that stays on screen until the rerank is done, so earlier characters do not go X→Y→X. Only `view` shows it: what is sent and
/// learned always comes from `Engine::display` and `Engine::path`.
#[derive(Default)]
pub(in crate::engine) struct Held {
    /// The syllables of the last decode. Empty after a setting changed: the next decode is shown as it is.
    pub(in crate::engine) syls: Vec<String>,
    /// What each syllable shows, if that is not what `Engine::path` holds, and the generation it is valid for.
    pub(in crate::engine) texts: Option<(u64, Vec<String>)>,
    /// The syllables and their texts when the running key came in: a key may decode more than once, and only the last decode is shown.
    pub(in crate::engine) screen: Option<Vec<(String, String)>>,
}

impl Engine {
    /// What each syllable shows on screen, for as many as the composition still starts with.
    pub(in crate::engine) fn screen_texts(&mut self) -> Vec<String> {
        let texts = self.held.texts.take();
        let screen = self.held.screen.get_or_insert_with(|| {
            let texts = texts.map_or_else(|| path_texts(&self.path), |(_, texts)| texts);
            std::mem::take(&mut self.held.syls).into_iter().zip(texts).collect()
        });
        self.syls
            .iter()
            .zip(screen)
            .take_while(|(new, (old, _))| *new == old)
            .map(|(_, (_, text))| text.clone())
            .collect()
    }

    /// Shows `stretches` (first syllable, text of each syllable) in place of what `path` holds there, until the job just made is done.
    pub(in crate::engine) fn hold(&mut self, stretches: Vec<(usize, Vec<String>)>) {
        if stretches.is_empty() {
            return;
        }
        let mut texts = path_texts(&self.path);
        for (start, held) in stretches {
            texts.splice(start..start + held.len(), held);
        }
        // `active_span` and `unfinished_span` measure `display`.
        if texts.concat().chars().map(char::len_utf16).eq(self.display.chars().map(char::len_utf16)) {
            self.held.texts = Some((self.generation, texts));
        }
    }

    /// The leading `k` syllables were sent: the screen moves with the rest.
    pub(in crate::engine) fn shift_held(&mut self, k: usize) {
        if let Some(screen) = &mut self.held.screen {
            screen.drain(..k.min(screen.len()));
        }
    }

    /// The held text in place of `display`. An open window works on `path`, and a rerank is not applied under it.
    pub(in crate::engine) fn held_display(&self) -> Option<String> {
        let (generation, texts) = self.held.texts.as_ref()?;
        (*generation == self.generation && self.cands.is_none() && self.punct_popup.is_none()).then(|| texts.concat())
    }
}

/// The index in `top` of the path that keeps the most of `screen`, the text already shown from the stretch's first syllable on, among those that
/// show the decoder's word for the syllables being typed: there the decoder is mostly right, so its word shows at once. Ties go to its better rank.
pub(in crate::engine) fn kept_path(screen: &[String], top: &[&Scored<'_>]) -> usize {
    let texts = |i: usize| top[i].1.iter().flat_map(|w| syllable_texts(&w.0, w.3));
    let len = texts(0).count();
    let typing = if screen.len() < len { top[0].1.last().map_or(0, |w| w.3) } else { 0 };
    let done = len - typing;
    let kept = |i: usize| texts(i).take(done).zip(screen).filter(|(new, old)| new == old).count();
    (0..top.len())
        .filter(|&i| texts(i).skip(done).eq(texts(0).skip(done)))
        .max_by_key(|&i| (kept(i), Reverse(i)))
        .unwrap_or(0)
}

/// The text of `word` per syllable: one character each, or all of it on the first when they do not pair up.
pub(in crate::engine) fn syllable_texts(word: &str, syllables: usize) -> impl Iterator<Item = &str> {
    let paired = word.chars().count() == syllables;
    let mut chars = word.char_indices().map(|(at, c)| &word[at..at + c.len_utf8()]);
    (0..syllables).map(move |i| match paired {
        true => chars.next().unwrap_or(""),
        false if i == 0 => word,
        false => "",
    })
}

fn path_texts(path: &[PathWord]) -> Vec<String> {
    path.iter().flat_map(|w| syllable_texts(&w.word, w.syllables)).map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::jobs::{Choice, RerankResult};
    use crate::engine::{Key, KeyKind, Layout};
    use crate::lm::tests::lm_bytes;
    use crate::lm::{CappedLexicon, Lm};
    use crate::tinylm::TinyLm;
    use crate::tinylm::tests::fixtures::{Store, random_file_with_vocab};
    use crate::{Lexicon, WordBuf};
    use std::sync::Arc;

    #[test]
    fn kept_path_keeps_earlier_text_but_not_the_word_being_typed() {
        let path = |words: &[(&'static str, usize)]| {
            (0.0, words.iter().map(|&(w, n)| (WordBuf::from(w), 0.0, 0.0, n, false, None, false)).collect::<Vec<_>>())
        };
        let screen = |s: &str| s.chars().map(String::from).collect::<Vec<_>>();
        let index = |shown: &str, paths: &[Scored<'_>]| kept_path(&screen(shown), &paths.iter().collect::<Vec<_>>());

        let earlier = [path(&[("他", 1), ("好嗎", 2)]), path(&[("她", 1), ("好嗎", 2)])];
        assert_eq!(index("她好", &earlier), 1, "an earlier character stays");
        let typing = [path(&[("我", 1), ("服務", 2)]), path(&[("我", 1), ("福", 1), ("務", 1)])];
        assert_eq!(index("我福", &typing), 0, "the word being typed shows at once");
        assert_eq!(index("我福務", &typing), 1, "with no new syllable the whole stretch stays");
        assert_eq!(index("你", &earlier), 0, "nothing to keep: the decoder's first");
    }

    #[test]
    fn held_text_is_shown_until_the_rerank_is_done_and_never_sent() {
        let lex = Lexicon::parse(
            "ㄊㄚ 他 -1.0\nㄊㄚ 她 -1.4\nㄅㄚ 吧 -1.0\nㄇㄚ 嗎 -1.0\nㄊㄚ-ㄅㄚ 她吧 -0.5\nㄅㄚ-ㄇㄚ 爸媽 -0.1\n",
        );
        let lex = Arc::new(lex.unwrap());
        let lm = Arc::new(Lm::parse(&lm_bytes(&["<s>", "</s>", "x"], &[0, 1, 1], &[])).unwrap());
        let capped = Arc::new(CappedLexicon::with_packs(lex.clone(), "", "", &lm, None).unwrap());
        let vocab = ['他', '她', '吧', '嗎', '爸', '媽'];
        let mut e = Engine::with_lexicon(lex, Layout::Standard);
        e.set_lm(lm, capped);
        e.tinylm =
            Some(Arc::new(TinyLm::parse(&random_file_with_vocab(Store::Int8, 1, 2, 16, 32, &vocab, 1)).unwrap()));
        e.set_rerank(true).unwrap();
        e.set_demote(true).unwrap();

        let type_all = |e: &mut Engine| {
            let mut shown = Vec::new();
            for syllable in ["ㄊㄚ", "ㄅㄚ", "ㄇㄚ"] {
                for c in syllable.chars() {
                    e.key(Key::ch(Layout::Standard.key_of_symbol(c).unwrap(), 0)).unwrap();
                }
                shown.push(e.key(Key::new(KeyKind::Space)).unwrap().preedit);
            }
            shown
        };
        assert_eq!(type_all(&mut e), ["他", "她吧", "她爸媽"]);
        assert_eq!(e.display, "他爸媽");

        let same = |e: &Engine| RerankResult {
            generation: e.generation,
            choices: vec![Choice {
                at: 0,
                expect: vec!["他".to_string(), "爸媽".to_string()],
                pick: 0,
                shown: 0,
                words: Vec::new(),
                key: String::new(),
                overturned: false,
                sinit_diag: None,
            }],
            trace: None,
        };
        let result = same(&e);
        assert_eq!(e.apply_rerank(result).unwrap().expect("the screen changes").preedit, "他爸媽");
        let again = same(&e);
        assert!(e.apply_rerank(again).unwrap().is_none(), "the screen already shows it");
        e.key(Key::new(KeyKind::Esc)).unwrap();

        assert_eq!(type_all(&mut e)[2], "她爸媽");
        assert_eq!(e.key(Key::new(KeyKind::Enter)).unwrap().commit, "他爸媽");

        assert_eq!(type_all(&mut e)[2], "她爸媽");
        let pending = e.key(Key::ch(Layout::Standard.key_of_symbol('ㄊ').unwrap(), 0)).unwrap();
        let preview = e.key(Key::new(KeyKind::Tab)).unwrap();
        assert_eq!(preview.selected, Some(0));
        let late = same(&e);
        assert!(e.apply_rerank(same(&e)).unwrap().is_none());
        let decodes = e.decodes();
        e.invalidate_rerank();
        assert!(e.take_rerank_job().is_none());
        assert!(e.key(Key::new(KeyKind::Down)).unwrap() == preview);
        assert!(e.key(Key::new(KeyKind::Esc)).unwrap() == pending);
        assert!(e.apply_rerank(late).unwrap().is_none());
        assert_eq!(e.decodes(), decodes);
        assert_eq!(e.key(Key::new(KeyKind::Enter)).unwrap().commit, "他爸媽ㄊ");
    }
}
