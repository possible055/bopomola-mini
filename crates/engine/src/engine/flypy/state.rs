use crate::engine::english::{english_writing, run_as_shown};
use crate::engine::{Engine, Layout, Output, ResetMode};
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

/// R2: holds user input / candidate surfaces, so none of these structs derive Debug.
pub(in crate::engine) struct FlypyConfirmed {
    pub(in crate::engine) word: String,
    pub(in crate::engine) reading: Vec<String>,
    pub(in crate::engine) raw: String,
    pub(in crate::engine) displaced: Option<String>,
    pub(in crate::engine) is_new: bool,
    pub(in crate::engine) is_single_key: bool,
    pub(in crate::engine) decoded_parts: Vec<FlypyDecodedWord>,
    pub(in crate::engine) displaced_new: Vec<(Vec<String>, String)>,
    pub(in crate::engine) is_english: bool,
    pub(in crate::engine) is_ascii_symbol: bool,
    pub(in crate::engine) en_verbatim: bool,
    pub(in crate::engine) en_own: Option<String>,
    pub(in crate::engine) en_mixed_learn: Option<(String, Vec<String>, String)>,
}

impl FlypyConfirmed {
    pub(in crate::engine) fn english(word: String, raw: String, en_verbatim: bool) -> Self {
        Self {
            word,
            reading: Vec::new(),
            raw,
            displaced: None,
            is_new: false,
            is_single_key: false,
            decoded_parts: Vec::new(),
            displaced_new: Vec::new(),
            is_english: true,
            is_ascii_symbol: false,
            en_verbatim,
            en_own: None,
            en_mixed_learn: None,
        }
    }

    pub(in crate::engine) fn ascii_symbol(ch: String) -> Self {
        Self {
            word: ch.clone(),
            reading: Vec::new(),
            raw: ch,
            displaced: None,
            is_new: false,
            is_single_key: false,
            decoded_parts: Vec::new(),
            displaced_new: Vec::new(),
            is_english: false,
            is_ascii_symbol: true,
            en_verbatim: false,
            en_own: None,
            en_mixed_learn: None,
        }
    }

    pub(in crate::engine) fn is_ascii_token(&self) -> bool {
        self.is_english || self.is_ascii_symbol
    }
}

pub(in crate::engine) struct FlypyDecodedWord {
    pub(in crate::engine) word: String,
    pub(in crate::engine) span_len: usize,
    pub(in crate::engine) reading: Vec<String>,
    pub(in crate::engine) is_mixed: bool,
}

pub(in crate::engine) const FLYPY_TRAILING_HEAD: usize = 5;
pub(in crate::engine) const FLYPY_TRAILING_CAP: usize = 18;
pub(in crate::engine) const FLYPY_PRED_CAP: usize = 3;
/// Pure-LM log10 floor protecting common single-word Chinese decodes (`錯的` -5.27, `馬克` -4.44, `那麼` -3.60)
/// while allowing obscure overlay/surname entries (`普桑` -6.40, `寺澤` -6.40) to yield to higher-probability English.
pub(in crate::engine) const FLYPY_SINGLE_WORD_PROTECT_LP: f64 = -6.1;

#[derive(Clone, Copy)]
pub(in crate::engine) struct FlypyCandView {
    pub(in crate::engine) vertical: bool,
    pub(in crate::engine) ms: bool,
    pub(in crate::engine) win_expand: bool,
}

pub(in crate::engine) struct FlypyCandMeta {
    pub(in crate::engine) reading: Vec<String>,
    pub(in crate::engine) span_len: usize,
    pub(in crate::engine) key_len: usize,
    pub(in crate::engine) is_new: bool,
    pub(in crate::engine) is_whole_sentence: bool,
    pub(in crate::engine) is_single_key: bool,
    pub(in crate::engine) is_completion: bool,
    pub(in crate::engine) is_english: bool,
    pub(in crate::engine) en_verbatim: bool,
    pub(in crate::engine) keep_prefix_mixed: bool,
}

pub(in crate::engine) enum FlypyCandPromo {
    None,
    RawKeys,
    Mixed(String, usize),
}

pub(in crate::engine) struct FlypyRunMixedRow {
    pub(in crate::engine) word: String,
    pub(in crate::engine) reading: Vec<String>,
    pub(in crate::engine) count: u64,
    pub(in crate::engine) weight: f64,
    pub(in crate::engine) key: String,
}

#[derive(Default)]
pub(in crate::engine) struct FlypyState {
    pub(in crate::engine) raw_buf: String,
    pub(in crate::engine) confirmed: Vec<FlypyConfirmed>,
    pub(in crate::engine) decoded: Vec<FlypyDecodedWord>,
    pub(in crate::engine) promoted_mixed: Option<(String, usize)>,
    pub(in crate::engine) trailing_raw: String,
    pub(in crate::engine) preedit_unconfirmed: String,
    pub(in crate::engine) cand_meta: Vec<FlypyCandMeta>,
    pub(in crate::engine) rerank_readings: Vec<Vec<(String, usize, Vec<String>, bool)>>,
    pub(in crate::engine) en_run: String,
    pub(in crate::engine) en_run_ascii: bool,
    /// `Engine::run_lower` of `en_run`.
    pub(in crate::engine) en_run_lower: Option<usize>,
}

impl FlypyState {
    pub(in crate::engine) fn is_empty(&self) -> bool {
        self.raw_buf.is_empty() && self.confirmed.is_empty() && self.en_run.is_empty()
    }
    pub(in crate::engine) fn clear(&mut self) {
        self.raw_buf.clear();
        self.confirmed.clear();
        self.decoded.clear();
        self.promoted_mixed = None;
        self.trailing_raw.clear();
        self.preedit_unconfirmed.clear();
        self.cand_meta.clear();
        self.rerank_readings.clear();
        self.en_run.clear();
        self.en_run_ascii = false;
        self.en_run_lower = None;
    }
    pub(in crate::engine) fn en_run_shown(&self) -> Cow<'_, str> {
        run_as_shown(&self.en_run, self.en_run_lower)
    }
    pub(in crate::engine) fn take_en_run_shown(&mut self) -> String {
        let shown = self.en_run_shown().into_owned();
        self.en_run.clear();
        self.en_run_lower = None;
        shown
    }
    pub(in crate::engine) fn confirmed_text(&self) -> String {
        let mut s = String::new();
        for c in &self.confirmed {
            s.push_str(&c.word);
        }
        s
    }
    pub(in crate::engine) fn confirmed_raw(&self) -> String {
        let mut s = String::new();
        for c in &self.confirmed {
            s.push_str(if c.raw.is_empty() { &c.word } else { &c.raw });
        }
        s
    }
    pub(in crate::engine) fn decoded_text(&self) -> String {
        let mut s = String::new();
        for d in &self.decoded {
            s.push_str(&d.word);
        }
        s
    }
}

pub(in crate::engine) fn trailing_completion_key(
    seg: &crate::flypy::FlySeg,
    fkb: &crate::flypy::FirstKeyBodies,
) -> Option<char> {
    match *seg {
        crate::flypy::FlySeg::Initial { key, .. } | crate::flypy::FlySeg::ZeroStart { key } => Some(key),
        crate::flypy::FlySeg::Raw { first, second: None } if !fkb.get(first).is_empty() => Some(first),
        _ => None,
    }
}

impl Engine {
    /// Active Double Pinyin scheme (default built-in Microsoft Double Pinyin, `0`).
    pub fn shuangpin_scheme(&self) -> &Arc<crate::flypy::ShuangpinScheme> {
        &self.shuangpin_scheme
    }

    /// Switches to a built-in Double Pinyin scheme (`0` Microsoft Double Pinyin, `1` GB/T 34947-2017).
    /// On invalid `scheme_id`, preserves the active scheme and composition without modifying state.
    pub fn set_shuangpin_scheme(&mut self, scheme_id: u32) -> Result<Output, crate::flypy::SchemeError> {
        let scheme = crate::flypy::ShuangpinScheme::builtin(scheme_id)?;
        Ok(self.apply_shuangpin_scheme(scheme))
    }

    /// Validates and switches to a custom Double Pinyin scheme from raw bytes (<= 64 KiB).
    /// On invalid input, preserves the active scheme and composition without modifying state.
    pub fn set_shuangpin_custom(&mut self, data: &[u8]) -> Result<Output, crate::flypy::SchemeError> {
        let scheme = Arc::new(crate::flypy::ShuangpinScheme::from_bytes(data)?);
        Ok(self.apply_shuangpin_scheme(scheme))
    }

    pub(crate) fn apply_shuangpin_scheme(&mut self, scheme: Arc<crate::flypy::ShuangpinScheme>) -> Output {
        self.setting_changed();
        self.clear_all();
        let new_fkb = if self.layout == Layout::Flypy || self.shuangpin_fkb.is_some() {
            Some((scheme.generation(), Arc::new(crate::flypy::FirstKeyBodies::build(self.lex.toneless(), &scheme))))
        } else {
            None
        };
        self.shuangpin_scheme = scheme;
        self.shuangpin_fkb = new_fkb;
        self.view(true, String::new())
    }

    pub(in crate::engine) fn flypy_first_key_bodies(&mut self) -> Arc<crate::flypy::FirstKeyBodies> {
        let generation = self.shuangpin_scheme.generation();
        if let Some((cached_gen, ref fkb)) = self.shuangpin_fkb
            && cached_gen == generation
        {
            return Arc::clone(fkb);
        }
        let fkb = Arc::new(crate::flypy::FirstKeyBodies::build(self.lex.toneless(), &self.shuangpin_scheme));
        self.shuangpin_fkb = Some((generation, Arc::clone(&fkb)));
        fkb
    }

    pub(in crate::engine) fn flypy_apply_cand_promo(
        &mut self,
        promo: FlypyCandPromo,
        segs_len: usize,
    ) -> Option<(String, usize)> {
        match promo {
            FlypyCandPromo::None => {
                self.flypy.promoted_mixed = None;
                None
            }
            FlypyCandPromo::RawKeys => {
                self.flypy.decoded.clear();
                self.flypy.rerank_readings.clear();
                self.path.clear();
                self.flypy_restore_last_en_own();
                self.flypy.promoted_mixed = None;
                Some((String::new(), 0))
            }
            FlypyCandPromo::Mixed(word, key_len) => {
                self.flypy.decoded.clear();
                self.flypy.rerank_readings.clear();
                self.path.clear();
                self.flypy_restore_last_en_own();
                self.flypy.promoted_mixed = Some((word.clone(), key_len));
                Some((word, segs_len))
            }
        }
    }

    pub(in crate::engine) fn push_flypy_en_cands(
        items: &[(String, bool)],
        key_len: usize,
        mut seen: Option<&mut HashSet<String>>,
        list: &mut Vec<(String, usize)>,
        meta: &mut Vec<FlypyCandMeta>,
    ) {
        for (word, verbatim) in items {
            if seen.as_deref_mut().is_none_or(|s| s.insert(word.clone())) {
                list.push((word.clone(), 0));
                meta.push(FlypyCandMeta {
                    reading: Vec::new(),
                    span_len: 0,
                    key_len,
                    is_new: false,
                    is_whole_sentence: false,
                    is_single_key: false,
                    is_completion: false,
                    is_english: true,
                    en_verbatim: *verbatim,
                    keep_prefix_mixed: false,
                });
            }
        }
    }

    pub(in crate::engine) fn push_flypy_mixed_cands(
        items: &[(String, usize)],
        seen: &mut HashSet<String>,
        list: &mut Vec<(String, usize)>,
        meta: &mut Vec<FlypyCandMeta>,
    ) {
        for (word, key_len) in items {
            if seen.insert(word.clone()) {
                list.push((word.clone(), 0));
                meta.push(FlypyCandMeta {
                    reading: Vec::new(),
                    span_len: 0,
                    key_len: *key_len,
                    is_new: false,
                    is_whole_sentence: false,
                    is_single_key: false,
                    is_completion: false,
                    is_english: false,
                    en_verbatim: false,
                    keep_prefix_mixed: false,
                });
            }
        }
    }
    pub(in crate::engine) fn reset_flypy(&mut self, mode: ResetMode) -> Output {
        let en_run = if !self.flypy.en_run.is_empty() {
            if self.flypy.en_run_ascii {
                self.flypy.en_run.clone()
            } else {
                english_writing(&self.flypy.en_run_shown())
            }
        } else {
            String::new()
        };
        let commit = match mode {
            ResetMode::CommitFinished => {
                let mut s = self.flypy.confirmed_text();
                s.push_str(&en_run);
                if !self.flypy.decoded.is_empty() {
                    s.push_str(&self.flypy.decoded_text());
                } else if let Some((word, _)) = &self.flypy.promoted_mixed {
                    s.push_str(word);
                }
                s
            }
            ResetMode::Commit => {
                let mut s = self.flypy.confirmed_text();
                if !self.flypy.en_run.is_empty() {
                    s.push_str(&en_run);
                } else {
                    s.push_str(&self.flypy.preedit_unconfirmed);
                }
                if let Some(p) = &self.punct_popup {
                    s.push_str(p.preedit_suffix());
                }
                s
            }
            ResetMode::Discard => String::new(),
        };
        self.clear_all();
        self.view(true, commit)
    }

    pub(in crate::engine) fn flypy_confirm_decoded_and_take_trailing(&mut self) -> String {
        let decoded_spans: usize = self.flypy.decoded.iter().map(|d| d.span_len).sum();
        let consumed_keys = (decoded_spans * 2).min(self.flypy.raw_buf.len());
        if !self.flypy.decoded.is_empty() && consumed_keys > 0 {
            let word = self.flypy.decoded_text();
            let raw: String = self.flypy.raw_buf.drain(..consumed_keys).collect();
            let parts = std::mem::take(&mut self.flypy.decoded);
            let reading = if parts.len() == 1 { parts[0].reading.clone() } else { Vec::new() };
            let decoded_parts = if parts.len() > 1 { parts } else { Vec::new() };
            self.flypy.confirmed.push(FlypyConfirmed {
                word,
                reading,
                raw,
                displaced: None,
                is_new: false,
                is_single_key: false,
                decoded_parts,
                displaced_new: Vec::new(),
                is_english: false,
                is_ascii_symbol: false,
                en_verbatim: false,
                en_own: None,
                en_mixed_learn: None,
            });
        } else {
            self.flypy.decoded.clear();
            if let Some((word, key_len)) = self.flypy.promoted_mixed.take() {
                let consumed_keys = key_len.min(self.flypy.raw_buf.len());
                if consumed_keys > 0 {
                    let raw: String = self.flypy.raw_buf.drain(..consumed_keys).collect();
                    self.flypy.confirmed.push(FlypyConfirmed {
                        word,
                        reading: Vec::new(),
                        raw,
                        displaced: None,
                        is_new: false,
                        is_single_key: false,
                        decoded_parts: Vec::new(),
                        displaced_new: Vec::new(),
                        is_english: false,
                        is_ascii_symbol: false,
                        en_verbatim: false,
                        en_own: None,
                        en_mixed_learn: None,
                    });
                }
            }
        }
        let trailing = std::mem::take(&mut self.flypy.raw_buf);
        self.flypy.trailing_raw.clear();
        self.flypy.preedit_unconfirmed.clear();
        self.flypy.cand_meta.clear();
        self.flypy.rerank_readings.clear();
        self.flypy.promoted_mixed = None;
        self.path.clear();
        self.unigram_spans.clear();
        self.cands = None;
        self.invalidate();
        trailing
    }
}
