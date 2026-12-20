//! Clean-room Apache-2.0 strict RFC 8259 JSON parser (stdlib-only) and compilers for:
//! 1. vChewing Dualpin Config JSON (`vChewing_dualpin_Schema.schema.json`)
//! 2. Shanjie Native JSON (`shanjie.shuangpin.v1`)
//!
//! All decoded strings pass `check_text_hygiene(..., false)` and duplicate-key checks run
//! post-unescape (and post-case-folding for mapping tables). Display/metadata fields are
//! validated and discarded immediately without entering `ShuangpinScheme`.

use std::collections::{BTreeMap, BTreeSet};

use crate::pinyin_table::{
    intern_body, intern_initial_bopo, is_valid_final, lookup_pinyin_syllable, normalize_pinyin_token,
    pinyin_initial_to_bopo, CANONICAL_SYLLABLES, MANDARIN_INITIALS,
};
use crate::scheme::{check_text_hygiene, SchemeError, ShuangpinScheme};

pub(crate) const MAX_JSON_DEPTH: usize = 8;
pub(crate) const MAX_JSON_KEYS_PER_OBJ: usize = 1024;
pub(crate) const MAX_JSON_TOTAL_KEYS: usize = 1024;
pub(crate) const MAX_JSON_ARRAY: usize = 256;
pub(crate) const MAX_JSON_TOKENS: usize = 8192;
pub(crate) const MAX_JSON_NUM_BYTES: usize = 64;
pub(crate) const MAX_JSON_STR_BYTES: usize = 512;
pub(crate) const MAX_MAPPING_STR_BYTES: usize = 64;

enum JsonValue {
    Null,
    Bool,
    Number,
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    tokens: usize,
    total_keys: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, bytes: text.as_bytes(), pos: 0, tokens: 0, total_keys: 0 }
    }

    #[inline]
    fn bump_token(&mut self) -> Result<(), SchemeError> {
        self.tokens += 1;
        if self.tokens > MAX_JSON_TOKENS {
            return Err(SchemeError::Invalid);
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> Result<Vec<(String, JsonValue)>, SchemeError> {
        self.skip_ws();
        let obj = self.parse_object(1)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(SchemeError::Invalid);
        }
        Ok(obj)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, SchemeError> {
        self.skip_ws();
        match self.peek().ok_or(SchemeError::Invalid)? {
            b'{' => {
                if depth > MAX_JSON_DEPTH {
                    return Err(SchemeError::Invalid);
                }
                Ok(JsonValue::Object(self.parse_object(depth)?))
            }
            b'[' => {
                if depth > MAX_JSON_DEPTH {
                    return Err(SchemeError::Invalid);
                }
                Ok(JsonValue::Array(self.parse_array(depth)?))
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => self.parse_literal(b"true", JsonValue::Bool),
            b'f' => self.parse_literal(b"false", JsonValue::Bool),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Ok(JsonValue::Number)
            }
            _ => Err(SchemeError::Invalid),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, SchemeError> {
        self.bump_token()?;
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(SchemeError::Invalid)
        }
    }

    fn parse_number(&mut self) -> Result<(), SchemeError> {
        self.bump_token()?;
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek().ok_or(SchemeError::Invalid)? {
            b'0' => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(SchemeError::Invalid);
                }
            }
            b'1'..=b'9' => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                    if self.pos - start > MAX_JSON_NUM_BYTES {
                        return Err(SchemeError::Invalid);
                    }
                }
            }
            _ => return Err(SchemeError::Invalid),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(SchemeError::Invalid);
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
                if self.pos - start > MAX_JSON_NUM_BYTES {
                    return Err(SchemeError::Invalid);
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(SchemeError::Invalid);
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
                if self.pos - start > MAX_JSON_NUM_BYTES {
                    return Err(SchemeError::Invalid);
                }
            }
        }
        if self.pos - start > MAX_JSON_NUM_BYTES {
            return Err(SchemeError::Invalid);
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, SchemeError> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.peek().ok_or(SchemeError::Invalid)?;
            self.pos += 1;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(SchemeError::Invalid),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, SchemeError> {
        self.bump_token()?;
        if self.peek() != Some(b'"') {
            return Err(SchemeError::Invalid);
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                check_text_hygiene(&out, false)?;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(SchemeError::Invalid);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or(SchemeError::Invalid)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(SchemeError::Invalid);
                            }
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err(SchemeError::Invalid);
                            }
                            let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            char::from_u32(cp).ok_or(SchemeError::Invalid)?
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err(SchemeError::Invalid);
                        } else {
                            char::from_u32(u1 as u32).ok_or(SchemeError::Invalid)?
                        };
                        out.push(ch);
                    }
                    _ => return Err(SchemeError::Invalid),
                }
            } else if b < 0x80 {
                self.pos += 1;
                out.push(b as char);
            } else {
                // O(1) char decode directly from the already-validated UTF-8 slice (avoids O(N^2) from_utf8).
                let ch = self.text[self.pos..].chars().next().ok_or(SchemeError::Invalid)?;
                self.pos += ch.len_utf8();
                out.push(ch);
            }
            if out.len() > MAX_JSON_STR_BYTES {
                return Err(SchemeError::Invalid);
            }
        }
        Err(SchemeError::Invalid)
    }

    fn parse_array(&mut self, depth: usize) -> Result<Vec<JsonValue>, SchemeError> {
        self.bump_token()?;
        if self.peek() != Some(b'[') {
            return Err(SchemeError::Invalid);
        }
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.bump_token()?;
            self.pos += 1;
            return Ok(items);
        }
        loop {
            if items.len() >= MAX_JSON_ARRAY {
                return Err(SchemeError::Invalid);
            }
            let val = self.parse_value(depth + 1)?;
            items.push(val);
            self.skip_ws();
            match self.peek().ok_or(SchemeError::Invalid)? {
                b',' => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        return Err(SchemeError::Invalid); // reject trailing comma
                    }
                }
                b']' => {
                    self.bump_token()?;
                    self.pos += 1;
                    return Ok(items);
                }
                _ => return Err(SchemeError::Invalid),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Vec<(String, JsonValue)>, SchemeError> {
        self.bump_token()?;
        if self.peek() != Some(b'{') {
            return Err(SchemeError::Invalid);
        }
        self.pos += 1;
        self.skip_ws();
        let mut entries = Vec::new();
        let mut seen_keys = BTreeSet::new();
        if self.peek() == Some(b'}') {
            self.bump_token()?;
            self.pos += 1;
            return Ok(entries);
        }
        loop {
            if entries.len() >= MAX_JSON_KEYS_PER_OBJ {
                return Err(SchemeError::Invalid);
            }
            self.total_keys += 1;
            if self.total_keys > MAX_JSON_TOTAL_KEYS {
                return Err(SchemeError::Invalid);
            }
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(SchemeError::Invalid);
            }
            let key = self.parse_string()?;
            // Duplicate key check strictly AFTER unescaping!
            if !seen_keys.insert(key.clone()) {
                return Err(SchemeError::Invalid);
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(SchemeError::Invalid);
            }
            self.pos += 1;
            let val = self.parse_value(depth + 1)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek().ok_or(SchemeError::Invalid)? {
                b',' => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        return Err(SchemeError::Invalid); // reject trailing comma
                    }
                }
                b'}' => {
                    self.bump_token()?;
                    self.pos += 1;
                    return Ok(entries);
                }
                _ => return Err(SchemeError::Invalid),
            }
        }
    }
}

fn parse_single_first_key(s: &str) -> Result<char, SchemeError> {
    if s.len() > MAX_MAPPING_STR_BYTES {
        return Err(SchemeError::Invalid);
    }
    let mut it = s.chars();
    let c = it.next().ok_or(SchemeError::Invalid)?;
    if it.next().is_some() || !c.is_ascii_alphabetic() {
        return Err(SchemeError::Invalid);
    }
    Ok(c.to_ascii_lowercase())
}

fn parse_single_second_key(s: &str) -> Result<char, SchemeError> {
    if s.len() > MAX_MAPPING_STR_BYTES {
        return Err(SchemeError::Invalid);
    }
    let mut it = s.chars();
    let c = it.next().ok_or(SchemeError::Invalid)?;
    if it.next().is_some() {
        return Err(SchemeError::Invalid);
    }
    let lower = c.to_ascii_lowercase();
    if lower.is_ascii_lowercase() || lower == ';' {
        Ok(lower)
    } else {
        Err(SchemeError::Invalid)
    }
}

fn parse_pair_key(s: &str) -> Result<(char, char), SchemeError> {
    if s.len() > MAX_MAPPING_STR_BYTES {
        return Err(SchemeError::Invalid);
    }
    let mut it = s.chars();
    let c1 = it.next().ok_or(SchemeError::Invalid)?;
    let c2 = it.next().ok_or(SchemeError::Invalid)?;
    if it.next().is_some() {
        return Err(SchemeError::Invalid);
    }
    let k1 = c1.to_ascii_lowercase();
    let k2 = c2.to_ascii_lowercase();
    if !k1.is_ascii_lowercase() || !(k2.is_ascii_lowercase() || k2 == ';') {
        return Err(SchemeError::Invalid);
    }
    Ok((k1, k2))
}

/// Entry point for JSON-locked scheme parsing (strictly dispatches between Shanjie Native JSON
/// and vChewing Dualpin Config JSON, rejecting mixed or unknown top-level keys).
pub(crate) fn parse_json(text: &str) -> Result<ShuangpinScheme, SchemeError> {
    let mut parser = JsonParser::new(text);
    let root = parser.parse_root()?;

    let has_format = root.iter().any(|(k, _)| k == "format");
    if has_format {
        compile_shanjie_native(root)
    } else {
        compile_vchewing(root)
    }
}

fn compile_shanjie_native(root: Vec<(String, JsonValue)>) -> Result<ShuangpinScheme, SchemeError> {
    let mut format_ok = false;
    let mut initials_obj = None;
    let mut zero_arr = None;
    let mut pairs_obj = None;

    for (k, v) in root {
        match k.as_str() {
            "format" => match v {
                JsonValue::Str(s) if s == "shanjie.shuangpin.v1" => format_ok = true,
                _ => return Err(SchemeError::Invalid),
            },
            "initials" => match v {
                JsonValue::Object(o) => initials_obj = Some(o),
                _ => return Err(SchemeError::Invalid),
            },
            "zero_starts" => match v {
                JsonValue::Array(a) => zero_arr = Some(a),
                _ => return Err(SchemeError::Invalid),
            },
            "pairs" => match v {
                JsonValue::Object(o) => pairs_obj = Some(o),
                _ => return Err(SchemeError::Invalid),
            },
            _ => return Err(SchemeError::Invalid),
        }
    }

    if !format_ok {
        return Err(SchemeError::Invalid);
    }
    let initials_obj = initials_obj.ok_or(SchemeError::Invalid)?;
    let zero_arr = zero_arr.ok_or(SchemeError::Invalid)?;
    let pairs_obj = pairs_obj.ok_or(SchemeError::Invalid)?;

    let mut initials = BTreeMap::new();
    for (k, v) in initials_obj {
        let key = parse_single_first_key(&k)?;
        let JsonValue::Str(bopo) = v else {
            return Err(SchemeError::Invalid);
        };
        if bopo.len() > MAX_MAPPING_STR_BYTES {
            return Err(SchemeError::Invalid);
        }
        let interned = intern_initial_bopo(&bopo).ok_or(SchemeError::Invalid)?;
        if initials.insert(key, interned).is_some() {
            return Err(SchemeError::Invalid); // case-folded collision
        }
    }

    let mut zero_starts = BTreeSet::new();
    for item in zero_arr {
        let JsonValue::Str(s) = item else {
            return Err(SchemeError::Invalid);
        };
        let key = parse_single_first_key(&s)?;
        if !zero_starts.insert(key) {
            return Err(SchemeError::Invalid);
        }
    }

    let mut seen_pairs = BTreeSet::new();
    let mut pairs = Vec::with_capacity(pairs_obj.len());
    for (k, v) in pairs_obj {
        let pair = parse_pair_key(&k)?;
        if !seen_pairs.insert(pair) {
            return Err(SchemeError::Invalid); // case-folded collision
        }
        let JsonValue::Array(arr) = v else {
            return Err(SchemeError::Invalid);
        };
        if arr.is_empty() || arr.len() > crate::scheme::MAX_BODIES_PER_PAIR {
            return Err(SchemeError::Invalid);
        }
        let mut pair_bodies = Vec::with_capacity(arr.len());
        for item in arr {
            let JsonValue::Str(s) = item else {
                return Err(SchemeError::Invalid);
            };
            if s.len() > MAX_MAPPING_STR_BYTES {
                return Err(SchemeError::Invalid);
            }
            let body = intern_body(&s).ok_or(SchemeError::Invalid)?;
            if pair_bodies.contains(&body) {
                return Err(SchemeError::Invalid);
            }
            pair_bodies.push(body);
            pairs.push((pair, body));
        }
    }

    ShuangpinScheme::finalize(pairs, initials, zero_starts)
}

#[derive(Clone, Copy)]
enum NullOnsetMode {
    FinalInitial,
    FinalInitialOrVerbatimDigraph,
    FixedKey(char),
}

fn parse_null_onset(v: JsonValue) -> Result<NullOnsetMode, SchemeError> {
    match v {
        JsonValue::Str(s) => {
            if s == "finalInitial" {
                Ok(NullOnsetMode::FinalInitial)
            } else if s == "finalInitialOrVerbatimDigraph" {
                Ok(NullOnsetMode::FinalInitialOrVerbatimDigraph)
            } else {
                Ok(NullOnsetMode::FixedKey(parse_single_first_key(&s)?))
            }
        }
        JsonValue::Object(entries) => {
            if entries.len() != 1 {
                return Err(SchemeError::Invalid);
            }
            let (k, val) = &entries[0];
            if k != "fixedKey" {
                return Err(SchemeError::Invalid);
            }
            let JsonValue::Str(s) = val else {
                return Err(SchemeError::Invalid);
            };
            Ok(NullOnsetMode::FixedKey(parse_single_first_key(s)?))
        }
        _ => Err(SchemeError::Invalid),
    }
}

fn compile_vchewing(root: Vec<(String, JsonValue)>) -> Result<ShuangpinScheme, SchemeError> {
    let mut raw_id_ok = false;
    let mut raw_title_ok = false;
    let mut initials_obj = None;
    let mut finals_obj = None;
    let mut null_onset_val = None;
    let mut overrides_obj = None;
    let mut aliases_obj = None;

    for (k, v) in root {
        match k.as_str() {
            "rawID" => match v {
                JsonValue::Str(s) if !s.is_empty() => raw_id_ok = true,
                _ => return Err(SchemeError::Invalid),
            },
            "rawTitle" => match v {
                JsonValue::Str(s) if !s.is_empty() => raw_title_ok = true,
                _ => return Err(SchemeError::Invalid),
            },
            "$schema" => match v {
                JsonValue::Str(_) => {} // validated by parser, discarded
                _ => return Err(SchemeError::Invalid),
            },
            "localizedTitle" => match v {
                JsonValue::Object(entries) => {
                    for (_, lv) in entries {
                        let JsonValue::Str(s) = lv else {
                            return Err(SchemeError::Invalid);
                        };
                        if s.is_empty() {
                            return Err(SchemeError::Invalid);
                        }
                    }
                }
                _ => return Err(SchemeError::Invalid),
            },
            "keyInterception" | "autochopPolicy" | "acknowledgedUnreachable" => {
                // Validated for RFC 8259 syntax, depth, tokens, and scalar hygiene; discarded.
            }
            "initials" => match v {
                JsonValue::Object(o) => initials_obj = Some(o),
                _ => return Err(SchemeError::Invalid),
            },
            "finals" => match v {
                JsonValue::Object(o) => finals_obj = Some(o),
                _ => return Err(SchemeError::Invalid),
            },
            "nullOnset" => null_onset_val = Some(v),
            "overrides" => match v {
                JsonValue::Object(o) => overrides_obj = Some(o),
                _ => return Err(SchemeError::Invalid),
            },
            "aliases" => match v {
                JsonValue::Object(o) => aliases_obj = Some(o),
                _ => return Err(SchemeError::Invalid),
            },
            _ => return Err(SchemeError::Invalid),
        }
    }

    if !raw_id_ok || !raw_title_ok {
        return Err(SchemeError::Invalid);
    }
    let initials_obj = initials_obj.ok_or(SchemeError::Invalid)?;
    let finals_obj = finals_obj.ok_or(SchemeError::Invalid)?;
    let null_onset = parse_null_onset(null_onset_val.ok_or(SchemeError::Invalid)?)?;

    // 1. Parse `initials`: pinyin_initial -> single_key ('a'..='z').
    let mut py_init_to_key: BTreeMap<String, char> = BTreeMap::new();
    let mut key_to_bopo: BTreeMap<char, &'static str> = BTreeMap::new();
    let mut zero_starts: BTreeSet<char> = BTreeSet::new();

    for (raw_k, v) in initials_obj {
        if raw_k.len() > MAX_MAPPING_STR_BYTES {
            return Err(SchemeError::Invalid);
        }
        let py = normalize_pinyin_token(&raw_k).ok_or(SchemeError::Invalid)?;
        let JsonValue::Str(val_s) = v else {
            return Err(SchemeError::Invalid);
        };
        let key = parse_single_first_key(&val_s)?;
        if py_init_to_key.insert(py.clone(), key).is_some() {
            return Err(SchemeError::Invalid); // case-folded duplicate key
        }
        if py == "y" || py == "w" {
            zero_starts.insert(key);
        } else if let Some(bopo) = pinyin_initial_to_bopo(&py) {
            if let Some(prev) = key_to_bopo.insert(key, bopo) {
                if prev != bopo {
                    return Err(SchemeError::Invalid);
                }
            }
        } else {
            return Err(SchemeError::Invalid);
        }
    }

    // Default omitted single-letter consonant initials (b..s) and y/w to identity.
    for &(py, bopo) in &MANDARIN_INITIALS {
        if py.len() == 1 && !py_init_to_key.contains_key(py) {
            let key = py.as_bytes()[0] as char;
            py_init_to_key.insert(py.to_string(), key);
            if let Some(prev) = key_to_bopo.insert(key, bopo) {
                if prev != bopo {
                    return Err(SchemeError::Invalid);
                }
            }
        }
    }
    for yw in ["y", "w"] {
        if !py_init_to_key.contains_key(yw) {
            let key = yw.as_bytes()[0] as char;
            py_init_to_key.insert(yw.to_string(), key);
            zero_starts.insert(key);
        }
    }

    // 2. Parse `finals`: pinyin_final -> single_key ('a'..='z' | ';').
    let mut fin_to_key: BTreeMap<String, char> = BTreeMap::new();
    for (raw_k, v) in finals_obj {
        if raw_k.len() > MAX_MAPPING_STR_BYTES {
            return Err(SchemeError::Invalid);
        }
        let fin = normalize_pinyin_token(&raw_k).ok_or(SchemeError::Invalid)?;
        if !is_valid_final(&fin) {
            return Err(SchemeError::Invalid);
        }
        let JsonValue::Str(val_s) = v else {
            return Err(SchemeError::Invalid);
        };
        let key = parse_single_second_key(&val_s)?;
        if fin_to_key.insert(fin, key).is_some() {
            return Err(SchemeError::Invalid); // case/ü collision
        }
    }
    for single_fin in ["a", "o", "e", "i", "u"] {
        fin_to_key.entry(single_fin.to_string()).or_insert(single_fin.as_bytes()[0] as char);
    }

    // 3. Parse optional `overrides`: pinyin_syllable -> "k1k2".
    let mut overrides: BTreeMap<&'static str, (char, char)> = BTreeMap::new();
    if let Some(ov_obj) = overrides_obj {
        for (raw_k, v) in ov_obj {
            if raw_k.len() > MAX_MAPPING_STR_BYTES {
                return Err(SchemeError::Invalid);
            }
            let syl = lookup_pinyin_syllable(&raw_k).ok_or(SchemeError::Invalid)?;
            let JsonValue::Str(val_s) = v else {
                return Err(SchemeError::Invalid);
            };
            let pair = parse_pair_key(&val_s)?;
            if overrides.insert(syl.pinyin, pair).is_some() {
                return Err(SchemeError::Invalid);
            }
            if syl.is_zero {
                zero_starts.insert(pair.0);
            }
        }
    }

    // 4. Parse optional `aliases`: "k1k2" -> pinyin_syllable.
    let mut alias_pairs: Vec<((char, char), &'static [&'static str])> = Vec::new();
    if let Some(al_obj) = aliases_obj {
        let mut seen_alias_keys = BTreeSet::new();
        for (raw_k, v) in al_obj {
            let pair = parse_pair_key(&raw_k)?;
            if !seen_alias_keys.insert(pair) {
                return Err(SchemeError::Invalid); // case-folded collision
            }
            let JsonValue::Str(val_s) = v else {
                return Err(SchemeError::Invalid);
            };
            if val_s.len() > MAX_MAPPING_STR_BYTES {
                return Err(SchemeError::Invalid);
            }
            let syl = lookup_pinyin_syllable(&val_s).ok_or(SchemeError::Invalid)?;
            if syl.is_zero {
                zero_starts.insert(pair.0);
            }
            alias_pairs.push((pair, syl.bodies));
        }
    }

    // 5. Compile all canonical syllables.
    let lookup_final = |fin: &str| -> Option<char> {
        if let Some(&k) = fin_to_key.get(fin) {
            return Some(k);
        }
        match fin {
            "ue" => fin_to_key.get("ve").copied(),
            "ve" => fin_to_key.get("ue").copied(),
            "van" => fin_to_key.get("uan").copied(),
            "uan" => fin_to_key.get("van").copied(),
            "vn" => fin_to_key.get("un").copied(),
            "un" => fin_to_key.get("vn").copied(),
            "iong" => fin_to_key.get("ong").copied(),
            "ong" => fin_to_key.get("iong").copied(),
            _ => None,
        }
    };

    let mut pairs = Vec::with_capacity(430);
    for syl in &CANONICAL_SYLLABLES {
        let pair_opt = if let Some(&ov) = overrides.get(syl.pinyin) {
            Some(ov)
        } else if syl.initial.is_empty() {
            // Bare vowel zero-initial syllable (a, o, e, ai, ei, ao, ou, an, en, ang, eng, er)
            match null_onset {
                NullOnsetMode::FixedKey(fk) => {
                    zero_starts.insert(fk);
                    lookup_final(syl.final_py).map(|k2| (fk, k2))
                }
                NullOnsetMode::FinalInitial => {
                    let k1 = syl.pinyin.as_bytes()[0] as char;
                    zero_starts.insert(k1);
                    lookup_final(syl.final_py).map(|k2| (k1, k2))
                }
                NullOnsetMode::FinalInitialOrVerbatimDigraph => {
                    let b = syl.pinyin.as_bytes();
                    let k1 = b[0] as char;
                    zero_starts.insert(k1);
                    match b.len() {
                        1 => Some((k1, k1)),
                        2 => Some((k1, b[1] as char)),
                        _ => lookup_final(syl.final_py).map(|k2| (k1, k2)),
                    }
                }
            }
        } else {
            match (py_init_to_key.get(syl.initial).copied(), lookup_final(syl.final_py)) {
                (Some(k1), Some(k2)) => Some((k1, k2)),
                _ => None,
            }
        };

        if let Some(pair) = pair_opt {
            for &body in syl.bodies {
                pairs.push((pair, body));
            }
        }
    }

    let mut pair_bodies: BTreeMap<(char, char), Vec<&'static str>> = BTreeMap::new();
    for &(pair, body) in &pairs {
        let entry = pair_bodies.entry(pair).or_default();
        if !entry.contains(&body) {
            entry.push(body);
        }
    }

    for (pair, bodies) in alias_pairs {
        if let Some(existing) = pair_bodies.get(&pair) {
            if existing.iter().any(|b| !bodies.contains(b)) {
                return Err(SchemeError::Invalid);
            }
        }
        for &body in bodies {
            pairs.push((pair, body));
        }
    }

    ShuangpinScheme::finalize(pairs, key_to_bopo, zero_starts)
}
