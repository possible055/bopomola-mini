//! Clean-room Apache-2.0 restricted YAML scanner and Thompson NFA / PikeVM algebra evaluator
//! for Rime `double_pinyin_*.schema.yaml` files.
//!
//! Security bounds:
//! - `SCHEME_MAX_LINES = 2048`, `SCHEME_MAX_LINE_BYTES = 512`, max indent depth 8.
//! - Rejects leading Tab indentation, non-first-line `---`/`...`, multi-line quoted strings,
//!   anchors (`&`), aliases (`*`), tags (`!`) in unquoted YAML value positions (while allowing
//!   quoted `punctuator:` entries like `'*': '＊'` and `'!': '！'` and regex `.*`), and
//!   `__include`/`__patch`/`import_preset` inside `speller:`.
//! - `MAX_RIME_RULES = 128`, rule `<= 128 B`, pattern `<= 64 B`, `MAX_DERIVATIONS_PER_SYL = 8`,
//!   `MAX_SYL_BYTES = 16`, `MAX_ALGEBRA_STEPS = 500_000`.

use std::collections::{BTreeMap, BTreeSet};

use crate::pikevm::{PikeRegex, PikeVmScratch, ReplPart};
use crate::pinyin_table::CANONICAL_SYLLABLES;
use crate::scheme::{check_line_limits, check_text_hygiene, SchemeError, ShuangpinScheme};

pub(crate) const MAX_RIME_RULES: usize = 128;
pub(crate) const MAX_RIME_RULE_BYTES: usize = 128;
pub(crate) const MAX_DERIVATIONS_PER_SYL: usize = 8;
pub(crate) const MAX_SYL_BYTES: usize = 16;
pub(crate) const MAX_ALGEBRA_STEPS: usize = 500_000;
const MAX_YAML_DEPTH: usize = 8;
const MAX_YAML_INDENT_SPACES: usize = 64;

enum RimeRule {
    Erase(PikeRegex),
    Xform(PikeRegex, Vec<ReplPart>),
    Derive(PikeRegex, Vec<ReplPart>),
    Xlit(Vec<(char, char)>),
    Abbrev,
}

fn parse_hex_n(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, n: usize) -> Result<u32, SchemeError> {
    let mut val: u32 = 0;
    for _ in 0..n {
        let c = chars.next().ok_or(SchemeError::Invalid)?;
        let d = match c {
            '0'..='9' => c as u32 - '0' as u32,
            'a'..='f' => c as u32 - 'a' as u32 + 10,
            'A'..='F' => c as u32 - 'A' as u32 + 10,
            _ => return Err(SchemeError::Invalid),
        };
        val = (val << 4) | d;
    }
    Ok(val)
}

/// Parses a single-quoted YAML scalar starting at `'` on one line; returns `(decoded, rest)`.
fn parse_yaml_single_quoted(s: &str) -> Result<(String, &str), SchemeError> {
    let rest = s.strip_prefix('\'').ok_or(SchemeError::Invalid)?;
    let mut out = String::new();
    let mut it = rest.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if c == '\'' {
            if let Some(&(_, '\'')) = it.peek() {
                it.next();
                out.push('\'');
            } else {
                check_text_hygiene(&out, false)?;
                return Ok((out, &rest[i + 1..]));
            }
        } else {
            out.push(c);
        }
    }
    Err(SchemeError::Invalid) // unclosed multi-line single-quoted string
}

/// Parses a double-quoted YAML scalar starting at `"` on one line; returns `(decoded, rest)`.
fn parse_yaml_double_quoted(s: &str) -> Result<(String, &str), SchemeError> {
    let rest = s.strip_prefix('"').ok_or(SchemeError::Invalid)?;
    let mut out = String::new();
    let mut pos = 0usize;
    let bytes = rest.as_bytes();
    while pos < bytes.len() {
        let sub = &rest[pos..];
        let mut it = sub.chars().peekable();
        let c = it.next().ok_or(SchemeError::Invalid)?;
        pos += c.len_utf8();
        if c == '"' {
            check_text_hygiene(&out, false)?;
            return Ok((out, &rest[pos..]));
        }
        if c == '\\' {
            let esc = it.next().ok_or(SchemeError::Invalid)?;
            pos += esc.len_utf8();
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                '0' => out.push('\0'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'x' => {
                    let cp = parse_hex_n(&mut it, 2)?;
                    pos += 2;
                    let ch = char::from_u32(cp).ok_or(SchemeError::Invalid)?;
                    out.push(ch);
                }
                'u' => {
                    let cp = parse_hex_n(&mut it, 4)?;
                    pos += 4;
                    if (0xD800..=0xDFFF).contains(&cp) {
                        return Err(SchemeError::Invalid);
                    }
                    let ch = char::from_u32(cp).ok_or(SchemeError::Invalid)?;
                    out.push(ch);
                }
                'U' => {
                    let cp = parse_hex_n(&mut it, 8)?;
                    pos += 8;
                    let ch = char::from_u32(cp).ok_or(SchemeError::Invalid)?;
                    out.push(ch);
                }
                _ => return Err(SchemeError::Invalid),
            }
        } else {
            out.push(c);
        }
    }
    Err(SchemeError::Invalid) // unclosed multi-line double-quoted string
}

/// Validates YAML value/expression portion on one line:
/// - Rejects unclosed quotes and unescaped/escaped disallowed scalars inside quotes.
/// - Rejects anchors (`&`), aliases (`*`), and tags (`!`) in unquoted YAML value token positions.
fn check_yaml_value_line(val: &str) -> Result<(), SchemeError> {
    let mut s = val;
    let mut at_token_start = true;
    while !s.is_empty() {
        let b = s.as_bytes()[0];
        match b {
            b' ' | b'\t' => {
                s = &s[1..];
                at_token_start = true;
            }
            b'#' if at_token_start => {
                // Rest of line is a YAML comment.
                return Ok(());
            }
            b'\'' => {
                let (_, rest) = parse_yaml_single_quoted(s)?;
                s = rest;
                at_token_start = false;
            }
            b'"' => {
                let (_, rest) = parse_yaml_double_quoted(s)?;
                s = rest;
                at_token_start = false;
            }
            b'&' | b'*' | b'!' if at_token_start => {
                return Err(SchemeError::Invalid);
            }
            b'[' | b'{' | b',' => {
                s = &s[1..];
                at_token_start = true;
            }
            b':' => {
                // Mapping colon followed by whitespace or EOL starts a new value token.
                let next_is_ws = s.as_bytes().get(1).is_none_or(|&n| n == b' ' || n == b'\t');
                s = &s[1..];
                at_token_start = next_is_ws;
            }
            _ => {
                let ch = s.chars().next().ok_or(SchemeError::Invalid)?;
                s = &s[ch.len_utf8()..];
                at_token_start = false;
            }
        }
    }
    Ok(())
}

/// Splits a YAML mapping line `key: value` outside quotes; returns `Some((key_str, value_str))`.
/// Validates quoted keys if the key itself is single- or double-quoted (e.g. `'*': '＊'`).
pub(crate) fn split_yaml_mapping(trimmed: &str) -> Result<Option<(String, &str)>, SchemeError> {
    if trimmed.starts_with('\'') {
        let (key, rest) = parse_yaml_single_quoted(trimmed)?;
        let rest_t = rest.trim_start_matches(' ');
        if let Some(after) = rest_t.strip_prefix(':') {
            if after.is_empty() || after.starts_with(' ') || after.starts_with('\t') {
                return Ok(Some((key, after.trim_start_matches([' ', '\t']))));
            }
        }
        return Ok(None);
    }
    if trimmed.starts_with('"') {
        let (key, rest) = parse_yaml_double_quoted(trimmed)?;
        let rest_t = rest.trim_start_matches(' ');
        if let Some(after) = rest_t.strip_prefix(':') {
            if after.is_empty() || after.starts_with(' ') || after.starts_with('\t') {
                return Ok(Some((key, after.trim_start_matches([' ', '\t']))));
            }
        }
        return Ok(None);
    }
    // Unquoted key: scan until `:` followed by whitespace or EOL (before `#`).
    let bytes = trimmed.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'#' && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t') {
            return Ok(None);
        }
        if bytes[i] == b':' && (i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t') {
            let key_raw = trimmed[..i].trim_end_matches([' ', '\t']);
            if key_raw.is_empty() {
                return Err(SchemeError::Invalid);
            }
            if key_raw.starts_with('&') || key_raw.starts_with('*') || key_raw.starts_with('!') {
                return Err(SchemeError::Invalid);
            }
            let val = trimmed[i + 1..].trim_start_matches([' ', '\t']);
            return Ok(Some((key_raw.to_string(), val)));
        }
    }
    Ok(None)
}

pub(crate) fn is_block_scalar_header(val: &str) -> bool {
    let mut it = val.chars();
    let Some(first) = it.next() else { return false };
    if first != '|' && first != '>' {
        return false;
    }
    let rest = it.as_str();
    let mut r = rest.as_bytes();
    // Optional chomping (`+`/`-`) and/or single-digit indent (`1..=9`), in either order.
    let mut seen_chomp = false;
    let mut seen_digit = false;
    while let Some(&b) = r.first() {
        if (b == b'+' || b == b'-') && !seen_chomp {
            seen_chomp = true;
            r = &r[1..];
        } else if (b'1'..=b'9').contains(&b) && !seen_digit {
            seen_digit = true;
            r = &r[1..];
        } else {
            break;
        }
    }
    let tail = std::str::from_utf8(r).unwrap_or("").trim_start_matches([' ', '\t']);
    tail.is_empty() || tail.starts_with('#')
}

pub(crate) fn strip_unquoted_yaml_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'#' && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t') {
            return s[..i].trim_end_matches([' ', '\t']);
        }
    }
    s.trim_end_matches([' ', '\t'])
}

fn extract_algebra_item(raw_item: &str) -> Result<String, SchemeError> {
    let s = raw_item.trim_start_matches([' ', '\t']);
    if s.is_empty() {
        return Err(SchemeError::Invalid);
    }
    let decoded = if s.starts_with('\'') {
        let (val, rest) = parse_yaml_single_quoted(s)?;
        let tail = rest.trim_start_matches([' ', '\t']);
        if !tail.is_empty() && !tail.starts_with('#') {
            return Err(SchemeError::Invalid);
        }
        val
    } else if s.starts_with('"') {
        let (val, rest) = parse_yaml_double_quoted(s)?;
        let tail = rest.trim_start_matches([' ', '\t']);
        if !tail.is_empty() && !tail.starts_with('#') {
            return Err(SchemeError::Invalid);
        }
        val
    } else {
        check_yaml_value_line(s)?;
        let plain = strip_unquoted_yaml_comment(s);
        if plain.is_empty() {
            return Err(SchemeError::Invalid);
        }
        check_text_hygiene(plain, false)?;
        plain.to_string()
    };
    if decoded.len() > MAX_RIME_RULE_BYTES {
        return Err(SchemeError::Invalid);
    }
    Ok(decoded)
}

fn extract_rime_algebra_rules(text: &str) -> Result<Vec<String>, SchemeError> {
    let lines = check_line_limits(text)?;

    let mut indent_stack: Vec<usize> = Vec::new();
    let mut key_stack: Vec<(usize, String)> = Vec::new();
    let mut in_block: Option<usize> = None;
    let mut seen_speller = false;
    let mut in_speller = false;
    let mut speller_child_indent: Option<usize> = None;
    let mut seen_algebra = false;
    let mut algebra_indent: Option<usize> = None;
    let mut rules: Vec<String> = Vec::new();

    for (line_idx, line) in lines.iter().enumerate() {
        // Reject leading Tab indentation on every non-empty line.
        let lead_spaces = line.bytes().take_while(|&b| b == b' ').count();
        if line.as_bytes().get(lead_spaces) == Some(&b'\t') {
            return Err(SchemeError::Invalid);
        }
        let rest_after_indent = &line[lead_spaces..];
        let trimmed = rest_after_indent.trim_end_matches([' ', '\t']);

        if let Some(parent_indent) = in_block {
            if trimmed.is_empty() {
                continue;
            }
            if lead_spaces > parent_indent {
                continue;
            }
            in_block = None;
        }

        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        // Reject non-first-line multi-document markers (`---` / `...`).
        let is_doc_start = trimmed == "---"
            || trimmed.starts_with("--- ")
            || trimmed.starts_with("---\t")
            || trimmed.starts_with("---#");
        let is_doc_end = trimmed == "..."
            || trimmed.starts_with("... ")
            || trimmed.starts_with("...\t")
            || trimmed.starts_with("...#");
        if is_doc_start {
            if line_idx != 0 || lead_spaces != 0 {
                return Err(SchemeError::Invalid);
            }
            let trailing = trimmed[3..].trim_start_matches([' ', '\t']);
            if !trailing.is_empty() && !trailing.starts_with('#') {
                return Err(SchemeError::Invalid);
            }
            continue;
        }
        if is_doc_end {
            return Err(SchemeError::Invalid);
        }

        if lead_spaces > MAX_YAML_INDENT_SPACES {
            return Err(SchemeError::Invalid);
        }
        while indent_stack.last().is_some_and(|&top| top > lead_spaces) {
            indent_stack.pop();
        }
        if indent_stack.last() != Some(&lead_spaces) {
            indent_stack.push(lead_spaces);
            if indent_stack.len() > MAX_YAML_DEPTH {
                return Err(SchemeError::Invalid);
            }
        }

        if lead_spaces == 0 {
            key_stack.clear();
            in_speller = false;
            speller_child_indent = None;
            algebra_indent = None;
        }

        // Sequence item line (`- ...`)
        if trimmed == "-" || trimmed.starts_with("- ") || trimmed.starts_with("-\t") {
            while key_stack.last().is_some_and(|(ind, _)| *ind > lead_spaces) {
                key_stack.pop();
            }
            let item_raw = if trimmed.len() > 1 { &trimmed[1..] } else { "" };
            let item_trimmed = item_raw.trim_start_matches([' ', '\t']);
            if in_speller {
                if let Ok(Some((mk, _))) = split_yaml_mapping(item_trimmed) {
                    if matches!(mk.as_str(), "__include" | "__patch" | "import_preset") {
                        return Err(SchemeError::Invalid);
                    }
                }
            }
            if let Some(alg_ind) = algebra_indent {
                if lead_spaces >= alg_ind {
                    if rules.len() >= MAX_RIME_RULES {
                        return Err(SchemeError::Invalid);
                    }
                    let rule = extract_algebra_item(item_raw)?;
                    rules.push(rule);
                    continue;
                } else {
                    algebra_indent = None;
                }
            }
            if is_block_scalar_header(item_trimmed) {
                in_block = Some(lead_spaces);
                continue;
            }
            check_yaml_value_line(item_trimmed)?;
            continue;
        }

        // Mapping line (`key: value`)
        if let Some((key, val)) = split_yaml_mapping(trimmed)? {
            while key_stack.last().is_some_and(|(ind, _)| *ind >= lead_spaces) {
                key_stack.pop();
            }
            if let Some(alg_ind) = algebra_indent {
                if lead_spaces <= alg_ind {
                    algebra_indent = None;
                } else {
                    // Unexpected mapping nested inside `algebra:` (including `__include`).
                    return Err(SchemeError::Invalid);
                }
            }
            if in_speller {
                if let Some(ci) = speller_child_indent {
                    if lead_spaces < ci {
                        return Err(SchemeError::Invalid);
                    }
                } else if lead_spaces > 0 {
                    speller_child_indent = Some(lead_spaces);
                }
            }

            if lead_spaces == 0 && key == "speller" {
                let val_no_comment = strip_unquoted_yaml_comment(val);
                if !val_no_comment.is_empty() || seen_speller {
                    return Err(SchemeError::Invalid);
                }
                check_yaml_value_line(val)?;
                seen_speller = true;
                in_speller = true;
                key_stack.push((lead_spaces, key));
                continue;
            }

            let is_direct_speller_child =
                in_speller && key_stack.len() == 1 && key_stack[0].0 == 0 && key_stack[0].1 == "speller";

            if is_block_scalar_header(val) {
                if in_speller
                    && (matches!(key.as_str(), "__include" | "__patch" | "import_preset")
                        || (is_direct_speller_child && key == "algebra"))
                {
                    return Err(SchemeError::Invalid);
                }
                in_block = Some(lead_spaces);
                continue;
            }

            check_yaml_value_line(val)?;

            if in_speller {
                if matches!(key.as_str(), "__include" | "__patch" | "import_preset") {
                    return Err(SchemeError::Invalid);
                }
                if is_direct_speller_child && key == "algebra" {
                    let val_no_comment = strip_unquoted_yaml_comment(val);
                    // `algebra` must sit at the same indent as its `speller` siblings, else it is
                    // a nested key of a sibling in real YAML (`alphabet:` at 2, `algebra:` at 4).
                    if !val_no_comment.is_empty() || seen_algebra || speller_child_indent != Some(lead_spaces) {
                        return Err(SchemeError::Invalid);
                    }
                    seen_algebra = true;
                    algebra_indent = Some(lead_spaces);
                }
            }
            if strip_unquoted_yaml_comment(val).is_empty() {
                key_stack.push((lead_spaces, key));
            }
            continue;
        }

        while key_stack.last().is_some_and(|(ind, _)| *ind >= lead_spaces) {
            key_stack.pop();
        }

        // Standalone non-mapping, non-sequence scalar line (e.g. inside flow or unexpected text):
        // validate value hygiene; if inside `algebra:`, fail-closed.
        if algebra_indent.is_some() {
            return Err(SchemeError::Invalid);
        }
        check_yaml_value_line(trimmed)?;
    }

    if !seen_speller || !seen_algebra || rules.is_empty() {
        return Err(SchemeError::Invalid);
    }
    Ok(rules)
}

/// Splits `<arg1><sep>...<sep>` into exact `n_args` fields, rejecting trailing garbage or wrong count.
fn split_rule_args(rest: &str, sep: char, n_args: usize) -> Result<Vec<&str>, SchemeError> {
    let mut parts = Vec::with_capacity(n_args);
    let mut start = 0usize;
    let bytes = rest.as_bytes();
    let sep_b = sep as u8;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == sep_b {
            parts.push(&rest[start..i]);
            i += 1;
            start = i;
            if parts.len() == n_args {
                if start != bytes.len() {
                    return Err(SchemeError::Invalid); // trailing characters / extra delimiters
                }
                return Ok(parts);
            }
            continue;
        }
        i += 1;
    }
    Err(SchemeError::Invalid)
}

fn compile_rime_rule(raw: &str, scratch: &mut PikeVmScratch, steps: &mut usize) -> Result<RimeRule, SchemeError> {
    if raw.len() > MAX_RIME_RULE_BYTES {
        return Err(SchemeError::Invalid);
    }
    let op_len = raw.bytes().take_while(|b| b.is_ascii_lowercase()).count();
    if op_len == 0 {
        return Err(SchemeError::Invalid);
    }
    let op = &raw[..op_len];
    let after_op = &raw[op_len..];
    let mut ch_it = after_op.chars();
    let sep = ch_it.next().ok_or(SchemeError::Invalid)?;
    if !sep.is_ascii_punctuation() || sep == '\\' {
        return Err(SchemeError::Invalid);
    }
    let rest = ch_it.as_str();

    match op {
        "erase" => {
            let args = split_rule_args(rest, sep, 1)?;
            // librime `Erasion::Apply` uses `regex_match` (whole string), unlike xform/derive's search.
            let re = PikeRegex::compile_full(args[0], scratch, steps, MAX_ALGEBRA_STEPS)?;
            Ok(RimeRule::Erase(re))
        }
        "xform" => {
            let args = split_rule_args(rest, sep, 2)?;
            let re = PikeRegex::compile(args[0], scratch, steps, MAX_ALGEBRA_STEPS)?;
            let repl = re.parse_replacement(args[1])?;
            Ok(RimeRule::Xform(re, repl))
        }
        "derive" => {
            let args = split_rule_args(rest, sep, 2)?;
            let re = PikeRegex::compile(args[0], scratch, steps, MAX_ALGEBRA_STEPS)?;
            let repl = re.parse_replacement(args[1])?;
            Ok(RimeRule::Derive(re, repl))
        }
        "abbrev" => {
            // Validate syntax, regex non-emptiness, replacement captures, and step budget, then skip applying.
            let args = split_rule_args(rest, sep, 2)?;
            let re = PikeRegex::compile(args[0], scratch, steps, MAX_ALGEBRA_STEPS)?;
            let _ = re.parse_replacement(args[1])?;
            Ok(RimeRule::Abbrev)
        }
        "xlit" => {
            let args = split_rule_args(rest, sep, 2)?;
            let from_chars: Vec<char> = args[0].chars().collect();
            let to_chars: Vec<char> = args[1].chars().collect();
            if from_chars.is_empty() || from_chars.len() != to_chars.len() {
                return Err(SchemeError::Invalid);
            }
            let mut seen = BTreeSet::new();
            for &c in &from_chars {
                if !seen.insert(c) {
                    return Err(SchemeError::Invalid);
                }
            }
            Ok(RimeRule::Xlit(from_chars.into_iter().zip(to_chars).collect()))
        }
        _ => Err(SchemeError::Invalid),
    }
}

struct EvalOutcome {
    pairs: Vec<(char, char)>,
    erased: bool,
    erased_pairs: Vec<(char, char)>,
}

fn parse_two_key_form(f: &str) -> Option<(char, char)> {
    let bytes = f.as_bytes();
    if bytes.len() == 2 {
        let k1 = bytes[0] as char;
        let k2 = bytes[1] as char;
        if k1.is_ascii_lowercase() && (k2.is_ascii_lowercase() || k2 == ';') {
            return Some((k1, k2));
        }
    }
    None
}

fn eval_rime_syllable(
    seed: &str,
    rules: &[RimeRule],
    scratch: &mut PikeVmScratch,
    steps: &mut usize,
) -> Result<EvalOutcome, SchemeError> {
    let mut forms: Vec<String> = vec![seed.to_string()];
    let mut erased_pairs: Vec<(char, char)> = Vec::new();

    for rule in rules {
        match rule {
            RimeRule::Erase(re) => {
                let mut next = Vec::with_capacity(forms.len());
                for f in forms {
                    if re.is_match(&f, scratch, steps, MAX_ALGEBRA_STEPS)? {
                        if let Some(pair) = parse_two_key_form(&f) {
                            if !erased_pairs.contains(&pair) {
                                erased_pairs.push(pair);
                            }
                        }
                    } else {
                        next.push(f);
                    }
                }
                forms = next;
            }
            RimeRule::Xform(re, repl) => {
                let mut next = Vec::with_capacity(forms.len());
                for f in forms {
                    let out = match re.replace_all(&f, repl, MAX_SYL_BYTES, scratch, steps, MAX_ALGEBRA_STEPS)? {
                        Some(replaced) => replaced,
                        None => f,
                    };
                    if out.len() > MAX_SYL_BYTES {
                        return Err(SchemeError::Invalid);
                    }
                    if !next.contains(&out) {
                        next.push(out);
                    }
                }
                forms = next;
            }
            RimeRule::Derive(re, repl) => {
                let mut next = Vec::with_capacity(forms.len());
                for f in forms {
                    if !next.contains(&f) {
                        if next.len() >= MAX_DERIVATIONS_PER_SYL {
                            return Err(SchemeError::Invalid);
                        }
                        next.push(f.clone());
                    }
                    if let Some(derived) = re.replace_all(&f, repl, MAX_SYL_BYTES, scratch, steps, MAX_ALGEBRA_STEPS)? {
                        if derived.len() > MAX_SYL_BYTES {
                            return Err(SchemeError::Invalid);
                        }
                        if !next.contains(&derived) {
                            if next.len() >= MAX_DERIVATIONS_PER_SYL {
                                return Err(SchemeError::Invalid);
                            }
                            next.push(derived);
                        }
                    }
                }
                forms = next;
            }
            RimeRule::Xlit(map) => {
                let mut next = Vec::with_capacity(forms.len());
                for f in forms {
                    *steps += f.len().max(1);
                    if *steps > MAX_ALGEBRA_STEPS {
                        return Err(SchemeError::Invalid);
                    }
                    let mut out = String::with_capacity(f.len());
                    for c in f.chars() {
                        let mapped = map.iter().find_map(|&(a, b)| (a == c).then_some(b)).unwrap_or(c);
                        if out.len() + mapped.len_utf8() > MAX_SYL_BYTES {
                            return Err(SchemeError::Invalid);
                        }
                        out.push(mapped);
                    }
                    if !next.contains(&out) {
                        next.push(out);
                    }
                }
                forms = next;
            }
            RimeRule::Abbrev => {}
        }
        if forms.is_empty() {
            break;
        }
    }

    let erased = forms.is_empty();
    let mut pairs = Vec::new();
    for f in forms {
        if let Some(pair) = parse_two_key_form(&f) {
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    Ok(EvalOutcome { pairs, erased, erased_pairs })
}

pub(crate) fn parse_rime(text: &str) -> Result<ShuangpinScheme, SchemeError> {
    let raw_rules = extract_rime_algebra_rules(text)?;
    let mut steps = 0usize;
    let mut scratch = PikeVmScratch::new();
    let mut compiled = Vec::with_capacity(raw_rules.len());
    for r in &raw_rules {
        compiled.push(compile_rime_rule(r, &mut scratch, &mut steps)?);
    }

    let mut per_syl: Vec<(&'static crate::pinyin_table::CanonicalSyllable, EvalOutcome)> =
        Vec::with_capacity(CANONICAL_SYLLABLES.len());
    let mut luan_pairs: Vec<(char, char)> = Vec::new();

    for syl in &CANONICAL_SYLLABLES {
        let mut out = eval_rime_syllable(syl.pinyin, &compiled, &mut scratch, &mut steps)?;
        // Upstream Rime luna_pinyin spelling fallback when nve/lve is written as nue/lue
        // (only when no pairs were produced and the syllable was not explicitly `erase`d).
        if out.pairs.is_empty() && !out.erased {
            let alt = match syl.pinyin {
                "nve" => Some("nue"),
                "lve" => Some("lue"),
                _ => None,
            };
            if let Some(a) = alt {
                let mut alt_out = eval_rime_syllable(a, &compiled, &mut scratch, &mut steps)?;
                alt_out.pairs.retain(|p| !out.erased_pairs.contains(p));
                out.pairs = alt_out.pairs;
                out.erased = alt_out.erased;
            }
        }
        if syl.pinyin == "luan" {
            luan_pairs = out.pairs.clone();
        }
        per_syl.push((syl, out));
    }

    // If a Rime schema only matched `luan` (not `lvan`, and did not `erase` `lvan`), let `ㄌㄩㄢ` inherit `luan`'s non-erased pair(s).
    for (syl, out) in &mut per_syl {
        if syl.pinyin == "lvan" && out.pairs.is_empty() && !out.erased && !luan_pairs.is_empty() {
            out.pairs = luan_pairs.iter().copied().filter(|p| !out.erased_pairs.contains(p)).collect();
        }
    }

    let mut pairs = Vec::with_capacity(430);
    let mut initials: BTreeMap<char, &'static str> = BTreeMap::new();
    let mut zero_starts: BTreeSet<char> = BTreeSet::new();

    for (syl, out) in per_syl {
        for (k1, k2) in out.pairs {
            for &body in syl.bodies {
                pairs.push(((k1, k2), body));
            }
            if syl.is_zero {
                zero_starts.insert(k1);
            } else {
                // Consonant-initial syllable: k1 must uniquely map to a single Mandarin initial
                // (fuzzy-sound `derive/^zh/z/` conflicts fail closed here).
                if let Some(prev) = initials.insert(k1, syl.initial_bopo) {
                    if prev != syl.initial_bopo {
                        return Err(SchemeError::Invalid);
                    }
                }
            }
        }
    }

    ShuangpinScheme::finalize(pairs, initials, zero_starts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rime_rejects_speller_block_scalar_before_or_after_valid_speller_while_allowing_description() {
        let speller_block_before = "\
speller: |
  algebra:
    - xform/^zh/v/
speller:
  algebra:
    - xform/^zh/v/
    - xform/^([bpmfdtnlgkhjqxrzcsywv])ao$/$1k/
";
        assert!(parse_rime(speller_block_before).is_err(), "`speller: |` before valid `speller:` must be rejected");

        let speller_block_after = "\
speller:
  algebra:
    - xform/^zh/v/
    - xform/^([bpmfdtnlgkhjqxrzcsywv])ao$/$1k/
speller: |
  ignored
";
        assert!(parse_rime(speller_block_after).is_err(), "`speller: |` after valid `speller:` must be rejected");

        let with_description_blocks = "\
description: |
  speller:
    algebra:
      - bad
speller:
  algebra:
    - xform/^zh/v/
    - xform/^([bpmfdtnlgkhjqxrzcsywv])ao$/$1k/
notes: >
  trailing block scalar
";
        let scheme = parse_rime(with_description_blocks).expect("unrelated block scalars remain allowed");
        assert_eq!(scheme.parse_syllable('v', 'k'), Some(["ㄓㄠ"].as_slice()));
    }

    #[test]
    fn rime_erase_is_a_whole_string_match() {
        // librime `Erasion::Apply` uses `regex_match`: `erase/l/` must not delete `lw`, `erase/^lw$/` must.
        let substring_only = "\
speller:
  algebra:
    - xform/^luan$/lw/
    - erase/l/
";
        let s = parse_rime(substring_only).unwrap();
        assert_eq!(s.parse_syllable('l', 'w'), Some(["ㄌㄨㄢ", "ㄌㄩㄢ"].as_slice()), "`erase/l/` must not erase `lw`");

        let whole = "\
speller:
  algebra:
    - xform/^luan$/lw/
    - erase/lw/
";
        let s = parse_rime(whole).unwrap();
        assert_eq!(s.parse_syllable('l', 'w'), None, "`erase/lw/` matches the whole string and erases it");
    }

    #[test]
    fn rime_algebra_indent_must_match_speller_children() {
        let mismatched = "\
speller:
  alphabet: abc
    algebra:
      - xform/^zh/v/
      - xform/^([bpmfdtnlgkhjqxrzcsywv])ao$/$1k/
";
        assert!(parse_rime(mismatched).is_err());
        let same = "\
speller:
  alphabet: abc
  algebra:
    - xform/^zh/v/
    - xform/^([bpmfdtnlgkhjqxrzcsywv])ao$/$1k/
";
        assert!(parse_rime(same).is_ok());
    }

    #[test]
    fn rime_luan_to_lvan_fallback_preserves_erased_derived_pairs() {
        let without_erase = "\
speller:
  algebra:
    - xform/^luan$/lw/
";
        let s_fallback = parse_rime(without_erase).unwrap();
        assert_eq!(s_fallback.parse_syllable('l', 'w'), Some(["ㄌㄨㄢ", "ㄌㄩㄢ"].as_slice()));

        let with_erase = "\
speller:
  algebra:
    - derive/^lvan$/lw/
    - erase/^lw$/
    - xform/^luan$/lw/
";
        let s_erased = parse_rime(with_erase).unwrap();
        assert_eq!(
            s_erased.parse_syllable('l', 'w'),
            Some(["ㄌㄨㄢ"].as_slice()),
            "erased `lw` must stay excluded from `ㄌㄩㄢ` despite `luan` fallback"
        );

        let partial_erase = "\
speller:
  algebra:
    - derive/^lvan$/lw/
    - erase/^lw$/
    - derive/^luan$/lx/
    - xform/^luan$/lw/
";
        let s_partial = parse_rime(partial_erase).unwrap();
        assert_eq!(s_partial.parse_syllable('l', 'w'), Some(["ㄌㄨㄢ"].as_slice()));
        assert_eq!(s_partial.parse_syllable('l', 'x'), Some(["ㄌㄨㄢ", "ㄌㄩㄢ"].as_slice()));
    }
}
