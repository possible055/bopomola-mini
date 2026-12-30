use bopomola_shuangpin::keys::{
    KEYS_ETEN, KEYS_STANDARD, SYMBOLS, TONE_KEYS_ETEN, TONE_KEYS_STANDARD, TONE_MARKS, symbol_column,
};

/// The syllable being typed: what follows the last space. A finished syllable ends in one.
fn open_syllable(text: &str) -> &str {
    text.rsplit(' ').next().unwrap_or_default()
}

/// The reading after one key of the standard or Eten layout; the same text when the key does nothing.
pub(crate) fn type_key(text: &str, key: &str, eten: bool) -> String {
    let mut out = text.to_owned();
    let mut chars = key.chars();
    let (Some(key), None) = (chars.next(), chars.next()) else { return out };
    let key = key.to_ascii_lowercase();
    if key == '\u{8}' {
        if out.ends_with(' ') {
            out.pop();
            if !out.ends_with(&TONE_MARKS[1..].concat().chars().collect::<Vec<_>>()[..]) {
                return out;
            }
        }
        out.pop();
        return out;
    }
    let (keys, tone_keys) = if eten { (KEYS_ETEN, TONE_KEYS_ETEN) } else { (KEYS_STANDARD, TONE_KEYS_STANDARD) };
    let open = open_syllable(text);
    let tone = if key == ' ' { Some(0) } else { tone_keys.iter().position(|&k| k == key).map(|i| i + 1) };
    if let Some(tone) = tone {
        if !open.is_empty() {
            out.push_str(TONE_MARKS[tone]);
            out.push(' ');
        }
        return out;
    }
    let symbol = keys.chars().position(|k| k == key).and_then(|i| SYMBOLS.chars().nth(i));
    if let Some((symbol, column)) = symbol.and_then(|s| Some((s, symbol_column(s)?))) {
        let mut columns = [None; 3];
        for c in open.chars() {
            if let Some(i) = symbol_column(c) {
                columns[i] = Some(c);
            }
        }
        columns[column] = Some(symbol);
        out.truncate(text.len() - open.len());
        out.extend(columns.into_iter().flatten());
    }
    out
}

/// The reading with pasted Bopomofo added. Syllables may be written without spaces, with `ˉ`, or with the neutral tone in front.
pub(crate) fn paste(text: &str, pasted: &str) -> String {
    fn finish(out: &mut String, mark: Option<char>, neutral: &mut bool) {
        if !open_syllable(out).is_empty() {
            out.extend(mark.or(neutral.then_some('˙')));
            out.push(' ');
            *neutral = false;
        }
    }
    let mut out = text.to_owned();
    let mut neutral = false;
    for c in pasted.chars() {
        if let Some(column) = symbol_column(c) {
            if open_syllable(&out).chars().last().and_then(symbol_column).is_some_and(|last| last >= column) {
                finish(&mut out, None, &mut neutral);
            }
            out.push(c);
        } else if c.is_whitespace() || c == 'ˉ' {
            finish(&mut out, None, &mut neutral);
        } else if c == '˙' && open_syllable(&out).is_empty() {
            neutral = true;
        } else if matches!(c, 'ˊ' | 'ˇ' | 'ˋ' | '˙') {
            finish(&mut out, Some(c), &mut neutral);
        }
    }
    if neutral {
        finish(&mut out, None, &mut neutral);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_and_pasted_text_become_a_reading() {
        let typed = |keys: &str, eten: bool| {
            keys.chars().fold(String::new(), |text, k| type_key(&text, k.encode_utf8(&mut [0; 4]), eten))
        };
        assert_eq!(typed("xup6m4wu/6", false), "ㄌㄧㄣˊ ㄩˋ ㄊㄧㄥˊ ");
        assert_eq!(typed("le92u4te-2", true), "ㄌㄧㄣˊ ㄩˋ ㄊㄧㄥˊ ");
        assert_eq!(typed("wu0 g;7", false), "ㄊㄧㄢ ㄕㄤ˙ ", "Space is the first tone");
        assert_eq!(typed(" 6u.w", false), "ㄊㄧㄡ", "a tone needs a syllable, and symbols sort into their columns");
        assert_eq!(typed("wsu", false), "ㄋㄧ", "a later initial replaces the earlier one");
        assert_eq!(typed("su3\u{8}", false), "ㄋㄧ");
        assert_eq!(typed("wu0 \u{8}\u{8}", false), "ㄊㄧ");

        for text in ["ㄊㄧㄢ ㄑㄧˋ ㄉㄜ˙", "ㄊㄧㄢㄑㄧˋㄉㄜ˙", "ㄊㄧㄢˉ\u{3000}ㄑㄧˋ\n˙ㄉㄜ "]
        {
            assert_eq!(paste("ㄏㄠˇ ", text), "ㄏㄠˇ ㄊㄧㄢ ㄑㄧˋ ㄉㄜ˙ ", "{text}");
        }
        assert_eq!(paste("", "˙ㄉㄜ"), "ㄉㄜ˙ ");
    }
}
