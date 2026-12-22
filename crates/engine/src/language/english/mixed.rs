//! Mixed words (docs/spec/english-mixed.md §5.7): the table `mixed-words.tsv` of words that are an English part followed by Chinese
//! (`CP值`, `SIM卡`). Rows: `english\treading\twriting\tcount`, and optionally a fifth field, the mark `nopredict` (the row is left out of the
//! row of an open run, docs/spec/prediction.md §3.5; everything else about it is as without the mark); `#` lines and blank lines are skipped. The
//! table is optional: absent, or with any row that breaks a rule, nothing is loaded and the engine is as it was without it.

use crate::Lexicon;
use crate::learn::is_han;
use std::collections::HashMap;

/// The most rows and bytes a table may have.
pub const MIXED_MAX_ROWS: usize = 5000;
pub const MIXED_MAX_BYTES: usize = 256 * 1024;
/// The most syllables the Chinese part of a row may have.
pub const MIXED_MAX_SYLLABLES: usize = 4;

/// The fifth field of a row that is left out of the row of an open run (docs/spec/prediction.md §3.5).
pub const MIXED_NO_PREDICT: &str = "nopredict";

/// One matched `mixed-words.tsv` entry for an English prefix + toneless Flypy syllables. Holds table text: no `Debug`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TonelessMixedMatch<'a> {
    pub syl_count: usize,
    pub writing: &'a str,
    pub han_part: &'a str,
    pub reading: &'a [String],
    pub count: u64,
}

/// One matched `mixed-words.tsv` entry for a lowercase Flypy key buffer `raw`. Holds table text: no `Debug`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FlypyRawMixedMatch<'a> {
    pub en_len: usize,
    pub key_len: usize,
    pub writing: &'a str,
    pub han_part: &'a str,
    pub reading: &'a [String],
    pub count: u64,
}

/// (English part in lower case, the syllables of the Chinese part) -> the writing, the count, and whether the row is marked `nopredict`.
pub struct MixedTable {
    rows: HashMap<(String, Vec<String>), (String, u64, bool)>,
}

impl MixedTable {
    /// `None` when any row breaks a rule: the English part is `[a-z][a-z0-9]{0,15}`; the reading is 1 to 4 syllables the lexicon
    /// knows; the writing starts with the English part (any case) and goes on with as many Han characters as the reading has
    /// syllables; the count is a positive integer; no (English, reading) pair twice; a fifth field,
    /// when there is one, is `nopredict`; within the limits above.
    pub fn parse(text: &str, lex: &Lexicon) -> Option<MixedTable> {
        if text.len() > MIXED_MAX_BYTES {
            return None;
        }
        let mut rows = HashMap::new();
        for line in text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let f: Vec<&str> = line.split('\t').collect();
            let (english, reading, writing, count, no_predict) = match f[..] {
                [e, r, w, n] => (e, r, w, n, false),
                [e, r, w, n, MIXED_NO_PREDICT] => (e, r, w, n, true),
                _ => return None,
            };
            let e = english.as_bytes();
            let english_ok = (1..=16).contains(&e.len())
                && e[0].is_ascii_lowercase()
                && e.iter().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
            let syls: Vec<String> = reading.split(' ').map(String::from).collect();
            let reading_ok =
                (1..=MIXED_MAX_SYLLABLES).contains(&syls.len()) && syls.iter().all(|s| lex.has_syllable(s));
            let writing_ok = writing.get(..english.len()).is_some_and(|head| head.eq_ignore_ascii_case(english)) && {
                let rest = &writing[english.len()..];
                rest.chars().count() == syls.len() && rest.chars().all(is_han)
            };
            let n = count.parse::<u64>().ok().filter(|&n| n > 0 && count.bytes().all(|b| b.is_ascii_digit()));
            let (true, Some(n)) = (english_ok && reading_ok && writing_ok, n) else { return None };
            if rows.insert((english.to_string(), syls), (writing.to_string(), n, no_predict)).is_some() {
                return None;
            }
            if rows.len() > MIXED_MAX_ROWS {
                return None;
            }
        }
        Some(MixedTable { rows })
    }

    /// The writing of the English part `english` (any case) followed by exactly the syllables `reading`.
    pub fn get(&self, english: &str, reading: &[String]) -> Option<&str> {
        if reading.is_empty() || reading.len() > MIXED_MAX_SYLLABLES {
            return None;
        }
        self.rows.get(&(english.to_ascii_lowercase(), reading.to_vec())).map(|(w, ..)| w.as_str())
    }

    /// docs/spec/english-mixed.md §4.3 (the split at the closing key): some row of the English part `english` (any case) has a reading
    /// that starts with the syllable `first`.
    pub fn starts(&self, english: &str, first: &str) -> bool {
        let english = english.to_ascii_lowercase();
        self.rows.keys().any(|(e, r)| *e == english && r[0] == first)
    }

    /// docs/spec/prediction.md §3.5: the rows of the English part `english` (any case) that are not marked `nopredict`, one per writing (of several rows with one writing
    /// the largest count, then the smallest reading string), as (writing, reading, count) ordered by count, largest first, then by writing.
    pub fn of_english(&self, english: &str) -> Vec<(&str, &[String], u64)> {
        let english = english.to_ascii_lowercase();
        let mut by_writing: HashMap<&str, (&[String], u64)> = HashMap::new();
        for ((_, r), (w, n, _)) in self.rows.iter().filter(|((e, _), (_, _, no_predict))| *e == english && !no_predict)
        {
            let better = |old: &(&[String], u64)| *n > old.1 || (*n == old.1 && r.join(" ") < old.0.join(" "));
            if by_writing.get(w.as_str()).is_none_or(better) {
                by_writing.insert(w, (r, *n));
            }
        }
        let mut v: Vec<(&str, &[String], u64)> = by_writing.into_iter().map(|(w, (r, n))| (w, r, n)).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(b.0)));
        v
    }

    /// Every row as (English part, reading, writing), for the check set's test.
    pub fn rows(&self) -> impl Iterator<Item = (&str, &[String], &str)> {
        self.rows.iter().map(|((e, r), (w, ..))| (e.as_str(), r.as_slice(), w.as_str()))
    }

    /// Matches toneless Flypy segments `segs` starting at index 0 against rows for `english`
    /// (case-insensitive), optionally filtering out `nopredict` rows when `skip_nopredict` is true.
    /// Returns matches for every matching prefix `1..=MIXED_MAX_SYLLABLES.min(segs.len())`,
    /// deduplicated per `(syl_count, writing)` keeping the highest count (then lexicographically smallest reading).
    pub fn match_toneless(
        &self,
        english: &str,
        segs: &[crate::flypy::FlySeg],
        skip_nopredict: bool,
    ) -> Vec<TonelessMixedMatch<'_>> {
        if segs.is_empty() || english.is_empty() || english.len() > 16 || !english.is_ascii() {
            return Vec::new();
        }
        let max_k = MIXED_MAX_SYLLABLES.min(segs.len());
        let lower = english.to_ascii_lowercase();
        let mut by_key: HashMap<(usize, &str), (&[String], u64)> = HashMap::new();
        for ((e, r), (w, n, no_predict)) in &self.rows {
            if skip_nopredict && *no_predict {
                continue;
            }
            let k = r.len();
            if *e != lower || k == 0 || k > max_k {
                continue;
            }
            if !r.iter().zip(&segs[..k]).all(|(syl, seg)| seg.bodies().contains(&crate::flypy::strip_tone(syl))) {
                continue;
            }
            let better = |old: &(&[String], u64)| *n > old.1 || (*n == old.1 && r.as_slice() < old.0);
            if by_key.get(&(k, w.as_str())).is_none_or(better) {
                by_key.insert((k, w.as_str()), (r.as_slice(), *n));
            }
        }
        let mut out: Vec<TonelessMixedMatch<'_>> = by_key
            .into_iter()
            .map(|((syl_count, writing), (reading, count))| TonelessMixedMatch {
                syl_count,
                writing,
                han_part: &writing[lower.len()..],
                reading,
                count,
            })
            .collect();
        out.sort_by(|a, b| b.syl_count.cmp(&a.syl_count).then(b.count.cmp(&a.count)).then(a.writing.cmp(b.writing)));
        out
    }

    /// Matches a lowercase Double Pinyin key buffer `raw` against `<english><toneless_syllables>`
    /// rows in `mixed-words.tsv` under `scheme`, ordered by longest consumed key span, then highest count, then writing.
    pub fn match_flypy_raw(&self, scheme: &crate::flypy::ShuangpinScheme, raw: &str) -> Vec<FlypyRawMixedMatch<'_>> {
        if raw.len() < 3 || !raw.bytes().all(|b| b.is_ascii_lowercase() || b == b';') {
            return Vec::new();
        }
        let max_en = 16.min(raw.len().saturating_sub(2));
        let mut by_key: HashMap<(usize, &str), (usize, &str, &[String], u64)> = HashMap::new();
        for en_len in 1..=max_en {
            let en = &raw[..en_len];
            if !en.bytes().all(|b| b.is_ascii_lowercase()) || !self.rows.keys().any(|(e, _)| e == en) {
                continue;
            }
            let rest_segs = crate::flypy::segment_with(scheme, &raw[en_len..]);
            for m in self.match_toneless(en, &rest_segs, false) {
                let key_len = en_len + 2 * m.syl_count;
                let better =
                    |old: &(usize, &str, &[String], u64)| m.count > old.3 || (m.count == old.3 && m.reading < old.2);
                if by_key.get(&(key_len, m.writing)).is_none_or(better) {
                    by_key.insert((key_len, m.writing), (en_len, m.han_part, m.reading, m.count));
                }
            }
        }
        let mut out: Vec<FlypyRawMixedMatch<'_>> = by_key
            .into_iter()
            .map(|((key_len, writing), (en_len, han_part, reading, count))| FlypyRawMixedMatch {
                en_len,
                key_len,
                writing,
                han_part,
                reading,
                count,
            })
            .collect();
        out.sort_by(|a, b| b.key_len.cmp(&a.key_len).then(b.count.cmp(&a.count)).then(a.writing.cmp(b.writing)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flypy::segment;

    #[test]
    fn match_toneless_matches_case_insensitively_and_dedups_tones() {
        let lex_text = "\
ㄓˊ 值 -1.0
ㄅㄥ 繃 -1.0
ㄒㄩˋ 恤 -1.0
ㄕㄨ 書 -1.0
ㄩˇ 語 -1.0
ㄧㄢˊ 言 -1.0
ㄅㄨˊ 不 -1.0
ㄅㄨˋ 不 -1.0
ㄉㄠˋ 到 -1.0
ㄆㄧㄢˋ 片 -1.0
";
        let lex = Lexicon::parse(lex_text).unwrap();
        let tsv = "\
cp\tㄓˊ\tCP值\t52933
ok\tㄅㄥ\tOK繃\t2118
t\tㄒㄩˋ\tT恤\t13891
k\tㄕㄨ\tK書\t2217
c\tㄩˇ ㄧㄢˊ\tC語言\t1859
get\tㄅㄨˊ ㄉㄠˋ\tget不到\t2761
get\tㄅㄨˋ ㄉㄠˋ\tget不到\t2761
a\tㄆㄧㄢˋ\tA片\t1000\tnopredict
";
        let table = MixedTable::parse(tsv, &lex).unwrap();

        let cp = table.match_toneless("cp", &segment("vi"), false);
        assert_eq!(cp.len(), 1);
        assert_eq!((cp[0].syl_count, cp[0].writing, cp[0].han_part), (1, "CP值", "值"));
        assert_eq!(cp[0].reading, &["ㄓˊ".to_string()]);

        let cp_upper = table.match_toneless("CP", &segment("vi"), false);
        assert!(cp_upper == cp);

        let ok = table.match_toneless("OK", &segment("bg"), false);
        assert_eq!((ok[0].syl_count, ok[0].writing, ok[0].han_part), (1, "OK繃", "繃"));

        let t_shirt = table.match_toneless("t", &segment("xu"), false);
        assert_eq!((t_shirt[0].syl_count, t_shirt[0].writing, t_shirt[0].han_part), (1, "T恤", "恤"));

        let k_book = table.match_toneless("K", &segment("uu"), false);
        assert_eq!((k_book[0].syl_count, k_book[0].writing, k_book[0].han_part), (1, "K書", "書"));

        let c_lang = table.match_toneless("c", &segment("vuyj"), false);
        assert!(c_lang.is_empty());
        let c_lang_ok = table.match_toneless("c", &segment("yuyj"), false);
        assert_eq!((c_lang_ok[0].syl_count, c_lang_ok[0].writing, c_lang_ok[0].han_part), (2, "C語言", "語言"));

        let get = table.match_toneless("GET", &segment("budk"), false);
        assert_eq!(get.len(), 1, "two tones with the same writing deduplicate to one entry");
        assert_eq!((get[0].syl_count, get[0].writing, get[0].han_part), (2, "get不到", "不到"));
        assert_eq!(get[0].reading, &["ㄅㄨˊ".to_string(), "ㄉㄠˋ".to_string()]);

        assert!(table.match_toneless("A", &segment("pm"), true).is_empty());
        let apian = table.match_toneless("a", &segment("pm"), false);
        assert_eq!((apian[0].syl_count, apian[0].writing), (1, "A片"));

        assert!(table.match_toneless("cp", &segment("ni"), false).is_empty());
        assert!(table.match_toneless("cp", &segment("v"), false).is_empty());
    }

    #[test]
    fn match_flypy_raw_matches_and_dedups() {
        let lex_text = "\
ㄓˊ 值 -1.0
ㄅㄥ 繃 -1.0
ㄒㄩˋ 恤 -1.0
ㄅㄨˊ 不 -1.0
ㄅㄨˋ 不 -1.0
ㄉㄠˋ 到 -1.0
";
        let lex = Lexicon::parse(lex_text).unwrap();
        let tsv = "\
cp\tㄓˊ\tCP值\t52933
ok\tㄅㄥ\tOK繃\t2118
t\tㄒㄩˋ\tT恤\t13891
get\tㄅㄨˊ ㄉㄠˋ\tget不到\t2761
get\tㄅㄨˋ ㄉㄠˋ\tget不到\t2761
";
        let table = MixedTable::parse(tsv, &lex).unwrap();

        let scheme = crate::flypy::ShuangpinScheme::builtin_microsoft();

        let cpvi = table.match_flypy_raw(&scheme, "cpvi");
        assert_eq!(cpvi.len(), 1);
        assert_eq!((cpvi[0].en_len, cpvi[0].key_len, cpvi[0].writing, cpvi[0].han_part), (2, 4, "CP值", "值"));

        let getbudk = table.match_flypy_raw(&scheme, "getbudk");
        assert_eq!(getbudk.len(), 1);
        assert_eq!(
            (getbudk[0].en_len, getbudk[0].key_len, getbudk[0].writing, getbudk[0].han_part),
            (3, 7, "get不到", "不到")
        );

        let okbg = table.match_flypy_raw(&scheme, "okbg");
        assert_eq!((okbg[0].en_len, okbg[0].key_len, okbg[0].writing, okbg[0].han_part), (2, 4, "OK繃", "繃"));

        let txu = table.match_flypy_raw(&scheme, "txu");
        assert_eq!((txu[0].en_len, txu[0].key_len, txu[0].writing, txu[0].han_part), (1, 3, "T恤", "恤"));

        let cpvi_prefix = table.match_flypy_raw(&scheme, "cpvihfgk");
        assert_eq!(
            (cpvi_prefix[0].en_len, cpvi_prefix[0].key_len, cpvi_prefix[0].writing, cpvi_prefix[0].han_part),
            (2, 4, "CP值", "值")
        );

        assert!(table.match_flypy_raw(&scheme, "").is_empty());
        assert!(table.match_flypy_raw(&scheme, "cp").is_empty());
        assert!(table.match_flypy_raw(&scheme, "CPvi").is_empty());
        assert!(table.match_flypy_raw(&scheme, "cp12").is_empty());
        assert!(table.match_flypy_raw(&scheme, "nihk").is_empty());
    }
}
