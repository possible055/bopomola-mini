use bopomola_protocol::{ClientConfig, Out};

/// Host process executable basenames covered by `BrowserFirstSyllable` (WIN-W2 §1.3, case-insensitive).
pub const BROWSER_EXES: [&str; 8] =
    ["chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe", "opera.exe", "arc.exe", "firefox.exe", "zen.exe"];

/// Case-insensitive match of a host process executable basename against the 8 supported browsers.
pub fn is_browser_exe(basename: &str) -> bool {
    BROWSER_EXES.iter().any(|b| basename.eq_ignore_ascii_case(b))
}

/// `docs/spec/prediction.md` §9.2: at most one syllable in `preedit`, where consecutive Zhuyin symbols (`U+3105..=U+3129`)
/// and tones (`ˊ U+02CA`, `ˇ U+02C7`, `ˋ U+02CB`, `˙ U+02D9`) count as one unit and any other scalar counts as one.
/// When `unfinished` names a valid non-empty UTF-16 range inside `preedit` that does not split a surrogate pair,
/// that entire span counts as one non-Zhuyin unit (mirroring macOS `Shell.singleSyllable` so raw-key preedit like
/// `"su"` counts as one syllable). Any unpaired UTF-16 surrogate in `preedit` returns `false`.
pub fn single_syllable(preedit: &[u16], unfinished: Option<(u32, u32)>) -> bool {
    let is_high = |u: u16| (0xD800..=0xDBFF).contains(&u);
    let is_low = |u: u16| (0xDC00..=0xDFFF).contains(&u);

    let span = unfinished.and_then(|(s, l)| {
        if l == 0 {
            return None;
        }
        let start = usize::try_from(s).ok()?;
        let len = usize::try_from(l).ok()?;
        let end = start.checked_add(len)?;
        if end > preedit.len() {
            return None;
        }
        if start > 0 && is_high(preedit[start - 1]) && is_low(preedit[start]) {
            return None;
        }
        if end < preedit.len() && is_high(preedit[end - 1]) && is_low(preedit[end]) {
            return None;
        }
        Some((start, end))
    });

    fn scan(slice: &[u16], count: &mut u32, in_zhuyin: &mut bool) -> bool {
        for r in char::decode_utf16(slice.iter().copied()) {
            let Ok(ch) = r else { return false };
            let u = ch as u32;
            let zhuyin = matches!(u, 0x3105..=0x3129 | 0x02CA | 0x02C7 | 0x02CB | 0x02D9);
            if !zhuyin || !*in_zhuyin {
                *count += 1;
                if *count > 1 {
                    return false;
                }
            }
            *in_zhuyin = zhuyin;
        }
        true
    }

    let mut count = 0u32;
    let mut in_zhuyin = false;
    if let Some((start, end)) = span {
        if !scan(&preedit[..start], &mut count, &mut in_zhuyin) {
            return false;
        }
        if !char::decode_utf16(preedit[start..end].iter().copied()).all(|r| r.is_ok()) {
            return false;
        }
        count += 1;
        if count > 1 {
            return false;
        }
        in_zhuyin = false;
        scan(&preedit[end..], &mut count, &mut in_zhuyin)
    } else {
        scan(preedit, &mut count, &mut in_zhuyin)
    }
}

/// Whether `BrowserFirstSyllable` hides a passive prediction row for this `Out` / `Snapshot` (WIN-W2 §1.3, WIN-RAW-PREEDIT).
pub fn hides_first_syllable_row(cfg: &ClientConfig, out: &Out, is_browser: bool) -> bool {
    let unfinished =
        (out.unfinished_span_utf16_len > 0).then_some((out.unfinished_span_utf16_start, out.unfinished_span_utf16_len));
    !matches!(cfg.layout, 2 | 3)
        && cfg.browser_first_syllable
        && !cfg.abbreviation
        && out.candidate_selected == -1
        && !out.candidates.is_empty()
        && out.english_run_utf16_len == 0
        && is_browser
        && single_syllable(&out.preedit, unfinished)
}

#[cfg(test)]
mod tests {
    use crate::poll::{hides_first_syllable_row, is_browser_exe, single_syllable};
    use bopomola_protocol::{ClientConfig, Out};

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn out(preedit: &str, pending: bool) -> Out {
        let preedit = w(preedit);
        Out {
            config_gen: 1,
            ran: true,
            core_error: false,
            took_over: false,
            handled: true,
            pending,
            pred_pending: false,
            commit: vec![],
            cursor_utf16: preedit.len() as u32,
            preedit,
            candidate_selected: -1,
            candidate_first: 0,
            candidate_total: 0,
            candidate_vertical: 0,
            candidate_columns: 0,
            candidate_letters: false,
            full_width: false,
            english_run_utf16_start: 0,
            english_run_utf16_len: 0,
            active_span_utf16_start: 0,
            active_span_utf16_len: 0,
            unfinished_span_utf16_start: 0,
            unfinished_span_utf16_len: 0,
            candidates: vec![],
        }
    }

    #[test]
    fn browser_first_syllable_rules_cover_all_gates() {
        for exe in [
            "chrome.exe",
            "Chrome.EXE",
            "msedge.exe",
            "BRAVE.EXE",
            "vivaldi.exe",
            "opera.exe",
            "arc.exe",
            "firefox.exe",
            "zen.exe",
        ] {
            assert!(is_browser_exe(exe), "{exe} is a supported browser");
        }
        assert!(!is_browser_exe("notepad.exe") && !is_browser_exe("explorer.exe") && !is_browser_exe("electron.exe"));

        assert!(single_syllable(&w(""), None));
        assert!(single_syllable(&w("ㄘㄜ"), None));
        assert!(single_syllable(&w("ㄘㄜˋ"), None));
        assert!(single_syllable(&w("測"), None));
        assert!(single_syllable(&w("1"), None));
        assert!(!single_syllable(&w("測ㄕ"), None));
        assert!(!single_syllable(&w("ㄘ測"), None));
        assert!(!single_syllable(&w("你我"), None));

        assert!(!single_syllable(&w("su"), None));
        assert!(single_syllable(&w("su"), Some((0, 2))));
        assert!(single_syllable(&w("eke"), Some((0, 3))));
        assert!(!single_syllable(&w("你su"), Some((1, 2))));
        assert!(!single_syllable(&w("ㄅsu"), Some((1, 2))));
        assert!(!single_syllable(&w("suㄅ"), Some((0, 2))));
        assert!(!single_syllable(&w("su"), Some((u32::MAX, 1))));
        assert!(!single_syllable(&w("su"), Some((0, u32::MAX))));
        assert!(!single_syllable(&w("su"), Some((1, 2))));
        let emoji = w("😀");
        assert_eq!(emoji.len(), 2);
        assert!(single_syllable(&emoji, None));
        assert!(single_syllable(&emoji, Some((0, 1))));
        assert!(single_syllable(&emoji, Some((0, 2))));
        assert!(!single_syllable(&[0xD800], Some((0, 1))));
        assert!(!single_syllable(&[0xD800, b's' as u16], Some((1, 1))));

        let mut cfg = ClientConfig { browser_first_syllable: true, abbreviation: false, ..ClientConfig::default() };
        let passive_first =
            Out { candidates: vec![w("測試")], candidate_total: 1, candidate_vertical: 2, ..out("ㄘㄜ", false) };
        assert!(hides_first_syllable_row(&cfg, &passive_first, true));
        assert!(!hides_first_syllable_row(&cfg, &passive_first, false));
        cfg.browser_first_syllable = false;
        assert!(!hides_first_syllable_row(&cfg, &passive_first, true));
        cfg.browser_first_syllable = true;
        cfg.abbreviation = true;
        assert!(!hides_first_syllable_row(&cfg, &passive_first, true));
        cfg.abbreviation = false;
        let entered = Out { candidate_selected: 0, ..passive_first.clone() };
        assert!(!hides_first_syllable_row(&cfg, &entered, true));
        let eng_run = Out { english_run_utf16_len: 1, ..passive_first.clone() };
        assert!(!hides_first_syllable_row(&cfg, &eng_run, true));
        cfg.layout = 2;
        assert!(!hides_first_syllable_row(&cfg, &passive_first, true));
        cfg.layout = 3;
        assert!(!hides_first_syllable_row(&cfg, &passive_first, true));
        cfg.layout = 0;
        let second_syl = Out { cursor_utf16: 2, ..out("測ㄕ", false) };
        let second_syl = Out { candidates: vec![w("測試")], candidate_total: 1, candidate_vertical: 2, ..second_syl };
        assert!(!hides_first_syllable_row(&cfg, &second_syl, true));
        let raw_first = Out {
            candidates: vec![w("你好")],
            candidate_total: 1,
            candidate_vertical: 2,
            unfinished_span_utf16_start: 0,
            unfinished_span_utf16_len: 2,
            ..out("su", false)
        };
        assert!(hides_first_syllable_row(&cfg, &raw_first, true));
        let raw_second = Out {
            candidates: vec![w("你好")],
            candidate_total: 1,
            candidate_vertical: 2,
            unfinished_span_utf16_start: 1,
            unfinished_span_utf16_len: 2,
            ..out("你su", false)
        };
        assert!(!hides_first_syllable_row(&cfg, &raw_second, true));
    }
}
