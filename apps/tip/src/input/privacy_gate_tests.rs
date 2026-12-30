use super::privacy_gate::*;

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

#[test]
fn input_scope_codes_match_spec_and_split_password_vs_private_only() {
    // Empty scopes -> normal.
    assert_eq!(classify_scopes(&[]), ScopeVerdict::NORMAL);

    // Five password / PIN scopes disable learning AND suppress candidate window.
    for code in [
        IS_PASSWORD_CODE,
        IS_NUMERIC_PASSWORD_CODE,
        IS_NUMERIC_PIN_CODE,
        IS_ALPHANUMERIC_PIN_CODE,
        IS_ALPHANUMERIC_PIN_SET_CODE,
    ] {
        assert_eq!(classify_scopes(&[code]), ScopeVerdict::PASSWORD_OR_PIN, "code {code}");
        assert_eq!(classify_scopes(&[0, 50, code, 43]), ScopeVerdict::PASSWORD_OR_PIN, "mixed code {code}");
    }

    // Five PRIVATE_ONLY scopes (email/login/private) disable learning while ALLOWING candidate window.
    for code in [
        IS_EMAIL_USERNAME_CODE,
        IS_EMAIL_SMTPEMAILADDRESS_CODE,
        IS_LOGINNAME_CODE,
        IS_EMAILNAME_OR_ADDRESS_CODE,
        IS_PRIVATE_CODE,
    ] {
        assert_eq!(classify_scopes(&[code]), ScopeVerdict::PRIVATE_ONLY, "code {code}");
        assert_eq!(classify_scopes(&[0, code, 50]), ScopeVerdict::PRIVATE_ONLY, "mixed private code {code}");
    }

    // Combined PRIVATE_ONLY + PASSWORD_OR_PIN -> both learning off and candidate window suppressed.
    for priv_code in [
        IS_EMAIL_USERNAME_CODE,
        IS_EMAIL_SMTPEMAILADDRESS_CODE,
        IS_LOGINNAME_CODE,
        IS_EMAILNAME_OR_ADDRESS_CODE,
        IS_PRIVATE_CODE,
    ] {
        assert_eq!(classify_scopes(&[priv_code, IS_PASSWORD_CODE]), ScopeVerdict::PASSWORD_OR_PIN);
    }

    // Guard against historical wrong numbers 52 (IS_SEARCH_INCREMENTAL) and 47 (IS_HANJA): must stay NORMAL.
    assert_eq!(classify_scopes(&[52]), ScopeVerdict::NORMAL, "52 is IS_SEARCH_INCREMENTAL, not IS_PRIVATE");
    assert_eq!(classify_scopes(&[47]), ScopeVerdict::NORMAL, "47 is IS_HANJA, not a private/password scope");
    assert_eq!(classify_scopes(&[0, 1, 50, 52, 47, 58]), ScopeVerdict::NORMAL);
}

#[test]
fn all_ten_password_managers_and_unknown_exe_fail_closed() {
    assert_eq!(PASSWORD_MANAGERS.len(), 10);
    for pm in [
        "1password.exe",
        "bitwarden.exe",
        "keepassxc.exe",
        "keepass.exe",
        "enpass.exe",
        "dashlane.exe",
        "lastpass.exe",
        "protonpass.exe",
        "roboform.exe",
        "nordpass.exe",
    ] {
        assert!(is_password_manager(pm), "{pm} must be in password manager blocklist");
        assert!(is_app_blocked(Some(pm)), "{pm} must be blocked");
        let p_lower = w(&format!(r"C:\Program Files\Vendor\{pm}"));
        let p_upper = w(&format!(r"C:\Program Files\Vendor\{}", pm.to_ascii_uppercase()));
        assert!(!process_allows_learning(Some(&p_lower)), "{pm} path blocked");
        assert!(!process_allows_learning(Some(&p_upper)), "{pm} uppercase path blocked");
    }
    assert!(is_app_blocked(None), "unknown exe must fail closed");
    assert!(is_app_blocked(Some("")), "empty exe must fail closed");
    assert!(!is_app_blocked(Some("notepad.exe")));
    assert!(!is_app_blocked(Some("discord.exe")));

    // Unavailable / empty / trailing-slash path -> fail-closed (`false`).
    assert!(!process_allows_learning(None), "missing image path fails closed");
    assert!(!process_allows_learning(Some(&[])), "empty image path fails closed");
    assert!(!process_allows_learning(Some(&w(r"C:\Program Files\"))), "trailing slash fails closed");

    // Normal apps (ASCII and non-ASCII) -> allowed.
    assert!(process_allows_learning(Some(&w(r"C:\Windows\System32\notepad.exe"))));
    assert!(process_allows_learning(Some(&w(r"C:\Apps\筆記本.exe"))));
    assert!(process_allows_learning(Some(&w(r"C:\Apps\not-1password.exe"))));
}

#[test]
fn edit_and_richedit_classes_match_and_truncation_is_rejected() {
    assert_eq!(EDIT_PASSWORD_CLASSES.len(), 9);
    assert_eq!(EDIT_PASSWORD_CLASSES[0], "edit");

    for cls in [
        "Edit",
        "EDIT",
        "edit",
        "RichEdit",
        "RICHEDIT",
        "RichEdit20A",
        "richedit20a",
        "RichEdit20W",
        "RICHEDIT20W",
        "RichEdit50A",
        "RICHEDIT50A",
        "RichEdit50W",
        "RICHEDIT50W",
        "RichEdit60W",
        "RICHEDIT60W",
        "RichEditD2D",
        "richeditd2d",
        "RichEditD2DPT",
        "RICHEDITD2DPT",
    ] {
        let utf16 = w(cls);
        assert!(is_edit_class_utf16(&utf16), "{cls} must match Edit/RichEdit password classes");
        let mut buf = [0u16; CLASS_NAME_BUF_LEN];
        buf[..utf16.len()].copy_from_slice(&utf16);
        assert!(
            class_name_from_buf(&buf, utf16.len() as i32).is_some_and(is_edit_class_utf16),
            "{cls} in 64-unit buffer must match"
        );
    }

    for other in [
        "",
        "Button",
        "Edit2",
        "MyEdit",
        "RichEdit30W",
        "RichEdit70W",
        "RichEditD2DPT2",
        "Chrome_WidgetWin_1",
        "Static",
        "\u{FF25}dit",
        "記事本",
    ] {
        let utf16 = w(other);
        assert!(!is_edit_class_utf16(&utf16), "{other} must NOT match Edit/RichEdit");
    }

    // Reject zero/negative length, truncated returns (n >= buf.len() - 1), and undersized buffers.
    let mut buf64 = [0u16; CLASS_NAME_BUF_LEN];
    let edit_w = w("Edit");
    buf64[..edit_w.len()].copy_from_slice(&edit_w);
    assert!(class_name_from_buf(&buf64, 0).is_none(), "n == 0 must be rejected");
    assert!(class_name_from_buf(&buf64, -1).is_none(), "negative n must be rejected");
    assert!(
        class_name_from_buf(&buf64, (CLASS_NAME_BUF_LEN - 1) as i32).is_none(),
        "truncated n == buf.len() - 1 (63) must be rejected"
    );
    assert!(class_name_from_buf(&buf64, CLASS_NAME_BUF_LEN as i32).is_none(), "n == buf.len() (64) must be rejected");

    let trunc63 = vec![u16::from(b'a'); CLASS_NAME_BUF_LEN - 1];
    let trunc64 = vec![u16::from(b'a'); CLASS_NAME_BUF_LEN];
    assert!(!is_edit_class_utf16(&trunc63), "truncated len=63 must be rejected");
    assert!(!is_edit_class_utf16(&trunc64), "overlong len=64 must be rejected");

    // Simulate a class name like "Edit2" truncated into a 5-unit buffer (n == 4 == buf.len() - 1).
    let mut small_buf = [0u16; 5];
    small_buf[..4].copy_from_slice(&edit_w);
    assert!(
        class_name_from_buf(&small_buf, 4).is_none(),
        "truncated buffer hitting n == buf.len() - 1 must be rejected even if prefix equals Edit"
    );
    assert!(class_name_from_buf(&[0u16; 1], 1).is_none(), "buffer shorter than 2 units must be rejected");

    // Simulate "RichEditD2DPT2" truncated into a 14-unit buffer (n == 13 == buf.len() - 1).
    let rich_w = w("RichEditD2DPT");
    let mut rich_trunc_buf = [0u16; 14];
    rich_trunc_buf[..13].copy_from_slice(&rich_w);
    assert!(
        class_name_from_buf(&rich_trunc_buf, 13).is_none(),
        "truncated RichEditD2DPT2 hitting n == buf.len() - 1 must be rejected"
    );
}

#[test]
fn classify_edit_kind_matrix_covers_edit_and_richedit_password_and_other() {
    const WS_CHILD_VISIBLE: u32 = 0x5000_0000;
    const STYLE_PW_ONLY: u32 = ES_PASSWORD_STYLE;
    const STYLE_CHILD_PW: u32 = WS_CHILD_VISIBLE | ES_PASSWORD_STYLE;

    // Edit and all 8 RichEdit classes (mixed/lower/upper case): `Password` exactly with ES_PASSWORD.
    for cls in [
        "Edit",
        "EDIT",
        "edit",
        "RichEdit",
        "RICHEDIT",
        "richedit",
        "RichEdit20A",
        "richedit20a",
        "RichEdit20W",
        "RICHEDIT20W",
        "RichEdit50A",
        "richedit50a",
        "RichEdit50W",
        "RICHEDIT50W",
        "RichEdit60W",
        "richedit60w",
        "RichEditD2D",
        "RICHEDITD2D",
        "RichEditD2DPT",
        "richeditd2dpt",
        "RICHEDITD2DPT",
    ] {
        let utf16 = w(cls);
        for (style, kind) in [
            (0, HwndEditKind::Other),
            (WS_CHILD_VISIBLE, HwndEditKind::Other),
            (STYLE_PW_ONLY, HwndEditKind::Password),
            (STYLE_CHILD_PW, HwndEditKind::Password),
        ] {
            assert_eq!(classify_edit_kind(&utf16, style), kind, "{cls} with style 0x{style:08x}");
        }
    }

    // Non-Edit classes, empty, and non-ASCII: always Other regardless of style bits (0x0020 is class-specific).
    for cls in [
        "",
        "Edit2",
        "RichEdit30W",
        "RichEditD2DPT2",
        "Chrome_WidgetWin_1",
        "NotepadTextBox",
        "Static",
        "\u{FF25}dit",
        "\u{FF32}ichEditD2DPT",
        "記事本",
        "RichEdit\u{00E9}",
    ] {
        let utf16 = w(cls);
        for style in [0, WS_CHILD_VISIBLE, STYLE_PW_ONLY, STYLE_CHILD_PW] {
            assert_eq!(
                classify_edit_kind(&utf16, style),
                HwndEditKind::Other,
                "non-edit class {cls:?} with style 0x{style:08x} must always be Other"
            );
        }
    }

    // Non-ASCII UTF-16 code points in 0x80..=0xFF range -> Other.
    let latin1: [u16; 2] = [0x00C3, 0x00A9];
    assert_eq!(classify_edit_kind(&latin1, WS_CHILD_VISIBLE), HwndEditKind::Other);
    assert_eq!(classify_edit_kind(&latin1, STYLE_CHILD_PW), HwndEditKind::Other);

    // Truncated buffer results: len >= 63 (= CLASS_NAME_BUF_LEN - 1) -> Other.
    let trunc63 = vec![u16::from(b'a'); CLASS_NAME_BUF_LEN - 1];
    let trunc64 = vec![u16::from(b'a'); CLASS_NAME_BUF_LEN];
    for buf in [&trunc63, &trunc64] {
        assert_eq!(classify_edit_kind(buf, WS_CHILD_VISIBLE), HwndEditKind::Other);
        assert_eq!(classify_edit_kind(buf, STYLE_CHILD_PW), HwndEditKind::Other);
    }
}

#[test]
fn private_fields_block_spacing_and_only_password_fields_block_hints() {
    for (verdict, spacing, hint) in [
        (ScopeVerdict::NORMAL, false, false),
        (ScopeVerdict::PRIVATE_ONLY, true, false),
        (ScopeVerdict::PASSWORD_OR_PIN, true, true),
    ] {
        assert_eq!((verdict.blocks_cjk_spacing(), verdict.blocks_hint()), (spacing, hint), "{verdict:?}");
    }
}
