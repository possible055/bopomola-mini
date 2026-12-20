use crate::shuangpin_store::{source_basename, validate_source_path, PATH_MAX_UNITS};

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

#[test]
fn source_path_shape_follows_sec03() {
    for ok in [r"C:\a.json", r"d:\x\y\微軟雙拼.yaml", r"Z:\a b\c.d.ini", r"C:\x\nul2.json", r"C:\x\console.json"] {
        assert!(validate_source_path(&w(ok)), "{ok}");
    }
    for bad in [
        "",
        "C:",
        r"C:\",
        r"\\server\share\a.json",
        r"\\.\pipe\x",
        r"\\?\C:\a.json",
        r"C:\a.json:stream",
        r"C:a.json",
        r"C:/a.json",
        r"C:\a/b.json",
        r"C:\a\",
        r"C:\a\\b.json",
        r"C:\.\a.json",
        r"C:\x\..\a.json",
        r"C:\tmp\NUL",
        r"C:\tmp\nul.json",
        r"C:\tmp\NUL .txt",
        r"C:\tmp\Com1.txt",
        r"C:\tmp\LPT9",
        r"C:\tmp\COM¹",
        r"C:\tmp\CONIN$",
        r"C:\con\a.json",
        r"C:\tmp\a.json.",
        r"C:\tmp\a.json ",
        "1:\\a.json",
    ] {
        assert!(!validate_source_path(&w(bad)), "{bad:?}");
    }
    let mut with_nul = w(r"C:\a.json");
    with_nul.insert(4, 0);
    assert!(!validate_source_path(&with_nul), "embedded NUL");
    let long: Vec<u16> = w(r"C:\").into_iter().chain(std::iter::repeat_n(u16::from(b'a'), PATH_MAX_UNITS)).collect();
    assert!(!validate_source_path(&long), "too long");
}

#[test]
fn basename_is_strict_and_sanitized() {
    assert_eq!(source_basename(&w(r"C:\x\微軟雙拼.json")).as_deref(), Some("微軟雙拼.json"));
    assert_eq!(source_basename(&w("C:\\x\\a\u{202E}b.json")).as_deref(), Some("ab.json"));
    let mut lone = w(r"C:\x\a");
    lone.push(0xD800);
    assert_eq!(source_basename(&lone), None, "an unpaired surrogate gives no name");
}
