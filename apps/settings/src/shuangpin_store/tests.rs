use super::imp::{create, import_in, installed_bytes_in, read_bounded, reset_in, store_in};
use super::{
    source_basename, validate_source_path, ImportError, CUSTOM_FILE_NAME, MAX_BYTES, PATH_MAX_UNITS,
    RESET_FILES_REMOVED, RESET_REGISTRY_WRITTEN, TMP_FILE_NAME,
};
use bopomola_config::registry as reg;
use bopomola_config::RegistryStore;
use bopomola_winutil::fs::{self, OwnedSd};
use bopomola_winutil::token;
use std::path::PathBuf;
use std::process::Command;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{LocalFree, ERROR_SUCCESS, GENERIC_READ, HLOCAL};
use windows::Win32::Security::Authorization::{
    ConvertSecurityDescriptorToStringSecurityDescriptorW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
    GetSecurityInfo, SDDL_REVISION_1, SE_FILE_OBJECT,
};
use windows::Win32::Security::{
    DACL_SECURITY_INFORMATION, LABEL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES,
};
use windows::Win32::Storage::FileSystem::{
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, READ_CONTROL,
    WRITE_DAC,
};
use windows::Win32::System::Registry::{
    RegCreateKeyExW, RegDeleteTreeW, HKEY, KEY_READ, KEY_WRITE, REG_OPTION_VOLATILE,
};

/// SHUANGPIN-SCHEME-2 test data: one custom mapping in the four supported formats. `q` is the initial ㄅ, so `q;` reads ㄅㄧㄥ (並) where both
/// built-in schemes read ㄑㄧㄥ. The Shanjie JSON is `core/tests/c/abi_smoke.c` (`run_shuangpin_scheme`); the other three are the Microsoft
/// fixtures of `core/tests/engine_flypy.rs` with the `b` and `q` initial keys swapped.
mod fixtures {
    pub(super) const SHANJIE_JSON: &str = r#"{"format":"shanjie.shuangpin.v1","initials":{"n":"ㄋ","h":"ㄏ","q":"ㄅ"},"zero_starts":["o"],"pairs":{"ni":["ㄋㄧ"],"hk":["ㄏㄠ"],"q;":["ㄅㄧㄥ"]}}"#;
    pub(super) const VCHEWING_JSON: &str = r#"{"rawID":"qb_sp","rawTitle":"QB","initials":{"zh":"v","ch":"i","sh":"u","b":"q","p":"p","m":"m","f":"f","d":"d","t":"t","n":"n","l":"l","g":"g","k":"k","h":"h","j":"j","q":"b","x":"x","r":"r","z":"z","c":"c","s":"s","y":"y","w":"w"},"finals":{"a":"a","o":"o","uo":"o","e":"e","i":"i","u":"u","iu":"q","ia":"w","ua":"w","er":"r","uan":"r","ue":"t","uai":"y","v":"y","un":"p","ong":"s","iong":"s","iang":"d","uang":"d","en":"f","eng":"g","ang":"h","an":"j","ao":"k","ai":"l","ing":";","ei":"z","ie":"x","iao":"c","ui":"v","ve":"v","ou":"b","in":"n","ian":"m"},"nullOnset":{"fixedKey":"o"},"aliases":{"nt":"nve","lt":"lve","jv":"jue","bv":"que","xv":"xue","yv":"yue","jy":"ju","by":"qu","xy":"xu","yy":"yu"}}"#;
    pub(super) const FCITX5_INI: &str = "[方案]\n方案名称=q-b\n[零声母标识]\n=o\n[声母]\nb=Q\nq=B\nzh=V\nch=I\nsh=U\n[韵母]\niu=Q\nia=W\nua=w\nuan=R\nue=t\nuai=Y\nv=y\nun=P\nong=s\niong=S\niang=d\nuang=D\nen=f\neng=g\nang=h\nan=j\nao=k\nai=l\ning=;\nei=z\nie=x\niao=c\nui=v\nve=V\nou=b\nin=n\nian=m\nuo=o\n[音节]\ner=OR\nnve=nv,nt\nlve=lv,lt\njue=jt,jv\nque=bt,bv\nxue=xt,xv\nyue=yt,yv\nju=ju,jy\nqu=bu,by\nxu=xu,xy\nyu=yu,yy\n";
    pub(super) const RIME_YAML: &str = "---\nschema:\n  schema_id: double_pinyin_qb\n  name: Microsoft Double Pinyin\n  description: |\n    Block scalar text that mentions speller: and &anchor safely.\n    speller:\n      __include: fake_inside_block\n\npunctuator:\n  import_preset: default\n  half_shape:\n    '*': '＊'\n    '!': '！'\n\nspeller:\n  alphabet: zyxwvutsrqponmlkjihgfedcba;\n  delimiter: \" '\"\n  algebra:\n    - xform/^b/Q/\n    - xform/^q/B/\n    - 'erase/^xx$/'\n    - \"derive/^([jqxy])u$/$1v/\"\n    - xform/^([aoe].*)$/O$1/\n    - xform/iu$/Q/\n    - xform/[iu]a$/W/\n    - xform/er$|[uv]an$/R/\n    - xform/[uv]e$/T/\n    - xform/v$|uai$/Y/\n    - xform/^sh/U/\n    - xform/^ch/I/\n    - xform/^zh/V/\n    - xform/uo$/O/\n    - xform/[uv]n$/P/\n    - xform/i?ong$/S/\n    - xform/[iu]ang$/D/\n    - xform/(.)en$/$1F/\n    - xform/(.)eng$/$1G/\n    - xform/(.)ang$/$1H/\n    - xform/ian$/M/\n    - xform/(.)an$/$1J/\n    - xform/(.)ao$/$1K/\n    - xform/(.)ai$/$1L/\n    - xform/(.)ei$/$1Z/\n    - xform/ie$/X/\n    - xform/ui$/V/\n    - derive/T$/V/\n    - xform/(.)ou$/$1B/\n    - xform/in$/N/\n    - 'xform/ing$/;/'\n    - abbrev/^([a-z]).+$/$1/\n    - xlit/QWRTYUIOPSDFGHJKLZXCVBNM/qwrtyuiopsdfghjklzxcvbnm/\n";

    pub(super) fn four_formats() -> [(&'static str, &'static str); 4] {
        [
            ("shanjie.json", SHANJIE_JSON),
            ("vchewing.json", VCHEWING_JSON),
            ("fcitx5.ini", FCITX5_INI),
            ("double_pinyin_qb.schema.yaml", RIME_YAML),
        ]
    }
}

use fixtures::{four_formats, SHANJIE_JSON};

struct Fixture {
    base: PathBuf,
    reg_rel: String,
    hkcu: reg::RegKey,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let pid = std::process::id();
        let base = std::env::temp_dir().join(format!("shanjie-settings-sp-{tag}-{pid}"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("src")).expect("create temp base");
        let reg_rel = format!(r"Software\shanjie-settings-sp-{tag}-{pid}");
        let hkcu = reg::open_hkcu(KEY_READ | KEY_WRITE).expect("RegOpenCurrentUser");
        let w: Vec<u16> = reg_rel.encode_utf16().chain([0]).collect();
        let mut h = HKEY::default();
        // SAFETY: volatile test key under the current user's HKCU, deleted on drop.
        let rc = unsafe {
            RegCreateKeyExW(
                hkcu.0,
                PCWSTR(w.as_ptr()),
                None,
                PCWSTR::null(),
                REG_OPTION_VOLATILE,
                KEY_WRITE,
                None,
                &mut h,
                None,
            )
        };
        assert_eq!(rc, ERROR_SUCCESS);
        drop(reg::RegKey(h));
        Self { base, reg_rel, hkcu }
    }

    fn src(&self, name: &str, bytes: &[u8]) -> Vec<u16> {
        let p = self.base.join("src").join(name);
        std::fs::write(&p, bytes).expect("write source");
        p.as_os_str().to_string_lossy().encode_utf16().collect()
    }

    fn import(&self, path: &[u16]) -> Result<Option<String>, ImportError> {
        import_in(path, &self.base, "ShanjieSp", self.hkcu.0, &self.reg_rel)
    }

    fn dat(&self) -> PathBuf {
        self.base.join("ShanjieSp").join(CUSTOM_FILE_NAME)
    }

    fn reg_settings(&self) -> bopomola_config::Settings {
        reg::read_settings_under(self.hkcu.0, &self.reg_rel)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let w: Vec<u16> = self.reg_rel.encode_utf16().chain([0]).collect();
        // SAFETY: deletes only this fixture's volatile key.
        unsafe {
            let _ = RegDeleteTreeW(self.hkcu.0, PCWSTR(w.as_ptr()));
        }
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

/// R3 item 2 / 收尾審查 item 1: right after a successful import the file opens with the host reader's flags (no sharing violation from
/// a still-open `h_tmp`) and holds the imported bytes; the registry carries scheme 2, a bumped generation and the sanitized name.
#[test]
fn import_closes_tmp_handle_then_host_flags_read_the_same_bytes() {
    let f = Fixture::new("readback");
    let src = f.src("微軟\u{202E}雙拼.json", SHANJIE_JSON.as_bytes());
    assert_eq!(f.import(&src).expect("import").as_deref(), Some("微軟雙拼.json"));
    let w = fs::wide_nul(f.dat()).unwrap();
    let h = create(
        &w,
        GENERIC_READ.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    .expect("host flags open the file");
    assert_eq!(read_bounded(h.0).expect("read"), SHANJIE_JSON.as_bytes(), "byte-for-byte the imported file");
    drop(h);
    let s = f.reg_settings();
    assert_eq!((s.shuangpin_scheme, s.shuangpin_custom_gen), (2, 1));
    assert_eq!(RegistryStore::new(&f.reg_rel).read_custom_shuangpin_name().as_deref(), Some("微軟雙拼.json"));
    assert!(!f.base.join("ShanjieSp").join(TMP_FILE_NAME).exists(), "no .tmp left");

    // While a host-style read handle stays open, a second import still replaces the file (POSIX rename) and bumps the generation.
    let reader = create(
        &w,
        GENERIC_READ.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    .expect("reader");
    assert!(f.import(&src).is_ok(), "replace succeeds while the host holds a read handle");
    drop(reader);
    assert_eq!(f.reg_settings().shuangpin_custom_gen, 2);
    assert_eq!(installed_bytes_in(&f.base, "ShanjieSp").as_deref(), Some(SHANJIE_JSON.as_bytes()));
}

/// SEC-01 / SEC-05: the stored file carries the protected DACL and the Medium label `S:(ML;;NRNW;;;ME)`.
#[test]
fn stored_file_has_protected_dacl_and_medium_label() {
    let f = Fixture::new("label");
    let src = f.src("a.json", SHANJIE_JSON.as_bytes());
    f.import(&src).expect("import");
    let w = fs::wide_nul(f.dat()).unwrap();
    let h = create(
        &w,
        READ_CONTROL.0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT,
        None,
    )
    .expect("open");
    let mut sd = PSECURITY_DESCRIPTOR::default();
    // SAFETY: valid handle with READ_CONTROL; the descriptor is freed below.
    let rc = unsafe {
        GetSecurityInfo(
            h.0,
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | LABEL_SECURITY_INFORMATION,
            None,
            None,
            None,
            None,
            Some(&mut sd),
        )
    };
    assert_eq!(rc, ERROR_SUCCESS);
    let mut text = windows::core::PWSTR::null();
    // SAFETY: live descriptor; the string is freed below.
    unsafe {
        ConvertSecurityDescriptorToStringSecurityDescriptorW(
            sd,
            SDDL_REVISION_1,
            DACL_SECURITY_INFORMATION | LABEL_SECURITY_INFORMATION,
            &mut text,
            None,
        )
    }
    .expect("to SDDL");
    // SAFETY: NUL-terminated string from the call above.
    let sddl = unsafe { text.to_string() }.unwrap();
    // SAFETY: both allocated by the calls above.
    unsafe {
        let _ = LocalFree(Some(HLOCAL(text.0.cast())));
        let _ = LocalFree(Some(HLOCAL(sd.0)));
    }
    let facts = token::process_facts().unwrap();
    let user = token::sid_string(&facts.user).unwrap();
    // core's FFI installs a silent process-wide panic hook on first use (core/src/ffi.rs), so a failed assert here prints
    // nothing once another test in this binary has called core; print the descriptor up front.
    eprintln!("stored .dat SDDL: {sddl} (user {user})");
    assert!(sddl.contains("D:P"), "protected DACL: {sddl}");
    // The SDDL writer prints well-known SIDs as their alias: the built-in Administrator (RID 500, the CI runner's account)
    // comes back as `LA` (measured in the release MSI job: `D:P(A;;FA;;;LA)(A;;FA;;;SY)S:(ML;;NWNR;;;ME)`).
    let user_tok = if user.ends_with("-500") { "LA".to_string() } else { user.clone() };
    assert!(
        sddl.contains(&format!("(A;;FA;;;{user_tok})")) && sddl.contains("(A;;FA;;;SY)"),
        "user {user} and SYSTEM only: {sddl}"
    );
    // ConvertSecurityDescriptorToStringSecurityDescriptorW prints the label mask in bit order (NW = 0x1, NR = 0x2), so the
    // `NRNW` written in LABEL_SDDL reads back as `NWNR` (measured on Windows 11 ARM64: `S:(ML;;NRNW;;;ME)` round-trips to
    // `S:(ML;;NWNR;;;ME)`).
    assert!(sddl.contains("ML;;NWNR;;;ME"), "Medium mandatory label: {sddl}");
}

/// The four formats import; empty, oversize and malformed files are refused and leave the stored scheme as it was.
#[test]
fn four_formats_import_and_bad_files_never_touch_the_stored_scheme() {
    let f = Fixture::new("formats");
    for (name, text) in four_formats() {
        let src = f.src(name, text.as_bytes());
        assert!(f.import(&src).is_ok(), "{name} imports");
        assert_eq!(installed_bytes_in(&f.base, "ShanjieSp").as_deref(), Some(text.as_bytes()), "{name} stored");
    }
    let gen = f.reg_settings().shuangpin_custom_gen;
    let before = std::fs::read(f.dat()).unwrap();
    for (name, bytes, want) in [
        ("empty.json", Vec::new(), ImportError::Size),
        ("big.json", vec![b' '; MAX_BYTES + 1], ImportError::Size),
        ("bad.json", br#"{"format":"shanjie.shuangpin.v1","unknown":1}"#.to_vec(), ImportError::Invalid),
    ] {
        let src = f.src(name, &bytes);
        assert_eq!(f.import(&src), Err(want), "{name}");
    }
    assert_eq!(std::fs::read(f.dat()).unwrap(), before, "refused files leave the stored scheme");
    assert_eq!(f.reg_settings().shuangpin_custom_gen, gen, "and the generation");
}

/// SEC-03: UNC, NT device, `\\?\`, ADS, `..`, DOS device and directory sources are refused; so is a symlink source.
#[test]
fn bad_sources_are_refused() {
    let f = Fixture::new("paths");
    for bad in [
        r"\\server\share\a.json",
        r"\\.\pipe\x",
        r"\\?\C:\a.json",
        r"C:\a.json:stream",
        r"C:\tmp\..\a.json",
        r"C:\tmp\NUL",
        r"C:\tmp\nul.json",
        r"C:\tmp\COM1.txt",
        r"C:\a/b.json",
    ] {
        let w: Vec<u16> = bad.encode_utf16().collect();
        assert_eq!(f.import(&w), Err(ImportError::BadPath), "{bad}");
    }
    let dir: Vec<u16> = f.base.join("src").as_os_str().to_string_lossy().encode_utf16().collect();
    assert!(f.import(&dir).is_err(), "a directory is refused");

    let target = f.src("real.json", SHANJIE_JSON.as_bytes());
    let link = f.base.join("src").join("link.json");
    match std::os::windows::fs::symlink_file(String::from_utf16_lossy(&target), &link) {
        Ok(()) => {
            let w: Vec<u16> = link.as_os_str().to_string_lossy().encode_utf16().collect();
            assert_eq!(f.import(&w), Err(ImportError::BadPath), "a symlink source is refused");
        }
        Err(_) => eprintln!("NOTE: symlink source case not run (this account cannot create symlinks)"),
    }
}

/// SEC-01 / SEC-05: a Layer 2 junction or a hard-linked / symlinked `.dat` is refused on import, read and reset.
#[test]
fn destination_links_and_junctions_are_refused() {
    let f = Fixture::new("dest");
    let src = f.src("a.json", SHANJIE_JSON.as_bytes());
    // Layer 2 junction.
    let target = f.base.join("junction-target");
    std::fs::create_dir_all(&target).unwrap();
    let junc = f.base.join("ShanjieJunc");
    let st = Command::new("cmd")
        .args(["/C", "mklink", "/J", &junc.to_string_lossy(), &target.to_string_lossy()])
        .status()
        .expect("mklink /J");
    assert!(st.success());
    assert_eq!(
        store_in(&f.base, "ShanjieJunc", SHANJIE_JSON.as_bytes()),
        Err(ImportError::Store),
        "junction Layer 2 refused"
    );
    assert!(
        !target.join(CUSTOM_FILE_NAME).exists() && !target.join(TMP_FILE_NAME).exists(),
        "nothing written through the junction"
    );
    let _ = std::fs::remove_dir(&junc);

    // Hard-linked `.dat` (nNumberOfLinks == 2): import, read and reset all refuse it.
    f.import(&src).expect("first import");
    let other = f.base.join("elsewhere.dat");
    std::fs::hard_link(f.dat(), &other).unwrap();
    assert_eq!(f.import(&src), Err(ImportError::Store), "a hard-linked .dat is not replaced");
    assert!(installed_bytes_in(&f.base, "ShanjieSp").is_none(), "a hard-linked .dat does not count as installed");
    assert_eq!(
        reset_in(&f.base, "ShanjieSp", f.hkcu.0, &f.reg_rel),
        RESET_REGISTRY_WRITTEN,
        "reset refuses to delete a hard-linked .dat"
    );
    assert!(f.dat().exists() && other.exists());
    assert_eq!(f.reg_settings().shuangpin_scheme, 0, "the registry still goes back to Microsoft");
    std::fs::remove_file(&other).unwrap();

    // Symlinked `.dat`.
    std::fs::remove_file(f.dat()).unwrap();
    match std::os::windows::fs::symlink_file(&other, f.dat()) {
        Ok(()) => {
            assert!(installed_bytes_in(&f.base, "ShanjieSp").is_none(), "a symlinked .dat is not read");
            assert_eq!(f.import(&src), Err(ImportError::Store), "a symlinked .dat is not replaced");
            let _ = std::fs::remove_file(f.dat());
        }
        Err(_) => eprintln!("NOTE: symlinked .dat case not run (this account cannot create symlinks)"),
    }
}

/// Reset deletes `.dat` and `.tmp`, treats absence as success, and writes the Microsoft default. The generation is kept, so the
/// next import is a generation the host has never seen (failure: reset wrote 0, the next import wrote 1 again, and a host that
/// missed the reset saw `(2, 1)` twice and kept the old file's scheme).
#[test]
fn reset_deletes_files_and_writes_microsoft_default() {
    let all = RESET_REGISTRY_WRITTEN | RESET_FILES_REMOVED;
    let f = Fixture::new("reset");
    assert_eq!(reset_in(&f.base, "ShanjieSp", f.hkcu.0, &f.reg_rel), all, "nothing stored: success");
    let src = f.src("a.json", SHANJIE_JSON.as_bytes());
    f.import(&src).expect("import");
    assert_eq!(f.reg_settings().shuangpin_custom_gen, 1);
    std::fs::write(f.base.join("ShanjieSp").join(TMP_FILE_NAME), b"x").unwrap();
    assert_eq!(reset_in(&f.base, "ShanjieSp", f.hkcu.0, &f.reg_rel), all);
    assert!(!f.dat().exists() && !f.base.join("ShanjieSp").join(TMP_FILE_NAME).exists());
    let s = f.reg_settings();
    assert_eq!((s.shuangpin_scheme, s.shuangpin_custom_gen), (0, 1), "Microsoft, generation kept");
    assert!(RegistryStore::new(&f.reg_rel).read_custom_shuangpin_name().is_none());
    f.import(&src).expect("import after reset");
    let s = f.reg_settings();
    assert_eq!(
        (s.shuangpin_scheme, s.shuangpin_custom_gen),
        (2, 2),
        "the import after a reset never reuses a generation"
    );
}

/// A settings key that is readable but not writable refuses the import before the stored file is replaced (failure: the new file
/// was published, the registry kept the old name and generation, and the next host start read a file the UI did not show).
#[test]
fn read_only_settings_key_refuses_import_before_the_file_is_replaced() {
    use windows::Win32::System::Registry::{RegSetKeySecurity, REG_SAM_FLAGS};
    let f = Fixture::new("rokey");
    let src = f.src("a.json", SHANJIE_JSON.as_bytes());
    f.import(&src).expect("first import");
    let before = std::fs::read(f.dat()).unwrap();
    let user = token::sid_string(&token::process_facts().unwrap().user).unwrap();
    let sd_of = |sddl: String| {
        let w: Vec<u16> = sddl.encode_utf16().chain([0]).collect();
        let mut sd = PSECURITY_DESCRIPTOR::default();
        // SAFETY: NUL-terminated SDDL; freed by `OwnedSd`.
        unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(w.as_ptr()), SDDL_REVISION_1, &mut sd, None)
        }
        .expect("SDDL");
        OwnedSd(sd)
    };
    // A volatile child key whose DACL grants the user read only.
    let ro = sd_of(format!("D:P(A;;KR;;;{user})"));
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: ro.0 .0,
        bInheritHandle: false.into(),
    };
    let child = format!(r"{}\ro", f.reg_rel);
    let wchild: Vec<u16> = child.encode_utf16().chain([0]).collect();
    let mut h = HKEY::default();
    // SAFETY: volatile key under the fixture's volatile key.
    let rc = unsafe {
        RegCreateKeyExW(
            f.hkcu.0,
            PCWSTR(wchild.as_ptr()),
            None,
            PCWSTR::null(),
            REG_OPTION_VOLATILE,
            KEY_READ,
            Some(&sa),
            &mut h,
            None,
        )
    };
    assert_eq!(rc, ERROR_SUCCESS);
    drop(reg::RegKey(h));
    assert!(reg::open_path_nolink(f.hkcu.0, &child, KEY_READ).is_ok(), "the key is readable");

    let other = f.src("b.json", four_formats()[1].1.as_bytes());
    assert_eq!(import_in(&other, &f.base, "ShanjieSp", f.hkcu.0, &child), Err(ImportError::Registry));
    assert_eq!(std::fs::read(f.dat()).unwrap(), before, "the stored file is untouched");
    assert!(!f.base.join("ShanjieSp").join(TMP_FILE_NAME).exists(), "no .tmp left");

    // Give the key back to the user (the owner keeps WRITE_DAC) so the fixture can delete it.
    let full = sd_of(format!("D:P(A;;KA;;;{user})(A;;KA;;;BA)"));
    let key = reg::open_path_nolink(f.hkcu.0, &child, REG_SAM_FLAGS(WRITE_DAC.0)).expect("owner opens for WRITE_DAC");
    // SAFETY: live key opened with WRITE_DAC; live descriptor.
    assert_eq!(unsafe { RegSetKeySecurity(key.0, DACL_SECURITY_INFORMATION, full.0) }, ERROR_SUCCESS);
}

/// Fresh-install import succeeds when the HKCU settings subkey does not yet exist, and a subsequent import
/// whose basename sanitizes to `None` deletes the stale `ShuangpinCustomName` registry value.
#[test]
fn fresh_install_import_creates_subkey_and_unsanitizable_name_clears_stale_value() {
    struct Cleanup {
        base: PathBuf,
        reg_rel: String,
        hkcu: reg::RegKey,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let w: Vec<u16> = self.reg_rel.encode_utf16().chain([0]).collect();
            // SAFETY: deletes only this test's temporary subkey under HKCU\Software.
            unsafe {
                let _ = RegDeleteTreeW(self.hkcu.0, PCWSTR(w.as_ptr()));
            }
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    let pid = std::process::id();
    let base = std::env::temp_dir().join(format!("shanjie-settings-sp-fresh-{pid}"));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).expect("create temp base");
    let reg_rel = format!(r"Software\shanjie-settings-sp-fresh-{pid}");
    let hkcu = reg::open_hkcu(KEY_READ | KEY_WRITE).expect("RegOpenCurrentUser");
    let wrel: Vec<u16> = reg_rel.encode_utf16().chain([0]).collect();
    // SAFETY: ensure the subkey does not exist before testing fresh-install import.
    unsafe {
        let _ = RegDeleteTreeW(hkcu.0, PCWSTR(wrel.as_ptr()));
    }
    let c = Cleanup { base, reg_rel, hkcu };

    assert!(reg::open_path_nolink(c.hkcu.0, &c.reg_rel, KEY_READ).is_err(), "subkey absent initially");

    let named_path = c.base.join("src").join("first.json");
    std::fs::write(&named_path, SHANJIE_JSON.as_bytes()).expect("write named source");
    let named_w: Vec<u16> = named_path.as_os_str().to_string_lossy().encode_utf16().collect();
    assert_eq!(
        import_in(&named_w, &c.base, "ShanjieSp", c.hkcu.0, &c.reg_rel).expect("fresh import"),
        Some("first.json".to_owned())
    );
    let s1 = reg::read_settings_under(c.hkcu.0, &c.reg_rel);
    assert_eq!((s1.shuangpin_scheme, s1.shuangpin_custom_gen), (2, 1));
    assert_eq!(RegistryStore::new(&c.reg_rel).read_custom_shuangpin_name().as_deref(), Some("first.json"));

    // Second import with a filename consisting only of a hidden zero-width space sanitizes to `None`
    // and must delete the previous `ShuangpinCustomName` rather than leaving `"first.json"` behind.
    let hidden_path = c.base.join("src").join("\u{200B}");
    std::fs::write(&hidden_path, SHANJIE_JSON.as_bytes()).expect("write hidden-name source");
    let hidden_w: Vec<u16> = hidden_path.as_os_str().to_string_lossy().encode_utf16().collect();
    assert_eq!(source_basename(&hidden_w), None);
    assert_eq!(import_in(&hidden_w, &c.base, "ShanjieSp", c.hkcu.0, &c.reg_rel).expect("hidden-name import"), None);
    let s2 = reg::read_settings_under(c.hkcu.0, &c.reg_rel);
    assert_eq!((s2.shuangpin_scheme, s2.shuangpin_custom_gen), (2, 2));
    assert_eq!(
        RegistryStore::new(&c.reg_rel).read_custom_shuangpin_name(),
        None,
        "stale ShuangpinCustomName must be deleted when sanitized_name is None"
    );
}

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
