use super::icon::{icon_metrics, icon_pixel_size, render_icon_bgra};
use super::menu::{build_hmenu_from_entries, ID_HEADER_LOADED_PACKS, ID_PACK_BASE};
use super::*;
use bopomola_protocol::{
    ClientConfig, MenuAction, APP_CHAT_CHAT, APP_CHAT_FORMAL, APP_CHAT_HIDDEN, LEARNING_STATUS_CANNOT_SAVE,
    LEARNING_STATUS_UNAVAILABLE, PACK_ACGMEME,
};
use std::cell::{Cell, RefCell};
use std::sync::atomic::Ordering;
use windows::core::PWSTR;
use windows::Win32::Foundation::POINT;
use windows::Win32::System::Threading::{GetCurrentProcess, GetGuiResources, GR_GDIOBJECTS, GR_USEROBJECTS};
use windows::Win32::UI::TextServices::{
    ITfLangBarItem, ITfLangBarItemButton, ITfLangBarItemSink, ITfLangBarItemSink_Impl, ITfSource, GUID_LBI_INPUTMODE,
    TF_INVALID_COOKIE, TF_LANGBARITEMINFO, TF_LBI_CLK_RIGHT, TF_LBI_ICON, TF_LBI_STATUS, TF_LBI_STATUS_HIDDEN,
    TF_LBI_TOOLTIP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DestroyIcon, GetMenuItemCount, GetMenuItemInfoW, MENUITEMINFOW, MFS_CHECKED, MFS_GRAYED, MFT_SEPARATOR, MIIM_FTYPE,
    MIIM_ID, MIIM_STATE, MIIM_STRING,
};
use windows_core::{implement, ComObject, IUnknown, Interface, Result};

#[implement(ITfLangBarItemSink)]
struct ReentrantSink {
    btn: RefCell<Option<ComObject<LangBarButton>>>,
    cookie: Cell<u32>,
    calls: Cell<u32>,
    got_icon: Cell<bool>,
    unadvised_ok: Cell<bool>,
}

impl ITfLangBarItemSink_Impl for ReentrantSink_Impl {
    fn OnUpdate(&self, _dwflags: u32) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        if let Some(btn) = self.btn.borrow().clone() {
            let button_if: ITfLangBarItemButton = btn.to_interface();
            // SAFETY: live COM interface on this thread.
            if let Ok(hicon) = unsafe { button_if.GetIcon() } {
                self.got_icon.set(!hicon.is_invalid());
                // SAFETY: caller-owned HICON returned by GetIcon.
                unsafe {
                    let _ = DestroyIcon(hicon);
                }
            }
            let c = self.cookie.get();
            if c != 0 {
                let src: ITfSource = btn.to_interface();
                // SAFETY: live COM interface on this thread.
                if unsafe { src.UnadviseSink(c) }.is_ok() {
                    self.unadvised_ok.set(true);
                }
            }
        }
        Ok(())
    }
}

/// WIN-W12 S9 / §3.1: 1,000 `GetIcon` + `DestroyIcon` calls produce zero net `GR_GDIOBJECTS` leak.
#[test]
fn get_icon_1000_iterations_zero_gdi_leak() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let btn = ComObject::new(LangBarButton::new_standalone_for_test(false, false, true));
    let iface: ITfLangBarItemButton = btn.to_interface();
    for (ascii, simplified) in [(false, false), (false, true), (true, false)] {
        btn.sync_state(ascii, simplified, false);
        // SAFETY: live COM interface.
        let warm = unsafe { iface.GetIcon() }.expect("warm GetIcon");
        // SAFETY: caller-owned HICON.
        unsafe {
            assert!(DestroyIcon(warm).is_ok());
        }
    }
    btn.sync_state(false, false, false);

    // SAFETY: current process pseudo-handle.
    let before = unsafe { GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS) };
    for i in 0..1000 {
        if i == 333 {
            btn.sync_state(false, true, false);
        } else if i == 666 {
            btn.sync_state(true, true, false);
        }
        // SAFETY: live COM interface.
        let h = unsafe { iface.GetIcon() }.expect("GetIcon");
        assert!(!h.is_invalid());
        // SAFETY: caller-owned HICON destroyed immediately.
        unsafe {
            assert!(DestroyIcon(h).is_ok());
        }
    }
    let size = icon_pixel_size();
    let light = system_uses_light_theme();
    for (ascii, simplified) in [(false, false), (false, true), (true, false)] {
        for _ in 0..5 {
            assert!(render_icon_bgra(size, ascii, simplified, light).is_some());
        }
    }
    // SAFETY: current process pseudo-handle.
    let after = unsafe { GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS) };
    assert_eq!(after, before, "1000 GetIcon + DestroyIcon calls must leak 0 GDI objects");
    btn.detach();
}

/// WIN-W12 S8 / §3.1: synchronous re-entrant `OnUpdate` calling `GetIcon` + `UnadviseSink` never panics on `RefCell`.
#[test]
fn synchronous_reentrant_on_update_never_panics() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let btn = ComObject::new(LangBarButton::new_standalone_for_test(false, false, false));
    let sink = ComObject::new(ReentrantSink {
        btn: RefCell::new(Some(btn.clone())),
        cookie: Cell::new(0),
        calls: Cell::new(0),
        got_icon: Cell::new(false),
        unadvised_ok: Cell::new(false),
    });
    let src: ITfSource = btn.to_interface();
    let unk: IUnknown = sink.to_interface::<ITfLangBarItemSink>().cast().unwrap();
    // SAFETY: live COM interface.
    let cookie = unsafe { src.AdviseSink(&ITfLangBarItemSink::IID, &unk) }.expect("AdviseSink");
    assert!(cookie != 0 && cookie != TF_INVALID_COOKIE);
    sink.cookie.set(cookie);

    btn.notify_update(TF_LBI_ICON);
    assert_eq!(sink.calls.get(), 1);
    assert!(sink.got_icon.get(), "re-entrant GetIcon succeeded");
    assert!(sink.unadvised_ok.get(), "re-entrant UnadviseSink succeeded");

    btn.notify_update(TF_LBI_ICON);
    assert_eq!(sink.calls.get(), 1);

    *sink.btn.borrow_mut() = None;
    btn.detach();
}

#[implement(ITfLangBarItemSink)]
struct CaptureFlagsSink {
    flags: RefCell<Vec<u32>>,
}

impl ITfLangBarItemSink_Impl for CaptureFlagsSink_Impl {
    fn OnUpdate(&self, dwflags: u32) -> Result<()> {
        self.flags.borrow_mut().push(dwflags);
        Ok(())
    }
}

/// Bug 4 + WIN-SIMPLIFIED-UX: `sync_state(..., force_notify = true)` and `simplified` flips emit
/// `TF_LBI_ICON | TF_LBI_TOOLTIP | TF_LBI_STATUS`, updating `GetText`, `GetTooltipString`, and `cached_simplified`.
#[test]
fn sync_state_force_notify_emits_icon_tooltip_and_status_on_unchanged_ascii() {
    let light = system_uses_light_theme();
    let btn = ComObject::new(LangBarButton::new_standalone_for_test(false, false, light));
    let sink = ComObject::new(CaptureFlagsSink { flags: RefCell::new(Vec::new()) });
    let src: ITfSource = btn.to_interface();
    let unk: IUnknown = sink.to_interface::<ITfLangBarItemSink>().cast().unwrap();
    // SAFETY: live COM interface.
    let cookie = unsafe { src.AdviseSink(&ITfLangBarItemSink::IID, &unk) }.expect("AdviseSink");
    assert!(cookie != 0 && cookie != TF_INVALID_COOKIE);

    let want = TF_LBI_ICON | TF_LBI_TOOLTIP | TF_LBI_STATUS;
    assert_eq!(btn.cached_simplified(), Some(false));
    btn.sync_state(false, false, false);
    assert!(sink.flags.borrow().is_empty(), "unchanged sync without force_notify must not fire");

    btn.sync_state(false, false, true);
    assert_eq!(*sink.flags.borrow(), vec![want]);

    btn.sync_state(false, true, false);
    assert_eq!(*sink.flags.borrow(), vec![want, want]);
    assert_eq!(btn.cached_simplified(), Some(true));
    let item: ITfLangBarItem = btn.to_interface::<ITfLangBarItemButton>().into();
    let button: ITfLangBarItemButton = btn.to_interface();
    // SAFETY: live COM interfaces.
    unsafe {
        assert_eq!(button.GetText().unwrap().to_string(), "簡");
        assert_eq!(item.GetTooltipString().unwrap().to_string(), tooltip_text(false, true));
    }

    btn.sync_state(true, true, false);
    assert_eq!(*sink.flags.borrow(), vec![want, want, want]);
    assert_eq!(btn.cached_simplified(), Some(true));
    // SAFETY: live COM interfaces.
    unsafe {
        assert_eq!(button.GetText().unwrap().to_string(), "英");
        assert_eq!(item.GetTooltipString().unwrap().to_string(), tooltip_text(true, true));
    }

    btn.detach();
    assert_eq!(btn.cached_simplified(), None, "detached button returns None from cached_simplified");
}

/// WIN-W12 S6, S8, S9 / §3.1: `dll::OBJECTS` tracks `LangBarButton` lifecycle, `GetInfo` uses identity GUIDs,
/// `AdviseSink` enforces 16-sink cap & IID check, and detached button rejects all COM callbacks.
#[test]
fn objects_lifecycle_advise_cap_and_detached_rejection() {
    let obj_before = dll::OBJECTS.load(Ordering::Acquire);
    let btn = ComObject::new(LangBarButton::new_standalone_for_test(false, false, true));
    assert_eq!(dll::OBJECTS.load(Ordering::Acquire), obj_before + 1);

    let item: ITfLangBarItem = btn.to_interface::<ITfLangBarItemButton>().into();
    let mut info = TF_LANGBARITEMINFO::default();
    // SAFETY: valid out pointer.
    unsafe { item.GetInfo(&mut info) }.expect("GetInfo");
    assert_eq!(info.clsidService, CLSID_SHANJIE);
    assert_eq!(info.guidItem, GUID_LBI_INPUTMODE);
    let nul = info.szDescription.iter().position(|&u| u == 0).unwrap_or(info.szDescription.len());
    assert_eq!(String::from_utf16_lossy(&info.szDescription[..nul]), PROFILE_NAME);

    let src: ITfSource = btn.to_interface();
    let dummy = ComObject::new(ReentrantSink {
        btn: RefCell::new(None),
        cookie: Cell::new(0),
        calls: Cell::new(0),
        got_icon: Cell::new(false),
        unadvised_ok: Cell::new(false),
    });
    let unk: IUnknown = dummy.to_interface::<ITfLangBarItemSink>().cast().unwrap();
    // SAFETY: live COM interface.
    assert!(unsafe { src.AdviseSink(&IUnknown::IID, &unk) }.is_err(), "wrong IID rejected");
    let mut cookies = Vec::new();
    for _ in 0..MAX_SINKS {
        // SAFETY: live COM interface.
        let c = unsafe { src.AdviseSink(&ITfLangBarItemSink::IID, &unk) }.expect("sink within cap");
        assert!(c != 0 && c != TF_INVALID_COOKIE);
        cookies.push(c);
    }
    // SAFETY: live COM interface.
    assert!(unsafe { src.AdviseSink(&ITfLangBarItemSink::IID, &unk) }.is_err(), "17th sink exceeds MAX_SINKS");

    btn.detach();
    // SAFETY: live COM interfaces on detached object.
    unsafe {
        assert!(item.GetInfo(&mut info).is_err());
        assert_eq!(item.GetStatus().unwrap(), TF_LBI_STATUS_HIDDEN);
        assert!(item.GetTooltipString().is_err());
        let button: ITfLangBarItemButton = btn.to_interface();
        assert!(button.GetIcon().is_err());
        assert!(button.GetText().is_err());
        assert!(button.OnClick(TF_LBI_CLK_RIGHT, POINT::default(), std::ptr::null()).is_err());
        assert!(button.OnMenuSelect(MenuCmd::OpenSettings.id()).is_err());
        assert!(src.AdviseSink(&ITfLangBarItemSink::IID, &unk).is_err());
    }
    drop(src);
    drop(item);
    drop(btn);
    assert_eq!(dll::OBJECTS.load(Ordering::Acquire), obj_before, "dll::OBJECTS restored cleanly");
}

/// WIN-W12 S9 / §1.2: `build_hmenu_from_entries` populates an `HMENU` matching `build_menu_spec`
/// (count, separators, checked/grayed states, IDs, UTF-16 labels) and leaks zero USER handles over 200 cycles.
#[test]
fn build_hmenu_from_entries_matches_menu_spec_and_leaks_zero_user_objects() {
    let _gdi = crate::GDI_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = ClientConfig {
        config_gen: 1,
        key_scheme: 1,
        layout: 1,
        punct_layout: 0,
        half_punct_mask: 0,
        english: true,
        shift_toggle: false,
        shift_side: 0,
        cjk_spacing: false,
        prediction: false,
        browser_first_syllable: false,
        abbreviation: true,
        candidate_vertical: true,
        profile_mode: 0,
        rerank_levels_mask: 0,
        learning_status_flags: LEARNING_STATUS_UNAVAILABLE,
        demote_sensitive: true,
        rerank: true,
        loaded_packs_mask: 0x1FF,
        app_chat_state: APP_CHAT_CHAT,
        candidate_size: 0,
        ctrl_punct: false,
        space_behavior: 0,
        simplified_output: true,
        mode_hint: true,
    };
    let entries =
        build_menu_spec(&cfg, MenuInputs { learning_pause: LearningPause::SecureInput, may_menu_action: true });

    let menu = build_hmenu_from_entries(&entries).expect("build_hmenu_from_entries");
    // SAFETY: live `HMENU` owned by `menu`.
    let count = unsafe { GetMenuItemCount(Some(menu.0)) };
    assert_eq!(count, entries.len() as i32);

    for (idx, entry) in entries.iter().enumerate() {
        let mut buf = [0u16; 128];
        let mut mii = MENUITEMINFOW {
            cbSize: std::mem::size_of::<MENUITEMINFOW>() as u32,
            fMask: MIIM_ID | MIIM_FTYPE | MIIM_STATE | MIIM_STRING,
            dwTypeData: PWSTR(buf.as_mut_ptr()),
            cch: buf.len() as u32,
            ..Default::default()
        };
        // SAFETY: `menu.0` is live, `mii.cbSize` is set, and `buf` is valid for `cch` WCHARs.
        unsafe { GetMenuItemInfoW(menu.0, idx as u32, true, &mut mii) }.expect("GetMenuItemInfoW");
        match entry {
            MenuEntry::Separator => {
                assert_ne!(mii.fType.0 & MFT_SEPARATOR.0, 0, "idx {idx} must be separator");
            }
            MenuEntry::Item { id, label, checked, enabled } => {
                assert_eq!(mii.fType.0 & MFT_SEPARATOR.0, 0, "idx {idx} must not be separator");
                assert_eq!(mii.wID, *id, "idx {idx} wID");
                assert_eq!((mii.fState.0 & MFS_CHECKED.0) != 0, *checked, "idx {idx} checked");
                assert_eq!((mii.fState.0 & MFS_GRAYED.0) != 0, !*enabled, "idx {idx} grayed");
                let n = (mii.cch as usize).min(buf.len());
                assert_eq!(String::from_utf16_lossy(&buf[..n]), *label, "idx {idx} label");
            }
        }
    }
    drop(menu);

    // SAFETY: current process pseudo-handle.
    let before = unsafe { GetGuiResources(GetCurrentProcess(), GR_USEROBJECTS) };
    for _ in 0..200 {
        let m = build_hmenu_from_entries(&entries).expect("build_hmenu_from_entries loop");
        drop(m);
    }
    // SAFETY: current process pseudo-handle.
    let after = unsafe { GetGuiResources(GetCurrentProcess(), GR_USEROBJECTS) };
    assert_eq!(after, before, "200 build/destroy popup menu cycles must leak 0 USER objects");
}

/// WIN-W12 S8 / §1.2: re-entrant `OnClick(TF_LBI_CLK_RIGHT)` returns `Ok(())` immediately while `menu_open` is set.
#[test]
fn right_click_reentrancy_guard_returns_without_nesting() {
    let btn = ComObject::new(LangBarButton::new_standalone_for_test(false, false, true));
    btn.menu_open.set(true);
    let iface: ITfLangBarItemButton = btn.to_interface();
    // SAFETY: live COM interface; `menu_open` is set so no modal menu is entered.
    unsafe { iface.OnClick(TF_LBI_CLK_RIGHT, POINT::default(), std::ptr::null()) }
        .expect("re-entrant OnClick returns Ok");
    assert!(btn.menu_open.get(), "early re-entrant exit must not clear outer menu_open");
    btn.menu_open.set(false);
    btn.detach();
}

fn default_inputs() -> MenuInputs {
    MenuInputs { learning_pause: LearningPause::None, may_menu_action: true }
}

fn base_cfg() -> ClientConfig {
    ClientConfig {
        config_gen: 1,
        key_scheme: 1,
        layout: 0,
        punct_layout: 0,
        half_punct_mask: 0,
        english: true,
        shift_toggle: false,
        shift_side: 0,
        cjk_spacing: false,
        prediction: true,
        browser_first_syllable: false,
        abbreviation: false,
        candidate_vertical: true,
        profile_mode: 0,
        rerank_levels_mask: 0b111,
        learning_status_flags: 0,
        demote_sensitive: true,
        rerank: true,
        loaded_packs_mask: 0,
        app_chat_state: APP_CHAT_FORMAL,
        candidate_size: 0,
        ctrl_punct: false,
        space_behavior: 0,
        simplified_output: false,
        mode_hint: true,
    }
}

#[test]
fn may_register_langbar_enforces_s6_gate() {
    assert!(may_register_langbar(1, false, 0x2000, true));
    assert!(may_register_langbar(2, false, 0x3000, true));
    assert!(may_register_langbar(1, false, 0x1000, true));
    assert!(!may_register_langbar(0, false, 0x2000, true), "session 0 refused");
    assert!(!may_register_langbar(1, true, 0x2000, true), "service account refused");
    assert!(!may_register_langbar(1, false, SYSTEM_RID, true), "SYSTEM_RID refused");
    assert!(!may_register_langbar(1, false, 0x5000, true), "above SYSTEM_RID refused");
    assert!(!may_register_langbar(1, false, 0x2000, false), "!may_connect refused");
}

#[test]
fn menu_cmd_from_id_is_strictly_closed_and_ignores_headers_separators_unknown() {
    for (id, expected) in [
        (101, MenuCmd::LayoutStandard),
        (102, MenuCmd::LayoutEten),
        (103, MenuCmd::ToggleDemoteSensitive),
        (104, MenuCmd::TogglePrediction),
        (105, MenuCmd::ToggleAbbreviation),
        (106, MenuCmd::ToggleEnglish),
        (107, MenuCmd::ToggleRerank),
        (108, MenuCmd::ToggleThisAppChat),
        (110, MenuCmd::OpenSettings),
        (111, MenuCmd::OpenClearLearning),
        (112, MenuCmd::LayoutFlypy),
        (113, MenuCmd::LayoutPinyin),
        (114, MenuCmd::ToggleSimplifiedOutput),
    ] {
        assert_eq!(MenuCmd::from_id(id), Some(expected));
        assert_eq!(expected.id(), id);
    }
    for ignored in [0u32, 1, 100, 115, 201, 202, 203, 210, 214, 215, 216, 217, 218, u32::MAX] {
        assert_eq!(MenuCmd::from_id(ignored), None, "id {ignored} must be ignored");
    }
}

#[test]
fn menu_spec_full_15_items_order_labels_packs_and_rules() {
    let mut cfg = base_cfg();
    cfg.loaded_packs_mask = 0x1FF;
    cfg.app_chat_state = APP_CHAT_CHAT;
    cfg.learning_status_flags = LEARNING_STATUS_UNAVAILABLE;

    let mut inp = default_inputs();
    inp.learning_pause = LearningPause::SecureInput;

    let entries = build_menu_spec(&cfg, inp);
    let labels: Vec<&str> = entries
        .iter()
        .map(|e| match e {
            MenuEntry::Separator => "---",
            MenuEntry::Item { label, .. } => label.as_str(),
        })
        .collect();

    assert_eq!(
        labels,
        vec![
            "學習已暫停（安全輸入）",
            "標準鍵盤",
            "倚天鍵盤",
            "雙拼",
            "漢語拼音",
            "簡體中文輸出",
            "避免把敏感字詞排在前面",
            "即時預測",
            "可省略韻母",
            "中英混打（實驗）",
            "語意校正",
            "---",
            "已開啟的詞包",
            "動漫與遊戲詞",
            "經典台詞",
            "資訊與 AI 詞",
            "美妝與保養詞",
            "迷因與實況用語",
            "醫學與藥品詞",
            "法律與法規詞",
            "命理與占星詞",
            "動畫迷因台詞",
            "---",
            "這個 App 用聊天設定",
            "善解 Mini 設定…",
            "清除選字記憶…",
            "選字記憶無法存檔",
        ]
    );
    assert!(entries.iter().any(
        |e| matches!(e, MenuEntry::Item { id: 215, label, checked: false, enabled: false } if label == "醫學與藥品詞")
    ));
    assert!(entries.iter().any(
        |e| matches!(e, MenuEntry::Item { id: 216, label, checked: false, enabled: false } if label == "法律與法規詞")
    ));
    assert!(entries.iter().any(
        |e| matches!(e, MenuEntry::Item { id: 217, label, checked: false, enabled: false } if label == "命理與占星詞")
    ));
    assert!(entries.iter().any(
        |e| matches!(e, MenuEntry::Item { id: 218, label, checked: false, enabled: false } if label == "動畫迷因台詞")
    ));
}

#[test]
fn menu_spec_item15_shows_for_both_unavailable_0x01_and_cannot_save_0x02_and_hides_for_0x00() {
    let inp = default_inputs();
    for (flags, want_shown) in [
        (0x00u8, false),
        (LEARNING_STATUS_UNAVAILABLE, true),
        (LEARNING_STATUS_CANNOT_SAVE, true),
        (LEARNING_STATUS_UNAVAILABLE | LEARNING_STATUS_CANNOT_SAVE, true),
    ] {
        let mut cfg = base_cfg();
        cfg.learning_status_flags = flags;
        let entries = build_menu_spec(&cfg, inp);
        let has_item15 = entries
            .iter()
            .any(|e| matches!(e, MenuEntry::Item { label, enabled: false, checked: false, .. } if label == "選字記憶無法存檔"));
        assert_eq!(has_item15, want_shown, "learning_status_flags={flags:#04x}");
    }
}

#[test]
fn menu_spec_graying_and_hiding_rules_match_contract() {
    let inp = default_inputs();

    let mut cfg = base_cfg();
    cfg.prediction = false;
    cfg.abbreviation = true;
    cfg.layout = 1;
    cfg.english = true;
    cfg.demote_sensitive = true;
    cfg.rerank = true;
    cfg.rerank_levels_mask = 0;
    let entries = build_menu_spec(&cfg, inp);
    let find = |name: &str| {
        entries.iter().find_map(|e| match e {
            MenuEntry::Item { label, checked, enabled, .. } if label == name => Some((*checked, *enabled)),
            _ => None,
        })
    };
    assert_eq!(find("標準鍵盤"), Some((false, true)));
    assert_eq!(find("倚天鍵盤"), Some((true, true)));
    assert_eq!(find("可省略韻母"), Some((true, false)), "abbreviation preserves checkmark while grayed");
    assert_eq!(find("中英混打（實驗）"), Some((true, false)), "english preserves checkmark while grayed in ETen");
    assert_eq!(find("語意校正"), Some((true, false)), "rerank grayed when rerank_levels_mask == 0");

    let mut cfg_flypy = base_cfg();
    cfg_flypy.layout = 2;
    cfg_flypy.prediction = true;
    cfg_flypy.abbreviation = true;
    cfg_flypy.english = true;
    let entries_flypy = build_menu_spec(&cfg_flypy, inp);
    let find_flypy = |name: &str| {
        entries_flypy.iter().find_map(|e| match e {
            MenuEntry::Item { label, checked, enabled, .. } if label == name => Some((*checked, *enabled)),
            _ => None,
        })
    };
    assert_eq!(find_flypy("雙拼"), Some((true, true)));
    assert_eq!(find_flypy("漢語拼音"), Some((false, true)));
    assert_eq!(find_flypy("可省略韻母"), Some((true, false)), "abbreviation preserves checkmark while grayed in Flypy");
    assert_eq!(find_flypy("中英混打（實驗）"), Some((true, true)), "english enabled in Flypy");

    let mut cfg_pinyin = base_cfg();
    cfg_pinyin.layout = 3;
    cfg_pinyin.prediction = true;
    cfg_pinyin.abbreviation = true;
    cfg_pinyin.english = true;
    let entries_pinyin = build_menu_spec(&cfg_pinyin, inp);
    let find_pinyin = |name: &str| {
        entries_pinyin.iter().find_map(|e| match e {
            MenuEntry::Item { label, checked, enabled, .. } if label == name => Some((*checked, *enabled)),
            _ => None,
        })
    };
    assert_eq!(find_pinyin("雙拼"), Some((false, true)));
    assert_eq!(find_pinyin("漢語拼音"), Some((true, true)));
    assert_eq!(
        find_pinyin("可省略韻母"),
        Some((true, false)),
        "abbreviation preserves checkmark while grayed in Pinyin"
    );
    assert_eq!(
        find_pinyin("中英混打（實驗）"),
        Some((true, false)),
        "english preserves checkmark while grayed in Pinyin"
    );

    cfg.demote_sensitive = false;
    cfg.rerank_levels_mask = 0b111;
    let entries2 = build_menu_spec(&cfg, inp);
    assert!(entries2
        .iter()
        .any(|e| matches!(e, MenuEntry::Item { label, checked: true, enabled: false, .. } if label == "語意校正")));

    let mut c0 = base_cfg();
    c0.app_chat_state = APP_CHAT_HIDDEN;
    assert!(!build_menu_spec(&c0, inp)
        .iter()
        .any(|e| matches!(e, MenuEntry::Item { label, .. } if label == "這個 App 用聊天設定")));

    let mut c_forced_chat = base_cfg();
    c_forced_chat.app_chat_state = APP_CHAT_FORMAL;
    c_forced_chat.profile_mode = 1;
    assert!(build_menu_spec(&c_forced_chat, inp).iter().any(
        |e| matches!(e, MenuEntry::Item { label, checked: true, enabled: false, .. } if label == "這個 App 用聊天設定")
    ));

    let mut c_forced_formal = base_cfg();
    c_forced_formal.app_chat_state = APP_CHAT_CHAT;
    c_forced_formal.profile_mode = 2;
    assert!(build_menu_spec(&c_forced_formal, inp).iter().any(
        |e| matches!(e, MenuEntry::Item { label, checked: false, enabled: false, .. } if label == "這個 App 用聊天設定")
    ));

    let mut ac_inp = default_inputs();
    ac_inp.may_menu_action = false;
    let c_ac = base_cfg();
    let ac_entries = build_menu_spec(&c_ac, ac_inp);
    for e in &ac_entries {
        if let MenuEntry::Item { enabled, .. } = e {
            assert!(!enabled, "every menu item must be disabled when !may_menu_action");
        }
    }
}

#[test]
fn alloc_cookie_skips_zero_invalid_and_in_use() {
    let mut next = INVALID_COOKIE;
    let c1 = alloc_cookie(&mut next, |_| false).unwrap();
    assert_eq!(c1, 1);
    let c2 = alloc_cookie(&mut next, |c| c == 2).unwrap();
    assert_eq!(c2, 3);
}

#[test]
fn clamp_menu_point_clamps_into_work_area_and_handles_degenerate_rect() {
    assert_eq!(clamp_menu_point(500, 300, 0, 0, 1920, 1032), (500, 300));
    assert_eq!(clamp_menu_point(-20, -10, 0, 0, 1920, 1032), (0, 0));
    assert_eq!(clamp_menu_point(2500, 1080, 0, 0, 1920, 1032), (1920, 1032));
    assert_eq!(clamp_menu_point(-2000, 1200, -1920, 0, 0, 1040), (-1920, 1040));
    assert_eq!(clamp_menu_point(10, 20, 100, 100, 50, 50), (10, 20));
}

#[test]
fn icon_metrics_fill_canvas_without_clipping_across_dpis() {
    for size in [16, 20, 24, 32] {
        let s = size as f32;
        let m = icon_metrics(size);
        assert!(m.inset - m.stroke * 0.5 >= 0.0, "outer stroke clips at size={size}");
        let inner = s - 2.0 * (m.inset + m.stroke * 0.5);
        assert!(inner > m.font_size, "inner cavity ({inner}) must exceed font_size ({}) at size={size}", m.font_size);
        assert!(m.radius > 0.0 && m.radius < inner * 0.5, "corner radius fits cleanly at size={size}");
        assert!(m.nudge_y < 0.0 && m.nudge_y.abs() < s * 0.1, "optical nudge stays subtle at size={size}");
    }
}

#[test]
fn menu_omits_packs_header_when_no_packs_loaded_and_renders_astro_bit_0x80() {
    let mut cfg = base_cfg();
    cfg.loaded_packs_mask = 0x00;
    let entries = build_menu_spec(&cfg, default_inputs());
    assert!(
        !entries.iter().any(|e| matches!(e, MenuEntry::Item { id, .. } if *id == ID_HEADER_LOADED_PACKS)),
        "must not render an empty 已開啟的詞包 header when no pack bit is set"
    );
    cfg.loaded_packs_mask = 0x80;
    let astro_entries = build_menu_spec(&cfg, default_inputs());
    assert!(astro_entries.iter().any(|e| matches!(e, MenuEntry::Item { id, .. } if *id == ID_HEADER_LOADED_PACKS)));
    assert!(astro_entries.iter().any(
        |e| matches!(e, MenuEntry::Item { id: 217, label, checked: false, enabled: false } if label == "命理與占星詞")
    ));
    assert_eq!(pack_labels(&astro_entries), vec!["命理與占星詞"], "0x80 lists only the astro pack");
}

fn pack_labels(entries: &[MenuEntry]) -> Vec<String> {
    entries
        .iter()
        .filter_map(|e| match e {
            MenuEntry::Item { id, label, .. }
                if (ID_PACK_BASE..ID_PACK_BASE + PACK_MENU_ORDER.len() as u32).contains(id) =>
            {
                Some(label.clone())
            }
            _ => None,
        })
        .collect()
}

/// MEME9-S3: the ninth pack (bit 256) is listed with id 218; `0x100` lists only it and `0x1FF` lists all nine in order.
#[test]
fn menu_lists_acgmeme_bit_0x100_and_all_nine_packs_for_0x1ff() {
    assert_eq!(PACK_MENU_ORDER.len(), 9);
    assert_eq!(PACK_MENU_ORDER[8], (PACK_ACGMEME, "動畫迷因台詞"));
    assert_eq!(PACK_MENU_ORDER.iter().fold(0u32, |m, &(bit, _)| m | bit), bopomola_protocol::LOADED_PACKS_MAX_MASK);
    let mut cfg = base_cfg();
    cfg.loaded_packs_mask = 0x100;
    let only = build_menu_spec(&cfg, default_inputs());
    assert!(only.iter().any(|e| matches!(e, MenuEntry::Item { id, .. } if *id == ID_HEADER_LOADED_PACKS)));
    assert!(only.iter().any(
        |e| matches!(e, MenuEntry::Item { id: 218, label, checked: false, enabled: false } if label == "動畫迷因台詞")
    ));
    assert_eq!(pack_labels(&only), vec!["動畫迷因台詞"], "0x100 lists only the acgmeme pack");
    cfg.loaded_packs_mask = 0x1FF;
    let all = build_menu_spec(&cfg, default_inputs());
    let want: Vec<String> = PACK_MENU_ORDER.iter().map(|&(_, n)| n.to_owned()).collect();
    assert_eq!(pack_labels(&all), want, "0x1FF lists all nine packs in order");
}

#[test]
fn simplified_output_menu_item_tracks_state_and_is_enabled_across_all_layouts() {
    assert_eq!(MenuCmd::ToggleSimplifiedOutput.to_proto_action() as u8, MenuAction::ToggleSimplifiedOutput as u8);
    for layout in 0u8..=3 {
        for simplified in [false, true] {
            let mut cfg = base_cfg();
            cfg.layout = layout;
            cfg.simplified_output = simplified;
            let entries = build_menu_spec(&cfg, default_inputs());
            let pos = entries
                .iter()
                .position(|e| matches!(e, MenuEntry::Item { id: 114, label, checked, enabled: true } if label == "簡體中文輸出" && *checked == simplified))
                .expect("簡體中文輸出 item present and enabled");
            let pinyin_pos =
                entries.iter().position(|e| matches!(e, MenuEntry::Item { id: 113, .. })).expect("漢語拼音 present");
            let demote_pos = entries
                .iter()
                .position(|e| matches!(e, MenuEntry::Item { id: 103, .. }))
                .expect("避免把敏感字詞排在前面 present");
            assert_eq!(pos, pinyin_pos + 1);
            assert_eq!(demote_pos, pos + 1);
        }
    }
}

#[test]
fn icon_glyph_tooltip_and_cache_key_separate_traditional_simplified_and_english() {
    assert_eq!(icon_glyph(false, false), "解");
    assert_eq!(icon_glyph(false, true), "簡");
    assert_eq!(icon_glyph(true, false), "英");
    assert_eq!(icon_glyph(true, true), "英");

    assert_eq!(tooltip_text(false, false), "善解 Mini（中文）");
    assert_eq!(tooltip_text(false, true), "善解 Mini（簡體中文）");
    assert_eq!(tooltip_text(true, false), "善解 Mini（英文）");
    assert_eq!(tooltip_text(true, true), "善解 Mini（英文）");

    let trad_light = icon_cache_key(24, false, false, true);
    let simp_light = icon_cache_key(24, false, true, true);
    let eng_light = icon_cache_key(24, true, false, true);
    let simp_dark = icon_cache_key(24, false, true, false);
    let simp_32 = icon_cache_key(32, false, true, true);
    assert_ne!(trad_light, simp_light);
    assert_ne!(trad_light, eng_light);
    assert_ne!(simp_light, eng_light);
    assert_ne!(simp_light, simp_dark);
    assert_ne!(simp_light, simp_32);
}
