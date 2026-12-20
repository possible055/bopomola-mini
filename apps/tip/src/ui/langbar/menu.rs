use crate::com::service::TextService;
use bopomola_protocol::{
    ClientConfig, MenuAction, APP_CHAT_CHAT, APP_CHAT_HIDDEN, LEARNING_STATUS_CANNOT_SAVE, LEARNING_STATUS_UNAVAILABLE,
    PACK_ACG, PACK_ACGMEME, PACK_ASTRO, PACK_BEAUTY, PACK_IT, PACK_LEGAL, PACK_MEDICAL, PACK_MEME, PACK_QUOTES,
};
use std::cell::Cell;
use windows::core::{w, PCWSTR, PWSTR};
use windows::Win32::Foundation::{HWND, POINT};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetActiveWindow, GetFocus};
use windows::Win32::UI::WindowsAndMessaging::{
    CreatePopupMenu, CreateWindowExW, DestroyMenu, DestroyWindow, GetWindowThreadProcessId, InsertMenuItemW, IsWindow,
    HMENU, MENUITEMINFOW, MFS_CHECKED, MFS_ENABLED, MFS_GRAYED, MFS_UNCHECKED, MFT_SEPARATOR, MFT_STRING, MIIM_FTYPE,
    MIIM_ID, MIIM_STATE, MIIM_STRING, WS_EX_TOOLWINDOW, WS_POPUP,
};
use windows_core::ComObject;

/// `SECURITY_MANDATORY_SYSTEM_RID` (mirrored portably for cross-platform tests).
pub const SYSTEM_RID: u32 = 0x4000;
/// `TF_INVALID_COOKIE` (`0xFFFF_FFFF`).
pub const INVALID_COOKIE: u32 = u32::MAX;
/// Maximum simultaneous `ITfLangBarItemSink` advisees per `LangBarButton` (WIN-W12 S8).
pub const MAX_SINKS: usize = 16;

/// Non-clickable status/header menu IDs (outside `MenuCmd`, always ignored by `MenuCmd::from_id`).
const ID_STATUS_LEARNING_PAUSED: u32 = 201;
pub(super) const ID_HEADER_LOADED_PACKS: u32 = 202;
const ID_STATUS_CANNOT_SAVE: u32 = 203;
pub(super) const ID_PACK_BASE: u32 = 210;

/// Pure language-bar registration gate (WIN-W12 S6):
/// rejects Session 0, service accounts, `integrity >= SYSTEM_RID`, or callers ineligible to connect.
pub const fn may_register_langbar(session: u32, is_service_account: bool, integrity: u32, may_connect: bool) -> bool {
    session != 0 && !is_service_account && integrity < SYSTEM_RID && may_connect
}

/// Closed command-ID mapping for native TSF `ITfMenu` items (WIN-W12 S8).
/// Headers, separators, disabled status rows, pack names, and unknown IDs map to `None`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
#[repr(u32)]
pub enum MenuCmd {
    LayoutStandard = 101,
    LayoutEten = 102,
    ToggleDemoteSensitive = 103,
    TogglePrediction = 104,
    ToggleAbbreviation = 105,
    ToggleEnglish = 106,
    ToggleRerank = 107,
    ToggleThisAppChat = 108,
    OpenSettings = 110,
    OpenClearLearning = 111,
    LayoutFlypy = 112,
    LayoutPinyin = 113,
    ToggleSimplifiedOutput = 114,
}

impl MenuCmd {
    pub const fn id(self) -> u32 {
        self as u32
    }

    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            101 => Some(Self::LayoutStandard),
            102 => Some(Self::LayoutEten),
            103 => Some(Self::ToggleDemoteSensitive),
            104 => Some(Self::TogglePrediction),
            105 => Some(Self::ToggleAbbreviation),
            106 => Some(Self::ToggleEnglish),
            107 => Some(Self::ToggleRerank),
            108 => Some(Self::ToggleThisAppChat),
            110 => Some(Self::OpenSettings),
            111 => Some(Self::OpenClearLearning),
            112 => Some(Self::LayoutFlypy),
            113 => Some(Self::LayoutPinyin),
            114 => Some(Self::ToggleSimplifiedOutput),
            _ => None,
        }
    }

    pub const fn to_proto_action(self) -> MenuAction {
        match self {
            Self::LayoutStandard => MenuAction::SetLayoutStandard,
            Self::LayoutEten => MenuAction::SetLayoutEten,
            Self::LayoutFlypy => MenuAction::SetLayoutFlypy,
            Self::LayoutPinyin => MenuAction::SetLayoutPinyin,
            Self::ToggleDemoteSensitive => MenuAction::ToggleDemoteSensitive,
            Self::TogglePrediction => MenuAction::TogglePrediction,
            Self::ToggleAbbreviation => MenuAction::ToggleAbbreviation,
            Self::ToggleEnglish => MenuAction::ToggleEnglish,
            Self::ToggleRerank => MenuAction::ToggleRerank,
            Self::ToggleThisAppChat => MenuAction::ToggleThisAppChat,
            Self::OpenSettings => MenuAction::OpenSettings,
            Self::OpenClearLearning => MenuAction::OpenClearLearning,
            Self::ToggleSimplifiedOutput => MenuAction::ToggleSimplifiedOutput,
        }
    }
}

/// Static learning-pause status shown as Item 1 (never carries any app name or path).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum LearningPause {
    None,
    SecureInput,
    ThisApp,
}

/// Inputs for building the native TSF right-click menu (WIN-W12 §1.2).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MenuInputs {
    pub learning_pause: LearningPause,
    pub may_menu_action: bool,
}

/// One entry in the native `ITfMenu` built by `build_menu_spec`.
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum MenuEntry {
    Separator,
    Item { id: u32, label: String, checked: bool, enabled: bool },
}

/// Fixed display order of the 9 word packs for Item 9 (WIN-W12 §1.2), matching macOS `Learning.swift`.
/// Menu ids are `ID_PACK_BASE + index` = `210..=218`, all outside `MenuCmd::from_id`.
pub const PACK_MENU_ORDER: [(u32, &str); 9] = [
    (PACK_ACG, "動漫與遊戲詞"),
    (PACK_QUOTES, "經典台詞"),
    (PACK_IT, "資訊與 AI 詞"),
    (PACK_BEAUTY, "美妝與保養詞"),
    (PACK_MEME, "迷因與實況用語"),
    (PACK_MEDICAL, "醫學與藥品詞"),
    (PACK_LEGAL, "法律與法規詞"),
    (PACK_ASTRO, "命理與占星詞"),
    (PACK_ACGMEME, "動畫迷因台詞"),
];

/// Builds the exact ordered native TSF right-click menu entries from `ClientConfig` and `MenuInputs` (WIN-W12 §1.2).
pub fn build_menu_spec(cfg: &ClientConfig, inp: MenuInputs) -> Vec<MenuEntry> {
    let mut items = Vec::with_capacity(20);
    let act = inp.may_menu_action;

    match inp.learning_pause {
        LearningPause::None => {}
        LearningPause::SecureInput => items.push(MenuEntry::Item {
            id: ID_STATUS_LEARNING_PAUSED,
            label: "學習已暫停（安全輸入）".to_owned(),
            checked: false,
            enabled: false,
        }),
        LearningPause::ThisApp => items.push(MenuEntry::Item {
            id: ID_STATUS_LEARNING_PAUSED,
            label: "學習已暫停（此 App）".to_owned(),
            checked: false,
            enabled: false,
        }),
    }

    items.push(MenuEntry::Item {
        id: MenuCmd::LayoutStandard.id(),
        label: "標準鍵盤".to_owned(),
        checked: cfg.layout == 0,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::LayoutEten.id(),
        label: "倚天鍵盤".to_owned(),
        checked: cfg.layout == 1,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::LayoutFlypy.id(),
        label: "雙拼".to_owned(),
        checked: cfg.layout == 2,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::LayoutPinyin.id(),
        label: "漢語拼音".to_owned(),
        checked: cfg.layout == 3,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::ToggleSimplifiedOutput.id(),
        label: "簡體中文輸出".to_owned(),
        checked: cfg.simplified_output,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::ToggleDemoteSensitive.id(),
        label: "避免把敏感字詞排在前面".to_owned(),
        checked: cfg.demote_sensitive,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::TogglePrediction.id(),
        label: "即時預測".to_owned(),
        checked: cfg.prediction,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::ToggleAbbreviation.id(),
        label: "可省略韻母".to_owned(),
        checked: cfg.abbreviation,
        enabled: act && cfg.prediction && !matches!(cfg.layout, 2 | 3),
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::ToggleEnglish.id(),
        label: "中英混打（實驗）".to_owned(),
        checked: cfg.english,
        enabled: act && matches!(cfg.layout, 0 | 2),
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::ToggleRerank.id(),
        label: "語意校正".to_owned(),
        checked: cfg.rerank,
        enabled: act && cfg.demote_sensitive && cfg.rerank_levels_mask != 0,
    });

    if PACK_MENU_ORDER.iter().any(|&(bit, _)| (cfg.loaded_packs_mask & bit) != 0) {
        items.push(MenuEntry::Separator);
        items.push(MenuEntry::Item {
            id: ID_HEADER_LOADED_PACKS,
            label: "已開啟的詞包".to_owned(),
            checked: false,
            enabled: false,
        });
        for (idx, &(bit, name)) in PACK_MENU_ORDER.iter().enumerate() {
            if (cfg.loaded_packs_mask & bit) != 0 {
                items.push(MenuEntry::Item {
                    id: ID_PACK_BASE + idx as u32,
                    label: name.to_owned(),
                    checked: false,
                    enabled: false,
                });
            }
        }
        items.push(MenuEntry::Separator);
    }

    if cfg.app_chat_state != APP_CHAT_HIDDEN {
        let checked = match cfg.profile_mode {
            1 => true,
            2 => false,
            _ => cfg.app_chat_state == APP_CHAT_CHAT,
        };
        items.push(MenuEntry::Item {
            id: MenuCmd::ToggleThisAppChat.id(),
            label: "這個 App 用聊天設定".to_owned(),
            checked,
            enabled: act && cfg.profile_mode == 0,
        });
    }

    items.push(MenuEntry::Item {
        id: MenuCmd::OpenSettings.id(),
        label: "善解 Mini 設定…".to_owned(),
        checked: false,
        enabled: act,
    });

    items.push(MenuEntry::Item {
        id: MenuCmd::OpenClearLearning.id(),
        label: "清除選字記憶…".to_owned(),
        checked: false,
        enabled: act,
    });

    if (cfg.learning_status_flags & (LEARNING_STATUS_UNAVAILABLE | LEARNING_STATUS_CANNOT_SAVE)) != 0 {
        items.push(MenuEntry::Item {
            id: ID_STATUS_CANNOT_SAVE,
            label: "選字記憶無法存檔".to_owned(),
            checked: false,
            enabled: false,
        });
    }

    items
}

/// Allocates a non-zero, non-`TF_INVALID_COOKIE` sink cookie not currently in use (WIN-W12 S8).
pub fn alloc_cookie(next: &mut u32, is_used: impl Fn(u32) -> bool) -> Option<u32> {
    for _ in 0..=MAX_SINKS + 2 {
        let c = *next;
        *next = c.wrapping_add(1);
        if c == 0 || c == INVALID_COOKIE || is_used(c) {
            continue;
        }
        return Some(c);
    }
    None
}

/// Static tooltip text (compile-time literals only, using `IDS.profile_name` identity).
pub const fn tooltip_text(ascii: bool, simplified: bool) -> &'static str {
    if ascii {
        "善解 Mini（英文）"
    } else if simplified {
        "善解 Mini（簡體中文）"
    } else {
        "善解 Mini（中文）"
    }
}

/// Clamps a screen popup anchor point into the target monitor's work area (`rcWork`).
pub const fn clamp_menu_point(x: i32, y: i32, left: i32, top: i32, right: i32, bottom: i32) -> (i32, i32) {
    let cx = if right >= left {
        if x < left {
            left
        } else if x > right {
            right
        } else {
            x
        }
    } else {
        x
    };
    let cy = if bottom >= top {
        if y < top {
            top
        } else if y > bottom {
            bottom
        } else {
            y
        }
    } else {
        y
    };
    (cx, cy)
}

/// RAII wrapper ensuring `DestroyMenu` runs on every exit path (zero USER handle leak, S9).
pub(super) struct MenuGuard(pub(super) HMENU);
impl Drop for MenuGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: popup menu created by `CreatePopupMenu`.
            unsafe {
                let _ = DestroyMenu(self.0);
            }
        }
    }
}

/// RAII wrapper destroying a transient fallback owner window right after `TrackPopupMenuEx` returns (S9).
pub(super) struct HwndGuard(HWND);
impl Drop for HwndGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: transient hidden popup window on this thread, created by `CreateWindowExW`.
            unsafe {
                let _ = DestroyWindow(self.0);
            }
        }
    }
}

/// RAII reset guard for `LangBarButton::menu_open` so rapid right-clicks never nest modal menus.
pub(super) struct MenuOpenGuard<'a>(pub(super) &'a Cell<bool>);
impl Drop for MenuOpenGuard<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

/// Builds a native Win32 `HMENU` matching `build_menu_spec` entries.
pub(super) fn build_hmenu_from_entries(entries: &[MenuEntry]) -> Option<MenuGuard> {
    // SAFETY: creates a fresh empty popup menu handle owned by `MenuGuard`.
    let raw = unsafe { CreatePopupMenu() }.ok()?;
    if raw.is_invalid() {
        return None;
    }
    let menu = MenuGuard(raw);
    for (idx, entry) in entries.iter().enumerate() {
        let pos = u32::try_from(idx).ok()?;
        match entry {
            MenuEntry::Separator => {
                let mii = MENUITEMINFOW {
                    cbSize: std::mem::size_of::<MENUITEMINFOW>() as u32,
                    fMask: MIIM_FTYPE,
                    fType: MFT_SEPARATOR,
                    ..Default::default()
                };
                // SAFETY: `menu.0` is a valid `HMENU` and `mii.cbSize` is initialized.
                unsafe {
                    InsertMenuItemW(menu.0, pos, true, &mii).ok()?;
                }
            }
            MenuEntry::Item { id, label, checked, enabled } => {
                let mut text: Vec<u16> = label.encode_utf16().chain([0]).collect();
                let f_state = (if *checked { MFS_CHECKED } else { MFS_UNCHECKED })
                    | (if *enabled { MFS_ENABLED } else { MFS_GRAYED });
                let mii = MENUITEMINFOW {
                    cbSize: std::mem::size_of::<MENUITEMINFOW>() as u32,
                    fMask: MIIM_ID | MIIM_FTYPE | MIIM_STATE | MIIM_STRING,
                    fType: MFT_STRING,
                    fState: f_state,
                    wID: *id,
                    dwTypeData: PWSTR(text.as_mut_ptr()),
                    ..Default::default()
                };
                // SAFETY: `menu.0` is valid and `text` remains alive and NUL-terminated across `InsertMenuItemW`.
                unsafe {
                    InsertMenuItemW(menu.0, pos, true, &mii).ok()?;
                }
            }
        }
    }
    Some(menu)
}

fn is_current_thread_window(hwnd: HWND) -> bool {
    if hwnd.is_invalid() {
        return false;
    }
    // SAFETY: read-only validity and thread-ownership queries on an HWND.
    unsafe { IsWindow(Some(hwnd)).as_bool() && GetWindowThreadProcessId(hwnd, None) == GetCurrentThreadId() }
}

/// Chooses a current-thread owner `HWND` for `TrackPopupMenuEx`, falling back to a transient
/// 0x0 hidden `WS_POPUP | WS_EX_TOOLWINDOW` `STATIC` window (never `HWND_MESSAGE`).
pub(super) fn resolve_popup_owner(svc: Option<&ComObject<TextService>>) -> Option<(HWND, Option<HwndGuard>)> {
    if let Some(h) = svc.and_then(|s| s.popup_owner_hwnd()) {
        if is_current_thread_window(h) {
            return Some((h, None));
        }
    }
    // SAFETY: thread-local focus window query.
    let focus = unsafe { GetFocus() };
    if is_current_thread_window(focus) {
        return Some((focus, None));
    }
    // SAFETY: thread-local active window query.
    let active = unsafe { GetActiveWindow() };
    if is_current_thread_window(active) {
        return Some((active, None));
    }
    // SAFETY: zero-sized hidden popup window on the current thread; destroyed immediately after `TrackPopupMenuEx`.
    let transient = unsafe {
        CreateWindowExW(WS_EX_TOOLWINDOW, w!("STATIC"), PCWSTR::null(), WS_POPUP, 0, 0, 0, 0, None, None, None, None)
    }
    .ok()?;
    if transient.is_invalid() {
        return None;
    }
    Some((transient, Some(HwndGuard(transient))))
}

pub(super) fn clamp_to_monitor_work_area(pt: POINT) -> (i32, i32) {
    // SAFETY: read-only monitor lookup.
    let mon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
    if mon.is_invalid() {
        return (pt.x, pt.y);
    }
    let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
    // SAFETY: `mon` is valid and `mi.cbSize` is initialized.
    if unsafe { GetMonitorInfoW(mon, &mut mi) }.as_bool() {
        clamp_menu_point(pt.x, pt.y, mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom)
    } else {
        (pt.x, pt.y)
    }
}
