mod icon;
mod menu;
#[cfg(test)]
mod tests;
mod theme;

pub use icon::{icon_cache_key, icon_glyph};
pub use menu::{
    INVALID_COOKIE, LearningPause, MAX_SINKS, MenuCmd, MenuEntry, MenuInputs, SYSTEM_RID, alloc_cookie,
    build_menu_spec, clamp_menu_point, may_register_langbar, tooltip_text,
};
pub use theme::{process_may_register_langbar, system_uses_light_theme};

use crate::com::dll;
use crate::com::service::TextService;
use crate::com::settings_launch;
use crate::guard;
use crate::guids::{CLSID_SHANJIE, PROFILE_NAME};
use crate::link::client;
use crate::token;
use icon::{create_hicon_from_bgra, icon_pixel_size, render_icon_bgra};
use menu::{MenuOpenGuard, build_hmenu_from_entries, clamp_to_monitor_work_area, resolve_popup_owner};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::HBITMAP;
use windows::Win32::UI::TextServices::{
    GUID_LBI_INPUTMODE, ITfLangBarItem_Impl, ITfLangBarItemButton, ITfLangBarItemButton_Impl, ITfLangBarItemSink,
    ITfMenu, ITfSource, ITfSource_Impl, TF_INVALID_COOKIE, TF_LANGBARITEMINFO, TF_LBI_CLK_LEFT, TF_LBI_CLK_RIGHT,
    TF_LBI_ICON, TF_LBI_STATUS, TF_LBI_STATUS_HIDDEN, TF_LBI_STYLE_BTN_BUTTON, TF_LBI_STYLE_SHOWNINTRAY,
    TF_LBI_TOOLTIP, TF_LBMENUF_CHECKED, TF_LBMENUF_GRAYED, TF_LBMENUF_SEPARATOR, TfLBIClick,
};
use windows::Win32::UI::WindowsAndMessaging::{
    HICON, PostMessageW, SetForegroundWindow, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_LEFTBUTTON, TPM_NONOTIFY,
    TPM_RETURNCMD, TrackPopupMenuEx, WM_NULL,
};
use windows::core::{BOOL, BSTR, GUID, HRESULT};
use windows_core::{ComObject, Error, IUnknown, IUnknownImpl, Interface, Ref, Result, implement};

const _: () = {
    assert!(SYSTEM_RID == token::SYSTEM_RID);
    assert!(INVALID_COOKIE == TF_INVALID_COOKIE);
};

/// `CONNECT_E_NOCONNECTION` (`0x80040200`), `CONNECT_E_ADVISELIMIT` (`0x80040201`), `CONNECT_E_CANNOTCONNECT` (`0x80040202`).
const CONNECT_E_NOCONNECTION: HRESULT = HRESULT(0x8004_0200u32 as i32);
const CONNECT_E_ADVISELIMIT: HRESULT = HRESULT(0x8004_0201u32 as i32);
const CONNECT_E_CANNOTCONNECT: HRESULT = HRESULT(0x8004_0202u32 as i32);

type PixelCacheEntry = ((i32, bool, bool, bool), Vec<u8>);

struct LangBarState {
    svc: Option<ComObject<TextService>>,
    active: bool,
    detached: bool,
    ascii: bool,
    simplified: bool,
    light_theme: bool,
    sinks: Vec<(u32, ITfLangBarItemSink)>,
    next_cookie: u32,
    /// Pure heap byte cache `(size, ascii, simplified, light_theme) -> BGRA bytes` (holds ZERO GDI handles).
    pixel_cache: Option<PixelCacheEntry>,
}

static ATTEMPTED: AtomicBool = AtomicBool::new(false);

/// Returns `true` once the thread-local `ACTIVE_LANGBAR` slot has been touched (guards `DllCanUnloadNow` against unloading while a TLS destructor is registered).
pub(crate) fn attempted() -> bool {
    ATTEMPTED.load(Ordering::Acquire)
}

thread_local! {
    /// Active `LangBarButton` on this UI thread for `WM_SETTINGCHANGE` theme updates; cleared on `detach()`.
    static ACTIVE_LANGBAR: RefCell<Option<ComObject<LangBarButton>>> = const { RefCell::new(None) };
}

#[implement(ITfLangBarItemButton, ITfSource)]
pub struct LangBarButton {
    state: RefCell<LangBarState>,
    menu_open: Cell<bool>,
}

impl LangBarButton {
    pub fn new(svc: ComObject<TextService>, initial_ascii: bool, initial_simplified: bool) -> Self {
        dll::OBJECTS.fetch_add(1, Ordering::AcqRel);
        Self {
            state: RefCell::new(LangBarState {
                svc: Some(svc),
                active: true,
                detached: false,
                ascii: initial_ascii,
                simplified: initial_simplified,
                light_theme: system_uses_light_theme(),
                sinks: Vec::new(),
                next_cookie: 1,
                pixel_cache: None,
            }),
            menu_open: Cell::new(false),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_standalone_for_test(initial_ascii: bool, initial_simplified: bool, light_theme: bool) -> Self {
        dll::OBJECTS.fetch_add(1, Ordering::AcqRel);
        Self {
            state: RefCell::new(LangBarState {
                svc: None,
                active: true,
                detached: false,
                ascii: initial_ascii,
                simplified: initial_simplified,
                light_theme,
                sinks: Vec::new(),
                next_cookie: 1,
                pixel_cache: None,
            }),
            menu_open: Cell::new(false),
        }
    }
}

impl Drop for LangBarButton {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.try_borrow_mut() {
            st.detached = true;
            st.active = false;
            st.svc = None;
            st.sinks.clear();
            st.pixel_cache = None;
        }
        dll::OBJECTS.fetch_sub(1, Ordering::AcqRel);
    }
}

impl LangBarButton_Impl {
    /// Records this button as the thread's active button for `WM_SETTINGCHANGE` notifications.
    pub fn register_thread_active(&self) {
        ATTEMPTED.store(true, Ordering::Release);
        let obj = self.to_object();
        let _ = ACTIVE_LANGBAR.try_with(|c| {
            if let Ok(mut slot) = c.try_borrow_mut() {
                *slot = Some(obj);
            }
        });
    }

    /// Detaches this button from `TextService`, clears all sinks & cached pixels, and removes the
    /// thread-local reference (breaks reference cycles cleanly, WIN-W12 S9).
    pub fn detach(&self) {
        ATTEMPTED.store(true, Ordering::Release);
        let my_ptr = self as *const Self as usize;
        let _ = ACTIVE_LANGBAR.try_with(|c| {
            if let Ok(mut slot) = c.try_borrow_mut()
                && slot.as_ref().is_some_and(|b| (&**b as *const Self as usize) == my_ptr)
            {
                *slot = None;
            }
        });
        // Drop any COM references (svc, sinks) AFTER releasing `self.state` borrow to prevent re-entrant borrow panics.
        let (old_svc, old_sinks) = match self.state.try_borrow_mut() {
            Ok(mut st) => {
                st.detached = true;
                st.active = false;
                st.pixel_cache = None;
                (st.svc.take(), std::mem::take(&mut st.sinks))
            }
            Err(_) => (None, Vec::new()),
        };
        drop(old_sinks);
        drop(old_svc);
    }

    fn is_live(&self) -> bool {
        let Ok(st) = self.state.try_borrow() else {
            return false;
        };
        if !st.active || st.detached {
            return false;
        }
        st.svc.as_ref().is_none_or(|svc| svc.is_active())
    }

    /// Notifies all advised `ITfLangBarItemSink`s with ZERO `RefCell` borrows held (S8 re-entrancy safe).
    pub fn notify_update(&self, flags: u32) {
        let sinks: Vec<ITfLangBarItemSink> = {
            let Ok(st) = self.state.try_borrow() else {
                return;
            };
            if !st.active || st.detached {
                return;
            }
            st.sinks.iter().map(|(_, s)| s.clone()).collect()
        };
        for sink in sinks {
            // SAFETY: live COM sink advised via `ITfSource::AdviseSink`; zero RefCell borrow held.
            unsafe {
                let _ = sink.OnUpdate(flags);
            }
        }
    }

    /// Zero-syscall read of cached `simplified` state when active and not detached.
    pub fn cached_simplified(&self) -> Option<bool> {
        let st = self.state.try_borrow().ok()?;
        (st.active && !st.detached).then_some(st.simplified)
    }

    /// Updates mode (`ascii`, `simplified`) and re-checks `SystemUsesLightTheme`; notifies TSF iff changed (zero borrow held across `OnUpdate`).
    pub fn sync_state(&self, ascii: bool, simplified: bool, force_notify: bool) {
        let light = system_uses_light_theme();
        let changed = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            if !st.active || st.detached {
                return;
            }
            let diff = st.ascii != ascii || st.simplified != simplified || st.light_theme != light;
            st.ascii = ascii;
            st.simplified = simplified;
            st.light_theme = light;
            diff
        };
        if changed || force_notify {
            self.notify_update(TF_LBI_ICON | TF_LBI_TOOLTIP | TF_LBI_STATUS);
        }
    }

    /// Re-checks `SystemUsesLightTheme` and fires `OnUpdate(TF_LBI_ICON)` if the taskbar theme flipped.
    pub fn refresh_theme(&self) {
        let light = system_uses_light_theme();
        let changed = {
            let Ok(mut st) = self.state.try_borrow_mut() else {
                return;
            };
            if !st.active || st.detached {
                return;
            }
            let diff = st.light_theme != light;
            st.light_theme = light;
            diff
        };
        if changed {
            self.notify_update(TF_LBI_ICON);
        }
    }

    /// Refreshes host config and builds the ordered menu spec with ZERO `RefCell` borrows held across pipe/COM calls (S8).
    fn collect_menu_entries(&self) -> Vec<MenuEntry> {
        let svc = self.state.try_borrow().ok().and_then(|st| st.svc.clone());
        // Refresh host config (40 ms timeout, never trips key breaker; §1.2).
        if client::ready() {
            client::get_config();
        }
        let cfg = client::config().or_else(client::last_config).unwrap_or_default();
        let learning_pause = svc.as_ref().map_or(LearningPause::None, |s| s.sample_learning_pause_for_menu());
        let full_width = svc.as_ref().is_some_and(|s| s.full_width_for_menu());
        build_menu_spec(&cfg, MenuInputs { learning_pause, full_width, may_menu_action: client::may_menu_action() })
    }

    /// Shared command dispatcher for `InitMenu`/`OnMenuSelect` and `OnClick(TF_LBI_CLK_RIGHT)` (S2, S8).
    fn dispatch_menu_cmd(&self, wid: u32) {
        if !self.is_live() {
            return;
        }
        let Some(cmd) = MenuCmd::from_id(wid) else {
            return;
        };
        if !client::may_menu_action() {
            return;
        }
        // The background host cannot give Settings the foreground, so it launches only for callers the token gate refuses.
        if cmd == MenuCmd::OpenSettings && settings_launch::can_launch_settings() {
            let _ = settings_launch::launch_settings();
            return;
        }
        let svc = self.state.try_borrow().ok().and_then(|st| st.svc.clone());
        let Some(action) = cmd.to_proto_action() else {
            if let Some(svc) = svc {
                svc.toggle_full_width_from_menu();
            }
            return;
        };
        // Zero RefCell borrow held across 40 ms pipe round-trip (S8).
        if client::menu_action(action).is_some() {
            if let Some(svc) = svc {
                svc.sync_langbar_icon(true);
            } else {
                self.notify_update(TF_LBI_ICON | TF_LBI_TOOLTIP);
            }
        }
    }

    /// Shows the native Win32 popup menu on `OnClick(TF_LBI_CLK_RIGHT)` for Windows 10/11 taskbar `InputIndicator` (WIN-W12 §1.2).
    fn show_popup_menu(&self, pt: POINT) -> Result<()> {
        if self.menu_open.replace(true) {
            return Ok(());
        }
        let _open_guard = MenuOpenGuard(&self.menu_open);

        let entries = self.collect_menu_entries();
        let Some(menu) = build_hmenu_from_entries(&entries) else {
            return Ok(());
        };
        let svc = self.state.try_borrow().ok().and_then(|st| st.svc.clone());
        let Some((owner, transient_owner)) = resolve_popup_owner(svc.as_ref()) else {
            return Ok(());
        };
        drop(svc);

        let (x, y) = clamp_to_monitor_work_area(pt);
        let flags = (TPM_NONOTIFY | TPM_RETURNCMD | TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_LEFTBUTTON).0;
        // SAFETY: Win32 KB135788 foreground + `WM_NULL` pattern around `TrackPopupMenuEx`;
        // zero `RefCell` borrows held across the modal message loop.
        let cmd_id = unsafe {
            let _ = SetForegroundWindow(owner);
            let ret = TrackPopupMenuEx(menu.0, flags, x, y, owner, None);
            let _ = PostMessageW(Some(owner), WM_NULL, WPARAM(0), LPARAM(0));
            ret.0
        };
        drop(menu);
        drop(transient_owner);

        if !self.is_live() {
            return Ok(());
        }
        self.refresh_theme();
        if cmd_id > 0 {
            self.dispatch_menu_cmd(cmd_id as u32);
        }
        Ok(())
    }
}

/// Invoked by candidate / mode-hint windows on `WM_SETTINGCHANGE` to refresh taskbar icon contrast live.
pub fn notify_theme_changed_on_thread() {
    ATTEMPTED.store(true, Ordering::Release);
    let btn = ACTIVE_LANGBAR.try_with(|c| c.try_borrow().ok().and_then(|s| s.clone())).ok().flatten();
    if let Some(btn) = btn {
        btn.refresh_theme();
    }
}

impl ITfLangBarItem_Impl for LangBarButton_Impl {
    // COM trait signature generated by windows-core is safe despite raw out-pointer.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn GetInfo(&self, pinfo: *mut TF_LANGBARITEMINFO) -> Result<()> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            if pinfo.is_null() {
                return Err(Error::from_hresult(E_POINTER));
            }
            let mut desc = [0u16; 32];
            for (i, u) in PROFILE_NAME.encode_utf16().take(31).enumerate() {
                desc[i] = u;
            }
            let info = TF_LANGBARITEMINFO {
                clsidService: CLSID_SHANJIE,
                guidItem: GUID_LBI_INPUTMODE,
                dwStyle: TF_LBI_STYLE_SHOWNINTRAY | TF_LBI_STYLE_BTN_BUTTON,
                ulSort: 0,
                szDescription: desc,
            };
            // SAFETY: `pinfo` checked non-null; TSF passes a writable `TF_LANGBARITEMINFO` out pointer.
            unsafe {
                *pinfo = info;
            }
            Ok(())
        })
    }

    fn GetStatus(&self) -> Result<u32> {
        guard::com(|| {
            if !self.is_live() {
                return Ok(TF_LBI_STATUS_HIDDEN);
            }
            Ok(0)
        })
    }

    fn Show(&self, _fshow: BOOL) -> Result<()> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            Ok(())
        })
    }

    fn GetTooltipString(&self) -> Result<BSTR> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            let (ascii, simplified) = {
                let st = self.state.try_borrow().map_err(|_| guard::fail())?;
                (st.ascii, st.simplified)
            };
            Ok(BSTR::from(tooltip_text(ascii, simplified)))
        })
    }
}

impl ITfLangBarItemButton_Impl for LangBarButton_Impl {
    fn OnClick(&self, click: TfLBIClick, pt: &POINT, _prcarea: *const RECT) -> Result<()> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            if click == TF_LBI_CLK_LEFT {
                // Clone `svc` and drop `self.state` borrow BEFORE calling into `TextService` / TSF / pipe (S8).
                let svc = {
                    let st = self.state.try_borrow().map_err(|_| guard::fail())?;
                    st.svc.clone()
                };
                if let Some(svc) = svc {
                    svc.toggle_ascii_from_langbar();
                }
                return Ok(());
            }
            if click == TF_LBI_CLK_RIGHT {
                return self.show_popup_menu(*pt);
            }
            Ok(())
        })
    }

    fn InitMenu(&self, pmenu: Ref<'_, ITfMenu>) -> Result<()> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            let menu = pmenu.ok()?.clone();
            let entries = self.collect_menu_entries();
            for entry in entries {
                match entry {
                    MenuEntry::Separator => {
                        // SAFETY: live `ITfMenu`, separator entry takes empty text and null submenu pointer.
                        unsafe {
                            let _ = menu.AddMenuItem(
                                0,
                                TF_LBMENUF_SEPARATOR,
                                HBITMAP::default(),
                                HBITMAP::default(),
                                &[],
                                std::ptr::null_mut(),
                            );
                        }
                    }
                    MenuEntry::Item { id, label, checked, enabled } => {
                        let mut flags = 0u32;
                        if checked {
                            flags |= TF_LBMENUF_CHECKED;
                        }
                        if !enabled {
                            flags |= TF_LBMENUF_GRAYED;
                        }
                        let text: Vec<u16> = label.encode_utf16().collect();
                        // SAFETY: live `ITfMenu` and live UTF-16 slice (not NUL-terminated; `AddMenuItem` passes length).
                        unsafe {
                            let _ = menu.AddMenuItem(
                                id,
                                flags,
                                HBITMAP::default(),
                                HBITMAP::default(),
                                &text,
                                std::ptr::null_mut(),
                            );
                        }
                    }
                }
            }
            self.refresh_theme();
            Ok(())
        })
    }

    fn OnMenuSelect(&self, wid: u32) -> Result<()> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            self.dispatch_menu_cmd(wid);
            Ok(())
        })
    }

    fn GetIcon(&self) -> Result<HICON> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            let size = icon_pixel_size();
            let light = system_uses_light_theme();
            let (ascii, simplified, cached_pixels) = {
                let mut st = self.state.try_borrow_mut().map_err(|_| guard::fail())?;
                st.light_theme = light;
                let key = icon_cache_key(size, st.ascii, st.simplified, light);
                let hit = st.pixel_cache.as_ref().and_then(|(k, v)| (*k == key).then(|| v.clone()));
                (st.ascii, st.simplified, hit)
            };
            let pixels = match cached_pixels {
                Some(p) => p,
                None => {
                    let rendered = render_icon_bgra(size, ascii, simplified, light).ok_or_else(guard::fail)?;
                    if let Ok(mut st) = self.state.try_borrow_mut()
                        && !st.detached
                    {
                        st.pixel_cache = Some((icon_cache_key(size, ascii, simplified, light), rendered.clone()));
                    }
                    rendered
                }
            };
            create_hicon_from_bgra(size, &pixels).ok_or_else(guard::fail)
        })
    }

    fn GetText(&self) -> Result<BSTR> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            let (ascii, simplified) = {
                let st = self.state.try_borrow().map_err(|_| guard::fail())?;
                (st.ascii, st.simplified)
            };
            Ok(BSTR::from(icon_glyph(ascii, simplified)))
        })
    }
}

impl ITfSource_Impl for LangBarButton_Impl {
    // COM trait signature generated by windows-core is safe despite raw GUID pointer.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn AdviseSink(&self, riid: *const GUID, punk: Ref<'_, IUnknown>) -> Result<u32> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            if riid.is_null() {
                return Err(Error::from_hresult(E_INVALIDARG));
            }
            // SAFETY: checked non-null above.
            if unsafe { *riid } != ITfLangBarItemSink::IID {
                return Err(Error::from_hresult(CONNECT_E_CANNOTCONNECT));
            }
            let unk = punk.ok()?;
            let sink: ITfLangBarItemSink = unk.cast().map_err(|_| Error::from_hresult(E_NOINTERFACE))?;
            let mut st = self.state.try_borrow_mut().map_err(|_| guard::fail())?;
            if !st.active || st.detached {
                return Err(Error::from_hresult(E_FAIL));
            }
            if st.sinks.len() >= MAX_SINKS {
                return Err(Error::from_hresult(CONNECT_E_ADVISELIMIT));
            }
            let used = |c: u32| st.sinks.iter().any(|(k, _)| *k == c);
            let mut next = st.next_cookie;
            let cookie = alloc_cookie(&mut next, used).ok_or_else(|| Error::from_hresult(CONNECT_E_ADVISELIMIT))?;
            st.next_cookie = next;
            st.sinks.push((cookie, sink));
            Ok(cookie)
        })
    }

    fn UnadviseSink(&self, dwcookie: u32) -> Result<()> {
        guard::com(|| {
            if !self.is_live() {
                return Err(Error::from_hresult(E_FAIL));
            }
            if dwcookie == 0 || dwcookie == TF_INVALID_COOKIE {
                return Err(Error::from_hresult(CONNECT_E_NOCONNECTION));
            }
            let removed = {
                let mut st = self.state.try_borrow_mut().map_err(|_| guard::fail())?;
                if let Some(pos) = st.sinks.iter().position(|(k, _)| *k == dwcookie) {
                    Some(st.sinks.remove(pos))
                } else {
                    None
                }
            };
            // Drop sink interface outside `self.state` borrow.
            if removed.is_some() {
                drop(removed);
                Ok(())
            } else {
                Err(Error::from_hresult(CONNECT_E_NOCONNECTION))
            }
        })
    }
}
