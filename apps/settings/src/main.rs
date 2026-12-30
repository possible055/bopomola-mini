#![cfg_attr(not(test), windows_subsystem = "windows")]

mod actions;
mod clear_offline;
mod data_file;
mod helpers;
mod pipe;
mod shuangpin_store;
mod update;
mod user_words;
mod user_words_page;

use bopomola_config::{
    FUZZY_ALL_MASK, HALF_PUNCT_ALL_MASK, HALF_PUNCT_ITEMS, RegistryStore, SettingKey, Settings, SettingsStore,
    SimplifiedContextMode, StoreError,
};
use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs::OwnedHandle;
use slint::{ModelRc, SharedString, Timer, TimerMode, VecModel};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

slint::include_modules!();

fn main() {
    use bopomola_winutil::{guard, token};
    use windows::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_SYSTEM32, SetDefaultDllDirectories};

    guard::install_hook();

    // SAFETY: plain constant flag call.
    unsafe {
        let _ = SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    }

    let Some(me) = token::process_facts() else {
        std::process::exit(2);
    };
    let is_service = token::is_service_account(&me.user);
    if !helpers::self_check_ok(&me, is_service, token::has_package()) {
        std::process::exit(2);
    }
    let Some(sid) = token::sid_string(&me.user) else {
        std::process::exit(2);
    };

    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let Some(mode) = helpers::parse_cli_mode(&args) else {
        std::process::exit(3);
    };

    match mode {
        helpers::CliMode::ClearLearning => {
            let _mutex = acquire_mutex(&helpers::clear_learning_mutex_name(&sid, me.session));
            if _mutex.is_none() {
                return;
            }
            run_clear_learning_dialog();
        }
        helpers::CliMode::Gui => {
            let _mutex = acquire_mutex(&helpers::mutex_name(&sid, me.session));
            if _mutex.is_none() {
                return;
            }
            if run_gui().is_err() {
                std::process::exit(1);
            }
        }
    }
}

fn acquire_mutex(name: &str) -> Option<OwnedHandle> {
    use windows::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows::Win32::System::Threading::CreateMutexW;
    use windows::Win32::UI::WindowsAndMessaging::{SW_RESTORE, SetForegroundWindow, ShowWindow};
    use windows::core::PCWSTR;

    let w: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // SAFETY: NUL-terminated mutex name.
    let h = OwnedHandle(unsafe { CreateMutexW(None, false, PCWSTR(w.as_ptr())) }.ok()?);
    // SAFETY: checking error right after `CreateMutexW`.
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        drop(h);
        if let Some(hwnd) = find_settings_hwnd() {
            // SAFETY: valid top-level HWND returned by `FindWindowW`.
            unsafe {
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetForegroundWindow(hwnd);
            }
        }
        return None;
    }
    Some(h)
}

fn run_clear_learning_dialog() {
    use windows::Win32::UI::WindowsAndMessaging::{
        IDYES, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONWARNING, MB_YESNO, MessageBoxW,
    };
    use windows::core::PCWSTR;

    let title: Vec<u16> = helpers::window_title().encode_utf16().chain([0]).collect();
    let prompt: Vec<u16> = "確定要清除所有選字記憶嗎？此操作無法復原。".encode_utf16().chain([0]).collect();
    // SAFETY: NUL-terminated strings.
    let choice =
        unsafe { MessageBoxW(None, PCWSTR(prompt.as_ptr()), PCWSTR(title.as_ptr()), MB_YESNO | MB_ICONWARNING) };
    if choice != IDYES {
        return;
    }
    let res = actions::clear_learning();
    let icon = if res.is_ok() { MB_ICONINFORMATION } else { MB_ICONERROR };
    let msg: Vec<u16> = res.message().encode_utf16().chain([0]).collect();
    // SAFETY: NUL-terminated strings.
    unsafe {
        let _ = MessageBoxW(None, PCWSTR(msg.as_ptr()), PCWSTR(title.as_ptr()), icon);
    }
}

fn find_settings_hwnd() -> Option<windows::Win32::Foundation::HWND> {
    use windows::Win32::UI::WindowsAndMessaging::FindWindowW;
    use windows::core::PCWSTR;

    let title: Vec<u16> = helpers::window_title().encode_utf16().chain([0]).collect();
    // SAFETY: NUL-terminated window title string.
    unsafe { FindWindowW(None, PCWSTR(title.as_ptr())) }.ok().filter(|h| !h.is_invalid())
}

fn apply_window_icon() {
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::GetCurrentProcessId;
    use windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindowThreadProcessId, ICON_BIG, ICON_SMALL, IMAGE_ICON, LR_SHARED, LoadImageW, SM_CXICON, SM_CXSMICON,
        SM_CYICON, SM_CYSMICON, SendMessageW, WM_SETICON,
    };
    use windows::core::PCWSTR;

    let Some(hwnd) = find_settings_hwnd() else {
        return;
    };
    let mut pid = 0u32;
    // SAFETY: valid HWND and writable pid pointer; resource ID 1 is the RT_GROUP_ICON embedded by build.rs.
    unsafe {
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid != GetCurrentProcessId() {
            return;
        }
        let Ok(module) = GetModuleHandleW(None) else {
            return;
        };
        let dpi = GetDpiForWindow(hwnd);
        let (sm_w, sm_h, big_w, big_h) = if dpi > 0 {
            (
                GetSystemMetricsForDpi(SM_CXSMICON, dpi),
                GetSystemMetricsForDpi(SM_CYSMICON, dpi),
                GetSystemMetricsForDpi(SM_CXICON, dpi),
                GetSystemMetricsForDpi(SM_CYICON, dpi),
            )
        } else {
            (16, 16, 32, 32)
        };
        let res_id = PCWSTR::from_raw(std::ptr::without_provenance(1));
        if let Ok(icon) = LoadImageW(Some(module.into()), res_id, IMAGE_ICON, sm_w, sm_h, LR_SHARED) {
            let _ = SendMessageW(hwnd, WM_SETICON, Some(WPARAM(ICON_SMALL as usize)), Some(LPARAM(icon.0 as isize)));
        }
        if let Ok(icon) = LoadImageW(Some(module.into()), res_id, IMAGE_ICON, big_w, big_h, LR_SHARED) {
            let _ = SendMessageW(hwnd, WM_SETICON, Some(WPARAM(ICON_BIG as usize)), Some(LPARAM(icon.0 as isize)));
        }
    }
}

fn pick_shuangpin_file() -> Option<String> {
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize,
    };
    use windows::Win32::UI::Shell::{FileOpenDialog, IFileOpenDialog, SIGDN_FILESYSPATH};
    use windows::core::PWSTR;

    let owner = find_settings_hwnd();
    // SAFETY: standard STA COM file-open dialog; all pointers released cleanly.
    unsafe {
        let init_ok = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let path = (|| {
            let dlg: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()?;
            dlg.Show(owner).ok()?;
            let item = dlg.GetResult().ok()?;
            let raw: PWSTR = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
            let text = raw.to_string().ok();
            CoTaskMemFree(Some(raw.0.cast()));
            text
        })();
        if init_ok {
            CoUninitialize();
        }
        path
    }
}

fn read_error_msg(err: &StoreError) -> &'static str {
    match err {
        StoreError::AccessDenied => "無法讀取登錄檔設定（權限不足或連結無效）。",
        _ => "讀取登錄檔設定失敗。",
    }
}

fn write_error_msg(err: &StoreError) -> &'static str {
    match err {
        StoreError::AccessDenied => "無法存取登錄檔設定（權限不足或連結無效）。",
        _ => "儲存設定失敗。",
    }
}

const FULL_MARKS_UNREACHABLE: &str =
    "這樣就沒有按鍵可以直接輸入「，」和「。」。請保留 Ctrl＋標點或全形的 Shift＋標點，或把反引號設為標點前導鍵。";

fn show_status(weak: &slint::Weak<SettingsWindow>, timer: &Rc<Timer>, msg: impl Into<SharedString>, is_error: bool) {
    let Some(w) = weak.upgrade() else {
        return;
    };
    w.set_status_error(is_error);
    w.set_status_bar(msg.into());
    if is_error {
        timer.stop();
    } else {
        let w_clear = weak.clone();
        timer.start(TimerMode::SingleShot, Duration::from_millis(2200), move || {
            if let Some(win) = w_clear.upgrade()
                && !win.get_status_error()
            {
                win.set_status_bar(SharedString::default());
            }
        });
    }
}

fn run_import_shuangpin(weak: &slint::Weak<SettingsWindow>, store: &dyn SettingsStore, timer: &Rc<Timer>) {
    let Some(path) = pick_shuangpin_file() else {
        if let Some(w) = weak.upgrade() {
            match store.load() {
                Ok(s) => apply_settings_to_ui(&w, &s),
                Err(e) => show_status(weak, timer, read_error_msg(&e), true),
            }
        }
        return;
    };
    let (mut msg, mut is_error) = match actions::import_shuangpin_path(&path) {
        Ok(ok) => (ok, false),
        Err(err) => (err, true),
    };
    if let Some(w) = weak.upgrade() {
        match store.load() {
            Ok(s) => apply_settings_to_ui(&w, &s),
            Err(e) if !is_error => {
                msg = read_error_msg(&e).to_owned();
                is_error = true;
            }
            Err(_) => {}
        }
        refresh_shuangpin_ui(&w);
    }
    show_status(weak, timer, msg, is_error);
}

fn spawn_refresh_host_status(weak: slint::Weak<SettingsWindow>, busy: Arc<AtomicBool>) {
    if busy.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return;
    }
    if let Some(w) = weak.upgrade() {
        w.set_learning_busy(true);
        w.set_backend_status(SharedString::from("查詢中…"));
        w.set_memory_status(SharedString::from("檢查中…"));
        w.set_memory_status_ok(false);
    }
    let busy_ui = Arc::clone(&busy);
    std::thread::spawn(move || {
        let ((status, status_ok), backend) = bopomola_winutil::guard::run(
            (("常駐服務未連線", false), "常駐服務未連線".to_owned()),
            actions::fetch_host_status,
        );
        if slint::invoke_from_event_loop(move || {
            busy_ui.store(false, Ordering::Release);
            if let Some(w) = weak.upgrade() {
                w.set_memory_status(SharedString::from(status));
                w.set_memory_status_ok(status_ok);
                w.set_backend_status(SharedString::from(backend));
                w.set_learning_busy(false);
            }
        })
        .is_err()
        {
            busy.store(false, Ordering::Release);
        }
    });
}

fn spawn_check_update(weak: slint::Weak<SettingsWindow>, busy: Arc<AtomicBool>) {
    if busy.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return;
    }
    if let Some(w) = weak.upgrade() {
        w.set_update_busy(true);
        w.set_update_show_download(false);
        w.set_update_status(SharedString::from("正在檢查…"));
    }
    let busy_ui = Arc::clone(&busy);
    std::thread::spawn(move || {
        let result = bopomola_winutil::guard::run(update::CheckResult::Unexpected, update::check);
        if slint::invoke_from_event_loop(move || {
            busy_ui.store(false, Ordering::Release);
            if let Some(w) = weak.upgrade() {
                w.set_update_status(SharedString::from(result.message()));
                w.set_update_show_download(result.offers_download());
                w.set_update_busy(false);
            }
        })
        .is_err()
        {
            busy.store(false, Ordering::Release);
        }
    });
}

fn run_gui() -> Result<(), slint::PlatformError> {
    if std::env::var_os("SLINT_BACKEND").is_none_or(|v| v.is_empty()) {
        slint::BackendSelector::new().backend_name("winit".into()).renderer_name("software".into()).select()?;
    }
    let store: Arc<dyn SettingsStore> = Arc::new(RegistryStore::new(IDS.settings_key));
    let win = SettingsWindow::new()?;
    win.set_window_title(SharedString::from(helpers::window_title()));
    win.set_app_version(SharedString::from(env!("SHANJIE_BUILD_VERSION")));

    let status_timer = Rc::new(Timer::default());

    let mut load_err: Option<StoreError> = None;
    let initial = match store.load() {
        Ok(s) => s,
        Err(e) => {
            load_err = Some(e);
            Settings::default()
        }
    };
    apply_settings_to_ui(&win, &initial);
    refresh_shuangpin_ui(&win);
    if let Err(e) = refresh_app_profiles_ui(&win, store.as_ref())
        && load_err.is_none()
    {
        load_err = Some(e);
    }
    if let Some(e) = load_err {
        show_status(&win.as_weak(), &status_timer, read_error_msg(&e), true);
    }
    let last_watched = Arc::new(std::sync::Mutex::new(initial));

    let ipc_busy = Arc::new(AtomicBool::new(false));
    spawn_refresh_host_status(win.as_weak(), Arc::clone(&ipc_busy));

    let w_watch = win.as_weak();
    let s_watch = Arc::clone(&store);
    let last_w = Arc::clone(&last_watched);
    let _watch_handle = store.watch(Box::new(move || {
        let w = w_watch.clone();
        let s = Arc::clone(&s_watch);
        let lw = Arc::clone(&last_w);
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(win) = w.upgrade() {
                let loaded = match s.load() {
                    Ok(val) => val,
                    Err(e) => {
                        win.set_status_error(true);
                        win.set_status_bar(SharedString::from(read_error_msg(&e)));
                        return;
                    }
                };
                let (refresh_sp, refresh_words) = {
                    let mut prev = lw.lock().unwrap_or_else(|e| e.into_inner());
                    let changed = (prev.affects_shuangpin(&loaded), prev.user_words_gen != loaded.user_words_gen);
                    *prev = loaded.clone();
                    changed
                };
                apply_settings_to_ui(&win, &loaded);
                if refresh_sp {
                    refresh_shuangpin_ui(&win);
                }
                if refresh_words {
                    user_words_page::refresh(&win);
                }
                if let Err(e) = refresh_app_profiles_ui(&win, s.as_ref()) {
                    win.set_status_error(true);
                    win.set_status_bar(SharedString::from(read_error_msg(&e)));
                }
            }
        });
    }));

    let s_int = Arc::clone(&store);
    let w_int = win.as_weak();
    let t_int = Rc::clone(&status_timer);
    win.on_set_int(move |key, val| {
        let mapped = match key.as_str() {
            "layout" => Some((SettingKey::Layout, val as u32)),
            "shuangpin_scheme" => {
                if val == 2 {
                    let installed = w_int.upgrade().is_some_and(|w| {
                        refresh_shuangpin_ui(&w);
                        w.get_shuangpin_custom_installed()
                    });
                    if !installed {
                        run_import_shuangpin(&w_int, s_int.as_ref(), &t_int);
                        return;
                    }
                }
                Some((SettingKey::ShuangpinScheme, val as u32))
            }
            "key_scheme" => Some((SettingKey::KeyScheme, val as u32)),
            "punct_layout" => {
                let code = match val {
                    0 => 0,
                    1 => 1,
                    _ => 3,
                };
                Some((SettingKey::PunctLayout, code))
            }
            "space_behavior" => Some((SettingKey::SpaceBehavior, val as u32)),
            "ctrl_punct" => Some((SettingKey::CtrlPunct, val as u32)),
            "shift_punct" => Some((SettingKey::ShiftPunct, val as u32)),
            "backtick_key" => Some((SettingKey::BacktickKey, val as u32)),
            "shift_letter" => Some((SettingKey::ShiftLetter, val as u32)),
            "shift_side" => Some((SettingKey::ShiftSide, val as u32)),
            "rerank_level" => Some((SettingKey::RerankLevel, val as u32)),
            "profile_mode" => Some((SettingKey::ProfileMode, val as u32)),
            "candidate_size" => Some((SettingKey::CandidateSize, val as u32)),
            "selection_keys" => Some((SettingKey::SelectionKeys, val as u32)),
            "inference_backend" => Some((SettingKey::InferenceBackend, val as u32)),
            "rerank_thread_mode" => Some((SettingKey::RerankThreadMode, val as u32)),
            "asset_mode" => Some((SettingKey::AssetMode, val as u32)),
            _ => None,
        };
        if let Some((sk, v)) = mapped {
            if let Ok(cur) = s_int.load() {
                let mut next = cur.clone();
                match sk {
                    SettingKey::CtrlPunct => next.ctrl_punct = val as u8,
                    SettingKey::ShiftPunct => next.shift_punct = val as u8,
                    SettingKey::BacktickKey => next.backtick_key = val as u8,
                    _ => {}
                }
                if next.full_marks_unreachable() && !cur.full_marks_unreachable() {
                    if let Some(w) = w_int.upgrade() {
                        apply_settings_to_ui(&w, &cur);
                    }
                    show_status(&w_int, &t_int, FULL_MARKS_UNREACHABLE, true);
                    return;
                }
            }
            match s_int.write(sk, v) {
                Ok(())
                    if matches!(
                        sk,
                        SettingKey::AssetMode | SettingKey::InferenceBackend | SettingKey::RerankThreadMode
                    ) =>
                {
                    show_status(&w_int, &t_int, "已儲存，重啟常駐服務後生效。", false)
                }
                Ok(()) => show_status(&w_int, &t_int, "已儲存設定。", false),
                Err(e) => {
                    if let Some(w) = w_int.upgrade()
                        && let Ok(cur) = s_int.load()
                    {
                        apply_settings_to_ui(&w, &cur);
                    }
                    show_status(&w_int, &t_int, write_error_msg(&e), true);
                }
            }
        }
    });

    let s_bool = Arc::clone(&store);
    let w_bool = win.as_weak();
    let t_bool = Rc::clone(&status_timer);
    win.on_set_bool(move |key, val| {
        let (sk, set_checked): (SettingKey, fn(&SettingsWindow, bool)) = match key.as_str() {
            "half_punct" => (SettingKey::HalfPunct, SettingsWindow::set_half_punct),
            "english" => (SettingKey::English, SettingsWindow::set_english),
            "english_raw_preedit" => (SettingKey::EnglishRawPreedit, SettingsWindow::set_english_raw_preedit),
            "english_lower_first" => (SettingKey::EnglishLowerFirst, SettingsWindow::set_english_lower_first),
            "english_reversal_guard" => (SettingKey::EnglishReversalGuard, SettingsWindow::set_english_reversal_guard),
            "english_key_order" => (SettingKey::EnglishKeyOrder, SettingsWindow::set_english_key_order),
            "english_overwrite" => (SettingKey::EnglishOverwrite, SettingsWindow::set_english_overwrite),
            "shift_toggle" => (SettingKey::ShiftToggle, SettingsWindow::set_shift_toggle),
            "cjk_spacing" => (SettingKey::CjkSpacing, SettingsWindow::set_cjk_spacing),
            "simplified_output" => (SettingKey::SimplifiedOutput, SettingsWindow::set_simplified_output),
            "simplified_phrases" => (SettingKey::SimplifiedPhrases, SettingsWindow::set_simplified_phrases),
            "simplified_context" => (SettingKey::SimplifiedContextMode, SettingsWindow::set_simplified_context),
            "prediction" => (SettingKey::Prediction, SettingsWindow::set_prediction),
            "browser_first_syllable" => (SettingKey::BrowserFirstSyllable, SettingsWindow::set_browser_first_syllable),
            "abbreviation" => (SettingKey::Abbreviation, SettingsWindow::set_abbreviation),
            "demote_sensitive" => (SettingKey::DemoteSensitive, SettingsWindow::set_demote_sensitive),
            "rerank" => (SettingKey::Rerank, SettingsWindow::set_rerank),
            "tone3_sandhi" => (SettingKey::Tone3Sandhi, SettingsWindow::set_tone3_sandhi),
            "pack_acg" => (SettingKey::PackAcg, SettingsWindow::set_pack_acg),
            "pack_quotes" => (SettingKey::PackQuotes, SettingsWindow::set_pack_quotes),
            "pack_it" => (SettingKey::PackIt, SettingsWindow::set_pack_it),
            "pack_meme" => (SettingKey::PackMeme, SettingsWindow::set_pack_meme),
            "pack_beauty" => (SettingKey::PackBeauty, SettingsWindow::set_pack_beauty),
            "pack_medical" => (SettingKey::PackMedical, SettingsWindow::set_pack_medical),
            "pack_legal" => (SettingKey::PackLegal, SettingsWindow::set_pack_legal),
            "pack_astro" => (SettingKey::PackAstro, SettingsWindow::set_pack_astro),
            "pack_acgmeme" => (SettingKey::PackAcgmeme, SettingsWindow::set_pack_acgmeme),
            "candidate_vertical" => (SettingKey::CandidateVertical, SettingsWindow::set_candidate_vertical),
            "candidate_forward" => (SettingKey::CandidateForward, SettingsWindow::set_candidate_forward),
            "mode_hint" => (SettingKey::ModeHint, SettingsWindow::set_mode_hint),
            "debug_trace" => (SettingKey::DebugTrace, SettingsWindow::set_debug_trace),
            _ => return,
        };
        let value = if sk == SettingKey::SimplifiedContextMode {
            let mode = if val { SimplifiedContextMode::Variants } else { SimplifiedContextMode::Off };
            mode as u32
        } else {
            u32::from(val)
        };
        match s_bool.write(sk, value) {
            Ok(()) => show_status(&w_bool, &t_bool, "已儲存設定。", false),
            Err(e) => {
                let Some(w) = w_bool.upgrade() else { return };
                match s_bool.load() {
                    Ok(cur) => {
                        apply_settings_to_ui(&w, &cur);
                        show_status(&w_bool, &t_bool, write_error_msg(&e), true);
                    }
                    Err(read_error) => {
                        set_checked(&w, !val);
                        let msg = format!("{}{}", write_error_msg(&e), read_error_msg(&read_error));
                        show_status(&w_bool, &t_bool, msg, true);
                    }
                }
            }
        }
    });

    let s_hp = Arc::clone(&store);
    let w_hp = win.as_weak();
    let t_hp = Rc::clone(&status_timer);
    win.on_toggle_half_punct_bit(move |bit, checked| {
        if !(0..27).contains(&bit) {
            return;
        }
        let bit_mask = 1u32 << (bit as u32);
        let cur = match s_hp.load() {
            Ok(s) => s.half_punct_mask,
            Err(e) => {
                show_status(&w_hp, &t_hp, read_error_msg(&e), true);
                return;
            }
        };
        let next = if checked { cur | bit_mask } else { cur & !bit_mask } & HALF_PUNCT_ALL_MASK;
        match s_hp.write(SettingKey::HalfPunctMask, next) {
            Ok(()) => {
                if let Some(w) = w_hp.upgrade() {
                    w.set_half_punct_items(build_half_punct_model(next));
                }
                show_status(&w_hp, &t_hp, "已儲存設定。", false);
            }
            Err(e) => {
                if let Some(w) = w_hp.upgrade()
                    && let Ok(s) = s_hp.load()
                {
                    apply_settings_to_ui(&w, &s);
                }
                show_status(&w_hp, &t_hp, write_error_msg(&e), true);
            }
        }
    });

    let s_fz = Arc::clone(&store);
    let w_fz = win.as_weak();
    let t_fz = Rc::clone(&status_timer);
    win.on_toggle_fuzzy_bit(move |bit, checked| {
        if !(0..6).contains(&bit) {
            return;
        }
        let bit_mask = 1u32 << (bit as u32);
        let cur = match s_fz.load() {
            Ok(s) => s.fuzzy_flags,
            Err(e) => {
                show_status(&w_fz, &t_fz, read_error_msg(&e), true);
                return;
            }
        };
        let next = if checked { cur | bit_mask } else { cur & !bit_mask } & FUZZY_ALL_MASK;
        match s_fz.write(SettingKey::FuzzyFlags, next) {
            Ok(()) => show_status(&w_fz, &t_fz, "已儲存設定。", false),
            Err(e) => {
                if let Some(w) = w_fz.upgrade()
                    && let Ok(s) = s_fz.load()
                {
                    apply_settings_to_ui(&w, &s);
                }
                show_status(&w_fz, &t_fz, write_error_msg(&e), true);
            }
        }
    });

    let s_set_app = Arc::clone(&store);
    let w_set_app = win.as_weak();
    let t_set_app = Rc::clone(&status_timer);
    win.on_set_app_profile(move |exe, mode_idx| {
        let res = actions::update_app_profile(s_set_app.as_ref(), exe.as_str(), mode_idx);
        let ok = res.is_ok();
        let refresh_err = w_set_app.upgrade().and_then(|w| refresh_app_profiles_ui(&w, s_set_app.as_ref()).err());
        match (res, refresh_err) {
            (Ok(()), None) => show_status(&w_set_app, &t_set_app, "已更新應用程式設定。", false),
            (Ok(()), Some(e)) => show_status(&w_set_app, &t_set_app, read_error_msg(&e), true),
            (Err(msg), _) => show_status(&w_set_app, &t_set_app, msg, true),
        }
        ok
    });

    let s_rm_app = Arc::clone(&store);
    let w_rm_app = win.as_weak();
    let t_rm_app = Rc::clone(&status_timer);
    win.on_remove_app_profile(move |exe| {
        let res = actions::update_app_profile(s_rm_app.as_ref(), exe.as_str(), -1);
        let refresh_err = w_rm_app.upgrade().and_then(|w| refresh_app_profiles_ui(&w, s_rm_app.as_ref()).err());
        match (res, refresh_err) {
            (Ok(()), None) => show_status(&w_rm_app, &t_rm_app, "已移除應用程式設定。", false),
            (Ok(()), Some(e)) => show_status(&w_rm_app, &t_rm_app, read_error_msg(&e), true),
            (Err(msg), _) => show_status(&w_rm_app, &t_rm_app, msg, true),
        }
    });

    let s_imp = Arc::clone(&store);
    let w_imp = win.as_weak();
    let t_imp = Rc::clone(&status_timer);
    win.on_import_shuangpin(move || {
        run_import_shuangpin(&w_imp, s_imp.as_ref(), &t_imp);
    });

    let s_rst = Arc::clone(&store);
    let w_rst = win.as_weak();
    let t_rst = Rc::clone(&status_timer);
    win.on_reset_shuangpin(move || {
        let (mut msg, mut is_err) = match actions::reset_shuangpin() {
            Ok(m) => (m, false),
            Err(m) => (m, true),
        };
        if let Some(w) = w_rst.upgrade() {
            match s_rst.load() {
                Ok(s) => apply_settings_to_ui(&w, &s),
                Err(e) if !is_err => {
                    msg = read_error_msg(&e);
                    is_err = true;
                }
                Err(_) => {}
            }
            refresh_shuangpin_ui(&w);
        }
        show_status(&w_rst, &t_rst, msg, is_err);
    });

    let w_mem = win.as_weak();
    let busy_mem = Arc::clone(&ipc_busy);
    win.on_refresh_memory_status(move || {
        spawn_refresh_host_status(w_mem.clone(), Arc::clone(&busy_mem));
    });

    let w_clr = win.as_weak();
    let busy_clr = Arc::clone(&ipc_busy);
    win.on_clear_learning(move || {
        if busy_clr.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return;
        }
        if let Some(w) = w_clr.upgrade() {
            w.set_learning_busy(true);
            w.set_action_feedback(SharedString::from("正在清除選字記憶…"));
        }
        let weak = w_clr.clone();
        let busy_t = Arc::clone(&busy_clr);
        let busy_ui = Arc::clone(&busy_clr);
        std::thread::spawn(move || {
            let (res, ((status, status_ok), backend)) = bopomola_winutil::guard::run(
                (actions::ClearResult::Failed, (("常駐服務未連線", false), "常駐服務未連線".to_owned())),
                || (actions::clear_learning(), actions::fetch_host_status()),
            );
            let msg = res.message();
            if slint::invoke_from_event_loop(move || {
                busy_ui.store(false, Ordering::Release);
                if let Some(w) = weak.upgrade() {
                    w.set_action_feedback(SharedString::from(msg));
                    w.set_backend_status(SharedString::from(backend));
                    w.set_memory_status(SharedString::from(status));
                    w.set_memory_status_ok(status_ok);
                    w.set_learning_busy(false);
                }
            })
            .is_err()
            {
                busy_t.store(false, Ordering::Release);
            }
        });
    });

    let w_update = win.as_weak();
    let update_busy = Arc::new(AtomicBool::new(false));
    win.on_check_update(move || {
        spawn_check_update(w_update.clone(), Arc::clone(&update_busy));
    });

    user_words_page::connect(&win, &status_timer);

    let _ = slint::invoke_from_event_loop(apply_window_icon);
    win.run()
}

fn build_half_punct_model(mask: u32) -> ModelRc<HalfPunctItem> {
    let items: Vec<HalfPunctItem> = HALF_PUNCT_ITEMS
        .iter()
        .map(|&(bit, label)| HalfPunctItem {
            bit: i32::from(bit),
            label: SharedString::from(label),
            checked: (mask & (1u32 << bit)) != 0,
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn refresh_shuangpin_ui(win: &SettingsWindow) {
    let (installed, label) = actions::installed_shuangpin_state();
    win.set_shuangpin_custom_installed(installed);
    win.set_shuangpin_status(SharedString::from(label));
}

fn apply_settings_to_ui(win: &SettingsWindow, s: &Settings) {
    win.set_layout_idx(i32::from(s.layout));
    win.set_shuangpin_scheme_idx(i32::from(s.shuangpin_scheme));
    win.set_key_scheme_idx(i32::from(s.key_scheme));
    win.set_punct_layout_idx(match s.punct_layout {
        1 => 1,
        3 => 2,
        _ => 0,
    });
    win.set_space_behavior_idx(i32::from(s.space_behavior));
    win.set_ctrl_punct_idx(i32::from(s.ctrl_punct));
    win.set_shift_punct_idx(i32::from(s.shift_punct));
    win.set_backtick_key_idx(i32::from(s.backtick_key));
    win.set_backtick_leads(s.full_marks_unreachable());
    win.set_shift_letter_idx(i32::from(s.shift_letter));
    win.set_english_lower_first(s.english_lower_first);
    win.set_half_punct(s.half_punct);
    win.set_half_punct_items(build_half_punct_model(s.half_punct_mask));
    win.set_english(s.english);
    win.set_english_raw_preedit(s.english_raw_preedit);
    win.set_english_reversal_guard(s.english_reversal_guard);
    win.set_english_key_order(s.english_key_order);
    win.set_english_overwrite(s.english_overwrite);
    win.set_shift_toggle(s.shift_toggle);
    win.set_shift_side_idx(i32::from(s.shift_side));
    win.set_cjk_spacing(s.cjk_spacing);
    win.set_simplified_output(s.simplified_output);
    win.set_simplified_phrases(s.simplified_phrases);
    win.set_simplified_context(s.simplified_context_mode != SimplifiedContextMode::Off);
    win.set_rerank_thread_mode_idx(i32::from(s.rerank_thread_mode));
    win.set_inference_backend_idx(i32::from(s.inference_backend));
    win.set_asset_mode_idx(i32::from(s.asset_mode));
    win.set_debug_trace(s.debug_trace);

    win.set_prediction(s.prediction);
    win.set_browser_first_syllable(s.browser_first_syllable);
    win.set_abbreviation(s.abbreviation);
    win.set_demote_sensitive(s.demote_sensitive);
    win.set_rerank(s.rerank);
    win.set_rerank_level_idx(i32::from(s.rerank_level));
    win.set_tone3_sandhi(s.tone3_sandhi);
    win.set_fuzzy_en_eng((s.fuzzy_flags & (1 << 0)) != 0);
    win.set_fuzzy_zh_z((s.fuzzy_flags & (1 << 1)) != 0);
    win.set_fuzzy_ch_c((s.fuzzy_flags & (1 << 2)) != 0);
    win.set_fuzzy_sh_s((s.fuzzy_flags & (1 << 3)) != 0);
    win.set_fuzzy_adjacent((s.fuzzy_flags & (1 << 4)) != 0);
    win.set_fuzzy_one_sym((s.fuzzy_flags & (1 << 5)) != 0);
    win.set_profile_mode_idx(i32::from(s.profile_mode));
    win.set_pack_acg(s.pack_acg);
    win.set_pack_quotes(s.pack_quotes);
    win.set_pack_it(s.pack_it);
    win.set_pack_meme(s.pack_meme);
    win.set_pack_beauty(s.pack_beauty);
    win.set_pack_medical(s.pack_medical);
    win.set_pack_legal(s.pack_legal);
    win.set_pack_astro(s.pack_astro);
    win.set_pack_acgmeme(s.pack_acgmeme);

    win.set_candidate_vertical(s.candidate_vertical);
    win.set_candidate_forward(s.candidate_forward);
    win.set_candidate_size_idx(i32::from(s.candidate_size));
    win.set_selection_keys_idx(i32::from(s.selection_keys));
    win.set_mode_hint(s.mode_hint);
}

fn refresh_app_profiles_ui(win: &SettingsWindow, store: &dyn SettingsStore) -> Result<(), StoreError> {
    let entries: Vec<AppProfileEntry> = store
        .app_profiles()?
        .into_iter()
        .map(|(exe, mode)| AppProfileEntry {
            exe: SharedString::from(exe),
            mode_label: SharedString::from(if mode == 0 { "聊天" } else { "書面" }),
        })
        .collect();
    win.set_app_profiles(ModelRc::new(VecModel::from(entries)));
    Ok(())
}
