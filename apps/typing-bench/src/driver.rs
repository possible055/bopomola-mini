use crate::plan::{Plan, Sentence};
use bopomola_engine::eval::sha256;
use bopomola_winutil::fs::OwnedHandle;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{FILETIME, GENERIC_ALL, HANDLE, HWND, LPARAM, WPARAM};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, IClassFactory};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows::Win32::System::Ole::OleInitialize;
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::StationsAndDesktops::{CreateDesktopW, DESKTOP_CONTROL_FLAGS, SetThreadDesktop};
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, GetCurrentProcess, GetCurrentProcessId,
    GetCurrentThreadId, GetProcessTimes, INFINITE, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, SetWaitableTimer,
    TIMER_ALL_ACCESS,
};
use windows::Win32::UI::Accessibility::{HWINEVENTHOOK, SetWinEventHook};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    MAPVK_VK_TO_VSC, MapVirtualKeyW, SetActiveWindow, SetFocus, SetKeyboardState,
};
use windows::Win32::UI::TextServices::{
    CLSID_TF_ThreadMgr, ITfClientId, ITfContext, ITfEditRecord, ITfKeyEventSink, ITfSource, ITfTextEditSink,
    ITfTextEditSink_Impl, ITfTextInputProcessor, ITfThreadMgrEx, TF_TMAE_NOACTIVATEKEYBOARDLAYOUT,
    TF_TMAE_NOACTIVATETIP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DispatchMessageW, ES_MULTILINE, EVENT_OBJECT_IME_CHANGE, EVENT_OBJECT_IME_SHOW,
    GetWindowTextLengthW, GetWindowTextW, MSG, MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, PM_REMOVE,
    PeekMessageW, QS_ALLINPUT, SendMessageW, SetWindowTextW, TranslateMessage, WINDOW_EX_STYLE, WINDOW_STYLE,
    WINEVENT_OUTOFCONTEXT, WS_CHILD, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
};
use windows::core::{GUID, HRESULT, HSTRING, Interface, PCWSTR, Ref, implement, s, w};

const EM_SETSEL: u32 = 0x00B1;
const EM_EMPTYUNDOBUFFER: u32 = 0x00CD;
const EM_SETEDITSTYLE: u32 = 0x04CC;
const SES_USECTF: usize = 0x0001_0000;

fn win<T>(what: &'static str) -> impl FnOnce(windows::core::Error) -> Result<T, String> {
    move |e| Err(format!("{what}: {e}"))
}

/// What the application sees the text service do, the same way for every build: the text in the editor, and the
/// notification that a text service sends for accessibility each time it has drawn its candidate window.
struct Seen {
    window: HWND,
    text: RefCell<Vec<u16>>,
    text_changes: RefCell<Vec<Instant>>,
    window_draws: RefCell<Vec<Instant>>,
}

thread_local! {
    static SEEN: RefCell<Option<Rc<Seen>>> = const { RefCell::new(None) };
}

impl Seen {
    fn start_key(&self) {
        self.text_changes.borrow_mut().clear();
        self.window_draws.borrow_mut().clear();
    }

    fn check_text(&self) {
        let now = Instant::now();
        let text = window_text(self.window);
        if *self.text.borrow() != text {
            *self.text.borrow_mut() = text;
            self.text_changes.borrow_mut().push(now);
        }
    }
}

unsafe extern "system" fn candidate_window_event(
    _: HWINEVENTHOOK,
    event: u32,
    _: HWND,
    _: i32,
    _: i32,
    _: u32,
    _: u32,
) {
    if matches!(event, EVENT_OBJECT_IME_SHOW | EVENT_OBJECT_IME_CHANGE) {
        SEEN.with_borrow(|seen| {
            if let Some(seen) = seen {
                seen.window_draws.borrow_mut().push(Instant::now());
            }
        });
    }
}

#[implement(ITfTextEditSink)]
struct EditSink(Rc<Seen>);

impl ITfTextEditSink_Impl for EditSink_Impl {
    fn OnEndEdit(&self, _: Ref<ITfContext>, _: u32, _: Ref<ITfEditRecord>) -> windows::core::Result<()> {
        self.0.check_text();
        Ok(())
    }
}

fn window_text(window: HWND) -> Vec<u16> {
    // SAFETY: this thread's own live window; the buffer length bounds the copy.
    unsafe {
        let mut buf = vec![0u16; GetWindowTextLengthW(window) as usize + 1];
        let len = GetWindowTextW(window, &mut buf) as usize;
        buf.truncate(len);
        buf
    }
}

/// Handles messages while waiting, as an application's own loop does.
struct Pump(OwnedHandle);

impl Pump {
    fn new() -> Result<Self, String> {
        // SAFETY: an unnamed timer, closed on drop. High resolution leaves the system timer rate, and so the text
        // service's own timers, as they are in an ordinary application.
        let timer = unsafe {
            CreateWaitableTimerExW(None, PCWSTR::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0)
        };
        Ok(Self(OwnedHandle(timer.or_else(win("timer"))?)))
    }

    fn until(&self, due: Instant) -> Result<(), String> {
        loop {
            let mut msg = MSG::default();
            // SAFETY: a plain message loop for this thread's own windows.
            unsafe {
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            let left = due.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(());
            }
            let ticks = -((left.as_nanos() / 100) as i64).max(1);
            // SAFETY: a live timer; `ticks` is read during the call.
            unsafe {
                SetWaitableTimer(self.0.0, &ticks, 0, None, None, false).or_else(win("set timer"))?;
                MsgWaitForMultipleObjectsEx(Some(&[self.0.0]), INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
            }
        }
    }

    fn wait(&self, time: Duration) -> Result<(), String> {
        self.until(Instant::now() + time)
    }
}

pub fn cpu_ms(process: HANDLE) -> Result<f64, String> {
    let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
    // SAFETY: a live handle and four out values.
    unsafe { GetProcessTimes(process, &mut created, &mut exited, &mut kernel, &mut user) }.or_else(win("CPU time"))?;
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Ok((ticks(kernel) + ticks(user)) as f64 / 1e4)
}

struct Editor {
    window: HWND,
    context: ITfContext,
    sink: ITfKeyEventSink,
    service: ITfTextInputProcessor,
    manager: ITfThreadMgrEx,
    seen: Rc<Seen>,
}

impl Editor {
    /// Opens a rich edit control on a desktop of its own and activates the text service in it, without registering it.
    fn open(dll: &Path, clsid: u128, pump: &Pump) -> Result<Self, String> {
        let desktop = HSTRING::from(format!("BopoMolaBench{}", std::process::id()));
        // SAFETY: this thread has no windows yet; all calls run on it, with live interfaces and valid strings. The
        // desktop and the DLL stay open until the process ends.
        unsafe {
            let desktop = CreateDesktopW(&desktop, None, None, DESKTOP_CONTROL_FLAGS(0), GENERIC_ALL.0, None)
                .or_else(win("desktop"))?;
            SetThreadDesktop(desktop).or_else(win("switch desktop"))?;
            OleInitialize(None).or_else(win("COM"))?;
            let manager: ITfThreadMgrEx =
                CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER).or_else(win("text services"))?;
            let mut app = 0;
            manager
                .ActivateEx(&mut app, TF_TMAE_NOACTIVATETIP | TF_TMAE_NOACTIVATEKEYBOARDLAYOUT)
                .or_else(win("activate text services"))?;

            LoadLibraryExW(w!("Msftedit.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).or_else(win("Msftedit.dll"))?;
            let top = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("Typing bench"),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                40,
                40,
                640,
                440,
                None,
                None,
                None,
                None,
            )
            .or_else(win("window"))?;
            let window = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("RICHEDIT50W"),
                PCWSTR::null(),
                WS_CHILD | WS_VISIBLE | WINDOW_STYLE(ES_MULTILINE as u32),
                0,
                0,
                560,
                300,
                Some(top),
                None,
                None,
                None,
            )
            .or_else(win("editor"))?;
            SendMessageW(window, EM_SETEDITSTYLE, Some(WPARAM(SES_USECTF)), Some(LPARAM(SES_USECTF as isize)));
            let _ = SetActiveWindow(top);
            let _ = SetFocus(Some(window));
            pump.wait(Duration::from_millis(50))?;
            let context = manager.GetFocus().and_then(|d| d.GetTop()).or_else(win("editor text context"))?;

            let seen = Rc::new(Seen {
                window,
                text: RefCell::default(),
                text_changes: RefCell::default(),
                window_draws: RefCell::default(),
            });
            SEEN.set(Some(seen.clone()));
            let sink: ITfTextEditSink = EditSink(seen.clone()).into();
            context
                .cast::<ITfSource>()
                .and_then(|source| source.AdviseSink(&ITfTextEditSink::IID, &sink))
                .or_else(win("text notifications"))?;
            // The callback lives in the executable, not a hook DLL. Measure notification delivery on this thread.
            let hook = SetWinEventHook(
                EVENT_OBJECT_IME_SHOW,
                EVENT_OBJECT_IME_CHANGE,
                None,
                Some(candidate_window_event),
                GetCurrentProcessId(),
                GetCurrentThreadId(),
                WINEVENT_OUTOFCONTEXT,
            );
            if hook.is_invalid() {
                return Err("candidate window notifications".into());
            }

            let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
            let module = LoadLibraryExW(&HSTRING::from(dll), None, flags).or_else(win("text service DLL"))?;
            let entry = GetProcAddress(module, s!("DllGetClassObject")).ok_or("DllGetClassObject is missing")?;
            type GetClassObject =
                unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut core::ffi::c_void) -> HRESULT;
            let entry: GetClassObject = std::mem::transmute(entry);
            let clsid = GUID::from_u128(clsid);
            let mut factory = std::ptr::null_mut();
            entry(&clsid, &IClassFactory::IID, &mut factory).ok().or_else(win("class factory"))?;
            let factory = IClassFactory::from_raw(factory);
            let service: ITfTextInputProcessor = factory.CreateInstance(None).or_else(win("text service"))?;
            let id = manager.cast::<ITfClientId>().and_then(|c| c.GetClientId(&clsid)).or_else(win("client id"))?;
            service.Activate(&manager, id).or_else(win("activate the text service"))?;
            let sink = service.cast().or_else(win("key sink"))?;
            Ok(Self { window, context, sink, service, manager, seen })
        }
    }

    fn set_text(&self, text: &str) -> Result<(), String> {
        // SAFETY: this thread's own live window. Positions past the end select the end.
        unsafe {
            SetWindowTextW(self.window, &HSTRING::from(text)).or_else(win("editor text"))?;
            SendMessageW(self.window, EM_EMPTYUNDOBUFFER, None, None);
            SendMessageW(self.window, EM_SETSEL, Some(WPARAM(i32::MAX as usize)), Some(LPARAM(i32::MAX as isize)));
        }
        self.seen.check_text();
        Ok(())
    }

    fn text(&self) -> Result<String, String> {
        String::from_utf16(&window_text(self.window)).map_err(|_| "the editor holds broken text".into())
    }

    fn set_caret(&self, before: &str) {
        let pos = before.encode_utf16().count();
        // SAFETY: this thread owns the editor. Rich Edit counts a paragraph break as one UTF-16 unit.
        unsafe { SendMessageW(self.window, EM_SETSEL, Some(WPARAM(pos)), Some(LPARAM(pos as isize))) };
    }

    fn second_candidate(&self) -> Result<String, String> {
        use bopomola_protocol::ids::IDS;
        use windows::Win32::UI::TextServices::{ITfCandidateListUIElement, ITfUIElementMgr};

        let manager = self.manager.cast::<ITfUIElementMgr>().or_else(win("UI element manager"))?;
        // SAFETY: all TSF objects belong to this thread; Next receives one initialized output slot and a live count.
        unsafe {
            let elements = manager.EnumUIElements().or_else(win("enumerate UI elements"))?;
            loop {
                let mut item = [None];
                let mut count = 0;
                elements.Next(&mut item, &mut count).or_else(win("next UI element"))?;
                if count == 0 {
                    return Err("no active benchmark candidate list".into());
                }
                let element = item[0].as_ref().ok_or("missing UI element")?;
                if element.GetGUID().or_else(win("UI element GUID"))? == GUID::from_u128(IDS.ui_element_cand) {
                    let list = element.cast::<ITfCandidateListUIElement>().or_else(win("candidate list"))?;
                    let selected = list.GetString(1).or_else(win("second candidate"))?;
                    return String::from_utf16(&selected).map_err(|_| "invalid candidate UTF-16".into());
                }
            }
        }
    }

    fn press(&self, key: u16) -> Result<(), String> {
        let wparam = WPARAM(usize::from(key));
        let mut state = [0u8; 256];
        state[usize::from(key)] = 0x80;
        // SAFETY: live interfaces on their own thread; the scan code goes in bits 16 to 23.
        unsafe {
            SetKeyboardState(&state).or_else(win("set driver thread keyboard state"))?;
            let lparam = LPARAM(1 | (MapVirtualKeyW(u32::from(key), MAPVK_VK_TO_VSC) << 16) as isize);
            if !self.sink.OnTestKeyDown(&self.context, wparam, lparam).or_else(win("test key"))?.as_bool() {
                return Err("text service declined OnTestKeyDown".into());
            }
            if !self.sink.OnKeyDown(&self.context, wparam, lparam).or_else(win("key"))?.as_bool() {
                return Err("text service declined OnKeyDown after accepting OnTestKeyDown".into());
            }
            SetKeyboardState(&[0; 256]).or_else(win("release driver thread keyboard state"))
        }
    }

    fn close(self) -> Result<(), String> {
        // SAFETY: live interfaces, deactivated in the reverse order.
        unsafe {
            self.service.Deactivate().or_else(win("deactivate the text service"))?;
            self.manager.Deactivate().or_else(win("deactivate text services"))
        }
    }
}

struct Typed {
    /// `[late, handled, text, settled, window, window settled]` for each key including commit, in microseconds, with null for
    /// what the key did not change. `late` runs from the due time to the start of the key; the others run from the
    /// start of the key. `text` and `window` are the first change, `settled` and `window settled` the last.
    keys: Vec<Value>,
    committed: String,
}

fn type_sentence(editor: &Editor, pump: &Pump, sentence: &Sentence) -> Result<Typed, String> {
    editor.set_text(&sentence.left)?;
    let base = Instant::now();
    let mut open: Option<(Duration, Instant, Duration)> = None;
    let mut keys = Vec::with_capacity(sentence.keys.len());
    let mut close = |open: Option<(Duration, Instant, Duration)>| {
        if let Some((late, start, handled)) = open {
            let us = |at: Option<&Instant>| at.map(|at| (*at - start).as_micros() as u64);
            let (text, window) = (editor.seen.text_changes.borrow(), editor.seen.window_draws.borrow());
            keys.push(json!([
                late.as_micros() as u64,
                handled.as_micros() as u64,
                us(text.first()),
                us(text.last()),
                us(window.first()),
                us(window.last())
            ]));
        }
    };
    for &(key, due) in &sentence.keys {
        pump.until(base + due)?;
        close(open.take());
        editor.seen.start_key();
        let start = Instant::now();
        editor.press(key)?;
        open = Some((start - (base + due), start, start.elapsed()));
    }
    pump.wait(Duration::from_millis(50))?;
    close(open);
    let text = editor.text()?;
    let committed = text.strip_prefix(&sentence.left).ok_or("the text before the sentence changed")?.to_string();
    if committed.is_empty() {
        return Err("the text service committed no text".into());
    }
    Ok(Typed { keys, committed })
}

pub struct ContextStart {
    pub key: usize,
    pub manual: bool,
}

pub fn type_continuous(
    dll: &Path,
    layout: bopomola_engine::engine::Layout,
    settings: &bopomola_config::Settings,
    ms: u64,
) -> Result<(Value, Vec<ContextStart>), String> {
    use crate::continuous::{Commit, Edit, segments};
    use crate::simplified::{RegionalPhrases, SimplifiedConverter};
    use bopomola_engine::engine::KeyKind;
    use bopomola_protocol::ids::IDS;

    let rows = segments(layout)?;
    let converter = if settings.simplified_output {
        let dir = dll.parent().ok_or("missing benchmark kit")?;
        let mut converter =
            SimplifiedConverter::load_from_install_dir(dir).map_err(|_| "missing or invalid conversion tables")?;
        if settings.simplified_phrases {
            let phrases =
                RegionalPhrases::load_from_install_dir(dir).map_err(|_| "missing or invalid regional table")?;
            converter.replace_phrases(Some(phrases));
        }
        Some(converter)
    } else {
        None
    };
    let pump = Pump::new()?;
    let editor = Editor::open(dll, IDS.clsid, &pump)?;
    let mut caret = 0;
    let (mut manual, mut manual_exact) = (0, 0);
    let (mut exact, mut keys) = (0, 0);
    let mut context_starts = Vec::new();
    for row in &rows {
        let mut text = editor.text()?.replace("\r\n", "\r");
        match row.edit {
            Edit::Article | Edit::Field => {
                editor.set_text("")?;
                text.clear();
                caret = 0;
            }
            Edit::Next => {}
            Edit::Line | Edit::Paste(_) => {
                let insert = if let Edit::Paste(s) = row.edit { s } else { "\r" };
                text.insert_str(caret, insert);
                caret += insert.len();
                editor.set_text(&text)?;
            }
            Edit::Left(n) => {
                caret = text[..caret].char_indices().rev().nth(n - 1).ok_or("caret before field")?.0;
            }
            Edit::End => caret = text.len(),
        }
        let (before, after) = text.split_at(caret);
        if !matches!(row.edit, Edit::Next) {
            editor.set_caret(before);
        }
        if !before.is_empty() && !before.ends_with('\r') {
            context_starts.push(ContextStart { key: keys, manual: matches!(row.commit, Commit::ManualAt(_)) });
        }
        let mut picked = None;
        for (index, key) in row.keys.iter().enumerate() {
            let vk = match key.kind {
                KeyKind::Enter => 0x0D,
                KeyKind::Space => 0x20,
                KeyKind::Down => 0x28,
                KeyKind::Char => crate::plan::virtual_key(key.ch).ok_or("unmapped key")?,
                _ => return Err("unsupported key".into()),
            };
            pump.wait(Duration::from_millis(ms))?;
            if row.commit == Commit::ManualAt(index) {
                picked = Some(editor.second_candidate()?);
            }
            editor.seen.start_key();
            editor.press(vk)?;
            keys += 1;
        }
        pump.wait(Duration::from_millis(50))?;
        let actual = editor.text()?.replace("\r\n", "\r");
        let inserted = actual
            .strip_prefix(before)
            .and_then(|s| s.strip_suffix(after))
            .filter(|s| !s.is_empty())
            .ok_or("missing commit or surrounding text changed")?;
        if let Some(candidate) = picked {
            let expected = match &converter {
                Some(conv) => conv.convert(&candidate),
                None => candidate,
            };
            manual += 1;
            manual_exact += usize::from(inserted == expected);
            editor.set_text(&text)?;
            editor.set_caret(before);
            continue;
        }
        caret += inserted.len();
        let expected = if !settings.simplified_output {
            row.traditional
        } else if settings.simplified_phrases {
            row.regional
        } else {
            row.simplified
        };
        exact += usize::from(inserted == expected);
    }
    editor.close()?;
    let manual_with_left = context_starts.iter().filter(|start| start.manual).count();
    let summary = json!({
        "segments": rows.len() - manual, "keys": keys, "exact": exact,
        "segments_with_left": context_starts.len() - manual_with_left,
        "manual_exact": manual_exact, "manual": manual, "manual_with_left": manual_with_left,
    });
    Ok((summary, context_starts))
}

fn memory(process: HANDLE) -> Result<PROCESS_MEMORY_COUNTERS_EX, String> {
    let mut counters = PROCESS_MEMORY_COUNTERS_EX::default();
    let size = size_of_val(&counters) as u32;
    // SAFETY: a live handle and an out structure of the size given.
    unsafe { GetProcessMemoryInfo(process, (&raw mut counters).cast(), size) }.or_else(win("host memory"))?;
    Ok(counters)
}

pub fn drive(args: &[String]) -> Result<(), String> {
    let mut plan = Plan { dataset: PathBuf::new(), sentences: None, interval_ms: 0, seed: 0 };
    let (mut dll, mut out, mut host, mut clsid) = (PathBuf::new(), PathBuf::new(), 0u32, 0u128);
    for pair in args.chunks(2) {
        let [name, value] = pair else { return Err("drive takes option pairs".into()) };
        match name.as_str() {
            "--dll" => dll = PathBuf::from(value),
            "--out" => out = PathBuf::from(value),
            "--clsid" => clsid = value.parse().map_err(|_| "bad --clsid")?,
            "--host-pid" => host = value.parse().map_err(|_| "bad --host-pid")?,
            _ if plan.option(name, value)? => {}
            other => return Err(format!("unknown drive option: {other}")),
        }
    }
    let script = plan.script()?;
    let sentences = plan.schedule(&script)?;
    // SAFETY: a query-only handle, closed on drop.
    let host = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, host) }.or_else(win("open the host"))?;
    let host = OwnedHandle(host);

    let pump = Pump::new()?;
    let editor = Editor::open(&dll, clsid, &pump)?;

    let (warmup, measured) = sentences.split_first().ok_or("empty script")?;
    let initial = type_sentence(&editor, &pump, warmup).map_err(|e| format!("warm-up: {e}"))?;
    if script.layout == bopomola_engine::engine::Layout::Pinyin && !initial.committed.contains('气') {
        return Err("Pinyin warm-up did not confirm simplified output".into());
    }
    let first_key = initial.keys.first().ok_or("missing first warm-up key")?.clone();
    drop(initial);
    // SAFETY: the current process's pseudo handle.
    let app = unsafe { GetCurrentProcess() };
    let cpu = (cpu_ms(host.0)?, cpu_ms(app)?);
    let start = Instant::now();
    let mut rows = Vec::with_capacity(measured.len());
    let (mut commits, mut exact, mut working_sets) = (Vec::new(), Vec::new(), Vec::new());
    for (index, sentence) in measured.iter().enumerate() {
        let typed = type_sentence(&editor, &pump, sentence).map_err(|e| format!("sentence {}: {e}", index + 1))?;
        exact.push(u8::from(typed.committed == sentence.gold));
        let [a, b, c, d, ..] = sha256(typed.committed.as_bytes());
        commits.push(u32::from_be_bytes([a, b, c, d]));
        rows.push(Value::Array(typed.keys));
        working_sets.push(memory(host.0)?.WorkingSetSize);
    }
    let wall = start.elapsed();
    working_sets.sort_unstable();
    let memory = memory(host.0)?;
    let result = json!({
        "script_sha256": script.sha256,
        "first_key": first_key,
        "wall_ms": wall.as_secs_f64() * 1e3,
        "host_cpu_ms": cpu_ms(host.0)? - cpu.0,
        "app_cpu_ms": cpu_ms(app)? - cpu.1,
        "host_memory": {
            "private_bytes": memory.PrivateUsage,
            "peak_private_bytes": memory.PeakPagefileUsage,
            "working_set_bytes": working_sets[working_sets.len() / 2],
            "peak_working_set_bytes": memory.PeakWorkingSetSize,
        },
        "exact_rows": exact,
        "commit_ids": commits,
        "sentences": rows,
    });
    editor.close()?;
    std::fs::write(&out, result.to_string()).map_err(|e| format!("write {}: {e}", out.display()))
}
