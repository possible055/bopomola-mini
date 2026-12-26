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
    GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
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
use windows::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VK_TO_VSC, MapVirtualKeyW, SetActiveWindow, SetFocus};
use windows::Win32::UI::TextServices::{
    CLSID_TF_ThreadMgr, ITfClientId, ITfContext, ITfEditRecord, ITfKeyEventSink, ITfSource, ITfTextEditSink,
    ITfTextEditSink_Impl, ITfTextInputProcessor, ITfThreadMgrEx, TF_TMAE_NOACTIVATEKEYBOARDLAYOUT,
    TF_TMAE_NOACTIVATETIP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DispatchMessageW, ES_MULTILINE, EVENT_OBJECT_IME_CHANGE, EVENT_OBJECT_IME_SHOW,
    GetWindowTextLengthW, GetWindowTextW, MSG, MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, PM_REMOVE,
    PeekMessageW, QS_ALLINPUT, SendMessageW, SetWindowTextW, TranslateMessage, WINDOW_EX_STYLE, WINDOW_STYLE,
    WINEVENT_INCONTEXT, WS_CHILD, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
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
            // In context, so the callback runs before the text service's drawing call returns.
            let hook = SetWinEventHook(
                EVENT_OBJECT_IME_SHOW,
                EVENT_OBJECT_IME_CHANGE,
                Some(GetModuleHandleW(None).or_else(win("this program"))?),
                Some(candidate_window_event),
                GetCurrentProcessId(),
                GetCurrentThreadId(),
                WINEVENT_INCONTEXT,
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

    /// Hands one key to the text service as the text framework does. Returns whether the service took it.
    fn press(&self, key: u16) -> Result<bool, String> {
        let wparam = WPARAM(usize::from(key));
        // SAFETY: live interfaces on their own thread; the scan code goes in bits 16 to 23.
        unsafe {
            let lparam = LPARAM(1 | (MapVirtualKeyW(u32::from(key), MAPVK_VK_TO_VSC) << 16) as isize);
            Ok(self.sink.OnTestKeyDown(&self.context, wparam, lparam).or_else(win("test key"))?.as_bool()
                && self.sink.OnKeyDown(&self.context, wparam, lparam).or_else(win("key"))?.as_bool())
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
    /// `[late, handled, text, settled, window, window settled]` for each key and Enter, in microseconds, with null for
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
        if !editor.press(key)? {
            return Err("the text service did not take a key; is the benchmark host running?".into());
        }
        open = Some((start - (base + due), start, start.elapsed()));
    }
    pump.wait(Duration::from_millis(50))?;
    close(open);
    let text = editor.text()?;
    let committed = text.strip_prefix(&sentence.left).ok_or("the text before the sentence changed")?.to_string();
    if committed.is_empty() {
        return Err("Enter committed no text".into());
    }
    Ok(Typed { keys, committed })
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
    type_sentence(&editor, &pump, warmup)?;
    // SAFETY: the current process's pseudo handle.
    let app = unsafe { GetCurrentProcess() };
    let cpu = (cpu_ms(host.0)?, cpu_ms(app)?);
    let start = Instant::now();
    let mut rows = Vec::with_capacity(measured.len());
    let (mut commits, mut exact, mut working_sets) = (Vec::new(), Vec::new(), Vec::new());
    for sentence in measured {
        let typed = type_sentence(&editor, &pump, sentence)?;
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
