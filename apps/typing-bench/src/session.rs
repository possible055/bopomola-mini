use crate::driver::cpu_ms;
use crate::plan::Plan;
use bopomola_config::{RegistryStore, SettingKey, Settings, SettingsStore};
use bopomola_engine::engine::Layout;
use bopomola_engine::eval::sha256_hex;
use bopomola_engine::script::{Script, bench_data_sha256, bench_file_sha256};
use bopomola_protocol::ids::IDS;
use bopomola_winutil::{fs as winfs, token};
use serde_json::{Map, Value, json};
use std::fs;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_BASIC_LIMIT_INFORMATION,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows::Win32::System::Pipes::WaitNamedPipeW;
use windows::Win32::System::Threading::{CREATE_NO_WINDOW, GetCurrentProcess};
use windows::core::{HSTRING, PCWSTR};

const HOST_START: Duration = Duration::from_secs(60);
const TRACE_END: Duration = Duration::from_secs(5);
const NO_LEARNING: &str = "BOPOMOLA_BENCH_NO_LEARNING";
/// Upstream's host opens its pipe before it loads its data, so a host is ready once it has used no CPU time for this long.
const HOST_IDLE: Duration = Duration::from_secs(1);
/// Settings an arm may vary, reported apart from the settings that both arms share.
const FACTORS: [SettingKey; 3] = [SettingKey::InferenceBackend, SettingKey::RerankThreadMode, SettingKey::AssetMode];

/// Where a build keeps what a run touches. Both are benchmark identities, apart from any installed product.
struct Product {
    clsid: u128,
    host_exe: &'static str,
    tip_dll: &'static str,
    pipe_prefix: &'static str,
    settings_key: &'static str,
    data_dir: &'static str,
}

const MINI: Product = Product {
    clsid: IDS.clsid,
    host_exe: IDS.host_exe,
    tip_dll: IDS.tip_dll,
    pipe_prefix: IDS.pipe_prefix,
    settings_key: IDS.settings_key,
    data_dir: IDS.data_dir,
};

/// The identity that `apps/upstream-bench/typing-bench.patch` gives upstream's development build.
const UPSTREAM: Product = Product {
    clsid: 0x3e71b7b0_e549_4c6e_b73b_36ddce57fb30,
    host_exe: "shanjie-host.exe",
    tip_dll: "shanjie_tip.dll",
    pipe_prefix: "shanjie-bench-",
    settings_key: r"Software\shanjie-bench",
    data_dir: "shanjie-bench",
};

struct Arm {
    name: char,
    product: &'static Product,
    engine: Option<&'static str>,
    kit: PathBuf,
    settings: Settings,
    learning: bool,
    build_sha256: String,
}

impl Arm {
    fn parse(name: char, spec: &str, kit: &Path, profile: u8, learning: bool) -> Result<Self, String> {
        let mut settings = Settings { profile_mode: profile, debug_trace: true, ..Settings::default() };
        let mut kit = kit.to_path_buf();
        let mut mini_only = None;
        for part in spec.split(',').filter(|p| !p.is_empty()) {
            if part.starts_with("backend=") || part.starts_with("threads=") {
                mini_only = Some(part);
            }
            match part.split_once('=') {
                Some(("backend", "onednn")) => settings.inference_backend = 0,
                Some(("backend", "rust" | "plain")) => settings.inference_backend = 1,
                Some(("backend", "int8")) => settings.inference_backend = 2,
                Some(("threads", "1")) => settings.rerank_thread_mode = 0,
                Some(("threads", "2")) => settings.rerank_thread_mode = 1,
                Some(("asset", "memory")) => settings.asset_mode = 0,
                Some(("asset", "speed")) => settings.asset_mode = 1,
                Some(("kit", dir)) => kit = std::path::absolute(dir).map_err(|e| format!("kit {dir:?}: {e}"))?,
                _ => return Err(format!("invalid setting {part:?} for --{name}")),
            }
        }
        let (product, engine) = if kit.join(UPSTREAM.host_exe).is_file() {
            if let Some(part) = mini_only {
                return Err(format!("upstream has no {part:?} setting"));
            }
            let path = kit.join("version.txt");
            let version = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let engine = match version.trim_end() {
                "v1.3.2" => "upstream v1.3.2",
                "v1.4.0" => "upstream v1.4.0",
                _ => return Err(format!("unsupported upstream version in {}", path.display())),
            };
            settings.inference_backend = 1;
            // Upstream's default. An asset= in the spec replaces it.
            if !spec.contains("asset=") {
                settings.asset_mode = 0;
            }
            (&UPSTREAM, Some(engine))
        } else {
            (&MINI, None)
        };
        let mut build = Vec::new();
        for file in [product.host_exe, product.tip_dll] {
            let path = kit.join(file);
            let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let mark = product.pipe_prefix.as_bytes();
            if !bytes.windows(mark.len()).any(|w| w == mark) {
                return Err(format!("{} is not a benchmark build and could reach your own data", path.display()));
            }
            if !learning
                && file == product.host_exe
                && !bytes.windows(NO_LEARNING.len()).any(|w| w == NO_LEARNING.as_bytes())
            {
                return Err(format!(
                    "{} does not support disabling learning; rebuild the benchmark kit",
                    path.display()
                ));
            }
            build.push(sha256_hex(&bytes));
        }
        Ok(Self { name, product, engine, kit, settings, learning, build_sha256: sha256_hex(build.concat().as_bytes()) })
    }

    fn pipe(&self, sid: &str, session: u32) -> HSTRING {
        HSTRING::from(bopomola_protocol::pipe_name(sid, session).replace(IDS.pipe_prefix, self.product.pipe_prefix))
    }

    fn write_setting(&self, key: SettingKey, value: u32) -> Result<(), String> {
        RegistryStore::new(self.product.settings_key).write(key, value).map_err(|e| format!("write settings: {e:?}"))
    }

    fn backend(&self) -> &'static str {
        match self.settings.inference_backend {
            1 => "plain",
            2 => "int8",
            _ => "onednn",
        }
    }

    fn profile(&self) -> &'static str {
        if self.settings.profile_mode == 2 { "formal" } else { "chat" }
    }

    fn threads(&self) -> u32 {
        u32::from(self.settings.rerank_thread_mode) + 1
    }

    fn asset_mode(&self) -> &'static str {
        if self.settings.asset_mode == 0 { "memory" } else { "speed" }
    }

    fn artifacts(&self, script: &Script) -> Result<Value, String> {
        let hash = |file: &str| bench_file_sha256(&self.kit.join(file));
        let mut artifacts = json!({
            "build_sha256": self.build_sha256,
            "dataset_name": script.name,
            "dataset_sha256": script.dataset_sha256,
            "script_sha256": script.sha256,
            "script_rows": script.rows.len(),
            "data_sha256": bench_data_sha256(&self.kit)?,
            "tinylm_sha256": hash("data/lm/tinylm.sjtl")?,
            "bigram_sha256": hash("data/lm/bigram.sjlm")?,
        });
        if self.backend() == "onednn" {
            artifacts["dnnl_sha256"] = hash("dnnl.dll")?.into();
        }
        Ok(artifacts)
    }
}

fn verify_upstream_opencc(kit: &Path) -> Result<(), String> {
    let data = kit.join("data");
    let dir = data.join("opencc");
    let _data = winfs::open_plain_base_dir(&data).ok_or("invalid upstream data directory")?;
    let _opencc = winfs::open_plain_base_dir(&dir).ok_or("invalid upstream OpenCC directory")?;
    // Both releases pin these two tables in data/opencc/SHA256SUMS, without Mini's extra conversion layers.
    for (name, expected) in [
        ("TSCharacters.txt", "737c21c66f55a419dd6956cb3089476cdefc5a36877452631617696df1e5d925"),
        ("TSPhrases.txt", "362fa1b9a7d6edd04b462a32e12c9fef3adae822ab1dee9c83561cc37c06cb1f"),
    ] {
        let path = dir.join(name);
        if bench_file_sha256(&path)? != expected {
            return Err(format!("wrong upstream OpenCC table: {}", path.display()));
        }
    }
    Ok(())
}

/// Ends the host and the typing process with this one, even if it is closed early.
fn end_children_with_this_process() -> windows::core::Result<()> {
    let info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        BasicLimitInformation: JOBOBJECT_BASIC_LIMIT_INFORMATION {
            LimitFlags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            ..Default::default()
        },
        ..Default::default()
    };
    // SAFETY: a new job with a matching information class and size. Its only handle stays open until this process ends.
    unsafe {
        let job = CreateJobObjectW(None, PCWSTR::null())?;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const info).cast(),
            size_of_val(&info) as u32,
        )?;
        AssignProcessToJobObject(job, GetCurrentProcess())
    }
}

struct Host<'a> {
    arm: &'a Arm,
    child: Child,
    trace: PathBuf,
    previous: Vec<PathBuf>,
    /// How long the host took to load, to within the 50 ms between checks, and the CPU time it used.
    loaded: Duration,
    load_cpu_ms: f64,
}

fn trace_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    match fs::read_dir(dir) {
        Ok(entries) => {
            for entry in entries {
                let path = entry.map_err(|e| format!("read {}: {e}", dir.display()))?.path();
                if path.extension().is_some_and(|ext| ext == "jsonl") {
                    files.push(path);
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("read {}: {e}", dir.display())),
    }
    Ok(files)
}

impl Drop for Host<'_> {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl<'a> Host<'a> {
    fn start(arm: &'a Arm, user: &User) -> Result<Self, String> {
        let pipe = &arm.pipe(&user.sid, user.session);
        let data = user.data.join(arm.product.data_dir);
        // SAFETY: a NUL-terminated name. Waiting does not connect.
        let listening = |ms| unsafe { WaitNamedPipeW(pipe, ms) }.as_bool();
        if listening(1) {
            return Err("another benchmark host is already running".into());
        }
        SettingKey::ALL.into_iter().try_for_each(|key| arm.write_setting(key, arm.settings.get(key)))?;
        let exe = arm.kit.join(arm.product.host_exe);
        let mut command = Command::new(&exe);
        if arm.learning {
            command.env_remove(NO_LEARNING);
            let dir = data.join("learning");
            match fs::remove_dir_all(&dir) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(format!("clear {}: {e}", dir.display()));
                }
                _ => {}
            }
        } else {
            command.env(NO_LEARNING, "1");
        }
        let trace = data.join("debug");
        let previous = if arm.settings.debug_trace { trace_files(&trace)? } else { Vec::new() };
        let child = command
            .arg("--resident")
            .creation_flags(CREATE_NO_WINDOW.0)
            .spawn()
            .map_err(|e| format!("start {}: {e}", exe.display()))?;
        let mut host = Self { arm, child, trace, previous, loaded: Duration::ZERO, load_cpu_ms: 0.0 };
        let start = Instant::now();
        while !listening(50) {
            if let Some(status) = host.child.try_wait().map_err(|e| format!("host: {e}"))? {
                return Err(format!("the host ended early: {status}"));
            }
            if start.elapsed() > HOST_START {
                return Err("the host did not open the benchmark pipe".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let process = HANDLE(host.child.as_raw_handle());
        let (mut used, mut since) = (cpu_ms(process)?, Instant::now());
        while since.elapsed() < HOST_IDLE {
            if start.elapsed() > HOST_START {
                return Err("the host did not finish loading".into());
            }
            std::thread::sleep(Duration::from_millis(50));
            let now = cpu_ms(process)?;
            if now > used {
                (used, since) = (now, Instant::now());
            }
        }
        (host.loaded, host.load_cpu_ms) = (since - start, used);
        Ok(host)
    }

    /// Turns tracing off so the host writes the end of its trace, then ends the host and returns the trace files.
    fn finish(mut self) -> Result<Vec<PathBuf>, String> {
        if let Some(status) = self.child.try_wait().map_err(|e| format!("host: {e}"))? {
            return Err(format!("the measured host ended early: {status}"));
        }
        if !self.arm.settings.debug_trace {
            return Ok(Vec::new());
        }
        self.arm.write_setting(SettingKey::DebugTrace, 0)?;
        let mark = format!("-pid{}-", self.child.id());
        let start = Instant::now();
        loop {
            let mut files = trace_files(&self.trace)?;
            files.retain(|path| {
                !self.previous.contains(path)
                    && path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| name.starts_with("trace-") && name.contains(&mark))
            });
            files.sort();
            if let Some(last) = files.last() {
                let text = fs::read_to_string(last).map_err(|e| format!("read {}: {e}", last.display()))?;
                if text.lines().rev().take(2).any(|line| line.contains("\"session_end\"")) {
                    let base = last.file_stem().and_then(|s| s.to_str()).and_then(|s| s.rsplit_once('-'));
                    let (stem, _) = base.ok_or("invalid trace file name")?;
                    for (i, file) in files.iter().enumerate() {
                        if file != &self.trace.join(format!("{stem}-{i:03}.jsonl")) {
                            return Err("missing or mixed host trace parts".into());
                        }
                    }
                    return Ok(files);
                }
            }
            if start.elapsed() > TRACE_END {
                return Err("the host did not finish its trace".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn cpu_brand() -> String {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;
    let mut bytes = Vec::with_capacity(48);
    for leaf in 0x8000_0002u32..=0x8000_0004 {
        let r = __cpuid(leaf);
        bytes.extend([r.eax, r.ebx, r.ecx, r.edx].into_iter().flat_map(u32::to_le_bytes));
    }
    String::from_utf8_lossy(&bytes).trim_matches(['\0', ' ']).to_string()
}

/// Whose settings, pipe and data folder a run uses.
struct User {
    sid: String,
    session: u32,
    data: PathBuf,
}

fn current_user() -> Result<User, String> {
    let facts = token::process_facts().ok_or("cannot read this process's token")?;
    let sid = token::sid_string(&facts.user).ok_or("cannot read the user SID")?;
    let data = winfs::local_app_data_dir().ok_or("no local application data folder")?;
    Ok(User { sid, session: facts.session, data })
}

pub fn continuous(args: &[String]) -> Result<(), String> {
    use bopomola_config::SimplifiedContextMode;
    let [layout, profile, output, interval, options @ ..] = args else {
        return Err("continuous requires layout, profile, output and interval in milliseconds".into());
    };
    let context_mode = match options {
        [] => SimplifiedContextMode::Off,
        [mode] => match mode.as_str() {
            "off" => SimplifiedContextMode::Off,
            "C" => SimplifiedContextMode::Unique,
            "D" => SimplifiedContextMode::Bidirectional,
            "E" => SimplifiedContextMode::Variants,
            _ => return Err("expected context mode off, C, D or E".into()),
        },
        _ => return Err("too many continuous options".into()),
    };
    let layout = match layout.as_str() {
        "standard" => Layout::Standard,
        "eten" => Layout::Eten,
        "pinyin" => Layout::Pinyin,
        "shuangpin" => Layout::Flypy,
        _ => return Err("unknown layout".into()),
    };
    let mode = match profile.as_str() {
        "chat" => 1,
        "formal" => 2,
        _ => return Err("unknown profile".into()),
    };
    let (simplified, phrases) = match output.as_str() {
        "traditional" => (false, false),
        "simplified" => (true, false),
        "regional" => (true, true),
        _ => return Err("unknown output".into()),
    };
    let ms = interval.parse::<u64>().ok().filter(|n| (20..=10_000).contains(n)).ok_or("invalid interval")?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut arm = Arm::parse('a', "backend=int8", exe.parent().ok_or("no kit")?, mode, false)?;
    if context_mode != SimplifiedContextMode::Off && !simplified {
        return Err("context normalization requires simplified or regional output".into());
    }
    if matches!(context_mode, SimplifiedContextMode::Bidirectional | SimplifiedContextMode::Variants)
        && crate::simplified::load_st_characters(&arm.kit).is_err()
    {
        return Err("missing or invalid ST table in benchmark kit".into());
    }
    arm.settings.layout = layout as u8;
    arm.settings.simplified_output = simplified;
    arm.settings.simplified_phrases = phrases;
    arm.settings.simplified_context_mode = context_mode;
    let user = current_user()?;
    end_children_with_this_process().map_err(|e| format!("job: {e}"))?;
    let host = Host::start(&arm, &user)?;
    let typed = crate::driver::type_continuous(&arm.kit.join(IDS.tip_dll), layout, &arm.settings, ms);
    let traces = host.finish()?;
    let (mut summary, context_starts) = typed?;
    let (mut keys, mut contexts, mut manual_contexts, mut waits, mut timeouts) = (0, 0, 0, 0, 0);
    let requested = options.first().map_or("off", String::as_str);
    let mut effective = None;
    let mut mapped_jobs = None;
    for path in traces {
        for line in fs::read_to_string(path).map_err(|_| "unreadable trace")?.lines() {
            let event: Value = serde_json::from_str(line).map_err(|_| "invalid trace")?;
            if event["ev"] == "bench_output" {
                let mode = event["context_mode"].as_str().ok_or("missing effective context mode")?;
                let entries = event["context_entries"].as_u64().ok_or("missing context map size")?;
                if event["simplified"] != simplified || event["regional"] != phrases {
                    return Err("host output mode differs from requested output".into());
                }
                if mode != requested || (entries == 0) != (context_mode == SimplifiedContextMode::Off) {
                    return Err(format!("requested context {requested}, host reported {mode} with {entries} entries"));
                }
                if effective.replace(entries).is_some_and(|previous| previous != entries) {
                    return Err("context map size changed during replay".into());
                }
                summary["context_mode"] = json!(mode);
            } else if event["ev"] == "session_end" {
                if event["dropped_events"] != 0 {
                    return Err("incomplete benchmark trace".into());
                }
                mapped_jobs = event["context_mapped_jobs"].as_u64();
            } else if event["ev"] == "key" {
                if event["left_ctx_len"].as_u64().ok_or("missing context length")? > 0 {
                    let index = context_starts
                        .binary_search_by_key(&keys, |start| start.key)
                        .map_err(|_| "unexpected context outside segment start")?;
                    if context_starts[index].manual {
                        manual_contexts += 1;
                    } else {
                        contexts += 1;
                    }
                }
                keys += 1;
                waits += usize::from(event["should_wait_rerank"] == true);
                timeouts += usize::from(event["wait_rerank_timed_out"] == true);
            }
        }
    }
    if summary["keys"] != keys {
        return Err("incomplete key trace".into());
    }
    summary["context_reads"] = json!(contexts);
    summary["requested_context_mode"] = json!(requested);
    summary["context_entries"] = json!(effective.ok_or("missing effective host output configuration")?);
    summary["context_mapped_jobs"] = json!(mapped_jobs.ok_or("missing host normalization count")?);
    summary["manual_context_reads"] = json!(manual_contexts);
    summary["wait_requests"] = json!(waits);
    summary["timeouts"] = json!(timeouts);
    println!("{summary}");
    if summary["manual_exact"] != summary["manual"] {
        return Err("picked item does not match committed entry".into());
    }
    Ok(())
}

fn verify_trace(files: &[PathBuf], pid: u32, arm: &Arm, run: &Run) -> Result<(Value, usize), String> {
    let settings = &arm.settings;
    let expected = json!({
        "pid": pid,
        "backend": arm.backend(),
        "threads": arm.threads(),
        "asset_mode": format!("{}_first", arm.asset_mode()),
        "layout": settings.layout,
        "packs_mask": settings.packs_mask(),
        "prediction": settings.prediction,
        "rerank": settings.rerank,
        "rerank_level": settings.rerank_level,
        "profile_mode": settings.profile_mode,
        "english": settings.english,
    });
    let mut session = Value::Null;
    let mut owner = None;
    let mut output_verified = false;
    let (mut count, mut row, mut key, mut ended) = (0, 0, 0, false);
    for file in files {
        let text = fs::read_to_string(file).map_err(|e| format!("read {}: {e}", file.display()))?;
        if text.is_empty() || !text.ends_with('\n') {
            return Err("empty or truncated host trace".into());
        }
        for line in text.lines() {
            let event: Value = serde_json::from_str(line).map_err(|_| "invalid host trace JSON")?;
            let kind = event["ev"].as_str().ok_or("missing host event type")?;
            if event["ts_us"].as_u64().is_none()
                || (count == 0) != (kind == "session_start")
                || (ended && kind != "resource_sample")
            {
                return Err("incomplete or mixed host trace".into());
            }
            if event.get("dropped_events").is_some_and(|n| n != 0) {
                return Err("host dropped trace events".into());
            }
            if matches!(kind, "key" | "rerank_job" | "pred_job") {
                let pair = (
                    event["conn"].as_u64().ok_or("missing trace connection")?,
                    event["ctx"].as_u64().ok_or("missing trace context")?,
                );
                if *owner.get_or_insert(pair) != pair {
                    return Err("mixed connections or contexts in typing trace".into());
                }
            }
            count += 1;
            match kind {
                "session_start" => {
                    for (name, value) in expected.as_object().unwrap() {
                        if event[name] != *value {
                            return Err(format!("host {name} mismatch: requested {value}, got {}", event[name]));
                        }
                    }
                    let isa = event["active_isa"].as_str().ok_or("missing active ISA")?;
                    if !matches!(
                        (arm.backend(), isa),
                        ("plain", "scalar" | "avx2" | "avx512")
                            | ("int8", "avx2-int8" | "avxvnni" | "avx512vnni")
                            | ("onednn", "onednn")
                    ) {
                        return Err("host reported an incompatible active ISA".into());
                    }
                    session = event;
                }
                "bench_output" => {
                    if event["simplified"] != settings.simplified_output
                        || event["regional"] != settings.simplified_phrases
                        || event["context_mode"] != "off"
                        || event["context_entries"] != 0
                    {
                        return Err("host output mode differs from the typing script".into());
                    }
                    output_verified = true;
                }
                "key" => {
                    key += 1;
                    let length = run.lengths.get(row).ok_or("unexpected key after the typing script")?;
                    let commit = event["commit_utf16"].as_u64().ok_or("missing host commit length")? > 0;
                    if (row == 0 || run.script.rows[row - 1].ctx.is_empty()) && event["left_ctx_len"] != 0 {
                        return Err(format!("unexpected left context in typing sentence {row}"));
                    }
                    if event["handled"] != true
                        || event["core_error"] != false
                        || event["profile"] != arm.profile()
                        || !event["should_wait_rerank"].is_boolean()
                        || !event["wait_rerank_timed_out"].is_boolean()
                        || commit != (key == *length)
                        || (commit && event["composing"] != false)
                    {
                        return Err(format!("host key or commit does not match typing sentence {row}"));
                    }
                    if commit {
                        row += 1;
                        key = 0;
                    }
                }
                "rerank_job"
                    if event["dur_us"].as_u64().is_none()
                        || !matches!(
                            event["outcome"].as_str(),
                            Some("done_kept" | "done_stale_dropped" | "cancelled")
                        ) =>
                {
                    return Err("invalid host rerank job".into());
                }
                "session_end" => {
                    if event["dropped_events"] != 0 {
                        return Err("missing host trace drop count".into());
                    }
                    ended = true;
                }
                _ => {}
            }
        }
    }
    if settings.simplified_output && !output_verified {
        return Err("host did not confirm simplified output; rebuild the benchmark kit".into());
    }
    if !ended || row != run.lengths.len() || key != 0 {
        return Err("incomplete host trace or missing keys".into());
    }
    Ok((session, count))
}

struct Run {
    plan: Plan,
    script: Script,
    user: User,
    lengths: Vec<usize>,
    device: String,
    id: String,
    rounds: usize,
    arm_count: usize,
}

fn run_cell(arm: &Arm, run: &Run, artifacts: &Value, order: usize, out: &Path) -> Result<(), String> {
    let host = Host::start(arm, &run.user)?;
    let pid = host.child.id();
    let typed = out.with_extension("typed.tmp");
    let status = Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
        .arg("drive")
        .args(run.plan.args())
        .arg("--dll")
        .arg(arm.kit.join(arm.product.tip_dll))
        .args(["--clsid", &arm.product.clsid.to_string(), "--host-pid", &pid.to_string(), "--out"])
        .arg(&typed)
        .status()
        .map_err(|e| format!("start typing: {e}"))?;
    if !status.success() {
        return Err(format!("typing failed: {status}"));
    }
    let host_load = json!({"ms": host.loaded.as_secs_f64() * 1e3, "cpu_ms": host.load_cpu_ms});
    let traces = host.finish()?;
    let text = fs::read_to_string(&typed).map_err(|e| format!("read {}: {e}", typed.display()))?;
    let measured: Value = serde_json::from_str(&text).map_err(|e| format!("typing result: {e}"))?;
    fs::remove_file(&typed).map_err(|e| format!("remove {}: {e}", typed.display()))?;

    if measured["script_sha256"] != artifacts["script_sha256"] {
        return Err("typing script changed during the run".into());
    }
    let (session, events) =
        if arm.settings.debug_trace { verify_trace(&traces, pid, arm, run)? } else { (Value::Null, 0) };
    let mut trace_names = Vec::new();
    for (i, file) in traces.iter().enumerate() {
        let copy = out.with_extension(format!("trace-{i:03}.jsonl"));
        fs::copy(file, &copy).map_err(|e| format!("copy {}: {e}", file.display()))?;
        trace_names.push(copy.file_name().unwrap_or_default().to_string_lossy().into_owned());
    }
    let settings: Map<String, Value> = SettingKey::ALL
        .into_iter()
        .filter(|key| !FACTORS.contains(key))
        .map(|key| (key.reg_name().to_string(), arm.settings.get(key).into()))
        .collect();
    let brand = cpu_brand();
    let mini = arm.engine.is_none();
    let pinyin = run.script.layout == Layout::Pinyin;
    let doc = json!({
        "schema_version": 4,
        "kind": "typing_session",
        "measurement": "application",
        "run_id": run.id,
        "order": order,
        "round": (order - 1) / run.arm_count + 1,
        "rounds": run.rounds,
        "arm_count": run.arm_count,
        "arm": arm.name.to_string(),
        "host": {"cpu_brand": brand, "cpu_slug": brand, "device_id": run.device, "pid": pid},
        "artifacts": artifacts,
        "config": {
            "engine": arm.engine,
            "requested_backend": mini.then(|| arm.backend()),
            "requested_threads": mini.then(|| arm.threads()),
            "backend": session["backend"],
            "active_isa": session["active_isa"],
            "threads": session["threads"],
            "asset_mode": arm.asset_mode(),
            "profile": arm.profile(),
            "layout": if pinyin { "pinyin" } else { "zhuyin" },
            "script": if pinyin { "zh-Hans" } else { "zh-Hant" },
            "learning": if arm.learning { "fresh" } else { "off" },
            "packs": arm.settings.packs_mask(),
            "pred": if arm.settings.prediction { "on" } else { "off" },
            "rerank_mode": "each",
            "pace": run.plan.pace(run.script.layout),
            "warmup_keys": run.lengths[0],
            "settings": settings,
        },
        "host_load": host_load,
        "typed": measured,
        "trace_events": events,
        "traces": trace_names,
    });
    let text = serde_json::to_string(&doc).map_err(|e| e.to_string())?;
    fs::write(out, text).map_err(|e| format!("write {}: {e}", out.display()))
}

pub fn run(args: &[String]) -> Result<(), String> {
    for name in ["ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"] {
        if std::env::var_os(name).is_some_and(|v| !v.is_empty()) {
            return Err(format!("remove {name} before measuring automatic typing dispatch"));
        }
    }
    let mut plan = Plan { dataset: PathBuf::new(), sentences: Some(24), interval_ms: 240, seed: 1 };
    let mut specs = vec![String::new()];
    let mut learning = None;
    let (mut rounds, mut profile, mut out) = (2usize, 1u8, None);
    let mut it = args.iter();
    while let Some(name) = it.next() {
        let value = it.next().ok_or_else(|| format!("missing value for {name}"))?;
        match name.as_str() {
            "--a" => specs[0] = value.clone(),
            "--b" => specs.push(value.clone()),
            "--rounds" => rounds = value.parse().ok().filter(|&n| n > 0).ok_or("invalid --rounds")?,
            "--learning" => {
                learning = Some(match value.as_str() {
                    "off" => false,
                    "fresh" => true,
                    _ => return Err("expected --learning off or fresh".into()),
                });
            }
            "--profile" => {
                profile = match value.as_str() {
                    "chat" => 1,
                    "formal" => 2,
                    _ => return Err(format!("invalid --profile {value:?}")),
                }
            }
            "--out" => out = Some(PathBuf::from(value)),
            _ if plan.option(name, value)? => {}
            other => return Err(format!("unknown run option: {other}")),
        }
    }
    let out = out.ok_or("missing --out")?;
    let script = plan.script()?;
    let lengths = plan.schedule(&script)?.iter().map(|sentence| sentence.keys.len()).collect();
    let pinyin = script.layout == Layout::Pinyin;
    let learning = learning.unwrap_or(!pinyin);
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let kit = exe.parent().ok_or("this program has no folder")?;
    if specs.len() > 26 {
        return Err("too many --b".into());
    }
    let mut arms = ('a'..='z')
        .zip(&specs)
        .map(|(name, spec)| Arm::parse(name, spec, kit, profile, learning))
        .collect::<Result<Vec<_>, _>>()?;
    for arm in &mut arms {
        if pinyin {
            if arm.engine.is_some() {
                verify_upstream_opencc(&arm.kit)?;
            } else {
                crate::simplified::SimplifiedConverter::load_from_install_dir(&arm.kit)
                    .map_err(|_| format!("missing or invalid simplified conversion tables in {}", arm.kit.display()))?;
            }
        }
        arm.settings.layout = script.layout as u8;
        arm.settings.simplified_output = pinyin;
    }
    // Upstream has no such trace, and writing one would slow only the Mini runs.
    if arms.iter().any(|arm| arm.engine.is_some()) {
        arms.iter_mut().for_each(|arm| arm.settings.debug_trace = false);
    }
    let user = current_user()?;
    fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
    if fs::read_dir(&out).map_err(|e| format!("read {}: {e}", out.display()))?.next().is_some() {
        return Err(format!("{} is not empty", out.display()));
    }
    end_children_with_this_process().map_err(|e| format!("job: {e}"))?;

    // The first INT8 start builds a cache, which would count towards that host's memory.
    if let Some(arm) = arms.iter().find(|arm| arm.backend() == "int8") {
        eprintln!("[typing] preparing the int8 cache");
        drop(Host::start(arm, &user)?);
    }
    let total = rounds.checked_mul(arms.len()).ok_or("too many rounds")?;
    let mut cases = arms.iter().map(|arm| arm.artifacts(&script).map(|a| (arm, a))).collect::<Result<Vec<_>, _>>()?;
    let device = std::env::var("COMPUTERNAME").map_err(|e| format!("COMPUTERNAME: {e}"))?;
    if device.trim().is_empty() {
        return Err("empty COMPUTERNAME".into());
    }
    let start = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?;
    let id = format!("{}-{}", start.as_millis(), std::process::id());
    let run = Run { plan, script, user, lengths, device, id, rounds, arm_count: arms.len() };
    let mut done = 0;
    for round in 0..rounds {
        if round > 0 {
            cases.reverse();
        }
        for (arm, artifacts) in &cases {
            done += 1;
            eprintln!("[typing] {done}/{total}: {} ({} sentences)", arm.name, run.script.rows.len());
            let file = out.join(format!("cell-{done:02}-{}.json", arm.name));
            run_cell(arm, &run, artifacts, done, &file)?;
        }
    }
    Ok(())
}
