use super::json::JsonObj;
use super::sysinfo::{current_tid, local_filename_stamp, sample_process_resources, wall_time_ms};
use super::write_resources;
use bopomola_protocol::ids::IDS;
use bopomola_winutil::fs::{self, CallerSids, OwnedHandle, OwnedSd};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::windows::io::FromRawHandle;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::Win32::Security::SECURITY_ATTRIBUTES;
use windows::Win32::Storage::FileSystem::{
    CreateFileW, FILE_APPEND_DATA, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_ALWAYS, READ_CONTROL,
};
use windows::core::PCWSTR;

const CHANNEL_CAP: usize = 4096;
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_KEEP_FILES: usize = 10;
const FLUSH_INTERVAL: Duration = Duration::from_millis(100);
const SAMPLE_INTERVAL: Duration = Duration::from_secs(5);
const FLUSH_BATCH: usize = 16;

pub enum TraceTarget {
    Default,
    #[cfg(test)]
    Custom(PathBuf),
}

pub struct WriterHandle {
    pub tx: SyncSender<String>,
    pub join: JoinHandle<()>,
}

struct PinnedTraceDir {
    path: PathBuf,
    sids: CallerSids,
    sd: OwnedSd,
    _guards: Vec<OwnedHandle>,
}

// SAFETY: `OwnedHandle` is `Send`; `OwnedSd` is read-only after creation and owned exclusively by the writer thread.
unsafe impl Send for PinnedTraceDir {}

fn open_pinned_trace_dir(target: &TraceTarget) -> Option<PinnedTraceDir> {
    let sids = CallerSids::current()?;
    let sd = sids.strict_sd()?;
    match target {
        TraceTarget::Default => {
            let base_path = fs::local_app_data_dir()?;
            let base = fs::open_plain_base_dir(&base_path)?;
            let (app_path, app) =
                fs::open_or_create_pinned_subdir(&base_path, IDS.data_dir, &sids, Some(&sd)).ok()??;
            let (debug_path, debug) = fs::open_or_create_pinned_subdir(&app_path, "debug", &sids, Some(&sd)).ok()??;
            Some(PinnedTraceDir { path: debug_path, sids, sd, _guards: vec![base, app, debug] })
        }
        #[cfg(test)]
        TraceTarget::Custom(dir) => {
            let parent = dir.parent()?;
            let name = dir.file_name()?.to_str()?;
            let base = fs::open_plain_base_dir(parent)?;
            let (leaf_path, leaf) = fs::open_or_create_pinned_subdir(parent, name, &sids, Some(&sd)).ok()??;
            Some(PinnedTraceDir { path: leaf_path, sids, sd, _guards: vec![base, leaf] })
        }
    }
}

pub fn spawn_writer(
    target: &TraceTarget,
    origin: Instant,
    active_conns: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
) -> Option<WriterHandle> {
    let pinned = open_pinned_trace_dir(target)?;
    let stamp = local_filename_stamp();
    let pid = std::process::id();
    let base_name = format!("trace-{stamp}-pid{pid}");
    let first_path = pinned.path.join(format!("{base_name}-000.jsonl"));
    let first_file = open_append_safe(&first_path, &pinned.sids, &pinned.sd)?;
    prune_old_files(&pinned.path, MAX_KEEP_FILES, &pinned.sids);

    let (tx, rx) = mpsc::sync_channel::<String>(CHANNEL_CAP);
    let join = std::thread::Builder::new()
        .name("bopomola-mini-trace".to_owned())
        .spawn(move || writer_loop(pinned, base_name, first_file, rx, origin, active_conns, dropped))
        .ok()?;
    Some(WriterHandle { tx, join })
}

fn open_append_safe(path: &Path, sids: &CallerSids, sd: &OwnedSd) -> Option<BufWriter<File>> {
    let wide = fs::wide_nul(path)?;
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0.0,
        bInheritHandle: false.into(),
    };
    // SAFETY: NUL-terminated path and live `SECURITY_ATTRIBUTES`; `FILE_FLAG_OPEN_REPARSE_POINT` blocks symlink follows.
    let handle = unsafe {
        CreateFileW(
            PCWSTR(wide.as_ptr()),
            FILE_APPEND_DATA.0 | FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            Some(&sa),
            OPEN_ALWAYS,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_ATTRIBUTE_NORMAL,
            None,
        )
    }
    .ok()?;
    let owned = OwnedHandle(handle);
    if !fs::file_is_plain_owned(owned.0, sids) {
        return None;
    }
    let raw = owned.0.0;
    std::mem::forget(owned);
    // SAFETY: `raw` is a verified regular owned Win32 file handle transferred uniquely to `File`.
    let file = unsafe { File::from_raw_handle(raw) };
    Some(BufWriter::with_capacity(64 * 1024, file))
}

struct TraceWriter {
    pinned: PinnedTraceDir,
    base_name: String,
    out: BufWriter<File>,
    written: u64,
    part: u32,
    since_flush: usize,
}

impl TraceWriter {
    fn write_line(&mut self, line: &str) {
        let bytes = line.len() as u64 + 1;
        if self.written + bytes > MAX_FILE_BYTES && self.written > 0 {
            let _ = self.out.flush();
            self.part += 1;
            let next_path = self.pinned.path.join(format!("{}-{:03}.jsonl", self.base_name, self.part));
            if let Some(next_out) = open_append_safe(&next_path, &self.pinned.sids, &self.pinned.sd) {
                self.out = next_out;
                self.written = 0;
                prune_old_files(&self.pinned.path, MAX_KEEP_FILES, &self.pinned.sids);
            }
        }
        if self.out.write_all(line.as_bytes()).is_ok() && self.out.write_all(b"\n").is_ok() {
            self.written += bytes;
            self.since_flush += 1;
            if self.since_flush >= FLUSH_BATCH {
                let _ = self.out.flush();
                self.since_flush = 0;
            }
        }
    }

    fn flush_if_dirty(&mut self) {
        if self.since_flush > 0 {
            let _ = self.out.flush();
            self.since_flush = 0;
        }
    }
}

fn format_resource_sample(origin: Instant, active_conns: u64, dropped: u64) -> String {
    let res = sample_process_resources();
    let mut o = JsonObj::new();
    o.str("ev", "resource_sample");
    o.u64("ts_us", origin.elapsed().as_micros() as u64);
    o.u64("tid", u64::from(current_tid()));
    o.str("thread", "sampler");
    o.u64("wall_ms", wall_time_ms());
    o.u64("active_conns", active_conns);
    o.u64("dropped_events", dropped);
    o.obj("res", |r| write_resources(r, &res));
    o.finish()
}

fn writer_loop(
    pinned: PinnedTraceDir,
    base_name: String,
    out: BufWriter<File>,
    rx: Receiver<String>,
    origin: Instant,
    active_conns: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
) {
    let mut w = TraceWriter { pinned, base_name, out, written: 0, part: 0, since_flush: 0 };
    let mut next_sample = Instant::now() + SAMPLE_INTERVAL;

    loop {
        match rx.recv_timeout(FLUSH_INTERVAL) {
            Ok(line) => w.write_line(&line),
            Err(RecvTimeoutError::Disconnected) => {
                let _ = w.out.flush();
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                w.flush_if_dirty();
            }
        }
        let now = Instant::now();
        if now >= next_sample {
            let line =
                format_resource_sample(origin, active_conns.load(Ordering::Relaxed), dropped.load(Ordering::Relaxed));
            w.write_line(&line);
            w.flush_if_dirty();
            next_sample = now + SAMPLE_INTERVAL;
        }
    }
}

fn parse_trace_sort_key(file_name: &str) -> (Option<(&str, u32, u32)>, &str) {
    let key = (|| {
        let rest = file_name.strip_prefix("trace-")?.strip_suffix(".jsonl")?;
        let (stamp, pid_and_part) = rest.split_once("-pid")?;
        if stamp.is_empty() {
            return None;
        }
        let (pid_str, part_num) = match pid_and_part.split_once('-') {
            Some((p, part)) => (p, part.parse::<u32>().ok()?),
            None => (pid_and_part, 0),
        };
        let pid = pid_str.parse::<u32>().ok()?;
        Some((stamp, pid, part_num))
    })();
    (key, file_name)
}

fn prune_old_files(dir: &Path, keep: usize, sids: &CallerSids) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("trace-") && n.ends_with(".jsonl"))
        .collect();
    if names.len() <= keep {
        return;
    }
    names.sort_by(|a, b| parse_trace_sort_key(a).cmp(&parse_trace_sort_key(b)));
    let remove_n = names.len() - keep;
    for old in &names[..remove_n] {
        let _ = fs::delete_checked_file(dir, old, sids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bopomola-trace-prune-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn remaining_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> =
            std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    #[test]
    fn prune_orders_numbered_parts_chronologically() {
        let dir = temp_dir("numbered");
        let sids = CallerSids::current().unwrap();
        for part in 0..=12 {
            std::fs::write(dir.join(format!("trace-20261221-120000-pid42-{part:03}.jsonl")), b"").unwrap();
        }
        prune_old_files(&dir, 10, &sids);
        let want: Vec<String> = (3..=12).map(|p| format!("trace-20261221-120000-pid42-{p:03}.jsonl")).collect();
        assert_eq!(remaining_names(&dir), want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_orders_legacy_initial_file_before_rotated_parts() {
        let dir = temp_dir("legacy");
        let sids = CallerSids::current().unwrap();
        std::fs::write(dir.join("trace-20261221-120000-pid42.jsonl"), b"").unwrap();
        for part in 1..=12 {
            std::fs::write(dir.join(format!("trace-20261221-120000-pid42-{part:03}.jsonl")), b"").unwrap();
        }
        prune_old_files(&dir, 10, &sids);
        let want: Vec<String> = (3..=12).map(|p| format!("trace-20261221-120000-pid42-{p:03}.jsonl")).collect();
        assert_eq!(remaining_names(&dir), want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_orders_numeric_pid_before_lexical() {
        let dir = temp_dir("pid");
        let sids = CallerSids::current().unwrap();
        let names = [
            "trace-20261221-120000-pid2.jsonl",
            "trace-20261221-120000-pid2-001.jsonl",
            "trace-20261221-120000-pid10-000.jsonl",
            "trace-20261221-120000-pid10-001.jsonl",
        ];
        for name in names {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        prune_old_files(&dir, 2, &sids);
        assert_eq!(
            remaining_names(&dir),
            vec!["trace-20261221-120000-pid10-000.jsonl", "trace-20261221-120000-pid10-001.jsonl"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spawn_writer_rejects_junction_debug_dir() {
        let base = temp_dir("junc");
        let target = base.join("real-target");
        let junc = base.join("debug-junc");
        std::fs::create_dir_all(&target).unwrap();
        let status = Command::new("cmd")
            .args(["/C", "mklink", "/J", &junc.to_string_lossy(), &target.to_string_lossy()])
            .status()
            .unwrap();
        assert!(status.success());

        let res = spawn_writer(
            &TraceTarget::Custom(junc.clone()),
            Instant::now(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
        );
        assert!(res.is_none(), "junction debug directory must fail closed");
        assert!(remaining_names(&target).is_empty(), "must not create trace files inside junction target");

        let _ = std::fs::remove_dir(&junc);
        let _ = std::fs::remove_dir_all(&base);
    }
}
