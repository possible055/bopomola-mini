use super::sysinfo::local_filename_stamp;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::Duration;

const CHANNEL_CAP: usize = 4096;
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_KEEP_FILES: usize = 10;
const FLUSH_INTERVAL: Duration = Duration::from_millis(500);
const FLUSH_BATCH: usize = 64;

pub struct WriterHandle {
    pub tx: SyncSender<String>,
    pub join: JoinHandle<()>,
}

pub fn spawn_writer(dir: PathBuf) -> Option<WriterHandle> {
    fs::create_dir_all(&dir).ok()?;
    let stamp = local_filename_stamp();
    let pid = std::process::id();
    let base_name = format!("trace-{stamp}-pid{pid}");
    let first_path = dir.join(format!("{base_name}-000.jsonl"));
    let first_file = open_append(&first_path)?;
    prune_old_files(&dir, MAX_KEEP_FILES);

    let (tx, rx) = mpsc::sync_channel::<String>(CHANNEL_CAP);
    let join = std::thread::Builder::new()
        .name("bopomola-mini-trace".to_owned())
        .spawn(move || writer_loop(dir, base_name, first_file, rx))
        .ok()?;
    Some(WriterHandle { tx, join })
}

fn open_append(path: &Path) -> Option<BufWriter<File>> {
    let f = OpenOptions::new().create(true).append(true).open(path).ok()?;
    Some(BufWriter::with_capacity(64 * 1024, f))
}

fn writer_loop(dir: PathBuf, base_name: String, mut out: BufWriter<File>, rx: Receiver<String>) {
    let mut written: u64 = 0;
    let mut part: u32 = 0;
    let mut since_flush: usize = 0;

    loop {
        match rx.recv_timeout(FLUSH_INTERVAL) {
            Ok(line) => {
                let bytes = line.len() as u64 + 1;
                if written + bytes > MAX_FILE_BYTES && written > 0 {
                    let _ = out.flush();
                    part += 1;
                    let next_path = dir.join(format!("{base_name}-{part:03}.jsonl"));
                    if let Some(next_out) = open_append(&next_path) {
                        out = next_out;
                        written = 0;
                        prune_old_files(&dir, MAX_KEEP_FILES);
                    }
                }
                if out.write_all(line.as_bytes()).is_ok() && out.write_all(b"\n").is_ok() {
                    written += bytes;
                    since_flush += 1;
                    if since_flush >= FLUSH_BATCH {
                        let _ = out.flush();
                        since_flush = 0;
                    }
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = out.flush();
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                if since_flush > 0 {
                    let _ = out.flush();
                    since_flush = 0;
                }
            }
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

fn prune_old_files(dir: &Path, keep: usize) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("trace-") && n.ends_with(".jsonl"))
        })
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort_by(|a, b| {
        let an = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
        parse_trace_sort_key(an).cmp(&parse_trace_sort_key(bn))
    });
    let remove_n = files.len() - keep;
    for old in &files[..remove_n] {
        let _ = fs::remove_file(old);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("bopomola-trace-prune-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn remaining_names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> =
            fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    #[test]
    fn prune_orders_numbered_parts_chronologically() {
        let dir = temp_dir("numbered");
        for part in 0..=12 {
            fs::write(dir.join(format!("trace-20261221-120000-pid42-{part:03}.jsonl")), b"").unwrap();
        }
        prune_old_files(&dir, 10);
        let want: Vec<String> = (3..=12).map(|p| format!("trace-20261221-120000-pid42-{p:03}.jsonl")).collect();
        assert_eq!(remaining_names(&dir), want);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_orders_legacy_initial_file_before_rotated_parts() {
        let dir = temp_dir("legacy");
        fs::write(dir.join("trace-20261221-120000-pid42.jsonl"), b"").unwrap();
        for part in 1..=12 {
            fs::write(dir.join(format!("trace-20261221-120000-pid42-{part:03}.jsonl")), b"").unwrap();
        }
        prune_old_files(&dir, 10);
        let want: Vec<String> = (3..=12).map(|p| format!("trace-20261221-120000-pid42-{p:03}.jsonl")).collect();
        assert_eq!(remaining_names(&dir), want);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_orders_numeric_pid_before_lexical() {
        let dir = temp_dir("pid");
        let names = [
            "trace-20261221-120000-pid2.jsonl",
            "trace-20261221-120000-pid2-001.jsonl",
            "trace-20261221-120000-pid10-000.jsonl",
            "trace-20261221-120000-pid10-001.jsonl",
        ];
        for name in names {
            fs::write(dir.join(name), b"").unwrap();
        }
        prune_old_files(&dir, 2);
        assert_eq!(
            remaining_names(&dir),
            vec!["trace-20261221-120000-pid10-000.jsonl", "trace-20261221-120000-pid10-001.jsonl"]
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
