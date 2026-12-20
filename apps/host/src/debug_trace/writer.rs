use super::sysinfo::{current_pid, local_filename_stamp};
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

pub enum TraceCmd {
    Line(String),
    Stop,
}

pub struct WriterHandle {
    pub tx: SyncSender<TraceCmd>,
    pub join: JoinHandle<()>,
    pub path: PathBuf,
}

pub fn spawn_writer(dir: PathBuf) -> Option<WriterHandle> {
    fs::create_dir_all(&dir).ok()?;
    let stamp = local_filename_stamp();
    let pid = current_pid();
    let base_name = format!("trace-{stamp}-pid{pid}");
    let first_path = dir.join(format!("{base_name}.jsonl"));
    let first_file = open_append(&first_path)?;
    prune_old_files(&dir, MAX_KEEP_FILES);

    let (tx, rx) = mpsc::sync_channel::<TraceCmd>(CHANNEL_CAP);
    let path_ret = first_path.clone();
    let join = std::thread::Builder::new()
        .name("bopomola-mini-trace".to_owned())
        .spawn(move || writer_loop(dir, base_name, first_file, rx))
        .ok()?;
    Some(WriterHandle { tx, join, path: path_ret })
}

fn open_append(path: &Path) -> Option<BufWriter<File>> {
    let f = OpenOptions::new().create(true).append(true).open(path).ok()?;
    Some(BufWriter::with_capacity(64 * 1024, f))
}

fn writer_loop(dir: PathBuf, base_name: String, mut out: BufWriter<File>, rx: Receiver<TraceCmd>) {
    let mut written: u64 = 0;
    let mut part: u32 = 0;
    let mut since_flush: usize = 0;

    loop {
        match rx.recv_timeout(FLUSH_INTERVAL) {
            Ok(TraceCmd::Line(line)) => {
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
            Ok(TraceCmd::Stop) | Err(RecvTimeoutError::Disconnected) => {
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
    files.sort();
    let remove_n = files.len() - keep;
    for old in &files[..remove_n] {
        let _ = fs::remove_file(old);
    }
}
