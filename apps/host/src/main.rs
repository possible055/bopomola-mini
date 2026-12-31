//! `bopomola-mini-host.exe`, the resident host: one per user and logon session, the only process that loads
//! the models and holds an `InputService`. The text service DLL in every app is its client over a named pipe.
//! Windows only. R2: no composition, commit, candidate or key reaches a log,
//! a file, an error or `OutputDebugString`.
//!
//! A windows-subsystem program (no console window when the installer's Run value or setup starts it; it never reads or writes the standard
//! streams). The command line is `--resident` or `--resident --logon` (`startup`).
#![cfg_attr(not(test), windows_subsystem = "windows")]

mod admission;
mod completion;
mod config;
mod debug_trace;
mod learn_lock;
mod server;
mod service;
mod simplified;
mod startup;

fn main() {
    // `args_os`: a word that is not Unicode must not end the process either.
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    server::run(startup::parse_args(&args), startup::has_debug_trace_flag(&args))
}
