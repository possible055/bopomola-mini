//! Shared Windows IPC, token security, silent panic guard, and hardened filesystem primitives.

pub mod fs;
pub mod guard;
pub mod pipeio;
pub mod token;
