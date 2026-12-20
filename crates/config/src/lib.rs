//! User settings schema and storage abstraction for BopoMola Mini.
//!
//! Pure-Rust schema (`Settings`, `SettingKey`, `ProfileMode`, `AppProfiles`) and `SettingsStore`
//! (`MemoryStore` on every platform, anti-symlink `RegistryStore` on Windows).

#[cfg(windows)]
pub mod registry;
pub mod schema;
pub mod store;

#[cfg(windows)]
pub use registry::RegistryStore;
pub use schema::*;
pub use store::{MemoryStore, SettingsStore, StoreError, WatchHandle};
