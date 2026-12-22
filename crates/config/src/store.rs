//! `SettingsStore` trait, error type, watch handle, and in-memory test store.

use crate::schema::{
    self, APP_PROFILES_MAX, AppProfiles, ProfileMode, SettingKey, Settings, sanitize_app_profile_name,
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Errors produced by `SettingsStore` operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    /// Invalid key/value or disallowed executable name.
    InvalidValue,
    /// `AppProfiles` already holds `APP_PROFILES_MAX` entries.
    LimitReached,
    /// Access denied or symlink (`REG_LINK`) refused.
    AccessDenied,
    /// Underlying OS/registry error code.
    Os(u32),
}

/// RAII handle returned by `SettingsStore::watch`; dropping it stops watching.
pub struct WatchHandle {
    stop: Option<Box<dyn FnOnce() + Send>>,
}

impl WatchHandle {
    pub fn new(stop: impl FnOnce() + Send + 'static) -> Self {
        Self { stop: Some(Box::new(stop)) }
    }
}

impl Drop for WatchHandle {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            stop();
        }
    }
}

/// Single-value read/write abstraction over user settings persistence.
pub trait SettingsStore: Send + Sync {
    fn load(&self) -> Result<Settings, StoreError>;
    fn write(&self, key: SettingKey, value: u32) -> Result<(), StoreError>;
    fn app_profiles(&self) -> Result<AppProfiles, StoreError>;
    fn set_app_profile(&self, exe: &str, mode: Option<ProfileMode>) -> Result<(), StoreError>;
    fn watch(&self, on_change: Box<dyn Fn() + Send>) -> WatchHandle;
}

type WatcherCallback = Arc<Mutex<Box<dyn Fn() + Send>>>;

struct MemoryState {
    values: BTreeMap<&'static str, u32>,
    app_profiles: AppProfiles,
    next_watcher_id: u64,
    watchers: Vec<(u64, WatcherCallback)>,
}

/// In-memory `SettingsStore` for cross-platform unit and integration tests.
pub struct MemoryStore {
    state: Arc<Mutex<MemoryState>>,
}

impl MemoryStore {
    pub fn new(initial: Settings) -> Self {
        let mut values = BTreeMap::new();
        for key in SettingKey::ALL {
            values.insert(key.reg_name(), initial.get(key));
        }
        Self {
            state: Arc::new(Mutex::new(MemoryState {
                values,
                app_profiles: initial.app_profiles,
                next_watcher_id: 0,
                watchers: Vec::new(),
            })),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(Settings::default())
    }

    fn notify(watchers: &[WatcherCallback]) {
        for w in watchers {
            if let Ok(cb) = w.lock() {
                cb();
            }
        }
    }
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl SettingsStore for MemoryStore {
    fn load(&self) -> Result<Settings, StoreError> {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let raw_profiles = g.app_profiles.iter().map(|(k, &v)| (k.clone(), u32::from(v)));
        Ok(Settings::from_lookup(|name| g.values.get(name).copied(), raw_profiles))
    }

    fn write(&self, key: SettingKey, value: u32) -> Result<(), StoreError> {
        let sanitized = schema::sanitize_value(key, value);
        let watchers: Vec<WatcherCallback> = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.values.insert(key.reg_name(), sanitized);
            g.watchers.iter().map(|(_, cb)| Arc::clone(cb)).collect()
        };
        Self::notify(&watchers);
        Ok(())
    }

    fn app_profiles(&self) -> Result<AppProfiles, StoreError> {
        Ok(self.state.lock().unwrap_or_else(|e| e.into_inner()).app_profiles.clone())
    }

    fn set_app_profile(&self, exe: &str, mode: Option<ProfileMode>) -> Result<(), StoreError> {
        let clean = sanitize_app_profile_name(exe).ok_or(StoreError::InvalidValue)?;
        let watchers: Vec<WatcherCallback> = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match mode {
                Some(m) => {
                    if !g.app_profiles.contains_key(&clean) && g.app_profiles.len() >= APP_PROFILES_MAX {
                        return Err(StoreError::LimitReached);
                    }
                    g.app_profiles.insert(clean, m.to_u8());
                }
                None => {
                    g.app_profiles.remove(&clean);
                }
            }
            g.watchers.iter().map(|(_, cb)| Arc::clone(cb)).collect()
        };
        Self::notify(&watchers);
        Ok(())
    }

    fn watch(&self, on_change: Box<dyn Fn() + Send>) -> WatchHandle {
        let slot = Arc::new(Mutex::new(on_change));
        let id = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let id = g.next_watcher_id;
            g.next_watcher_id = g.next_watcher_id.wrapping_add(1);
            g.watchers.push((id, slot));
            id
        };
        let state_weak = Arc::downgrade(&self.state);
        WatchHandle::new(move || {
            if let Some(state) = state_weak.upgrade() {
                let mut g = state.lock().unwrap_or_else(|e| e.into_inner());
                g.watchers.retain(|(wid, _)| *wid != id);
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn memory_store_single_value_write_preserves_other_fields_and_notifies() {
        let store = MemoryStore::with_defaults();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits2 = Arc::clone(&hits);
        let w = store.watch(Box::new(move || {
            hits2.fetch_add(1, Ordering::SeqCst);
        }));

        store.write(SettingKey::Layout, 2).unwrap();
        store.write(SettingKey::ModeHint, 0).unwrap();
        let s = store.load().unwrap();
        assert_eq!(s.layout, 2);
        assert!(!s.mode_hint);
        assert!(s.prediction, "prediction defaults on");
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        drop(w);
        store.write(SettingKey::Layout, 1).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 2, "dropped WatchHandle must stop notifications");
    }

    #[test]
    fn memory_store_app_profiles_sanitizes_and_limits() {
        let store = MemoryStore::with_defaults();
        assert!(store.set_app_profile("bad name.exe", Some(ProfileMode::Chat)).is_err());
        store.set_app_profile("Discord.EXE", Some(ProfileMode::Chat)).unwrap();
        assert_eq!(store.app_profiles().unwrap().get("discord.exe"), Some(&0));
        store.set_app_profile("discord.exe", None).unwrap();
        assert!(store.app_profiles().unwrap().is_empty());
    }
}
