use super::output::{OutputUpdate, SimplifiedOutput};
use super::{EngineMeta, EngineSlot, InputService, PendingEngine};
use crate::config::{self, profile};
use crate::debug_trace::{SessionMeta, SettingsReloadTrace, sample_cpu};
use bopomola_config::Settings;
use bopomola_engine::api::LiveConfig;
use bopomola_engine::engine::{Engine, Layout, ResetMode};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_engine::user_words::UserWords;
use bopomola_protocol::LEARNING_STATUS_UNAVAILABLE;
use std::sync::{Arc, PoisonError};
use std::time::Instant;

/// What the service reads from the data folder of the user, outside its locks.
pub struct UserFiles {
    pub shuangpin: Box<dyn Fn() -> Option<Vec<u8>> + Send + Sync>,
    /// The error is the name of what went wrong, for the event log.
    pub user_words: Box<dyn Fn() -> Result<UserWords, &'static str> + Send + Sync>,
}

impl InputService {
    /// Re-reads settings from `self.store`, rebuilding in background outside `self.slot` if `BuildConfig` changed,
    /// or applying `LiveConfig` in place otherwise. Preserves strict acyclic lock order (`rebuild_lock -> slot -> config`,
    /// never holding `slot` and `config` simultaneously).
    pub fn on_settings_changed(&self) {
        let _rebuild_guard = self.rebuild_lock.lock().unwrap_or_else(PoisonError::into_inner);
        let trace_was_on = self.tracer.is_enabled();
        let cpu0 = trace_was_on.then(sample_cpu);
        let mut start_ts_us = if trace_was_on { self.tracer.now_us() } else { 0 };
        let t0 = Instant::now();
        let mut next = match self.store.load() {
            Ok(s) => s,
            Err(e) => {
                super::report_store_failure("SettingsReloadLoad", e);
                return;
            }
        };
        let debug_trace_flag = next.debug_trace;
        self.tracer.sync_enabled(debug_trace_flag, SessionMeta::from_assets(&self.assets, &next, "settings_changed"));
        if !trace_was_on && self.tracer.is_enabled() {
            start_ts_us = self.tracer.now_us();
        }
        let mut rebuilt_engine = false;
        let mut rebuild_us = 0u64;
        let installed_immediately;
        let (old_live, old_settings, simplified_active) = {
            let g = self.config.read().unwrap_or_else(PoisonError::into_inner);
            (g.live.clone(), g.settings.clone(), g.client_config.simplified_output)
        };
        let shuangpin = if old_settings.affects_shuangpin(&next) {
            resolve_shuangpin(&next, self.user_files.as_ref())
        } else {
            Arc::clone(&old_live.shuangpin)
        };
        let user_words = self
            .user_files
            .as_ref()
            .filter(|_| old_settings.user_words_gen != next.user_words_gen)
            .and_then(read_user_words)
            .unwrap_or_else(|| Arc::clone(&old_live.user_words));
        let (new_build, new_live, mut next_client) =
            config::map_settings(&next, shuangpin, user_words, old_live.profile, 0, 0, LEARNING_STATUS_UNAVAILABLE);

        let need_live = old_live != new_live;
        let mut output_update = OutputUpdate::prepare(self, &old_settings, &next, simplified_active);
        let new_hashed = profile::build_hashed_profiles(&next.app_profiles);

        let mut rebuild_failed = false;
        let meta = {
            let mut cancelled_pending = None;
            let rebuild_profile = {
                let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
                if slot.build == new_build && slot.pending.is_some() {
                    cancelled_pending = slot.pending.take();
                }
                let target_build = slot.pending.as_ref().map_or(slot.build, |p| p.build);
                if target_build == new_build {
                    next_client.simplified_output = output_update.swap(&mut slot, &self.rerank_worker);
                    if need_live {
                        self.apply_live_changes_locked(&mut slot, &old_live, &new_live, true);
                    }
                    self.apply_forced_profile(&mut slot, next.profile_mode);
                    let displaced = self.install_if_idle(&mut slot);
                    self.sync_rerank(&mut slot);
                    Ok((displaced, slot.meta()))
                } else {
                    let prof = match next.profile_mode {
                        1 => Profile::Chat,
                        2 => Profile::Formal,
                        _ => slot.active_profile,
                    };
                    Err(prof)
                }
            };
            drop(cancelled_pending);

            match rebuild_profile {
                Ok((displaced, meta)) => {
                    installed_immediately = displaced.is_some();
                    drop(displaced);
                    meta
                }
                Err(cur_profile) => {
                    rebuilt_engine = true;
                    let mut build_live = new_live.clone();
                    build_live.profile = cur_profile;
                    let t_rb = Instant::now();
                    let built = Engine::from_assets(&self.assets, &new_build, &build_live);
                    rebuild_us = t_rb.elapsed().as_micros() as u64;
                    let (displaced_eng, displaced_pend, meta) = {
                        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
                        next_client.simplified_output = output_update.swap(&mut slot, &self.rerank_worker);
                        self.apply_forced_profile(&mut slot, next.profile_mode);
                        let old_pending = match built {
                            Ok(new_eng) => {
                                let levels_mask = (new_eng.rerank_levels() & 0x07) as u8;
                                let pending = PendingEngine {
                                    engine: new_eng,
                                    build: new_build,
                                    rerank_levels_mask: levels_mask,
                                };
                                if slot.composing && need_live {
                                    self.apply_live_changes_locked(&mut slot, &old_live, &new_live, false);
                                }
                                slot.pending.replace(pending)
                            }
                            Err(_) => {
                                rebuild_failed = true;
                                if need_live {
                                    self.apply_live_changes_locked(&mut slot, &old_live, &new_live, true);
                                }
                                None
                            }
                        };
                        let displaced = self.install_if_idle(&mut slot);
                        installed_immediately = displaced.is_some();
                        self.sync_rerank(&mut slot);
                        (displaced, old_pending, slot.meta())
                    };
                    drop((displaced_eng, displaced_pend));
                    meta
                }
            }
        };
        drop(output_update);
        if bopomola_protocol::ids::BENCH_BUILD && self.tracer.is_enabled() {
            let slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            SimplifiedOutput::trace_config(&self.tracer, slot.simplified.as_deref(), &next);
        }

        if rebuild_failed {
            next.layout = old_settings.layout;
            next.copy_pack_flags_from(&old_settings);
        }

        let mut cfg = self.config.write().unwrap_or_else(PoisonError::into_inner);
        let engine_updated = meta.rev > cfg.engine_rev;
        if meta.rev >= cfg.engine_rev {
            cfg.engine_rev = meta.rev;
            next_client.rerank_levels_mask = meta.rerank_levels_mask;
            next_client.loaded_packs_mask = meta.build.packs;
            next_client.layout = meta.build.layout as u8;
            next_client.learning_status_flags = meta.learning_status_flags;
        } else {
            next_client.rerank_levels_mask = cfg.client_config.rerank_levels_mask;
            next_client.loaded_packs_mask = cfg.client_config.loaded_packs_mask;
            next_client.layout = cfg.client_config.layout;
            next_client.learning_status_flags = cfg.client_config.learning_status_flags;
        }
        next_client.config_gen = cfg.config_gen;
        let changed =
            engine_updated || next_client != cfg.client_config || need_live || cfg.app_profiles_hashed != new_hashed;
        if changed {
            cfg.config_gen = cfg.config_gen.wrapping_add(1).max(1);
            next_client.config_gen = cfg.config_gen;
            cfg.client_config = next_client;
        }
        cfg.settings = next;
        cfg.live = new_live;
        cfg.app_profiles_hashed = new_hashed;
        drop(cfg);
        if self.tracer.is_enabled() {
            let dur_us = t0.elapsed().as_micros() as u64;
            let cpu_us = cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0));
            self.tracer.record_settings_reload(&SettingsReloadTrace {
                start_ts_us,
                dur_us,
                cpu_us,
                need_live,
                rebuilt_engine,
                rebuild_us,
                rebuild_failed,
                installed_immediately,
                debug_trace: debug_trace_flag,
            });
        }
    }

    fn apply_forced_profile(&self, slot: &mut EngineSlot, profile_mode: u8) {
        let profile = match profile_mode {
            1 => Profile::Chat,
            2 => Profile::Formal,
            _ => return,
        };
        if slot.engine.profile() != profile {
            if slot.engine.set_profile(profile).is_err() {
                self.reset_slot_and_owner(slot);
                crate::startup::report_failure(6, "SettingsReload", "ProfileFailed");
            } else {
                self.pred_worker.discard();
            }
        }
        slot.active_profile = slot.engine.profile();
    }

    fn apply_live_changes_locked(
        &self,
        slot: &mut EngineSlot,
        old_live: &LiveConfig,
        new_live: &LiveConfig,
        update_pending: bool,
    ) {
        if slot.engine.apply_changes(old_live, new_live).is_err() {
            self.reset_slot_and_owner(slot);
        } else if slot.build.layout == Layout::Flypy
            && !Arc::ptr_eq(&old_live.shuangpin, &new_live.shuangpin)
            && old_live.shuangpin.generation() != new_live.shuangpin.generation()
        {
            // Switching Double Pinyin schemes clears the Flypy buffer inside the engine; keep host slot state aligned.
            self.reset_slot_and_owner(slot);
        }
        if update_pending
            && let Some(p) = slot.pending.as_mut()
            && p.engine.apply_changes(old_live, new_live).is_err()
        {
            let _ = p.engine.reset(ResetMode::Discard);
            let _ = p.engine.set_ascii(false);
        }
        if !new_live.candidates.prediction {
            self.pred_worker.discard();
        }
    }

    fn install_if_idle(&self, slot: &mut EngineSlot) -> Option<Engine> {
        if slot.composing {
            return None;
        }
        let pending = slot.pending.take()?;
        self.clear_comp_state(slot);
        Some(install_engine(slot, pending))
    }

    pub(super) fn promote_pending_locked(&self, slot: &mut EngineSlot) -> (Option<Engine>, Option<EngineMeta>) {
        let old = self.install_if_idle(slot);
        let meta = old.as_ref().map(|_| slot.meta());
        (old, meta)
    }

    pub(super) fn publish_engine_meta(&self, meta: EngineMeta) -> u64 {
        let mut cfg = self.config.write().unwrap_or_else(PoisonError::into_inner);
        if meta.rev > cfg.engine_rev {
            cfg.engine_rev = meta.rev;
            cfg.config_gen = cfg.config_gen.wrapping_add(1).max(1);
            cfg.client_config.config_gen = cfg.config_gen;
            cfg.client_config.layout = meta.build.layout as u8;
            cfg.client_config.loaded_packs_mask = meta.build.packs;
            cfg.client_config.rerank_levels_mask = meta.rerank_levels_mask;
            cfg.client_config.learning_status_flags = meta.learning_status_flags;
        }
        cfg.config_gen
    }
}

/// Makes a rebuilt engine the live one and returns the old one, to be dropped outside the lock.
///
/// The learning file is read here, not when the engine was built: while a rebuilt engine waits for a composition to
/// end, the old one still learns words and can be told to forget them all. A copy read earlier would lose those words
/// or write the forgotten ones back.
fn install_engine(slot: &mut EngineSlot, mut new: PendingEngine) -> Engine {
    if let Some(dir) = &slot.learning_dir {
        slot.learning_unavailable = new.engine.learning_open(dir).is_err();
    }
    if new.engine.profile() != slot.active_profile && new.engine.set_profile(slot.active_profile).is_err() {
        slot.active_profile = new.engine.profile();
        crate::startup::report_failure(6, "EngineRebuild", "ProfileFailed");
    }
    slot.build = new.build;
    slot.rerank_levels_mask = new.rerank_levels_mask;
    slot.engine_rev += 1;
    std::mem::replace(&mut slot.engine, new.engine)
}

pub(super) fn resolve_shuangpin(s: &Settings, files: Option<&UserFiles>) -> Arc<ShuangpinScheme> {
    if s.shuangpin_scheme == 2
        && let Some(bytes) = files.and_then(|f| (f.shuangpin)())
        && let Ok(custom) = ShuangpinScheme::from_bytes(&bytes)
    {
        return Arc::new(custom);
    }
    ShuangpinScheme::builtin(s.shuangpin_builtin()).unwrap_or_else(|_| ShuangpinScheme::builtin_microsoft())
}

/// `None` when the file cannot be used, which is reported.
pub(super) fn read_user_words(files: &UserFiles) -> Option<Arc<UserWords>> {
    (files.user_words)().map(Arc::new).map_err(|kind| crate::startup::report_failure(6, "UserWords", kind)).ok()
}
