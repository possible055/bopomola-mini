use super::{EngineMeta, EngineSlot, InputService, PendingEngine};
use crate::config::{self, profile};
use crate::debug_trace::{sample_cpu, SessionMeta, SettingsReloadTrace};
use crate::simplified::SimplifiedConverter;
use bopomola_config::Settings;
use bopomola_engine::api::LiveConfig;
use bopomola_engine::engine::{Engine, Layout, ResetMode};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_protocol::LEARNING_STATUS_UNAVAILABLE;
use std::sync::{Arc, PoisonError};
use std::time::Instant;

impl InputService {
    /// Re-reads settings from `self.store`, rebuilding in background outside `self.slot` if `BuildConfig` changed,
    /// or applying `LiveConfig` in place otherwise. Preserves strict acyclic lock order (`rebuild_lock -> slot -> config`,
    /// never holding `slot` and `config` simultaneously).
    pub fn on_settings_changed(&self) {
        let _rebuild_guard = self.rebuild_lock.lock().unwrap_or_else(PoisonError::into_inner);
        let trace_was_on = self.tracer.is_enabled();
        let start_ts_us = self.tracer.now_us();
        let t0 = Instant::now();
        let cpu0 = if trace_was_on { Some(sample_cpu()) } else { None };
        let mut next = self.store.load();
        let debug_trace_flag = next.debug_trace;
        self.tracer.sync_enabled(
            debug_trace_flag,
            SessionMeta { asset_mode: self.assets.mode(), settings: &next, reason: "settings_changed" },
        );
        let mut rebuilt_engine = false;
        let mut rebuild_us = 0u64;
        let mut installed_immediately = false;
        let shuangpin = resolve_shuangpin(&next, self.shuangpin_loader.as_deref());
        let (old_live, old_settings) = {
            let g = self.config.read().unwrap_or_else(PoisonError::into_inner);
            (g.live.clone(), g.settings.clone())
        };
        let (new_build, new_live, mut next_client) =
            config::map_settings(&next, shuangpin, old_live.profile, 0, 0, LEARNING_STATUS_UNAVAILABLE);

        let need_live = old_live != new_live;
        let simplified_changed = old_settings.simplified_output != next.simplified_output;
        let mut new_simplified = if simplified_changed {
            next.simplified_output.then(|| load_simplified(self.assets.install_dir())).flatten()
        } else {
            None
        };
        if simplified_changed {
            next.simplified_output = new_simplified.is_some();
            next_client.simplified_output = next.simplified_output;
        }
        let new_hashed = profile::build_hashed_profiles(&next.app_profiles);

        let mut rebuild_failed = false;
        let meta = {
            let mut cancelled_pending = None;
            let mut displaced_simp = None;
            let rebuild_profile = {
                let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
                if slot.build == new_build && slot.pending.is_some() {
                    cancelled_pending = slot.pending.take();
                }
                let target_build = slot.pending.as_ref().map_or(slot.build, |p| p.build);
                if target_build == new_build {
                    if need_live {
                        self.apply_live_changes_locked(&mut slot, &old_live, &new_live, true);
                    }
                    if simplified_changed {
                        displaced_simp = std::mem::replace(&mut slot.simplified, new_simplified.take());
                    }
                    slot.simplified_on = next.simplified_output;
                    self.apply_forced_profile(&mut slot, next.profile_mode);
                    self.sync_rerank(&mut slot);
                    Ok(slot.meta())
                } else {
                    let prof = match next.profile_mode {
                        1 => Profile::Chat,
                        2 => Profile::Formal,
                        _ => slot.active_profile,
                    };
                    Err(prof)
                }
            };
            drop((cancelled_pending, displaced_simp));

            match rebuild_profile {
                Ok(meta) => meta,
                Err(cur_profile) => {
                    rebuilt_engine = true;
                    let mut build_live = new_live.clone();
                    build_live.profile = cur_profile;
                    let t_rb = Instant::now();
                    let built = Engine::from_assets(&self.assets, &new_build, &build_live);
                    rebuild_us = t_rb.elapsed().as_micros() as u64;
                    let (displaced_eng, displaced_pend, displaced_simp2, meta) = {
                        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
                        let simp = if simplified_changed {
                            std::mem::replace(&mut slot.simplified, new_simplified.take())
                        } else {
                            None
                        };
                        slot.simplified_on = next.simplified_output;
                        self.apply_forced_profile(&mut slot, next.profile_mode);
                        let result = match built {
                            Ok(new_eng) => {
                                let levels_mask = (new_eng.rerank_levels() & 0x07) as u8;
                                let pending = PendingEngine {
                                    engine: new_eng,
                                    build: new_build,
                                    rerank_levels_mask: levels_mask,
                                };
                                if slot.owner.is_none() || !slot.composing {
                                    installed_immediately = true;
                                    let old_pending = slot.pending.take();
                                    let old_eng = install_engine(&mut slot, pending);
                                    self.clear_comp_state(&mut slot);
                                    (Some(old_eng), old_pending, simp, slot.meta())
                                } else {
                                    if need_live {
                                        self.apply_live_changes_locked(&mut slot, &old_live, &new_live, false);
                                    }
                                    let old_pending = slot.pending.replace(pending);
                                    (None, old_pending, simp, slot.meta())
                                }
                            }
                            Err(_) => {
                                rebuild_failed = true;
                                if need_live {
                                    self.apply_live_changes_locked(&mut slot, &old_live, &new_live, true);
                                }
                                self.apply_forced_profile(&mut slot, next.profile_mode);
                                (None, None, simp, slot.meta())
                            }
                        };
                        self.sync_rerank(&mut slot);
                        result
                    };
                    drop((displaced_eng, displaced_pend, displaced_simp2));
                    meta
                }
            }
        };

        if rebuild_failed {
            copy_build_settings(&mut next, &old_settings);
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
            let cpu_us = cpu0.map_or(0, |c0| sample_cpu().delta_total_us(c0));
            self.tracer.record_settings_reload(&SettingsReloadTrace {
                start_ts_us,
                dur_us: t0.elapsed().as_micros() as u64,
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
        if slot.engine.profile() != profile && slot.engine.set_profile(profile).is_err() {
            self.reset_slot_and_owner(slot);
            crate::startup::report_failure(6, "SettingsReload", "ProfileFailed");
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
            && old_live.shuangpin.gen() != new_live.shuangpin.gen()
        {
            // Switching Double Pinyin schemes clears the Flypy buffer inside the engine; keep host slot state aligned.
            self.reset_slot_and_owner(slot);
        }
        if update_pending {
            if let Some(p) = slot.pending.as_mut() {
                if p.engine.apply_changes(old_live, new_live).is_err() {
                    let _ = p.engine.reset(ResetMode::Discard);
                    let _ = p.engine.set_ascii(false);
                }
            }
        }
        if !new_live.candidates.prediction {
            self.pred_worker.discard();
        }
    }

    pub(super) fn promote_pending_locked(&self, slot: &mut EngineSlot) -> (Option<Engine>, Option<EngineMeta>) {
        let Some(pending) = slot.pending.take() else {
            return (None, None);
        };
        let old = install_engine(slot, pending);
        (Some(old), Some(slot.meta()))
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

fn copy_build_settings(dst: &mut Settings, src: &Settings) {
    dst.layout = src.layout;
    dst.pack_acg = src.pack_acg;
    dst.pack_quotes = src.pack_quotes;
    dst.pack_it = src.pack_it;
    dst.pack_meme = src.pack_meme;
    dst.pack_beauty = src.pack_beauty;
    dst.pack_medical = src.pack_medical;
    dst.pack_legal = src.pack_legal;
    dst.pack_astro = src.pack_astro;
    dst.pack_acgmeme = src.pack_acgmeme;
}

pub(super) fn resolve_shuangpin(
    s: &Settings,
    loader: Option<&(dyn Fn() -> Option<Vec<u8>> + Send + Sync)>,
) -> Arc<ShuangpinScheme> {
    if s.shuangpin_scheme == 2 {
        if let Some(bytes) = loader.and_then(|f| f()) {
            if let Ok(custom) = ShuangpinScheme::from_bytes(&bytes) {
                return Arc::new(custom);
            }
        }
    }
    ShuangpinScheme::builtin(s.shuangpin_builtin()).unwrap_or_else(|_| ShuangpinScheme::builtin_microsoft())
}

pub(super) fn load_simplified(data_dir: &std::path::Path) -> Option<Arc<SimplifiedConverter>> {
    match SimplifiedConverter::load_from_install_dir(data_dir) {
        Ok(table) => Some(Arc::new(table)),
        Err(e) => {
            let kind = match e {
                crate::simplified::LoadError::Io => "Io",
                crate::simplified::LoadError::InvalidTable => "InvalidTable",
            };
            crate::startup::report_failure(6, "SimplifiedOutput", kind);
            None
        }
    }
}
