use super::output::{empty_out, run_engine_guarded};
use super::rerank::Owner;
use super::{ConnAuth, InputService, Snapshot};
use crate::debug_trace::sample_cpu;
use bopomola_engine::engine::{Engine, EngineError, Output};
use bopomola_protocol::Out;
use std::sync::{PoisonError, Weak};
use std::time::Instant;

impl InputService {
    pub(super) fn handle_pick(
        &self,
        me: Owner,
        shown_snap: u64,
        index: u32,
        allow_learning: bool,
        auth: &ConnAuth,
    ) -> Out {
        self.handle_choice("pick", me, allow_learning, auth, |e, snap, allow_write| {
            if let Some(refresh) = snap.and_then(|s| s.reconcile(e, shown_snap)) {
                e.set_learning(allow_write);
                return Ok(Some(refresh));
            }
            e.pick_with_context(index as usize, allow_write)
        })
    }

    pub(super) fn handle_insert_symbol(&self, me: Owner, symbol: char, allow_learning: bool, auth: &ConnAuth) -> Out {
        self.handle_choice("symbol", me, allow_learning, auth, |e, _, allow_write| {
            e.insert_symbol(symbol, allow_write).map(Some)
        })
    }

    /// What was chosen outside the keys. `act` gets the rerank snapshot not shown yet, and whether it may learn.
    fn handle_choice(
        &self,
        kind: &str,
        me: Owner,
        allow_learning: bool,
        auth: &ConnAuth,
        act: impl FnOnce(&mut Engine, Option<Snapshot>, bool) -> Result<Option<Output>, EngineError>,
    ) -> Out {
        self.activity.touch();
        let trace_on = self.tracer.is_enabled();
        let cpu0 = trace_on.then(sample_cpu);
        let start_ts_us = if trace_on { self.tracer.now_us() } else { 0 };
        let t0 = trace_on.then(Instant::now);
        let cfg_gen = self.config.read().unwrap_or_else(PoisonError::into_inner).config_gen;
        let (displaced, promoted, composing);
        let mut out = {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.owner != Some(me) {
                return empty_out(cfg_gen, true, true);
            }
            if !allow_learning {
                slot.completion = Weak::new();
            }
            let allow_write = auth.may_learn_write && allow_learning && slot.ctx_allow_learning;
            let snap = slot.snap.take();
            let res = match run_engine_guarded(&mut slot.engine, |e| act(e, snap, allow_write)) {
                Ok(Some(o)) => self.finalize_output(&mut slot, me, cfg_gen, false, o).0,
                Ok(None) => empty_out(cfg_gen, false, false),
                Err(()) => {
                    self.reset_slot_and_owner(&mut slot);
                    empty_out(cfg_gen, false, true)
                }
            };
            composing = slot.composing;
            (displaced, promoted) = self.promote_pending_locked(&mut slot);
            res
        };
        if trace_on {
            self.emit_action_trace(kind, me, start_ts_us, t0, cpu0, composing, &out);
        }
        drop(displaced);
        if let Some(meta) = promoted {
            out.config_gen = self.publish_engine_meta(meta);
        }
        out
    }
}
