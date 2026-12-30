use super::keyboard::rules::mode_hint_enabled;
use super::mode::{has_dim, toggle_dim};
use super::{TextService, TextService_Impl};
use crate::document::doc;
use crate::input::cjk_spacing::{self, LastCharKind};
use crate::input::keys::{self, Mods};
use crate::input::privacy_gate::{self, HwndEditKind};
use crate::input::{appinfo, shift_tap};
use crate::link::client;
use crate::ui::modehint;
use bopomola_protocol::Out;
use std::cell::Cell;
use std::rc::Rc;
use windows::Win32::Foundation::LPARAM;
use windows::Win32::UI::TextServices::{ITfContext, ITfDocumentMgr};
use windows_core::{IUnknownImpl, Result};

/// Password fields stay half-width.
fn field_stays_half(ec: u32, ctx: &ITfContext) -> bool {
    // SAFETY: `ec` is the running edit session on `ctx`.
    unsafe { privacy_gate::sample_context(ec, ctx, None) }.blocks_hint()
}

impl TextService {
    /// The full-width state of the document of `ctx`, while the settings have one.
    fn full_width_in(&self, ctx: &ITfContext) -> bool {
        !self.full_width_dims.borrow().is_empty()
            && client::last_config().is_some_and(|c| keys::has_full_width(&c))
            && self.doc_mgr_for(ctx).is_some_and(|d| has_dim(&self.full_width_dims, &d))
    }

    /// Whether characters typed in `ctx` now are full-width.
    pub(in crate::com::service) fn types_full_width(&self, ec: u32, ctx: &ITfContext) -> bool {
        self.full_width_in(ctx) && !field_stays_half(ec, ctx)
    }

    /// Takes over the state a `Shift+Space` switched to in the core. `Some`: the new state.
    pub(in crate::com::service) fn adopt_full_width(
        &self,
        ec: u32,
        ctx: &ITfContext,
        vk: u32,
        mods: Mods,
        out: &Out,
    ) -> Option<bool> {
        let switched = keys::is_width_toggle(vk, mods)
            && out.handled
            && out.full_width != self.full_width_in(ctx)
            && !field_stays_half(ec, ctx);
        switched.then(|| self.toggle_full_width(ctx)).flatten()
    }

    fn toggle_full_width(&self, ctx: &ITfContext) -> Option<bool> {
        self.doc_mgr_for(ctx).map(|d| toggle_dim(&self.full_width_dims, &d))
    }

    /// Answers a key the core left to the app: switches the width (`Some`: the new state), or types its character as wide as the field wants it.
    pub(in crate::com::service) fn type_passed_char(
        &self,
        ec: u32,
        ctx: &ITfContext,
        (ch, vk, mods): (char, u32, Mods),
        spacing_on: bool,
        kind: &mut LastCharKind,
    ) -> Result<Option<bool>> {
        if keys::is_width_toggle(vk, mods)
            && client::last_config().is_some_and(|c| keys::has_full_width(&c))
            && !field_stays_half(ec, ctx)
        {
            return Ok(self.toggle_full_width(ctx));
        }
        if self.types_full_width(ec, ctx) {
            doc::insert_char(ec, ctx, keys::full_width(ch))?;
            *kind = LastCharKind::Other;
        } else if spacing_on && *kind == LastCharKind::Han && cjk_spacing::strict_ascii_alnum(vk, mods).is_some() {
            doc::insert_spaced_ascii(ec, ctx, ch, kind)?;
        } else {
            doc::insert_char(ec, ctx, ch)?;
            *kind = cjk_spacing::passthrough_next_kind(vk, mods);
        }
        Ok(None)
    }
}

impl TextService_Impl {
    /// With nothing composed, whether the shell answers the key itself (`keys::shell_types`).
    pub(in crate::com::service) fn answers_idle_key(&self, ctx: &ITfContext, vk: u32, mods: Mods, open: bool) -> bool {
        let cfg = if keys::is_width_toggle(vk, mods) { client::config_for_shift_tap() } else { client::last_config() };
        cfg.is_some_and(|c| {
            keys::shell_types(&c, vk, mods, self.full_width_in(ctx), || !open || self.is_ascii_mode(ctx))
        }) && appinfo::process_info().is_some_and(|i| !i.privacy_blocked)
            // SAFETY: live context; only the window of its view is looked at.
            && unsafe { privacy_gate::classify_context_edit(ctx) } != HwndEditKind::Password
    }

    /// Whether the key is the repeat of a held `Shift+Space`, which switches once.
    pub(in crate::com::service) fn is_held_width_toggle(&self, vk: u32, mods: Mods, lparam: LPARAM) -> bool {
        keys::is_width_toggle(vk, mods)
            && shift_tap::is_repeat_lparam(lparam.0)
            && client::last_config().is_some_and(|c| keys::has_full_width(&c))
    }

    /// Answers a key `answers_idle_key` claimed. `false`: nothing was written, so the key goes to the app and types half-width.
    pub(in crate::com::service) fn answer_idle_key(&self, ctx: &ITfContext, vk: u32, mods: Mods, open: bool) -> bool {
        let Some(ch) = keys::passthrough_ascii(vk, mods) else { return false };
        let hint = Rc::new(Cell::new(None));
        let (hint2, ctx2) = (hint.clone(), ctx.clone());
        let svc = self.to_object();
        let spacing_on = self.cjk_spacing_active();
        let granted = doc::request(ctx, self.tid.get(), doc::SYNC_WRITE, move |ec| {
            let svc = svc.get();
            let mut kind = svc.last_char_kind.replace(LastCharKind::Unknown);
            if let Some(on) = svc.type_passed_char(ec, &ctx2, (ch, vk, mods), spacing_on, &mut kind)? {
                hint2.set(modehint::capture_from_context(ec, &ctx2, None).map(|target| (target, on)));
            }
            svc.last_char_kind.set(kind);
            Ok(())
        });
        if keys::is_width_toggle(vk, mods) {
            self.show_width_hint(hint.take());
        } else {
            self.maybe_show_passthrough_idle_hint(ctx, vk, mods, !open || self.is_ascii_mode(ctx));
        }
        granted.is_ok()
    }

    pub(in crate::com::service) fn show_width_hint(&self, hint: Option<(modehint::HintTarget, bool)>) {
        if let Some((target, full_width)) = hint
            && mode_hint_enabled(client::last_config())
        {
            modehint::show_full_width(target, full_width);
        }
    }

    pub(crate) fn full_width_for_menu(&self) -> bool {
        self.focused_dim().is_some_and(|d| has_dim(&self.full_width_dims, &d))
    }

    pub(crate) fn toggle_full_width_from_menu(&self) {
        if self.active.get()
            && !client::has_pending_key()
            && let Some(d) = self.focused_dim()
        {
            toggle_dim(&self.full_width_dims, &d);
        }
    }

    pub(in crate::com::service) fn forget_full_width(&self, key: usize) {
        let removed: Vec<(usize, ITfDocumentMgr)> =
            self.full_width_dims.borrow_mut().extract_if(.., |(k, _)| *k == key).collect();
        drop(removed);
    }
}
