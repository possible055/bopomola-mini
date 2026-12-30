use super::keyboard::pending::{CandPendingAction, classify_cand_action_pending};
use super::{TextService_Impl, keyboard_elsewhere_now};
use crate::document::doc;
use crate::input::cjk_spacing::LastCharKind;
use crate::input::keys::{self, Mods};
use crate::input::privacy_gate::{self, HwndEditKind};
use crate::input::shift_tap;
use crate::link::client;
use crate::tsf::same_com_identity;
use crate::ui::candidate as cand;
use crate::ui::keypad::{self, Action, KeypadKey};
use crate::ui::modehint;
use std::cell::Cell;
use std::rc::Rc;
use windows::Win32::Foundation::LPARAM;
use windows::Win32::UI::Shell::{QUNS_RUNNING_D3D_FULL_SCREEN, SHQueryUserNotificationState};
use windows::Win32::UI::TextServices::{
    ITfContext, ITfKeystrokeMgr, ITfThreadMgrEx, TF_MOD_ALT, TF_MOD_CONTROL, TF_MOD_ON_KEYUP, TF_PRESERVEDKEY,
    TF_TMAE_UIELEMENTENABLEDONLY,
};
use windows_core::{GUID, IUnknownImpl, Interface};

const VK_COMMA: u32 = 0xBC;
/// `Ctrl+Alt+,` and its release, as `ITfKeystrokeMgr::PreserveKey` knows them.
const SHORTCUT: (GUID, TF_PRESERVEDKEY) = (
    GUID::from_u128(0xcce19c7d_2e8d_4c81_87d3_c50b192c5f00),
    TF_PRESERVEDKEY { uVKey: VK_COMMA, uModifiers: TF_MOD_CONTROL | TF_MOD_ALT },
);
const SHORTCUT_UP: (GUID, TF_PRESERVEDKEY) = (
    GUID::from_u128(0x8af2cd24_7cc1_4199_b78b_54000f654b1c),
    TF_PRESERVEDKEY { uVKey: VK_COMMA, uModifiers: TF_MOD_CONTROL | TF_MOD_ALT | TF_MOD_ON_KEYUP },
);
/// A preserved key comes without the repeat flag: presses closer than this, with no release seen, are one held key.
const REPEAT_WINDOW_MS: u64 = 1200;

const fn is_shortcut(vk: u32, mods: Mods) -> bool {
    vk == VK_COMMA && mods.ctrl && mods.alt && !mods.shift && !mods.win
}

pub(in crate::com::service) fn preserve_shortcut(ks: &ITfKeystrokeMgr, tid: u32) {
    if client::may_connect() {
        let name: Vec<u16> = "BopoMola Mini Symbol Keypad".encode_utf16().collect();
        for (guid, key) in [&SHORTCUT, &SHORTCUT_UP] {
            // SAFETY: live interface and arguments. Without the shortcut the keys still come through the key event sink.
            let _ = unsafe { ks.PreserveKey(tid, guid, key, &name) };
        }
    }
}

pub(in crate::com::service) fn unpreserve_shortcut(ks: &ITfKeystrokeMgr) {
    for (guid, key) in [&SHORTCUT, &SHORTCUT_UP] {
        // SAFETY: live interface and arguments; fails when the key was not preserved.
        let _ = unsafe { ks.UnpreserveKey(guid, key) };
    }
}

/// A game that has the screen to itself would show no keypad, while the keypad took its keys.
fn game_has_the_screen() -> bool {
    // SAFETY: plain query.
    unsafe { SHQueryUserNotificationState() }.is_ok_and(|state| state == QUNS_RUNNING_D3D_FULL_SCREEN)
}

enum KeypadUse {
    /// The repeat of a key the keypad has already answered.
    Repeat,
    Shortcut,
    Key(KeypadKey),
}

impl TextService_Impl {
    pub(in crate::com::service) fn close_keypad(&self) {
        keypad::close();
        cand::release();
    }

    /// Whether `ctx` takes symbols now: it is typed Chinese in and is not a password field.
    fn takes_symbols(&self, ctx: &ITfContext) -> bool {
        Self::context_usable(ctx)
            && self.keyboard_open()
            && !self.is_ascii_mode(ctx)
            // SAFETY: live context; only the window of its view is looked at.
            && unsafe { privacy_gate::classify_context_edit(ctx) } != HwndEditKind::Password
    }

    /// Whether the app draws all input windows itself, so that none may be shown.
    fn app_draws_windows(&self) -> bool {
        self.thread_mgr
            .borrow()
            .as_ref()
            .and_then(|m| m.cast::<ITfThreadMgrEx>().ok())
            // SAFETY: live interface.
            .and_then(|m| unsafe { m.GetActiveFlags() }.ok())
            .is_some_and(|flags| flags & TF_TMAE_UIELEMENTENABLEDONLY != 0)
    }

    fn may_open_keypad(&self, ctx: &ITfContext) -> bool {
        client::may_connect()
            && !client::has_pending_key()
            && self.takes_symbols(ctx)
            && !self.app_draws_windows()
            && !game_has_the_screen()
    }

    fn keypad_use(&self, ctx: &ITfContext, vk: u32, mods: Mods, repeat: bool) -> Option<KeypadUse> {
        if self.keypad_held.get().is_some_and(|(held, _)| held == vk) {
            if repeat {
                return Some(KeypadUse::Repeat);
            }
            if !is_shortcut(vk, mods) {
                self.keypad_held.set(None); // its release went elsewhere
            }
        }
        if is_shortcut(vk, mods) {
            return (keypad::is_open() || self.may_open_keypad(ctx)).then_some(KeypadUse::Shortcut);
        }
        if !keypad::is_open() {
            return None;
        }
        if !self.takes_symbols(ctx) {
            self.close_keypad();
            return None;
        }
        KeypadKey::of(vk, mods).map(KeypadUse::Key)
    }

    pub(in crate::com::service) fn keypad_takes_key(
        &self,
        ctx: &ITfContext,
        vk: u32,
        mods: Mods,
        lparam: LPARAM,
    ) -> bool {
        self.keypad_use(ctx, vk, mods, shift_tap::is_repeat_lparam(lparam.0)).is_some()
    }

    /// Answers a key-down that is the keypad's. `false`: it is not.
    pub(in crate::com::service) fn keypad_key_down(
        &self,
        ctx: &ITfContext,
        vk: u32,
        mods: Mods,
        lparam: LPARAM,
    ) -> bool {
        let repeat = shift_tap::is_repeat_lparam(lparam.0);
        let Some(used) = self.keypad_use(ctx, vk, mods, repeat) else {
            self.keypad_held.set(None);
            return false;
        };
        let key = match used {
            KeypadUse::Repeat => return true,
            KeypadUse::Shortcut => return self.press_keypad_shortcut(ctx, repeat),
            KeypadUse::Key(key) => key,
        };
        // One press, one symbol, and none of its repeats for the app when the keypad has closed.
        let once = matches!(key, KeypadKey::Slot(_) | KeypadKey::Enter | KeypadKey::Pin | KeypadKey::Close);
        self.keypad_held.set(once.then(|| (vk, client::now_ms())));
        if once && repeat {
            return true;
        }
        let stays = match key {
            KeypadKey::Close => false,
            KeypadKey::Slot(_) | KeypadKey::Enter => {
                let slot = if let KeypadKey::Slot(i) = key { Some(i) } else { None };
                let typed = keypad::symbol(slot).is_some_and(|symbol| self.type_symbol(ctx, symbol));
                !typed || keypad::is_pinned()
            }
            _ => keypad::turn(key),
        };
        if !stays {
            self.close_keypad();
        }
        true
    }

    /// Opens or closes the keypad. `false`: it may not open here, so the key goes to the app.
    fn press_keypad_shortcut(&self, ctx: &ITfContext, repeat: bool) -> bool {
        let now = client::now_ms();
        let held = self.keypad_held.replace(Some((VK_COMMA, now)));
        if repeat || held.is_some_and(|(vk, at)| vk == VK_COMMA && now.saturating_sub(at) <= REPEAT_WINDOW_MS) {
            return true;
        }
        if keypad::is_open() {
            self.close_keypad();
            return true;
        }
        let opened = self.open_keypad(ctx);
        if !opened {
            self.keypad_held.set(None);
        }
        opened
    }

    /// `ITfKeyEventSink::OnPreservedKey`. `None`: the key is not the keypad's.
    pub(in crate::com::service) fn keypad_preserved_key(&self, ctx: Option<&ITfContext>, guid: &GUID) -> Option<bool> {
        if *guid == SHORTCUT_UP.0 {
            self.keypad_held.set(None);
            return Some(false);
        }
        if *guid != SHORTCUT.0 {
            return None;
        }
        self.shift_tap.borrow_mut().interrupt();
        let Some(ctx) = ctx.filter(|_| self.active.get() && !client::blocked()) else { return Some(false) };
        self.on_key_focus_reconcile(ctx);
        let _ = self.sync_observed_openclose();
        Some((keypad::is_open() || self.may_open_keypad(ctx)) && self.press_keypad_shortcut(ctx, false))
    }

    /// A key-up: what is pressed next is a new press.
    pub(in crate::com::service) fn keypad_key_up(&self, vk: u32) {
        if self.keypad_held.get().is_some_and(|(held, _)| held == vk || keys::is_ctrl_or_alt_vk(vk)) {
            self.keypad_held.set(None);
        }
    }

    fn open_keypad(&self, ctx: &ITfContext) -> bool {
        let allowed = Rc::new(Cell::new(false));
        let near = Rc::new(Cell::new(None));
        let (allowed2, near2, ctx2) = (allowed.clone(), near.clone(), ctx.clone());
        let svc = self.to_object();
        let granted = doc::request(ctx, self.tid.get(), doc::SYNC_READ, move |ec| {
            let svc = svc.get();
            let privacy = svc
                .composition_privacy(ec, &ctx2)
                // SAFETY: `ec` is the running read session on `ctx2`.
                .unwrap_or_else(|| unsafe { privacy_gate::sample_context(ec, &ctx2, None) });
            if !privacy.blocks_hint() {
                let comp = svc.comp.borrow().clone().filter(|c| same_com_identity(&c.ctx, &ctx2));
                // SAFETY: as above.
                allowed2.set(comp.is_some() || unsafe { privacy_gate::selection(ec, &ctx2) }.is_some());
                near2.set(modehint::capture_from_context(ec, &ctx2, comp.as_ref().map(|c| &c.composition)));
            }
            Ok(())
        });
        if granted.is_err() || !allowed.get() {
            return false;
        }
        modehint::hide();
        cand::hold();
        let svc = self.to_object();
        if !keypad::show(near.take(), Rc::new(move |action| svc.handle_keypad_action(action))) {
            cand::release();
            return false;
        }
        true
    }

    /// The mouse on the keypad. A click leaves it open for the next one.
    fn handle_keypad_action(&self, action: Action) {
        crate::guard::run(
            (),
            || {
                let usable = self.active.get()
                    && !self.thread_unfocused.get()
                    && !client::blocked()
                    && !keyboard_elsewhere_now();
                let ctx = usable
                    .then(|| self.focused_dim())
                    .flatten()
                    // SAFETY: live interface; no `RefCell` borrow held.
                    .and_then(|dim| unsafe { dim.GetTop() }.ok())
                    .filter(|ctx| self.takes_symbols(ctx));
                match (action, ctx) {
                    (Action::Insert(symbol), Some(ctx)) => _ = self.type_symbol(&ctx, symbol),
                    _ => self.close_keypad(),
                }
            },
            || self.cleanup_after_panic(true),
        );
    }

    /// Puts `symbol` into the composition, or into the text when nothing is composed. Whether it is there now; while the host still
    /// owes answers for earlier keys nothing is typed, as the symbol would come before them.
    fn type_symbol(&self, ctx: &ITfContext, symbol: char) -> bool {
        if matches!(classify_cand_action_pending(client::peek_pending_key()), CandPendingAction::NeedReapSession) {
            self.apply_answers(None);
        }
        if client::has_pending_key() {
            return false;
        }
        if self.comp.borrow().is_some() {
            return self.choose(cand::CandAction::Symbol(symbol));
        }
        let typed = Rc::new(Cell::new(false));
        let (typed2, ctx2) = (typed.clone(), ctx.clone());
        let svc = self.to_object();
        let _ = doc::request(ctx, self.tid.get(), doc::SYNC_WRITE, move |ec| {
            svc.last_char_kind.set(LastCharKind::Unknown);
            // SAFETY: `ec` is the running edit session on `ctx2`.
            if !unsafe { privacy_gate::sample_context(ec, &ctx2, None) }.blocks_hint() {
                doc::insert_char(ec, &ctx2, symbol)?;
                svc.last_char_kind.set(LastCharKind::Other);
                typed2.set(true);
            }
            Ok(())
        });
        if !typed.get() {
            self.close_keypad();
        }
        typed.get()
    }
}
