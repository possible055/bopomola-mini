use super::layout::{self, Rect};
use super::{visibility, Show};
use crate::com::settings_launch;
use crate::document::doc;
use crate::document::layout_retry::CompAnchorCache;
use crate::input::{appinfo, privacy_gate};
use crate::tsf::com_identity_key;
use bopomola_protocol::{ClientConfig, Out};
use std::ffi::c_void;
use windows::core::BOOL;
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::TextServices::{ITfComposition, ITfContext};
use windows::Win32::UI::WindowsAndMessaging::{GetGUIThreadInfo, GetWindowThreadProcessId, IsWindow, GUITHREADINFO};

/// Cached once per host process via `appinfo::raw_exe_basename()` (AppContainer-safe, zero per-key OS calls).
pub fn host_is_browser() -> bool {
    appinfo::raw_exe_basename().is_some_and(visibility::is_browser_exe)
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum GuiCaret {
    Hit(RECT, HWND),
    PasswordBlocked,
    None,
}

pub(crate) fn gui_thread_caret_from_info(tid: u32, gui: &GUITHREADINFO) -> GuiCaret {
    // SAFETY: plain read-only queries on window handle validated for existence and current-thread ownership.
    unsafe {
        if gui.hwndCaret.0.is_null()
            || !IsWindow(Some(gui.hwndCaret)).as_bool()
            || GetWindowThreadProcessId(gui.hwndCaret, None) != tid
        {
            return GuiCaret::None;
        }
        if privacy_gate::hwnd_is_edit_password(gui.hwndCaret) {
            return GuiCaret::PasswordBlocked;
        }
        if !layout::rect_usable(gui.rcCaret.left, gui.rcCaret.top, gui.rcCaret.right, gui.rcCaret.bottom) {
            return GuiCaret::None;
        }
        let mut tl = POINT { x: gui.rcCaret.left, y: gui.rcCaret.top };
        let mut br = POINT { x: gui.rcCaret.right, y: gui.rcCaret.bottom };
        if !ClientToScreen(gui.hwndCaret, &mut tl).as_bool() || !ClientToScreen(gui.hwndCaret, &mut br).as_bool() {
            return GuiCaret::None;
        }
        if !layout::rect_usable(tl.x, tl.y, br.x, br.y) {
            return GuiCaret::None;
        }
        GuiCaret::Hit(RECT { left: tl.x, top: tl.y, right: br.x, bottom: br.y }, gui.hwndCaret)
    }
}

fn gui_thread_caret() -> GuiCaret {
    // SAFETY: plain thread-local GUI thread info query.
    unsafe {
        let tid = GetCurrentThreadId();
        let mut gui = GUITHREADINFO { cbSize: std::mem::size_of::<GUITHREADINFO>() as u32, ..Default::default() };
        if GetGUIThreadInfo(tid, &mut gui).is_err() {
            return GuiCaret::None;
        }
        gui_thread_caret_from_info(tid, &gui)
    }
}

/// Read inside an edit session: applies the shared `BrowserFirstSyllable`, 5-scope password/PIN, and Win32
/// Edit/RichEdit `ES_PASSWORD` gates (WIN-W4 F8 / W8-04; `PRIVATE_ONLY` codes `4/5/6/60/61` still show the window),
/// captures `doc_mgr` and `GetTextExt` with fallback to `CompAnchorCache` and same-thread `GetGUIThreadInfo`.
/// Returns `None` when neither D2D nor UILess may show.
#[allow(clippy::too_many_arguments)]
pub fn capture(
    ec: u32,
    ctx: &ITfContext,
    composition: &ITfComposition,
    out: &Out,
    cfg: &ClientConfig,
    suppress_cand: bool,
    anchor_cache: &mut CompAnchorCache,
) -> Option<Show> {
    if suppress_cand {
        return None;
    }
    let (mode, selected) = layout::mode_of(out)?;
    if visibility::hides_first_syllable_row(cfg, out, host_is_browser()) {
        return None;
    }
    // SAFETY: live interfaces; out parameters are locals.
    unsafe {
        let allow_e_fail = match privacy_gate::classify_context_edit(ctx) {
            privacy_gate::HwndEditKind::Password => return None,
            privacy_gate::HwndEditKind::RichEditNonPassword => true,
            privacy_gate::HwndEditKind::Other => false,
        };
        let range = composition.GetRange().ok()?;
        if privacy_gate::sample_range(ec, ctx, &range, allow_e_fail).suppress_cand {
            return None;
        }
        let doc_mgr = ctx.GetDocumentMgr().ok();
        let anchor_span = layout::anchor_span(out);
        let comp_key = com_identity_key(composition);
        let ctx_key = com_identity_key(ctx);

        let mut primary: Option<(RECT, HWND)> = None;
        if let Ok(view) = ctx.GetActiveView() {
            let mut r = RECT::default();
            let mut clipped = BOOL(0);
            if let Some((start, len)) = anchor_span {
                if let Some(sub) = doc::sub_range(ec, &range, start, len) {
                    if view.GetTextExt(ec, &sub, &mut r, &mut clipped).is_ok()
                        && layout::rect_usable(r.left, r.top, r.right, r.bottom)
                    {
                        primary = Some((r, view.GetWnd().unwrap_or_default()));
                    }
                }
            }
            if primary.is_none() {
                r = RECT::default();
                clipped = BOOL(0);
                if view.GetTextExt(ec, &range, &mut r, &mut clipped).is_ok()
                    && layout::rect_usable(r.left, r.top, r.right, r.bottom)
                {
                    primary = Some((r, view.GetWnd().unwrap_or_default()));
                }
            }
        }

        let (rect, owner, needs_layout_retry) = if let Some((r, owner)) = primary {
            anchor_cache.record(
                comp_key,
                ctx_key,
                Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
                owner.0 as usize,
            );
            (Some(r), owner, false)
        } else if let Some((cached_rect, owner_raw)) = anchor_cache.get(comp_key, ctx_key) {
            (
                Some(RECT {
                    left: cached_rect.left,
                    top: cached_rect.top,
                    right: cached_rect.right,
                    bottom: cached_rect.bottom,
                }),
                HWND(owner_raw as *mut c_void),
                true,
            )
        } else {
            match gui_thread_caret() {
                GuiCaret::Hit(r, hwnd) => (Some(r), hwnd, true),
                GuiCaret::PasswordBlocked => return None,
                GuiCaret::None => (None, HWND::default(), true),
            }
        };

        if selected.is_none() && rect.is_none() {
            return None;
        }
        Some(Show {
            rect,
            owner,
            doc_mgr,
            items: out.candidates.clone(),
            selected,
            mode,
            columns: out.candidate_columns,
            candidate_first: out.candidate_first,
            candidate_total: out.candidate_total,
            key_scheme: cfg.key_scheme,
            candidate_size: cfg.candidate_size,
            show_settings: settings_launch::can_launch_settings(),
            needs_layout_retry,
            anchor_span,
        })
    }
}
