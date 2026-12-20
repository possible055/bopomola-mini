//! Pure cross-platform state machines for `WIN-CAND-NOLAYOUT`:
//! - Layer 1 (`DocEditPlan`, `plan_preedit_edit`): minimal TSF document writes when preedit/highlight/cursor are unchanged.
//! - Layer 2 (`CompAnchorCache`, `LayoutRetryGate`): per-composition last-known anchor cache with anti-ABA clearing
//!   and bounded `ITfTextLayoutSink::OnLayoutChange` retry gating.
//!
//! No Win32 types or imports: compiles and executes all unit tests on macOS, Linux, and Windows.
use crate::ui::candidate::layout::{rect_usable, Rect};

/// Maximum `OnLayoutChange` -> `ASYNC_READ` anchor retry attempts per fallback presentation.
pub const MAX_LAYOUT_RETRY_ATTEMPTS: u8 = 3;

/// Layer 1 minimal document-write plan for `doc::apply`'s `!out.preedit.is_empty()` branch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DocEditPlan {
    pub set_text: bool,
    pub set_attrs: bool,
    pub set_caret: bool,
}

impl DocEditPlan {
    /// Forces full composition write (`SetText` + `apply_attrs` + `caret_at`), e.g. on new composition.
    pub const ALL: Self = Self { set_text: true, set_attrs: true, set_caret: true };
}

/// Computes the minimal TSF document writes needed to transition from `prev` (`(preedit, cursor_utf16, highlight_span)`)
/// to `next`.
///
/// Whenever there is no existing composition, the composition switched context, or `out.commit` is non-empty
/// (including partial commits followed by a new preedit), all three writes are required (`SetText` resets
/// attributes and selection). Otherwise only the actually changed fields are written.
pub fn plan_preedit_edit(
    had_existing_comp: bool,
    same_ctx: bool,
    has_commit: bool,
    prev: (&[u16], u32, Option<(u32, u32)>),
    next: (&[u16], u32, Option<(u32, u32)>),
) -> DocEditPlan {
    let set_text = !had_existing_comp || !same_ctx || has_commit || prev.0 != next.0;
    let set_attrs = set_text || prev.2 != next.2;
    let set_caret = set_text || prev.1 != next.1;
    DocEditPlan { set_text, set_attrs, set_caret }
}

/// Upgrades any partial `DocEditPlan` to `DocEditPlan::ALL` whenever `doc::apply` started or recreated
/// a composition (e.g. stale range fallback after Excel's Ready->Edit bounce).
pub const fn effective_preedit_plan(plan: DocEditPlan, fresh_or_recreated_comp: bool) -> DocEditPlan {
    if fresh_or_recreated_comp {
        DocEditPlan::ALL
    } else {
        plan
    }
}

/// Cached last-known usable screen anchor rectangle for a single open composition.
/// Stores only canonical `IUnknown` integer keys, integer coordinates, and raw `HWND` value:
/// zero COM references and zero document/candidate text (R2).
#[derive(Clone, Copy, PartialEq, Eq)]
struct CompAnchorEntry {
    comp_key: usize,
    ctx_key: usize,
    rect: Rect,
    owner_raw: usize,
}

/// Per-instance cache of the active composition's last usable anchor `(Rect, owner_raw)`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct CompAnchorCache {
    entry: Option<CompAnchorEntry>,
}

impl CompAnchorCache {
    /// Records `(rect, owner_raw)` for `(comp_key, ctx_key)` iff `rect` has usable vertical extent.
    pub fn record(&mut self, comp_key: usize, ctx_key: usize, rect: Rect, owner_raw: usize) {
        if !rect_usable(rect.left, rect.top, rect.right, rect.bottom) {
            return;
        }
        self.entry = Some(CompAnchorEntry { comp_key, ctx_key, rect, owner_raw });
    }

    /// Returns `(rect, owner_raw)` iff `(comp_key, ctx_key)` matches the cached entry and `rect_usable` holds.
    pub fn get(&self, comp_key: usize, ctx_key: usize) -> Option<(Rect, usize)> {
        let e = self.entry?;
        if e.comp_key == comp_key
            && e.ctx_key == ctx_key
            && rect_usable(e.rect.left, e.rect.top, e.rect.right, e.rect.bottom)
        {
            Some((e.rect, e.owner_raw))
        } else {
            None
        }
    }

    /// Clears the cached anchor (must be called on commit/empty preedit/end/focus/deactivate/error to prevent ABA reuse).
    pub fn clear(&mut self) {
        self.entry = None;
    }

    /// Returns `true` when no anchor is cached.
    pub fn is_empty(&self) -> bool {
        self.entry.is_none()
    }
}

/// Pure outcome of `LayoutRetryGate::try_begin`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BeginRetry {
    /// Gate checks passed; `attempts` was incremented and `in_flight` set to `true`.
    Start,
    /// Another `ASYNC_READ` is already in flight or `MAX_LAYOUT_RETRY_ATTEMPTS` was reached.
    BusyOrExhausted,
    /// `ui_gen` or `(comp_key, ctx_key)` no longer matches; caller must drop and zero `LayoutRetry`.
    Stale,
}

/// Pure state machine guarding `OnLayoutChange` -> `ASYNC_READ` retries for a single `cand::Show`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LayoutRetryGate {
    pub ui_gen: u64,
    pub comp_key: usize,
    pub ctx_key: usize,
    pub attempts: u8,
    pub active_req_id: Option<u64>,
    pub shown_rect: Option<Rect>,
}

impl LayoutRetryGate {
    /// Creates a new armed gate for `(ui_gen, comp_key, ctx_key)` and the rectangle already drawn (if any).
    pub fn new(ui_gen: u64, comp_key: usize, ctx_key: usize, shown_rect: Option<Rect>) -> Self {
        Self { ui_gen, comp_key, ctx_key, attempts: 0, active_req_id: None, shown_rect }
    }

    /// Returns `true` iff an `ASYNC_READ` attempt is currently in flight on this gate.
    pub fn in_flight(&self) -> bool {
        self.active_req_id.is_some()
    }

    /// Returns `true` iff this gate still belongs to the active `(ui_gen, comp_key, ctx_key)`.
    pub fn matches(&self, ui_gen: u64, comp_key: usize, ctx_key: usize) -> bool {
        self.ui_gen == ui_gen && self.comp_key == comp_key && self.ctx_key == ctx_key
    }

    /// Returns `true` iff this gate matches `(ui_gen, comp_key, ctx_key)` and `req_id` is its active in-flight request.
    pub fn matches_in_flight(&self, ui_gen: u64, comp_key: usize, ctx_key: usize, req_id: u64) -> bool {
        self.matches(ui_gen, comp_key, ctx_key) && self.active_req_id == Some(req_id)
    }

    /// Validates an `OnLayoutChange(TF_LC_CHANGE)` event and, if eligible, marks `req_id` in flight.
    pub fn try_begin(&mut self, ui_gen: u64, comp_key: usize, ctx_key: usize, req_id: u64) -> BeginRetry {
        if !self.matches(ui_gen, comp_key, ctx_key) {
            return BeginRetry::Stale;
        }
        if self.active_req_id.is_some() || self.attempts >= MAX_LAYOUT_RETRY_ATTEMPTS {
            return BeginRetry::BusyOrExhausted;
        }
        self.attempts += 1;
        self.active_req_id = Some(req_id);
        BeginRetry::Start
    }

    /// Clears `active_req_id` iff it matches `req_id` after `doc::request` returns `Err` or `ASYNC_READ`
    /// still gets no usable rect. Returns `true` iff that request matched and `attempts >= MAX_LAYOUT_RETRY_ATTEMPTS`.
    pub fn finish_failed_attempt(&mut self, req_id: u64) -> bool {
        if self.active_req_id != Some(req_id) {
            return false;
        }
        self.active_req_id = None;
        self.attempts >= MAX_LAYOUT_RETRY_ATTEMPTS
    }

    /// Returns `true` iff `new_rect` is usable and differs from `shown_rect` (avoids redundant redraws).
    pub fn should_redraw(&self, new_rect: Rect) -> bool {
        rect_usable(new_rect.left, new_rect.top, new_rect.right, new_rect.bottom) && self.shown_rect != Some(new_rect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u16s(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn plan_preedit_edit_covers_all_six_cases_including_partial_commit_and_hl_plus_cursor() {
        let p_abc = u16s("abc");
        let p_abd = u16s("abd");

        // 1. !had_existing_comp || !same_ctx || has_commit -> all three true, even when preedit/cursor/hl are identical.
        assert_eq!(
            plan_preedit_edit(false, true, false, (&p_abc, 3, Some((0, 1))), (&p_abc, 3, Some((0, 1)))),
            DocEditPlan { set_text: true, set_attrs: true, set_caret: true }
        );
        assert_eq!(
            plan_preedit_edit(true, false, false, (&p_abc, 3, Some((0, 1))), (&p_abc, 3, Some((0, 1)))),
            DocEditPlan { set_text: true, set_attrs: true, set_caret: true }
        );
        // Partial commit with identical preedit/cursor/hl MUST still set all three flags!
        assert_eq!(
            plan_preedit_edit(true, true, true, (&p_abc, 3, Some((0, 1))), (&p_abc, 3, Some((0, 1)))),
            DocEditPlan { set_text: true, set_attrs: true, set_caret: true }
        );

        // 2. text_changed == true -> all three true (SetText clears attrs and resets selection).
        assert_eq!(
            plan_preedit_edit(true, true, false, (&p_abc, 3, Some((0, 1))), (&p_abd, 3, Some((0, 1)))),
            DocEditPlan { set_text: true, set_attrs: true, set_caret: true }
        );

        // 3. text_changed == false && hl_changed == true && cursor_changed == false -> attrs only.
        assert_eq!(
            plan_preedit_edit(true, true, false, (&p_abc, 3, Some((0, 1))), (&p_abc, 3, Some((1, 2)))),
            DocEditPlan { set_text: false, set_attrs: true, set_caret: false }
        );

        // 4. text_changed == false && hl_changed == false && cursor_changed == true -> caret only.
        assert_eq!(
            plan_preedit_edit(true, true, false, (&p_abc, 3, Some((0, 1))), (&p_abc, 2, Some((0, 1)))),
            DocEditPlan { set_text: false, set_attrs: false, set_caret: true }
        );

        // 5. text_changed == false && hl_changed == true && cursor_changed == true -> attrs + caret, NO SetText.
        assert_eq!(
            plan_preedit_edit(true, true, false, (&p_abc, 3, Some((0, 1))), (&p_abc, 1, Some((1, 1)))),
            DocEditPlan { set_text: false, set_attrs: true, set_caret: true }
        );

        // 6. text_changed == false && hl_changed == false && cursor_changed == false -> zero TSF document writes.
        assert_eq!(
            plan_preedit_edit(true, true, false, (&p_abc, 3, Some((0, 1))), (&p_abc, 3, Some((0, 1)))),
            DocEditPlan { set_text: false, set_attrs: false, set_caret: false }
        );

        // 7. Stale-composition recreation forces DocEditPlan::ALL even when caller passed a partial plan.
        let caret_only = DocEditPlan { set_text: false, set_attrs: false, set_caret: true };
        assert_eq!(effective_preedit_plan(caret_only, false), caret_only);
        assert_eq!(effective_preedit_plan(caret_only, true), DocEditPlan::ALL);
    }

    #[test]
    fn comp_anchor_cache_hit_miss_aba_clear_and_unusable_rect_rejection() {
        let mut cache = CompAnchorCache::default();
        assert!(cache.is_empty());
        assert_eq!(cache.get(10, 20), None);

        // Degenerate rects (bottom <= top) are rejected by record.
        let bad_zero = Rect { left: 0, top: 0, right: 0, bottom: 0 };
        let bad_inverted = Rect { left: 100, top: 220, right: 120, bottom: 200 };
        cache.record(10, 20, bad_zero, 0x1111);
        assert!(cache.is_empty());
        cache.record(10, 20, bad_inverted, 0x1111);
        assert!(cache.is_empty());

        // Valid rect hits iff BOTH comp_key and ctx_key match.
        let r1 = Rect { left: 100, top: 200, right: 116, bottom: 222 };
        cache.record(10, 20, r1, 0xABCD);
        assert!(!cache.is_empty());
        assert_eq!(cache.get(10, 20), Some((r1, 0xABCD)));
        assert_eq!(cache.get(11, 20), None, "different comp_key must miss");
        assert_eq!(cache.get(10, 21), None, "different ctx_key must miss");

        // Anti-ABA clear on partial commit / end composition prevents colliding with a newly allocated ITfComposition at same address.
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.get(10, 20), None, "cleared cache must miss even when comp_key == 10 is reused");
    }

    #[test]
    fn layout_retry_gate_gen_mismatch_req_id_isolation_rollback_cap_and_same_rect_skip() {
        let r_fallback = Rect { left: 100, top: 200, right: 116, bottom: 222 };
        let r_moved = Rect { left: 100, top: 240, right: 116, bottom: 262 };

        // 1. Same-rect check vs moved-rect vs None (Fallback C) vs degenerate rect.
        let g_shown = LayoutRetryGate::new(5, 1, 2, Some(r_fallback));
        assert!(!g_shown.should_redraw(r_fallback), "identical rect must skip redraw");
        assert!(g_shown.should_redraw(r_moved), "different usable rect must redraw");
        assert!(!g_shown.should_redraw(Rect { left: 0, top: 0, right: 0, bottom: 0 }), "unusable rect must not redraw");
        let g_none = LayoutRetryGate::new(5, 1, 2, None);
        assert!(g_none.should_redraw(r_fallback), "Fallback C (None) must draw on first usable rect");

        // 2. Generation mismatch or comp/ctx mismatch returns Stale without incrementing attempts.
        let mut g = LayoutRetryGate::new(5, 1, 2, Some(r_fallback));
        assert_eq!(g.try_begin(6, 1, 2, 10), BeginRetry::Stale, "stale ui_gen must return Stale");
        assert_eq!(g.try_begin(5, 99, 2, 11), BeginRetry::Stale, "mismatched comp_key must return Stale");
        assert_eq!(g.try_begin(5, 1, 99, 12), BeginRetry::Stale, "mismatched ctx_key must return Stale");
        assert_eq!(g.attempts, 0);
        assert!(!g.in_flight());

        // 3. req_id isolation + in_flight guard + Err rollback + 3-attempt cap.
        let mut gate = LayoutRetryGate::new(5, 1, 2, None);
        // Attempt 1 starts with req_id = 101.
        assert_eq!(gate.try_begin(5, 1, 2, 101), BeginRetry::Start);
        assert!(gate.in_flight());
        assert!(gate.matches_in_flight(5, 1, 2, 101));
        assert!(!gate.matches_in_flight(5, 1, 2, 100), "foreign req_id must not match");
        assert_eq!(gate.attempts, 1);
        // Second TF_LC_CHANGE while in_flight is ignored (does not increment attempts).
        assert_eq!(gate.try_begin(5, 1, 2, 102), BeginRetry::BusyOrExhausted);
        assert_eq!(gate.attempts, 1);
        // Stale req_id cannot clear active_req_id=101.
        assert!(!gate.finish_failed_attempt(100));
        assert!(gate.matches_in_flight(5, 1, 2, 101));
        // Matching req_id=101 failure rolls back in_flight without exhausting (< 3).
        assert!(!gate.finish_failed_attempt(101));
        assert!(!gate.in_flight());

        // Attempt 2 starts with req_id = 103 and fails inside ASYNC_READ.
        assert_eq!(gate.try_begin(5, 1, 2, 103), BeginRetry::Start);
        assert_eq!(gate.attempts, 2);
        assert!(!gate.finish_failed_attempt(103));

        // Attempt 3 starts with req_id = 104 and fails -> reaches MAX_LAYOUT_RETRY_ATTEMPTS = 3 and exhausts.
        assert_eq!(MAX_LAYOUT_RETRY_ATTEMPTS, 3);
        assert_eq!(gate.try_begin(5, 1, 2, 104), BeginRetry::Start);
        assert_eq!(gate.attempts, 3);
        assert!(gate.finish_failed_attempt(104), "3rd failure hits cap");
        assert!(!gate.in_flight());

        // 4th attempt is blocked by cap.
        assert_eq!(gate.try_begin(5, 1, 2, 105), BeginRetry::BusyOrExhausted);
    }
}
