mod anchor;
mod controls;
mod grid;
mod metrics;
#[cfg(test)]
mod tests;

pub use anchor::{anchor_span, hit_test, hit_test_regions, place, rect_usable, wheel_step};
pub use grid::{
    layout_horizontal, layout_horizontal_cand, layout_horizontal_expand, layout_vertical, layout_vertical_cand,
    layout_vertical_expand,
};
pub use metrics::{
    CANDIDATE_SIZE_SCALE_PCT, CandLayout, ControlsLayout, GridCell, HorizCell, MAX_FRAME_DIM, Metrics, Rect,
    ScrollDotsLayout, WHEEL_DELTA, clamp_frame_dim, effective_dpi, sane_dpi, scale,
};

/// Pure visual mode determined strictly from `(candidate_vertical, candidate_columns, candidate_selected)` (WIN-W2 §1.3, WIN-W8 §1.2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Vertical 1×9 candidate window (`candidate_vertical == 1 && candidate_columns == 0 && candidate_selected >= 0`).
    VerticalCand,
    /// Vertical 3×9 expanded candidate window (`candidate_vertical == 1 && candidate_columns == 3 && candidate_selected >= 0`, up to 27 items).
    VerticalCandExpand,
    /// Horizontal 1×9 candidate window (`candidate_vertical == 0 && candidate_columns == 0 && candidate_selected >= 0`; also entered horizontal prediction row).
    HorizontalCand,
    /// Horizontal 5×9 expanded candidate grid (`candidate_vertical == 0 && candidate_columns == 9 && candidate_selected >= 0`, up to 45 items).
    HorizontalCandExpand,
    /// Vertical prediction row (`candidate_vertical == 2`), passive (`selected == None`) or entered (`selected == Some(i)`).
    VerticalPred,
    /// Passive horizontal prediction row (`candidate_vertical == 0 && candidate_selected == -1`).
    HorizontalPred,
}

impl Mode {
    /// True for any of the 4 candidate window geometries (as opposed to passive/vertical prediction bars).
    pub fn is_candidate_window(self) -> bool {
        matches!(
            self,
            Mode::VerticalCand | Mode::VerticalCandExpand | Mode::HorizontalCand | Mode::HorizontalCandExpand
        )
    }
}

/// Derives visual mode and optional 0-based selection index from an `Out`.
pub fn mode_of(out: &bopomola_protocol::Out) -> Option<(Mode, Option<usize>)> {
    if out.candidates.is_empty() {
        return None;
    }
    if out.candidate_selected == -1 {
        let mode = if out.candidate_vertical == 0 { Mode::HorizontalPred } else { Mode::VerticalPred };
        return Some((mode, None));
    }
    let sel = usize::try_from(out.candidate_selected).ok()?;
    let mode = match out.candidate_vertical {
        0 => {
            if out.candidate_columns == 9 {
                Mode::HorizontalCandExpand
            } else {
                Mode::HorizontalCand
            }
        }
        2 => Mode::VerticalPred,
        _ => {
            if out.candidate_columns == 3 {
                Mode::VerticalCandExpand
            } else {
                Mode::VerticalCand
            }
        }
    };
    Some((mode, Some(sel)))
}

/// Interactive hit-test targets inside the candidate window (W8-02).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HitTarget {
    Item(usize),
    PrevPage,
    NextPage,
    Expand,
    Settings,
}

/// One hit-testable rectangle paired with its `HitTarget`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HitRegion {
    pub rect: Rect,
    pub target: HitTarget,
}

/// Footer / control eligibility derived strictly from `(mode, candidate_first, candidate_total, key_scheme, show_settings)` (WIN-W8 §1.2, W8-01).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FooterSpec {
    pub multi_page: bool,
    /// True => `▲▼` (vertical collapsed); False => `◀▶` (horizontal or expanded).
    pub arrows_vertical: bool,
    /// Strict rule: vertical requires `key_scheme == 1 && !expanded && candidate_total > 9`;
    /// horizontal requires `!expanded && candidate_total > 9`; false in all other modes.
    pub can_expand: bool,
    /// True ONLY when caller process token passes W8-01 `launch_settings` allowlist.
    pub show_settings: bool,
    pub page_index: usize,
    pub page_count: usize,
}

impl FooterSpec {
    pub fn from_parts(
        mode: Mode,
        candidate_first: u32,
        candidate_total: u32,
        key_scheme: u8,
        show_settings: bool,
    ) -> Self {
        let page_size: usize = match mode {
            Mode::VerticalCandExpand => 27,
            Mode::HorizontalCandExpand => 45,
            _ => 9,
        };
        let total = candidate_total as usize;
        let page_count = total.div_ceil(page_size).max(1);
        let page_index = ((candidate_first as usize) / page_size).min(page_count - 1);
        let multi_page = total > page_size;
        let can_expand = match mode {
            Mode::VerticalCand => key_scheme == 1 && total > 9,
            Mode::HorizontalCand => total > 9,
            _ => false,
        };
        let arrows_vertical = matches!(mode, Mode::VerticalCand);
        Self { multi_page, arrows_vertical, can_expand, show_settings, page_index, page_count }
    }
}
