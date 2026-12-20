use super::metrics::{ControlsLayout, GridCell, Metrics, Rect, ScrollDotsLayout};
use super::{FooterSpec, HitRegion, HitTarget};

pub(super) fn build_footer_controls(m: &Metrics, width: i32, divider_y: i32, footer: FooterSpec) -> ControlsLayout {
    let divider = Some(Rect {
        left: m.border,
        top: divider_y,
        right: width.saturating_sub(m.border),
        bottom: divider_y.saturating_add(m.footer_divider_h),
    });
    let bar_top = divider_y.saturating_add(m.footer_divider_h);
    let btn_top = bar_top.saturating_add((m.footer_h.saturating_sub(m.footer_btn_h)) / 2);
    let btn_bottom = btn_top.saturating_add(m.footer_btn_h);

    let left_x = m.border.saturating_add(m.footer_margin_x);
    let prev_rect =
        Rect { left: left_x, top: btn_top, right: left_x.saturating_add(m.footer_btn_w), bottom: btn_bottom };
    let next_x = prev_rect.right.saturating_add(m.footer_btn_gap);
    let next_rect =
        Rect { left: next_x, top: btn_top, right: next_x.saturating_add(m.footer_btn_w), bottom: btn_bottom };

    let mut right_edge = width.saturating_sub(m.border).saturating_sub(m.footer_margin_x);
    let settings = if footer.show_settings {
        let r = Rect {
            left: right_edge.saturating_sub(m.footer_btn_w),
            top: btn_top,
            right: right_edge,
            bottom: btn_bottom,
        };
        right_edge = r.left.saturating_sub(m.footer_btn_gap);
        Some(r)
    } else {
        None
    };
    let expand = if footer.can_expand {
        let r = Rect {
            left: right_edge.saturating_sub(m.footer_btn_w),
            top: btn_top,
            right: right_edge,
            bottom: btn_bottom,
        };
        Some(r)
    } else {
        None
    };

    ControlsLayout {
        divider,
        prev: Some((prev_rect, footer.multi_page)),
        next: Some((next_rect, footer.multi_page)),
        expand,
        settings,
        arrows_vertical: footer.arrows_vertical,
    }
}

pub(super) fn build_scroll_dots(
    m: &Metrics,
    width: i32,
    list_top: i32,
    list_bottom: i32,
    footer: FooterSpec,
) -> ScrollDotsLayout {
    if !footer.multi_page || footer.page_count <= 1 {
        return ScrollDotsLayout::default();
    }
    let dot_count = footer.page_count.min(5);
    let active_dot = if footer.page_count <= dot_count {
        footer.page_index
    } else {
        (footer.page_index * (dot_count - 1)) / (footer.page_count - 1)
    };
    let cx = width.saturating_sub(m.border).saturating_sub(m.scroll_rail_w / 2).max(m.border);
    let total_h = (dot_count as i32 - 1).saturating_mul(m.scroll_dot_step);
    let mid_y = list_top.saturating_add(list_bottom.saturating_sub(list_top) / 2);
    let start_y = mid_y.saturating_sub(total_h / 2);
    let dots = (0..dot_count)
        .map(|i| {
            (cx, start_y.saturating_add((i as i32).saturating_mul(m.scroll_dot_step)), m.scroll_dot_r, i == active_dot)
        })
        .collect();
    ScrollDotsLayout { dots }
}

pub(super) fn build_regions(cells: &[GridCell], controls: &ControlsLayout) -> Vec<HitRegion> {
    let mut regions = Vec::with_capacity(cells.len() + 4);
    for (i, c) in cells.iter().enumerate() {
        regions.push(HitRegion { rect: c.block, target: HitTarget::Item(i) });
    }
    if let Some((r, true)) = controls.prev {
        regions.push(HitRegion { rect: r, target: HitTarget::PrevPage });
    }
    if let Some((r, true)) = controls.next {
        regions.push(HitRegion { rect: r, target: HitTarget::NextPage });
    }
    if let Some(r) = controls.expand {
        regions.push(HitRegion { rect: r, target: HitTarget::Expand });
    }
    if let Some(r) = controls.settings {
        regions.push(HitRegion { rect: r, target: HitTarget::Settings });
    }
    regions
}
