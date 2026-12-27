use super::metrics::{Rect, WHEEL_DELTA};
use super::{HitRegion, HitTarget};

/// Returns the 0-based index of the cell rectangle containing `(x, y)` in window client coordinates.
pub fn hit_test(cells: &[Rect], x: i32, y: i32) -> Option<usize> {
    cells.iter().position(|r| x >= r.left && x < r.right && y >= r.top && y < r.bottom)
}

/// Returns the `HitTarget` of the first region containing `(x, y)` in window client coordinates (W8-02).
pub fn hit_test_regions(regions: &[HitRegion], x: i32, y: i32) -> Option<HitTarget> {
    regions
        .iter()
        .find(|reg| x >= reg.rect.left && x < reg.rect.right && y >= reg.rect.top && y < reg.rect.bottom)
        .map(|reg| reg.target)
}

/// Saturating mouse-wheel accumulator (W8-02):
/// - Widens signed `i16` wheel delta to `i32` (never overflows `i16::MIN`).
/// - Saturating add with `accum`.
/// - Emits AT MOST ONE page step (`Some(-1)` for wheel up `>= +120`, `Some(1)` for wheel down `<= -120`)
///   and resets the accumulator on step emission so a spoofed `delta = 32760` cannot amplify into multiple IPC calls.
pub fn wheel_step(accum: i32, delta_raw: i16) -> (i32, Option<i8>) {
    let sum = accum.saturating_add(i32::from(delta_raw));
    if sum >= WHEEL_DELTA {
        (0, Some(-1))
    } else if sum <= -WHEEL_DELTA {
        (0, Some(1))
    } else {
        (sum, None)
    }
}

fn first_scalar_at(pre: &[u16], start: usize, max_end: usize) -> Option<(u32, u32)> {
    if start >= max_end || max_end > pre.len() {
        return None;
    }
    let is_high = (0xD800..=0xDBFF).contains(&pre[start]);
    let len = if is_high && start + 1 < max_end && (0xDC00..=0xDFFF).contains(&pre[start + 1]) { 2 } else { 1 };
    Some((u32::try_from(start).ok()?, len))
}

/// Returns the UTF-16 `(start, len)` of the Unicode scalar at or immediately before `cursor_utf16`.
fn cursor_scalar(pre: &[u16], cursor_utf16: u32) -> Option<(u32, u32)> {
    if pre.is_empty() {
        return None;
    }
    let cur = (cursor_utf16 as usize).min(pre.len());
    if cur < pre.len() {
        first_scalar_at(pre, cur, pre.len())
    } else {
        let mut s = cur - 1;
        let len = if s > 0 && (0xDC00..=0xDFFF).contains(&pre[s]) && (0xD800..=0xDBFF).contains(&pre[s - 1]) {
            s -= 1;
            2
        } else {
            1
        };
        Some((u32::try_from(s).ok()?, len))
    }
}

/// Returns the UTF-16 `(start, len)` sub-range of the single Unicode scalar (`len` is `1` or `2` UTF-16 code units)
/// at the anchor position so `GetTextExt` aligns the popup's left edge without wrapping across lines or
/// splitting a UTF-16 surrogate pair.
pub fn anchor_span(out: &bopomola_protocol::Out) -> Option<(u32, u32)> {
    let pre = out.preedit.as_slice();
    if pre.is_empty() {
        return None;
    }
    if out.candidate_selected < 0 || out.candidate_vertical == 2 {
        return cursor_scalar(pre, out.cursor_utf16);
    }
    let valid_span_first = |start: u32, len: u32| -> Option<(u32, u32)> {
        if len == 0 {
            return None;
        }
        let end = u64::from(start) + u64::from(len);
        if end > pre.len() as u64 {
            return None;
        }
        first_scalar_at(pre, start as usize, end as usize)
    };
    if let Some(span) = valid_span_first(out.active_span_utf16_start, out.active_span_utf16_len) {
        return Some(span);
    }
    if let Some(span) = valid_span_first(out.english_run_utf16_start, out.english_run_utf16_len) {
        return Some(span);
    }
    cursor_scalar(pre, out.cursor_utf16)
}

/// Returns `true` when a `GetTextExt` anchor rectangle has non-degenerate vertical extent (`bottom > top`).
/// Single-character anchors may have zero width in degenerate hosts, so `left`/`right` are not required to differ.
pub fn rect_usable(left: i32, top: i32, right: i32, bottom: i32) -> bool {
    let _ = (left, right);
    bottom > top
}

/// Where the window's top-left corner goes: at the bottom-left of the composition `comp`; when it does not fit below inside `work` (the work area of
/// the monitor), above the composition, its bottom at the composition's top; pushed up when it runs out on the bottom, then down when out on the
/// top (the top edge wins when the window is taller than the work area); pushed left when it runs out on the right, then right when out on the
/// left, so it starts inside `work` (the left edge wins when the window is wider than the work area).
/// With `was_above` it stays above while it fits there, even when it would fit below. The returned `bool` is the side: `true` above.
/// Saturating arithmetic only.
pub fn place(comp: Rect, w: i32, h: i32, work: Rect, was_above: bool) -> (i32, i32, bool) {
    let above_y = comp.top.saturating_sub(h);
    let above = comp.bottom.saturating_add(h) > work.bottom || (was_above && above_y >= work.top);
    let y = if above { above_y } else { comp.bottom }.min(work.bottom.saturating_sub(h)).max(work.top);
    let x = if comp.left.saturating_add(w) > work.right { work.right.saturating_sub(w) } else { comp.left };
    (x.max(work.left), y, above)
}
