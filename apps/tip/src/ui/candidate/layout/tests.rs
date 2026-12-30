use super::metrics::MAX_SANE_DPI;
use super::*;

fn r(left: i32, top: i32, right: i32, bottom: i32) -> Rect {
    Rect { left, top, right, bottom }
}

fn place(comp: Rect, w: i32, h: i32, work: Rect) -> (i32, i32) {
    let (x, y, _) = super::place(comp, w, h, work, false);
    (x, y)
}

#[test]
fn the_sizes_at_100_and_150_percent_are_the_measured_ones() {
    let m = Metrics::new(96);
    assert!((m.border, m.padding, m.row, m.block_h, m.bar_w, m.bar_h, m.window_radius) == (1, 4, 32, 28, 3, 16, 8));
    assert!((m.number_x, m.text_x, m.font_px, m.number_font_px) == (12, 28, 14, 14));
    assert!(m.height(9) == 294 && m.min_width == 142, "142 x 294 without the bottom row");
    assert!(
        m.height_with_footer(9) == 323 && m.expand_min_width == 306,
        "§4.3 100%: 142x323 collapsed, 306x323 expanded"
    );
    let m150 = Metrics::new(144);
    assert!(
        (m150.border, m150.padding, m150.row, m150.block_h, m150.footer_divider_h, m150.footer_h)
            == (2, 6, 48, 42, 2, 42)
    );
    assert!(m150.height(9) == 442 && m150.min_width == 215, "215 x 442 without the bottom row");
    assert!(
        m150.height_with_footer(9) == 486 && m150.expand_min_width == 461,
        "§4.3 150%: 215x486 collapsed, 461x486 expanded"
    );
    let b = Metrics::new(96).block(0, 142);
    assert!(b == r(5, 7, 137, 35), "block {b:?}");
    let b = Metrics::new(96).block(8, 142);
    assert!(
        b.bottom == 5 + 8 * 32 + 2 + 28 && b.bottom + 2 + 1 == 294,
        "the last block ends 2 px and the border above the bottom edge"
    );
}

#[test]
fn other_dpis_scale_and_a_failed_query_is_100_percent() {
    for dpi in [96, 120, 144, 168, 192, 288] {
        let m = Metrics::new(dpi);
        assert!(m.row == scale(32, dpi) && m.height(1) < m.height(9) && m.min_width >= 142, "dpi {dpi}");
    }
    assert!(Metrics::new(192).min_width == 288 && Metrics::new(120).min_width == 142 + 24 * 73 / 48);
    for dpi in [0, 1, 95, 769, u32::MAX] {
        assert!(Metrics::new(dpi) == Metrics::new(96), "dpi {dpi}");
    }
    assert!(
        scale(0, 96) == 0 && scale(1, 144) == 2 && scale(4, 144) == 6 && scale(28, 144) == 42 && scale(32, 144) == 48
    );
}

#[test]
fn the_width_follows_the_text_between_the_measured_width_and_half_the_work_area() {
    let m = Metrics::new(96);
    assert!(m.width(0, 1920) == 142 && m.width(40, 1920) == 142, "short text keeps the measured width");
    assert!(m.width(200, 1920) == 10 + 28 + 200 + 12);
    assert!(m.width(5000, 1920) == 960, "half of the work area");
    assert!(m.width(i32::MAX, 1920) == 960 && m.width(-5, 1920) == 142);
    assert!(m.width(40, 0) == 1 && m.width(40, i32::MIN) == 1, "a broken work area never gives zero or less");
    let w = m.width(200, 1920);
    assert!(m.text_width(w) == 200 && m.text_width(0) == 0 && m.text_width(i32::MIN) == 0);
}

#[test]
fn rows_beyond_the_count_do_not_overflow() {
    let m = Metrics::new(96);
    assert!(m.height(0) == 6 && m.height(1) == 38);
    let _ = (
        m.height(usize::MAX),
        m.row_top(usize::MAX),
        m.block(usize::MAX, i32::MAX),
        m.block(0, i32::MIN),
        m.width(i32::MAX, i32::MAX),
    );
}

#[test]
fn the_window_goes_below_the_composition_left_aligned() {
    let work = r(0, 0, 1920, 1080);
    assert!(place(r(100, 200, 160, 224), 142, 323, work) == (100, 224));
}

#[test]
fn the_window_goes_above_when_it_does_not_fit_below() {
    let work = r(0, 0, 1920, 1080);
    assert!(place(r(100, 800, 160, 824), 142, 294, work) == (100, 800 - 294));
    assert!(place(r(100, 762, 160, 786), 142, 294, work) == (100, 786));
    assert!(place(r(100, 763, 160, 787), 142, 294, work).1 == 763 - 294);
    assert!(place(r(100, 100, 160, 124), 142, 2000, work) == (100, 0));
    let work = r(-1920, -1080, 0, 0);
    assert!(place(r(-500, -30, -440, -6), 142, 294, work) == (-500, -30 - 294));
}

#[test]
fn the_window_stays_above_while_it_fits_there() {
    let work = r(0, 0, 1920, 1080);
    let comp = r(100, 800, 160, 824);
    assert!(super::place(comp, 142, 70, work, false) == (100, 824, false));
    assert!(super::place(comp, 142, 70, work, true) == (100, 800 - 70, true));
    assert!(super::place(r(100, 60, 160, 84), 142, 70, work, true) == (100, 84, false), "no room above");
}

#[test]
fn the_window_is_pushed_inside_the_work_area_sideways() {
    let work = r(0, 0, 1920, 1080);
    assert!(place(r(1900, 200, 1910, 224), 142, 294, work) == (1920 - 142, 224));
    assert!(place(r(-50, 200, -40, 224), 142, 294, work) == (0, 224));
    assert!(place(r(100, 200, 160, 224), 3000, 294, work).0 == 0);
}

#[test]
fn the_window_is_clamped_inside_the_work_area_vertically() {
    let work = r(0, 0, 1920, 1032);
    assert!(place(r(500, 1400, 520, 1425), 142, 323, work) == (500, 1032 - 323));
    assert!(place(r(500, 1050, 520, 1074), 142, 323, work) == (500, 1032 - 323));
    assert!(place(r(500, 1200, 520, 1224), 142, 323, work) == (500, 1032 - 323));
    let full = r(0, 0, 1920, 1080);
    assert!(place(r(100, 2500, 160, 2524), 142, 2000, full) == (100, 0));
    let neg = r(-1920, -1080, 0, 0);
    assert!(place(r(-500, -30, -440, -6), 142, 294, neg) == (-500, -30 - 294));
    assert!(place(r(-500, 350, -440, 374), 142, 294, neg) == (-500, -294));
    let portrait_sec = r(2560, 0, 3640, 1872);
    assert!(place(r(4000, 2400, 4030, 2436), 142, 323, portrait_sec) == (3640 - 142, 1872 - 323));
}

#[test]
fn extreme_rectangles_and_work_areas_never_panic() {
    let ext = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
    for &a in &ext {
        for &b in &ext {
            for &c in &ext {
                let comp = r(a, b, c, a);
                let work = r(b, c, a, b);
                for (w, h) in [(0, 0), (142, 323), (i32::MAX, i32::MAX), (i32::MIN, i32::MIN), (1, i32::MAX)] {
                    let _ = place(comp, w, h, work);
                }
            }
        }
    }
    let work = r(0, 0, 1920, 1080);
    for &a in &ext {
        let (x, y) = place(r(a, a, a, a), 142, 323, work);
        assert!(x >= 0 && x + 142 <= 1920 && y >= 0 && y + 323 <= 1080, "left {a}: ({x}, {y})");
    }
}

#[test]
fn mode_of_distinguishes_all_four_candidate_geometries_and_prediction_rows() {
    let base = bopomola_protocol::Out {
        config_gen: 1,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending: false,
        pred_pending: false,
        commit: vec![],
        preedit: vec![0x4F60],
        cursor_utf16: 1,
        candidate_selected: -1,
        candidate_first: 0,
        candidate_total: 2,
        candidate_vertical: 2,
        candidate_columns: 0,
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: vec![vec![0x597D], vec![0x5011]],
    };
    assert_eq!(mode_of(&base), Some((Mode::VerticalPred, None)));
    assert_eq!(
        mode_of(&bopomola_protocol::Out { candidate_vertical: 0, ..base.clone() }),
        Some((Mode::HorizontalPred, None))
    );
    assert_eq!(
        mode_of(&bopomola_protocol::Out { candidate_selected: 1, candidate_vertical: 2, ..base.clone() }),
        Some((Mode::VerticalPred, Some(1)))
    );
    assert_eq!(
        mode_of(&bopomola_protocol::Out {
            candidate_selected: 0,
            candidate_vertical: 0,
            candidate_columns: 0,
            candidate_letters: false,
            full_width: false,
            ..base.clone()
        }),
        Some((Mode::HorizontalCand, Some(0)))
    );
    assert_eq!(
        mode_of(&bopomola_protocol::Out {
            candidate_selected: 0,
            candidate_vertical: 0,
            candidate_columns: 9,
            ..base.clone()
        }),
        Some((Mode::HorizontalCandExpand, Some(0)))
    );
    assert_eq!(
        mode_of(&bopomola_protocol::Out {
            candidate_selected: 0,
            candidate_vertical: 1,
            candidate_columns: 0,
            candidate_letters: false,
            full_width: false,
            ..base.clone()
        }),
        Some((Mode::VerticalCand, Some(0)))
    );
    assert_eq!(
        mode_of(&bopomola_protocol::Out {
            candidate_selected: 0,
            candidate_vertical: 1,
            candidate_columns: 3,
            ..base.clone()
        }),
        Some((Mode::VerticalCandExpand, Some(0)))
    );
    assert_eq!(
        mode_of(&bopomola_protocol::Out { candidates: vec![], candidate_total: 0, candidate_vertical: 0, ..base }),
        None
    );
}

#[test]
fn four_candidate_geometries_footer_expand_and_frame_cap() {
    let m100 = Metrics::new(96);
    let m150 = Metrics::new(144);

    let f_s0 = FooterSpec::from_parts(Mode::VerticalCand, 0, 29, 0, true);
    assert!(
        !f_s0.can_expand && f_s0.multi_page && f_s0.arrows_vertical,
        "KeyScheme=0 vertical MUST hide expand button"
    );
    let l_s0 = layout_vertical_cand(&m100, 9, 32, f_s0, 1920, 1080);
    assert_eq!((l_s0.width, l_s0.height), (142, 323));
    assert!(l_s0.controls.expand.is_none() && !l_s0.regions.iter().any(|reg| reg.target == HitTarget::Expand));
    assert!(l_s0.controls.settings.is_some() && !l_s0.scroll.dots.is_empty());

    let f_s1 = FooterSpec::from_parts(Mode::VerticalCand, 0, 29, 1, false);
    assert!(
        f_s1.can_expand && !f_s1.show_settings,
        "KeyScheme=1 vertical > 9 shows expand; token ineligible hides settings"
    );
    let l_150 = layout_vertical_cand(&m150, 9, 48, f_s1, 2880, 1620);
    assert_eq!((l_150.width, l_150.height), (215, 486));
    assert!(l_150.controls.expand.is_some() && l_150.controls.settings.is_none());

    let f_v3 = FooterSpec::from_parts(Mode::VerticalCandExpand, 0, 40, 1, true);
    assert!(!f_v3.can_expand && !f_v3.arrows_vertical && f_v3.multi_page);
    let lv3_100 = layout_vertical_expand(&m100, 27, Some(10), 32, f_v3, 1920, 1080);
    assert_eq!((lv3_100.width, lv3_100.height), (306, 323));
    assert_eq!(lv3_100.cells.len(), 27);
    assert!(lv3_100.cells[0].label_x.is_none());
    assert!(lv3_100.cells[9].label_x.is_some());
    assert!(lv3_100.cells[18].label_x.is_none());
    let lv3_150 = layout_vertical_expand(&m150, 27, Some(0), 48, f_v3, 2880, 1620);
    assert_eq!((lv3_150.width, lv3_150.height), (461, 486));

    let f_h1 = FooterSpec::from_parts(Mode::HorizontalCand, 0, 25, 0, true);
    assert!(f_h1.can_expand && f_h1.multi_page && !f_h1.arrows_vertical);
    let lh1 = layout_horizontal_cand(&m100, &[32; 9], f_h1, 1920, 1080);
    assert_eq!(lh1.cells.len(), 9);
    assert_eq!(lh1.height, m100.horiz_height());
    assert!(
        lh1.controls.prev.is_some()
            && lh1.controls.next.is_some()
            && lh1.controls.expand.is_some()
            && lh1.controls.settings.is_some()
    );

    let f_h5 = FooterSpec::from_parts(Mode::HorizontalCandExpand, 0, 60, 0, true);
    assert!(!f_h5.can_expand && f_h5.multi_page && !f_h5.arrows_vertical);
    let lh5 = layout_horizontal_expand(&m100, &[32; 45], Some(12), f_h5, 1920, 1080);
    assert_eq!(lh5.cells.len(), 45);
    assert_eq!(lh5.height, m100.height_with_footer(5));
    assert!(lh5.cells[0].label_x.is_none());
    assert!(lh5.cells[9].label_x.is_some());

    let huge = layout_horizontal_expand(&m100, &[10_000; 45], Some(0), f_h5, 100_000, 100_000);
    assert!(huge.width <= MAX_FRAME_DIM && huge.height <= MAX_FRAME_DIM && huge.width >= 1 && huge.height >= 1);
    let huge_v = layout_vertical_cand(&m100, 9, 100_000, f_s1, 100_000, 100_000);
    assert!(huge_v.width <= MAX_FRAME_DIM && huge_v.height <= MAX_FRAME_DIM);
}

#[test]
fn hit_test_extreme_coords_and_wheel_step_saturation_are_safe() {
    let m = Metrics::new(96);
    let f = FooterSpec::from_parts(Mode::VerticalCand, 0, 30, 1, true);
    let l = layout_vertical_cand(&m, 9, 32, f, 1920, 1080);
    for &(x, y) in &[
        (i32::MIN, i32::MIN),
        (i32::MAX, i32::MAX),
        (-1, -1),
        (0, 0),
        (i16::MIN as i32, i16::MIN as i32),
        (i16::MAX as i32, i16::MAX as i32),
    ] {
        assert_eq!(hit_test_regions(&l.regions, x, y), None);
    }
    let c2 = l.cells[2].block;
    assert_eq!(hit_test_regions(&l.regions, c2.left + 1, c2.top + 1), Some(HitTarget::Item(2)));
    let pr = l.controls.prev.unwrap().0;
    assert_eq!(hit_test_regions(&l.regions, pr.left + 1, pr.top + 1), Some(HitTarget::PrevPage));
    let nr = l.controls.next.unwrap().0;
    assert_eq!(hit_test_regions(&l.regions, nr.left + 1, nr.top + 1), Some(HitTarget::NextPage));
    let er = l.controls.expand.unwrap();
    assert_eq!(hit_test_regions(&l.regions, er.left + 1, er.top + 1), Some(HitTarget::Expand));
    let sr = l.controls.settings.unwrap();
    assert_eq!(hit_test_regions(&l.regions, sr.left + 1, sr.top + 1), Some(HitTarget::Settings));

    assert_eq!(wheel_step(0, -120), (0, Some(1)));
    assert_eq!(wheel_step(0, 120), (0, Some(-1)));
    assert_eq!(wheel_step(0, -60), (-60, None));
    assert_eq!(wheel_step(-60, -60), (0, Some(1)));
    assert_eq!(wheel_step(0, i16::MIN), (0, Some(1)));
    assert_eq!(wheel_step(0, i16::MAX), (0, Some(-1)));
    assert_eq!(wheel_step(0, 32760), (0, Some(-1)));
    assert_eq!(wheel_step(i32::MAX, i16::MAX), (0, Some(-1)));
    assert_eq!(wheel_step(i32::MIN, i16::MIN), (0, Some(1)));
}

#[test]
fn vertical_prediction_layout_and_hit_test() {
    let m = Metrics::new(96);
    let (w, h, cells) = layout_vertical(&m, 4, 48, 1920);
    assert_eq!(w, 142);
    assert_eq!(h, m.height(4));
    assert_eq!(cells.len(), 4);
    for (i, c) in cells.iter().enumerate() {
        assert_eq!(*c, m.block(i, w));
        let mid_x = (c.left + c.right) / 2;
        let mid_y = (c.top + c.bottom) / 2;
        assert_eq!(hit_test(&cells, mid_x, mid_y), Some(i));
        assert_eq!(hit_test(&cells, c.left, c.top), Some(i));
        assert_eq!(hit_test(&cells, c.right, c.top), None, "right edge is exclusive");
        assert_eq!(hit_test(&cells, c.left, c.bottom), None, "bottom edge is exclusive");
    }
    assert_eq!(hit_test(&cells, 0, 0), None, "border/padding outside cells");
}

#[test]
fn horizontal_prediction_layout_passive_vs_entered_and_hit_test() {
    let m = Metrics::new(96);
    let tw = [32, 48, 32];
    let (pw, ph, pcells) = layout_horizontal(&m, &tw, false, 1920);
    assert_eq!(ph, m.horiz_height());
    assert_eq!(ph, 38);
    assert_eq!(pcells.len(), 3);
    assert!(pcells[0].label_x.is_some());
    assert!(pcells[1].label_x.is_none());
    assert!(pcells[2].label_x.is_none());
    assert!(pcells[0].text_x > pcells[0].label_x.unwrap());
    assert!(pw > pcells[2].block.right);

    let (ew, eh, ecells) = layout_horizontal(&m, &tw, true, 1920);
    assert_eq!(eh, ph);
    assert!(ew > pw, "entered cells 1.. carry number slots");
    assert_eq!(ecells[0].text_x, pcells[0].text_x, "cell 0 text stays aligned between passive and entered");
    for (i, c) in ecells.iter().enumerate() {
        assert!(c.label_x.is_some());
        assert_eq!(c.text_w, tw[i]);
    }

    let rects: Vec<Rect> = pcells.iter().map(|c| c.block).collect();
    for (i, b) in rects.iter().enumerate() {
        assert_eq!(hit_test(&rects, b.left + 1, b.top + 1), Some(i));
    }
    assert_eq!(hit_test(&rects, rects[0].right, rects[0].top + 1), None, "gap between cells hits nothing");

    let work = r(0, 0, 1920, 1080);
    assert_eq!(place(r(100, 200, 160, 224), pw, ph, work), (100, 224));
    assert_eq!(place(r(100, 1050, 160, 1074), pw, ph, work), (100, 1050 - ph));

    let (cw, _, ccells) = layout_horizontal(&m, &[2000, 32, 2000], true, 1920);
    assert!(cw <= 1920 * 3 / 4);
    assert_eq!(ccells[1].text_w, 32, "short candidate keeps its full width under water-filling");
}

fn test_out(preedit: &[u16], cursor_utf16: u32) -> bopomola_protocol::Out {
    bopomola_protocol::Out {
        config_gen: 1,
        ran: true,
        core_error: false,
        took_over: false,
        handled: true,
        pending: false,
        pred_pending: false,
        commit: vec![],
        preedit: preedit.to_vec(),
        cursor_utf16,
        candidate_selected: 0,
        candidate_first: 0,
        candidate_total: 1,
        candidate_vertical: 1,
        candidate_columns: 0,
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: vec![vec![0x597D]],
    }
}

#[test]
fn anchor_span_selects_first_scalar_of_active_span_and_falls_back() {
    let empty = test_out(&[], 0);
    assert_eq!(anchor_span(&empty), None);

    let pre: Vec<u16> = "他很喜歡".encode_utf16().collect();
    let mut o = test_out(&pre, 4);
    o.active_span_utf16_start = 3;
    o.active_span_utf16_len = 1;
    assert_eq!(anchor_span(&o), Some((3, 1)));

    o.cursor_utf16 = 2;
    o.active_span_utf16_start = 2;
    o.active_span_utf16_len = 2;
    assert_eq!(anchor_span(&o), Some((2, 1)));

    let zh: Vec<u16> = "她ㄏㄣ".encode_utf16().collect();
    let mut oz = test_out(&zh, 3);
    oz.active_span_utf16_start = 1;
    oz.active_span_utf16_len = 2;
    assert_eq!(anchor_span(&oz), Some((1, 1)));

    o.cursor_utf16 = 2;
    o.active_span_utf16_start = 1;
    o.active_span_utf16_len = 1;
    assert_eq!(anchor_span(&o), Some((1, 1)));

    let mix: Vec<u16> = "他hello".encode_utf16().collect();
    let mut om = test_out(&mix, 6);
    om.english_run_utf16_start = 1;
    om.english_run_utf16_len = 5;
    assert_eq!(anchor_span(&om), Some((1, 1)));

    let mut ofb = test_out(&pre, 3);
    assert_eq!(anchor_span(&ofb), Some((3, 1)));
    ofb.active_span_utf16_start = u32::MAX;
    ofb.active_span_utf16_len = 2;
    ofb.english_run_utf16_start = 2;
    ofb.english_run_utf16_len = 10;
    assert_eq!(anchor_span(&ofb), Some((3, 1)));

    ofb.cursor_utf16 = 2;
    assert_eq!(anchor_span(&ofb), Some((2, 1)));

    ofb.cursor_utf16 = 4;
    assert_eq!(anchor_span(&ofb), Some((3, 1)));
    ofb.cursor_utf16 = 999;
    assert_eq!(anchor_span(&ofb), Some((3, 1)));

    ofb.cursor_utf16 = 0;
    assert_eq!(anchor_span(&ofb), Some((0, 1)));

    let mut oh = test_out(&pre, 4);
    oh.candidate_vertical = 0;
    oh.active_span_utf16_start = 1;
    oh.active_span_utf16_len = 3;
    assert_eq!(anchor_span(&oh), Some((1, 1)));
}

#[test]
fn anchor_span_passive_and_vertical_prediction_follow_cursor_without_jump() {
    let mut empty = test_out(&[], 0);
    empty.candidate_selected = -1;
    assert_eq!(anchor_span(&empty), None);
    empty.candidate_selected = 0;
    empty.candidate_vertical = 2;
    assert_eq!(anchor_span(&empty), None);

    let assert_pred_anchor = |pre: &[u16], cur: u32, active: (u32, u32), english: (u32, u32), expected: (u32, u32)| {
        let mut passive_h = test_out(pre, cur);
        passive_h.candidate_selected = -1;
        passive_h.candidate_vertical = 0;
        passive_h.active_span_utf16_start = active.0;
        passive_h.active_span_utf16_len = active.1;
        passive_h.english_run_utf16_start = english.0;
        passive_h.english_run_utf16_len = english.1;

        let mut passive_v = passive_h.clone();
        passive_v.candidate_vertical = 2;

        let mut entered_v = passive_v.clone();
        entered_v.candidate_selected = 0;

        let mut entered_v_next = passive_v.clone();
        entered_v_next.candidate_selected = 1;

        assert_eq!(anchor_span(&passive_h), Some(expected));
        assert_eq!(anchor_span(&passive_v), Some(expected));
        assert_eq!(anchor_span(&entered_v), Some(expected), "Tab into VerticalPred must not jump");
        assert_eq!(anchor_span(&entered_v_next), Some(expected));
    };

    let completed: Vec<u16> = "他很喜歡".encode_utf16().collect();
    assert_pred_anchor(&completed, 4, (1, 3), (0, 2), (3, 1));

    let zhuyin: Vec<u16> = "他在家裡在ㄗㄞ".encode_utf16().collect();
    assert_eq!(zhuyin.len(), 7);
    assert_pred_anchor(&zhuyin, 7, (5, 2), (0, 0), (6, 1));

    assert_pred_anchor(&completed, 2, (1, 3), (0, 0), (2, 1));
    assert_pred_anchor(&completed, 0, (0, 1), (0, 0), (0, 1));

    let emoji_mid: Vec<u16> = "他\u{1F600}好".encode_utf16().collect();
    assert_eq!(emoji_mid.len(), 4);
    assert_pred_anchor(&emoji_mid, 1, (0, 4), (0, 0), (1, 2));

    let emoji_end: Vec<u16> = "他好\u{1F600}".encode_utf16().collect();
    assert_eq!(emoji_end.len(), 4);
    assert_pred_anchor(&emoji_end, 4, (0, 4), (0, 0), (2, 2));
}

#[test]
fn anchor_span_never_splits_utf16_surrogate_pairs() {
    let pre: Vec<u16> = "\u{20000}好\u{1F600}".encode_utf16().collect();
    assert_eq!(pre.len(), 5);

    let mut o = test_out(&pre, 5);
    o.active_span_utf16_start = 0;
    o.active_span_utf16_len = 3;
    assert_eq!(anchor_span(&o), Some((0, 2)));

    o.active_span_utf16_start = 3;
    o.active_span_utf16_len = 2;
    assert_eq!(anchor_span(&o), Some((3, 2)));

    let mut o0 = test_out(&pre, 0);
    assert_eq!(anchor_span(&o0), Some((0, 2)));
    o0.cursor_utf16 = 2;
    assert_eq!(anchor_span(&o0), Some((2, 1)));
    o0.cursor_utf16 = 3;
    assert_eq!(anchor_span(&o0), Some((3, 2)));
    o0.cursor_utf16 = 5;
    assert_eq!(anchor_span(&o0), Some((3, 2)));

    let unpaired = [0xD800u16, 0x0041, 0xDC00u16];
    let mut ou = test_out(&unpaired, 0);
    assert_eq!(anchor_span(&ou), Some((0, 1)));
    ou.cursor_utf16 = 3;
    assert_eq!(anchor_span(&ou), Some((2, 1)));
}

#[test]
fn rect_usable_checks_vertical_extent_including_negative_monitors() {
    assert!(rect_usable(100, 200, 116, 224));
    assert!(rect_usable(100, 200, 100, 224));
    assert!(!rect_usable(100, 200, 116, 200));
    assert!(!rect_usable(100, 224, 116, 200));
    assert!(rect_usable(-500, -200, -484, -180));
    assert!(!rect_usable(-500, -180, -484, -200));
}

#[allow(clippy::redundant_comparisons)]
#[test]
fn candidate_size_presets_scale_monotonically_and_preserve_standard_exactly() {
    for dpi in [0u32, 72, 96, 120, 144, 192, 288, 768, 999] {
        assert_eq!(effective_dpi(dpi, 0), sane_dpi(dpi), "dpi={dpi}");
        assert_eq!(Metrics::for_size(dpi, 0), Metrics::new(dpi), "dpi={dpi}");
        assert_eq!(Metrics::for_size(dpi, 3), Metrics::new(dpi), "oob size 3 dpi={dpi}");
        assert_eq!(Metrics::for_size(dpi, u8::MAX), Metrics::new(dpi), "oob size 255 dpi={dpi}");
    }

    assert_eq!(effective_dpi(96, 1), 110);
    assert_eq!(effective_dpi(96, 2), 125);
    assert_eq!(effective_dpi(144, 1), 166);
    assert_eq!(effective_dpi(144, 2), 187);

    let m96_0 = Metrics::for_size(96, 0);
    let m96_1 = Metrics::for_size(96, 1);
    let m96_2 = Metrics::for_size(96, 2);
    assert_eq!((m96_0.font_px, m96_0.row, m96_0.min_width, m96_0.height_with_footer(9)), (14, 32, 142, 323));
    assert_eq!((m96_1.font_px, m96_1.row, m96_1.min_width, m96_1.height_with_footer(9)), (16, 37, 163, 373));
    assert_eq!((m96_2.font_px, m96_2.row, m96_2.min_width, m96_2.height_with_footer(9)), (18, 42, 186, 422));

    let m144_0 = Metrics::for_size(144, 0);
    let m144_1 = Metrics::for_size(144, 1);
    let m144_2 = Metrics::for_size(144, 2);
    assert_eq!((m144_0.font_px, m144_0.row, m144_0.min_width, m144_0.height_with_footer(9)), (21, 48, 215, 486));
    assert_eq!((m144_1.font_px, m144_1.row, m144_1.min_width, m144_1.height_with_footer(9)), (24, 55, 248, 556));
    assert_eq!((m144_2.font_px, m144_2.row, m144_2.min_width, m144_2.height_with_footer(9)), (27, 62, 280, 627));

    for dpi in [96u32, 144, 192] {
        let m0 = Metrics::for_size(dpi, 0);
        let m1 = Metrics::for_size(dpi, 1);
        let m2 = Metrics::for_size(dpi, 2);
        assert!(m0.font_px < m1.font_px && m1.font_px < m2.font_px);
        assert!(m0.row < m1.row && m1.row < m2.row);
        assert!(m0.block_h < m1.block_h && m1.block_h < m2.block_h);
        assert!(m0.min_width < m1.min_width && m1.min_width < m2.min_width);
        assert!(m0.expand_min_width < m1.expand_min_width && m1.expand_min_width < m2.expand_min_width);
        assert!(
            m0.height_with_footer(9) < m1.height_with_footer(9) && m1.height_with_footer(9) < m2.height_with_footer(9)
        );
        assert!(m0.horiz_height() < m1.horiz_height() && m1.horiz_height() < m2.horiz_height());
    }

    assert_eq!(effective_dpi(768, 2), MAX_SANE_DPI);
    assert_eq!(effective_dpi(650, 2), MAX_SANE_DPI);
    let m_max = Metrics::for_size(768, 2);
    let footer = FooterSpec::from_parts(Mode::VerticalCand, 0, 27, 1, true);
    let work = r(0, 0, 1920, 1080);
    let lv = layout_vertical_cand(&m_max, 9, 80, footer, 1920, 1080);
    assert!(lv.width <= 1920 && lv.width <= MAX_FRAME_DIM && lv.height <= 1080 && lv.height <= MAX_FRAME_DIM);
    let (px, py) = place(r(1800, 900, 1820, 930), lv.width, lv.height, work);
    assert!(px >= work.left && px + lv.width <= work.right && py >= work.top && py + lv.height <= work.bottom);

    for size in [0u8, 1, 2] {
        let m = Metrics::for_size(144, size);
        let f_v = FooterSpec::from_parts(Mode::VerticalCand, 0, 27, 1, true);
        let v1 = layout_vertical_cand(&m, 9, 60, f_v, 1920, 1080);
        assert_eq!(
            hit_test_regions(&v1.regions, v1.regions[0].rect.left + 1, v1.regions[0].rect.top + 1),
            Some(HitTarget::Item(0))
        );

        let f_ve = FooterSpec::from_parts(Mode::VerticalCandExpand, 0, 27, 1, true);
        let v3 = layout_vertical_expand(&m, 27, Some(0), 60, f_ve, 1920, 1080);
        assert_eq!(
            hit_test_regions(&v3.regions, v3.regions[0].rect.left + 1, v3.regions[0].rect.top + 1),
            Some(HitTarget::Item(0))
        );

        let f_h = FooterSpec::from_parts(Mode::HorizontalCand, 0, 27, 1, true);
        let h1 = layout_horizontal_cand(&m, &[60; 9], f_h, 1920, 1080);
        assert_eq!(
            hit_test_regions(&h1.regions, h1.regions[0].rect.left + 1, h1.regions[0].rect.top + 1),
            Some(HitTarget::Item(0))
        );

        let f_he = FooterSpec::from_parts(Mode::HorizontalCandExpand, 0, 45, 1, true);
        let h5 = layout_horizontal_expand(&m, &[60; 45], Some(0), f_he, 1920, 1080);
        assert_eq!(
            hit_test_regions(&h5.regions, h5.regions[0].rect.left + 1, h5.regions[0].rect.top + 1),
            Some(HitTarget::Item(0))
        );

        let (_vw, _vh, vp_cells) = layout_vertical(&m, 5, 60, 1920);
        assert_eq!(hit_test(&vp_cells, vp_cells[0].left + 1, vp_cells[0].top + 1), Some(0));

        let (_hw, _hh, hp_cells) = layout_horizontal(&m, &[60; 5], false, 1920);
        let hp_rects: Vec<Rect> = hp_cells.iter().map(|c| c.block).collect();
        assert_eq!(hit_test(&hp_rects, hp_rects[0].left + 1, hp_rects[0].top + 1), Some(0));
    }
}
