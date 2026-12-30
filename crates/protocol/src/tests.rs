use super::*;

fn w(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

fn cfg() -> ClientConfig {
    ClientConfig {
        config_gen: 7,
        key_scheme: 1,
        layout: 0,
        punct_layout: 1,
        half_punct_mask: HALF_PUNCT_DEFAULT_MASK,
        english: true,
        shift_toggle: true,
        shift_side: 2,
        cjk_spacing: true,
        prediction: true,
        browser_first_syllable: true,
        abbreviation: false,
        candidate_vertical: true,
        profile_mode: 2,
        rerank_levels_mask: 7,
        learning_status_flags: 1,
        demote_sensitive: true,
        rerank: true,
        loaded_packs_mask: 0x1D,
        app_chat_state: APP_CHAT_CHAT,
        candidate_size: 1,
        ctrl_punct: 1,
        shift_punct_full: true,
        space_behavior: 1,
        simplified_output: true,
        mode_hint: true,
    }
}

fn out() -> Out {
    Out {
        config_gen: 3,
        ran: true,
        core_error: false,
        took_over: true,
        handled: true,
        pending: true,
        pred_pending: false,
        commit: w("你好"),
        preedit: w("ㄋㄧ"),
        cursor_utf16: 2,
        candidate_selected: -1,
        candidate_first: 0,
        candidate_total: 0,
        candidate_vertical: 0,
        candidate_columns: 0,
        candidate_letters: false,
        full_width: false,
        english_run_utf16_start: 0,
        english_run_utf16_len: 0,
        active_span_utf16_start: 0,
        active_span_utf16_len: 0,
        unfinished_span_utf16_start: 0,
        unfinished_span_utf16_len: 0,
        candidates: vec![],
    }
}

/// An `Out` with a candidate window open: `n` candidates of one character each, the second selected, the window at `first` of `total`.
fn open_out(n: usize, first: u32, total: u32) -> Out {
    let mut o = out();
    o.candidates = (0..n).map(|i| vec![0x4e00 + i as u16]).collect();
    o.candidate_selected = 1.min(n as i32 - 1);
    o.candidate_first = first;
    o.candidate_total = total;
    o.candidate_vertical = 1;
    o
}

fn clients() -> Vec<ClientMsg> {
    vec![
        ClientMsg::Hello { pid: 1234, tid: 5678, app_id: w("notepad.exe") },
        ClientMsg::Key {
            ctx: u64::MAX,
            shown_snap: 42,
            key: Key { kind: 1, ch: 's' as u32, modifiers: 1 | 2 | 16 },
            allow_learning: true,
            full_width: false,
            left_context: w("前面文字"),
        },
        ClientMsg::Release { ctx: 7 },
        ClientMsg::Reset { ctx: 0 },
        ClientMsg::Poll { ctx: u64::MAX - 1, snap: 0 },
        ClientMsg::Poll { ctx: 3, snap: u64::MAX },
        ClientMsg::GetConfig,
        ClientMsg::GetBackend,
        ClientMsg::Pick { ctx: 9, shown_snap: 0, index: 2, allow_learning: true },
        ClientMsg::Pick { ctx: 9, shown_snap: u64::MAX, index: 2, allow_learning: false },
        ClientMsg::SetAscii { ctx: 9, on: true, allow_learning: true },
        ClientMsg::SetAscii { ctx: 9, on: false, allow_learning: false },
        ClientMsg::ClearLearning,
        ClientMsg::Page { ctx: 9, shown_snap: 0, delta: -1 },
        ClientMsg::Page { ctx: 9, shown_snap: 42, delta: 1 },
        ClientMsg::MenuAction { action: MenuAction::SetLayoutStandard },
        ClientMsg::MenuAction { action: MenuAction::ToggleThisAppChat },
        ClientMsg::MenuAction { action: MenuAction::ToggleSimplifiedOutput },
        ClientMsg::InsertSymbol { ctx: 9, symbol: '…', allow_learning: true },
        ClientMsg::InsertSymbol { ctx: u64::MAX, symbol: '😀', allow_learning: false },
    ]
}

fn snapshot() -> Out {
    Out { took_over: false, commit: vec![], preedit: w("我等一下再過去"), cursor_utf16: 7, ..out() }
}

fn servers() -> Vec<ServerMsg> {
    let mut with_candidates = out();
    with_candidates.candidates = vec![w("你"), w("尼"), w("妳")];
    with_candidates.candidate_selected = 2;
    with_candidates.candidate_first = 9;
    with_candidates.candidate_total = 30;
    with_candidates.candidate_vertical = 1;
    vec![
        ServerMsg::Welcome { config: cfg() },
        ServerMsg::Refuse { reason: REFUSE_LIMIT },
        ServerMsg::Out(out()),
        ServerMsg::Out(with_candidates),
        ServerMsg::Polled(Polled { config_gen: 1, pending: false, pred_pending: false, what: PollResult::Idle }),
        ServerMsg::Polled(Polled { config_gen: 2, pending: true, pred_pending: false, what: PollResult::Idle }),
        ServerMsg::Polled(Polled { config_gen: 3, pending: true, pred_pending: true, what: PollResult::Running }),
        ServerMsg::Polled(Polled {
            config_gen: 4,
            pending: true,
            pred_pending: false,
            what: PollResult::Snapshot { snap: 1, out: snapshot() },
        }),
        ServerMsg::Polled(Polled {
            config_gen: 5,
            pending: false,
            pred_pending: true,
            what: PollResult::Snapshot { snap: u64::MAX, out: snapshot() },
        }),
        ServerMsg::Config(cfg()),
        ServerMsg::Backend {
            active: ActiveBackend::Rust,
            issue: BackendIssue::CacheUnavailable,
            threads: ThreadStatus::Dual,
        },
        ServerMsg::Backend {
            active: ActiveBackend::Avx512Vnni,
            issue: BackendIssue::None,
            threads: ThreadStatus::Unavailable,
        },
        ServerMsg::Backend { active: ActiveBackend::Avx2, issue: BackendIssue::None, threads: ThreadStatus::Single },
        ServerMsg::Cleared { ok: false },
        ServerMsg::Cleared { ok: true },
    ]
}

fn set_proto(frame: &mut [u8], p: u16) {
    frame[4..6].copy_from_slice(&p.to_le_bytes());
}

#[test]
fn every_type_round_trips() {
    for (i, m) in clients().iter().enumerate() {
        let f = encode_client(i as u64 + 9, m).unwrap();
        assert!(frame_len(f[..4].try_into().unwrap()) == Some(f.len()));
        let (seq, back) = decode_client(&f).expect("client message decodes");
        assert!(seq == i as u64 + 9 && back == *m, "client message {i}");
    }
    for (i, m) in servers().iter().enumerate() {
        let f = encode_server(i as u64, m).unwrap();
        let (seq, back) = decode_server(&f).expect("server message decodes");
        assert!(seq == i as u64 && back == *m, "server message {i}");
    }
}

#[test]
fn length_bounds_are_checked_before_anything_else() {
    assert!(frame_len(15u32.to_le_bytes()).is_none());
    assert!(frame_len(16u32.to_le_bytes()) == Some(16));
    assert!(frame_len((64 * 1024u32).to_le_bytes()) == Some(65536));
    assert!(frame_len((64 * 1024 + 1u32).to_le_bytes()).is_none());
    assert!(frame_len(u32::MAX.to_le_bytes()).is_none());
    let mut f = encode_client(1, &ClientMsg::Release { ctx: 1 }).unwrap();
    f.push(0);
    assert!(header(&f).is_none() && decode_client(&f).is_none());
    let mut big = out();
    big.commit = vec![0x4f60; 33 * 1024];
    assert!(encode_server(1, &ServerMsg::Out(big)).is_none());

    let mut partial = open_out(CAND_MAX, 0, CAND_MAX as u32);
    let len = encode_server(1, &ServerMsg::Out(partial.clone())).unwrap().len();
    partial.commit.resize(partial.commit.len() + (MAX_LEN - len) / 2, 0x4f60);
    assert!(out_fits_frame(&partial));
    assert_eq!(encode_server(1, &ServerMsg::Out(partial.clone())).unwrap().len(), MAX_LEN);
    partial.commit.push(0x4f60);
    assert!(!out_fits_frame(&partial));
    assert!(encode_server(1, &ServerMsg::Out(partial)).is_none());
}

#[test]
fn truncated_or_padded_bodies_are_refused() {
    for m in clients() {
        let f = encode_client(1, &m).unwrap();
        for cut in HEADER_LEN..f.len() {
            let mut g = f[..cut].to_vec();
            g[..4].copy_from_slice(&(cut as u32).to_le_bytes());
            assert!(decode_client(&g).is_none(), "truncated client body refused");
        }
        let mut g = f.clone();
        g.push(0);
        let n = g.len() as u32;
        g[..4].copy_from_slice(&n.to_le_bytes());
        assert!(decode_client(&g).is_none(), "trailing byte refused");
    }
    for m in servers() {
        let f = encode_server(1, &m).unwrap();
        for cut in HEADER_LEN..f.len() {
            let mut g = f[..cut].to_vec();
            g[..4].copy_from_slice(&(cut as u32).to_le_bytes());
            assert!(decode_server(&g).is_none(), "truncated server body refused");
        }
        let mut g = f.clone();
        g.push(0);
        let n = g.len() as u32;
        g[..4].copy_from_slice(&n.to_le_bytes());
        assert!(decode_server(&g).is_none(), "trailing byte refused");
    }
}

#[test]
fn types_are_white_listed_per_direction() {
    for m in servers() {
        assert!(decode_client(&encode_server(1, &m).unwrap()).is_none());
    }
    for m in clients() {
        assert!(decode_server(&encode_client(1, &m).unwrap()).is_none());
    }
    let mut f = encode_client(1, &ClientMsg::Reset { ctx: 1 }).unwrap();
    f[6..8].copy_from_slice(&99u16.to_le_bytes());
    assert!(decode_client(&f).is_none());

    let message =
        ServerMsg::Backend { active: ActiveBackend::OneDnn, issue: BackendIssue::None, threads: ThreadStatus::Dual };
    for (pos, bad) in [(HEADER_LEN, 5), (HEADER_LEN + 1, 5), (HEADER_LEN + 2, 3)] {
        let mut frame = encode_server(1, &message).unwrap();
        frame[pos] = bad;
        assert!(decode_server(&frame).is_none());
    }
    let mut bad_action = encode_client(1, &ClientMsg::MenuAction { action: MenuAction::SetLayoutStandard }).unwrap();
    for bad in (MenuAction::MAX + 1)..=u8::MAX {
        assert!(MenuAction::from_u8(bad).is_none());
        bad_action[HEADER_LEN] = bad;
        assert!(decode_client(&bad_action).is_none());
    }
}

#[test]
fn proto_version_and_refuse_and_reserved_type() {
    assert_eq!(PROTO, 25);
    let f = encode_server(7, &ServerMsg::Refuse { reason: REFUSE_PROTO }).unwrap();
    let mut want = vec![20, 0, 0, 0, 25, 0, 0x82, 0];
    want.extend_from_slice(&7u64.to_le_bytes());
    want.extend_from_slice(&1u32.to_le_bytes());
    assert!(f == want);
    for old_proto in (4u16..=24u16).chain([26u16]) {
        let mut hello = encode_client(9, &ClientMsg::Hello { pid: 2, tid: 3, app_id: vec![] }).unwrap();
        set_proto(&mut hello, old_proto);
        assert!(matches!(HostSession::default().accept(&hello), Accept::VersionMismatch(9)));
        let mut refuse = f.clone();
        set_proto(&mut refuse, old_proto);
        assert!(decode_server(&refuse) == Some((7, ServerMsg::Refuse { reason: REFUSE_PROTO })));
    }
    for reserved_ty in [0x83u16, 0x84, 0x86] {
        for body in [&[][..], &[1, 2, 3][..]] {
            let mut f = vec![0, 0, 0, 0, (PROTO & 0xFF) as u8, (PROTO >> 8) as u8, 0, 0];
            f[6..8].copy_from_slice(&reserved_ty.to_le_bytes());
            f.extend_from_slice(&1u64.to_le_bytes());
            f.extend_from_slice(body);
            let n = f.len() as u32;
            f[..4].copy_from_slice(&n.to_le_bytes());
            assert!(header(&f).is_some() && decode_server(&f).is_none());
            assert!(decode_client(&f).is_none());
        }
    }
}

#[test]
fn client_config_rejects_every_out_of_range_field() {
    let base = cfg();
    assert!(decode_server(&encode_server(1, &ServerMsg::Config(base)).unwrap()).is_some());
    let mut flypy_cfg = base;
    flypy_cfg.layout = 2;
    assert!(decode_server(&encode_server(1, &ServerMsg::Config(flypy_cfg)).unwrap()).is_some());
    let mut pinyin_cfg = base;
    pinyin_cfg.layout = 3;
    assert!(decode_server(&encode_server(1, &ServerMsg::Config(pinyin_cfg)).unwrap()).is_some());
    for pl in [0u8, 1, 3] {
        let mut pl_cfg = base;
        pl_cfg.punct_layout = pl;
        let frame = encode_server(1, &ServerMsg::Config(pl_cfg)).unwrap();
        assert!(decode_server(&frame) == Some((1, ServerMsg::Config(pl_cfg))));
    }
    for sz in 0u8..=CANDIDATE_SIZE_MAX {
        let mut sz_cfg = base;
        sz_cfg.candidate_size = sz;
        let frame = encode_server(1, &ServerMsg::Config(sz_cfg)).unwrap();
        assert_eq!(frame.len(), HEADER_LEN + 39, "ClientConfig body length is 39 bytes");
        assert_eq!(frame[HEADER_LEN + 33], sz, "candidate_size sits at body offset 33");
        assert!(decode_server(&frame) == Some((1, ServerMsg::Config(sz_cfg))));
    }
    for cp in 0u8..=CTRL_PUNCT_MAX {
        for sb in 0u8..=SPACE_BEHAVIOR_MAX {
            for so in [false, true] {
                let mut c = base;
                c.ctrl_punct = cp;
                c.space_behavior = sb;
                c.simplified_output = so;
                let frame = encode_server(1, &ServerMsg::Config(c)).unwrap();
                assert_eq!(frame.len(), HEADER_LEN + 39, "ClientConfig body length is 39 bytes");
                assert_eq!(frame[HEADER_LEN + 34], cp, "ctrl_punct sits at body offset 34");
                assert_eq!(frame[HEADER_LEN + 36], sb, "space_behavior sits at body offset 36");
                assert_eq!(frame[HEADER_LEN + 37], u8::from(so), "simplified_output sits at body offset 37");
                assert!(decode_server(&frame) == Some((1, ServerMsg::Config(c))));
            }
        }
    }
    // PROTO 17 widens loaded_packs_mask to a u32 holding 9 pack bits (0x000..=0x1FF).
    for mask in [0x00u32, 0x1F, 0x20, 0x40, 0x7F, 0x80, 0xFF, 0x100, 0x1FF] {
        let mut m_cfg = base;
        m_cfg.loaded_packs_mask = mask;
        let frame = encode_server(1, &ServerMsg::Config(m_cfg)).unwrap();
        assert!(decode_server(&frame) == Some((1, ServerMsg::Config(m_cfg))));
        let fw = encode_server(1, &ServerMsg::Welcome { config: m_cfg }).unwrap();
        assert!(decode_server(&fw) == Some((1, ServerMsg::Welcome { config: m_cfg })));
    }
    let bad: [fn(&mut ClientConfig); 23] = [
        |c| c.key_scheme = 2,
        |c| c.layout = 4,
        |c| c.punct_layout = 2,
        |c| c.punct_layout = 4,
        |c| c.punct_layout = 0xFF,
        |c| c.half_punct_mask = 0x0800_0000,
        |c| c.shift_side = 3,
        |c| c.profile_mode = 3,
        |c| c.rerank_levels_mask = 8,
        |c| c.learning_status_flags = 4,
        |c| c.learning_status_flags = 0x80,
        |c| c.app_chat_state = 3,
        |c| c.app_chat_state = 0xFF,
        |c| c.candidate_size = 3,
        |c| c.candidate_size = 0xFF,
        |c| c.ctrl_punct = 3,
        |c| c.ctrl_punct = 0xFF,
        |c| c.space_behavior = 3,
        |c| c.space_behavior = 0xFF,
        |c| c.loaded_packs_mask = 0x200,
        |c| c.loaded_packs_mask = 0x3FF,
        |c| c.loaded_packs_mask = 0x8000_0000,
        |c| c.loaded_packs_mask = u32::MAX,
    ];
    for (i, mutate) in bad.iter().enumerate() {
        let mut c = base;
        mutate(&mut c);
        let f = encode_server(1, &ServerMsg::Config(c)).unwrap();
        assert!(decode_server(&f).is_none(), "bad ClientConfig {i}");
        let fw = encode_server(1, &ServerMsg::Welcome { config: c }).unwrap();
        assert!(decode_server(&fw).is_none(), "bad Welcome ClientConfig {i}");
    }
    // Invalid bool bytes in ClientConfig (english, shift_toggle, cjk_spacing, prediction, browser_first_syllable, abbreviation, candidate_vertical, demote_sensitive, rerank, shift_punct_full, simplified_output, mode_hint).
    for offset in [15usize, 16, 18, 19, 20, 21, 22, 26, 27, 35, 37, 38] {
        let mut f = encode_server(1, &ServerMsg::Config(base)).unwrap();
        f[HEADER_LEN + offset] = 2;
        assert!(decode_server(&f).is_none(), "invalid bool at body offset {offset} in ClientConfig");
    }
}

#[test]
fn bounded_strings_and_page_delta_checks() {
    // Hello app_id > 256 or control char / lone surrogate rejected.
    let big_app =
        encode_client(1, &ClientMsg::Hello { pid: 1, tid: 1, app_id: vec![b'a' as u16; APP_ID_MAX_UTF16 + 1] })
            .unwrap();
    assert!(decode_client(&big_app).is_none(), "app_id > 256");
    for bad in [vec![0u16], vec![0xD800u16], w("a\nb"), w("a\u{2028}b"), w("a\u{2029}b")] {
        let f = encode_client(1, &ClientMsg::Hello { pid: 1, tid: 1, app_id: bad.clone() }).unwrap();
        assert!(decode_client(&f).is_none(), "bad app_id");
        let fk = encode_client(
            1,
            &ClientMsg::Key {
                ctx: 1,
                shown_snap: 0,
                key: Key { kind: 1, ch: 'a' as u32, modifiers: 0 },
                allow_learning: false,
                full_width: false,
                left_context: bad,
            },
        )
        .unwrap();
        assert!(decode_client(&fk).is_none(), "bad left_context");
    }
    let big_left = encode_client(
        1,
        &ClientMsg::Key {
            ctx: 1,
            shown_snap: 0,
            key: Key { kind: 1, ch: 'a' as u32, modifiers: 0 },
            allow_learning: false,
            full_width: false,
            left_context: vec![0x4e00; LEFT_MAX_UTF16 + 1],
        },
    )
    .unwrap();
    assert!(decode_client(&big_left).is_none(), "left_context > 256");
    // Page delta only -1 or +1.
    for bad_delta in [0i8, 2, -2, 127, -128] {
        let f = encode_client(1, &ClientMsg::Page { ctx: 1, shown_snap: 0, delta: bad_delta }).unwrap();
        assert!(decode_client(&f).is_none(), "bad page delta {bad_delta}");
    }
    // A keypad symbol is one character that shows as itself.
    for bad_symbol in [0u32, 0x0A, 0x7F, 0x2028, 0x202E, 0x2066, 0xD800, 0x11_0000] {
        let mut f = encode_client(1, &ClientMsg::InsertSymbol { ctx: 1, symbol: 'x', allow_learning: false }).unwrap();
        f[HEADER_LEN + 8..HEADER_LEN + 12].copy_from_slice(&bad_symbol.to_le_bytes());
        assert!(decode_client(&f).is_none(), "bad symbol {bad_symbol:#x}");
    }
}

#[test]
fn cand_max_45_and_out_ok_strict_checks() {
    // 45 candidates allowed, 46 refused at decode.
    let f45 = encode_server(1, &ServerMsg::Out(open_out(CAND_MAX, 0, 100))).unwrap();
    assert!(decode_server(&f45).is_some());
    let mut o46 = open_out(CAND_MAX + 1, 0, 100);
    o46.candidate_selected = 0;
    let f46 = encode_server(1, &ServerMsg::Out(o46)).unwrap();
    assert!(decode_server(&f46).is_none(), "46 candidates refused at decode");

    // u32::MAX overflow and zero-len non-zero-start checks on english_run_utf16_*, active_span_utf16_*, and unfinished_span_utf16_*.
    let mut o = out();
    o.english_run_utf16_start = u32::MAX;
    o.english_run_utf16_len = 2;
    assert!(!out_ok(&o), "english_run u32 overflow refused");
    let mut o = out();
    o.active_span_utf16_start = u32::MAX;
    o.active_span_utf16_len = 2;
    assert!(!out_ok(&o), "active_span u32 overflow refused");
    let mut o = out();
    o.unfinished_span_utf16_start = u32::MAX;
    o.unfinished_span_utf16_len = 0;
    assert!(!out_ok(&o), "unfinished_span len==0 with non-zero start refused");
    let mut o = out();
    o.unfinished_span_utf16_start = 1;
    o.unfinished_span_utf16_len = 0;
    assert!(!out_ok(&o), "unfinished_span len==0 with start=1 refused");
    let mut o = out();
    o.unfinished_span_utf16_start = u32::MAX;
    o.unfinished_span_utf16_len = 1;
    assert!(!out_ok(&o), "unfinished_span u32 overflow refused");
    let mut o = out();
    o.unfinished_span_utf16_start = o.preedit.len() as u32;
    o.unfinished_span_utf16_len = 1;
    assert!(!out_ok(&o), "unfinished_span past end of preedit refused");
    let mut o = out();
    o.unfinished_span_utf16_start = 0;
    o.unfinished_span_utf16_len = o.preedit.len() as u32;
    assert!(out_ok(&o), "valid unfinished_span covering full preedit accepted");
    let f_unf = encode_server(1, &ServerMsg::Out(o.clone())).unwrap();
    assert!(decode_server(&f_unf) == Some((1, ServerMsg::Out(o))));

    // Empty candidates requires candidate_columns == 0.
    let mut o = out();
    o.candidate_columns = 9;
    assert!(!out_ok(&o), "empty candidates with columns != 0 refused");

    // Invalid candidate_vertical / candidate_columns.
    let mut o = out();
    o.candidate_vertical = 3;
    assert!(!out_ok(&o));
    let mut o = open_out(3, 0, 3);
    o.candidate_columns = 4;
    assert!(!out_ok(&o));
    o.candidate_columns = 3;
    assert!(out_ok(&o));
    o.candidate_columns = 9;
    assert!(out_ok(&o));

    // Letters label numbered cells only.
    let lettered = Out { candidate_letters: true, ..open_out(3, 0, 3) };
    assert!(out_ok(&lettered));
    assert!(!out_ok(&Out { candidate_letters: true, ..out() }));
    let passive = Out { candidate_selected: -1, candidate_vertical: 0, ..lettered.clone() };
    assert!(!out_ok(&passive) && out_ok(&Out { candidate_letters: false, ..passive }));
    let mut frame = encode_server(1, &ServerMsg::Out(lettered.clone())).unwrap();
    assert!(decode_server(&frame) == Some((1, ServerMsg::Out(lettered))));
    let letters_at = HEADER_LEN + 8 + 6 + 4 * 4 + 2;
    assert_eq!(frame[letters_at], 1);
    frame[letters_at] = 2;
    assert!(decode_server(&frame).is_none());

    // Passive prediction row checks (candidate_selected == -1 && !candidates.is_empty()).
    let mut pred = out();
    pred.candidates = vec![w("你好"), w("你們")];
    pred.candidate_selected = -1;
    pred.candidate_first = 0;
    pred.candidate_total = 2;
    pred.candidate_columns = 0;
    pred.candidate_vertical = 2;
    assert!(out_ok(&pred));
    pred.candidate_vertical = 0;
    assert!(out_ok(&pred));
    // Passive prediction row rejects candidate_vertical == 1.
    pred.candidate_vertical = 1;
    assert!(!out_ok(&pred), "passive pred row cannot have candidate_vertical == 1");
    // Passive prediction row rejects bad candidate string via cand_ok.
    let mut pred_bad = pred.clone();
    pred_bad.candidate_vertical = 2;
    pred_bad.candidates[0] = w("壞\u{202E}");
    assert!(!out_ok(&pred_bad), "passive pred row runs cand_ok");
    pred_bad.candidates[0] = vec![];
    assert!(!out_ok(&pred_bad), "passive pred row rejects empty candidate");
    // Passive prediction row rejects > 9 items, first != 0, total != len, columns != 0, empty preedit.
    let mut pred10 = out();
    pred10.candidates = (0..10).map(|i| vec![0x4e00 + i as u16]).collect();
    pred10.candidate_total = 10;
    assert!(!out_ok(&pred10), "passive pred row > 9");
    let mut pred_col = pred.clone();
    pred_col.candidate_vertical = 0;
    pred_col.candidate_columns = 3;
    assert!(!out_ok(&pred_col), "passive pred row columns != 0");
    // snapshot_ok allows passive prediction row.
    let mut snap_pred = snapshot();
    snap_pred.candidates = vec![w("明天")];
    snap_pred.candidate_total = 1;
    snap_pred.candidate_vertical = 2;
    assert!(snapshot_ok(&snap_pred));

    // snapshot_ok allows Flypy top-of-page unexpanded candidate bar, and rejects shifted selection / page / grid.
    let mut snap_flypy = snapshot();
    snap_flypy.candidates = vec![w("你好"), w("擬好")];
    snap_flypy.candidate_selected = 0;
    snap_flypy.candidate_first = 0;
    snap_flypy.candidate_total = 2;
    snap_flypy.candidate_vertical = 1;
    snap_flypy.candidate_columns = 0;
    assert!(snapshot_ok(&snap_flypy));
    for bad_sel in [1, -2] {
        let mut s = snap_flypy.clone();
        s.candidate_selected = bad_sel;
        assert!(!snapshot_ok(&s), "snapshot_ok must reject candidate_selected={bad_sel}");
    }
    let mut bad_first = snap_flypy.clone();
    bad_first.candidate_first = 1;
    bad_first.candidate_total = 3;
    assert!(!snapshot_ok(&bad_first), "snapshot_ok must reject candidate_first != 0");
    let mut bad_cols = snap_flypy.clone();
    bad_cols.candidate_columns = 3;
    assert!(!snapshot_ok(&bad_cols), "snapshot_ok must reject expanded candidate_columns != 0");
}

#[test]
fn host_session_requires_single_hello_first() {
    let hello = encode_client(1, &clients().remove(0)).unwrap();
    let get_cfg = encode_client(2, &ClientMsg::GetConfig).unwrap();
    let mut s = HostSession::default();
    assert!(matches!(s.accept(&get_cfg), Accept::Drop), "GetConfig before Hello drops");
    let mut s = HostSession::default();
    assert!(matches!(s.accept(&hello), Accept::Msg(1, ClientMsg::Hello { .. })));
    assert!(matches!(s.accept(&get_cfg), Accept::Msg(2, ClientMsg::GetConfig)));
    assert!(matches!(s.accept(&hello), Accept::Drop), "second Hello drops");
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn decode_all(f: &[u8]) {
    let _ = header(f);
    let _ = decode_client(f);
    let _ = decode_server(f);
    let _ = HostSession::default().accept(f);
    match decode_server(f) {
        Some((_, ServerMsg::Out(o)))
        | Some((_, ServerMsg::Polled(Polled { what: PollResult::Snapshot { out: o, .. }, .. }))) => {
            let _ = out_ok(&o);
            let _ = snapshot_ok(&o);
        }
        _ => {}
    }
    if f.len() >= 4 {
        let _ = frame_len(f[..4].try_into().unwrap());
    }
}

#[test]
fn random_bytes_never_panic() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let valid: Vec<Vec<u8>> = clients()
        .iter()
        .map(|m| encode_client(1, m).unwrap())
        .chain(servers().iter().map(|m| encode_server(1, m).unwrap()))
        .collect();
    for _ in 0..20_000 {
        let mut f: Vec<u8> = match r.below(3) {
            0 => (0..r.below(80)).map(|_| r.next() as u8).collect(),
            1 => {
                let mut f = valid[r.below(valid.len())].clone();
                for _ in 0..1 + r.below(4) {
                    let i = r.below(f.len());
                    f[i] = r.next() as u8;
                }
                f
            }
            _ => {
                let mut f = valid[r.below(valid.len())][..HEADER_LEN].to_vec();
                f.extend((0..r.below(64)).map(|_| r.next() as u8));
                f
            }
        };
        if r.below(2) == 0 && f.len() >= 4 {
            let n = f.len() as u32;
            f[..4].copy_from_slice(&n.to_le_bytes());
        }
        decode_all(&f);
    }
}
