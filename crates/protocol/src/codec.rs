use crate::validate::{line_text_ok, visible_char};
use crate::{
    APP_CHAT_CHAT, APP_ID_MAX_UTF16, ActiveBackend, BackendIssue, CAND_MAX, CANDIDATE_SIZE_MAX, CTRL_PUNCT_MAX,
    ClientConfig, ClientMsg, HALF_PUNCT_ALL_MASK, HEADER_LEN, Key, LEFT_MAX_UTF16, LOADED_PACKS_MAX_MASK, MAX_LEN,
    MenuAction, Out, PROTO, PollResult, Polled, SPACE_BEHAVIOR_MAX, ServerMsg, T_BACKEND, T_CLEAR_LEARNING, T_CLEARED,
    T_CONFIG, T_GET_BACKEND, T_GET_CONFIG, T_HELLO, T_INSERT_SYMBOL, T_KEY, T_MENU_ACTION, T_OUT, T_PAGE, T_PICK,
    T_POLL, T_POLLED, T_REFUSE, T_RELEASE, T_RESET, T_SET_ASCII, T_WELCOME, ThreadStatus,
};

struct Enc(Vec<u8>);

impl Enc {
    fn new(proto: u16, ty: u16, seq: u64) -> Self {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(&[0; 4]);
        v.extend_from_slice(&proto.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&seq.to_le_bytes());
        Self(v)
    }
    fn u8(&mut self, n: u8) {
        self.0.push(n);
    }
    fn flag(&mut self, b: bool) {
        self.0.push(b as u8);
    }
    fn u32(&mut self, n: u32) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn u64(&mut self, n: u64) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn text(&mut self, s: &[u16]) {
        // A count that does not fit makes the message longer than MAX_LEN, which `finish` refuses.
        self.u32(s.len() as u32);
        for u in s {
            self.0.extend_from_slice(&u.to_le_bytes());
        }
    }
    fn config(&mut self, c: &ClientConfig) {
        self.u64(c.config_gen);
        self.u8(c.key_scheme);
        self.u8(c.layout);
        self.u8(c.punct_layout);
        self.u32(c.half_punct_mask);
        self.flag(c.english);
        self.flag(c.shift_toggle);
        self.u8(c.shift_side);
        self.flag(c.cjk_spacing);
        self.flag(c.prediction);
        self.flag(c.browser_first_syllable);
        self.flag(c.abbreviation);
        self.flag(c.candidate_vertical);
        self.u8(c.profile_mode);
        self.u8(c.rerank_levels_mask);
        self.u8(c.learning_status_flags);
        self.flag(c.demote_sensitive);
        self.flag(c.rerank);
        self.u32(c.loaded_packs_mask);
        self.u8(c.app_chat_state);
        self.u8(c.candidate_size);
        self.u8(c.ctrl_punct);
        self.flag(c.shift_punct_full);
        self.u8(c.space_behavior);
        self.flag(c.simplified_output);
        self.flag(c.mode_hint);
    }
    /// `None` when the message would be longer than `MAX_LEN`.
    fn finish(mut self) -> Option<Vec<u8>> {
        let n = self.0.len();
        if n > MAX_LEN {
            return None;
        }
        self.0[..4].copy_from_slice(&(n as u32).to_le_bytes());
        Some(self.0)
    }
}

pub fn encode_client(seq: u64, m: &ClientMsg) -> Option<Vec<u8>> {
    let ty = match m {
        ClientMsg::Hello { .. } => T_HELLO,
        ClientMsg::Key { .. } => T_KEY,
        ClientMsg::Release { .. } => T_RELEASE,
        ClientMsg::Reset { .. } => T_RESET,
        ClientMsg::Poll { .. } => T_POLL,
        ClientMsg::GetConfig => T_GET_CONFIG,
        ClientMsg::GetBackend => T_GET_BACKEND,
        ClientMsg::Pick { .. } => T_PICK,
        ClientMsg::SetAscii { .. } => T_SET_ASCII,
        ClientMsg::ClearLearning => T_CLEAR_LEARNING,
        ClientMsg::Page { .. } => T_PAGE,
        ClientMsg::MenuAction { .. } => T_MENU_ACTION,
        ClientMsg::InsertSymbol { .. } => T_INSERT_SYMBOL,
    };
    let mut e = Enc::new(PROTO, ty, seq);
    match m {
        ClientMsg::Hello { pid, tid, app_id } => {
            e.u32(*pid);
            e.u32(*tid);
            e.text(app_id);
        }
        ClientMsg::Key { ctx, shown_snap, key, allow_learning, full_width, left_context } => {
            e.u64(*ctx);
            e.u64(*shown_snap);
            e.u32(key.kind);
            e.u32(key.ch);
            e.u32(key.modifiers);
            e.flag(*allow_learning);
            e.flag(*full_width);
            e.text(left_context);
        }
        ClientMsg::Release { ctx } | ClientMsg::Reset { ctx } => e.u64(*ctx),
        ClientMsg::Poll { ctx, snap } => {
            e.u64(*ctx);
            e.u64(*snap);
        }
        ClientMsg::GetConfig | ClientMsg::GetBackend | ClientMsg::ClearLearning => {}
        ClientMsg::Pick { ctx, shown_snap, index, allow_learning } => {
            e.u64(*ctx);
            e.u64(*shown_snap);
            e.u32(*index);
            e.flag(*allow_learning);
        }
        ClientMsg::SetAscii { ctx, on, allow_learning } => {
            e.u64(*ctx);
            e.flag(*on);
            e.flag(*allow_learning);
        }
        ClientMsg::Page { ctx, shown_snap, delta } => {
            e.u64(*ctx);
            e.u64(*shown_snap);
            e.u8(*delta as u8);
        }
        ClientMsg::MenuAction { action } => {
            e.u8(*action as u8);
        }
        ClientMsg::InsertSymbol { ctx, symbol, allow_learning } => {
            e.u64(*ctx);
            e.u32(u32::from(*symbol));
            e.flag(*allow_learning);
        }
    }
    e.finish()
}

pub fn out_fits_frame(o: &Out) -> bool {
    // T_OUT: config_gen, eight flags, two layout bytes, ten u32 fields and three counts.
    const FIXED: usize = HEADER_LEN + 8 + 8 + 2 + (10 + 3) * 4;
    let candidates = o.candidates.iter().map(|text| 4 + 2 * text.len()).sum::<usize>();
    FIXED + 2 * (o.commit.len() + o.preedit.len()) + candidates <= MAX_LEN
}

fn enc_out(e: &mut Enc, o: &Out) {
    e.u64(o.config_gen);
    e.flag(o.ran);
    e.flag(o.core_error);
    e.flag(o.took_over);
    e.flag(o.handled);
    e.flag(o.pending);
    e.flag(o.pred_pending);
    e.u32(o.cursor_utf16);
    e.u32(o.candidate_selected as u32);
    e.u32(o.candidate_first);
    e.u32(o.candidate_total);
    e.u8(o.candidate_vertical);
    e.u8(o.candidate_columns);
    e.flag(o.candidate_letters);
    e.flag(o.full_width);
    e.u32(o.english_run_utf16_start);
    e.u32(o.english_run_utf16_len);
    e.u32(o.active_span_utf16_start);
    e.u32(o.active_span_utf16_len);
    e.u32(o.unfinished_span_utf16_start);
    e.u32(o.unfinished_span_utf16_len);
    e.text(&o.commit);
    e.text(&o.preedit);
    e.u32(o.candidates.len() as u32);
    for c in &o.candidates {
        e.text(c);
    }
}

pub fn encode_server(seq: u64, m: &ServerMsg) -> Option<Vec<u8>> {
    let ty = match m {
        ServerMsg::Welcome { .. } => T_WELCOME,
        ServerMsg::Refuse { .. } => T_REFUSE,
        ServerMsg::Out(_) => T_OUT,
        ServerMsg::Polled(_) => T_POLLED,
        ServerMsg::Config(_) => T_CONFIG,
        ServerMsg::Backend { .. } => T_BACKEND,
        ServerMsg::Cleared { .. } => T_CLEARED,
    };
    let mut e = Enc::new(PROTO, ty, seq);
    match m {
        ServerMsg::Welcome { config } => e.config(config),
        ServerMsg::Refuse { reason } => e.u32(*reason),
        ServerMsg::Out(o) => enc_out(&mut e, o),
        ServerMsg::Polled(p) => {
            e.u8(match p.what {
                PollResult::Idle => 0,
                PollResult::Running => 1,
                PollResult::Snapshot { .. } => 2,
            });
            e.u64(p.config_gen);
            e.flag(p.pending);
            e.flag(p.pred_pending);
            if let PollResult::Snapshot { snap, out } = &p.what {
                e.u64(*snap);
                enc_out(&mut e, out);
            }
        }
        ServerMsg::Config(c) => e.config(c),
        ServerMsg::Backend { active, issue, threads } => {
            e.u8(*active as u8);
            e.u8(*issue as u8);
            e.u8(*threads as u8);
        }
        ServerMsg::Cleared { ok } => e.flag(*ok),
    }
    e.finish()
}

struct Dec<'a>(&'a [u8]);

impl<'a> Dec<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.0.len() {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    /// A string may not run past what is left.
    fn text(&mut self) -> Option<Vec<u16>> {
        self.text_bounded(MAX_LEN / 2)
    }
    /// Bounded UTF-16 string: refuses counts above `max_utf16` BEFORE allocating.
    fn text_bounded(&mut self, max_utf16: usize) -> Option<Vec<u16>> {
        let n = self.u32()? as usize;
        if n > max_utf16 {
            return None;
        }
        let b = self.take(n.checked_mul(2)?)?;
        Some(b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect())
    }
    /// A list of at most `max` strings; each takes at least its four count bytes, so a count beyond `max` or beyond that is refused before allocating.
    fn texts(&mut self, max: usize) -> Option<Vec<Vec<u16>>> {
        let n = self.u32()? as usize;
        if n > max || n > self.0.len() / 4 {
            return None;
        }
        (0..n).map(|_| self.text()).collect()
    }
    fn config(&mut self) -> Option<ClientConfig> {
        let config_gen = self.u64()?;
        let key_scheme = self.u8().filter(|&v| v <= 1)?;
        let layout = self.u8().filter(|&v| v <= 3)?;
        let punct_layout = self.u8().filter(|&v| matches!(v, 0 | 1 | 3))?;
        let half_punct_mask = self.u32().filter(|&v| v <= HALF_PUNCT_ALL_MASK)?;
        let english = self.flag()?;
        let shift_toggle = self.flag()?;
        let shift_side = self.u8().filter(|&v| v <= 2)?;
        let cjk_spacing = self.flag()?;
        let prediction = self.flag()?;
        let browser_first_syllable = self.flag()?;
        let abbreviation = self.flag()?;
        let candidate_vertical = self.flag()?;
        let profile_mode = self.u8().filter(|&v| v <= 2)?;
        let rerank_levels_mask = self.u8().filter(|&v| v <= 7)?;
        let learning_status_flags = self.u8().filter(|&v| v <= 3)?;
        let demote_sensitive = self.flag()?;
        let rerank = self.flag()?;
        let loaded_packs_mask = self.u32().filter(|&v| v <= LOADED_PACKS_MAX_MASK)?;
        let app_chat_state = self.u8().filter(|&v| v <= APP_CHAT_CHAT)?;
        let candidate_size = self.u8().filter(|&v| v <= CANDIDATE_SIZE_MAX)?;
        let ctrl_punct = self.u8().filter(|&v| v <= CTRL_PUNCT_MAX)?;
        let shift_punct_full = self.flag()?;
        let space_behavior = self.u8().filter(|&v| v <= SPACE_BEHAVIOR_MAX)?;
        let simplified_output = self.flag()?;
        let mode_hint = self.flag()?;
        Some(ClientConfig {
            config_gen,
            key_scheme,
            layout,
            punct_layout,
            half_punct_mask,
            english,
            shift_toggle,
            shift_side,
            cjk_spacing,
            prediction,
            browser_first_syllable,
            abbreviation,
            candidate_vertical,
            profile_mode,
            rerank_levels_mask,
            learning_status_flags,
            demote_sensitive,
            rerank,
            loaded_packs_mask,
            app_chat_state,
            candidate_size,
            ctrl_punct,
            shift_punct_full,
            space_behavior,
            simplified_output,
            mode_hint,
        })
    }
    fn out(&mut self) -> Option<Out> {
        Some(Out {
            config_gen: self.u64()?,
            ran: self.flag()?,
            core_error: self.flag()?,
            took_over: self.flag()?,
            handled: self.flag()?,
            pending: self.flag()?,
            pred_pending: self.flag()?,
            cursor_utf16: self.u32()?,
            candidate_selected: self.u32()? as i32,
            candidate_first: self.u32()?,
            candidate_total: self.u32()?,
            candidate_vertical: self.u8()?,
            candidate_columns: self.u8()?,
            candidate_letters: self.flag()?,
            full_width: self.flag()?,
            english_run_utf16_start: self.u32()?,
            english_run_utf16_len: self.u32()?,
            active_span_utf16_start: self.u32()?,
            active_span_utf16_len: self.u32()?,
            unfinished_span_utf16_start: self.u32()?,
            unfinished_span_utf16_len: self.u32()?,
            commit: self.text()?,
            preedit: self.text()?,
            candidates: self.texts(CAND_MAX)?,
        })
    }
    /// No bytes may be left over.
    fn end<T>(&self, v: T) -> Option<T> {
        self.0.is_empty().then_some(v)
    }
}

pub struct Header {
    pub proto: u16,
    pub ty: u16,
    pub seq: u64,
}

/// The length a message announces in its first four bytes, if it is within bounds (16 bytes to 64 KiB). Read these four bytes,
/// check, and only then allocate and read the rest.
pub fn frame_len(prefix: [u8; 4]) -> Option<usize> {
    let n = u32::from_le_bytes(prefix) as usize;
    (HEADER_LEN..=MAX_LEN).contains(&n).then_some(n)
}

/// The header of one complete message; `len` must equal the number of bytes given.
pub fn header(frame: &[u8]) -> Option<Header> {
    let mut d = Dec(frame);
    let len = d.u32()? as usize;
    if len != frame.len() || !(HEADER_LEN..=MAX_LEN).contains(&len) {
        return None;
    }
    Some(Header { proto: d.u16()?, ty: d.u16()?, seq: d.u64()? })
}

/// A message to the host: only the client types, only the current protocol version.
pub fn decode_client(frame: &[u8]) -> Option<(u64, ClientMsg)> {
    let h = header(frame)?;
    if h.proto != PROTO {
        return None;
    }
    let mut d = Dec(&frame[HEADER_LEN..]);
    let m = match h.ty {
        T_HELLO => {
            let pid = d.u32()?;
            let tid = d.u32()?;
            let app_id = d.text_bounded(APP_ID_MAX_UTF16)?;
            if !line_text_ok(&app_id) {
                return None;
            }
            ClientMsg::Hello { pid, tid, app_id }
        }
        T_KEY => {
            let ctx = d.u64()?;
            let shown_snap = d.u64()?;
            let key = Key { kind: d.u32()?, ch: d.u32()?, modifiers: d.u32()? };
            let allow_learning = d.flag()?;
            let full_width = d.flag()?;
            let left_context = d.text_bounded(LEFT_MAX_UTF16)?;
            if !line_text_ok(&left_context) {
                return None;
            }
            ClientMsg::Key { ctx, shown_snap, key, allow_learning, full_width, left_context }
        }
        T_RELEASE => ClientMsg::Release { ctx: d.u64()? },
        T_RESET => ClientMsg::Reset { ctx: d.u64()? },
        T_POLL => ClientMsg::Poll { ctx: d.u64()?, snap: d.u64()? },
        T_GET_CONFIG => ClientMsg::GetConfig,
        T_GET_BACKEND => ClientMsg::GetBackend,
        T_PICK => ClientMsg::Pick { ctx: d.u64()?, shown_snap: d.u64()?, index: d.u32()?, allow_learning: d.flag()? },
        T_SET_ASCII => ClientMsg::SetAscii { ctx: d.u64()?, on: d.flag()?, allow_learning: d.flag()? },
        T_CLEAR_LEARNING => ClientMsg::ClearLearning,
        T_PAGE => {
            let ctx = d.u64()?;
            let shown_snap = d.u64()?;
            let delta = d.u8()? as i8;
            if delta != -1 && delta != 1 {
                return None;
            }
            ClientMsg::Page { ctx, shown_snap, delta }
        }
        T_MENU_ACTION => ClientMsg::MenuAction { action: MenuAction::from_u8(d.u8()?)? },
        T_INSERT_SYMBOL => ClientMsg::InsertSymbol {
            ctx: d.u64()?,
            symbol: char::from_u32(d.u32()?).filter(|&c| visible_char(c))?,
            allow_learning: d.flag()?,
        },
        _ => return None,
    };
    d.end((h.seq, m))
}

/// A message to the client: only the host types. `Refuse` is read at any protocol version (its layout is frozen); every other type
/// only at the current one.
pub fn decode_server(frame: &[u8]) -> Option<(u64, ServerMsg)> {
    let h = header(frame)?;
    if h.proto != PROTO && h.ty != T_REFUSE {
        return None;
    }
    let mut d = Dec(&frame[HEADER_LEN..]);
    let m = match h.ty {
        T_WELCOME => ServerMsg::Welcome { config: d.config()? },
        T_REFUSE => ServerMsg::Refuse { reason: d.u32()? },
        T_OUT => ServerMsg::Out(d.out()?),
        T_POLLED => {
            let kind = d.u8()?;
            let config_gen = d.u64()?;
            let pending = d.flag()?;
            let pred_pending = d.flag()?;
            let what = match kind {
                0 => PollResult::Idle,
                1 => PollResult::Running,
                2 => PollResult::Snapshot { snap: d.u64()?, out: d.out()? },
                _ => return None,
            };
            ServerMsg::Polled(Polled { config_gen, pending, pred_pending, what })
        }
        T_CONFIG => ServerMsg::Config(d.config()?),
        T_BACKEND => ServerMsg::Backend {
            active: *[
                ActiveBackend::OneDnn,
                ActiveBackend::Rust,
                ActiveBackend::AvxVnni,
                ActiveBackend::Avx512Vnni,
                ActiveBackend::Avx2,
            ]
            .get(d.u8()? as usize)?,
            issue: *[
                BackendIssue::None,
                BackendIssue::OneDnnUnavailable,
                BackendIssue::UnsupportedCpu,
                BackendIssue::UnsupportedModel,
                BackendIssue::CacheUnavailable,
            ]
            .get(d.u8()? as usize)?,
            threads: *[ThreadStatus::Single, ThreadStatus::Dual, ThreadStatus::Unavailable].get(d.u8()? as usize)?,
        },
        T_CLEARED => ServerMsg::Cleared { ok: d.flag()? },
        _ => return None,
    };
    d.end((h.seq, m))
}
