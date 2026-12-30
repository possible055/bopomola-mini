use crate::codec::{decode_client, header};
use crate::{CAND_MAX, CAND_MAX_UTF16, ClientMsg, Out, PROTO, T_HELLO};

/// What the host does with one message of a connection.
pub enum Accept {
    Msg(u64, ClientMsg),
    /// The first message is a `Hello` of another protocol version: answer `Refuse { 1 }` (with this seq), then drop the connection.
    VersionMismatch(u64),
    /// Drop the connection without an answer.
    Drop,
}

/// The host's side of one connection: the first message is a `Hello`, and there is exactly one.
#[derive(Default)]
pub struct HostSession {
    greeted: bool,
}

impl HostSession {
    pub fn accept(&mut self, frame: &[u8]) -> Accept {
        let Some(h) = header(frame) else { return Accept::Drop };
        if !self.greeted {
            if h.ty != T_HELLO {
                return Accept::Drop;
            }
            if h.proto != PROTO {
                return Accept::VersionMismatch(h.seq);
            }
        }
        match decode_client(frame) {
            Some((_, ClientMsg::Hello { .. })) if self.greeted => Accept::Drop,
            Some((seq, m)) => {
                self.greeted = true;
                Accept::Msg(seq, m)
            }
            None => Accept::Drop,
        }
    }
}

/// The client's own checks of an `Out`, beyond parsing (WIN-W1 §1.2):
/// - caret within `preedit`, no control characters in `commit` or `preedit`;
/// - `candidate_letters` only where cells are numbered (`candidate_selected >= 0`);
/// - `candidate_vertical <= 2`, `candidate_columns` in `{0, 3, 9}`, `candidates.len() <= CAND_MAX`;
/// - `english_run_utf16_*`, `active_span_utf16_*`, and `unfinished_span_utf16_*` fit within `preedit.len()` using `u64`
///   widened addition (and `unfinished_span_utf16_len == 0` requires `unfinished_span_utf16_start == 0`);
/// - empty candidates: `candidate_selected == -1 && candidate_first == 0 && candidate_total == 0 && candidate_columns == 0`;
/// - passive prediction row (`candidate_selected == -1 && !candidates.is_empty()`):
///   `candidates.len() <= 9 && candidate_first == 0 && candidate_total == candidates.len() as u32 && candidate_columns == 0 && (candidate_vertical == 0 || candidate_vertical == 2) && !preedit.is_empty() && candidates.iter().all(|c| cand_ok(c))`;
/// - open window / entered prediction row (`candidate_selected >= 0`):
///   `0 <= candidate_selected < candidates.len()`, `!preedit.is_empty()`, `u64(candidate_first) + candidates.len() <= u64(candidate_total)`, and `cand_ok` on every candidate;
/// - any other negative `candidate_selected < -1` is rejected.
pub fn out_ok(o: &Out) -> bool {
    if o.cursor_utf16 as usize > o.preedit.len() || !text_ok(&o.commit) || !text_ok(&o.preedit) {
        return false;
    }
    if o.candidate_vertical > 2 || !matches!(o.candidate_columns, 0 | 3 | 9) {
        return false;
    }
    if o.candidate_letters && o.candidate_selected < 0 {
        return false;
    }
    let pre_len = o.preedit.len() as u64;
    if u64::from(o.english_run_utf16_start) + u64::from(o.english_run_utf16_len) > pre_len {
        return false;
    }
    if u64::from(o.active_span_utf16_start) + u64::from(o.active_span_utf16_len) > pre_len {
        return false;
    }
    if (o.unfinished_span_utf16_len == 0 && o.unfinished_span_utf16_start != 0)
        || u64::from(o.unfinished_span_utf16_start) + u64::from(o.unfinished_span_utf16_len) > pre_len
    {
        return false;
    }
    let n = o.candidates.len();
    if n > CAND_MAX {
        return false;
    }
    if o.candidates.is_empty() {
        return o.candidate_selected == -1
            && o.candidate_first == 0
            && o.candidate_total == 0
            && o.candidate_columns == 0;
    }
    if o.candidate_selected == -1 {
        return n <= 9
            && o.candidate_first == 0
            && o.candidate_total == n as u32
            && o.candidate_columns == 0
            && (o.candidate_vertical == 0 || o.candidate_vertical == 2)
            && !o.preedit.is_empty()
            && o.candidates.iter().all(|c| cand_ok(c));
    }
    // Any negative number other than -1 fails conversion.
    let Ok(sel) = usize::try_from(o.candidate_selected) else { return false };
    sel < n
        && !o.preedit.is_empty()
        && u64::from(o.candidate_first) + n as u64 <= u64::from(o.candidate_total)
        && o.candidates.iter().all(|c| cand_ok(c))
}

/// The client's checks of the `Out` inside a `Polled` snapshot, beyond `out_ok` (WIN-W1 §1.2):
/// ran, no core error, no takeover, empty commit, non-empty preedit, and either `candidate_selected == -1`
/// (Standard/ETen passive prediction or closed window) or top-of-page unexpanded candidate bar (Flypy/Pinyin).
pub fn snapshot_ok(o: &Out) -> bool {
    out_ok(o)
        && o.ran
        && !o.core_error
        && !o.took_over
        && o.commit.is_empty()
        && !o.preedit.is_empty()
        && (o.candidate_selected == -1
            || (o.candidate_selected == 0 && o.candidate_first == 0 && o.candidate_columns == 0))
}

/// One candidate text of `out_ok` (single UTF-16 pass checking controls and line/bidi overrides).
fn cand_ok(c: &[u16]) -> bool {
    !c.is_empty()
        && c.len() <= CAND_MAX_UTF16
        && char::decode_utf16(c.iter().copied()).all(|ch| ch.is_ok_and(visible_char))
}

/// Neither a control character nor a line separator or bidi override.
pub fn visible_char(c: char) -> bool {
    !c.is_control() && !matches!(c, '\u{2028}' | '\u{2029}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
}

/// Valid UTF-16 with no C0 or C1 control character (U+0000 to U+001F, U+007F to U+009F).
pub fn text_ok(s: &[u16]) -> bool {
    char::decode_utf16(s.iter().copied()).all(|c| c.is_ok_and(|c| !c.is_control()))
}

/// Single-line UTF-16 text: valid UTF-16, no NUL / C0 / C1 controls, and no U+2028 / U+2029 line/paragraph separators.
pub fn line_text_ok(s: &[u16]) -> bool {
    char::decode_utf16(s.iter().copied())
        .all(|c| c.is_ok_and(|c| !c.is_control() && !matches!(c, '\u{2028}' | '\u{2029}')))
}
