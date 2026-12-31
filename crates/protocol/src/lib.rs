mod codec;
pub mod ids;
mod validate;

pub use codec::*;
pub use validate::*;

/// Wire-domain constants shared with TIP and host (decoupled from `config`).
pub const HALF_PUNCT_DEFAULT_MASK: u32 = 0x0060_99FF;
pub const HALF_PUNCT_ALL_MASK: u32 = 0x07FF_FFFF;
pub const CANDIDATE_SIZE_MAX: u8 = 2;
pub const SPACE_BEHAVIOR_MAX: u8 = 2;
pub const CTRL_PUNCT_MAX: u8 = 2;
pub const APP_PROFILE_NAME_MAX: usize = 128;

pub const PACK_ACG: u32 = 1;
pub const PACK_QUOTES: u32 = 2;
pub const PACK_IT: u32 = 4;
pub const PACK_MEME: u32 = 8;
pub const PACK_BEAUTY: u32 = 16;
pub const PACK_MEDICAL: u32 = 32;
pub const PACK_LEGAL: u32 = 64;
pub const PACK_ASTRO: u32 = 128;
pub const PACK_ACGMEME: u32 = 256;

/// Validates and lowercases an ASCII executable basename for `Hello.app_id` / `AppProfiles`.
pub fn sanitize_app_profile_name(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.len() > APP_PROFILE_NAME_MAX || raw == "." || raw == ".." {
        return None;
    }
    if !raw.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
        return None;
    }
    Some(raw.to_ascii_lowercase())
}

/// Bump on any wire-format change.
pub const PROTO: u16 = 25;
/// The most candidates one `Out` may carry (expanded grid up to 5 x 9 = 45; fits well inside `MAX_LEN`).
pub const CAND_MAX: usize = 45;
/// The longest candidate text of an `Out`, in UTF-16 units.
pub const CAND_MAX_UTF16: usize = 64;
/// Maximum UTF-16 code units in `Key.left_context` (checked before allocation).
pub const LEFT_MAX_UTF16: usize = 256;
/// Maximum UTF-16 code units in `Hello.app_id` (checked before allocation).
pub const APP_ID_MAX_UTF16: usize = 256;
pub const HEADER_LEN: usize = 16;
pub const MAX_LEN: usize = 64 * 1024;

// Client to host.
pub const T_HELLO: u16 = 1;
pub const T_KEY: u16 = 2;
pub const T_RELEASE: u16 = 3;
pub const T_RESET: u16 = 4;
/// "Is the rerank of my composition done?" Only after `Hello`, like every type but `Hello`.
pub const T_POLL: u16 = 5;
/// Pulls the current `ClientConfig` snapshot from the host.
pub const T_GET_CONFIG: u16 = 6;
/// Mouse pick of candidate/prediction index `index`.
pub const T_PICK: u16 = 7;
/// Switches engine ASCII mode.
pub const T_SET_ASCII: u16 = 8;
/// Clears learned choice memory.
pub const T_CLEAR_LEARNING: u16 = 10;
/// Candidate paging (`delta` must be `-1` or `+1`).
pub const T_PAGE: u16 = 11;
/// Taskbar right-click menu action (closed enum `0..=12`; zero strings/paths/URLs on the wire).
pub const T_MENU_ACTION: u16 = 12;
pub const T_GET_BACKEND: u16 = 13;
pub const T_INSERT_SYMBOL: u16 = 14;

// Host to client.
pub const T_WELCOME: u16 = 0x81;
pub const T_REFUSE: u16 = 0x82;
pub const T_OUT: u16 = 0x85;
pub const T_POLLED: u16 = 0x87;
pub const T_CONFIG: u16 = 0x88;
pub const T_CLEARED: u16 = 0x8A;
pub const T_BACKEND: u16 = 0x8B;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ActiveBackend {
    OneDnn,
    Rust,
    AvxVnni,
    Avx512Vnni,
    Avx2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ThreadStatus {
    Single,
    Dual,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BackendIssue {
    None,
    OneDnnUnavailable,
    UnsupportedCpu,
    UnsupportedModel,
    CacheUnavailable,
}

/// `Refuse` reasons; a later code is only another number.
pub const REFUSE_PROTO: u32 = 1;
pub const REFUSE_LIMIT: u32 = 2;
pub const REFUSE_CLIENT: u32 = 3;

/// `ClientConfig.learning_status_flags` bits.
pub const LEARNING_STATUS_UNAVAILABLE: u8 = 1 << 0;
pub const LEARNING_STATUS_CANNOT_SAVE: u8 = 1 << 1;

/// `ClientConfig.loaded_packs_mask` valid bitmask (`0..=0x1FF`, up to 9 word packs).
pub const LOADED_PACKS_MAX_MASK: u32 = 0x1FF;

/// Per-connection `ClientConfig.app_chat_state` values (WIN-W12 S3).
pub const APP_CHAT_HIDDEN: u8 = 0;
pub const APP_CHAT_FORMAL: u8 = 1;
pub const APP_CHAT_CHAT: u8 = 2;

/// Closed enumeration of taskbar right-click menu actions carried by `T_MENU_ACTION` (WIN-W12 §1.3).
/// Zero strings, paths, URLs, or app names ever cross the wire.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MenuAction {
    SetLayoutStandard = 0,
    SetLayoutEten = 1,
    ToggleDemoteSensitive = 2,
    TogglePrediction = 3,
    ToggleAbbreviation = 4,
    ToggleEnglish = 5,
    ToggleRerank = 6,
    ToggleThisAppChat = 7,
    OpenSettings = 8,
    OpenClearLearning = 9,
    SetLayoutFlypy = 10,
    SetLayoutPinyin = 11,
    ToggleSimplifiedOutput = 12,
}

impl MenuAction {
    pub const MAX: u8 = 12;

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::SetLayoutStandard),
            1 => Some(Self::SetLayoutEten),
            2 => Some(Self::ToggleDemoteSensitive),
            3 => Some(Self::TogglePrediction),
            4 => Some(Self::ToggleAbbreviation),
            5 => Some(Self::ToggleEnglish),
            6 => Some(Self::ToggleRerank),
            7 => Some(Self::ToggleThisAppChat),
            8 => Some(Self::OpenSettings),
            9 => Some(Self::OpenClearLearning),
            10 => Some(Self::SetLayoutFlypy),
            11 => Some(Self::SetLayoutPinyin),
            12 => Some(Self::ToggleSimplifiedOutput),
            _ => None,
        }
    }
}

/// No protocol version in the name so mismatched clients still connect and receive `Refuse { REFUSE_PROTO }`.
pub fn pipe_name(user_sid: &str, session: u32) -> String {
    format!(r"\\.\pipe\{}{user_sid}-{session}", ids::IDS.pipe_prefix)
}

// Legacy clients start at 1. A tagged Hello requests a wake hint, not a different wire format or permissions.
pub const COMPLETION_TAG: u64 = 1 << 62;

pub fn completion_name(pid: u32, hello: u64) -> Option<String> {
    (pid != 0 && (COMPLETION_TAG..2 * COMPLETION_TAG).contains(&hello))
        .then(|| format!(r"Local\{}ready-{pid:08x}-{hello:016x}", ids::IDS.pipe_prefix))
}

/// Fixed-width, zero-string, zero-allocation configuration snapshot sent by the host in `Welcome` and `Config` (W1-05).
/// Every field range and reserved bit is strictly validated on decode.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ClientConfig {
    pub config_gen: u64,
    /// 0 Mac / 1 Microsoft Zhuyin.
    pub key_scheme: u8,
    /// 0 Standard / 1 ETen / 2 Flypy / 3 Pinyin.
    pub layout: u8,
    /// 0 Apple / 1 McBopomofo / 3 Pinyin-Shuangpin (`2` is Linux-only Chewing).
    pub punct_layout: u8,
    /// Effective 27-bit half-width punctuation mask (`0` when `HalfPunct == 0`; high 5 bits must be 0).
    pub half_punct_mask: u32,
    pub english: bool,
    pub shift_toggle: bool,
    /// 0 both / 1 right / 2 left.
    pub shift_side: u8,
    pub cjk_spacing: bool,
    pub prediction: bool,
    pub browser_first_syllable: bool,
    pub abbreviation: bool,
    pub candidate_vertical: bool,
    /// 0 auto / 1 chat / 2 formal.
    pub profile_mode: u8,
    /// 3-bit mask of rerank strengths offered by the loaded small model (`0..=7`).
    pub rerank_levels_mask: u8,
    /// bit0 `unavailable`, bit1 `cannot_save`; high 6 bits must be 0 (`0..=3`).
    pub learning_status_flags: u8,
    /// Whether sensitive-word demotion is enabled (`DemoteSensitive`).
    pub demote_sensitive: bool,
    /// Whether semantic reranking is enabled (`Rerank`).
    pub rerank: bool,
    /// Mask of word packs actually loaded in the live engine (`0..=0x1FF`, 9 packs; 4 bytes LE on the wire).
    pub loaded_packs_mask: u32,
    /// Per-connection chat/formal toggle state overlaid by the host (`0` hidden, `1` formal, `2` chat).
    pub app_chat_state: u8,
    /// Candidate window / prediction bar / hint bar size preset (`0` standard 100%, `1` large 115%, `2` extra-large 130%).
    pub candidate_size: u8,
    /// The 11 `Ctrl` keys of full-width marks (`0` under key scheme 1 only / `1` always / `2` never).
    pub ctrl_punct: u8,
    /// Under key scheme 1 on the Zhuyin layouts, Shift+symbol types the full-width marks of key scheme 0.
    pub shift_punct_full: bool,
    /// Zhuyin plain Space behavior (`0` open candidates / `1` commit at end + space / `2` insert space unit).
    pub space_behavior: u8,
    /// Whether committed output is converted to Simplified Chinese via bundled OpenCC tables (default false).
    pub simplified_output: bool,
    /// Whether the floating mode hint popup (`「中」`/`「英」`/`「簡」`/`「繁」`) is shown (default true).
    pub mode_hint: bool,
}

impl ClientConfig {
    /// Whether in-composition ASCII mode (`set_ascii(1)`) and Shift-letter English runs are supported for this config.
    pub const fn ascii_on(&self) -> bool {
        (self.layout == 0 && !self.abbreviation) || self.layout == 2
    }
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            config_gen: 0,
            key_scheme: 1,
            layout: 0,
            punct_layout: 0,
            half_punct_mask: 0,
            english: true,
            shift_toggle: true,
            shift_side: 0,
            cjk_spacing: false,
            prediction: true,
            browser_first_syllable: false,
            abbreviation: false,
            candidate_vertical: true,
            profile_mode: 0,
            rerank_levels_mask: 0,
            learning_status_flags: LEARNING_STATUS_UNAVAILABLE,
            demote_sensitive: true,
            rerank: true,
            loaded_packs_mask: 0,
            app_chat_state: APP_CHAT_HIDDEN,
            candidate_size: 0,
            ctrl_punct: 0,
            shift_punct_full: false,
            space_behavior: 0,
            simplified_output: false,
            mode_hint: true,
        }
    }
}

/// `ShanjieKey` of core/include/shanjie.h.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Key {
    pub kind: u32,
    pub ch: u32,
    pub modifiers: u32,
}

#[derive(PartialEq)]
pub enum ClientMsg {
    /// The first message of a connection (its protocol version is the header's). `pid`, `tid` and `app_id` are information, never authority.
    Hello {
        pid: u32,
        tid: u32,
        app_id: Vec<u16>,
    },
    /// `ctx` means something only inside the connection that sends it: the host's owner is `(connection, ctx)`.
    Key {
        ctx: u64,
        /// Last candidate snapshot presented to the user, or 0 for the synchronous list.
        shown_snap: u64,
        key: Key,
        allow_learning: bool,
        /// The full-width state of the field, which the shell keeps.
        full_width: bool,
        left_context: Vec<u16>,
    },
    Release {
        ctx: u64,
    },
    /// Sent after the DLL caught a panic.
    Reset {
        ctx: u64,
    },
    /// Asks for the result of the rerank of the composition this connection owns in `ctx`.
    Poll {
        ctx: u64,
        snap: u64,
    },
    /// Requests the host's latest `ClientConfig`.
    GetConfig,
    GetBackend,
    /// Mouse pick of index `index` in the current candidate/prediction list (W2/W8). `allow_learning`: the client's privacy
    /// gate sampled with the click (PROTO 10); it only narrows the host's own learning write.
    Pick {
        ctx: u64,
        shown_snap: u64,
        index: u32,
        allow_learning: bool,
    },
    /// Switches ASCII mode for `ctx`. `allow_learning` as in `Pick`.
    SetAscii {
        ctx: u64,
        on: bool,
        allow_learning: bool,
    },
    /// Requests clearing learned choice memory.
    ClearLearning,
    /// Turns candidate page (`delta` must be `-1` or `+1`; W8).
    Page {
        ctx: u64,
        shown_snap: u64,
        delta: i8,
    },
    MenuAction {
        action: MenuAction,
    },
    /// Puts a symbol of the punctuation keypad into the composition of `ctx`. `allow_learning` as in `Pick`.
    InsertSymbol {
        ctx: u64,
        symbol: char,
        allow_learning: bool,
    },
}

/// The answer to a `Key` (or `Pick` / `SetAscii` / `Page` / `InsertSymbol`).
#[derive(Clone, PartialEq)]
pub struct Out {
    pub config_gen: u64,
    pub ran: bool,
    pub core_error: bool,
    pub took_over: bool,
    pub handled: bool,
    pub pending: bool,
    pub pred_pending: bool,
    pub commit: Vec<u16>,
    pub preedit: Vec<u16>,
    pub cursor_utf16: u32,
    pub candidate_selected: i32,
    pub candidate_first: u32,
    pub candidate_total: u32,
    pub candidate_vertical: u8,
    pub candidate_columns: u8,
    /// The numbered cells are picked with, and labelled, `ASDFGHJKL` instead of `1`-`9`.
    pub candidate_letters: bool,
    /// The full-width state after a `Key`: what it carried, or the other one after a `Shift+Space` that switched it.
    pub full_width: bool,
    pub english_run_utf16_start: u32,
    pub english_run_utf16_len: u32,
    pub active_span_utf16_start: u32,
    pub active_span_utf16_len: u32,
    pub unfinished_span_utf16_start: u32,
    pub unfinished_span_utf16_len: u32,
    pub candidates: Vec<Vec<u16>>,
}

#[derive(PartialEq)]
pub enum ServerMsg {
    Welcome {
        config: ClientConfig,
    },
    /// The layout of this message never changes across protocol versions: it is read whatever the header's version says.
    Refuse {
        reason: u32,
    },
    Out(Out),
    Polled(Polled),
    Config(ClientConfig),
    Backend {
        active: ActiveBackend,
        issue: BackendIssue,
        threads: ThreadStatus,
    },
    Cleared {
        ok: bool,
    },
}

/// The answer to a `Poll`. `Idle` with `pending` false and `pred_pending` false is also the fixed answer to anyone who does not own the engine.
#[derive(PartialEq)]
pub struct Polled {
    pub config_gen: u64,
    pub pending: bool,
    pub pred_pending: bool,
    pub what: PollResult,
}

#[derive(PartialEq)]
pub enum PollResult {
    /// Nothing changed and nothing is being computed.
    Idle,
    /// A job of the asker is queued or running, or the engine was busy: ask again.
    Running,
    /// The rerank changed the composition: the whole composition as it is now (`commit` empty), and the number the next `Poll` hands back.
    Snapshot { snap: u64, out: Out },
}

#[cfg(test)]
mod tests;
