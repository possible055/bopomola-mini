use bopomola_winutil::fs::{self, OwnedHandle};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE,
};

const MAX_FILE_BYTES: usize = 1_048_576;
const MAX_ENTRIES: usize = 32_768;
const MAX_PHRASE_SCALARS: usize = 32;
const CHECKSUMS: &str = include_str!("../../../data/opencc/SHA256SUMS");

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LoadError {
    Io,
    InvalidTable,
}

pub struct SimplifiedConverter {
    compatibility: HashMap<char, char>,
    variants: Layer,
    regional: Option<RegionalPhrases>,
    simplified: Layer,
}

pub(crate) struct RegionalPhrases(Phrases);

impl RegionalPhrases {
    pub(crate) fn load_from_install_dir(install_dir: &Path) -> Result<Self, LoadError> {
        let text = Tables::open(install_dir)?.load("TWPhrasesRev.txt")?;
        Ok(Self(Phrases::parse(&text, true)?))
    }
}

pub(crate) fn load_st_characters(install_dir: &Path) -> Result<HashMap<char, char>, LoadError> {
    parse_characters(&Tables::open(install_dir)?.load("STCharacters.txt")?, true)
}

impl SimplifiedConverter {
    pub fn load_from_install_dir(install_dir: &Path) -> Result<Self, LoadError> {
        let tables = Tables::open(install_dir)?;
        let mut converter = Self::from_tables(&tables.load("TSPhrases.txt")?, &tables.load("TSCharacters.txt")?)?;
        converter.compatibility = parse_characters(&tables.load("CJK_Compatibility_Ideographs.txt")?, false)?;
        converter.variants =
            Layer::parse(&tables.load("TWVariantsRevPhrases.txt")?, &tables.load("TWVariantsRev.txt")?)?;
        Ok(converter)
    }

    pub fn from_tables(phrases: &str, characters: &str) -> Result<Self, LoadError> {
        Ok(Self {
            compatibility: HashMap::new(),
            variants: Layer::default(),
            regional: None,
            simplified: Layer::parse(phrases, characters)?,
        })
    }

    pub(crate) fn characters(&self) -> Arc<HashMap<char, char>> {
        Arc::clone(&self.simplified.characters)
    }

    pub(crate) fn has_regional_phrases(&self) -> bool {
        self.regional.is_some()
    }

    pub(crate) fn replace_phrases(&mut self, new: Option<RegionalPhrases>) -> Option<RegionalPhrases> {
        std::mem::replace(&mut self.regional, new)
    }

    pub fn convert(&self, text: &str) -> String {
        let mut input: Vec<char> = text.chars().collect();
        let mut output = String::with_capacity(text.len());
        let mut scratch = Vec::new();
        let mut start = 0;
        let mut i = 0;
        while i < input.len() {
            let c = input[i];
            if matches!(c, '\u{2ff0}'..='\u{2fff}')
                && !self.compatibility.is_empty()
                && let Some(len) = description_len(&input[i..input.len().min(i + 64)], 16)
            {
                self.convert_segments(&input[start..i], &mut scratch, &mut output);
                output.extend(&input[i..i + len]);
                i += len;
                start = i;
            } else {
                if let Some(&normal) = self.compatibility.get(&c) {
                    input[i] = normal;
                }
                i += 1;
            }
        }
        self.convert_segments(&input[start..], &mut scratch, &mut output);
        output
    }

    fn convert_segments(&self, mut input: &[char], scratch: &mut Vec<char>, output: &mut String) {
        while !input.is_empty() {
            // A TSPhrases match forms its own segment. Adjacent misses stay together for the first layer.
            let mut end = 0;
            while end < input.len() {
                if let Some((n, _)) = self.simplified.phrases.prefix(&input[end..]) {
                    if end == 0 {
                        end = n;
                    }
                    break;
                }
                end += 1;
            }
            scratch.clear();
            self.variants.apply(&input[..end], self.regional.as_ref(), scratch);
            self.simplified.apply(scratch, None, output);
            input = &input[end..];
        }
    }
}

// OpenCC treats a complete, bounded ideographic description as an indivisible glyph.
fn description_len(input: &[char], depth: usize) -> Option<usize> {
    if depth == 0 {
        return None;
    }
    let operands = match *input.first()? {
        '\u{2ff2}' | '\u{2ff3}' => 3,
        '\u{2ffe}' | '\u{2fff}' => 1,
        '\u{2ff0}' | '\u{2ff1}' | '\u{2ff4}'..='\u{2ffd}' => 2,
        _ => return Some(1),
    };
    let mut len = 1;
    for _ in 0..operands {
        len += description_len(&input[len..], depth - 1)?;
    }
    Some(len)
}

#[derive(Default)]
struct Layer {
    phrases: Phrases,
    characters: Arc<HashMap<char, char>>,
}

impl Layer {
    fn parse(phrases: &str, characters: &str) -> Result<Self, LoadError> {
        Ok(Self {
            phrases: Phrases::parse(phrases, false)?,
            characters: Arc::new(parse_characters(characters, false)?),
        })
    }

    fn apply(&self, mut input: &[char], regional: Option<&RegionalPhrases>, output: &mut impl Extend<char>) {
        while let Some(&c) = input.first() {
            let matched = regional.and_then(|p| p.0.prefix(input)).or_else(|| self.phrases.prefix(input));
            if let Some((n, value)) = matched {
                output.extend(value.iter().copied());
                input = &input[n..];
            } else {
                output.extend([self.characters.get(&c).copied().unwrap_or(c)]);
                input = &input[1..];
            }
        }
    }
}

#[derive(Default)]
struct Phrases {
    entries: HashMap<Vec<char>, Vec<char>>,
    lengths: HashMap<char, Vec<usize>>,
}

impl Phrases {
    fn parse(table: &str, regional: bool) -> Result<Self, LoadError> {
        let mut phrases = Self::default();
        for (key, rhs) in parse_rows(table)? {
            let n = key.chars().count();
            // Only regional phrases can grow: at most seven scalars per three in ver.1.4.2.
            let max = if regional { (7 * n / 3).min(MAX_PHRASE_SCALARS) } else { n };
            if n > MAX_PHRASE_SCALARS || rhs.split(' ').any(|s| !(1..=max).contains(&s.chars().count())) {
                return Err(LoadError::InvalidTable);
            }
            let key: Vec<char> = key.chars().collect();
            phrases.lengths.entry(key[0]).or_default().push(n);
            phrases.entries.insert(key, rhs.split(' ').next().unwrap().chars().collect());
        }
        for lengths in phrases.lengths.values_mut() {
            lengths.sort_unstable_by(|a, b| b.cmp(a));
            lengths.dedup();
        }
        Ok(phrases)
    }

    fn prefix(&self, input: &[char]) -> Option<(usize, &[char])> {
        let lengths = self.lengths.get(input.first()?)?;
        for &n in lengths {
            if n <= input.len()
                && let Some(value) = self.entries.get(&input[..n])
            {
                return Some((n, value));
            }
        }
        None
    }
}

fn parse_characters(table: &str, unique_only: bool) -> Result<HashMap<char, char>, LoadError> {
    let mut entries = HashMap::new();
    for (key, rhs) in parse_rows(table)? {
        if key.chars().count() != 1 || rhs.split(' ').any(|s| s.chars().count() != 1) {
            return Err(LoadError::InvalidTable);
        }
        if !unique_only || !rhs.contains(' ') {
            entries.insert(key.chars().next().unwrap(), rhs.chars().next().unwrap());
        }
    }
    Ok(entries)
}

fn is_forbidden_char(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{feff}' | '\u{2028}' | '\u{2029}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
        )
}

fn parse_rows(table: &str) -> Result<HashMap<&str, &str>, LoadError> {
    if table.len() > MAX_FILE_BYTES {
        return Err(LoadError::InvalidTable);
    }
    let mut rows = HashMap::new();
    for line in table.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, rhs) = line.split_once('\t').ok_or(LoadError::InvalidTable)?;
        if key.is_empty()
            || key.chars().any(is_forbidden_char)
            || rhs.chars().any(is_forbidden_char)
            || rows.len() >= MAX_ENTRIES
            || rows.insert(key, rhs).is_some()
        {
            return Err(LoadError::InvalidTable);
        }
    }
    if rows.is_empty() {
        return Err(LoadError::InvalidTable);
    }
    Ok(rows)
}

struct Tables {
    _data: OwnedHandle,
    _opencc: OwnedHandle,
    dir: PathBuf,
}

impl Tables {
    fn open(install_dir: &Path) -> Result<Self, LoadError> {
        // Keep both directories pinned against junction swaps until all leaves have been read.
        let pin = |path: &Path| {
            fs::open_nolink(path, FILE_READ_ATTRIBUTES.0, FILE_SHARE_READ | FILE_SHARE_WRITE, true)
                .filter(|h| fs::disk_dir_is_plain(h.0))
                .ok_or(LoadError::Io)
        };
        let data = install_dir.join("data");
        let data_handle = pin(&data)?;
        let dir = data.join("opencc");
        Ok(Self { _data: data_handle, _opencc: pin(&dir)?, dir })
    }

    fn read_leaf(&self, name: &str) -> Result<String, LoadError> {
        let file =
            fs::open_nolink(&self.dir.join(name), GENERIC_READ.0, FILE_SHARE_READ, false).ok_or(LoadError::Io)?;
        let info = fs::disk_file_info(file.0).ok_or(LoadError::Io)?;
        if info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY.0 | FILE_ATTRIBUTE_REPARSE_POINT.0) != 0
            || info.nNumberOfLinks != 1
        {
            return Err(LoadError::Io);
        }
        let bytes = fs::read_bounded(file.0, MAX_FILE_BYTES).ok_or(LoadError::Io)?;
        String::from_utf8(bytes).map_err(|_| LoadError::InvalidTable)
    }

    fn load(&self, name: &str) -> Result<String, LoadError> {
        let table = self.read_leaf(name)?;
        // Same-size edits can change a preferred mapping or turn an ambiguous context entry into a unique one.
        let digest = bopomola_engine::eval::sha256_hex(table.as_bytes());
        if !CHECKSUMS.lines().any(|line| line.split_once("  ") == Some((digest.as_str(), name))) {
            return Err(LoadError::InvalidTable);
        }
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bopomola_protocol as proto;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("shanjie-simplified-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("create temp dir");
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().and_then(Path::parent).expect("repo root").to_path_buf()
    }

    fn install_tables(install_dir: &Path) -> PathBuf {
        let dir = install_dir.join("data/opencc");
        std::fs::create_dir_all(&dir).expect("create opencc dir");
        let source = repo_root().join("data/opencc");
        for name in [
            "CJK_Compatibility_Ideographs.txt",
            "TWVariantsRevPhrases.txt",
            "TWVariantsRev.txt",
            "TSPhrases.txt",
            "TSCharacters.txt",
        ] {
            std::fs::copy(source.join(name), dir.join(name)).expect("copy table");
        }
        dir
    }

    #[test]
    fn longest_phrase_wins_and_uses_first_candidate() {
        let mut conv = SimplifiedConverter::from_tables("著作\t著作 着作\n著作權\t著作权 着作权", "著\t着 著\n權\t权")
            .ok()
            .expect("valid tables");
        assert_eq!(conv.convert("著作著作權著"), "著作著作权着");

        conv.variants = Layer::parse("參加\t參加\n甲乙丙\t錯誤", "參\t蔘").ok().expect("valid variants");
        conv.replace_phrases(Some(RegionalPhrases(Phrases::parse("甲乙\t甲乙", true).ok().expect("valid regional"))));
        assert_eq!(conv.convert("參加參甲乙丙"), "參加蔘甲乙丙");
    }

    fn wire_output(commit: Vec<u16>) -> proto::Out {
        proto::Out {
            config_gen: 1,
            ran: true,
            core_error: false,
            took_over: true,
            handled: true,
            pending: false,
            pred_pending: false,
            commit,
            preedit: vec![],
            cursor_utf16: 0,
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

    fn audit_entry(key: &str, value: &str) {
        let out = wire_output(value.encode_utf16().collect());
        assert!(proto::text_ok(&key.encode_utf16().collect::<Vec<_>>()) && proto::text_ok(&out.commit));
        assert!(proto::out_ok(&out));
    }

    #[test]
    fn bundled_tables_prefer_phrases_and_audit_every_entry_for_wire_safety() {
        let root = repo_root();
        let mut conv = SimplifiedConverter::load_from_install_dir(&root).ok().expect("bundled OpenCC tables load");
        assert_eq!(conv.simplified.phrases.entries.len(), 477, "bundled TSPhrases.txt entry count");
        assert_eq!(conv.simplified.characters.len(), 4148, "bundled TSCharacters.txt entry count");

        assert_eq!(conv.convert("乾隆乾燥"), "乾隆干燥");
        assert_eq!(conv.convert("這個"), "这个");
        assert_eq!(conv.convert("回覆"), "回复");
        assert_eq!(conv.convert("反覆"), "反复");
        assert_eq!(conv.convert("電腦"), "电脑");
        assert_eq!(conv.convert("Test 123，👩‍💻"), "Test 123，👩‍💻");
        assert_eq!(conv.convert("簷、痺、鯰、顎、著作、睡著了"), "檐、痹、鲇、腭、著作、睡着了");
        assert_eq!(conv.convert("㍿Ａ龜飯㑮𧻓𩸽"), "㍿Ａ龟饭㑮𧻓𩸽");
        assert_eq!(conv.convert("⿱龜⿰發展⿱龜"), "⿱龜⿰發展⿱龟");

        let examples = [
            ("記憶體、軟體、滑鼠", "记忆体、软体、滑鼠", "内存、软件、鼠标"),
            ("資料／資料庫、介面、影片、程式", "资料／资料库、介面、影片、程式", "数据／数据库、界面、视频、程序"),
            ("BMW集團、賓士、台積電、奈及利亞", "BMW集团、宾士、台积电、奈及利亚", "宝马集团、奔驰、台积电、尼日利亚"),
            ("核心、程式設計師、妥瑞症", "核心、程式设计师、妥瑞症", "内核、程序员、抽动秽语综合征"),
            ("線上／線上鍊", "线上／线上链", "在线／线上链"),
            ("軟\u{fe0f}體、軟體\u{e0100}", "软\u{fe0f}体、软体\u{e0100}", "软\u{fe0f}体、软件\u{e0100}"),
        ];
        for (input, plain, _) in examples {
            assert_eq!(conv.convert(input), plain);
        }
        let regional = RegionalPhrases::load_from_install_dir(&root).ok().expect("bundled regional phrases");
        for table in [&conv.simplified.phrases, &conv.variants.phrases, &regional.0] {
            for (key, value) in &table.entries {
                audit_entry(&key.iter().collect::<String>(), &value.iter().collect::<String>());
            }
        }
        for table in [&*conv.simplified.characters, &*conv.variants.characters, &conv.compatibility] {
            for (key, value) in table {
                audit_entry(&key.to_string(), &value.to_string());
            }
        }

        conv.replace_phrases(Some(regional));
        for (input, _, localized) in examples {
            assert_eq!(conv.convert(input), localized);
        }
        assert_eq!(conv.convert("記憶") + &conv.convert("體"), "记忆体");
        assert_eq!(conv.convert(""), "");
        conv.replace_phrases(None);
        assert_eq!(conv.convert("記憶體"), "记忆体");

        let st = load_st_characters(&root).ok().expect("bundled simplified-to-traditional characters");
        assert_eq!(st.get(&'体'), Some(&'體'));
        for c in "发后里宁极枪蚝锄链".chars() {
            assert!(!st.contains_key(&c));
        }
    }

    #[test]
    fn maximum_phrase_expansion_fits_alongside_preedit_and_full_candidate_grid() {
        use bopomola_engine::engine::{ENGLISH_RUN_MAX, MAX_SYLLABLES};

        let mut conv = SimplifiedConverter::load_from_install_dir(&repo_root()).ok().expect("bundled tables");
        let regional = Phrases::parse("妥瑞症\t𠀀𠀀𠀀𠀀𠀀𠀀𠀀", true).ok().expect("maximum expansion");
        conv.replace_phrases(Some(RegionalPhrases(regional)));
        let scalars = MAX_SYLLABLES * (ENGLISH_RUN_MAX + 1) + ENGLISH_RUN_MAX;
        let commit = conv.convert(&"妥瑞症".repeat(scalars.div_ceil(3)));
        let mut out = wire_output(commit.encode_utf16().collect());
        assert_eq!(out.commit.len(), 14 * scalars.div_ceil(3));
        out.preedit = "𠀀".repeat(scalars).encode_utf16().collect();
        out.candidate_selected = 0;
        out.candidate_total = proto::CAND_MAX as u32;
        out.candidate_columns = 9;
        out.candidates = vec![vec![0x4e00; proto::CAND_MAX_UTF16]; proto::CAND_MAX];
        assert!(proto::out_ok(&out));
        let message = proto::ServerMsg::Out(out);
        let bytes = proto::encode_server(1, &message).expect("full frame fits");
        assert!(proto::decode_server(&bytes).is_some_and(|(seq, decoded)| seq == 1 && decoded == message));
    }

    #[test]
    fn unmapped_scalars_and_empty_string_pass_through() {
        let conv = SimplifiedConverter::from_tables("乾隆\t乾隆", "乾\t干").ok().expect("valid tables");
        let unmapped = "A123，e\u{301}！𩸽👩‍💻";
        assert_eq!(conv.convert(unmapped).as_bytes(), unmapped.as_bytes());
        assert_eq!(conv.convert("乾\u{E0100}"), "干\u{E0100}");
        assert_eq!(conv.convert(""), "");
    }

    #[test]
    fn invalid_or_missing_tables_and_f3_rejections() {
        assert!(matches!(
            SimplifiedConverter::load_from_install_dir(Path::new("/nonexistent/opencc")),
            Err(LoadError::Io)
        ));
        assert!(matches!(SimplifiedConverter::from_tables("", "乾\t干"), Err(LoadError::InvalidTable)));
        assert!(matches!(SimplifiedConverter::from_tables("乾隆\t乾隆", "乾隆\t乾隆"), Err(LoadError::InvalidTable)));
        assert!(matches!(SimplifiedConverter::from_tables("no_tab_line", "乾\t干"), Err(LoadError::InvalidTable)));

        assert!(matches!(Phrases::parse("妥瑞症\t甲乙丙丁戊己庚辛", true), Err(LoadError::InvalidTable)));
        assert!(matches!(parse_characters("宁\t寧 甯甯", true), Err(LoadError::InvalidTable)));

        let crlf = SimplifiedConverter::from_tables("# comment\r\n\r\n乾隆\t乾隆\r\n", "# char\r\n乾\t干\r\n")
            .ok()
            .expect("CRLF accepted");
        assert_eq!(crlf.convert("乾隆乾"), "乾隆干");

        assert!(matches!(
            SimplifiedConverter::from_tables("\u{FEFF}乾隆\t乾隆", "乾\t干"),
            Err(LoadError::InvalidTable)
        ));
        assert!(matches!(
            SimplifiedConverter::from_tables("乾隆\t乾隆", "\u{FEFF}乾\t干"),
            Err(LoadError::InvalidTable)
        ));

        for bad in [
            "乾\0\t乾",
            "乾\t乾\0",
            "乾\t乾\t干",
            "乾\t乾 \t干",
            "乾\x01\t乾",
            "乾\x7F\t乾",
            "乾\u{0085}\t乾",
            "乾\u{009F}\t乾",
            "乾\r\t乾",
            "乾\t乾\r干",
            "乾\u{2028}\t乾",
            "乾\t乾\u{2029}",
            "乾\t乾\u{202E}",
            "乾\t乾\u{202A}",
            "乾\t乾\u{2066}",
            "乾\t乾\u{2069}",
            "\t乾",
            "乾\t",
            "乾\t   ",
            "乾\t干  干",
            "乾\t干 乾隆",
            "乾\t干\n乾\t乾",
        ] {
            assert!(
                matches!(SimplifiedConverter::from_tables(bad, "乾\t干"), Err(LoadError::InvalidTable)),
                "phrases must reject {bad:?}"
            );
            assert!(
                matches!(SimplifiedConverter::from_tables("乾隆\t乾隆", bad), Err(LoadError::InvalidTable)),
                "characters must reject {bad:?}"
            );
        }

        let key33 = "字".repeat(33);
        let val33 = "字".repeat(33);
        let val5 = "字".repeat(5);
        let huge = "字".repeat(35_000);
        assert!(matches!(
            SimplifiedConverter::from_tables(&format!("{key33}\t字"), "乾\t干"),
            Err(LoadError::InvalidTable)
        ));
        assert!(matches!(
            SimplifiedConverter::from_tables(&format!("字\t{val33}"), "乾\t干"),
            Err(LoadError::InvalidTable)
        ));
        assert!(matches!(
            SimplifiedConverter::from_tables(&format!("字\t{huge}"), "乾\t干"),
            Err(LoadError::InvalidTable)
        ));
        assert!(matches!(
            SimplifiedConverter::from_tables("乾隆\t乾隆", &format!("乾\t{val5}")),
            Err(LoadError::InvalidTable)
        ));

        let mut too_many = String::new();
        for i in 0..=MAX_ENTRIES {
            too_many.push_str(&format!("k{i}\tv\n"));
        }
        assert!(matches!(SimplifiedConverter::from_tables(&too_many, "乾\t干"), Err(LoadError::InvalidTable)));
    }

    #[test]
    fn f2_rejects_empty_and_oversized_files_and_accepts_max_size() {
        let dir = TempDir::new("sizes");
        let phrases_path = install_tables(&dir.0).join("TSPhrases.txt");
        let conv = SimplifiedConverter::load_from_install_dir(&dir.0).ok().expect("valid installed tables");
        assert_eq!(conv.convert("乾隆乾"), "乾隆干");

        std::fs::write(&phrases_path, b"").expect("write empty");
        assert!(matches!(SimplifiedConverter::load_from_install_dir(&dir.0), Err(LoadError::Io)));

        let mut over = vec![b'#'; MAX_FILE_BYTES + 1];
        over[1] = b'\n';
        std::fs::write(&phrases_path, &over).expect("write 1MiB+1");
        assert!(matches!(SimplifiedConverter::load_from_install_dir(&dir.0), Err(LoadError::Io)));

        let line = "乾隆\t乾隆\n";
        let pad_len = MAX_FILE_BYTES - line.len();
        let mut exact = vec![b'#'; pad_len];
        exact[pad_len - 1] = b'\n';
        exact.extend_from_slice(line.as_bytes());
        assert_eq!(exact.len(), MAX_FILE_BYTES);
        std::fs::write(&phrases_path, &exact).expect("write 1MiB");
        let tables = Tables::open(&dir.0).ok().expect("plain directories");
        let read = tables.read_leaf("TSPhrases.txt").ok().expect("1 MiB within file size bounds");
        assert_eq!(read.as_bytes(), exact);
        let conv = SimplifiedConverter::from_tables(&read, "乾\t干").ok().expect("valid 1 MiB table");
        assert_eq!(conv.convert("乾隆乾"), "乾隆干");
        assert!(matches!(SimplifiedConverter::load_from_install_dir(&dir.0), Err(LoadError::InvalidTable)));
    }

    #[test]
    fn independent_loaders_reject_missing_or_mixed_version_tables() {
        let dir = TempDir::new("mixed");
        let opencc = install_tables(&dir.0);
        assert!(matches!(RegionalPhrases::load_from_install_dir(&dir.0), Err(LoadError::Io)));
        assert!(matches!(load_st_characters(&dir.0), Err(LoadError::Io)));
        let replace = |name: &str, before: &str, after: &str| {
            let table = std::fs::read_to_string(repo_root().join("data/opencc").join(name)).expect("read table");
            let edited = table.replacen(before, after, 1);
            assert_eq!(edited.len(), table.len());
            std::fs::write(opencc.join(name), edited).expect("write changed table");
        };
        replace("STCharacters.txt", "宁\t寧 甯", "宁\t甯 寧");
        replace("TWPhrasesRev.txt", "介面\t界面 接口", "介面\t接口 界面");
        assert!(matches!(RegionalPhrases::load_from_install_dir(&dir.0), Err(LoadError::InvalidTable)));
        assert!(matches!(load_st_characters(&dir.0), Err(LoadError::InvalidTable)));
        let conv = SimplifiedConverter::load_from_install_dir(&dir.0).ok().expect("independent glyph tables");
        assert_eq!(conv.convert("記憶體"), "记忆体");
        replace("TWVariantsRev.txt", "么\t幺 麼", "么\t麼 幺");
        assert!(matches!(SimplifiedConverter::load_from_install_dir(&dir.0), Err(LoadError::InvalidTable)));
    }

    #[test]
    fn f2_windows_rejects_junction_and_directory_leaf() {
        use std::process::Command;

        {
            let dir = TempDir::new("win-junc");
            let target = dir.0.join("junc-target");
            std::fs::create_dir_all(&target).expect("create target");
            std::fs::write(target.join("TSPhrases.txt"), "乾隆\t乾隆\n").expect("write phrases");
            std::fs::write(target.join("TSCharacters.txt"), "乾\t干\n").expect("write chars");
            std::fs::create_dir_all(dir.0.join("data")).expect("create data");
            let junc = dir.0.join("data").join("opencc");
            let st = Command::new("cmd")
                .args(["/C", "mklink", "/J", &junc.to_string_lossy(), &target.to_string_lossy()])
                .status()
                .expect("mklink /J");
            assert!(st.success(), "mklink /J succeeded");
            let res = SimplifiedConverter::load_from_install_dir(&dir.0);
            let _ = std::fs::remove_dir(&junc);
            assert!(matches!(res, Err(LoadError::Io)));
        }

        {
            let dir = TempDir::new("win-dirleaf");
            let leaf = install_tables(&dir.0).join("TSPhrases.txt");
            std::fs::hard_link(&leaf, dir.0.join("linked.txt")).expect("create hard link");
            assert!(matches!(SimplifiedConverter::load_from_install_dir(&dir.0), Err(LoadError::Io)));
            std::fs::remove_file(&leaf).expect("remove leaf");
            std::fs::create_dir_all(&leaf).expect("create dir leaf");
            assert!(matches!(SimplifiedConverter::load_from_install_dir(&dir.0), Err(LoadError::Io)));
        }
    }
}
