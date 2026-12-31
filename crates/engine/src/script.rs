use crate::engine::{Layout, PINYIN_MAX_LETTERS};
use crate::eval::sha256_hex;
use crate::flypy::{ShuangpinScheme, strip_tone};
use crate::storage::sha256::Sha256;
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

const TONES: &str = "ˊˇˋ˙";
const PINYIN_HEADER: &str = "case_id\tscript\tpinyin\ttext";

pub fn bench_file_sha256(path: &Path) -> Result<String, String> {
    let failure = |e| format!("hash {}: {e}", path.display());
    let mut file = fs::File::open(path).map_err(failure)?;
    let mut digest = Sha256::new();
    let mut buf = [0; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(failure)?;
        if n == 0 {
            return Ok(digest.finish_hex());
        }
        digest.update(&buf[..n]);
    }
}

fn bench_asset(dir: &str, name: &str) -> bool {
    match dir {
        "lexicon" => matches!(
            name,
            "lexicon-core.sjlx"
                | "predidx-core.sjpi"
                | "english-auto.sjea"
                | "mcbpmf-data.txt"
                | "bopomola-data.txt"
                | "packs-default.sjpk"
                | "chewing-symbols.dat"
                | "overlay-add.tsv"
                | "sandhi-add.tsv"
                | "names-add.tsv"
                | "digits.tsv"
                | "variant-order.tsv"
                | "demote.tsv"
                | "rerank-protect.tsv"
                | "std-exempt.tsv"
                | "word-boost.tsv"
                | "english.tsv"
                | "mixed-words.tsv"
                | "english-next.tsv"
        ),
        "lm" => matches!(
            name,
            "bigram.sjli"
                | "bigram.sjlm"
                | "classes.sjc"
                | "colloquial.sjlm"
                | "kn.sjkn"
                | "tinylm.sjtl"
                | "trigram-chat.sjt3"
                | "trigram.sjt3"
        ),
        "packs" => name.split_once('-').is_some_and(|(pack, suffix)| {
            matches!(suffix, "add.tsv" | "boost.tsv" | "protect.tsv")
                && crate::assets::PACK_FILES.iter().any(|(_, file)| file.strip_suffix("-add.tsv") == Some(pack))
        }),
        "opencc" => matches!(
            name,
            "CJK_Compatibility_Ideographs.txt"
                | "STCharacters.txt"
                | "TSCharacters.txt"
                | "TSPhrases.txt"
                | "TWPhrasesRev.txt"
                | "TWVariants.txt"
                | "TWVariantsRev.txt"
                | "TWVariantsRevPhrases.txt"
        ),
        _ => false,
    }
}

fn bench_files(root: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let root = root.canonicalize().map_err(|e| format!("resolve {}: {e}", root.display()))?;
    let mut paths = Vec::new();
    for dir in ["lexicon", "lm", "packs", "opencc"] {
        let path = root.join("data").join(dir);
        let failure = |e| format!("list {}: {e}", path.display());
        if !path.try_exists().map_err(failure)? {
            continue;
        }
        if !path.canonicalize().map_err(failure)?.starts_with(&root) {
            return Err(format!("data/{dir} points outside the kit"));
        }
        for entry in fs::read_dir(&path).map_err(failure)? {
            let entry = entry.map_err(failure)?;
            let name = entry.file_name();
            let Some(name) = name.to_str().filter(|name| bench_asset(dir, name)) else { continue };
            if !entry.file_type().map_err(failure)?.is_file() {
                return Err(format!("data/{dir}/{name} is not a regular file"));
            }
            paths.push((format!("data/{dir}/{name}"), entry.path()));
        }
    }
    if paths.is_empty() {
        return Err("no benchmark data files found".into());
    }
    paths.sort_unstable();
    Ok(paths)
}

pub fn bench_data_sha256(root: &Path) -> Result<String, String> {
    let mut digest = Sha256::new();
    for (relative, path) in bench_files(root)? {
        digest.update(relative.as_bytes());
        digest.update(&[0]);
        digest.update(bench_file_sha256(&path)?.as_bytes());
    }
    Ok(digest.finish_hex())
}

pub fn check_replay_inputs(root: &Path, base: &Path) -> Result<(), String> {
    let inputs = |dir: &Path| -> Result<_, String> {
        let mut files = bench_files(dir)?;
        files.retain(|(name, _)| {
            !matches!(name.as_str(), "data/lexicon/predidx-core.sjpi" | "data/lexicon/packs-default.sjpk")
        });
        Ok(files)
    };
    let (current, baseline) = (inputs(root)?, inputs(base)?);
    if current.len() != baseline.len() {
        return Err("--base-data and --data have different input files".into());
    }
    for ((name, path), (other, old)) in current.into_iter().zip(baseline) {
        if name != other {
            return Err(format!("--base-data and --data have different input files: {other} vs {name}"));
        }
        if !same_bytes(&path, &old).map_err(|e| format!("compare {name}: {e}"))? {
            return Err(format!("--base-data and --data differ in {name}"));
        }
    }
    Ok(())
}

fn same_bytes(path: &Path, other: &Path) -> std::io::Result<bool> {
    let (mut a, mut b) = (fs::File::open(path)?, fs::File::open(other)?);
    let mut left = a.metadata()?.len();
    if left != b.metadata()?.len() {
        return Ok(false);
    }
    let (mut x, mut y) = ([0; 64 * 1024], [0; 64 * 1024]);
    while left > 0 {
        let n = left.min(x.len() as u64) as usize;
        a.read_exact(&mut x[..n])?;
        b.read_exact(&mut y[..n])?;
        if x[..n] != y[..n] {
            return Ok(false);
        }
        left -= n as u64;
    }
    Ok(true)
}

#[derive(Clone)]
pub struct Row {
    pub ctx: String,
    pub gold: String,
    pub syls: Vec<String>,
}

impl Row {
    pub fn keys(&self, layout: Layout) -> Result<Vec<char>, String> {
        match layout {
            Layout::Standard => keys(&self.syls),
            Layout::Pinyin | Layout::Flypy => Ok(self.syls[0].chars().collect()),
            _ => Err("unsupported benchmark layout".into()),
        }
    }
}

pub struct Script {
    pub layout: Layout,
    pub name: String,
    pub dataset_sha256: String,
    pub dataset_rows: usize,
    /// Identifies the selected rows, so runs on the same sentences match whatever file they came from.
    pub sha256: String,
    pub rows: Vec<Row>,
}

impl Script {
    pub fn load(path: &Path, sentences: Option<usize>) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read dataset {}: {e}", path.display()))?;
        let text = String::from_utf8(raw).map_err(|_| format!("dataset {} is not UTF-8", path.display()))?;
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("dataset");
        Self::parse(name, &text, sentences).map_err(|e| format!("dataset {}: {e}", path.display()))
    }

    /// Takes `sentences` rows spread evenly over the dataset, or every row for `None`.
    pub fn parse(name: &str, text: &str, sentences: Option<usize>) -> Result<Self, String> {
        let content = text.strip_prefix('\u{feff}').unwrap_or(text);
        let (layout, all) = if content.lines().next() == Some(PINYIN_HEADER) {
            (Layout::Pinyin, parse_pinyin(content)?)
        } else {
            (Layout::Standard, parse_rows(content)?)
        };
        let total = all.len();
        let take = sentences.unwrap_or(total);
        if take == 0 || take > total {
            return Err(format!("cannot take {take} sentences from {total} rows"));
        }
        let rows: Vec<Row> = (0..take).map(|i| all[i * total / take].clone()).collect();
        Ok(Self {
            layout,
            name: name.to_string(),
            dataset_sha256: sha256_hex(text.as_bytes()),
            dataset_rows: total,
            sha256: script_id(layout, &rows),
            rows,
        })
    }

    pub fn into_shuangpin(mut self) -> Result<Self, String> {
        if self.layout != Layout::Standard {
            return Err("--shuangpin requires a Zhuyin dataset".into());
        }
        for row in &mut self.rows {
            let input = shuangpin_keys(&row.syls)?;
            row.syls = vec![input.into_iter().collect()];
        }
        self.layout = Layout::Flypy;
        self.sha256 = script_id(self.layout, &self.rows);
        Ok(self)
    }
}

fn script_id(layout: Layout, rows: &[Row]) -> String {
    let mut canon = String::from(match layout {
        Layout::Pinyin => "pinyin\tzh-Hans\n",
        Layout::Flypy => "shuangpin\tmicrosoft\tzh-Hant\n",
        _ => "",
    });
    for row in rows {
        canon.push_str(&format!("{}|{}|{}\n", row.ctx, row.gold, row.syls.join(" ")));
    }
    sha256_hex(canon.as_bytes())
}

pub fn shuangpin_keys(syls: impl IntoIterator<Item = impl AsRef<str>>) -> Result<Vec<char>, String> {
    let scheme = ShuangpinScheme::builtin_microsoft();
    let mut keys = Vec::new();
    for syl in syls {
        let body = strip_tone(syl.as_ref());
        let ((a, b), _) = scheme
            .iter_pairs()
            .find(|(_, bodies)| bodies.contains(&body))
            .ok_or("dataset syllable has no Microsoft Shuangpin spelling")?;
        keys.extend([a, b]);
    }
    Ok(keys)
}

fn parse_pinyin(text: &str) -> Result<Vec<Row>, String> {
    let mut ids = HashSet::new();
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate().skip(1) {
        let invalid = || format!("invalid zh-Hans Pinyin dataset row {}", i + 1);
        let mut fields = line.split('\t');
        let (Some(id), Some("zh-Hans"), Some(input), Some(gold), None) =
            (fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(invalid());
        };
        if !(1..=64).contains(&id.len())
            || !id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            || !ids.insert(id)
            || !(1..=PINYIN_MAX_LETTERS).contains(&input.len())
            || !input.bytes().all(|b| b.is_ascii_lowercase())
            || gold.trim().is_empty()
            || gold.chars().any(char::is_control)
        {
            return Err(invalid());
        }
        out.push(Row { ctx: String::new(), gold: gold.to_string(), syls: vec![input.to_string()] });
    }
    Ok(out)
}

fn parse_rows(text: &str) -> Result<Vec<Row>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let invalid = || format!("invalid dataset row {}: expected context|gold|syllables", i + 1);
        let mut fields = line.split('|');
        let (Some(ctx), Some(gold), Some(syls), None) = (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(invalid());
        };
        let syls: Vec<String> = syls.split_whitespace().map(String::from).collect();
        if gold.trim().is_empty() || syls.is_empty() {
            return Err(invalid());
        }
        out.push(Row { ctx: ctx.to_string(), gold: gold.to_string(), syls });
    }
    Ok(out)
}

/// The standard-layout keys that type `syls`, with a space for each first tone.
pub fn keys(syls: impl IntoIterator<Item = impl AsRef<str>>) -> Result<Vec<char>, String> {
    let layout = Layout::Standard;
    let mut out = Vec::new();
    for syl in syls {
        let syl = syl.as_ref();
        for c in syl.chars() {
            let key = if TONES.contains(c) { layout.key_of_tone(c) } else { layout.key_of_symbol(c) };
            out.push(key.ok_or("unmapped symbol in dataset")?);
        }
        if !syl.contains(|c| TONES.contains(c)) {
            out.push(' ');
        }
    }
    Ok(out)
}
