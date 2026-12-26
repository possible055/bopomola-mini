use crate::engine::Layout;
use crate::eval::sha256_hex;
use std::path::Path;

const TONES: &str = "ˊˇˋ˙";

#[derive(Clone)]
pub struct Row {
    pub ctx: String,
    pub gold: String,
    pub syls: Vec<String>,
}

pub struct Script {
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
        let all = parse_rows(text)?;
        let total = all.len();
        let take = sentences.unwrap_or(total);
        if take == 0 || take > total {
            return Err(format!("cannot take {take} sentences from {total} rows"));
        }
        let rows: Vec<Row> = (0..take).map(|i| all[i * total / take].clone()).collect();
        let canon: String = rows.iter().map(|r| format!("{}|{}|{}\n", r.ctx, r.gold, r.syls.join(" "))).collect();
        Ok(Self {
            name: name.to_string(),
            dataset_sha256: sha256_hex(text.as_bytes()),
            dataset_rows: total,
            sha256: sha256_hex(canon.as_bytes()),
            rows,
        })
    }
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
