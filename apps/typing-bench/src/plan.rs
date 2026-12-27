use bopomola_engine::script::{self, Script};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;

const WARMUP: [&str; 6] = ["ㄐㄧㄣ", "ㄊㄧㄢ", "ㄊㄧㄢ", "ㄑㄧˋ", "ㄓㄣ", "ㄏㄠˇ"];
/// Key intervals vary evenly by this share, so they cannot stay in step with the text service's poll timer.
const JITTER: f64 = 0.25;
/// The pause before each sentence, long enough for the previous one to leave no work behind.
const SENTENCE_GAP: Duration = Duration::from_millis(600);

pub struct Plan {
    pub dataset: PathBuf,
    pub sentences: Option<usize>,
    pub interval_ms: u32,
    pub seed: u64,
}

pub struct Sentence {
    pub left: String,
    pub gold: String,
    /// Virtual keys with their due time from the start of the sentence. The last one is Enter, one interval after the
    /// last key at every speed, so that only the speed differs.
    pub keys: Vec<(u16, Duration)>,
}

impl Plan {
    /// Consumes `name` with its value if it belongs to the plan.
    pub fn option(&mut self, name: &str, value: &str) -> Result<bool, String> {
        let number = || value.parse::<u64>().map_err(|_| format!("invalid {name} {value:?}"));
        let ms = || match number()? {
            n @ 20..=10_000 => Ok(n as u32),
            _ => Err(format!("{name} must be 20 to 10000")),
        };
        match name {
            "--dataset" => self.dataset = PathBuf::from(value),
            "--sentences" => self.sentences = if value == "all" { None } else { Some(number()? as usize) },
            "--interval-ms" => self.interval_ms = ms()?,
            "--seed" => self.seed = number()?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn args(&self) -> Vec<String> {
        let sentences = self.sentences.map_or_else(|| "all".to_string(), |n| n.to_string());
        [
            ("--dataset", self.dataset.to_string_lossy().into_owned()),
            ("--sentences", sentences),
            ("--interval-ms", self.interval_ms.to_string()),
            ("--seed", self.seed.to_string()),
        ]
        .into_iter()
        .flat_map(|(name, value)| [name.to_string(), value])
        .collect()
    }

    pub fn script(&self) -> Result<Script, String> {
        Script::load(&self.dataset, self.sentences)
    }

    pub fn pace(&self) -> Value {
        json!({
            "interval_ms": self.interval_ms,
            "jitter": JITTER,
            "commit_ms": self.interval_ms,
            "seed": self.seed,
            "warmup_sentences": 1,
        })
    }

    /// The warm-up sentence, then the script.
    pub fn schedule(&self, script: &Script) -> Result<Vec<Sentence>, String> {
        let mut random = self.seed;
        let mut sentence = |left: &str, gold: &str, keys: Vec<char>| -> Result<Sentence, String> {
            let interval = Duration::from_millis(u64::from(self.interval_ms));
            let mut due = SENTENCE_GAP;
            let mut out = Vec::with_capacity(keys.len() + 1);
            for key in keys {
                out.push((virtual_key(key).ok_or("the script needs a key this tool cannot press")?, due));
                let share = 1.0 + JITTER * (2.0 * uniform(&mut random) - 1.0);
                due += interval.mul_f64(share);
            }
            let last = out.last().ok_or("empty sentence")?.1;
            out.push((0x0D, last + interval));
            Ok(Sentence { left: left.to_string(), gold: gold.to_string(), keys: out })
        };
        let mut all = vec![sentence("", "", script::keys(WARMUP)?)?];
        for row in &script.rows {
            all.push(sentence(&row.ctx, &row.gold, script::keys(&row.syls)?)?);
        }
        Ok(all)
    }
}

/// SplitMix64, scaled to 0..1.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

pub fn virtual_key(key: char) -> Option<u16> {
    Some(match key {
        'a'..='z' | '0'..='9' | ' ' => key.to_ascii_uppercase() as u16,
        ';' => 0xBA,
        '=' => 0xBB,
        '\'' => 0xDE,
        ',' => 0xBC,
        '-' => 0xBD,
        '.' => 0xBE,
        '/' => 0xBF,
        _ => return None,
    })
}
