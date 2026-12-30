use super::continuous::{Commit, Edit, Segment};
use super::simplified::SimplifiedConverter;
use bopomola_engine::api::{
    Assets, BackgroundJob, BuildConfig, CandidateConfig, EnglishConfig, JobResult, KeyConfig, KeyContext, LiveConfig,
    PunctConfig, ToleranceConfig,
};
use bopomola_engine::engine::{Engine, Layout, Output, PACK_ACG, PACK_BEAUTY, PACK_IT, PACK_MEME, ResetMode};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::learn::{Record, last_chars};
use bopomola_engine::lm::Profile;
use bopomola_engine::tinylm::RerankLevel;
use std::collections::HashMap;

pub fn engine(assets: &Assets, layout: Layout, profile: Profile, learning: bool) -> Result<Engine, &'static str> {
    let build = BuildConfig::new(layout, PACK_ACG | PACK_IT | PACK_MEME | PACK_BEAUTY);
    let live = LiveConfig {
        keys: KeyConfig { key_scheme: 1, ..KeyConfig::default() },
        punct: PunctConfig { punct_layout: 0, half_punct_mask: 0 },
        candidates: CandidateConfig {
            vertical: true,
            forward: false,
            letters: false,
            prediction: true,
            abbreviation: false,
        },
        english: EnglishConfig {
            enabled: true,
            reversal_guard: true,
            key_order: true,
            overwrite: false,
            raw_preedit: false,
            lower_first: false,
        },
        tolerance: ToleranceConfig { fuzzy: 0, tone3_sandhi: true },
        shuangpin: ShuangpinScheme::builtin_microsoft(),
        user_words: Default::default(),
        rerank: Some(RerankLevel::Standard),
        demote_sensitive: true,
        profile,
    };
    let mut engine = Engine::from_assets(assets, &build, &live).map_err(|_| "engine initialization")?;
    engine.set_learning_read(learning);
    engine.set_today(Some(20_814));
    Ok(engine)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Context {
    Continuous,
    Traditional,
    Simplified,
    Empty,
}

pub struct Arm<'a> {
    pub name: &'static str,
    pub converter: Option<&'a SimplifiedConverter>,
    pub context_map: Option<&'a HashMap<char, char>>,
}

impl Arm<'_> {
    pub fn gold(&self, row: &Segment) -> &'static str {
        match self.converter {
            None => row.traditional,
            Some(converter) if converter.has_regional_phrases() => row.regional,
            Some(_) => row.simplified,
        }
    }
}

#[derive(Default)]
struct Field {
    text: String,
    caret: usize,
}

impl Field {
    fn insert(&mut self, text: &str) {
        self.text.insert_str(self.caret, text);
        self.caret += text.len();
    }

    fn edit(&mut self, edit: Edit) -> Result<(), &'static str> {
        match edit {
            Edit::Article | Edit::Field => *self = Self::default(),
            Edit::Next => {}
            Edit::Line => self.insert("\n"),
            Edit::Paste(text) => self.insert(text),
            Edit::Left(n) => {
                for _ in 0..n {
                    self.caret = self.text[..self.caret].char_indices().next_back().ok_or("caret before field")?.0;
                }
            }
            Edit::End => self.caret = self.text.len(),
        }
        Ok(())
    }

    fn context(&self) -> String {
        let prefix = &self.text[..self.caret];
        last_chars(prefix.rsplit('\n').next().unwrap_or_default(), 64)
    }
}

#[derive(PartialEq)]
pub struct Pool {
    pub event: usize,
    pub candidates: Vec<Vec<String>>,
    pub order: Vec<Vec<usize>>,
}

#[derive(Default, PartialEq)]
pub struct Observation {
    pub used_context: bool,
    pub mapped_context: bool,
    pub pools: Vec<Pool>,
    pub picks: Vec<Vec<usize>>,
    pub frames: Vec<(usize, Output)>,
    pub commits: Vec<String>,
    pub source: String,
    pub text: String,
    pub manual: Option<String>,
    pub learned: Vec<Record>,
}

impl Observation {
    fn push(&mut self, event: usize, output: Output, arm: &Arm) {
        if !output.commit.is_empty() {
            let commit = match arm.converter {
                None => output.commit.clone(),
                Some(converter) => converter.convert(&output.commit),
            };
            self.source.push_str(&output.commit);
            self.text.push_str(&commit);
            self.commits.push(commit);
        }
        self.frames.push((event, output));
    }
}

fn type_segment(
    engine: &mut Engine,
    row: &Segment,
    arm: &Arm,
    left: &str,
    learning: bool,
) -> Result<Observation, &'static str> {
    let mut seen = Observation {
        used_context: !left.is_empty(),
        mapped_context: arm.context_map.is_some_and(|map| left.chars().any(|c| map.contains_key(&c))),
        ..Default::default()
    };
    for (event, &key) in row.keys.iter().enumerate() {
        if row.commit == Commit::ManualAt(event) {
            let chosen = seen.frames.last().and_then(|(_, out)| out.candidates.get(1)).ok_or("manual pick absent")?;
            seen.manual = Some(chosen.clone());
        }
        let cx = KeyContext { left_context: (event == 0).then_some(left), allow_learning: learning };
        let output = engine.handle_key(key, &cx).map_err(|_| "input failed")?;
        if !output.handled {
            return Err("unhandled input");
        }
        seen.push(event, output, arm);
        while let Some(job) = engine.take_job() {
            let result = match job {
                BackgroundJob::Rerank(mut job) => {
                    seen.pools.push(Pool { event, candidates: job.candidates(), order: job.pool_order() });
                    if let Some(map) = arm.context_map {
                        job.normalize_external_context(map);
                    }
                    let result = job.run();
                    seen.picks.push(result.picks());
                    JobResult::Rerank(result)
                }
                BackgroundJob::Predict(job) => JobResult::Predict(job.run()),
            };
            if let Some(out) = engine.apply_job(result).map_err(|_| "background result failed")? {
                seen.push(event, out, arm);
            }
        }
    }
    if seen.text.is_empty() || seen.frames.last().is_some_and(|(_, out)| !out.preedit.is_empty()) {
        return Err("incomplete segment");
    }
    if row.commit == Commit::Partial && seen.commits.len() < 2 {
        return Err("partial commit not exercised");
    }
    seen.learned = engine.learner().records().to_vec();
    Ok(seen)
}

pub fn run(
    engine: &mut Engine,
    rows: &[Segment],
    arm: &Arm,
    context: Context,
    learning: bool,
) -> Result<Vec<Observation>, &'static str> {
    if learning {
        let seed = rows.iter().find(|row| matches!(row.commit, Commit::ManualAt(_))).ok_or("missing learning seed")?;
        let traditional = Arm { name: "A", converter: None, context_map: None };
        if !engine.learner().records().is_empty() {
            return Err("learning replay requires a fresh engine");
        }
        let sample = type_segment(engine, seed, &traditional, "回來", true)?;
        if sample.manual.as_ref() != Some(&sample.source)
            || !sample.learned.iter().any(|record| record.word == sample.source && record.context == "回來")
        {
            return Err("manual learning seed was not recorded");
        }
    }
    let mut field = Field::default();
    let mut observations = Vec::with_capacity(rows.len());
    for row in rows {
        if context != Context::Continuous || matches!(row.edit, Edit::Article | Edit::Field) {
            engine.reset(ResetMode::Discard);
            engine.set_ascii(false).map_err(|_| "field reset")?;
            engine.set_left_context("");
            engine.set_learning(false);
        }
        field.edit(row.edit)?;
        let left = if context == Context::Empty { String::new() } else { field.context() };
        if matches!(row.commit, Commit::ManualAt(_)) {
            observations.push(type_segment(engine, row, arm, &left, false)?);
            engine.reset(ResetMode::Discard);
            continue;
        }
        let seen = type_segment(engine, row, arm, &left, learning)?;
        match context {
            Context::Continuous => field.insert(&seen.text),
            Context::Traditional | Context::Empty => field.insert(row.traditional),
            Context::Simplified => field.insert(row.simplified),
        }
        observations.push(seen);
    }
    Ok(observations)
}
