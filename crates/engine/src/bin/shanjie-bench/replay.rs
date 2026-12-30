#[cfg(windows)]
#[allow(dead_code)]
#[path = "../../../../../apps/host/src/simplified.rs"]
mod simplified;
mod verification;

use crate::cpu::{AffinitySpec, HostInfo, configure_process, sample_mem};
use crate::json::{JsonArr, JsonObj};
use crate::measure::{Memory, Scores, Timings, measure_passes, metrics_json, wait_for_turn};
use crate::{
    BackendKind, asset_mode_str, default_data_root, default_dll_path, file_sha256_opt, parse_asset_mode, parse_isa,
    parse_sentences, parse_threads, threads_count, write_json_output,
};
use bopomola_engine::api::{
    Assets, BuildConfig, CandidateConfig, EnglishConfig, KeyConfig, LiveConfig, PunctConfig, RerankTrace,
    ToleranceConfig, set_debug_trace_enabled,
};
use bopomola_engine::engine::{
    AssetMode, Engine, Key, KeyKind, Layout, Output, PACK_ACG, PACK_ALL, PACK_BEAUTY, PACK_IT, PACK_MEME, ResetMode,
};
use bopomola_engine::eval::{Lenient, sha256, sha256_hex};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_engine::script::{self, Row, Script};
use bopomola_engine::tinylm::{IsaOverride, RerankLevel, RerankThreads};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use verification::{CandidateCase, RefJob, RefRow, RefSnapshot, compare_correctness};

const DEFAULT_PACKS: u32 = PACK_ACG | PACK_IT | PACK_MEME | PACK_BEAUTY;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PredMode {
    Off,
    On,
    Model,
}

impl PredMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            "model" => Ok(Self::Model),
            _ => Err(format!("invalid --pred {s:?} (expected off|on|model)")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Model => "model",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RerankMode {
    /// After every key that leaves a job, as the host does.
    Each,
    /// Once per sentence, before committing.
    Final,
}

impl RerankMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "each" => Ok(Self::Each),
            "final" => Ok(Self::Final),
            _ => Err(format!("invalid --rerank {s:?} (expected each|final)")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Each => "each",
            Self::Final => "final",
        }
    }
}

#[derive(Clone, Copy)]
struct Work {
    layout: Layout,
    pred: PredMode,
    rerank: RerankMode,
    rerank_cache: bool,
}

impl Work {
    fn commit_key(self) -> Key {
        Key::new(if self.layout == Layout::Standard { KeyKind::Enter } else { KeyKind::Space })
    }
}

pub(crate) fn load_script(spec: &str, sentences: Option<usize>) -> Result<Script, String> {
    if spec != "builtin-synth" {
        return Script::load(Path::new(spec), sentences);
    }
    let lines = [
        "|今天天氣真好|ㄐㄧㄣ ㄊㄧㄢ ㄊㄧㄢ ㄑㄧˋ ㄓㄣ ㄏㄠˇ",
        "昨天看到的|我們下午一起去公園散步|ㄨㄛˇ ㄇㄣ˙ ㄒㄧㄚˋ ㄨˇ ㄧˋ ㄑㄧˇ ㄑㄩˋ ㄍㄨㄥ ㄩㄢˊ ㄙㄢˋ ㄅㄨˋ",
        "請問一下|這個問題要怎麼解決比較好|ㄓㄜˋ ㄍㄜ˙ ㄨㄣˋ ㄊㄧˊ ㄧㄠˋ ㄗㄣˇ ㄇㄜ˙ ㄐㄧㄝˇ ㄐㄩㄝˊ ㄅㄧˇ ㄐㄧㄠˋ ㄏㄠˇ",
        "剛才開會的時候|大家對新的設計方案沒有意見|ㄉㄚˋ ㄐㄧㄚ ㄉㄨㄟˋ ㄒㄧㄣ ㄉㄜ˙ ㄕㄜˋ ㄐㄧˋ ㄈㄤ ㄢˋ ㄇㄟˊ ㄧㄡˇ ㄧˋ ㄐㄧㄢˋ",
        "|明天早上九點記得準時出發|ㄇㄧㄥˊ ㄊㄧㄢ ㄗㄠˇ ㄕㄤˋ ㄐㄧㄡˇ ㄉㄧㄢˇ ㄐㄧˋ ㄉㄜ˙ ㄓㄨㄣˇ ㄕˊ ㄔㄨ ㄈㄚ",
        "這家餐廳|味道很不錯而且價格也合理|ㄨㄟˋ ㄉㄠˋ ㄏㄣˇ ㄅㄨˊ ㄘㄨㄛˋ ㄦˊ ㄑㄧㄝˇ ㄐㄧㄚˋ ㄍㄜˊ ㄧㄝˇ ㄏㄜˊ ㄌㄧˇ",
        "剛寫完程式|測試全部通過就可以準備發布|ㄘㄜˋ ㄕˋ ㄑㄩㄢˊ ㄅㄨˋ ㄊㄨㄥ ㄍㄨㄛˋ ㄐㄧㄡˋ ㄎㄜˇ ㄧˇ ㄓㄨㄣˇ ㄅㄟˋ ㄈㄚ ㄅㄨˋ",
        "|他在圖書館找了很久才找到資料|ㄊㄚ ㄗㄞˋ ㄊㄨˊ ㄕㄨ ㄍㄨㄢˇ ㄓㄠˇ ㄌㄜ˙ ㄏㄣˇ ㄐㄧㄡˇ ㄘㄞˊ ㄓㄠˇ ㄉㄠˋ ㄗ ㄌㄧㄠˋ",
        "最近工作很忙|週末想好好在家休息看電影|ㄓㄡ ㄇㄛˋ ㄒㄧㄤˇ ㄏㄠˇ ㄏㄠˇ ㄗㄞˋ ㄐㄧㄚ ㄒㄧㄡ ㄒㄧˊ ㄎㄢˋ ㄉㄧㄢˋ ㄧㄥˇ",
        "|這台電腦更新之後速度明顯變快很多|ㄓㄜˋ ㄊㄞˊ ㄉㄧㄢˋ ㄋㄠˇ ㄍㄥ ㄒㄧㄣ ㄓ ㄏㄡˋ ㄙㄨˋ ㄉㄨˋ ㄇㄧㄥˊ ㄒㄧㄢˇ ㄅㄧㄢˋ ㄎㄨㄞˋ ㄏㄣˇ ㄉㄨㄛ",
        "如果下雨的話|我們就改搭捷運過去會比較方便|ㄨㄛˇ ㄇㄣ˙ ㄐㄧㄡˋ ㄍㄞˇ ㄉㄚ ㄐㄧㄝˊ ㄩㄣˋ ㄍㄨㄛˋ ㄑㄩˋ ㄏㄨㄟˋ ㄅㄧˇ ㄐㄧㄠˋ ㄈㄤ ㄅㄧㄢˋ",
        "|老師提醒大家考試前記得檢查名字和座號|ㄌㄠˇ ㄕ ㄊㄧˊ ㄒㄧㄥˇ ㄉㄚˋ ㄐㄧㄚ ㄎㄠˇ ㄕˋ ㄑㄧㄢˊ ㄐㄧˋ ㄉㄜ˙ ㄐㄧㄢˇ ㄔㄚˊ ㄇㄧㄥˊ ㄗˋ ㄏㄢˋ ㄗㄨㄛˋ ㄏㄠˋ",
        "今天下午|系統突然跳出錯誤訊息讓我查了半天原因|ㄒㄧˋ ㄊㄨㄥˇ ㄊㄨˊ ㄖㄢˊ ㄊㄧㄠˋ ㄔㄨ ㄘㄨㄛˋ ㄨˋ ㄒㄩㄣˋ ㄒㄧˊ ㄖㄤˋ ㄨㄛˇ ㄔㄚˊ ㄌㄜ˙ ㄅㄢˋ ㄊㄧㄢ ㄩㄢˊ ㄧㄣ",
        "|請幫我確認一下這份文件裡的數字有沒有寫錯|ㄑㄧㄥˇ ㄅㄤ ㄨㄛˇ ㄑㄩㄝˋ ㄖㄣˋ ㄧˊ ㄒㄧㄚˋ ㄓㄜˋ ㄈㄣˋ ㄨㄣˊ ㄐㄧㄢˋ ㄌㄧˇ ㄉㄜ˙ ㄕㄨˋ ㄗˋ ㄧㄡˇ ㄇㄟˊ ㄧㄡˇ ㄒㄧㄝˇ ㄘㄨㄛˋ",
        "下週要出差|飯店和車票都已經訂好剩下行李還沒整理|ㄈㄢˋ ㄉㄧㄢˋ ㄏㄢˋ ㄔㄜ ㄆㄧㄠˋ ㄉㄡ ㄧˇ ㄐㄧㄥ ㄉㄧㄥˋ ㄏㄠˇ ㄕㄥˋ ㄒㄧㄚˋ ㄒㄧㄥˊ ㄌㄧˇ ㄏㄞˊ ㄇㄟˊ ㄓㄥˇ ㄌㄧˇ",
        "|他們在網路上討論這件事情討論了整個晚上還是沒有結論|ㄊㄚ ㄇㄣ˙ ㄗㄞˋ ㄨㄤˇ ㄌㄨˋ ㄕㄤˋ ㄊㄠˇ ㄌㄨㄣˋ ㄓㄜˋ ㄐㄧㄢˋ ㄕˋ ㄑㄧㄥˊ ㄊㄠˇ ㄌㄨㄣˋ ㄌㄜ˙ ㄓㄥˇ ㄍㄜ˙ ㄨㄢˇ ㄕㄤˋ ㄏㄞˊ ㄕˋ ㄇㄟˊ ㄧㄡˇ ㄐㄧㄝˊ ㄌㄨㄣˋ",
    ];
    Script::parse(spec, &lines.join("\n"), sentences)
}

fn live_cfg(profile: Profile, pred: bool) -> LiveConfig {
    LiveConfig {
        keys: KeyConfig { key_scheme: 1, ..KeyConfig::default() },
        punct: PunctConfig { punct_layout: 0, half_punct_mask: 0 },
        candidates: CandidateConfig {
            vertical: true,
            forward: false,
            letters: false,
            prediction: pred,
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
    }
}

fn append_output(buf: &mut Vec<u8>, tag: u8, o: &Output) {
    buf.push(tag);
    buf.push(u8::from(o.handled));
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u32).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    push_str(buf, &o.commit);
    push_str(buf, &o.preedit);
    buf.extend_from_slice(&o.cursor_utf16.to_le_bytes());
    buf.extend_from_slice(&(o.candidates.len() as u32).to_le_bytes());
    for c in &o.candidates {
        push_str(buf, c);
    }
    let sel = o.selected.map_or(u32::MAX, |s| s as u32);
    buf.extend_from_slice(&sel.to_le_bytes());
    buf.extend_from_slice(&o.columns.to_le_bytes());
    buf.extend_from_slice(&o.first.to_le_bytes());
    buf.extend_from_slice(&o.total.to_le_bytes());
    buf.extend_from_slice(&o.vertical.to_le_bytes());
}

#[derive(Default)]
struct TraceAgg {
    rerank_jobs: u64,
    scored_stretches: u64,
    forward_calls: u64,
    prefix_rows: u64,
    cached_prefix_hit_rows: u64,
    suffix_rows: u64,
    logits_rows: u64,
    emb_us: u64,
    linear_gemm_us: u64,
    logits_gemm_us: u64,
    linear_q8_read_us: u64,
    logits_q8_read_us: u64,
    linear_q8_read_bytes: u64,
    logits_q8_read_bytes: u64,
    attn_us: u64,
    layernorm_us: u64,
    gelu_us: u64,
    softmax_us: u64,
    dual_linear_calls: u64,
    dual_logits_calls: u64,
    kernels: BTreeSet<String>,
}

impl TraceAgg {
    fn absorb(&mut self, tr: &RerankTrace) {
        self.rerank_jobs += 1;
        for st in &tr.stretches {
            if st.model_ran {
                self.scored_stretches += 1;
            }
            if let Some(tl) = &st.tinylm {
                self.forward_calls += u64::from(tl.forward_calls);
                self.prefix_rows += tl.prefix_rows as u64;
                self.cached_prefix_hit_rows += tl.cached_prefix_hit_rows as u64;
                self.suffix_rows += tl.suffix_rows as u64;
                self.logits_rows += tl.logits_rows as u64;
                self.emb_us += tl.emb_us;
                self.linear_gemm_us += tl.linear_gemm_us;
                self.logits_gemm_us += tl.logits_gemm_us;
                self.linear_q8_read_us += tl.linear_q8_read_us;
                self.logits_q8_read_us += tl.logits_q8_read_us;
                self.linear_q8_read_bytes += tl.linear_q8_read_bytes;
                self.logits_q8_read_bytes += tl.logits_q8_read_bytes;
                self.attn_us += tl.attn_us;
                self.layernorm_us += tl.layernorm_us;
                self.gelu_us += tl.gelu_us;
                self.softmax_us += tl.softmax_us;
                self.dual_linear_calls += u64::from(tl.dual_linear_calls);
                self.dual_logits_calls += u64::from(tl.dual_logits_calls);
                self.kernels.insert(tl.kernel.to_string());
            }
        }
    }

    fn to_json(&self) -> JsonObj {
        let mut ks = JsonArr::new();
        for k in &self.kernels {
            ks.push_str(k);
        }
        JsonObj::new()
            .u64("rerank_jobs", self.rerank_jobs)
            .u64("scored_stretches", self.scored_stretches)
            .u64("forward_calls", self.forward_calls)
            .u64("prefix_rows", self.prefix_rows)
            .u64("cached_prefix_hit_rows", self.cached_prefix_hit_rows)
            .u64("suffix_rows", self.suffix_rows)
            .u64("logits_rows", self.logits_rows)
            .u64("emb_us", self.emb_us)
            .u64("linear_gemm_us", self.linear_gemm_us)
            .u64("logits_gemm_us", self.logits_gemm_us)
            .u64("linear_q8_read_us", self.linear_q8_read_us)
            .u64("logits_q8_read_us", self.logits_q8_read_us)
            .u64("linear_q8_read_bytes", self.linear_q8_read_bytes)
            .u64("logits_q8_read_bytes", self.logits_q8_read_bytes)
            .u64("attn_us", self.attn_us)
            .u64("layernorm_us", self.layernorm_us)
            .u64("gelu_us", self.gelu_us)
            .u64("softmax_us", self.softmax_us)
            .u64("dual_linear_calls", self.dual_linear_calls)
            .u64("dual_logits_calls", self.dual_logits_calls)
            .arr("observed_kernels", ks)
    }
}

#[derive(Default)]
struct RowCapture {
    output: Vec<u8>,
    commit: String,
    jobs: Vec<RefJob>,
}

enum Record<'a> {
    Warmup,
    Timed(&'a mut Timings, usize),
    Verify(&'a mut RowCapture, &'a mut TraceAgg),
}

impl Record<'_> {
    fn start(&self) -> Option<Instant> {
        matches!(self, Self::Timed(..)).then(Instant::now)
    }

    fn output(&mut self, tag: u8, output: &Output) {
        if let Self::Verify(row, _) = self {
            append_output(&mut row.output, tag, output);
            row.commit.push_str(&output.commit);
        }
    }

    fn key(&mut self, eng: &mut Engine, key: Key, tag: u8) -> Result<(), String> {
        let start = self.start();
        let output = eng.key(key).map_err(|e| format!("key: {e:?}"))?;
        if let (Self::Timed(timings, _), Some(start)) = (&mut *self, start) {
            timings.key_us.push(start.elapsed().as_micros() as u64);
        }
        self.output(tag, &output);
        Ok(())
    }

    fn rerank(&mut self, eng: &mut Engine, event: usize, reuse: bool) -> Result<(), String> {
        let Some(job) = eng.take_rerank_job() else { return Ok(()) };
        let start = self.start();
        let result = if reuse { job.run() } else { job.run_uncached() };
        match (&mut *self, start) {
            (Self::Timed(timings, row), Some(start)) => {
                timings.rerank_us.push(start.elapsed().as_micros() as u64);
                timings.rerank_at.push((*row, event));
            }
            (Self::Verify(row, trace), _) => {
                let job_trace = result.trace().ok_or("missing trace for verification rerank")?;
                trace.absorb(job_trace);
                row.jobs.push(RefJob::capture(event, &job, job_trace)?);
            }
            _ => {}
        }
        if let Some(output) = eng.apply_rerank(result).map_err(|e| format!("apply_rerank: {e:?}"))? {
            self.output(b'R', &output);
        }
        Ok(())
    }

    fn predict(&mut self, eng: &mut Engine, pred_mode: PredMode, event: usize) -> Result<(), String> {
        if pred_mode != PredMode::Off
            && let Some(job) = eng.take_pred_job()
        {
            let start = self.start();
            let result = job.run();
            if let (Self::Timed(timings, row), Some(start)) = (&mut *self, start) {
                timings.pred_us.push(start.elapsed().as_micros() as u64);
                timings.pred_at.push((*row, event, result.model_scored()));
            }
            if let Some(output) = eng.apply_pred_job(result).map_err(|e| format!("apply_pred: {e:?}"))? {
                self.output(b'P', &output);
            }
        }
        Ok(())
    }
}

fn compose_row(
    eng: &mut Engine,
    ctx: &str,
    keys: Vec<char>,
    work: Work,
    record: &mut Record<'_>,
) -> Result<(), String> {
    let _ = eng.reset(ResetMode::Discard);
    eng.set_left_context(ctx);
    let last = keys.len() - 1;
    for (event, key) in keys.into_iter().enumerate() {
        record.key(eng, if key == ' ' { Key::new(KeyKind::Space) } else { Key::ch(key, 0) }, b'K')?;
        if work.rerank == RerankMode::Each || event == last {
            record.rerank(eng, event, work.rerank_cache)?;
        }
        record.predict(eng, work.pred, event)?;
    }
    Ok(())
}

fn commit_row(eng: &mut Engine, row: &Row, work: Work, record: &mut Record<'_>) -> Result<(), String> {
    compose_row(eng, &row.ctx, row.keys(work.layout)?, work, record)?;
    if work.layout == Layout::Pinyin
        && matches!(record, Record::Verify(..))
        && eng.current_output().preedit != row.syls[0]
    {
        return Err("Pinyin input was not fully accepted".into());
    }
    record.key(eng, work.commit_key(), if work.layout == Layout::Standard { b'E' } else { b'S' })
}

fn candidate_cases(eng: &mut Engine, work: Work) -> Result<Vec<CandidateCase>, String> {
    const CASES: [(&str, &str); 2] = [("ㄋㄧˇ ㄏㄠˇ", "nihao"), ("ㄐㄧㄣ ㄊㄧㄢ ㄊㄧㄢ ㄑㄧˋ", "jintiantianqi")];
    let mut cases = Vec::with_capacity(CASES.len());
    for (index, (syllables, pinyin)) in CASES.into_iter().enumerate() {
        let case = index + 1;
        let keys = match work.layout {
            Layout::Pinyin => pinyin.chars().collect(),
            Layout::Flypy => script::shuangpin_keys(syllables.split_whitespace())?,
            _ => script::keys(syllables.split_whitespace())?,
        };
        compose_row(eng, "", keys, work, &mut Record::Warmup)?;
        let opened = if work.layout == Layout::Standard {
            eng.key(Key::new(KeyKind::Down)).map_err(|e| format!("candidate window: {e:?}"))?
        } else {
            eng.current_output()
        };
        if opened.selected.is_none() || opened.candidates.len() < 2 {
            return Err(format!("candidate case {case}: expected an open list with at least two candidates"));
        }
        let selected = eng.key(Key::ch('2', 0)).map_err(|e| format!("candidate selection: {e:?}"))?;
        if !selected.handled {
            return Err(format!("candidate case {case}: second candidate was not selected"));
        }
        let mut commit = selected.commit;
        if !selected.preedit.is_empty() {
            let output = eng.key(work.commit_key()).map_err(|e| format!("candidate commit: {e:?}"))?;
            commit.push_str(&output.commit);
        }
        if commit.is_empty() {
            return Err(format!("candidate case {case}: no text was committed"));
        }
        cases.push(CandidateCase::capture(&opened.candidates, &commit));
    }
    Ok(cases)
}

fn verify_replay(
    eng: &mut Engine,
    rows: &[Row],
    work: Work,
    workload: [u8; 32],
    lenient: Option<&Lenient>,
    data_root: &Path,
) -> Result<(RefSnapshot, JsonObj, TraceAgg), String> {
    #[cfg(windows)]
    let converter = if work.layout == Layout::Pinyin {
        Some(simplified::SimplifiedConverter::load_from_install_dir(data_root).map_err(|err| match err {
            simplified::LoadError::Io => "cannot read Simplified output tables in data/opencc",
            simplified::LoadError::InvalidTable => "invalid Simplified output tables in data/opencc",
        })?)
    } else {
        None
    };
    #[cfg(not(windows))]
    let _ = data_root;
    let mut trace = TraceAgg::default();
    let mut scores = Scores::new(lenient);
    let mut ref_rows = Vec::with_capacity(rows.len());
    set_debug_trace_enabled(true);
    let checked = (|| {
        for row in rows {
            let mut capture = RowCapture::default();
            commit_row(eng, row, work, &mut Record::Verify(&mut capture, &mut trace))?;
            #[cfg(windows)]
            if let Some(converter) = &converter {
                capture.commit = converter.convert(&capture.commit);
            }
            scores.observe(&capture.commit, &row.gold);
            ref_rows.push(RefRow {
                output: sha256(&capture.output),
                commit: sha256(capture.commit.as_bytes()),
                jobs: capture.jobs,
            });
        }
        Ok::<(), String>(())
    })();
    set_debug_trace_enabled(false);
    checked?;
    let cases = candidate_cases(eng, work)?;
    let snapshot = RefSnapshot { workload, rows: ref_rows, cases };
    Ok((snapshot, scores.into_json(), trace))
}

pub(crate) fn run_replay(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut dll_path: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut dataset_spec = "builtin-synth".to_string();
    let mut variants_path: Option<PathBuf> = None;
    let mut profile = Profile::Chat;
    let mut packs_name = "default".to_string();
    let mut backend = BackendKind::Plain;
    let mut isa = IsaOverride::Auto;
    let mut threads = RerankThreads::Single;
    let mut asset_mode = AssetMode::SpeedFirst;
    let mut pred_mode = PredMode::Off;
    let mut affinity = AffinitySpec::Auto;
    let mut warmup = 1usize;
    let mut runs = 3usize;
    let mut ref_ll_path: Option<PathBuf> = None;
    let mut dump_ll_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut sentences = None;
    let mut rerank = RerankMode::Each;
    let mut rerank_cache = true;
    let mut stepped = false;
    let mut shuangpin = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--data" => data_root = PathBuf::from(val()?),
            "--dll" => dll_path = Some(PathBuf::from(val()?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val()?)),
            "--dataset" => dataset_spec = val()?,
            "--shuangpin" => shuangpin = true,
            "--sentences" => sentences = parse_sentences(&val()?)?,
            "--rerank" => rerank = RerankMode::parse(&val()?)?,
            "--no-rerank-cache" => rerank_cache = false,
            "--stepped" => stepped = true,
            "--variants" => variants_path = Some(PathBuf::from(val()?)),
            "--profile" => {
                profile = match val()?.as_str() {
                    "chat" => Profile::Chat,
                    "formal" => Profile::Formal,
                    other => return Err(format!("invalid --profile {other:?}")),
                };
            }
            "--packs" => packs_name = val()?,
            "--backend" => backend = BackendKind::parse(&val()?)?,
            "--isa" => isa = parse_isa(&val()?)?,
            "--threads" => threads = parse_threads(&val()?)?,
            "--asset-mode" => asset_mode = parse_asset_mode(&val()?)?,
            "--pred" => pred_mode = PredMode::parse(&val()?)?,
            "--affinity" => affinity = AffinitySpec::parse(&val()?)?,
            "--warmup" => warmup = val()?.parse().map_err(|_| "bad --warmup".to_string())?,
            "--runs" => runs = val()?.parse().map_err(|_| "bad --runs".to_string())?,
            "--ref-ll" => ref_ll_path = Some(PathBuf::from(val()?)),
            "--dump-ll" => dump_ll_path = Some(PathBuf::from(val()?)),
            "--out" => out_path = Some(PathBuf::from(val()?)),
            other => return Err(format!("unknown replay option: {other}")),
        }
    }

    if runs == 0 && dump_ll_path.is_none() {
        return Err("--runs must be >= 1 (unless --dump-ll is set for verify-only reference generation)".into());
    }
    if stepped && out_path.is_none() {
        return Err("--stepped needs --out".into());
    }
    let dll_path = dll_path.unwrap_or_else(|| default_dll_path(&data_root));
    let packs_mask = match packs_name.as_str() {
        "default" => DEFAULT_PACKS,
        "all" => PACK_ALL,
        "none" => 0,
        other => return Err(format!("invalid --packs {other:?} (expected default|all|none)")),
    };

    let script = load_script(&dataset_spec, sentences)?;
    let script = if shuangpin { script.into_shuangpin()? } else { script };
    let (layout_name, output_script) = match script.layout {
        Layout::Flypy => ("shuangpin", "zh-Hant"),
        Layout::Standard => ("zhuyin", "zh-Hant"),
        #[cfg(windows)]
        Layout::Pinyin => ("pinyin", "zh-Hans"),
        #[cfg(not(windows))]
        Layout::Pinyin => return Err("Simplified Pinyin replay requires the Windows host converter".into()),
        Layout::Eten => return Err("unsupported benchmark layout".into()),
    };
    let work = Work { layout: script.layout, pred: pred_mode, rerank, rerank_cache };
    let rows = &script.rows;
    let onednn_max_isa = backend.onednn_max_isa()?;
    let host = HostInfo::detect();
    let applied_aff = configure_process(&host, affinity, threads_count(threads))?;

    let t_load = Instant::now();
    let request = backend.to_request(&dll_path, cache_dir.as_deref());
    let assets = Assets::load_with_bench_options(&data_root, asset_mode, request, isa, threads)
        .map_err(|e| format!("Assets load failed for {}/{}: {e}", backend.as_str(), isa.as_str()))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    if assets.rerank_threads() != Some(threads) {
        return Err("requested rerank thread count is unavailable".into());
    }
    let mem_after_load = sample_mem();

    let live = live_cfg(profile, pred_mode != PredMode::Off);
    let build = BuildConfig::new(script.layout, packs_mask);
    let new_engine = || {
        let mut eng =
            Engine::from_assets(&assets, &build, &live).map_err(|e| format!("Engine::from_assets failed: {e:?}"))?;
        eng.set_learning(false);
        eng.set_learning_read(false);
        eng.set_pred_model(pred_mode == PredMode::Model);
        Ok::<_, String>(eng)
    };
    let mut eng = new_engine()?;
    let engine_ready_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let mem_engine_ready = sample_mem();

    set_debug_trace_enabled(false);
    for _ in 0..warmup {
        for row in rows {
            commit_row(&mut eng, row, work, &mut Record::Warmup)?;
        }
    }

    let passes = if runs == 0 {
        Vec::new()
    } else {
        measure_passes(runs, stepped, |pass| {
            rows.iter()
                .enumerate()
                .try_for_each(|(index, row)| commit_row(&mut eng, row, work, &mut Record::Timed(&mut *pass, index)))
        })?
    };
    let memory = Memory::sample(mem_after_load, || eng.trim_memory())?;
    drop(eng);
    wait_for_turn(stepped)?;

    let (variants, variants_sha) = if let Some(path) = variants_path {
        let text = fs::read_to_string(&path).map_err(|e| format!("read variants {}: {e}", path.display()))?;
        let table = Lenient::parse(&text).map_err(|e| format!("invalid variants {}: {e}", path.display()))?;
        (Some(table), Some(sha256_hex(text.as_bytes())))
    } else {
        (None, None)
    };
    let profile_name = if profile == Profile::Chat { "chat" } else { "formal" };
    let workload = sha256(
        format!("{}|{profile_name}|{packs_mask}|{}|{}", script.sha256, pred_mode.as_str(), rerank.as_str()).as_bytes(),
    );
    let ref_snap = ref_ll_path.as_deref().map(|path| RefSnapshot::read(path, workload)).transpose()?;
    let mut eng = new_engine()?;
    let (snap, accuracy, trace) = verify_replay(&mut eng, rows, work, workload, variants.as_ref(), &data_root)?;
    if let Some(pass) = passes.first()
        && !snap.rerank_positions().eq(pass.rerank_at.iter().copied())
    {
        return Err("verification and measured passes ran different reranking jobs".into());
    }
    if let Some(dump_p) = &dump_ll_path {
        snap.write(dump_p)?;
    }
    let correctness = compare_correctness(&snap, ref_snap.as_ref());

    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let artifacts = JsonObj::new()
        .str("build_sha256", &script::bench_file_sha256(&exe)?)
        .str("data_sha256", &script::bench_data_sha256(&data_root)?)
        .str("dataset_name", &script.name)
        .str("dataset_sha256", &script.dataset_sha256)
        .usize("dataset_rows", script.dataset_rows)
        .str("script_sha256", &script.sha256)
        .usize("script_rows", rows.len())
        .opt_str("variants_sha256", variants_sha.as_deref())
        .str("tinylm_sha256", &script::bench_file_sha256(&data_root.join("data/lm/tinylm.sjtl"))?)
        .str("bigram_sha256", &script::bench_file_sha256(&data_root.join("data/lm/bigram.sjlm"))?)
        .opt_str("lexicon_sha256", file_sha256_opt(&data_root.join("data/lexicon/lexicon-core.sjlx")).as_deref())
        .opt_str("dnnl_sha256", backend.dll_sha256(&dll_path)?.as_deref());

    let config = JsonObj::new()
        .str("layout", layout_name)
        .str("script", output_script)
        .str("learning", "off")
        .str("backend", backend.as_str())
        .str("requested_isa", isa.as_str())
        .str("active_isa", assets.active_isa_name())
        .opt_str("onednn_max_isa", onednn_max_isa.as_deref())
        .usize("threads", threads_count(threads))
        .str("asset_mode", asset_mode_str(asset_mode))
        .str("profile", profile_name)
        .str("packs", &packs_name)
        .str("pred", pred_mode.as_str())
        .str("rerank_mode", rerank.as_str())
        .bool("rerank_cache", rerank_cache)
        .bool("interleaved", stepped)
        .obj("affinity", applied_aff.to_json())
        .usize("warmup_runs", warmup)
        .usize("measured_runs", runs);

    let doc = JsonObj::new()
        .u64("schema_version", 3)
        .str("kind", "replay")
        .str("measurement", "untraced-engine")
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .obj("config", config)
        .obj(
            "metrics",
            metrics_json(load_ms, &passes, &memory)
                .f64("engine_ready_ms", engine_ready_ms)
                .obj("mem_engine_ready", mem_engine_ready.to_json()),
        )
        .obj("diagnostics", JsonObj::new().obj("rerank_trace", trace.to_json()))
        .obj("accuracy", accuracy)
        .obj("correctness", correctness)
        .finish();

    write_json_output(out_path.as_deref(), &doc)
}
