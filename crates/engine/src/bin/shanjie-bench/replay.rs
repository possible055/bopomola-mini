mod verification;

use crate::cpu::{AffinitySpec, HostInfo, configure_process, sample_mem};
use crate::json::{JsonArr, JsonObj};
use crate::{
    BackendKind, asset_mode_str, cv_pct, default_data_root, default_dll_path, file_sha256_opt, median_f64,
    parse_asset_mode, parse_isa, parse_threads, percentile_u64, threads_count, write_json_output,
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
use bopomola_engine::tinylm::{IsaOverride, RerankLevel, RerankThreads};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use verification::{Accuracy, CandidateCase, RefJob, RefRow, RefSnapshot, compare_correctness};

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

#[derive(Clone)]
struct Row {
    ctx: String,
    gold: String,
    syls: Vec<String>,
}

fn builtin_synth_rows() -> Result<Vec<Row>, String> {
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
    parse_rows(&lines.join("\n"))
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

fn load_dataset(spec: &str) -> Result<(String, String, Vec<Row>), String> {
    if spec == "builtin-synth" {
        let rows = builtin_synth_rows()?;
        let mut canon = String::new();
        for r in &rows {
            canon.push_str(&r.ctx);
            canon.push('|');
            canon.push_str(&r.gold);
            canon.push('|');
            canon.push_str(&r.syls.join(" "));
            canon.push('\n');
        }
        return Ok(("builtin-synth".to_string(), sha256_hex(canon.as_bytes()), rows));
    }
    let path = Path::new(spec);
    let raw = fs::read(path).map_err(|e| format!("read dataset {}: {e}", path.display()))?;
    let hash = sha256_hex(&raw);
    let text = String::from_utf8(raw).map_err(|_| format!("dataset {} is not UTF-8", path.display()))?;
    let rows = parse_rows(&text).map_err(|e| format!("dataset {}: {e}", path.display()))?;
    if rows.is_empty() {
        return Err(format!("dataset {} has no valid rows", path.display()));
    }
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("dataset").to_string();
    Ok((name, hash, rows))
}

fn live_cfg(profile: Profile, pred: bool) -> LiveConfig {
    LiveConfig {
        keys: KeyConfig { key_scheme: 1, space_behavior: 0, ctrl_punct: false },
        punct: PunctConfig { punct_layout: 0, half_punct_mask: 0 },
        candidates: CandidateConfig { vertical: true, forward: false, prediction: pred, abbreviation: false },
        english: EnglishConfig {
            enabled: true,
            reversal_guard: true,
            key_order: true,
            overwrite: false,
            raw_preedit: false,
        },
        tolerance: ToleranceConfig { fuzzy: 0, tone3_sandhi: true },
        shuangpin: ShuangpinScheme::builtin_microsoft(),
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
struct Timings {
    key_us: Vec<u64>,
    rerank_us: Vec<u64>,
    pred_us: Vec<u64>,
    pred_model_scored: u64,
}

#[derive(Default)]
struct RowCapture {
    output: Vec<u8>,
    commit: String,
    jobs: Vec<RefJob>,
}

enum Record<'a> {
    Warmup,
    Timed(&'a mut Timings),
    Verify(&'a mut RowCapture, &'a mut TraceAgg),
}

impl Record<'_> {
    fn start(&self) -> Option<Instant> {
        matches!(self, Self::Timed(_)).then(Instant::now)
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
        if let (Self::Timed(timings), Some(start)) = (&mut *self, start) {
            timings.key_us.push(start.elapsed().as_micros() as u64);
        }
        self.output(tag, &output);
        Ok(())
    }

    fn rerank(&mut self, eng: &mut Engine, event: usize) -> Result<(), String> {
        let Some(job) = eng.take_rerank_job() else { return Ok(()) };
        let start = self.start();
        let result = job.run();
        match (&mut *self, start) {
            (Self::Timed(timings), Some(start)) => timings.rerank_us.push(start.elapsed().as_micros() as u64),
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

    fn predict(&mut self, eng: &mut Engine, pred_mode: PredMode) -> Result<(), String> {
        if pred_mode != PredMode::Off
            && let Some(job) = eng.take_pred_job()
        {
            let start = self.start();
            let result = job.run();
            if let (Self::Timed(timings), Some(start)) = (&mut *self, start) {
                timings.pred_us.push(start.elapsed().as_micros() as u64);
                timings.pred_model_scored += u64::from(result.model_scored());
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
    syls: impl IntoIterator<Item = impl AsRef<str>>,
    pred_mode: PredMode,
    record: &mut Record<'_>,
) -> Result<(), String> {
    let _ = eng.reset(ResetMode::Discard);
    eng.set_left_context(ctx);
    let layout = Layout::Standard;
    let mut event = 0;
    let mut step_key = |eng: &mut Engine, key: Key| -> Result<(), String> {
        record.key(eng, key, b'K')?;
        if pred_mode == PredMode::Model {
            record.rerank(eng, event)?;
        }
        event += 1;
        record.predict(eng, pred_mode)
    };

    for syl in syls {
        let syl = syl.as_ref();
        for c in syl.chars() {
            let key = match layout.key_of_tone(c) {
                Some(tk) if "ˊˇˋ˙".contains(c) => Key::ch(tk, 0),
                _ => Key::ch(layout.key_of_symbol(c).ok_or("unmapped symbol in dataset")?, 0),
            };
            step_key(eng, key)?;
        }
        if !syl.chars().any(|c| "ˊˇˋ˙".contains(c)) {
            step_key(eng, Key::new(KeyKind::Space))?;
        }
    }
    record.rerank(eng, event)?;
    record.predict(eng, pred_mode)
}

fn commit_row(eng: &mut Engine, row: &Row, pred_mode: PredMode, record: &mut Record<'_>) -> Result<(), String> {
    compose_row(eng, &row.ctx, &row.syls, pred_mode, record)?;
    record.key(eng, Key::new(KeyKind::Enter), b'E')
}

fn candidate_cases(eng: &mut Engine, pred_mode: PredMode) -> Result<Vec<CandidateCase>, String> {
    const CASES: [&str; 2] = ["ㄋㄧˇ ㄏㄠˇ", "ㄐㄧㄣ ㄊㄧㄢ ㄊㄧㄢ ㄑㄧˋ"];
    let mut cases = Vec::with_capacity(CASES.len());
    for (index, syllables) in CASES.into_iter().enumerate() {
        let case = index + 1;
        compose_row(eng, "", syllables.split_whitespace(), pred_mode, &mut Record::Warmup)?;
        let opened = eng.key(Key::new(KeyKind::Down)).map_err(|e| format!("candidate window: {e:?}"))?;
        if opened.selected.is_none() || opened.candidates.len() < 2 {
            return Err(format!("candidate case {case}: expected an open list with at least two candidates"));
        }
        let selected = eng.key(Key::ch('2', 0)).map_err(|e| format!("candidate selection: {e:?}"))?;
        if !selected.handled {
            return Err(format!("candidate case {case}: second candidate was not selected"));
        }
        let mut commit = selected.commit;
        if !selected.preedit.is_empty() {
            let output = eng.key(Key::new(KeyKind::Enter)).map_err(|e| format!("candidate commit: {e:?}"))?;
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
    pred_mode: PredMode,
    workload: [u8; 32],
    lenient: Option<&Lenient>,
) -> Result<(RefSnapshot, JsonObj, TraceAgg), String> {
    let mut trace = TraceAgg::default();
    let mut strict = Accuracy::default();
    let mut normalized = Accuracy::default();
    let mut ref_rows = Vec::with_capacity(rows.len());
    set_debug_trace_enabled(true);
    let checked = (|| {
        for row in rows {
            let mut capture = RowCapture::default();
            commit_row(eng, row, pred_mode, &mut Record::Verify(&mut capture, &mut trace))?;
            strict.observe(&capture.commit, &row.gold);
            if let Some(variants) = lenient {
                normalized.observe(&variants.apply(&capture.commit), &variants.apply(&row.gold));
            }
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
    let cases = candidate_cases(eng, pred_mode)?;
    let snapshot = RefSnapshot { workload, rows: ref_rows, cases };
    let mut accuracy = strict.to_json();
    if lenient.is_some() {
        accuracy = accuracy.obj("lenient", normalized.to_json());
    }
    Ok((snapshot, accuracy, trace))
}
fn summarize_us(samples: &[u64]) -> JsonObj {
    let mut s = samples.to_vec();
    s.sort_unstable();
    JsonObj::new()
        .usize("count", s.len())
        .u64("p50_us", percentile_u64(&s, 0.50))
        .u64("p95_us", percentile_u64(&s, 0.95))
        .u64("p99_us", percentile_u64(&s, 0.99))
        .u64("max_us", s.last().copied().unwrap_or(0))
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

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--data" => data_root = PathBuf::from(val()?),
            "--dll" => dll_path = Some(PathBuf::from(val()?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(val()?)),
            "--dataset" => dataset_spec = val()?,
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

    if runs == 0 {
        return Err("--runs must be >= 1".into());
    }
    let dll_path = dll_path.unwrap_or_else(|| default_dll_path(&data_root));
    let packs_mask = match packs_name.as_str() {
        "default" => DEFAULT_PACKS,
        "all" => PACK_ALL,
        "none" => 0,
        other => return Err(format!("invalid --packs {other:?} (expected default|all|none)")),
    };

    let (dataset_name, dataset_sha, rows) = load_dataset(&dataset_spec)?;
    let host = HostInfo::detect();
    let applied_aff = configure_process(&host, affinity, threads_count(threads))?;

    let t_load = Instant::now();
    let request = backend.to_request(&dll_path, cache_dir.as_deref());
    let assets = Assets::load_with_bench_options(&data_root, asset_mode, request, isa, threads)
        .map_err(|e| format!("Assets load failed: {e}"))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let mem_after_load = sample_mem();

    let live = live_cfg(profile, pred_mode != PredMode::Off);
    let mut eng = Engine::from_assets(&assets, &BuildConfig::new(Layout::Standard, packs_mask), &live)
        .map_err(|e| format!("Engine::from_assets failed: {e:?}"))?;
    eng.set_pred_model(pred_mode == PredMode::Model);

    set_debug_trace_enabled(false);
    for _ in 0..warmup {
        for row in &rows {
            commit_row(&mut eng, row, pred_mode, &mut Record::Warmup)?;
        }
    }

    let mut round_p50_ms = Vec::with_capacity(runs);
    let mut round_p95_ms = Vec::with_capacity(runs);
    let mut round_wall_ms = Vec::with_capacity(runs);
    let mut all_key_us = Vec::new();
    let mut all_rerank_us = Vec::new();
    let mut all_pred_us = Vec::new();
    let mut total_pred_scored = 0u64;

    for _ in 0..runs {
        let mut timings = Timings::default();
        let start = Instant::now();
        for row in &rows {
            commit_row(&mut eng, row, pred_mode, &mut Record::Timed(&mut timings))?;
        }
        round_wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
        timings.rerank_us.sort_unstable();
        round_p50_ms.push(percentile_u64(&timings.rerank_us, 0.50) as f64 / 1000.0);
        round_p95_ms.push(percentile_u64(&timings.rerank_us, 0.95) as f64 / 1000.0);
        all_key_us.extend_from_slice(&timings.key_us);
        all_rerank_us.extend_from_slice(&timings.rerank_us);
        all_pred_us.extend_from_slice(&timings.pred_us);
        total_pred_scored += timings.pred_model_scored;
    }

    let mem_peak = sample_mem();
    eng.trim_memory();
    let mem_after_trim = sample_mem();
    drop(eng);

    let (variants, variants_sha) = if let Some(path) = variants_path {
        let text = fs::read_to_string(&path).map_err(|e| format!("read variants {}: {e}", path.display()))?;
        let table = Lenient::parse(&text).map_err(|e| format!("invalid variants {}: {e}", path.display()))?;
        (Some(table), Some(sha256_hex(text.as_bytes())))
    } else {
        (None, None)
    };
    let profile_name = if profile == Profile::Chat { "chat" } else { "formal" };
    let workload = sha256(format!("{dataset_sha}|{profile_name}|{packs_mask}|{}", pred_mode.as_str()).as_bytes());
    let ref_snap = ref_ll_path.as_deref().map(|path| RefSnapshot::read(path, workload)).transpose()?;
    let mut eng = Engine::from_assets(&assets, &BuildConfig::new(Layout::Standard, packs_mask), &live)
        .map_err(|e| format!("verification Engine::from_assets failed: {e:?}"))?;
    eng.set_pred_model(pred_mode == PredMode::Model);
    let (snap, accuracy, trace) = verify_replay(&mut eng, &rows, pred_mode, workload, variants.as_ref())?;
    if let Some(dump_p) = &dump_ll_path {
        snap.write(dump_p)?;
    }
    let correctness = compare_correctness(&snap, ref_snap.as_ref());

    let mut p50_arr = JsonArr::new();
    for &v in &round_p50_ms {
        p50_arr.push_f64(v);
    }
    let mut p95_arr = JsonArr::new();
    for &v in &round_p95_ms {
        p95_arr.push_f64(v);
    }
    let mut wall_arr = JsonArr::new();
    for &v in &round_wall_ms {
        wall_arr.push_f64(v);
    }

    let onednn_max_isa = std::env::var("ONEDNN_MAX_CPU_ISA").ok().filter(|s| !s.is_empty());
    let artifacts = JsonObj::new()
        .str("dataset_name", &dataset_name)
        .str("dataset_sha256", &dataset_sha)
        .usize("dataset_rows", rows.len())
        .opt_str("variants_sha256", variants_sha.as_deref())
        .opt_str("tinylm_sha256", file_sha256_opt(&data_root.join("data/lm/tinylm.sjtl")).as_deref())
        .opt_str("bigram_sha256", file_sha256_opt(&data_root.join("data/lm/bigram.sjlm")).as_deref())
        .opt_str(
            "dnnl_sha256",
            (backend == BackendKind::OneDnn).then(|| file_sha256_opt(&dll_path)).flatten().as_deref(),
        );

    let config = JsonObj::new()
        .str("backend", backend.as_str())
        .str("requested_isa", isa.as_str())
        .str("active_isa", assets.active_isa_name())
        .opt_str("onednn_max_isa", onednn_max_isa.as_deref())
        .usize("threads", threads_count(threads))
        .str("asset_mode", asset_mode_str(asset_mode))
        .str("profile", profile_name)
        .str("packs", &packs_name)
        .str("pred", pred_mode.as_str())
        .obj("affinity", applied_aff.to_json())
        .usize("warmup_runs", warmup)
        .usize("measured_runs", runs);

    let metrics = JsonObj::new()
        .f64("load_ms", load_ms)
        .f64("round_wall_median_ms", median_f64(&round_wall_ms))
        .f64("rerank_p50_median_ms", median_f64(&round_p50_ms))
        .f64("rerank_p95_median_ms", median_f64(&round_p95_ms))
        .f64("rerank_p50_cv_pct", cv_pct(&round_p50_ms))
        .f64("rerank_p95_cv_pct", cv_pct(&round_p95_ms))
        .arr("round_p50_ms", p50_arr)
        .arr("round_p95_ms", p95_arr)
        .arr("round_wall_ms", wall_arr)
        .obj("rerank_latency", summarize_us(&all_rerank_us))
        .obj("key_latency", summarize_us(&all_key_us))
        .obj("pred_latency", summarize_us(&all_pred_us))
        .u64("pred_model_scored_total", total_pred_scored)
        .obj("mem_after_load", mem_after_load.to_json())
        .obj("mem_peak", mem_peak.to_json())
        .obj("mem_after_trim", mem_after_trim.to_json());

    let doc = JsonObj::new()
        .u64("schema_version", 2)
        .str("kind", "replay")
        .str("measurement", "untraced-engine")
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .obj("config", config)
        .obj("metrics", metrics)
        .obj("diagnostics", JsonObj::new().obj("rerank_trace", trace.to_json()))
        .obj("accuracy", accuracy)
        .obj("correctness", correctness)
        .finish();

    write_json_output(out_path.as_deref(), &doc)
}
