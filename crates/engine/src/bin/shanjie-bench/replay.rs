use crate::cpu::{configure_process, sample_mem, AffinitySpec, HostInfo};
use crate::json::{JsonArr, JsonObj};
use crate::{
    asset_mode_str, cv_pct, default_data_root, default_dll_path, file_sha256_opt, median_f64, parse_asset_mode,
    parse_isa, parse_threads, percentile_f64, percentile_u64, threads_count, write_json_output, BackendKind,
    SCHEMA_VERSION,
};
use bopomola_engine::api::{
    set_debug_trace_enabled, Assets, BuildConfig, CandidateConfig, EnglishConfig, KeyConfig, LiveConfig, PunctConfig,
    RerankTrace, ToleranceConfig,
};
use bopomola_engine::engine::{
    AssetMode, Engine, Key, KeyKind, Layout, Output, ResetMode, PACK_ACG, PACK_ALL, PACK_BEAUTY, PACK_IT, PACK_MEME,
};
use bopomola_engine::eval::{sha256, sha256_hex};
use bopomola_engine::flypy::ShuangpinScheme;
use bopomola_engine::lm::Profile;
use bopomola_engine::tinylm::{IsaOverride, RerankLevel, RerankThreads};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_PACKS: u32 = PACK_ACG | PACK_IT | PACK_MEME | PACK_BEAUTY;
const REF_MAGIC: &[u8; 8] = b"SJBR0001";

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
    syls: Vec<String>,
}

fn builtin_synth_rows() -> Vec<Row> {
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

fn parse_rows(text: &str) -> Vec<Row> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() == 3 {
            let syls: Vec<String> = parts[2].split_whitespace().map(String::from).collect();
            if !syls.is_empty() {
                out.push(Row { ctx: parts[0].to_string(), syls });
            }
        }
    }
    out
}

fn load_dataset(spec: &str) -> Result<(String, String, Vec<Row>), String> {
    if spec == "builtin-synth" {
        let rows = builtin_synth_rows();
        let mut canon = String::new();
        for r in &rows {
            canon.push_str(&r.ctx);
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
    let rows = parse_rows(&text);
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

struct RefStretch {
    pick: u32,
    ll: Vec<f64>,
}

struct RefRow {
    commit_sha: [u8; 32],
    stretches: Vec<RefStretch>,
}

struct RefSnapshot {
    output_sha: [u8; 32],
    commits_sha: [u8; 32],
    rows: Vec<RefRow>,
}

impl RefSnapshot {
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(REF_MAGIC);
        b.extend_from_slice(&(self.rows.len() as u32).to_le_bytes());
        b.extend_from_slice(&self.output_sha);
        b.extend_from_slice(&self.commits_sha);
        for row in &self.rows {
            b.extend_from_slice(&row.commit_sha);
            b.extend_from_slice(&(row.stretches.len() as u32).to_le_bytes());
            for st in &row.stretches {
                b.extend_from_slice(&st.pick.to_le_bytes());
                b.extend_from_slice(&(st.ll.len() as u32).to_le_bytes());
                for &v in &st.ll {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        b
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 4 + 64 || &bytes[..8] != REF_MAGIC {
            return Err("invalid ref-ll file header".into());
        }
        let mut at = 8usize;
        let take_u32 = |at: &mut usize| -> Result<u32, String> {
            let s = bytes.get(*at..*at + 4).ok_or("truncated ref-ll")?;
            *at += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()))
        };
        let take_32 = |at: &mut usize| -> Result<[u8; 32], String> {
            let s = bytes.get(*at..*at + 32).ok_or("truncated ref-ll")?;
            *at += 32;
            Ok(s.try_into().unwrap())
        };
        let n_rows = take_u32(&mut at)? as usize;
        let output_sha = take_32(&mut at)?;
        let commits_sha = take_32(&mut at)?;
        let mut rows = Vec::with_capacity(n_rows);
        for _ in 0..n_rows {
            let commit_sha = take_32(&mut at)?;
            let n_st = take_u32(&mut at)? as usize;
            let mut stretches = Vec::with_capacity(n_st);
            for _ in 0..n_st {
                let pick = take_u32(&mut at)?;
                let n_ll = take_u32(&mut at)? as usize;
                let mut ll = Vec::with_capacity(n_ll);
                for _ in 0..n_ll {
                    let s = bytes.get(at..at + 8).ok_or("truncated ref-ll")?;
                    at += 8;
                    ll.push(f64::from_le_bytes(s.try_into().unwrap()));
                }
                stretches.push(RefStretch { pick, ll });
            }
            rows.push(RefRow { commit_sha, stretches });
        }
        Ok(Self { output_sha, commits_sha, rows })
    }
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

struct RoundResult {
    wall_ms: f64,
    key_us: Vec<u64>,
    rerank_us: Vec<u64>,
    pred_us: Vec<u64>,
    pred_model_scored: u64,
    trace: TraceAgg,
    snapshot: RefSnapshot,
}

fn run_one_round(
    eng: &mut Engine,
    rows: &[Row],
    pred_mode: PredMode,
    capture_ref: bool,
) -> Result<RoundResult, String> {
    let layout = Layout::Standard;
    let mut key_us = Vec::new();
    let mut rerank_us = Vec::new();
    let mut pred_us = Vec::new();
    let mut pred_model_scored = 0u64;
    let mut trace_agg = TraceAgg::default();
    let mut out_buf = Vec::new();
    let mut commits_buf = Vec::new();
    let mut ref_rows = Vec::with_capacity(if capture_ref { rows.len() } else { 0 });

    let t_round = Instant::now();
    for row in rows {
        let _ = eng.reset(ResetMode::Discard);
        eng.set_left_context(&row.ctx);
        let mut commit = String::new();
        let mut last_trace: Option<RerankTrace> = None;

        let mut step_key = |eng: &mut Engine, key: Key| -> Result<(), String> {
            let tk = Instant::now();
            let o = eng.key(key).map_err(|e| format!("key: {e:?}"))?;
            key_us.push(tk.elapsed().as_micros() as u64);
            if capture_ref {
                append_output(&mut out_buf, b'K', &o);
            }
            commit.push_str(&o.commit);
            if pred_mode == PredMode::Model {
                if let Some(job) = eng.take_rerank_job() {
                    let tr0 = Instant::now();
                    let res = job.run();
                    rerank_us.push(tr0.elapsed().as_micros() as u64);
                    if let Some(tr) = res.trace() {
                        trace_agg.absorb(tr);
                        last_trace = Some(tr.clone());
                    }
                    if let Some(ro) = eng.apply_rerank(res).map_err(|e| format!("apply_rerank: {e:?}"))? {
                        if capture_ref {
                            append_output(&mut out_buf, b'R', &ro);
                        }
                        commit.push_str(&ro.commit);
                    }
                }
            }
            if pred_mode != PredMode::Off {
                if let Some(pjob) = eng.take_pred_job() {
                    let tp = Instant::now();
                    let pres = pjob.run();
                    pred_us.push(tp.elapsed().as_micros() as u64);
                    if pres.model_scored() {
                        pred_model_scored += 1;
                    }
                    if let Some(po) = eng.apply_pred_job(pres).map_err(|e| format!("apply_pred: {e:?}"))? {
                        if capture_ref {
                            append_output(&mut out_buf, b'P', &po);
                        }
                        commit.push_str(&po.commit);
                    }
                }
            }
            Ok(())
        };

        for syl in &row.syls {
            for c in syl.chars() {
                let key = match layout.key_of_tone(c) {
                    Some(tk) if "ˊˇˋ˙".contains(c) => Key::ch(tk, 0),
                    _ => Key::ch(layout.key_of_symbol(c).ok_or("unmapped symbol")?, 0),
                };
                step_key(eng, key)?;
            }
            if !syl.chars().any(|c| "ˊˇˋ˙".contains(c)) {
                step_key(eng, Key::new(KeyKind::Space))?;
            }
        }

        if let Some(job) = eng.take_rerank_job() {
            let tr0 = Instant::now();
            let res = job.run();
            rerank_us.push(tr0.elapsed().as_micros() as u64);
            if let Some(tr) = res.trace() {
                trace_agg.absorb(tr);
                last_trace = Some(tr.clone());
            }
            if let Some(ro) = eng.apply_rerank(res).map_err(|e| format!("apply_rerank: {e:?}"))? {
                if capture_ref {
                    append_output(&mut out_buf, b'R', &ro);
                }
                commit.push_str(&ro.commit);
            }
        }
        if pred_mode != PredMode::Off {
            if let Some(pjob) = eng.take_pred_job() {
                let tp = Instant::now();
                let pres = pjob.run();
                pred_us.push(tp.elapsed().as_micros() as u64);
                if pres.model_scored() {
                    pred_model_scored += 1;
                }
                if let Some(po) = eng.apply_pred_job(pres).map_err(|e| format!("apply_pred: {e:?}"))? {
                    if capture_ref {
                        append_output(&mut out_buf, b'P', &po);
                    }
                    commit.push_str(&po.commit);
                }
            }
        }

        let tk = Instant::now();
        let enter = eng.key(Key::new(KeyKind::Enter)).map_err(|e| format!("enter: {e:?}"))?;
        key_us.push(tk.elapsed().as_micros() as u64);
        if capture_ref {
            append_output(&mut out_buf, b'E', &enter);
        }
        commit.push_str(&enter.commit);

        if capture_ref {
            let csha = sha256(commit.as_bytes());
            commits_buf.extend_from_slice(&csha);
            let stretches = last_trace.map_or_else(Vec::new, |tr| {
                tr.stretches
                    .into_iter()
                    .map(|st| RefStretch { pick: st.pick as u32, ll: st.ll.unwrap_or_default() })
                    .collect()
            });
            ref_rows.push(RefRow { commit_sha: csha, stretches });
        }
    }

    let wall_ms = t_round.elapsed().as_secs_f64() * 1e3;
    let snapshot = RefSnapshot { output_sha: sha256(&out_buf), commits_sha: sha256(&commits_buf), rows: ref_rows };
    Ok(RoundResult { wall_ms, key_us, rerank_us, pred_us, pred_model_scored, trace: trace_agg, snapshot })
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

fn hex32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn compare_correctness(cur: &RefSnapshot, ref_snap: Option<&RefSnapshot>) -> JsonObj {
    let mut nan_count = 0u64;
    for r in &cur.rows {
        for st in &r.stretches {
            for &v in &st.ll {
                if !v.is_finite() {
                    nan_count += 1;
                }
            }
        }
    }
    let Some(base) = ref_snap else {
        let status = if nan_count == 0 { "reference" } else { "fail" };
        return JsonObj::new()
            .str("status", status)
            .u64("nan_count", nan_count)
            .str("output_sha256", &hex32(&cur.output_sha))
            .str("commits_sha256", &hex32(&cur.commits_sha));
    };

    let mut diffs = Vec::new();
    let mut pick_diffs = 0u64;
    let mut commit_diffs = 0u64;
    let mut shape_mismatches = 0u64;
    if cur.rows.len() != base.rows.len() {
        shape_mismatches += 1;
    }
    for (r, b) in cur.rows.iter().zip(&base.rows) {
        if r.commit_sha != b.commit_sha {
            commit_diffs += 1;
        }
        if r.stretches.len() != b.stretches.len() {
            shape_mismatches += 1;
        }
        for (st, bst) in r.stretches.iter().zip(&b.stretches) {
            if st.pick != bst.pick {
                pick_diffs += 1;
            }
            if st.ll.len() != bst.ll.len() {
                shape_mismatches += 1;
            }
            for (&x, &y) in st.ll.iter().zip(&bst.ll) {
                if x.is_finite() && y.is_finite() {
                    diffs.push((x - y).abs());
                } else {
                    nan_count += 1;
                }
            }
        }
    }
    diffs.sort_by(|a, b| a.total_cmp(b));
    let p99 = percentile_f64(&diffs, 0.99);
    let max_d = diffs.last().copied().unwrap_or(0.0);
    let output_exact = cur.output_sha == base.output_sha;
    let status = if nan_count > 0 || shape_mismatches > 0 || pick_diffs > 0 || commit_diffs > 0 || !output_exact {
        "fail"
    } else if max_d > 1e-4 {
        "review"
    } else {
        "pass"
    };

    JsonObj::new()
        .str("status", status)
        .bool("output_exact", output_exact)
        .u64("nan_count", nan_count)
        .u64("shape_mismatches", shape_mismatches)
        .u64("pick_diffs", pick_diffs)
        .u64("commit_diffs", commit_diffs)
        .usize("compared_lls", diffs.len())
        .f64_sci("p99_abs_ll_diff", p99)
        .f64_sci("max_abs_ll_diff", max_d)
        .str("output_sha256", &hex32(&cur.output_sha))
        .str("commits_sha256", &hex32(&cur.commits_sha))
}

pub(crate) fn run_replay(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut dll_path: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut dataset_spec = "builtin-synth".to_string();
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
        let _ = run_one_round(&mut eng, &rows, pred_mode, false)?;
    }

    set_debug_trace_enabled(true);
    let mut round_p50_ms = Vec::with_capacity(runs);
    let mut round_p95_ms = Vec::with_capacity(runs);
    let mut round_wall_ms = Vec::with_capacity(runs);
    let mut all_key_us = Vec::new();
    let mut all_rerank_us = Vec::new();
    let mut all_pred_us = Vec::new();
    let mut last_trace = TraceAgg::default();
    let mut first_snap: Option<RefSnapshot> = None;
    let mut total_pred_scored = 0u64;

    for r in 0..runs {
        let res = run_one_round(&mut eng, &rows, pred_mode, r == 0)?;
        let mut r_sorted = res.rerank_us.clone();
        r_sorted.sort_unstable();
        round_p50_ms.push(percentile_u64(&r_sorted, 0.50) as f64 / 1000.0);
        round_p95_ms.push(percentile_u64(&r_sorted, 0.95) as f64 / 1000.0);
        round_wall_ms.push(res.wall_ms);
        all_key_us.extend_from_slice(&res.key_us);
        all_rerank_us.extend_from_slice(&res.rerank_us);
        all_pred_us.extend_from_slice(&res.pred_us);
        total_pred_scored += res.pred_model_scored;
        if r == 0 {
            first_snap = Some(res.snapshot);
        }
        last_trace = res.trace;
    }
    set_debug_trace_enabled(false);

    let mem_peak = sample_mem();
    eng.trim_memory();
    let mem_after_trim = sample_mem();

    let snap = first_snap.expect("runs >= 1");
    if let Some(dump_p) = &dump_ll_path {
        if let Some(parent) = dump_p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
        }
        fs::write(dump_p, snap.encode()).map_err(|e| format!("write {}: {e}", dump_p.display()))?;
    }
    let ref_snap = match &ref_ll_path {
        Some(p) => {
            let bytes = fs::read(p).map_err(|e| format!("read ref-ll {}: {e}", p.display()))?;
            Some(RefSnapshot::decode(&bytes)?)
        }
        None => None,
    };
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
        .str("profile", if profile == Profile::Chat { "chat" } else { "formal" })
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
        .obj("trace_last_round", last_trace.to_json())
        .obj("mem_after_load", mem_after_load.to_json())
        .obj("mem_peak", mem_peak.to_json())
        .obj("mem_after_trim", mem_after_trim.to_json());

    let doc = JsonObj::new()
        .u64("schema_version", SCHEMA_VERSION)
        .str("kind", "replay")
        .obj("host", host.to_json())
        .obj("artifacts", artifacts)
        .obj("config", config)
        .obj("metrics", metrics)
        .obj("correctness", correctness)
        .finish();

    write_json_output(out_path.as_deref(), &doc)
}
