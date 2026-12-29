#!/usr/bin/env python3
"""Analyze BopoMola Mini host debug traces, measure TIP latency, and compare with shanjie-bench."""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from bench_compare import REPLAY_SCHEMA, fmt_over_100ms, method_label, paired, paired_replay, pct, refusal, run_source

DEFAULT_TIP_PROMPTS = (
    "今天天氣真好，下午一起去公園散步",
    "請問一下這個問題要怎麼解決比較好",
    "剛寫完程式，測試全部通過就可以準備發布",
    "這台電腦更新之後速度明顯變快很多",
    "如果下雨的話我們就改搭捷運過去會比較方便",
)

TIP_LABELS = ("key/d2d", "key/tsf", "poll/d2d", "poll/tsf", "recovery/d2d", "recovery/tsf", "poll/preedit")


def default_trace_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA", "")
    return Path(base) / "BopoMolaMini" / "debug"


def find_input_files(raw_args: list[str]) -> list[Path]:
    if not raw_args:
        d = default_trace_dir()
        if not d.is_dir():
            sys.exit(f"No trace files specified and default directory does not exist: {d}")
        files = sorted(d.glob("trace-*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not files:
            sys.exit(f"No trace-*.jsonl files found in {d}")
        return [files[-1]]
    out: list[Path] = []
    for arg in raw_args:
        p = Path(arg)
        if p.is_dir():
            out.extend(sorted(p.glob("trace-*.jsonl")))
        elif any(ch in arg for ch in "*?["):
            out.extend(Path(m) for m in sorted(glob.glob(arg)))
        else:
            out.append(p)
    return out


def metrics_only(event: dict[str, Any]) -> dict[str, Any]:
    for name in ("app", "key_kind", "key_ch", "modifiers", "left_ctx", "preedit", "commit",
                 "cands_top", "top_words", "detail", "trace_file", "key", "shown_text", "picked_text", "cands"):
        event.pop(name, None)
    return event


def load_events(files: list[Path]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    bad = 0
    for fp in files:
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    events.append(json.loads(s, object_hook=metrics_only))
                except json.JSONDecodeError:
                    bad += 1
    if bad:
        print(f"[warn] skipped {bad} malformed JSONL line(s)", file=sys.stderr)
    return events


def dist_us(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "p50_us": 0, "p90_us": 0, "p95_us": 0, "p99_us": 0, "max_us": 0}
    return {
        "count": len(vals),
        "p50_us": round(pct(vals, 0.50)),
        "p90_us": round(pct(vals, 0.90)),
        "p95_us": round(pct(vals, 0.95)),
        "p99_us": round(pct(vals, 0.99)),
        "max_us": round(max(vals)),
    }


def fmt_us(us: float) -> str:
    if us >= 1_000_000:
        return f"{us / 1_000_000:.2f} s"
    if us >= 1_000:
        return f"{us / 1_000:.2f} ms"
    return f"{us:.0f} us"


def fmt_stats_us(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    return (
        f"n={len(vals)}  p50={fmt_us(pct(vals, 0.50))}  p90={fmt_us(pct(vals, 0.90))}  p95={fmt_us(pct(vals, 0.95))}  "
        f"p99={fmt_us(pct(vals, 0.99))}  max={fmt_us(max(vals))}  sum={fmt_us(sum(vals))}"
    )


def fmt_mib(b: float) -> str:
    return f"{b / (1024 * 1024):.2f} MiB"


def normalize_asset_mode(raw: Any) -> str:
    s = str(raw or "").lower()
    if s in ("speed", "speed_first"):
        return "speed"
    if s in ("memory", "memory_first"):
        return "memory"
    return s or "?"


def infer_backend_from_kernel(kernel: str) -> str:
    if kernel == "onednn":
        return "onednn"
    if kernel in ("avx2-int8", "avxvnni", "avx512vnni"):
        return "int8"
    if kernel in ("scalar", "avx2", "avx512"):
        return "plain"
    return "?"


def waited_for_rerank(key: dict[str, Any]) -> bool:
    """A commit with no pending rerank still records a microsecond or two."""
    return bool(key.get("wait_rerank_applied") or key.get("wait_rerank_timed_out")) or key.get("wait_rerank_us", 0) >= 100


def aggregate_rerank_trace(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    agg: dict[str, Any] = {
        "rerank_jobs": len(jobs),
        "scored_stretches": 0,
        "forward_calls": 0,
        "prefix_rows": 0,
        "suffix_rows": 0,
        "logits_rows": 0,
        "emb_us": 0,
        "linear_gemm_us": 0,
        "logits_gemm_us": 0,
        "linear_q8_read_us": 0,
        "logits_q8_read_us": 0,
        "linear_q8_read_bytes": 0,
        "logits_q8_read_bytes": 0,
        "attn_us": 0,
        "layernorm_us": 0,
        "gelu_us": 0,
        "softmax_us": 0,
        "dual_linear_calls": 0,
        "dual_logits_calls": 0,
    }
    kernels: set[str] = set()
    for job in jobs:
        for st in job.get("stretches", []):
            if st.get("model_ran"):
                agg["scored_stretches"] += 1
            tl = st.get("tinylm")
            if not tl:
                continue
            for key in (
                "forward_calls", "prefix_rows", "suffix_rows", "logits_rows",
                "emb_us", "linear_gemm_us", "logits_gemm_us",
                "linear_q8_read_us", "logits_q8_read_us",
                "linear_q8_read_bytes", "logits_q8_read_bytes",
                "attn_us", "layernorm_us", "gelu_us", "softmax_us",
                "dual_linear_calls", "dual_logits_calls",
            ):
                agg[key] += int(tl.get(key, 0))
            if tl.get("kernel"):
                kernels.add(str(tl["kernel"]))
    agg["observed_kernels"] = sorted(kernels)
    return agg


def summarize_host_events(
    events: list[dict[str, Any]],
    label: str = "live",
    tip_groups: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    by_ev: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in events:
        by_ev[e.get("ev", "unknown")].append(e)

    sessions = by_ev.get("session_start", [])
    session = sessions[-1] if sessions else {}

    keys = by_ev.get("key", [])
    non_commit_keys = [e for e in keys if not e.get("should_wait_rerank")]
    waits = [e for e in keys if e.get("should_wait_rerank")]
    overheads = [
        max(0, int(e.get("dur_us", 0)) - int(e.get("engine_key_us", 0)) - int(e.get("wait_rerank_us", 0)))
        for e in keys
    ]

    r_jobs = by_ev.get("rerank_job", [])
    r_drop = by_ev.get("rerank_dropped", [])
    r_kept = [e for e in r_jobs if e.get("outcome") == "done_kept"]
    r_cancelled = [e for e in r_jobs if e.get("outcome") == "cancelled"]
    r_stale = [e for e in r_jobs if e.get("outcome") == "done_stale_dropped"]
    r_kept_dur = [float(e.get("dur_us", 0)) for e in r_kept]
    r_kept_engine = [float(e.get("engine_run_us", e.get("dur_us", 0))) for e in r_kept]
    r_trace = aggregate_rerank_trace(r_kept)

    p_jobs = by_ev.get("pred_job", [])
    p_drop = by_ev.get("pred_dropped", [])
    p_kept = [e for e in p_jobs if e.get("outcome") == "done_kept"]

    polls = by_ev.get("poll", [])

    res_pairs: list[tuple[float, dict[str, Any]]] = []
    for e in events:
        ts = float(e.get("ts_us", 0))
        dur = float(e.get("dur_us", 0))
        if "res_before" in e:
            res_pairs.append((ts, e["res_before"]))
        if "res" in e:
            res_pairs.append((ts, e["res"]))
        if "res_after" in e:
            res_pairs.append((ts + dur, e["res_after"]))
    res_pairs.sort(key=lambda pair: pair[0])
    res_snaps = [r for _, r in res_pairs]

    mem: dict[str, Any] = {}
    if res_snaps:
        priv = [float(r["private_bytes"]) for r in res_snaps]
        ws = [float(r["working_set_bytes"]) for r in res_snaps]
        pws = [float(r["peak_working_set_bytes"]) for r in res_snaps]
        first, last = res_snaps[0], res_snaps[-1]
        mem = {
            "private_p50_bytes": round(pct(priv, 0.50)),
            "private_max_bytes": round(max(priv)),
            "working_set_p50_bytes": round(pct(ws, 0.50)),
            "working_set_max_bytes": round(max(ws)),
            "peak_working_set_bytes": round(max(pws)),
            "io_read_bytes_delta": max(0, int(last["io_read_bytes"]) - int(first["io_read_bytes"])),
            "page_faults_delta": max(0, int(last["page_faults"]) - int(first["page_faults"])),
        }

    observed = r_trace["observed_kernels"]
    active_isa = session.get("active_isa") or (observed[0] if observed else session.get("kernel") or "?")
    backend = session.get("backend") or infer_backend_from_kernel(str(active_isa))
    threads = session.get("threads")
    if threads is None and (r_trace["dual_linear_calls"] > 0 or r_trace["dual_logits_calls"] > 0):
        threads = 2
    profile_map = {0: "auto", 1: "chat", 2: "formal"}
    profile_mode = profile_map.get(session.get("profile_mode"), str(session.get("profile_mode", "?")))

    wait_vals = [float(e.get("wait_rerank_us", 0)) for e in waits]
    timeouts = sum(1 for e in waits if e.get("wait_rerank_timed_out"))
    commit_wait = {
        "eligible": len(waits),
        "waited": sum(1 for e in waits if waited_for_rerank(e)),
        "applied": sum(1 for e in waits if e.get("wait_rerank_applied")),
        "timeouts": timeouts,
        "timeout_rate": (timeouts / len(waits)) if waits else 0.0,
        **dist_us(wait_vals),
    }

    r_total = len(r_jobs) + len(r_drop)
    rerank_completed = {
        **dist_us(r_kept_dur),
        "engine_run_p50_us": round(pct(r_kept_engine, 0.50)) if r_kept_engine else 0,
        "engine_run_p95_us": round(pct(r_kept_engine, 0.95)) if r_kept_engine else 0,
        "over_100ms": sum(1 for v in r_kept_dur if v >= 100_000),
    }
    rerank_cancelled = {
        **dist_us([float(e.get("dur_us", 0)) for e in r_cancelled]),
        "cancel_latency": dist_us([float(e["cancel_latency_us"]) for e in r_jobs if "cancel_latency_us" in e]),
    }

    tip_summary: dict[str, Any] = {}
    if tip_groups:
        for k, vals in tip_groups.items():
            if vals:
                tip_summary[k] = dist_us([float(v) for v in vals])

    return {
        "schema_version": 1,
        "kind": "live_session" if tip_groups is not None else "live_trace",
        "label": label,
        "config": {
            "backend": backend,
            "active_isa": active_isa,
            "threads": threads if threads is not None else "?",
            "asset_mode": normalize_asset_mode(session.get("asset_mode")),
            "profile": profile_mode,
            "pred": "on" if session.get("prediction") else ("off" if "prediction" in session else "?"),
            "rerank": session.get("rerank"),
            "rerank_level": session.get("rerank_level"),
            "layout": session.get("layout"),
            "packs_mask": session.get("packs_mask"),
        },
        "metrics": {
            "key_engine": dist_us([float(e.get("engine_key_us", 0)) for e in keys]),
            "key_host": dist_us([float(e.get("dur_us", 0)) for e in non_commit_keys]),
            "key_all": dist_us([float(e.get("dur_us", 0)) for e in keys]),
            "key_overhead": dist_us([float(v) for v in overheads]),
            "commit_wait": commit_wait,
            "rerank_completed": rerank_completed,
            "rerank_cancelled": rerank_cancelled,
            "rerank_counts": {
                "scheduled": r_total,
                "dropped_in_queue": len(r_drop),
                "ran": len(r_jobs),
                "done_kept": len(r_kept),
                "cancelled": len(r_cancelled),
                "done_stale_dropped": len(r_stale),
                "kept_ratio": (len(r_kept) / r_total) if r_total else 0.0,
                "cancel_ratio": (len(r_cancelled) / len(r_jobs)) if r_jobs else 0.0,
            },
            "pred_completed": dist_us([float(e.get("dur_us", 0)) for e in p_kept]),
            "pred_index_scan": dist_us([float(e.get("index_scan_us", 0)) for e in p_kept]),
            "pred_counts": {
                "scheduled": len(p_jobs) + len(p_drop),
                "dropped_in_queue": len(p_drop),
                "ran": len(p_jobs),
                "done_kept": len(p_kept),
            },
            "poll": {
                **dist_us([float(e.get("dur_us", 0)) for e in polls]),
                "results": dict(collections.Counter(e.get("result", "?") for e in polls)),
            },
            "memory": mem,
            "tip_live": tip_summary,
        },
        "diagnostics": {
            "rerank_trace": r_trace,
        },
    }


def print_report(files: list[Path], events: list[dict[str, Any]], top_n: int) -> None:
    if not events:
        print("No events in trace.")
        return

    by_ev: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in events:
        by_ev[e.get("ev", "unknown")].append(e)

    ts_list = [e["ts_us"] for e in events if isinstance(e.get("ts_us"), (int, float))]
    span_us = (max(ts_list) - min(ts_list)) if len(ts_list) >= 2 else 0

    print("=== BopoMola Mini Debug Trace Report ===")
    print(f"Files: {', '.join(str(f) for f in files)}")
    print(f"Events: {len(events)}  Timeline span: {fmt_us(span_us)}")

    for s in by_ev.get("session_start", []):
        be = s.get("backend", "?")
        isa = s.get("active_isa", s.get("kernel", "?"))
        th = s.get("threads", "?")
        print(
            f"Session: pid={s.get('pid')}  mode={s.get('asset_mode')}  backend={be}/{isa}  threads={th}T  "
            f"layout={s.get('layout')}  pred={s.get('prediction')}  rerank={s.get('rerank')} "
            f"(lvl={s.get('rerank_level')})  profile_mode={s.get('profile_mode')}"
        )

    dropped_max = max((e.get("dropped_events", 0) for e in events), default=0)
    if dropped_max:
        print(f"[warn] dropped trace events due to full channel: {dropped_max}")

    ev_counts = ", ".join(f"{k}={len(v)}" for k, v in sorted(by_ev.items()))
    print(f"Event counts: {ev_counts}")

    keys = by_ev.get("key", [])
    print("\n--- 1. Foreground Keystrokes ---")
    if keys:
        non_commit = [e for e in keys if not e.get("should_wait_rerank")]
        overheads = [
            max(0, int(e.get("dur_us", 0)) - int(e.get("engine_key_us", 0)) - int(e.get("wait_rerank_us", 0)))
            for e in keys
        ]
        print(f"  total (all):   {fmt_stats_us([e['dur_us'] for e in keys])}")
        if non_commit:
            print(f"  non_commit:    {fmt_stats_us([e['dur_us'] for e in non_commit])}")
        print(f"  engine_key:    {fmt_stats_us([e['engine_key_us'] for e in keys])}")
        print(f"  host_overhead: {fmt_stats_us(overheads)}")
        print(f"  lock_wait:     {fmt_stats_us([e['lock_wait_us'] for e in keys])}")
        print(f"  finalize:      {fmt_stats_us([e['finalize_us'] for e in keys])}")
        print(f"  cpu_us:        {fmt_stats_us([e['cpu_us'] for e in keys])}")
        if any("io_read_bytes_delta" in e for e in keys):
            io_sum = sum(e.get("io_read_bytes_delta", 0) for e in keys)
            print(f"  io_read (legacy): {fmt_mib(io_sum)}")

        waits = [e for e in keys if e.get("should_wait_rerank")]
        print("\n--- 2. Commit Wait for Rerank (100 ms budget) ---")
        if waits:
            waited = [e for e in waits if waited_for_rerank(e)]
            timeouts = sum(1 for e in waits if e.get("wait_rerank_timed_out"))
            applied = sum(1 for e in waits if e.get("wait_rerank_applied"))
            print(f"  eligible_commits={len(waits)}  actually_waited={len(waited)}  applied={applied}")
            print(f"  timeouts(>=100ms)={timeouts} ({timeouts * 100.0 / len(waits):.1f}%)")
            print(f"  wait_us (all):     {fmt_stats_us([e['wait_rerank_us'] for e in waits])}")
            if waited:
                print(f"  wait_us (waited):  {fmt_stats_us([e['wait_rerank_us'] for e in waited])}")
        else:
            print("  (none)")
    else:
        print("  (no key events)")

    r_jobs = by_ev.get("rerank_job", [])
    r_drop = by_ev.get("rerank_dropped", [])
    print("\n--- 3. Semantic Rerank Jobs ---")
    if r_jobs or r_drop:
        outcomes = collections.Counter(e.get("outcome", "?") for e in r_jobs)
        drop_reasons = collections.Counter(e.get("reason", "?") for e in r_drop)
        total_scheduled = len(r_jobs) + len(r_drop)
        r_kept = [e for e in r_jobs if e.get("outcome") == "done_kept"]
        r_cancelled = [e for e in r_jobs if e.get("outcome") == "cancelled"]
        print(
            f"  scheduled={total_scheduled}  dropped_in_queue={len(r_drop)} {dict(drop_reasons)}  "
            f"ran={len(r_jobs)} {dict(outcomes)}  kept_ratio={len(r_kept) * 100.0 / max(1, total_scheduled):.1f}%"
        )
        if r_kept:
            kept_durs = [e["dur_us"] for e in r_kept]
            over_100 = sum(1 for v in kept_durs if v >= 100_000)
            print(f"  completed(kept):  {fmt_stats_us(kept_durs)}  (>=100ms: {fmt_over_100ms(over_100, len(kept_durs))})")
            eng_durs = [e["engine_run_us"] for e in r_kept if "engine_run_us" in e]
            if eng_durs:
                print(f"  engine_run(kept): {fmt_stats_us(eng_durs)}")
        if r_cancelled:
            print(f"  cancelled_dur:    {fmt_stats_us([e['dur_us'] for e in r_cancelled])}")
        latencies = [e["cancel_latency_us"] for e in r_jobs if "cancel_latency_us" in e]
        if latencies:
            print(f"  cancel_latency:   {fmt_stats_us(latencies)}")
        if r_jobs:
            print(f"  all_ran dur_us:   {fmt_stats_us([e['dur_us'] for e in r_jobs])}")
            print(f"  queue_wait_us:    {fmt_stats_us([e['queue_wait_us'] for e in r_jobs])}")
            print(f"  cpu_us:           {fmt_stats_us([e['cpu_us'] for e in r_jobs])}")
            if any("io_read_bytes_delta" in e or "page_faults_delta" in e for e in r_jobs):
                print(
                    f"  io_read (legacy): {fmt_mib(sum(e.get('io_read_bytes_delta', 0) for e in r_jobs))}  "
                    f"page_faults: {sum(e.get('page_faults_delta', 0) for e in r_jobs)}"
                )
            stretches = [st for e in (r_kept or r_jobs) for st in e.get("stretches", [])]
            if stretches:
                ran_m = sum(1 for st in stretches if st.get("model_ran"))
                changed = sum(1 for st in stretches if st.get("changed_pick"))
                scope = "completed" if r_kept else "all"
                print(
                    f"  stretches({scope})={len(stretches)}  model_ran={ran_m} ({ran_m * 100.0 / len(stretches):.1f}%)  "
                    f"changed_pick={changed} ({changed * 100.0 / len(stretches):.1f}%)"
                )
                tls = [st["tinylm"] for st in stretches if "tinylm" in st]
                if tls:
                    print_tinylm_breakdown("rerank", tls)
    else:
        print("  (none)")

    p_jobs = by_ev.get("pred_job", [])
    p_drop = by_ev.get("pred_dropped", [])
    print("\n--- 4. Prediction Jobs ---")
    if p_jobs or p_drop:
        outcomes = collections.Counter(e.get("outcome", "?") for e in p_jobs)
        drop_reasons = collections.Counter(e.get("reason", "?") for e in p_drop)
        total_scheduled = len(p_jobs) + len(p_drop)
        p_kept = [e for e in p_jobs if e.get("outcome") == "done_kept"]
        print(
            f"  scheduled={total_scheduled}  dropped_in_queue={len(p_drop)} {dict(drop_reasons)}  "
            f"ran={len(p_jobs)} {dict(outcomes)}"
        )
        if p_kept:
            print(f"  completed(kept): {fmt_stats_us([e['dur_us'] for e in p_kept])}")
            print(f"  index_scan(kept):{fmt_stats_us([e.get('index_scan_us', 0) for e in p_kept])}")
        if p_jobs:
            print(f"  all_ran dur_us:  {fmt_stats_us([e['dur_us'] for e in p_jobs])}")
            print(f"  model_score:     {fmt_stats_us([e.get('model_score_us', 0) for e in p_jobs])}")
            print(f"  cpu_us:          {fmt_stats_us([e['cpu_us'] for e in p_jobs])}")
            if any("io_read_bytes_delta" in e for e in p_jobs):
                print(f"  io_read (legacy):{fmt_mib(sum(e.get('io_read_bytes_delta', 0) for e in p_jobs))}")
            skips = collections.Counter(e.get("model_skip_reason", "?") for e in p_jobs)
            print(f"  model_skip_reason: {dict(skips)}")
            tls = [e["tinylm"] for e in p_jobs if "tinylm" in e]
            if tls:
                print_tinylm_breakdown("pred", tls)
    else:
        print("  (none)")

    polls = by_ev.get("poll", [])
    if polls:
        print("\n--- 5. TIP Polls ---")
        res_c = collections.Counter(e.get("result", "?") for e in polls)
        app_c = collections.Counter(e.get("applied_kind", "none") for e in polls)
        print(f"  count={len(polls)}  results={dict(res_c)}  applied={dict(app_c)}")
        print(f"  dur_us: {fmt_stats_us([e['dur_us'] for e in polls])}")

    res_pairs: list[tuple[float, dict[str, Any]]] = []
    for e in events:
        ts = float(e.get("ts_us", 0))
        dur = float(e.get("dur_us", 0))
        if "res_before" in e:
            res_pairs.append((ts, e["res_before"]))
        if "res" in e:
            res_pairs.append((ts, e["res"]))
        if "res_after" in e:
            res_pairs.append((ts + dur, e["res_after"]))
    res_pairs.sort(key=lambda pair: pair[0])
    res_snaps = [r for _, r in res_pairs]
    print("\n--- 6. Process Resources ---")
    if res_snaps:
        priv = [r["private_bytes"] for r in res_snaps]
        ws = [r["working_set_bytes"] for r in res_snaps]
        pws = [r["peak_working_set_bytes"] for r in res_snaps]
        last = res_snaps[-1]
        first = res_snaps[0]
        print(f"  Private Bytes:    min={fmt_mib(min(priv))}  p50={fmt_mib(pct(priv, 0.5))}  max={fmt_mib(max(priv))}")
        print(f"  Working Set:      min={fmt_mib(min(ws))}  p50={fmt_mib(pct(ws, 0.5))}  max={fmt_mib(max(ws))}  peak={fmt_mib(max(pws))}")
        print(
            f"  Session delta:    CPU_user={fmt_us(last['proc_user_us'] - first['proc_user_us'])}  "
            f"CPU_kernel={fmt_us(last['proc_kernel_us'] - first['proc_kernel_us'])}  "
            f"page_faults=+{last['page_faults'] - first['page_faults']}"
        )
        print(
            f"  I/O delta:        read={fmt_mib(last['io_read_bytes'] - first['io_read_bytes'])} "
            f"({last['io_read_ops'] - first['io_read_ops']} ops)  "
            f"write={fmt_mib(last['io_write_bytes'] - first['io_write_bytes'])} "
            f"({last['io_write_ops'] - first['io_write_ops']} ops)"
        )
    else:
        print("  (no resource snapshots)")

    if top_n > 0:
        print(f"\n--- 7. Top {top_n} Slowest Events ---")
        for label, group in [("key", keys), ("rerank_job", r_jobs), ("pred_job", p_jobs)]:
            if not group:
                continue
            slow = sorted(group, key=lambda x: x.get("dur_us", 0), reverse=True)[:top_n]
            print(f"  [{label}]")
            for e in slow:
                extra = ""
                if label == "key":
                    extra = (
                        f"wait={fmt_us(e.get('wait_rerank_us', 0))} "
                        f"timeout={e.get('wait_rerank_timed_out')}"
                    )
                elif label == "rerank_job":
                    sts = e.get("stretches", [])
                    extra = f"outcome={e.get('outcome')} stretches={len(sts)}"
                elif label == "pred_job":
                    extra = (
                        f"outcome={e.get('outcome')} scan={fmt_us(e.get('index_scan_us', 0))} "
                        f"model={fmt_us(e.get('model_score_us', 0))} skip={e.get('model_skip_reason')}"
                    )
                print(f"    t={fmt_us(e.get('ts_us', 0)):>9}  dur={fmt_us(e.get('dur_us', 0)):>9}  cpu={fmt_us(e.get('cpu_us', 0)):>9}  {extra}")


def print_tinylm_breakdown(tag: str, tls: list[dict[str, Any]]) -> None:
    paths = collections.Counter(t.get("path", "?") for t in tls)
    phase_keys = [
        "linear_gemm_us",
        "linear_q8_read_us",
        "attn_us",
        "layernorm_us",
        "gelu_us",
        "logits_gemm_us",
        "logits_q8_read_us",
        "softmax_us",
        "emb_us",
    ]
    totals = {k: sum(t.get(k, 0) for t in tls) for k in phase_keys}
    pass_total = sum(t.get("pass1_us", 0) + t.get("pass2_us", 0) + t.get("pass3_logits_us", 0) for t in tls)
    denom = max(1, pass_total)
    print(f"  [{tag} TinyLM] calls={len(tls)}  paths={dict(paths)}  pass_sum={fmt_us(pass_total)}")
    print(
        f"    rows p50/p95/max:  prefix={pct([t['prefix_rows'] for t in tls], 0.5):.0f}/"
        f"{pct([t['prefix_rows'] for t in tls], 0.95):.0f}/{max(t['prefix_rows'] for t in tls)}  "
        f"suffix={pct([t['suffix_rows'] for t in tls], 0.5):.0f}/"
        f"{pct([t['suffix_rows'] for t in tls], 0.95):.0f}/{max(t['suffix_rows'] for t in tls)}  "
        f"logits={pct([t['logits_rows'] for t in tls], 0.5):.0f}/"
        f"{pct([t['logits_rows'] for t in tls], 0.95):.0f}/{max(t['logits_rows'] for t in tls)}"
    )
    q8_bytes = sum(t.get("linear_q8_read_bytes", 0) + t.get("logits_q8_read_bytes", 0) for t in tls)
    print(f"    q8_streamed_bytes={fmt_mib(q8_bytes)}")
    for k, v in sorted(totals.items(), key=lambda kv: kv[1], reverse=True):
        if v > 0:
            print(f"    {k:<20} {fmt_us(v):>10}  ({v * 100.0 / denom:5.1f}%)")


def export_chrome_trace(events: list[dict[str, Any]], out_path: Path) -> None:
    pid = next((e.get("pid", 1) for e in events if e.get("ev") == "session_start"), 1)
    trace_events: list[dict[str, Any]] = [
        {"name": "process_name", "ph": "M", "pid": pid, "tid": 0, "args": {"name": "bopomola-mini-host"}}
    ]
    seen_threads: set[tuple[int, str]] = set()

    def ensure_thread(tid: int, name: str) -> None:
        key = (tid, name)
        if key not in seen_threads:
            seen_threads.add(key)
            trace_events.append({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}})

    for e in events:
        ev = e.get("ev", "unknown")
        ts = e.get("ts_us", 0)
        tid = int(e.get("tid", 0))
        tname = e.get("thread", "host")
        ensure_thread(tid, tname)

        if ev in ("session_start", "session_end", "resource_sample") and "res" in e:
            r = e["res"]
            trace_events.append({
                "name": "Memory (MiB)",
                "ph": "C",
                "pid": pid,
                "ts": ts,
                "args": {
                    "private_mib": round(r["private_bytes"] / (1024 * 1024), 2),
                    "working_set_mib": round(r["working_set_bytes"] / (1024 * 1024), 2),
                },
            })
            trace_events.append({
                "name": "IO Read (MiB)",
                "ph": "C",
                "pid": pid,
                "ts": ts,
                "args": {"read_mib": round(r["io_read_bytes"] / (1024 * 1024), 2)},
            })

        dur = e.get("dur_us")
        if dur is not None:
            name = ev
            if ev == "rerank_job":
                name = f"rerank_job:{e.get('outcome')}"
            elif ev == "pred_job":
                name = f"pred_job:{e.get('outcome')}"
            elif ev == "poll":
                name = f"poll:{e.get('result')}"
            trace_events.append({
                "name": name,
                "cat": tname,
                "ph": "X",
                "pid": pid,
                "tid": tid,
                "ts": ts,
                "dur": max(1, int(dur)),
                "args": {k: v for k, v in e.items() if k not in ("ev", "ts_us", "tid", "thread", "dur_us")},
            })
            if ev == "key":
                cur = ts
                w = int(e.get("wait_rerank_us", 0))
                if w > 0:
                    trace_events.append({
                        "name": "wait_rerank" + ("(TIMEOUT)" if e.get("wait_rerank_timed_out") else ""),
                        "cat": "rerank_wait",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": cur,
                        "dur": w,
                    })
                    cur += w
                lw = int(e.get("lock_wait_us", 0))
                if lw > 0:
                    trace_events.append({
                        "name": "lock_wait",
                        "cat": "lock",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": cur,
                        "dur": lw,
                    })
                    cur += lw
                eng = int(e.get("engine_key_us", 0))
                if eng > 0:
                    trace_events.append({
                        "name": "engine_handle_key",
                        "cat": "engine",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": cur,
                        "dur": eng,
                    })
                    cur += eng
                fin = int(e.get("finalize_us", 0))
                if fin > 0:
                    trace_events.append({
                        "name": "finalize_output",
                        "cat": "host",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": cur,
                        "dur": fin,
                    })
            if ev == "pred_job":
                scan = int(e.get("index_scan_us", 0))
                mscore = int(e.get("model_score_us", 0))
                if scan > 0:
                    trace_events.append({
                        "name": "pred_index_scan",
                        "cat": "pred",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": ts,
                        "dur": scan,
                    })
                if mscore > 0:
                    trace_events.append({
                        "name": "pred_model_score",
                        "cat": "pred",
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": ts + scan,
                        "dur": mscore,
                    })
            if ev == "rerank_job":
                cur = ts
                for i, st in enumerate(e.get("stretches", [])):
                    sd = int(st.get("stretch_us", 0))
                    if sd > 0:
                        trace_events.append({
                            "name": f"stretch[{i}]:{'model' if st.get('model_ran') else 'skip'}",
                            "cat": "rerank",
                            "ph": "X",
                            "pid": pid,
                            "tid": tid,
                            "ts": cur,
                            "dur": sd,
                        })
                        tl = st.get("tinylm")
                        if tl:
                            pcur = cur
                            for pname in ("pass1_us", "pass2_us", "pass3_logits_us"):
                                pd = int(tl.get(pname, 0))
                                if pd > 0:
                                    trace_events.append({
                                        "name": f"tinylm_{pname[:-3]}",
                                        "cat": "tinylm",
                                        "ph": "X",
                                        "pid": pid,
                                        "tid": tid,
                                        "ts": pcur,
                                        "dur": pd,
                                        "args": tl,
                                    })
                                    pcur += pd
                        cur += sd
        else:
            trace_events.append({
                "name": ev,
                "cat": tname,
                "ph": "i",
                "s": "t",
                "pid": pid,
                "tid": tid,
                "ts": ts,
                "args": {k: v for k, v in e.items() if k not in ("ev", "ts_us", "tid", "thread")},
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"traceEvents": trace_events, "displayTimeUnit": "ms"}, f, ensure_ascii=False)
    print(f"\nWrote Chrome/Perfetto trace ({len(trace_events)} events) to: {out_path}")


def snapshot_trace_offsets(trace_dir: Path) -> dict[Path, int]:
    if not trace_dir.is_dir():
        return {}
    return {p: p.stat().st_size for p in trace_dir.glob("trace-*.jsonl") if p.is_file()}


def read_session_start_from(path: Path, limit_offset: int) -> dict[str, Any] | None:
    last_start: dict[str, Any] | None = None
    with path.open("rb") as f:
        chunk = f.read(limit_offset)
    for raw in chunk.splitlines():
        try:
            ev = json.loads(raw.decode("utf-8", errors="replace"), object_hook=metrics_only)
        except json.JSONDecodeError:
            continue
        if ev.get("ev") == "session_start":
            last_start = ev
    return last_start


def wait_for_trace_writes(trace_dir: Path) -> None:
    """The host writes its trace every 100 ms, so the last keys can arrive after the test window has closed."""
    deadline = time.monotonic() + 2.0
    sizes = snapshot_trace_offsets(trace_dir)
    while time.monotonic() < deadline:
        time.sleep(0.3)
        now = snapshot_trace_offsets(trace_dir)
        if now == sizes:
            return
        sizes = now


def collect_new_trace_events(trace_dir: Path, before: dict[Path, int]) -> list[dict[str, Any]]:
    if not trace_dir.is_dir():
        return []
    events: list[dict[str, Any]] = []
    for p in sorted(trace_dir.glob("trace-*.jsonl"), key=lambda x: x.stat().st_mtime):
        if not p.is_file():
            continue
        start_off = before.get(p, 0)
        size = p.stat().st_size
        if size <= start_off:
            continue
        new_events: list[dict[str, Any]] = []
        with p.open("rb") as f:
            f.seek(start_off)
            for raw in f.read().splitlines():
                if not raw.strip():
                    continue
                try:
                    new_events.append(json.loads(raw.decode("utf-8", errors="replace"), object_hook=metrics_only))
                except json.JSONDecodeError:
                    continue
        if new_events:
            if start_off > 0 and not any(e.get("ev") == "session_start" for e in new_events):
                prior = read_session_start_from(p, start_off)
                if prior:
                    events.append(prior)
            events.extend(new_events)
    return events


def load_prompts(prompt_file: Path | None) -> list[str]:
    if not prompt_file:
        return list(DEFAULT_TIP_PROMPTS)
    lines = []
    for raw in prompt_file.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        fields = s.split("|")
        lines.append(fields[1] if len(fields) == 3 else s)
    return lines[:8] or list(DEFAULT_TIP_PROMPTS)


def write_json_summary(out_path: Path, doc: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote JSON summary: {out_path}")


def measure_tip(
    command: list[str],
    label: str,
    json_out: Path | None,
    prompt_file: Path | None,
    trace_dir: Path | None,
    pair_host_trace: bool,
) -> None:
    import mmap
    import secrets
    import struct

    if sys.platform != "win32":
        sys.exit("--tip-live requires Windows and the updated TIP installed.")
    tdir = trace_dir or default_trace_dir()
    before_offsets = snapshot_trace_offsets(tdir) if pair_host_trace else {}
    token = secrets.token_hex(16)
    name = fr"Local\BopoMolaMini.TipLatency.v1.{token}"
    with mmap.mmap(-1, 65536, tagname=name) as view:
        print("Select BopoMola Mini, type in the test window, then close it to see timings.", flush=True)
        if command:
            child = subprocess.run(command, env={**os.environ, "BOPOMOLA_TIP_TRACE": token})
            if child.returncode:
                sys.exit(f"Test process exited with status {child.returncode}.")
        else:
            import tkinter as tk

            prompts = load_prompts(prompt_file)
            previous = os.environ.get("BOPOMOLA_TIP_TRACE")
            os.environ["BOPOMOLA_TIP_TRACE"] = token
            try:
                window = tk.Tk()
                window.title(f"BopoMola Mini | TIP latency ({label})")
                guide = "Reference prompts (type the same lines across runs; text is never recorded):\n" + "\n".join(
                    f"{i + 1}. {line}" for i, line in enumerate(prompts)
                )
                header = tk.Label(window, text=guide, justify="left", anchor="w", padx=8, pady=6)
                header.pack(fill="x")
                box = tk.Text(window, width=72, height=10)
                box.pack(fill="both", expand=True, padx=8, pady=(0, 8))
                box.focus_set()
                window.mainloop()
            finally:
                if previous is None:
                    del os.environ["BOPOMOLA_TIP_TRACE"]
                else:
                    os.environ["BOPOMOLA_TIP_TRACE"] = previous
        attached, count = struct.unpack_from("<II", view)
        if not attached:
            sys.exit("No TIP attached. Check the installed DLL, input method and process environment.")
        if not count:
            sys.exit("TIP attached but no eligible candidate or preedit updates were measured.")
        capacity = len(view) // 8 - 1
        if count > capacity:
            print(f"[warn] dropped {count - capacity} samples; use a shorter session.", file=sys.stderr)
        groups: dict[str, list[int]] = {lbl: [] for lbl in TIP_LABELS}
        for i in range(min(count, capacity)):
            kind, elapsed = struct.unpack_from("<II", view, (i + 1) * 8)
            if not 1 <= kind <= len(TIP_LABELS):
                sys.exit("Incomplete or incompatible TIP sample.")
            groups[TIP_LABELS[kind - 1]].append(elapsed)

    print("OnKeyDown to successful update (D2D submission, TSF handoff or preedit write; not display scanout)")
    for lbl, values in groups.items():
        if values:
            print(f"  {lbl:16} {fmt_stats_us(values)}")

    if pair_host_trace:
        wait_for_trace_writes(tdir)
    host_events = collect_new_trace_events(tdir, before_offsets) if pair_host_trace else []
    summary = summarize_host_events(host_events, label=label, tip_groups=groups)
    if host_events:
        cfg = summary["config"]
        m = summary["metrics"]
        print(
            f"\nPaired Host Trace: mode={cfg['asset_mode']}  method={method_label(cfg)}  "
            f"threads={cfg['threads']}T  profile={cfg['profile']}  pred={cfg['pred']}"
        )
        print(f"  engine_key:       p50={fmt_us(m['key_engine']['p50_us'])}  p95={fmt_us(m['key_engine']['p95_us'])}  p99={fmt_us(m['key_engine']['p99_us'])}")
        print(f"  completed_rerank: n={m['rerank_completed']['count']}  p50={fmt_us(m['rerank_completed']['p50_us'])}  p95={fmt_us(m['rerank_completed']['p95_us'])}  >=100ms={fmt_over_100ms(m['rerank_completed']['over_100ms'], m['rerank_completed']['count'])}")
        print(f"  commit_wait:      eligible={m['commit_wait']['eligible']}  p95={fmt_us(m['commit_wait']['p95_us'])}  timeouts={m['commit_wait']['timeouts']}")
    elif pair_host_trace:
        print("\n[info] No new host DebugTrace events detected during session (enable DebugTrace in Settings to pair host metrics).")

    if json_out:
        write_json_summary(json_out, summary)


def fmt_ms(us: Any) -> str:
    if not isinstance(us, (int, float)) or us <= 0:
        return "-"
    return f"{us / 1000.0:.3f}" if us < 100 else f"{us / 1000.0:.2f}"


def fmt_pair_ms(bucket: dict[str, Any], a: str = "p50_us", b: str = "p95_us") -> str:
    if not bucket or not bucket.get("count"):
        return "-"
    return f"{fmt_ms(bucket.get(a))} / {fmt_ms(bucket.get(b))}"


def fmt_triple_ms(bucket: dict[str, Any]) -> str:
    if not bucket or not bucket.get("count"):
        return "-"
    return " / ".join(fmt_ms(bucket.get(k)) for k in ("p50_us", "p90_us", "p95_us"))


def load_compare_rows(inputs: list[str], sources: dict[str, Path] | None = None) -> list[dict[str, Any]]:
    if sources is None:
        sources = {}
    rows: list[dict[str, Any]] = []
    for raw in inputs:
        p = Path(raw).resolve()
        if not p.exists():
            sys.exit(f"Missing compare input: {raw}")
        if p.is_dir():
            bundles = sorted(p.rglob("*-bundle.json"))
            targets = bundles if bundles else sorted(list(p.rglob("*.json")) + list(p.rglob("*.jsonl")))
            rows.extend(load_compare_rows([str(t) for t in targets], sources))
            continue
        if p.suffix.lower() == ".jsonl":
            events = load_events([p])
            rows.append(normalize_live_row(summarize_host_events(events, label=p.stem)))
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            sys.exit(f"Cannot read {p}: {exc}")
        kind = doc.get("kind")
        if kind == "bundle":
            if doc.get("failures"):
                sys.exit(f"Incomplete benchmark: {p}")
            source = run_source(p, sources)
            for run in doc.get("replay_runs", []):
                rows.append(normalize_bench_row(run, source))
        elif kind == "replay":
            rows.append(normalize_bench_row(doc, run_source(p, sources)))
        elif kind in ("live_trace", "live_session"):
            rows.append(normalize_live_row(doc))
    return rows


def normalize_bench_row(run: dict[str, Any], fallback_label: str) -> dict[str, Any]:
    run["host"]["run_source"] = fallback_label
    cfg = run.get("config", {})
    m = run.get("metrics", {})
    art = run.get("artifacts", {})
    tr = run.get("diagnostics", {}).get("rerank_trace") or m.get("trace_last_round") or {}
    r_lat = m.get("rerank_latency", {})
    r_jobs = int(tr.get("rerank_jobs", 0))
    old = "" if run.get("schema_version") == REPLAY_SCHEMA else ", old schema"
    return {
        "source": "bench",
        "run": run,
        "label": f"{fallback_label}: {art.get('dataset_name', '?')} ({cfg.get('profile', '?')}{old})",
        "asset_mode": normalize_asset_mode(cfg.get("asset_mode")),
        "method": method_label(cfg),
        "threads": cfg.get("threads", "?"),
        "key_engine": m.get("key_latency", {}),
        "rerank_completed": {**r_lat, "over_100ms": m.get("rerank_over_100ms", 0)},
        "pred_completed": m.get("pred_latency", {}),
        "avg_rows": (tr.get("prefix_rows", 0) / r_jobs) if r_jobs else None,
        "peak_priv_bytes": m.get("mem_peak", {}).get("peak_private_bytes", 0),
        "rerank_trace": tr,
        "live": None,
    }


def normalize_live_row(doc: dict[str, Any]) -> dict[str, Any]:
    cfg = doc.get("config", {})
    m = doc.get("metrics", {})
    tr = doc.get("diagnostics", {}).get("rerank_trace", {})
    r_jobs = int(tr.get("rerank_jobs", 0))
    return {
        "source": "live",
        "run": doc,
        "label": doc.get("label", "live"),
        "asset_mode": normalize_asset_mode(cfg.get("asset_mode")),
        "method": method_label(cfg),
        "threads": cfg.get("threads", "?"),
        "key_engine": m.get("key_engine", {}),
        "rerank_completed": m.get("rerank_completed", {}),
        "pred_completed": m.get("pred_completed", {}),
        "avg_rows": (tr.get("prefix_rows", 0) / r_jobs) if r_jobs else None,
        "peak_priv_bytes": m.get("memory", {}).get("private_max_bytes", 0),
        "rerank_trace": tr,
        "live": {
            "key_host": m.get("key_host", {}),
            "key_overhead": m.get("key_overhead", {}),
            "commit_wait": m.get("commit_wait", {}),
            "rerank_counts": m.get("rerank_counts", {}),
            "poll": m.get("poll", {}),
            "tip_live": m.get("tip_live", {}),
        },
    }


def render_differences(rows: list[dict[str, Any]], tested: set[str] | None) -> list[str]:
    base = rows[0]["run"]
    lines = ["## 2. Differences From the First Row", ""]
    lines.append("Ratios below 1 are better. Only runs with the same script and settings are compared.")
    lines.append("")
    lines.append("| Label | Method | T | Rerank Total | Median per Job | Pass CPU | Peak Memory |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in rows[1:]:
        run = r["run"]
        head = f"| {r['label']} | `{r['method']}` | {r['threads']} "
        if r["source"] != "bench" or rows[0]["source"] != "bench":
            result: Any = "live runs are typed by hand; use scripts/typing-bench.ps1 to compare them"
        else:
            result = paired_replay(base, run, tested)
        if isinstance(result, str):
            lines.append(f"{head}| not compared: {result} | - | - | - |")
            continue
        cpu_base = base["metrics"]["cpu_ms"]["median"]
        cpu_run = run["metrics"]["cpu_ms"]["median"]
        cpu = f"{cpu_run / cpu_base:.3f}" if cpu_base and cpu_run else "-"
        peak = rows[0]["peak_priv_bytes"]
        mem = f"{r['peak_priv_bytes'] / peak:.3f}" if peak and r["peak_priv_bytes"] else "-"
        lines.append(f"{head}| {result['total_ratio']:.3f} | {result['median_ratio']:.3f} | {cpu} | {mem} |")
    lines.append("")
    return lines


def render_comparison(rows: list[dict[str, Any]], tested: set[str] | None) -> str:
    lines: list[str] = ["# BopoMola Mini Benchmark vs Live Comparison", ""]
    lines.append("## 1. Engine and Live Metrics (Different Timing Boundaries)")
    lines.append("")
    lines.append(
        "`Completed Rerank` uses `done_kept` jobs in live traces (`traced-host`, includes TinyLM stage timers) "
        "and `untraced-engine` `rerank_latency` in `shanjie-bench`."
    )
    lines.append("")
    lines.append(
        "| Source | Label | Mode | Method | T | Engine Key p50/p95/p99 (ms) | Completed Rerank p50/p90/p95 (ms) | >=100ms | Avg Rows | Pred p50/p95 (ms) | Peak Priv (MiB) |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        ke = r["key_engine"]
        ke_str = (
            f"{fmt_ms(ke.get('p50_us'))} / {fmt_ms(ke.get('p95_us'))} / {fmt_ms(ke.get('p99_us'))}"
            if ke.get("count")
            else "-"
        )
        rr = r["rerank_completed"]
        avg_rows = f"{r['avg_rows']:.1f}" if isinstance(r["avg_rows"], (int, float)) else "-"
        priv = f"{r['peak_priv_bytes'] / (1024 * 1024):.1f}" if r["peak_priv_bytes"] else "-"
        lines.append(
            f"| `{r['source']}` | {r['label']} | {r['asset_mode']} | `{r['method']}` | {r['threads']} "
            f"| {ke_str} | {fmt_triple_ms(rr)} | {fmt_over_100ms(rr.get('over_100ms', 0), rr.get('count', 0))} | {avg_rows} "
            f"| {fmt_pair_ms(r['pred_completed'])} | {priv} |"
        )
    lines.append("")

    if len(rows) > 1:
        lines += render_differences(rows, tested)

    live_rows = [r for r in rows if r["live"] is not None]
    if live_rows:
        lines.append("## 3. Live End-to-End Overhead (Host + TIP)")
        lines.append("")
        lines.append(
            "| Label | Mode | Method | T | Host Key p95 (ms) | Overhead p95 (ms) | Commit Wait p95 / TO% | Rerank Cancel% | Poll p95 (ms) | TIP key/d2d p50/p95 | TIP key/tsf p50/p95 | TIP poll/preedit p50/p95 |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in live_rows:
            lv = r["live"]
            cw = lv["commit_wait"]
            cw_str = f"{fmt_ms(cw.get('p95_us'))} / {cw.get('timeout_rate', 0.0) * 100:.1f}%" if cw.get("eligible") else "-"
            rc = lv["rerank_counts"]
            cancel_str = f"{rc.get('cancel_ratio', 0.0) * 100:.1f}%" if rc.get("ran") else "-"
            tip = lv["tip_live"]
            lines.append(
                f"| {r['label']} | {r['asset_mode']} | `{r['method']}` | {r['threads']} "
                f"| {fmt_ms(lv['key_host'].get('p95_us'))} | {fmt_ms(lv['key_overhead'].get('p95_us'))} "
                f"| {cw_str} | {cancel_str} | {fmt_ms(lv['poll'].get('p95_us'))} "
                f"| {fmt_pair_ms(tip.get('key/d2d', {}))} | {fmt_pair_ms(tip.get('key/tsf', {}))} "
                f"| {fmt_pair_ms(tip.get('poll/preedit', {}))} |"
            )
        lines.append("")

    tr_rows = [r for r in rows if r["rerank_trace"] and r["rerank_trace"].get("forward_calls", 0) > 0]
    if tr_rows:
        lines.append("## 4. TinyLM Stage Breakdown")
        lines.append("")
        lines.append("| Source | Label | Method | T | Linear% | Logits% | Q8 Read% | GELU% | Attn% | Softmax% | Dual (Lin/Log) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in tr_rows:
            tr = r["rerank_trace"]
            lin = float(tr.get("linear_gemm_us", 0))
            log = float(tr.get("logits_gemm_us", 0))
            q8 = float(tr.get("linear_q8_read_us", 0) + tr.get("logits_q8_read_us", 0))
            gelu = float(tr.get("gelu_us", 0))
            attn = float(tr.get("attn_us", 0))
            sm = float(tr.get("softmax_us", 0))
            other = float(tr.get("emb_us", 0) + tr.get("layernorm_us", 0))
            tot = max(lin + log + q8 + gelu + attn + sm + other, 1.0)
            dual = f"{tr.get('dual_linear_calls', 0)}/{tr.get('dual_logits_calls', 0)}"
            lines.append(
                f"| `{r['source']}` | {r['label']} | `{r['method']}` | {r['threads']} "
                f"| {100 * lin / tot:.1f}% | {100 * log / tot:.1f}% | {100 * q8 / tot:.1f}% "
                f"| {100 * gelu / tot:.1f}% | {100 * attn / tot:.1f}% | {100 * sm / tot:.1f}% | {dual} |"
            )
        lines.append("")

    return "\n".join(lines)


TYPING_SCHEMA = 4
TYPING_METRICS = {
    "key to text": "each key until the text in the editor changes",
    "key to revised text": "last text change before the next key, only when more than one change was observed",
    "key held": "each key until the text service returns control to the application",
    "key to window": "each key until the first candidate window notification arrives",
    "key to last window": "each key until the last candidate window notification before the next key",
    "last key to last text change": "last observed text change before the commit key, if any",
    "commit key to return": "scheduled commit key until service return, not an observed commit timestamp",
}


TYPING_RESOURCES = {
    "host CPU time (ms)": lambda c: c["typed"]["host_cpu_ms"],
    "app CPU time (ms)": lambda c: c["typed"]["app_cpu_ms"],
    "host load time (ms)": lambda c: c["host_load"]["ms"],
    "host load CPU time (ms)": lambda c: c["host_load"]["cpu_ms"],
    "host peak private memory (MiB)": lambda c: c["typed"]["host_memory"]["peak_private_bytes"] / 1048576,
    "host working set while typing (MiB)": lambda c: c["typed"]["host_memory"]["working_set_bytes"] / 1048576,
    "host peak working set (MiB)": lambda c: c["typed"]["host_memory"]["peak_working_set_bytes"] / 1048576,
}


def typing_samples(cell: dict[str, Any]) -> dict[str, dict[Any, float]]:
    """Times from when each key was due, so a key held up by slow work before it counts as slow."""
    out: dict[str, dict[Any, float]] = {name: {} for name in TYPING_METRICS}
    for row, keys in enumerate(cell["typed"]["sentences"]):
        last = len(keys) - 1
        for i, (late, handled, text, settled, window, last_window) in enumerate(keys):
            item = (row, i)
            if i == last:
                out["commit key to return"][item] = late + handled
                continue
            out["key held"][item] = late + handled
            if text is not None:
                out["key to text"][item] = late + text
                if settled > text:
                    out["key to revised text"][item] = late + settled
            if window is not None:
                out["key to window"][item] = late + window
                out["key to last window"][item] = late + last_window
            if i == last - 1 and settled is not None:
                out["last key to last text change"][item] = late + settled
    return out


def uint(n: Any) -> bool:
    return type(n) is int and 0 <= n < 2**64


def validate_typing_cell(cell: dict[str, Any], traced: bool) -> None:
    cfg, art, typed, host = cell["config"], cell["artifacts"], cell["typed"], cell["host"]
    settings, pace = cfg["settings"], cfg["pace"]
    if cell["kind"] != "typing_session" or cell["measurement"] != "application":
        raise ValueError("not a typing session")
    if not all(isinstance(x, str) and x.strip() for x in (cell["run_id"], host["device_id"], host["cpu_brand"], art["dataset_name"])):
        raise ValueError("missing device, run or dataset identity")
    if (not uint(host["pid"]) or not host["pid"] or host["cpu_slug"] != host["cpu_brand"]
            or settings["DebugTrace"] != int(traced) or not uint(cell["trace_events"])):
        raise ValueError("invalid host PID or trace mode")
    if cfg["engine"] not in (None, "upstream v1.3.2", "upstream v1.4.0") or cfg["asset_mode"] not in ("memory", "speed"):
        raise ValueError("unknown engine or asset mode")
    legacy = ("layout" not in cfg and cfg["engine"] is None and not any(k in cfg for k in ("script", "learning"))
              and "commit_key" not in pace and "window_event" not in pace)
    if legacy:
        cfg.update(layout="zhuyin", script="zh-Hant", learning="unreported")
        pace["commit_key"] = "Enter"
    identity = cfg["layout"], cfg["script"], pace["commit_key"], settings["Layout"], settings["SimplifiedOutput"]
    if (identity not in (("zhuyin", "zh-Hant", "Enter", 0, 0), ("pinyin", "zh-Hans", "Space", 3, 1))
            or (not legacy and cfg["learning"] not in ("off", "fresh"))
            or settings["SimplifiedPhrases"] or settings["SimplifiedContextMode"]):
        raise ValueError("inconsistent typing layout, output or learning mode")
    if (cfg["profile"] not in ("chat", "formal") or settings["ProfileMode"] != (1 if cfg["profile"] == "chat" else 2)
            or cfg["pred"] != ("on" if settings["Prediction"] else "off") or cfg["rerank_mode"] != "each"):
        raise ValueError("invalid typing settings")
    if (not uint(pace["interval_ms"]) or not 20 <= pace["interval_ms"] <= 10000 or not uint(pace["seed"])
            or pace["warmup_sentences"] != 1 or pace["commit_ms"] != pace["interval_ms"] or pace["jitter"] != 0.25
            or not uint(cfg["warmup_keys"]) or cfg["warmup_keys"] < 2):
        raise ValueError("invalid typing pace")
    hashes = ["dataset", "script", "build", "data", "tinylm", "bigram"]
    if cfg["engine"] is None:
        if (cfg["requested_backend"] not in ("plain", "int8", "onednn") or not uint(cfg["requested_threads"])
                or cfg["requested_threads"] not in (1, 2)):
            raise ValueError("invalid requested backend or threads")
        if cfg["requested_backend"] == "onednn":
            hashes.append("dnnl")
    elif cfg["requested_backend"] is not None or cfg["requested_threads"] is not None:
        raise ValueError("upstream does not support backend or thread selection")
    for key in hashes:
        digest = art[f"{key}_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
            raise ValueError(f"invalid {key} digest")
    n = art["script_rows"]
    if (not uint(n) or not n or typed["script_sha256"] != art["script_sha256"]
            or any(not isinstance(typed[k], list) or len(typed[k]) != n for k in ("sentences", "commit_ids", "exact_rows"))
            or not all(uint(x) and x <= 1 for x in typed["exact_rows"])
            or not all(uint(x) and x < 2**32 for x in typed["commit_ids"])):
        raise ValueError("incomplete or inconsistent sentence results")
    for keys in typed["sentences"]:
        if not isinstance(keys, list) or len(keys) < 2:
            raise ValueError("missing sentence keys or commit key")
        for late, handled, text, settled, window, last in keys:
            if not uint(late) or not uint(handled):
                raise ValueError("invalid key timing")
            for first, final in ((text, settled), (window, last)):
                if first is None and final is None:
                    continue
                if not uint(first) or not uint(final) or final < first:
                    raise ValueError("inconsistent first/last timing")
    resources = (typed["host_cpu_ms"], typed["app_cpu_ms"], typed["wall_ms"], cell["host_load"]["ms"], cell["host_load"]["cpu_ms"])
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in resources):
        raise ValueError("invalid CPU or wall time")
    if not all(uint(typed["host_memory"][k]) and typed["host_memory"][k] > 0
               for k in ("peak_private_bytes", "working_set_bytes", "peak_working_set_bytes")):
        raise ValueError("missing host memory measurement")


def typing_host_summary(folder: Path, cell: dict[str, Any]) -> dict[str, Any] | None:
    cfg, names = cell["config"], cell["traces"]
    settings = cfg["settings"]
    if not settings["DebugTrace"]:
        if names != [] or cell["trace_events"] != 0 or any(cfg[k] is not None for k in ("backend", "active_isa", "threads")):
            raise ValueError("untraced control cannot report a measured backend, ISA or thread count")
        return None
    stem = f"cell-{cell['order']:02}-{cell['arm']}"
    if not names or names != [f"{stem}.trace-{i:03}.jsonl" for i in range(len(names))]:
        raise ValueError("missing, mixed or non-sequential trace parts")
    events = []
    for name in names:
        with (folder / name).open(encoding="utf-8") as f:
            size = len(events)
            for line in f:
                if not line.endswith("\n"):
                    raise ValueError("truncated trace line")
                events.append(json.loads(line, object_hook=metrics_only))
            if len(events) == size:
                raise ValueError("empty trace part")
    expected = {
        "ev": "session_start", "pid": cell["host"]["pid"], "backend": cfg["requested_backend"],
        "threads": cfg["requested_threads"], "active_isa": cfg["active_isa"], "asset_mode": cfg["asset_mode"] + "_first",
        "layout": settings["Layout"], "profile_mode": settings["ProfileMode"], "packs_mask": cfg["packs"],
        "prediction": bool(settings["Prediction"]), "rerank": bool(settings["Rerank"]),
        "rerank_level": settings["RerankLevel"], "english": bool(settings["English"]),
    }
    for key, value in expected.items():
        if type(events[0][key]) is not type(value) or events[0][key] != value:
            raise ValueError(f"host trace {key} does not match the requested configuration")
    if (cfg["backend"] != expected["backend"] or infer_backend_from_kernel(cfg["active_isa"]) != cfg["backend"]
            or not uint(cfg["threads"]) or cfg["threads"] != expected["threads"]):
        raise ValueError("measured backend, ISA or threads do not match the host trace")

    lengths = [cfg["warmup_keys"], *map(len, cell["typed"]["sentences"])]
    output_verified = False
    row = keys = eligible = timeouts = 0
    ended = False
    measured_start = None
    owner = None
    for index, event in enumerate(events):
        kind = event["ev"]
        if (not isinstance(kind, str) or not uint(event["ts_us"]) or (index == 0) != (kind == "session_start")
                or (ended and kind != "resource_sample") or event.get("dropped_events", 0) != 0):
            raise ValueError("mixed or incomplete trace, or dropped events")
        if kind in ("key", "rerank_job", "pred_job"):
            pair = event["conn"], event["ctx"]
            if not all(map(uint, pair)) or (owner is not None and owner != pair):
                raise ValueError("invalid or mixed trace connections or contexts")
            owner = pair
        if kind == "session_end":
            if not uint(event["dropped_events"]):
                raise ValueError("invalid trace drop count")
            ended = True
        elif kind == "bench_output":
            if (event["simplified"] is not bool(settings["SimplifiedOutput"]) or event["regional"] is not False
                    or event["context_mode"] != "off" or event["context_entries"] != 0):
                raise ValueError("host output mode does not match the script")
            output_verified = True
        elif kind == "key":
            keys += 1
            if (row >= len(lengths) or event["handled"] is not True or event["core_error"] is not False
                    or event["profile"] != cfg["profile"] or not uint(event["commit_utf16"])
                    or (event["commit_utf16"] > 0) != (keys == lengths[row])
                    or (event["commit_utf16"] and event["composing"] is not False)):
                raise ValueError("host keys or commits do not match the script")
            if type(event["should_wait_rerank"]) is not bool or type(event["wait_rerank_timed_out"]) is not bool:
                raise ValueError("missing host wait outcome")
            if row and measured_start is None:
                measured_start = event["ts_us"]
            if row and event["should_wait_rerank"]:
                eligible += 1
                timeouts += event["wait_rerank_timed_out"]
            if keys == lengths[row]:
                keys = 0
                row += 1
    if settings["SimplifiedOutput"] and not output_verified:
        raise ValueError("missing host confirmation of simplified output")
    if not ended or measured_start is None or row != len(lengths) or keys or len(events) != cell["trace_events"]:
        raise ValueError("truncated trace, missing keys or incorrect event count")
    jobs = [e for e in events if e["ev"] == "rerank_job" and e["ts_us"] >= measured_start]
    if any(not uint(e["dur_us"]) or e["outcome"] not in ("done_kept", "done_stale_dropped", "cancelled") for e in jobs):
        raise ValueError("invalid rerank event")
    return {
        "rerank_completed": dist_us([e["dur_us"] for e in jobs if e["outcome"] == "done_kept"]),
        "rerank_counts": {"ran": len(jobs), "cancelled": sum(e["outcome"] == "cancelled" for e in jobs)},
        "commit_wait": {"eligible": eligible, "timeouts": timeouts},
    }


def mark_abnormal_runs(cells: list[dict[str, Any]]) -> None:
    drawn = [[sum(key[4] is not None for key in keys[:-1]) for keys in c["typed"]["sentences"]] for c in cells]
    most = [max(counts) for counts in zip(*drawn)]
    for c, counts in zip(cells, drawn):
        signs = []
        if c["typed"]["host_cpu_ms"] == 0:
            signs.append("the host used no CPU time")
        low = sum(n < best / 2 for n, best in zip(counts, most))
        if not any(counts):
            signs.append("no candidate window notifications")
        elif low:
            signs.append(f"less than half the usual candidate notifications in {low} sentence(s)")
        c["abnormal"] = "; ".join(signs)


def median_items(cells: list[dict[Any, float]]) -> dict[Any, float] | None:
    if any(c.keys() != cells[0].keys() for c in cells[1:]):
        return None
    return {k: statistics.median(c[k] for c in cells) for k in cells[0]}


def compare_typing_arms(arms: dict[str, list[dict[str, Any]]], tested: set[str] | None) -> list[str]:
    (base_name, base), *rest_items = list(arms.items())
    refused = {}
    for name, g in rest_items:
        if any(c["abnormal"] for c in (*base, *g)):
            refused[name] = "abnormal samples; repeat the run"
        elif len(base) != len(g) or base[0]["config"]["warmup_keys"] != g[0]["config"]["warmup_keys"]:
            refused[name] = "different rounds or warm-up"
        elif not base[0]["traces"] and not (base[0]["config"]["engine"] or g[0]["config"]["engine"]):
            refused[name] = "unverified Mini methods"
        elif why := refusal(base[0], g[0], tested, whole_system=not base[0]["traces"] and not g[0]["traces"]):
            refused[name] = why
    kept = [(name, g) for name, g in rest_items if name not in refused]
    title_base = base_name.upper() if len(base_name) == 1 else base_name
    lines = [f"## Compared With {title_base}", ""]
    lines += [f"- {name.upper() if len(name) == 1 else name} is not compared: {why}." for name, why in refused.items()]
    if refused:
        lines.append("")
    if not kept:
        return lines
    lines.append(
        f"The same keys are paired, using the median of each key over the runs of an arm. Times read `total as a multiple of {title_base} / "
        f"median difference in ms`, and resources read `multiple of {title_base} / difference`. Multiples below 1 mean less than {title_base}."
    )
    lines.append("")
    names = [
        f"{name.upper() if len(name) == 1 else name} `{method_label(g[0]['config'])}` {g[0]['config']['asset_mode']}"
        for name, g in kept
    ]
    lines.append(f"| Metric | Keys of {title_base} | " + " | ".join(names) + " |")
    lines.append("|---|---:|" + "---:|" * len(names))
    samples = [[typing_samples(c) for c in g] for g in (base, *(g for _, g in kept))]
    for metric, meaning in TYPING_METRICS.items():
        a, *rest = [median_items([s[metric] for s in runs]) for runs in samples]
        row = []
        for b in rest:
            result = "different keys across rounds" if a is None or b is None else paired(a, b)
            row.append(
                f"n/a: {result}"
                if isinstance(result, str)
                else f"{result['total_ratio']:.3f} / {result['median_diff'] / 1000:+.2f}"
            )
        lines.append(f"| {metric}: {meaning} | {len(a) if a is not None else '-'} | " + " | ".join(row) + " |")
    for label, value in TYPING_RESOURCES.items():
        a, *rest = [statistics.median(value(c) for c in g) for g in (base, *(g for _, g in kept))]
        row = [f"{f'{b / a:.3f}' if a else '-'} / {b - a:+.0f}" for b in rest]
        lines.append(f"| {label} | - | " + " | ".join(row) + " |")
    return [*lines, ""]


def typing_spread(arms: dict[str, list[dict[str, Any]]]) -> list[str]:
    repeated = {name: g for name, g in arms.items() if len(g) > 1 and not any(c["abnormal"] for c in g)}
    if not repeated:
        return []
    lines = ["## Spread Between Runs of the Same Settings", ""]
    lines.append(
        "The largest total as a multiple of the smallest for identical sets of keys in every round. "
        "A dash means no matching samples or a zero denominator."
    )
    lines.append("")
    headers = [name.upper() if len(name) == 1 else name for name in repeated]
    lines.append("| Metric | " + " | ".join(headers) + " |")
    lines.append("|---|" + "---:|" * len(repeated))
    samples = [[typing_samples(c) for c in g] for g in repeated.values()]
    for metric in TYPING_METRICS:
        row = []
        for runs in samples:
            same = all(s[metric].keys() == runs[0][metric].keys() for s in runs)
            totals = [sum(s[metric].values()) for s in runs]
            row.append(f"{max(totals) / min(totals):.3f}" if same and min(totals) else "-")
        lines.append(f"| {metric} | " + " | ".join(row) + " |")
    for label, value in TYPING_RESOURCES.items():
        row = []
        for g in repeated.values():
            values = [value(c) for c in g]
            row.append(f"{max(values) / min(values):.3f}" if min(values) else "-")
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    return [*lines, ""]


def write_typing_csv(path: Path, cells: list[dict[str, Any]]) -> None:
    rows = []
    for c in cells:
        art, cfg, typed = c["artifacts"], c["config"], c["typed"]
        row = {
            "schema_version": c["schema_version"],
            "device_id": c["host"]["device_id"],
            "run": c["run"],
            "run_id": c["run_id"],
            "order": c["order"],
            "round": c["round"],
            "rounds": c["rounds"],
            "arm": c["arm"],
            "arm_count": c["arm_count"],
            "abnormal": c["abnormal"],
            "cpu_brand": c["host"]["cpu_brand"],
            "host_pid": c["host"]["pid"],
            "trace_verified": bool(c["traces"]),
            "trace_events": c["trace_events"],
            "engine": cfg["engine"] or "mini",
            "requested_backend": cfg["requested_backend"],
            "requested_threads": cfg["requested_threads"],
            "backend": cfg["backend"],
            "active_isa": cfg["active_isa"],
            "threads": cfg["threads"],
            "asset_mode": cfg["asset_mode"],
            "interval_ms": cfg["pace"]["interval_ms"],
            "seed": cfg["pace"]["seed"],
            "profile": cfg["profile"],
            "prediction": cfg["pred"],
            "packs": cfg["packs"],
            "rerank_mode": cfg["rerank_mode"],
            "warmup_keys": cfg["warmup_keys"],
            "dataset": art["dataset_name"],
            "layout": cfg["layout"],
            "output_script": cfg["script"],
            "commit_key": cfg["pace"]["commit_key"],
            "window_event": cfg["pace"].get("window_event", "in-context"),
            "learning": cfg["learning"],
            "sentences": art["script_rows"],
            "exact": sum(typed["exact_rows"]),
        }
        for metric, samples in typing_samples(c).items():
            d, key = dist_us(list(samples.values())), metric.replace(" ", "_").lower()
            row[f"{key}_count"] = d["count"]
            row[f"{key}_total_ms"] = f"{sum(samples.values()) / 1000:.3f}" if samples else None
            for p in ("p50", "p90", "p95", "max"):
                row[f"{key}_{p}_ms"] = f"{d[f'{p}_us'] / 1000:.3f}" if samples else None
        metrics = c["metrics"]
        completed = metrics["rerank_completed"] if metrics else None
        row["rerank_completed_count"] = completed["count"] if completed else None
        for p in ("p50", "p90", "p95", "max"):
            row[f"rerank_completed_{p}_ms"] = f"{completed[f'{p}_us'] / 1000:.3f}" if completed and completed["count"] else None
        for section, fields in (("rerank_counts", ("ran", "cancelled")), ("commit_wait", ("eligible", "timeouts"))):
            for key in fields:
                row[f"{section}_{key}"] = metrics[section][key] if metrics else None
        for label, value in TYPING_RESOURCES.items():
            key = label.replace(" (ms)", " ms").replace(" (MiB)", " mib").replace(" ", "_").lower()
            row[key] = f"{value(c):.2f}"
        for key in ("dataset", "script", "build", "data", "dnnl", "tinylm", "bigram"):
            row[f"{key}_sha256"] = art.get(f"{key}_sha256")
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def find_typing_folders(inputs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in inputs:
        if not p.is_dir():
            sys.exit(f"Typing directory not found: {p}")
        sub = sorted({c.parent for c in p.resolve().rglob("cell-*.json")})
        if not sub:
            sys.exit(f"No typing cells found in {p}")
        found.extend(sub)
    return sorted(set(found))


def load_typing_folder(folder: Path) -> list[dict[str, Any]]:
    cells = []
    for path in folder.glob("cell-*.json"):
        c = json.loads(path.read_text(encoding="utf-8"))
        if c["schema_version"] != TYPING_SCHEMA:
            raise ValueError("unsupported typing schema; rerun with the current kit to verify the backend and rounds")
        if not uint(c["order"]) or path.name != f"cell-{c['order']:02}-{c['arm']}.json":
            raise ValueError(f"cell identity does not match {path.name}")
        cells.append(c)
    if not cells:
        raise ValueError("no typing cells")
    cells.sort(key=lambda c: c["order"])
    first = cells[0]
    rounds, count = first["rounds"], first["arm_count"]
    if not uint(rounds) or not uint(count) or not 1 <= count <= 26 or rounds * count != len(cells):
        raise ValueError("incomplete rounds or missing arms")
    traced = all(c["config"]["engine"] is None for c in cells)
    tag = folder.parent.name if folder.name == f"{first['config']['pace']['interval_ms']}ms" else folder.name
    arms = {}
    for order, c in enumerate(cells, 1):
        turn, pos = divmod(order - 1, count)
        arm = chr(ord("a") + (count - pos - 1 if turn % 2 else pos))
        if (c["arm"] != arm or not uint(c["round"]) or c["round"] != turn + 1 or c["order"] != order
                or c["rounds"] != rounds or c["arm_count"] != count):
            raise ValueError(f"inconsistent round or arm at cell {order}")
        validate_typing_cell(c, traced)
        if (c["run_id"] != first["run_id"] or any(c["host"][k] != first["host"][k] for k in ("device_id", "cpu_brand", "cpu_slug"))
                or any(c["artifacts"][k] != first["artifacts"][k] for k in ("script_sha256", "dataset_sha256", "script_rows"))
                or any(c["config"][k] != first["config"][k] for k in ("pace", "warmup_keys", "profile", "layout", "script", "learning"))
                or list(map(len, c["typed"]["sentences"])) != list(map(len, first["typed"]["sentences"]))):
            raise ValueError(f"mixed devices, runs or scripts at cell {order}")
        baseline = arms.setdefault(arm, c)
        if why := refusal(baseline, c, set()):
            raise ValueError(f"arm {arm} changed across rounds: {why}")
        c["run"] = tag
        c["metrics"] = typing_host_summary(folder, c)
    mark_abnormal_runs(cells)
    return cells


def typing_arms(cells: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    arms = {}
    for c in cells:
        arms.setdefault(c["arm"], []).append(c)
    return arms


def device_key(cell: dict[str, Any]) -> tuple[str, str]:
    return cell["host"]["device_id"], cell["host"]["cpu_slug"]


def run_label(cell: dict[str, Any]) -> str:
    return f"{cell['host']['device_id']} / {cell['run']} [{cell['run_id']}]"


def render_typing_section(cells: list[dict[str, Any]], tested: set[str] | None) -> list[str]:
    first = cells[0]
    art, cfg = first["artifacts"], first["config"]
    pace = cfg["pace"]
    header = (
        f"`{art['dataset_name']}` {art['script_rows']} sentences (`{art['script_sha256'][:12]}`), "
        f"{pace['interval_ms']} ms per key, seed {pace['seed']}, profile=`{cfg['profile']}`, "
        f"{cfg['layout']}/{cfg['script']}, learning={cfg['learning']}, "
        f"{first['host']['cpu_brand']}"
    )
    lines = [f"## {run_label(first)}", "", header, ""]
    lines += [
        "Application latencies are p50 / p90 / p95 in ms from when each key was due, not physical input or display latency. "
        f"Window times measure {pace.get('window_event', 'in-context')} accessibility notification delivery. "
        f"Commit ({pace['commit_key']}) ends at service return. The last text change is observed only until the commit key begins. "
        "Finished rerank measures host job duration, excluding warm-up.",
        "",
    ]
    arms = typing_arms(cells)
    if not first["traces"]:
        lines += [
            "Untraced application measurements for all arms. Host settings, including Mini backend and threads, "
            "are requests, not trace-verified. Cross-engine comparisons include each kit's own models and lexicon.",
            "",
            "| Arm | Method | Data SHA-256 | TinyLM SHA-256 | Bigram SHA-256 |",
            "|---|---|---|---|---|",
        ]
        for name, group in arms.items():
            artifacts = group[0]["artifacts"]
            digests = " | ".join(f"`{artifacts[k][:12]}`" for k in ("data_sha256", "tinylm_sha256", "bigram_sha256"))
            lines.append(f"| {name.upper()} | {method_label(group[0]['config'])} | {digests} |")
        lines.append("")
    for c in cells:
        if c["abnormal"]:
            lines.append(f"- **Cell {c['order']} ({c['arm'].upper()}): {c['abnormal']}. Its arm is excluded from comparisons.**")
    lead = ["Order", "Round", "Arm", "Method"]
    numbers = [f"{name[0].upper()}{name[1:]} (n)" for name in (*TYPING_METRICS, "finished rerank")]
    numbers += ["Host CPU (ms)", "App CPU (ms)", "Host Load (ms)", "Peak Priv (MiB)", "WS / Peak WS (MiB)"]
    numbers += ["Reranks Cancelled", "Commit Timeouts", "Exact"]
    lines += ["", "| " + " | ".join([*lead, "T", "Mode", *numbers]) + " |"]
    lines.append("|---:|---:|---|---|---:|---|" + "---:|" * len(numbers))

    for c in cells:
        conf, typed, host = c["config"], c["typed"], c["metrics"]
        row = [c["order"], c["round"], c["arm"].upper(), f"`{method_label(conf)}`"]
        threads = conf["threads"] or (f"{conf['requested_threads']} requested" if conf["requested_threads"] else "-")
        row += [threads, conf["asset_mode"]]
        times = [dist_us(list(samples.values())) for samples in typing_samples(c).values()]
        for d in (*times, *([host["rerank_completed"]] if host else [])):
            row.append(f"{fmt_triple_ms(d)} ({d['count']})")
        cancelled = timeouts = "-"
        if host:
            counts, wait = host["rerank_counts"], host["commit_wait"]
            if counts["ran"]:
                cancelled = f"{counts['cancelled']}/{counts['ran']} ({counts['cancelled'] / counts['ran']:.1%})"
            if wait["eligible"]:
                timeouts = f"{wait['timeouts']}/{wait['eligible']}"
        else:
            row.append("-")
        memory = typed["host_memory"]
        row += [
            f"{typed['host_cpu_ms']:.0f}",
            f"{typed['app_cpu_ms']:.0f}",
            f"{c['host_load']['ms']:.0f}",
            f"{memory['peak_private_bytes'] / 1048576:.1f}",
            f"{memory['working_set_bytes'] / 1048576:.1f} / {memory['peak_working_set_bytes'] / 1048576:.1f}",
            cancelled,
            timeouts,
            f"{sum(typed['exact_rows'])}/{art['script_rows']}",
        ]
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    lines.append("")
    if len(arms) > 1:
        lines += compare_typing_arms(arms, tested)
    lines += typing_spread(arms)
    if len(cells) > 1:
        ids = [c["typed"]["commit_ids"] for c in cells]
        differ = [sum(x != y for x, y in zip(ids[0], other)) for other in ids]
        lines += [
            f"- **Cell {c['order']} ({c['arm'].upper()}) committed different text from cell 1 in {count} sentence(s).**"
            for c, count in zip(cells, differ) if count
        ] or ["Every cell committed the same text."]
    return lines


def compare_typing_runs(runs: list[list[dict[str, Any]]], tested: set[str] | None) -> list[str]:
    singletons = collections.defaultdict(dict)
    methods = collections.defaultdict(dict)
    for cells in runs:
        first = cells[0]
        if first["arm_count"] == 1:
            singletons[device_key(first)][run_label(first)] = cells
        for name, group in typing_arms(cells).items():
            c = group[0]
            cfg = c["config"]
            if c["traces"]:
                key = method_label(cfg), cfg["threads"], cfg["asset_mode"], c["artifacts"]["build_sha256"]
                methods[key][f"{run_label(c)} / {name.upper()}"] = group
    lines = []
    for arms in singletons.values():
        if len(arms) > 1:
            lines += compare_typing_arms(arms, tested)
    devices = {device_key(r[0]) for r in runs}
    if len(devices) > 1:
        lines += ["## Across devices", "", "Only the same verified method, threads, asset mode and build are compared.", ""]
        for (method, threads, mode, _), arms in methods.items():
            base_name, base = next(iter(arms.items()))
            others = {name: g for name, g in arms.items() if device_key(g[0]) != device_key(base[0])}
            if not others:
                lines += [f"- No matching device for {method}, {threads}T, {mode}.", ""]
                continue
            lines += [f"### {method}, {threads}T, {mode}", ""]
            lines += compare_typing_arms({base_name: base, **others}, {"cpu"} if tested is None else tested & {"cpu"})
    return lines


def summarize_typing_multi(
    folders: list[Path],
    tested: set[str] | None,
    md_out: Path | None,
    csv_out: Path | None,
) -> str:
    grouped = collections.defaultdict(list)
    seen = set()
    for folder in folders:
        try:
            cells = load_typing_folder(folder)
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            sys.exit(f"{folder}: invalid typing results: {exc}")
        first = cells[0]
        identity = first["host"]["device_id"], first["run_id"]
        if identity in seen:
            sys.exit(f"{folder}: duplicate typing run: {run_label(first)}")
        seen.add(identity)
        art, cfg, pace = first["artifacts"], first["config"], first["config"]["pace"]
        ctx = (art["dataset_name"], art["script_sha256"], art["script_rows"], pace["interval_ms"], pace["seed"], cfg["profile"])
        grouped[ctx].append((folder, cells))

    title = "# BopoMola Mini Typing Comparison"
    lines = [title, ""]
    all_cells = []
    for ctx, items in sorted(grouped.items(), key=lambda kv: (-kv[0][3], kv[0][0], kv[0][5])):
        for folder, cells in items:
            section = render_typing_section(cells, tested)
            if md_out is None and csv_out is None:
                report = "\n".join([title, "", *section, ""])
                (folder / "summary.md").write_text(report, encoding="utf-8", newline="\n")
                write_typing_csv(folder / "summary.csv", cells)
            lines += [*section, ""]
            all_cells.extend(cells)
        if len(items) > 1:
            comparisons = compare_typing_runs([cells for _, cells in items], tested)
            if comparisons:
                lines += [f"## {ctx[0]} ({ctx[1][:12]}), {ctx[3]} ms per key, seed {ctx[4]}, profile={ctx[5]}", ""]
                lines += comparisons

    report = "\n".join(lines).rstrip() + "\n"
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(report, encoding="utf-8", newline="\n")
    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        write_typing_csv(csv_out, all_cells)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze BopoMola Mini debug traces, measure TIP latency, and compare with shanjie-bench.")
    ap.add_argument("files", nargs="*", help="Trace JSONL file(s) or directory (defaults to latest in %%LOCALAPPDATA%%\\BopoMolaMini\\debug)")
    ap.add_argument("--chrome-trace", type=Path, help="Export Chrome/Perfetto trace JSON to this path")
    ap.add_argument("--json", type=Path, help="Write structured summary JSON (for host trace or --tip-live)")
    ap.add_argument("--label", default="", help="Label recorded in --json output and --tip-live window title")
    ap.add_argument("--top", type=int, default=8, help="Number of slowest events to display per category (default: 8)")
    ap.add_argument("--compare", nargs="+", metavar="PATH",
                    help="Compare shanjie-bench JSON/bundles, --json live summaries, and/or trace-*.jsonl files side by side")
    ap.add_argument("--md", type=Path, help="Write --compare or --typing Markdown report to FILE (default: stdout)")
    ap.add_argument("--csv", type=Path, help="Write --typing CSV rows to FILE")
    ap.add_argument("--prompt-file", type=Path, help="Reference prompt file shown in --tip-live window (supports dev302 format or plain lines)")
    ap.add_argument("--trace-dir", type=Path, help="Host DebugTrace directory paired automatically during --tip-live")
    ap.add_argument("--no-host-trace", action="store_true", help="Do not pair host DebugTrace events during --tip-live")
    ap.add_argument("--tip-live", action="store_true",
                    help="Measure TIP updates in a temporary editor, or in the command given last after --")
    ap.add_argument("--typing", nargs="+", type=Path, metavar="DIR",
                    help="Summarize one or more typing-bench result directories")
    ap.add_argument("--factor", action="append", choices=["cpu", "method", "threads", "asset_mode", "affinity", "build", "engine"],
                    help="What a comparison tests, if more than one thing differs (repeat for each)")
    argv, command = sys.argv[1:], []
    if "--" in argv:
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1 :]
    args = ap.parse_args(argv)
    if command and not args.tip_live:
        ap.error("a command after -- needs --tip-live")
    tested = set(args.factor) if args.factor else None
    sys.stdout.reconfigure(encoding="utf-8")

    if args.typing is not None:
        folders = find_typing_folders(args.typing)
        report = summarize_typing_multi(folders, tested, args.md, args.csv)
        if args.md:
            print(f"Wrote typing comparison report: {args.md}")
        else:
            print(report)
        return

    if args.compare is not None:
        if args.tip_live or args.chrome_trace:
            ap.error("--compare cannot be combined with --tip-live or --chrome-trace")
        rows = load_compare_rows(args.compare)
        if not rows:
            sys.exit("No valid benchmark or trace records found for --compare.")
        report = render_comparison(rows, tested)
        if args.md:
            args.md.parent.mkdir(parents=True, exist_ok=True)
            args.md.write_text(report, encoding="utf-8", newline="\n")
            print(f"Wrote comparison report: {args.md}")
        else:
            print(report)
        return

    if args.tip_live:
        if args.files or args.chrome_trace:
            ap.error("--tip-live takes its command after --, and no trace files or --chrome-trace")
        measure_tip(
            command,
            label=args.label or "tip-live",
            json_out=args.json,
            prompt_file=args.prompt_file,
            trace_dir=args.trace_dir,
            pair_host_trace=not args.no_host_trace,
        )
        return

    files = find_input_files(args.files)
    events = load_events(files)
    print_report(files, events, args.top)
    if args.json:
        label = args.label or (files[0].stem if len(files) == 1 else "live-trace")
        write_json_summary(args.json, summarize_host_events(events, label=label))
    if args.chrome_trace:
        export_chrome_trace(events, args.chrome_trace)


if __name__ == "__main__":
    main()
