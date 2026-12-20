#!/usr/bin/env python3
"""Analyze BopoMola Mini host debug trace JSONL files and optionally export Chrome/Perfetto trace."""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Any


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
    # Earlier trace formats also stored plaintext inside rerank stretches.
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


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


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
        f"n={len(vals)}  p50={fmt_us(pct(vals, 0.50))}  p95={fmt_us(pct(vals, 0.95))}  "
        f"p99={fmt_us(pct(vals, 0.99))}  max={fmt_us(max(vals))}  sum={fmt_us(sum(vals))}"
    )


def fmt_mib(b: float) -> str:
    return f"{b / (1024 * 1024):.2f} MiB"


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
        print(
            f"Session: pid={s.get('pid')}  mode={s.get('asset_mode')}  kernel={s.get('kernel')}  "
            f"layout={s.get('layout')}  pred={s.get('prediction')}  rerank={s.get('rerank')} "
            f"(lvl={s.get('rerank_level')})  profile_mode={s.get('profile_mode')}"
        )

    dropped_max = max((e.get("dropped_events", 0) for e in events), default=0)
    if dropped_max:
        print(f"[warn] dropped trace events due to full channel: {dropped_max}")

    ev_counts = ", ".join(f"{k}={len(v)}" for k, v in sorted(by_ev.items()))
    print(f"Event counts: {ev_counts}")

    # Foreground keys
    keys = by_ev.get("key", [])
    print("\n--- 1. Foreground Keystrokes ---")
    if keys:
        print(f"  total:      {fmt_stats_us([e['dur_us'] for e in keys])}")
        print(f"  engine_key: {fmt_stats_us([e['engine_key_us'] for e in keys])}")
        print(f"  lock_wait:  {fmt_stats_us([e['lock_wait_us'] for e in keys])}")
        print(f"  finalize:   {fmt_stats_us([e['finalize_us'] for e in keys])}")
        print(f"  cpu_us:     {fmt_stats_us([e['cpu_us'] for e in keys])}")
        io_sum = sum(e.get("io_read_bytes_delta", 0) for e in keys)
        print(f"  io_read: {fmt_mib(io_sum)}")

        waits = [e for e in keys if e.get("should_wait_rerank")]
        print("\n--- 2. Commit Wait for Rerank (100 ms budget) ---")
        if waits:
            waited_nonzero = [e for e in waits if e.get("wait_rerank_us", 0) > 0]
            timeouts = sum(1 for e in waits if e.get("wait_rerank_timed_out"))
            applied = sum(1 for e in waits if e.get("wait_rerank_applied"))
            print(f"  eligible_commits={len(waits)}  actually_waited={len(waited_nonzero)}  applied={applied}")
            print(f"  timeouts(>=100ms)={timeouts} ({timeouts * 100.0 / len(waits):.1f}%)")
            print(f"  wait_us (all):     {fmt_stats_us([e['wait_rerank_us'] for e in waits])}")
            if waited_nonzero:
                print(f"  wait_us (waited):  {fmt_stats_us([e['wait_rerank_us'] for e in waited_nonzero])}")
        else:
            print("  (none)")
    else:
        print("  (no key events)")

    # Rerank jobs
    r_jobs = by_ev.get("rerank_job", [])
    r_drop = by_ev.get("rerank_dropped", [])
    print("\n--- 3. Semantic Rerank Jobs ---")
    if r_jobs or r_drop:
        outcomes = collections.Counter(e.get("outcome", "?") for e in r_jobs)
        drop_reasons = collections.Counter(e.get("reason", "?") for e in r_drop)
        total_scheduled = len(r_jobs) + len(r_drop)
        kept = outcomes.get("done_kept", 0)
        print(
            f"  scheduled={total_scheduled}  dropped_in_queue={len(r_drop)} {dict(drop_reasons)}  "
            f"ran={len(r_jobs)} {dict(outcomes)}  kept_ratio={kept * 100.0 / max(1, total_scheduled):.1f}%"
        )
        if r_jobs:
            print(f"  dur_us:        {fmt_stats_us([e['dur_us'] for e in r_jobs])}")
            cancelled_durs = [e["dur_us"] for e in r_jobs if e.get("outcome") == "cancelled"]
            if cancelled_durs:
                print(f"  cancelled_dur: {fmt_stats_us(cancelled_durs)}")
            latencies = [e["cancel_latency_us"] for e in r_jobs if "cancel_latency_us" in e]
            if latencies:
                print(f"  cancel_latency: {fmt_stats_us(latencies)}")
            print(f"  queue_wait_us: {fmt_stats_us([e['queue_wait_us'] for e in r_jobs])}")
            print(f"  cpu_us:        {fmt_stats_us([e['cpu_us'] for e in r_jobs])}")
            print(
                f"  io_read: {fmt_mib(sum(e.get('io_read_bytes_delta', 0) for e in r_jobs))}  "
                f"page_faults: {sum(e.get('page_faults_delta', 0) for e in r_jobs)}"
            )
            stretches = [st for e in r_jobs for st in e.get("stretches", [])]
            if stretches:
                ran_m = sum(1 for st in stretches if st.get("model_ran"))
                changed = sum(1 for st in stretches if st.get("changed_pick"))
                print(
                    f"  stretches={len(stretches)}  model_ran={ran_m} ({ran_m * 100.0 / len(stretches):.1f}%)  "
                    f"changed_pick={changed} ({changed * 100.0 / len(stretches):.1f}%)"
                )
                tls = [st["tinylm"] for st in stretches if "tinylm" in st]
                if tls:
                    print_tinylm_breakdown("rerank", tls)
    else:
        print("  (none)")

    # Prediction jobs
    p_jobs = by_ev.get("pred_job", [])
    p_drop = by_ev.get("pred_dropped", [])
    print("\n--- 4. Prediction Jobs ---")
    if p_jobs or p_drop:
        outcomes = collections.Counter(e.get("outcome", "?") for e in p_jobs)
        drop_reasons = collections.Counter(e.get("reason", "?") for e in p_drop)
        total_scheduled = len(p_jobs) + len(p_drop)
        print(
            f"  scheduled={total_scheduled}  dropped_in_queue={len(p_drop)} {dict(drop_reasons)}  "
            f"ran={len(p_jobs)} {dict(outcomes)}"
        )
        if p_jobs:
            print(f"  dur_us:        {fmt_stats_us([e['dur_us'] for e in p_jobs])}")
            print(f"  index_scan_us: {fmt_stats_us([e.get('index_scan_us', 0) for e in p_jobs])}")
            print(f"  model_score:   {fmt_stats_us([e.get('model_score_us', 0) for e in p_jobs])}")
            print(f"  cpu_us:        {fmt_stats_us([e['cpu_us'] for e in p_jobs])}")
            print(f"  io_read:       {fmt_mib(sum(e.get('io_read_bytes_delta', 0) for e in p_jobs))}")
            skips = collections.Counter(e.get("model_skip_reason", "?") for e in p_jobs)
            print(f"  model_skip_reason: {dict(skips)}")
            tls = [e["tinylm"] for e in p_jobs if "tinylm" in e]
            if tls:
                print_tinylm_breakdown("pred", tls)
    else:
        print("  (none)")

    # Polls & other host events
    polls = by_ev.get("poll", [])
    if polls:
        print("\n--- 5. TIP Polls ---")
        res_c = collections.Counter(e.get("result", "?") for e in polls)
        app_c = collections.Counter(e.get("applied_kind", "none") for e in polls)
        print(f"  count={len(polls)}  results={dict(res_c)}  applied={dict(app_c)}")
        print(f"  dur_us: {fmt_stats_us([e['dur_us'] for e in polls])}")

    # Process resources trajectory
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

    # Slowest events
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
            # Sub-spans for key wait & engine_key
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
            # Sub-spans for pred_job scan vs model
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
            # Sub-spans for rerank stretches & TinyLM passes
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze BopoMola Mini debug trace JSONL files.")
    ap.add_argument("files", nargs="*", help="Trace JSONL file(s) or directory (defaults to latest in %LOCALAPPDATA%\\BopoMolaMini\\debug)")
    ap.add_argument("--chrome-trace", type=Path, help="Export Chrome/Perfetto trace JSON to this path")
    ap.add_argument("--top", type=int, default=8, help="Number of slowest events to display per category (default: 8)")
    args = ap.parse_args()

    files = find_input_files(args.files)
    events = load_events(files)
    print_report(files, events, args.top)
    if args.chrome_trace:
        export_chrome_trace(events, args.chrome_trace)


if __name__ == "__main__":
    main()
