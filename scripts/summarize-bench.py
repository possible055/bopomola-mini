#!/usr/bin/env python3
"""Aggregate shanjie-bench JSON bundles/runs across multiple CPUs and ISAs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def collect_json_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() == ".json":
            files.append(p)
        elif p.is_dir():
            bundles = sorted(p.rglob("*-bundle.json"))
            if bundles:
                files.extend(bundles)
            else:
                files.extend(sorted(p.rglob("*.json")))
        else:
            print(f"[WARN] Skipping missing path: {raw}", file=sys.stderr)
    return files


def load_records(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    hosts: dict[str, dict[str, Any]] = {}
    micro_runs: list[dict[str, Any]] = []
    replay_runs: list[dict[str, Any]] = []

    for p in paths:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Failed to parse {p}: {exc}", file=sys.stderr)
            continue
        kind = doc.get("kind")
        if kind == "bundle":
            h = doc.get("host")
            if h:
                hosts[h.get("cpu_slug", p.stem)] = h
            micro_runs.extend(doc.get("micro_runs", []))
            replay_runs.extend(doc.get("replay_runs", []))
        elif kind == "micro":
            if doc.get("host"):
                hosts[doc["host"].get("cpu_slug", p.stem)] = doc["host"]
            micro_runs.append(doc)
        elif kind == "replay":
            if doc.get("host"):
                hosts[doc["host"].get("cpu_slug", p.stem)] = doc["host"]
            replay_runs.append(doc)
        elif kind == "probe":
            if doc.get("host"):
                hosts[doc["host"].get("cpu_slug", p.stem)] = doc["host"]

    return list(hosts.values()), micro_runs, replay_runs


def method_label(cfg: dict[str, Any]) -> str:
    be = cfg.get("backend", "?")
    isa = cfg.get("active_isa") or cfg.get("requested_isa", "?")
    od_isa = cfg.get("onednn_max_isa")
    if be == "onednn":
        return f"onednn({od_isa})" if od_isa else "onednn"
    if be == "plain":
        return f"plain/{isa}"
    if be == "int8":
        return f"int8/{isa}"
    return f"{be}/{isa}"


def replay_measurement(run: dict[str, Any]) -> str:
    return run.get("measurement", "legacy-traced" if run.get("schema_version", 1) == 1 else "unknown")


def replay_context(run: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    art = run.get("artifacts", {})
    cfg = run.get("config", {})
    return (
        art.get("dataset_name", "?"),
        art.get("dataset_sha256", ""),
        cfg.get("profile", "?"),
        cfg.get("pred", "?"),
        cfg.get("packs", "?"),
        replay_measurement(run),
    )


def replay_context_label(context: tuple[str, ...]) -> str:
    name, dataset_sha, profile, pred, packs, measurement = context
    dataset = f"`{name}` (`{dataset_sha[:12]}`)" if dataset_sha else f"`{name}`"
    return f"{dataset}, profile=`{profile}`, pred=`{pred}`, packs=`{packs}`, `{measurement}`"


def matches_reference_output(run: dict[str, Any]) -> bool:
    c = run.get("correctness", {})
    if c.get("status") not in ("pass", "review") or c.get("output_exact") is not True:
        return False
    if c.get("pick_diffs") != 0 or c.get("commit_diffs") != 0:
        return False
    return replay_measurement(run) == "legacy-traced" or (
        c.get("candidate_cases", 0) > 0
        and c.get("candidate_order_diffs") == 0
        and c.get("candidate_commit_diffs") == 0
    )


def percent(value: Any) -> str:
    return f"{value:.2%}" if isinstance(value, (int, float)) else "-"


def check_artifact_consistency(replay_runs: list[dict[str, Any]], micro_runs: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    tl_hashes = {
        r.get("artifacts", {}).get("tinylm_sha256")
        for r in (replay_runs + micro_runs)
        if r.get("artifacts", {}).get("tinylm_sha256")
    }
    if len(tl_hashes) > 1:
        warnings.append(f"Multiple tinylm.sjtl SHA-256 values detected: {sorted(h[:12] for h in tl_hashes)}")

    bg_hashes = {
        r.get("artifacts", {}).get("bigram_sha256")
        for r in replay_runs
        if r.get("artifacts", {}).get("bigram_sha256")
    }
    if len(bg_hashes) > 1:
        warnings.append(f"Multiple bigram.sjlm SHA-256 values detected: {sorted(h[:12] for h in bg_hashes)}")

    ds_by_name: dict[str, set[str]] = defaultdict(set)
    for r in replay_runs:
        art = r.get("artifacts", {})
        if art.get("dataset_name") and art.get("dataset_sha256"):
            ds_by_name[art["dataset_name"]].add(art["dataset_sha256"])
    for name, hashes in sorted(ds_by_name.items()):
        if len(hashes) > 1:
            warnings.append(f"Dataset '{name}' has mismatched SHA-256 across runs: {sorted(h[:12] for h in hashes)}")
    return warnings


def mib(val: Any) -> float:
    return float(val or 0) / (1024.0 * 1024.0)


def build_markdown(
    hosts: list[dict[str, Any]],
    micro_runs: list[dict[str, Any]],
    replay_runs: list[dict[str, Any]],
    warnings: list[str],
) -> str:
    lines: list[str] = ["# BopoMola Mini CPU × ISA Benchmark Summary", ""]

    if warnings:
        lines.append("## Artifact Consistency Warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- **WARNING:** {w}")
        lines.append("")

    if hosts:
        lines.append("## 1. Tested CPUs & Topology")
        lines.append("")
        lines.append("| CPU | Cores (Phys/Log) | Hybrid (P/E) | L1d / L2 / L3 (KiB) | RAM (MiB) | ISA Flags |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for h in sorted(hosts, key=lambda x: x.get("cpu_brand", "")):
            isa = h.get("isa", {})
            flags = [k for k in ("avx2", "fma", "avxvnni", "avx512f", "avx512vl", "avx512vnni") if isa.get(k)]
            hybrid = f"yes ({h.get('p_cores', 0)}/{h.get('e_cores', 0)})" if h.get("has_hybrid") else "no"
            cache = f"{h.get('l1d_kb', 0)} / {h.get('l2_kb', 0)} / {h.get('l3_kb', 0)}"
            lines.append(
                f"| {h.get('cpu_brand', 'unknown')} | {h.get('physical_cores', 0)}/{h.get('logical_cores', 0)} "
                f"| {hybrid} | {cache} | {h.get('total_mem_mib', 0)} | {', '.join(flags) or 'scalar-only'} |"
            )
        lines.append("")

    if replay_runs:
        lines.append("## 2. Engine Replay Latency & Memory")
        lines.append("")
        lines.append("`untraced-engine` timings exclude tracing. Legacy traced runs use separate baselines.")
        lines.append("")
        grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for r in replay_runs:
            grouped[replay_context(r)].append(r)

        for context, runs in sorted(grouped.items()):
            lines.append(f"### Dataset: {replay_context_label(context)}")
            lines.append("")
            # Baseline per (cpu_slug, affinity, asset_mode): plain/avx2 1T, falling back to plain/scalar 1T.
            baseline_p50: dict[tuple[str, str, str], float] = {}
            for r in runs:
                cfg = r.get("config", {})
                if cfg.get("backend") == "plain" and cfg.get("threads") == 1:
                    k = (
                        r.get("host", {}).get("cpu_slug", "?"),
                        cfg.get("affinity", {}).get("spec", "auto"),
                        cfg.get("asset_mode", "speed"),
                    )
                    isa = cfg.get("active_isa", "")
                    p50 = float(r.get("metrics", {}).get("rerank_p50_median_ms", 0.0))
                    if p50 > 0.0 and (k not in baseline_p50 or isa == "avx2"):
                        baseline_p50[k] = p50

            lines.append(
                "| CPU | Affinity | Mode | Method | T | Rerank p50 (ms) | Rerank p95 (ms) | CV% | Speedup | Load (ms) | Peak Priv (MiB) | Trim Priv (MiB) | Reference Check (max \\|ΔLL\\|) |"
            )
            lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            runs_sorted = sorted(
                runs,
                key=lambda r: (
                    r.get("host", {}).get("cpu_brand", ""),
                    r.get("config", {}).get("affinity", {}).get("spec", ""),
                    r.get("config", {}).get("asset_mode", ""),
                    float(r.get("metrics", {}).get("rerank_p95_median_ms", 1e9)),
                ),
            )
            for r in runs_sorted:
                h = r.get("host", {})
                cfg = r.get("config", {})
                m = r.get("metrics", {})
                c = r.get("correctness", {})
                aff = cfg.get("affinity", {}).get("spec", "auto")
                mode = cfg.get("asset_mode", "?")
                p50 = float(m.get("rerank_p50_median_ms", 0.0))
                p95 = float(m.get("rerank_p95_median_ms", 0.0))
                cv = float(m.get("rerank_p50_cv_pct", 0.0))
                base = baseline_p50.get((h.get("cpu_slug", "?"), aff, mode))
                sp = f"{base / p50:.2f}x" if (base and p50 > 0.0) else "-"
                status = c.get("status", "?")
                max_d = c.get("max_abs_ll_diff")
                gate = f"{status} ({max_d:.1e})" if isinstance(max_d, (int, float)) else status
                lines.append(
                    f"| {h.get('cpu_brand', '?')} | {aff} | {mode} | `{method_label(cfg)}` | {cfg.get('threads', 1)} "
                    f"| {p50:.2f} | {p95:.2f} | {cv:.1f}% | {sp} | {float(m.get('load_ms', 0.0)):.1f} "
                    f"| {mib(m.get('mem_peak', {}).get('peak_private_bytes')):.1f} "
                    f"| {mib(m.get('mem_after_trim', {}).get('private_bytes')):.1f} | {gate} |"
                )
            lines.append("")

        scored_runs = [r for r in replay_runs if "accuracy" in r or "candidate_cases" in r.get("correctness", {})]
        if scored_runs:
            lines.append("## 3. Gold Accuracy & Candidate Verification")
            lines.append("")
            lines.append(
                "Exact and CER compare committed text with dataset gold. Candidate differences compare with the "
                "supplied reference; `-` means no result was reported."
            )
            lines.append("")
            lines.append(
                "| CPU | Affinity | Mode | Method | T | Replay | Gold Exact (matches/rows) | Gold CER | "
                "Lenient Exact (matches/rows) | Lenient CER | Variants SHA-256 | Candidate Cases | "
                "Order Diffs | Commit Diffs | Rerank Job Mismatches | Candidate Set Mismatches |"
            )
            lines.append("|---|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
            for r in scored_runs:
                art = r.get("artifacts", {})
                cfg = r.get("config", {})
                scores = r.get("accuracy", {})
                lenient = scores.get("lenient", {})
                exact = percent(scores.get("exact_rate"))
                lenient_exact = percent(lenient.get("exact_rate"))
                if "exact_matches" in scores:
                    exact += f" ({scores['exact_matches']}/{scores['rows']})"
                if "exact_matches" in lenient:
                    lenient_exact += f" ({lenient['exact_matches']}/{lenient['rows']})"
                c = r.get("correctness", {})
                lines.append(
                    f"| {r.get('host', {}).get('cpu_brand', '?')} | {cfg.get('affinity', {}).get('spec', 'auto')} "
                    f"| {cfg.get('asset_mode', '?')} | `{method_label(cfg)}` | {cfg.get('threads', 1)} "
                    f"| {replay_context_label(replay_context(r))} | {exact} | {percent(scores.get('cer'))} "
                    f"| {lenient_exact} | {percent(lenient.get('cer'))} | {(art.get('variants_sha256') or '-')[:12]} "
                    f"| {c.get('candidate_cases', '-')} | {c.get('candidate_order_diffs', '-')} "
                    f"| {c.get('candidate_commit_diffs', '-')} | {c.get('rerank_job_mismatches', '-')} "
                    f"| {c.get('candidate_set_mismatches', '-')} |"
                )
            lines.append("")

        lines.append("## 4. Rerank Diagnostics (TinyLMTraceStats)")
        lines.append("")
        lines.append("For `untraced-engine` runs these diagnostics come from a separate pass, not the timing sample.")
        lines.append("")
        lines.append(
            "| CPU | Affinity | Mode | Method | T | Replay | Observed Kernel | Linear GEMM % | Logits GEMM % | Q8 Read % | GELU % | Attn % | Dual Calls (Lin/Log) |"
        )
        lines.append("|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
        for r in sorted(
            replay_runs,
            key=lambda x: (
                x.get("host", {}).get("cpu_brand", ""),
                x.get("config", {}).get("affinity", {}).get("spec", ""),
                x.get("config", {}).get("asset_mode", ""),
                method_label(x.get("config", {})),
                x.get("config", {}).get("threads", 1),
            ),
        ):
            cfg = r.get("config", {})
            tr = r.get("diagnostics", {}).get("rerank_trace")
            if tr is None:
                tr = r.get("metrics", {}).get("trace_last_round")
            if not tr:
                continue
            lin = float(tr.get("linear_gemm_us", 0))
            log = float(tr.get("logits_gemm_us", 0))
            q8 = float(tr.get("linear_q8_read_us", 0) + tr.get("logits_q8_read_us", 0))
            gelu = float(tr.get("gelu_us", 0))
            attn = float(tr.get("attn_us", 0))
            other = float(tr.get("emb_us", 0) + tr.get("layernorm_us", 0) + tr.get("softmax_us", 0))
            tot = max(lin + log + q8 + gelu + attn + other, 1.0)
            obs = ",".join(tr.get("observed_kernels", [])) or "-"
            dual = f"{tr.get('dual_linear_calls', 0)}/{tr.get('dual_logits_calls', 0)}"
            lines.append(
                f"| {r.get('host', {}).get('cpu_brand', '?')} | {cfg.get('affinity', {}).get('spec', 'auto')} "
                f"| {cfg.get('asset_mode', '?')} | `{method_label(cfg)}` | {cfg.get('threads', 1)} "
                f"| {replay_context_label(replay_context(r))} | `{obs}` "
                f"| {100*lin/tot:.1f}% | {100*log/tot:.1f}% | {100*q8/tot:.1f}% | {100*gelu/tot:.1f}% "
                f"| {100*attn/tot:.1f}% | {dual} |"
            )
        lines.append("")

        lines.append("## 5. Recommended Deployment Configurations")
        lines.append("")
        lines.append(
            "Recommendations require matching the supplied replay reference. For untraced runs they also require "
            "matching candidate order and commits on the candidate cases. Gold accuracy is shown separately."
        )
        lines.append("")
        lines.append(
            "| CPU | Affinity | Replay | Fastest Exact-Output (p95 / p50) | Fastest LL `pass` (p95 / p50) | Lowest-Memory Exact-Output (Peak Priv / p95) | Best Exact Plain (p95) |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        rec_groups: dict[tuple[str, str, str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
        for r in replay_runs:
            key = (
                r.get("host", {}).get("cpu_brand", "?"),
                r.get("host", {}).get("cpu_slug", "?"),
                r.get("config", {}).get("affinity", {}).get("spec", "auto"),
                replay_context(r),
            )
            rec_groups[key].append(r)
        for (cpu_name, _, aff, context), grp in sorted(rec_groups.items()):
            context_label = replay_context_label(context)
            exact = [r for r in grp if matches_reference_output(r)]
            strict = [r for r in exact if r.get("correctness", {}).get("status") == "pass"]
            if not exact:
                lines.append(f"| {cpu_name} | {aff} | {context_label} | *(no verified exact-output run)* | - | - | - |")
                continue
            fastest_any = min(
                exact,
                key=lambda r: (
                    float(r["metrics"]["rerank_p95_median_ms"]),
                    float(r["metrics"]["rerank_p50_median_ms"]),
                ),
            )
            fastest_strict = (
                min(
                    strict,
                    key=lambda r: (
                        float(r["metrics"]["rerank_p95_median_ms"]),
                        float(r["metrics"]["rerank_p50_median_ms"]),
                    ),
                )
                if strict
                else None
            )
            low_mem = min(
                exact,
                key=lambda r: (
                    int(r["metrics"]["mem_peak"]["peak_private_bytes"]),
                    float(r["metrics"]["rerank_p95_median_ms"]),
                ),
            )
            plains = [r for r in strict if r.get("config", {}).get("backend") == "plain"]
            best_plain = (
                min(plains, key=lambda r: float(r["metrics"]["rerank_p95_median_ms"])) if plains else None
            )
            f_cfg, f_m = fastest_any["config"], fastest_any["metrics"]
            f_st = fastest_any.get("correctness", {}).get("status", "")
            f_tag = " [review]" if f_st == "review" else ""
            f_str = f"`{method_label(f_cfg)}` {f_cfg['threads']}T/{f_cfg['asset_mode']} ({f_m['rerank_p95_median_ms']:.2f} / {f_m['rerank_p50_median_ms']:.2f} ms){f_tag}"
            if fastest_strict:
                s_cfg, s_m = fastest_strict["config"], fastest_strict["metrics"]
                s_str = f"`{method_label(s_cfg)}` {s_cfg['threads']}T/{s_cfg['asset_mode']} ({s_m['rerank_p95_median_ms']:.2f} / {s_m['rerank_p50_median_ms']:.2f} ms)"
            else:
                s_str = "-"
            l_cfg, l_m = low_mem["config"], low_mem["metrics"]
            l_str = f"`{method_label(l_cfg)}` {l_cfg['threads']}T/{l_cfg['asset_mode']} ({mib(l_m['mem_peak']['peak_private_bytes']):.1f} MiB / {l_m['rerank_p95_median_ms']:.2f} ms)"
            if best_plain:
                p_cfg, p_m = best_plain["config"], best_plain["metrics"]
                p_str = f"`{method_label(p_cfg)}` {p_cfg['threads']}T ({p_m['rerank_p95_median_ms']:.2f} ms)"
            else:
                p_str = "-"
            lines.append(f"| {cpu_name} | {aff} | {context_label} | {f_str} | {s_str} | {l_str} | {p_str} |")
        lines.append("")

    if micro_runs:
        lines.append("## 6. Kernel Microbench Highlights (m = 1, 8, 32)")
        lines.append("")
        lines.append("| CPU | Affinity | Method | T | Op | m | Median (µs) | CV% | GFLOP/s | Weight BW (GB/s) |")
        lines.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|")
        for r in sorted(
            micro_runs,
            key=lambda x: (
                x.get("host", {}).get("cpu_brand", ""),
                x.get("config", {}).get("affinity", {}).get("spec", ""),
                method_label(x.get("config", {})),
                x.get("config", {}).get("threads", 1),
            ),
        ):
            cfg = r.get("config", {})
            for c in r.get("metrics", {}).get("cases", []):
                if c.get("m") not in (1, 8, 32):
                    continue
                lines.append(
                    f"| {r.get('host', {}).get('cpu_brand', '?')} | {cfg.get('affinity', {}).get('spec', 'auto')} "
                    f"| `{method_label(cfg)}` | {cfg.get('threads', 1)} | `{c.get('op')}` | {c.get('m')} "
                    f"| {float(c.get('median_us', 0.0)):.1f} | {float(c.get('cv_pct', 0.0)):.1f}% "
                    f"| {float(c.get('gflops', 0.0)):.2f} | {float(c.get('weight_bw_gb_s', 0.0)):.2f} |"
                )
        lines.append("")

    return "\n".join(lines)


def write_csv(path: Path, replay_runs: list[dict[str, Any]]) -> None:
    score_fields = ("rows", "exact_matches", "exact_rate", "char_errors", "gold_chars", "cer")
    candidate_fields = (
        "candidate_cases",
        "candidate_order_diffs",
        "candidate_commit_diffs",
        "rerank_job_mismatches",
        "candidate_set_mismatches",
    )
    fields = [
        "cpu_brand",
        "cpu_slug",
        "affinity",
        "dataset",
        "profile",
        "pred",
        "asset_mode",
        "backend",
        "requested_isa",
        "active_isa",
        "onednn_max_isa",
        "threads",
        "load_ms",
        "rerank_p50_median_ms",
        "rerank_p95_median_ms",
        "rerank_p50_cv_pct",
        "key_p95_us",
        "peak_private_mib",
        "trim_private_mib",
        "correctness_status",
        "max_abs_ll_diff",
        "pick_diffs",
        "commit_diffs",
        "measurement",
        "dataset_sha256",
        "packs",
        "variants_sha256",
        *(f"strict_{key}" for key in score_fields),
        *(f"lenient_{key}" for key in score_fields),
        *candidate_fields,
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in replay_runs:
            h = r.get("host", {})
            art = r.get("artifacts", {})
            cfg = r.get("config", {})
            m = r.get("metrics", {})
            c = r.get("correctness", {})
            scores = r.get("accuracy", {})
            lenient = scores.get("lenient", {})
            w.writerow(
                {
                    "cpu_brand": h.get("cpu_brand", ""),
                    "cpu_slug": h.get("cpu_slug", ""),
                    "affinity": cfg.get("affinity", {}).get("spec", "auto"),
                    "dataset": art.get("dataset_name", ""),
                    "profile": cfg.get("profile", ""),
                    "pred": cfg.get("pred", ""),
                    "asset_mode": cfg.get("asset_mode", ""),
                    "backend": cfg.get("backend", ""),
                    "requested_isa": cfg.get("requested_isa", ""),
                    "active_isa": cfg.get("active_isa", ""),
                    "onednn_max_isa": cfg.get("onednn_max_isa") or "",
                    "threads": cfg.get("threads", 1),
                    "load_ms": f"{float(m.get('load_ms', 0.0)):.3f}",
                    "rerank_p50_median_ms": f"{float(m.get('rerank_p50_median_ms', 0.0)):.3f}",
                    "rerank_p95_median_ms": f"{float(m.get('rerank_p95_median_ms', 0.0)):.3f}",
                    "rerank_p50_cv_pct": f"{float(m.get('rerank_p50_cv_pct', 0.0)):.2f}",
                    "key_p95_us": m.get("key_latency", {}).get("p95_us", 0),
                    "peak_private_mib": f"{mib(m.get('mem_peak', {}).get('peak_private_bytes')):.2f}",
                    "trim_private_mib": f"{mib(m.get('mem_after_trim', {}).get('private_bytes')):.2f}",
                    "correctness_status": c.get("status", ""),
                    "max_abs_ll_diff": c.get("max_abs_ll_diff", ""),
                    "pick_diffs": c.get("pick_diffs", ""),
                    "commit_diffs": c.get("commit_diffs", ""),
                    "measurement": replay_measurement(r),
                    "dataset_sha256": art.get("dataset_sha256", ""),
                    "packs": cfg.get("packs", ""),
                    "variants_sha256": art.get("variants_sha256", ""),
                    **{f"strict_{key}": scores.get(key, "") for key in score_fields},
                    **{f"lenient_{key}": lenient.get(key, "") for key in score_fields},
                    **{key: c.get(key, "") for key in candidate_fields},
                }
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize shanjie-bench JSON results across CPUs and ISAs.")
    ap.add_argument("inputs", nargs="+", help="JSON files or directories containing shanjie-bench results")
    ap.add_argument("--md", type=Path, help="Write Markdown summary to FILE (default: stdout)")
    ap.add_argument("--csv", type=Path, help="Write flat CSV of replay rows to FILE")
    args = ap.parse_args()

    files = collect_json_files(args.inputs)
    if not files:
        print("error: no JSON result files found", file=sys.stderr)
        return 1

    hosts, micro_runs, replay_runs = load_records(files)
    if not hosts and not micro_runs and not replay_runs:
        print("error: no valid shanjie-bench records loaded", file=sys.stderr)
        return 1

    warnings = check_artifact_consistency(replay_runs, micro_runs)
    md = build_markdown(hosts, micro_runs, replay_runs, warnings)

    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md, encoding="utf-8", newline="\n")
    else:
        print(md)

    if args.csv:
        write_csv(args.csv, replay_runs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
