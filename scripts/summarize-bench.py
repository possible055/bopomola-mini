#!/usr/bin/env python3
"""Aggregate shanjie-bench JSON bundles/runs across multiple CPUs and ISAs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from bench_compare import REPLAY_SCHEMA, fmt_over_100ms, method_label, paired_replay, refusal, rerank_jobs, run_source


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
            raise SystemExit(f"Missing input: {raw}")
    return sorted({p.resolve() for p in files})


def load_records(
    paths: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    hosts: dict[str, dict[str, Any]] = {}
    micro_runs: list[dict[str, Any]] = []
    replay_runs: list[dict[str, Any]] = []
    live_runs: list[dict[str, Any]] = []

    sources: dict[str, Path] = {}
    for p in paths:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Cannot read {p}: {exc}") from exc
        kind = doc.get("kind")
        if kind in ("probe", "bundle", "micro", "replay"):
            source = run_source(p, sources)
            if doc.get("host"):
                doc["host"]["run_source"] = source
                hosts[source] = doc["host"]
        if kind == "bundle":
            if doc.get("failures"):
                tags = ", ".join(f["tag"] for f in doc["failures"])
                raise SystemExit(f"Incomplete benchmark {p}: failed cells: {tags}")
            if not doc.get("micro_runs") and not doc.get("replay_runs"):
                raise SystemExit(f"No measured cells in {p}")
            for r in doc["micro_runs"] + doc["replay_runs"]:
                r["host"]["run_source"] = source
            for candidate in doc.get("candidates", []):
                if not candidate["supported"]:
                    print(f"[SKIP] {source}: {candidate['backend']}/{candidate['isa']}: {candidate['reason']}", file=sys.stderr)
            micro_runs.extend(doc.get("micro_runs", []))
            replay_runs.extend(doc.get("replay_runs", []))
        elif kind == "micro":
            micro_runs.append(doc)
        elif kind == "replay":
            replay_runs.append(doc)
        elif kind in ("live_trace", "live_session"):
            live_runs.append(doc)

    for r in replay_runs:
        if r.get("schema_version") != REPLAY_SCHEMA:
            raise SystemExit("Incompatible replay schema; rerun with the current kit")
        source = r["host"]["run_source"]
        metrics = r["metrics"]
        count = metrics["rerank_latency"]["count"]
        jobs = metrics["rerank_jobs"]
        if len(jobs) != count or len(rerank_jobs(r)) != count:
            raise SystemExit(f"{source}: duplicate or missing rerank samples")
        for key in ("rerank_total_ms", "key_total_ms", "wall_ms", "cpu_ms"):
            value = metrics[key]["median"]
            if value is None or not math.isfinite(value) or value < 0:
                raise SystemExit(f"{source}: unavailable or invalid {key}")
            passes = metrics[key]["passes"]
            if not passes or len(passes) != r["config"]["measured_runs"]:
                raise SystemExit(f"{source}: incomplete measurement of {key}")
            if any(v is None or not math.isfinite(v) or v < 0 for v in passes) or not math.isclose(
                value, statistics.median(passes), abs_tol=1e-6
            ):
                raise SystemExit(f"{source}: inconsistent measurement of {key}")
    return list(hosts.values()), micro_runs, replay_runs, live_runs


def run_label(host: dict[str, Any]) -> str:
    return f"{host['cpu_brand']} ({host['run_source']})"


def replay_context(run: dict[str, Any]) -> tuple[Any, ...]:
    art = run["artifacts"]
    cfg = run["config"]
    return (
        art["dataset_name"],
        art["script_sha256"],
        art["script_rows"],
        cfg["rerank_mode"] + (" (uncached)" if cfg.get("rerank_cache") is False else ""),
        cfg["profile"],
        cfg["pred"],
        cfg["packs"],
        run["measurement"],
        cfg.get("layout", "zhuyin"),
        cfg.get("script", "zh-Hant"),
    )


def replay_context_label(context: tuple[Any, ...]) -> str:
    name, script_sha, rows, rerank, profile, pred, packs, measurement, layout, script = context
    return (
        f"`{name}` {rows} sentences (`{script_sha[:12]}`), rerank=`{rerank}`, profile=`{profile}`, "
        f"pred=`{pred}`, packs=`{packs}`, `{measurement}`, `{layout}/{script}`"
    )


def matches_reference_output(run: dict[str, Any]) -> bool:
    c = run.get("correctness", {})
    if not run["metrics"]["rerank_jobs"] or c.get("candidate_cases", 0) == 0 or refusal(run, run):
        return False
    if c.get("status") == "reference":
        return c.get("nan_count", 0) == 0
    return c.get("status") in ("pass", "review") and c.get("output_exact") is True


def total_ms(run: dict[str, Any], name: str = "rerank_total_ms") -> float:
    return float(run["metrics"][name]["median"])


def mean_rerank_ms(run: dict[str, Any]) -> float:
    return total_ms(run) / run["metrics"]["rerank_latency"]["count"]


def ratio_cell(base: dict[str, Any] | None, run: dict[str, Any], tested: set[str]) -> str:
    """Total and median per-job time of `run` as multiples of `base`."""
    if base is None:
        return "-"
    result = paired_replay(base, run, tested)
    if isinstance(result, str):
        return f"n/a: {result}"
    if base is run:
        return "1.00 (base)"
    return f"{result['total_ratio']:.2f} / {result['median_ratio']:.2f}"


def percent(value: Any) -> str:
    return f"{value:.2%}" if isinstance(value, (int, float)) else "-"


def check_artifact_consistency(replay_runs: list[dict[str, Any]], micro_runs: list[dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    mini = [r for r in replay_runs if not r["config"].get("engine")]
    tl_hashes = {
        r.get("artifacts", {}).get("tinylm_sha256")
        for r in (mini + micro_runs)
        if r.get("artifacts", {}).get("tinylm_sha256")
    }
    if len(tl_hashes) > 1:
        warnings.append(f"Multiple tinylm.sjtl SHA-256 values detected: {sorted(h[:12] for h in tl_hashes)}")

    bg_hashes = {
        r.get("artifacts", {}).get("bigram_sha256")
        for r in mini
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


def fmt_ms_us(us: Any) -> str:
    if not isinstance(us, (int, float)) or us <= 0:
        return "-"
    return f"{us / 1000.0:.3f}" if us < 100 else f"{us / 1000.0:.2f}"


def fmt_pair_ms_us(bucket: dict[str, Any], a: str = "p50_us", b: str = "p95_us") -> str:
    if not bucket or not bucket.get("count"):
        return "-"
    return f"{fmt_ms_us(bucket.get(a))} / {fmt_ms_us(bucket.get(b))}"


def text_differences(base: dict[str, Any], run: dict[str, Any]) -> str:
    """Sentences committed differently, and how many of them only one side got right."""
    a, b = base["accuracy"], run["accuracy"]
    rows = [i for i, (x, y) in enumerate(zip(a["commit_ids"], b["commit_ids"])) if x != y]
    gained = sum(b["exact_rows"][i] > a["exact_rows"][i] for i in rows)
    lost = sum(b["exact_rows"][i] < a["exact_rows"][i] for i in rows)
    return f"{len(rows)} (+{gained} / -{lost})"


def validate_upstream_row(run: dict[str, Any]) -> None:
    label = f"{run_label(run['host'])}: {method_label(run['config'])}"
    if why := refusal(run, run):
        raise SystemExit(f"{label}: {why}")
    if run["config"].get("engine") and not run["artifacts"].get("lexicon_sha256"):
        raise SystemExit(f"{label}: missing upstream lexicon identity")
    metrics = run["metrics"]
    if total_ms(run, "wall_ms") <= 0 or not metrics["rerank_latency"]["count"] or not metrics["key_latency"]["count"]:
        raise SystemExit(f"{label}: empty replay")
    rows = run["artifacts"]["script_rows"]
    scores = run["accuracy"]
    if (
        rows <= 0 or scores["rows"] != rows or len(scores["commit_ids"]) != rows
        or len(scores["exact_rows"]) != rows or any(v not in (0, 1) for v in scores["exact_rows"])
        or sum(scores["exact_rows"]) != scores["exact_matches"]
        or not math.isclose(scores["exact_rate"], scores["exact_matches"] / rows, abs_tol=1e-6)
        or scores["gold_chars"] <= 0 or scores["char_errors"] < 0
        or not math.isclose(scores["cer"], scores["char_errors"] / scores["gold_chars"], abs_tol=1e-6)
    ):
        raise SystemExit(f"{label}: inconsistent replay accuracy")


def upstream_section(replay_runs: list[dict[str, Any]]) -> list[str]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in replay_runs:
        grouped[(run_label(r["host"]), r["config"]["affinity"]["spec"], *replay_context(r))].append(r)
    lines = ["## 8. Upstream Comparison", ""]
    lines.append(
        "Whole-system wall time covers one replay pass (keys, synchronous reranking and applying results), "
        "excluding load. Times are medians across passes; ms/sentence divides pass wall time by sentence count. "
        "Build and data IDs are SHA-256 prefixes. Gold Exact and CER use strict committed text."
    )
    lines.append("")
    lines.append(
        "Wall speedup = same-mode baseline / row (>1 is faster). Engines may use different models, lexicons, "
        "thread counts and numbers of jobs, so this is not an isolated code speedup. "
        "Paired rerank times require matching models, data and job positions, not verified candidate equality "
        "across engines. They show row / baseline (total / median per job, <1 is faster). Different Text counts changed sentences "
        "(+ only the row got right / - only the baseline got right). Repeats use the first run as baseline."
    )
    lines.append("")
    identities = {}
    for (cpu, affinity, *context), runs in sorted(grouped.items()):
        upstream = [r for r in runs if r["config"].get("engine")]
        if not upstream:
            continue
        bases = {}
        for r in runs:
            validate_upstream_row(r)
            cfg, art = r["config"], r["artifacts"]
            version = cfg.get("engine")
            identity = tuple(art.get(f"{k}_sha256") for k in ("build", "data", "tinylm", "bigram", "lexicon"))
            key = (r["host"]["run_source"], version or art["build_sha256"])
            if identities.setdefault(key, identity) != identity:
                raise SystemExit(f"{cpu}: mixed builds or data for {version or 'Mini'}")
            if version:
                bases.setdefault((version, cfg["asset_mode"]), r)
        lines.append(f"### {cpu}, affinity=`{affinity}`, {replay_context_label(tuple(context))}")
        lines.append("")
        text = ["Engine", "Mode", "Build / Data"]
        numbers = ["T", "Jobs", "Pass Wall (ms)", "Wall CV%", "ms/sentence", "Pass CPU (ms)", "Gold Exact", "Gold CER"]
        numbers += ["Key Total (ms)", "Rerank Total (ms)", "Rerank CV%", "Rerank Mean (ms)", "Rerank p50 / p90 / p95 / p99 (ms)", "Key p95 / p99 (ms)"]
        numbers += [">=100ms", "Load (ms)", "Peak Priv (MiB)", "WS / Peak WS (MiB)"]
        lines.append("| " + " | ".join([*text, *numbers]) + " |")
        lines.append("|" + "---|" * len(text) + "---:|" * len(numbers))
        comparisons = []
        mini = [r for r in runs if not r["config"].get("engine")]
        for r in upstream + sorted(mini, key=lambda r: total_ms(r, "wall_ms")):
            cfg, m, lat = r["config"], r["metrics"], r["metrics"]["rerank_latency"]
            art, scores = r["artifacts"], r["accuracy"]
            wall = total_ms(r, "wall_ms")
            name = cfg.get("engine") or f"Mini {method_label(cfg)}"
            mode = cfg["asset_mode"]
            row = [
                f"`{name}`",
                mode,
                f"`{art['build_sha256'][:12]}` / `{art['data_sha256'][:12]}`",
                cfg["threads"],
                lat["count"],
                f"{wall:.2f}",
                f"{m['wall_ms']['cv_pct']:.1f}%",
                f"{wall / scores['rows']:.3f}",
                f"{total_ms(r, 'cpu_ms'):.2f}",
                f"{percent(scores['exact_rate'])} ({scores['exact_matches']}/{scores['rows']})",
                percent(scores["cer"]),
                f"{total_ms(r, 'key_total_ms'):.2f}",
                f"{total_ms(r):.2f}",
                f"{m['rerank_total_ms']['cv_pct']:.1f}%",
                f"{mean_rerank_ms(r):.2f}",
                " / ".join(fmt_ms_us(lat.get(k)) for k in ("p50_us", "p90_us", "p95_us", "p99_us")),
                fmt_pair_ms_us(m["key_latency"], "p95_us", "p99_us"),
                fmt_over_100ms(m["rerank_over_100ms"], lat["count"]),
                f"{m['load_ms']:.0f}",
                f"{mib(m['mem_peak']['peak_private_bytes']):.1f}",
                f"{mib(m['mem_peak']['working_set_bytes']):.1f} / {mib(m['mem_peak']['peak_working_set_bytes']):.1f}",
            ]
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
            for (version, base_mode), base in bases.items():
                if base_mode != mode or base is r:
                    continue
                head = f"| `{name}` {cfg['threads']}T [{art['build_sha256'][:12]}] | {mode} | `{version}` |"
                tested = {"engine", "threads"}
                if why := refusal(base, r, tested, whole_system=True):
                    comparisons.append(f"{head} n/a: {why} | - | - |")
                    continue
                speedup = total_ms(base, "wall_ms") / wall
                comparisons.append(
                    f"{head} {speedup:.3f}× | {text_differences(base, r)} | {ratio_cell(base, r, tested)} |"
                )
        lines.append("")
        if comparisons:
            lines.append("| Engine | Mode | Baseline | Wall speedup | Different Text | Paired Rerank Time |")
            lines.append("|---|---|---|---:|---:|---:|")
            lines.extend(comparisons)
            lines.append("")
    return lines


def build_markdown(
    hosts: list[dict[str, Any]],
    micro_runs: list[dict[str, Any]],
    replay_runs: list[dict[str, Any]],
    live_runs: list[dict[str, Any]],
    warnings: list[str],
) -> str:
    lines: list[str] = ["# BopoMola Mini CPU × ISA Benchmark Summary", ""]
    all_runs = replay_runs
    replay_runs = [r for r in all_runs if not r["config"].get("engine")]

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
                f"| {run_label(h)} | {h.get('physical_cores', 0)}/{h.get('logical_cores', 0)} "
                f"| {hybrid} | {cache} | {h.get('total_mem_mib', 0)} | {', '.join(flags) or 'scalar-only'} |"
            )
        lines.append("")

    if replay_runs:
        lines.append("## 2. Engine Replay Latency & Memory")
        lines.append("")
        lines.append(
            "Ratios below 1 are faster: `ratio of median pass totals / median of matched job ratios`. "
            "Rerank times cover synchronous job execution only. The pass includes result application and key processing. "
            "The run in parentheses identifies the source directory, not just a CPU model. "
            "oneDNN labels describe dispatcher limits, not the instructions executed. "
            "`Cores Used` is its CPU time over its wall time. Percentiles are over per-job medians, "
            "so a few jobs decide p95 when there are few of them."
        )
        lines.append("")
        grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for r in replay_runs:
            grouped[replay_context(r)].append(r)

        for context, runs in sorted(grouped.items()):
            lines.append(f"### Dataset: {replay_context_label(context)}")
            lines.append("")
            cpus = sorted({r["host"]["run_source"] for r in runs})
            builds = sorted({r["artifacts"]["build_sha256"] for r in runs})

            def variant(r: dict[str, Any]) -> tuple[Any, ...]:
                cfg = r["config"]
                return method_label(cfg), cfg["threads"]

            def setup(r: dict[str, Any]) -> tuple[Any, ...]:
                return r["config"]["affinity"]["spec"], r["config"]["asset_mode"]

            plain: dict[tuple[Any, ...], dict[str, Any]] = {}
            same_method: dict[tuple[Any, ...], dict[str, Any]] = {}

            def place(r: dict[str, Any]) -> tuple[Any, ...]:
                return r["host"]["run_source"], r["artifacts"]["build_sha256"]

            for r in runs:
                cfg = r["config"]
                slot = (*place(r), *setup(r))
                key = (*slot, *variant(r))
                if key in same_method:
                    raise SystemExit(f"Duplicate cell in {slot[0]}: {method_label(cfg)} {cfg['threads']}T")
                same_method[key] = r
                if cfg["backend"] == "plain":
                    plain[(*slot, cfg["threads"], cfg["active_isa"])] = r

            text = ["CPU", "Affinity", "Mode", "Method"]
            numbers = ["T", "Jobs", "Rerank Total (ms)", "CV%", "vs plain (same T)", "vs same method 1T"]
            if len(cpus) > 1:
                numbers.append(f"vs run {cpus[0]}")
            if len(builds) > 1:
                numbers += ["Build", f"vs build {builds[0][:8]}"]
            numbers += ["Pass CPU (ms)", "Pass Wall (ms)", "Cores Used", "Peak Priv / WS (MiB)", "Trim Priv (MiB)"]
            numbers += ["Rerank Mean (ms)", "Rerank p50 / p90 / p95 / p99 (ms)", "Key p95 / p99 (ms)", ">=100ms", "Key Total (ms)", "Load (ms)"]
            lines.append("| " + " | ".join([*text, *numbers, "Reference Check (max \\|ΔLL\\|)"]) + " |")
            lines.append("|" + "---|" * len(text) + "---:|" * len(numbers) + "---|")
            for r in sorted(runs, key=lambda r: (*place(r), *setup(r), total_ms(r))):
                cfg = r["config"]
                m = r["metrics"]
                c = r["correctness"]
                lat = m["rerank_latency"]
                rerank = m["rerank_total_ms"]
                cpu, wall = total_ms(r, "cpu_ms"), total_ms(r, "wall_ms")
                max_d = c.get("max_abs_ll_diff")
                gate = f"{c['status']} ({max_d:.1e})" if isinstance(max_d, (int, float)) else c["status"]
                slot = (*place(r), *setup(r))
                base = next((plain[(*slot, cfg["threads"], isa)] for isa in ("avx2", "scalar", "avx512")
                             if (*slot, cfg["threads"], isa) in plain), None)
                row = [
                    run_label(r["host"]),
                    cfg["affinity"]["spec"],
                    cfg["asset_mode"],
                    f"`{method_label(cfg)}`",
                    cfg["threads"],
                    lat["count"],
                    f"{rerank['median']:.0f}",
                    f"{rerank['cv_pct']:.1f}%",
                    ratio_cell(base, r, {"method"}),
                    ratio_cell(same_method.get((*slot, method_label(cfg), 1)), r, {"threads"}),
                ]
                cpu_slug, build = place(r)
                same = (*setup(r), *variant(r))
                if len(cpus) > 1:
                    row.append(ratio_cell(same_method.get((cpus[0], build, *same)), r, {"cpu"}))
                if len(builds) > 1:
                    row += [f"`{build[:8]}`", ratio_cell(same_method.get((cpu_slug, builds[0], *same)), r, {"build"})]
                row += [
                    f"{cpu:.0f}",
                    f"{wall:.0f}",
                    f"{cpu / wall:.2f}" if wall else "-",
                    f"{mib(m['mem_peak']['peak_private_bytes']):.1f} / {mib(m['mem_peak']['peak_working_set_bytes']):.1f}",
                    f"{mib(m['mem_after_trim']['private_bytes']):.1f}",
                    f"{mean_rerank_ms(r):.2f}" if lat["count"] else "-",
                    " / ".join(fmt_ms_us(lat.get(k)) for k in ("p50_us", "p90_us", "p95_us", "p99_us")),
                    fmt_pair_ms_us(m["key_latency"], "p95_us", "p99_us"),
                    fmt_over_100ms(m["rerank_over_100ms"], lat["count"]),
                    f"{total_ms(r, 'key_total_ms'):.0f}",
                    f"{m['load_ms']:.0f}",
                    gate,
                ]
                lines.append("| " + " | ".join(str(v) for v in row) + " |")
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
                    f"| {run_label(r['host'])} | {cfg.get('affinity', {}).get('spec', 'auto')} "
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
                f"| {run_label(r['host'])} | {cfg.get('affinity', {}).get('spec', 'auto')} "
                f"| {cfg.get('asset_mode', '?')} | `{method_label(cfg)}` | {cfg.get('threads', 1)} "
                f"| {replay_context_label(replay_context(r))} | `{obs}` "
                f"| {100*lin/tot:.1f}% | {100*log/tot:.1f}% | {100*q8/tot:.1f}% | {100*gelu/tot:.1f}% "
                f"| {100*attn/tot:.1f}% | {dual} |"
            )
        lines.append("")

        lines.append("## 5. Best Observed Results Within Each Run")
        lines.append("")
        lines.append(
            "These are sample minima, not deployment advice. Entries require matching the supplied replay reference, "
            "including candidate order and commits on the candidate cases. Gold accuracy is separate."
        )
        lines.append("")
        lines.append(
            "| CPU / build | Affinity | Replay | Fastest Exact-Output | Fastest LL `pass` | Least CPU Time | Lowest Peak Private Commit |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        rec_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for r in replay_runs:
            key = (run_label(r["host"]), r["artifacts"]["build_sha256"], r["config"]["affinity"]["spec"], replay_context(r))
            rec_groups[key].append(r)

        def choice(runs: list[dict[str, Any]], key: Any) -> str:
            if not runs:
                return "-"
            r = min(runs, key=lambda r: (key(r), total_ms(r)))
            cfg = r["config"]
            tag = " [review]" if r["correctness"]["status"] == "review" else ""
            return (
                f"`{method_label(cfg)}` {cfg['threads']}T/{cfg['asset_mode']} ({total_ms(r):.0f} ms, "
                f"CPU {total_ms(r, 'cpu_ms'):.0f} ms, {mib(r['metrics']['mem_peak']['peak_private_bytes']):.1f} MiB){tag}"
            )

        for (cpu_name, build, aff, context), grp in sorted(rec_groups.items()):
            exact = [r for r in grp if matches_reference_output(r)]
            if exact and any(refusal(exact[0], r, {"method", "threads", "asset_mode"}) or
                             rerank_jobs(exact[0]).keys() != rerank_jobs(r).keys() for r in exact[1:]):
                exact = []
            strict = [r for r in exact if r["correctness"]["status"] in ("pass", "reference")]
            picks = (
                [
                    choice(exact, total_ms),
                    choice(strict, total_ms),
                    choice(exact, lambda r: total_ms(r, "cpu_ms")),
                    choice(exact, lambda r: r["metrics"]["mem_peak"]["peak_private_bytes"]),
                ]
                if exact
                else ["*(no verified exact-output run)*", "-", "-", "-"]
            )
            lines.append(f"| {cpu_name} [{build[:8]}] | {aff} | {replay_context_label(context)} | " + " | ".join(picks) + " |")
        lines.append("")

    if micro_runs:
        lines.append("## 6. Kernel Microbench")
        lines.append("")
        lines.append("GEMM throughput counts 2mkn equivalent operations and kn logical weights per call, not memory traffic.")
        lines.append("")
        lines.append("| CPU | Affinity | Mode | Method | T | Op | m | Median (µs) | CV% | Equivalent GOP/s | Gweights/s |")
        lines.append("|---|---|---|---|---:|---|---:|---:|---:|---:|---:|")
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
                weights = c.get("logical_gweights_s")
                rate = f"{weights:.2f}" if weights is not None else "-"
                ops = f"{c['gflops']:.2f}" if c["op"] in ("qkv", "fc1", "fc2", "logits") else "-"
                lines.append(
                    f"| {run_label(r['host'])} | {cfg.get('affinity', {}).get('spec', 'auto')} "
                    f"| {cfg['asset_mode']} | `{method_label(cfg)}` | {cfg.get('threads', 1)} | `{c.get('op')}` | {c.get('m')} "
                    f"| {float(c.get('median_us', 0.0)):.1f} | {float(c.get('cv_pct', 0.0)):.1f}% "
                    f"| {ops} | {rate} |"
                )
        lines.append("")

    if live_runs:
        lines.append("## 7. Live Trace & TIP Comparison")
        lines.append("")
        lines.append(
            "Live timings include tracing and scheduling. Completed reranks exclude cancelled jobs. "
            "Do not compare them directly with synchronous, untraced engine replay."
        )
        lines.append("")
        lines.append(
            "| Label | Mode | Method | T | Engine Key p50/p95 (ms) | Completed Rerank p50/p95 (ms) | >=100ms | Avg Rows | Host Key p95 (ms) | Commit Wait p95 / TO% | TIP key/d2d p50/p95 (ms) | TIP poll/preedit p50/p95 (ms) | Peak Priv (MiB) |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in live_runs:
            cfg = r.get("config", {})
            m = r.get("metrics", {})
            ke = m.get("key_engine", {})
            kh = m.get("key_host", {})
            rr = m.get("rerank_completed", {})
            cw = m.get("commit_wait", {})
            tip = m.get("tip_live", {})
            td = tip.get("key/d2d", {})
            tp = tip.get("poll/preedit", {})
            tr = r.get("diagnostics", {}).get("rerank_trace", {})
            r_jobs = max(int(tr.get("rerank_jobs", 0)), 0)
            avg_rows = f"{tr.get('prefix_rows', 0) / r_jobs:.1f}" if r_jobs else "-"
            to_pct = f"{cw['timeout_rate'] * 100:.1f}%" if isinstance(cw.get("timeout_rate"), (int, float)) else "-"
            cw_str = f"{fmt_ms_us(cw.get('p95_us'))} / {to_pct}" if cw.get("eligible") else "-"
            priv = m.get("memory", {}).get("private_max_bytes")
            priv_str = f"{mib(priv):.1f}" if priv else "-"
            lines.append(
                f"| {r.get('label', '-')} | {cfg.get('asset_mode', '?')} | `{method_label(cfg)}` | {cfg.get('threads', '?')} "
                f"| {fmt_pair_ms_us(ke)} "
                f"| {fmt_pair_ms_us(rr)} "
                f"| {fmt_over_100ms(rr.get('over_100ms', 0), rr.get('count', 0))} | {avg_rows} | {fmt_ms_us(kh.get('p95_us'))} | {cw_str} "
                f"| {fmt_pair_ms_us(td)} "
                f"| {fmt_pair_ms_us(tp)} | {priv_str} |"
            )
        lines.append("")

    if len(all_runs) > len(replay_runs):
        lines += upstream_section(all_runs)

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
        "run",
        "data_sha256",
        "tinylm_sha256",
        "bigram_sha256",
        "lexicon_sha256",
        "dnnl_sha256",
        "cpu_brand",
        "cpu_slug",
        "build_sha256",
        "engine",
        "affinity",
        "dataset",
        "layout",
        "output_script",
        "learning",
        "sentences",
        "rerank_mode",
        "rerank_cache",
        "profile",
        "pred",
        "asset_mode",
        "backend",
        "requested_isa",
        "active_isa",
        "onednn_max_isa",
        "threads",
        "load_ms",
        "rerank_jobs",
        "rerank_total_ms",
        "rerank_total_cv_pct",
        "rerank_mean_ms",
        "pass_cpu_ms",
        "pass_wall_ms",
        "pass_wall_cv_pct",
        "wall_ms_per_sentence",
        "key_total_ms",
        "rerank_p50_ms",
        "rerank_p90_ms",
        "rerank_p95_ms",
        "rerank_p99_ms",
        "key_p95_ms",
        "key_p99_ms",
        "rerank_over_100ms",
        "rerank_over_100ms_rate",
        "peak_private_mib",
        "working_set_mib",
        "peak_working_set_mib",
        "trim_private_mib",
        "correctness_status",
        "max_abs_ll_diff",
        "pick_diffs",
        "commit_diffs",
        "measurement",
        "dataset_sha256",
        "script_sha256",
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
                    "run": h["run_source"],
                    "data_sha256": art.get("data_sha256"),
                    "tinylm_sha256": art.get("tinylm_sha256"),
                    "bigram_sha256": art.get("bigram_sha256"),
                    "lexicon_sha256": art.get("lexicon_sha256"),
                    "dnnl_sha256": art.get("dnnl_sha256"),
                    "cpu_brand": h.get("cpu_brand", ""),
                    "cpu_slug": h.get("cpu_slug", ""),
                    "build_sha256": art["build_sha256"],
                    "engine": cfg.get("engine") or "mini",
                    "affinity": cfg.get("affinity", {}).get("spec", "auto"),
                    "dataset": art.get("dataset_name", ""),
                    "layout": cfg.get("layout", "zhuyin"),
                    "output_script": cfg.get("script", "zh-Hant"),
                    "learning": cfg.get("learning", ""),
                    "sentences": art["script_rows"],
                    "rerank_mode": cfg["rerank_mode"],
                    "rerank_cache": cfg.get("rerank_cache", ""),
                    "profile": cfg.get("profile", ""),
                    "pred": cfg.get("pred", ""),
                    "asset_mode": cfg.get("asset_mode", ""),
                    "backend": cfg.get("backend", ""),
                    "requested_isa": cfg.get("requested_isa", ""),
                    "active_isa": cfg.get("active_isa", ""),
                    "onednn_max_isa": cfg.get("onednn_max_isa") or "",
                    "threads": cfg.get("threads", 1),
                    "load_ms": f"{float(m.get('load_ms', 0.0)):.3f}",
                    "rerank_jobs": m["rerank_latency"]["count"],
                    "rerank_total_ms": f"{total_ms(r):.3f}",
                    "rerank_total_cv_pct": f"{m['rerank_total_ms']['cv_pct']:.2f}",
                    "rerank_mean_ms": f"{mean_rerank_ms(r):.3f}" if m["rerank_latency"]["count"] else "",
                    "pass_cpu_ms": f"{total_ms(r, 'cpu_ms'):.3f}",
                    "pass_wall_ms": f"{total_ms(r, 'wall_ms'):.3f}",
                    "pass_wall_cv_pct": f"{m['wall_ms']['cv_pct']:.2f}",
                    "wall_ms_per_sentence": f"{total_ms(r, 'wall_ms') / art['script_rows']:.3f}",
                    "key_total_ms": f"{total_ms(r, 'key_total_ms'):.3f}",
                    **{
                        f"{stage}_{p}_ms": f"{bucket[p + '_us'] / 1000:.3f}"
                        for stage, bucket in (("rerank", m["rerank_latency"]), ("key", m["key_latency"]))
                        for p in ("p50", "p90", "p95", "p99")
                        if (stage == "rerank" or p in ("p95", "p99")) and p + "_us" in bucket
                    },
                    "rerank_over_100ms": m["rerank_over_100ms"],
                    "rerank_over_100ms_rate": m["rerank_over_100ms_rate"],
                    "peak_private_mib": f"{mib(m.get('mem_peak', {}).get('peak_private_bytes')):.2f}",
                    "working_set_mib": f"{mib(m['mem_peak']['working_set_bytes']):.2f}",
                    "peak_working_set_mib": f"{mib(m['mem_peak']['peak_working_set_bytes']):.2f}",
                    "trim_private_mib": f"{mib(m.get('mem_after_trim', {}).get('private_bytes')):.2f}",
                    "correctness_status": c.get("status", ""),
                    "max_abs_ll_diff": c.get("max_abs_ll_diff", ""),
                    "pick_diffs": c.get("pick_diffs", ""),
                    "commit_diffs": c.get("commit_diffs", ""),
                    "measurement": r["measurement"],
                    "dataset_sha256": art.get("dataset_sha256", ""),
                    "script_sha256": art["script_sha256"],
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

    hosts, micro_runs, replay_runs, live_runs = load_records(files)
    if not micro_runs and not replay_runs and not live_runs:
        print("error: no valid shanjie-bench records loaded", file=sys.stderr)
        return 1

    warnings = check_artifact_consistency(replay_runs, micro_runs)
    md = build_markdown(hosts, micro_runs, replay_runs, live_runs, warnings)

    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md, encoding="utf-8", newline="\n")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(md)

    if args.csv:
        write_csv(args.csv, replay_runs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
