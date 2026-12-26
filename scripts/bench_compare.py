"""Rules shared by summarize-bench.py and analyze-trace.py for comparing two measured runs."""

from __future__ import annotations

import math
import statistics
from typing import Any, Hashable

REPLAY_SCHEMA = 3


def pct(vals: list[float], p: float) -> float:
    """Nearest rank, as in shanjie-bench."""
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[max(0, math.ceil(p * len(s)) - 1)])


def method_label(cfg: dict[str, Any]) -> str:
    if cfg.get("engine"):
        return cfg["engine"]
    backend = cfg.get("backend", "?")
    if backend == "onednn":
        max_isa = cfg.get("onednn_max_isa")
        return f"onednn({max_isa})" if max_isa else "onednn"
    isa = cfg.get("active_isa") or cfg.get("requested_isa")
    return f"{backend}/{isa}" if isa else backend


def fmt_over_100ms(over: int, total: int) -> str:
    return f"{over}/{total} ({over / total:.1%})" if total else "-"


def describe(run: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Splits what identifies a run into factors, which a comparison may test, and conditions, which must match."""
    cfg = run.get("config", {})
    art = run.get("artifacts", {})
    factors = {
        "cpu": run.get("host", {}).get("cpu_slug"),
        "method": method_label(cfg),
        "threads": cfg.get("threads"),
        "asset_mode": cfg.get("asset_mode"),
        "affinity": cfg.get("affinity", {}).get("spec"),
        "build": art.get("build_sha256"),
        "engine": cfg.get("engine"),
    }
    conditions = {
        "kind": run.get("kind"),
        "schema": run.get("schema_version"),
        "measurement": run.get("measurement"),
        "script": art.get("script_sha256"),
        "model": (art.get("tinylm_sha256"), art.get("bigram_sha256")),
        "profile": cfg.get("profile"),
        "packs": cfg.get("packs"),
        "prediction": cfg.get("pred"),
        "rerank_mode": cfg.get("rerank_mode"),
        "interleaved": cfg.get("interleaved"),
        "warmup": cfg.get("warmup_runs"),
        "pace": cfg.get("pace"),
        "settings": cfg.get("settings"),
    }
    return factors, conditions


def refusal(a: dict[str, Any], b: dict[str, Any], tested: set[str] | None = None) -> str | None:
    """Why no difference may be computed between two runs, or None.

    Without `tested`, exactly one factor may differ. With it, only the named factors may.
    """
    factors_a, cond_a = describe(a)
    factors_b, cond_b = describe(b)
    if cond_a["script"] is None or cond_b["script"] is None:
        return "no shared typing script"
    changed = [k for k in cond_a if cond_a[k] != cond_b[k]]
    if changed:
        return "different " + ", ".join(changed)
    varied = [k for k in factors_a if factors_a[k] != factors_b[k]]
    if "engine" in varied:
        varied = [k for k in varied if k not in ("method", "build")]
    extra = [k for k in varied if k not in tested] if tested is not None else varied if len(varied) > 1 else []
    return f"more than the tested factor differs: {', '.join(extra)} (allow each with --factor)" if extra else None


def paired(a: dict[Hashable, float], b: dict[Hashable, float]) -> dict[str, float] | str:
    """Compares the same items of two runs, or says why they cannot be paired."""
    if not a or not b:
        return "no samples"
    if a.keys() != b.keys():
        return f"different work: {len(a.keys() ^ b.keys())} unmatched of {len(a)} and {len(b)}"
    ratios = [b[k] / a[k] for k in a if a[k] > 0]
    return {
        "count": len(a),
        "total_ratio": sum(b.values()) / sum(a.values()),
        "median_ratio": statistics.median(ratios),
        "median_diff": statistics.median(b[k] - a[k] for k in a),
    }


def rerank_jobs(run: dict[str, Any]) -> dict[Hashable, float]:
    return {(row, event): us for row, event, us in run.get("metrics", {}).get("rerank_jobs", [])}
