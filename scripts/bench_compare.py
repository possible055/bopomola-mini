"""Rules shared by summarize-bench.py and analyze-trace.py for comparing two measured runs."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any, Hashable

REPLAY_SCHEMA = 3


def run_source(path: Path, sources: dict[str, Path]) -> str:
    folder = path.parent.parent if path.parent.name == "runs" else path.parent
    name = folder.name or path.stem
    if sources.setdefault(name, folder) != folder:
        raise SystemExit(f"Ambiguous run name {name}: give the result directories distinct names")
    return name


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
    if backend is None and cfg.get("requested_backend"):
        return f"{cfg['requested_backend']} (requested, unverified)"
    if backend == "onednn":
        max_isa = cfg.get("onednn_max_isa")
        return f"onednn (cap {max_isa})" if max_isa else "onednn (auto)"
    isa = cfg.get("active_isa") or cfg.get("requested_isa")
    return f"{backend}/{isa}" if isa else backend


def fmt_over_100ms(over: int, total: int) -> str:
    return f"{over}/{total} ({over / total:.1%})" if total else "-"


def describe(run: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Splits what identifies a run into factors, which a comparison may test, and conditions, which must match."""
    cfg = run.get("config", {})
    art = run.get("artifacts", {})
    host = run.get("host", {})
    threads = cfg.get("threads") or cfg.get("requested_threads")
    if cfg.get("engine") and run.get("kind") == "typing_session":
        threads = 1
    factors = {
        "cpu": (host.get("device_id"), host.get("run_source"), host.get("cpu_slug")),
        "method": method_label(cfg),
        "threads": threads,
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
        "layout": cfg.get("layout"),
        "output_script": cfg.get("script"),
        "learning": cfg.get("learning"),
        "model": (art.get("tinylm_sha256"), art.get("bigram_sha256")),
        "profile": cfg.get("profile"),
        "packs": cfg.get("packs"),
        "prediction": cfg.get("pred"),
        "rerank_mode": cfg.get("rerank_mode"),
        "uncached control": cfg.get("rerank_cache") is False,
        "interleaved": cfg.get("interleaved"),
        "warmup": cfg.get("warmup_runs"),
        "warmup_keys": cfg.get("warmup_keys"),
        "passes": cfg.get("measured_runs"),
        "rounds": run.get("rounds"),
        "variants": art.get("variants_sha256"),
        "pace": cfg.get("pace"),
        "settings": cfg.get("settings"),
    }
    if run.get("kind") == "replay":
        conditions["script rows"] = art.get("script_rows")
        conditions["key count"] = run.get("metrics", {}).get("key_latency", {}).get("count")
        conditions["gold characters"] = run.get("accuracy", {}).get("gold_chars")
    return factors, conditions


def refusal(
    a: dict[str, Any], b: dict[str, Any], tested: set[str] | None = None, *, whole_system: bool = False
) -> str | None:
    """Why no difference may be computed between two runs, or None.

    Without `tested`, exactly one factor may differ. With it, only the named factors may.
    Whole-system comparisons allow different engines to ship different models and data.
    """
    factors_a, cond_a = describe(a)
    factors_b, cond_b = describe(b)
    if not cond_a["script"] or not cond_b["script"]:
        return "no shared typing script"
    if a.get("kind") in ("typing_session", "replay") and b.get("kind") == a["kind"]:
        for doc in (a, b):
            art = doc["artifacts"]
            if any(not art.get(field) for field in ("build_sha256", "tinylm_sha256", "bigram_sha256")):
                return "missing build or model identity"
            if doc["config"].get("backend") == "onednn" and not art.get("dnnl_sha256"):
                return "missing oneDNN DLL identity"
        x, y = a["artifacts"], b["artifacts"]
        if not x.get("data_sha256") or not y.get("data_sha256"):
            return "missing benchmark data identity; rerun with the current kit"
        if whole_system and factors_a["engine"] != factors_b["engine"]:
            del cond_a["model"], cond_b["model"]
        elif cond_a["model"] != cond_b["model"]:
            return "different model"
        elif x["data_sha256"] != y["data_sha256"] or x.get("lexicon_sha256") != y.get("lexicon_sha256"):
            return "different benchmark data"
        if not factors_a["engine"] and not factors_b["engine"]:
            if all((r["config"].get("backend") or r["config"].get("requested_backend")) == "onednn" for r in (a, b)):
                if not x.get("dnnl_sha256") or x["dnnl_sha256"] != y.get("dnnl_sha256"):
                    return "different or missing oneDNN DLL"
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
    if any(v <= 0 or not math.isfinite(v) for samples in (a, b) for v in samples.values()):
        return "invalid or below-resolution samples"
    ratios = [b[k] / a[k] for k in a]
    return {
        "count": len(a),
        "total_ratio": sum(b.values()) / sum(a.values()),
        "median_ratio": statistics.median(ratios),
        "median_diff": statistics.median(b[k] - a[k] for k in a),
    }


def rerank_jobs(run: dict[str, Any]) -> dict[Hashable, float]:
    return {(row, event): us for row, event, us in run.get("metrics", {}).get("rerank_jobs", [])}


def paired_replay(base: dict[str, Any], run: dict[str, Any], tested: set[str] | None) -> dict[str, float] | str:
    if why := refusal(base, run, tested):
        return why
    for r in (base, run):
        c = r.get("correctness", {})
        if any(c.get(k) for k in ("shape_mismatches", "rerank_job_mismatches", "candidate_set_mismatches", "nan_count")):
            return "mismatched work or invalid scores"
        if len(rerank_jobs(r)) != len(r["metrics"]["rerank_jobs"]):
            return "duplicate rerank sample"
        total = r["metrics"]["rerank_total_ms"]["median"]
        if total is None or not math.isfinite(total) or total <= 0:
            return "invalid rerank total"
    result = paired(rerank_jobs(base), rerank_jobs(run))
    if isinstance(result, dict):
        result["total_ratio"] = run["metrics"]["rerank_total_ms"]["median"] / base["metrics"]["rerank_total_ms"]["median"]
    return result
