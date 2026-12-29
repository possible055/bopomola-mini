import runpy
import unittest
from pathlib import Path

from bench_compare import refusal


engine = runpy.run_path(str(Path(__file__).with_name("summarize-bench.py")))
typing = runpy.run_path(str(Path(__file__).with_name("analyze-trace.py")))


def replay(total_ms, jobs):
    return {
        "kind": "replay",
        "host": {"device_id": "one", "cpu_slug": "same-cpu"},
        "config": {"backend": "onednn", "threads": 1},
        "artifacts": {
            "script_sha256": "rows", "build_sha256": "exe", "data_sha256": "data",
            "tinylm_sha256": "lm", "bigram_sha256": "bigram", "dnnl_sha256": "dll",
        },
        "metrics": {"rerank_total_ms": {"median": total_ms}, "rerank_jobs": jobs},
    }


class ComparisonTests(unittest.TestCase):
    def test_total_ratio_uses_pass_totals_not_sum_of_per_job_medians(self):
        base = replay(10, [[0, 1, 4000], [0, 2, 6000]])
        run = replay(6, [[0, 1, 2000], [0, 2, 3000]])
        self.assertEqual(engine["ratio_cell"](base, run, set()), "0.60 / 0.50")

    def test_same_mode_upstreams_have_separate_wall_baselines_and_strict_job_pairs(self):
        def cell(version, wall, model, event):
            r = replay(1, [[0, event, 1000]])
            r["measurement"] = "untraced-engine"
            r["host"].update(cpu_brand="CPU", run_source="run")
            r["config"].update(
                engine=version, asset_mode="speed", affinity={"spec": "auto"},
                rerank_mode="each", profile="chat", pred="off", packs="default",
            )
            r["artifacts"].update(
                dataset_name="sample", script_rows=1, build_sha256=version or "mini",
                tinylm_sha256=model, data_sha256=model, lexicon_sha256=model,
            )
            r["metrics"].update(
                key_latency={"count": 3}, key_total_ms={"median": 1}, cpu_ms={"median": wall},
                wall_ms={"median": wall, "cv_pct": 0}, rerank_total_ms={"median": 1, "cv_pct": 0},
                rerank_latency={"count": 1, "p50_us": 1000, "p90_us": 1000, "p95_us": 1000},
                rerank_over_100ms=0, load_ms=1,
                mem_peak={"peak_private_bytes": 1, "working_set_bytes": 1, "peak_working_set_bytes": 1},
            )
            r["accuracy"] = dict(
                rows=1, exact_rows=[1], commit_ids=[123], exact_matches=1, exact_rate=1,
                char_errors=0, gold_chars=1, cer=0,
            )
            return r

        a = cell("upstream v1.3.2", 12, "old", 0)
        b = cell("upstream v1.4.0", 9, "new", 1)
        mini = cell(None, 6, "old", 1)
        report = "\n".join(engine["upstream_section"]([a, b, mini]))
        self.assertIn("mini] | speed | `upstream v1.3.2` | 2.000× | 0 (+0 / -0) | n/a: different work", report)
        self.assertIn("mini] | speed | `upstream v1.4.0` | 1.500× | 0 (+0 / -0) | n/a: different model", report)
        b["config"]["engine"] = a["config"]["engine"]
        with self.assertRaisesRegex(SystemExit, "mixed builds or data"):
            engine["upstream_section"]([a, b])

    def test_same_cpu_brand_does_not_erase_device_or_asset_differences(self):
        a, b = replay(10, []), replay(10, [])
        b["host"]["device_id"] = "two"
        a, b = [typing["normalize_bench_row"](run, "results")["run"] for run in (a, b)]
        self.assertIn("cpu", refusal(a, b, {"method"}))
        self.assertIsNone(refusal(a, b, {"cpu"}))
        for field, reason in (("data_sha256", "benchmark data"), ("dnnl_sha256", "oneDNN DLL")):
            with self.subTest(field=field):
                original = b["artifacts"][field]
                b["artifacts"][field] = "different"
                self.assertIn(reason, refusal(a, b, {"cpu"}))
                b["artifacts"][field] = original

    def test_one_missing_draw_invalidates_the_paired_metric(self):
        rounds = [{(0, 0): 100, (0, 1): 200}, {(0, 0): 120}]
        self.assertIsNone(typing["median_items"](rounds))
