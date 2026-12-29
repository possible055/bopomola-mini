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
