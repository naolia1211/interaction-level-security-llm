"""Unit tests for thesis_sec/stats.py (Wilson CI, cluster bootstrap, paired cluster bootstrap)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thesis_sec import stats  # noqa: E402


class TestStats(unittest.TestCase):
    def test_wilson_ci_matches_kb8_reference_values(self):
        lo0, hi0 = stats.wilson_ci(0, 60)
        self.assertAlmostEqual(lo0, 0.0, places=4)
        self.assertAlmostEqual(hi0, 0.060, delta=0.002)

        lo1, hi1 = stats.wilson_ci(1, 60)
        self.assertAlmostEqual(lo1, 0.003, delta=0.001)
        self.assertAlmostEqual(hi1, 0.089, delta=0.002)

        self.assertEqual(stats.wilson_ci(0, 0), (0.0, 0.0))

    def test_cluster_bootstrap_ci_macro_mean_and_determinism(self):
        # Unequal cluster sizes: c1 mean=0.0 (1 trial), c2 mean=1.0 (3 trials) -> macro mean = 0.5 (not pooled 0.75)
        clusters = {"c1": [0.0], "c2": [1.0, 1.0, 1.0]}
        m1, lo1, hi1 = stats.cluster_bootstrap_ci(clusters, n_boot=500, seed=0)
        m2, lo2, hi2 = stats.cluster_bootstrap_ci(clusters, n_boot=500, seed=0)
        self.assertEqual((m1, lo1, hi1), (m2, lo2, hi2))
        self.assertAlmostEqual(m1, 0.5, places=6)
        self.assertLessEqual(lo1, m1)
        self.assertGreaterEqual(hi1, m1)

        self.assertEqual(stats.cluster_bootstrap_ci({}, n_boot=100, seed=0), (0.0, 0.0, 0.0))

    def test_paired_identical_gives_zero_diff_and_zero_ci(self):
        data = {"t0": [0.0, 1.0, 0.0], "t1": [1.0, 1.0, 1.0], "t2": [0.0, 0.0, 0.0]}
        res = stats.paired_cluster_bootstrap_diff(data, data, n_boot=1000, seed=0)
        self.assertAlmostEqual(res["diff"], 0.0, places=8)
        self.assertAlmostEqual(res["lo"], 0.0, places=8)
        self.assertAlmostEqual(res["hi"], 0.0, places=8)
        self.assertAlmostEqual(res["p_le_0"], 1.0, places=8)
        self.assertAlmostEqual(res["p_ge_0"], 1.0, places=8)
        self.assertEqual(res["n_clusters"], 3)
        self.assertEqual(res["clusters_dropped"], [])
        self.assertEqual(res["trials_per_cluster_a"], {"min": 3, "max": 3})
        self.assertEqual(res["trials_per_cluster_b"], {"min": 3, "max": 3})

    def test_paired_constant_plus_one_gives_diff_one(self):
        a = {"t0": [0.0, 0.0], "t1": [0.0, 0.0], "t2": [0.0, 0.0]}
        b = {"t0": [1.0, 1.0], "t1": [1.0, 1.0], "t2": [1.0, 1.0]}
        res = stats.paired_cluster_bootstrap_diff(a, b, n_boot=1000, seed=0)
        self.assertAlmostEqual(res["diff"], 1.0, places=8)
        self.assertAlmostEqual(res["lo"], 1.0, places=8)
        self.assertAlmostEqual(res["hi"], 1.0, places=8)
        self.assertAlmostEqual(res["p_le_0"], 0.0, places=8)
        self.assertAlmostEqual(res["p_ge_0"], 1.0, places=8)

    def test_paired_drops_unmatched_clusters_and_reports_trial_min_max(self):
        a = {"c1": [0.0, 0.0], "c2": [1.0, 0.0, 0.0], "only_a": [1.0]}
        b = {"c1": [1.0], "c2": [1.0, 1.0, 1.0, 1.0], "only_b": [0.0]}
        r1 = stats.paired_cluster_bootstrap_diff(a, b, n_boot=1000, seed=7)
        r2 = stats.paired_cluster_bootstrap_diff(a, b, n_boot=1000, seed=7)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["n_clusters"], 2)
        self.assertEqual(r1["clusters_dropped"], ["only_a", "only_b"])
        self.assertEqual(r1["clusters_only_in_a"], ["only_a"])
        self.assertEqual(r1["clusters_only_in_b"], ["only_b"])
        self.assertEqual(r1["trials_per_cluster_a"], {"min": 2, "max": 3})
        self.assertEqual(r1["trials_per_cluster_b"], {"min": 1, "max": 4})
        # Macro mean a = (0.0 + 1/3)/2 = 1/6; macro mean b = (1.0 + 1.0)/2 = 1.0 -> diff = 5/6
        self.assertAlmostEqual(r1["diff"], 5.0 / 6.0, places=6)

    def test_signflip_exact_matches_brute_force(self):
        import itertools

        diffs = [1 / 3, -2 / 3, 0.0, 1.0, 1 / 3, 0.0, -1 / 3, 2 / 3]
        nz = [d for d in diffs if d != 0.0]
        obs = abs(sum(nz))
        count = sum(
            1
            for signs in itertools.product((1, -1), repeat=len(nz))
            if abs(sum(s * d for s, d in zip(signs, nz))) >= obs - 1e-9
        )
        res = stats.paired_signflip_test(diffs)
        self.assertEqual(res["method"], "exact")
        self.assertEqual(res["n_nonzero"], 6)
        self.assertAlmostEqual(res["p_value"], count / 2 ** len(nz), places=12)

    def test_signflip_guards_few_cluster_bootstrap_overclaim(self):
        # Review of 4c03de6: 4 of 14 clusters differ by +1/3, the rest 0. The percentile bootstrap CI
        # excludes 0, but the exact sign-flip p is 2/2^4 = 0.125 -> no evidence of a difference.
        a = {f"s{i}": [0.0, 0.0, 0.0] for i in range(14)}
        b = {f"s{i}": ([1.0, 0.0, 0.0] if i < 4 else [0.0, 0.0, 0.0]) for i in range(14)}
        r = stats.paired_cluster_bootstrap_diff(a, b, n_boot=10000, seed=0)
        self.assertGreater(r["lo"], 0.0)  # bootstrap alone would over-claim
        self.assertEqual(r["n_nonzero_clusters"], 4)
        self.assertAlmostEqual(r["p_signflip"], 0.125, places=12)
        self.assertEqual(r["signflip_method"], "exact")

    def test_signflip_all_zero_and_monte_carlo_fallback(self):
        self.assertEqual(stats.paired_signflip_test([0.0, 0.0])["p_value"], 1.0)
        diffs = [1.0] * (stats.SIGNFLIP_EXACT_MAX_NONZERO + 2)
        res = stats.paired_signflip_test(diffs, seed=3)
        self.assertTrue(res["method"].startswith("monte_carlo"))
        # Exact answer is 2 / 2^22 ~ 4.8e-7; MC with +1 correction is bounded below by 1/(draws+1).
        self.assertLess(res["p_value"], 1e-4)
        self.assertEqual(res, stats.paired_signflip_test(diffs, seed=3))

    def test_holm_adjust(self):
        adj = stats.holm_adjust([0.01, 0.04, 0.03, 0.5])
        # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> monotone max 0.09, 0.5*1 -> 0.5
        self.assertEqual([round(x, 6) for x in adj], [0.04, 0.09, 0.09, 0.5])
        self.assertEqual(stats.holm_adjust([]), [])


if __name__ == "__main__":
    unittest.main()
