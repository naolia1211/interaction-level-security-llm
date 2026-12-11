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


if __name__ == "__main__":
    unittest.main()
