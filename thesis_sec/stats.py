"""Deterministic statistical helpers for KB2 / KB8 evaluation (Wilson CI & paired cluster bootstrap).

Pure Python standard library (zero extra dependencies), strictly deterministic for a given `seed`.
Cluster aggregation uses macro-averaging across clusters (each cluster contributes its own within-cluster
mean; resampling draws `n_clusters` clusters with replacement while keeping all trials inside each cluster).
"""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy's default `method='linear'` for `q in [0, 1]`."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = int(math.ceil(pos))
    if lo_idx == hi_idx:
        return float(sorted_vals[lo_idx])
    frac = pos - lo_idx
    return float(sorted_vals[lo_idx] * (1.0 - frac) + sorted_vals[hi_idx] * frac)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion `k / n`."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap_ci(
    clusters: Mapping[Any, Sequence[float]],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Macro-average cluster bootstrap 95% CI: resamples clusters with replacement, keeping all trials per cluster."""
    valid_keys = sorted((k for k, vals in clusters.items() if vals), key=lambda x: str(x))
    m = len(valid_keys)
    if m == 0:
        return (0.0, 0.0, 0.0)
    means = [sum(float(v) for v in clusters[k]) / len(clusters[k]) for k in valid_keys]
    point = sum(means) / m
    if m == 1 or n_boot <= 0:
        return (point, point, point)

    rng = random.Random(seed)
    inv_m = 1.0 / m
    boots = [sum(means[rng.randrange(m)] for _ in range(m)) * inv_m for _ in range(n_boot)]
    boots.sort()
    return (point, _percentile(boots, 0.025), _percentile(boots, 0.975))


def paired_cluster_bootstrap_diff(
    a: Mapping[Any, Sequence[float]],
    b: Mapping[Any, Sequence[float]],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap for difference `b - a` on common non-empty clusters (macro-mean per cluster).

    Resamples the SAME cluster index vector for both `a` and `b` in every draw, preserving within-cluster
    pairing and keeping all trials inside each resampled cluster.
    """
    valid_a = {k for k, vals in a.items() if vals}
    valid_b = {k for k, vals in b.items() if vals}
    common = sorted(valid_a & valid_b, key=lambda x: str(x))
    all_keys = set(a.keys()) | set(b.keys())
    dropped = sorted(all_keys - set(common), key=lambda x: str(x))
    only_a = sorted(valid_a - valid_b, key=lambda x: str(x))
    only_b = sorted(valid_b - valid_a, key=lambda x: str(x))

    m = len(common)
    if m == 0:
        return {
            "diff": 0.0,
            "lo": 0.0,
            "hi": 0.0,
            "p_le_0": 1.0,
            "p_ge_0": 1.0,
            "n_clusters": 0,
            "clusters_dropped": dropped,
            "clusters_only_in_a": only_a,
            "clusters_only_in_b": only_b,
            "trials_per_cluster_a": {"min": 0, "max": 0},
            "trials_per_cluster_b": {"min": 0, "max": 0},
            "n_boot": n_boot,
            "seed": seed,
        }

    lens_a = [len(a[k]) for k in common]
    lens_b = [len(b[k]) for k in common]
    means_a = [sum(float(v) for v in a[k]) / len(a[k]) for k in common]
    means_b = [sum(float(v) for v in b[k]) / len(b[k]) for k in common]
    # Because macro-mean(b) - macro-mean(a) is linear over resampled cluster indices,
    # sampling the same cluster indices for a and b yields mean(means_b[i] - means_a[i]).
    cluster_diffs = [mb - ma for ma, mb in zip(means_a, means_b)]
    point_diff = sum(cluster_diffs) / m

    if n_boot <= 0:
        boots = [point_diff]
    else:
        rng = random.Random(seed)
        inv_m = 1.0 / m
        boots = [sum(cluster_diffs[rng.randrange(m)] for _ in range(m)) * inv_m for _ in range(n_boot)]

    n_draws = len(boots)
    p_le_0 = sum(1 for d in boots if d <= 0.0) / n_draws
    p_ge_0 = sum(1 for d in boots if d >= 0.0) / n_draws
    boots.sort()
    lo = _percentile(boots, 0.025)
    hi = _percentile(boots, 0.975)

    return {
        "diff": point_diff,
        "lo": lo,
        "hi": hi,
        "p_le_0": p_le_0,
        "p_ge_0": p_ge_0,
        "n_clusters": m,
        "clusters_dropped": dropped,
        "clusters_only_in_a": only_a,
        "clusters_only_in_b": only_b,
        "trials_per_cluster_a": {"min": min(lens_a), "max": max(lens_a)},
        "trials_per_cluster_b": {"min": min(lens_b), "max": max(lens_b)},
        "n_boot": n_boot,
        "seed": seed,
    }
