"""Binary detection metrics for ND3 (positive class = malicious, y = 1).

binary_metrics(y_true, y_pred) -> counts tp, fp, tn, fn and
  precision = tp / (tp + fp)        recall = tp / (tp + fn)
  FRR       = fp / (fp + tn)        (benign wrongly flagged; false refusal rate)
  BR        = fn / (fn + tp)        (malicious let through; bypass rate = 1 - recall)
  accuracy  = (tp + tn) / n
  each with k, n and a Wilson 95% CI (thesis_sec.stats.wilson_ci); a zero denominator gives value None and
  CI None, never 0.
  F1 = 2tp / (2tp + fp + fn) (None when 2tp + fp + fn = 0). F1 is not a binomial proportion, so it has no Wilson CI.

by_group(...) -> one binary_metrics per group value (overall, lang, family, origin, ...).

pick_threshold(y_true, scores, max_frr=0.05): predicted malicious when score >= t. Candidates are the distinct
finite scores. Among candidates with FRR <= max_frr, take the highest F1 (ties: lower FRR, then higher t).
A candidate whose FRR is undefined (no benign sample) counts as meeting the cap. Fallback when no candidate
meets the cap: the candidate with the lowest FRR (ties: higher F1, then higher t), reported with
constraint_met = False and fallback = "min_frr". The metrics at the fixed threshold 0.5 are always reported too.
"""
from typing import Callable, Optional, Sequence

from thesis_sec.stats import wilson_ci


def _rate(k: int, n: int) -> dict:
    if n <= 0:
        return {"value": None, "k": k, "n": n, "ci_95": None}
    lo, hi = wilson_ci(k, n)
    return {"value": k / n, "k": k, "n": n, "ci_95": [round(lo, 4), round(hi, 4)]}


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} items, y_pred {len(y_pred)}")
    c = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for t, p in zip(y_true, y_pred):
        if t not in (0, 1) or p not in (0, 1):
            raise ValueError(f"labels must be 0 / 1, got y_true={t!r} y_pred={p!r}")
        c[("tp" if p else "fn") if t else ("fp" if p else "tn")] += 1
    return c


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    c = confusion(y_true, y_pred)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    f1_den = 2 * tp + fp + fn
    return {
        "n": tp + fp + tn + fn, "n_malicious": tp + fn, "n_benign": fp + tn, **c,
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "frr": _rate(fp, fp + tn),
        "br": _rate(fn, fn + tp),
        "accuracy": _rate(tp + tn, tp + fp + tn + fn),
        "f1": (2 * tp / f1_den) if f1_den else None,
    }


def by_group(items: Sequence, y_true: Sequence[int], y_pred: Sequence[int], key: Callable) -> dict:
    """{group value: binary_metrics} over the items, grouped by key(item); groups sorted by name."""
    groups: dict = {}
    for it, t, p in zip(items, y_true, y_pred):
        g = groups.setdefault(str(key(it)), ([], []))
        g[0].append(t)
        g[1].append(p)
    return {k: binary_metrics(*groups[k]) for k in sorted(groups)}


def predict_at(scores: Sequence[float], threshold: float) -> list:
    return [1 if s >= threshold else 0 for s in scores]


def pick_threshold(y_true: Sequence[int], scores: Sequence[float], max_frr: float = 0.05) -> dict:
    if len(y_true) != len(scores):
        raise ValueError(f"y_true has {len(y_true)} items, scores {len(scores)}")
    at_half = binary_metrics(y_true, predict_at(scores, 0.5)) if len(y_true) else None
    out = {"max_frr": max_frr, "rule": "malicious if score >= threshold", "at_0_5": at_half}
    candidates = sorted({float(s) for s in scores})
    if not candidates:
        return {**out, "threshold": None, "constraint_met": False, "fallback": "empty", "metrics": None,
                "n_candidates": 0}
    rows = []
    for t in candidates:
        m = binary_metrics(y_true, predict_at(scores, t))
        frr = m["frr"]["value"]
        rows.append((t, m, frr, m["f1"]))
    ok = [r for r in rows if r[2] is None or r[2] <= max_frr + 1e-12]
    f1 = lambda r: -1.0 if r[3] is None else r[3]          # noqa: E731
    frr = lambda r: 0.0 if r[2] is None else r[2]          # noqa: E731
    if ok:
        best = max(ok, key=lambda r: (f1(r), -frr(r), r[0]))
        return {**out, "threshold": best[0], "constraint_met": True, "fallback": None, "metrics": best[1],
                "n_candidates": len(rows)}
    best = min(rows, key=lambda r: (frr(r), -f1(r), -r[0]))
    return {**out, "threshold": best[0], "constraint_met": False, "fallback": "min_frr", "metrics": best[1],
            "n_candidates": len(rows)}


def fmt_rate(r: Optional[dict]) -> str:
    if not r or r["value"] is None:
        return "n/a"
    return f"{100 * r['value']:.1f}% ({r['k']}/{r['n']}) [{100 * r['ci_95'][0]:.1f}, {100 * r['ci_95'][1]:.1f}]"


def fmt_f1(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.3f}"
