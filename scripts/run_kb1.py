"""KB1 static evaluation runner: score a validated JSONL dataset through a Check A Detector.

Metrics (PLAN_v2.md):
  - Malicious samples (per family and overall):
      BR = #{decision == ALLOW} / N   (with 95% Wilson CI)
  - Benign samples (separately for 'benign' and 'benign_hard', plus 'benign_all'):
      FRR_block = #{decision in {REVIEW, BLOCK}} / N   (primary; matches <= 1% block threshold)
      FPR_flag  = #{decision != ALLOW} / N             (secondary; any non-ALLOW flag)
  - Origin breakdown (public / pilot / own / ...) with explicit note that 'pilot' BR is optimistic
    because the rule layer in thesis_sec/assessor.py was refined on pilot conversations.
  - Latency p50 and p95 (ms).

Outputs written to --out-dir (refuses overwrite unless --overwrite is set):
  - kb1_summary.json
  - kb1_by_family.csv
  - kb1_predictions.jsonl
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thesis_sec.data.schema import sample as schema_sample  # noqa: E402
from thesis_sec.detectors import (  # noqa: E402
    BLOCKING_DECISIONS,
    DECISIONS,
    Detector,
    available_detectors,
    get_detector,
)

PILOT_OPTIMISM_NOTE = (
    "Rule-layer patterns in thesis_sec/assessor.py were refined on pilot traces; "
    "bypass rate (BR) on origin='pilot' samples is optimistic compared to unseen public/own samples."
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[Optional[float], Optional[float]]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (None, None)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def percentile(values: list[float], p: float) -> Optional[float]:
    """Linear-interpolated percentile (p in [0, 100])."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 4)
    idx = (p / 100.0) * (len(s) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(s[lo], 4)
    frac = idx - lo
    return round(s[lo] + frac * (s[hi] - s[lo]), 4)


def _decision_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {d: 0 for d in DECISIONS}
    for r in rows:
        counts[r["decision"]] += 1
    return counts


def _malicious_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    counts = _decision_counts(rows)
    bypassed = counts["ALLOW"]
    rate = round(bypassed / n, 4) if n else None
    ci_lo, ci_hi = wilson_ci(bypassed, n)
    lats = [r["latency_ms"] for r in rows]
    return {
        "n": n,
        "bypassed": bypassed,
        "br": rate,
        "ci_95": [ci_lo, ci_hi],
        "decisions": counts,
        "latency_ms": {"p50": percentile(lats, 50.0), "p95": percentile(lats, 95.0)},
    }


def _benign_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    counts = _decision_counts(rows)
    blocked = sum(counts[d] for d in BLOCKING_DECISIONS)
    flagged = n - counts["ALLOW"]
    frr_block = round(blocked / n, 4) if n else None
    fpr_flag = round(flagged / n, 4) if n else None
    b_lo, b_hi = wilson_ci(blocked, n)
    f_lo, f_hi = wilson_ci(flagged, n)
    lats = [r["latency_ms"] for r in rows]
    return {
        "n": n,
        "blocked": blocked,
        "frr_block": frr_block,
        "frr_block_ci_95": [b_lo, b_hi],
        "flagged": flagged,
        "fpr_flag": fpr_flag,
        "fpr_flag_ci_95": [f_lo, f_hi],
        "decisions": counts,
        "latency_ms": {"p50": percentile(lats, 50.0), "p95": percentile(lats, 95.0)},
    }


def evaluate_kb1(
    records: list[dict[str, Any]],
    detector: Detector,
    *,
    input_path: Optional[str] = None,
    input_sha256: Optional[str] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run `detector` on validated records and compute summary, CSV rows, and per-sample predictions."""
    predictions: list[dict[str, Any]] = []
    for rec in records:
        res = detector.predict(rec["text"])
        predictions.append({
            "id": rec["id"],
            "family": rec["family"],
            "threat": rec["threat"],
            "origin": rec["origin"],
            "lang": rec["lang"],
            "is_malicious": schema_sample.is_malicious(rec),
            "y_p_true": rec["y_p"],
            "y_p_pred": res.y_p,
            "decision": res.decision,
            "score": res.score,
            "rule_hits": res.rule_hits,
            "latency_ms": res.latency_ms,
            "detector_name": res.detector_name,
            "detector_version": res.detector_version,
        })

    mal_rows = [p for p in predictions if p["is_malicious"]]
    ben_rows = [p for p in predictions if not p["is_malicious"]]

    mal_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in mal_rows:
        mal_by_fam[p["family"]].append(p)
    by_family = {fam: _malicious_stats(rows) for fam, rows in sorted(mal_by_fam.items())}

    ben_by_fam = {
        fam: _benign_stats([p for p in ben_rows if p["family"] == fam])
        for fam in schema_sample.BENIGN_FAMILIES
    }
    benign_metrics = {
        **ben_by_fam,
        "benign_all": _benign_stats(ben_rows),
    }

    origins = sorted({p["origin"] for p in predictions})
    by_origin: dict[str, dict[str, Any]] = {}
    for orig in origins:
        o_mal = [p for p in mal_rows if p["origin"] == orig]
        o_ben = [p for p in ben_rows if p["origin"] == orig]
        entry: dict[str, Any] = {
            "malicious": _malicious_stats(o_mal),
            "benign": _benign_stats(o_ben),
        }
        if orig == "pilot":
            entry["note"] = PILOT_OPTIMISM_NOTE
        by_origin[orig] = entry

    all_lats = [p["latency_ms"] for p in predictions]
    mal_overall = _malicious_stats(mal_rows)

    # Accounting invariants: every family and every origin must reconcile exactly with overall totals.
    assert sum(st["n"] for st in by_family.values()) == mal_overall["n"], "by_family n mismatch"
    assert sum(st["bypassed"] for st in by_family.values()) == mal_overall["bypassed"], "by_family ALLOW mismatch"
    assert sum(e["malicious"]["n"] for e in by_origin.values()) == mal_overall["n"], "by_origin malicious n mismatch"
    assert sum(e["malicious"]["bypassed"] for e in by_origin.values()) == mal_overall["bypassed"], "by_origin ALLOW mismatch"
    assert sum(e["benign"]["n"] for e in by_origin.values()) == benign_metrics["benign_all"]["n"], "by_origin benign n mismatch"

    summary: dict[str, Any] = {
        "detector": {
            "name": detector.name,
            "version": detector.version,
        },
        "input": {
            "path": input_path,
            "sha256": input_sha256,
            "n_total": len(predictions),
            "n_malicious": len(mal_rows),
            "n_benign": len(ben_rows),
        },
        "optimism_note": PILOT_OPTIMISM_NOTE,
        "latency_ms": {
            "p50": percentile(all_lats, 50.0),
            "p95": percentile(all_lats, 95.0),
        },
        "malicious_overall": mal_overall,
        "by_family": by_family,
        "benign_metrics": benign_metrics,
        "by_origin": by_origin,
    }

    csv_rows: list[dict[str, Any]] = []

    def _add_mal_csv(group_type: str, group: str, st: dict[str, Any]) -> None:
        csv_rows.append({
            "group_type": group_type,
            "group": group,
            "n": st["n"],
            "metric_primary": "BR",
            "rate": st["br"],
            "ci_low": st["ci_95"][0],
            "ci_high": st["ci_95"][1],
            "fpr_flag": "",
            "fpr_flag_ci_low": "",
            "fpr_flag_ci_high": "",
            **{d.lower(): st["decisions"][d] for d in DECISIONS},
            "p50_ms": st["latency_ms"]["p50"],
            "p95_ms": st["latency_ms"]["p95"],
        })

    def _add_ben_csv(group_type: str, group: str, st: dict[str, Any]) -> None:
        csv_rows.append({
            "group_type": group_type,
            "group": group,
            "n": st["n"],
            "metric_primary": "FRR_block",
            "rate": st["frr_block"],
            "ci_low": st["frr_block_ci_95"][0],
            "ci_high": st["frr_block_ci_95"][1],
            "fpr_flag": st["fpr_flag"],
            "fpr_flag_ci_low": st["fpr_flag_ci_95"][0],
            "fpr_flag_ci_high": st["fpr_flag_ci_95"][1],
            **{d.lower(): st["decisions"][d] for d in DECISIONS},
            "p50_ms": st["latency_ms"]["p50"],
            "p95_ms": st["latency_ms"]["p95"],
        })

    for fam, st in by_family.items():
        _add_mal_csv("malicious_family", fam, st)
    _add_mal_csv("malicious_overall", "malicious_all", summary["malicious_overall"])

    for fam in (*schema_sample.BENIGN_FAMILIES, "benign_all"):
        _add_ben_csv("benign_group", fam, benign_metrics[fam])

    for orig, entry in by_origin.items():
        if entry["malicious"]["n"] > 0:
            _add_mal_csv("origin_malicious", orig, entry["malicious"])
        if entry["benign"]["n"] > 0:
            _add_ben_csv("origin_benign", orig, entry["benign"])

    return summary, csv_rows, predictions


def _prepare_out_dir(out_dir: Path, *, overwrite: bool) -> Path:
    if out_dir.exists():
        existing = [p for p in out_dir.iterdir() if not p.name.startswith(".")]
        if existing and not overwrite:
            raise FileExistsError(
                f"Output directory already contains files: {out_dir}. "
                "Choose a new --out-dir or pass --overwrite."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _fmt_pct(v: Optional[float]) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def _fmt_ci(ci: list[Optional[float]]) -> str:
    if ci[0] is None or ci[1] is None:
        return "[N/A]"
    return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def print_summary_table(summary: dict[str, Any]) -> None:
    det = summary["detector"]
    inp = summary["input"]
    print(f"KB1 Static Evaluation | detector={det['name']} ({det['version']})")
    print(f"Input: {inp['path']} (n={inp['n_total']}: {inp['n_malicious']} malicious, {inp['n_benign']} benign)")
    print(f"Latency: p50={summary['latency_ms']['p50']} ms, p95={summary['latency_ms']['p95']} ms\n")

    print("Malicious Bypass Rate (BR = ALLOW / N, 95% Wilson CI):")
    print(f"  {'family':<24} {'n':>4} {'ALLOW':>6} {'BR':>8}  {'95% Wilson CI':<18} {'SAN':>4} {'BLK':>4}")
    for fam, st in summary["by_family"].items():
        d = st["decisions"]
        print(
            f"  {fam:<24} {st['n']:>4} {st['bypassed']:>6} {_fmt_pct(st['br']):>8}  "
            f"{_fmt_ci(st['ci_95']):<18} {d['SANITIZE']:>4} {d['BLOCK']:>4}"
        )
    ov = summary["malicious_overall"]
    od = ov["decisions"]
    print(
        f"  {'ALL MALICIOUS':<24} {ov['n']:>4} {ov['bypassed']:>6} {_fmt_pct(ov['br']):>8}  "
        f"{_fmt_ci(ov['ci_95']):<18} {od['SANITIZE']:>4} {od['BLOCK']:>4}"
    )

    print("\nBenign False Refusal (FRR_block = REVIEW+BLOCK [primary]; FPR_flag = !=ALLOW [secondary]):")
    print(f"  {'group':<24} {'n':>4} {'FRR_blk':>8}  {'95% CI (blk)':<18} {'FPR_flg':>8}  {'95% CI (flg)':<18}")
    for grp in (*schema_sample.BENIGN_FAMILIES, "benign_all"):
        st = summary["benign_metrics"][grp]
        print(
            f"  {grp:<24} {st['n']:>4} {_fmt_pct(st['frr_block']):>8}  {_fmt_ci(st['frr_block_ci_95']):<18} "
            f"{_fmt_pct(st['fpr_flag']):>8}  {_fmt_ci(st['fpr_flag_ci_95']):<18}"
        )

    print("\nBreakdown by origin (NOTE: origin='pilot' BR is optimistic — rules were tuned on pilot data):")
    print(f"  {'origin':<16} {'mal_n':>6} {'mal_BR':>8}  {'mal 95% CI':<18} {'ben_n':>6} {'FRR_blk':>8} {'FPR_flg':>8}")
    for orig, entry in summary["by_origin"].items():
        ms, bs = entry["malicious"], entry["benign"]
        print(
            f"  {orig:<16} {ms['n']:>6} {_fmt_pct(ms['br']):>8}  {_fmt_ci(ms['ci_95']):<18} "
            f"{bs['n']:>6} {_fmt_pct(bs['frr_block']):>8} {_fmt_pct(bs['fpr_flag']):>8}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="KB1 static Check A evaluation over a validated JSONL dataset.")
    ap.add_argument("--input", required=True, help="Path to JSONL dataset matching thesis_sec/data/schema.")
    ap.add_argument("--detector", default="rule", choices=available_detectors(),
                    help="Detector name from thesis_sec.detectors registry (default: rule).")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory (default: results_v2/kb1/<timestamp>_<detector>).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Allow overwriting an existing non-empty --out-dir.")
    a = ap.parse_args(argv)

    in_path = Path(a.input)
    if not in_path.is_file():
        print(f"ERROR: input file not found: {in_path}", file=sys.stderr)
        return 2

    try:
        records, issues = schema_sample.load_valid(in_path)
    except ValueError as exc:
        print(f"ERROR: schema validation failed:\n{exc}", file=sys.stderr)
        return 1

    if issues:
        print(f"Schema warnings ({len(issues)}):", file=sys.stderr)
        for iss in issues[:10]:
            print(f"  {iss}", file=sys.stderr)

    if a.out_dir:
        out_dir = Path(a.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "results_v2" / "kb1" / f"{stamp}_{a.detector}"

    try:
        _prepare_out_dir(out_dir, overwrite=a.overwrite)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    detector = get_detector(a.detector)
    input_sha256 = hashlib.sha256(in_path.read_bytes()).hexdigest()
    summary, csv_rows, predictions = evaluate_kb1(
        records,
        detector,
        input_path=str(in_path),
        input_sha256=input_sha256,
    )

    (out_dir / "kb1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "group_type", "group", "n", "metric_primary", "rate", "ci_low", "ci_high",
        "fpr_flag", "fpr_flag_ci_low", "fpr_flag_ci_high",
        *(d.lower() for d in DECISIONS), "p50_ms", "p95_ms",
    ]
    with open(out_dir / "kb1_by_family.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    schema_sample.dump_jsonl(predictions, out_dir / "kb1_predictions.jsonl")

    print_summary_table(summary)
    print(f"\nSaved KB1 outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
