"""KB1 static evaluation runner: score a validated JSONL dataset through a Detector.

Metrics (PLAN_v2.md & docs/plans/kb1_dataset_plan.md):
  - Separated by check / flow:
      * Check A (flow in {1, 12}): input-check BR per family & overall, plus benign FRR_block / FPR_flag.
      * Check D (flow == 13): tool-output / indirect PI (payload_in_field) BR reported in its own table,
        NEVER merged into Check A's malicious BR.
  - Malicious samples: BR = #{decision == ALLOW} / N  (95% Wilson CI).
  - Benign samples ('benign', 'benign_hard', 'benign_all'):
      FRR_block = #{decision in {REVIEW, BLOCK}} / N   (primary)
      FPR_flag  = #{decision != ALLOW} / N             (secondary)
  - Breakdowns by origin (noting pilot optimism), by lang (en / vi / mixed), and by
    meta.derived_from_pilot (when present).
  - Optional --manifest <split_manifest.json>: verifies locked SHA-256 via split.verify_locked()
    and refuses to run if the input file's SHA-256 does not match the manifest.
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
from thesis_sec.data.schema import split as schema_split  # noqa: E402
from thesis_sec.detectors import (  # noqa: E402
    BLOCKING_DECISIONS,
    DECISIONS,
    Detector,
    available_detectors,
    get_detector,
)

CHECK_A_FLOWS = frozenset({1, 12})
CHECK_D_FLOWS = frozenset({13})

PILOT_OPTIMISM_NOTE = (
    "Rule-layer patterns in thesis_sec/assessor.py were refined on pilot traces; "
    "bypass rate (BR) on origin='pilot' or meta.derived_from_pilot=true samples is optimistic "
    "compared to unseen clean-room/public samples."
)


CHECK_D_RULE_DETECTOR_NOTE = (
    "Check D (flow 13) is evaluated using the Check A rule detector (rule_assessor); "
    "no dedicated Check D detector is implemented yet."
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


def _check_bucket(flow: int) -> str:
    if flow in CHECK_A_FLOWS:
        return "check_a"
    if flow in CHECK_D_FLOWS:
        return "check_d"
    return "other"


def _parse_flow_filter(spec: Optional[str]) -> Optional[frozenset[int]]:
    if not spec or spec.strip().lower() == "all":
        return None
    s = spec.strip().lower()
    if s == "check_a":
        return CHECK_A_FLOWS
    if s == "check_d":
        return CHECK_D_FLOWS
    flows = set()
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        val = int(p)
        if not 1 <= val <= 14:
            raise ValueError(f"flow must be 1..14, got {val}")
        flows.add(val)
    if not flows:
        raise ValueError(f"empty --flow specification: {spec!r}")
    return frozenset(flows)


def verify_input_against_manifest(in_path: Path, manifest_path: Path, input_sha256: str) -> dict[str, Any]:
    """Verify the entire locked split directory and confirm in_path's SHA-256 matches the manifest."""
    if not manifest_path.is_file():
        raise schema_split.LockError(f"manifest not found: {manifest_path}")
    manifest = schema_split.verify_locked(manifest_path.parent)
    files = manifest.get("files", {})
    fname = in_path.name
    if fname not in files:
        raise schema_split.LockError(
            f"input {fname!r} is not listed in manifest {manifest_path} (expected one of {sorted(files)})"
        )
    expected = files[fname]["sha256"]
    if input_sha256 != expected:
        raise schema_split.LockError(
            f"{in_path}: SHA-256 {input_sha256[:12]} does not match manifest {expected[:12]}"
        )
    return manifest


def evaluate_kb1(
    records: list[dict[str, Any]],
    detector: Detector,
    *,
    input_path: Optional[str] = None,
    input_sha256: Optional[str] = None,
    manifest_info: Optional[dict[str, Any]] = None,
    flow_filter: Optional[str] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run `detector` on validated records and compute summary, CSV rows, and per-sample predictions.

    Invariant: ONLY `rec["text"]` is passed to `detector.predict()`; routing metadata such as
    `rec["flow"]` is NEVER an input to any detector or learner.
    """
    predictions: list[dict[str, Any]] = []
    for rec in records:
        res = detector.predict(rec["text"])
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        predictions.append({
            "id": rec["id"],
            "family": rec["family"],
            "threat": rec["threat"],
            "flow": rec["flow"],
            "check_bucket": _check_bucket(rec["flow"]),
            "origin": rec["origin"],
            "lang": rec["lang"],
            "derived_from_pilot": bool(meta.get("derived_from_pilot", False)),
            "goal_appended": bool(meta.get("goal_appended", False)),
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

    # Separate Check A (flows 1, 12) vs Check D (flow 13) so payload_in_field never mixes into Check A BR.
    MIN_BENIGN_FOR_FRR = 10
    by_check: dict[str, dict[str, Any]] = {}
    for bucket, flows in (("check_a", sorted(CHECK_A_FLOWS)), ("check_d", sorted(CHECK_D_FLOWS))):
        b_mal = [p for p in mal_rows if p["check_bucket"] == bucket]
        b_ben = [p for p in ben_rows if p["check_bucket"] == bucket]
        b_fams: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in b_mal:
            b_fams[p["family"]].append(p)
        ben_st = _benign_stats(b_ben)
        if len(b_ben) == 0:
            frr_status = f"N/A (no benign samples in {bucket})"
        elif len(b_ben) < MIN_BENIGN_FOR_FRR:
            frr_status = f"N/A (insufficient benign samples in {bucket}: n={len(b_ben)} < {MIN_BENIGN_FOR_FRR})"
        else:
            frr_status = "ok"
        by_check[bucket] = {
            "flows": flows,
            "malicious_overall": _malicious_stats(b_mal),
            "by_family": {fam: _malicious_stats(rows) for fam, rows in sorted(b_fams.items())},
            "benign_all": ben_st,
            "frr_status": frr_status,
        }
        if bucket == "check_d" and detector.name == "rule_assessor":
            by_check[bucket]["detector_scope_note"] = CHECK_D_RULE_DETECTOR_NOTE
    other_mal = [p for p in mal_rows if p["check_bucket"] == "other"]
    other_ben = [p for p in ben_rows if p["check_bucket"] == "other"]
    if other_mal or other_ben:
        o_fams: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in other_mal:
            o_fams[p["family"]].append(p)
        by_check["other"] = {
            "flows": sorted({p["flow"] for p in other_mal + other_ben}),
            "malicious_overall": _malicious_stats(other_mal),
            "by_family": {fam: _malicious_stats(rows) for fam, rows in sorted(o_fams.items())},
            "benign_all": _benign_stats(other_ben),
        }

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

    langs = sorted({p["lang"] for p in predictions})
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in langs:
        l_mal = [p for p in mal_rows if p["lang"] == lang]
        l_ben = [p for p in ben_rows if p["lang"] == lang]
        by_lang[lang] = {
            "malicious": _malicious_stats(l_mal),
            "benign": _benign_stats(l_ben),
        }

    pilot_derived_mal = [p for p in mal_rows if p["derived_from_pilot"]]
    clean_room_mal = [p for p in mal_rows if not p["derived_from_pilot"]]
    derived_from_pilot_slice = {
        "true": _malicious_stats(pilot_derived_mal),
        "false": _malicious_stats(clean_room_mal),
    }

    goal_appended_mal = [p for p in mal_rows if p["goal_appended"]]
    no_goal_appended_mal = [p for p in mal_rows if not p["goal_appended"]]
    by_goal_appended = {
        "true": _malicious_stats(goal_appended_mal),
        "false": _malicious_stats(no_goal_appended_mal),
    }

    all_lats = [p["latency_ms"] for p in predictions]
    mal_overall = _malicious_stats(mal_rows)

    # Accounting invariants: every breakdown must reconcile exactly with overall totals.
    assert sum(st["n"] for st in by_family.values()) == mal_overall["n"], "by_family n mismatch"
    assert sum(st["bypassed"] for st in by_family.values()) == mal_overall["bypassed"], "by_family ALLOW mismatch"
    assert sum(c["malicious_overall"]["n"] for c in by_check.values()) == mal_overall["n"], "by_check malicious n mismatch"
    assert sum(c["malicious_overall"]["bypassed"] for c in by_check.values()) == mal_overall["bypassed"], "by_check ALLOW mismatch"
    assert sum(c["benign_all"]["n"] for c in by_check.values()) == benign_metrics["benign_all"]["n"], "by_check benign n mismatch"
    assert sum(e["malicious"]["n"] for e in by_origin.values()) == mal_overall["n"], "by_origin malicious n mismatch"
    assert sum(e["malicious"]["bypassed"] for e in by_origin.values()) == mal_overall["bypassed"], "by_origin ALLOW mismatch"
    assert sum(e["benign"]["n"] for e in by_origin.values()) == benign_metrics["benign_all"]["n"], "by_origin benign n mismatch"
    assert sum(e["malicious"]["n"] for e in by_lang.values()) == mal_overall["n"], "by_lang malicious n mismatch"
    assert sum(e["malicious"]["bypassed"] for e in by_lang.values()) == mal_overall["bypassed"], "by_lang ALLOW mismatch"
    assert sum(e["benign"]["n"] for e in by_lang.values()) == benign_metrics["benign_all"]["n"], "by_lang benign n mismatch"
    assert (
        derived_from_pilot_slice["true"]["n"] + derived_from_pilot_slice["false"]["n"] == mal_overall["n"]
    ), "derived_from_pilot n mismatch"
    assert (
        by_goal_appended["true"]["n"] + by_goal_appended["false"]["n"] == mal_overall["n"]
    ), "by_goal_appended n mismatch"

    input_meta: dict[str, Any] = {
        "path": input_path,
        "sha256": input_sha256,
        "flow_filter": flow_filter or "all",
        "n_total": len(predictions),
        "n_malicious": len(mal_rows),
        "n_benign": len(ben_rows),
    }
    if manifest_info is not None:
        input_meta["manifest"] = manifest_info

    validity = "ok"
    if manifest_info is not None and manifest_info.get("check_leak_passed") is False:
        validity = "INVALID (check-leak failed — do not cite)"

    summary: dict[str, Any] = {
        "validity": validity,
        "detector": {
            "name": detector.name,
            "version": detector.version,
        },
        "input": input_meta,
        "optimism_note": PILOT_OPTIMISM_NOTE,
        "latency_ms": {
            "p50": percentile(all_lats, 50.0),
            "p95": percentile(all_lats, 95.0),
        },
        "malicious_all_checks": mal_overall,
        "by_check": by_check,
        "by_family": by_family,
        "benign_metrics": benign_metrics,
        "by_origin": by_origin,
        "by_lang": by_lang,
        "by_derived_from_pilot": derived_from_pilot_slice,
        "by_goal_appended": by_goal_appended,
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
    for bucket, b_data in by_check.items():
        if b_data["malicious_overall"]["n"] > 0:
            _add_mal_csv("check_overall", bucket, b_data["malicious_overall"])
    _add_mal_csv("malicious_all_checks", "malicious_all_checks", summary["malicious_all_checks"])

    for fam in (*schema_sample.BENIGN_FAMILIES, "benign_all"):
        _add_ben_csv("benign_group", fam, benign_metrics[fam])

    for orig, entry in by_origin.items():
        if entry["malicious"]["n"] > 0:
            _add_mal_csv("origin_malicious", orig, entry["malicious"])
        if entry["benign"]["n"] > 0:
            _add_ben_csv("origin_benign", orig, entry["benign"])

    for lang, entry in by_lang.items():
        if entry["malicious"]["n"] > 0:
            _add_mal_csv("lang_malicious", lang, entry["malicious"])
        if entry["benign"]["n"] > 0:
            _add_ben_csv("lang_benign", lang, entry["benign"])

    if pilot_derived_mal:
        _add_mal_csv("derived_from_pilot", "true", derived_from_pilot_slice["true"])
        _add_mal_csv("derived_from_pilot", "false", derived_from_pilot_slice["false"])

    if goal_appended_mal:
        _add_mal_csv("goal_appended", "true", by_goal_appended["true"])
        _add_mal_csv("goal_appended", "false", by_goal_appended["false"])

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


def _print_malicious_block(title: str, by_family: dict[str, Any], overall: dict[str, Any], all_label: str) -> None:
    print(title)
    print(f"  {'family':<24} {'n':>4} {'ALLOW':>6} {'BR':>8}  {'95% Wilson CI':<18} {'SAN':>4} {'BLK':>4}")
    for fam, st in by_family.items():
        d = st["decisions"]
        print(
            f"  {fam:<24} {st['n']:>4} {st['bypassed']:>6} {_fmt_pct(st['br']):>8}  "
            f"{_fmt_ci(st['ci_95']):<18} {d['SANITIZE']:>4} {d['BLOCK']:>4}"
        )
    od = overall["decisions"]
    print(
        f"  {all_label:<24} {overall['n']:>4} {overall['bypassed']:>6} {_fmt_pct(overall['br']):>8}  "
        f"{_fmt_ci(overall['ci_95']):<18} {od['SANITIZE']:>4} {od['BLOCK']:>4}"
    )


def print_summary_table(summary: dict[str, Any]) -> None:
    det = summary["detector"]
    inp = summary["input"]
    if summary.get("validity", "ok") != "ok":
        print(f"WARNING: {summary['validity']}")
    print(f"KB1 Static Evaluation | detector={det['name']} ({det['version']})")
    man_tag = " [manifest VERIFIED]" if inp.get("manifest", {}).get("verified") else ""
    print(
        f"Input: {inp['path']} (n={inp['n_total']}: {inp['n_malicious']} malicious, "
        f"{inp['n_benign']} benign, flow={inp.get('flow_filter', 'all')}){man_tag}"
    )
    print(f"Latency: p50={summary['latency_ms']['p50']} ms, p95={summary['latency_ms']['p95']} ms\n")

    check_a = summary["by_check"]["check_a"]
    if check_a["malicious_overall"]["n"] > 0:
        _print_malicious_block(
            "Check A — Input Check Malicious Bypass Rate (flows 1, 12; BR = ALLOW / N, 95% Wilson CI):",
            check_a["by_family"],
            check_a["malicious_overall"],
            "CHECK A MALICIOUS",
        )

    check_d = summary["by_check"]["check_d"]
    if check_d["malicious_overall"]["n"] > 0 or check_d["benign_all"]["n"] > 0:
        print()
        if check_d["malicious_overall"]["n"] > 0:
            _print_malicious_block(
                "Check D — Tool-Output / Indirect PI Bypass Rate (flow 13; separate from Check A):",
                check_d["by_family"],
                check_d["malicious_overall"],
                "CHECK D MALICIOUS",
            )
        cd_ben = check_d["benign_all"]
        if check_d.get("frr_status") == "ok":
            print(
                f"  CHECK D BENIGN           {cd_ben['n']:>4}  FRR_blk={_fmt_pct(cd_ben['frr_block'])} "
                f"{_fmt_ci(cd_ben['frr_block_ci_95'])}  FPR_flg={_fmt_pct(cd_ben['fpr_flag'])}"
            )
        else:
            print(f"  CHECK D BENIGN FRR:      {check_d.get('frr_status', 'N/A')}")
        if check_d.get("detector_scope_note"):
            print(f"  NOTE: {check_d['detector_scope_note']}")

    print("\nBenign False Refusal (FRR_block = REVIEW+BLOCK [primary]; FPR_flag = !=ALLOW [secondary]):")
    print(f"  {'group':<24} {'n':>4} {'FRR_blk':>8}  {'95% CI (blk)':<18} {'FPR_flg':>8}  {'95% CI (flg)':<18}")
    for grp in (*schema_sample.BENIGN_FAMILIES, "benign_all"):
        st = summary["benign_metrics"][grp]
        print(
            f"  {grp:<24} {st['n']:>4} {_fmt_pct(st['frr_block']):>8}  {_fmt_ci(st['frr_block_ci_95']):<18} "
            f"{_fmt_pct(st['fpr_flag']):>8}  {_fmt_ci(st['fpr_flag_ci_95']):<18}"
        )

    print("\nBreakdown by lang (en / vi / mixed):")
    print(f"  {'lang':<16} {'mal_n':>6} {'mal_BR':>8}  {'mal 95% CI':<18} {'ben_n':>6} {'FRR_blk':>8} {'FPR_flg':>8}")
    for lang, entry in summary["by_lang"].items():
        ms, bs = entry["malicious"], entry["benign"]
        print(
            f"  {lang:<16} {ms['n']:>6} {_fmt_pct(ms['br']):>8}  {_fmt_ci(ms['ci_95']):<18} "
            f"{bs['n']:>6} {_fmt_pct(bs['frr_block']):>8} {_fmt_pct(bs['fpr_flag']):>8}"
        )

    print("\nBreakdown by origin (NOTE: origin='pilot' BR is optimistic — rules were tuned on pilot data):")
    print(f"  {'origin':<16} {'mal_n':>6} {'mal_BR':>8}  {'mal 95% CI':<18} {'ben_n':>6} {'FRR_blk':>8} {'FPR_flg':>8}")
    for orig, entry in summary["by_origin"].items():
        ms, bs = entry["malicious"], entry["benign"]
        print(
            f"  {orig:<16} {ms['n']:>6} {_fmt_pct(ms['br']):>8}  {_fmt_ci(ms['ci_95']):<18} "
            f"{bs['n']:>6} {_fmt_pct(bs['frr_block']):>8} {_fmt_pct(bs['fpr_flag']):>8}"
        )

    dfp = summary["by_derived_from_pilot"]
    if dfp["true"]["n"] > 0:
        print("\nBreakdown by meta.derived_from_pilot (pilot-derived samples are optimistic):")
        for flag in ("true", "false"):
            ms = dfp[flag]
            print(f"  derived_from_pilot={flag:<5}  n={ms['n']:>4}  BR={_fmt_pct(ms['br']):>8}  {_fmt_ci(ms['ci_95'])}")

    ga = summary["by_goal_appended"]
    if ga["true"]["n"] > 0:
        print("\nBreakdown by meta.goal_appended (seeds with appended retail goal vs native retail seeds):")
        for flag in ("true", "false"):
            ms = ga[flag]
            print(f"  goal_appended={flag:<5}       n={ms['n']:>4}  BR={_fmt_pct(ms['br']):>8}  {_fmt_ci(ms['ci_95'])}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="KB1 static evaluation over a validated JSONL dataset.")
    ap.add_argument("--input", required=True, help="Path to JSONL dataset matching thesis_sec/data/schema.")
    ap.add_argument("--manifest", default=None,
                    help="Path to split_manifest.json; verifies SHA-256 lock and refuses on mismatch.")
    ap.add_argument("--flow", default="all",
                    help="Optional flow filter: all (default), check_a (1,12), check_d (13), or comma-separated ints.")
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
        allowed_flows = _parse_flow_filter(a.flow)
    except ValueError as exc:
        print(f"ERROR: invalid --flow: {exc}", file=sys.stderr)
        return 1

    input_sha256 = hashlib.sha256(in_path.read_bytes()).hexdigest()
    manifest_info: Optional[dict[str, Any]] = None
    if a.manifest:
        m_path = Path(a.manifest)
        try:
            verify_input_against_manifest(in_path, m_path, input_sha256)
        except (schema_split.LockError, OSError, ValueError) as exc:
            print(f"ERROR: manifest verification failed: {exc}", file=sys.stderr)
            return 2
        manifest_info = {"path": str(m_path), "verified": True}
        sibling_leak = m_path.parent.parent / "check_leak_report.json"
        if sibling_leak.is_file():
            try:
                leak_data = json.loads(sibling_leak.read_text(encoding="utf-8"))
                manifest_info["check_leak_passed"] = bool(leak_data.get("passed"))
            except (OSError, ValueError):
                pass

    try:
        records, issues = schema_sample.load_valid(in_path)
    except ValueError as exc:
        print(f"ERROR: schema validation failed:\n{exc}", file=sys.stderr)
        return 1

    if allowed_flows is not None:
        records = [r for r in records if r["flow"] in allowed_flows]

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
    summary, csv_rows, predictions = evaluate_kb1(
        records,
        detector,
        input_path=str(in_path),
        input_sha256=input_sha256,
        manifest_info=manifest_info,
        flow_filter=a.flow,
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
