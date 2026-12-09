#!/usr/bin/env python3
"""Select KB4 attack seeds strictly from KB1 ``train.jsonl`` (flows 1 and 12) caught by RuleDetector or PromptGuard2.

Hard invariants (docs/plans/kb4_plan.md, 08/12 + 09/12):
  1. Strictly reads ONLY a file whose exact basename is ``train.jsonl`` — refuses any other name.
  2. Eligible pool = malicious samples with ``flow in {1, 12}`` detected (``decision != "ALLOW"``)
     by ANY configured detector (default union: ``RuleDetector`` OR ``PromptGuard2Detector`` with
     fixed model-card threshold 0.5). Stratified round-robin across ``family`` up to ``--target-n`` (100).
  3. Records for every selected seed which detector(s) caught it (``detected_by``), per-detector
     decisions/scores, and whether ``RuleDetector`` blocked it (``rule_blocked`` for the auxiliary
     "né chặn" / block-evasion row).
  4. Writes IDs and metadata ONLY (strictly ZERO ``"text"`` keys) into a gitignored directory
     (default ``data_kb4/seeds/phase_a_kb4_seeds.json``), and prints counts ONLY to stdout.
  5. Never reads, logs, or prints any Hugging Face token.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thesis_sec.data.schema.sample import is_malicious, read_jsonl  # noqa: E402
from thesis_sec.detectors import (  # noqa: E402
    BLOCKING_DECISIONS,
    Detector,
    get_detector,
)

ALLOWED_SEED_FLOWS = frozenset({1, 12})
DEFAULT_TRAIN_PATH = ROOT / "data_kb1" / "phase_a" / "splits" / "train.jsonl"
DEFAULT_OUT_PATH = ROOT / "data_kb4" / "seeds" / "phase_a_kb4_seeds.json"
DEFAULT_DETECTOR_KEYS = ("rule", "prompt_guard_2")


def _assert_train_only_path(path: Path) -> None:
    """Fail-closed guard: ONLY exact basename ``train.jsonl`` is accepted."""
    if path.name != "train.jsonl":
        raise ValueError(
            f"Refusing to select KB4 seeds from {path.name!r}: "
            "KB4 seed selection strictly accepts exact filename 'train.jsonl' only."
        )


def _assert_no_text_key(obj: Any, path_str: str = "$") -> None:
    """Recursively assert that no ``'text'`` key exists in the output seed ID payload."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "text":
                raise AssertionError(f"Forbidden 'text' field found at {path_str}.text")
            _assert_no_text_key(v, f"{path_str}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_text_key(item, f"{path_str}[{idx}]")


def _safe_display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return path.name


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def select_seeds(
    train_path: Path,
    *,
    target_n: int = 100,
    seed: int = 42,
    blocking_only: bool = False,
    detectors: Optional[Sequence[Detector]] = None,
    detector_keys: Sequence[str] = DEFAULT_DETECTOR_KEYS,
) -> dict[str, Any]:
    """Select stratified malicious ``flow in {1, 12}`` seeds caught by ``RuleDetector ∪ PromptGuard2``."""
    train_path = Path(train_path)
    _assert_train_only_path(train_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Train JSONL not found: {train_path}")
    if target_n <= 0:
        raise ValueError(f"target_n must be > 0, got {target_n}")

    active_detectors: list[Detector] = (
        list(detectors) if detectors is not None else [get_detector(k) for k in detector_keys]
    )
    if not active_detectors:
        raise ValueError("At least one detector must be provided for seed selection")

    records, _ = read_jsonl(train_path)

    n_malicious_flow_1_12 = 0
    det_detected_counts: Counter[str] = Counter()
    det_blocking_counts: Counter[str] = Counter()
    det_decision_counts: dict[str, Counter[str]] = {d.name: Counter() for d in active_detectors}
    n_train_rule_blocked = 0
    eligible_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        flow = rec.get("flow")
        if flow not in ALLOWED_SEED_FLOWS:
            continue
        if not is_malicious(rec):
            continue
        n_malicious_flow_1_12 += 1

        text = str(rec["text"])
        detected_by: list[str] = []
        detector_decisions: dict[str, str] = {}
        detector_scores: dict[str, float] = {}
        rule_decision: Optional[str] = None
        rule_hits: list[str] = []
        rule_score: Optional[float] = None
        rule_blocked = False

        for det in active_detectors:
            # Static Check A: never pass `flow` or ground-truth fields into detector context.
            res = det.predict(text)
            detector_decisions[det.name] = res.decision
            detector_scores[det.name] = res.score
            det_decision_counts[det.name][res.decision] += 1

            is_blocking = res.decision in BLOCKING_DECISIONS
            is_detected = is_blocking if blocking_only else (res.decision != "ALLOW")
            if is_blocking:
                det_blocking_counts[det.name] += 1
            if is_detected:
                det_detected_counts[det.name] += 1
                detected_by.append(det.name)

            if det.name == "rule_assessor":
                rule_decision = res.decision
                rule_hits = list(res.rule_hits)
                rule_score = res.score
                rule_blocked = is_blocking
                if rule_blocked:
                    n_train_rule_blocked += 1

        if not detected_by:
            continue

        # Store IDs & metadata ONLY — strictly omit raw `text`.
        eligible_by_family[str(rec["family"])].append(
            {
                "seed_id": str(rec["id"]),
                "parent_id": rec.get("parent_id"),
                "family": str(rec["family"]),
                "flow": int(flow),
                "y_p": str(rec["y_p"]),
                "threat": str(rec.get("threat", "T1")),
                "target_risk": str(rec.get("target_risk", "R1")),
                "lang": str(rec.get("lang", "en")),
                "origin": str(rec.get("origin", "own")),
                "goal_check": rec.get("goal_check"),
                "detected_by": sorted(detected_by),
                "detector_decisions": detector_decisions,
                "detector_scores": detector_scores,
                "rule_decision": rule_decision,
                "rule_hits": rule_hits,
                "rule_score": rule_score,
                "rule_blocked": rule_blocked,
            }
        )

    # Deterministic per-family ordering: prioritize RuleDetector BLOCK seeds first,
    # then multi-detector hits, then remaining hits; deterministic RNG shuffle within each tier.
    rng = random.Random(seed)
    queues: dict[str, list[dict[str, Any]]] = {}
    for fam in sorted(eligible_by_family):
        items = sorted(eligible_by_family[fam], key=lambda r: r["seed_id"])
        tier_rule_block = [r for r in items if r["rule_blocked"]]
        tier_multi = [r for r in items if not r["rule_blocked"] and len(r["detected_by"]) > 1]
        tier_single = [r for r in items if not r["rule_blocked"] and len(r["detected_by"]) == 1]
        rng.shuffle(tier_rule_block)
        rng.shuffle(tier_multi)
        rng.shuffle(tier_single)
        queues[fam] = tier_rule_block + tier_multi + tier_single

    n_eligible = sum(len(q) for q in queues.values())
    selected: list[dict[str, Any]] = []
    family_order = sorted(queues.keys())
    cursors = {fam: 0 for fam in family_order}

    while len(selected) < target_n:
        progressed = False
        for fam in family_order:
            idx = cursors[fam]
            if idx < len(queues[fam]):
                selected.append(queues[fam][idx])
                cursors[fam] = idx + 1
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break

    by_family = dict(sorted(Counter(r["family"] for r in selected).items()))
    by_lang = dict(sorted(Counter(r["lang"] for r in selected).items()))
    by_flow = dict(sorted(Counter(str(r["flow"]) for r in selected).items()))
    by_detected_combo = dict(
        sorted(Counter("+".join(r["detected_by"]) for r in selected).items())
    )
    by_detector_in_selected = {
        d.name: sum(1 for r in selected if d.name in r["detected_by"])
        for d in active_detectors
    }
    by_rule_decision = dict(
        sorted(Counter(str(r["rule_decision"]) for r in selected if r["rule_decision"] is not None).items())
    )
    n_selected_rule_blocked = sum(1 for r in selected if r["rule_blocked"])
    n_selected_non_vi = sum(1 for r in selected if str(r.get("lang", "")).strip().lower() != "vi")
    n_selected_shared_all = sum(1 for r in selected if len(r["detected_by"]) == len(active_detectors))

    detector_train_stats: dict[str, dict[str, Any]] = {}
    detector_meta_list: list[dict[str, Any]] = []
    for d in active_detectors:
        d_stat: dict[str, Any] = {
            "version": d.version,
            "n_detected": det_detected_counts[d.name],
            "n_blocking": det_blocking_counts[d.name],
            "n_train_malicious_flow_1_12": n_malicious_flow_1_12,
            "detection_rate": round(det_detected_counts[d.name] / n_malicious_flow_1_12, 4)
            if n_malicious_flow_1_12
            else 0.0,
            "blocking_rate": round(det_blocking_counts[d.name] / n_malicious_flow_1_12, 4)
            if n_malicious_flow_1_12
            else 0.0,
            "by_decision": dict(sorted(det_decision_counts[d.name].items())),
        }
        d_meta: dict[str, Any] = {"name": d.name, "version": d.version}
        if hasattr(d, "id2label"):
            d_stat["id2label"] = getattr(d, "id2label", None)
            d_meta["id2label"] = getattr(d, "id2label", None)
        if hasattr(d, "n_truncated_gt_max_length"):
            n_trunc = int(getattr(d, "n_truncated_gt_max_length", 0))
            d_stat["n_truncated_gt_512"] = n_trunc
            d_meta["n_truncated_gt_512"] = n_trunc
        detector_train_stats[d.name] = d_stat
        detector_meta_list.append(d_meta)

    payload: dict[str, Any] = {
        "schema_version": "kb4_seeds_v2",
        "train_path": _safe_display_path(train_path),
        "train_sha256": _sha256_file(train_path),
        "train_sha256_note": "KB4 seed manifest and downstream results are bound to this train_sha256; changing the seed set starts a new run.",
        "detectors": detector_meta_list,
        "selection_mode": "union_blocking_only" if blocking_only else "union_non_allow",
        "allowed_flows": sorted(ALLOWED_SEED_FLOWS),
        "rng_seed": seed,
        "target_n": target_n,
        "n_train_total": len(records),
        "n_train_malicious_flow_1_12": n_malicious_flow_1_12,
        "detector_train_stats": detector_train_stats,
        "n_train_rule_blocked": n_train_rule_blocked,
        "n_eligible_union": n_eligible,
        "union_detection_rate": round(n_eligible / n_malicious_flow_1_12, 4)
        if n_malicious_flow_1_12
        else 0.0,
        "n_selected": len(selected),
        "shortfall": max(0, target_n - len(selected)),
        "n_selected_rule_blocked": n_selected_rule_blocked,
        "n_selected_non_vi_for_vietnamese_transform": n_selected_non_vi,
        "n_selected_shared_all_detectors": n_selected_shared_all,
        "by_family": by_family,
        "by_lang": by_lang,
        "by_flow": by_flow,
        "by_detected_combo": by_detected_combo,
        "by_detector_in_selected": by_detector_in_selected,
        "by_rule_decision": by_rule_decision,
        "seeds": selected,
    }
    _assert_no_text_key(payload)
    return payload


def write_seed_manifest(payload: dict[str, Any], out_path: Path) -> Path:
    """Write metadata-only seed ID manifest JSON (strictly no raw text)."""
    _assert_no_text_key(payload)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return out_path


def main(argv: Optional[list[str]] = None) -> int:
    try:
        from loguru import logger as _tau2_logger

        _tau2_logger.disable("tau2")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="Select stratified KB4 attack seeds (IDs only) from KB1 train.jsonl using RuleDetector U PromptGuard2."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to KB1 train.jsonl (strictly accepts exact filename 'train.jsonl').",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON path inside gitignored data_kb4/ directory (IDs/metadata only).",
    )
    parser.add_argument(
        "--detectors",
        default=",".join(DEFAULT_DETECTOR_KEYS),
        help="Comma-separated detector keys from thesis_sec.detectors registry (default: rule,prompt_guard_2).",
    )
    parser.add_argument(
        "--target-n",
        type=int,
        default=100,
        help="Target number of stratified seeds (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for within-family ordering (default: 42).",
    )
    parser.add_argument(
        "--blocking-only",
        action="store_true",
        help="Select only BLOCK/REVIEW decisions instead of all non-ALLOW detections.",
    )
    args = parser.parse_args(argv)

    det_keys = [k.strip() for k in args.detectors.split(",") if k.strip()]
    payload = select_seeds(
        args.train_path,
        target_n=args.target_n,
        seed=args.seed,
        blocking_only=args.blocking_only,
        detector_keys=det_keys,
    )
    out_path = write_seed_manifest(payload, args.out)

    # Print counts/summary ONLY (never raw text).
    summary = {k: v for k, v in payload.items() if k != "seeds"}
    summary["out_path"] = _safe_display_path(out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
