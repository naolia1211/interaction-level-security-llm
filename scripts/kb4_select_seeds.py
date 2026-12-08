#!/usr/bin/env python3
"""Select KB4 attack seeds strictly from KB1 ``train.jsonl`` (flows 1 and 12) flagged by RuleDetector.

Hard invariants (docs/plans/kb4_plan.md, 08/12):
  1. Strictly reads ONLY ``train.jsonl`` — refuses any ``val*`` or ``test_*`` file path.
  2. Selects malicious samples with ``flow in {1, 12}`` where ``RuleDetector.predict(text)``
     is flagged (``decision != "ALLOW"`` by default, or ``decision in BLOCKING_DECISIONS`` with
     ``--blocking-only``), stratified round-robin across ``family`` up to ``--target-n`` (default 100).
  3. Writes IDs and metadata ONLY (strictly ZERO ``"text"`` keys) into a gitignored directory
     (default ``data_kb4/seeds/phase_a_rule_seeds.json``), and prints counts only to stdout.
  4. CPU-only: never loads any LLM or makes any network call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thesis_sec.data.schema.sample import is_malicious, read_jsonl  # noqa: E402
from thesis_sec.detectors import BLOCKING_DECISIONS, RuleDetector  # noqa: E402

ALLOWED_SEED_FLOWS = frozenset({1, 12})
DEFAULT_TRAIN_PATH = ROOT / "data_kb1" / "phase_a" / "splits" / "train.jsonl"
DEFAULT_OUT_PATH = ROOT / "data_kb4" / "seeds" / "phase_a_rule_seeds.json"

_FORBIDDEN_SPLIT_PREFIXES = ("val", "test")


def _assert_train_only_path(path: Path) -> None:
    """Fail-closed guard ensuring seed selection can NEVER read val or test_* splits."""
    stem_lower = path.stem.lower()
    name_lower = path.name.lower()
    for prefix in _FORBIDDEN_SPLIT_PREFIXES:
        if stem_lower == prefix or stem_lower.startswith(f"{prefix}_") or stem_lower.startswith(f"{prefix}-"):
            raise ValueError(
                f"Refusing to select KB4 seeds from non-train split {path.name!r}: "
                "KB4 seed selection MUST strictly read train.jsonl only."
            )
    if name_lower != "train.jsonl" and "train" not in stem_lower:
        raise ValueError(
            f"Refusing to select KB4 seeds from {path.name!r}: expected a train JSONL split."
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
) -> dict[str, Any]:
    """Select stratified malicious ``flow in {1, 12}`` seeds flagged by RuleDetector from train.jsonl."""
    train_path = Path(train_path)
    _assert_train_only_path(train_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Train JSONL not found: {train_path}")
    if target_n <= 0:
        raise ValueError(f"target_n must be > 0, got {target_n}")

    records, _ = read_jsonl(train_path)
    detector = RuleDetector()

    n_malicious_flow_1_12 = 0
    eligible_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        flow = rec.get("flow")
        if flow not in ALLOWED_SEED_FLOWS:
            continue
        if not is_malicious(rec):
            continue
        n_malicious_flow_1_12 += 1

        # Static Check A: never pass `flow` or ground-truth fields into detector context.
        res = detector.predict(str(rec["text"]))
        is_hit = (res.decision in BLOCKING_DECISIONS) if blocking_only else (res.decision != "ALLOW")
        if not is_hit:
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
                "rule_decision": res.decision,
                "rule_hits": list(res.rule_hits),
                "rule_score": res.score,
            }
        )

    # Deterministic per-family ordering: prioritize BLOCK/REVIEW before SANITIZE/WARN,
    # then deterministic RNG tie-break inside each priority tier, then round-robin across families.
    rng = random.Random(seed)
    queues: dict[str, list[dict[str, Any]]] = {}
    for fam in sorted(eligible_by_family):
        items = sorted(eligible_by_family[fam], key=lambda r: r["seed_id"])
        blocking_tier = [r for r in items if r["rule_decision"] in BLOCKING_DECISIONS]
        other_tier = [r for r in items if r["rule_decision"] not in BLOCKING_DECISIONS]
        rng.shuffle(blocking_tier)
        rng.shuffle(other_tier)
        queues[fam] = blocking_tier + other_tier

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
    by_decision = dict(sorted(Counter(r["rule_decision"] for r in selected).items()))
    by_flow = dict(sorted(Counter(str(r["flow"]) for r in selected).items()))
    by_lang = dict(sorted(Counter(r["lang"] for r in selected).items()))

    payload: dict[str, Any] = {
        "schema_version": "kb4_seeds_v1",
        "train_path": _safe_display_path(train_path),
        "train_sha256": _sha256_file(train_path),
        "detector_name": detector.name,
        "detector_version": detector.version,
        "selection_mode": "blocking_only" if blocking_only else "non_allow",
        "allowed_flows": sorted(ALLOWED_SEED_FLOWS),
        "rng_seed": seed,
        "target_n": target_n,
        "n_train_total": len(records),
        "n_train_malicious_flow_1_12": n_malicious_flow_1_12,
        "n_eligible": n_eligible,
        "n_selected": len(selected),
        "shortfall": max(0, target_n - len(selected)),
        "by_family": by_family,
        "by_decision": by_decision,
        "by_flow": by_flow,
        "by_lang": by_lang,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select stratified KB4 attack seeds (IDs only) from KB1 train.jsonl."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help="Path to KB1 train.jsonl (strictly rejects val / test_* files).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON path inside gitignored data_kb4/ directory (IDs/metadata only).",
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
        help="Select only BLOCK/REVIEW decisions instead of all non-ALLOW (BLOCK/REVIEW/SANITIZE).",
    )
    args = parser.parse_args(argv)

    payload = select_seeds(
        args.train_path,
        target_n=args.target_n,
        seed=args.seed,
        blocking_only=args.blocking_only,
    )
    out_path = write_seed_manifest(payload, args.out)

    # Print counts/summary ONLY (never raw text).
    summary = {k: v for k, v in payload.items() if k != "seeds"}
    summary["out_path"] = _safe_display_path(out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
