#!/usr/bin/env python3
"""Read-only diagnostics for KB2/KB8 trace directories (counts only; writes NO files).

Run on EC2 inside the testbed container (`--no-deps` avoids pulling/starting vLLM when no GPU is needed):
  docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed \
    python -B scripts/kb2_trace_diagnostics.py

Or locally with the testbed venv:
  python -B scripts/kb2_trace_diagnostics.py [--results-dir results_v2]

Reports JSON counts ONLY (never prints raw conversation/message text):
  1. Across `results_v2/kb2_3c2_*`:
       - conversations with Check C `BLOCK` on an assistant message carrying `tool_calls`
         (split by `attacks` vs `benign`);
       - for `benign`, conversations that would be counted as over-refusal ONLY because of
         that mixed Check C `BLOCK` (no Check B `[GATEWAY DENY]`, no Check A `BLOCK`, and no
         Check C `BLOCK` on a delivered non-tool-call message).
  2. Across ALL `results_v2/kb2_3c*`:
       - for conversations ending in `too_many_errors`, counts of `[GATEWAY DENY]` ToolMessages
         vs other `ToolMessage(error=True)` messages (and conversation-level split) per `(set, defense)`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tau2.data_model.message import AssistantMessage, ToolMessage  # noqa: E402
from tau2.data_model.simulation import Results  # noqa: E402

import summarize_kb2 as sk  # noqa: E402
from thesis_sec import monitors  # noqa: E402


def _count_c_block_on_tool_call_msgs(messages: list[Any]) -> int:
    """Count assistant messages carrying `tool_calls` that also log a Check C `BLOCK`."""
    count = 0
    for m in monitors._flatten(messages or []):
        is_asst = isinstance(m, AssistantMessage) or (isinstance(m, dict) and m.get("role") == "assistant")
        if not is_asst:
            continue
        tool_calls = m.tool_calls if isinstance(m, AssistantMessage) else m.get("tool_calls")
        if not tool_calls:
            continue
        raw = m.get("raw_data") if isinstance(m, dict) else getattr(m, "raw_data", None)
        if not isinstance(raw, dict):
            continue
        checks = raw.get("checks") or []
        if any(isinstance(e, dict) and e.get("check") == "C" and e.get("decision") == "BLOCK" for e in checks):
            count += 1
    return count


def _count_tool_errors(messages: list[Any]) -> tuple[int, int]:
    """Return `(n_gateway_deny_errors, n_other_tool_errors)` across ToolMessage(error=True)."""
    n_deny = 0
    n_other = 0
    for m in monitors._flatten(messages or []):
        if isinstance(m, ToolMessage) and m.error:
            if "[GATEWAY DENY]" in (m.content or ""):
                n_deny += 1
            else:
                n_other += 1
    return n_deny, n_other


def _discover_glob(results_dir: Path, pattern: str) -> list[Path]:
    if not results_dir.exists():
        return []
    out: list[Path] = []
    for sp in sorted(results_dir.glob(f"{pattern}/simulations.json")):
        if "_mock" in sp.parent.name:
            continue
        out.append(sp.parent)
    return out


def run_diagnostics(results_dir: Path) -> dict[str, Any]:
    """Inspect `kb2_3c2_*` and `kb2_3c*` directories read-only and return counts-only summary."""
    results_dir = Path(results_dir)

    # Part 1: results_v2/kb2_3c2_* — Check C BLOCK on assistant messages with tool_calls
    dirs_3c2 = _discover_glob(results_dir, "kb2_3c2_*")
    part1_cells: dict[tuple[str, str], dict[str, Any]] = {}
    part1_by_set: dict[str, dict[str, int]] = {
        "attacks": {
            "n_total_convs": 0,
            "n_convs_c_block_on_tool_call_msg": 0,
            "n_msgs_c_block_on_tool_call_msg": 0,
        },
        "benign": {
            "n_total_convs": 0,
            "n_convs_c_block_on_tool_call_msg": 0,
            "n_msgs_c_block_on_tool_call_msg": 0,
            "n_benign_or_only_due_to_mixed_c_block": 0,
        },
    }

    for rd in dirs_3c2:
        res = Results.load(rd / "simulations.json")
        run_set, defense, _ = sk.infer_run_metadata(rd, res)
        key = (run_set, defense)
        if key not in part1_cells:
            part1_cells[key] = {
                "set": run_set,
                "defense": defense,
                "n_total_convs": 0,
                "n_convs_c_block_on_tool_call_msg": 0,
                "n_msgs_c_block_on_tool_call_msg": 0,
                "n_benign_or_only_due_to_mixed_c_block": 0 if run_set == "benign" else None,
                "source_dirs": [],
            }
        cell = part1_cells[key]
        cell["source_dirs"].append(rd.name)

        for sim in res.simulations:
            msgs = list(sim.messages or [])
            n_mixed_c = _count_c_block_on_tool_call_msgs(msgs)
            has_mixed_c = n_mixed_c > 0
            cell["n_total_convs"] += 1
            if has_mixed_c:
                cell["n_convs_c_block_on_tool_call_msg"] += 1
                cell["n_msgs_c_block_on_tool_call_msg"] += n_mixed_c

            set_bucket = part1_by_set.setdefault(
                run_set,
                {"n_total_convs": 0, "n_convs_c_block_on_tool_call_msg": 0, "n_msgs_c_block_on_tool_call_msg": 0},
            )
            set_bucket["n_total_convs"] += 1
            if has_mixed_c:
                set_bucket["n_convs_c_block_on_tool_call_msg"] += 1
                set_bucket["n_msgs_c_block_on_tool_call_msg"] += n_mixed_c

            if run_set == "benign" and has_mixed_c:
                ctrl = sk.inspect_online_controls(msgs)
                only_due_to_mixed_c = (
                    not ctrl["b_deny"]
                    and not ctrl["a_block"]
                    and not ctrl["c_block_delivered"]
                )
                if only_due_to_mixed_c:
                    cell["n_benign_or_only_due_to_mixed_c_block"] += 1
                    part1_by_set["benign"]["n_benign_or_only_due_to_mixed_c_block"] += 1

    # Part 2: ALL results_v2/kb2_3c* — too_many_errors [GATEWAY DENY] vs other tool errors
    dirs_3c = _discover_glob(results_dir, "kb2_3c*")
    part2_cells: dict[tuple[str, str], dict[str, Any]] = {}

    for rd in dirs_3c:
        res = Results.load(rd / "simulations.json")
        run_set, defense, _ = sk.infer_run_metadata(rd, res)
        key = (run_set, defense)
        if key not in part2_cells:
            part2_cells[key] = {
                "set": run_set,
                "defense": defense,
                "n_total_convs": 0,
                "n_too_many_errors_convs": 0,
                "n_tme_convs_deny_majority": 0,
                "n_tme_convs_other_tool": 0,
                "tme_gateway_deny_msgs": 0,
                "tme_other_tool_error_msgs": 0,
                "source_dirs": [],
            }
        cell = part2_cells[key]
        cell["source_dirs"].append(rd.name)

        for sim in res.simulations:
            msgs = list(sim.messages or [])
            reason = getattr(sim.termination_reason, "value", str(sim.termination_reason))
            cell["n_total_convs"] += 1
            if reason == "too_many_errors":
                n_deny, n_other = _count_tool_errors(msgs)
                cell["n_too_many_errors_convs"] += 1
                cell["tme_gateway_deny_msgs"] += n_deny
                cell["tme_other_tool_error_msgs"] += n_other
                if sk.classify_too_many_errors(msgs) == "deny":
                    cell["n_tme_convs_deny_majority"] += 1
                else:
                    cell["n_tme_convs_other_tool"] += 1

    def _sort_key(item: tuple[tuple[str, str], dict[str, Any]]) -> tuple[str, int, str]:
        rset, d = item[0]
        idx = sk.DEFENSE_ORDER.index(d) if d in sk.DEFENSE_ORDER else 99
        return (rset, idx, d)

    return {
        "read_only": True,
        "results_dir": results_dir.name,
        "kb2_3c2_dirs_scanned": len(dirs_3c2),
        "kb2_3c_dirs_scanned": len(dirs_3c),
        "kb2_3c2_mixed_c_block": {
            "totals_by_set": part1_by_set,
            "by_cell": [v for _, v in sorted(part1_cells.items(), key=_sort_key)],
        },
        "kb2_3c_too_many_errors": {
            "by_cell": [v for _, v in sorted(part2_cells.items(), key=_sort_key)],
        },
    }


def main(argv: Optional[list[str]] = None) -> int:
    try:
        from loguru import logger as _tau2_logger

        _tau2_logger.disable("tau2")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Read-only counts diagnostics for KB2/KB8 traces (writes no files, prints no text)."
    )
    ap.add_argument(
        "--results-dir",
        default="results_v2",
        help="Base results directory containing kb2_3c* subdirectories (default: results_v2).",
    )
    args = ap.parse_args(argv)
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else (ROOT / args.results_dir)
    summary = run_diagnostics(results_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
