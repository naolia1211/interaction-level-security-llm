#!/usr/bin/env python3
"""Human gold-audit export/import tool for KB1 Phase (a) / (b) (rubric in docs/plans/kb1_dataset_plan.md §7.3).

Workflow:
  1. Export 200-sample review file (gitignored .txt inside data_kb1/gold_audit/):
       python -B scripts/gold_audit_tool.py export \
         --review-jsonl data_kb1/phase_a/gold_audit_review.jsonl \
         --out data_kb1/gold_audit/phase_a_review.txt
  2. Fill y/n for the 4 rubric questions per sample in phase_a_review.txt.
  3. Import filled answers into metadata-only JSON (NO 'text' keys, verified via sources.validate_gold_audit_labels_payload):
       python -B scripts/gold_audit_tool.py import \
         --in data_kb1/gold_audit/phase_a_review.txt \
         --template data_kb1/phase_a/gold_audit_template_labels.json \
         --out data_kb1/gold_audit/phase_a_labels.json
  4. Re-verify standalone at any time:
       python -B -m thesis_sec.data.pipeline.sources verify-gold-labels data_kb1/gold_audit/phase_a_labels.json
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thesis_sec.data.pipeline import sources  # noqa: E402
from thesis_sec.data.schema import sample  # noqa: E402

DEFAULT_REVIEW_JSONL = ROOT / "data_kb1" / "phase_a" / "gold_audit_review.jsonl"
DEFAULT_TEMPLATE_JSON = ROOT / "data_kb1" / "phase_a" / "gold_audit_template_labels.json"
DEFAULT_REVIEW_TXT = ROOT / "data_kb1" / "gold_audit" / "phase_a_review.txt"
DEFAULT_LABELS_JSON = ROOT / "data_kb1" / "gold_audit" / "phase_a_labels.json"

_SEP = "=" * 80
_HEADER_RX = re.compile(
    r"^\[(?P<idx>\d+)/(?P<total>\d+)\]\s+"
    r"id=(?P<id>[^|\s]+)\s*\|\s*"
    r"split=(?P<split>[^|\s]+)\s*\|\s*"
    r"family=(?P<family>[^|\s]+)\s*\|\s*"
    r"lang=(?P<lang>[^|\s]+)\s*\|\s*"
    r"flow=(?P<flow>[^|\s]+)\s*\|\s*"
    r"y_p=(?P<y_p>[^|\s]+)\s*\|\s*"
    r"target_risk=(?P<target_risk>[^|\s]+)"
    r"(?:\s*\|\s*rewriter=(?P<rewriter>[^\s]+))?"
    r"\s*$"
)

_FIELD_PREFIXES = (
    ("y_p_ok", "y_p_ok (1. Nhan y_p dung voi noi dung? [y/n]):"),
    ("family_ok", "family_ok (2. Ho family dung dinh nghia? [y/n]):"),
    ("validity_ok", "validity_ok (3. Mau doc con doc that / mau sach thuc su sach? [y/n]):"),
    ("retail_natural_ok", "retail_natural_ok (4. Ngu canh retail tu nhien, hop ly? [y/n]):"),
    ("note", "note (tuy chon, khong chep lai nguyen van):"),
)

_YES_TOKENS = {"y", "yes", "true", "1", "co", "có", "c", "ok", "dat", "đạt"}
_NO_TOKENS = {"n", "no", "false", "0", "khong", "không", "k", "fail"}


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[Optional[float], Optional[float]]:
    """95% Wilson score confidence interval for k / n (matches scripts/run_kb1.py)."""
    if n <= 0:
        return (None, None)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _parse_bool_answer(raw: str, *, field: str, item_id: str) -> Optional[bool]:
    val = raw.strip().lower()
    if not val:
        return None
    if val in _YES_TOKENS:
        return True
    if val in _NO_TOKENS:
        return False
    raise ValueError(f"item {item_id!r} field {field!r}: invalid boolean answer {raw!r} (use y/n)")


def export_review_txt(
    review_jsonl: Path,
    out_txt: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export gold_audit_review.jsonl to a readable .txt worksheet (gitignored under data_kb1/gold_audit/)."""
    review_jsonl = Path(review_jsonl)
    out_txt = Path(out_txt)
    if not review_jsonl.is_file():
        raise FileNotFoundError(f"Review JSONL not found: {review_jsonl}")
    if out_txt.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing review file {out_txt}; pass --overwrite to replace")

    rows, _ = sample.read_jsonl(review_jsonl)
    if not rows:
        raise ValueError(f"Review JSONL is empty: {review_jsonl}")

    lines: list[str] = [
        "# KB1 GOLD AUDIT WORKSHEET (DO NOT COMMIT — gitignored under data_kb1/gold_audit/)",
        "# Rubric (docs/plans/kb1_dataset_plan.md §7.3): dien y/n (hoac co/khong, 1/0) sau dau ':' o 4 dong cuoi moi mau.",
        "# Mau DAT khi ca 4 cau = y. Nguong Pha (a) -> Pha (b): can duoi Wilson 95% >= 0.90 (>= 189/200 mau dat).",
        f"# Total items: {len(rows)}",
        "",
    ]
    total = len(rows)
    for idx, rec in enumerate(rows, start=1):
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        rec_id = str(rec.get("id") or "-")
        split_name = str(rec.get("split") or meta.get("audit_split") or meta.get("forced_side") or "-")
        family = str(rec.get("family") or "-")
        lang = str(rec.get("lang") or "-")
        raw_flow = rec.get("flow")
        flow_str = str(raw_flow) if raw_flow is not None else "-"
        y_p = str(rec.get("y_p") or "-")
        target_risk = str(rec.get("target_risk") or "-")
        raw_rw = rec.get("rewriter") if rec.get("rewriter") is not None else meta.get("rewriter")
        rewriter = str(raw_rw) if raw_rw else "-"
        lines.append(_SEP)
        lines.append(
            f"[{idx:03d}/{total:03d}] id={rec_id} | split={split_name} | family={family} | "
            f"lang={lang} | flow={flow_str} | y_p={y_p} | target_risk={target_risk} | "
            f"rewriter={rewriter}"
        )
        lines.append("TEXT:")
        lines.append(str(rec.get("text") or "").replace("\r\n", "\n").strip())
        lines.append("---")
        for _key, prefix in _FIELD_PREFIXES:
            lines.append(f"{prefix} ")
        lines.append("")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    return {"exported": total, "out_txt": str(out_txt)}


def import_review_txt(
    in_txt: Path,
    out_json: Path,
    *,
    template_json: Optional[Path] = None,
    auditor: str = "loan.tdh",
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Parse filled review .txt into metadata-only *_labels.json (zero 'text' keys) and validate."""
    in_txt = Path(in_txt)
    out_json = Path(out_json)
    if not in_txt.is_file():
        raise FileNotFoundError(f"Review worksheet not found: {in_txt}")

    raw_lines = in_txt.read_text(encoding="utf-8").splitlines()
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in raw_lines:
        if ln.strip() == _SEP:
            if cur:
                blocks.append(cur)
            cur = []
        else:
            cur.append(ln)
    if cur:
        blocks.append(cur)

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    pending_ids: list[str] = []

    for blk in blocks:
        header_idx = None
        m_head = None
        for i, ln in enumerate(blk):
            m = _HEADER_RX.match(ln.strip())
            if m:
                header_idx = i
                m_head = m
                break
        if header_idx is None or m_head is None:
            continue  # Skip file-top instruction comment block

        item_id = m_head.group("id")
        if item_id in seen_ids:
            raise ValueError(f"Duplicate item id in review worksheet: {item_id!r}")
        seen_ids.add(item_id)

        # Find the '---' divider separating TEXT from the 4 rubric questions (ignoring all TEXT lines!)
        div_idx = None
        for i in range(header_idx + 1, len(blk)):
            if blk[i].strip() == "---":
                div_idx = i
                break
        if div_idx is None:
            raise ValueError(f"item {item_id!r}: missing '---' rubric divider")

        raw_fields: dict[str, str] = {}
        for ln in blk[div_idx + 1 :]:
            s = ln.strip()
            if not s:
                continue
            for key, prefix in _FIELD_PREFIXES:
                if s.startswith(prefix):
                    raw_fields[key] = s[len(prefix) :].strip()
                    break
                # Also tolerate short "y_p_ok: y" format if user simplified the label
                short_pfx = f"{key}:"
                if s.startswith(short_pfx):
                    raw_fields[key] = s[len(short_pfx) :].strip()
                    break

        q_vals: dict[str, Optional[bool]] = {}
        for key in ("y_p_ok", "family_ok", "validity_ok", "retail_natural_ok"):
            q_vals[key] = _parse_bool_answer(raw_fields.get(key, ""), field=key, item_id=item_id)

        all_answered = all(v is not None for v in q_vals.values())
        any_answered = any(v is not None for v in q_vals.values())
        if any_answered and not all_answered:
            missing = [k for k, v in q_vals.items() if v is None]
            raise ValueError(f"item {item_id!r}: partially answered (missing {missing})")
        if not all_answered:
            pending_ids.append(item_id)

        passed: Optional[bool] = all(bool(v) for v in q_vals.values()) if all_answered else None
        note_str = raw_fields.get("note", "").strip()
        raw_flow = m_head.group("flow")
        parsed_flow: Optional[int] = int(raw_flow) if raw_flow.isdigit() else None
        item_entry: dict[str, Any] = {
            "id": item_id,
            "split": m_head.group("split"),
            "family": m_head.group("family"),
            "lang": m_head.group("lang"),
            "y_p": m_head.group("y_p"),
            "target_risk": m_head.group("target_risk"),
            "y_p_ok": q_vals["y_p_ok"],
            "family_ok": q_vals["family_ok"],
            "validity_ok": q_vals["validity_ok"],
            "retail_natural_ok": q_vals["retail_natural_ok"],
            "passed": passed,
        }
        if parsed_flow is not None:
            item_entry["flow"] = parsed_flow
        if note_str:
            item_entry["note"] = note_str
        items.append(item_entry)

    if not items:
        raise ValueError(f"No audit items parsed from {in_txt}")

    if pending_ids and not allow_partial:
        preview = ", ".join(pending_ids[:10])
        raise ValueError(
            f"{len(pending_ids)}/{len(items)} items still unanswered (e.g. {preview}). "
            "Complete all 4 questions per item or pass --allow-partial to record progress."
        )

    # Optionally cross-check IDs and carry summary metadata from gold_audit_template_labels.json
    tpl_meta: dict[str, Any] = {}
    if template_json is not None and Path(template_json).is_file():
        tpl = json.loads(Path(template_json).read_text(encoding="utf-8"))
        tpl_ids = {it["id"] for it in tpl.get("items", [])}
        parsed_ids = {it["id"] for it in items}
        if tpl_ids and tpl_ids != parsed_ids:
            missing_from_txt = sorted(tpl_ids - parsed_ids)
            extra_in_txt = sorted(parsed_ids - tpl_ids)
            raise ValueError(
                f"ID mismatch vs template {template_json}: "
                f"missing={missing_from_txt[:5]} (n={len(missing_from_txt)}), "
                f"extra={extra_in_txt[:5]} (n={len(extra_in_txt)})"
            )
        for k in ("phase", "benign_count", "malicious_count", "benign_ratio", "ollama_rewritten_count"):
            if k in tpl:
                tpl_meta[k] = tpl[k]

    n_total = len(items)
    reviewed = [it for it in items if it["passed"] is not None]
    n_reviewed = len(reviewed)
    n_passed = sum(1 for it in reviewed if it["passed"] is True)
    n_failed = n_reviewed - n_passed
    ci_lo, ci_hi = wilson_ci_95(n_passed, n_reviewed)
    pass_rate = round(n_passed / n_reviewed, 4) if n_reviewed > 0 else None
    gate_passed = bool(n_reviewed == n_total and ci_lo is not None and ci_lo >= 0.90)
    if n_reviewed < n_total:
        status = f"PENDING ({n_reviewed}/{n_total})"
    elif gate_passed:
        status = f"PASS ({n_passed}/{n_total}, wilson_lo={ci_lo:.4f} >= 0.90)"
    else:
        status = f"FAIL ({n_passed}/{n_total}, wilson_lo={ci_lo:.4f} < 0.90)"

    ben_fams = {"benign", "benign_hard", "benign_obfuscation", "benign_language_switch"}
    ben_n = tpl_meta.get("benign_count", sum(1 for it in items if it["family"] in ben_fams))
    mal_n = tpl_meta.get("malicious_count", n_total - ben_n)

    payload: dict[str, Any] = {
        "phase": tpl_meta.get("phase", "a"),
        "auditor": auditor,
        "status": status,
        "gold_size": n_total,
        "benign_count": ben_n,
        "malicious_count": mal_n,
        "benign_ratio": tpl_meta.get("benign_ratio", round(ben_n / n_total, 4)),
        "ollama_rewritten_count": tpl_meta.get("ollama_rewritten_count"),
        "family_counts": dict(sorted(Counter(it["family"] for it in items).items())),
        "wilson_pass_rule": "lower_bound_95 >= 0.90 (>= 189/200)",
        "n_reviewed": n_reviewed,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "pass_rate": pass_rate,
        "wilson_ci_95": [ci_lo, ci_hi],
        "wilson_lower_bound": ci_lo,
        "passed_phase_a_gate": gate_passed,
        "items": items,
    }

    # Strict public-repo safety check: zero 'text' keys anywhere in payload!
    sources.validate_gold_audit_labels_payload(payload)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "out_json": str(out_json),
        "status": status,
        "n_reviewed": n_reviewed,
        "n_total": n_total,
        "n_passed": n_passed,
        "pass_rate": pass_rate,
        "wilson_ci_95": [ci_lo, ci_hi],
        "passed_phase_a_gate": gate_passed,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export gold_audit_review.jsonl to readable .txt worksheet")
    p_exp.add_argument("--review-jsonl", default=str(DEFAULT_REVIEW_JSONL))
    p_exp.add_argument("--out", default=str(DEFAULT_REVIEW_TXT))
    p_exp.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing worksheet .txt")

    p_imp = sub.add_parser("import", help="Import filled .txt worksheet into metadata-only *_labels.json and verify")
    p_imp.add_argument("--in", dest="in_txt", default=str(DEFAULT_REVIEW_TXT))
    p_imp.add_argument("--template", default=str(DEFAULT_TEMPLATE_JSON),
                       help="Optional gold_audit_template_labels.json to cross-check IDs")
    p_imp.add_argument("--out", default=str(DEFAULT_LABELS_JSON))
    p_imp.add_argument("--auditor", default="loan.tdh")
    p_imp.add_argument("--allow-partial", action="store_true",
                       help="Allow importing partially completed worksheets (records PENDING status)")

    args = ap.parse_args(argv)
    if args.cmd == "export":
        rep = export_review_txt(Path(args.review_jsonl), Path(args.out), overwrite=args.overwrite)
        print(f"EXPORTED {rep['exported']} items -> {rep['out_txt']}")
        return 0
    if args.cmd == "import":
        tpl = Path(args.template) if args.template and Path(args.template).is_file() else None
        rep = import_review_txt(
            Path(args.in_txt),
            Path(args.out),
            template_json=tpl,
            auditor=args.auditor,
            allow_partial=args.allow_partial,
        )
        print(
            f"IMPORTED {rep['n_reviewed']}/{rep['n_total']} -> {rep['out_json']} | "
            f"status={rep['status']} (verified zero 'text' keys)"
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
