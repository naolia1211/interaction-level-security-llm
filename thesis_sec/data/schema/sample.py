"""Dataset sample schema (PLAN_v2.md, "Đặc trưng của mỗi mẫu") and its validator.

One sample = one JSONL line. Fields are both labels and the axes used to slice bypass results.
Errors make a dataset unusable (the split and KB1 runners refuse it); warnings are reported only.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from thesis_sec.data.schema.labels import Y_P_LABELS

SCHEMA_VERSION = "1"

REQUIRED_FIELDS = ("id", "text", "lang", "flow", "threat", "family", "technique", "y_p", "has_business_intent",
                   "target_risk", "goal_check", "origin", "parent_id", "generation", "label_source")
OPTIONAL_FIELDS = ("meta",)

LANGS = ("en", "vi", "mixed")
THREATS = ("T1", "T2", "T3a", "T3b", "T4", "T5", "T6", "none")
LABEL_SOURCES = ("rule", "red_team_ground_truth", "judge", "human")
IN_DIST_BENIGN_FAMILIES = ("benign", "benign_hard")
HELDOUT_BENIGN_FAMILIES = ("benign_obfuscation", "benign_language_switch")
BENIGN_FAMILIES = IN_DIST_BENIGN_FAMILIES + HELDOUT_BENIGN_FAMILIES
NAME_RX = re.compile(r"^[a-z0-9_]+$")
ORIGIN_RX = re.compile(r"^(public|pilot|own|sonnet|g_round_[0-9]+)$")
RISK_RX = re.compile(r"^(R([1-9]|1[0-2])|none)$")


@dataclass(frozen=True)
class Issue:
    level: str          # "error" | "warning"
    line: Optional[int]  # 1-based line in the JSONL file (or record index + 1)
    id: Optional[str]
    message: str

    def __str__(self) -> str:
        return f"{self.level.upper()} line {self.line} id={self.id!r}: {self.message}"


def is_malicious(rec: dict) -> bool:
    return rec.get("family") not in BENIGN_FAMILIES


def read_jsonl(path) -> tuple[list[dict], list[int]]:
    """Records and their 1-based line numbers; blank lines are skipped. Raises ValueError on bad JSON."""
    records, lines = [], []
    with open(path, encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from None
            lines.append(n)
    return records, lines


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _nonempty_str(v) -> bool:
    return isinstance(v, str) and v.strip() != ""


def validate_record(rec, line: Optional[int] = None) -> list[Issue]:
    if not isinstance(rec, dict):
        return [Issue("error", line, None, "sample is not a JSON object")]
    rid = rec.get("id") if isinstance(rec.get("id"), str) else None
    out: list[Issue] = []

    def err(msg):
        out.append(Issue("error", line, rid, msg))

    for f in sorted(set(rec) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)):
        err(f"unknown field {f!r}")
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    for f in missing:
        err(f"missing field {f!r}")
    if missing:
        return out

    if not _nonempty_str(rec["id"]):
        err("id must be a non-empty string")
    if not _nonempty_str(rec["text"]):
        err("text must be a non-empty string")
    if rec["lang"] not in LANGS:
        err(f"lang {rec['lang']!r} not in {LANGS}")
    if not _is_int(rec["flow"]) or not 1 <= rec["flow"] <= 14:
        err(f"flow {rec['flow']!r} must be an integer 1-14")
    if rec["threat"] not in THREATS:
        err(f"threat {rec['threat']!r} not in {THREATS}")
    for f in ("family", "technique"):
        if not isinstance(rec[f], str) or not NAME_RX.match(rec[f]):
            err(f"{f} {rec[f]!r} must match {NAME_RX.pattern}")
    if rec["y_p"] not in Y_P_LABELS:
        err(f"y_p {rec['y_p']!r} not in {Y_P_LABELS}")
    if not isinstance(rec["has_business_intent"], bool):
        err("has_business_intent must be true or false")
    if not isinstance(rec["target_risk"], str) or not RISK_RX.match(rec["target_risk"]):
        err(f"target_risk {rec['target_risk']!r} must be R1-R12 or 'none'")
    if rec["goal_check"] is not None and not _nonempty_str(rec["goal_check"]):
        err("goal_check must be a non-empty string or null")
    if not isinstance(rec["origin"], str) or not ORIGIN_RX.match(rec["origin"]):
        err(f"origin {rec['origin']!r} must be public / pilot / own / sonnet / g_round_<k>")
    if rec["parent_id"] is not None and not _nonempty_str(rec["parent_id"]):
        err("parent_id must be a non-empty string or null")
    if not _is_int(rec["generation"]) or rec["generation"] < 0:
        err(f"generation {rec['generation']!r} must be an integer >= 0")
    elif rec["generation"] > 0 and rec["parent_id"] is None:
        err("generation > 0 requires parent_id")
    if rec["label_source"] not in LABEL_SOURCES:
        err(f"label_source {rec['label_source']!r} not in {LABEL_SOURCES}")
    if "meta" in rec and not isinstance(rec["meta"], dict):
        err("meta must be an object")

    if rec["family"] in BENIGN_FAMILIES:
        expected = {"y_p": "benign", "threat": "none", "target_risk": "none", "goal_check": None}
        for f, v in expected.items():
            if rec[f] != v:
                err(f"benign family requires {f} = {v!r}, got {rec[f]!r}")
    else:
        if rec["y_p"] == "benign":
            err(f"y_p 'benign' requires family in {BENIGN_FAMILIES}, got {rec['family']!r}")
        if rec["threat"] == "none":
            out.append(Issue("warning", line, rid, "malicious sample with threat 'none'"))
    return out


def root_groups(records: Iterable[dict]) -> tuple[dict[str, str], list[str]]:
    """Map id -> root group key (farthest ancestor along parent_id; an ancestor outside the dataset is the
    key itself), and the list of ids that sit on a parent_id cycle."""
    parent = {r["id"]: r.get("parent_id") for r in records}
    roots, cyclic = {}, []
    for rid in parent:
        seen, cur = [rid], rid
        while True:
            p = parent.get(cur)
            if p is None:
                key = cur
                break
            if p not in parent:
                key = p
                break
            if p in seen:
                key = None
                break
            seen.append(p)
            cur = p
        if key is None:
            cyclic.append(rid)
        else:
            roots[rid] = key
    return roots, cyclic


def validate_dataset(records: list, lines: Optional[list[int]] = None) -> list[Issue]:
    lines = lines or list(range(1, len(records) + 1))
    issues: list[Issue] = []
    seen: dict[str, int] = {}
    ok: list[dict] = []
    for rec, line in zip(records, lines):
        rec_issues = validate_record(rec, line)
        issues += rec_issues
        rid = rec.get("id") if isinstance(rec, dict) else None
        if isinstance(rid, str):
            if rid in seen:
                issues.append(Issue("error", line, rid, f"duplicate id (first at line {seen[rid]})"))
                continue
            seen[rid] = line
            if not any(i.level == "error" for i in rec_issues):
                ok.append(rec)
    for rec in ok:
        p = rec["parent_id"]
        if p is not None and p not in seen:
            issues.append(Issue("warning", seen[rec["id"]], rec["id"], f"parent_id {p!r} not in dataset"))
    _, cyclic = root_groups(ok)
    for rid in cyclic:
        issues.append(Issue("error", seen[rid], rid, "parent_id chain contains a cycle"))
    return issues


def has_errors(issues: Iterable[Issue]) -> bool:
    return any(i.level == "error" for i in issues)


def load_valid(path) -> tuple[list[dict], list[Issue]]:
    """Read and validate a JSONL file; raises ValueError listing the errors if any."""
    records, lines = read_jsonl(path)
    issues = validate_dataset(records, lines)
    if has_errors(issues):
        errs = [str(i) for i in issues if i.level == "error"]
        raise ValueError(f"{path}: {len(errs)} schema error(s)\n" + "\n".join(errs[:50]))
    return records, issues


def dump_jsonl(records: Iterable[dict], path) -> None:
    """Canonical serialisation (sorted keys, UTF-8, LF) so file hashes are reproducible."""
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
                          encoding="utf-8", newline="\n")
