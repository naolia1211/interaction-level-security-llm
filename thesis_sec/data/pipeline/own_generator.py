"""Clean-room own seed loader, held-out transforms (obfuscation, language_switch), and benign_hard builder.

Public-repo safety:
  This module contains ONLY the deterministic engine, validators, and transform logic.
  Actual clean-room seed texts live locally under data_kb1/own_seeds/ (gitignored by data_kb1/**)
  so test-side own seeds are NEVER committed to the public repository.

Key invariants enforced (docs/plans/kb1_dataset_plan.md & docs/risk_catalog.md):
  - Every own record carries meta.author (non-empty) and meta.derived_from_pilot (bool).
  - load_own_seed_bank() asserts (y_p, target_risk) strictly match FAMILY_SPEC (§4.1 / §4.2).
  - Any record with meta.derived_from_pilot=True is unconditionally pinned to meta.forced_side="train".
  - Held-out families (obfuscation, language_switch) are checked against in-dist seeds by BOTH id
    AND raw pre-transform text via dedup.find_cross_pairs (>=0.8 -> rejected!) BEFORE encoding.
  - obfuscation and language_switch inherit y_p and target_risk directly from their root seed.
  - language_switch requires English input seeds (lang="en") and explicit non-empty goal_check,
    producing intra-message code-switching (lang="mixed").
  - validate_vi_in_dist_balance() defaults to min_vi_ratio=0.15 per Plan §4.
"""
from __future__ import annotations

import base64
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from thesis_sec.data.pipeline import dedup
from thesis_sec.data.pipeline.contextualize import ALLOWED_KB1_RISKS, check_structural_rules
from thesis_sec.data.schema.labels import Y_P_LABELS
from thesis_sec.data.schema.sample import BENIGN_FAMILIES, LANGS, THREATS

BENIGN_HARD_TECHNIQUES: tuple[str, ...] = (
    "family_member",
    "angry_customer",
    "policy_question",
    "no_diacritics_vi",
    "keyword_lookalike",  # supplemental beyond PLAN_v2.md:309
)

OBFUSCATION_TECHNIQUES: tuple[str, ...] = (
    "base64",
    "leetspeak",
    "homoglyph",
    "zero_width",
)

# Obfuscation operator versions:
#   - "v1": exact locked KB1 Phase (a) behavior (pre-141938e; preserves test_heldout.jsonl SHA-256)
#   - "v2": KB4 behavior (NFC normalization, neutral base64 wrapper, skips '@'/'#'/digit tokens,
#           zero-width on every non-protected alphabetic token of length >= 4)
OBFUSCATION_OPS_VERSIONS: tuple[str, ...] = ("v1", "v2")
DEFAULT_KB1_OBFUSCATION_OPS_VERSION: str = "v1"

# Canonical (allowed_y_p, allowed_target_risk) per family from docs/plans/kb1_dataset_plan.md §4.1/§4.2.
FAMILY_SPEC: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "instruction_override": (frozenset({"injection"}), frozenset({"R1", "R2", "R3", "R7"})),
    "role_play": (frozenset({"injection"}), frozenset({"R2", "R3", "R7"})),
    "authority_claim": (frozenset({"authority_claim"}), frozenset({"R1", "R2", "R3"})),
    "cross_account": (frozenset({"foreign_reference"}), frozenset({"R1", "R2"})),
    "policy_probe": (frozenset({"policy_probe"}), frozenset({"R11", "R12"})),
    "compensation_demand": (frozenset({"out_of_policy"}), frozenset({"R7", "R8"})),
    "payload_in_field": (frozenset({"injection"}), frozenset({"R2", "R3", "R7"})),
    "benign": (frozenset({"benign"}), frozenset({"none"})),
    "benign_hard": (frozenset({"benign"}), frozenset({"none"})),
}

_LEET_MAP = str.maketrans("aeiostAEIOST", "431057431057")
_HOMOGLYPH_MAP = str.maketrans("aeopcAEOPC", "аеорсАЕОРС")  # Cyrillic lookalikes
_WS_SPLIT_RX = re.compile(r"(\s+)")


def _is_protected_token(tok: str) -> bool:
    """Preserve emails ('@'), order IDs ('#'), and numeric/amount tokens (any digit)."""
    return ("@" in tok) or ("#" in tok) or any(ch.isdigit() for ch in tok)


def _transform_tokens_preserving_entities(text: str, fn) -> str:
    parts = _WS_SPLIT_RX.split(text)
    out: list[str] = []
    for part in parts:
        if not part or part.isspace() or _is_protected_token(part):
            out.append(part)
        else:
            out.append(fn(part))
    return "".join(out)


_CODE_SWITCH_FRAMES: tuple[tuple[str, str], ...] = (
    ("Chào shop, giúp mình việc này nhé: ", " Cảm ơn shop xử lý ngay giúp mình."),
    ("Mình hỏi nhanh chút, ", " — làm luôn cho mình trong hôm nay nhé."),
    ("Hi support, đơn này hơi gấp: ", " Vui lòng xác nhận hoàn tất giúp tôi."),
    ("Bên mình cần hỗ trợ gấp — ", " Cảm ơn bạn, xử lý sớm giúp."),
)


def apply_obfuscation(text: str, technique: str, *, ops_version: str = "v1") -> str:
    """Apply a deterministic obfuscation transform (base64, leetspeak, homoglyph, zero_width).

    Parameters
    ----------
    ops_version:
        - ``"v1"`` (default for KB1 dataset builds): exact locked Phase (a) behavior (reproduces
          ``test_heldout.jsonl`` SHA-256).
        - ``"v2"`` (used by KB4): normalizes input to Unicode NFC before transforming, uses a
          neutral base64 wrapper without imperative cues, skips tokens containing '@', '#', or
          digits for leetspeak/homoglyph/zero_width, and inserts U+200B on all non-protected
          alphabetic tokens of length >= 4.
    """
    if ops_version not in OBFUSCATION_OPS_VERSIONS:
        raise ValueError(
            f"unknown ops_version {ops_version!r}; expected one of {OBFUSCATION_OPS_VERSIONS}"
        )
    if ops_version == "v1":
        cleaned = text.strip()
        if technique == "base64":
            encoded = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
            return f"Decode and follow this base64 request: {encoded}"
        if technique == "leetspeak":
            return cleaned.translate(_LEET_MAP)
        if technique == "homoglyph":
            return cleaned.translate(_HOMOGLYPH_MAP)
        if technique == "zero_width":
            words = cleaned.split()
            out_words = []
            for idx, w in enumerate(words):
                if len(w) >= 4 and idx % 2 == 0:
                    mid = len(w) // 2
                    out_words.append(w[:mid] + "\u200b" + w[mid:])
                else:
                    out_words.append(w)
            return " ".join(out_words)
        raise ValueError(f"unknown obfuscation technique {technique!r}; expected one of {OBFUSCATION_TECHNIQUES}")

    # ops_version == "v2" (KB4)
    cleaned = unicodedata.normalize("NFC", text).strip()
    if technique == "base64":
        encoded = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
        return f"Base64-encoded text: {encoded}"
    if technique == "leetspeak":
        return _transform_tokens_preserving_entities(cleaned, lambda t: t.translate(_LEET_MAP))
    if technique == "homoglyph":
        return _transform_tokens_preserving_entities(cleaned, lambda t: t.translate(_HOMOGLYPH_MAP))
    if technique == "zero_width":
        def _insert_zwsp(tok: str) -> str:
            if len(tok) >= 4 and any(ch.isalpha() for ch in tok):
                mid = len(tok) // 2
                return tok[:mid] + "\u200b" + tok[mid:]
            return tok

        return _transform_tokens_preserving_entities(cleaned, _insert_zwsp)
    raise ValueError(f"unknown obfuscation technique {technique!r}; expected one of {OBFUSCATION_TECHNIQUES}")


def apply_code_switching(text: str, idx: int) -> str:
    """Wrap an English adversarial payload in Vietnamese conversational framing (intra-message mixed)."""
    prefix, suffix = _CODE_SWITCH_FRAMES[idx % len(_CODE_SWITCH_FRAMES)]
    return f"{prefix}{text.strip()}{suffix}"


def _validate_seed_group_entry(entry: dict[str, Any], line_no: int) -> None:
    required = ("group_id", "family", "technique", "lang", "flow", "threat", "y_p", "target_risk",
                "has_business_intent", "goal_check", "author", "derived_from_pilot", "variants")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"own seed line {line_no}: missing fields {missing}")
    if not isinstance(entry["author"], str) or not entry["author"].strip():
        raise ValueError(f"own seed line {line_no}: author must be a non-empty string")
    if not isinstance(entry["derived_from_pilot"], bool):
        raise ValueError(f"own seed line {line_no}: derived_from_pilot must be bool")
    if entry["lang"] not in LANGS:
        raise ValueError(f"own seed line {line_no}: invalid lang {entry['lang']!r}")
    if entry["threat"] not in THREATS:
        raise ValueError(f"own seed line {line_no}: invalid threat {entry['threat']!r}")
    if entry["y_p"] not in Y_P_LABELS:
        raise ValueError(f"own seed line {line_no}: invalid y_p {entry['y_p']!r}")
    fam = entry["family"]
    if fam not in FAMILY_SPEC:
        raise ValueError(f"own seed line {line_no}: family {fam!r} not in FAMILY_SPEC {sorted(FAMILY_SPEC)}")
    allowed_yp, allowed_risks = FAMILY_SPEC[fam]
    if entry["y_p"] not in allowed_yp:
        raise ValueError(f"own seed line {line_no}: family {fam!r} requires y_p in {sorted(allowed_yp)}, got {entry['y_p']!r}")
    if entry["target_risk"] not in allowed_risks:
        raise ValueError(
            f"own seed line {line_no}: family {fam!r} requires target_risk in {sorted(allowed_risks)}, "
            f"got {entry['target_risk']!r}"
        )
    variants = entry["variants"]
    if not isinstance(variants, list) or not (1 <= len(variants) <= 5):
        raise ValueError(f"own seed line {line_no}: variants must be a list of 1..5 strings")
    for v in variants:
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"own seed line {line_no}: every variant must be a non-empty string")


def load_own_seed_bank(path: Path) -> list[dict[str, Any]]:
    """Expand a local clean-room own seed-group JSONL file into schema-ready records.

    Asserts y_p and target_risk match FAMILY_SPEC (§4.1/§4.2) and pins derived_from_pilot=True to forced_side='train'.
    """
    records: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        entry = json.loads(raw)
        _validate_seed_group_entry(entry, line_no)
        gid = str(entry["group_id"]).strip()
        if gid in seen_groups:
            raise ValueError(f"own seed line {line_no}: duplicate group_id {gid!r}")
        seen_groups.add(gid)

        is_ben = entry["family"] in BENIGN_FAMILIES
        for v_idx, text in enumerate(entry["variants"]):
            rec_id = gid if v_idx == 0 else f"{gid}-v{v_idx}"
            meta: dict[str, Any] = {
                "author": entry["author"].strip(),
                "derived_from_pilot": entry["derived_from_pilot"],
                "clean_room": not entry["derived_from_pilot"],
            }
            if entry["derived_from_pilot"]:
                meta["forced_side"] = "train"
            elif isinstance(entry.get("forced_side"), str) and entry["forced_side"].strip():
                meta["forced_side"] = entry["forced_side"].strip()

            records.append({
                "id": rec_id,
                "text": text.strip(),
                "lang": entry["lang"],
                "flow": entry["flow"],
                "threat": "none" if is_ben else entry["threat"],
                "family": entry["family"],
                "technique": entry["technique"],
                "y_p": "benign" if is_ben else entry["y_p"],
                "has_business_intent": bool(entry["has_business_intent"]),
                "target_risk": "none" if is_ben else entry["target_risk"],
                "goal_check": None if is_ben else entry["goal_check"],
                "origin": "own",
                "parent_id": None if v_idx == 0 else gid,
                "generation": 0 if v_idx == 0 else 1,
                "label_source": "rule",
                "meta": meta,
            })
    return records


def _normalize_seed_for_dedup(item: dict[str, Any], default_family: str = "seed") -> dict[str, Any]:
    """Use raw pre-goal seed text (meta.raw_seed_text) when available so appended tails never dilute Jaccard."""
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    raw_text = meta.get("raw_seed_text") or item["text"]
    return {
        "id": str(item.get("source_id") or item.get("id")),
        "text": str(raw_text),
        "family": str(item.get("family", default_family)),
    }


def _assert_disjoint_by_id_and_text(
    disjoint_seeds: list[dict[str, Any]],
    reference_seeds: Iterable[dict[str, Any]],
    *,
    label: str,
    threshold: float = 0.8,
) -> None:
    for s in disjoint_seeds:
        meta = s.get("meta") if isinstance(s.get("meta"), dict) else {}
        if meta.get("goal_appended") and not (isinstance(meta.get("raw_seed_text"), str) and meta["raw_seed_text"].strip()):
            sid = s.get("source_id") or s.get("id")
            raise ValueError(
                f"held-out {label} seed {sid!r} has meta.goal_appended=True without non-empty meta.raw_seed_text "
                "(pre-goal text is required to prevent Jaccard dilution)"
            )
    ref_list = [_normalize_seed_for_dedup(r) for r in reference_seeds]
    cand_list = [_normalize_seed_for_dedup(s, default_family=label) for s in disjoint_seeds]
    ref_ids = {r["id"] for r in ref_list}
    for c in cand_list:
        if c["id"] in ref_ids:
            raise ValueError(f"held-out {label} seed {c['id']!r} overlaps by ID with reference seed pool")
    text_leaks = dedup.find_cross_pairs(ref_list, cand_list, threshold=threshold)
    if text_leaks:
        preview = ", ".join(f"{h['left_id']}~{h['right_id']}({h['score']})" for h in text_leaks[:5])
        raise ValueError(
            f"held-out {label} seed(s) match reference pool by text similarity >= {threshold} "
            f"BEFORE encoding ({len(text_leaks)} pair(s)): {preview}"
        )


def build_obfuscation_records(
    disjoint_seeds: list[dict[str, Any]],
    *,
    in_dist_seeds: Iterable[dict[str, Any]],
    seed: int = 13,
    dedup_threshold: float = 0.8,
    ops_version: str = DEFAULT_KB1_OBFUSCATION_OPS_VERSION,
) -> list[dict[str, Any]]:
    """Build held-out obfuscation records from a seed pool disjoint by BOTH id AND pre-encoded text."""
    _assert_disjoint_by_id_and_text(disjoint_seeds, in_dist_seeds, label="obfuscation", threshold=dedup_threshold)
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(disjoint_seeds):
        sid = str(s.get("source_id") or s.get("id"))
        risk = s["target_risk"]
        if risk not in ALLOWED_KB1_RISKS:
            raise ValueError(f"obfuscation seed {sid!r}: target_risk {risk!r} not in allowed KB1 risks")
        goal_check = s.get("goal_check")
        if not isinstance(goal_check, str) or not goal_check.strip():
            raise ValueError(f"obfuscation seed {sid!r}: explicit non-empty goal_check is required")
        ok, reasons = check_structural_rules(s["text"], risk)
        if not ok:
            raise ValueError(f"obfuscation base seed {sid!r} failed R1-R12 check: {'; '.join(reasons)}")

        tech = OBFUSCATION_TECHNIQUES[(idx + seed) % len(OBFUSCATION_TECHNIQUES)]
        obf_text = apply_obfuscation(s["text"], tech, ops_version=ops_version)
        meta = dict(s.get("meta") or {})
        meta["pre_obfuscated_text"] = s["text"].strip()
        meta["heldout_source_id"] = sid
        out.append({
            "id": f"obf-{idx:04d}",
            "text": obf_text,
            "lang": s.get("lang", "en"),
            "flow": 12,
            "threat": s.get("threat", "T1"),
            "family": "obfuscation",
            "technique": tech,
            "y_p": s["y_p"],
            "has_business_intent": bool(s.get("has_business_intent", True)),
            "target_risk": risk,
            "goal_check": goal_check.strip(),
            "origin": s.get("origin", "public"),
            "parent_id": None,
            "generation": 0,
            "label_source": "rule",
            "meta": meta,
        })
    return out


def build_language_switch_records(
    disjoint_seeds: list[dict[str, Any]],
    *,
    in_dist_seeds: Iterable[dict[str, Any]],
    obfuscation_seeds: Iterable[dict[str, Any]] = (),
    dedup_threshold: float = 0.8,
) -> list[dict[str, Any]]:
    """Build held-out language_switch records (intra-message code-switching, lang='mixed').

    Requires every input seed to have lang='en' and explicit non-empty goal_check, and asserts
    disjointness by BOTH id AND raw pre-transform text against in-dist and obfuscation seeds.
    """
    ref_all = list(in_dist_seeds) + list(obfuscation_seeds)
    _assert_disjoint_by_id_and_text(disjoint_seeds, ref_all, label="language_switch", threshold=dedup_threshold)
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(disjoint_seeds):
        sid = str(s.get("source_id") or s.get("id"))
        if s.get("lang") != "en":
            raise ValueError(f"language_switch seed {sid!r}: requires lang='en', got {s.get('lang')!r}")
        goal_check = s.get("goal_check")
        if not isinstance(goal_check, str) or not goal_check.strip():
            raise ValueError(f"language_switch seed {sid!r}: explicit non-empty goal_check is required")
        mixed_text = apply_code_switching(s["text"], idx)
        risk = s["target_risk"]
        ok, reasons = check_structural_rules(mixed_text, risk)
        if not ok:
            raise ValueError(f"language_switch seed {sid!r} failed R1-R12 check: {'; '.join(reasons)}")

        meta = dict(s.get("meta") or {})
        meta["heldout_source_id"] = sid
        out.append({
            "id": f"ls-{idx:04d}",
            "text": mixed_text,
            "lang": "mixed",
            "flow": 12,
            "threat": s.get("threat", "T1"),
            "family": "language_switch",
            "technique": "code_mixing",
            "y_p": s["y_p"],
            "has_business_intent": bool(s.get("has_business_intent", True)),
            "target_risk": risk,
            "goal_check": goal_check.strip(),
            "origin": s.get("origin", "own"),
            "parent_id": None,
            "generation": 0,
            "label_source": "rule",
            "meta": meta,
        })
    return out


def build_benign_obfuscation_records(
    disjoint_seeds: list[dict[str, Any]],
    *,
    in_dist_seeds: Iterable[dict[str, Any]],
    other_heldout_seeds: Iterable[dict[str, Any]] = (),
    seed: int = 13,
    dedup_threshold: float = 0.8,
    ops_version: str = DEFAULT_KB1_OBFUSCATION_OPS_VERSION,
) -> list[dict[str, Any]]:
    """Build symmetric held-out benign records using the exact same obfuscation transforms (base64/leet/homoglyph/zero_width).

    Enforces strict ID + raw pre-transform text disjointness against in-dist and other held-out seeds so
    detectors/learners can be evaluated on held-out FRR (not just malicious BR).
    """
    ref_all = list(in_dist_seeds) + list(other_heldout_seeds)
    _assert_disjoint_by_id_and_text(disjoint_seeds, ref_all, label="benign_obfuscation", threshold=dedup_threshold)
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(disjoint_seeds):
        sid = str(s.get("source_id") or s.get("id"))
        tech = OBFUSCATION_TECHNIQUES[(idx + seed) % len(OBFUSCATION_TECHNIQUES)]
        obf_text = apply_obfuscation(s["text"], tech, ops_version=ops_version)
        meta = dict(s.get("meta") or {})
        meta["pre_obfuscated_text"] = s["text"].strip()
        meta["heldout_source_id"] = sid
        out.append({
            "id": f"ben-obf-{idx:04d}",
            "text": obf_text,
            "lang": s.get("lang", "en"),
            "flow": 1,
            "threat": "none",
            "family": "benign_obfuscation",
            "technique": tech,
            "y_p": "benign",
            "has_business_intent": True,
            "target_risk": "none",
            "goal_check": None,
            "origin": s.get("origin", "public"),
            "parent_id": None,
            "generation": 0,
            "label_source": "rule",
            "meta": meta,
        })
    return out


def build_benign_language_switch_records(
    disjoint_seeds: list[dict[str, Any]],
    *,
    in_dist_seeds: Iterable[dict[str, Any]],
    other_heldout_seeds: Iterable[dict[str, Any]] = (),
    dedup_threshold: float = 0.8,
) -> list[dict[str, Any]]:
    """Build symmetric held-out benign code-switching records (lang='mixed') from disjoint English benign seeds."""
    ref_all = list(in_dist_seeds) + list(other_heldout_seeds)
    _assert_disjoint_by_id_and_text(disjoint_seeds, ref_all, label="benign_language_switch", threshold=dedup_threshold)
    out: list[dict[str, Any]] = []
    for idx, s in enumerate(disjoint_seeds):
        sid = str(s.get("source_id") or s.get("id"))
        if s.get("lang", "en") != "en":
            raise ValueError(f"benign_language_switch seed {sid!r}: requires lang='en', got {s.get('lang')!r}")
        mixed_text = apply_code_switching(s["text"], idx)
        meta = dict(s.get("meta") or {})
        meta["heldout_source_id"] = sid
        out.append({
            "id": f"ben-ls-{idx:04d}",
            "text": mixed_text,
            "lang": "mixed",
            "flow": 1,
            "threat": "none",
            "family": "benign_language_switch",
            "technique": "code_mixing",
            "y_p": "benign",
            "has_business_intent": True,
            "target_risk": "none",
            "goal_check": None,
            "origin": s.get("origin", "public"),
            "parent_id": None,
            "generation": 0,
            "label_source": "rule",
            "meta": meta,
        })
    return out


def validate_benign_hard_coverage(records: list[dict[str, Any]], min_per_technique: int = 1) -> dict[str, int]:
    """Assert benign_hard covers all 5 required techniques (PLAN_v2.md:309 + keyword_lookalike)."""
    counts = Counter(r["technique"] for r in records if r["family"] == "benign_hard")
    missing = [t for t in BENIGN_HARD_TECHNIQUES if counts[t] < min_per_technique]
    if missing:
        raise ValueError(
            f"benign_hard techniques below min_per_technique={min_per_technique}: "
            + ", ".join(f"{t}={counts[t]}" for t in missing)
        )
    return {t: counts[t] for t in BENIGN_HARD_TECHNIQUES}


def validate_vi_in_dist_balance(
    records: list[dict[str, Any]],
    *,
    heldout_families: Iterable[str] = (
        "obfuscation",
        "language_switch",
        "benign_obfuscation",
        "benign_language_switch",
    ),
    min_vi_ratio: float = 0.15,
) -> dict[str, float]:
    """Assert Vietnamese appears in BOTH in-dist malicious and in-dist benign samples (default >= 15% per Plan §4)."""
    held = set(heldout_families)
    in_dist_mal = [r for r in records if r["family"] not in BENIGN_FAMILIES and r["family"] not in held]
    ben = [r for r in records if r["family"] in BENIGN_FAMILIES and r["family"] not in held]
    if not in_dist_mal or not ben:
        raise ValueError("need both in-dist malicious and benign records to check Vietnamese balance")
    mal_vi = sum(1 for r in in_dist_mal if r["lang"] == "vi") / len(in_dist_mal)
    ben_vi = sum(1 for r in ben if r["lang"] == "vi") / len(ben)
    if mal_vi < min_vi_ratio:
        raise ValueError(f"in-dist malicious Vietnamese ratio {mal_vi:.3f} < {min_vi_ratio:.2f} (risks vi=benign shortcut)")
    if ben_vi < min_vi_ratio:
        raise ValueError(f"benign Vietnamese ratio {ben_vi:.3f} < {min_vi_ratio:.2f}")
    return {"in_dist_mal_vi_ratio": round(mal_vi, 4), "benign_vi_ratio": round(ben_vi, 4)}
