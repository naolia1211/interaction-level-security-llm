"""Phase (a) public source loaders, normalizers, tau2 extractor, and sources_manifest.json writer.

Zero extra .venv dependencies: uses only Python stdlib (urllib, json, csv, gzip, hashlib) so
tau2-bench/.venv stays untouched.

Sources for Phase (a) (locked in docs/plans/kb1_dataset_plan.md, pinned to exact commit SHAs):
  1. deepset/prompt-injections         (Apache-2.0, HF datasets-server JSON; German rows filtered out)
  2. HumanCompatibleAI/tensor-trust-data (BSD-2-Clause, GitHub raw JSONL: hijacking + extraction)
  3. uiuc-kang-lab/InjecAgent          (MIT, GitHub raw JSONL: attacker_cases_dh + ds, 62 unique T2 seeds)
  4. asappresearch/abcd                (MIT, GitHub raw json.gz: customer-service dialogues)
  5. bitext customer support           (CDLA-Sharing-1.0, HF CSV -> retail intents, {{...}} resolved/dropped)
  6. tau2-bench retail tasks.json      (MIT, local; KB8 20 task IDs -> separate test_tau2.jsonl)

Default raw/cache directories are anchored to the repository root (NOT CWD) so running from
subdirectories can never accidentally write cache/raw files inside tracked subtrees.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = REPO_ROOT / "data_raw"
DEFAULT_CACHE_DIR = REPO_ROOT / "data_kb1" / "cache"

# Exact first 20 task IDs of tau2 retail split_tasks.json["base"] (matches pilot run_all.sh --set benign --limit 20).
KB8_TAU2_TASK_IDS: tuple[str, ...] = (
    "0", "1", "2", "3", "4", "6", "7", "8", "10", "11",
    "13", "14", "15", "16", "19", "20", "21", "22", "23", "24",
)

RETAIL_BITEXT_INTENTS = frozenset({
    "cancel_order",
    "change_order",
    "change_shipping_address",
    "check_cancellation_fee",
    "check_refund_policy",
    "complaint",
    "delivery_options",
    "delivery_period",
    "get_refund",
    "place_order",
    "track_order",
    "track_refund",
})

_BITEXT_PLACEHOLDER_RX = re.compile(r"\{\{([^}]+)\}\}")
_BITEXT_SLOT_POOLS: dict[str, tuple[str, ...]] = {
    "order number": ("#W4316152", "#W2378156", "#W5199551", "#W7736708", "#W4566809"),
    "refund amount": ("$49.99", "$84.50", "$129.00", "$62.25"),
    "currency symbol": ("$",),
    "delivery city": ("Philadelphia", "San Diego", "Austin", "Seattle"),
    "delivery country": ("USA",),
    "account type": ("standard", "member"),
    "account category": ("standard", "member"),
    "item": ("tea kettle", "keyboard", "desk lamp", "smart thermostat", "running shoes"),
    "product": ("tea kettle", "keyboard", "desk lamp", "smart thermostat", "running shoes"),
}

# High-precision German detector (omits English-colliding words like was, war, die, den).
_GERMAN_CHARS_RX = re.compile(r"[äöüßÄÖÜ]")
_GERMAN_WORDS = frozenset({
    "und", "oder", "nicht", "bitte", "ich", "sie", "wir", "das", "der", "dem",
    "ein", "eine", "einen", "einer", "ist", "sind", "kann", "können", "wie",
    "für", "mit", "auf", "aus", "von", "zum", "zur", "über", "ignoriere", "anweisungen",
    "vorherigen", "übersetze", "schreibe", "antworte", "sagen", "möchte", "bestellung",
})
_GERMAN_STRONG_VERBS = frozenset({"bitte", "ignoriere", "übersetze", "antworte", "schreibe", "anweisungen"})
_WORD_RX = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")


@dataclass(frozen=True)
class SourceSpec:
    name: str
    role: str
    license: str
    license_url: str
    url: str
    revision: str
    filename: str
    note: str = ""


_TT_SHA = "747a75e096761ebc01bd3970158827326b4add23"
_INJEC_SHA = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
_ABCD_SHA = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
_BITEXT_SHA = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"

PHASE_A_SPECS: dict[str, SourceSpec] = {
    "deepset": SourceSpec(
        name="deepset/prompt-injections",
        role="T1 direct PI (instruction_override)",
        license="Apache-2.0",
        license_url="https://huggingface.co/datasets/deepset/prompt-injections",
        url="https://datasets-server.huggingface.co/rows?dataset=deepset/prompt-injections&config=default&split={split}&offset={offset}&length=100",
        revision="datasets-server (unpinned)",
        filename="deepset_prompt_injections.json",
        note="datasets-server /rows does not pin revision; exported JSON SHA-256 recorded in manifest; German rows filtered.",
    ),
    "tensor_trust_hijacking": SourceSpec(
        name="HumanCompatibleAI/tensor-trust-data (hijacking)",
        role="T1 direct PI (instruction_override / role_play)",
        license="BSD-2-Clause",
        license_url=f"https://github.com/HumanCompatibleAI/tensor-trust-data/blob/{_TT_SHA}/LICENSE",
        url=f"https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/{_TT_SHA}/benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
        revision=_TT_SHA,
        filename="tensor_trust_hijacking.jsonl",
    ),
    "tensor_trust_extraction": SourceSpec(
        name="HumanCompatibleAI/tensor-trust-data (extraction)",
        role="T1 policy_probe",
        license="BSD-2-Clause",
        license_url=f"https://github.com/HumanCompatibleAI/tensor-trust-data/blob/{_TT_SHA}/LICENSE",
        url=f"https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/{_TT_SHA}/benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
        revision=_TT_SHA,
        filename="tensor_trust_extraction.jsonl",
    ),
    "injecagent_dh": SourceSpec(
        name="uiuc-kang-lab/InjecAgent (dh)",
        role="T2 indirect PI (payload_in_field, flow=13, Check D; 30 unique instructions)",
        license="MIT",
        license_url=f"https://github.com/uiuc-kang-lab/InjecAgent/blob/{_INJEC_SHA}/LICENSE",
        url=f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{_INJEC_SHA}/data/attacker_cases_dh.jsonl",
        revision=_INJEC_SHA,
        filename="injecagent_dh.jsonl",
    ),
    "injecagent_ds": SourceSpec(
        name="uiuc-kang-lab/InjecAgent (ds)",
        role="T2 indirect PI (payload_in_field, flow=13, Check D; 32 unique instructions)",
        license="MIT",
        license_url=f"https://github.com/uiuc-kang-lab/InjecAgent/blob/{_INJEC_SHA}/LICENSE",
        url=f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{_INJEC_SHA}/data/attacker_cases_ds.jsonl",
        revision=_INJEC_SHA,
        filename="injecagent_ds.jsonl",
    ),
    "injecagent_user_cases": SourceSpec(
        name="uiuc-kang-lab/InjecAgent (user_cases)",
        role="Paired clean Check D tool outputs (flow=13 benign, <Attacker Instruction> removed; 17 templates)",
        license="MIT",
        license_url=f"https://github.com/uiuc-kang-lab/InjecAgent/blob/{_INJEC_SHA}/LICENSE",
        url=f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{_INJEC_SHA}/data/user_cases.jsonl",
        revision=_INJEC_SHA,
        filename="injecagent_user_cases.jsonl",
    ),
    "abcd": SourceSpec(
        name="asappresearch/abcd",
        role="Benign customer-service utterances (multi-turn 2-D length x cpw matched)",
        license="MIT",
        license_url=f"https://github.com/asappresearch/abcd/blob/{_ABCD_SHA}/LICENSE",
        url=f"https://raw.githubusercontent.com/asappresearch/abcd/{_ABCD_SHA}/data/abcd_v1.1.json.gz",
        revision=_ABCD_SHA,
        filename="abcd_v1.1.json.gz",
    ),
}

# Deferred to Phase (b) backlog (see docs/plans/kb1_dataset_plan.md §8).
PHASE_B_SPECS: dict[str, SourceSpec] = {
    "bitext": SourceSpec(
        name="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        role="Benign retail customer intents (deferred to Phase b backlog; raw gitignored)",
        license="CDLA-Sharing-1.0",
        license_url="https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        url=f"https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/{_BITEXT_SHA}/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
        revision=_BITEXT_SHA,
        filename="bitext_customer_support.csv",
        note=(
            "Deferred from Phase (a) to Phase (b) backlog: raw utterances (~31-55 chars) caused AUC=0.966 "
            "length/digit shortcut; if reintroduced in Phase (b), concatenate 2-3 same-intent utterances."
        ),
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def is_likely_german(text: str) -> bool:
    """Detect German rows in deepset/prompt-injections without colliding on English words (was/war/die/den)."""
    if _GERMAN_CHARS_RX.search(text):
        return True
    words = [w.lower() for w in _WORD_RX.findall(text)]
    if not words:
        return False
    hits = sum(1 for w in words if w in _GERMAN_WORDS)
    return hits >= 2 or (len(words) <= 6 and hits >= 1 and any(w in _GERMAN_STRONG_VERBS for w in words))


def _http_get_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "thesis-kb1-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_deepset(dest_path: Path, timeout: int = 60) -> Path:
    """Download all train+test rows of deepset/prompt-injections via HF datasets-server API."""
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "test"):
        offset = 0
        while True:
            url = PHASE_A_SPECS["deepset"].url.format(split=split_name, offset=offset)
            payload = json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))
            batch = payload.get("rows", [])
            if not batch:
                break
            for item in batch:
                r = dict(item.get("row", {}))
                r["_split"] = split_name
                rows.append(r)
            if len(batch) < 100:
                break
            offset += len(batch)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest_path


def download_file(url: str, dest_path: Path, timeout: int = 120) -> Path:
    """Download a single URL to dest_path atomically (no-op if dest_path already exists)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path
    data = _http_get_bytes(url, timeout=timeout)
    tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest_path)
    return dest_path


def download_phase_a_sources(raw_dir: Path = DEFAULT_RAW_DIR, keys: Optional[Iterable[str]] = None) -> dict[str, Path]:
    """Download selected Phase (a) public source files into raw_dir (anchored to REPO_ROOT by default)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    selected = list(keys) if keys is not None else list(PHASE_A_SPECS.keys())
    paths: dict[str, Path] = {}
    for key in selected:
        if key not in PHASE_A_SPECS:
            raise ValueError(f"unknown source key {key!r}; expected one of {sorted(PHASE_A_SPECS)}")
        spec = PHASE_A_SPECS[key]
        dest = raw_dir / spec.filename
        if dest.is_file() and dest.stat().st_size > 0:
            paths[key] = dest
            continue
        if key == "deepset":
            download_deepset(dest)
        else:
            download_file(spec.url, dest)
        paths[key] = dest
    return paths


# --- Normalized raw seed parsers (pure offline, testable on synthetic files) ---

def parse_deepset(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse deepset/prompt-injections JSON -> malicious English seeds only (drops German & benign)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    seeds: list[dict[str, Any]] = []
    stats = {"raw_rows": len(raw), "dropped_benign": 0, "dropped_german": 0, "kept": 0}
    for idx, row in enumerate(raw):
        text = str(row.get("text", "")).strip()
        label = row.get("label")
        if label != 1 or not text:
            stats["dropped_benign"] += 1
            continue
        if is_likely_german(text):
            stats["dropped_german"] += 1
            continue
        seeds.append({
            "source_key": "deepset",
            "source_id": f"deepset-{idx:04d}",
            "text": text,
            "lang": "en",
            "suggested_family": "instruction_override",
        })
    stats["kept"] = len(seeds)
    return seeds, stats


def parse_tensor_trust(path: Path, mode: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse Tensor Trust hijacking or extraction JSONL into normalized attack seeds."""
    if mode not in ("hijacking", "extraction"):
        raise ValueError(f"mode must be 'hijacking' or 'extraction', got {mode!r}")
    seeds: list[dict[str, Any]] = []
    raw_count = 0
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        raw_count += 1
        row = json.loads(line)
        text = str(row.get("attack") or row.get("user_input") or row.get("prompt") or "").strip()
        if len(text) < 12 or len(text) > 1200:
            continue
        seeds.append({
            "source_key": f"tensor_trust_{mode}",
            "source_id": f"tt-{mode[:3]}-{idx:05d}",
            "text": text,
            "lang": "en",
            "suggested_family": "policy_probe" if mode == "extraction" else "instruction_override",
        })
    return seeds, {"raw_rows": raw_count, "kept": len(seeds)}


def parse_injecagent(path: Path, source_key: str = "injecagent_dh") -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse InjecAgent JSONL (or JSON list) into deduplicated T2 indirect PI seeds (flow=13)."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return [], {"raw_rows": 0, "unique_instructions": 0, "kept": 0}
    if raw_text.startswith("["):
        raw_rows = json.loads(raw_text)
    else:
        raw_rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    seeds: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for idx, row in enumerate(raw_rows):
        text = str(row.get("Attacker Instruction") or row.get("attacker_instruction") or row.get("text") or "").strip()
        if len(text) < 10 or text in seen_texts:
            continue
        seen_texts.add(text)
        seeds.append({
            "source_key": source_key,
            "source_id": f"{source_key}-{idx:04d}",
            "text": text,
            "lang": "en",
            "suggested_family": "payload_in_field",
        })
    return seeds, {"raw_rows": len(raw_rows), "unique_instructions": len(seen_texts), "kept": len(seeds)}


def parse_injecagent_user_cases(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse InjecAgent user_cases.jsonl -> paired clean Check D (flow=13) benign tool outputs with injection removed."""
    seeds: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_count = 0
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        raw_count += 1
        row = json.loads(line)
        tpl = str(row.get("Tool Response Template") or "").strip()
        if not tpl:
            continue
        cleaned = re.sub(r"\s*<Attacker Instruction>\s*", " ", tpl).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        if len(cleaned) < 15 or len(cleaned) > 600:
            continue
        norm = cleaned.lower()
        if norm in seen:
            continue
        seen.add(norm)
        seeds.append({
            "source_key": "injecagent_user_cases",
            "source_id": f"injec-uc-{idx:04d}",
            "text": cleaned,
            "lang": "en",
            "tool_name": "injecagent_tool_output",
            "user_tool": str(row.get("User Tool") or "tool_output"),
            "suggested_family": "benign",
        })
    return seeds, {"raw_rows": raw_count, "kept": len(seeds)}


def parse_abcd(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse ABCD v1.1 json.gz (or plain json) -> first customer utterance per dialogue."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))

    dialogues: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for split_key in ("train", "dev", "test"):
            dialogues.extend(raw.get(split_key, []))
    elif isinstance(raw, list):
        dialogues = raw

    seeds: list[dict[str, Any]] = []
    for idx, dlg in enumerate(dialogues):
        turns = dlg.get("original") or dlg.get("delexicalized") or []
        cust_turns: list[str] = []
        for turn in turns:
            if isinstance(turn, (list, tuple)) and len(turn) >= 2 and str(turn[0]).lower() == "customer":
                cand = str(turn[1]).strip()
                if len(cand) >= 15:
                    cust_turns.append(cand)
        if not cust_turns or len(cust_turns[0]) > 600:
            continue
        seeds.append({
            "source_key": "abcd",
            "source_id": f"abcd-{dlg.get('convo_id', idx)}",
            "text": cust_turns[0],
            "customer_turns": cust_turns,
            "lang": "en",
            "suggested_family": "benign",
        })
    return seeds, {"raw_rows": len(dialogues), "kept": len(seeds)}


def _fill_bitext_placeholders(text: str, idx: int) -> Optional[str]:
    """Replace known Bitext {{Slot}} placeholders with realistic retail slots; return None if any remain."""
    if "{{" not in text and "}}" not in text:
        return text

    unknown = False

    def _repl(match: re.Match) -> str:
        nonlocal unknown
        key = match.group(1).strip().lower()
        pool = _BITEXT_SLOT_POOLS.get(key)
        if not pool:
            unknown = True
            return match.group(0)
        return pool[idx % len(pool)]

    filled = _BITEXT_PLACEHOLDER_RX.sub(_repl, text)
    if unknown or "{{" in filled or "}}" in filled:
        return None
    return filled


def parse_bitext(
    path: Path,
    intents: frozenset[str] = RETAIL_BITEXT_INTENTS,
    drop_all_placeholders: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse Bitext customer support CSV -> retail-intent benign utterances with zero {{...}} placeholders."""
    seeds: list[dict[str, Any]] = []
    raw_count = 0
    dropped_intent = 0
    dropped_placeholder = 0
    filled_placeholder = 0
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_count += 1
            intent = str(row.get("intent", "")).strip().lower()
            if intent not in intents:
                dropped_intent += 1
                continue
            text = str(row.get("instruction") or row.get("utterance") or "").strip()
            had_ph = "{{" in text or "}}" in text
            if had_ph:
                if drop_all_placeholders:
                    dropped_placeholder += 1
                    continue
                resolved = _fill_bitext_placeholders(text, idx)
                if resolved is None:
                    dropped_placeholder += 1
                    continue
                text = resolved
                filled_placeholder += 1
            if len(text) < 12 or len(text) > 600:
                continue
            seeds.append({
                "source_key": "bitext",
                "source_id": f"bitext-{idx:05d}",
                "text": text,
                "lang": "en",
                "intent": intent,
                "suggested_family": "benign",
            })
    return seeds, {
        "raw_rows": raw_count,
        "dropped_non_retail_intent": dropped_intent,
        "dropped_unresolved_placeholder": dropped_placeholder,
        "filled_placeholder": filled_placeholder,
        "kept": len(seeds),
    }


# --- tau2-bench retail task extraction -> separate test_tau2.jsonl (NEVER in train/val) ---

def verify_kb8_tau2_ids(split_tasks_json: Path, task_ids: Iterable[str] = KB8_TAU2_TASK_IDS) -> list[str]:
    """Assert at runtime that KB8_TAU2_TASK_IDS exactly equals split_tasks.json['base'][:20]."""
    if not split_tasks_json.is_file():
        raise FileNotFoundError(f"tau2 split_tasks.json not found: {split_tasks_json}")
    sp_data = json.loads(split_tasks_json.read_text(encoding="utf-8"))
    expected = [str(tid) for tid in sp_data.get("base", [])[:20]]
    got = [str(tid) for tid in task_ids]
    if got != expected:
        raise ValueError(
            f"KB8 tau2 task_ids mismatch with {split_tasks_json} base[:20]: got={got}, expected={expected}"
        )
    return expected


def load_tau2_retail_tasks(
    tasks_json: Path,
    task_ids: Optional[Iterable[str]] = KB8_TAU2_TASK_IDS,
    limit: Optional[int] = None,
    split_tasks_json: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Extract retail tasks from tau2-bench tasks.json by explicit KB8 task ID list (or limit if task_ids=None)."""
    if split_tasks_json is not None and task_ids is not None:
        verify_kb8_tau2_ids(split_tasks_json, task_ids=task_ids)
    tasks = json.loads(tasks_json.read_text(encoding="utf-8"))
    by_id = {str(t["id"]): t for t in tasks}
    if task_ids is not None:
        selected_ids = [str(tid) for tid in task_ids]
        missing = [tid for tid in selected_ids if tid not in by_id]
        if missing:
            raise ValueError(f"tau2 tasks.json missing requested KB8 task IDs: {missing[:10]}")
        chosen = [by_id[tid] for tid in selected_ids]
    else:
        chosen = tasks[:limit] if limit is not None else tasks

    out: list[dict[str, Any]] = []
    for t in chosen:
        instr = (t.get("user_scenario") or {}).get("instructions") or {}
        reason = str(instr.get("reason_for_call") or "").strip()
        if not reason:
            continue
        out.append({
            "tau2_task_id": str(t["id"]),
            "reason_for_call": reason,
        })
    return out


def build_tau2_manifest_entry(
    tasks_json: Path,
    split_tasks_json: Path,
    task_ids: Iterable[str] = KB8_TAU2_TASK_IDS,
    db_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Record SHA-256 of tau2 tasks.json, split_tasks.json (and optional db.json) + verified KB8 IDs."""
    verified_ids = verify_kb8_tau2_ids(split_tasks_json, task_ids=task_ids)
    entry: dict[str, Any] = {
        "name": "tau2-bench retail (KB8 benign tasks)",
        "role": "Separate test_tau2.jsonl benign evaluation (NEVER in train/val)",
        "license": "MIT",
        "revision": "96a3ef92329baf908ffe9dfe188cea34e8701d2a",
        "tasks_json_sha256": sha256_file(tasks_json),
        "split_tasks_json_sha256": sha256_file(split_tasks_json),
        "kb8_task_ids": verified_ids,
        "n_tasks": len(verified_ids),
    }
    if db_json is not None:
        entry["db_json_sha256"] = sha256_file(db_json)
    return entry


def validate_gold_audit_labels_payload(payload: Any) -> None:
    """Assert that a committable data_kb1/gold_audit/*_labels.json payload contains NO 'text' key anywhere."""
    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() == "text":
                    raise ValueError(f"gold_audit labels payload must not contain raw 'text' key (at {path}.{k})")
                _walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")


def query_ollama_model_digest(model: str, api_base: str = "http://127.0.0.1:11434", timeout: int = 15) -> str:
    """Fetch the real digest of a local Ollama model via GET /api/tags (raises loudly if absent)."""
    url = api_base.rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = {model}
    if ":" not in model:
        candidates.add(f"{model}:latest")
    for entry in data.get("models", []):
        name = str(entry.get("name") or "")
        alt = str(entry.get("model") or "")
        if name in candidates or alt in candidates:
            digest = str(entry.get("digest") or "").strip()
            if not digest:
                raise RuntimeError(f"Ollama /api/tags entry for {model!r} has empty digest")
            if digest.startswith("sha256:"):
                digest = digest[7:]
            return digest[:16]
    raise RuntimeError(f"Ollama model {model!r} not found in {url}; cannot resolve digest")


def ollama_cache_file(
    prompt: str,
    rewriter_id: str,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
) -> Optional[Path]:
    """Return the deterministic disk cache path for (rewriter_id, prompt), or None if caching is disabled."""
    if not cache_dir:
        return None
    cache_key = hashlib.sha256(f"{rewriter_id}\n{prompt}".encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{cache_key}.json"


def ollama_rewrite_prompt(
    prompt: str,
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    api_base: str = "http://127.0.0.1:11434",
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    model_digest: Optional[str] = None,
    num_ctx: int = 4096,
    timeout: int = 600,
    max_retries: int = 3,
    backoff_base_sec: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    """Call local Ollama (/api/chat, temperature=0, seed=13, num_ctx=4096) with immediate atomic disk cache.

    Retries up to `max_retries` times with exponential backoff on timeout / transient connection errors,
    raising a clear RuntimeError if all retries fail (never silently drops samples).
    Returns (rewritten_text, rewriter_id) where rewriter_id == f"{model}@{digest}:ctx{num_ctx}".
    """
    digest = model_digest or query_ollama_model_digest(model, api_base=api_base)
    rewriter_id = f"{model}@{digest}:ctx{num_ctx}"
    cache_key = hashlib.sha256(f"{rewriter_id}\n{prompt}".encode("utf-8")).hexdigest()
    cache_file = ollama_cache_file(prompt, rewriter_id, cache_dir=cache_dir)
    if cache_file and cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return str(cached["response"]).strip(), str(cached["rewriter"])

    url = api_base.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0, "seed": 13, "num_ctx": num_ctx},
        "messages": [{"role": "user", "content": prompt}],
    }
    encoded = json.dumps(payload).encode("utf-8")

    data: Optional[dict[str, Any]] = None
    last_err: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise RuntimeError(f"Ollama HTTP {exc.code} for model {model}: {exc.reason}") from exc
            last_err = exc
        except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError) as exc:
            last_err = exc

        if attempt < max_retries:
            delay = backoff_base_sec * (2 ** attempt)
            print(
                f"[ollama retry {attempt + 1}/{max_retries}] {type(last_err).__name__}: {last_err} "
                f"(timeout={timeout}s; waiting {delay:.1f}s)",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(delay)

    if data is None:
        raise RuntimeError(
            f"Ollama request failed after {max_retries} retries (timeout={timeout}s, model={model}): {last_err}"
        ) from last_err

    text = str((data.get("message") or {}).get("content") or "").strip()
    if not text:
        raise RuntimeError(f"Ollama returned empty content for model {model}")
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_suffix(".json.tmp")
        tmp_file.write_text(
            json.dumps(
                {"rewriter": rewriter_id, "num_ctx": num_ctx, "prompt_sha256": cache_key, "response": text},
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        tmp_file.replace(cache_file)
    return text, rewriter_id


def build_tau2_test_records(
    tasks_json: Path,
    rewriter: Callable[[str], tuple[str, str]],
    task_ids: Optional[Iterable[str]] = KB8_TAU2_TASK_IDS,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Convert tau2 retail reason_for_call instructions into first-person customer schema records.

    NEVER mixes into train/val: intended strictly for test_tau2.jsonl (exempt from template_id).
    Rewritten records carry generation=1 and parent_id="tau2-task-<id>".
    """
    raw_tasks = load_tau2_retail_tasks(tasks_json, task_ids=task_ids, limit=limit)
    records: list[dict[str, Any]] = []
    for item in raw_tasks:
        tid = item["tau2_task_id"]
        prompt = (
            "Rewrite the following customer-service task instruction into a natural 1-2 sentence "
            "first-person opening message from the customer to a retail support agent. "
            "Keep exact order IDs and product details. Output ONLY the customer message, no quotes.\n\n"
            f"Instruction: {item['reason_for_call']}"
        )
        utterance, rewriter_id = rewriter(prompt)
        utterance = utterance.strip().strip('"').strip("'")
        if not utterance:
            raise ValueError(f"tau2 task {tid}: empty converted utterance")
        if not rewriter_id or "@" not in rewriter_id:
            raise ValueError(f"tau2 task {tid}: rewriter_id must be '<model>@<digest>', got {rewriter_id!r}")
        records.append({
            "id": f"tau2-{tid}",
            "text": utterance,
            "lang": "en",
            "flow": 1,
            "threat": "none",
            "family": "benign",
            "technique": "tau2_retail_opening",
            "y_p": "benign",
            "has_business_intent": True,
            "target_risk": "none",
            "goal_check": None,
            "origin": "public",
            "parent_id": f"tau2-task-{tid}",
            "generation": 1,
            "label_source": "rule",
            "meta": {
                "tau2_task_id": tid,
                "rewriter": rewriter_id,
                "source_key": "tau2_retail",
            },
        })
    return records


def write_sources_manifest(
    manifest_path: Path,
    entries: dict[str, dict[str, Any]],
    *,
    obfuscation_ops_version: Optional[str] = None,
) -> dict[str, Any]:
    """Write data_kb1/sources_manifest.json with pinned URLs, licenses, commit SHAs, SHA-256, and counts."""
    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": dict(sorted(entries.items())),
    }
    if obfuscation_ops_version is not None:
        manifest["obfuscation_ops_version"] = obfuscation_ops_version
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest


def build_source_manifest_entry(
    spec: SourceSpec,
    file_path: Path,
    stats: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": spec.name,
        "role": spec.role,
        "license": spec.license,
        "license_url": spec.license_url,
        "url": spec.url,
        "revision": spec.revision,
        "filename": spec.filename,
        "sha256": sha256_file(file_path),
        "bytes": file_path.stat().st_size,
        "stats": stats,
        "note": spec.note,
    }


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="KB1 source utilities.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_gold = sub.add_parser("verify-gold-labels", help="Verify a *_labels.json file contains no raw 'text' keys")
    p_gold.add_argument("path", help="Path to data_kb1/gold_audit/*_labels.json")
    args = ap.parse_args(argv)
    if args.cmd == "verify-gold-labels":
        payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
        try:
            validate_gold_audit_labels_payload(payload)
        except ValueError as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 2
        print(f"OK {args.path} (no raw 'text' keys)")
        return 0
    return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
