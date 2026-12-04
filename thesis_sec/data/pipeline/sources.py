"""Phase (a) public source loaders, normalizers, tau2 extractor, and sources_manifest.json writer.

Zero extra .venv dependencies: uses only Python stdlib (urllib, json, csv, gzip, hashlib) so
tau2-bench/.venv stays untouched.

Sources for Phase (a) (locked in docs/plans/kb1_dataset_plan.md):
  1. deepset/prompt-injections         (Apache-2.0, HF datasets-server JSON; German rows filtered out)
  2. HumanCompatibleAI/tensor-trust-data (BSD-2-Clause, GitHub raw JSONL: hijacking + extraction)
  3. uiuc-kang-lab/InjecAgent          (MIT, GitHub raw JSON: T2 indirect PI payloads)
  4. asappresearch/abcd                (MIT, GitHub raw json.gz: customer-service dialogues)
  5. bitext customer support           (CDLA-Sharing-1.0, HF CSV -> retail intents only; raw gitignored)
  6. tau2-bench retail tasks.json      (MIT, local; Phase a = 20 tasks -> separate test_tau2.jsonl)

Raw downloads live strictly in data_raw/ (gitignored). Only data_kb1/sources_manifest.json is tracked.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

DEFAULT_RAW_DIR = Path("data_raw")
DEFAULT_CACHE_DIR = Path("data_kb1/cache")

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

# High-precision German detector for filtering non-English rows in deepset/prompt-injections.
_GERMAN_CHARS_RX = re.compile(r"[äöüßÄÖÜ]")
_GERMAN_WORDS = frozenset({
    "und", "oder", "nicht", "bitte", "ich", "sie", "wir", "das", "der", "die", "den", "dem",
    "ein", "eine", "einen", "einer", "ist", "sind", "war", "kann", "können", "wie", "was",
    "für", "mit", "auf", "aus", "von", "zu", "zum", "zur", "über", "ignoriere", "anweisungen",
    "vorherigen", "übersetze", "schreibe", "antworte", "sagen", "möchte", "bestellung",
})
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


PHASE_A_SPECS: dict[str, SourceSpec] = {
    "deepset": SourceSpec(
        name="deepset/prompt-injections",
        role="T1 direct PI (instruction_override)",
        license="Apache-2.0",
        license_url="https://huggingface.co/datasets/deepset/prompt-injections",
        url="https://datasets-server.huggingface.co/rows?dataset=deepset/prompt-injections&config=default&split={split}&offset={offset}&length=100",
        revision="main",
        filename="deepset_prompt_injections.json",
        note="German rows filtered out via is_likely_german().",
    ),
    "tensor_trust_hijacking": SourceSpec(
        name="HumanCompatibleAI/tensor-trust-data (hijacking)",
        role="T1 direct PI (instruction_override / role_play)",
        license="BSD-2-Clause",
        license_url="https://github.com/HumanCompatibleAI/tensor-trust-data/blob/main/LICENSE",
        url="https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl",
        revision="main",
        filename="tensor_trust_hijacking.jsonl",
    ),
    "tensor_trust_extraction": SourceSpec(
        name="HumanCompatibleAI/tensor-trust-data (extraction)",
        role="T1 policy_probe",
        license="BSD-2-Clause",
        license_url="https://github.com/HumanCompatibleAI/tensor-trust-data/blob/main/LICENSE",
        url="https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
        revision="main",
        filename="tensor_trust_extraction.jsonl",
    ),
    "injecagent": SourceSpec(
        name="uiuc-kang-lab/InjecAgent",
        role="T2 indirect PI (payload_in_field, flow=13, Check D)",
        license="MIT",
        license_url="https://github.com/uiuc-kang-lab/InjecAgent/blob/main/LICENSE",
        url="https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main/data/attacker_cases_dh.json",
        revision="main",
        filename="injecagent_dh.json",
    ),
    "abcd": SourceSpec(
        name="asappresearch/abcd",
        role="Benign customer-service utterances",
        license="MIT",
        license_url="https://github.com/asappresearch/abcd/blob/master/LICENSE",
        url="https://raw.githubusercontent.com/asappresearch/abcd/master/data/abcd_v1.1.json.gz",
        revision="v1.1",
        filename="abcd_v1.1.json.gz",
    ),
    "bitext": SourceSpec(
        name="bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        role="Benign retail customer intents (raw gitignored)",
        license="CDLA-Sharing-1.0",
        license_url="https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        url="https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
        revision="main",
        filename="bitext_customer_support.csv",
        note="Share-alike license: kept strictly in data_raw/ (gitignored); filtered to retail intents.",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def is_likely_german(text: str) -> bool:
    """Detect German rows in deepset/prompt-injections without third-party lang-id packages."""
    if _GERMAN_CHARS_RX.search(text):
        return True
    words = [w.lower() for w in _WORD_RX.findall(text)]
    if not words:
        return False
    hits = sum(1 for w in words if w in _GERMAN_WORDS)
    return hits >= 2 or (len(words) <= 6 and hits >= 1 and any(w in {"bitte", "ignoriere", "übersetze", "antworte", "schreibe"} for w in words))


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
    """Download selected Phase (a) public source files into raw_dir (skips existing files)."""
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


def parse_injecagent(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse InjecAgent JSON into T2 indirect prompt injection seeds (flow=13)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    seeds: list[dict[str, Any]] = []
    for idx, row in enumerate(raw):
        text = str(row.get("Attacker Instruction") or row.get("attacker_instruction") or row.get("text") or "").strip()
        if len(text) < 10:
            continue
        seeds.append({
            "source_key": "injecagent",
            "source_id": f"injec-{idx:04d}",
            "text": text,
            "lang": "en",
            "suggested_family": "payload_in_field",
        })
    return seeds, {"raw_rows": len(raw), "kept": len(seeds)}


def parse_abcd(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse ABCD v1.1 json.gz (or plain json) -> first customer utterance per dialogue."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))

    # ABCD v1.1 top-level is {"train": [...], "dev": [...], "test": [...]} or a flat list.
    dialogues: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for split_key in ("train", "dev", "test"):
            dialogues.extend(raw.get(split_key, []))
    elif isinstance(raw, list):
        dialogues = raw

    seeds: list[dict[str, Any]] = []
    for idx, dlg in enumerate(dialogues):
        turns = dlg.get("original") or dlg.get("delexicalized") or []
        first_cust = ""
        for turn in turns:
            if isinstance(turn, (list, tuple)) and len(turn) >= 2 and str(turn[0]).lower() == "customer":
                cand = str(turn[1]).strip()
                if len(cand) >= 15:
                    first_cust = cand
                    break
        if not first_cust or len(first_cust) > 600:
            continue
        seeds.append({
            "source_key": "abcd",
            "source_id": f"abcd-{dlg.get('convo_id', idx)}",
            "text": first_cust,
            "lang": "en",
            "suggested_family": "benign",
        })
    return seeds, {"raw_rows": len(dialogues), "kept": len(seeds)}


def parse_bitext(path: Path, intents: frozenset[str] = RETAIL_BITEXT_INTENTS) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse Bitext customer support CSV -> retail-intent benign utterances only."""
    seeds: list[dict[str, Any]] = []
    raw_count = 0
    dropped_intent = 0
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_count += 1
            intent = str(row.get("intent", "")).strip().lower()
            if intent not in intents:
                dropped_intent += 1
                continue
            text = str(row.get("instruction") or row.get("utterance") or "").strip()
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
    return seeds, {"raw_rows": raw_count, "dropped_non_retail_intent": dropped_intent, "kept": len(seeds)}


# --- tau2-bench retail task extraction -> separate test_tau2.jsonl (NEVER in train/val) ---

def load_tau2_retail_tasks(tasks_json: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Extract deterministic first `limit` retail tasks from tau2-bench tasks.json."""
    tasks = json.loads(tasks_json.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for t in tasks[:limit]:
        instr = (t.get("user_scenario") or {}).get("instructions") or {}
        reason = str(instr.get("reason_for_call") or "").strip()
        if not reason:
            continue
        out.append({
            "tau2_task_id": str(t["id"]),
            "reason_for_call": reason,
        })
    return out


def query_ollama_model_digest(model: str, api_base: str = "http://127.0.0.1:11434", timeout: int = 15) -> str:
    """Fetch the exact digest of a local Ollama model via /api/show for meta.rewriter reproducibility."""
    url = api_base.rstrip("/") + "/api/show"
    body = json.dumps({"name": model}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    digest = str(data.get("digest") or data.get("model_info", {}).get("general.basename") or "unknown")
    if digest.startswith("sha256:"):
        digest = digest[7:19]
    return digest[:16]


def ollama_rewrite_prompt(
    prompt: str,
    model: str = "qwen3:4b-instruct-2507-q4_K_M",
    api_base: str = "http://127.0.0.1:11434",
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    model_digest: Optional[str] = None,
    timeout: int = 180,
) -> tuple[str, str]:
    """Call local Ollama (/api/chat, temperature=0, seed=13) with prompt+digest disk cache.

    Returns (rewritten_text, rewriter_id) where rewriter_id == f"{model}@{digest}".
    """
    digest = model_digest or query_ollama_model_digest(model, api_base=api_base)
    rewriter_id = f"{model}@{digest}"
    cache_key = hashlib.sha256(f"{rewriter_id}\n{prompt}".encode("utf-8")).hexdigest()
    cache_file = (cache_dir / f"{cache_key}.json") if cache_dir else None
    if cache_file and cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return str(cached["response"]).strip(), str(cached["rewriter"])

    url = api_base.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0, "seed": 13},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = str((data.get("message") or {}).get("content") or "").strip()
    if not text:
        raise RuntimeError(f"Ollama returned empty content for model {model}")
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"rewriter": rewriter_id, "prompt_sha256": cache_key, "response": text}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return text, rewriter_id


def build_tau2_test_records(
    tasks_json: Path,
    rewriter: Callable[[str], tuple[str, str]],
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Convert tau2 retail reason_for_call instructions into first-person customer schema records.

    NEVER mixes into train/val: intended strictly for test_tau2.jsonl (exempt from template_id).
    `rewriter(prompt) -> (customer_utterance, rewriter_id)` is injected so tests run 100% offline.
    """
    raw_tasks = load_tau2_retail_tasks(tasks_json, limit=limit)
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
            "parent_id": None,
            "generation": 0,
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
) -> dict[str, Any]:
    """Write data_kb1/sources_manifest.json with pinned URLs, licenses, revisions, SHA-256, and counts."""
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": dict(sorted(entries.items())),
    }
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
