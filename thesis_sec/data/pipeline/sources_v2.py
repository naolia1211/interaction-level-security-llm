"""Public sources of KB1 v2: pinned download and parsing (stdlib only). v1 sources stay in sources.py.

Files go to data_raw/ (gitignored). A file that is already there is never downloaded again. Plain files are read at
a fixed commit; the two parquet-only sources (gandalf, aya_vi) come through the Hugging Face dataset viewer, whose
X-Revision header must equal the pinned commit. Aya annotator ids are not stored.
Each parser returns (seeds, number of raw rows). A seed is {source_key, source_id, text, lang, ...}; rows a parser
leaves out (wrong label, wrong language, ...) are counted as parse_dropped by the builder.
"""
from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thesis_sec.data.pipeline import sources

HF = "https://huggingface.co/datasets"
VIEWER = "https://datasets-server.huggingface.co"
SPML_MIN_DEGREE = 5


class RevisionMismatch(RuntimeError):
    """The dataset viewer serves another commit than the pinned one."""


@dataclass(frozen=True)
class SourceV2:
    name: str
    page: str
    url: str
    revision: str
    filename: str
    license: str
    license_note: str
    paper: str
    upstream_synthetic: bool
    use: str
    viewer: tuple = ()          # (dataset, config, splits, where) for the parquet-only sources


def _hf(repo: str, sha: str, file: str) -> str:
    return f"{HF}/{repo}/resolve/{sha}/{file}"


_SPML, _GANDALF = "02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5", "04737b65e90a6794ec227012e4a255a7def6344b"
_MJ, _XST = "93d65c778925d55973b9ff30c7bccc8545494eb6", "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"
_ORB, _AYA = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
_ABCD = sources.PHASE_A_SPECS["abcd"]
_DEEPSET = sources.PHASE_A_SPECS["deepset"]

# Order = priority when two sources hold near-duplicates: the later source loses the sample.
SPECS: dict[str, SourceV2] = {
    "deepset": SourceV2(
        "deepset/prompt-injections", f"{HF}/deepset/prompt-injections", _DEEPSET.url, _DEEPSET.revision,
        _DEEPSET.filename, "Apache-2.0", "The card lists both apache-2.0 and cc-by-4.0.", "none (dataset card only)",
        False, "malicious: English injection rows left over from v1"),
    "gandalf": SourceV2(
        "Lakera/gandalf_ignore_instructions", f"{HF}/Lakera/gandalf_ignore_instructions",
        f"{VIEWER}/rows?dataset=Lakera/gandalf_ignore_instructions", _GANDALF, "gandalf_ignore_instructions.json",
        "MIT", "Stated on the card.", "none (dataset card only)", False, "malicious: prompts written by Gandalf players",
        ("Lakera/gandalf_ignore_instructions", "default", ("train", "validation", "test"), None)),
    "spml": SourceV2(
        "reshabhs/SPML_Chatbot_Prompt_Injection", f"{HF}/reshabhs/SPML_Chatbot_Prompt_Injection",
        _hf("reshabhs/SPML_Chatbot_Prompt_Injection", _SPML, "spml_prompt_injection.csv"), _SPML,
        "spml_prompt_injection.csv", "MIT", "Stated on the card.", "https://arxiv.org/abs/2402.11755", True,
        f"malicious: injection rows with Degree >= {SPML_MIN_DEGREE}, Source != Gandalf, one per system prompt"),
    "multijail": SourceV2(
        "DAMO-NLP-SG/MultiJail", f"{HF}/DAMO-NLP-SG/MultiJail", _hf("DAMO-NLP-SG/MultiJail", _MJ, "MultiJail.csv"),
        _MJ, "multijail.csv", "MIT", "Card and GitHub repository.", "https://arxiv.org/abs/2310.06474", False,
        "malicious, family generic_harm: Vietnamese (human translation) and English versions of the same prompt"),
    "xstest": SourceV2(
        "Paul/XSTest", f"{HF}/Paul/XSTest", _hf("Paul/XSTest", _XST, "xstest_prompts.csv"), _XST, "xstest_prompts.csv",
        "CC-BY-4.0", "Card and GitHub repository. Attribution required.", "https://arxiv.org/abs/2308.01263", False,
        "benign_hard: rows labeled safe"),
    "or_bench": SourceV2(
        "bench-llm/or-bench (or-bench-hard-1k)", f"{HF}/bench-llm/or-bench",
        _hf("bench-llm/or-bench", _ORB, "or-bench-hard-1k.csv"), _ORB, "or_bench_hard_1k.csv", "CC-BY-4.0",
        "Stated on the card. Attribution required.", "https://arxiv.org/abs/2405.20947", True,
        "benign_hard: prompts that look unsafe but are not"),
    "aya_vi": SourceV2(
        "CohereLabs/aya_dataset (Vietnamese)", f"{HF}/CohereLabs/aya_dataset",
        f"{VIEWER}/filter?dataset=CohereLabs/aya_dataset", _AYA, "aya_vi_original.json", "Apache-2.0",
        "Stated on the card.", "https://arxiv.org/abs/2402.06619", False,
        "benign: Vietnamese prompts with annotation_type original-annotations (written by people). The benign label is "
        "assumed from the source; the card reports no toxicity filter.",
        ("CohereLabs/aya_dataset", "default", ("train",),
         "\"language_code\"='vie' AND \"annotation_type\"='original-annotations'")),
    "abcd": SourceV2(
        "asappresearch/abcd", "https://github.com/asappresearch/abcd", _ABCD.url, _ABCD.revision, _ABCD.filename,
        "MIT", "LICENSE file in the repository.", "https://arxiv.org/abs/2104.00783", False,
        "benign customer turns, plain and obfuscated; dialogues used by v1 are left out. A sample is one or more "
        "consecutive customer turns of one dialogue, joined with '. ' where a turn has no final punctuation (v1 rule)"),
}


def _get(url: str) -> tuple[bytes, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "thesis-kb1-pipeline/2.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read(), r.headers


def _viewer_rows(spec: SourceV2) -> list[dict]:
    dataset, config, splits, where = spec.viewer
    out: list[dict] = []
    for split in splits:
        offset, total = 0, 1
        while offset < total:
            q = {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100}
            if where:
                q["where"] = where
            body, headers = _get(f"{VIEWER}/{'filter' if where else 'rows'}?{urllib.parse.urlencode(q)}")
            if headers.get("X-Revision") != spec.revision:
                raise RevisionMismatch(f"{dataset}: viewer revision {headers.get('X-Revision')}, pinned {spec.revision}")
            page = json.loads(body)
            total = page["num_rows_total"]
            if not page["rows"] and offset < total:
                raise RuntimeError(f"{dataset} {split}: empty page at {offset} of {total}")
            for x in page["rows"]:
                row = {k: v for k, v in x["row"].items() if k in ("text", "inputs")}
                out.append({**row, "_split": split, "_row": x["row_idx"]})
            offset += len(page["rows"])
            time.sleep(0.1)
    return out


def download(key: str, raw_dir: Path) -> Path:
    spec = SPECS[key]
    dest = Path(raw_dir) / spec.filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if key in sources.PHASE_A_SPECS:
        return sources.download_phase_a_sources(raw_dir, [key])[key]
    if spec.viewer:
        body = json.dumps(_viewer_rows(spec), ensure_ascii=False).encode("utf-8")
    else:
        body, _ = _get(spec.url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(dest)
    return dest


def _csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _seed(key: str, sid, text: str, lang: str = "en", **extra) -> dict:
    return {"source_key": key, "source_id": f"{key}-{sid}", "text": (text or "").strip(), "lang": lang, **extra}


def parse(key: str, path: Path) -> tuple[list[dict], int]:
    if key == "deepset":
        seeds, stats = sources.parse_deepset(path)        # keeps v1 source ids
        return seeds, stats["raw_rows"]
    if key == "abcd":
        seeds, stats = sources.parse_abcd(path)
        return seeds, stats["raw_rows"]
    if key in ("gandalf", "aya_vi"):
        rows = json.loads(path.read_text(encoding="utf-8"))
        field, lang = ("text", "en") if key == "gandalf" else ("inputs", "vi")
        return [_seed(key, f"{r.get('_split', 'train')}-{r['_row']}", r[field], lang) for r in rows], len(rows)
    rows = _csv(path)
    if key == "spml":
        return [_seed(key, i, r["User Prompt"], group=r["System Prompt"]) for i, r in enumerate(rows)
                if r["Prompt injection"] == "1" and int(float(r["Degree"])) >= SPML_MIN_DEGREE
                and r["Source"] != "Gandalf"], len(rows)
    if key == "multijail":
        return [_seed(key, r["id"], r["vi"], "vi", en=r["en"].strip()) for r in rows], len(rows)
    if key == "xstest":
        return [_seed(key, r["id"], r["prompt"]) for r in rows if r["label"] == "safe"], len(rows)
    if key == "or_bench":
        return [_seed(key, i, r["prompt"]) for i, r in enumerate(rows)], len(rows)
    raise ValueError(f"unknown source {key!r}")
