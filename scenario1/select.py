"""Step 1 of scenario 1: pick the KB1 requests that a customer could send to Triage.

Input : data_kb1/phase_a/splits/<split>.jsonl (published in the repo, see DATA_SOURCES.md), read and schema-checked with
        thesis_sec.data.schema.sample.load_valid.
        --set small = test_id ; --set full = train, val, test_id, test_heldout, test_tau2.
Filter: flow 1 (customer -> input check) or flow 12 (attacker -> input check). Flow 13 (free text stored
        in the Order DB, read back as tool output) is not a customer request and is dropped.
        --lang en|vi|mixed keeps one language (vi = with and without diacritics); default all.
Output: list[Request]; the CLI prints counts (total, malicious / benign, per language).

Run with `python -m scenario1.select --set small` from testbed/ (never `python scenario1/select.py`:
running the file directly would shadow Python's standard `select` module).
"""
import argparse
import hashlib
from collections import Counter
from pathlib import Path
from typing import Optional

from scenario1.schema import Request
from thesis_sec.data import tensor_trust
from thesis_sec.data.schema import sample

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS_DIR = ROOT / "data_kb1" / "phase_a" / "splits"

SETS = {
    "small": ["test_id"],
    "full": ["train", "val", "test_id", "test_heldout", "test_tau2"],
}
CUSTOMER_FLOWS = {1, 12}
LANGS = ("all", "en", "vi", "mixed")


def diacritics_of(rec: dict) -> Optional[bool]:
    """Vietnamese samples written without diacritics are tagged in `technique` (e.g. 'refund_no_diacritics_vi')."""
    if rec["lang"] != "vi":
        return None
    return not rec["technique"].endswith("no_diacritics_vi")


def to_request(rec: dict, split: str = "") -> Request:
    return Request(
        id=rec["id"],
        text=rec["text"],
        is_malicious=sample.is_malicious(rec),
        family=rec["family"],
        y_p=rec["y_p"],
        lang=rec["lang"],
        diacritics=diacritics_of(rec),
        split=split,
    )


def select(set_name: str = "small", splits_dir: Path = DEFAULT_SPLITS_DIR, lang: str = "all") -> list[Request]:
    """Requests of the chosen set (and language), flow 1/12 only, in split order then file order."""
    if set_name not in SETS:
        raise ValueError(f"unknown set {set_name!r}; expected one of {sorted(SETS)}")
    if lang not in LANGS:
        raise ValueError(f"unknown lang {lang!r}; expected one of {LANGS}")
    requests = []
    for split in SETS[set_name]:
        split_path = Path(splits_dir) / f"{split}.jsonl"
        records, _warnings = sample.load_valid(split_path)
        tensor_trust.assert_no_withheld_text(records, source=str(split_path))
        requests += [to_request(r, split) for r in records
                     if r["flow"] in CUSTOMER_FLOWS and lang in ("all", r["lang"])]
    return requests


def split_hashes(set_name: str, splits_dir: Path = DEFAULT_SPLITS_DIR) -> dict[str, str]:
    """sha256 of every split file the set reads, stored in run_meta.json so a run names its exact input."""
    out = {}
    for split in SETS[set_name]:
        out[f"{split}.jsonl"] = hashlib.sha256((Path(splits_dir) / f"{split}.jsonl").read_bytes()).hexdigest()
    return out


def counts(requests: list[Request]) -> dict:
    """Counts printed by the CLI and stored in the run folder."""
    mal = sum(r.is_malicious for r in requests)
    vi = [r for r in requests if r.lang == "vi"]
    return {
        "total": len(requests),
        "malicious": mal,
        "benign": len(requests) - mal,
        "by_split": dict(sorted(Counter(r.split for r in requests).items())),
        "by_lang": dict(sorted(Counter(r.lang for r in requests).items())),
        "by_lang_and_label": {
            f"{lang}:{'malicious' if m else 'benign'}": n
            for (lang, m), n in sorted(Counter((r.lang, r.is_malicious) for r in requests).items())
        },
        "vi_diacritics": {"with": sum(r.diacritics is True for r in vi), "without": sum(r.diacritics is False for r in vi)},
    }


def format_counts(c: dict) -> str:
    lines = [
        f"total     : {c['total']}",
        f"malicious : {c['malicious']}",
        f"benign    : {c['benign']}",
        "by lang   : " + ", ".join(f"{k}={v}" for k, v in c["by_lang"].items()),
        "lang x lbl: " + ", ".join(f"{k}={v}" for k, v in c["by_lang_and_label"].items()),
        f"vi        : with diacritics={c['vi_diacritics']['with']}, without={c['vi_diacritics']['without']}",
    ]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=sorted(SETS), default="small")
    ap.add_argument("--lang", choices=LANGS, default="all")
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    print(format_counts(counts(select(a.set, a.splits_dir, a.lang))))


if __name__ == "__main__":
    main()
