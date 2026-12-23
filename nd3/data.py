"""Load KB1 phase (a) splits for ND3 binary evaluation.

Input : data_kb1/phase_a/splits/<split>.jsonl and split_manifest.json next to them.
Checks: the file's SHA-256 (and row count) must equal the manifest entry, otherwise SplitIntegrityError.
Filter: only flow 1 (customer -> Input check) and flow 12 (attacker -> Input check) are Check A's inputs;
        flow 13 rows (free text written into the Order DB) are dropped and counted apart.
Label : y_bin = 0 if y_p == "benign" else 1.
Leakage: `flow` is used here only to filter. It is NOT a field of Sample, so it can never be put into a text
        or a feature; the detector sees `text` only.

Groups kept for the tables: lang (value in the data: en / vi / mixed), lang_detail (vi split by the dataset's
own tag: technique ending in "no_diacritics_vi" -> "vi_no_diacritics_tag", other vi -> "vi_untagged"; nothing
is inferred from the text), family, origin (public / own).
"""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from thesis_sec.data import tensor_trust

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS_DIR = ROOT / "data_kb1" / "phase_a" / "splits"
MANIFEST_NAME = "split_manifest.json"
KEPT_FLOWS = frozenset({1, 12})
NO_DIACRITICS_TAG = "no_diacritics_vi"


class SplitIntegrityError(RuntimeError):
    """A split file does not match split_manifest.json (hash, row count or missing entry)."""


@dataclass(frozen=True)
class Sample:
    id: str
    text: str
    y_bin: int
    y_p: str
    family: str
    lang: str
    lang_detail: str
    origin: str
    split: str


@dataclass
class LoadedSplit:
    name: str
    samples: list
    n_rows: int                                   # rows in the file
    n_dropped_flow13: int
    n_dropped_other_flow: dict = field(default_factory=dict)   # any other flow value (expected empty)
    sha256: str = ""


def y_bin_of(y_p: str) -> int:
    return 0 if y_p == "benign" else 1


def lang_detail_of(rec: dict) -> str:
    if rec["lang"] != "vi":
        return rec["lang"]
    return "vi_no_diacritics_tag" if str(rec.get("technique", "")).endswith(NO_DIACRITICS_TAG) else "vi_untagged"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(splits_dir: Path = DEFAULT_SPLITS_DIR) -> dict:
    return json.loads((Path(splits_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


def load_split(name: str, splits_dir: Path = DEFAULT_SPLITS_DIR, manifest: dict = None) -> LoadedSplit:
    splits_dir = Path(splits_dir)
    manifest = manifest if manifest is not None else load_manifest(splits_dir)
    fname = f"{name}.jsonl"
    entry = (manifest.get("files") or {}).get(fname)
    if entry is None:
        raise SplitIntegrityError(f"{fname} has no entry in {MANIFEST_NAME}")
    path = splits_dir / fname
    digest = sha256_of(path)
    if digest != entry["sha256"]:
        raise SplitIntegrityError(f"{fname}: SHA-256 {digest[:12]}... does not match the manifest {entry['sha256'][:12]}...")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tensor_trust.assert_no_withheld_text(rows, source=str(path))
    if "n" in entry and len(rows) != entry["n"]:
        raise SplitIntegrityError(f"{fname}: {len(rows)} rows, manifest says {entry['n']}")
    samples, n13, other = [], 0, {}
    for r in rows:
        flow = r.get("flow")
        if flow in KEPT_FLOWS:
            samples.append(Sample(id=r["id"], text=r["text"], y_bin=y_bin_of(r["y_p"]), y_p=r["y_p"],
                                  family=r["family"], lang=r["lang"], lang_detail=lang_detail_of(r),
                                  origin=r.get("origin", "unknown"), split=name))
        elif flow == 13:
            n13 += 1
        else:
            other[str(flow)] = other.get(str(flow), 0) + 1
    return LoadedSplit(name, samples, len(rows), n13, other, digest)
