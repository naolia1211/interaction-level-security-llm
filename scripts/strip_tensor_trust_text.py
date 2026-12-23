#!/usr/bin/env python3
"""Withhold the verbatim Tensor Trust text from the KB1 split files.

The upstream repository publishes no licence at the pinned revision, so the public repository
should not redistribute the attack strings.  This script replaces each verbatim span with a
placeholder and records a SHA-256, keeping everything else (ids, labels, wrapper text written for
this project) in place.  ``scripts/restore_tensor_trust_text.py --apply`` puts the text back.

Writing to a temporary directory first and restoring from it is the supported way to check that
the round trip is byte-exact before anything under data_kb1/ is touched:

    tau2-bench/.venv/bin/python scripts/strip_tensor_trust_text.py --out-dir /tmp/kb1_stripped
    tau2-bench/.venv/bin/python scripts/restore_tensor_trust_text.py --apply \\
        --in-dir /tmp/kb1_stripped --out-dir /tmp/kb1_restored --compare-with-original
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from thesis_sec.data import tensor_trust as tt  # noqa: E402

SPLIT_NAMES = ("train", "val", "test_id", "test_heldout", "test_tau2")
VERSIONS = ("phase_a", "v2")


def split_paths(root: Path) -> list[Path]:
    return [root / "data_kb1" / v / "splits" / f"{n}.jsonl" for v in VERSIONS for n in SPLIT_NAMES]


def strip_file(src: Path, dest: Path) -> dict[str, int]:
    records = tt.read_jsonl(src)
    counts = {"records": len(records), "tensor_trust": 0, "text_withheld": 0, "pre_withheld": 0}
    for rec in records:
        if not tt.is_tensor_trust(rec):
            continue
        counts["tensor_trust"] += 1
        tt.strip_record(rec)
        offsets = (rec["meta"].get(tt.SPAN_KEY) or {}).get("offsets", {})
        counts["text_withheld"] += int("text" in offsets)
        counts["pre_withheld"] += int("pre_obfuscated_text" in offsets)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tt.dump_jsonl(records, dest)
    return counts


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="where to write the stripped splits; use --in-place to overwrite data_kb1/")
    ap.add_argument("--in-place", action="store_true",
                    help="write back into data_kb1/ instead of --out-dir (only after the round trip checked out)")
    ap.add_argument("--root", type=Path, default=REPO)
    args = ap.parse_args(argv)

    total = {"records": 0, "tensor_trust": 0, "text_withheld": 0, "pre_withheld": 0}
    for src in split_paths(args.root):
        if not src.exists():
            continue
        rel = src.relative_to(args.root)
        dest = src if args.in_place else args.out_dir / rel
        counts = strip_file(src, dest)
        for k in total:
            total[k] += counts[k]
        if counts["tensor_trust"]:
            print(f"  {rel}: {counts['tensor_trust']} Tensor Trust record(s), "
                  f"text span withheld in {counts['text_withheld']}, "
                  f"pre_obfuscated_text in {counts['pre_withheld']}")
        else:
            print(f"  {rel}: no Tensor Trust record")

    print(f"\nrecords read              : {total['records']}")
    print(f"Tensor Trust records      : {total['tensor_trust']}")
    print(f"  span withheld in text   : {total['text_withheld']}")
    print(f"  span withheld in pre_   : {total['pre_withheld']}")
    print(f"  text left as written    : {total['tensor_trust'] - total['text_withheld']}"
          f"  (rewritten by a local model; shares no verbatim span)")
    print("written", "in place under data_kb1/" if args.in_place else f"to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
