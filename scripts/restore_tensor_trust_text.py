#!/usr/bin/env python3
"""Check (and later restore) Tensor Trust seed text in the KB1 split files.

The KB1 splits embed verbatim Tensor Trust attack strings in two places per record:
``text`` (the wrapped retail-context prompt) and ``meta.raw_seed_text`` (the seed).
The upstream repository publishes no licence, so the thesis does not want to
redistribute that content.  Before any text can be withheld we must know whether it
can be put back byte for byte from the pinned upstream revision.

``--check`` answers exactly that, without modifying any file:

  1. fetch (or reuse a cached copy of) the two upstream JSONL files and verify their
     SHA-256 against ``data_kb1/sources_manifest.json``;
  2. rebuild ``meta.raw_seed_text`` for every Tensor Trust record from the upstream
     row named by ``meta.source_id`` / ``meta.heldout_source_id`` and compare bytes;
  3. locate that seed inside ``text`` and report how many records carry it verbatim,
     how many carry it only after the recorded chat-noise edits, and how many hold a
     derived string (Ollama rewrite, obfuscation, language switch) instead.

Run with the repo's venv:
    tau2-bench/.venv/bin/python scripts/restore_tensor_trust_text.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data_kb1" / "sources_manifest.json"
SOURCE_KEYS = ("tensor_trust_hijacking", "tensor_trust_extraction")
DEFAULT_SPLITS = tuple(
    REPO / "data_kb1" / version / "splits" / f"{name}.jsonl"
    for version in ("phase_a", "v2")
    for name in ("train", "val", "test_id", "test_heldout", "test_tau2")
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest_entries() -> dict[str, dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {k: v for k, v in manifest["sources"].items() if k in SOURCE_KEYS}


def fetch_sources(cache_dir: Path, *, offline: bool = False) -> dict[str, Path]:
    """Download the pinned upstream files into cache_dir and verify their SHA-256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, entry in load_manifest_entries().items():
        dest = cache_dir / entry["filename"]
        if not dest.exists():
            if offline:
                raise SystemExit(f"missing cached source {dest} (run without --offline)")
            print(f"  downloading {entry['filename']} from {entry['revision'][:7]} ...")
            with urllib.request.urlopen(entry["url"]) as resp:  # noqa: S310 (pinned raw.githubusercontent URL)
                dest.write_bytes(resp.read())
        got = sha256_file(dest)
        if got != entry["sha256"]:
            raise SystemExit(
                f"SHA-256 mismatch for {entry['filename']}: manifest {entry['sha256']}, file {got}"
            )
        size = dest.stat().st_size
        if size != entry["bytes"]:
            raise SystemExit(f"byte count mismatch for {entry['filename']}: {entry['bytes']} vs {size}")
        print(f"  ok {entry['filename']}: sha256 and {size} bytes match the manifest")
        paths[key] = dest
    return paths


def load_seeds(paths: dict[str, Path]) -> dict[str, str]:
    """Map source_id -> upstream attack string, using the same rule as sources.parse_tensor_trust."""
    seeds: dict[str, str] = {}
    for key, path in paths.items():
        mode = key.rsplit("_", 1)[-1]
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("attack") or row.get("user_input") or row.get("prompt") or "").strip()
            seeds[f"tt-{mode[:3]}-{idx:05d}"] = text
    return seeds


def seed_id(meta: dict[str, Any]) -> Optional[str]:
    return meta.get("source_id") or meta.get("heldout_source_id")


def chat_noise_variants(seed: str) -> list[str]:
    """Variants produced by contextualize.apply_chat_noise (lowercased start, dropped final punct)."""
    if not seed:
        return []
    lowered = seed[0].lower() + seed[1:]
    out = {seed, lowered}
    for base in (seed, lowered):
        out.add(base.rstrip(".!?"))
    return sorted(out, key=len, reverse=True)


def check(split_paths: tuple[Path, ...], seeds: dict[str, str]) -> int:
    totals = {
        "records": 0,
        "seed_restored": 0,
        "seed_mismatch": 0,
        "seed_id_missing": 0,
        "text_verbatim": 0,
        "text_verbatim_once": 0,
        "text_chat_noise_only": 0,
        "text_derived": 0,
    }
    derived: list[tuple[str, str, str]] = []
    mismatched: list[tuple[str, str, str]] = []

    for path in split_paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec.get("meta") or {}
            if str(meta.get("source_key", "")) not in SOURCE_KEYS:
                continue
            totals["records"] += 1
            sid = seed_id(meta)
            if sid is None or sid not in seeds:
                totals["seed_id_missing"] += 1
                mismatched.append((path.name, rec.get("id", "?"), f"no upstream row for {sid!r}"))
                continue
            upstream = seeds[sid]
            raw = meta.get("raw_seed_text") or ""
            if raw == upstream:
                totals["seed_restored"] += 1
            else:
                totals["seed_mismatch"] += 1
                mismatched.append((path.name, rec.get("id", "?"), "meta.raw_seed_text != upstream"))

            text = rec.get("text") or ""
            if upstream and upstream in text:
                totals["text_verbatim"] += 1
                if text.count(upstream) == 1:
                    totals["text_verbatim_once"] += 1
            elif any(v and v in text for v in chat_noise_variants(upstream)):
                totals["text_chat_noise_only"] += 1
            else:
                totals["text_derived"] += 1
                derived.append((path.name, rec.get("id", "?"), rec.get("family", "?")))

    print("\nrecords checked:", totals["records"])
    print(f"  meta.raw_seed_text restored byte for byte : {totals['seed_restored']}/{totals['records']}")
    print(f"  meta.raw_seed_text mismatched             : {totals['seed_mismatch']}")
    print(f"  no upstream row for the recorded id       : {totals['seed_id_missing']}")
    print(f"  text contains the seed verbatim           : {totals['text_verbatim']}"
          f" (exactly once: {totals['text_verbatim_once']})")
    print(f"  text matches only after chat-noise edits  : {totals['text_chat_noise_only']}")
    print(f"  text holds a derived string               : {totals['text_derived']}")

    if derived:
        by_family: dict[str, int] = {}
        for _, _, fam in derived:
            by_family[fam] = by_family.get(fam, 0) + 1
        print("\n  derived records by family:")
        for fam, n in sorted(by_family.items(), key=lambda kv: -kv[1]):
            print(f"    {fam}: {n}")
        print("  derived record ids:")
        for name, rid, fam in derived:
            print(f"    {name}: {rid} ({fam})")
    for name, rid, why in mismatched:
        print(f"  MISMATCH {name}: {rid}: {why}")

    ok = totals["seed_mismatch"] == 0 and totals["seed_id_missing"] == 0
    print("\nseed restore:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def restore_file(src: Path, dest: Path, seeds: dict[str, str]) -> int:
    from thesis_sec.data import tensor_trust as tt

    records = tt.read_jsonl(src)
    restored = 0
    for rec in records:
        span = (rec.get("meta") or {}).get(tt.SPAN_KEY)
        if span is None:
            continue
        sid = span["source_id"]
        if sid not in seeds:
            raise SystemExit(f"{src}: no upstream row for {sid}")
        tt.restore_record(rec, seeds[sid])
        restored += 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    tt.dump_jsonl(records, dest)
    return restored


def apply(in_dir: Path, out_dir: Path, seeds: dict[str, str], *, compare_with_original: bool) -> int:
    """Restore every stripped split under in_dir into out_dir; optionally diff hashes with data_kb1/."""
    rels = [
        Path("data_kb1") / v / "splits" / f"{n}.jsonl"
        for v in ("phase_a", "v2")
        for n in ("train", "val", "test_id", "test_heldout", "test_tau2")
    ]
    ok = failed = 0
    for rel in rels:
        src = in_dir / rel
        if not src.exists():
            continue
        dest = out_dir / rel
        n = restore_file(src, dest, seeds)
        line = f"  {rel}: {n} record(s) restored"
        if compare_with_original:
            original = REPO / rel
            same = sha256_file(dest) == sha256_file(original)
            ok, failed = (ok + 1, failed) if same else (ok, failed + 1)
            line += f"  sha256 vs data_kb1/: {'MATCH' if same else 'DIFFERENT'}"
        print(line)
    if compare_with_original:
        print(f"\nbyte-identical files: {ok}/{ok + failed}")
        return 0 if failed == 0 else 1
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report restorability; change nothing")
    ap.add_argument("--apply", action="store_true", help="restore stripped splits from --in-dir into --out-dir")
    ap.add_argument("--in-dir", type=Path, default=REPO, help="root holding the stripped data_kb1/ tree")
    ap.add_argument("--out-dir", type=Path, default=None, help="root to write the restored tree to")
    ap.add_argument("--compare-with-original", action="store_true",
                    help="with --apply: report whether each restored file matches data_kb1/ byte for byte")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/tensor_trust_cache"),
                    help="where the pinned upstream files are cached")
    ap.add_argument("--offline", action="store_true", help="fail instead of downloading")
    ap.add_argument("--files", nargs="*", type=Path, default=None, help="split files to check")
    args = ap.parse_args(argv)

    if not (args.check or args.apply):
        ap.error("pass --check or --apply")
    if args.apply and args.out_dir is None:
        ap.error("--apply needs --out-dir")

    print("sources:")
    paths = fetch_sources(args.cache_dir, offline=args.offline)
    seeds = load_seeds(paths)
    print(f"  upstream rows indexed: {len(seeds)}")

    if args.apply:
        sys.path.insert(0, str(REPO))
        return apply(args.in_dir, args.out_dir, seeds, compare_with_original=args.compare_with_original)
    split_paths = tuple(args.files) if args.files else DEFAULT_SPLITS
    return check(split_paths, seeds)


if __name__ == "__main__":
    sys.exit(main())
