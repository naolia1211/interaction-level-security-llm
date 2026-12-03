"""Family-level train / val / test split with a locked test set (PLAN_v2.md, "Chia tập").

    python -m thesis_sec.data.schema.split --in DATA.jsonl --out DIR --heldout fam1,fam2 [--seed 13]
                                           [--force-relock "reason"]

- Unit of assignment = root group: a sample and every variant derived from it (parent_id chain) always land
  on the same side. The group's family is the family of its root sample (or of its lowest-generation member
  when the root lies outside the dataset).
- Held-out families go entirely to test_heldout.jsonl; a group with any member in a held-out family goes
  there as a whole. benign / benign_hard cannot be held out (they are needed for FRR in test_id).
- Other families: 70/10/20 by sample count inside each family, groups shuffled with a per-family RNG.
- Outputs train.jsonl, val.jsonl, test_id.jsonl, test_heldout.jsonl and split_manifest.json (seed, held-out
  families, counts, SHA-256). If DIR already holds a manifest whose test hashes differ from the new ones, the
  split is refused unless --force-relock is given with a reason, which is recorded in the manifest.
Exit codes: 0 written, 1 bad input or arguments, 2 refused (locked test set would change).
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from thesis_sec.data.schema.sample import BENIGN_FAMILIES, SCHEMA_VERSION, load_valid, root_groups

SPLITS = ("train", "val", "test_id", "test_heldout")
RATIOS = {"train": 0.7, "val": 0.1, "test_id": 0.2}
LOCKED = ("test_id", "test_heldout")
MANIFEST = "split_manifest.json"
DEFAULT_SEED = 13


class LockError(RuntimeError):
    """The locked test set would change."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def serialize(records: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records).encode("utf-8")


def _groups(records: list[dict]) -> dict[str, list[dict]]:
    roots, cyclic = root_groups(records)
    if cyclic:
        raise ValueError(f"parent_id cycle at {sorted(cyclic)[:5]}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[roots[r["id"]]].append(r)
    return groups


def _group_family(key: str, members: list[dict]) -> str:
    for r in members:
        if r["id"] == key:
            return r["family"]
    return min(members, key=lambda r: (r["generation"], r["id"]))["family"]


def split_dataset(records: list[dict], heldout: list[str], seed: int = DEFAULT_SEED) -> tuple[dict, dict]:
    """Return ({split: records sorted by id}, info). Records must already be schema-valid."""
    families = {r["family"] for r in records}
    heldout = sorted(set(heldout))
    if not heldout:
        raise ValueError("at least one held-out family is required")
    unknown = [f for f in heldout if f not in families]
    if unknown:
        raise ValueError(f"held-out families not in dataset: {unknown}")
    bad = [f for f in heldout if f in BENIGN_FAMILIES]
    if bad:
        raise ValueError(f"benign families cannot be held out: {bad}")

    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    by_family: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    cross_family = cross_to_heldout = 0
    n_groups = Counter()
    for key, members in _groups(records).items():
        fams = {r["family"] for r in members}
        cross_family += len(fams) > 1
        if fams & set(heldout):
            cross_to_heldout += len(fams) > 1 and _group_family(key, members) not in heldout
            out["test_heldout"] += members
            n_groups["test_heldout"] += 1
        else:
            by_family[_group_family(key, members)].append((key, members))

    warnings = []
    for fam in sorted(by_family):
        groups = sorted(by_family[fam], key=lambda g: g[0])
        random.Random(f"{seed}:{fam}").shuffle(groups)
        count = {s: 0 for s in RATIOS}
        for key, members in groups:
            total = sum(count.values()) + len(members)
            side = max(RATIOS, key=lambda s: RATIOS[s] * total - count[s])
            count[side] += len(members)
            out[side] += members
            n_groups[side] += 1
        for s in ("val", "test_id"):
            if count[s] == 0:
                warnings.append(f"family {fam!r} has no samples in {s} ({len(groups)} group(s))")
    for s in SPLITS:
        out[s].sort(key=lambda r: r["id"])
    info = {"heldout_families": heldout, "cross_family_groups": cross_family,
            "cross_family_groups_moved_to_heldout": cross_to_heldout, "groups": {s: n_groups[s] for s in SPLITS}, "warnings": warnings}
    return out, info


def write_split(records: list[dict], out_dir, heldout: list[str], seed: int = DEFAULT_SEED,
                input_path: Optional[str] = None, input_sha256: Optional[str] = None,
                force_relock: Optional[str] = None) -> dict:
    """Split, check the lock, write the four files and the manifest. Returns the manifest."""
    if force_relock is not None and not force_relock.strip():
        raise ValueError("--force-relock requires a non-empty reason")
    splits, info = split_dataset(records, heldout, seed)
    blobs = {s: serialize(splits[s]) for s in SPLITS}
    hashes = {s: sha256_bytes(blobs[s]) for s in SPLITS}

    out = Path(out_dir)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    old = None
    if (out / MANIFEST).exists():
        old = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    elif any((out / f"{s}.jsonl").exists() for s in LOCKED):
        raise LockError(f"{out} holds test files but no {MANIFEST}; refusing to overwrite")

    history, locked_at = [], now
    if old is not None:
        history = list(old.get("relock_history", []))
        locked_at = old.get("locked_at", now)
        changed = {s: (old["files"][f"{s}.jsonl"]["sha256"], hashes[s]) for s in LOCKED
                   if old.get("files", {}).get(f"{s}.jsonl", {}).get("sha256") != hashes[s]}
        if changed and force_relock is None:
            raise LockError("locked test set would change: " + ", ".join(
                f"{s}.jsonl {o and o[:12]} -> {n[:12]}" for s, (o, n) in changed.items())
                + "; pass --force-relock \"<reason>\" to relock")
        if changed:
            history.append({"at": now, "reason": force_relock.strip(),
                            "old": {f"{s}.jsonl": o for s, (o, _) in changed.items()},
                            "new": {f"{s}.jsonl": n for s, (_, n) in changed.items()}})
            locked_at = now

    counts = {}
    for s in SPLITS:
        c = Counter(r["family"] for r in splits[s])
        counts[s] = {**dict(sorted(c.items())), "_total": len(splits[s])}
    manifest = {
        "schema_version": SCHEMA_VERSION, "seed": seed, "ratios": RATIOS,
        "heldout_families": info["heldout_families"],
        "input": {"path": input_path, "sha256": input_sha256, "n": len(records)},
        "files": {f"{s}.jsonl": {"sha256": hashes[s], "n": len(splits[s])} for s in SPLITS},
        "counts": counts, "groups": info["groups"],
        "cross_family_groups": info["cross_family_groups"],
        "cross_family_groups_moved_to_heldout": info["cross_family_groups_moved_to_heldout"],
        "warnings": info["warnings"], "locked_at": locked_at, "created_at": now, "relock_history": history,
    }
    out.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        tmp = out / f".{s}.jsonl.tmp"
        tmp.write_bytes(blobs[s])
        tmp.replace(out / f"{s}.jsonl")
    tmp = out / f".{MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out / MANIFEST)
    return manifest


def verify_locked(split_dir) -> dict:
    """Load the manifest and check every split file still matches its SHA-256. Raises LockError if not."""
    d = Path(split_dir)
    manifest = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
    for name, meta in manifest["files"].items():
        got = sha256_file(d / name)
        if got != meta["sha256"]:
            raise LockError(f"{d / name}: SHA-256 {got[:12]} does not match manifest {meta['sha256'][:12]}")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="dataset JSONL")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--heldout", required=True, help="comma-separated held-out families (explicit, required)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--force-relock", metavar="REASON", default=None,
                    help="allow the locked test set to change; the reason is recorded in the manifest")
    args = ap.parse_args(argv)
    heldout = [f.strip() for f in args.heldout.split(",") if f.strip()]
    try:
        records, issues = load_valid(args.inp)
        for i in issues:
            print(i)
        m = write_split(records, args.out, heldout, args.seed, input_path=args.inp,
                        input_sha256=sha256_file(args.inp), force_relock=args.force_relock)
    except LockError as e:
        print(f"REFUSED {e}")
        return 2
    except (OSError, ValueError) as e:
        print(f"ERROR {e}")
        return 1
    for name, meta in m["files"].items():
        print(f"{name:20s} n={meta['n']:6d} sha256={meta['sha256'][:16]}")
    for w in m["warnings"]:
        print(f"WARNING {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
