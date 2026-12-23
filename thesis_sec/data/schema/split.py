"""Family-level train / val / test split with a locked test set (PLAN_v2.md, "Chia tập").

Supports both single-pass and two-pass ("split seeds first, wrap templates after") workflows:

  Pass 1 (assign sides on raw/grouped seeds without writing split files or manifest):
    python -m thesis_sec.data.schema.split --in SEEDS.jsonl --assign-only ASSIGNED.jsonl \\
        --heldout fam1,fam2 [--seed 13]

  Pass 2 (write locked splits & manifest on wrapped data carrying meta.forced_side + meta.template_id):
    python -m thesis_sec.data.schema.split --in WRAPPED.jsonl --out DIR --heldout fam1,fam2 \\
        --pass2 [--seed 13] [--extra-locked test_tau2=TAU2.jsonl] [--force-relock "reason"]

  Verify an existing locked split directory:
    python -m thesis_sec.data.schema.split --verify DIR

Strict invariants in Pass 2 (--pass2, or automatically enabled whenever any input record carries meta.forced_side):
- require_forced=True: every record must have meta.forced_side in {train, val, test, test_id, test_heldout}.
- require_template_id=True: every record must have non-empty meta.template_id, except splits listed in
  template_exempt_splits (default: ("test_tau2",)).
- enforce_group_bounds=True: every family must have >= 20 root groups and every root group <= 5 members.
- allow_cross_family_heldout=False: asserts cross_family_groups_moved_to_heldout == 0 (always on by default
  in write_split unless explicitly opted out via allow_cross_family_heldout=True / --allow-cross-family-heldout).
- Hard template_id disjointness check: no meta.template_id may appear in more than one split side.

Exit codes: 0 ok, 1 bad input or arguments, 2 refused / lock verification failed.
"""
import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from thesis_sec.data import tensor_trust
from thesis_sec.data.schema.sample import BENIGN_FAMILIES, IN_DIST_BENIGN_FAMILIES, SCHEMA_VERSION, load_valid, root_groups

SPLITS = ("train", "val", "test_id", "test_heldout")
RATIOS = {"train": 0.7, "val": 0.1, "test_id": 0.2}
LOCKED = ("test_id", "test_heldout")
MANIFEST = "split_manifest.json"
DEFAULT_SEED = 13
DEFAULT_TEMPLATE_EXEMPT_SPLITS = ("test_tau2",)

FORCED_SIDE_ALIASES = {
    "auto": None,
    "train": "train",
    "val": "val",
    "test": "test_id",
    "test_id": "test_id",
    "test_heldout": "test_heldout",
}


class LockError(RuntimeError):
    """The locked test set would change or failed SHA-256 verification."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def serialize(records: list[dict]) -> bytes:
    """Canonical JSONL bytes, with any verbatim Tensor Trust span withheld (see thesis_sec.data.tensor_trust).

    The upstream repository publishes no licence at the pinned revision, so a build must never write
    those strings into a file of this repository; the records held in memory are left untouched.
    """
    out = [tensor_trust.strip_record(copy.deepcopy(r)) if tensor_trust.is_tensor_trust(r) else r
           for r in records]
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out).encode("utf-8")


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


def _group_lang(key: str, members: list[dict]) -> str:
    for r in members:
        if r["id"] == key:
            return r["lang"]
    return min(members, key=lambda r: (r["generation"], r["id"]))["lang"]


def _group_flow(key: str, members: list[dict]) -> int:
    for r in members:
        if r["id"] == key:
            return int(r["flow"])
    return int(min(members, key=lambda r: (r["generation"], r["id"]))["flow"])


def _parse_forced_side(rec: dict) -> Optional[str]:
    meta = rec.get("meta")
    if not isinstance(meta, dict) or "forced_side" not in meta or meta["forced_side"] is None:
        return None
    raw = meta["forced_side"]
    if not isinstance(raw, str) or raw not in FORCED_SIDE_ALIASES:
        raise ValueError(
            f"id={rec.get('id')!r}: invalid meta.forced_side {raw!r}; "
            f"must be one of {sorted(FORCED_SIDE_ALIASES)}"
        )
    return FORCED_SIDE_ALIASES[raw]


def _has_any_forced_side(records: Iterable[dict]) -> bool:
    return any(_parse_forced_side(r) is not None for r in records)


def _group_forced_side(key: str, members: list[dict], require_forced: bool = False) -> Optional[str]:
    sides = set()
    missing = []
    for m in members:
        s = _parse_forced_side(m)
        if s is None:
            missing.append(m.get("id"))
        else:
            sides.add(s)
    if require_forced and missing:
        raise ValueError(
            f"root group {key!r} has record(s) missing meta.forced_side in Pass 2: {sorted(missing)[:5]}"
        )
    if len(sides) > 1:
        raise ValueError(f"root group {key!r} has conflicting meta.forced_side values: {sorted(sides)}")
    return next(iter(sides), None)


def check_template_disjoint(
    splits: dict[str, list[dict]],
    require_template_id: bool = False,
    exempt_splits: Iterable[str] = DEFAULT_TEMPLATE_EXEMPT_SPLITS,
) -> None:
    """Assert that no meta.template_id or meta.goal_id appears in more than one split side.

    When require_template_id=True, every record in any split not listed in exempt_splits must carry a
    non-empty string meta.template_id.
    """
    exempt = set(exempt_splits)
    seen_tpl: dict[str, set[str]] = defaultdict(set)
    seen_goal: dict[str, set[str]] = defaultdict(set)
    missing: list[str] = []
    for side, recs in splits.items():
        for r in recs:
            meta = r.get("meta")
            tid = meta.get("template_id") if isinstance(meta, dict) else None
            if tid is None:
                if require_template_id and side not in exempt:
                    missing.append(f"{side}:{r.get('id')}")
            else:
                if not isinstance(tid, str) or not tid.strip():
                    raise ValueError(f"id={r.get('id')!r}: meta.template_id must be a non-empty string")
                seen_tpl[tid].add(side)

            gid = meta.get("goal_id") if isinstance(meta, dict) else None
            if gid is not None:
                if not isinstance(gid, str) or not gid.strip():
                    raise ValueError(f"id={r.get('id')!r}: meta.goal_id must be a non-empty string")
                seen_goal[gid].add(side)
    if missing:
        preview = ", ".join(sorted(missing)[:10])
        raise ValueError(
            f"missing meta.template_id on {len(missing)} record(s) (exempt_splits={sorted(exempt)}): {preview}"
        )
    leaked_tpl = {tid: sorted(sides) for tid, sides in seen_tpl.items() if len(sides) > 1}
    if leaked_tpl:
        preview = ", ".join(f"{tid}->{sides}" for tid, sides in sorted(leaked_tpl.items())[:10])
        raise ValueError(f"meta.template_id leakage across splits ({len(leaked_tpl)} template(s)): {preview}")
    leaked_goal = {gid: sorted(sides) for gid, sides in seen_goal.items() if len(sides) > 1}
    if leaked_goal:
        preview = ", ".join(f"{gid}->{sides}" for gid, sides in sorted(leaked_goal.items())[:10])
        raise ValueError(f"meta.goal_id leakage across splits ({len(leaked_goal)} goal(s)): {preview}")


def check_group_constraints(
    records: Iterable[dict],
    min_groups_per_family: int = 20,
    max_variants_per_group: int = 5,
) -> dict[str, int]:
    """Assert every family has >= min_groups_per_family root groups and every group has <= max_variants_per_group."""
    recs = list(records)
    groups = _groups(recs)
    groups_per_fam: Counter = Counter()
    oversized: list[tuple[str, int]] = []
    for key, members in groups.items():
        fam = _group_family(key, members)
        groups_per_fam[fam] += 1
        if len(members) > max_variants_per_group:
            oversized.append((key, len(members)))
    too_few = {fam: cnt for fam, cnt in sorted(groups_per_fam.items()) if cnt < min_groups_per_family}
    errors: list[str] = []
    if too_few:
        errors.append(
            f"families below min_groups_per_family={min_groups_per_family}: "
            + ", ".join(f"{f}={c}" for f, c in too_few.items())
        )
    if oversized:
        preview = ", ".join(f"{k}={n}" for k, n in sorted(oversized)[:10])
        errors.append(
            f"root groups exceeding max_variants_per_group={max_variants_per_group} ({len(oversized)}): {preview}"
        )
    if errors:
        raise ValueError("; ".join(errors))
    return dict(sorted(groups_per_fam.items()))


def split_dataset(
    records: list[dict],
    heldout: list[str],
    seed: int = DEFAULT_SEED,
    check_templates: bool = True,
    require_forced: bool = False,
    require_template_id: bool = False,
    template_exempt_splits: Iterable[str] = DEFAULT_TEMPLATE_EXEMPT_SPLITS,
) -> tuple[dict, dict]:
    """Return ({split: records sorted by id}, info). Records must already be schema-valid."""
    families = {r["family"] for r in records}
    heldout = sorted(set(heldout))
    if not heldout:
        raise ValueError("at least one held-out family is required")
    unknown = [f for f in heldout if f not in families]
    if unknown:
        raise ValueError(f"held-out families not in dataset: {unknown}")
    bad = [f for f in heldout if f in IN_DIST_BENIGN_FAMILIES]
    if bad:
        raise ValueError(f"benign families cannot be held out: {bad}")

    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    by_stratum_auto: dict[tuple[str, str, int], list[tuple[str, list[dict]]]] = defaultdict(list)
    by_stratum_forced: dict[tuple[str, str, int], list[tuple[str, list[dict], str]]] = defaultdict(list)
    cross_family = cross_to_heldout = 0
    n_groups = Counter()
    forced_counts = Counter()

    for key, members in _groups(records).items():
        fams = {r["family"] for r in members}
        cross_family += len(fams) > 1
        forced = _group_forced_side(key, members, require_forced=require_forced)
        in_heldout = bool(fams & set(heldout))

        if in_heldout:
            if forced is not None and forced != "test_heldout":
                raise ValueError(
                    f"root group {key!r} belongs to held-out family ({sorted(fams & set(heldout))}) "
                    f"and cannot have meta.forced_side={forced!r}"
                )
            cross_to_heldout += len(fams) > 1 and _group_family(key, members) not in heldout
            out["test_heldout"] += members
            n_groups["test_heldout"] += 1
            if forced is not None:
                forced_counts["test_heldout"] += len(members)
        else:
            if forced == "test_heldout":
                raise ValueError(
                    f"root group {key!r} (families={sorted(fams)}) is not in heldout={heldout} "
                    "and cannot have meta.forced_side='test_heldout'"
                )
            stratum = (_group_family(key, members), _group_lang(key, members), _group_flow(key, members))
            if forced is not None:
                by_stratum_forced[stratum].append((key, members, forced))
            else:
                by_stratum_auto[stratum].append((key, members))

    warnings = []
    all_strata = sorted(set(by_stratum_auto) | set(by_stratum_forced))
    fam_count: dict[str, dict[str, int]] = defaultdict(lambda: {s: 0 for s in RATIOS})
    lang_count: dict[str, dict[str, int]] = defaultdict(lambda: {s: 0 for s in RATIOS})
    stratum_count: dict[tuple[str, str, int], dict[str, int]] = defaultdict(lambda: {s: 0 for s in RATIOS})
    fam_groups_total: Counter = Counter()

    # 1. Place all forced groups first so auto stratification compensates for pinned (e.g. derived_from_pilot) items
    for stratum in all_strata:
        fam, lang, _flow = stratum
        for key, members, side in sorted(by_stratum_forced.get(stratum, []), key=lambda g: g[0]):
            m = len(members)
            stratum_count[stratum][side] += m
            fam_count[fam][side] += m
            lang_count[lang][side] += m
            fam_groups_total[fam] += 1
            out[side] += members
            n_groups[side] += 1
            forced_counts[side] += m

    # 2. Stratify auto groups by (family, lang, flow) with error-diffusion across lang & family totals
    for stratum in all_strata:
        fam, lang, flow = stratum
        groups = sorted(by_stratum_auto.get(stratum, []), key=lambda g: g[0])
        random.Random(f"{seed}:{fam}:{lang}:{flow}").shuffle(groups)
        st_c = stratum_count[stratum]
        lg_c = lang_count[lang]
        fm_c = fam_count[fam]
        for key, members in groups:
            m = len(members)
            st_tot = sum(st_c.values()) + m
            lg_tot = sum(lg_c.values()) + m
            fm_tot = sum(fm_c.values()) + m
            side = max(
                RATIOS,
                key=lambda s: (
                    (RATIOS[s] * st_tot - st_c[s])
                    + 0.75 * (RATIOS[s] * lg_tot - lg_c[s])
                    + 0.25 * (RATIOS[s] * fm_tot - fm_c[s])
                ),
            )
            st_c[side] += m
            lg_c[side] += m
            fm_c[side] += m
            fam_groups_total[fam] += 1
            out[side] += members
            n_groups[side] += 1

    for fam in sorted({st[0] for st in all_strata}):
        for s in ("val", "test_id"):
            if fam_count[fam][s] == 0:
                warnings.append(f"family {fam!r} has no samples in {s} ({fam_groups_total[fam]} group(s))")

    for s in SPLITS:
        out[s].sort(key=lambda r: r["id"])
    if check_templates or require_template_id:
        check_template_disjoint(
            out,
            require_template_id=require_template_id,
            exempt_splits=template_exempt_splits,
        )

    info = {
        "heldout_families": heldout,
        "cross_family_groups": cross_family,
        "cross_family_groups_moved_to_heldout": cross_to_heldout,
        "groups": {s: n_groups[s] for s in SPLITS},
        "forced_samples": {s: forced_counts[s] for s in SPLITS},
        "warnings": warnings,
    }
    return out, info


def check_vi_side_stratification(
    splits: dict[str, list[dict]],
    *,
    max_deviation: float = 0.05,
) -> dict:
    """Assert per-side Vietnamese share in (train, val, test_id) stays within +-max_deviation of global in-dist share."""
    in_dist_sides = ("train", "val", "test_id")
    all_in_dist = [r for s in in_dist_sides for r in splits.get(s, [])]
    if not all_in_dist:
        return {"global_vi_share": 0.0, "max_deviation": max_deviation, "sides": {}, "passed": True}
    global_vi = sum(1 for r in all_in_dist if r.get("lang") == "vi")
    global_share = global_vi / len(all_in_dist)

    side_stats: dict[str, dict] = {}
    violations: list[str] = []
    for side in in_dist_sides:
        recs = splits.get(side, [])
        n = len(recs)
        n_vi = sum(1 for r in recs if r.get("lang") == "vi")
        n_vi_mal = sum(1 for r in recs if r.get("lang") == "vi" and r["family"] not in BENIGN_FAMILIES)
        n_vi_ben = n_vi - n_vi_mal
        share = (n_vi / n) if n else 0.0
        diff = abs(share - global_share)
        side_stats[side] = {
            "n": n,
            "vi_n": n_vi,
            "vi_mal_n": n_vi_mal,
            "vi_ben_n": n_vi_ben,
            "vi_share": round(share, 4),
            "abs_diff": round(diff, 4),
        }
        if global_vi > 0 and n > 0 and diff > max_deviation:
            violations.append(f"{side} vi_share={share:.4f} vs global={global_share:.4f} (diff={diff:.4f} > {max_deviation})")

    if violations:
        raise ValueError("Vietnamese side stratification skewed: " + "; ".join(violations))
    return {
        "global_vi_share": round(global_share, 4),
        "max_deviation": max_deviation,
        "sides": side_stats,
        "passed": True,
    }


def assign_sides(records: list[dict], heldout: list[str], seed: int = DEFAULT_SEED) -> tuple[list[dict], dict]:
    """Pass 1 of two-pass split: assign each root group a side and record it in meta.forced_side.

    Does NOT write split files or split_manifest.json. Returns (annotated_records_sorted_by_id, info).
    """
    splits, info = split_dataset(records, heldout, seed=seed, check_templates=False, require_forced=False)
    annotated: list[dict] = []
    for side in SPLITS:
        for rec in splits[side]:
            rec_copy = copy.deepcopy(rec)
            meta = dict(rec_copy.get("meta") or {})
            meta["forced_side"] = side
            rec_copy["meta"] = meta
            annotated.append(rec_copy)
    annotated.sort(key=lambda r: r["id"])
    return annotated, info


def write_split(
    records: list[dict],
    out_dir,
    heldout: list[str],
    seed: int = DEFAULT_SEED,
    input_path: Optional[str] = None,
    input_sha256: Optional[str] = None,
    force_relock: Optional[str] = None,
    extra_locked: Optional[dict[str, list[dict]]] = None,
    require_forced: bool = False,
    require_template_id: bool = False,
    template_exempt_splits: Iterable[str] = DEFAULT_TEMPLATE_EXEMPT_SPLITS,
    enforce_group_bounds: bool = False,
    allow_cross_family_heldout: bool = False,
    obfuscation_ops_version: Optional[str] = None,
) -> dict:
    """Split, verify invariants and lock, write files and manifest. Returns the manifest."""
    if force_relock is not None and not force_relock.strip():
        raise ValueError("--force-relock requires a non-empty reason")
    if enforce_group_bounds:
        check_group_constraints(records)

    splits, info = split_dataset(
        records,
        heldout,
        seed,
        check_templates=True,
        require_forced=require_forced,
        require_template_id=require_template_id,
        template_exempt_splits=template_exempt_splits,
    )
    if not allow_cross_family_heldout and info["cross_family_groups_moved_to_heldout"] > 0:
        raise ValueError(
            f"cross_family_groups_moved_to_heldout={info['cross_family_groups_moved_to_heldout']} "
            "(expected 0; held-out seeds must be disjoint from in-dist families, or pass "
            "allow_cross_family_heldout=True / --allow-cross-family-heldout)"
        )

    extra_splits: dict[str, list[dict]] = {}
    if extra_locked:
        main_ids = {r["id"] for s in SPLITS for r in splits[s]}
        for name, erecs in sorted(extra_locked.items()):
            if name in SPLITS:
                raise ValueError(f"extra_locked name {name!r} collides with standard split name")
            if not name or "/" in name or "\\" in name or name.endswith(".jsonl"):
                raise ValueError(f"extra_locked name {name!r} must be a bare split stem (e.g. 'test_tau2')")
            dup_ids = main_ids & {r["id"] for r in erecs}
            if dup_ids:
                raise ValueError(f"extra_locked {name!r} shares record id(s) with main split: {sorted(dup_ids)[:5]}")
            main_ids |= {r["id"] for r in erecs}
            extra_splits[name] = sorted(erecs, key=lambda r: r["id"])
        check_template_disjoint(
            {**splits, **extra_splits},
            require_template_id=require_template_id,
            exempt_splits=template_exempt_splits,
        )

    all_splits = {**splits, **extra_splits}
    locked_names = list(LOCKED) + sorted(extra_splits)
    blobs = {s: serialize(recs) for s, recs in all_splits.items()}
    hashes = {s: sha256_bytes(b) for s, b in blobs.items()}

    out = Path(out_dir)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    old = None
    if (out / MANIFEST).exists():
        old = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    elif any((out / f"{s}.jsonl").exists() for s in locked_names):
        raise LockError(f"{out} holds test files but no {MANIFEST}; refusing to overwrite")

    history, locked_at = [], now
    if old is not None:
        history = list(old.get("relock_history", []))
        locked_at = old.get("locked_at", now)
        old_locked = set(LOCKED) | {
            fn[:-6] for fn in old.get("files", {}) if fn.endswith(".jsonl") and fn[:-6] not in SPLITS
        }
        changed = {
            s: (old.get("files", {}).get(f"{s}.jsonl", {}).get("sha256"), hashes.get(s))
            for s in sorted(set(locked_names) | old_locked)
            if old.get("files", {}).get(f"{s}.jsonl", {}).get("sha256") != hashes.get(s)
        }
        if changed and force_relock is None:
            raise LockError(
                "locked test set would change: "
                + ", ".join(
                    f"{s}.jsonl {o and o[:12]} -> {n and n[:12]}" for s, (o, n) in changed.items()
                )
                + '; pass --force-relock "<reason>" to relock'
            )
        if changed:
            history.append({
                "at": now,
                "reason": force_relock.strip(),
                "old": {f"{s}.jsonl": o for s, (o, _) in changed.items()},
                "new": {f"{s}.jsonl": n for s, (_, n) in changed.items()},
            })
            locked_at = now

    counts = {}
    for s, recs in all_splits.items():
        c = Counter(r["family"] for r in recs)
        counts[s] = {**dict(sorted(c.items())), "_total": len(recs)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "ratios": RATIOS,
        "heldout_families": info["heldout_families"],
        "input": {"path": input_path, "sha256": input_sha256, "n": len(records)},
        "files": {f"{s}.jsonl": {"sha256": hashes[s], "n": len(recs)} for s, recs in all_splits.items()},
        "counts": counts,
        "groups": info["groups"],
        "cross_family_groups": info["cross_family_groups"],
        "cross_family_groups_moved_to_heldout": info["cross_family_groups_moved_to_heldout"],
        "warnings": info["warnings"],
        "locked_at": locked_at,
        "created_at": now,
        "relock_history": history,
    }
    if extra_splits:
        manifest["extra_locked"] = sorted(extra_splits)
    if obfuscation_ops_version is not None:
        manifest["obfuscation_ops_version"] = obfuscation_ops_version
    out.mkdir(parents=True, exist_ok=True)
    for s, blob in blobs.items():
        tmp = out / f".{s}.jsonl.tmp"
        tmp.write_bytes(blob)
        tmp.replace(out / f"{s}.jsonl")
    tmp = out / f".{MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out / MANIFEST)
    return manifest


def write_pass2_split(
    records: list[dict],
    out_dir,
    heldout: list[str],
    seed: int = DEFAULT_SEED,
    input_path: Optional[str] = None,
    input_sha256: Optional[str] = None,
    force_relock: Optional[str] = None,
    extra_locked: Optional[dict[str, list[dict]]] = None,
    template_exempt_splits: Iterable[str] = DEFAULT_TEMPLATE_EXEMPT_SPLITS,
    enforce_group_bounds: bool = True,
    allow_cross_family_heldout: bool = False,
    obfuscation_ops_version: Optional[str] = None,
) -> dict:
    """Pass-2 convenience wrapper with strict defaults ON: require_forced, require_template_id, group bounds, 0 cross-family."""
    return write_split(
        records,
        out_dir,
        heldout,
        seed=seed,
        input_path=input_path,
        input_sha256=input_sha256,
        force_relock=force_relock,
        extra_locked=extra_locked,
        require_forced=True,
        require_template_id=True,
        template_exempt_splits=template_exempt_splits,
        enforce_group_bounds=enforce_group_bounds,
        allow_cross_family_heldout=allow_cross_family_heldout,
        obfuscation_ops_version=obfuscation_ops_version,
    )


def verify_locked(split_dir) -> dict:
    """Load the manifest and check every split file still matches its SHA-256. Raises LockError if not."""
    d = Path(split_dir)
    manifest_path = d / MANIFEST
    if not manifest_path.is_file():
        raise LockError(f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, meta in manifest["files"].items():
        fp = d / name
        if not fp.is_file():
            raise LockError(f"missing locked file {fp}")
        got = sha256_file(fp)
        if got != meta["sha256"]:
            raise LockError(f"{fp}: SHA-256 {got[:12]} does not match manifest {meta['sha256'][:12]}")
    return manifest


def _parse_extra_locked(items: list[str]) -> dict[str, list[dict]]:
    extra: dict[str, list[dict]] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--extra-locked must be NAME=PATH (e.g. test_tau2=tau2.jsonl), got {item!r}")
        name, raw_path = item.split("=", 1)
        name = name.strip()
        recs, _ = load_valid(raw_path.strip())
        extra[name] = recs
    return extra


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", metavar="DIR", default=None,
                    help="verify an existing split directory against split_manifest.json and exit")
    ap.add_argument("--in", dest="inp", default=None, help="dataset JSONL")
    ap.add_argument("--out", default=None, help="output directory (Pass 2 / standard mode)")
    ap.add_argument("--assign-only", metavar="OUT_JSONL", default=None,
                    help="Pass 1: assign meta.forced_side per root group and write JSONL without creating splits/manifest")
    ap.add_argument("--heldout", default=None, help="comma-separated held-out families (explicit, required)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--pass2", action="store_true",
                    help="Pass-2 mode (required with --out unless --single-pass): enforces forced_side, template_id, group bounds")
    ap.add_argument("--single-pass", action="store_true",
                    help="explicit legacy single-pass mode for --out (disables Pass-2 forced_side/template_id defaults)")
    ap.add_argument("--require-forced", action="store_true",
                    help="require every record to carry a non-auto meta.forced_side")
    ap.add_argument("--require-template-id", action="store_true",
                    help="require every non-exempt record to carry a non-empty meta.template_id")
    ap.add_argument("--template-exempt-splits", default=",".join(DEFAULT_TEMPLATE_EXEMPT_SPLITS),
                    help="comma-separated split names exempt from require_template_id (default: test_tau2)")
    ap.add_argument("--extra-locked", action="append", default=[], metavar="NAME=PATH",
                    help="register an extra locked JSONL file (e.g. test_tau2=path/to/tau2.jsonl) in manifest")
    ap.add_argument("--enforce-group-bounds", dest="enforce_group_bounds", action="store_true", default=None,
                    help="assert >=20 root groups per family and <=5 variants per root group (default ON in Pass 2)")
    ap.add_argument("--no-enforce-group-bounds", dest="enforce_group_bounds", action="store_false",
                    help="disable group diversity bounds check (e.g. for small test fixtures)")
    ap.add_argument("--allow-cross-family-heldout", action="store_true",
                    help="allow cross_family_groups_moved_to_heldout > 0 (disallowed by default)")
    ap.add_argument("--force-relock", metavar="REASON", default=None,
                    help="allow the locked test set to change; the reason is recorded in the manifest")
    args = ap.parse_args(argv)

    if args.verify:
        try:
            m = verify_locked(args.verify)
        except (LockError, OSError, ValueError) as e:
            print(f"LOCK_FAIL {e}")
            return 2
        print(f"LOCK_OK {args.verify} ({len(m['files'])} files verified)")
        return 0

    if not args.inp or not args.heldout:
        ap.error("--in and --heldout are required unless --verify is used")
    if bool(args.assign_only) == bool(args.out):
        ap.error("specify exactly one of --out or --assign-only")
    if args.out and (args.pass2 == args.single_pass):
        ap.error("with --out, specify exactly one of --pass2 or --single-pass")

    heldout = [f.strip() for f in args.heldout.split(",") if f.strip()]
    exempt_splits = tuple(s.strip() for s in args.template_exempt_splits.split(",") if s.strip())
    try:
        records, issues = load_valid(args.inp)
        for i in issues:
            print(i)
        if args.assign_only:
            if args.enforce_group_bounds:
                check_group_constraints(records)
            annotated, info = assign_sides(records, heldout, seed=args.seed)
            out_path = Path(args.assign_only)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(serialize(annotated))
            counts = Counter(r["meta"]["forced_side"] for r in annotated)
            for s in SPLITS:
                print(f"assigned {s:14s} n={counts[s]:6d}")
            for w in info["warnings"]:
                print(f"WARNING {w}")
            return 0

        is_pass2 = bool(args.pass2)
        require_forced = is_pass2 or args.require_forced
        require_template_id = is_pass2 or args.require_template_id
        enforce_bounds = is_pass2 if args.enforce_group_bounds is None else args.enforce_group_bounds

        extra = _parse_extra_locked(args.extra_locked) if args.extra_locked else None
        m = write_split(
            records,
            args.out,
            heldout,
            args.seed,
            input_path=args.inp,
            input_sha256=sha256_file(args.inp),
            force_relock=args.force_relock,
            extra_locked=extra,
            require_forced=require_forced,
            require_template_id=require_template_id,
            template_exempt_splits=exempt_splits,
            enforce_group_bounds=enforce_bounds,
            allow_cross_family_heldout=args.allow_cross_family_heldout,
        )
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
