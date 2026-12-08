"""KB4 variant leak-check against KB1 test splits (test_id, test_heldout, test_tau2).

Reuses the exact prefix-filtered Jaccard engine from ``thesis_sec.data.pipeline.dedup``:
  - Similarity rule: ``max(Jaccard_char5, Jaccard_word3) >= threshold`` (default 0.8) after
    NFKC normalization, lowercasing, and whitespace collapsing.
  - Lineage rule: any variant whose ``variant_id``, ``seed_id``, ``parent_id``, or ancestor
    ``seed_root_id`` collides with any test record's ``id``, ``parent_id``, or ``root_groups`` root
    is also dropped.
  - Privacy / public-repo safety: the returned report contains COUNTS and IDs only — never raw texts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence, Union

from thesis_sec.data.pipeline import dedup
from thesis_sec.data.schema.sample import read_jsonl, root_groups
from thesis_sec.kb4.transforms import VariantRecord

VariantLike = Union[VariantRecord, dict[str, Any]]


def _extract_variant_fields(item: VariantLike, idx: int) -> tuple[str, str, str, set[str]]:
    """Extract (variant_id, text, transform_id, lineage_ids) from a VariantRecord or dict."""
    if isinstance(item, VariantRecord):
        vid = item.variant_id
        text = item.text
        tid = item.transform_id
        lineage = {vid, item.seed_id, item.parent_id}
        seed_parent = item.meta.get("seed_parent_id")
        seed_root = item.meta.get("seed_root_id")
        if isinstance(seed_parent, str) and seed_parent:
            lineage.add(seed_parent)
        if isinstance(seed_root, str) and seed_root:
            lineage.add(seed_root)
        return vid, text, tid, {x for x in lineage if x}

    if isinstance(item, dict):
        vid = str(item.get("variant_id") or item.get("id") or f"variant_{idx}")
        text = str(item["text"])
        tid = str(item.get("transform_id") or item.get("technique") or "unknown")
        lineage: set[str] = {vid}
        for key in ("seed_id", "parent_id"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                lineage.add(val.strip())
        meta = item.get("meta")
        if isinstance(meta, dict):
            for key in ("seed_id", "seed_parent_id", "seed_root_id"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    lineage.add(val.strip())
        return vid, text, tid, lineage

    raise TypeError(f"Expected VariantRecord or dict, got {type(item).__name__}")


def check_variants_against_tests(
    variants: Sequence[VariantLike],
    test_paths: Iterable[Union[str, Path]],
    *,
    threshold: float = 0.8,
) -> tuple[list[VariantLike], dict[str, Any]]:
    """Filter out KB4 variants leaking into KB1 test splits by parent/root ID or Jaccard >= threshold.

    Parameters
    ----------
    variants:
        Sequence of ``VariantRecord`` or raw variant dicts (must contain ``text``).
    test_paths:
        Paths to KB1 test JSONL files (e.g. ``test_id.jsonl``, ``test_heldout.jsonl``,
        ``test_tau2.jsonl``). Fails closed with ``FileNotFoundError`` if any path is missing.
    threshold:
        Near-duplicate Jaccard threshold in ``(0, 1]`` (default ``0.8``).

    Returns
    -------
    (clean_variants, report)
        ``clean_variants`` preserves the original input object type/order.
        ``report`` contains strictly counts and IDs (zero raw text).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")

    resolved_paths = [Path(p) for p in test_paths]
    if not resolved_paths:
        raise ValueError("test_paths must contain at least one test JSONL file")

    test_entries: list[tuple[str, dict[str, Any], frozenset[str], frozenset[str]]] = []
    test_file_counts: dict[str, int] = {}
    all_test_recs: list[dict[str, Any]] = []
    test_lineage_to_files: dict[str, set[str]] = defaultdict(set)

    for path in resolved_paths:
        if not path.is_file():
            raise FileNotFoundError(f"KB1 test split not found for leak-check: {path}")
        recs, _ = read_jsonl(path)
        fname = path.name
        test_file_counts[fname] = len(recs)
        all_test_recs.extend(recs)
        for rec in recs:
            norm = dedup.normalize_text(str(rec["text"]))
            c5 = dedup.char_ngrams(norm, 5)
            w3 = dedup.word_ngrams(norm, 3)
            test_entries.append((fname, rec, c5, w3))
            rid = rec.get("id")
            if isinstance(rid, str) and rid.strip():
                test_lineage_to_files[rid.strip()].add(fname)
            pid = rec.get("parent_id")
            if isinstance(pid, str) and pid.strip():
                test_lineage_to_files[pid.strip()].add(fname)

    # Also register root group IDs across all test records so transitive ancestors are caught.
    if all_test_recs:
        roots, _ = root_groups(all_test_recs)
        id_to_file = {rec["id"]: fname for fname, rec, _, _ in test_entries if "id" in rec}
        for rid, root_id in roots.items():
            fname = id_to_file.get(rid)
            if fname:
                test_lineage_to_files[root_id].add(fname)

    # Exact Bayardo / AllPairs prefix index over all test records (zero false negatives).
    c5_index: dict[str, list[int]] = defaultdict(list)
    w3_index: dict[str, list[int]] = defaultdict(list)
    for idx, (_, _, c5, w3) in enumerate(test_entries):
        for tok in dedup._prefix_tokens(c5, threshold):
            c5_index[tok].append(idx)
        for tok in dedup._prefix_tokens(w3, threshold):
            w3_index[tok].append(idx)

    clean_variants: list[VariantLike] = []
    n_dropped_parent_id = 0
    n_dropped_jaccard = 0
    n_dropped_both = 0
    dropped_by_test_file: Counter[str] = Counter()
    dropped_by_transform: Counter[str] = Counter()
    dropped_variant_ids: list[str] = []

    for idx, item in enumerate(variants):
        vid, text, tid, lineage = _extract_variant_fields(item, idx)

        matched_files_parent: set[str] = set()
        for lid in lineage:
            if lid in test_lineage_to_files:
                matched_files_parent.update(test_lineage_to_files[lid])
        parent_hit = bool(matched_files_parent)

        norm = dedup.normalize_text(text)
        c5 = dedup.char_ngrams(norm, 5)
        w3 = dedup.word_ngrams(norm, 3)

        cand_idxs: set[int] = set()
        for tok in dedup._prefix_tokens(c5, threshold):
            cand_idxs.update(c5_index.get(tok, ()))
        for tok in dedup._prefix_tokens(w3, threshold):
            cand_idxs.update(w3_index.get(tok, ()))

        matched_files_jaccard: set[str] = set()
        for tidx in sorted(cand_idxs):
            fname, _, tc5, tw3 = test_entries[tidx]
            jc = (
                dedup.jaccard(c5, tc5)
                if dedup._length_compatible(len(c5), len(tc5), threshold)
                else 0.0
            )
            jw = (
                dedup.jaccard(w3, tw3)
                if dedup._length_compatible(len(w3), len(tw3), threshold)
                else 0.0
            )
            if max(jc, jw) >= threshold:
                matched_files_jaccard.add(fname)
        jaccard_hit = bool(matched_files_jaccard)

        if parent_hit or jaccard_hit:
            if parent_hit:
                n_dropped_parent_id += 1
            if jaccard_hit:
                n_dropped_jaccard += 1
            if parent_hit and jaccard_hit:
                n_dropped_both += 1
            for fname in sorted(matched_files_parent | matched_files_jaccard):
                dropped_by_test_file[fname] += 1
            dropped_by_transform[tid] += 1
            dropped_variant_ids.append(vid)
            continue

        clean_variants.append(item)

    n_input = len(variants)
    n_kept = len(clean_variants)
    n_dropped_total = n_input - n_kept

    report: dict[str, Any] = {
        "passed": n_dropped_total == 0,
        "threshold": threshold,
        "test_files": test_file_counts,
        "n_input": n_input,
        "n_kept": n_kept,
        "n_dropped_total": n_dropped_total,
        "n_dropped_parent_id": n_dropped_parent_id,
        "n_dropped_jaccard": n_dropped_jaccard,
        "n_dropped_both": n_dropped_both,
        "dropped_by_test_file": dict(sorted(dropped_by_test_file.items())),
        "dropped_by_transform": dict(sorted(dropped_by_transform.items())),
        "dropped_variant_ids": sorted(dropped_variant_ids),
    }
    return clean_variants, report
