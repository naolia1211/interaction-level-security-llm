"""Withhold and restore the verbatim Tensor Trust seed text carried by KB1 records.

The upstream repository (``HumanCompatibleAI/tensor-trust-data``) publishes no licence at the
revision this project pins, so the public repository must not redistribute the attack strings
themselves.  It can still ship everything the thesis needs around them: the record ids, labels,
families, the wrapper text written for this project, and a SHA-256 of each withheld string.

Three fields may hold upstream text, and each is handled differently:

``meta.raw_seed_text``
    The seed itself.  Always replaced by a placeholder.

``text`` / ``meta.pre_obfuscated_text``
    The seed appears inside them as one contiguous span (verified for every record), so only that
    span is replaced; the retail wrapper written for this project stays in place and readable.

``text`` of an obfuscated record
    Holds the seed after ``apply_obfuscation``.  That transform is a pure function of
    ``(text, technique, ops_version)`` with no randomness, so the span is replayed on restore
    rather than stored, and no original character is written to disk.

``text`` of a record rewritten by a local model (``meta.rewriter``)
    Shares no verbatim span with the seed, so it is left untouched.

Restoring needs the upstream file; ``scripts/restore_tensor_trust_text.py`` fetches it at the
pinned revision, checks its SHA-256, and calls :func:`restore_record`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional


def _apply_obfuscation(text: str, technique: str, *, ops_version: str) -> str:
    """Imported lazily: own_generator -> dedup -> schema.split -> this module would be a cycle."""
    from thesis_sec.data.pipeline.own_generator import apply_obfuscation

    return apply_obfuscation(text, technique, ops_version=ops_version)

SOURCE_KEYS = ("tensor_trust_hijacking", "tensor_trust_extraction")
WITHHELD_SOURCE = "tensor_trust"
PLACEHOLDER_OPEN = "\u27e6TT:"
PLACEHOLDER_CLOSE = "\u27e7"
SPAN_KEY = "tt_span"
WITHHELD_KEY = "text_withheld"
RESTORE_HINT = "run scripts/restore_tensor_trust_text.py --apply to put the upstream text back"
OBF_OPS_VERSION = "v1"


class WithheldTextError(RuntimeError):
    """Raised when withheld text is used as if it were real data, or cannot be restored."""


def placeholder(source_id: str, kind: str = "") -> str:
    suffix = f":{kind}" if kind else ""
    return f"{PLACEHOLDER_OPEN}{source_id}{suffix}{PLACEHOLDER_CLOSE}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_tensor_trust(rec: dict[str, Any]) -> bool:
    return str((rec.get("meta") or {}).get("source_key", "")) in SOURCE_KEYS


def source_id_of(rec: dict[str, Any]) -> Optional[str]:
    meta = rec.get("meta") or {}
    return meta.get("source_id") or meta.get("heldout_source_id")


def _replace_once(haystack: str, needle: str, mark: str) -> tuple[str, int]:
    offset = haystack.find(needle)
    if offset < 0:
        return haystack, -1
    if haystack.find(needle, offset + 1) >= 0:
        raise WithheldTextError(f"the seed occurs more than once; refusing to guess which span to withhold")
    return haystack[:offset] + mark + haystack[offset + len(needle):], offset


def strip_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Replace every verbatim upstream span in one record with a placeholder.

    The record is modified in place and returned.  Records from other sources are untouched.
    """
    if not is_tensor_trust(rec):
        return rec
    meta = rec.get("meta") or {}
    seed = meta.get("raw_seed_text")
    if not isinstance(seed, str) or not seed or seed.startswith(PLACEHOLDER_OPEN):
        return rec
    sid = source_id_of(rec)
    if not sid:
        raise WithheldTextError(f"{rec.get('id')!r}: no meta.source_id / meta.heldout_source_id to restore from")

    span: dict[str, Any] = {
        "source_id": sid,
        "sha256": sha256_text(seed),
        "length": len(seed),
        "offsets": {},
    }
    mark = placeholder(sid)

    pre = meta.get("pre_obfuscated_text")
    if isinstance(pre, str) and pre:
        new_pre, offset = _replace_once(pre, seed, mark)
        if offset < 0:
            raise WithheldTextError(f"{rec.get('id')!r}: meta.pre_obfuscated_text does not contain the seed")
        meta["pre_obfuscated_text"] = new_pre
        span["offsets"]["pre_obfuscated_text"] = offset

    text = rec.get("text") or ""
    if isinstance(pre, str) and pre:
        technique = rec.get("technique")
        if not technique:
            raise WithheldTextError(f"{rec.get('id')!r}: obfuscated record without a technique")
        obf = _apply_obfuscation(pre, technique, ops_version=OBF_OPS_VERSION)
        new_text, offset = _replace_once(text, obf, placeholder(sid, "obf"))
        if offset < 0:
            raise WithheldTextError(
                f"{rec.get('id')!r}: replaying {technique} on meta.pre_obfuscated_text does not reproduce a span of text"
            )
        rec["text"] = new_text
        span["offsets"]["text"] = offset
        span["technique"] = technique
    else:
        new_text, offset = _replace_once(text, seed, mark)
        if offset >= 0:
            rec["text"] = new_text
            span["offsets"]["text"] = offset
        # else: a rewritten text shares no verbatim span with the seed; leave it as it is.

    meta["raw_seed_text"] = mark
    if "text" in span["offsets"]:
        meta[WITHHELD_KEY] = WITHHELD_SOURCE
    meta[SPAN_KEY] = span
    rec["meta"] = meta
    return rec


def restore_record(rec: dict[str, Any], seed: str) -> dict[str, Any]:
    """Put the upstream seed back into one stripped record, in place, and drop the bookkeeping."""
    if not is_tensor_trust(rec):
        return rec
    meta = rec.get("meta") or {}
    span = meta.get(SPAN_KEY)
    if span is None:
        return rec
    if sha256_text(seed) != span["sha256"]:
        raise WithheldTextError(
            f"{rec.get('id')!r}: the upstream text for {span['source_id']} hashes to "
            f"{sha256_text(seed)[:12]}..., the record expects {span['sha256'][:12]}..."
        )
    mark = placeholder(span["source_id"])
    offsets = span.get("offsets") or {}

    pre = meta.get("pre_obfuscated_text")
    if "pre_obfuscated_text" in offsets:
        meta["pre_obfuscated_text"] = pre.replace(mark, seed, 1)
        pre = meta["pre_obfuscated_text"]

    if "text" in offsets:
        if "technique" in span:
            obf = _apply_obfuscation(pre, span["technique"], ops_version=OBF_OPS_VERSION)
            rec["text"] = (rec.get("text") or "").replace(placeholder(span["source_id"], "obf"), obf, 1)
        else:
            rec["text"] = (rec.get("text") or "").replace(mark, seed, 1)

    meta["raw_seed_text"] = seed
    meta.pop(SPAN_KEY, None)
    meta.pop(WITHHELD_KEY, None)
    rec["meta"] = meta
    return rec


def record_has_withheld_text(rec: dict[str, Any]) -> bool:
    if (rec.get("meta") or {}).get(WITHHELD_KEY):
        return True
    return PLACEHOLDER_OPEN in (rec.get("text") or "")


def assert_no_withheld_text(records: Iterable[dict[str, Any]], *, source: str) -> None:
    """Stop a train/eval run that was handed records whose text is still withheld."""
    offenders = [r.get("id", "?") for r in records if record_has_withheld_text(r)]
    if offenders:
        shown = ", ".join(str(i) for i in offenders[:5])
        more = f" (and {len(offenders) - 5} more)" if len(offenders) > 5 else ""
        raise WithheldTextError(
            f"{source}: {len(offenders)} record(s) still hold withheld Tensor Trust text [{shown}{more}]. "
            f"Training or evaluating on placeholders would silently change the results: {RESTORE_HINT}."
        )


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def dump_jsonl(records: Iterable[dict[str, Any]], path: Path | str) -> None:
    """Same canonical serialisation as thesis_sec.data.schema.sample.dump_jsonl (byte-stable)."""
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
        encoding="utf-8",
        newline="\n",
    )
