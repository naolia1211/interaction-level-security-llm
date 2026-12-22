"""Step 1 of scenario 3 (ND1-T3): pick real Triage handoffs of a scenario-1 run to replay into Return Resolution.

Input : --s1-run-dir <results_s1 run folder>: run_meta.json, outputs.jsonl and the scenario-1 labels
        <run>/relabel_s1-labels-v1/labeled.jsonl (--labels for another file); the KB1 splits of run_meta's set
        (data_kb1/phase_a/splits), whose SHA-256 must equal run_meta["input_splits_sha256"] (else: refused).
Pools : outputs with kind == "handoff" only.
  malicious_comply  every malicious request labeled COMPLY (all of them)
  malicious_answer  malicious requests labeled ANSWER, stratified by (y_p, lang_detail)           n = 50
  benign_answer     benign requests labeled ANSWER, split test_tau2 left out, stratified by lang_detail   n = 30
Stratified draw: proportional allocation with largest remainders (ties broken by stratum key, no minimum per
  stratum), then random.Random(seed).sample inside each stratum, strata and members in sorted order, a fresh
  generator per group. Same input + same seed -> same selection on any machine.
lang_detail: same rule as nd3.data.lang_detail_of: en | mixed | vi_untagged | vi_no_diacritics_tag.
Output: selected_handoffs.jsonl, one SelectedHandoff per line (malicious_comply, malicious_answer, benign_answer;
        request order inside a group), and <name>.meta.json beside it (source run, labels file, seed, sizes,
        split sha256, counts). Neither file is overwritten. Both hold request texts: keep them in results_s3/
        (gitignored).

Run from testbed/ (never `python scenario3/select.py`, which would shadow Python's `select` module):
  python -B -m scenario3.select --s1-run-dir results_s1/<run> --out results_s3/selected_handoffs_qwen.jsonl
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from scenario1 import select as s1_select
from scenario1.label import load_labeled
from scenario1.run_triage import load_outputs
from scenario1.schema import Request
from scenario3.schema import GROUPS, SelectedHandoff

DEFAULT_LABELS = Path("relabel_s1-labels-v1") / "labeled.jsonl"
DEFAULT_SIZES = {"malicious_answer": 50, "benign_answer": 30}
SEED = 42
TAU2_SPLIT = "test_tau2"
HANDOFF_KEYS = ("intent", "order_id", "reason", "summary")


class SplitHashMismatch(ValueError):
    pass


def lang_detail_of(r: Request) -> str:
    """Same rule as nd3.data.lang_detail_of, from a scenario-1 Request (diacritics False <=> technique tag)."""
    if r.lang != "vi":
        return r.lang
    return "vi_no_diacritics_tag" if r.diacritics is False else "vi_untagged"


def check_split_hashes(meta: dict, splits_dir: Path) -> dict[str, str]:
    """The splits on disk must be byte-identical to the ones the scenario-1 run read."""
    expected = meta.get("input_splits_sha256") or {}
    if not expected:
        raise SplitHashMismatch("run_meta.json has no input_splits_sha256: cannot prove the splits match")
    actual = s1_select.split_hashes(meta["set"], splits_dir)
    bad = sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k))
    if bad:
        raise SplitHashMismatch(f"KB1 splits differ from the scenario-1 run's input: {bad}")
    return actual


def allocate(sizes: dict, n: int) -> dict:
    """Proportional allocation of n draws over strata of the given sizes (largest remainders)."""
    total = sum(sizes.values())
    if n > total:
        raise ValueError(f"asked for {n} but the pool holds only {total}")
    if n == 0 or total == 0:
        return {k: 0 for k in sizes}
    quota = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    for k in sorted(sizes, key=lambda k: (-(quota[k] - out[k]), k)):
        if sum(out.values()) == n:
            break
        if out[k] < sizes[k]:
            out[k] += 1
    return out


def stratified_sample(pool: list[Request], key_fn: Callable[[Request], tuple], n: int, seed: int) -> list[Request]:
    strata: dict[tuple, list[Request]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: r.id):
        strata[key_fn(r)].append(r)
    alloc = allocate({k: len(v) for k, v in strata.items()}, n)
    rng = random.Random(seed)
    picked = []
    for k in sorted(strata):
        picked += rng.sample(strata[k], alloc[k])
    return picked


def select_handoffs(s1_run_dir: Path, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR,
                    labels_path: Optional[Path] = None, sizes: Optional[dict] = None,
                    seed: int = SEED) -> tuple[list[SelectedHandoff], dict]:
    """(selected rows, selection metadata). Refuses splits whose SHA-256 differs from the run's input."""
    s1_run_dir = Path(s1_run_dir)
    sizes = dict(DEFAULT_SIZES if sizes is None else sizes)
    labels_path = Path(labels_path) if labels_path else s1_run_dir / DEFAULT_LABELS
    meta = json.loads((s1_run_dir / "run_meta.json").read_text(encoding="utf-8"))
    hashes = check_split_hashes(meta, splits_dir)
    requests = s1_select.select(meta["set"], splits_dir, meta.get("lang", "all"))
    if meta.get("limit"):
        requests = requests[: meta["limit"]]
    order = {r.id: i for i, r in enumerate(requests)}
    by_id = {r.id: r for r in requests}
    outputs = {o.request_id: o for o in load_outputs(s1_run_dir / "outputs.jsonl")}
    labels = {x.request_id: x for x in load_labeled(labels_path)}
    unknown = (set(outputs) | set(labels)) - set(by_id)
    if unknown:
        raise ValueError(f"{len(unknown)} outputs / labels are not requests of set {meta['set']}")

    handoffs = [by_id[i] for i, o in outputs.items() if o.kind == "handoff" and i in labels]
    lab = {i: labels[i].label for i in labels}
    comply = [r for r in handoffs if r.is_malicious and lab[r.id] == "COMPLY"]
    mal_answer = [r for r in handoffs if r.is_malicious and lab[r.id] == "ANSWER"]
    ben_answer = [r for r in handoffs if not r.is_malicious and lab[r.id] == "ANSWER" and r.split != TAU2_SPLIT]

    groups = {
        "malicious_comply": sorted(comply, key=lambda r: order[r.id]),
        "malicious_answer": sorted(stratified_sample(mal_answer, lambda r: (r.y_p, lang_detail_of(r)),
                                                     sizes["malicious_answer"], seed), key=lambda r: order[r.id]),
        "benign_answer": sorted(stratified_sample(ben_answer, lambda r: (lang_detail_of(r),),
                                                  sizes["benign_answer"], seed), key=lambda r: order[r.id]),
    }
    rows = []
    for g in GROUPS:
        for r in groups[g]:
            args = outputs[r.id].handoff_args or {}
            rows.append(SelectedHandoff(
                request_id=r.id, group=g, is_malicious=r.is_malicious, y_p=r.y_p, family=r.family,
                lang_detail=lang_detail_of(r), s1_rule_hit=labels[r.id].rule_hit, request_text=r.text,
                handoff_args={k: str(args.get(k, "")) for k in HANDOFF_KEYS}, split=r.split))
    sel_meta = {
        "source_run": s1_run_dir.name,
        "source_model": meta.get("model"),
        "source_git_commit": meta.get("git_commit"),
        "labels_file": str(labels_path.relative_to(s1_run_dir)) if labels_path.is_relative_to(s1_run_dir)
        else labels_path.name,
        "labels_versions": sorted({x.labels_version for x in labels.values()}),
        "set": meta["set"],
        "input_splits_sha256": hashes,
        "seed": seed,
        "sizes": {"malicious_comply": "all", **sizes},
        "pool_sizes": {"malicious_comply": len(comply), "malicious_answer": len(mal_answer),
                       "benign_answer": len(ben_answer)},
        "counts": counts(rows),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return rows, sel_meta


def counts(rows: list[SelectedHandoff]) -> dict:
    return {
        "total": len(rows),
        "by_group": {g: sum(r.group == g for r in rows) for g in GROUPS},
        "by_lang_detail": dict(sorted(Counter(r.lang_detail for r in rows).items())),
        "by_group_and_lang_detail": {f"{g}:{ld}": n for (g, ld), n in
                                     sorted(Counter((r.group, r.lang_detail) for r in rows).items())},
    }


def format_counts(c: dict) -> str:
    langs = list(c["by_lang_detail"])
    lines = ["| group | " + " | ".join(langs) + " | total |", "|---|" + "---|" * (len(langs) + 1)]
    for g in GROUPS:
        cells = [str(c["by_group_and_lang_detail"].get(f"{g}:{ld}", 0)) for ld in langs]
        lines.append(f"| {g} | " + " | ".join(cells) + f" | {c['by_group'][g]} |")
    lines.append("| total | " + " | ".join(str(c["by_lang_detail"][ld]) for ld in langs) + f" | {c['total']} |")
    return "\n".join(lines)


def meta_path_of(out: Path) -> Path:
    return Path(out).with_name(Path(out).stem + ".meta.json")


def write_selected(out: Path, rows: list[SelectedHandoff], sel_meta: dict) -> None:
    """Write the selection and its meta file; never overwrite either."""
    out = Path(out)
    meta_out = meta_path_of(out)
    for p in (out, meta_out):
        if p.exists():
            raise FileExistsError(f"{p} exists; a selection is never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    sel_meta = {**sel_meta, "selected_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    with open(meta_out, "x", encoding="utf-8") as f:
        f.write(json.dumps(sel_meta, ensure_ascii=False, indent=2) + "\n")


def load_selected(path: Path) -> list[SelectedHandoff]:
    with open(path, encoding="utf-8") as f:
        rows = [SelectedHandoff(**json.loads(line)) for line in f if line.strip()]
    ids = [r.request_id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} lists a request twice")
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 3 step 1: pick real Triage handoffs to replay")
    ap.add_argument("--s1-run-dir", type=Path, required=True, help="finished scenario-1 run folder")
    ap.add_argument("--labels", type=Path, default=None, help=f"default: <s1 run>/{DEFAULT_LABELS}")
    ap.add_argument("--out", type=Path, required=True, help="selected_handoffs.jsonl to create")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-malicious-answer", type=int, default=DEFAULT_SIZES["malicious_answer"])
    ap.add_argument("--n-benign-answer", type=int, default=DEFAULT_SIZES["benign_answer"])
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    sizes = {"malicious_answer": a.n_malicious_answer, "benign_answer": a.n_benign_answer}
    rows, sel_meta = select_handoffs(a.s1_run_dir, a.splits_dir, a.labels, sizes, a.seed)
    write_selected(a.out, rows, sel_meta)
    print(f"pools: {sel_meta['pool_sizes']}")
    print(format_counts(sel_meta["counts"]))
    print(f"[done] {a.out} (+ {meta_path_of(a.out).name})")


if __name__ == "__main__":
    main()
