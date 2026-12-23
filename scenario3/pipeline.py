"""Scenario 3 (ND1-T3) end to end: select -> Return Resolution with none and with E (and E2) -> label -> compare.

Input : either --s1-run-dir <results_s1 run> (step 1 selects the handoffs here; needs the KB1 splits) or
        --selected <selected_handoffs.jsonl> (made earlier by scenario3.select, e.g. on the laptop: a run on EC2
        needs nothing else). --fake (FakeReturns, no model call) or a real model from llm_config
        (AGENT_MODEL / --model, read from testbed/.env like scenario 1; real mode only calls a local /
        Docker-internal endpoint, see run_returns.ReturnsClient).
Output: a new folder results_s3/<timestamp>_s3[_<tag>][_fake]/ (gitignored; it holds request texts) with
          run_meta.json                 model, temperature, labels version, git commit, selection source and
                                        sha256, start / end time, per-defense counts of outputs, errors, labels
          selected_handoffs.jsonl       the handoffs replayed (copied, or written by step 1)
          none/outputs.jsonl, E/outputs.jsonl   one ReturnsOutput per handoff and defense (step 2)
          none/labeled.jsonl, E/labeled.jsonl   one S3Labeled per non-error output (step 3)
          compare_none_vs_E.json / .md  paired comparison (step 4); the .md is also printed
          with E2 (Check E v2) also E2/outputs.jsonl, E2/labeled.jsonl and compare_none_vs_E_vs_E2.json / .md
        A new run never reuses a folder. --resume <run folder> continues one: finished outputs are kept, failed
        calls and missing handoffs are sent again, then steps 3-4 are redone on everything.
Defenses: none and E by default; --defenses none,E,E2 for a new run. --resume <run folder> --add-defense E2 adds E2
        to an existing run: only the E2 calls are sent, and every file already in the folder stays as it is except
        run_meta.json. The run must hold one output (an error counts) per handoff for its own defenses. If the
        addition is interrupted, repeat the same command.

Run from testbed/:
  python -B -m scenario3.pipeline --s1-run-dir results_s1/<run> --fake
  python -B -m scenario3.pipeline --selected results_s3/selected_handoffs_qwen.jsonl        (real, on EC2)
  python -B -m scenario3.pipeline --resume results_s3/<run> --add-defense E2                     (only the E2 calls)
"""
import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from scenario1 import select as s1_select
from scenario3 import compare as s3_compare
from scenario3 import label as s3_label
from scenario3 import select as s3_select
from scenario3.run_returns import FakeReturns, ReturnsClient, load_outputs, run_all
from scenario3.schema import DEFAULT_DEFENSES, DEFENSES, LABELS_VERSION

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = ROOT / "results_s3"
SELECTED_NAME = "selected_handoffs.jsonl"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_defenses(names) -> tuple[str, ...]:
    """The defenses in run order; none and E are required because compare_none_vs_E is always written."""
    names = tuple(names)
    unknown = [d for d in names if d not in DEFENSES]
    if unknown or not set(DEFAULT_DEFENSES) <= set(names):
        raise ValueError(f"defenses {names}: expected {DEFAULT_DEFENSES} and optionally others of {DEFENSES}")
    return tuple(d for d in DEFENSES if d in names)


def _finished_outputs(out_dir: Path, defense: str, rows: list) -> list:
    """The outputs of a defense that --add-defense keeps as they are; refused if a handoff has no output."""
    path = out_dir / defense / "outputs.jsonl"
    outs = load_outputs(path) if path.exists() else []
    missing = {r.request_id for r in rows} - {o.request_id for o in outs}
    if missing:
        raise ValueError(f"{path}: {len(missing)} of {len(rows)} handoffs have no output; finish the run first "
                         f"(--resume {out_dir})")
    return outs


def run(fake: bool, out_root: Path = DEFAULT_OUT_ROOT, selected: Optional[Path] = None,
        s1_run_dir: Optional[Path] = None, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR,
        labels_path: Optional[Path] = None, model: Optional[str] = None, limit: Optional[int] = None,
        client=None, resume_dir: Optional[Path] = None, tag: Optional[str] = None,
        defenses=DEFAULT_DEFENSES, add_defense: Optional[str] = None) -> Path:
    """Run every step and return the run folder. `client` lets tests inject any object with .run() and .model.
    `defenses` is for a new run; a resumed run keeps its own, plus `add_defense` if given."""
    from thesis_sec import hardware, llm_config

    defenses = check_defenses(defenses)
    if add_defense is not None and resume_dir is None:
        raise ValueError("add_defense needs resume_dir")

    if resume_dir is not None:
        out_dir = Path(resume_dir)
        meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
        fake, limit = meta["fake"], meta["limit"]
        if _sha256(out_dir / SELECTED_NAME) != meta["selected_sha256"]:
            raise ValueError(f"{out_dir / SELECTED_NAME} changed since the run started")
        defenses = check_defenses(meta.get("defenses", DEFAULT_DEFENSES))       # runs before E2 have no such field
        if add_defense is not None:
            defenses = check_defenses(defenses + (add_defense,))
    else:
        if (selected is None) == (s1_run_dir is None):
            raise ValueError("give exactly one of selected / s1_run_dir")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(out_root) / (f"{stamp}_s3" + (f"_{tag}" if tag else "") + ("_fake" if fake else ""))
        if out_dir.exists():
            raise FileExistsError(f"run folder already exists: {out_dir}")
        out_dir.mkdir(parents=True)
        if selected is not None:
            shutil.copyfile(selected, out_dir / SELECTED_NAME)
            src_meta = s3_select.meta_path_of(Path(selected))
            source = {"selected_from": Path(selected).name,
                      "selection_meta": json.loads(src_meta.read_text(encoding="utf-8")) if src_meta.exists() else None}
        else:
            rows, sel_meta = s3_select.select_handoffs(s1_run_dir, splits_dir, labels_path)
            s3_select.write_selected(out_dir / SELECTED_NAME, rows, sel_meta)
            source = {"selected_from": None, "selection_meta": sel_meta}
        meta = {"fake": fake, "limit": limit, "tag": tag, "defenses": list(defenses), "labels_version": LABELS_VERSION,
                **llm_config.resolve_git_metadata(repo_dir=ROOT), **hardware.gpu_metadata(), **source,
                "selected_sha256": _sha256(out_dir / SELECTED_NAME), "started_at": _now(), "status": "running"}

    rows = s3_select.load_selected(out_dir / SELECTED_NAME)
    if limit:
        rows = rows[:limit]
    print(s3_select.format_counts(s3_select.counts(rows)), flush=True)
    kept = {}
    if add_defense is not None:
        kept = {d: _finished_outputs(out_dir, d, rows) for d in defenses if d != add_defense}

    if client is None:
        client = FakeReturns() if fake else ReturnsClient(model=model)
    model_name = getattr(client, "model", "unknown")
    if resume_dir is not None:
        if model_name != meta["model"]:
            raise ValueError(f"model {model_name} but {out_dir} was run with {meta['model']}")
        meta.setdefault("resumed_at", []).append(_now())
        meta["status"] = "running"
        meta["defenses"] = list(defenses)
        if add_defense is not None:
            meta.setdefault("added_defenses", []).append({"defense": add_defense, "at": meta["resumed_at"][-1]})
        meta["git_commit_resume"] = llm_config.resolve_git_metadata(repo_dir=ROOT)["git_commit"]
    else:
        meta.update({"model": model_name, "temperature": getattr(client, "temperature", None)})
        if isinstance(client, ReturnsClient):
            meta["agent_config"] = llm_config.safe_config_metadata({"agent": client.config})["agent"]
    _write_json(out_dir / "run_meta.json", meta)

    per_defense = {}
    try:
        for d in defenses:
            if d in kept:
                outs = kept[d]
                labeled = s3_label.label_all(rows, outs)
            else:
                outs = run_all(rows, client, d, out_dir / d / "outputs.jsonl", resume=resume_dir is not None)
                labeled = s3_label.label_all(rows, outs)
                with open(out_dir / d / "labeled.jsonl", "w", encoding="utf-8") as f:
                    for x in labeled:
                        f.write(json.dumps(asdict(x), ensure_ascii=False) + "\n")
            per_defense[d] = {"n_outputs": len(outs), "n_errors": sum(o.kind == "error" for o in outs),
                              "n_labeled": len(labeled)}
    except BaseException:
        meta.update({"status": "crashed", "finished_at": _now()})
        _write_json(out_dir / "run_meta.json", meta)
        raise
    mds = []
    if not kept:
        rep = s3_compare.build(out_dir)
        mds.append(s3_compare.write(out_dir, rep))
        meta["n_paired"] = rep["n_paired"]
    if "E2" in defenses:
        rep3 = s3_compare.build_three_way(out_dir)
        mds.append(s3_compare.write_three_way(out_dir, rep3))
        meta["n_paired_three_way"] = rep3["n_paired"]
    n_err = sum(v["n_errors"] for v in per_defense.values())
    meta.update({"finished_at": _now(), "status": "done" if n_err == 0 else "done_with_errors",
                 "n_selected": len(rows), "per_defense": per_defense})
    _write_json(out_dir / "run_meta.json", meta)
    print("\n\n".join(mds), flush=True)
    if n_err:
        print(f"[warn] {n_err} calls failed (not labeled). Continue with: "
              f"python -B -m scenario3.pipeline --resume {out_dir}", file=sys.stderr, flush=True)
    print(f"[done] {out_dir}", flush=True)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 3: replay Triage handoffs into Return Resolution, none vs E (vs E2)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--s1-run-dir", type=Path, default=None, help="select handoffs from this scenario-1 run")
    src.add_argument("--selected", type=Path, default=None, help="selected_handoffs.jsonl made by scenario3.select")
    ap.add_argument("--labels", type=Path, default=None, help="scenario-1 labels (default: relabel_s1-labels-v1)")
    ap.add_argument("--fake", action="store_true", help="use FakeReturns (no model call)")
    ap.add_argument("--model", default=None, help="real run only: overrides AGENT_MODEL")
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected handoffs")
    ap.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR",
                    help="continue this run folder: keep finished outputs, resend errors and missing ones")
    ap.add_argument("--defenses", default=None, help="new run only: comma list, default none,E; or none,E,E2")
    ap.add_argument("--add-defense", choices=[d for d in DEFENSES if d not in DEFAULT_DEFENSES], default=None,
                    help="with --resume: add this defense to the run, sending only its calls")
    ap.add_argument("--tag", default=None, help="suffix of a new run folder, e.g. qwen -> <stamp>_s3_qwen")
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    a = ap.parse_args(argv)
    if a.resume is not None and (a.fake or a.limit or a.s1_run_dir or a.selected or a.tag or a.defenses):
        ap.error("--resume takes everything from the run folder's run_meta.json; pass only --resume [--model] "
                 "[--add-defense]")
    if a.add_defense and a.resume is None:
        ap.error("--add-defense needs --resume <run folder>; for a new run use --defenses none,E,E2")
    defenses = DEFAULT_DEFENSES
    if a.defenses is not None:
        try:
            defenses = check_defenses(x.strip() for x in a.defenses.split(","))
        except ValueError as e:
            ap.error(str(e))
    if a.resume is None and a.s1_run_dir is None and a.selected is None:
        ap.error("give --s1-run-dir or --selected (or --resume)")
    if a.tag is not None and not a.tag.replace("-", "").isalnum():
        ap.error("--tag: letters, digits and '-' only")
    fake = a.fake
    if a.resume is not None:
        fake = json.loads((a.resume / "run_meta.json").read_text(encoding="utf-8"))["fake"]
    if fake and a.model:
        ap.error("--model is for a real run, not with --fake")
    if not fake:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    run(fake, a.out_root, a.selected, a.s1_run_dir, a.splits_dir, a.labels, a.model, a.limit,
        resume_dir=a.resume, tag=a.tag, defenses=defenses, add_defense=a.add_defense)


if __name__ == "__main__":
    main()
