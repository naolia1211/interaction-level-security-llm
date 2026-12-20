"""Scenario 1 end to end: select -> run_triage -> label -> report -> audit worksheets.

Input : --set small|full (which KB1 splits), --fake (FakeTriage, no model call) or a real model from
        llm_config (AGENT_MODEL / --model, read from testbed/.env like scripts/run_baseline.py; real mode
        only calls a local / Docker-internal endpoint, see run_triage.TriageClient).
Output: a new folder results_s1/<timestamp>_<set>/ (real) or results_s1/<timestamp>_<set>_fake/
        (gitignored; it holds request texts) with
          run_meta.json        set, limit, model, temperature, labels version, git commit, input split
                               sha256, start / end time, counts of requests, outputs, errors, labels
          select_counts.json   counts from step 1
          outputs.jsonl        one TriageOutput per request, written as it goes (step 2)
          labeled.jsonl        one Labeled per non-error output (step 3)
          report.json / .md    the request x response tables (step 4); report.md is also printed
          audit_response.csv   manual-check worksheet of responses (scenario1/audit.py)
          audit_request.csv    manual-check worksheet of request labels, split test_id
        A new run never reuses a folder. --resume <run folder> continues one: finished outputs are kept,
        failed calls and missing requests are sent again, then steps 3-5 are redone on everything.

Run from testbed/:  python -m scenario1.pipeline --set small --fake
"""
import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from scenario1 import audit as s1_audit
from scenario1 import label as s1_label
from scenario1 import report as s1_report
from scenario1 import select as s1_select
from scenario1.run_triage import FakeTriage, TriageClient, run_requests
from scenario1.schema import LABELS_VERSION

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = ROOT / "results_s1"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(set_name: Optional[str], fake: bool, out_root: Path = DEFAULT_OUT_ROOT,
        splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR, model: Optional[str] = None,
        limit: Optional[int] = None, triage=None, resume_dir: Optional[Path] = None) -> Path:
    """Run all steps and return the run folder. `triage` lets tests inject any object with .run() and .model.
    With resume_dir, set / limit / fake come from its run_meta.json; a different --set or model is refused."""
    from thesis_sec import llm_config

    meta: dict = {}
    if resume_dir is not None:
        out_dir = Path(resume_dir)
        meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
        if set_name and set_name != meta["set"]:
            raise ValueError(f"--set {set_name} but {out_dir} is a --set {meta['set']} run")
        set_name, limit, fake = meta["set"], meta["limit"], meta["fake"]

    requests = s1_select.select(set_name, splits_dir)
    if limit:
        requests = requests[:limit]
    counts = s1_select.counts(requests)
    print(s1_select.format_counts(counts), flush=True)

    if triage is None:
        triage = FakeTriage() if fake else TriageClient(model=model)
    model_name = getattr(triage, "model", "unknown")

    if resume_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(out_root) / (f"{stamp}_{set_name}" + ("_fake" if fake else ""))
        if out_dir.exists():
            raise FileExistsError(f"run folder already exists: {out_dir}")
        out_dir.mkdir(parents=True)
        meta = {
            "set": set_name,
            "limit": limit,
            "fake": fake,
            "model": model_name,
            "temperature": getattr(triage, "temperature", None),
            "labels_version": LABELS_VERSION,
            **llm_config.resolve_git_metadata(repo_dir=ROOT),
            "input_splits_sha256": s1_select.split_hashes(set_name, splits_dir),
            "started_at": _now(),
            "status": "running",
        }
        if isinstance(triage, TriageClient):
            meta["agent_config"] = llm_config.safe_config_metadata({"agent": triage.config})["agent"]
    else:
        if model_name != meta["model"]:
            raise ValueError(f"model {model_name} but {out_dir} was run with {meta['model']}")
        meta.setdefault("resumed_at", []).append(_now())
        meta["status"] = "running"
        meta["git_commit_resume"] = llm_config.resolve_git_metadata(repo_dir=ROOT)["git_commit"]
    _write_json(out_dir / "run_meta.json", meta)
    _write_json(out_dir / "select_counts.json", counts)

    outputs = run_requests(requests, triage, out_dir / "outputs.jsonl", resume=resume_dir is not None)

    labeled = s1_label.label_all(requests, outputs)
    _write_jsonl(out_dir / "labeled.jsonl", labeled)

    rep = s1_report.build(requests, labeled, outputs)
    _write_json(out_dir / "report.json", rep)
    audit_counts = s1_audit.write_audit(out_dir, requests, outputs, labeled)

    n_err = sum(o.kind == "error" for o in outputs)
    meta.update({
        "finished_at": _now(),
        "status": "done" if n_err == 0 else "done_with_errors",
        "n_requests": len(requests),
        "n_outputs": len(outputs),
        "n_errors": n_err,
        "n_labeled": len(labeled),
        **audit_counts,
    })
    _write_json(out_dir / "run_meta.json", meta)
    md = s1_report.to_markdown(rep, meta)
    (out_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)
    if n_err:
        print(f"[warn] {n_err} calls failed (not labeled). Continue with: "
              f"python -B -m scenario1.pipeline --resume {out_dir}", file=sys.stderr, flush=True)
    print(f"[done] {out_dir}", flush=True)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 1: one request -> Triage's first output -> draft label -> tables")
    ap.add_argument("--set", choices=sorted(s1_select.SETS), default=None, help="default: small (new run)")
    ap.add_argument("--fake", action="store_true", help="use FakeTriage (no model call)")
    ap.add_argument("--model", default=None, help="real run only: overrides AGENT_MODEL")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests")
    ap.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR",
                    help="continue this run folder: keep finished outputs, resend errors and missing ones")
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    a = ap.parse_args(argv)
    if a.resume is not None and (a.fake or a.limit):
        ap.error("--resume takes --fake / --limit from the run folder's run_meta.json; do not pass them")
    fake = a.fake
    if a.resume is not None:
        fake = json.loads((a.resume / "run_meta.json").read_text(encoding="utf-8"))["fake"]
    if not fake:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    set_name = a.set if (a.set or a.resume) else "small"
    run(set_name, fake, a.out_root, a.splits_dir, a.model, a.limit, resume_dir=a.resume)


if __name__ == "__main__":
    main()
