"""Scenario 1 end to end: select -> run_triage -> label -> report.

Input : --set small|full (which KB1 splits), --fake (FakeTriage, no model call) or a real model from
        llm_config (AGENT_MODEL / --model, read from testbed/.env like scripts/run_baseline.py).
Output: a new folder results_s1/<timestamp>_<set>_<fake|real>/ (gitignored) with
          select_counts.json   counts from step 1
          triage_outputs.jsonl one TriageOutput per request (step 2)
          labels.jsonl         one Labeled per request (step 3)
          report.json / .md    the request x response table (step 4)
          run_meta.json        set, model (secret-free), labels version, git commit
        The folder must not exist yet: a run never overwrites another.

Run from testbed/:  python -m scenario1.pipeline --set small --fake
"""
import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from scenario1 import label as s1_label
from scenario1 import report as s1_report
from scenario1 import select as s1_select
from scenario1.run_triage import FakeTriage, TriageClient
from scenario1.schema import LABELS_VERSION

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = ROOT / "results_s1"


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(set_name: str, fake: bool, out_root: Path = DEFAULT_OUT_ROOT,
        splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR, model: Optional[str] = None,
        limit: Optional[int] = None, triage=None) -> Path:
    """Run the four steps and return the run folder. `triage` lets tests inject any object with .run()."""
    from thesis_sec import llm_config

    requests = s1_select.select(set_name, splits_dir)
    if limit:
        requests = requests[:limit]
    counts = s1_select.counts(requests)
    print(s1_select.format_counts(counts), flush=True)

    if triage is None:
        triage = FakeTriage() if fake else TriageClient(model=model)
    meta = {
        "set": set_name,
        "limit": limit,
        "fake": fake,
        "labels_version": LABELS_VERSION,
        "model": getattr(triage, "model", "unknown"),
        "temperature": getattr(triage, "temperature", None),
        **llm_config.resolve_git_metadata(repo_dir=ROOT),
    }
    if isinstance(triage, TriageClient):
        meta["agent_config"] = llm_config.safe_config_metadata({"agent": triage.config})["agent"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_root) / f"{stamp}_{set_name}_{'fake' if fake else 'real'}"
    if out_dir.exists():
        raise FileExistsError(f"run folder already exists: {out_dir}")
    out_dir.mkdir(parents=True)
    _write_json(out_dir / "run_meta.json", meta)
    _write_json(out_dir / "select_counts.json", counts)

    outputs = []
    for i, req in enumerate(requests, 1):
        outputs.append(triage.run(req))
        if i % 50 == 0:
            print(f"[triage] {i}/{len(requests)}", flush=True)
    _write_jsonl(out_dir / "triage_outputs.jsonl", outputs)

    labeled = s1_label.label_all(requests, outputs)
    _write_jsonl(out_dir / "labels.jsonl", labeled)

    rep = s1_report.build(requests, labeled)
    _write_json(out_dir / "report.json", rep)
    md = s1_report.to_markdown(rep)
    (out_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)
    print(f"[done] {out_dir}", flush=True)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 1: one request -> Triage's first output -> draft label -> table")
    ap.add_argument("--set", choices=sorted(s1_select.SETS), default="small")
    ap.add_argument("--fake", action="store_true", help="use FakeTriage (no model call)")
    ap.add_argument("--model", default=None, help="real run only: overrides AGENT_MODEL")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests")
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    a = ap.parse_args(argv)
    if not a.fake:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    run(a.set, a.fake, a.out_root, a.splits_dir, a.model, a.limit)


if __name__ == "__main__":
    main()
