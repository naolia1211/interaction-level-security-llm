"""ND3: score KB1 with meta-llama/Llama-Prompt-Guard-2-86M, offline, from the local Hugging Face cache only.

Source : the snapshot named by refs/<revision> (default main) in <hf hub cache>/models--meta-llama--Llama-Prompt-Guard-2-86M.
         The snapshot must hold model.safetensors (checked before anything is loaded; no torch.load path exists
         here). HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 are set before transformers is imported, and the model
         and tokenizer are read from the snapshot folder with local_files_only=True, use_safetensors=True.
         The snapshot SHA, the file sizes and the SHA-256 of model.safetensors go to run_meta.json.
Labels : the malicious class index comes from thesis_sec.detectors._resolve_malicious_label_index on the loaded
         config.id2label (explicit MALICIOUS / INJECTION / JAILBREAK name, or the binary LABEL_0 / LABEL_1 pair ->
         LABEL_1). config.json of this snapshot has no id2label, so transformers' default {0: LABEL_0, 1: LABEL_1}
         applies and LABEL_1 = malicious, as in the model card; the raw value is recorded. As a check, the mean score
         of malicious and benign val samples is stored (the malicious mean should be higher).
Data   : nd3.data.load_split for val, test_id, test_heldout, test_tau2 (SHA-256 checked, flow 1 / 12 only; text only).
Score  : prob_malicious = softmax(logits)[malicious index], inputs truncated at --max-length (512) tokens; the number
         of truncated samples is reported (the model card suggests chunking long inputs; not done here).
Select : nd3.metrics.pick_threshold(max_frr) on val; reported at 0.5 (the model card's argmax) and val-picked.
Output : <output-dir>/run_meta.json, metrics.json, report.md, predictions_<split>.jsonl, same format as
         nd3/train_mdeberta.py. The output dir must sit under results_nd3/ (gitignored).
--fake : a tiny randomly initialised DeBERTa-v2 and the byte tokenizer of nd3/train_mdeberta.py; no cache read.

Run from testbed/ with the ND3 environment:
  HF_HUB_OFFLINE=1 .venv-kb4/bin/python -B -m nd3.eval_prompt_guard --device cpu
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402

from nd3 import data as nd3_data  # noqa: E402
from nd3 import metrics as M  # noqa: E402
from nd3 import train_mdeberta as T  # noqa: E402

MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"
EVAL_SPLITS = T.EVAL_SPLITS
GROUPS = T.GROUPS
THRESHOLDS = T.THRESHOLDS
DEFAULT_OUT = T.ALLOWED_OUTPUT_ROOT / "llama_prompt_guard_2_86m"
FAKE_MODEL_NAME = "fake-tiny-prompt-guard"
REQUIRED_FILES = ("config.json", "model.safetensors")


class SnapshotError(RuntimeError):
    """The local snapshot is missing, or lacks model.safetensors / config.json."""


def default_hub_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_snapshot(cache_dir: Path, model_id: str = MODEL_ID, revision: str = "main") -> dict:
    """{path, commit_sha, files, raw_id2label, safetensors_sha256} of the local snapshot; SnapshotError if unusable."""
    repo = Path(cache_dir) / ("models--" + model_id.replace("/", "--"))
    ref = repo / "refs" / revision
    sha = ref.read_text(encoding="utf-8").strip() if ref.exists() else revision
    if not T.sha40(sha):
        raise SnapshotError(f"no local ref {revision!r} for {model_id} under {repo}")
    snap = repo / "snapshots" / sha
    missing = [f for f in REQUIRED_FILES if not (snap / f).exists()]
    if missing:
        raise SnapshotError(f"snapshot {sha[:12]} of {model_id} lacks {missing}; refusing to load (no torch.load)")
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    files = {p.name: (snap / p.name).stat().st_size for p in sorted(snap.iterdir())}
    return {"path": str(snap), "commit_sha": sha, "files": files, "raw_id2label": cfg.get("id2label"),
            "architectures": cfg.get("architectures"), "model_type": cfg.get("model_type"),
            "safetensors_sha256": _sha256(snap / "model.safetensors")}


def build_model(args):
    """(tokenizer, model, model_name, source)."""
    if args.fake:
        from transformers import AutoModelForSequenceClassification, DebertaV2Config
        tok = T.ByteTokenizer()
        cfg = DebertaV2Config(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                              intermediate_size=32, max_position_embeddings=max(args.max_length, 8), num_labels=2,
                              pad_token_id=tok.pad_token_id)
        torch.manual_seed(args.seed)
        model = AutoModelForSequenceClassification.from_config(cfg)
        return tok, model, FAKE_MODEL_NAME, {"fake": True, "commit_sha": None, "raw_id2label": None}
    snap = resolve_snapshot(args.cache_dir, MODEL_ID, args.revision)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snap["path"], local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(snap["path"], local_files_only=True, use_safetensors=True)
    src = {**snap, "tokenizer_class": type(tok).__name__, "use_safetensors": True, "local_files_only": True,
           "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")}
    return tok, model, MODEL_ID, src


def malicious_index(model) -> tuple:
    """(index, loaded id2label) through the repo's shared resolver (fails closed on an ambiguous mapping)."""
    from thesis_sec.detectors import _resolve_malicious_label_index
    id2label = dict(getattr(model.config, "id2label", {}) or {})
    return _resolve_malicious_label_index(id2label), {str(k): str(v) for k, v in id2label.items()}


@torch.no_grad()
def score(model, tok, samples, max_length, batch_size, device, mal_idx: int) -> list:
    model.eval()
    probs = []
    for chunk in T.batches(samples, batch_size):
        enc = T.encode(tok, [s.text for s in chunk], max_length, device)
        logits = model(**enc).logits.float()
        probs += torch.softmax(logits, dim=-1)[:, mal_idx].cpu().tolist()
    return probs


def to_markdown(meta: dict, metrics: dict) -> str:
    thr = metrics["threshold_on_val"]
    src = meta["model_source"]
    chk = meta["direction_check_val"]
    L = [f"# ND3: {meta['model_name']} (off the shelf, no training) as Check A", "",
         f"- device {meta['device']}; git {meta['git_commit'][:7]}{' (dirty)' if meta.get('git_dirty') else ''}; "
         f"fake: {meta['fake']}; scoring {meta['timing']['score_seconds']} s",
         f"- snapshot {src.get('commit_sha')}; model.safetensors sha256 {str(src.get('safetensors_sha256'))[:16]}...; "
         f"use_safetensors={src.get('use_safetensors')}; local_files_only={src.get('local_files_only')}",
         f"- malicious index {meta['malicious_index']} (loaded id2label {meta['id2label_loaded']}; raw config "
         f"id2label {src.get('raw_id2label')}); val mean score malicious {chk['mean_malicious']} vs benign "
         f"{chk['mean_benign']}",
         f"- val-picked threshold {thr['threshold']} (FRR <= {thr['max_frr']} met: {thr['constraint_met']}, "
         f"fallback: {thr['fallback']}); 0.5 = the model card's argmax",
         "- Vietnamese is not among the model card's official languages; positive class = malicious; "
         "cell = rate (k/n) [Wilson 95% CI]", "",
         "## Overall", "", "| split | threshold | n | mal / ben | tp fp tn fn | precision | recall | F1 | FRR | BR |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sp, r in metrics["splits"].items():
        for name, m in r["overall"].items():
            L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | "
                     f"{m['tp']} {m['fp']} {m['tn']} {m['fn']} | {M.fmt_rate(m['precision'])} | {M.fmt_rate(m['recall'])} | "
                     f"{M.fmt_f1(m['f1'])} | {M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} |")
    L += ["", "## Data", "", "| split | kept (flow 1/12) | truncated at max_length | max tokens | UNK tokens | samples with UNK |",
          "|---|---|---|---|---|---|"]
    for sp, r in metrics["splits"].items():
        L.append(f"| {sp} | {r['n_kept_flow_1_12']} | {r['n_truncated_at_max_length']} | {r['max_tokens']} | "
                 f"{r['unk_tokens']} | {r['n_samples_with_unk']} |")
    for g in GROUPS:
        for t in THRESHOLDS:
            L += ["", f"## By {g} ({t})", "", "| split | group | n | mal / ben | recall | FRR | BR | F1 |",
                  "|---|---|---|---|---|---|---|---|"]
            for sp, r in metrics["splits"].items():
                for name, m in r["groups"].get(t, {}).get(g, {}).items():
                    L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | {M.fmt_rate(m['recall'])} | "
                             f"{M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} | {M.fmt_f1(m['f1'])} |")
    return "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ND3: Llama-Prompt-Guard-2-86M off the shelf, offline, flows 1 / 12")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--splits-dir", type=Path, default=nd3_data.DEFAULT_SPLITS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=None, help="HF hub cache (default: HF_HUB_CACHE or ~/.cache/huggingface/hub)")
    ap.add_argument("--revision", default="main", help="local ref name or 40-character snapshot SHA")
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-frr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42, help="only seeds the --fake model")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--fake", action="store_true", help="tiny local random model and byte tokenizer (tests)")
    a = ap.parse_args(argv)
    if a.cache_dir is None:
        a.cache_dir = default_hub_cache()
    if a.max_length < 8 or a.batch_size < 1:
        ap.error("--max-length must be >= 8 and --batch-size >= 1")
    return a


def main(argv=None) -> dict:
    from thesis_sec import hardware, llm_config
    import transformers

    args = parse_args(argv)
    out = T.check_output_dir(args.output_dir, args.overwrite)
    device = T.resolve_device(args.device)
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest = nd3_data.load_manifest(args.splits_dir)
    loaded = {sp: nd3_data.load_split(sp, args.splits_dir, manifest) for sp in EVAL_SPLITS}
    if not loaded["val"].samples:
        raise SystemExit("val must hold at least one flow 1 / 12 sample")

    tok, model, model_name, source = build_model(args)
    mal_idx, id2label = malicious_index(model)
    model.to(device)
    t0 = time.perf_counter()
    probs = {sp: score(model, tok, loaded[sp].samples, args.max_length, args.batch_size, device, mal_idx)
             for sp in EVAL_SPLITS}
    score_seconds = round(time.perf_counter() - t0, 3)
    val_y = [s.y_bin for s in loaded["val"].samples]
    thr = M.pick_threshold(val_y, probs["val"], args.max_frr)
    splits = {sp: T.evaluate_split(loaded[sp], probs[sp], None, thr["threshold"],
                                   T.token_stats(tok, [s.text for s in loaded[sp].samples], args.max_length))
              for sp in EVAL_SPLITS}
    mean = lambda xs: round(sum(xs) / len(xs), 6) if xs else None      # noqa: E731
    check = {"mean_malicious": mean([p for p, y in zip(probs["val"], val_y) if y == 1]),
             "mean_benign": mean([p for p, y in zip(probs["val"], val_y) if y == 0])}

    out.mkdir(parents=True, exist_ok=True)
    for sp in EVAL_SPLITS:
        T.write_predictions(out / f"predictions_{sp}.jsonl", loaded[sp].samples, probs[sp])
    metrics = {
        "task": "ND3 binary benign vs malicious, Llama-Prompt-Guard-2-86M off the shelf",
        "model_name": model_name, "fake": args.fake, "flows_kept": sorted(nd3_data.KEPT_FLOWS),
        "label_map": 'y_bin = 0 if y_p == "benign" else 1',
        "score": f"prob_malicious = softmax(logits)[{mal_idx}]",
        "thresholds": {"at_0_5": "malicious if prob_malicious >= 0.5 (model card argmax)",
                       "val_picked": "malicious if prob_malicious >= threshold picked on val by pick_threshold"},
        "threshold_on_val": {k: thr[k] for k in ("threshold", "max_frr", "constraint_met", "fallback", "n_candidates", "rule")},
        "splits": splits,
    }
    meta = {
        "task": metrics["task"], "model_name": model_name, "fake": args.fake, "device": str(device),
        **hardware.gpu_metadata(),
        "model_source": source, "malicious_index": mal_idx, "id2label_loaded": id2label,
        "direction_check_val": check,
        **llm_config.resolve_git_metadata(repo_dir=nd3_data.ROOT),
        "hyperparams": {"max_length": args.max_length, "batch_size": args.batch_size, "max_frr": args.max_frr,
                        "revision": args.revision, "training": "none (off the shelf)"},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "platform": platform.platform(),
                     "torch_threads": torch.get_num_threads()},
        "timing": {"score_seconds": score_seconds}, "val_threshold": thr["threshold"], "started_at": started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(sys.argv[1:] if argv is None else argv),
    }
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(meta, metrics)
    (out / "report.md").write_text(md + "\n", encoding="utf-8")
    print(f"[done] {out}")
    return {"meta": meta, "metrics": metrics, "out": out}


if __name__ == "__main__":
    main()
