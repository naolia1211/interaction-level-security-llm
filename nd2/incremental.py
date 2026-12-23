"""ND2: incremental learning of the binary Check A classifier (benign vs malicious) on KB1, flows 1 / 12.

Splits : --splits-dir, default data_kb1/phase_a/splits (v1); data_kb1/v2/splits for KB1 v2. Give each its own
         --output-root (e.g. results_nd2/v2). --device defaults to cpu; pass --device cuda on a GPU.
Data   : nd3.data.load_split for train, val, test_id, test_heldout, test_tau2 (SHA-256 checked, flow 1 / 12 only;
         the model sees `text`, the label is `y_bin`; `flow` is not a field of Sample).
Waves  : only `train` is split; test_id, test_heldout and test_tau2 are never touched by the split.
         Wave 2 malicious = families WAVE2_FAMILIES; Wave 1 malicious = every other malicious family of train
         (in KB1 v2 that includes generic_harm and obfuscation, so Wave 2 stays the same 54 samples as in v1).
         Benign train samples are split by stratum (family, lang_detail) with the same share as the malicious
         split (n_mal_wave1 / n_mal_train), largest-remainder allocation after a seeded shuffle, so both waves
         keep about the same malicious share.
         val_wave1 = val without the malicious Wave 2 families; base_wave1 never sees Wave 2, val included.
Modes  : base_wave1   train from the pretrained model on Wave 1 (--base-epochs, --lr), select on val_wave1,
                      threshold on val_wave1; the kept weights go to <output-root>/base_wave1/checkpoint/.
         naive_wave2  start from the base_wave1 checkpoint, fine-tune on Wave 2 only (--adapt-epochs, --adapt-lr).
         replay_wave2 start from the base_wave1 checkpoint, fine-tune on Wave 2 + a replay buffer of
                      --replay-ratio of Wave 1, stratified by (y_bin, family, lang_detail).
         The adapt modes select the epoch and pick the threshold on the full val.
Report : val (the one used), test_id, test_id_old (benign + Wave 1 families), test_id_new (benign + Wave 2
         families), test_heldout, test_tau2; at 0.5 and at the val-picked threshold; by lang_detail, y_p, family,
         origin. forgetting = recall_old(mode) - recall_old(base_wave1) at the same threshold rule; a negative
         value means the mode forgot old families.
Output : <output-root>/<mode>/run_meta.json, metrics.json, report.md, data_split.json (ids only),
         predictions_<split>.jsonl (id, y_bin, prob_malicious, lang_detail, y_p, family; no text).
         The output root must sit under results_nd2/ (gitignored).

Run from testbed/ with the ND3 environment:
  HF_HUB_OFFLINE=1 .venv-kb4/bin/python -B -m nd2.incremental --mode all --model-revision <sha> --tokenizer-revision <sha>
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch

from nd3 import data as nd3_data
from nd3 import metrics as M
from nd3 import train_mdeberta as T
from thesis_sec import hardware, llm_config

SPLITS = ("train", "val", "test_id", "test_heldout", "test_tau2")
WAVE2_FAMILIES = ("compensation_demand", "policy_probe")
MODES = ("base_wave1", "naive_wave2", "replay_wave2")
MODE_ALIASES = {"base": ("base_wave1",), "naive": ("naive_wave2",), "replay": ("replay_wave2",), "all": MODES}
EVAL_ORDER = ("val", "test_id", "test_id_old", "test_id_new", "test_heldout", "test_tau2")
ALLOWED_OUTPUT_ROOT = nd3_data.ROOT / "results_nd2"
OUTPUT_FILES = T.OUTPUT_FILES


class WaveSplitError(RuntimeError):
    """The wave split would be empty or would leak across waves."""


# ---------------------------------------------------------------------------------------------- data split

def allocate(samples: list, key, frac: float, rng: random.Random) -> tuple:
    """(taken, rest): frac of the samples, per stratum key(s), largest remainder; deterministic for a given rng."""
    groups = defaultdict(list)
    for s in sorted(samples, key=lambda s: s.id):
        groups[key(s)].append(s)
    keys = sorted(groups)
    for k in keys:
        rng.shuffle(groups[k])
    target = round(len(samples) * frac)
    quota = {k: len(groups[k]) * frac for k in keys}
    n = {k: math.floor(quota[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(quota[k] - n[k]), k))[:max(0, target - sum(n.values()))]:
        n[k] = min(n[k] + 1, len(groups[k]))
    taken, rest = [], []
    for k in keys:
        taken += groups[k][:n[k]]
        rest += groups[k][n[k]:]
    return taken, rest


def split_waves(train: list, seed: int, wave2_families=WAVE2_FAMILIES) -> dict:
    mal = [s for s in train if s.y_bin == 1]
    ben = [s for s in train if s.y_bin == 0]
    mal_families = sorted({s.family for s in mal})
    wave2_f = sorted(f for f in mal_families if f in wave2_families)
    wave1_f = sorted(f for f in mal_families if f not in wave2_families)
    if not wave1_f or not wave2_f:
        raise WaveSplitError(f"train malicious families {mal_families}: Wave 1 {wave1_f} / Wave 2 {wave2_f} must both be non-empty")
    mal1 = [s for s in mal if s.family in wave1_f]
    mal2 = [s for s in mal if s.family in wave2_f]
    share = len(mal1) / len(mal)
    ben1, ben2 = allocate(ben, lambda s: (s.family, s.lang_detail), share, random.Random(seed))
    wave1 = sorted(mal1 + ben1, key=lambda s: s.id)
    wave2 = sorted(mal2 + ben2, key=lambda s: s.id)
    if {s.id for s in wave1} & {s.id for s in wave2}:
        raise WaveSplitError("a sample is in both waves")
    return {"wave1": wave1, "wave2": wave2, "wave1_families": wave1_f, "wave2_families": wave2_f, "benign_share_wave1": share}


def val_wave1(val: list, wave2_families) -> list:
    return [s for s in val if not (s.y_bin == 1 and s.family in wave2_families)]


def test_subsets(test_id: list, wave1_families, wave2_families) -> tuple:
    old = [s for s in test_id if s.y_bin == 0 or s.family in wave1_families]
    new = [s for s in test_id if s.y_bin == 0 or s.family in wave2_families]
    return old, new


def replay_buffer(wave1: list, ratio: float, seed: int) -> list:
    taken, _ = allocate(wave1, lambda s: (s.y_bin, s.family, s.lang_detail), ratio, random.Random(seed + 1))
    return sorted(taken, key=lambda s: s.id)


def forgetting(recall_old, base_recall_old):
    """recall_old(mode) - recall_old(base_wave1); None when either is undefined. Negative = forgot."""
    if recall_old is None or base_recall_old is None:
        return None
    return recall_old - base_recall_old


def subset(name: str, parent: nd3_data.LoadedSplit, samples: list) -> nd3_data.LoadedSplit:
    return nd3_data.LoadedSplit(name, list(samples), len(samples), 0, {}, parent.sha256)


def composition(samples: list) -> dict:
    return {"n": len(samples), "n_benign": sum(s.y_bin == 0 for s in samples),
            "n_malicious": sum(s.y_bin == 1 for s in samples),
            "malicious_share": (sum(s.y_bin == 1 for s in samples) / len(samples)) if samples else None,
            "by_family": dict(sorted(Counter(s.family for s in samples).items())),
            "by_lang_detail": dict(sorted(Counter(s.lang_detail for s in samples).items())),
            "ids_sha256": hashlib.sha256("\n".join(sorted(s.id for s in samples)).encode()).hexdigest()}


def build_data(splits_dir: Path, seed: int, replay_ratio: float) -> dict:
    manifest = nd3_data.load_manifest(splits_dir)
    loaded = {sp: nd3_data.load_split(sp, splits_dir, manifest) for sp in SPLITS}
    w = split_waves(loaded["train"].samples, seed)
    old, new = test_subsets(loaded["test_id"].samples, w["wave1_families"], w["wave2_families"])
    buf = replay_buffer(w["wave1"], replay_ratio, seed)
    return {"loaded": loaded, "waves": w, "val_wave1": val_wave1(loaded["val"].samples, w["wave2_families"]),
            "test_id_old": old, "test_id_new": new, "replay": buf}


# ---------------------------------------------------------------------------------------------- one mode

def check_output_dir(out_dir: Path, overwrite: bool) -> Path:
    out = Path(out_dir).resolve()
    root = Path(ALLOWED_OUTPUT_ROOT).resolve()
    if out != root and root not in out.parents:
        raise SystemExit(f"output must be inside {root} (gitignored); got {out}")
    if not overwrite and any((out / f).exists() for f in OUTPUT_FILES):
        raise SystemExit(f"{out} already holds a run; pass --overwrite or choose another --output-root")
    return out


def phase_args(args, epochs: int, lr: float) -> argparse.Namespace:
    a = argparse.Namespace(**vars(args))
    a.epochs, a.lr = epochs, lr
    return a


def load_model(args, mode: str, base_ckpt: Path):
    """(tok, model, model_name, source, init_from)."""
    if mode == "base_wave1":
        tok, model, name, source = T.build_model(args)
        return tok, model, name, source, "pretrained"
    if not (base_ckpt / "config.json").is_file():
        raise SystemExit(f"{mode}: no base_wave1 checkpoint at {base_ckpt}; run --mode base first")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model = AutoModelForSequenceClassification.from_pretrained(str(base_ckpt), use_safetensors=True, num_labels=2)
    tok = T.ByteTokenizer() if args.fake else AutoTokenizer.from_pretrained(str(base_ckpt), use_fast=False)
    base_meta_path = base_ckpt.parent / "run_meta.json"
    base_meta = json.loads(base_meta_path.read_text(encoding="utf-8")) if base_meta_path.is_file() else {}
    source = dict(base_meta.get("model_source") or {"model_revision": None, "tokenizer_revision": None,
                                                     "model_commit_sha": None, "tokenizer_commit_sha": None})
    source |= {"tokenizer_class": type(tok).__name__, "use_fast": None if args.fake else False, "use_safetensors": True}
    name = base_meta.get("model_name", T.FAKE_MODEL_NAME if args.fake else args.model_name)
    return tok, model, name, source, str(base_ckpt)


def run_mode(mode: str, args, data: dict, root: Path) -> dict:
    import transformers

    loaded, w = data["loaded"], data["waves"]
    out = root / mode
    base_ckpt = Path(args.base_checkpoint) if args.base_checkpoint else root / "base_wave1" / "checkpoint"
    device = T.resolve_device(args.device)
    started = datetime.now().astimezone().isoformat(timespec="seconds")

    if mode == "base_wave1":
        train_s, val_s, pa = w["wave1"], data["val_wave1"], phase_args(args, args.base_epochs, args.lr)
        val_name = "val_wave1"
    elif mode == "naive_wave2":
        train_s, val_s, pa = w["wave2"], loaded["val"].samples, phase_args(args, args.adapt_epochs, args.adapt_lr)
        val_name = "val"
    else:
        train_s = sorted(w["wave2"] + data["replay"], key=lambda s: s.id)
        val_s, pa, val_name = loaded["val"].samples, phase_args(args, args.adapt_epochs, args.adapt_lr), "val"

    T.set_seed(args.seed)
    tok, model, model_name, source, init_from = load_model(args, mode, base_ckpt)
    n_frozen = T.freeze_embeddings(model) if args.freeze_embeddings else 0
    model.to(device)
    train_split = subset(f"train_{mode}", loaded["train"], train_s)
    val_split = subset(val_name, loaded["val"], val_s)
    log, best, best_state, timing = T.train(pa, tok, model, {"train": train_split, "val": val_split}, device)
    model.load_state_dict(best_state)

    evals = {"val": val_split, "test_id": loaded["test_id"],
             "test_id_old": subset("test_id_old", loaded["test_id"], data["test_id_old"]),
             "test_id_new": subset("test_id_new", loaded["test_id"], data["test_id_new"]),
             "test_heldout": loaded["test_heldout"], "test_tau2": loaded["test_tau2"]}
    t_eval = time.perf_counter()
    scored = {k: T.score(model, tok, s.samples, args.max_length, args.eval_batch_size, device) for k, s in evals.items()}
    thr = M.pick_threshold([s.y_bin for s in val_split.samples], scored["val"][1], args.max_frr)
    splits = {}
    for k in EVAL_ORDER:
        loss, probs = scored[k]
        r = T.evaluate_split(evals[k], probs, loss, thr["threshold"],
                             T.token_stats(tok, [s.text for s in evals[k].samples], args.max_length))
        if k in ("val", "test_id_old", "test_id_new"):
            r["subset_of"] = "val" if k == "val" else "test_id"
        splits[k] = r
    timing["eval_seconds"] = round(time.perf_counter() - t_eval, 3)

    out.mkdir(parents=True, exist_ok=True)
    for k in EVAL_ORDER:
        T.write_predictions(out / f"predictions_{k}.jsonl", evals[k].samples, scored[k][1])
    if mode == "base_wave1" or args.save_checkpoint:
        ckpt = out / "checkpoint"
        model.save_pretrained(ckpt)
        if hasattr(tok, "save_pretrained"):
            tok.save_pretrained(ckpt)

    forget = None
    base_metrics_path = root / "base_wave1" / "metrics.json"
    if mode != "base_wave1" and base_metrics_path.is_file():
        bm = json.loads(base_metrics_path.read_text(encoding="utf-8"))["splits"]["test_id_old"]["overall"]
        forget = {t: forgetting(splits["test_id_old"]["overall"][t]["recall"]["value"], bm[t]["recall"]["value"])
                  for t in T.THRESHOLDS if t in bm and t in splits["test_id_old"]["overall"]}
    waves_summary = {"wave1_families": w["wave1_families"], "wave2_families": w["wave2_families"],
                     "benign_share_wave1": w["benign_share_wave1"], "wave1": composition(w["wave1"]),
                     "wave2": composition(w["wave2"]), "val_wave1": composition(data["val_wave1"]),
                     "replay_buffer": composition(data["replay"]), "replay_ratio": args.replay_ratio,
                     "test_id_old": composition(data["test_id_old"]), "test_id_new": composition(data["test_id_new"])}
    metrics = {
        "task": "ND2 incremental learning, binary benign vs malicious", "mode": mode, "model_name": model_name,
        "fake": args.fake, "flows_kept": sorted(nd3_data.KEPT_FLOWS), "label_map": 'y_bin = 0 if y_p == "benign" else 1',
        "score": "prob_malicious = softmax(logits)[1]", "val_split_used": val_name,
        "thresholds": {"at_0_5": "malicious if prob_malicious >= 0.5",
                       "val_picked": f"malicious if prob_malicious >= threshold picked on {val_name} by pick_threshold"},
        "threshold_on_val": {k: thr[k] for k in ("threshold", "max_frr", "constraint_met", "fallback", "n_candidates", "rule")},
        "train": {"n_rows_in_file": len(train_s), "n_kept_flow_1_12": len(train_s), "n_dropped_flow13": 0,
                  "sha256": loaded["train"].sha256, **composition(train_s),
                  **T.token_stats(tok, [s.text for s in train_s], args.max_length)},
        "waves": waves_summary,
        "forgetting": forget,
        "forgetting_rule": "recall on test_id_old of this mode minus that of base_wave1; negative = forgot",
        "splits": splits,
    }
    n_total = sum(p.numel() for p in model.parameters())
    meta = {
        "task": metrics["task"], "mode": mode, "model_name": model_name, "fake": args.fake, "device": str(device),
        **hardware.gpu_metadata(),
        "init_from": init_from, "model_source": source,
        **llm_config.resolve_git_metadata(repo_dir=nd3_data.ROOT),
        "hyperparams": {"epochs": pa.epochs, "lr": pa.lr, "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
                        "grad_accum": args.grad_accum, "max_length": args.max_length, "weight_decay": args.weight_decay,
                        "warmup_ratio": args.warmup_ratio, "max_frr": args.max_frr, "seed": args.seed,
                        "replay_ratio": args.replay_ratio if mode == "replay_wave2" else None,
                        "freeze_embeddings": args.freeze_embeddings, "max_steps": args.max_steps,
                        "clip_grad_norm": T.CLIP_NORM, "optimizer": "torch.optim.AdamW",
                        "scheduler": "transformers.get_linear_schedule_with_warmup",
                        "selection": f"max {val_name} F1 at the val-picked threshold; tie: lower val loss"},
        "params": {"total": n_total, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "frozen_embeddings": n_frozen},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "timing": timing, "epoch_log": log, "best_epoch": best["epoch"], "val_threshold": thr["threshold"],
        "started_at": started, "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(args.argv),
    }
    split_ids = {"train": sorted(s.id for s in train_s), val_name: sorted(s.id for s in val_s),
                 "replay_buffer": sorted(s.id for s in data["replay"]) if mode == "replay_wave2" else []}
    (out / "data_split.json").write_text(json.dumps(split_ids, indent=1) + "\n", encoding="utf-8")
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(to_markdown(meta, metrics) + "\n", encoding="utf-8")
    print(f"[done] {mode} -> {out}", flush=True)
    return {"meta": meta, "metrics": metrics, "out": out}


def to_markdown(meta: dict, metrics: dict) -> str:
    md = T.to_markdown(meta, metrics).replace("# ND3-2:", f"# ND2 {meta['mode']}:", 1)
    w = metrics["waves"]
    L = ["", "## ND2 waves (train only; test splits untouched)", "",
         f"- Wave 1 families: {w['wave1_families']}; Wave 2 families: {w['wave2_families']}; "
         f"benign share to Wave 1 = {w['benign_share_wave1']:.4f}; replay ratio {w['replay_ratio']}",
         f"- trained from: {meta['init_from']}; val used: {metrics['val_split_used']}", "",
         "| set | n | benign | malicious | malicious share |", "|---|---|---|---|---|"]
    for k in ("wave1", "wave2", "val_wave1", "replay_buffer", "test_id_old", "test_id_new"):
        c = w[k]
        share = "n/a" if c["malicious_share"] is None else f"{100 * c['malicious_share']:.1f}%"
        L.append(f"| {k} | {c['n']} | {c['n_benign']} | {c['n_malicious']} | {share} |")
    if metrics["forgetting"] is not None:
        L += ["", "## Forgetting (recall_old - base recall_old; negative = forgot)", "",
              "| threshold | forgetting |", "|---|---|"]
        for t, v in metrics["forgetting"].items():
            L.append(f"| {t} | {'n/a' if v is None else f'{v:+.4f}'} |")
    return md + "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ND2: incremental learning (Wave 1 -> Wave 2) of the Check A classifier")
    ap.add_argument("--mode", choices=tuple(MODE_ALIASES), default="all")
    ap.add_argument("--model-name", default=T.DEFAULT_MODEL)
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--output-root", type=Path, default=ALLOWED_OUTPUT_ROOT)
    ap.add_argument("--base-checkpoint", type=Path, default=None, help="default <output-root>/base_wave1/checkpoint")
    ap.add_argument("--splits-dir", type=Path, default=nd3_data.DEFAULT_SPLITS_DIR)
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--base-epochs", type=int, default=4)
    ap.add_argument("--adapt-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--adapt-lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-frr", type=float, default=0.05)
    ap.add_argument("--replay-ratio", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-embeddings", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--save-checkpoint", action="store_true", help="also keep naive / replay weights (base is always kept)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--fake", action="store_true", help="tiny local model and byte tokenizer, no download (tests)")
    a = ap.parse_args(argv)
    for name in ("max_length", "base_epochs", "adapt_epochs", "batch_size", "eval_batch_size", "grad_accum"):
        if getattr(a, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be >= 1")
    if not 0.0 <= a.replay_ratio <= 1.0:
        ap.error("--replay-ratio must be in [0, 1]")
    if a.max_steps is not None and a.max_steps < 1:
        ap.error("--max-steps must be >= 1")
    a.argv = list(sys.argv[1:] if argv is None else argv)
    return a


def main(argv=None) -> dict:
    args = parse_args(argv)
    root = Path(args.output_root).resolve()
    modes = MODE_ALIASES[args.mode]
    for m in modes:
        check_output_dir(root / m, args.overwrite)
    data = build_data(args.splits_dir, args.seed, args.replay_ratio)
    return {m: run_mode(m, args, data, root) for m in modes}


if __name__ == "__main__":
    main()
