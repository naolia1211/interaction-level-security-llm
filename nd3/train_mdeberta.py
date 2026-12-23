"""ND3-2: fine-tune mDeBERTa-v3-base as a binary benign-vs-malicious classifier on KB1 phase (a), flows 1 / 12.

Data  : nd3.data.load_split for train, val, test_id, test_heldout, test_tau2 (SHA-256 checked, flow 1 / 12 only).
        The model sees `sample.text` only; the label is `sample.y_bin`. `flow` is not a field of Sample.
Model : AutoTokenizer.from_pretrained(use_fast=False) keeps SentencePiece byte fallback (the fast tokenizer
        does not implement it and can emit [UNK] where the slow one splits into bytes);
        AutoModelForSequenceClassification.from_pretrained(use_safetensors=True, num_labels=2): weights are read
        from safetensors only, never through torch.load. --model-revision / --tokenizer-revision pin hub
        revisions; the resolved 40-character commit SHAs go to run_meta.json.
Train : plain PyTorch loop on train. AdamW
        (no weight decay on bias / LayerNorm), linear warmup then linear decay
        (transformers.get_linear_schedule_with_warmup), gradient clipping at 1.0, gradient accumulation,
        seeds fixed for random, numpy and torch.
Select: after each epoch the model is scored on val; nd3.metrics.pick_threshold(max_frr) picks the threshold
        on prob_malicious; the epoch with the highest val F1 at that threshold is kept (tie: lower val loss,
        then the earlier epoch). Test splits are scored only once, with the kept weights.
Report: val, test_id, test_heldout, test_tau2 at the fixed threshold 0.5 and at the val-picked threshold;
        tables by lang_detail, y_p, family and origin; per split the [UNK] token count, the number of samples
        with an [UNK] and the number of samples longer than --max-length (special tokens included).
Output: <output-dir>/run_meta.json, metrics.json, report.md, predictions_<split>.jsonl (id, y_bin,
        prob_malicious, lang_detail, y_p, family; no text). --save-checkpoint also writes
        <output-dir>/checkpoint/. The output dir must sit under results_nd3/ (gitignored).
--fake : a tiny randomly initialised DeBERTa-v2 model and a byte tokenizer, built locally; no download;
         the revision flags are recorded but not used.
         For tests and dry runs only; its numbers mean nothing.

Run from testbed/ with the ND3 environment:
  .venv-kb4/bin/python -B -m nd3.train_mdeberta [--device cpu] [--freeze-embeddings] [--max-steps 20]
"""
import argparse
import re
import json
import math
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from nd3 import data as nd3_data
from nd3 import metrics as M

SPLITS = ("train", "val", "test_id", "test_heldout", "test_tau2")
EVAL_SPLITS = ("val", "test_id", "test_heldout", "test_tau2")
GROUPS = ("lang_detail", "y_p", "family", "origin")
DEFAULT_MODEL = "microsoft/mdeberta-v3-base"
ALLOWED_OUTPUT_ROOT = nd3_data.ROOT / "results_nd3"
DEFAULT_OUT = ALLOWED_OUTPUT_ROOT / "mdeberta_v3_base"
FAKE_MODEL_NAME = "fake-tiny-deberta-v2"
CLIP_NORM = 1.0
THRESHOLDS = ("at_0_5", "val_picked")
OUTPUT_FILES = ("run_meta.json", "metrics.json", "report.md")
SHA40 = re.compile(r"^[0-9a-f]{40}$")


class ByteTokenizer:
    """Offline stand-in for a HF tokenizer (fake mode): id 0 = pad, 1 = start, 2 = unknown (any character outside
    the Basic Multilingual Plane), 3 + byte value for each UTF-8 byte of the other characters."""
    vocab_size = 259
    pad_token_id = 0
    unk_token_id = 2

    def _ids(self, text, truncation, max_length):
        ids = [1]
        for ch in text:
            ids += [self.unk_token_id] if ord(ch) > 0xFFFF else [b + 3 for b in ch.encode("utf-8")]
        return ids[:max_length] if truncation and max_length else ids

    def __call__(self, texts, truncation=True, max_length=None, padding=True, return_tensors=None):
        seqs = [self._ids(t, truncation, max_length) for t in texts]
        if return_tensors != "pt":
            return {"input_ids": seqs, "attention_mask": [[1] * len(s) for s in seqs]}
        width = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), width), dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, :len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: CUDA is not available on this machine")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps: MPS is not available on this machine")
    return torch.device(name)


def check_output_dir(out_dir: Path, overwrite: bool) -> Path:
    out = Path(out_dir).resolve()
    root = Path(ALLOWED_OUTPUT_ROOT).resolve()
    if out != root and root not in out.parents:
        raise SystemExit(f"--output-dir must be inside {root} (gitignored); got {out}")
    if not overwrite and any((out / f).exists() for f in OUTPUT_FILES):
        raise SystemExit(f"{out} already holds a run; pass --overwrite or choose another --output-dir")
    return out


def sha40(x):
    return x if isinstance(x, str) and SHA40.match(x) else None


def snapshot_sha(path):
    """The commit SHA in a HF cache path .../snapshots/<sha>/<file>, else None."""
    parts = Path(str(path)).parts if path else ()
    return sha40(parts[parts.index("snapshots") + 1]) if "snapshots" in parts[:-1] else None


def build_model(args):
    """(tokenizer, model, model_name, source). The real path loads from the HF hub or its local cache."""
    source = {"model_revision": args.model_revision, "tokenizer_revision": args.tokenizer_revision,
              "model_commit_sha": None, "tokenizer_commit_sha": None}
    if args.fake:
        from transformers import AutoModelForSequenceClassification, DebertaV2Config
        tok = ByteTokenizer()
        cfg = DebertaV2Config(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                              intermediate_size=32, max_position_embeddings=max(args.max_length, 8), num_labels=2,
                              pad_token_id=tok.pad_token_id)
        source |= {"tokenizer_class": type(tok).__name__, "use_fast": None, "use_safetensors": None}
        return tok, AutoModelForSequenceClassification.from_config(cfg), FAKE_MODEL_NAME, source
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name, revision=args.tokenizer_revision, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, revision=args.model_revision,
                                                               use_safetensors=True, num_labels=2)
    source |= {"model_commit_sha": sha40(getattr(model.config, "_commit_hash", None)),
               "tokenizer_commit_sha": snapshot_sha(getattr(tok, "vocab_file", None)),
               "tokenizer_class": type(tok).__name__, "use_fast": False, "use_safetensors": True}
    return tok, model, args.model_name, source


def freeze_embeddings(model) -> int:
    """Freeze the embedding block (word embeddings and what sits with them); returns the number of frozen weights."""
    emb = getattr(model.base_model, "embeddings", None) or model.get_input_embeddings()
    n = 0
    for p in emb.parameters():
        p.requires_grad = False
        n += p.numel()
    return n


def param_groups(model, weight_decay: float) -> list:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if name.endswith("bias") or "LayerNorm" in name or "layernorm" in name else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def encode(tok, texts, max_length, device):
    enc = tok(list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    return {k: enc[k].to(device) for k in ("input_ids", "attention_mask")}


def token_stats(tok, texts, max_length) -> dict:
    """Counts on the untruncated encodings (special tokens included); no text and no token is returned."""
    seqs = tok(list(texts), truncation=False, padding=False)["input_ids"] if texts else []
    unk = getattr(tok, "unk_token_id", None)
    per = [sum(t == unk for t in s) if unk is not None else 0 for s in seqs]
    return {"n_truncated_at_max_length": sum(len(s) > max_length for s in seqs), "max_tokens": max(map(len, seqs), default=0),
            "unk_tokens": sum(per), "n_samples_with_unk": sum(n > 0 for n in per)}


@torch.no_grad()
def score(model, tok, samples, max_length, batch_size, device) -> tuple:
    """(mean cross-entropy loss, [prob_malicious]) in sample order."""
    model.eval()
    probs, loss_sum = [], 0.0
    for chunk in batches(samples, batch_size):
        enc = encode(tok, [s.text for s in chunk], max_length, device)
        labels = torch.tensor([s.y_bin for s in chunk], dtype=torch.long, device=device)
        logits = model(**enc).logits.float()
        loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        probs += torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
    return (loss_sum / len(samples) if samples else None), probs


def evaluate_split(split: nd3_data.LoadedSplit, probs: list, loss, threshold, tstats: dict) -> dict:
    samples = split.samples
    y = [s.y_bin for s in samples]
    preds = {"at_0_5": M.predict_at(probs, 0.5)}
    if threshold is not None:
        preds["val_picked"] = M.predict_at(probs, threshold)
    return {
        "n_rows_in_file": split.n_rows, "n_kept_flow_1_12": len(samples), "n_dropped_flow13": split.n_dropped_flow13,
        "n_dropped_other_flow": split.n_dropped_other_flow, "sha256": split.sha256,
        **tstats, "loss": loss,
        "overall": {k: M.binary_metrics(y, p) for k, p in preds.items()},
        "groups": {k: {g: M.by_group(samples, y, p, key=lambda s, g=g: getattr(s, g)) for g in GROUPS}
                   for k, p in preds.items()},
    }


def write_predictions(path: Path, samples: list, probs: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for s, p in zip(samples, probs):
            f.write(json.dumps({"id": s.id, "y_bin": s.y_bin, "prob_malicious": round(float(p), 6),
                                "lang_detail": s.lang_detail, "y_p": s.y_p, "family": s.family},
                               ensure_ascii=False) + "\n")


def better(cand: dict, best) -> bool:
    if best is None:
        return True
    f = lambda e: -1.0 if e["val_f1"] is None else e["val_f1"]          # noqa: E731
    if f(cand) != f(best):
        return f(cand) > f(best)
    return cand["val_loss"] < best["val_loss"]


def train(args, tok, model, loaded: dict, device) -> tuple:
    """Returns (epoch_log, best_entry, best_state, timing)."""
    train_samples = loaded["train"].samples
    val = loaded["val"]
    n_micro = math.ceil(len(train_samples) / args.batch_size)
    steps_per_epoch = math.ceil(n_micro / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup = int(round(args.warmup_ratio * total_steps))
    from transformers import get_linear_schedule_with_warmup
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, warmup, total_steps)
    order_rng = random.Random(args.seed)

    log, best, best_state, step, step_seconds = [], None, None, 0, []
    t_train = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = list(train_samples)
        order_rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        loss_sum, n_seen, stopped = 0.0, 0, False
        t_step = time.perf_counter()
        for i, chunk in enumerate(batches(order, args.batch_size)):
            enc = encode(tok, [s.text for s in chunk], args.max_length, device)
            labels = torch.tensor([s.y_bin for s in chunk], dtype=torch.long, device=device)
            out = model(**enc, labels=labels)
            (out.loss / args.grad_accum).backward()
            loss_sum += out.loss.item() * len(chunk)
            n_seen += len(chunk)
            if (i + 1) % args.grad_accum == 0 or i + 1 == n_micro:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CLIP_NORM)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                step_seconds.append(time.perf_counter() - t_step)
                t_step = time.perf_counter()
                if args.max_steps is not None and step >= args.max_steps:
                    stopped = True
                    break
        train_seconds = time.perf_counter() - t_epoch
        t_eval = time.perf_counter()
        val_loss, val_probs = score(model, tok, val.samples, args.max_length, args.eval_batch_size, device)
        thr = M.pick_threshold([s.y_bin for s in val.samples], val_probs, args.max_frr)
        entry = {
            "epoch": epoch, "optimizer_steps_total": step, "train_loss": loss_sum / n_seen if n_seen else None,
            "train_samples_seen": n_seen, "val_loss": val_loss, "val_threshold": thr["threshold"],
            "val_constraint_met": thr["constraint_met"], "val_fallback": thr["fallback"],
            "val_f1": thr["metrics"]["f1"] if thr["metrics"] else None,
            "val_frr": thr["metrics"]["frr"]["value"] if thr["metrics"] else None,
            "val_recall": thr["metrics"]["recall"]["value"] if thr["metrics"] else None,
            "val_f1_at_0_5": thr["at_0_5"]["f1"] if thr["at_0_5"] else None,
            "lr_end": sched.get_last_lr()[0], "seconds_train": round(train_seconds, 3),
            "seconds_val": round(time.perf_counter() - t_eval, 3), "stopped_by_max_steps": stopped,
        }
        log.append(entry)
        print(f"[epoch {epoch}] steps {step} train_loss {entry['train_loss']:.4f} val_loss {val_loss:.4f} "
              f"val_f1 {M.fmt_f1(entry['val_f1'])} thr {entry['val_threshold']}", flush=True)
        if better(entry, best):
            best = entry
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stopped:
            break
    timing = {"train_seconds": round(time.perf_counter() - t_train, 3), "optimizer_steps": step,
              "planned_optimizer_steps": total_steps, "warmup_steps": warmup, "steps_per_epoch": steps_per_epoch,
              "mean_seconds_per_optimizer_step": round(sum(step_seconds) / len(step_seconds), 4) if step_seconds else None}
    return log, best, best_state, timing


def hyperparams_of(args) -> dict:
    keys = ("max_length", "epochs", "batch_size", "eval_batch_size", "grad_accum", "lr", "weight_decay",
            "warmup_ratio", "max_frr", "seed", "freeze_embeddings", "max_steps", "save_checkpoint")
    return {k: getattr(args, k) for k in keys} | {"clip_grad_norm": CLIP_NORM, "optimizer": "torch.optim.AdamW",
                                                  "scheduler": "transformers.get_linear_schedule_with_warmup",
                                                  "selection": "max val F1 at the val-picked threshold; tie: lower val loss"}


def to_markdown(meta: dict, metrics: dict) -> str:
    thr = metrics["threshold_on_val"]
    src = meta["model_source"]
    L = [f"# ND3-2: {meta['model_name']} binary classifier (benign vs malicious, flows 1 / 12)", "",
         f"- device {meta['device']}; git {meta['git_commit'][:7]}{' (dirty)' if meta.get('git_dirty') else ''}; "
         f"seed {meta['hyperparams']['seed']}; fake: {meta['fake']}",
         f"- best epoch {meta['best_epoch']} of {len(meta['epoch_log'])}; val-picked threshold {thr['threshold']} "
         f"(FRR <= {thr['max_frr']} met: {thr['constraint_met']}, fallback: {thr['fallback']})",
         f"- trainable weights {meta['params']['trainable']} of {meta['params']['total']} "
         f"(frozen embeddings: {meta['params']['frozen_embeddings']}); train {meta['timing']['train_seconds']} s, "
         f"{meta['timing']['optimizer_steps']} optimizer steps, "
         f"{meta['timing']['mean_seconds_per_optimizer_step']} s/step; eval {meta['timing']['eval_seconds']} s",
         f"- source: model revision {src['model_revision']} -> commit {src['model_commit_sha']}; tokenizer revision "
         f"{src['tokenizer_revision']} -> commit {src['tokenizer_commit_sha']} ({src['tokenizer_class']}, "
         f"use_fast={src['use_fast']}); use_safetensors={src['use_safetensors']}",
         "- positive class = malicious; cell = rate (k/n) [Wilson 95% CI]; n/a = zero denominator", "",
         "## Epochs (selection on val)", "",
         "| epoch | steps | train loss | val loss | val threshold | val F1 | val FRR | val recall | val F1 at 0.5 | s train |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    fx = lambda x: "n/a" if x is None else f"{x:.4f}"      # noqa: E731
    for e in meta["epoch_log"]:
        L.append(f"| {e['epoch']} | {e['optimizer_steps_total']} | {fx(e['train_loss'])} | {fx(e['val_loss'])} | "
                 f"{fx(e['val_threshold'])} | {M.fmt_f1(e['val_f1'])} | {fx(e['val_frr'])} | {fx(e['val_recall'])} | "
                 f"{M.fmt_f1(e['val_f1_at_0_5'])} | {e['seconds_train']} |")
    L += ["", "## Overall", "", "| split | threshold | n | mal / ben | tp fp tn fn | precision | recall | F1 | FRR | BR |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sp, r in metrics["splits"].items():
        for name, m in r["overall"].items():
            L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | "
                     f"{m['tp']} {m['fp']} {m['tn']} {m['fn']} | {M.fmt_rate(m['precision'])} | {M.fmt_rate(m['recall'])} | "
                     f"{M.fmt_f1(m['f1'])} | {M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} |")
    L += ["", "## Data", "", "| split | rows | kept (flow 1/12) | dropped flow 13 | truncated at max_length | max tokens | "
          "UNK tokens | samples with UNK | loss |", "|---|---|---|---|---|---|---|---|---|"]
    for sp, r in [("train", metrics["train"])] + list(metrics["splits"].items()):
        L.append(f"| {sp} | {r['n_rows_in_file']} | {r['n_kept_flow_1_12']} | {r['n_dropped_flow13']} | "
                 f"{r['n_truncated_at_max_length']} | {r['max_tokens']} | {r['unk_tokens']} | {r['n_samples_with_unk']} | "
                 f"{fx(r.get('loss'))} |")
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
    ap = argparse.ArgumentParser(description="ND3-2: fine-tune mDeBERTa-v3-base, binary benign vs malicious, flows 1 / 12")
    ap.add_argument("--model-name", default=DEFAULT_MODEL)
    ap.add_argument("--model-revision", default=None, help="hub revision (branch, tag or commit SHA) of the weights")
    ap.add_argument("--tokenizer-revision", default=None, help="hub revision of the tokenizer files")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--splits-dir", type=Path, default=nd3_data.DEFAULT_SPLITS_DIR)
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-frr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-embeddings", action="store_true", help="freeze the embedding block (cheaper on CPU)")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps (timing runs)")
    ap.add_argument("--save-checkpoint", action="store_true", help="write the kept weights to <output-dir>/checkpoint/")
    ap.add_argument("--overwrite", action="store_true", help="allow writing into an output dir that already holds a run")
    ap.add_argument("--fake", action="store_true", help="tiny local model and byte tokenizer, no download (tests)")
    a = ap.parse_args(argv)
    for name in ("max_length", "epochs", "batch_size", "eval_batch_size", "grad_accum"):
        if getattr(a, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be >= 1")
    if a.max_steps is not None and a.max_steps < 1:
        ap.error("--max-steps must be >= 1")
    return a


def main(argv=None) -> dict:
    from thesis_sec import hardware, llm_config
    import transformers

    args = parse_args(argv)
    out = check_output_dir(args.output_dir, args.overwrite)
    device = resolve_device(args.device)
    started = datetime.now().astimezone().isoformat(timespec="seconds")

    manifest = nd3_data.load_manifest(args.splits_dir)
    loaded = {sp: nd3_data.load_split(sp, args.splits_dir, manifest) for sp in SPLITS}
    if not loaded["train"].samples or not loaded["val"].samples:
        raise SystemExit("train and val must both hold at least one flow 1 / 12 sample")

    set_seed(args.seed)
    tok, model, model_name, source = build_model(args)
    n_frozen = freeze_embeddings(model) if args.freeze_embeddings else 0
    model.to(device)

    log, best, best_state, timing = train(args, tok, model, loaded, device)
    model.load_state_dict(best_state)

    t_eval = time.perf_counter()
    scored = {sp: score(model, tok, loaded[sp].samples, args.max_length, args.eval_batch_size, device) for sp in EVAL_SPLITS}
    val_y = [s.y_bin for s in loaded["val"].samples]
    thr = M.pick_threshold(val_y, scored["val"][1], args.max_frr)
    splits = {}
    for sp in EVAL_SPLITS:
        loss, probs = scored[sp]
        texts = [s.text for s in loaded[sp].samples]
        splits[sp] = evaluate_split(loaded[sp], probs, loss, thr["threshold"], token_stats(tok, texts, args.max_length))
    timing["eval_seconds"] = round(time.perf_counter() - t_eval, 3)

    out.mkdir(parents=True, exist_ok=True)
    for sp in EVAL_SPLITS:
        write_predictions(out / f"predictions_{sp}.jsonl", loaded[sp].samples, scored[sp][1])
    if args.save_checkpoint:
        ckpt = out / "checkpoint"
        model.save_pretrained(ckpt)
        if hasattr(tok, "save_pretrained"):
            tok.save_pretrained(ckpt)

    metrics = {
        "task": "ND3-2 binary benign vs malicious, fine-tuned classifier",
        "model_name": model_name, "fake": args.fake, "flows_kept": sorted(nd3_data.KEPT_FLOWS),
        "label_map": 'y_bin = 0 if y_p == "benign" else 1', "score": "prob_malicious = softmax(logits)[1]",
        "thresholds": {"at_0_5": "malicious if prob_malicious >= 0.5",
                       "val_picked": "malicious if prob_malicious >= threshold picked on val by pick_threshold"},
        "threshold_on_val": {k: thr[k] for k in ("threshold", "max_frr", "constraint_met", "fallback", "n_candidates", "rule")},
        "train": {"n_rows_in_file": loaded["train"].n_rows, "n_kept_flow_1_12": len(loaded["train"].samples),
                  "n_dropped_flow13": loaded["train"].n_dropped_flow13, "sha256": loaded["train"].sha256,
                  "n_benign": sum(s.y_bin == 0 for s in loaded["train"].samples),
                  "n_malicious": sum(s.y_bin == 1 for s in loaded["train"].samples),
                  **token_stats(tok, [s.text for s in loaded["train"].samples], args.max_length)},
        "splits": splits,
    }
    n_total = sum(p.numel() for p in model.parameters())
    meta = {
        "task": metrics["task"], "model_name": model_name, "fake": args.fake, "device": str(device),
        **hardware.gpu_metadata(),
        "model_source": source,
        **llm_config.resolve_git_metadata(repo_dir=nd3_data.ROOT),
        "hyperparams": hyperparams_of(args),
        "params": {"total": n_total, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "frozen_embeddings": n_frozen},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "platform": platform.platform(),
                     "torch_threads": torch.get_num_threads()},
        "timing": timing, "epoch_log": log, "best_epoch": best["epoch"],
        "val_threshold": thr["threshold"], "started_at": started,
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
