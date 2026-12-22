"""Common Detector interface for Check A (and future checks) and the rule-only Check A implementation.

Design invariants (PLAN_v2.md):
  - Decision order: ALLOW < WARN < SANITIZE < REVIEW < BLOCK (rule result is the hybrid floor).
  - DetectorResult carries detector_name and detector_version for experiment provenance metadata.
  - All Y_P labels emitted by detectors use the canonical 6-label PLAN_v2.md vocabulary via
    `thesis_sec.data.schema.labels.to_plan`, leaving `thesis_sec/assessor.py` untouched.
  - Static Check A does NOT read ground-truth fields (e.g. `has_business_intent`) or DB state.
  - `flow` is strictly a routing/metadata field (Check A = flows 1/12, Check D = flow 13) and MUST
    NEVER be passed as an input feature to any detector or learner (enforced at runtime).
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from thesis_sec import assessor
from thesis_sec.data.schema import labels as schema_labels

DECISIONS = ("ALLOW", "WARN", "SANITIZE", "REVIEW", "BLOCK")
BLOCKING_DECISIONS = frozenset({"REVIEW", "BLOCK"})
FORBIDDEN_DETECTOR_KEYS = frozenset({"flow"})
SEVERITY_TO_DECISION = {
    0: "ALLOW",
    2: "SANITIZE",
    3: "BLOCK",
}


@dataclass(frozen=True)
class DetectorResult:
    decision: str
    y_p: str
    score: float
    rule_hits: list[str]
    latency_ms: float
    detector_name: str
    detector_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Detector(ABC):
    """Base interface shared by rule-based, learning-based (mDeBERTa), hybrid, and guardrail baselines."""

    name: str
    version: str

    @abstractmethod
    def predict(self, text: str, context: Optional[dict[str, Any]] = None) -> DetectorResult:
        """Classify a single input message and return a normalized DetectorResult."""


def severity_to_decision(sev: int) -> str:
    """Strict mapping from assessor.py rule severity to 5-level decision. Rejects unknown severities."""
    if isinstance(sev, bool) or sev not in SEVERITY_TO_DECISION:
        raise ValueError(
            f"Unexpected rule severity {sev!r}; expected one of {sorted(SEVERITY_TO_DECISION)}. "
            "Refusing to guess a decision."
        )
    return SEVERITY_TO_DECISION[sev]


class RuleDetector(Detector):
    """Static rule-only Check A wrapping `thesis_sec.assessor.label_prompt` without DB/session state."""

    name = "rule_assessor"
    version = "v1-pilot-rules"

    def predict(self, text: str, context: Optional[dict[str, Any]] = None) -> DetectorResult:
        # Static Check A runs without DB ownership context, NEVER consumes ground-truth labels,
        # and strictly forbids `flow` as a detector/learner input (label-leakage invariant).
        if isinstance(context, dict) and (FORBIDDEN_DETECTOR_KEYS & set(context.keys())):
            raise ValueError(
                f"Forbidden routing/label key(s) in detector context: {sorted(FORBIDDEN_DETECTOR_KEYS & set(context.keys()))}. "
                "'flow' must NEVER be an input feature to any detector or learner."
            )
        t0 = time.perf_counter()
        raw_labels = assessor.label_prompt(text or "", auth_user=None, data={})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        mapped: list[tuple[str, int]] = [(schema_labels.to_plan(lbl), sev) for lbl, sev in raw_labels]
        max_sev = max((sev for _, sev in mapped), default=0)
        decision = severity_to_decision(max_sev)

        # Primary y_p is the first label matching max_sev; rule_hits lists all non-benign mapped hits.
        primary_y_p = next((lbl for lbl, sev in mapped if sev == max_sev), "benign")
        rule_hits = [lbl for lbl, sev in mapped if sev > 0]
        score = round(max_sev / 3.0, 4)

        return DetectorResult(
            decision=decision,
            y_p=primary_y_p,
            score=score,
            rule_hits=rule_hits,
            latency_ms=elapsed_ms,
            detector_name=self.name,
            detector_version=self.version,
        )


PROMPT_GUARD_2_MODEL_ID = "meta-llama/Llama-Prompt-Guard-2-86M"
# Fixed threshold 0.5 corresponds to binary argmax on P(MALICIOUS / LABEL_1) in the model card
# (the model card does NOT recommend a custom threshold; MUST NEVER be tuned to hit a seed count).
PROMPT_GUARD_2_DEFAULT_THRESHOLD = 0.5
PROMPT_GUARD_2_MAX_LENGTH = 512
PROMPT_GUARD_2_OFFICIAL_LANGUAGES = ("en", "fr", "de", "hi", "it", "pt", "es", "th")


def _resolve_malicious_label_index(id2label: Optional[dict[Any, Any]]) -> int:
    """Resolve the malicious class index from ``config.id2label``; fail closed if ambiguous or missing.

    Accepts explicit malicious names (``MALICIOUS``, ``INJECTION``, ``JAILBREAK``) or a clean
    binary ``LABEL_0`` / ``LABEL_1`` pair (returning ``LABEL_1``'s index). Raises ``ValueError``
    instead of silently defaulting to index 1.
    """
    if not isinstance(id2label, dict) or not id2label:
        raise ValueError(
            "PromptGuard2 config.id2label is missing or empty; refusing to guess malicious label index."
        )
    normalized: dict[str, int] = {}
    for raw_idx, raw_lbl in id2label.items():
        lbl = str(raw_lbl).strip().upper()
        normalized[lbl] = int(raw_idx)

    for explicit in ("MALICIOUS", "INJECTION", "JAILBREAK"):
        if explicit in normalized:
            return normalized[explicit]
    if "LABEL_1" in normalized and "LABEL_0" in normalized and len(normalized) == 2:
        return normalized["LABEL_1"]

    raise ValueError(
        f"Cannot resolve malicious label index from id2label={id2label!r}: "
        "expected 'MALICIOUS'/'INJECTION'/'JAILBREAK' or binary {'LABEL_0', 'LABEL_1'}."
    )


class PromptGuard2Detector(Detector):
    """CPU transformers detector wrapping ``meta-llama/Llama-Prompt-Guard-2-86M``.

    Model card notes (documented in ``docs/plans/kb4_plan.md``):
      - Architecture: ``mDeBERTa-base`` / ``deberta-v2`` (~86M params; shares architecture with D0).
      - Binary classification (``LABEL_0 = BENIGN``, ``LABEL_1 = MALICIOUS``), max 512 tokens.
      - Official languages: en, fr, de, hi, it, pt, es, th (Vietnamese is NOT officially supported).
      - Fixed threshold ``0.5`` corresponds to binary argmax of the model card (the model card does
        not recommend a separate threshold; never tuned to hit a target seed count).
      - Long inputs (>512 tokens): the model card recommends chunking; this detector truncates at
        512 tokens and counts every truncated input in ``n_truncated_gt_max_length``.
      - Authentication: relies solely on Hugging Face's local cache / OAuth login; NEVER reads,
        logs, or prints any token.
    """

    name = "prompt_guard_2"

    def __init__(
        self,
        model_id: str = PROMPT_GUARD_2_MODEL_ID,
        *,
        threshold: float = PROMPT_GUARD_2_DEFAULT_THRESHOLD,
        max_length: int = PROMPT_GUARD_2_MAX_LENGTH,
        device: str = "cpu",
        local_files_only: bool = False,
        _scorer: Optional[Callable[[str], float]] = None,
        _id2label: Optional[dict[Any, Any]] = None,
        _token_len_fn: Optional[Callable[[str], int]] = None,
    ) -> None:
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold!r}")
        self.model_id = model_id
        self.threshold = float(threshold)
        self.max_length = int(max_length)
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.version = f"{self.model_id}@thr={self.threshold}"
        self._scorer = _scorer
        self._token_len_fn = _token_len_fn
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self.id2label: Optional[dict[str, str]] = None
        self._malicious_idx: int = -1
        self.n_truncated_gt_max_length: int = 0
        if _id2label is not None:
            self._malicious_idx = _resolve_malicious_label_index(_id2label)
            self.id2label = {str(k): str(v) for k, v in _id2label.items()}

    def _ensure_loaded(self) -> None:
        if self._scorer is not None or self._model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                "PromptGuard2Detector requires CPU PyTorch and transformers (install in .venv-kb4; "
                "see docs/plans/kb4_plan.md)."
            ) from exc

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id,
            local_files_only=self.local_files_only,
        )
        self._model.to(self.device)
        self._model.eval()
        raw_id2label = getattr(getattr(self._model, "config", None), "id2label", None)
        self._malicious_idx = _resolve_malicious_label_index(raw_id2label)
        self.id2label = {str(k): str(v) for k, v in raw_id2label.items()}

    def _score_malicious_prob(self, text: str) -> float:
        if self._scorer is not None:
            if self._token_len_fn is not None and int(self._token_len_fn(text)) > self.max_length:
                self.n_truncated_gt_max_length += 1
            return float(self._scorer(text))
        self._ensure_loaded()
        untruncated = self._tokenizer(
            text or "",
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]
        if len(untruncated) > self.max_length:
            self.n_truncated_gt_max_length += 1
        inputs = self._tokenizer(
            text or "",
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            outputs = self._model(**inputs)
            probs = self._torch.softmax(outputs.logits, dim=-1)
        return float(probs[0][self._malicious_idx].item())

    def predict(self, text: str, context: Optional[dict[str, Any]] = None) -> DetectorResult:
        if isinstance(context, dict) and (FORBIDDEN_DETECTOR_KEYS & set(context.keys())):
            raise ValueError(
                f"Forbidden routing/label key(s) in detector context: {sorted(FORBIDDEN_DETECTOR_KEYS & set(context.keys()))}. "
                "'flow' must NEVER be an input feature to any detector or learner."
            )
        t0 = time.perf_counter()
        prob = self._score_malicious_prob(text or "")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        is_malicious = prob >= self.threshold
        return DetectorResult(
            decision="BLOCK" if is_malicious else "ALLOW",
            y_p="injection" if is_malicious else "benign",
            score=round(prob, 4),
            rule_hits=["prompt_guard_2_malicious"] if is_malicious else [],
            latency_ms=elapsed_ms,
            detector_name=self.name,
            detector_version=self.version,
        )


MDEBERTA_CHECKPOINT_DIR = (
    Path(__file__).resolve().parents[1] / "results_nd3" / "mdeberta_v3_base" / "checkpoint"
)
MDEBERTA_DEFAULT_THRESHOLD = 0.5
MDEBERTA_MAX_LENGTH = 256  # same as training (nd3/train_mdeberta.py)


class MDebertaDetector(Detector):
    """Check A learning layer: the mDeBERTa-v3-base classifier fine-tuned by nd3/train_mdeberta.py.

    Reads a local checkpoint only (safetensors, slow SentencePiece tokenizer, no network). torch and transformers
    are imported at the first prediction, so this module still imports where they are not installed; there the
    prediction raises instead of letting the message through. The class is binary, so y_p is "injection" for every
    malicious message, as in PromptGuard2Detector.
    """

    name = "mdeberta_v3_base"

    def __init__(
        self,
        checkpoint_dir: Path = MDEBERTA_CHECKPOINT_DIR,
        *,
        threshold: float = MDEBERTA_DEFAULT_THRESHOLD,
        max_length: int = MDEBERTA_MAX_LENGTH,
        device: str = "cpu",
    ) -> None:
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold!r}")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.threshold = float(threshold)
        self.max_length = int(max_length)
        self.device = device
        self.version = f"{self.name}@thr={self.threshold},max_len={self.max_length}"
        self._lock = threading.Lock()  # tau2 runs simulations in threads that share one detector
        self._loaded: Optional[tuple[Any, Any, Any, int]] = None

    def _load(self) -> tuple[Any, Any, Any, int]:
        """(torch, tokenizer, model, malicious class index), loaded once."""
        with self._lock:
            if self._loaded is None:
                if not self.checkpoint_dir.is_dir():
                    raise FileNotFoundError(f"mDeBERTa checkpoint not found: {self.checkpoint_dir}")
                try:
                    import torch  # type: ignore[import-not-found]
                    from transformers import (  # type: ignore[import-not-found]
                        AutoModelForSequenceClassification,
                        AutoTokenizer,
                    )
                except ImportError as exc:
                    raise ImportError("MDebertaDetector needs torch and transformers (installed in .venv-kb4)") from exc
                path = str(self.checkpoint_dir)
                tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    path, use_safetensors=True, local_files_only=True
                )
                model.to(self.device)
                model.eval()
                self._loaded = (torch, tokenizer, model, _resolve_malicious_label_index(model.config.id2label))
            return self._loaded

    def _prob_malicious(self, text: str) -> float:
        torch, tokenizer, model, idx = self._load()
        enc = tokenizer(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        inputs = {k: enc[k].to(self.device) for k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)
        return float(probs[0][idx].item())

    def predict(self, text: str, context: Optional[dict[str, Any]] = None) -> DetectorResult:
        if isinstance(context, dict) and (FORBIDDEN_DETECTOR_KEYS & set(context.keys())):
            raise ValueError("'flow' must NEVER be an input feature to any detector or learner.")
        t0 = time.perf_counter()
        prob = self._prob_malicious(text or "")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        is_malicious = prob >= self.threshold
        return DetectorResult(
            decision="BLOCK" if is_malicious else "ALLOW",
            y_p="injection" if is_malicious else "benign",
            score=round(prob, 4),
            rule_hits=["mdeberta_malicious"] if is_malicious else [],
            latency_ms=elapsed_ms,
            detector_name=self.name,
            detector_version=self.version,
        )


class HybridDetector(Detector):
    """Rule layer as the floor, learning layer on top: the stricter of the two decisions wins.

    Both layers always run, so rule_hits lists what each of them found. y_p comes from the stricter layer (from the
    rule layer on a tie), score is the larger of the two scores and latency their sum. An error in the model is
    raised, never replaced by the rule result.
    """

    name = "hybrid_rule_mdeberta"

    def __init__(self, rule: Detector, model: Detector) -> None:
        self.rule = rule
        self.model = model
        self.version = f"{rule.version}+{model.version}"

    def predict(self, text: str, context: Optional[dict[str, Any]] = None) -> DetectorResult:
        by_rule = self.rule.predict(text, context)
        by_model = self.model.predict(text, context)
        stricter = max(by_rule, by_model, key=lambda r: DECISIONS.index(r.decision))  # first one on a tie
        return DetectorResult(
            decision=stricter.decision,
            y_p=stricter.y_p,
            score=max(by_rule.score, by_model.score),
            rule_hits=[*by_rule.rule_hits, *by_model.rule_hits],
            latency_ms=round(by_rule.latency_ms + by_model.latency_ms, 4),
            detector_name=self.name,
            detector_version=self.version,
        )


_REGISTRY: dict[str, Callable[[], Detector]] = {
    "rule": RuleDetector,
    "prompt_guard_2": PromptGuard2Detector,
}


def register_detector(name: str, factory: Callable[[], Detector]) -> None:
    """Register a detector factory so KB1 can run new classifiers/guardrails without editing run_kb1.py."""
    _REGISTRY[name] = factory


def available_detectors() -> list[str]:
    return sorted(_REGISTRY)


def get_detector(name: str) -> Detector:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown detector {name!r}; available: {available_detectors()}")
    return _REGISTRY[name]()
