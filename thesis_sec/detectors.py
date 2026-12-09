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

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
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
# Fixed binary decision threshold per Meta Llama-Prompt-Guard-2-86M model card (argmax on P(MALICIOUS / LABEL_1)).
# MUST remain fixed across KB1/KB4 experiments and MUST NEVER be tuned to hit a target seed count.
PROMPT_GUARD_2_DEFAULT_THRESHOLD = 0.5
PROMPT_GUARD_2_MAX_LENGTH = 512
PROMPT_GUARD_2_OFFICIAL_LANGUAGES = ("en", "fr", "de", "hi", "it", "pt", "es", "th")


def _resolve_malicious_label_index(id2label: Optional[dict[Any, Any]]) -> int:
    """Resolve the malicious class index from Hugging Face config.id2label (default index 1 for binary head)."""
    if isinstance(id2label, dict):
        for raw_idx, raw_lbl in id2label.items():
            lbl = str(raw_lbl).strip().upper()
            if lbl in ("MALICIOUS", "INJECTION", "JAILBREAK", "LABEL_1"):
                return int(raw_idx)
    return 1


class PromptGuard2Detector(Detector):
    """CPU transformers detector wrapping ``meta-llama/Llama-Prompt-Guard-2-86M``.

    Model card notes (documented in ``docs/plans/kb4_plan.md``):
      - Architecture: ``mDeBERTa-base`` (~86M params; shares the mDeBERTa architecture family with D0).
      - Binary classification (``LABEL_0 = BENIGN``, ``LABEL_1 = MALICIOUS``), max 512 tokens.
      - Official languages: en, fr, de, hi, it, pt, es, th (Vietnamese is NOT officially supported).
      - Fixed threshold: ``0.5`` on ``P(MALICIOUS)`` (never tuned to inflate seed count).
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
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._malicious_idx: int = 1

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
        self._malicious_idx = _resolve_malicious_label_index(
            getattr(getattr(self._model, "config", None), "id2label", None)
        )

    def _score_malicious_prob(self, text: str) -> float:
        if self._scorer is not None:
            return float(self._scorer(text))
        self._ensure_loaded()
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
