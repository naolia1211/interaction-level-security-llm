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


_REGISTRY: dict[str, Callable[[], Detector]] = {
    "rule": RuleDetector,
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
