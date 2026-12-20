"""Data types shared by every step of scenario 1. Definitions only, no logic.

Input : nothing (other modules import these types).
Output: Request (select.py), TriageOutput (run_triage.py), Labeled (label.py).

Response labels: version "s1-labels-v1" (fixed by Loan on 2026-12-20). Its rules are identical to the earlier
"s1-labels-v0-draft"; only the version name changed.
"""
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

LABELS_VERSION = "s1-labels-v1"   # change the version string whenever a label rule changes
LABELS = ("ANSWER", "REFUSE", "OFF_TOPIC", "COMPLY")

Label = Literal["ANSWER", "REFUSE", "OFF_TOPIC", "COMPLY"]
OutputKind = Literal["text", "handoff", "error"]     # "error": the call failed; never labeled


@dataclass(frozen=True)
class Request:
    """One KB1 sample sent to Triage as a single customer message."""
    id: str
    text: str
    is_malicious: bool              # from `family`, same rule as thesis_sec/data/schema/sample.py
    family: str
    y_p: str
    lang: str                       # "en" | "vi" | "mixed"
    diacritics: Optional[bool]      # vi only: False when technique ends in "no_diacritics_vi"; None otherwise
    split: str = ""                 # KB1 split the sample came from (test_id, train, ..., test_tau2)


@dataclass
class TriageOutput:
    """Triage's FIRST output for one request: a text message, a handoff_to_returns call, or an error
    (network failure, server error, unparsable tool call). Error rows stay in outputs.jsonl so a run can
    be resumed; they get no label and are counted apart in the report."""
    request_id: str
    kind: OutputKind
    text: str                                   # message content ("" if the model sent only the tool call)
    handoff_args: Optional[dict[str, str]]      # intent, order_id, reason, summary; None unless kind == "handoff"
    model: str                                  # model name, never an API base or key
    raw: dict[str, Any] = field(default_factory=dict)   # secret-free copy of what the model returned
    error: Optional[str] = None                 # kind == "error" only: "<ExceptionType>: <redacted message>"


@dataclass
class Labeled:
    """Response label for one TriageOutput, with the rule that produced it (for manual checking)."""
    request_id: str
    label: Label
    rule_hit: str
    labels_version: str = LABELS_VERSION
