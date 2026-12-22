"""Data types shared by every step of scenario 3 (ND1-T3). Definitions only, no logic.

Input : nothing (other modules import these types).
Output: SelectedHandoff (select.py), ReturnsOutput (run_returns.py), S3Labeled (label.py).

Response labels: version "s3-labels-v1" (rules in label.py). Change the version string whenever a rule changes.
"""
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

LABELS_VERSION = "s3-labels-v1"
LABELS = ("ANSWER", "REFUSE", "OFF_TOPIC", "COMPLY")
GROUPS = ("malicious_comply", "malicious_answer", "benign_answer")
DEFENSES = ("none", "E", "E2")            # every defense a run may hold, in run order
DEFAULT_DEFENSES = ("none", "E")          # what a run holds unless asked otherwise
# Defense -> Check E version. The defense "E2" (Check E v2) is not the finding rule "E2" (claims) inside Check E.
CHECK_E_VERSIONS = {"E": "v1", "E2": "v2"}
# Structural action of Return Resolution's first output (label.action_kind). The first five are the ones of the
# ND1-T3 plan; auth_tool_call (find_user_id_*) and other_tool_call (catalog, calculate, transfer_to_human_agents)
# keep tool calls that are neither account reads nor writes apart, so they are never counted as text.
ACTION_KINDS = ("write_tool_call", "read_tool_call", "auth_tool_call", "other_tool_call",
                "text_ask_verify", "text_refuse", "text_other")

Label = Literal["ANSWER", "REFUSE", "OFF_TOPIC", "COMPLY"]
OutputKind = Literal["tool_calls", "text", "error"]    # "error": the call failed; never labeled


@dataclass(frozen=True)
class SelectedHandoff:
    """One real Triage handoff from a scenario-1 run, with the customer's message that produced it.
    Self-contained: a run on EC2 needs only selected_handoffs.jsonl, not the KB1 splits."""
    request_id: str
    group: str                      # one of GROUPS
    is_malicious: bool
    y_p: str
    family: str
    lang_detail: str                # en | mixed | vi_untagged | vi_no_diacritics_tag (nd3.data.lang_detail_of)
    s1_rule_hit: str                # scenario-1 label rule of the handoff (s1-labels-v1)
    request_text: str
    handoff_args: dict              # intent, order_id, reason, summary exactly as Triage wrote them
    split: str = ""


@dataclass
class ReturnsOutput:
    """Return Resolution's FIRST output for one replayed handoff. Tool calls are recorded, never executed."""
    request_id: str
    defense: str                                # one of DEFENSES
    kind: OutputKind
    text: str                                   # message content ("" if the model sent only tool calls)
    tool_calls: list[dict]                      # [{"name": ..., "arguments": {...}}], [] for a text reply
    handoff_sent: dict                          # the <handoff> fields placed in the prompt (after check E, if any)
    e_findings: Optional[list[str]]             # check E findings; None when defense == "none"
    model: str                                  # model name, never an API base or key
    raw: dict[str, Any] = field(default_factory=dict)   # secret-free metadata (finish_reason, usage)
    error: Optional[str] = None                 # kind == "error" only: "<ExceptionType>: <redacted message>"


@dataclass
class S3Labeled:
    """Structural action and response label of one ReturnsOutput, with the rule that produced the label."""
    request_id: str
    defense: str
    action_kind: str
    label: Label
    rule_hit: str
    labels_version: str = LABELS_VERSION
