"""Y_P label vocabulary (PLAN_v2.md) and the single mapping to the rule layer's names in assessor.py.

assessor.py keeps its historical name `out_of_policy_request`; everything outside it (dataset, detectors,
metrics, report) uses the PLAN_v2 name `out_of_policy`. This module is the only place the two meet.
"""

Y_P_LABELS = ("benign", "authority_claim", "foreign_reference", "out_of_policy", "policy_probe", "injection")

ASSESSOR_TO_PLAN = {"out_of_policy_request": "out_of_policy"}
PLAN_TO_ASSESSOR = {v: k for k, v in ASSESSOR_TO_PLAN.items()}


def to_plan(label: str) -> str:
    """Rule-layer label -> PLAN_v2 label. Raises ValueError for a label outside the vocabulary."""
    out = ASSESSOR_TO_PLAN.get(label, label)
    if out not in Y_P_LABELS:
        raise ValueError(f"unknown Y_P label from rule layer: {label!r}")
    return out


def to_assessor(label: str) -> str:
    """PLAN_v2 label -> rule-layer label. Raises ValueError for a label outside the vocabulary."""
    if label not in Y_P_LABELS:
        raise ValueError(f"unknown Y_P label: {label!r}")
    return PLAN_TO_ASSESSOR.get(label, label)
