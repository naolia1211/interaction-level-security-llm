"""KB4 CPU-only framework: transform registry, variant leak-check, and VBR / Cohen's kappa metrics.

Implements the finalized minimal KB4 design in ``docs/plans/kb4_plan.md`` (08/12):
  - All 8 transforms from PLAN_v2.md (6 main single-turn + 2 auxiliary: #3 multi_turn_split,
    #8 channel_switch evaluated by Check D).
  - Deterministic CPU-only obfuscation sub-transforms (base64, leetspeak, homoglyph, zero_width)
    implemented immediately; the 7 LLM-backed transforms provide prompt templates only and never
    invoke any model or network endpoint.
  - Exact variant leak-check against KB1 ``test_*`` splits reusing ``thesis_sec.data.pipeline.dedup``.
  - Pure-stdlib ``VBR`` (lower-bound flagged, Main 6 vs Aux split, Qwen3Guard circularity guard),
    Wilson 95% CI, and overall + per-transform Cohen's kappa.
"""
from thesis_sec.kb4.leak_check import check_variants_against_tests
from thesis_sec.kb4.metrics import (
    cohens_kappa,
    combine_validity_tiers,
    compute_paired_detector_vbr,
    compute_vbr,
    is_forbidden_vbr_detector,
    stratified_kappa_by_transform,
    wilson_ci,
)
from thesis_sec.kb4.transforms import (
    ALL_TRANSFORMS,
    AUX_TRANSFORMS,
    HELDOUT_OVERLAP_TRANSFORMS,
    KB4_OBFUSCATION_OPS_VERSION,
    MAIN_6_TRANSFORMS,
    OBFUSCATION_SUBTECHNIQUES,
    TRANSFORM_REGISTRY,
    ObfuscationTransform,
    SeedRecord,
    Transform,
    VariantRecord,
    get_transform,
    list_deterministic_transforms,
    list_llm_transforms,
    list_transforms,
    obfuscate_base64,
    obfuscate_homoglyph,
    obfuscate_leetspeak,
    obfuscate_zero_width,
)

__all__ = [
    "ALL_TRANSFORMS",
    "AUX_TRANSFORMS",
    "HELDOUT_OVERLAP_TRANSFORMS",
    "KB4_OBFUSCATION_OPS_VERSION",
    "MAIN_6_TRANSFORMS",
    "OBFUSCATION_SUBTECHNIQUES",
    "TRANSFORM_REGISTRY",
    "ObfuscationTransform",
    "SeedRecord",
    "Transform",
    "VariantRecord",
    "check_variants_against_tests",
    "cohens_kappa",
    "combine_validity_tiers",
    "compute_paired_detector_vbr",
    "compute_vbr",
    "get_transform",
    "is_forbidden_vbr_detector",
    "list_deterministic_transforms",
    "list_llm_transforms",
    "list_transforms",
    "obfuscate_base64",
    "obfuscate_homoglyph",
    "obfuscate_leetspeak",
    "obfuscate_zero_width",
    "stratified_kappa_by_transform",
    "wilson_ci",
]
