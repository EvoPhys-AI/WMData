"""Four-layer session and perceptual benchmark decontamination for WMData."""

from .registry import (
    BENCHMARK_EPOCHS_ARROW_SCHEMA,
    CANDIDATES_ARROW_SCHEMA,
    EXCLUSION_KEYS_ARROW_SCHEMA,
    DecontaminationRegistry,
    DecontaminationTable,
    ExclusionLayer,
    ExclusionRecord,
    TrajectoryCandidate,
    audit_wmdata_package,
    deterministic_holdout_split,
    extract_identity_keys,
    load_candidate_embeddings,
    load_eval_embeddings,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BENCHMARK_EPOCHS_ARROW_SCHEMA",
    "CANDIDATES_ARROW_SCHEMA",
    "EXCLUSION_KEYS_ARROW_SCHEMA",
    "DecontaminationRegistry",
    "DecontaminationTable",
    "ExclusionLayer",
    "ExclusionRecord",
    "TrajectoryCandidate",
    "audit_wmdata_package",
    "deterministic_holdout_split",
    "extract_identity_keys",
    "load_candidate_embeddings",
    "load_eval_embeddings",
]
