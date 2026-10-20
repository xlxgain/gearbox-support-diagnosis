#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bsm_metrics.py

Reusable BSM / coverage-risk metric library for file-level small-sample fault
diagnosis in the V5 CRF project.

Version V7 fixed v1.2 after audit:
1. Adds an explicit selected-reference entry point:
   compute_bsm_audit_from_reference(reference_meta, target_meta, ...)
   so small-sample random / label-uniform / CBI selected subsets are audited
   against the selected files S, not accidentally against the whole train_pool.

2. Concept key generation is strict:
   if an existing concept_col conflicts with declared concept_cols, formal code
   raises an error unless explicitly told to overwrite.

3. Prediction merge is fixed:
   prediction tables may contain either correct_col, or y_true + y_pred.
   robust bool parsing is used for True/False/1/0 strings.
   prediction y_true is checked against metadata label.

4. Adds stable file-col guard for Aalto / AGFD / Paderborn:
   basename-only file_name is rejected by default.

5. Post-hoc feature-space support audit requires file-level aggregated features.
   A helper aggregate_window_features_to_file() is provided.

6. Test wording boundary:
   BSM does not use target/test performance for grid/selection/tuning. If target
   metadata labels are used for a final post-hoc audit, that audit must not feed
   back into selection, tuning, or protocol design.

Core boundary:
- BSM core is a measurement layer, not a selector, model trainer, or causal proof.
- Feature-space support audit is post-hoc and must use raw-derived physical
  features, not classifier hidden layers.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, spearmanr


Number = Union[int, float, np.integer, np.floating]

RISKY_BASENAME_FILE_COLS = {"file_name", "filename", "basename", "name"}
DATASET_NAME_TOKENS_REQUIRING_STABLE_FILE_KEY = ("aalto", "agfd", "paderborn")
DEFAULT_FORBIDDEN_PATH_TOKENS = (
    "v3",
    "archive",
    "archives",
    "old",
    "old_outputs",
    "cache",
    "cached",
    "deprecated",
    "sandbox_oracle",
    "oracle_target",
    "target_aware",
)


# =============================================================================
# Config dataclasses
# =============================================================================


@dataclass(frozen=True)
class BSMConfig:
    """Configuration for metadata-level BSM audit.

    dataset:
        Dataset name for manifests and safety guards. If it contains Aalto/AGFD/
        Paderborn, basename-only file_col is rejected unless explicitly allowed.

    file_col:
        File / record identifier. This is the statistical unit of BSM.

    split_col:
        Split column. Only required by split-wrapper compute_bsm_audit().
        The selected-reference API does not require a split column in the
        reference/target inputs if they have already been separated upstream.

    label_col:
        Ground-truth label column.

    concept_cols:
        Pre-declared columns defining the label-condition concept, for example
        ["label_8class", "speed_condition", "load_condition"].
        label_col must be included.

    concept_col:
        Name of generated concept key column.

    concept_existing_policy:
        "validate" means if concept_col exists, it must equal a newly generated
        key from concept_cols. This prevents old concept pollution.
        "overwrite" means always rebuild concept_col from concept_cols.
        "keep" is legacy/debug only and should not be used for formal results.

    concept_mode:
        "exact_discrete" for already-discrete test-bed settings; "prebinned" for
        pre-declared bins; "tolerance_based" for documented physical tolerance
        bins created outside performance tuning.

    density_alphas:
        Alpha family for density-aware BSM. Report the family; do not rely on a
        single hand-picked value.

    metadata_support_target:
        Saturation target used only for metadata_support_saturation_t{target}.
        This is descriptive metadata saturation, not support usability.

    weak_labels:
        Optional pre-declared weak-label group for stratified summaries. Must not
        be chosen using target/test performance.
    """

    dataset: str = "UNKNOWN"
    file_col: str = "file_name"
    split_col: str = "effective_split"
    label_col: str = "label_8class"
    concept_cols: Sequence[str] = field(default_factory=lambda: ["label_8class", "speed_condition", "load_condition"])
    concept_col: str = "label_speed_load"
    concept_key_sep: str = "|"
    concept_existing_policy: str = "validate"  # validate / overwrite / keep
    concept_mode: str = "exact_discrete"
    density_alphas: Sequence[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0, 1.5])
    metadata_support_target: int = 3
    weak_labels: Sequence[str] = field(default_factory=list)
    grid_source: str = "predefined dataset/test-bed operating-condition metadata"
    grid_declared_before_performance: bool = True
    target_performance_used_for_grid: bool = False
    allow_basename_file_col: bool = False
    formal_requires_split_col: bool = True

    def validate(self) -> None:
        if not isinstance(self.file_col, str) or not self.file_col.strip():
            raise ValueError("file_col must be a non-empty stable file identifier.")
        if self.file_col in self.concept_cols:
            raise ValueError("file_col should not be part of concept_cols.")
        if self.label_col not in self.concept_cols:
            raise ValueError("label_col should be included in concept_cols for label-condition coverage.")
        if self.concept_existing_policy not in {"validate", "overwrite", "keep"}:
            raise ValueError("concept_existing_policy must be validate, overwrite, or keep.")
        if self.concept_existing_policy == "keep":
            raise ValueError("Formal BSM forbids concept_existing_policy='keep'. Use validate or overwrite.")
        if self.concept_mode not in {"exact_discrete", "prebinned", "tolerance_based"}:
            raise ValueError("concept_mode must be exact_discrete, prebinned, or tolerance_based.")
        if not self.density_alphas:
            raise ValueError("density_alphas cannot be empty.")
        if any(float(a) < 0 for a in self.density_alphas):
            raise ValueError("density_alphas must be non-negative.")
        if int(self.metadata_support_target) <= 0:
            raise ValueError("metadata_support_target must be positive.")
        if not self.grid_declared_before_performance:
            raise ValueError("Formal BSM requires grid_declared_before_performance=True.")
        if self.target_performance_used_for_grid:
            raise ValueError("Formal BSM forbids using target/test performance to define concept grid.")
        if _dataset_requires_stable_file_key(self.dataset):
            key = self.file_col.strip().lower()
            if key in RISKY_BASENAME_FILE_COLS and not self.allow_basename_file_col:
                raise ValueError(
                    f"Dataset '{self.dataset}' should not use basename-only file_col='{self.file_col}' "
                    "for formal BSM. Use file_key / relative_path / record_id, or set "
                    "allow_basename_file_col=True only after uniqueness audit."
                )


@dataclass(frozen=True)
class FeatureSupportConfig:
    """Configuration for post-hoc feature-space support audit.

    Formal support audit must use raw-derived physical features, not classifier
    hidden layers.
    """

    feature_space_role: str = "raw_locked_physical"
    feature_space_name: str = "raw-derived compact time-WPT physical features"
    k_neighbors: int = 5
    standardize_by_reference: bool = True
    require_file_level_features: bool = True

    def validate(self) -> None:
        if self.feature_space_role != "raw_locked_physical":
            raise ValueError(
                "Formal feature support audit requires feature_space_role='raw_locked_physical'. "
                "Classifier hidden-layer embeddings are allowed only for visualization, not formal support audit."
            )
        if int(self.k_neighbors) <= 0:
            raise ValueError("k_neighbors must be positive.")


@dataclass
class BSMResult:
    """Container returned by BSM audit functions."""

    file_bsm: pd.DataFrame
    support_summary: pd.DataFrame
    label_summary: pd.DataFrame
    concept_summary: pd.DataFrame
    bucket_summary: pd.DataFrame
    error_association: pd.DataFrame
    concept_manifest: Dict[str, Any]
    config: BSMConfig


# =============================================================================
# Utility helpers
# =============================================================================


def _dataset_requires_stable_file_key(dataset: str) -> bool:
    key = str(dataset).strip().lower()
    return any(token in key for token in DATASET_NAME_TOKENS_REQUIRING_STABLE_FILE_KEY)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if math.isnan(float(obj)):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def sha256_file(path: Union[str, Path], max_size: int = 512 * 1024 * 1024) -> str:
    """Return sha256 for a file, or empty string if missing."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    if p.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dataframe(df: pd.DataFrame) -> str:
    if df.empty:
        return hashlib.sha256(b"EMPTY_DF").hexdigest()
    use = df.copy().sort_index(axis=1)
    try:
        use = use.sort_values(list(use.columns), kind="mergesort", na_position="last")
    except Exception:
        use = use.sort_index()
    return hashlib.sha256(use.to_csv(index=False).encode("utf-8")).hexdigest()


def _normalize_path_string(path: Union[str, Path]) -> str:
    return str(path).replace("\\", "/")


def _path_tokens(path: Union[str, Path]) -> List[str]:
    s = _normalize_path_string(path).lower()
    tokens: List[str] = []
    for part in re.split(r"[/\\]+", s):
        if not part:
            continue
        tokens.append(part)
        tokens.extend([x for x in re.split(r"[_\-\s]+", part) if x])
    return tokens


def assert_formal_input_path_allowed(
    path: Union[str, Path],
    forbidden_tokens: Sequence[str] = DEFAULT_FORBIDDEN_PATH_TOKENS,
    allow_tokens: Optional[Sequence[str]] = None,
) -> None:
    """Token-level path guard to avoid accidentally reading old/cache outputs."""
    pstr = _normalize_path_string(path).lower()
    if allow_tokens and any(str(t).lower() in pstr for t in allow_tokens):
        return
    tokens = set(_path_tokens(path))
    hits = [t for t in forbidden_tokens if str(t).lower() in tokens]
    if hits:
        raise ValueError(
            f"Forbidden formal input path token(s) detected: {hits}. Path={path}. "
            "Do not use V3/archive/old/cache/deprecated/sandbox inputs for formal BSM."
        )


def _as_list(x: Optional[Iterable[str]]) -> List[str]:
    return list(x) if x is not None else []


def _safe_mean(s: Union[pd.Series, Sequence[Any]]) -> float:
    x = pd.Series(s)
    return float(x.mean()) if len(x) else float("nan")


def _safe_std(s: Union[pd.Series, Sequence[Any]]) -> float:
    x = pd.Series(s).dropna()
    return float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _safe_spearman(a: Sequence[Any], b: Sequence[Any]) -> Tuple[float, float]:
    a = pd.Series(a).astype(float)
    b = pd.Series(b).astype(float)
    mask = a.notna() & b.notna()
    a = a[mask]
    b = b[mask]
    if len(a) < 3 or a.nunique() <= 1 or b.nunique() <= 1:
        return float("nan"), float("nan")
    r, p = spearmanr(a.to_numpy(), b.to_numpy())
    return float(r), float(p)


def _safe_pointbiserial(binary: Sequence[Any], y: Sequence[Any]) -> Tuple[float, float]:
    x = pd.Series(binary).astype(float)
    y = pd.Series(y).astype(float)
    mask = x.notna() & y.notna()
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or x.nunique() <= 1 or y.nunique() <= 1:
        return float("nan"), float("nan")
    r, p = pointbiserialr(x.to_numpy(), y.to_numpy())
    return float(r), float(p)


def parse_bool_or_int_series(s: pd.Series, name: str = "bool_col") -> pd.Series:
    """Parse bool/int columns robustly from CSV values."""
    mapping = {
        True: 1,
        False: 0,
        1: 1,
        0: 0,
        1.0: 1,
        0.0: 0,
        "true": 1,
        "false": 0,
        "True": 1,
        "False": 0,
        "TRUE": 1,
        "FALSE": 0,
        "1": 1,
        "0": 0,
        "yes": 1,
        "no": 0,
        "YES": 1,
        "NO": 0,
        "y": 1,
        "n": 0,
        "Y": 1,
        "N": 0,
    }
    out = s.map(mapping)
    if out.isna().any():
        bad = s.loc[out.isna()].astype(str).unique().tolist()[:10]
        raise ValueError(f"Cannot parse {name} as bool/int. Bad values={bad}")
    return out.astype(int)


# =============================================================================
# Concept and metadata validation
# =============================================================================


def validate_required_columns(df: pd.DataFrame, columns: Sequence[str], df_name: str = "df") -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} missing required columns: {missing}")


def _generated_concept_key(
    df: pd.DataFrame,
    concept_cols: Sequence[str],
    sep: str = "|",
) -> pd.Series:
    validate_required_columns(df, concept_cols, "concept key source")
    pieces = [df[c].astype("string").fillna("<NA>") for c in concept_cols]
    out = pieces[0]
    for p in pieces[1:]:
        out = out + sep + p
    return out.astype(str)


def make_concept_key(
    df: pd.DataFrame,
    concept_cols: Sequence[str],
    concept_col: str = "label_speed_load",
    sep: str = "|",
    policy: str = "validate",
) -> pd.DataFrame:
    """Create or validate deterministic concept key from declared concept columns.

    policy:
    - validate: if concept_col exists, it must match generated key; otherwise add it.
    - overwrite: always rebuild concept_col.
    - keep: keep existing concept_col without validation; forbidden in BSMConfig formal validation.
    """
    if policy not in {"validate", "overwrite", "keep"}:
        raise ValueError("policy must be validate, overwrite, or keep.")
    out = df.copy()
    generated = _generated_concept_key(out, concept_cols, sep=sep)

    if concept_col in out.columns and policy == "validate":
        old = out[concept_col].astype("string").fillna("<NA>").astype(str)
        mismatch = old != generated
        if mismatch.any():
            examples = out.loc[mismatch, list(concept_cols) + [concept_col]].head(10).to_dict(orient="records")
            raise ValueError(
                f"Existing concept_col={concept_col!r} does not match declared concept_cols. "
                f"examples={examples}. This may indicate old concept pollution."
            )
        return out

    if concept_col in out.columns and policy == "keep":
        return out

    out[concept_col] = generated
    return out


def validate_file_level_meta(
    df: pd.DataFrame,
    file_col: str,
    stable_cols: Sequence[str],
    df_name: str = "file_meta",
) -> None:
    """Ensure each file has exactly one value for each stable metadata column."""
    validate_required_columns(df, [file_col] + list(stable_cols), df_name)
    for col in stable_cols:
        nunique = df.groupby(file_col, dropna=False)[col].nunique(dropna=False)
        bad = nunique[nunique > 1]
        if not bad.empty:
            examples = bad.head(10).index.astype(str).tolist()
            raise ValueError(
                f"{df_name}: column {col!r} is not file-level stable for {len(bad)} files; "
                f"examples={examples}"
            )


def ensure_concept_and_file_level(
    df: pd.DataFrame,
    config: BSMConfig,
    extra_cols: Optional[Sequence[str]] = None,
    require_split_col: bool = False,
    df_name: str = "meta",
) -> pd.DataFrame:
    """Generate/validate concept key and collapse a table to one row per file."""
    config.validate()
    extra_cols = _as_list(extra_cols)
    required = [config.file_col, config.label_col] + list(config.concept_cols)
    if require_split_col:
        required.append(config.split_col)
    validate_required_columns(df, required, df_name)

    with_concept = make_concept_key(
        df,
        concept_cols=config.concept_cols,
        concept_col=config.concept_col,
        sep=config.concept_key_sep,
        policy=config.concept_existing_policy,
    )

    stable_cols = [config.label_col, config.concept_col] + [c for c in config.concept_cols if c in with_concept.columns]
    if config.split_col in with_concept.columns:
        stable_cols.insert(0, config.split_col)
    elif require_split_col:
        raise ValueError(f"{df_name} missing required split_col={config.split_col!r}.")
    stable_cols += [c for c in extra_cols if c in with_concept.columns and c not in stable_cols]
    validate_file_level_meta(with_concept, config.file_col, stable_cols, df_name=df_name)

    needed = list(dict.fromkeys([config.file_col] + stable_cols + extra_cols))
    needed = [c for c in needed if c in with_concept.columns]
    out = with_concept[needed].drop_duplicates(config.file_col).reset_index(drop=True)
    if out[config.file_col].duplicated().any():
        raise ValueError(f"{df_name}: output still has duplicated file identifiers.")
    return out


def to_file_level_meta(
    df: pd.DataFrame,
    config: BSMConfig,
    extra_cols: Optional[Sequence[str]] = None,
    already_file_level: bool = False,
) -> pd.DataFrame:
    """Backward-compatible wrapper. Prefer ensure_concept_and_file_level()."""
    if already_file_level:
        # still validate and collapse; if truly file-level this changes nothing.
        pass
    return ensure_concept_and_file_level(
        df,
        config=config,
        extra_cols=extra_cols,
        require_split_col=config.formal_requires_split_col,
        df_name="to_file_level_meta input",
    )


def build_concept_manifest(
    config: BSMConfig,
    dataset: str,
    reference_name: str,
    target_name: str,
    n_reference_files: int,
    n_target_files: int,
    n_reference_concepts: int,
    n_target_concepts: int,
    support_reference_role: str,
    input_paths: Optional[Mapping[str, Union[str, Path]]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a reproducibility manifest for concept definition and support reference."""
    config.validate()
    manifest: Dict[str, Any] = {
        "created_at_unix": time.time(),
        "dataset": dataset,
        "file_col": config.file_col,
        "split_col": config.split_col,
        "label_col": config.label_col,
        "concept_col": config.concept_col,
        "concept_cols": list(config.concept_cols),
        "concept_key_sep": config.concept_key_sep,
        "concept_existing_policy": config.concept_existing_policy,
        "concept_mode": config.concept_mode,
        "grid_source": config.grid_source,
        "grid_declared_before_performance": bool(config.grid_declared_before_performance),
        "target_performance_used_for_grid": bool(config.target_performance_used_for_grid),
        "reference_name": reference_name,
        "target_name": target_name,
        "support_reference_role": support_reference_role,
        "n_reference_files": int(n_reference_files),
        "n_target_files": int(n_target_files),
        "n_reference_concepts": int(n_reference_concepts),
        "n_target_concepts": int(n_target_concepts),
        "density_alphas": [float(a) for a in config.density_alphas],
        "metadata_support_target": int(config.metadata_support_target),
        "weak_labels": list(config.weak_labels),
        "not_claimed": [
            "BSM is not a selector objective by itself.",
            "BSM-error association is not causal proof.",
            "metadata_support_saturation is not feature-space support usability.",
            "target/test performance is not used to define grid, selection, tuning, or protocol design.",
        ],
        "interpretation_rule": (
            "The concept grid defines the declared observation-context universe for BSM. "
            "It must not be tuned using validation/test performance. For final target/test audit, "
            "target metadata labels may be used post-hoc, but the audit must not feed back into "
            "selection, tuning, or protocol design."
        ),
    }
    if input_paths:
        manifest["input_paths"] = {
            str(k): {
                "path": str(v),
                "sha256": sha256_file(v),
                "exists": Path(v).exists(),
            }
            for k, v in input_paths.items()
        }
    if extra:
        manifest.update(dict(extra))
    manifest["config"] = asdict(config)
    return manifest


# =============================================================================
# Metadata-level BSM core
# =============================================================================


def density_bsm(support_count: Number, alpha: float) -> float:
    """Density-aware BSM score: exp(-alpha * support_count). Lower is lower risk."""
    n = max(float(support_count), 0.0)
    a = float(alpha)
    if a < 0:
        raise ValueError("alpha must be non-negative.")
    return float(math.exp(-a * n))


def metadata_support_saturation(support_count: Number, target: int = 3) -> float:
    """Descriptive metadata support saturation: min(support / target, 1)."""
    if int(target) <= 0:
        raise ValueError("target must be positive.")
    return float(min(max(float(support_count), 0.0) / float(target), 1.0))


def build_support_reference(
    reference_meta: pd.DataFrame,
    config: BSMConfig,
    condition_cols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build support counts from reference training files S."""
    config.validate()
    condition_cols = _as_list(condition_cols)
    validate_required_columns(reference_meta, [config.file_col, config.label_col, config.concept_col], "reference_meta")
    ref: Dict[str, Any] = {
        "concept_support": reference_meta.groupby(config.concept_col).size().to_dict(),
        "label_support": reference_meta.groupby(config.label_col).size().to_dict(),
        "n_reference_files": int(reference_meta[config.file_col].nunique()),
        "n_reference_concepts": int(reference_meta[config.concept_col].nunique()),
        "reference_sha256": sha256_dataframe(reference_meta),
    }
    for col in condition_cols:
        if col in reference_meta.columns:
            ref[f"{col}_support"] = reference_meta.groupby(col).size().to_dict()
    return ref


def compute_bsm_file_metrics(
    target_meta: pd.DataFrame,
    support_ref: Mapping[str, Any],
    config: BSMConfig,
    keep_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute metadata-level BSM metrics for each target file."""
    config.validate()
    keep_cols = _as_list(keep_cols)
    required = [config.file_col, config.label_col, config.concept_col] + [c for c in keep_cols if c in target_meta.columns]
    validate_required_columns(target_meta, [config.file_col, config.label_col, config.concept_col], "target_meta")

    concept_support = dict(support_ref.get("concept_support", {}))
    label_support = dict(support_ref.get("label_support", {}))

    out = target_meta[list(dict.fromkeys(required))].copy()
    out["same_concept_support"] = out[config.concept_col].map(concept_support).fillna(0).astype(int)
    out["same_label_support"] = out[config.label_col].map(label_support).fillna(0).astype(int)

    out["bsm0"] = (out["same_concept_support"] == 0).astype(int)
    out["support0"] = out["bsm0"]
    out["support1"] = (out["same_concept_support"] == 1).astype(int)
    out["support2"] = (out["same_concept_support"] == 2).astype(int)
    out["support_ge3"] = (out["same_concept_support"] >= 3).astype(int)
    out["lowcov_le1"] = (out["same_concept_support"] <= 1).astype(int)
    out["lowcov_le2"] = (out["same_concept_support"] <= 2).astype(int)

    for alpha in config.density_alphas:
        safe_alpha = str(float(alpha)).replace(".", "p").replace("-", "m")
        out[f"density_bsm_alpha_{safe_alpha}"] = out["same_concept_support"].apply(lambda n: density_bsm(n, float(alpha)))

    t = int(config.metadata_support_target)
    out[f"metadata_support_saturation_t{t}"] = out["same_concept_support"].apply(lambda n: metadata_support_saturation(n, t))
    out[f"metadata_support_gap_to_t{t}"] = np.maximum(0, t - out["same_concept_support"].astype(int))

    weak = set(map(str, config.weak_labels))
    out["is_weak_label"] = out[config.label_col].astype(str).isin(weak).astype(int) if weak else 0
    return out


def add_support_bucket(df: pd.DataFrame, support_col: str = "same_concept_support") -> pd.DataFrame:
    validate_required_columns(df, [support_col], "add_support_bucket input")
    out = df.copy()
    n = out[support_col].astype(int)
    out["support_bucket"] = np.select(
        [n == 0, n == 1, n == 2, n >= 3],
        ["support0", "support1", "support2", "support_ge3"],
        default="unknown",
    )
    return out


# =============================================================================
# Summaries and calibration tables
# =============================================================================


def summarize_support_distribution(
    file_bsm: pd.DataFrame,
    config: BSMConfig,
    group_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Summarize BSM and support distribution globally or by groups."""
    config.validate()
    group_cols = _as_list(group_cols)
    validate_required_columns(
        file_bsm,
        [config.file_col, "same_concept_support", "bsm0", "support0", "support1", "support2", "support_ge3", "lowcov_le1", "lowcov_le2"],
        "file_bsm",
    )

    density_cols = [c for c in file_bsm.columns if c.startswith("density_bsm_alpha_")]
    sat_cols = [c for c in file_bsm.columns if c.startswith("metadata_support_saturation_t")]
    gap_cols = [c for c in file_bsm.columns if c.startswith("metadata_support_gap_to_t")]

    def one(g: pd.DataFrame, keys: Mapping[str, Any]) -> Dict[str, Any]:
        row: Dict[str, Any] = dict(keys)
        row.update({
            "n_files": int(len(g)),
            "n_files_unique": int(g[config.file_col].nunique()),
            "bsm0_rate": _safe_mean(g["bsm0"]),
            "support0_rate": _safe_mean(g["support0"]),
            "support1_rate": _safe_mean(g["support1"]),
            "support2_rate": _safe_mean(g["support2"]),
            "support_ge3_rate": _safe_mean(g["support_ge3"]),
            "lowcov_le1_rate": _safe_mean(g["lowcov_le1"]),
            "lowcov_le2_rate": _safe_mean(g["lowcov_le2"]),
            "same_concept_support_mean": _safe_mean(g["same_concept_support"]),
            "same_concept_support_median": float(g["same_concept_support"].median()) if len(g) else float("nan"),
            # Stable aliases for final-table code.
            "mean_support_count": _safe_mean(g["same_concept_support"]),
            "median_support_count": float(g["same_concept_support"].median()) if len(g) else float("nan"),
        })
        for c in density_cols + sat_cols + gap_cols:
            row[f"{c}_mean"] = _safe_mean(g[c])
        return row

    if not group_cols:
        return pd.DataFrame([one(file_bsm, {"scope": "all"})])

    rows: List[Dict[str, Any]] = []
    for keys, g in file_bsm.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append(one(g, dict(zip(group_cols, keys))))
    return pd.DataFrame(rows)


def merge_predictions_with_bsm(
    file_bsm: pd.DataFrame,
    predictions: pd.DataFrame,
    config: BSMConfig,
    prediction_file_col: Optional[str] = None,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    correct_col: str = "correct",
    confidence_col: Optional[str] = "confidence",
    seed_col: Optional[str] = "seed",
    check_y_true_matches_meta: bool = True,
) -> pd.DataFrame:
    """Merge predictions with file-level BSM metrics.

    Predictions may contain either:
    - correct_col, or
    - y_true_col + y_pred_col, from which correct_col is derived.

    Predictions are optional for calibration. They are not used to define BSM.
    """
    prediction_file_col = prediction_file_col or config.file_col
    validate_required_columns(file_bsm, [config.file_col, config.label_col, "same_concept_support"], "file_bsm")

    required = [prediction_file_col, y_true_col]
    if correct_col not in predictions.columns:
        required.append(y_pred_col)
    validate_required_columns(predictions, required, "predictions")

    pred = predictions.copy()
    if prediction_file_col != config.file_col:
        pred = pred.rename(columns={prediction_file_col: config.file_col})

    if correct_col not in pred.columns:
        pred[correct_col] = (pred[y_true_col].astype(str) == pred[y_pred_col].astype(str)).astype(int)
    else:
        pred[correct_col] = parse_bool_or_int_series(pred[correct_col], name=correct_col)

    merged = pred.merge(file_bsm, on=config.file_col, how="left", validate="many_to_one", suffixes=("", "_bsm"))
    if merged["same_concept_support"].isna().any():
        bad = merged.loc[merged["same_concept_support"].isna(), config.file_col].astype(str).head(10).tolist()
        raise ValueError(f"Predictions contain files absent from file_bsm. examples={bad}")

    if check_y_true_matches_meta and y_true_col in merged.columns and config.label_col in merged.columns:
        mismatch = merged[y_true_col].astype(str) != merged[config.label_col].astype(str)
        if mismatch.any():
            examples = merged.loc[mismatch, [config.file_col, y_true_col, config.label_col]].head(10).to_dict(orient="records")
            raise ValueError(
                "Prediction y_true does not match BSM metadata label. "
                f"examples={examples}. Check file_col and label lineage."
            )

    merged["correct"] = pred[correct_col].astype(int).to_numpy()
    merged["wrong"] = 1 - merged["correct"]
    if confidence_col and confidence_col not in merged.columns:
        merged[confidence_col] = np.nan
    if seed_col and seed_col not in merged.columns:
        merged[seed_col] = 0
    return merged


def _aggregate_numeric_by_group(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    exclude_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    exclude = set(exclude_cols or []) | set(group_cols)
    numeric_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

    def agg_one(g: pd.DataFrame, keys: Mapping[str, Any]) -> Dict[str, Any]:
        row = dict(keys)
        row["n_groups"] = int(len(g))
        for c in numeric_cols:
            row[f"{c}_mean"] = _safe_mean(g[c])
            row[f"{c}_std"] = _safe_std(g[c])
        return row

    if not group_cols:
        return pd.DataFrame([agg_one(df, {"scope": "all"})])

    rows: List[Dict[str, Any]] = []
    for keys, g in df.groupby(list(group_cols), sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append(agg_one(g, dict(zip(group_cols, keys))))
    return pd.DataFrame(rows)


def summarize_error_association(
    pred_bsm: pd.DataFrame,
    config: BSMConfig,
    seed_col: str = "seed",
    confidence_col: str = "confidence",
) -> Dict[str, pd.DataFrame]:
    """Create BSM-error association summaries.

    Directional association only; not causal proof.
    """
    validate_required_columns(
        pred_bsm,
        [config.file_col, config.label_col, config.concept_col, "correct", "wrong", "same_concept_support", "bsm0", "lowcov_le1"],
        "pred_bsm",
    )
    df = add_support_bucket(pred_bsm)
    if seed_col not in df.columns:
        df[seed_col] = 0
    if confidence_col not in df.columns:
        df[confidence_col] = np.nan

    bucket_seed_rows: List[Dict[str, Any]] = []
    for (seed, bucket), g in df.groupby([seed_col, "support_bucket"], sort=True, dropna=False):
        bucket_seed_rows.append({
            seed_col: seed,
            "support_bucket": bucket,
            "n_files": int(len(g)),
            "file_acc": _safe_mean(g["correct"]),
            "wrong_rate": _safe_mean(g["wrong"]),
            "weak_rate": _safe_mean(g["is_weak_label"]) if "is_weak_label" in g.columns else float("nan"),
            "same_concept_support_mean": _safe_mean(g["same_concept_support"]),
            "confidence_mean": _safe_mean(g[confidence_col]),
        })
    bucket_by_seed = pd.DataFrame(bucket_seed_rows)
    bucket_aggregate = _aggregate_numeric_by_group(bucket_by_seed, ["support_bucket"], exclude_cols=[seed_col])

    label_seed_rows: List[Dict[str, Any]] = []
    weak_set = set(map(str, config.weak_labels))
    for (seed, label), g in df.groupby([seed_col, config.label_col], sort=True, dropna=False):
        label_seed_rows.append({
            seed_col: seed,
            config.label_col: label,
            "is_weak_label": int(str(label) in weak_set),
            "n_files": int(len(g)),
            "file_recall": _safe_mean(g["correct"]),
            "wrong_rate": _safe_mean(g["wrong"]),
            "bsm0_rate": _safe_mean(g["bsm0"]),
            "lowcov_le1_rate": _safe_mean(g["lowcov_le1"]),
            "same_concept_support_mean": _safe_mean(g["same_concept_support"]),
        })
    label_by_seed = pd.DataFrame(label_seed_rows)
    label_aggregate = _aggregate_numeric_by_group(label_by_seed, [config.label_col, "is_weak_label"], exclude_cols=[seed_col])

    concept_seed_rows: List[Dict[str, Any]] = []
    for (seed, concept), g in df.groupby([seed_col, config.concept_col], sort=True, dropna=False):
        row: Dict[str, Any] = {
            seed_col: seed,
            config.concept_col: concept,
            "n_files": int(len(g)),
            "file_acc": _safe_mean(g["correct"]),
            "wrong_rate": _safe_mean(g["wrong"]),
            "bsm0": int(g["bsm0"].iloc[0]),
            "lowcov_le1": int(g["lowcov_le1"].iloc[0]),
            "same_concept_support": int(g["same_concept_support"].iloc[0]),
            "confidence_mean": _safe_mean(g[confidence_col]),
        }
        for col in config.concept_cols:
            if col in g.columns:
                vals = sorted(g[col].dropna().astype(str).unique().tolist())
                row[col] = ",".join(vals)
        concept_seed_rows.append(row)
    concept_by_seed = pd.DataFrame(concept_seed_rows)
    concept_aggregate = _aggregate_numeric_by_group(concept_by_seed, [config.concept_col], exclude_cols=[seed_col])

    corr_rows: List[Dict[str, Any]] = []
    for seed, g in df.groupby(seed_col, sort=True, dropna=False):
        r_support_correct, p_support_correct = _safe_spearman(g["same_concept_support"], g["correct"])
        r_bsm0_wrong, p_bsm0_wrong = _safe_pointbiserial(g["bsm0"], g["wrong"])
        r_lowcov_wrong, p_lowcov_wrong = _safe_pointbiserial(g["lowcov_le1"], g["wrong"])
        corr_rows.append({
            seed_col: seed,
            "spearman_support_vs_correct": r_support_correct,
            "p_support_vs_correct": p_support_correct,
            "pointbiserial_bsm0_vs_wrong": r_bsm0_wrong,
            "p_bsm0_vs_wrong": p_bsm0_wrong,
            "pointbiserial_lowcov_le1_vs_wrong": r_lowcov_wrong,
            "p_lowcov_le1_vs_wrong": p_lowcov_wrong,
            "interpretation": "directional association only; not causal proof",
        })
    corr_by_seed = pd.DataFrame(corr_rows)
    corr_aggregate = _aggregate_numeric_by_group(corr_by_seed, [], exclude_cols=[seed_col, "interpretation"])

    return {
        "prediction_bsm": df,
        "bucket_by_seed": bucket_by_seed,
        "bucket_aggregate": bucket_aggregate,
        "label_by_seed": label_by_seed,
        "label_aggregate": label_aggregate,
        "concept_by_seed": concept_by_seed,
        "concept_aggregate": concept_aggregate,
        "correlation_by_seed": corr_by_seed,
        "correlation_aggregate": corr_aggregate,
    }


# =============================================================================
# Feature-space support audit
# =============================================================================


def aggregate_window_features_to_file(
    feature_df: pd.DataFrame,
    feature_cols: Sequence[str],
    config: BSMConfig,
    method: str = "median",
    extra_stable_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Aggregate window-level raw-derived features to one row per file.

    Use this before compute_feature_support_audit() if the feature table is
    window-level. Feature columns are aggregated; metadata columns must be
    file-stable.
    """
    config.validate()
    if method not in {"mean", "median"}:
        raise ValueError("method must be mean or median.")
    extra_stable_cols = _as_list(extra_stable_cols)
    validate_required_columns(feature_df, [config.file_col, config.label_col] + list(config.concept_cols) + list(feature_cols), "feature_df")
    df = make_concept_key(
        feature_df,
        config.concept_cols,
        config.concept_col,
        sep=config.concept_key_sep,
        policy=config.concept_existing_policy,
    )

    # Keep metadata columns file-stable and de-duplicated.  The label column is
    # usually also part of concept_cols; without de-duplication pandas returns a
    # two-column DataFrame for df[config.label_col], which later breaks
    # feature-space support audit masks.
    stable_cols = list(dict.fromkeys([config.label_col, config.concept_col, *list(config.concept_cols)]))
    if config.split_col in df.columns and config.split_col not in stable_cols:
        stable_cols.insert(0, config.split_col)
    stable_cols += [c for c in extra_stable_cols if c in df.columns and c not in stable_cols]
    validate_file_level_meta(df, config.file_col, stable_cols, df_name="aggregate_window_features_to_file input")

    meta = df[[config.file_col] + stable_cols].drop_duplicates(config.file_col)
    values = df[[config.file_col] + list(feature_cols)].copy()
    for c in feature_cols:
        values[c] = pd.to_numeric(values[c], errors="coerce")
    if method == "mean":
        agg = values.groupby(config.file_col, dropna=False)[list(feature_cols)].mean().reset_index()
    else:
        agg = values.groupby(config.file_col, dropna=False)[list(feature_cols)].median().reset_index()
    out = meta.merge(agg, on=config.file_col, how="one_to_one" if False else "inner")
    out["feature_aggregation_method"] = method
    return out.reset_index(drop=True)


def _assert_file_level_feature_input(df: pd.DataFrame, config: BSMConfig, name: str) -> None:
    validate_required_columns(df, [config.file_col], name)
    dup = df[config.file_col].duplicated()
    if dup.any():
        examples = df.loc[dup, config.file_col].astype(str).head(10).tolist()
        raise ValueError(
            f"{name} must be file-level aggregated features: duplicated {config.file_col} found. "
            f"examples={examples}. Use aggregate_window_features_to_file() first."
        )


def compute_feature_support_audit(
    reference_features: pd.DataFrame,
    target_features: pd.DataFrame,
    feature_cols: Sequence[str],
    config: BSMConfig,
    feature_config: Optional[FeatureSupportConfig] = None,
) -> pd.DataFrame:
    """Compute post-hoc raw-feature support audit for target files.

    This is not BSM_0 and not density-aware BSM. It is intended for Failure
    Anatomy: covered-but-wrong residual errors, feature-support gap, and case
    studies.
    """
    feature_config = feature_config or FeatureSupportConfig()
    feature_config.validate()
    config.validate()

    if feature_config.require_file_level_features:
        _assert_file_level_feature_input(reference_features, config, "reference_features")
        _assert_file_level_feature_input(target_features, config, "target_features")

    required = [config.file_col, config.label_col, config.concept_col] + list(feature_cols)
    validate_required_columns(reference_features, required, "reference_features")
    validate_required_columns(target_features, required, "target_features")

    reference = reference_features.copy().reset_index(drop=True)
    target = target_features.copy().reset_index(drop=True)

    X_ref = reference[list(feature_cols)].astype(float).to_numpy()
    X_target = target[list(feature_cols)].astype(float).to_numpy()
    if not np.isfinite(X_ref).all() or not np.isfinite(X_target).all():
        raise ValueError("Feature support audit input contains NaN/inf. Clean or impute before formal audit.")

    if feature_config.standardize_by_reference:
        mu = np.mean(X_ref, axis=0)
        sigma = np.std(X_ref, axis=0)
        sigma[sigma == 0] = 1.0
        X_ref = (X_ref - mu) / sigma
        X_target = (X_target - mu) / sigma

    ref_labels = reference[config.label_col].astype(str).to_numpy()
    ref_concepts = reference[config.concept_col].astype(str).to_numpy()
    target_labels = target[config.label_col].astype(str).to_numpy()
    target_concepts = target[config.concept_col].astype(str).to_numpy()

    rows: List[Dict[str, Any]] = []
    k = int(feature_config.k_neighbors)
    for i in range(len(target)):
        x = X_target[i]
        d = np.sqrt(np.sum((X_ref - x) ** 2, axis=1))
        order = np.argsort(d)
        knn = order[: min(k, len(order))]
        same_label_mask = ref_labels == target_labels[i]
        same_concept_mask = ref_concepts == target_concepts[i]

        nearest_any = float(d[order[0]]) if len(order) else float("nan")
        nearest_same_label = float(np.min(d[same_label_mask])) if same_label_mask.any() else float("nan")
        nearest_same_concept = float(np.min(d[same_concept_mask])) if same_concept_mask.any() else float("nan")
        knn_same_label_ratio = float(np.mean(same_label_mask[knn])) if len(knn) else float("nan")
        knn_same_concept_ratio = float(np.mean(same_concept_mask[knn])) if len(knn) else float("nan")
        feature_support_score = float(np.nanmean([knn_same_label_ratio, knn_same_concept_ratio]))

        rows.append({
            config.file_col: target.loc[i, config.file_col],
            config.label_col: target.loc[i, config.label_col],
            config.concept_col: target.loc[i, config.concept_col],
            "feature_space_role": feature_config.feature_space_role,
            "feature_space_name": feature_config.feature_space_name,
            "k_neighbors": k,
            "nearest_any_distance": nearest_any,
            "nearest_same_label_distance": nearest_same_label,
            "nearest_same_concept_distance": nearest_same_concept,
            "knn_same_label_ratio": knn_same_label_ratio,
            "knn_same_concept_ratio": knn_same_concept_ratio,
            "feature_support_score": feature_support_score,
            "audit_role": "post_hoc_feature_support_audit_not_selection_objective",
        })
    return pd.DataFrame(rows)


# =============================================================================
# High-level audit entry points and IO
# =============================================================================


def _make_standard_summaries(
    file_bsm: pd.DataFrame,
    config: BSMConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    support_summary = summarize_support_distribution(file_bsm, config)
    label_summary = summarize_support_distribution(file_bsm, config, group_cols=[config.label_col])
    concept_summary = summarize_support_distribution(file_bsm, config, group_cols=[config.concept_col])
    bucket_summary = summarize_support_distribution(add_support_bucket(file_bsm), config, group_cols=["support_bucket"])
    return support_summary, label_summary, concept_summary, bucket_summary


def compute_bsm_audit_from_reference(
    reference_meta: pd.DataFrame,
    target_meta: pd.DataFrame,
    config: BSMConfig,
    dataset: Optional[str] = None,
    reference_name: str = "selected_reference",
    target_name: str = "target",
    support_reference_role: str = "selected_training_subset",
    predictions: Optional[pd.DataFrame] = None,
    prediction_file_col: Optional[str] = None,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    correct_col: str = "correct",
    confidence_col: Optional[str] = "confidence",
    seed_col: Optional[str] = "seed",
    extra_keep_cols: Optional[Sequence[str]] = None,
    input_paths: Optional[Mapping[str, Union[str, Path]]] = None,
) -> BSMResult:
    """Recommended entry point for small-sample / CBI experiments.

    reference_meta should be the selected training subset S for one method/seed/
    budget, not the entire train_pool, unless the experiment being audited is
    explicitly full-train-pool support.
    """
    config.validate()
    extra_keep_cols = _as_list(extra_keep_cols)

    reference = ensure_concept_and_file_level(
        reference_meta,
        config=config,
        extra_cols=extra_keep_cols,
        require_split_col=False,
        df_name="reference_meta",
    )
    target = ensure_concept_and_file_level(
        target_meta,
        config=config,
        extra_cols=extra_keep_cols,
        require_split_col=False,
        df_name="target_meta",
    )

    if reference.empty:
        raise ValueError("reference_meta is empty.")
    if target.empty:
        raise ValueError("target_meta is empty.")

    support_ref = build_support_reference(reference, config)
    keep_cols = [config.split_col] if config.split_col in target.columns else []
    keep_cols += [c for c in config.concept_cols if c in target.columns] + extra_keep_cols
    keep_cols = list(dict.fromkeys(keep_cols))
    file_bsm = compute_bsm_file_metrics(target, support_ref, config, keep_cols=keep_cols)

    support_summary, label_summary, concept_summary, bucket_summary = _make_standard_summaries(file_bsm, config)

    error_assoc = pd.DataFrame()
    if predictions is not None:
        pred_bsm = merge_predictions_with_bsm(
            file_bsm=file_bsm,
            predictions=predictions,
            config=config,
            prediction_file_col=prediction_file_col,
            y_true_col=y_true_col,
            y_pred_col=y_pred_col,
            correct_col=correct_col,
            confidence_col=confidence_col,
            seed_col=seed_col,
        )
        assoc = summarize_error_association(
            pred_bsm,
            config=config,
            seed_col=seed_col or "seed",
            confidence_col=confidence_col or "confidence",
        )
        # Store detailed association tables without creating a self-referential
        # pandas attrs cycle.  A cyclic attrs dict can make DataFrame.to_csv()
        # recurse when pandas deep-copies attrs during formatting.
        error_assoc = assoc["correlation_aggregate"].copy()
        error_assoc.attrs["tables"] = {
            name: table.copy()
            for name, table in assoc.items()
            if name != "correlation_aggregate" and isinstance(table, pd.DataFrame)
        }

    manifest = build_concept_manifest(
        config=config,
        dataset=dataset or config.dataset,
        reference_name=reference_name,
        target_name=target_name,
        n_reference_files=reference[config.file_col].nunique(),
        n_target_files=target[config.file_col].nunique(),
        n_reference_concepts=reference[config.concept_col].nunique(),
        n_target_concepts=target[config.concept_col].nunique(),
        support_reference_role=support_reference_role,
        input_paths=input_paths,
        extra={
            "reference_sha256": sha256_dataframe(reference),
            "target_sha256": sha256_dataframe(target),
            "file_bsm_sha256": sha256_dataframe(file_bsm),
        },
    )

    return BSMResult(
        file_bsm=file_bsm,
        support_summary=support_summary,
        label_summary=label_summary,
        concept_summary=concept_summary,
        bucket_summary=bucket_summary,
        error_association=error_assoc,
        concept_manifest=manifest,
        config=config,
    )


def compute_bsm_audit(
    file_meta: pd.DataFrame,
    config: BSMConfig,
    train_split: str = "train_pool",
    target_split: str = "val",
    dataset: Optional[str] = None,
    predictions: Optional[pd.DataFrame] = None,
    prediction_file_col: Optional[str] = None,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    correct_col: str = "correct",
    confidence_col: Optional[str] = "confidence",
    seed_col: Optional[str] = "seed",
    extra_keep_cols: Optional[Sequence[str]] = None,
    input_paths: Optional[Mapping[str, Union[str, Path]]] = None,
) -> BSMResult:
    """Split-wrapper entry point.

    This is appropriate for full train_pool-vs-target support audits. For
    small-sample random / label-uniform / CBI experiments, prefer
    compute_bsm_audit_from_reference() with selected_files as reference_meta.
    """
    config.validate()
    df = ensure_concept_and_file_level(
        file_meta,
        config=config,
        extra_cols=extra_keep_cols,
        require_split_col=config.formal_requires_split_col,
        df_name="file_meta",
    )
    train_meta = df[df[config.split_col].astype(str) == str(train_split)].copy()
    target_meta = df[df[config.split_col].astype(str) == str(target_split)].copy()
    if train_meta.empty:
        raise ValueError(f"No reference files found for split={train_split!r}.")
    if target_meta.empty:
        raise ValueError(f"No target files found for split={target_split!r}.")

    return compute_bsm_audit_from_reference(
        reference_meta=train_meta,
        target_meta=target_meta,
        config=config,
        dataset=dataset or config.dataset,
        reference_name=f"split:{train_split}",
        target_name=f"split:{target_split}",
        support_reference_role="full_split_reference_not_selected_subset",
        predictions=predictions,
        prediction_file_col=prediction_file_col,
        y_true_col=y_true_col,
        y_pred_col=y_pred_col,
        correct_col=correct_col,
        confidence_col=confidence_col,
        seed_col=seed_col,
        extra_keep_cols=extra_keep_cols,
        input_paths=input_paths,
    )


def save_bsm_result(result: BSMResult, out_dir: Union[str, Path], prefix: str = "") -> Dict[str, str]:
    """Save standard BSM result tables to CSV/JSON and output hashes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = f"{prefix}_" if prefix else ""
    paths: Dict[str, Path] = {
        "file_bsm": out / f"{p}file_bsm.csv",
        "support_summary": out / f"{p}support_summary.csv",
        "label_summary": out / f"{p}label_summary.csv",
        "concept_summary": out / f"{p}concept_summary.csv",
        "bucket_summary": out / f"{p}bucket_summary.csv",
        "error_association": out / f"{p}error_association.csv",
        "concept_manifest": out / f"{p}concept_manifest.json",
        "config": out / f"{p}bsm_config.json",
    }
    result.file_bsm.to_csv(paths["file_bsm"], index=False, encoding="utf-8-sig")
    result.support_summary.to_csv(paths["support_summary"], index=False, encoding="utf-8-sig")
    result.label_summary.to_csv(paths["label_summary"], index=False, encoding="utf-8-sig")
    result.concept_summary.to_csv(paths["concept_summary"], index=False, encoding="utf-8-sig")
    result.bucket_summary.to_csv(paths["bucket_summary"], index=False, encoding="utf-8-sig")
    error_association_to_save = result.error_association.copy()
    error_association_to_save.attrs = {}
    error_association_to_save.to_csv(paths["error_association"], index=False, encoding="utf-8-sig")
    paths["concept_manifest"].write_text(json.dumps(result.concept_manifest, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    paths["config"].write_text(json.dumps(asdict(result.config), ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")

    assoc_tables = result.error_association.attrs.get("tables", {}) if hasattr(result.error_association, "attrs") else {}
    for name, df in assoc_tables.items():
        if isinstance(df, pd.DataFrame):
            table_path = out / f"{p}{name}.csv"
            df.to_csv(table_path, index=False, encoding="utf-8-sig")
            paths[name] = table_path

    hash_rows = []
    for name, path in paths.items():
        path = Path(path)
        hash_rows.append({
            "name": name,
            "path": str(path),
            "exists": bool(path.exists()),
            "size_bytes": int(path.stat().st_size) if path.exists() else 0,
            "sha256": sha256_file(path),
        })
    hash_path = out / f"{p}output_hashes.csv"
    pd.DataFrame(hash_rows).to_csv(hash_path, index=False, encoding="utf-8-sig")
    paths["output_hashes"] = hash_path
    return {k: str(v) for k, v in paths.items()}


# =============================================================================
# Self-test
# =============================================================================


def _build_self_test_meta() -> pd.DataFrame:
    rows = []
    labels = ["healthy", "wear", "crack"]
    speeds = ["S1", "S2"]
    loads = ["L1", "L2"]
    file_id = 0
    for split in ["train_pool", "val"]:
        for lab in labels:
            for spd in speeds:
                for load in loads:
                    n = 2 if split == "train_pool" else 1
                    for _ in range(n):
                        file_id += 1
                        rows.append({
                            "file_key": f"{split}_{file_id:04d}",
                            "effective_split": split,
                            "label_8class": lab,
                            "speed_condition": spd,
                            "load_condition": load,
                            "x1": float(file_id),
                            "x2": float(file_id % 3),
                        })
    return pd.DataFrame(rows)


def self_test(out_dir: Optional[Union[str, Path]] = None) -> None:
    meta = _build_self_test_meta()
    config = BSMConfig(
        dataset="MCC5_SELF_TEST",
        file_col="file_key",
        concept_existing_policy="validate",
        weak_labels=["wear", "crack"],
    )

    # selected subset deliberately sparse: use one file per label, not whole train_pool.
    selected = meta[meta["effective_split"].eq("train_pool")].groupby("label_8class", group_keys=False).head(1).copy()
    target = meta[meta["effective_split"].eq("val")].copy()

    preds = target[["file_key", "label_8class"]].rename(columns={"label_8class": "y_true"}).copy()
    preds["y_pred"] = preds["y_true"]
    preds.loc[preds.index[::4], "y_pred"] = "healthy"
    preds["correct"] = (preds["y_true"] == preds["y_pred"]).map({True: "True", False: "False"})
    preds["confidence"] = 0.8
    preds["seed"] = 1

    result = compute_bsm_audit_from_reference(
        reference_meta=selected,
        target_meta=target,
        config=config,
        dataset="MCC5_SELF_TEST",
        reference_name="selected_sparse",
        target_name="val",
        support_reference_role="selected_training_subset",
        predictions=preds,
        y_true_col="y_true",
        y_pred_col="y_pred",
        correct_col="correct",
        confidence_col="confidence",
        seed_col="seed",
        extra_keep_cols=["effective_split"],
    )

    # Concept pollution guard.
    polluted = meta.copy()
    polluted["label_speed_load"] = "old_wrong_key"
    caught = False
    try:
        compute_bsm_audit(polluted, config=config, train_split="train_pool", target_split="val")
    except ValueError:
        caught = True
    if not caught:
        raise AssertionError("Self-test failed: old concept_col pollution was not caught.")

    # Aalto basename guard.
    caught = False
    try:
        bad_cfg = BSMConfig(dataset="Aalto_3012Hz", file_col="file_name")
        bad_cfg.validate()
    except ValueError:
        caught = True
    if not caught:
        raise AssertionError("Self-test failed: Aalto basename file_col was not rejected.")

    # Feature audit requires file-level.
    feature_cols = ["x1", "x2"]
    train_features = aggregate_window_features_to_file(selected, feature_cols, config, method="median", extra_stable_cols=["effective_split"])
    target_features = aggregate_window_features_to_file(target, feature_cols, config, method="median", extra_stable_cols=["effective_split"])
    feature_audit = compute_feature_support_audit(train_features, target_features, feature_cols, config)

    print("Self-test PASS: BSM metrics ran successfully.")
    print(f"n_target_files={len(result.file_bsm)}")
    print(f"bsm0_rate={float(result.support_summary['bsm0_rate'].iloc[0]):.4f}")
    print(f"lowcov_le1_rate={float(result.support_summary['lowcov_le1_rate'].iloc[0]):.4f}")
    print(f"feature_audit_rows={len(feature_audit)}")

    if out_dir:
        paths = save_bsm_result(result, out_dir=out_dir, prefix="self_test")
        feature_audit.to_csv(Path(out_dir) / "self_test_feature_support_audit.csv", index=False, encoding="utf-8-sig")
        print(f"out_dir={Path(out_dir).resolve()}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="V7 fixed BSM / coverage-risk metric library")
    parser.add_argument("--self_test", action="store_true", help="Run synthetic self-test.")
    parser.add_argument("--out_dir", default="", help="Optional output directory for self-test.")
    args = parser.parse_args()
    if args.self_test:
        self_test(out_dir=args.out_dir or None)
    else:
        parser.print_help()


__all__ = [
    "BSMConfig",
    "BSMResult",
    "FeatureSupportConfig",
    "assert_formal_input_path_allowed",
    "parse_bool_or_int_series",
    "make_concept_key",
    "validate_file_level_meta",
    "ensure_concept_and_file_level",
    "to_file_level_meta",
    "build_concept_manifest",
    "density_bsm",
    "metadata_support_saturation",
    "build_support_reference",
    "compute_bsm_file_metrics",
    "add_support_bucket",
    "summarize_support_distribution",
    "merge_predictions_with_bsm",
    "summarize_error_association",
    "aggregate_window_features_to_file",
    "compute_feature_support_audit",
    "compute_bsm_audit_from_reference",
    "compute_bsm_audit",
    "save_bsm_result",
]

if __name__ == "__main__":
    main()
