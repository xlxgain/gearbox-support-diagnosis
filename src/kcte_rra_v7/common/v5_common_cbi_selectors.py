#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v5_common_cbi_selectors_v3.py

Common same-budget selection functions for V5/V7 Coverage-aware / CBI experiments.
Version 3.1 keeps the v3 guards and delegates formal support-risk summaries to bsm_metrics.py.
Version 3.0 fixed the v2 audit issues:

1. Formal selectors require split_col by default, so no table can bypass the
   train_pool/train-only guard by dropping the split column.
2. Aalto / AGFD / Paderborn stable file-key checks use dataset-name containment,
   not exact dataset-name matching.
3. Formal CBI-LUCF requires label_col to be included in concept_cols.
4. design_contract / explicit_design summaries distinguish reachable and
   unreachable support0 concepts.
5. support_summary includes stable alias fields for downstream final-table code.
6. path guard uses token-level path parts instead of brittle substring scanning.
7. Generic group-uniform baselines remain available for Paderborn condition_id
   or N/M/F-token controls.

Important boundary
------------------
This module defines the unified CBI-LUCF selector for future formal reruns.
It is NOT a formula-identical reproduction of the old MCC5
AF2_mixed_weight_alpha0p5_eta0p25 selector.

Boundary with BSM
-----------------
CBI selects files. Formal support-risk summaries must be delegated to
bsm_metrics.py so CBI and BSM do not maintain two independent definitions of
BSM0 / low coverage / density risk.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import hashlib
import json
import math
import re
import time

import numpy as np
import pandas as pd


FORMAL_U_SOURCES = {"design_contract", "explicit_design", "train_pool"}
ORACLE_U_SOURCES = {"target", "val_target", "test_target", "val", "test", "all_data"}

DEFAULT_FORBIDDEN_PATH_TOKENS = (
    "v3",
    "archive",
    "archives",
    "old",
    "old_outputs",
    "old-output",
    "cache",
    "cached",
    "deprecated",
    "sandbox_oracle",
    "oracle_target",
    "target_aware",
)

MODULE_VERSION = "3.1-bsm-delegated"
FORMAL_CBI_SELECTOR_VERSION = "cbi_lucf_v1"
COMPLETE_FIRST_SELECTOR_VERSION = "cbi_complete_coverage_first_v1"
PRIORITY_RULE_LEXICOGRAPHIC = "lexicographic_blind_then_thin_then_density_gain"

LEGACY_AF2_NOTE = (
    "This common selector is the unified CBI-LUCF selector for future formal reruns. "
    "It is not a formula-identical reproduction of the old MCC5 "
    "AF2_mixed_weight_alpha0p5_eta0p25 selector."
)

RISKY_BASENAME_FILE_COLS = {"file_name", "filename", "basename", "name"}
DATASET_NAME_TOKENS_REQUIRING_STABLE_FILE_KEY = ("aalto", "agfd", "paderborn")


@dataclass(frozen=True)
class CBIConfig:
    """Configuration for same-budget file selection.

    file_col is intentionally required. For Aalto / Paderborn, use a stable
    file key such as relative_path, file_key, or record_id rather than a
    basename-only file_name. If you intentionally use basename file_name after a
    dataset-specific uniqueness audit, set allow_basename_file_col=True.

    formal_requires_split_col=True is the safe default: formal selectors must be
    able to prove that candidate rows come only from train_pool/train.
    """

    dataset: str
    file_col: str
    split_col: str = "effective_split"
    label_col: str = "label_8class"
    concept_cols: Tuple[str, ...] = ("label_8class", "speed_condition", "load_condition")
    speed_col: Optional[str] = "speed_condition"
    load_col: Optional[str] = "load_condition"
    allowed_candidate_splits: Tuple[str, ...] = ("train_pool", "train")
    density_alphas: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5)
    require_budget_ge_n_labels: bool = True
    random_state: int = 20260513
    concept_key_sep: str = "||"
    forbidden_path_tokens: Tuple[str, ...] = DEFAULT_FORBIDDEN_PATH_TOKENS
    allow_basename_file_col: bool = False
    formal_requires_split_col: bool = True
    require_label_in_concept_cols: bool = True
    allow_missing_split_col: bool = False  # legacy/debug escape hatch only
    notes: str = "formal CBI selectors are test-blind and train-pool-only by default"


@dataclass
class SelectionResult:
    """Container returned by all selectors."""

    selected: pd.DataFrame
    concept_support: pd.DataFrame
    support_summary: Dict[str, Any]
    manifest: Dict[str, Any]


# =============================================================================
# Generic utilities
# =============================================================================


def _stable_json(obj: Any, indent: Optional[int] = None) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, indent=indent)


def sha256_file(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dataframe(df: pd.DataFrame) -> str:
    if df.empty:
        return hashlib.sha256(b"EMPTY_DF").hexdigest()
    data = df.copy().sort_index(axis=1)
    try:
        data = data.sort_values(list(data.columns), kind="mergesort", na_position="last")
    except Exception:
        data = data.sort_index()
    payload = data.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_path_string(path: Union[str, Path]) -> str:
    return str(path).replace("\\", "/")


def _path_tokens(path: Union[str, Path]) -> List[str]:
    """Token-level path parts to avoid brittle substring matching."""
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
    """Lightweight token-level path guard for formal input paths."""
    pstr = _normalize_path_string(path).lower()
    if allow_tokens and any(str(t).lower() in pstr for t in allow_tokens):
        return
    tokens = set(_path_tokens(path))
    hits = [t for t in forbidden_tokens if str(t).lower() in tokens]
    if hits:
        raise ValueError(
            f"Forbidden formal input path token(s) detected: {hits}. Path={path}. "
            "Do not use V3/archive/old/cache/deprecated/sandbox inputs for formal CBI."
        )


def _require_columns(df: pd.DataFrame, cols: Sequence[str], where: str = "dataframe") -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s) in {where}: {missing}")


def _dataset_requires_stable_file_key(dataset: str) -> bool:
    key = str(dataset).strip().lower()
    return any(token in key for token in DATASET_NAME_TOKENS_REQUIRING_STABLE_FILE_KEY)


def validate_file_col_configuration(df: pd.DataFrame, config: CBIConfig) -> None:
    """Validate that the configured file identifier is explicit and dataset-safe."""
    if not isinstance(config.file_col, str) or not config.file_col.strip():
        raise ValueError(
            "CBIConfig.file_col must be explicitly configured. Use a stable file key "
            "such as file_key, relative_path, record_id, or a dataset-locked file_name."
        )
    if config.file_col not in df.columns:
        raise KeyError(f"Configured file_col='{config.file_col}' is missing from candidate dataframe.")

    file_col_key = str(config.file_col).strip().lower()
    if (
        _dataset_requires_stable_file_key(config.dataset)
        and file_col_key in RISKY_BASENAME_FILE_COLS
        and not config.allow_basename_file_col
    ):
        raise ValueError(
            f"Dataset '{config.dataset}' should not use basename-only file_col='{config.file_col}' "
            "for formal selection because different records may share the same basename. "
            "Use relative_path/file_key/record_id, or set allow_basename_file_col=True only after "
            "a dataset-specific uniqueness audit."
        )


def validate_concept_configuration(config: CBIConfig, require_label_in_concept: Optional[bool] = None) -> None:
    """Validate dataset-native concept definition for formal CBI."""
    if not config.concept_cols:
        raise ValueError("config.concept_cols must not be empty.")
    require_label = config.require_label_in_concept_cols if require_label_in_concept is None else require_label_in_concept
    if require_label and config.label_col not in config.concept_cols:
        raise ValueError(
            "Formal CBI-LUCF requires label_col to be included in concept_cols. "
            f"label_col={config.label_col!r}, concept_cols={config.concept_cols!r}."
        )


def make_concept_key_frame(
    df: pd.DataFrame,
    concept_cols: Sequence[str],
    sep: str = "||",
    output_col: str = "concept_key",
) -> pd.DataFrame:
    """Return a copy with a stable string concept key from dataset-native concept columns."""
    _require_columns(df, concept_cols, "concept source")
    out = df.copy()
    pieces = []
    for c in concept_cols:
        pieces.append(out[c].astype("string").fillna("<NA>"))
    out[output_col] = pieces[0]
    for p in pieces[1:]:
        out[output_col] = out[output_col] + sep + p
    out[output_col] = out[output_col].astype(str)
    return out


def collapse_to_file_meta(df: pd.DataFrame, config: CBIConfig) -> pd.DataFrame:
    """Convert a possibly window-level table into one row per file.

    Raises if file-level metadata are inconsistent within a file.
    """
    validate_file_col_configuration(df, config)
    validate_concept_configuration(config)

    required = [config.file_col, config.label_col, *config.concept_cols]

    split_present = config.split_col in df.columns
    if config.formal_requires_split_col and not split_present and not config.allow_missing_split_col:
        raise ValueError(
            f"Formal CBI requires split_col={config.split_col!r} to prove train_pool/train-only selection. "
            "If this is a legacy/debug already-filtered table, set allow_missing_split_col=True explicitly."
        )
    if split_present:
        required.append(config.split_col)

    _require_columns(df, required, "candidate dataframe")

    meta_cols: List[str] = []
    for c in [config.file_col, config.split_col, config.label_col, *config.concept_cols]:
        if c in df.columns and c not in meta_cols:
            meta_cols.append(c)

    checks = [c for c in meta_cols if c != config.file_col]
    if checks:
        nunique = df.groupby(config.file_col, dropna=False)[checks].nunique(dropna=False)
        bad_mask = (nunique > 1).any(axis=1)
        if bool(bad_mask.any()):
            bad_files = list(nunique.index[bad_mask][:10])
            raise ValueError(
                "File-level metadata are inconsistent within the same file. "
                f"Examples={bad_files}. Check split/label/concept lineage before selection."
            )

    file_meta = df[meta_cols].drop_duplicates(config.file_col).reset_index(drop=True)
    file_meta = make_concept_key_frame(
        file_meta, config.concept_cols, sep=config.concept_key_sep, output_col="concept_key"
    )
    return file_meta


def validate_candidate_pool(df: pd.DataFrame, config: CBIConfig) -> pd.DataFrame:
    """Validate and return one-row-per-file candidate pool."""
    file_meta = collapse_to_file_meta(df, config)
    if config.split_col in file_meta.columns:
        observed = set(file_meta[config.split_col].astype(str).unique())
        allowed = set(str(s) for s in config.allowed_candidate_splits)
        forbidden = sorted(observed - allowed)
        if forbidden:
            raise ValueError(
                f"Candidate pool contains non-train split(s): {forbidden}. "
                f"Allowed={sorted(allowed)}. Formal CBI must select only from train_pool/train."
            )
    elif config.formal_requires_split_col and not config.allow_missing_split_col:
        # Defensive duplicate check; collapse_to_file_meta should already raise.
        raise ValueError(f"Candidate pool is missing split_col={config.split_col!r}.")
    if file_meta[config.file_col].duplicated().any():
        raise ValueError("Candidate pool is not file-unique after metadata collapse.")
    if file_meta.empty:
        raise ValueError("Candidate pool is empty.")
    return file_meta


def validate_u_select_source(u_source: str, allow_oracle: bool = False) -> None:
    src = str(u_source).strip().lower()
    if src in ORACLE_U_SOURCES and not allow_oracle:
        raise ValueError(
            f"u_source='{u_source}' is oracle/target-aware and is forbidden for formal CBI. "
            "Use 'design_contract', 'explicit_design', or 'train_pool'."
        )
    if src not in FORMAL_U_SOURCES and not allow_oracle:
        raise ValueError(
            f"Unknown formal u_source='{u_source}'. Allowed formal sources={sorted(FORMAL_U_SOURCES)}."
        )


def build_u_select(
    candidate_pool: pd.DataFrame,
    config: CBIConfig,
    u_source: str = "train_pool",
    explicit_universe: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]], Sequence[Tuple[Any, ...]], Sequence[str]]] = None,
    allow_oracle: bool = False,
) -> pd.DataFrame:
    """Build U_select concept universe for selection.

    Formal choices:
    - train_pool: unique concepts present in candidate_pool.
    - design_contract / explicit_design: explicit pre-declared universe supplied by user.

    Forbidden by default:
    - val/test/target/all_data derived universe.
    """
    validate_u_select_source(u_source, allow_oracle=allow_oracle)
    pool = validate_candidate_pool(candidate_pool, config)

    src = str(u_source).strip().lower()
    if src == "train_pool":
        u = pool[list(config.concept_cols)].drop_duplicates().reset_index(drop=True)
    else:
        if explicit_universe is None:
            raise ValueError(
                f"u_source='{u_source}' requires explicit_universe. "
                "Pass a pre-declared design universe, not val/test target concepts."
            )
        if isinstance(explicit_universe, pd.DataFrame):
            _require_columns(explicit_universe, config.concept_cols, "explicit_universe")
            u = explicit_universe[list(config.concept_cols)].drop_duplicates().reset_index(drop=True)
        else:
            rows: List[Dict[str, Any]] = []
            for item in explicit_universe:
                if isinstance(item, str):
                    parts = item.split(config.concept_key_sep)
                    if len(parts) != len(config.concept_cols):
                        raise ValueError(
                            f"Concept key '{item}' does not match concept_cols={config.concept_cols}."
                        )
                    rows.append(dict(zip(config.concept_cols, parts)))
                elif isinstance(item, Mapping):
                    rows.append({c: item[c] for c in config.concept_cols})
                else:
                    tup = tuple(item)  # type: ignore[arg-type]
                    if len(tup) != len(config.concept_cols):
                        raise ValueError(
                            f"Concept tuple {tup} does not match concept_cols={config.concept_cols}."
                        )
                    rows.append(dict(zip(config.concept_cols, tup)))
            u = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)

    u = make_concept_key_frame(u, config.concept_cols, sep=config.concept_key_sep, output_col="concept_key")
    if u.empty:
        raise ValueError("U_select is empty.")
    return u


def validate_candidate_concepts_in_u_select(
    candidate_pool: pd.DataFrame,
    u_select: pd.DataFrame,
    config: CBIConfig,
    allow_outside_u: bool = False,
) -> None:
    """Ensure candidate concepts are covered by U_select for formal coverage selection."""
    _require_columns(candidate_pool, ["concept_key"], "candidate pool")
    _require_columns(u_select, ["concept_key"], "U_select")
    outside = sorted(set(candidate_pool["concept_key"].astype(str)) - set(u_select["concept_key"].astype(str)))
    if outside and not allow_outside_u:
        examples = outside[:10]
        raise ValueError(
            "Candidate pool contains concept(s) not present in U_select. "
            f"n_outside={len(outside)}, examples={examples}. "
            "For formal CBI, use a complete design universe or u_source='train_pool'."
        )


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def _check_budget(pool: pd.DataFrame, budget: int) -> None:
    if not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"budget must be a positive integer, got {budget!r}")
    if budget > len(pool):
        raise ValueError(f"budget={budget} exceeds candidate pool size={len(pool)}")


def allocate_group_quotas(
    pool: pd.DataFrame,
    group_cols: Sequence[str],
    budget: int,
    seed: int = 0,
    require_all_groups: bool = True,
) -> Dict[Tuple[Any, ...], int]:
    """Allocate a near-uniform integer budget over groups without exceeding capacities."""
    _require_columns(pool, group_cols, "quota pool")
    _check_budget(pool, budget)

    raw_counts = pool.groupby(list(group_cols), dropna=False).size().to_dict()
    counts = {k if isinstance(k, tuple) else (k,): int(v) for k, v in raw_counts.items()}
    groups = list(counts.keys())
    if require_all_groups and budget < len(groups):
        raise ValueError(
            f"budget={budget} is smaller than number of groups={len(groups)} for group_cols={group_cols}. "
            "Reduce group granularity or increase budget."
        )

    rng = _rng(seed)
    rng.shuffle(groups)
    quotas = {g: 0 for g in groups}
    remaining = int(budget)

    if require_all_groups:
        for g in groups:
            if remaining <= 0:
                break
            if counts[g] > 0:
                quotas[g] = 1
                remaining -= 1

    while remaining > 0:
        eligible = [g for g in groups if quotas[g] < counts[g]]
        if not eligible:
            raise ValueError("Cannot allocate full budget because group capacities are exhausted.")
        min_q = min(quotas[g] for g in eligible)
        tied = [g for g in eligible if quotas[g] == min_q]
        g = tied[int(rng.integers(0, len(tied)))]
        quotas[g] += 1
        remaining -= 1

    return quotas


def _sample_by_group_quotas(
    pool: pd.DataFrame,
    quotas: Mapping[Tuple[Any, ...], int],
    group_cols: Sequence[str],
    seed: int,
    rule: str,
) -> pd.DataFrame:
    rng = _rng(seed)
    parts = []
    for group, quota in quotas.items():
        if quota <= 0:
            continue
        mask = np.ones(len(pool), dtype=bool)
        for col, val in zip(group_cols, group):
            mask &= (pool[col].to_numpy() == val)
        sub = pool.loc[mask].copy()
        if len(sub) < quota:
            raise ValueError(f"Group={group} has capacity={len(sub)} < quota={quota}")
        chosen_idx = rng.choice(sub.index.to_numpy(), size=quota, replace=False)
        part = sub.loc[chosen_idx].copy()
        part["selection_rule"] = rule
        part["quota_group"] = str(group)
        part["quota_value"] = int(quota)
        parts.append(part)
    if not parts:
        return pool.iloc[[]].copy()
    out = pd.concat(parts, axis=0).drop_duplicates().reset_index(drop=True)
    out["selection_order"] = np.arange(1, len(out) + 1)
    return out


# =============================================================================
# Risk and support summaries
# =============================================================================


def _load_bsm_api() -> Tuple[Any, Any]:
    """Load the formal BSM API from the sibling common module.

    V7 policy: CBI selectors may compute priorities for selection, but formal
    BSM0 / lowcov / density-risk summaries must be produced through
    bsm_metrics.py.  This helper supports both package import and direct script
    execution from the common directory.
    """
    try:
        from .bsm_metrics import BSMConfig, compute_bsm_audit_from_reference  # type: ignore
        return BSMConfig, compute_bsm_audit_from_reference
    except Exception:
        try:
            from bsm_metrics import BSMConfig, compute_bsm_audit_from_reference  # type: ignore
            return BSMConfig, compute_bsm_audit_from_reference
        except Exception:
            # Development fallback used only when this file is tested next to the
            # temporary repaired filename.  Formal V7 should provide bsm_metrics.py.
            try:
                from bsm_metrics_v7_fixed import BSMConfig, compute_bsm_audit_from_reference  # type: ignore
                return BSMConfig, compute_bsm_audit_from_reference
            except Exception as exc:  # pragma: no cover
                raise ImportError(
                    "v5_common_cbi_selectors requires bsm_metrics.py in the same "
                    "common package/directory. Place the repaired BSM public function "
                    "at src/kcte_rra_v7/common/bsm_metrics.py before running formal CBI."
                ) from exc


def _make_bsm_config_from_cbi(config: CBIConfig) -> Any:
    BSMConfig, _ = _load_bsm_api()
    return BSMConfig(
        dataset=config.dataset,
        file_col=config.file_col,
        split_col=config.split_col,
        label_col=config.label_col,
        concept_cols=list(config.concept_cols),
        concept_col="concept_key",
        concept_key_sep=config.concept_key_sep,
        concept_existing_policy="validate",
        density_alphas=list(config.density_alphas),
        metadata_support_target=3,
        grid_source="CBI U_select concept universe",
        grid_declared_before_performance=True,
        target_performance_used_for_grid=False,
        allow_basename_file_col=config.allow_basename_file_col,
        formal_requires_split_col=False,
    )


def _build_u_select_as_bsm_target(u_select: pd.DataFrame, config: CBIConfig) -> pd.DataFrame:
    """Represent U_select concepts as pseudo target files for BSM audit.

    BSM is file-level, while CBI's support summary is concept-universe level.
    We therefore create one pseudo target file per U_select concept.  This keeps
    the BSM formula and field generation centralized in bsm_metrics.py while
    preserving CBI's concept-support table.
    """
    _require_columns(u_select, ["concept_key", *config.concept_cols], "U_select")
    target = u_select[[*config.concept_cols, "concept_key"]].drop_duplicates("concept_key").copy()
    target[config.file_col] = "U_SELECT::" + target["concept_key"].astype(str)
    if config.split_col not in target.columns:
        target[config.split_col] = "u_select"
    return target.reset_index(drop=True)


def _candidate_concept_reachability(candidate_pool: pd.DataFrame) -> pd.DataFrame:
    _require_columns(candidate_pool, ["concept_key"], "candidate pool")
    reach = (
        candidate_pool.groupby("concept_key", dropna=False)
        .size()
        .rename("candidate_pool_capacity")
        .reset_index()
    )
    reach["candidate_reachable"] = reach["candidate_pool_capacity"] > 0
    return reach


def _density_col_alias_from_bsm(col: str) -> Optional[str]:
    """Map bsm_metrics density columns to legacy CBI summary aliases."""
    if not col.startswith("density_bsm_alpha_"):
        return None
    token = col.replace("density_bsm_alpha_", "")
    try:
        alpha = float(token.replace("p", ".").replace("m", "-"))
    except Exception:
        return f"density_risk_alpha_{token}"
    # Match historical CBI names: 1.0 -> density_risk_alpha_1 and 1p0 alias.
    return f"density_risk_alpha_{alpha:g}"


def compute_concept_support(
    selected: pd.DataFrame,
    u_select: pd.DataFrame,
    config: CBIConfig,
    candidate_pool: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute selected-files support over U_select by delegating to BSM.

    This function intentionally does not maintain a separate BSM implementation.
    It calls bsm_metrics.compute_bsm_audit_from_reference() using selected files
    as the reference set S and one pseudo target file per U_select concept.
    """
    _require_columns(selected, [config.file_col, "concept_key", *config.concept_cols], "selected dataframe")
    _require_columns(u_select, ["concept_key", *config.concept_cols], "U_select")
    _, compute_bsm_audit_from_reference = _load_bsm_api()
    bsm_config = _make_bsm_config_from_cbi(config)
    target = _build_u_select_as_bsm_target(u_select, config)

    bsm_result = compute_bsm_audit_from_reference(
        reference_meta=selected,
        target_meta=target,
        config=bsm_config,
        dataset=config.dataset,
        reference_name="cbi_selected_files",
        target_name="u_select_concepts_as_pseudo_files",
        support_reference_role="selected_training_subset_for_cbi_support_summary",
    )

    fb = bsm_result.file_bsm.copy()
    bsm_cols = [
        "concept_key",
        "same_concept_support",
        "bsm0",
        "support1",
        "support2",
        "support_ge3",
        "lowcov_le1",
        "lowcov_le2",
    ]
    bsm_cols += [c for c in fb.columns if c.startswith("density_bsm_alpha_")]
    bsm_cols += [c for c in fb.columns if c.startswith("metadata_support_saturation_t")]
    bsm_cols = list(dict.fromkeys([c for c in bsm_cols if c in fb.columns]))
    out = u_select[[*config.concept_cols, "concept_key"]].drop_duplicates("concept_key").merge(
        fb[bsm_cols],
        on="concept_key",
        how="left",
        validate="one_to_one",
    )
    out["support_count"] = out["same_concept_support"].fillna(0).astype(int)

    if candidate_pool is not None:
        reach = _candidate_concept_reachability(candidate_pool)
        out = out.merge(reach, on="concept_key", how="left")
        out["candidate_pool_capacity"] = out["candidate_pool_capacity"].fillna(0).astype(int)
        out["candidate_reachable"] = out["candidate_reachable"].where(out["candidate_reachable"].notna(), False).astype(bool)
    else:
        out["candidate_pool_capacity"] = np.nan
        out["candidate_reachable"] = True

    out["support_bin"] = pd.cut(
        out["support_count"],
        bins=[-1, 0, 1, 2, math.inf],
        labels=["support0", "support1", "support2", "support_ge3"],
    ).astype(str)

    # Legacy CBI density column aliases for downstream tables.
    for col in [c for c in out.columns if c.startswith("density_bsm_alpha_")]:
        alias = _density_col_alias_from_bsm(col)
        if alias and alias not in out.columns:
            out[alias] = out[col]
        token = col.replace("density_bsm_alpha_", "")
        alias_p = f"density_risk_alpha_{token}"
        if alias_p not in out.columns:
            out[alias_p] = out[col]

    out.attrs["bsm_delegate"] = {
        "module": "bsm_metrics.py",
        "entrypoint": "compute_bsm_audit_from_reference",
        "reference_role": "selected_training_subset_for_cbi_support_summary",
        "target_role": "u_select_concepts_as_pseudo_files",
        "concept_manifest": bsm_result.concept_manifest,
        "support_summary": bsm_result.support_summary.iloc[0].to_dict() if len(bsm_result.support_summary) else {},
        "file_bsm_sha256": sha256_dataframe(fb),
    }
    return out


def _rate(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else float("nan")


def _mean_col(df: pd.DataFrame, col: str) -> float:
    return float(pd.to_numeric(df[col], errors="coerce").mean()) if col in df.columns and len(df) else float("nan")


def summarize_selection_support(
    selected: pd.DataFrame,
    u_select: pd.DataFrame,
    config: CBIConfig,
    budget: int,
    selector_name: str,
    u_source: str,
    candidate_pool: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    concept_support = compute_concept_support(selected, u_select, config, candidate_pool=candidate_pool)
    s = concept_support["support_count"]
    total_u = int(len(concept_support))
    reachable_mask = concept_support["candidate_reachable"].astype(bool)
    unreachable_mask = ~reachable_mask
    reachable = concept_support.loc[reachable_mask].copy()
    sr = reachable["support_count"] if len(reachable) else pd.Series(dtype=int)

    summary: Dict[str, Any] = {
        "dataset": config.dataset,
        "selector_name": selector_name,
        "budget": int(budget),
        "n_selected_files": int(len(selected)),
        "n_candidate_files_used_for_selection": None,
        "u_source": u_source,
        "n_concepts_in_u_select": total_u,
        "n_reachable_concepts_from_candidate_pool": int(reachable_mask.sum()),
        "n_unreachable_concepts_from_candidate_pool": int(unreachable_mask.sum()),
        "unreachable_concept_rate": _rate(unreachable_mask),
        "support0_count": int((s == 0).sum()),
        "support1_count": int((s == 1).sum()),
        "support2_count": int((s == 2).sum()),
        "support_ge3_count": int((s >= 3).sum()),
        "support0_rate": _rate(s == 0),
        "support1_rate": _rate(s == 1),
        "support2_rate": _rate(s == 2),
        "support_ge3_rate": _rate(s >= 3),
        "lowcov_le1_rate": _rate(s <= 1),
        "lowcov_le2_rate": _rate(s <= 2),
        "support_mean": float(s.mean()) if total_u else float("nan"),
        "support_median": float(s.median()) if total_u else float("nan"),
        "mean_support_count": float(s.mean()) if total_u else float("nan"),
        "median_support_count": float(s.median()) if total_u else float("nan"),
        "support0_reachable_count": int(((concept_support["support_count"] == 0) & reachable_mask).sum()),
        "support0_unreachable_count": int(((concept_support["support_count"] == 0) & unreachable_mask).sum()),
        "support0_reachable_rate": _rate(sr == 0) if len(reachable) else float("nan"),
        "lowcov_le1_reachable_rate": _rate(sr <= 1) if len(reachable) else float("nan"),
        "lowcov_le2_reachable_rate": _rate(sr <= 2) if len(reachable) else float("nan"),
        "support_mean_reachable": float(sr.mean()) if len(reachable) else float("nan"),
        "support_median_reachable": float(sr.median()) if len(reachable) else float("nan"),
        "bsm_summary_backend": "bsm_metrics.compute_bsm_audit_from_reference",
        "cbi_internal_bsm_summary": False,
    }

    for a in config.density_alphas:
        # Values come from BSM-generated density_bsm_alpha_* columns.
        safe_alpha = str(float(a)).replace(".", "p").replace("-", "m")
        bsm_col = f"density_bsm_alpha_{safe_alpha}"
        val = _mean_col(concept_support, bsm_col)
        key = f"density_risk_alpha_{float(a):g}"
        summary[key] = val
        alias = f"density_risk_alpha_{str(float(a)).replace('.', 'p')}"
        summary[alias] = val
        if len(reachable):
            summary[f"{key}_reachable"] = _mean_col(reachable, bsm_col)
            summary[f"{alias}_reachable"] = summary[f"{key}_reachable"]

    if config.label_col in selected.columns:
        label_counts = selected[config.label_col].value_counts(dropna=False).sort_index()
        summary["label_counts"] = {str(k): int(v) for k, v in label_counts.items()}
        summary["label_count_min"] = int(label_counts.min()) if len(label_counts) else 0
        summary["label_count_max"] = int(label_counts.max()) if len(label_counts) else 0
        summary["label_count_range"] = int(label_counts.max() - label_counts.min()) if len(label_counts) else 0

    # Keep a compact proof that BSM was actually called.  Do not store full
    # DataFrames in JSON manifests.
    bsm_delegate = dict(concept_support.attrs.get("bsm_delegate", {}))
    if bsm_delegate:
        bsm_delegate.pop("concept_manifest", None)
        bsm_delegate.pop("support_summary", None)
        summary["bsm_delegate_entrypoint"] = bsm_delegate.get("entrypoint")
        summary["bsm_delegate_file_bsm_sha256"] = bsm_delegate.get("file_bsm_sha256")

    return concept_support, summary


def _manifest(
    config: CBIConfig,
    selector_name: str,
    budget: int,
    seed: int,
    u_source: str,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    is_cbi = str(selector_name).startswith("cbi")
    formal_u_source = str(u_source).lower() in FORMAL_U_SOURCES
    m = {
        "created_at_unix": time.time(),
        "module": "v5_common_cbi_selectors.py",
        "module_version": MODULE_VERSION,
        "selector_name": selector_name,
        "selector_family": "CBI-LUCF" if selector_name == FORMAL_CBI_SELECTOR_VERSION else ("CBI" if is_cbi else "baseline"),
        "selector_version": selector_name if is_cbi else "baseline_v1",
        "legacy_af2_compatible": False if is_cbi else None,
        "legacy_mcc5_af2_reproduction": False if is_cbi else None,
        "legacy_af2_note": LEGACY_AF2_NOTE if is_cbi else None,
        "dataset": config.dataset,
        "file_col": config.file_col,
        "split_col": config.split_col,
        "concept_cols": list(config.concept_cols),
        "label_col_in_concept_cols": config.label_col in config.concept_cols,
        "budget": int(budget),
        "seed": int(seed),
        "u_source": u_source,
        "formal_u_source": formal_u_source,
        "formal_test_blind": formal_u_source,
        "formal_requires_split_col": bool(config.formal_requires_split_col),
        "allow_missing_split_col": bool(config.allow_missing_split_col),
        "uses_classifier_loss": False,
        "uses_val_accuracy": False,
        "uses_test_accuracy": False,
        "uses_val_or_test_target_concepts_for_formal_selection": False,
        "config": asdict(config),
    }
    if extra:
        m.update(dict(extra))
    return m


def _make_result(
    selected: pd.DataFrame,
    u_select: pd.DataFrame,
    config: CBIConfig,
    budget: int,
    selector_name: str,
    seed: int,
    u_source: str,
    candidate_n: int,
    candidate_pool: Optional[pd.DataFrame] = None,
    extra_manifest: Optional[Mapping[str, Any]] = None,
) -> SelectionResult:
    selected = selected.copy()
    if len(selected) != budget:
        raise RuntimeError(f"Selector '{selector_name}' returned {len(selected)} files, expected budget={budget}.")
    if selected[config.file_col].duplicated().any():
        raise RuntimeError(f"Selector '{selector_name}' returned duplicated files.")

    selected["selected_file_id"] = selected[config.file_col].astype(str)
    selected["selector_name"] = selector_name
    selected["selector_version"] = selector_name if str(selector_name).startswith("cbi") else "baseline_v1"

    concept_support, summary = summarize_selection_support(
        selected,
        u_select,
        config,
        budget=budget,
        selector_name=selector_name,
        u_source=u_source,
        candidate_pool=candidate_pool,
    )
    summary["n_candidate_files_used_for_selection"] = int(candidate_n)

    manifest = _manifest(
        config,
        selector_name=selector_name,
        budget=budget,
        seed=seed,
        u_source=u_source,
        extra=extra_manifest,
    )
    manifest["candidate_pool_sha256"] = sha256_dataframe(candidate_pool) if candidate_pool is not None else None
    manifest["u_select_sha256"] = sha256_dataframe(u_select)
    manifest["selected_sha256"] = sha256_dataframe(selected)
    manifest["concept_support_sha256"] = sha256_dataframe(concept_support)
    manifest["support_summary"] = summary

    return SelectionResult(selected=selected, concept_support=concept_support, support_summary=summary, manifest=manifest)


# =============================================================================
# Baseline selectors
# =============================================================================


def select_random_budget(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
) -> SelectionResult:
    """Plain same-budget random baseline."""
    seed = config.random_state if seed is None else int(seed)
    pool = validate_candidate_pool(candidate_pool, config)
    _check_budget(pool, budget)
    if u_select is None:
        u_select = build_u_select(pool, config, u_source=u_source)
    validate_candidate_concepts_in_u_select(pool, u_select, config)
    idx = _rng(seed).choice(pool.index.to_numpy(), size=budget, replace=False)
    selected = pool.loc[idx].copy().reset_index(drop=True)
    selected["selection_rule"] = "random_budget"
    selected["selection_order"] = np.arange(1, budget + 1)
    return _make_result(
        selected, u_select, config, budget, "random_budget", seed, u_source, candidate_n=len(pool), candidate_pool=pool
    )


def select_label_uniform_random(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
) -> SelectionResult:
    """Key confounder-control baseline: label-uniform random under same budget."""
    seed = config.random_state if seed is None else int(seed)
    pool = validate_candidate_pool(candidate_pool, config)
    _check_budget(pool, budget)
    if u_select is None:
        u_select = build_u_select(pool, config, u_source=u_source)
    validate_candidate_concepts_in_u_select(pool, u_select, config)
    quotas = allocate_group_quotas(
        pool, [config.label_col], budget, seed=seed, require_all_groups=config.require_budget_ge_n_labels
    )
    selected = _sample_by_group_quotas(pool, quotas, [config.label_col], seed=seed, rule="label_uniform_random")
    return _make_result(
        selected, u_select, config, budget, "label_uniform_random", seed, u_source, len(pool), candidate_pool=pool,
        extra_manifest={"label_quota": {str(k): int(v) for k, v in quotas.items()}},
    )


def select_group_uniform_random(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    group_cols: Sequence[str],
    selector_name: str,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
    require_all_groups: bool = False,
) -> SelectionResult:
    """Generic same-budget group-uniform random baseline.

    Use this for Paderborn condition_id or N/M/F-token controls, e.g.
    group_cols=["condition_id"] or ["N_token", "M_token", "F_token"].
    """
    seed = config.random_state if seed is None else int(seed)
    pool = validate_candidate_pool(candidate_pool, config)
    _require_columns(pool, group_cols, "candidate pool")
    _check_budget(pool, budget)
    if u_select is None:
        u_select = build_u_select(pool, config, u_source=u_source)
    validate_candidate_concepts_in_u_select(pool, u_select, config)
    quotas = allocate_group_quotas(pool, group_cols, budget, seed=seed, require_all_groups=require_all_groups)
    selected = _sample_by_group_quotas(pool, quotas, group_cols, seed=seed, rule=selector_name)
    return _make_result(
        selected, u_select, config, budget, selector_name, seed, u_source, len(pool), candidate_pool=pool,
        extra_manifest={"group_cols": list(group_cols), "group_quota": {str(k): int(v) for k, v in quotas.items()}},
    )


def select_condition_balanced_random(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
) -> SelectionResult:
    if not config.speed_col or not config.load_col:
        raise ValueError("config.speed_col and config.load_col are required for this MCC5-style condition baseline.")
    return select_group_uniform_random(
        candidate_pool,
        budget,
        config,
        group_cols=[config.speed_col, config.load_col],
        selector_name="condition_balanced_random",
        seed=seed,
        u_select=u_select,
        u_source=u_source,
        require_all_groups=False,
    )


def select_label_speed_balanced_random(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
) -> SelectionResult:
    if not config.speed_col:
        raise ValueError("config.speed_col is required for label-speed baseline.")
    return select_group_uniform_random(
        candidate_pool,
        budget,
        config,
        group_cols=[config.label_col, config.speed_col],
        selector_name="label_speed_balanced_random",
        seed=seed,
        u_select=u_select,
        u_source=u_source,
        require_all_groups=False,
    )


def select_label_load_balanced_random(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
) -> SelectionResult:
    if not config.load_col:
        raise ValueError("config.load_col is required for label-load baseline.")
    return select_group_uniform_random(
        candidate_pool,
        budget,
        config,
        group_cols=[config.label_col, config.load_col],
        selector_name="label_load_balanced_random",
        seed=seed,
        u_select=u_select,
        u_source=u_source,
        require_all_groups=False,
    )


# =============================================================================
# Coverage-aware selectors
# =============================================================================


def _marginal_gain_for_concept(current_count: int, alpha: float) -> float:
    n = float(current_count)
    return math.exp(-alpha * n) - math.exp(-alpha * (n + 1.0))


def _greedy_coverage_select_from_pool(
    pool: pd.DataFrame,
    quota: int,
    u_keys: Sequence[str],
    seed: int,
    alpha: float,
    already_selected_files: Optional[set] = None,
    initial_support: Optional[Mapping[str, int]] = None,
    rule: str = "cbi_complete_coverage_first",
) -> pd.DataFrame:
    """Greedy concave coverage selection with lexicographic priority."""
    if quota <= 0:
        return pool.iloc[[]].copy()
    rng = _rng(seed)
    selected_rows = []
    selected_files = set() if already_selected_files is None else set(already_selected_files)
    support = {str(k): 0 for k in u_keys}
    if initial_support:
        support.update({str(k): int(v) for k, v in initial_support.items()})

    candidates = pool.copy()
    if len(candidates) < quota:
        raise ValueError(f"Greedy pool capacity={len(candidates)} < quota={quota}")

    for step in range(quota):
        best_priority: Optional[Tuple[int, int, float]] = None
        best_indices: List[Any] = []
        for idx, row in candidates.iterrows():
            file_id = str(row["__file_id_for_internal__"])
            if file_id in selected_files:
                continue
            key = str(row["concept_key"])
            before = int(support.get(key, 0))
            gain = _marginal_gain_for_concept(before, alpha=alpha)
            # Lexicographic complete-coverage-first priority:
            # 1) support0 blind concepts;
            # 2) support1 thin concepts;
            # 3) concave density marginal gain.
            priority = (int(before == 0), int(before == 1), float(gain))
            if best_priority is None or priority > best_priority:
                best_priority = priority
                best_indices = [idx]
            elif priority == best_priority:
                best_indices.append(idx)

        if not best_indices:
            break

        chosen_idx = best_indices[int(rng.integers(0, len(best_indices)))]
        row = candidates.loc[chosen_idx].copy()
        key = str(row["concept_key"])
        before = int(support.get(key, 0))
        gain = _marginal_gain_for_concept(before, alpha=alpha)
        row["selection_rule"] = rule
        row["selection_step_local"] = step + 1
        row["concept_support_before"] = before
        row["density_marginal_gain_alpha"] = gain
        row["priority_rule"] = PRIORITY_RULE_LEXICOGRAPHIC
        row["priority_tuple"] = _stable_json((int(before == 0), int(before == 1), float(gain)))
        row["fills_blind_concept"] = bool(before == 0)
        row["repairs_thin_support1"] = bool(before == 1)
        selected_rows.append(row)
        support[key] = before + 1
        selected_files.add(str(row["__file_id_for_internal__"]))
        candidates = candidates.drop(index=chosen_idx)

    if len(selected_rows) != quota:
        raise RuntimeError(f"Greedy selector returned {len(selected_rows)} rows, expected quota={quota}")
    return pd.DataFrame(selected_rows).reset_index(drop=True)


def _prepare_internal_pool(pool: pd.DataFrame, config: CBIConfig) -> pd.DataFrame:
    out = pool.copy().reset_index(drop=True)
    out["__file_id_for_internal__"] = out[config.file_col].astype(str)
    return out


def select_cbi_complete_coverage_first(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
    alpha: float = 1.0,
) -> SelectionResult:
    """Global complete-coverage-first CBI selector without label quota.

    Use this as a coverage probe. For the formal mainline selector, prefer
    select_cbi_lucf(), which adds the label-uniform guard.
    """
    validate_concept_configuration(config)
    seed = config.random_state if seed is None else int(seed)
    pool = validate_candidate_pool(candidate_pool, config)
    _check_budget(pool, budget)
    if u_select is None:
        u_select = build_u_select(pool, config, u_source=u_source)
    validate_candidate_concepts_in_u_select(pool, u_select, config)
    internal = _prepare_internal_pool(pool, config)
    selected = _greedy_coverage_select_from_pool(
        internal,
        quota=budget,
        u_keys=list(u_select["concept_key"].astype(str)),
        seed=seed,
        alpha=alpha,
        rule=COMPLETE_FIRST_SELECTOR_VERSION,
    )
    selected = selected.drop(columns=["__file_id_for_internal__"], errors="ignore")
    selected["selection_order"] = np.arange(1, len(selected) + 1)
    return _make_result(
        selected,
        u_select,
        config,
        budget,
        COMPLETE_FIRST_SELECTOR_VERSION,
        seed,
        u_source,
        len(pool),
        candidate_pool=pool,
        extra_manifest={
            "alpha": float(alpha),
            "label_guard": False,
            "priority_rule": PRIORITY_RULE_LEXICOGRAPHIC,
            "density_objective": "mean_exp_minus_alpha_support",
        },
    )


def select_cbi_lucf(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_select: Optional[pd.DataFrame] = None,
    u_source: str = "train_pool",
    alpha: float = 1.0,
) -> SelectionResult:
    """Formal CBI-LUCF selector: Label-Uniform Complete-coverage-first.

    Steps:
    1. Allocate near-uniform quotas across labels.
    2. Within each label, greedily fill blind/thin dataset-native concepts first.
    3. Keep the same budget and do not use classifier performance or target concepts.
    """
    validate_concept_configuration(config, require_label_in_concept=True)
    seed = config.random_state if seed is None else int(seed)
    pool = validate_candidate_pool(candidate_pool, config)
    _check_budget(pool, budget)
    if u_select is None:
        u_select = build_u_select(pool, config, u_source=u_source)
    validate_candidate_concepts_in_u_select(pool, u_select, config)

    quotas = allocate_group_quotas(
        pool,
        [config.label_col],
        budget,
        seed=seed,
        require_all_groups=config.require_budget_ge_n_labels,
    )
    internal = _prepare_internal_pool(pool, config)
    rng = _rng(seed)
    label_groups = list(quotas.keys())
    rng.shuffle(label_groups)

    parts = []
    global_support = {str(k): 0 for k in list(u_select["concept_key"].astype(str))}
    selected_files: set = set()

    for group in label_groups:
        quota = int(quotas[group])
        if quota <= 0:
            continue
        label_value = group[0]
        sub = internal.loc[internal[config.label_col].to_numpy() == label_value].copy()
        chosen = _greedy_coverage_select_from_pool(
            sub,
            quota=quota,
            u_keys=list(u_select["concept_key"].astype(str)),
            seed=seed + len(parts) + 17,
            alpha=alpha,
            already_selected_files=selected_files,
            initial_support=global_support,
            rule=FORMAL_CBI_SELECTOR_VERSION,
        )
        chosen["quota_group"] = str(group)
        chosen["quota_value"] = quota
        parts.append(chosen)
        for _, row in chosen.iterrows():
            key = str(row["concept_key"])
            global_support[key] = global_support.get(key, 0) + 1
            selected_files.add(str(row[config.file_col]))

    selected = pd.concat(parts, axis=0).reset_index(drop=True) if parts else internal.iloc[[]].copy()
    if "selection_step_local" in selected.columns:
        selected = selected.sort_values(["selection_step_local", config.label_col, config.file_col], kind="mergesort")
    selected = selected.drop(columns=["__file_id_for_internal__"], errors="ignore").reset_index(drop=True)
    selected["selection_order"] = np.arange(1, len(selected) + 1)

    return _make_result(
        selected,
        u_select,
        config,
        budget,
        FORMAL_CBI_SELECTOR_VERSION,
        seed,
        u_source,
        len(pool),
        candidate_pool=pool,
        extra_manifest={
            "alpha": float(alpha),
            "label_guard": True,
            "label_quota_rule": "near_uniform_label_quota",
            "label_quota": {str(k): int(v) for k, v in quotas.items()},
            "priority_rule": PRIORITY_RULE_LEXICOGRAPHIC,
            "density_objective": "mean_exp_minus_alpha_support",
            "selector_expansion": "Label-Uniform Complete-coverage-first",
        },
    )


# =============================================================================
# Output helpers and high-level runner
# =============================================================================


def save_selection_result(result: SelectionResult, out_dir: Union[str, Path], prefix: str = "selection") -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "selected_csv": str(out / f"{prefix}_selected_files.csv"),
        "concept_support_csv": str(out / f"{prefix}_concept_support.csv"),
        "support_summary_json": str(out / f"{prefix}_support_summary.json"),
        "manifest_json": str(out / f"{prefix}_manifest.json"),
    }
    result.selected.to_csv(paths["selected_csv"], index=False, encoding="utf-8-sig")
    result.concept_support.to_csv(paths["concept_support_csv"], index=False, encoding="utf-8-sig")
    Path(paths["support_summary_json"]).write_text(_stable_json(result.support_summary, indent=2), encoding="utf-8")
    Path(paths["manifest_json"]).write_text(_stable_json(result.manifest, indent=2), encoding="utf-8")
    return paths


def run_all_formal_selectors(
    candidate_pool: pd.DataFrame,
    budget: int,
    config: CBIConfig,
    seed: Optional[int] = None,
    u_source: str = "train_pool",
    explicit_universe: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]], Sequence[Tuple[Any, ...]], Sequence[str]]] = None,
    alpha: float = 1.0,
) -> Dict[str, SelectionResult]:
    """Run the standard formal selector set used in Coverage-aware experiments."""
    seed = config.random_state if seed is None else int(seed)
    pool = validate_candidate_pool(candidate_pool, config)
    u = build_u_select(pool, config, u_source=u_source, explicit_universe=explicit_universe)
    validate_candidate_concepts_in_u_select(pool, u, config)

    results: Dict[str, SelectionResult] = {}
    results["random_budget"] = select_random_budget(pool, budget, config, seed=seed, u_select=u, u_source=u_source)
    results["label_uniform_random"] = select_label_uniform_random(pool, budget, config, seed=seed, u_select=u, u_source=u_source)

    if config.speed_col and config.load_col and config.speed_col in pool.columns and config.load_col in pool.columns:
        results["condition_balanced_random"] = select_condition_balanced_random(
            pool, budget, config, seed=seed, u_select=u, u_source=u_source
        )
    if config.speed_col and config.speed_col in pool.columns:
        results["label_speed_balanced_random"] = select_label_speed_balanced_random(
            pool, budget, config, seed=seed, u_select=u, u_source=u_source
        )
    if config.load_col and config.load_col in pool.columns:
        results["label_load_balanced_random"] = select_label_load_balanced_random(
            pool, budget, config, seed=seed, u_select=u, u_source=u_source
        )

    results[COMPLETE_FIRST_SELECTOR_VERSION] = select_cbi_complete_coverage_first(
        pool, budget, config, seed=seed, u_select=u, u_source=u_source, alpha=alpha
    )
    results[FORMAL_CBI_SELECTOR_VERSION] = select_cbi_lucf(
        pool, budget, config, seed=seed, u_select=u, u_source=u_source, alpha=alpha
    )
    return results


# =============================================================================
# Self-test
# =============================================================================


def _build_synthetic_pool() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(7)
    labels = ["healthy", "wear", "crack", "break"]
    speeds = ["S1", "S2", "S3"]
    loads = ["L1", "L2"]
    file_id = 0
    for y in labels:
        for s in speeds:
            for l in loads:
                cap = 8 if y == "healthy" else int(rng.integers(1, 5))
                for _ in range(cap):
                    file_id += 1
                    rows.append(
                        {
                            "file_id": f"F{file_id:04d}",
                            "file_name": f"basename_{file_id % 4:02d}.csv",
                            "effective_split": "train_pool",
                            "label_8class": y,
                            "speed_condition": s,
                            "load_condition": l,
                        }
                    )
    return pd.DataFrame(rows)


def self_test(out_dir: Optional[Union[str, Path]] = None) -> None:
    pool = _build_synthetic_pool()
    cfg = CBIConfig(dataset="SYNTHETIC_SELF_TEST", file_col="file_id")
    budget = 16

    # Core run.
    results = run_all_formal_selectors(pool, budget=budget, config=cfg, seed=2026, u_source="train_pool")

    # Guard 1: split column is required in formal mode.
    split_rejected = False
    try:
        validate_candidate_pool(pool.drop(columns=["effective_split"]), cfg)
    except ValueError:
        split_rejected = True
    if not split_rejected:
        raise AssertionError("Self-test failed: missing split_col was not rejected.")

    # Guard 2: dataset-name contains Aalto/Paderborn and rejects basename file_name.
    file_col_rejected = False
    try:
        validate_candidate_pool(pool, CBIConfig(dataset="Aalto_3012Hz", file_col="file_name"))
    except ValueError:
        file_col_rejected = True
    if not file_col_rejected:
        raise AssertionError("Self-test failed: Aalto basename file_col was not rejected.")

    # Guard 3: label must be in concept_cols.
    label_concept_rejected = False
    try:
        bad_cfg = CBIConfig(
            dataset="SYNTHETIC_SELF_TEST",
            file_col="file_id",
            concept_cols=("speed_condition", "load_condition"),
        )
        select_cbi_lucf(pool, budget=budget, config=bad_cfg, seed=2026)
    except ValueError:
        label_concept_rejected = True
    if not label_concept_rejected:
        raise AssertionError("Self-test failed: concept_cols without label_col was not rejected.")

    # Guard 4: design_contract distinguishes unreachable concepts.
    design_u = pool[["label_8class", "speed_condition", "load_condition"]].drop_duplicates().copy()
    design_u = pd.concat(
        [
            design_u,
            pd.DataFrame(
                [
                    {
                        "label_8class": "wear",
                        "speed_condition": "S99",
                        "load_condition": "L99",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    u = build_u_select(pool, cfg, u_source="design_contract", explicit_universe=design_u)
    res_design = select_cbi_lucf(pool, budget=budget, config=cfg, seed=2026, u_select=u, u_source="design_contract")
    if res_design.support_summary["n_unreachable_concepts_from_candidate_pool"] < 1:
        raise AssertionError("Self-test failed: unreachable design concept was not recorded.")

    rows = []
    for name, res in results.items():
        row = {"selector": name, **{k: v for k, v in res.support_summary.items() if not isinstance(v, dict)}}
        rows.append(row)
        if out_dir is not None:
            save_selection_result(res, Path(out_dir) / name, prefix=name)
    if out_dir is not None:
        save_selection_result(res_design, Path(out_dir) / "design_contract_unreachable_demo", prefix="design_contract_unreachable_demo")

    table = pd.DataFrame(rows)
    show_cols = [
        "selector",
        "n_selected_files",
        "support0_rate",
        "support0_reachable_rate",
        "lowcov_le1_rate",
        "support_mean",
        "density_risk_alpha_1",
        "label_count_range",
    ]
    print(table[show_cols].to_string(index=False))
    print("\nSelf-test PASS: selectors returned fixed-budget file-level selections and guards passed.")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="V5 common CBI selectors v3.1 (BSM-delegated)")
    parser.add_argument("--self_test", action="store_true", help="Run synthetic self-test.")
    parser.add_argument("--out_dir", type=str, default="", help="Optional output directory for self-test artifacts.")
    args = parser.parse_args()
    if args.self_test:
        self_test(out_dir=args.out_dir or None)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
