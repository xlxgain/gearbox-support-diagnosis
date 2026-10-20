#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v5_common_filelevel_eval_v3_fixed.py

Unified file-level evaluation utilities for V5 gearbox fault-diagnosis experiments.

Role
----
window-level prediction bank
-> file-level aggregation
-> file-level metrics
-> wrong-file table
-> multi-run / paired-delta summaries
-> manifest / output hashes

This module does NOT train a model, select training files, compute BSM, or
perform Failure Anatomy.

Key v3 fixes after audit
------------------------
1. Stable file-key guard for Aalto / AGFD / Paderborn:
   basename-only file_name is rejected by default.
2. evaluate_predictions() rejects mixed run banks by default:
   mixed seed/protocol/model/budget tables must use evaluate_prediction_bank_by_run().
3. Probability columns are validated for numeric values and all-NaN groups.
4. Added save_prediction_bank_eval_result() with manifest and output hashes.
5. Added optional split_integrity_context_cols for fixed-split vs CV-like contexts.
6. Error messages clarify file-level tables without prob__ columns should use
   aggregation_method='majority_vote' or provide probability columns.

Patch notes in this fixed handoff version
---------------------------------------
7. evaluate_prediction_bank_by_run() now passes EvalConfig into
   build_wrong_file_table() for each run group; the built-in self-test passes.

Boundary
--------
Formal main tables should evaluate val or test separately. Combined val/test
audit is blocked unless allow_combined_splits=True.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


# =============================================================================
# Dataclasses
# =============================================================================


DEFAULT_RUN_COLS: Tuple[str, ...] = (
    "dataset",
    "seed",
    "repeat_id",
    "protocol",
    "selector",
    "method",
    "model",
    "classifier",
    "architecture",
    "budget",
    "fraction",
    "fold",
    "run_id",
)

RISKY_BASENAME_FILE_COLS = {"file_name", "filename", "basename", "name"}
DATASET_NAME_TOKENS_REQUIRING_STABLE_FILE_KEY = ("aalto", "agfd", "paderborn")


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for file-level evaluation."""

    dataset: str
    file_col: str
    label_col: str = "y_true"
    pred_col: str = "y_pred"
    split_col: str = "effective_split"

    run_cols: Tuple[str, ...] = DEFAULT_RUN_COLS
    # Fixed-split protocol default: file must not appear in multiple splits.
    # For explicit CV-like banks, pass ("fold",) so integrity is checked within
    # each fold context.
    split_integrity_context_cols: Tuple[str, ...] = field(default_factory=tuple)

    eval_splits: Optional[Tuple[str, ...]] = None
    allow_combined_splits: bool = False

    aggregation_method: str = "mean_proba"  # mean_proba | majority_vote
    prob_prefix: str = "prob__"
    confidence_col: Optional[str] = None

    weak_labels: Tuple[Any, ...] = field(default_factory=tuple)
    average_labels: Tuple[Any, ...] = field(default_factory=tuple)
    gmean_labels: Tuple[Any, ...] = field(default_factory=tuple)

    strict_file_label_check: bool = True
    strict_split_check: bool = True
    normalize_labels_to_str: bool = True
    zero_division: float = 0.0

    allow_basename_file_col: bool = False
    allow_mixed_run_in_evaluate_predictions: bool = False
    prob_sum_tolerance: Optional[float] = 0.05  # warning only; None disables
    require_prob_numeric: bool = True

    def validate(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("EvalConfig.dataset must be a non-empty string.")
        if not isinstance(self.file_col, str) or not self.file_col.strip():
            raise ValueError("EvalConfig.file_col must be explicitly provided.")
        if self.aggregation_method not in {"mean_proba", "majority_vote"}:
            raise ValueError(
                "Unsupported aggregation_method. Use 'mean_proba' or 'majority_vote'. "
                "Legacy reliable_topk is intentionally not part of the formal V5 main protocol."
            )
        dataset_key = self.dataset.lower()
        file_key = self.file_col.lower()
        if (
            any(token in dataset_key for token in DATASET_NAME_TOKENS_REQUIRING_STABLE_FILE_KEY)
            and file_key in RISKY_BASENAME_FILE_COLS
            and not self.allow_basename_file_col
        ):
            raise ValueError(
                f"Dataset '{self.dataset}' should not use basename-only file_col='{self.file_col}' "
                "for formal file-level evaluation. Use file_key / relative_path / record_id, or set "
                "allow_basename_file_col=True only after a formal uniqueness audit."
            )


@dataclass
class EvalResult:
    """Container returned by evaluate_predictions()."""

    metrics: Dict[str, Any]
    per_label: pd.DataFrame
    confusion: pd.DataFrame
    file_predictions: pd.DataFrame
    wrong_files: pd.DataFrame
    config: EvalConfig
    manifest: Dict[str, Any]


# =============================================================================
# Generic helpers
# =============================================================================


def _now_utc_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_columns(df: pd.DataFrame, required: Sequence[str], name: str = "df") -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _json_safe_value(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        if np.isnan(x):
            return None
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [_json_safe(v) for v in obj]
    return _json_safe_value(obj)


def compute_sha256(path: Union[str, Path], block_size: int = 1024 * 1024) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dataframe_hash(df: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> str:
    use = df.loc[:, list(columns)].copy() if columns is not None else df.copy()
    use = use.sort_index(axis=1)
    csv_bytes = use.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def _to_metric_label(x: Any, normalize: bool = True) -> Any:
    if pd.isna(x):
        return x
    return str(x) if normalize else x


def _metric_series(s: pd.Series, normalize: bool = True) -> pd.Series:
    if normalize:
        return s.map(lambda x: _to_metric_label(x, True))
    return s


def _safe_div(num: float, den: float, zero_division: float = 0.0) -> float:
    if den == 0:
        return float(zero_division)
    return float(num / den)


# =============================================================================
# Label / probability helpers
# =============================================================================


def infer_probability_columns_from_prefix(
    df: pd.DataFrame,
    prob_prefix: str = "prob__",
) -> Dict[str, str]:
    """Infer all probability columns by prefix."""

    mapping: Dict[str, str] = {}
    for col in df.columns:
        if col.startswith(prob_prefix):
            lab = col[len(prob_prefix):]
            if lab == "":
                raise ValueError(f"Invalid probability column with empty label token: {col}")
            mapping[str(lab)] = col
    return dict(sorted(mapping.items(), key=lambda kv: kv[0]))


def make_label_order(
    df: pd.DataFrame,
    config: EvalConfig,
    prob_label_to_col: Optional[Mapping[str, str]] = None,
) -> List[Any]:
    """Build deterministic label order from configured labels, prob columns, y_true, y_pred."""

    values: List[Any] = []
    if config.average_labels:
        values.extend(list(config.average_labels))
    if prob_label_to_col:
        values.extend(list(prob_label_to_col.keys()))
    if config.label_col in df.columns:
        values.extend(list(pd.Series(df[config.label_col]).dropna().unique()))
    if config.pred_col in df.columns:
        values.extend(list(pd.Series(df[config.pred_col]).dropna().unique()))

    if config.normalize_labels_to_str:
        values = [str(v) for v in values]

    uniq: Dict[str, Any] = {}
    for v in values:
        key = str(v)
        if key not in uniq:
            uniq[key] = v
    return [uniq[k] for k in sorted(uniq.keys())]


def validate_probability_columns(
    df: pd.DataFrame,
    prob_cols: Sequence[str],
    config: EvalConfig,
    group_cols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate probability columns for numeric values and group-level NaNs.

    Probability row-sum is warning-only because some models may output
    unnormalized scores, but NaN/non-numeric probabilities are blocked for
    mean_proba aggregation.
    """

    if not prob_cols:
        raise ValueError("No probability columns supplied to validate_probability_columns().")

    report: Dict[str, Any] = {
        "n_probability_columns": int(len(prob_cols)),
        "probability_columns": list(prob_cols),
        "status": "PASS",
        "row_sum_warning_count": 0,
    }

    work = df.copy()
    for col in prob_cols:
        numeric = pd.to_numeric(work[col], errors="coerce")
        if config.require_prob_numeric:
            bad_mask = numeric.isna()
            if bad_mask.any():
                examples = work.loc[bad_mask, [col]].head(10)[col].astype(str).tolist()
                raise ValueError(
                    f"Probability column {col!r} contains non-numeric or NaN values. "
                    f"examples={examples}"
                )
        work[col] = numeric

    if group_cols:
        for key, g in work.groupby(list(group_cols), dropna=False, sort=False):
            all_nan_cols = [c for c in prob_cols if g[c].isna().all()]
            if all_nan_cols:
                raise ValueError(
                    f"Probability columns are all-NaN within file/run group {key}: {all_nan_cols}"
                )

    if config.prob_sum_tolerance is not None:
        row_sums = work[list(prob_cols)].sum(axis=1)
        bad_sum = (row_sums - 1.0).abs() > float(config.prob_sum_tolerance)
        report["row_sum_warning_count"] = int(bad_sum.sum())
        report["row_sum_min"] = float(row_sums.min()) if len(row_sums) else np.nan
        report["row_sum_max"] = float(row_sums.max()) if len(row_sums) else np.nan
        if bad_sum.any():
            report["status"] = "PASS_WITH_ROW_SUM_WARNING"
            report["row_sum_warning_note"] = (
                "Probability row sums deviate from 1 beyond tolerance. "
                "This is warning-only; mean_proba still uses the provided columns."
            )
    return report


# =============================================================================
# Split and grouping guards
# =============================================================================


def get_existing_run_cols(df: pd.DataFrame, config: EvalConfig) -> List[str]:
    """Return run columns present in df, excluding file_col and split_col duplicates."""

    cols: List[str] = []
    for c in config.run_cols:
        if c in df.columns and c not in {config.file_col, config.split_col} and c not in cols:
            cols.append(c)
    return cols


def get_file_group_cols(df: pd.DataFrame, config: EvalConfig, include_split: bool = True) -> List[str]:
    """Columns used for window -> file aggregation."""

    _ensure_columns(df, [config.file_col], "prediction table")
    group_cols = [config.file_col]
    if include_split and config.split_col in df.columns:
        group_cols.append(config.split_col)
    group_cols.extend(get_existing_run_cols(df, config))
    deduped: List[str] = []
    for c in group_cols:
        if c not in deduped:
            deduped.append(c)
    return deduped


def filter_eval_splits(df: pd.DataFrame, config: EvalConfig) -> pd.DataFrame:
    """Filter evaluation split and block accidental val/test combined main metrics."""

    config.validate()
    out = df.copy()
    if config.split_col not in out.columns:
        if config.eval_splits is not None:
            raise ValueError(
                f"eval_splits={config.eval_splits} was requested but split_col "
                f"{config.split_col!r} is absent."
            )
        return out

    if config.eval_splits is not None:
        eval_splits = tuple(config.eval_splits)
        if len(eval_splits) > 1 and not config.allow_combined_splits:
            raise ValueError(
                "Combined split evaluation is blocked for main metrics. "
                "Pass a single split such as ('val',) or ('test',), or set "
                "allow_combined_splits=True only for explicit combined audits."
            )
        out = out[out[config.split_col].isin(eval_splits)].copy()
        if out.empty:
            raise ValueError(f"No rows remain after filtering eval_splits={eval_splits}.")
        return out

    unique_splits = sorted(map(str, pd.Series(out[config.split_col]).dropna().unique()))
    if len(unique_splits) > 1 and not config.allow_combined_splits:
        raise ValueError(
            "Prediction table contains multiple splits "
            f"{unique_splits}. Set EvalConfig(eval_splits=('val',)) or "
            "EvalConfig(eval_splits=('test',)) for main tables. Use "
            "allow_combined_splits=True only for explicit combined audits."
        )
    return out


def assert_file_split_integrity(df: pd.DataFrame, config: EvalConfig) -> Dict[str, Any]:
    """Check that each physical file belongs to exactly one split.

    By default this is fixed-split protocol: one file_col may not appear in
    multiple splits. For explicit CV-like banks, set
    split_integrity_context_cols=("fold",) or similar.
    """

    config.validate()
    _ensure_columns(df, [config.file_col], "df")
    context_cols = [c for c in config.split_integrity_context_cols if c in df.columns]
    result: Dict[str, Any] = {
        "check": "file_split_integrity",
        "file_col": config.file_col,
        "split_col": config.split_col,
        "context_cols": context_cols,
        "n_rows": int(len(df)),
        "n_unique_files": int(df[config.file_col].nunique(dropna=False)),
        "status": "PASS",
    }

    if df[config.file_col].isna().any():
        bad = int(df[config.file_col].isna().sum())
        raise ValueError(f"file_col {config.file_col!r} contains {bad} missing values.")

    if config.split_col not in df.columns:
        result["status"] = "SKIP_NO_SPLIT_COL"
        return result

    group_cols = context_cols + [config.file_col]
    split_counts = df.groupby(group_cols, dropna=False)[config.split_col].nunique(dropna=True)
    bad_files = split_counts[split_counts > 1]
    result["n_bad_files_multi_split"] = int(len(bad_files))
    if len(bad_files) > 0 and config.strict_split_check:
        examples = [str(x) for x in bad_files.index[:10]]
        raise ValueError(
            f"File-level split leakage detected: {len(bad_files)} file/context groups "
            f"appear in multiple splits. Examples: {examples}"
        )
    if len(bad_files) > 0:
        result["status"] = "WARN_MULTI_SPLIT"
    return result


def assert_file_label_integrity(df: pd.DataFrame, config: EvalConfig) -> Dict[str, Any]:
    """Check that each file/run group has one ground-truth label."""

    _ensure_columns(df, [config.file_col, config.label_col], "df")
    group_cols = get_file_group_cols(df, config, include_split=True)
    label_counts = df.groupby(group_cols, dropna=False)[config.label_col].nunique(dropna=True)
    bad = label_counts[label_counts > 1]
    result: Dict[str, Any] = {
        "check": "file_label_integrity",
        "group_cols": group_cols,
        "n_groups": int(len(label_counts)),
        "n_bad_groups_multi_label": int(len(bad)),
        "status": "PASS",
    }
    if len(bad) > 0 and config.strict_file_label_check:
        examples = [str(x) for x in bad.index[:10]]
        raise ValueError(
            f"Ground-truth label is not unique within {len(bad)} file/run groups. "
            f"Examples: {examples}"
        )
    if len(bad) > 0:
        result["status"] = "WARN_MULTI_LABEL"
    return result


def assert_single_run_context(df: pd.DataFrame, config: EvalConfig) -> Dict[str, Any]:
    """Ensure evaluate_predictions() is not accidentally used on mixed run banks."""

    existing = get_existing_run_cols(df, config)
    mixed: Dict[str, int] = {}
    for c in existing:
        n = int(pd.Series(df[c]).dropna().nunique())
        if n > 1:
            mixed[c] = n
    result: Dict[str, Any] = {
        "check": "single_run_context",
        "run_cols_present": existing,
        "mixed_run_cols": mixed,
        "status": "PASS" if not mixed else "MIXED",
    }
    if mixed and not config.allow_mixed_run_in_evaluate_predictions:
        raise ValueError(
            "Mixed prediction bank detected in evaluate_predictions(): "
            f"{mixed}. Use evaluate_prediction_bank_by_run() for multi-seed / multi-selector / "
            "multi-model / multi-budget tables, or set allow_mixed_run_in_evaluate_predictions=True "
            "only for explicit combined diagnostic audits."
        )
    return result


# =============================================================================
# Window -> file aggregation
# =============================================================================


def _mode_with_tie(values: pd.Series, label_order: Sequence[Any]) -> Any:
    vc = values.dropna().astype(str).value_counts()
    if vc.empty:
        return None
    max_count = vc.max()
    candidates = set(vc[vc == max_count].index)
    for lab in label_order:
        if str(lab) in candidates:
            return str(lab)
    return sorted(candidates)[0]


def aggregate_window_to_file_prediction(
    window_pred: pd.DataFrame,
    config: EvalConfig,
) -> pd.DataFrame:
    """Aggregate window-level predictions to file-level predictions."""

    config.validate()
    if config.aggregation_method not in {"mean_proba", "majority_vote"}:
        raise ValueError(
            "Unsupported aggregation_method. Use 'mean_proba' or 'majority_vote'. "
            "Legacy reliable_topk is intentionally not part of the formal V5 main protocol."
        )

    _ensure_columns(window_pred, [config.file_col, config.label_col], "window_pred")
    df = filter_eval_splits(window_pred, config)
    assert_file_label_integrity(df, config)

    group_cols = get_file_group_cols(df, config, include_split=True)
    prob_label_to_col = infer_probability_columns_from_prefix(df, config.prob_prefix)
    label_order = make_label_order(df, config, prob_label_to_col)

    if config.aggregation_method == "mean_proba":
        if not prob_label_to_col:
            raise ValueError(
                "aggregation_method='mean_proba' requires probability columns named "
                f"{config.prob_prefix}<label>. If this is an already file-level table "
                "with only y_pred, use aggregation_method='majority_vote'."
            )
        prob_report = validate_probability_columns(
            df,
            list(prob_label_to_col.values()),
            config=config,
            group_cols=group_cols,
        )
    else:
        _ensure_columns(df, [config.pred_col], "window_pred")
        prob_report = {"status": "SKIP_MAJORITY_VOTE", "n_probability_columns": 0}

    rows: List[Dict[str, Any]] = []
    for key, g in df.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, Any] = {c: v for c, v in zip(group_cols, key)}
        row["n_windows"] = int(len(g))

        y_vals = list(pd.Series(g[config.label_col]).dropna().unique())
        row[config.label_col] = y_vals[0] if y_vals else None
        row["y_true_raw"] = row[config.label_col]

        if config.aggregation_method == "mean_proba":
            means: Dict[str, float] = {}
            for lab, col in prob_label_to_col.items():
                vals = pd.to_numeric(g[col], errors="coerce")
                if vals.isna().all():
                    raise ValueError(f"Probability column {col!r} is all-NaN in group={key}.")
                means[lab] = float(vals.mean())
                row[col] = means[lab]
            best_lab = None
            best_val = -np.inf
            for lab in label_order:
                lab_key = str(lab)
                if lab_key in means:
                    val = means[lab_key]
                    if val > best_val:
                        best_val = val
                        best_lab = lab_key
            row[config.pred_col] = best_lab
            row["file_confidence"] = float(best_val) if best_lab is not None else np.nan
        else:
            pred = _mode_with_tie(g[config.pred_col], label_order)
            row[config.pred_col] = pred
            if pred is not None:
                vote_share = float((g[config.pred_col].astype(str) == str(pred)).mean())
            else:
                vote_share = np.nan
            row["file_confidence"] = vote_share

        if config.confidence_col and config.confidence_col in g.columns:
            row[f"mean_{config.confidence_col}"] = float(
                pd.to_numeric(g[config.confidence_col], errors="coerce").mean()
            )
            row[f"max_{config.confidence_col}"] = float(
                pd.to_numeric(g[config.confidence_col], errors="coerce").max()
            )

        rows.append(row)

    file_pred = pd.DataFrame(rows)
    file_pred["y_true_eval"] = _metric_series(file_pred[config.label_col], config.normalize_labels_to_str)
    file_pred["y_pred_eval"] = _metric_series(file_pred[config.pred_col], config.normalize_labels_to_str)
    file_pred["is_correct"] = file_pred["y_true_eval"] == file_pred["y_pred_eval"]
    file_pred["aggregation_group_key"] = file_pred[group_cols].astype(str).agg("||".join, axis=1)
    file_pred.attrs["probability_validation"] = prob_report
    return file_pred


# =============================================================================
# Metrics
# =============================================================================


def compute_file_level_metrics(
    file_predictions: pd.DataFrame,
    config: EvalConfig,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute file-level metrics and per-label tables."""

    config.validate()
    _ensure_columns(file_predictions, ["y_true_eval", "y_pred_eval"], "file_predictions")
    df = file_predictions.copy()
    y_true = df["y_true_eval"].astype(str)
    y_pred = df["y_pred_eval"].astype(str)

    label_values: List[Any] = []
    if config.average_labels:
        label_values.extend(list(config.average_labels))
    label_values.extend(list(y_true.dropna().unique()))
    label_values.extend(list(y_pred.dropna().unique()))
    labels = sorted({str(x) for x in label_values})
    if not labels:
        raise ValueError("No labels available for metric calculation.")

    per_rows: List[Dict[str, Any]] = []
    confusion = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt not in confusion.index:
            confusion.loc[yt, :] = 0
        if yp not in confusion.columns:
            confusion.loc[:, yp] = 0
        confusion.loc[yt, yp] += 1

    labels = sorted(set(map(str, confusion.index)).union(set(map(str, confusion.columns))))
    confusion = confusion.reindex(index=labels, columns=labels, fill_value=0)

    total = int(len(df))
    correct = int((y_true == y_pred).sum())
    recalls: List[float] = []
    f1s: List[float] = []
    supports: List[int] = []
    weighted_f1_num = 0.0

    for lab in labels:
        tp = int(confusion.loc[lab, lab])
        fp = int(confusion[lab].sum() - tp)
        fn = int(confusion.loc[lab].sum() - tp)
        support = int(confusion.loc[lab].sum())
        precision = _safe_div(tp, tp + fp, config.zero_division)
        recall = _safe_div(tp, tp + fn, config.zero_division)
        f1 = _safe_div(2 * precision * recall, precision + recall, config.zero_division)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
        weighted_f1_num += f1 * support
        per_rows.append(
            {
                "label": lab,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    file_acc = _safe_div(correct, total, config.zero_division)
    macro_f1 = float(np.mean(f1s)) if f1s else config.zero_division
    balanced_acc = float(np.mean(recalls)) if recalls else config.zero_division

    g_labels = [str(x) for x in config.gmean_labels] if config.gmean_labels else labels
    recall_map = {r["label"]: r["recall"] for r in per_rows}
    g_recalls = [float(recall_map.get(lab, config.zero_division)) for lab in g_labels]
    if not g_recalls:
        gmean = config.zero_division
    elif any(r <= 0 for r in g_recalls):
        gmean = 0.0
    else:
        gmean = float(np.exp(np.mean(np.log(g_recalls))))

    weighted_f1 = _safe_div(weighted_f1_num, sum(supports), config.zero_division)

    weak_file_acc: Optional[float] = None
    n_weak_files = 0
    if config.weak_labels:
        weak_set = {str(x) for x in config.weak_labels}
        weak_mask = y_true.isin(weak_set)
        n_weak_files = int(weak_mask.sum())
        if n_weak_files > 0:
            weak_file_acc = float((y_true[weak_mask] == y_pred[weak_mask]).mean())

    metrics: Dict[str, Any] = {
        "dataset": config.dataset,
        "n_files": total,
        "n_correct_files": correct,
        "n_wrong_files": int(total - correct),
        "file_acc": file_acc,
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "gmean_recall": gmean,
        "weighted_f1": weighted_f1,
        "weak_file_acc": weak_file_acc,
        "n_weak_files": n_weak_files,
        "n_labels_eval": int(len(labels)),
        "labels_eval": labels,
        "file_macro_f1": macro_f1,
        "file_balanced_acc": balanced_acc,
        "file_gmean": gmean,
    }

    for c in get_existing_run_cols(file_predictions, config):
        vals = pd.Series(file_predictions[c]).dropna().unique()
        if len(vals) == 1:
            metrics[c] = _json_safe_value(vals[0])
    if config.split_col in file_predictions.columns:
        vals = pd.Series(file_predictions[config.split_col]).dropna().unique()
        if len(vals) == 1:
            metrics[config.split_col] = _json_safe_value(vals[0])

    per_label = pd.DataFrame(per_rows)
    confusion.index.name = "y_true"
    confusion.columns.name = "y_pred"
    return metrics, per_label, confusion


def build_wrong_file_table(file_predictions: pd.DataFrame, config: EvalConfig) -> pd.DataFrame:
    """Return file-level wrong prediction table."""

    _ensure_columns(file_predictions, ["y_true_eval", "y_pred_eval", "is_correct"], "file_predictions")
    wrong = file_predictions[~file_predictions["is_correct"]].copy()
    first_cols = [
        c
        for c in [
            config.file_col,
            config.split_col,
            *get_existing_run_cols(file_predictions, config),
            config.label_col,
            config.pred_col,
            "y_true_eval",
            "y_pred_eval",
            "file_confidence",
            "n_windows",
        ]
        if c in wrong.columns
    ]
    rest = [c for c in wrong.columns if c not in first_cols]
    return wrong[first_cols + rest].reset_index(drop=True)


# =============================================================================
# Evaluation orchestration
# =============================================================================


def _build_eval_manifest(
    predictions: pd.DataFrame,
    filtered: pd.DataFrame,
    file_predictions: pd.DataFrame,
    wrong_files: pd.DataFrame,
    config: EvalConfig,
    input_role: str,
    split_check: Mapping[str, Any],
    single_run_check: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    prob_cols = infer_probability_columns_from_prefix(filtered, config.prob_prefix)
    return {
        "module": "v5_common_filelevel_eval_v3",
        "module_version": "3.1-fixed",
        "created_at_utc": _now_utc_iso(),
        "input_role": input_role,
        "dataset": config.dataset,
        "file_col": config.file_col,
        "label_col": config.label_col,
        "pred_col": config.pred_col,
        "split_col": config.split_col,
        "run_cols_configured": list(config.run_cols),
        "run_cols_present": get_existing_run_cols(filtered, config),
        "split_integrity_context_cols": list(config.split_integrity_context_cols),
        "aggregation_group_cols": get_file_group_cols(filtered, config, include_split=True),
        "aggregation_method": config.aggregation_method,
        "prob_prefix": config.prob_prefix,
        "prob_cols_used": list(prob_cols.values()),
        "prob_labels_used": list(prob_cols.keys()),
        "probability_validation": file_predictions.attrs.get("probability_validation", {}),
        "eval_splits": list(config.eval_splits) if config.eval_splits is not None else None,
        "allow_combined_splits": bool(config.allow_combined_splits),
        "allow_mixed_run_in_evaluate_predictions": bool(config.allow_mixed_run_in_evaluate_predictions),
        "n_input_rows": int(len(predictions)),
        "n_rows_after_split_filter": int(len(filtered)),
        "n_file_predictions": int(len(file_predictions)),
        "n_wrong_files": int(len(wrong_files)),
        "split_integrity": dict(split_check),
        "single_run_context": dict(single_run_check) if single_run_check is not None else None,
        "input_dataframe_sha256": dataframe_hash(predictions),
        "file_predictions_sha256": dataframe_hash(file_predictions),
        "wrong_files_sha256": dataframe_hash(wrong_files) if len(wrong_files) else hashlib.sha256(b"EMPTY_DF").hexdigest(),
        "formal_main_table_warning": (
            "Do not combine val/test for main paper tables. "
            "Use allow_combined_splits=True only for explicit combined audits."
        ),
        "legacy_reliable_topk_reproduction": False,
        "notes": [
            "This module evaluates predictions only; it must not be used for selection or tuning.",
            "LightGBM/SVM/Logistic/CNN final results should be reported after this file-level aggregation.",
            "Mixed prediction banks should use evaluate_prediction_bank_by_run().",
        ],
        "config": asdict(config),
    }


def evaluate_predictions(
    predictions: pd.DataFrame,
    config: EvalConfig,
    input_role: str = "prediction_table",
) -> EvalResult:
    """Evaluate a single-run prediction table under the V5 file-level protocol.

    Mixed run banks are rejected by default. Use evaluate_prediction_bank_by_run()
    for multi-seed / multi-selector / multi-classifier / multi-budget CSVs.
    """

    config.validate()
    _ensure_columns(predictions, [config.file_col, config.label_col], "predictions")
    split_check = assert_file_split_integrity(predictions, config)
    filtered = filter_eval_splits(predictions, config)
    single_run_check = assert_single_run_context(filtered, config)
    file_predictions = aggregate_window_to_file_prediction(filtered, config)
    metrics, per_label, confusion = compute_file_level_metrics(file_predictions, config)
    wrong_files = build_wrong_file_table(file_predictions, config)

    manifest = _build_eval_manifest(
        predictions=predictions,
        filtered=filtered,
        file_predictions=file_predictions,
        wrong_files=wrong_files,
        config=config,
        input_role=input_role,
        split_check=split_check,
        single_run_check=single_run_check,
    )
    return EvalResult(metrics, per_label, confusion, file_predictions, wrong_files, config, manifest)


def evaluate_prediction_bank_by_run(
    predictions: pd.DataFrame,
    config: EvalConfig,
    run_group_cols: Optional[Sequence[str]] = None,
    input_role: str = "prediction_bank",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Evaluate a mixed prediction bank as one row per run/protocol/model group.

    Returns metrics_df, file_predictions, wrong_files, manifest.
    """

    config.validate()
    _ensure_columns(predictions, [config.file_col, config.label_col], "predictions")
    split_check = assert_file_split_integrity(predictions, config)
    filtered = filter_eval_splits(predictions, config)
    file_predictions = aggregate_window_to_file_prediction(filtered, config)

    if run_group_cols is None:
        run_group_cols = [config.split_col] + get_existing_run_cols(file_predictions, config)
    present_groups = [c for c in run_group_cols if c in file_predictions.columns]

    metric_rows: List[Dict[str, Any]] = []
    wrong_tables: List[pd.DataFrame] = []
    per_run_hashes: List[Dict[str, Any]] = []

    if not present_groups:
        metrics, _, _ = compute_file_level_metrics(file_predictions, config)
        wrong = build_wrong_file_table(file_predictions, config)
        metrics["input_role"] = input_role
        metric_rows.append(metrics)
        wrong_tables.append(wrong)
        per_run_hashes.append({"scope": "all", "n_files": len(file_predictions), "sha256": dataframe_hash(file_predictions)})
    else:
        for key, g in file_predictions.groupby(present_groups, dropna=False, sort=False):
            if not isinstance(key, tuple):
                key = (key,)
            metrics, _, _ = compute_file_level_metrics(g.copy(), config)
            for c, v in zip(present_groups, key):
                metrics[c] = _json_safe_value(v)
            metrics["input_role"] = input_role
            metric_rows.append(metrics)
            wrong_tables.append(build_wrong_file_table(g.copy(), config))
            per_run_hashes.append(
                {
                    **{c: _json_safe_value(v) for c, v in zip(present_groups, key)},
                    "n_files": int(len(g)),
                    "sha256": dataframe_hash(g),
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    wrong_files = pd.concat(wrong_tables, ignore_index=True) if wrong_tables else pd.DataFrame()

    prob_cols = infer_probability_columns_from_prefix(filtered, config.prob_prefix)
    manifest: Dict[str, Any] = {
        "module": "v5_common_filelevel_eval_v3",
        "module_version": "3.1-fixed",
        "created_at_utc": _now_utc_iso(),
        "input_role": input_role,
        "dataset": config.dataset,
        "file_col": config.file_col,
        "label_col": config.label_col,
        "pred_col": config.pred_col,
        "split_col": config.split_col,
        "eval_splits": list(config.eval_splits) if config.eval_splits is not None else None,
        "allow_combined_splits": bool(config.allow_combined_splits),
        "aggregation_method": config.aggregation_method,
        "aggregation_group_cols": get_file_group_cols(filtered, config, include_split=True),
        "run_group_cols": present_groups,
        "run_cols_configured": list(config.run_cols),
        "run_cols_present": get_existing_run_cols(filtered, config),
        "split_integrity_context_cols": list(config.split_integrity_context_cols),
        "prob_prefix": config.prob_prefix,
        "prob_cols_used": list(prob_cols.values()),
        "prob_labels_used": list(prob_cols.keys()),
        "probability_validation": file_predictions.attrs.get("probability_validation", {}),
        "n_input_rows": int(len(predictions)),
        "n_rows_after_split_filter": int(len(filtered)),
        "n_file_predictions": int(len(file_predictions)),
        "n_metric_runs": int(len(metrics_df)),
        "n_wrong_files": int(len(wrong_files)),
        "split_integrity": split_check,
        "per_run_hashes": per_run_hashes,
        "input_dataframe_sha256": dataframe_hash(predictions),
        "metrics_df_sha256": dataframe_hash(metrics_df),
        "file_predictions_sha256": dataframe_hash(file_predictions),
        "wrong_files_sha256": dataframe_hash(wrong_files) if len(wrong_files) else hashlib.sha256(b"EMPTY_DF").hexdigest(),
        "formal_main_table_warning": (
            "Do not combine val/test for main paper tables. "
            "Use allow_combined_splits=True only for explicit combined audits."
        ),
        "legacy_reliable_topk_reproduction": False,
        "notes": [
            "This output is one row per run/protocol/model group.",
            "This module evaluates predictions only; it must not be used for selection or tuning.",
        ],
        "config": asdict(config),
    }
    return metrics_df, file_predictions, wrong_files, manifest


# =============================================================================
# Multi-run summaries
# =============================================================================


def summarize_metric_runs(
    metrics_df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str] = (
        "file_acc",
        "macro_f1",
        "balanced_acc",
        "gmean_recall",
        "weak_file_acc",
        "n_wrong_files",
    ),
) -> pd.DataFrame:
    """Summarize one-row-per-run metric table by group columns."""

    present_groups = [c for c in group_cols if c in metrics_df.columns]
    present_metrics = [c for c in metric_cols if c in metrics_df.columns]
    if not present_metrics:
        raise ValueError("No requested metric columns exist in metrics_df.")
    if not present_groups:
        present_groups = ["__all__"]
        work = metrics_df.copy()
        work["__all__"] = "all"
    else:
        work = metrics_df.copy()

    rows: List[Dict[str, Any]] = []
    for key, g in work.groupby(present_groups, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, Any] = {c: v for c, v in zip(present_groups, key)}
        row["n_runs"] = int(len(g))
        for m in present_metrics:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_min"] = float(vals.min()) if len(vals) else np.nan
            row[f"{m}_max"] = float(vals.max()) if len(vals) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if "__all__" in out.columns:
        out = out.drop(columns=["__all__"])
    return out


def compute_paired_delta_summary(
    metrics_df: pd.DataFrame,
    pair_cols: Sequence[str],
    method_col: str,
    baseline_method: str,
    challenger_method: str,
    metric_cols: Sequence[str] = ("macro_f1", "file_acc", "gmean_recall", "n_wrong_files"),
) -> pd.DataFrame:
    """Compute paired challenger - baseline deltas by seed/budget/etc."""

    _ensure_columns(metrics_df, [method_col], "metrics_df")
    present_pairs = [c for c in pair_cols if c in metrics_df.columns]
    present_metrics = [m for m in metric_cols if m in metrics_df.columns]
    if not present_metrics:
        raise ValueError("No metric columns found for paired delta summary.")

    rows: List[Dict[str, Any]] = []
    grouped = metrics_df.groupby(present_pairs, dropna=False, sort=False) if present_pairs else [((), metrics_df)]
    for key, g in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        base = g[g[method_col].astype(str) == str(baseline_method)]
        chal = g[g[method_col].astype(str) == str(challenger_method)]
        if len(base) != 1 or len(chal) != 1:
            continue
        row: Dict[str, Any] = {c: v for c, v in zip(present_pairs, key)}
        row["baseline_method"] = baseline_method
        row["challenger_method"] = challenger_method
        for m in present_metrics:
            b = float(pd.to_numeric(base.iloc[0][m], errors="coerce"))
            cval = float(pd.to_numeric(chal.iloc[0][m], errors="coerce"))
            row[f"delta_{m}"] = cval - b
            row[f"baseline_{m}"] = b
            row[f"challenger_{m}"] = cval
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_metric_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 20260513,
) -> Dict[str, float]:
    """Non-parametric bootstrap CI for the mean of a sequence."""

    arr = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(arr) == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(int(n_boot)):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(float(np.mean(sample)))
    alpha = 1.0 - ci
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(len(arr)),
    }


# =============================================================================
# Saving
# =============================================================================


def _write_output_hashes(paths: Mapping[str, Union[str, Path]], hash_path: Union[str, Path]) -> None:
    rows = []
    for name, p in paths.items():
        p = Path(p)
        if p.name == Path(hash_path).name:
            continue
        rows.append(
            {
                "name": name,
                "path": str(p),
                "exists": bool(p.exists()),
                "size_bytes": int(p.stat().st_size) if p.exists() else 0,
                "sha256": compute_sha256(p) if p.exists() else "",
            }
        )
    pd.DataFrame(rows).to_csv(hash_path, index=False, encoding="utf-8-sig")


def save_eval_result(
    result: EvalResult,
    out_dir: Union[str, Path],
    prefix: str = "filelevel_eval",
) -> Dict[str, str]:
    """Save a single-run EvalResult."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {
        "metrics_json": out / f"{prefix}_metrics.json",
        "metrics_csv": out / f"{prefix}_metrics.csv",
        "per_label_csv": out / f"{prefix}_per_label.csv",
        "confusion_csv": out / f"{prefix}_confusion.csv",
        "file_predictions_csv": out / f"{prefix}_file_predictions.csv",
        "wrong_files_csv": out / f"{prefix}_wrong_files.csv",
        "manifest_json": out / f"{prefix}_manifest.json",
        "output_hashes_csv": out / f"{prefix}_output_hashes.csv",
    }

    with paths["metrics_json"].open("w", encoding="utf-8") as f:
        json.dump(_json_safe(result.metrics), f, ensure_ascii=False, indent=2)
    pd.DataFrame([result.metrics]).to_csv(paths["metrics_csv"], index=False, encoding="utf-8-sig")
    result.per_label.to_csv(paths["per_label_csv"], index=False, encoding="utf-8-sig")
    result.confusion.to_csv(paths["confusion_csv"], encoding="utf-8-sig")
    result.file_predictions.to_csv(paths["file_predictions_csv"], index=False, encoding="utf-8-sig")
    result.wrong_files.to_csv(paths["wrong_files_csv"], index=False, encoding="utf-8-sig")
    with paths["manifest_json"].open("w", encoding="utf-8") as f:
        json.dump(_json_safe(result.manifest), f, ensure_ascii=False, indent=2)

    _write_output_hashes(paths, paths["output_hashes_csv"])
    return {k: str(v) for k, v in paths.items()}


def save_prediction_bank_eval_result(
    metrics_df: pd.DataFrame,
    file_predictions: pd.DataFrame,
    wrong_files: pd.DataFrame,
    manifest: Mapping[str, Any],
    out_dir: Union[str, Path],
    prefix: str = "prediction_bank_filelevel_eval",
    summary_group_cols: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Save mixed-bank evaluation outputs with manifest and output hashes."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {
        "metrics_by_run_csv": out / f"{prefix}_metrics_by_run.csv",
        "file_predictions_csv": out / f"{prefix}_file_predictions.csv",
        "wrong_files_csv": out / f"{prefix}_wrong_files.csv",
        "manifest_json": out / f"{prefix}_manifest.json",
        "output_hashes_csv": out / f"{prefix}_output_hashes.csv",
    }

    metrics_df.to_csv(paths["metrics_by_run_csv"], index=False, encoding="utf-8-sig")
    file_predictions.to_csv(paths["file_predictions_csv"], index=False, encoding="utf-8-sig")
    wrong_files.to_csv(paths["wrong_files_csv"], index=False, encoding="utf-8-sig")

    if summary_group_cols is not None:
        summary = summarize_metric_runs(metrics_df, group_cols=summary_group_cols)
        paths["metrics_summary_csv"] = out / f"{prefix}_metrics_summary.csv"
        summary.to_csv(paths["metrics_summary_csv"], index=False, encoding="utf-8-sig")

    with paths["manifest_json"].open("w", encoding="utf-8") as f:
        json.dump(_json_safe(dict(manifest)), f, ensure_ascii=False, indent=2)

    _write_output_hashes(paths, paths["output_hashes_csv"])
    return {k: str(v) for k, v in paths.items()}


# =============================================================================
# Self-test
# =============================================================================


def _make_self_test_window_bank() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    labels = ["health", "wear", "break"]
    rows = []
    for seed in [11, 22]:
        for protocol in ["label_uniform", "cbi_lucf"]:
            for split in ["val"]:
                for file_idx in range(6):
                    y = labels[file_idx % len(labels)]
                    file_key = f"case_{file_idx:03d}.csv"
                    for win in range(4):
                        probs = rng.random(len(labels)) * 0.25
                        true_idx = labels.index(y)
                        probs[true_idx] += 0.65 if protocol == "cbi_lucf" else 0.45
                        if seed == 22 and file_idx == 1 and protocol == "label_uniform":
                            probs[(true_idx + 1) % len(labels)] += 0.5
                        probs = probs / probs.sum()
                        row = {
                            "dataset": "SELFTEST",
                            "file_key": file_key,
                            "effective_split": split,
                            "seed": seed,
                            "protocol": protocol,
                            "classifier": "LightGBM",
                            "budget": 12,
                            "window_index": win,
                            "y_true": y,
                        }
                        for lab, p in zip(labels, probs):
                            row[f"prob__{lab}"] = float(p)
                        row["y_pred"] = labels[int(np.argmax(probs))]
                        rows.append(row)
    return pd.DataFrame(rows)


def run_self_test(out_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    df = _make_self_test_window_bank()
    cfg = EvalConfig(
        dataset="SELFTEST",
        file_col="file_key",
        label_col="y_true",
        pred_col="y_pred",
        split_col="effective_split",
        eval_splits=("val",),
        aggregation_method="mean_proba",
        weak_labels=("wear", "break"),
        average_labels=("health", "wear", "break"),
        gmean_labels=("health", "wear", "break"),
    )

    # Mixed bank must be rejected by evaluate_predictions().
    mixed_rejected = False
    try:
        evaluate_predictions(df, cfg, input_role="self_test_mixed_bank_should_fail")
    except ValueError:
        mixed_rejected = True
    if not mixed_rejected:
        raise AssertionError("Mixed prediction bank was not rejected by evaluate_predictions().")

    metrics_df, file_predictions, wrong_files, manifest = evaluate_prediction_bank_by_run(
        df,
        cfg,
        input_role="self_test_prediction_bank",
    )

    expected_groups = df[["file_key", "effective_split", "dataset", "seed", "protocol", "classifier", "budget"]].drop_duplicates()
    if len(file_predictions) != len(expected_groups):
        raise AssertionError(f"Multi-run grouping failed: got {len(file_predictions)}, expected {len(expected_groups)}")
    for alias in ["file_macro_f1", "file_gmean", "file_balanced_acc"]:
        if alias not in metrics_df.columns:
            raise AssertionError(f"Compatibility metric alias missing: {alias}")

    # Single run should pass evaluate_predictions().
    single = df[(df["seed"] == 11) & (df["protocol"] == "cbi_lucf")].copy()
    single_result = evaluate_predictions(single, cfg, input_role="self_test_single_run")
    if single_result.metrics["n_files"] != 6:
        raise AssertionError("Single-run evaluation produced wrong file count.")

    # Aalto file_name guard.
    guard_ok = False
    try:
        EvalConfig(dataset="Aalto_3012Hz", file_col="file_name").validate()
    except ValueError:
        guard_ok = True
    if not guard_ok:
        raise AssertionError("Aalto basename file_col guard failed.")

    # Probability NaN guard.
    bad = single.copy()
    bad.loc[bad.index[0], "prob__health"] = np.nan
    prob_guard_ok = False
    try:
        evaluate_predictions(bad, cfg, input_role="self_test_bad_prob")
    except ValueError:
        prob_guard_ok = True
    if not prob_guard_ok:
        raise AssertionError("Probability NaN guard failed.")

    paths: Dict[str, str] = {}
    if out_dir is not None:
        out = Path(out_dir)
        paths = save_prediction_bank_eval_result(
            metrics_df,
            file_predictions,
            wrong_files,
            manifest,
            out_dir=out,
            prefix="self_test_bank",
            summary_group_cols=("protocol", "classifier", "budget"),
        )
        single_paths = save_eval_result(single_result, out / "single_run", prefix="self_test_single")
        paths.update({f"single_{k}": v for k, v in single_paths.items()})

    return {
        "status": "PASS",
        "n_input_rows": int(len(df)),
        "n_file_predictions": int(len(file_predictions)),
        "n_metric_runs": int(len(metrics_df)),
        "single_file_acc": single_result.metrics["file_acc"],
        "paths": paths,
    }


# =============================================================================
# CLI
# =============================================================================


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V5 common file-level evaluation utilities v3")
    parser.add_argument("--self_test", action="store_true", help="Run built-in self-test")
    parser.add_argument("--out_dir", type=str, default="./tmp_filelevel_eval_v3_self_test", help="Self-test output directory")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.self_test:
        info = run_self_test(args.out_dir)
        print("Self-test PASS: file-level evaluation v3 utilities ran successfully.")
        print(f"n_input_rows={info['n_input_rows']}")
        print(f"n_file_predictions={info['n_file_predictions']}")
        print(f"n_metric_runs={info['n_metric_runs']}")
        print(f"single_file_acc={info['single_file_acc']:.4f}")
    else:
        print("Nothing to do. Use --self_test to run the built-in checks.")


if __name__ == "__main__":
    main()
