#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_01B_protocol_ladder_r1_r2_countercheck.py

V7_01B fixed: handles tuple-returning public file-level eval APIs.

V7_01B Protocol Ladder R1/R2 Countercheck for MCC5.

Purpose
-------
Run the first paper-ready protocol-ladder evidence:
R1: window-random optimistic reference
R2: strict file-level countercheck

This script is deliberately limited to R1/R2. It does NOT do R3/R4,
does NOT compute BSM, and does NOT use test for training/selection/tuning.

Formal design
-------------
- Data: MCC5 C63_no_constant_time, validated by public signal-feature contract.
- Model: LightGBM main diagnostic backbone.
- R1 uses only train_pool+val windows and performs a stratified window-random
  split. Same file windows are allowed to cross train/eval by design.
  Main R1 claim: optimistic window-level score / leakage audit.
- R2 trains on train_pool files and evaluates val files after file-level
  aggregation. Formal R2 file-level evaluation is delegated to the public
  v5_common_filelevel_eval function.

Important
---------
This script uses public common functions:
1) v5_common_signal_feature_contract for C63 feature identity/count/order.
2) v5_common_filelevel_eval for file-level aggregation/metrics.

It does not read old V5/V6 output results. V5 data path is used only as
raw-locked feature/split lineage.

Outputs
-------
outputs/kcte_rra_v7/MCC5/01_protocol_ladder/main/results/
  V7_01B_protocol_ladder_r1_r2_countercheck/
    01_r1_window_random_window_metrics_by_run.csv
    02_r1_window_random_file_leakage_audit.csv
    03_r1_window_random_filelevel_metrics_by_run.csv
    04_r2_strict_filelevel_metrics_by_run.csv
    05_r2_strict_file_predictions.csv
    06_r1_r2_ladder_summary.csv
    07_protocol_ladder_01B_claim_gate.csv
    08_prediction_bank_index.csv
    run_manifest.json
    output_hashes.csv
    README.md
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit


DEFAULT_FEATURE_REL = Path("data/kcte_rra_v5/MCC5/05_feature_sets/main_gearbox_xyz/C63_no_constant_time.csv")
DEFAULT_SPLIT_REL = Path("data/kcte_rra_v5/MCC5/02_splits/fixed_split_assignments.csv")
DEFAULT_OUT_REL = Path("outputs/kcte_rra_v7/MCC5/01_protocol_ladder/main/results/V7_01B_protocol_ladder_r1_r2_countercheck")

POLICY = "C63_no_constant_time"


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        if np.isnan(float(x)):
            return None
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def sha256_file(path: Path, max_size: int = 2 * 1024 * 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def add_project_root(root: Path) -> None:
    s = str(root.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


def import_signal_contract(root: Path):
    add_project_root(root)
    errors = []
    for mod in [
        "src.kcte_rra_v7.common.v5_common_signal_feature_contract",
        "src.kcte_rra_v7.common.v5_common_signal_feature_contract_v2",
        "src.kcte_rra_v5.common.v5_common_signal_feature_contract",
        "src.kcte_rra_v5.common.v5_common_signal_feature_contract_v2",
    ]:
        try:
            m = __import__(
                mod,
                fromlist=[
                    "build_dataset_contract",
                    "feature_columns_from_df",
                    "validate_feature_frame",
                    "build_feature_contract_manifest",
                ],
            )
            return m, mod
        except Exception as exc:
            errors.append(f"{mod}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Cannot import public signal-feature contract. " + " | ".join(errors))


def import_filelevel_eval(root: Path):
    add_project_root(root)
    errors = []
    for mod in [
        "src.kcte_rra_v7.common.v5_common_filelevel_eval",
        "src.kcte_rra_v7.common.v5_common_filelevel_eval_v3",
        "src.kcte_rra_v5.common.v5_common_filelevel_eval",
        "src.kcte_rra_v5.common.v5_common_filelevel_eval_v3",
    ]:
        try:
            m = __import__(
                mod,
                fromlist=[
                    "EvalConfig",
                    "evaluate_prediction_bank_by_run",
                    "evaluate_predictions",
                    "summarize_metric_runs",
                    "compute_paired_delta_summary",
                    "save_prediction_bank_eval_result",
                ],
            )
            return m, mod
        except Exception as exc:
            errors.append(f"{mod}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Cannot import public file-level evaluation common function. " + " | ".join(errors))


def import_lightgbm():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier
    except Exception as exc:
        raise RuntimeError(
            "LightGBM is required for Protocol ladder main diagnostic backbone. "
            f"Install lightgbm or run in the project environment. Error: {type(exc).__name__}: {exc}"
        )


def pick_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    lower = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise RuntimeError(f"Missing required column among {candidates}; columns={list(df.columns)}")
    return None


def normalize_split_name(x: Any) -> str:
    s = str(x)
    mapping = {
        "train": "train_pool",
        "training": "train_pool",
        "trainpool": "train_pool",
        "train_pool": "train_pool",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
    }
    return mapping.get(s.lower(), s)


def normalize_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    file_col = pick_col(out, ["file_key", "file_name", "__file_key", "raw_file", "source_file", "relative_path"], required=True)
    out["file_key"] = out[file_col].astype(str)

    split_col = pick_col(out, ["effective_split", "fixed_split", "fixed_split_role", "split", "role"], required=False)
    if split_col is not None:
        out["effective_split"] = out[split_col].map(normalize_split_name).astype(str)

    label_col = pick_col(out, ["label_8class", "label", "fault_label", "label_detail", "class", "true_label"], required=True)
    out["label_8class"] = out[label_col].astype(str)

    speed_col = pick_col(out, ["speed_condition", "speed", "rpm_condition", "rpm"], required=True)
    load_col = pick_col(out, ["load_condition", "load", "torque_condition", "torque"], required=True)
    out["speed_condition"] = out[speed_col].astype(str)
    out["load_condition"] = out[load_col].astype(str)
    out["label_speed_load"] = (
        out["label_8class"].astype(str) + "|" + out["speed_condition"].astype(str) + "|" + out["load_condition"].astype(str)
    )

    win_col = pick_col(out, ["window_id", "window_id_global", "window_index", "window_index_in_record", "window_index_in_file", "tensor_row"], required=False)
    if win_col is not None:
        out["window_id"] = out[win_col]
    else:
        out["window_id"] = out.groupby("file_key").cumcount().astype(int)

    return out.reset_index(drop=True)


def normalize_split_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    file_col = pick_col(out, ["file_key", "file_name", "__file_key", "raw_file", "source_file", "relative_path"], required=True)
    split_col = pick_col(out, ["effective_split", "fixed_split", "fixed_split_role", "split", "role"], required=True)
    out["file_key"] = out[file_col].astype(str)
    out["effective_split_from_split_csv"] = out[split_col].map(normalize_split_name).astype(str)
    return out[["file_key", "effective_split_from_split_csv"]].drop_duplicates("file_key").reset_index(drop=True)


def prepare_feature_table(feature_csv: Path, split_csv: Path, signal_common: Any) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    feat_raw = pd.read_csv(feature_csv, encoding="utf-8-sig")
    split_raw = pd.read_csv(split_csv, encoding="utf-8-sig")
    feat = normalize_feature_frame(feat_raw)
    split = normalize_split_frame(split_raw)

    if "effective_split" not in feat.columns:
        feat = feat.merge(split, on="file_key", how="left", validate="many_to_one")
        feat["effective_split"] = feat["effective_split_from_split_csv"].astype(str)
        feat.drop(columns=["effective_split_from_split_csv"], inplace=True)

    contract = signal_common.build_dataset_contract("MCC5")
    validation = signal_common.validate_feature_frame(feat, contract, policy=POLICY, exact_order=True)
    if str(validation.get("status")) != "PASS":
        raise RuntimeError(f"Public feature contract failed: {validation}")
    feature_cols = list(signal_common.feature_columns_from_df(feat))
    if len(feature_cols) != 63:
        raise RuntimeError(f"Public feature_columns_from_df returned {len(feature_cols)} columns, expected 63.")
    return feat, feature_cols, validation


def label_maps(labels: Sequence[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    labs = sorted(set(map(str, labels)))
    return {lab: i for i, lab in enumerate(labs)}, {i: lab for i, lab in enumerate(labs)}


def make_model(LGBMClassifier: Any, seed: int, n_classes: int, args: argparse.Namespace):
    return LGBMClassifier(
        objective="multiclass",
        num_class=int(n_classes),
        n_estimators=int(args.n_estimators),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        max_depth=int(args.max_depth),
        subsample=float(args.subsample),
        colsample_bytree=float(args.colsample_bytree),
        reg_alpha=float(args.reg_alpha),
        reg_lambda=float(args.reg_lambda),
        random_state=int(seed),
        n_jobs=int(args.n_jobs),
        verbose=-1,
    )


def predict_bank_rows(
    model: Any,
    X_eval: np.ndarray,
    eval_meta: pd.DataFrame,
    id_to_label: Dict[int, str],
    context: Dict[str, Any],
) -> pd.DataFrame:
    proba = np.asarray(model.predict_proba(X_eval), dtype=float)
    pred_ids = np.argmax(proba, axis=1).astype(int)
    pred_labels = [id_to_label[int(i)] for i in pred_ids]
    rows = eval_meta[["file_key", "effective_split", "label_8class", "speed_condition", "load_condition", "label_speed_load", "window_id"]].copy()
    rows = rows.rename(columns={"label_8class": "y_true"})
    rows["y_pred"] = pred_labels
    for i in range(proba.shape[1]):
        rows[f"prob__{id_to_label[i]}"] = proba[:, i]
    for k, v in context.items():
        rows[k] = v
    return rows


def gmean_from_labels(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> float:
    rec = recall_score(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    rec = np.asarray(rec, dtype=float)
    if np.any(rec <= 0):
        return 0.0
    return float(np.exp(np.mean(np.log(rec))))


def window_metrics(pred: pd.DataFrame, labels: Sequence[str]) -> Dict[str, Any]:
    y = pred["y_true"].astype(str).to_numpy()
    p = pred["y_pred"].astype(str).to_numpy()
    return {
        "window_acc": float(accuracy_score(y, p)),
        "window_macro_f1": float(f1_score(y, p, labels=list(labels), average="macro", zero_division=0)),
        "window_balanced_acc": float(balanced_accuracy_score(y, p)),
        "window_gmean": float(gmean_from_labels(y, p, labels)),
        "n_eval_windows": int(len(pred)),
        "n_wrong_windows": int((y != p).sum()),
    }


def file_level_from_bank_internal(pred: pd.DataFrame, labels: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    prob_cols = [c for c in pred.columns if c.startswith("prob__")]
    meta_cols = ["file_key", "effective_split", "y_true", "speed_condition", "load_condition", "label_speed_load"]
    g = pred.groupby("file_key", sort=True)[prob_cols].mean().reset_index()
    meta = pred[meta_cols].drop_duplicates("file_key")
    out = g.merge(meta, on="file_key", how="left", validate="one_to_one")
    prob = out[prob_cols].to_numpy(dtype=float)
    pred_idx = np.argmax(prob, axis=1)
    label_from_prob = [c.replace("prob__", "", 1) for c in prob_cols]
    out["y_pred"] = [label_from_prob[int(i)] for i in pred_idx]
    out["is_correct"] = (out["y_true"].astype(str) == out["y_pred"].astype(str)).astype(int)
    out["n_windows"] = out["file_key"].map(pred.groupby("file_key").size().to_dict()).astype(int)

    y = out["y_true"].astype(str).to_numpy()
    p = out["y_pred"].astype(str).to_numpy()
    metrics = {
        "file_acc": float(accuracy_score(y, p)),
        "file_macro_f1": float(f1_score(y, p, labels=list(labels), average="macro", zero_division=0)),
        "file_balanced_acc": float(balanced_accuracy_score(y, p)),
        "file_gmean": float(gmean_from_labels(y, p, labels)),
        "n_eval_files": int(len(out)),
        "n_wrong_files": int((y != p).sum()),
    }
    return out, metrics


def extract_common_eval_result(result: Any) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Public v5_common_filelevel_eval variants may return either:
    - tuple: (metrics_df, file_predictions, wrong_files, manifest)
    - dict-like payload
    - dataclass/object with metrics/file_predictions/wrong_files fields

    The previous 01B only handled dict/object, so tuple-returning public
    functions were incorrectly interpreted as empty metrics.
    """
    if isinstance(result, (tuple, list)):
        metrics = result[0] if len(result) >= 1 else pd.DataFrame()
        file_preds = result[1] if len(result) >= 2 else pd.DataFrame()
        wrong = result[2] if len(result) >= 3 else pd.DataFrame()
        return pd.DataFrame(metrics), pd.DataFrame(file_preds), pd.DataFrame(wrong)

    if isinstance(result, dict):
        metrics = result.get("metrics_by_run", result.get("metrics", result.get("metric_rows", pd.DataFrame())))
        file_preds = result.get("file_predictions", result.get("file_prediction_bank", pd.DataFrame()))
        wrong = result.get("wrong_files", pd.DataFrame())
        return pd.DataFrame(metrics), pd.DataFrame(file_preds), pd.DataFrame(wrong)

    metrics = getattr(result, "metrics_by_run", getattr(result, "metrics", pd.DataFrame()))
    file_preds = getattr(result, "file_predictions", getattr(result, "file_prediction_bank", pd.DataFrame()))
    wrong = getattr(result, "wrong_files", pd.DataFrame())
    return pd.DataFrame(metrics), pd.DataFrame(file_preds), pd.DataFrame(wrong)


def public_filelevel_eval(
    eval_common: Any,
    pred_bank: pd.DataFrame,
    eval_splits: Tuple[str, ...],
    run_cols: Tuple[str, ...],
    labels: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    EvalConfig = eval_common.EvalConfig
    kwargs = dict(
        dataset="MCC5",
        file_col="file_key",
        label_col="y_true",
        pred_col="y_pred",
        split_col="effective_split",
        eval_splits=eval_splits,
        aggregation_method="mean_proba",
        prob_prefix="prob__",
        weak_labels=tuple(labels),
        average_labels=tuple(labels),
        gmean_labels=tuple(labels),
        run_cols=run_cols,
        allow_basename_file_col=False,
    )
    try:
        config = EvalConfig(**kwargs)
    except TypeError:
        # Older local common files may not expose all optional fields.
        minimal_keys = ["dataset", "file_col", "label_col", "pred_col", "split_col", "eval_splits", "aggregation_method"]
        config = EvalConfig(**{k: kwargs[k] for k in minimal_keys})

    try:
        result = eval_common.evaluate_prediction_bank_by_run(
            predictions=pred_bank,
            config=config,
            input_role="MCC5_R2_strict_filelevel_prediction_bank",
        )
    except TypeError:
        result = eval_common.evaluate_prediction_bank_by_run(pred_bank, config)

    metrics, file_preds, wrong = extract_common_eval_result(result)
    return metrics, file_preds, wrong


def leakage_audit(train_df: pd.DataFrame, eval_df: pd.DataFrame, context: Dict[str, Any]) -> Dict[str, Any]:
    train_files = set(train_df["file_key"].astype(str))
    eval_files = set(eval_df["file_key"].astype(str))
    leaked = sorted(train_files & eval_files)
    out = {
        **context,
        "n_train_windows": int(len(train_df)),
        "n_eval_windows": int(len(eval_df)),
        "n_train_files": int(len(train_files)),
        "n_eval_files": int(len(eval_files)),
        "n_eval_files_seen_in_train": int(len(leaked)),
        "eval_file_leakage_rate": float(len(leaked) / max(1, len(eval_files))),
        "n_test_windows_used": 0,
        "n_test_files_used": 0,
    }
    return out


def output_hashes(out_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append({"file_name": p.name, "path": str(p), "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    return pd.DataFrame(rows)


def summarize_r1_r2(r1w: pd.DataFrame, r1f: pd.DataFrame, r2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not r1w.empty:
        rows.append({
            "rung": "R1_window_random",
            "metric_family": "window",
            "n_runs": int(r1w["repeat_id"].nunique()),
            "acc_mean": float(r1w["window_acc"].mean()),
            "acc_std": float(r1w["window_acc"].std()),
            "macro_f1_mean": float(r1w["window_macro_f1"].mean()),
            "balanced_acc_mean": float(r1w["window_balanced_acc"].mean()),
            "gmean_mean": float(r1w["window_gmean"].mean()),
            "wrong_mean": float(r1w["n_wrong_windows"].mean()),
        })
    if not r1f.empty and "file_acc" in r1f.columns:
        rows.append({
            "rung": "R1_window_random_leaked_file_aggregation",
            "metric_family": "leaked_file_aggregation",
            "n_runs": int(r1f["repeat_id"].nunique()) if "repeat_id" in r1f.columns else int(len(r1f)),
            "acc_mean": float(r1f["file_acc"].mean()),
            "acc_std": float(r1f["file_acc"].std()),
            "macro_f1_mean": float(r1f["file_macro_f1"].mean()),
            "balanced_acc_mean": float(r1f["file_balanced_acc"].mean()),
            "gmean_mean": float(r1f["file_gmean"].mean()),
            "wrong_mean": float(r1f["n_wrong_files"].mean()),
        })
    if not r2.empty:
        acc_col = "file_acc" if "file_acc" in r2.columns else ("acc" if "acc" in r2.columns else None)
        f1_col = "file_macro_f1" if "file_macro_f1" in r2.columns else ("macro_f1" if "macro_f1" in r2.columns else None)
        bal_col = "file_balanced_acc" if "file_balanced_acc" in r2.columns else ("balanced_acc" if "balanced_acc" in r2.columns else None)
        g_col = "file_gmean" if "file_gmean" in r2.columns else ("gmean" if "gmean" in r2.columns else None)
        wrong_col = "n_wrong_files" if "n_wrong_files" in r2.columns else None
        rows.append({
            "rung": "R2_strict_file_level",
            "metric_family": "strict_file_level",
            "n_runs": int(r2["repeat_id"].nunique()) if "repeat_id" in r2.columns else int(len(r2)),
            "acc_mean": float(r2[acc_col].mean()) if acc_col else np.nan,
            "acc_std": float(r2[acc_col].std()) if acc_col else np.nan,
            "macro_f1_mean": float(r2[f1_col].mean()) if f1_col else np.nan,
            "balanced_acc_mean": float(r2[bal_col].mean()) if bal_col else np.nan,
            "gmean_mean": float(r2[g_col].mean()) if g_col else np.nan,
            "wrong_mean": float(r2[wrong_col].mean()) if wrong_col else np.nan,
        })

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    summary["delta_vs_r1_window_acc"] = np.nan
    summary["delta_vs_r1_leaked_file_acc"] = np.nan
    summary["performance_cliff_from_r1_window_acc"] = np.nan
    summary["performance_cliff_from_r1_leaked_file_acc"] = np.nan

    r1w_row = summary[summary["rung"] == "R1_window_random"]
    r1leak_row = summary[summary["rung"] == "R1_window_random_leaked_file_aggregation"]
    r2_row = summary[summary["rung"] == "R2_strict_file_level"]

    if len(r1w_row):
        r1w_acc = float(r1w_row.iloc[0]["acc_mean"])
        summary["delta_vs_r1_window_acc"] = summary["acc_mean"] - r1w_acc
        if len(r2_row):
            summary.loc[summary["rung"] == "R2_strict_file_level", "performance_cliff_from_r1_window_acc"] = float(r2_row.iloc[0]["acc_mean"] - r1w_acc)

    if len(r1leak_row):
        r1leak_acc = float(r1leak_row.iloc[0]["acc_mean"])
        summary["delta_vs_r1_leaked_file_acc"] = summary["acc_mean"] - r1leak_acc
        if len(r2_row):
            summary.loc[summary["rung"] == "R2_strict_file_level", "performance_cliff_from_r1_leaked_file_acc"] = float(r2_row.iloc[0]["acc_mean"] - r1leak_acc)

    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--feature_csv", default=str(DEFAULT_FEATURE_REL))
    ap.add_argument("--split_csv", default=str(DEFAULT_SPLIT_REL))
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT_REL))
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed_base", type=int, default=20260517)
    ap.add_argument("--window_random_eval_frac", type=float, default=0.25)
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--num_leaves", type=int, default=31)
    ap.add_argument("--max_depth", type=int, default=-1)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--save_prediction_banks", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.mode == "full" and args.repeats == 2:
        args.repeats = 20
    if args.mode == "smoke":
        args.n_estimators = min(int(args.n_estimators), 50)

    root = Path(args.root).resolve()
    feature_csv = Path(args.feature_csv)
    if not feature_csv.is_absolute():
        feature_csv = root / feature_csv
    split_csv = Path(args.split_csv)
    if not split_csv.is_absolute():
        split_csv = root / split_csv
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    signal_common, signal_source = import_signal_contract(root)
    eval_common, eval_source = import_filelevel_eval(root)
    LGBMClassifier = import_lightgbm()

    feat, feature_cols, feature_validation = prepare_feature_table(feature_csv, split_csv, signal_common)
    labels = sorted(feat["label_8class"].astype(str).unique())
    label_to_id, id_to_label = label_maps(labels)
    feat["label_id"] = feat["label_8class"].astype(str).map(label_to_id).astype(int)

    no_test = feat[feat["effective_split"].astype(str).isin(["train_pool", "val"])].copy()
    train_pool = feat[feat["effective_split"].astype(str) == "train_pool"].copy()
    val = feat[feat["effective_split"].astype(str) == "val"].copy()
    test_rows = feat[feat["effective_split"].astype(str) == "test"]

    if train_pool.empty or val.empty:
        raise RuntimeError(f"train_pool or val empty: train_pool={len(train_pool)} val={len(val)}")
    if len(test_rows) <= 0:
        raise RuntimeError("Expected test rows to exist for split integrity, but test is not used for 01B training/evaluation.")

    r1_window_metric_rows = []
    r1_leakage_rows = []
    r1_file_metric_rows = []
    r2_metric_frames = []
    r2_file_pred_frames = []
    r2_wrong_frames = []
    pred_bank_index_rows = []

    t0 = time.time()

    for repeat_id in range(int(args.repeats)):
        seed = int(args.seed_base) + repeat_id
        random.seed(seed)
        np.random.seed(seed)

        # R1: window random over train_pool+val only; test excluded.
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=float(args.window_random_eval_frac), random_state=seed)
        idx = np.arange(len(no_test))
        y = no_test["label_8class"].astype(str).to_numpy()
        train_idx, eval_idx = next(splitter.split(idx, y))
        r1_train = no_test.iloc[train_idx].copy()
        r1_eval = no_test.iloc[eval_idx].copy()
        r1_train["effective_split"] = "window_random_train"
        r1_eval["effective_split"] = "window_random_eval"

        model = make_model(LGBMClassifier, seed, len(labels), args)
        model.fit(r1_train[feature_cols].to_numpy(dtype=float), r1_train["label_id"].to_numpy(dtype=int))
        r1_pred = predict_bank_rows(
            model,
            r1_eval[feature_cols].to_numpy(dtype=float),
            r1_eval,
            id_to_label,
            {
                "rung": "R1_window_random",
                "protocol": "window_random",
                "repeat_id": repeat_id,
                "seed": seed,
                "classifier": "LightGBM",
                "eval_unit": "window",
                "budget": int(r1_train["file_key"].nunique()),
            },
        )
        m = window_metrics(r1_pred, labels)
        m.update({
            "rung": "R1_window_random",
            "protocol": "window_random",
            "repeat_id": repeat_id,
            "seed": seed,
            "classifier": "LightGBM",
            "eval_unit": "window",
            "n_test_rows_used": 0,
        })
        r1_window_metric_rows.append(m)
        r1_leakage_rows.append(leakage_audit(
            r1_train,
            r1_eval,
            {
                "rung": "R1_window_random",
                "protocol": "window_random",
                "repeat_id": repeat_id,
                "seed": seed,
                "classifier": "LightGBM",
            },
        ))

        r1_file_pred, r1_file_metrics = file_level_from_bank_internal(r1_pred, labels)
        r1_file_metrics.update({
            "rung": "R1_window_random",
            "protocol": "window_random",
            "repeat_id": repeat_id,
            "seed": seed,
            "classifier": "LightGBM",
            "eval_unit": "leaked_file_aggregation",
            "common_filelevel_eval_used": False,
            "note": "R1 file aggregation is descriptive only because eval files are mostly seen in training.",
            "n_test_rows_used": 0,
        })
        r1_file_metric_rows.append(r1_file_metrics)

        if args.save_prediction_banks or args.mode == "smoke":
            r1_path = out_dir / f"prediction_bank_R1_window_random_r{repeat_id:03d}.csv"
            r1_pred.to_csv(r1_path, index=False, encoding="utf-8-sig")
            pred_bank_index_rows.append({
                "rung": "R1_window_random",
                "repeat_id": repeat_id,
                "path": str(r1_path),
                "n_rows": int(len(r1_pred)),
                "sha256": sha256_file(r1_path),
            })

        # R2: strict file-level train_pool -> val.
        r2_model = make_model(LGBMClassifier, seed, len(labels), args)
        r2_model.fit(train_pool[feature_cols].to_numpy(dtype=float), train_pool["label_id"].to_numpy(dtype=int))
        r2_pred = predict_bank_rows(
            r2_model,
            val[feature_cols].to_numpy(dtype=float),
            val,
            id_to_label,
            {
                "rung": "R2_strict_file_level",
                "protocol": "strict_file_level",
                "repeat_id": repeat_id,
                "seed": seed,
                "classifier": "LightGBM",
                "eval_unit": "file",
                "budget": int(train_pool["file_key"].nunique()),
            },
        )

        metrics, file_preds, wrong = public_filelevel_eval(
            eval_common,
            r2_pred,
            eval_splits=("val",),
            run_cols=("rung", "protocol", "repeat_id", "seed", "classifier", "eval_unit", "budget"),
            labels=labels,
        )
        if metrics.empty:
            raise RuntimeError("Public file-level eval returned empty R2 metrics.")
        metrics["common_filelevel_eval_source"] = eval_source
        metrics["n_test_rows_used"] = 0
        r2_metric_frames.append(metrics)

        if not file_preds.empty:
            file_preds["common_filelevel_eval_source"] = eval_source
            file_preds["n_test_rows_used"] = 0
            r2_file_pred_frames.append(file_preds)
        if not wrong.empty:
            wrong["common_filelevel_eval_source"] = eval_source
            r2_wrong_frames.append(wrong)

        if args.save_prediction_banks or args.mode == "smoke":
            r2_path = out_dir / f"prediction_bank_R2_strict_filelevel_r{repeat_id:03d}.csv"
            r2_pred.to_csv(r2_path, index=False, encoding="utf-8-sig")
            pred_bank_index_rows.append({
                "rung": "R2_strict_file_level",
                "repeat_id": repeat_id,
                "path": str(r2_path),
                "n_rows": int(len(r2_pred)),
                "sha256": sha256_file(r2_path),
            })

        print(
            f"[PASS] repeat={repeat_id:03d} R1_window_acc={m['window_acc']:.6f} "
            f"R1_file_leak_rate={r1_leakage_rows[-1]['eval_file_leakage_rate']:.6f} "
            f"R2_rows={len(metrics)}",
            flush=True,
        )

    r1w = pd.DataFrame(r1_window_metric_rows)
    r1leak = pd.DataFrame(r1_leakage_rows)
    r1f = pd.DataFrame(r1_file_metric_rows)
    r2m = pd.concat(r2_metric_frames, ignore_index=True) if r2_metric_frames else pd.DataFrame()
    r2fp = pd.concat(r2_file_pred_frames, ignore_index=True) if r2_file_pred_frames else pd.DataFrame()
    r2wrong = pd.concat(r2_wrong_frames, ignore_index=True) if r2_wrong_frames else pd.DataFrame()
    pred_index = pd.DataFrame(pred_bank_index_rows)

    ladder_summary = summarize_r1_r2(r1w, r1f, r2m)

    claim_rows = []
    def add_claim(claim: str, status: str, detail: str):
        claim_rows.append({"claim": claim, "status": status, "detail": detail})

    add_claim("public_signal_feature_contract_used", "PASS", f"source={signal_source}; validation_status={feature_validation.get('status')}; n_features=63")
    add_claim("public_filelevel_eval_used_for_R2", "PASS" if not r2m.empty and "common_filelevel_eval_source" in r2m.columns else "FAIL", f"source={eval_source}")
    add_claim("R1_window_random_completed", "PASS" if len(r1w) == int(args.repeats) else "FAIL", f"rows={len(r1w)} expected={args.repeats}")
    add_claim("R1_file_leakage_visible", "PASS" if not r1leak.empty and float(r1leak["eval_file_leakage_rate"].mean()) > 0 else "FAIL", f"mean_leakage={float(r1leak['eval_file_leakage_rate'].mean()) if not r1leak.empty else 'NA'}")
    add_claim("R2_strict_filelevel_completed", "PASS" if not r2m.empty else "FAIL", f"rows={len(r2m)}")

    leaked_cliff = np.nan
    if not ladder_summary.empty and "performance_cliff_from_r1_leaked_file_acc" in ladder_summary.columns:
        vals = ladder_summary.loc[
            ladder_summary["rung"] == "R2_strict_file_level",
            "performance_cliff_from_r1_leaked_file_acc"
        ].dropna()
        if len(vals):
            leaked_cliff = float(vals.iloc[0])
    add_claim(
        "R2_cliff_from_R1_leaked_file_aggregation_visible",
        "PASS" if np.isfinite(leaked_cliff) and leaked_cliff < -0.01 else "REVIEW",
        f"R2 strict file-level acc minus R1 leaked file-aggregation acc = {leaked_cliff}. "
        "This is the main R1/R2 cliff when file-level aggregation makes R1 window scores look optimistic.",
    )

    add_claim("test_not_used_for_training_or_selection", "PASS", "01B uses only train_pool+val; test rows are excluded from R1/R2 training/evaluation.")
    add_claim("protocol_ladder_01B_ready_for_01C", "PASS" if not any(r["status"] == "FAIL" for r in claim_rows) else "FAIL", "If PASS, proceed to R3/R4 small-file random vs CBI preview.")

    claim_gate = pd.DataFrame(claim_rows)

    r1w.to_csv(out_dir / "01_r1_window_random_window_metrics_by_run.csv", index=False, encoding="utf-8-sig")
    r1leak.to_csv(out_dir / "02_r1_window_random_file_leakage_audit.csv", index=False, encoding="utf-8-sig")
    r1f.to_csv(out_dir / "03_r1_window_random_filelevel_metrics_by_run.csv", index=False, encoding="utf-8-sig")
    r2m.to_csv(out_dir / "04_r2_strict_filelevel_metrics_by_run.csv", index=False, encoding="utf-8-sig")
    r2fp.to_csv(out_dir / "05_r2_strict_file_predictions.csv", index=False, encoding="utf-8-sig")
    r2wrong.to_csv(out_dir / "05B_r2_strict_wrong_files.csv", index=False, encoding="utf-8-sig")
    ladder_summary.to_csv(out_dir / "06_r1_r2_ladder_summary.csv", index=False, encoding="utf-8-sig")
    claim_gate.to_csv(out_dir / "07_protocol_ladder_01B_claim_gate.csv", index=False, encoding="utf-8-sig")
    pred_index.to_csv(out_dir / "08_prediction_bank_index.csv", index=False, encoding="utf-8-sig")

    status = "PASS" if not (claim_gate["status"].astype(str) == "FAIL").any() else "FAIL"

    manifest = {
        "status": status,
        "step": "V7_01B_protocol_ladder_r1_r2_countercheck",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "MCC5",
        "run_namespace": "kcte_rra_v7",
        "mode": args.mode,
        "repeats": int(args.repeats),
        "seed_base": int(args.seed_base),
        "feature_csv": str(feature_csv),
        "split_csv": str(split_csv),
        "out_dir": str(out_dir),
        "signal_feature_contract_source": signal_source,
        "public_feature_validation_status": feature_validation.get("status"),
        "filelevel_eval_source": eval_source,
        "model": "LightGBM",
        "n_features": int(len(feature_cols)),
        "labels": labels,
        "n_window_rows_total": int(len(feat)),
        "n_train_pool_windows": int(len(train_pool)),
        "n_val_windows": int(len(val)),
        "n_test_windows_excluded": int(len(test_rows)),
        "n_train_pool_files": int(train_pool["file_key"].nunique()),
        "n_val_files": int(val["file_key"].nunique()),
        "n_test_files_excluded": int(test_rows["file_key"].nunique()),
        "r1_scope": "train_pool+val only; stratified window-random split; file leakage expected by design.",
        "r2_scope": "train_pool files -> val files; public file-level aggregation/metrics.",
        "n_test_rows_used_for_model_training_selection": 0,
        "paper_final_data": False,
        "outputs": {
            "r1_window_metrics": str(out_dir / "01_r1_window_random_window_metrics_by_run.csv"),
            "r1_leakage_audit": str(out_dir / "02_r1_window_random_file_leakage_audit.csv"),
            "r1_filelevel_descriptive": str(out_dir / "03_r1_window_random_filelevel_metrics_by_run.csv"),
            "r2_filelevel_metrics": str(out_dir / "04_r2_strict_filelevel_metrics_by_run.csv"),
            "r2_file_predictions": str(out_dir / "05_r2_strict_file_predictions.csv"),
            "ladder_summary": str(out_dir / "06_r1_r2_ladder_summary.csv"),
            "claim_gate": str(out_dir / "07_protocol_ladder_01B_claim_gate.csv"),
        },
        "next_step_if_pass": "Run V7_01C R3/R4 small-file random vs CBI preview.",
        "elapsed_sec": float(time.time() - t0),
    }
    write_json(out_dir / "run_manifest.json", manifest)

    (out_dir / "README.md").write_text(f"""# V7_01B Protocol Ladder R1/R2 Countercheck

```text
status={status}
mode={args.mode}
repeats={args.repeats}
signal_feature_contract_source={signal_source}
filelevel_eval_source={eval_source}
model=LightGBM
n_features={len(feature_cols)}
test_used_for_training_or_selection=0
```

## Interpretation

R1 is the window-random optimistic reference. It is intentionally allowed to leak windows from the same file across train/eval and should not be interpreted as file-level diagnostic reliability.

R2 is strict file-level evaluation: train_pool files are used for training and val files are evaluated after public file-level probability aggregation.

## Next step

If PASS, run V7_01C for R3/R4 small-file random vs CBI preview.
""", encoding="utf-8")

    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_01B_protocol_ladder_r1_r2_countercheck")
    print(f"mode={args.mode}")
    print(f"repeats={args.repeats}")
    print(f"out_dir={out_dir}")
    print(f"claim_gate={out_dir / '07_protocol_ladder_01B_claim_gate.csv'}")
    print(f"summary={out_dir / '06_r1_r2_ladder_summary.csv'}")
    print(f"run_manifest={out_dir / 'run_manifest.json'}")
    if not ladder_summary.empty:
        print("ladder_summary_preview=")
        print(ladder_summary.to_string(index=False))
    if status == "PASS":
        print("next=V7_01C_R3_R4_smallfile_random_vs_cbi")
        return 0
    print("next=inspect claim gate and public filelevel eval outputs")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
