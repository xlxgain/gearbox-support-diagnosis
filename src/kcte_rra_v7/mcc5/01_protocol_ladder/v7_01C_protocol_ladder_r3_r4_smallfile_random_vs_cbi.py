#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi.py

V7_01C Protocol Ladder R3/R4 for MCC5.

Purpose
-------
Complete the first-part Protocol ladder repair after 01A/01B:

R3: random small-file strict file-level evaluation
R4: CBI-LUCF same-budget preview under the same file-level evaluation

Optional controlled baseline:
- label_uniform_random is included by default because it separates "label balance"
  from "label-condition coverage repair".

This script is NOT a new selector implementation. It uses public common functions:
1) v5_common_signal_feature_contract
2) v5_common_cbi_selectors
3) v5_common_filelevel_eval
4) bsm_metrics

Key no-leakage rules
--------------------
- candidate_pool = train_pool files only.
- U_select = train_pool only.
- selected_files are exactly the files used for model training.
- val is used only for evaluation / target BSM audit.
- test is excluded from training, selection, tuning, and protocol choice.
- BSM for small-file protocols uses selected_files as reference_meta, never full train_pool.

Outputs
-------
outputs/kcte_rra_v7/MCC5/01_protocol_ladder/main/results/
  V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi/
    01_selected_files_by_run.csv
    02_selected_training_files_audit.csv
    03_filelevel_metrics_by_run.csv
    04_file_predictions.csv
    05_wrong_files.csv
    06_bsm_support_summary_by_run.csv
    07_bsm_file_bsm_by_run.csv
    08_protocol_ladder_r3_r4_summary.csv
    09_r3_r4_paired_delta_summary.csv
    10_protocol_ladder_01C_claim_gate.csv
    run_manifest.json
    output_hashes.csv
    README.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


DEFAULT_FEATURE_REL = Path("data/kcte_rra_v5/MCC5/05_feature_sets/main_gearbox_xyz/C63_no_constant_time.csv")
DEFAULT_SPLIT_REL = Path("data/kcte_rra_v5/MCC5/02_splits/fixed_split_assignments.csv")
DEFAULT_OUT_REL = Path("outputs/kcte_rra_v7/MCC5/01_protocol_ladder/main/results/V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi")

POLICY = "C63_no_constant_time"
DEFAULT_PROTOCOLS = "random_budget,label_uniform_random,cbi_lucf_v1"
DENSITY_ALPHA_MAIN = 1.0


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
            m = __import__(mod, fromlist=["build_dataset_contract", "feature_columns_from_df", "validate_feature_frame"])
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
            m = __import__(mod, fromlist=["EvalConfig", "evaluate_prediction_bank_by_run"])
            return m, mod
        except Exception as exc:
            errors.append(f"{mod}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Cannot import public file-level evaluation. " + " | ".join(errors))


def import_cbi_selectors(root: Path):
    add_project_root(root)
    errors = []
    for mod in [
        "src.kcte_rra_v7.common.v5_common_cbi_selectors",
        "src.kcte_rra_v7.common.v5_common_cbi_selectors_v3",
        "src.kcte_rra_v5.common.v5_common_cbi_selectors",
        "src.kcte_rra_v5.common.v5_common_cbi_selectors_v3",
    ]:
        try:
            m = __import__(mod, fromlist=["CBIConfig", "run_all_formal_selectors"])
            return m.CBIConfig, m.run_all_formal_selectors, mod
        except Exception as exc:
            errors.append(f"{mod}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Cannot import public CBI selectors. " + " | ".join(errors))


def import_bsm(root: Path):
    add_project_root(root)
    errors = []
    for mod in [
        "src.kcte_rra_v7.common.bsm_metrics",
        "src.kcte_rra_v7.common.bsm_metrics_fixed",
        "src.kcte_rra_v5.common.bsm_metrics",
        "src.kcte_rra_v5.common.bsm_metrics_fixed",
    ]:
        try:
            m = __import__(mod, fromlist=["BSMConfig", "compute_bsm_audit_from_reference", "save_bsm_result"])
            return m, mod
        except Exception as exc:
            errors.append(f"{mod}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Cannot import public BSM metrics. " + " | ".join(errors))


def import_lightgbm():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier
    except Exception as exc:
        raise RuntimeError(f"LightGBM import failed: {type(exc).__name__}: {exc}")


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


def load_formal_feature_table(feature_csv: Path, split_csv: Path, signal_common: Any) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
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
        raise RuntimeError(f"Feature contract failed: {validation}")
    feature_cols = list(signal_common.feature_columns_from_df(feat))
    if len(feature_cols) != 63:
        raise RuntimeError(f"feature_columns_from_df returned {len(feature_cols)}, expected 63.")
    return feat, feature_cols, validation


def build_file_meta(feat: pd.DataFrame) -> pd.DataFrame:
    cols = ["file_key", "effective_split", "label_8class", "speed_condition", "load_condition", "label_speed_load"]
    nun = feat.groupby("file_key")[cols[1:]].nunique(dropna=False)
    bad = nun[(nun > 1).any(axis=1)]
    if len(bad):
        raise RuntimeError(f"File metadata inconsistent for {len(bad)} files, examples={list(bad.index[:5])}")
    return feat[cols].drop_duplicates("file_key").reset_index(drop=True)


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


def predict_bank_rows(model: Any, X_eval: np.ndarray, eval_meta: pd.DataFrame, id_to_label: Dict[int, str], context: Dict[str, Any]) -> pd.DataFrame:
    proba = np.asarray(model.predict_proba(X_eval), dtype=float)
    pred_ids = np.argmax(proba, axis=1).astype(int)
    rows = eval_meta[["file_key", "effective_split", "label_8class", "speed_condition", "load_condition", "label_speed_load", "window_id"]].copy()
    rows = rows.rename(columns={"label_8class": "y_true"})
    rows["y_pred"] = [id_to_label[int(i)] for i in pred_ids]
    for i in range(proba.shape[1]):
        rows[f"prob__{id_to_label[i]}"] = proba[:, i]
    rows["confidence"] = np.max(proba, axis=1)
    for k, v in context.items():
        rows[k] = v
    return rows


def extract_common_eval_result(result: Any) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    manifest = {}
    if isinstance(result, (tuple, list)):
        metrics = result[0] if len(result) >= 1 else pd.DataFrame()
        file_preds = result[1] if len(result) >= 2 else pd.DataFrame()
        wrong = result[2] if len(result) >= 3 else pd.DataFrame()
        manifest = result[3] if len(result) >= 4 and isinstance(result[3], dict) else {}
        return pd.DataFrame(metrics), pd.DataFrame(file_preds), pd.DataFrame(wrong), manifest
    if isinstance(result, dict):
        metrics = result.get("metrics_by_run", result.get("metrics", result.get("metric_rows", pd.DataFrame())))
        file_preds = result.get("file_predictions", result.get("file_prediction_bank", pd.DataFrame()))
        wrong = result.get("wrong_files", pd.DataFrame())
        manifest = result.get("manifest", {})
        return pd.DataFrame(metrics), pd.DataFrame(file_preds), pd.DataFrame(wrong), manifest
    metrics = getattr(result, "metrics_by_run", getattr(result, "metrics", pd.DataFrame()))
    file_preds = getattr(result, "file_predictions", getattr(result, "file_prediction_bank", pd.DataFrame()))
    wrong = getattr(result, "wrong_files", pd.DataFrame())
    manifest = getattr(result, "manifest", {})
    return pd.DataFrame(metrics), pd.DataFrame(file_preds), pd.DataFrame(wrong), manifest if isinstance(manifest, dict) else {}


def public_filelevel_eval(eval_common: Any, bank: pd.DataFrame, labels: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    EvalConfig = eval_common.EvalConfig
    kwargs = dict(
        dataset="MCC5",
        file_col="file_key",
        label_col="y_true",
        pred_col="y_pred",
        split_col="effective_split",
        eval_splits=("val",),
        aggregation_method="mean_proba",
        prob_prefix="prob__",
        weak_labels=tuple(labels),
        average_labels=tuple(labels),
        gmean_labels=tuple(labels),
        run_cols=("protocol", "repeat_id", "seed", "classifier", "budget", "fraction", "rung"),
        allow_basename_file_col=False,
    )
    try:
        config = EvalConfig(**kwargs)
    except TypeError:
        minimal = ["dataset", "file_col", "label_col", "pred_col", "split_col", "eval_splits", "aggregation_method"]
        config = EvalConfig(**{k: kwargs[k] for k in minimal})

    try:
        result = eval_common.evaluate_prediction_bank_by_run(
            predictions=bank,
            config=config,
            input_role="MCC5_01C_R3_R4_prediction_bank",
        )
    except TypeError:
        result = eval_common.evaluate_prediction_bank_by_run(bank, config)

    return extract_common_eval_result(result)


def file_predictions_for_bsm(file_preds: pd.DataFrame, protocol: str, repeat_id: int, seed: int) -> pd.DataFrame:
    df = file_preds.copy()
    if df.empty:
        return df
    rename = {}
    for c in df.columns:
        lc = str(c).lower()
        if lc in {"true_label", "label_true", "label_8class"} and "y_true" not in df.columns:
            rename[c] = "y_true"
        if lc in {"pred_label", "prediction", "predicted_label"} and "y_pred" not in df.columns:
            rename[c] = "y_pred"
        if lc in {"is_correct"} and "correct" not in df.columns:
            rename[c] = "correct"
    if rename:
        df = df.rename(columns=rename)
    if "correct" not in df.columns and {"y_true", "y_pred"}.issubset(df.columns):
        df["correct"] = (df["y_true"].astype(str) == df["y_pred"].astype(str)).astype(int)
    if "confidence" not in df.columns:
        prob_cols = [c for c in df.columns if str(c).startswith("prob__")]
        if prob_cols:
            df["confidence"] = df[prob_cols].max(axis=1)
        else:
            df["confidence"] = np.nan
    df["protocol"] = protocol
    df["repeat_id"] = int(repeat_id)
    df["seed"] = int(seed)
    return df


def summarize_bsm_result(result: Any, context: Dict[str, Any]) -> Dict[str, Any]:
    ss = result.support_summary.copy()
    row = ss.iloc[0].to_dict() if not ss.empty else {}
    out = dict(context)
    for k, v in row.items():
        if isinstance(v, (int, float, np.integer, np.floating, str, bool)) or pd.isna(v):
            out[str(k)] = v
    # Normalize likely column aliases for downstream summary.
    for c in [
        "bsm0_rate", "lowcov_le1_rate", "lowcov_le2_rate",
        "support_ge3_rate", "mean_support", "metadata_support_saturation_t3_mean",
        "density_bsm_alpha_1.0", "density_bsm_alpha1", "density_risk_alpha1",
    ]:
        if c in row:
            out[c] = row[c]
    return out


def run_bsm_audit(bsm_common: Any, selected_meta: pd.DataFrame, target_meta: pd.DataFrame, pred_file: pd.DataFrame, context: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    BSMConfig = bsm_common.BSMConfig
    config = BSMConfig(
        dataset="MCC5",
        file_col="file_key",
        split_col="effective_split",
        label_col="label_8class",
        concept_cols=["label_8class", "speed_condition", "load_condition"],
        concept_col="label_speed_load",
        concept_existing_policy="validate",
        concept_mode="exact_discrete",
        density_alphas=[0.25, 0.5, 0.75, 1.0, 1.5],
        metadata_support_target=3,
        weak_labels=sorted(target_meta["label_8class"].astype(str).unique()),
    )
    result = bsm_common.compute_bsm_audit_from_reference(
        reference_meta=selected_meta,
        target_meta=target_meta,
        config=config,
        dataset="MCC5",
        reference_name=f"{context['protocol']}_B{context['budget']}_seed{context['seed']}",
        target_name="val",
        support_reference_role="selected_training_subset",
        predictions=pred_file,
        y_true_col="y_true",
        y_pred_col="y_pred",
        correct_col="correct",
        confidence_col="confidence",
        seed_col="seed",
        extra_keep_cols=["effective_split"],
        input_paths=None,
    )
    fb = result.file_bsm.copy()
    ss = result.support_summary.copy()
    ls = result.label_summary.copy()
    cs = result.concept_summary.copy()
    for df in [fb, ss, ls, cs]:
        for k, v in context.items():
            df[k] = v
    bsm_summary = summarize_bsm_result(result, context)
    return fb, ss, ls, cs, bsm_summary


def selected_training_audit(feat: pd.DataFrame, selected_files: Sequence[str], context: Dict[str, Any]) -> Dict[str, Any]:
    selected = set(map(str, selected_files))
    train_df = feat[(feat["effective_split"].astype(str) == "train_pool") & (feat["file_key"].astype(str).isin(selected))]
    actual = set(train_df["file_key"].astype(str).unique())
    return {
        **context,
        "n_selected_files": int(len(selected)),
        "n_actual_training_files": int(len(actual)),
        "selected_equals_training_files": bool(selected == actual),
        "missing_selected_in_training": ",".join(sorted(selected - actual)),
        "extra_training_not_selected": ",".join(sorted(actual - selected)),
        "n_training_windows": int(len(train_df)),
        "n_test_rows_used": 0,
    }


def metric_summary(metrics: pd.DataFrame, bsm_summary: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    m = metrics.copy()
    if not bsm_summary.empty:
        keys = ["protocol", "repeat_id", "seed", "budget", "fraction"]
        keep = [c for c in keys + ["bsm0_rate", "lowcov_le1_rate", "lowcov_le2_rate", "support_ge3_rate", "mean_support", "density_bsm_alpha_1.0", "density_bsm_alpha1", "density_risk_alpha1"] if c in bsm_summary.columns]
        m = m.merge(bsm_summary[keep].drop_duplicates(keys), on=keys, how="left")
    group = ["protocol", "budget", "fraction"]
    agg = {}
    for c in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files", "bsm0_rate", "lowcov_le1_rate", "support_ge3_rate", "mean_support", "density_bsm_alpha_1.0", "density_bsm_alpha1", "density_risk_alpha1"]:
        if c in m.columns:
            agg[c + "_mean"] = (c, "mean")
            agg[c + "_std"] = (c, "std")
    out = m.groupby(group, sort=True).agg(n_runs=("repeat_id", "nunique"), **agg).reset_index()
    return out


def paired_delta_summary(metrics: pd.DataFrame, challenger: str = "cbi_lucf_v1") -> pd.DataFrame:
    if metrics.empty or challenger not in set(metrics["protocol"].astype(str)):
        return pd.DataFrame()
    rows = []
    m = metrics.copy()
    for base in sorted(set(m["protocol"].astype(str)) - {challenger}):
        ch = m[m["protocol"].astype(str) == challenger]
        ba = m[m["protocol"].astype(str) == base]
        merged = ch.merge(ba, on=["repeat_id", "seed", "budget", "fraction"], suffixes=("_challenger", "_baseline"))
        for metric in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]:
            if f"{metric}_challenger" not in merged.columns:
                continue
        for _, r in merged.iterrows():
            row = {
                "challenger_protocol": challenger,
                "baseline_protocol": base,
                "repeat_id": int(r["repeat_id"]),
                "seed": int(r["seed"]),
                "budget": int(r["budget"]),
                "fraction": float(r["fraction"]),
            }
            for metric in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]:
                if f"{metric}_challenger" in merged.columns:
                    row[f"delta_{metric}"] = float(r[f"{metric}_challenger"] - r[f"{metric}_baseline"])
            rows.append(row)
    delta = pd.DataFrame(rows)
    if delta.empty:
        return delta
    agg = {
        "n_pairs": ("repeat_id", "nunique"),
    }
    for c in [c for c in delta.columns if c.startswith("delta_")]:
        agg[c + "_mean"] = (c, "mean")
        agg[c + "_n_positive"] = (c, lambda x: int((x > 0).sum()))
        agg[c + "_n_negative"] = (c, lambda x: int((x < 0).sum()))
    return delta.groupby(["challenger_protocol", "baseline_protocol", "budget", "fraction"], sort=True).agg(**agg).reset_index()


def output_hashes(out_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append({"file_name": p.name, "path": str(p), "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--feature_csv", default=str(DEFAULT_FEATURE_REL))
    ap.add_argument("--split_csv", default=str(DEFAULT_SPLIT_REL))
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT_REL))
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full"])
    ap.add_argument("--fraction", type=float, default=0.4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed_base", type=int, default=20260517)
    ap.add_argument("--protocols", default=DEFAULT_PROTOCOLS)
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--num_leaves", type=int, default=31)
    ap.add_argument("--max_depth", type=int, default=-1)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--n_jobs", type=int, default=14)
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

    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]

    signal_common, signal_source = import_signal_contract(root)
    eval_common, eval_source = import_filelevel_eval(root)
    CBIConfig, run_all_formal_selectors, cbi_source = import_cbi_selectors(root)
    bsm_common, bsm_source = import_bsm(root)
    LGBMClassifier = import_lightgbm()

    feat, feature_cols, feature_validation = load_formal_feature_table(feature_csv, split_csv, signal_common)
    file_meta = build_file_meta(feat)
    train_files = file_meta[file_meta["effective_split"].astype(str) == "train_pool"].copy()
    val_files = file_meta[file_meta["effective_split"].astype(str) == "val"].copy()
    test_files = file_meta[file_meta["effective_split"].astype(str) == "test"].copy()

    budget = int(round(float(args.fraction) * len(train_files)))
    if budget <= 0 or budget > len(train_files):
        raise RuntimeError(f"Invalid budget={budget}, train_files={len(train_files)}")

    labels = sorted(feat["label_8class"].astype(str).unique())
    label_to_id, id_to_label = label_maps(labels)
    feat["label_id"] = feat["label_8class"].astype(str).map(label_to_id).astype(int)

    cbi_config = CBIConfig(
        dataset="MCC5",
        file_col="file_key",
        split_col="effective_split",
        label_col="label_8class",
        concept_cols=("label_8class", "speed_condition", "load_condition"),
        speed_col="speed_condition",
        load_col="load_condition",
        allow_basename_file_col=False,
    )

    metric_frames = []
    file_pred_frames = []
    wrong_frames = []
    selected_rows = []
    training_audit_rows = []
    bsm_file_frames = []
    bsm_support_rows = []
    bsm_label_frames = []
    bsm_concept_frames = []

    t0 = time.time()

    for repeat_id in range(int(args.repeats)):
        seed = int(args.seed_base) + repeat_id
        random.seed(seed)
        np.random.seed(seed)

        selector_results = run_all_formal_selectors(
            candidate_pool=train_files,
            budget=budget,
            config=cbi_config,
            seed=seed,
            u_source="train_pool",
            alpha=DENSITY_ALPHA_MAIN,
        )

        missing = [p for p in protocols if p not in selector_results]
        if missing:
            raise RuntimeError(f"Missing protocols={missing}; available={list(selector_results.keys())}")

        for protocol in protocols:
            sel = selector_results[protocol].selected.copy()
            selected_files = sorted(set(sel["file_key"].astype(str)))
            if len(selected_files) != budget:
                raise RuntimeError(f"{protocol} selected {len(selected_files)} files, expected budget={budget}")

            for _, r in sel.iterrows():
                rr = r.to_dict()
                rr.update({
                    "protocol": protocol,
                    "repeat_id": int(repeat_id),
                    "seed": int(seed),
                    "budget": int(budget),
                    "fraction": float(args.fraction),
                    "rung": "R3_random_smallfile" if protocol == "random_budget" else ("R4_cbi_preview" if protocol == "cbi_lucf_v1" else "R3_control_baseline"),
                    "selector_source": cbi_source,
                })
                selected_rows.append(rr)

            context = {
                "protocol": protocol,
                "repeat_id": int(repeat_id),
                "seed": int(seed),
                "budget": int(budget),
                "fraction": float(args.fraction),
                "rung": "R3_random_smallfile" if protocol == "random_budget" else ("R4_cbi_preview" if protocol == "cbi_lucf_v1" else "R3_control_baseline"),
                "classifier": "LightGBM",
            }

            training_audit_rows.append(selected_training_audit(feat, selected_files, {**context, "selector_source": cbi_source}))

            train_df = feat[(feat["effective_split"].astype(str) == "train_pool") & (feat["file_key"].astype(str).isin(selected_files))].copy()
            if train_df["file_key"].nunique() != budget:
                raise RuntimeError(f"Training file mismatch: {protocol} repeat={repeat_id}")

            model = make_model(LGBMClassifier, seed, len(labels), args)
            model.fit(train_df[feature_cols].to_numpy(dtype=float), train_df["label_id"].to_numpy(dtype=int))

            val_df = feat[feat["effective_split"].astype(str) == "val"].copy()
            bank = predict_bank_rows(
                model,
                val_df[feature_cols].to_numpy(dtype=float),
                val_df,
                id_to_label,
                {**context, "eval_unit": "file"},
            )

            metrics, file_preds, wrong, eval_manifest = public_filelevel_eval(eval_common, bank, labels)
            if metrics.empty:
                raise RuntimeError(f"Public file-level eval returned empty metrics for {protocol} repeat={repeat_id}")
            metrics["public_filelevel_eval_source"] = eval_source
            metrics["selector_source"] = cbi_source
            metrics["n_test_rows_used"] = 0
            metric_frames.append(metrics)

            if not file_preds.empty:
                file_preds["public_filelevel_eval_source"] = eval_source
                file_preds["selector_source"] = cbi_source
                file_preds["n_test_rows_used"] = 0
                file_pred_frames.append(file_preds)
            if not wrong.empty:
                wrong["public_filelevel_eval_source"] = eval_source
                wrong["selector_source"] = cbi_source
                wrong["n_test_rows_used"] = 0
                wrong_frames.append(wrong)

            selected_meta = train_files[train_files["file_key"].astype(str).isin(selected_files)].copy()
            pred_for_bsm = file_predictions_for_bsm(file_preds, protocol, repeat_id, seed)
            bsm_file, bsm_support, bsm_label, bsm_concept, bsm_summary = run_bsm_audit(
                bsm_common=bsm_common,
                selected_meta=selected_meta,
                target_meta=val_files,
                pred_file=pred_for_bsm,
                context={**context, "bsm_source": bsm_source},
            )
            bsm_file_frames.append(bsm_file)
            bsm_support_rows.append(bsm_summary)
            bsm_label_frames.append(bsm_label)
            bsm_concept_frames.append(bsm_concept)

            print(
                f"[PASS] repeat={repeat_id:03d} protocol={protocol} "
                f"train_files={budget} metrics_rows={len(metrics)} "
                f"bsm0={bsm_summary.get('bsm0_rate', np.nan)} "
                f"lowcov_le1={bsm_summary.get('lowcov_le1_rate', np.nan)}",
                flush=True,
            )

    selected_df = pd.DataFrame(selected_rows)
    training_audit = pd.DataFrame(training_audit_rows)
    metrics_df = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    file_preds_df = pd.concat(file_pred_frames, ignore_index=True) if file_pred_frames else pd.DataFrame()
    wrong_df = pd.concat(wrong_frames, ignore_index=True) if wrong_frames else pd.DataFrame()
    bsm_file_df = pd.concat(bsm_file_frames, ignore_index=True) if bsm_file_frames else pd.DataFrame()
    bsm_support_df = pd.DataFrame(bsm_support_rows)
    bsm_label_df = pd.concat(bsm_label_frames, ignore_index=True) if bsm_label_frames else pd.DataFrame()
    bsm_concept_df = pd.concat(bsm_concept_frames, ignore_index=True) if bsm_concept_frames else pd.DataFrame()

    summary_df = metric_summary(metrics_df, bsm_support_df)
    delta_df = paired_delta_summary(metrics_df, challenger="cbi_lucf_v1")

    claim_rows = []
    def add_claim(claim: str, status: str, detail: str) -> None:
        claim_rows.append({"claim": claim, "status": status, "detail": detail})

    expected_runs = int(args.repeats) * len(protocols)
    actual_runs = int(metrics_df.groupby(["protocol", "repeat_id"]).ngroups) if not metrics_df.empty else 0
    add_claim("public_signal_feature_contract_used", "PASS", f"source={signal_source}; validation={feature_validation.get('status')}; n_features=63")
    add_claim("public_cbi_selectors_used", "PASS", f"source={cbi_source}; protocols={protocols}; u_source=train_pool")
    add_claim("public_filelevel_eval_used", "PASS" if not metrics_df.empty else "FAIL", f"source={eval_source}; metrics_rows={len(metrics_df)}")
    add_claim("public_bsm_selected_subset_used", "PASS" if not bsm_support_df.empty else "FAIL", f"source={bsm_source}; reference_meta=selected_files; target_meta=val_files")
    add_claim("run_count_complete", "PASS" if actual_runs == expected_runs else "FAIL", f"actual protocol-repeat groups={actual_runs}; expected={expected_runs}")
    bad_train = training_audit[training_audit["selected_equals_training_files"] != True]
    add_claim("selected_files_equal_training_files", "PASS" if bad_train.empty else "FAIL", f"bad_rows={len(bad_train)}")
    add_claim("test_not_used_for_training_selection_or_bsm_target", "PASS", f"test_files_excluded={len(test_files)}; test_rows_used=0")
    if "cbi_lucf_v1" in protocols and "random_budget" in protocols and not bsm_support_df.empty:
        cbi = bsm_support_df[bsm_support_df["protocol"].astype(str) == "cbi_lucf_v1"]
        rnd = bsm_support_df[bsm_support_df["protocol"].astype(str) == "random_budget"]
        cbi_bsm0 = float(cbi["bsm0_rate"].mean()) if "bsm0_rate" in cbi.columns and len(cbi) else np.nan
        rnd_bsm0 = float(rnd["bsm0_rate"].mean()) if "bsm0_rate" in rnd.columns and len(rnd) else np.nan
        add_claim("R4_cbi_reduces_bsm0_vs_R3_random", "PASS" if np.isfinite(cbi_bsm0) and np.isfinite(rnd_bsm0) and cbi_bsm0 < rnd_bsm0 else "REVIEW", f"mean_bsm0_cbi={cbi_bsm0}; mean_bsm0_random={rnd_bsm0}")
    add_claim("protocol_ladder_01C_ready_for_lock", "PASS" if not any(r["status"] == "FAIL" for r in claim_rows) else "FAIL", "If PASS, proceed to 01D protocol-ladder writing/evidence lock.")

    claim_gate = pd.DataFrame(claim_rows)
    status = "PASS" if not (claim_gate["status"].astype(str) == "FAIL").any() else "FAIL"

    selected_df.to_csv(out_dir / "01_selected_files_by_run.csv", index=False, encoding="utf-8-sig")
    training_audit.to_csv(out_dir / "02_selected_training_files_audit.csv", index=False, encoding="utf-8-sig")
    metrics_df.to_csv(out_dir / "03_filelevel_metrics_by_run.csv", index=False, encoding="utf-8-sig")
    file_preds_df.to_csv(out_dir / "04_file_predictions.csv", index=False, encoding="utf-8-sig")
    wrong_df.to_csv(out_dir / "05_wrong_files.csv", index=False, encoding="utf-8-sig")
    bsm_support_df.to_csv(out_dir / "06_bsm_support_summary_by_run.csv", index=False, encoding="utf-8-sig")
    bsm_file_df.to_csv(out_dir / "07_bsm_file_bsm_by_run.csv", index=False, encoding="utf-8-sig")
    bsm_label_df.to_csv(out_dir / "07B_bsm_label_summary_by_run.csv", index=False, encoding="utf-8-sig")
    bsm_concept_df.to_csv(out_dir / "07C_bsm_concept_summary_by_run.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / "08_protocol_ladder_r3_r4_summary.csv", index=False, encoding="utf-8-sig")
    delta_df.to_csv(out_dir / "09_r3_r4_paired_delta_summary.csv", index=False, encoding="utf-8-sig")
    claim_gate.to_csv(out_dir / "10_protocol_ladder_01C_claim_gate.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "status": status,
        "step": "V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "MCC5",
        "run_namespace": "kcte_rra_v7",
        "mode": args.mode,
        "fraction": float(args.fraction),
        "budget": int(budget),
        "repeats": int(args.repeats),
        "protocols": protocols,
        "seed_base": int(args.seed_base),
        "feature_csv": str(feature_csv),
        "split_csv": str(split_csv),
        "out_dir": str(out_dir),
        "signal_feature_contract_source": signal_source,
        "cbi_selector_source": cbi_source,
        "filelevel_eval_source": eval_source,
        "bsm_source": bsm_source,
        "model": "LightGBM",
        "n_features": int(len(feature_cols)),
        "n_train_pool_files": int(len(train_files)),
        "n_val_files": int(len(val_files)),
        "n_test_files_excluded": int(len(test_files)),
        "n_test_rows_used_for_training_selection_bsm_target": 0,
        "bsm_reference_role": "selected_training_subset",
        "bsm_target": "val_files",
        "paper_final_data": False,
        "elapsed_sec": float(time.time() - t0),
        "outputs": {
            "selected_files": str(out_dir / "01_selected_files_by_run.csv"),
            "training_audit": str(out_dir / "02_selected_training_files_audit.csv"),
            "metrics_by_run": str(out_dir / "03_filelevel_metrics_by_run.csv"),
            "file_predictions": str(out_dir / "04_file_predictions.csv"),
            "wrong_files": str(out_dir / "05_wrong_files.csv"),
            "bsm_support_summary": str(out_dir / "06_bsm_support_summary_by_run.csv"),
            "bsm_file_bsm": str(out_dir / "07_bsm_file_bsm_by_run.csv"),
            "summary": str(out_dir / "08_protocol_ladder_r3_r4_summary.csv"),
            "paired_delta": str(out_dir / "09_r3_r4_paired_delta_summary.csv"),
            "claim_gate": str(out_dir / "10_protocol_ladder_01C_claim_gate.csv"),
        },
        "next_step_if_pass": "Run V7_01D protocol ladder writing/evidence lock.",
    }
    write_json(out_dir / "run_manifest.json", manifest)

    (out_dir / "README.md").write_text(f"""# V7_01C Protocol Ladder R3/R4

```text
status={status}
mode={args.mode}
fraction={args.fraction}
budget={budget}
repeats={args.repeats}
protocols={','.join(protocols)}
model=LightGBM
test_used=0
```

## Interpretation

R3 is random small-file strict file-level evaluation.
R4 is CBI-LUCF same-budget strict file-level preview.
Label-uniform is included as a controlled baseline when requested.

BSM is computed with `selected_files` as `reference_meta`, not the full train_pool.

## Next step

If PASS, run V7_01D to lock the Protocol ladder evidence and writing boundaries.
""", encoding="utf-8")

    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi")
    print(f"mode={args.mode}")
    print(f"fraction={args.fraction}")
    print(f"budget={budget}")
    print(f"repeats={args.repeats}")
    print(f"protocols={protocols}")
    print(f"out_dir={out_dir}")
    print(f"claim_gate={out_dir / '10_protocol_ladder_01C_claim_gate.csv'}")
    print(f"summary={out_dir / '08_protocol_ladder_r3_r4_summary.csv'}")
    print(f"run_manifest={out_dir / 'run_manifest.json'}")
    if not summary_df.empty:
        print("summary_preview=")
        print(summary_df.to_string(index=False))
    if status == "PASS":
        print("next=V7_01D_protocol_ladder_writing_lock")
        return 0
    print("next=inspect 10_protocol_ladder_01C_claim_gate.csv")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
