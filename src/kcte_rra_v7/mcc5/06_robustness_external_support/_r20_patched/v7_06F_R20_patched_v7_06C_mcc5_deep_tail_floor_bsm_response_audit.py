#!/usr/bin/env python
# -*- coding: utf-8 -*-
# AUTO-GENERATED R20 PATCHED COPY from v7_06C_mcc5_deep_tail_floor_bsm_response_audit.py
# Generated at 2026-05-20 21:52:56
# Original scripts are not edited.

# -*- coding: utf-8 -*-
"""
V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit.py

No-retrain deep stress anatomy pack for MCC5 V7_06A/06B outputs.

Purpose:
- Turn raw-signal CNN stress-test outputs into concrete Discussion evidence.
- Audit label-level zero-recall floors, concept-level BSM response, BSM-family response ranking,
  and architecture x coverage interaction.
- This script does NOT train models, does NOT tune CBI, and does NOT use test data.

Expected source_dir contains V7_06A outputs:
  04_file_meta_used.csv
  05_selected_files_by_protocol_seed.csv
  06_bsm_by_protocol_seed.csv
  08_filelevel_metrics_by_run.csv
  10_file_predictions_by_run.csv
  13_deep_bsm_reliability_summary.csv
  16_deep_claim_gate.csv

Recommended command:
python src\kcte_rra_v7\MCC5\06_robustness_external_support\v7_06C_mcc5_deep_tail_floor_bsm_response_audit.py ^
  --root . ^
  --source_dir outputs\kcte_rra_v7\MCC5\06_robustness_external_support\main\results\V7_06A_mcc5_rawsignal_cnn_stress_test_FULL_F40_R20_E8_BOTH ^
  --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        xf = float(x)
        if math.isnan(xf):
            return None
        return xf
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=jdefault), encoding="utf-8")


def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    try:
        if path.stat().st_size == 0:
            if required:
                raise pd.errors.EmptyDataError(f"Required CSV is empty: {path}")
            return pd.DataFrame()
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        if required:
            raise
        return pd.DataFrame()


def sha256_file(path: Path, max_size: int = 2 * 1024 * 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_path(root: Path, p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def find_source_file(source_dir: Path, candidates: Sequence[str], required: bool = True) -> Path | None:
    for name in candidates:
        p = source_dir / name
        if p.exists():
            return p
    if required:
        raise FileNotFoundError(f"Missing any of {candidates} under {source_dir}")
    return None


def safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    if "file_key" not in out.columns:
        for c in ["file_name", "relative_path", "record_id"]:
            if c in out.columns:
                out["file_key"] = out[c].astype(str)
                break
    if "true_label" not in out.columns:
        for c in ["label_8class", "y_true", "target", "label_true"]:
            if c in out.columns:
                out["true_label"] = out[c].astype(str)
                break
    if "pred_label" not in out.columns:
        for c in ["y_pred", "prediction", "predicted_label", "label_pred"]:
            if c in out.columns:
                out["pred_label"] = out[c].astype(str)
                break
    missing = [c for c in ["architecture", "protocol", "repeat_id", "file_key", "true_label", "pred_label"] if c not in out.columns]
    if missing:
        raise RuntimeError(f"prediction file missing columns after normalization: {missing}; columns={list(out.columns)}")
    out["file_key"] = out["file_key"].astype(str)
    out["true_label"] = out["true_label"].astype(str)
    out["pred_label"] = out["pred_label"].astype(str)
    out["is_correct"] = (out["true_label"] == out["pred_label"]).astype(int) if "is_correct" not in out.columns else safe_num(out["is_correct"]).fillna(0).astype(int)
    out["repeat_id"] = safe_num(out["repeat_id"]).astype(int)
    return out


def normalize_file_meta(file_meta: pd.DataFrame) -> pd.DataFrame:
    out = file_meta.copy()
    if "file_key" not in out.columns:
        for c in ["file_name", "relative_path", "record_id"]:
            if c in out.columns:
                out["file_key"] = out[c].astype(str)
                break
    if "label_8class" not in out.columns:
        for c in ["label", "true_label", "fault_label"]:
            if c in out.columns:
                out["label_8class"] = out[c].astype(str)
                break
    if "effective_split" not in out.columns:
        for c in ["split", "fixed_split", "role"]:
            if c in out.columns:
                out["effective_split"] = out[c].astype(str)
                break
    missing = [c for c in ["file_key", "label_8class", "speed_condition", "load_condition"] if c not in out.columns]
    if missing:
        raise RuntimeError(f"file_meta missing columns: {missing}; columns={list(out.columns)}")
    for c in ["file_key", "label_8class", "speed_condition", "load_condition"]:
        out[c] = out[c].astype(str)
    if "effective_split" in out.columns:
        out["effective_split"] = out["effective_split"].astype(str)
    return out.drop_duplicates("file_key").reset_index(drop=True)


def add_concept_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not {"label_8class", "speed_condition", "load_condition"}.issubset(out.columns):
        return out
    out["concept_key"] = out["label_8class"].astype(str) + "||" + out["speed_condition"].astype(str) + "||" + out["load_condition"].astype(str)
    return out


def load_inputs(source_dir: Path) -> Dict[str, Any]:
    paths = {
        "file_meta": find_source_file(source_dir, ["04_file_meta_used.csv"]),
        "selected": find_source_file(source_dir, ["05_selected_files_by_protocol_seed.csv"]),
        "bsm": find_source_file(source_dir, ["06_bsm_by_protocol_seed.csv"]),
        "metrics": find_source_file(source_dir, ["08_filelevel_metrics_by_run.csv"]),
        "pred": find_source_file(source_dir, ["10_file_predictions_by_run.csv", "10_file_prediction_bank.csv", "07_file_prediction_bank.csv"]),
        "summary": find_source_file(source_dir, ["13_deep_bsm_reliability_summary.csv"]),
        "claim_gate": find_source_file(source_dir, ["16_deep_claim_gate.csv"]),
    }
    data = {k: read_csv(v) for k, v in paths.items() if v is not None}
    data["paths"] = paths
    data["file_meta"] = add_concept_cols(normalize_file_meta(data["file_meta"]))
    data["pred"] = normalize_predictions(data["pred"])
    return data


def attach_meta_to_predictions(pred: pd.DataFrame, file_meta: pd.DataFrame) -> pd.DataFrame:
    """Attach speed/load metadata to file-level predictions.

    V7_06A file predictions already carry speed_condition/load_condition.
    The first 06C version merged file_meta unconditionally, which caused pandas to
    create speed_condition_x/speed_condition_y and then falsely reported all rows
    as missing. This function now preserves prediction-side metadata first, and
    only uses file_meta as a fallback.
    """
    out = pred.copy()

    # Preserve metadata already emitted by 06A predictions.
    if {"speed_condition", "load_condition"}.issubset(out.columns):
        if "label_8class" not in out.columns:
            out["label_8class"] = out["true_label"].astype(str)
        out["speed_condition"] = out["speed_condition"].astype(str)
        out["load_condition"] = out["load_condition"].astype(str)
        out["label_8class"] = out["label_8class"].astype(str)
        return add_concept_cols(out)

    # Otherwise merge only missing metadata columns from file_meta.
    meta = file_meta.copy()
    meta_cols = [c for c in ["file_key", "effective_split", "label_8class", "speed_condition", "load_condition", "concept_key"] if c in meta.columns]
    out = out.merge(meta[meta_cols], on="file_key", how="left", validate="many_to_one", suffixes=("", "_meta"))

    # If the merge produced fallback columns, fill canonical columns.
    for c in ["effective_split", "label_8class", "speed_condition", "load_condition", "concept_key"]:
        cm = f"{c}_meta"
        if c not in out.columns and cm in out.columns:
            out[c] = out[cm]
        elif c in out.columns and cm in out.columns:
            out[c] = out[c].where(out[c].notna(), out[cm])

    if "label_8class" not in out.columns:
        out["label_8class"] = out["true_label"].astype(str)

    missing_meta = out[["speed_condition", "load_condition"]].isna().any(axis=1).sum() if {"speed_condition", "load_condition"}.issubset(out.columns) else len(out)
    if int(missing_meta):
        sample = out.loc[out[["speed_condition", "load_condition"]].isna().any(axis=1), "file_key"].astype(str).head(10).tolist() if {"speed_condition", "load_condition"}.issubset(out.columns) else []
        raise RuntimeError(f"{missing_meta} prediction rows could not be matched to speed/load metadata. sample_file_key={sample}")
    out = add_concept_cols(out)
    return out


def selected_support_map(selected: pd.DataFrame, file_meta: pd.DataFrame) -> pd.DataFrame:
    sel = selected.copy()
    sel["file_key"] = sel["file_key"].astype(str)
    sel["repeat_id"] = safe_num(sel["repeat_id"]).astype(int)
    meta_cols = ["file_key", "label_8class", "speed_condition", "load_condition", "concept_key"]
    meta = add_concept_cols(file_meta)[meta_cols].drop_duplicates("file_key")
    sel = sel.merge(meta, on="file_key", how="left", validate="many_to_one")
    if sel[["label_8class", "speed_condition", "load_condition"]].isna().any(axis=1).any():
        bad = int(sel[["label_8class", "speed_condition", "load_condition"]].isna().any(axis=1).sum())
        raise RuntimeError(f"selected file metadata missing for {bad} rows")
    support = (
        sel.groupby(["protocol", "repeat_id", "label_8class", "speed_condition", "load_condition", "concept_key"], sort=True)
        .size()
        .reset_index(name="selected_support_count")
    )
    label_support = (
        sel.groupby(["protocol", "repeat_id", "label_8class"], sort=True)
        .size()
        .reset_index(name="selected_label_support_count")
    )
    return support, label_support


def label_zero_recall_map(pred: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = sorted(set(pred["true_label"].astype(str)) | set(pred["pred_label"].astype(str)))
    rows: List[Dict[str, Any]] = []
    confusion_rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    for (arch, protocol, repeat_id), g in pred.groupby(["architecture", "protocol", "repeat_id"], sort=True):
        zero_labels = []
        pred_dist = g["pred_label"].value_counts().to_dict()
        for lab in labels:
            sub = g[g["true_label"] == lab]
            if sub.empty:
                continue
            n_true = int(len(sub))
            n_correct = int((sub["pred_label"] == lab).sum())
            recall = float(n_correct / n_true) if n_true else np.nan
            zero = int(n_true > 0 and n_correct == 0)
            if zero:
                zero_labels.append(lab)
            pred_counts = sub["pred_label"].value_counts()
            dominant_pred = str(pred_counts.index[0]) if len(pred_counts) else ""
            dominant_pred_count = int(pred_counts.iloc[0]) if len(pred_counts) else 0
            rows.append({
                "architecture": arch,
                "protocol": protocol,
                "repeat_id": int(repeat_id),
                "label": lab,
                "n_true_files": n_true,
                "n_correct_files": n_correct,
                "recall": recall,
                "zero_recall": zero,
                "dominant_pred_label": dominant_pred,
                "dominant_pred_count": dominant_pred_count,
                "dominant_pred_share": float(dominant_pred_count / max(n_true, 1)),
            })
            for pred_lab, cnt in pred_counts.items():
                confusion_rows.append({
                    "architecture": arch,
                    "protocol": protocol,
                    "repeat_id": int(repeat_id),
                    "true_label": lab,
                    "pred_label": str(pred_lab),
                    "n_files": int(cnt),
                    "share_within_true": float(cnt / max(n_true, 1)),
                })
        run_rows.append({
            "architecture": arch,
            "protocol": protocol,
            "repeat_id": int(repeat_id),
            "n_eval_files": int(len(g)),
            "n_true_classes": int(g["true_label"].nunique()),
            "n_pred_classes": int(g["pred_label"].nunique()),
            "zero_recall_labels": ",".join(sorted(zero_labels)),
            "n_zero_recall_classes": int(len(zero_labels)),
            "pred_distribution": "; ".join([f"{k}:{v}" for k, v in pred_dist.items()]),
        })
    per_run = pd.DataFrame(rows)
    conf = pd.DataFrame(confusion_rows)
    run_summary = pd.DataFrame(run_rows)
    agg = (
        per_run.groupby(["architecture", "protocol", "label"], sort=True)
        .agg(
            n_runs=("repeat_id", "nunique"),
            zero_recall_runs=("zero_recall", "sum"),
            zero_recall_rate=("zero_recall", "mean"),
            mean_recall=("recall", "mean"),
            std_recall=("recall", "std"),
            mean_n_true_files=("n_true_files", "mean"),
        )
        .reset_index()
    )
    # Dominant confusion across runs for each label/protocol/architecture.
    if not conf.empty:
        conf_agg = conf.groupby(["architecture", "protocol", "true_label", "pred_label"], sort=True)["n_files"].sum().reset_index()
        conf_agg = conf_agg.sort_values(["architecture", "protocol", "true_label", "n_files"], ascending=[True, True, True, False])
        top_conf = conf_agg.groupby(["architecture", "protocol", "true_label"], sort=False).head(1).rename(columns={"true_label": "label", "pred_label": "dominant_confusion_label", "n_files": "dominant_confusion_count"})
        agg = agg.merge(top_conf[["architecture", "protocol", "label", "dominant_confusion_label", "dominant_confusion_count"]], on=["architecture", "protocol", "label"], how="left")
    return agg, per_run, run_summary


def concept_bsm_response_map(pred_meta: pd.DataFrame, support: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    key_cols = ["protocol", "repeat_id", "label_8class", "speed_condition", "load_condition", "concept_key"]
    out = pred_meta.copy()
    out["repeat_id"] = safe_num(out["repeat_id"]).astype(int)
    out = out.merge(support[key_cols + ["selected_support_count"]], on=key_cols, how="left")
    out["selected_support_count"] = safe_num(out["selected_support_count"]).fillna(0).astype(int)
    out["concept_bsm0"] = (out["selected_support_count"] == 0).astype(int)
    out["concept_lowcov_le1"] = (out["selected_support_count"] <= 1).astype(int)
    out["concept_support_ge3"] = (out["selected_support_count"] >= 3).astype(int)
    out["concept_density_alpha1"] = np.exp(-out["selected_support_count"].astype(float))

    concept = (
        out.groupby(["architecture", "protocol", "repeat_id", "label_8class", "speed_condition", "load_condition", "concept_key"], sort=True)
        .agg(
            n_eval_files=("file_key", "nunique"),
            correct_rate=("is_correct", "mean"),
            wrong_rate=("is_correct", lambda x: 1.0 - float(np.mean(x))),
            selected_support_count=("selected_support_count", "first"),
            concept_bsm0=("concept_bsm0", "first"),
            concept_lowcov_le1=("concept_lowcov_le1", "first"),
            concept_support_ge3=("concept_support_ge3", "first"),
            concept_density_alpha1=("concept_density_alpha1", "first"),
        )
        .reset_index()
    )

    # Paired CBI deltas relative to random and LU at concept level.
    delta_rows = []
    bases = ["random_budget", "label_uniform_random"]
    cbi = concept[concept["protocol"] == "cbi_lucf_v1"].copy()
    for base in bases:
        b = concept[concept["protocol"] == base].copy()
        merge_cols = ["architecture", "repeat_id", "label_8class", "speed_condition", "load_condition", "concept_key"]
        m = cbi.merge(b, on=merge_cols, suffixes=("_cbi", "_baseline"), how="inner")
        for _, r in m.iterrows():
            delta_rows.append({
                "architecture": r["architecture"],
                "baseline_protocol": base,
                "challenger_protocol": "cbi_lucf_v1",
                "repeat_id": int(r["repeat_id"]),
                "label_8class": r["label_8class"],
                "speed_condition": r["speed_condition"],
                "load_condition": r["load_condition"],
                "concept_key": r["concept_key"],
                "delta_correct_rate": float(r["correct_rate_cbi"] - r["correct_rate_baseline"]),
                "delta_wrong_rate": float(r["wrong_rate_cbi"] - r["wrong_rate_baseline"]),
                "support_cbi": int(r["selected_support_count_cbi"]),
                "support_baseline": int(r["selected_support_count_baseline"]),
                "delta_support": int(r["selected_support_count_cbi"] - r["selected_support_count_baseline"]),
                "bsm0_cbi": int(r["concept_bsm0_cbi"]),
                "bsm0_baseline": int(r["concept_bsm0_baseline"]),
            })
    delta = pd.DataFrame(delta_rows)
    if not delta.empty:
        delta["repair_type"] = np.select(
            [
                (delta["bsm0_baseline"] == 1) & (delta["bsm0_cbi"] == 0),
                (delta["support_baseline"] <= 1) & (delta["support_cbi"] > delta["support_baseline"]),
                (delta["support_cbi"] < delta["support_baseline"]),
            ],
            ["blind_to_covered", "thin_thickened", "support_thinned"],
            default="other",
        )
        delta_summary = (
            delta.groupby(["architecture", "baseline_protocol", "repair_type"], sort=True)
            .agg(
                n_concept_run_pairs=("concept_key", "count"),
                mean_delta_correct_rate=("delta_correct_rate", "mean"),
                median_delta_correct_rate=("delta_correct_rate", "median"),
                positive_delta_rate=("delta_correct_rate", lambda x: float((pd.to_numeric(x, errors="coerce") > 0).mean())),
                mean_delta_support=("delta_support", "mean"),
            )
            .reset_index()
        )
    else:
        delta_summary = pd.DataFrame()
    return concept, delta, delta_summary


def bsm_family_response_rank(metrics: pd.DataFrame, bsm: pd.DataFrame, zero_run: pd.DataFrame) -> pd.DataFrame:
    met = metrics.copy()
    met["repeat_id"] = safe_num(met["repeat_id"]).astype(int)
    b = bsm.copy()
    b["repeat_id"] = safe_num(b["repeat_id"]).astype(int)
    z = zero_run[["architecture", "protocol", "repeat_id", "n_zero_recall_classes"]].copy() if not zero_run.empty else pd.DataFrame()
    df = met.merge(b, on=["protocol", "repeat_id", "seed", "fraction", "budget"], how="left", suffixes=("", "_bsm"))
    if not z.empty:
        df = df.merge(z, on=["architecture", "protocol", "repeat_id"], how="left")
    else:
        df["n_zero_recall_classes"] = np.nan

    bsm_cols = [
        "bsm0_rate",
        "support0_rate",
        "support1_rate",
        "support_ge3_rate",
        "lowcov_le1_rate",
        "lowcov_le2_rate",
        "same_concept_support_mean",
        "density_bsm_alpha_1p0_mean",
        "metadata_support_saturation_t3_mean",
        "metadata_support_gap_to_t3_mean",
    ]
    y_cols = ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "file_min_recall", "n_wrong_files", "n_zero_recall_classes"]
    rows = []
    groups = [("ALL", df)] + [(str(a), g) for a, g in df.groupby("architecture", sort=True)]
    for arch, g in groups:
        for x in bsm_cols:
            if x not in g.columns:
                continue
            for y in y_cols:
                if y not in g.columns:
                    continue
                sub = g[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(sub) < 4 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
                    rho = np.nan
                else:
                    rho = float(sub[x].corr(sub[y], method="spearman"))
                rows.append({
                    "architecture_scope": arch,
                    "bsm_metric": x,
                    "response_metric": y,
                    "n": int(len(sub)),
                    "spearman_rho": rho,
                    "abs_spearman_rho": abs(rho) if not pd.isna(rho) else np.nan,
                    "expected_good_direction": "negative" if y not in {"n_wrong_files", "n_zero_recall_classes"} and x in {"bsm0_rate", "support0_rate", "lowcov_le1_rate", "lowcov_le2_rate", "density_bsm_alpha_1p0_mean", "metadata_support_gap_to_t3_mean"} else "contextual",
                })
    rank = pd.DataFrame(rows)
    if not rank.empty:
        rank = rank.sort_values(["architecture_scope", "response_metric", "abs_spearman_rho"], ascending=[True, True, False])
    return rank


def architecture_tail_interaction(metrics: pd.DataFrame, zero_run: pd.DataFrame) -> pd.DataFrame:
    m = metrics.copy()
    m["repeat_id"] = safe_num(m["repeat_id"]).astype(int)
    if not zero_run.empty:
        z = zero_run[["architecture", "protocol", "repeat_id", "n_zero_recall_classes"]].copy()
        m = m.merge(z, on=["architecture", "protocol", "repeat_id"], how="left")
    rows = []
    for protocol, g in m.groupby("protocol", sort=True):
        cnn = g[g["architecture"] == "tiny_cnn"].copy()
        res = g[g["architecture"] == "tiny_resnet"].copy()
        if cnn.empty or res.empty:
            continue
        p = res.merge(cnn, on=["protocol", "repeat_id", "fraction", "budget"], suffixes=("_resnet", "_cnn"))
        row: Dict[str, Any] = {"protocol": protocol, "n_pairs": int(len(p))}
        for col in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "file_min_recall"]:
            if f"{col}_resnet" in p.columns and f"{col}_cnn" in p.columns:
                d = safe_num(p[f"{col}_resnet"]) - safe_num(p[f"{col}_cnn"])
                row[f"resnet_minus_cnn__{col}_mean"] = float(d.mean())
                row[f"resnet_minus_cnn__{col}_positive_rate"] = float((d > 0).mean())
        if "n_wrong_files_resnet" in p.columns and "n_wrong_files_cnn" in p.columns:
            d = safe_num(p["n_wrong_files_resnet"]) - safe_num(p["n_wrong_files_cnn"])
            row["resnet_minus_cnn__n_wrong_files_mean"] = float(d.mean())
            row["resnet_better_wrong_files_rate"] = float((d < 0).mean())
        if "n_zero_recall_classes_resnet" in p.columns and "n_zero_recall_classes_cnn" in p.columns:
            d = safe_num(p["n_zero_recall_classes_resnet"]) - safe_num(p["n_zero_recall_classes_cnn"])
            row["resnet_minus_cnn__n_zero_recall_classes_mean"] = float(d.mean())
            row["resnet_reduces_zero_recall_rate"] = float((d < 0).mean())
            row["resnet_fixes_zero_recall_when_cnn_has_it_rate"] = float(((safe_num(p["n_zero_recall_classes_cnn"]) > 0) & (safe_num(p["n_zero_recall_classes_resnet"]) == 0)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def deep_stress_response_map(label_map: pd.DataFrame, concept_map: pd.DataFrame, bsm_summary: pd.DataFrame) -> pd.DataFrame:
    # Compact map for paper/discussion: label x architecture x protocol tail-floor + reliability + coverage context.
    rows = []
    if concept_map.empty:
        return pd.DataFrame()
    concept_label_support = (
        concept_map.groupby(["architecture", "protocol", "label_8class"], sort=True)
        .agg(
            mean_selected_support=("selected_support_count", "mean"),
            min_selected_support=("selected_support_count", "min"),
            concept_bsm0_rate=("concept_bsm0", "mean"),
            concept_lowcov_le1_rate=("concept_lowcov_le1", "mean"),
            concept_density_alpha1_mean=("concept_density_alpha1", "mean"),
            mean_correct_rate=("correct_rate", "mean"),
            mean_wrong_rate=("wrong_rate", "mean"),
        )
        .reset_index()
        .rename(columns={"label_8class": "label"})
    )
    out = label_map.merge(concept_label_support, on=["architecture", "protocol", "label"], how="left")
    def classify(r: pd.Series) -> str:
        if pd.notna(r.get("zero_recall_rate")) and float(r.get("zero_recall_rate")) >= 0.8:
            if pd.notna(r.get("concept_bsm0_rate")) and float(r.get("concept_bsm0_rate")) > 0:
                return "tail_floor_with_blind_support"
            if pd.notna(r.get("concept_lowcov_le1_rate")) and float(r.get("concept_lowcov_le1_rate")) >= 0.5:
                return "tail_floor_under_thin_support"
            return "tail_floor_despite_metadata_coverage"
        if pd.notna(r.get("zero_recall_rate")) and float(r.get("zero_recall_rate")) > 0:
            return "intermittent_tail_floor"
        return "no_tail_floor_observed"
    out["deep_tail_risk_type"] = out.apply(classify, axis=1)
    return out


def discussion_evidence_anchors(tradeoff: pd.DataFrame, label_map: pd.DataFrame, arch_inter: pd.DataFrame, claim_gate: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    rows.append({
        "anchor_id": "D1",
        "discussion_claim": "CBI eliminates complete blind spots and reduces density-risk under raw-signal neural models.",
        "evidence_source": "03_deep_breadth_density_tradeoff.csv",
        "evidence_value": "delta_bsm0_rate < 0 and delta_density_bsm_alpha_1p0_mean < 0 for CBI vs Random/LU",
        "allowed_strength": "supported",
        "forbidden_extension": "Do not claim CBI fully solves neural reliability or all coverage problems.",
    })
    rows.append({
        "anchor_id": "D2",
        "discussion_claim": "Coverage metrics are not interchangeable: breadth repair can improve average reliability while thickness metrics move adversely.",
        "evidence_source": "03_deep_breadth_density_tradeoff.csv",
        "evidence_value": "delta_lowcov_le1_rate > 0 and delta_support_ge3_rate < 0 while macro-F1/wrong files improve",
        "allowed_strength": "supported as fixed-budget trade-off",
        "forbidden_extension": "Do not claim lowcov≤1 is irrelevant; it is context-dependent under fixed budget.",
    })
    if not label_map.empty:
        worst = label_map.sort_values("zero_recall_rate", ascending=False).head(5)
        rows.append({
            "anchor_id": "D3",
            "discussion_claim": "Average reliability improvement can coexist with persistent zero-recall label floors.",
            "evidence_source": "01_deep_label_zero_recall_map.csv",
            "evidence_value": "; ".join([f"{r.architecture}/{r.protocol}/{r.label}:zero={r.zero_recall_rate:.2f}" for _, r in worst.iterrows()]),
            "allowed_strength": "observed",
            "forbidden_extension": "Do not call this a solved weak-label problem.",
        })
    if not arch_inter.empty:
        rows.append({
            "anchor_id": "D4",
            "discussion_claim": "TinyResNet improves average metrics over TinyCNN but does not automatically remove tail-recall failures.",
            "evidence_source": "05_deep_architecture_tail_interaction.csv",
            "evidence_value": "architecture interaction table",
            "allowed_strength": "supported/partial",
            "forbidden_extension": "Do not rank architectures as a benchmark or SOTA comparison.",
        })
    rows.append({
        "anchor_id": "D5",
        "discussion_claim": "BSM may serve as a future navigation signal for group-robust losses, hard-concept thickening, or deficit-guided physical/generative supervision.",
        "evidence_source": "06C synthesis from BSM response + zero-recall floor",
        "evidence_value": "future implication only",
        "allowed_strength": "outlook",
        "forbidden_extension": "Do not present BSM-guided PINN/GAN/group-DRO as implemented or validated in this paper.",
    })
    return pd.DataFrame(rows)


def claim_boundary_table(tradeoff: pd.DataFrame, label_map: pd.DataFrame, arch_inter: pd.DataFrame, inherited_claim: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hard_fail = False
    if not inherited_claim.empty and "status" in inherited_claim.columns:
        hard_fail = bool((inherited_claim["status"].astype(str) == "FAIL").any())
    rows.append({"claim": "06C_inputs_clean", "status": "PASS" if not hard_fail else "FAIL", "detail": "No inherited 06A hard FAIL"})
    if not tradeoff.empty:
        blind_ok = bool(((tradeoff["delta_bsm0_rate"] < 0) & (tradeoff["delta_density_bsm_alpha_1p0_mean"] < 0)).all())
        rows.append({"claim": "blind_spot_and_density_repair_visible", "status": "PASS" if blind_ok else "PARTIAL", "detail": "CBI vs baselines reduces BSM0 and density-risk"})
        bd = bool(((tradeoff["delta_lowcov_le1_rate"] > 0) & (tradeoff["delta_support_ge3_rate"] < 0)).any())
        rows.append({"claim": "breadth_density_tradeoff_visible", "status": "PASS" if bd else "REVIEW", "detail": "CBI breadth repair coexists with adverse thickness movement"})
        avg_ok = bool(((tradeoff["delta_file_macro_f1_mean"] > 0) & (tradeoff["delta_n_wrong_files_mean"] < 0)).all())
        rows.append({"claim": "average_reliability_improves_under_cbi", "status": "PASS" if avg_ok else "PARTIAL", "detail": "macro-F1 and wrong-file deltas vs baselines"})
    if not label_map.empty:
        tail_visible = bool((label_map["zero_recall_rate"] > 0).any())
        rows.append({"claim": "zero_recall_tail_floor_visible", "status": "OBSERVED" if tail_visible else "NOT_OBSERVED", "detail": "label-level zero-recall map"})
        persistent = bool((label_map["zero_recall_rate"] >= 0.8).any())
        rows.append({"claim": "persistent_tail_floor_labels_identified", "status": "PASS" if persistent else "REVIEW", "detail": "labels with zero_recall_rate >= 0.8"})
    if not arch_inter.empty:
        avg = arch_inter.get("resnet_minus_cnn__file_macro_f1_mean", pd.Series(dtype=float))
        avg_arch = bool((pd.to_numeric(avg, errors="coerce") > 0).any())
        rows.append({"claim": "architecture_capacity_average_gain_visible", "status": "PASS" if avg_arch else "REVIEW", "detail": "ResNet vs CNN average metric comparison"})
        zr = arch_inter.get("resnet_fixes_zero_recall_when_cnn_has_it_rate", pd.Series(dtype=float))
        if not zr.empty:
            not_solved = bool((pd.to_numeric(zr, errors="coerce") < 0.5).any())
        else:
            not_solved = True
        rows.append({"claim": "architecture_does_not_solve_tail_floor", "status": "PASS" if not_solved else "REVIEW", "detail": "ResNet rarely eliminates zero-recall when CNN has it"})
    rows.append({"claim": "paper_position", "status": "PASS", "detail": "Use as deep stress anatomy + Discussion evidence, not a new deep method."})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_dir", required=True)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_dir = resolve_path(root, args.source_dir).resolve()
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    if args.out_dir:
        out_dir = resolve_path(root, args.out_dir).resolve()
    else:
        out_dir = source_dir.parent / "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit"
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_inputs(source_dir)
    file_meta = data["file_meta"]
    pred = attach_meta_to_predictions(data["pred"], file_meta)
    selected = data["selected"]
    support, label_support = selected_support_map(selected, file_meta)

    label_map, label_per_run, zero_run = label_zero_recall_map(pred)
    concept_map, concept_delta, concept_delta_summary = concept_bsm_response_map(pred, support)
    bsm_rank = bsm_family_response_rank(data["metrics"], data["bsm"], zero_run)
    arch_tail = architecture_tail_interaction(data["metrics"], zero_run)
    response_map = deep_stress_response_map(label_map, concept_map, data["summary"])

    # Reuse 06B-like tradeoff if available cannot be assumed; compute from summary minimally.
    # Prefer source 03 from prior 06B if user runs this next to 06B; otherwise build from summary.
    tradeoff = pd.DataFrame()
    # Build tradeoff from summary: CBI minus random and LU per architecture.
    summary = data["summary"].copy()
    if not summary.empty and "architecture" in summary.columns:
        rows = []
        for arch, g in summary.groupby("architecture", sort=True):
            cbi = g[g["protocol"] == "cbi_lucf_v1"]
            if cbi.empty:
                continue
            c = cbi.iloc[0]
            for base in ["random_budget", "label_uniform_random"]:
                b = g[g["protocol"] == base]
                if b.empty:
                    continue
                r = b.iloc[0]
                row = {"architecture": arch, "baseline_protocol": base, "challenger_protocol": "cbi_lucf_v1"}
                for col in [
                    "bsm0_rate", "density_bsm_alpha_1p0_mean", "lowcov_le1_rate", "support_ge3_rate",
                    "same_concept_support_mean", "metadata_support_saturation_t3_mean", "metadata_support_gap_to_t3_mean",
                    "file_acc_mean", "file_macro_f1_mean", "file_balanced_acc_mean", "file_gmean_mean", "file_min_recall_mean", "n_wrong_files_mean",
                ]:
                    if col in summary.columns:
                        row[f"delta_{col}"] = float(pd.to_numeric(pd.Series([c[col]]), errors="coerce").iloc[0] - pd.to_numeric(pd.Series([r[col]]), errors="coerce").iloc[0])
                row["pattern"] = "breadth_repair_with_density_tradeoff" if row.get("delta_bsm0_rate", 0) < 0 and row.get("delta_density_bsm_alpha_1p0_mean", 0) < 0 and row.get("delta_lowcov_le1_rate", 0) > 0 else "review"
                rows.append(row)
        tradeoff = pd.DataFrame(rows)

    anchors = discussion_evidence_anchors(tradeoff, label_map, arch_tail, data["claim_gate"])
    claim_boundary = claim_boundary_table(tradeoff, label_map, arch_tail, data["claim_gate"])

    # Write outputs.
    label_map.to_csv(out_dir / "01_deep_label_zero_recall_map.csv", index=False, encoding="utf-8-sig")
    label_per_run.to_csv(out_dir / "01B_deep_label_recall_by_run.csv", index=False, encoding="utf-8-sig")
    zero_run.to_csv(out_dir / "01C_deep_zero_recall_run_summary.csv", index=False, encoding="utf-8-sig")
    concept_map.to_csv(out_dir / "02_deep_concept_bsm_response_map.csv", index=False, encoding="utf-8-sig")
    concept_delta.to_csv(out_dir / "02B_deep_concept_cbi_delta_map.csv", index=False, encoding="utf-8-sig")
    concept_delta_summary.to_csv(out_dir / "02C_deep_concept_cbi_delta_summary.csv", index=False, encoding="utf-8-sig")
    bsm_rank.to_csv(out_dir / "03_deep_bsm_family_response_rank.csv", index=False, encoding="utf-8-sig")
    arch_tail.to_csv(out_dir / "04_deep_architecture_tail_interaction.csv", index=False, encoding="utf-8-sig")
    response_map.to_csv(out_dir / "05_deep_stress_response_map.csv", index=False, encoding="utf-8-sig")
    tradeoff.to_csv(out_dir / "06_deep_breadth_density_tradeoff_rebuilt.csv", index=False, encoding="utf-8-sig")
    anchors.to_csv(out_dir / "07_deep_discussion_evidence_anchors.csv", index=False, encoding="utf-8-sig")
    claim_boundary.to_csv(out_dir / "08_deep_claim_boundary_table.csv", index=False, encoding="utf-8-sig")

    output_files = sorted([p for p in out_dir.iterdir() if p.is_file()])
    hash_rows = [{"file": p.name, "path": str(p), "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)} for p in output_files]
    pd.DataFrame(hash_rows).to_csv(out_dir / "09_output_hashes.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "status": "PASS",
        "step": "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "n_predictions": int(len(pred)),
        "n_architectures": int(pred["architecture"].nunique()),
        "n_protocols": int(pred["protocol"].nunique()),
        "n_repeats": int(pred["repeat_id"].nunique()),
        "n_label_zero_recall_rows": int(len(label_map)),
        "n_concept_rows": int(len(concept_map)),
        "paper_position": "deep stress anatomy and Discussion evidence only; not a new deep learning method",
        "source_paths": {k: str(v) for k, v in data["paths"].items() if v is not None},
    }
    write_json(out_dir / "10_deep_tail_floor_bsm_response_manifest.json", manifest)

    readme = out_dir / "README.md"
    readme.write_text(
        "# V7_06C MCC5 Deep Tail-floor and BSM-response Audit\n\n"
        "This is a no-retrain analysis pack built from V7_06A raw-signal deep stress outputs.\n\n"
        "## Purpose\n\n"
        "It provides concrete evidence for the Discussion: CBI can repair complete blind spots and improve average deep metrics, "
        "while zero-recall tail floors can persist under small-file raw-signal learning.\n\n"
        "## Key outputs\n\n"
        "- `01_deep_label_zero_recall_map.csv`: label-level tail-floor map.\n"
        "- `02_deep_concept_bsm_response_map.csv`: concept-level support and correctness map.\n"
        "- `03_deep_bsm_family_response_rank.csv`: BSM-family response ranking.\n"
        "- `04_deep_architecture_tail_interaction.csv`: TinyResNet vs TinyCNN average/tail trade-off.\n"
        "- `05_deep_stress_response_map.csv`: compact map for robustness/discussion writing.\n"
        "- `07_deep_discussion_evidence_anchors.csv`: concrete Discussion anchors and forbidden extensions.\n"
        "- `08_deep_claim_boundary_table.csv`: allowed claims and boundaries.\n\n"
        "## Boundary\n\n"
        "This pack does not implement BSM-guided PINN/GAN/group-DRO and must not be written as a new deep learning method.\n",
        encoding="utf-8",
    )

    print("status=PASS")
    print("step=V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit")
    print(f"source_dir={source_dir}")
    print(f"out_dir={out_dir}")
    print(f"label_zero_recall_map={out_dir / '01_deep_label_zero_recall_map.csv'}")
    print(f"concept_bsm_response_map={out_dir / '02_deep_concept_bsm_response_map.csv'}")
    print(f"bsm_family_response_rank={out_dir / '03_deep_bsm_family_response_rank.csv'}")
    print(f"discussion_anchors={out_dir / '07_deep_discussion_evidence_anchors.csv'}")
    print(f"claim_boundary={out_dir / '08_deep_claim_boundary_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
