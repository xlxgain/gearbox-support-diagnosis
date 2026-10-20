#!/usr/bin/env python
# -*- coding: utf-8 -*-
# AUTO-GENERATED R20 PATCHED COPY from v7_06B_mcc5_deep_bsm_anatomy_pack.py
# Generated at 2026-05-20 21:52:56
# Original scripts are not edited.

# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

RISK_LOWER_BETTER = {
    "bsm0_rate", "support0_rate", "lowcov_le1_rate", "lowcov_le2_rate",
    "density_bsm_alpha_0p25_mean", "density_bsm_alpha_0p5_mean",
    "density_bsm_alpha_0p75_mean", "density_bsm_alpha_1p0_mean",
    "density_bsm_alpha_1p5_mean", "metadata_support_gap_to_t3_mean",
}
SUPPORT_HIGHER_BETTER = {
    "support_ge3_rate", "same_concept_support_mean", "same_concept_support_median",
    "mean_support_count", "median_support_count", "metadata_support_saturation_t3_mean",
}
RELIABILITY_HIGHER_BETTER = {
    "file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "file_min_recall",
}
RELIABILITY_LOWER_BETTER = {"n_wrong_files"}
SUMMARY_RELIABILITY = {
    "file_acc_mean", "file_macro_f1_mean", "file_balanced_acc_mean", "file_gmean_mean", "file_min_recall_mean",
}
SUMMARY_RELIABILITY_LOW = {"n_wrong_files_mean"}
DEFAULT_PROTOCOLS = ["random_budget", "label_uniform_random", "cbi_lucf_v1"]
DEFAULT_ARCHS = ["tiny_cnn", "tiny_resnet"]


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if math.isnan(v) else v
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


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


def write_hashes(out_dir: Path) -> Path:
    rows = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append({
                "file": p.name,
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })
    out = out_dir / "output_hashes.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    return out


def resolve_path(root: Path, s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else root / p


def spearman(x: pd.Series, y: pd.Series) -> float:
    xx = pd.to_numeric(x, errors="coerce")
    yy = pd.to_numeric(y, errors="coerce")
    mask = xx.notna() & yy.notna()
    if int(mask.sum()) < 3:
        return np.nan
    if xx[mask].nunique() < 2 or yy[mask].nunique() < 2:
        return np.nan
    return float(xx[mask].rank().corr(yy[mask].rank(), method="pearson"))


def parse_class_counts(raw: Any) -> Dict[str, int]:
    if pd.isna(raw):
        return {}
    try:
        obj = json.loads(str(raw))
        return {str(k): int(v) for k, v in obj.items()}
    except Exception:
        return {}


def ensure_cols(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{name} missing columns={missing}; available={list(df.columns)}")


def load_inputs(source_dir: Path) -> Dict[str, pd.DataFrame]:
    paths = {
        "bsm": source_dir / "06_bsm_by_protocol_seed.csv",
        "train_audit": source_dir / "07_selected_files_training_audit.csv",
        "metrics": source_dir / "08_filelevel_metrics_by_run.csv",
        "history": source_dir / "09_training_history_by_run.csv",
        "pred": source_dir / "10_file_predictions_by_run.csv",
        "delta": source_dir / "11_cbi_paired_deltas.csv",
        "delta_summary": source_dir / "12_cbi_delta_summary.csv",
        "summary": source_dir / "13_deep_bsm_reliability_summary.csv",
        "errors": source_dir / "14_error_rows.csv",
        "manifest": source_dir / "15_run_manifest.json",
        "claim": source_dir / "16_deep_claim_gate.csv",
    }
    data = {
        "bsm": read_csv(paths["bsm"], required=False),
        "train_audit": read_csv(paths["train_audit"], required=False),
        "metrics": read_csv(paths["metrics"], required=True),
        "history": read_csv(paths["history"], required=False),
        "pred": read_csv(paths["pred"], required=False),
        "delta": read_csv(paths["delta"], required=False),
        "delta_summary": read_csv(paths["delta_summary"], required=False),
        "summary": read_csv(paths["summary"], required=True),
        "errors": read_csv(paths["errors"], required=False),
        "claim": read_csv(paths["claim"], required=True),
    }
    data["_paths"] = pd.DataFrame([{"name": k, "path": str(v), "exists": v.exists()} for k, v in paths.items() if k != "manifest"])
    return data


def join_metrics_bsm(metrics: pd.DataFrame, bsm: pd.DataFrame, summary: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    m = metrics.copy()
    if not bsm.empty and {"protocol", "repeat_id"}.issubset(bsm.columns):
        keys = ["protocol", "repeat_id"]
        if "seed" in m.columns and "seed" in bsm.columns:
            keys = ["protocol", "repeat_id", "seed"]
        bcols = [c for c in bsm.columns if c not in m.columns or c in keys]
        out = m.merge(bsm[bcols].drop_duplicates(keys), on=keys, how="left", validate="many_to_one")
        return out, "run_level_bsm"
    s = summary.copy()
    keys = ["architecture", "protocol", "fraction", "budget"]
    skeys = [k for k in keys if k in m.columns and k in s.columns]
    bcols = [c for c in s.columns if c in RISK_LOWER_BETTER or c in SUPPORT_HIGHER_BETTER or c in skeys]
    out = m.merge(s[bcols].drop_duplicates(skeys), on=skeys, how="left", validate="many_to_one")
    return out, "summary_level_bsm_fallback"


def protocol_baselines(protocols: Sequence[str]) -> List[str]:
    out = []
    for p in ["random_budget", "label_uniform_random"]:
        if p in protocols:
            out.append(p)
    for p in protocols:
        if p != "cbi_lucf_v1" and p not in out:
            out.append(p)
    return out


def metric_response_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    protocols = sorted(summary["protocol"].astype(str).unique()) if "protocol" in summary.columns else []
    for arch, ga in summary.groupby("architecture", sort=True):
        base_maps = {}
        for base in ["random_budget", "label_uniform_random"]:
            gb = ga[ga["protocol"].astype(str) == base]
            if len(gb):
                base_maps[base] = gb.iloc[0].to_dict()
        for _, r in ga.iterrows():
            row = r.to_dict()
            protocol = str(r.get("protocol"))
            for base_name, base in base_maps.items():
                for col in [
                    "file_acc_mean", "file_macro_f1_mean", "file_balanced_acc_mean", "file_gmean_mean", "file_min_recall_mean",
                    "n_wrong_files_mean", "bsm0_rate", "support0_rate", "lowcov_le1_rate", "lowcov_le2_rate",
                    "support_ge3_rate", "density_bsm_alpha_1p0_mean", "metadata_support_saturation_t3_mean",
                    "metadata_support_gap_to_t3_mean", "same_concept_support_mean",
                ]:
                    if col in r.index and col in base:
                        row[f"delta_vs_{base_name}__{col}"] = float(r[col]) - float(base[col])
            rows.append(row)
    return pd.DataFrame(rows)


def bsm_metric_rank_table(joined: pd.DataFrame, source_level: str) -> pd.DataFrame:
    risk_cols = [c for c in joined.columns if c in RISK_LOWER_BETTER or c in SUPPORT_HIGHER_BETTER]
    y_cols = [c for c in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "file_min_recall", "n_wrong_files"] if c in joined.columns]
    rows = []
    groups = [("pooled", joined)]
    if "architecture" in joined.columns:
        groups.extend([(str(a), g) for a, g in joined.groupby("architecture", sort=True)])
    for group, g in groups:
        for x in risk_cols:
            for y in y_cols:
                rho = spearman(g[x], g[y])
                if np.isnan(rho):
                    direction_ok = np.nan
                else:
                    x_is_risk = x in RISK_LOWER_BETTER
                    y_high = y in RELIABILITY_HIGHER_BETTER
                    if y in RELIABILITY_LOWER_BETTER:
                        expected = 1.0 if x_is_risk else -1.0
                    else:
                        expected = -1.0 if x_is_risk and y_high else 1.0
                    direction_ok = int(np.sign(rho) == np.sign(expected)) if rho != 0 else 0
                rows.append({
                    "group": group,
                    "bsm_metric": x,
                    "outcome_metric": y,
                    "spearman_rho": rho,
                    "abs_rho": abs(rho) if not np.isnan(rho) else np.nan,
                    "direction_expected": direction_ok,
                    "bsm_source_level": source_level,
                    "n_rows": int(len(g)),
                })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["group", "outcome_metric", "abs_rho"], ascending=[True, True, False])
    return out


def breadth_density_tradeoff(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arch, ga in summary.groupby("architecture", sort=True):
        cbi = ga[ga["protocol"].astype(str) == "cbi_lucf_v1"]
        if cbi.empty:
            continue
        cbi_r = cbi.iloc[0]
        for base in protocol_baselines(ga["protocol"].astype(str).unique()):
            gb = ga[ga["protocol"].astype(str) == base]
            if gb.empty:
                continue
            br = gb.iloc[0]
            row = {
                "architecture": arch,
                "baseline_protocol": base,
                "challenger_protocol": "cbi_lucf_v1",
                "delta_bsm0_rate": float(cbi_r.get("bsm0_rate", np.nan)) - float(br.get("bsm0_rate", np.nan)),
                "delta_density_bsm_alpha_1p0_mean": float(cbi_r.get("density_bsm_alpha_1p0_mean", np.nan)) - float(br.get("density_bsm_alpha_1p0_mean", np.nan)),
                "delta_lowcov_le1_rate": float(cbi_r.get("lowcov_le1_rate", np.nan)) - float(br.get("lowcov_le1_rate", np.nan)),
                "delta_support_ge3_rate": float(cbi_r.get("support_ge3_rate", np.nan)) - float(br.get("support_ge3_rate", np.nan)),
                "delta_same_concept_support_mean": float(cbi_r.get("same_concept_support_mean", np.nan)) - float(br.get("same_concept_support_mean", np.nan)),
                "delta_saturation_t3": float(cbi_r.get("metadata_support_saturation_t3_mean", np.nan)) - float(br.get("metadata_support_saturation_t3_mean", np.nan)),
                "delta_gap_to_t3": float(cbi_r.get("metadata_support_gap_to_t3_mean", np.nan)) - float(br.get("metadata_support_gap_to_t3_mean", np.nan)),
                "delta_file_acc_mean": float(cbi_r.get("file_acc_mean", np.nan)) - float(br.get("file_acc_mean", np.nan)),
                "delta_file_macro_f1_mean": float(cbi_r.get("file_macro_f1_mean", np.nan)) - float(br.get("file_macro_f1_mean", np.nan)),
                "delta_file_balanced_acc_mean": float(cbi_r.get("file_balanced_acc_mean", np.nan)) - float(br.get("file_balanced_acc_mean", np.nan)),
                "delta_file_gmean_mean": float(cbi_r.get("file_gmean_mean", np.nan)) - float(br.get("file_gmean_mean", np.nan)),
                "delta_file_min_recall_mean": float(cbi_r.get("file_min_recall_mean", np.nan)) - float(br.get("file_min_recall_mean", np.nan)),
                "delta_n_wrong_files_mean": float(cbi_r.get("n_wrong_files_mean", np.nan)) - float(br.get("n_wrong_files_mean", np.nan)),
            }
            breadth = row["delta_bsm0_rate"] < 0 and row["delta_density_bsm_alpha_1p0_mean"] < 0
            density_trade = row["delta_lowcov_le1_rate"] > 0 or row["delta_support_ge3_rate"] < 0
            rel_pos = row["delta_file_macro_f1_mean"] > 0 and row["delta_n_wrong_files_mean"] < 0
            row["pattern"] = "breadth_repair_with_density_tradeoff" if breadth and density_trade and rel_pos else "mixed_or_no_tradeoff"
            row["interpretation"] = (
                "CBI removes blind spots and lowers density-risk, while fixed-budget thickness metrics move adversely; reliability still improves."
                if row["pattern"] == "breadth_repair_with_density_tradeoff"
                else "No clean breadth-density pattern under this baseline."
            )
            rows.append(row)
    return pd.DataFrame(rows)


def prediction_class_audit(pred: pd.DataFrame, metrics: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if pred.empty:
        fallback_rows = []
        for _, r in metrics.iterrows():
            fallback_rows.append({
                "architecture": r.get("architecture"),
                "protocol": r.get("protocol"),
                "repeat_id": r.get("repeat_id"),
                "n_eval_files": r.get("n_eval_files", np.nan),
                "file_min_recall": r.get("file_min_recall", np.nan),
                "zero_recall_detected": int(float(r.get("file_min_recall", np.nan)) == 0.0) if pd.notna(r.get("file_min_recall", np.nan)) else np.nan,
                "zero_recall_labels": "PREDICTION_BANK_NOT_AVAILABLE",
                "n_zero_recall_classes": np.nan,
                "status": "LIMITED_NO_PREDICTION_BANK",
            })
        return pd.DataFrame(), pd.DataFrame(fallback_rows)

    cols = set(pred.columns)
    if "true_label" not in cols:
        for c in ["y_true", "label_true", "label_8class", "target"]:
            if c in cols:
                pred["true_label"] = pred[c]
                break
    if "pred_label" not in cols:
        for c in ["y_pred", "prediction", "predicted_label"]:
            if c in cols:
                pred["pred_label"] = pred[c]
                break
    ensure_cols(pred, ["architecture", "protocol", "repeat_id", "true_label", "pred_label"], "prediction bank")
    labels = sorted(set(pred["true_label"].astype(str)) | set(pred["pred_label"].astype(str)))

    count_map = {}
    if "class_counts_json" in metrics.columns:
        for _, r in metrics.iterrows():
            key = (str(r["architecture"]), str(r["protocol"]), int(r["repeat_id"]))
            count_map[key] = parse_class_counts(r.get("class_counts_json"))

    class_rows = []
    run_rows = []
    for (arch, protocol, repeat_id), g in pred.groupby(["architecture", "protocol", "repeat_id"], sort=True):
        arch = str(arch); protocol = str(protocol); repeat_id = int(repeat_id)
        zero = []
        counts = count_map.get((arch, protocol, repeat_id), {})
        for lab in labels:
            true_mask = g["true_label"].astype(str) == lab
            pred_mask = g["pred_label"].astype(str) == lab
            n_true = int(true_mask.sum())
            n_pred = int(pred_mask.sum())
            n_correct = int((true_mask & pred_mask).sum())
            recall = float(n_correct / n_true) if n_true else np.nan
            pred_share = float(n_pred / max(1, len(g)))
            if n_true > 0 and n_correct == 0:
                zero.append(lab)
            class_rows.append({
                "architecture": arch,
                "protocol": protocol,
                "repeat_id": repeat_id,
                "label": lab,
                "n_true_files": n_true,
                "n_pred_files": n_pred,
                "n_correct_files": n_correct,
                "recall": recall,
                "pred_share": pred_share,
                "n_selected_train_files_for_label": int(counts.get(lab, 0)),
                "zero_recall": int(n_true > 0 and n_correct == 0),
            })
        run_rows.append({
            "architecture": arch,
            "protocol": protocol,
            "repeat_id": repeat_id,
            "n_eval_files": int(len(g)),
            "n_true_classes": int(g["true_label"].astype(str).nunique()),
            "n_pred_classes": int(g["pred_label"].astype(str).nunique()),
            "zero_recall_labels": ",".join(zero),
            "n_zero_recall_classes": int(len(zero)),
            "pred_distribution": "; ".join([f"{k}:{v}" for k, v in g["pred_label"].astype(str).value_counts().to_dict().items()]),
            "status": "PASS",
        })
    return pd.DataFrame(class_rows), pd.DataFrame(run_rows)


def architecture_interaction(metrics: pd.DataFrame, joined: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["protocol", "repeat_id", "fraction", "budget"]
    keys = [k for k in keys if k in metrics.columns]
    wide_rows = []
    run_rows = []
    for key, g in metrics.groupby(keys, sort=True):
        d = {"_key": key}
        if not isinstance(key, tuple):
            key_tuple = (key,)
        else:
            key_tuple = key
        for k, v in zip(keys, key_tuple):
            d[k] = v
        if set(DEFAULT_ARCHS).issubset(set(g["architecture"].astype(str))):
            cnn = g[g["architecture"].astype(str) == "tiny_cnn"].iloc[0]
            res = g[g["architecture"].astype(str) == "tiny_resnet"].iloc[0]
            row = {k: d[k] for k in keys}
            for col in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "file_min_recall", "n_wrong_files"]:
                if col in metrics.columns:
                    row[f"tiny_resnet_minus_tiny_cnn__{col}"] = float(res[col]) - float(cnn[col])
            row["resnet_better_macro_f1"] = int(row.get("tiny_resnet_minus_tiny_cnn__file_macro_f1", 0) > 0)
            row["resnet_better_wrong_files"] = int(row.get("tiny_resnet_minus_tiny_cnn__n_wrong_files", 0) < 0)
            row["resnet_fixes_min_recall"] = int(float(res.get("file_min_recall", 0)) > float(cnn.get("file_min_recall", 0)))
            run_rows.append(row)
    run_df = pd.DataFrame(run_rows)
    if run_df.empty:
        return run_df, pd.DataFrame()
    summary_rows = []
    for protocol, g in run_df.groupby("protocol", sort=True):
        row = {"protocol": protocol, "n_pairs": int(len(g))}
        for c in [c for c in run_df.columns if c.startswith("tiny_resnet_minus_tiny_cnn__")]:
            row[f"{c}_mean"] = float(pd.to_numeric(g[c], errors="coerce").mean())
            row[f"{c}_n_positive"] = int((pd.to_numeric(g[c], errors="coerce") > 0).sum())
            row[f"{c}_n_negative"] = int((pd.to_numeric(g[c], errors="coerce") < 0).sum())
        row["resnet_better_macro_f1_rate"] = float(g["resnet_better_macro_f1"].mean())
        row["resnet_better_wrong_files_rate"] = float(g["resnet_better_wrong_files"].mean())
        row["resnet_fixes_min_recall_rate"] = float(g["resnet_fixes_min_recall"].mean())
        summary_rows.append(row)
    return run_df, pd.DataFrame(summary_rows)


def paired_deltas(metrics: pd.DataFrame, existing_delta: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not existing_delta.empty:
        delta = existing_delta.copy()
    else:
        rows = []
        ok = metrics[metrics.get("status", "PASS").astype(str) == "PASS"].copy() if "status" in metrics.columns else metrics.copy()
        keys = ["architecture", "repeat_id", "fraction", "budget"]
        for key, g in ok.groupby(keys, sort=True):
            cbi = g[g["protocol"].astype(str) == "cbi_lucf_v1"]
            if cbi.empty:
                continue
            c = cbi.iloc[0]
            for base in protocol_baselines(g["protocol"].astype(str).unique()):
                b = g[g["protocol"].astype(str) == base]
                if b.empty:
                    continue
                b = b.iloc[0]
                row = {k: v for k, v in zip(keys, key if isinstance(key, tuple) else (key,))}
                row.update({"challenger_method": "cbi_lucf_v1", "baseline_method": base})
                for col in ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "file_min_recall", "n_wrong_files"]:
                    if col in ok.columns:
                        row[f"delta_{col}"] = float(c[col]) - float(b[col])
                rows.append(row)
        delta = pd.DataFrame(rows)
    if delta.empty:
        return delta, pd.DataFrame()
    group_cols = [c for c in ["architecture", "challenger_method", "baseline_method"] if c in delta.columns]
    rows = []
    for key, g in delta.groupby(group_cols, sort=True):
        row = {}
        if not isinstance(key, tuple):
            key = (key,)
        for k, v in zip(group_cols, key):
            row[k] = v
        row["n_pairs"] = int(g["repeat_id"].nunique()) if "repeat_id" in g.columns else int(len(g))
        for col in [c for c in delta.columns if c.startswith("delta_file") or c == "delta_n_wrong_files"]:
            vals = pd.to_numeric(g[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
            good = vals < 0 if "wrong" in col else vals > 0
            row[f"{col}_n_improved"] = int(good.sum())
            row[f"{col}_improved_rate"] = float(good.mean())
        rows.append(row)
    return delta, pd.DataFrame(rows)


def claim_refinement(metrics: pd.DataFrame, summary: pd.DataFrame, claim: pd.DataFrame, trade: pd.DataFrame, zero_run: pd.DataFrame, delta_summary: pd.DataFrame, joined_source: str) -> pd.DataFrame:
    rows = []
    hard_fail = False
    if "status" in claim.columns:
        hard_fail = bool((claim["status"].astype(str) == "FAIL").any())
    metrics_pass = True
    if "status" in metrics.columns:
        metrics_pass = not (metrics["status"].astype(str) != "PASS").any()
    n_rows = int(len(metrics))
    n_arch = int(metrics["architecture"].nunique()) if "architecture" in metrics.columns else 0
    n_protocol = int(metrics["protocol"].nunique()) if "protocol" in metrics.columns else 0
    n_repeat = int(metrics["repeat_id"].nunique()) if "repeat_id" in metrics.columns else 0
    expected = n_arch * n_protocol * n_repeat
    rows.append({"claim": "deep_protocol_clean", "status": "PASS" if not hard_fail else "FAIL", "detail": "no FAIL in inherited 06A claim gate", "value": int(not hard_fail)})
    rows.append({"claim": "deep_run_complete", "status": "PASS" if metrics_pass and n_rows == expected else "REVIEW", "detail": f"rows={n_rows}; expected={expected}; arch={n_arch}; protocols={n_protocol}; repeats={n_repeat}", "value": n_rows})
    rows.append({"claim": "bsm_source_level", "status": "PASS" if joined_source == "run_level_bsm" else "REVIEW", "detail": joined_source, "value": joined_source})

    cbi_rows = summary[summary["protocol"].astype(str) == "cbi_lucf_v1"] if "protocol" in summary.columns else pd.DataFrame()
    base_rows = summary[summary["protocol"].astype(str).isin(["random_budget", "label_uniform_random"])] if "protocol" in summary.columns else pd.DataFrame()
    if not cbi_rows.empty and not base_rows.empty:
        cbi_bsm0_max = float(cbi_rows["bsm0_rate"].max()) if "bsm0_rate" in cbi_rows.columns else np.nan
        base_bsm0_min = float(base_rows["bsm0_rate"].min()) if "bsm0_rate" in base_rows.columns else np.nan
        cbi_density_max = float(cbi_rows["density_bsm_alpha_1p0_mean"].max()) if "density_bsm_alpha_1p0_mean" in cbi_rows.columns else np.nan
        base_density_min = float(base_rows["density_bsm_alpha_1p0_mean"].min()) if "density_bsm_alpha_1p0_mean" in base_rows.columns else np.nan
        blind_pass = cbi_bsm0_max <= base_bsm0_min + 1e-12
        density_pass = cbi_density_max <= base_density_min + 1e-12
        rows.append({"claim": "blind_spot_repair_under_cbi", "status": "PASS" if blind_pass else "PARTIAL", "detail": f"cbi_bsm0_max={cbi_bsm0_max}; baseline_bsm0_min={base_bsm0_min}", "value": cbi_bsm0_max})
        rows.append({"claim": "density_risk_reduction_under_cbi", "status": "PASS" if density_pass else "PARTIAL", "detail": f"cbi_density_max={cbi_density_max}; baseline_density_min={base_density_min}", "value": cbi_density_max})

    trade_observed = not trade.empty and (trade["pattern"].astype(str) == "breadth_repair_with_density_tradeoff").any()
    rows.append({"claim": "breadth_density_tradeoff_observed", "status": "PASS" if trade_observed else "REVIEW", "detail": "CBI can reduce BSM0/density while increasing lowcov or reducing support>=3", "value": int(trade_observed)})

    avg_pass = False
    if not delta_summary.empty:
        macro_cols = [c for c in delta_summary.columns if c.startswith("delta_file_macro_f1") and c.endswith("_mean")]
        wrong_cols = [c for c in delta_summary.columns if c.startswith("delta_n_wrong_files") and c.endswith("_mean")]
        if macro_cols and wrong_cols:
            avg_pass = bool((delta_summary[macro_cols[0]] > 0).all() and (delta_summary[wrong_cols[0]] < 0).all())
    rows.append({"claim": "average_reliability_improves_under_cbi", "status": "PASS" if avg_pass else "PARTIAL", "detail": "CBI paired deltas should improve macro-F1 and reduce wrong files against baselines", "value": int(avg_pass)})

    zero_present = False
    if not zero_run.empty and "n_zero_recall_classes" in zero_run.columns:
        zero_present = bool((pd.to_numeric(zero_run["n_zero_recall_classes"], errors="coerce").fillna(0) > 0).any())
    elif "file_min_recall" in metrics.columns:
        zero_present = bool((pd.to_numeric(metrics["file_min_recall"], errors="coerce").fillna(1) == 0).any())
    rows.append({"claim": "zero_recall_tail_floor_visible", "status": "OBSERVED" if zero_present else "REVIEW", "detail": "G-mean/min-recall tail floor should be interpreted as deep small-file failure mode, not as a CBI leakage issue", "value": int(zero_present)})
    rows.append({"claim": "paper_verdict", "status": "PARTIAL_POSITIVE_STRESS_TEST", "detail": "Use as raw-signal CNN stress-test anatomy; do not write as neural benchmark or universal robustness proof", "value": "PARTIAL_POSITIVE"})
    return pd.DataFrame(rows)


def write_readme(out_dir: Path, source_dir: Path, verdict: str) -> None:
    text = f"""# V7_06B MCC5 Deep BSM Anatomy Pack

```text
status={verdict}
source_dir={source_dir}
created_at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
```

## Purpose

This pack does not train any model. It analyzes the V7_06A raw-signal TinyCNN/TinyResNet stress-test outputs and asks how deep models respond to different BSM metrics.

## Main outputs

```text
01_deep_metric_response_table.csv
02_deep_bsm_metric_rank_table.csv
03_deep_breadth_density_tradeoff.csv
04_deep_zero_recall_class_audit.csv
04B_deep_zero_recall_run_summary.csv
05_deep_architecture_interaction_by_run.csv
05B_deep_architecture_interaction_summary.csv
06_deep_seed_paired_delta_table.csv
06B_deep_seed_paired_delta_summary.csv
07_deep_claim_refinement.csv
08_deep_bsm_anatomy_manifest.json
output_hashes.csv
```

## Interpretation boundary

Use this as a deep stress-test anatomy pack. It can support claims about partial-positive architecture-level evidence, breadth-density trade-off, and weak-class reliability floors. Do not write it as a new deep model, neural benchmark, or proof that CBI solves all deep-learning failures.
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_dir", required=True, help="V7_06A output directory containing 06/08/10/13/16 CSVs.")
    ap.add_argument("--output_dir", default="", help="Optional output directory. Default: sibling V7_06B pack directory.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_dir = resolve_path(root, args.source_dir).resolve()
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)
    if args.output_dir:
        out_dir = resolve_path(root, args.output_dir).resolve()
    else:
        out_dir = source_dir.parent / "V7_06B_R20_mcc5_deep_bsm_anatomy_pack"
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output_dir exists and is not empty; pass --overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_inputs(source_dir)
    metrics = data["metrics"]
    summary = data["summary"]
    claim = data["claim"]
    ensure_cols(metrics, ["architecture", "protocol", "repeat_id"], "08_filelevel_metrics_by_run")
    ensure_cols(summary, ["architecture", "protocol"], "13_deep_bsm_reliability_summary")

    joined, bsm_source = join_metrics_bsm(metrics, data["bsm"], summary)
    response = metric_response_table(summary)
    rank = bsm_metric_rank_table(joined, bsm_source)
    trade = breadth_density_tradeoff(summary)
    class_audit, zero_run = prediction_class_audit(data["pred"].copy(), metrics)
    arch_run, arch_summary = architecture_interaction(metrics, joined)
    delta, dsum = paired_deltas(metrics, data["delta"])
    refined = claim_refinement(metrics, summary, claim, trade, zero_run, dsum, bsm_source)

    response.to_csv(out_dir / "01_deep_metric_response_table.csv", index=False, encoding="utf-8-sig")
    joined.to_csv(out_dir / "01B_metrics_joined_with_bsm_by_run.csv", index=False, encoding="utf-8-sig")
    rank.to_csv(out_dir / "02_deep_bsm_metric_rank_table.csv", index=False, encoding="utf-8-sig")
    trade.to_csv(out_dir / "03_deep_breadth_density_tradeoff.csv", index=False, encoding="utf-8-sig")
    class_audit.to_csv(out_dir / "04_deep_zero_recall_class_audit.csv", index=False, encoding="utf-8-sig")
    zero_run.to_csv(out_dir / "04B_deep_zero_recall_run_summary.csv", index=False, encoding="utf-8-sig")
    arch_run.to_csv(out_dir / "05_deep_architecture_interaction_by_run.csv", index=False, encoding="utf-8-sig")
    arch_summary.to_csv(out_dir / "05B_deep_architecture_interaction_summary.csv", index=False, encoding="utf-8-sig")
    delta.to_csv(out_dir / "06_deep_seed_paired_delta_table.csv", index=False, encoding="utf-8-sig")
    dsum.to_csv(out_dir / "06B_deep_seed_paired_delta_summary.csv", index=False, encoding="utf-8-sig")
    refined.to_csv(out_dir / "07_deep_claim_refinement.csv", index=False, encoding="utf-8-sig")

    verdict = str(refined.loc[refined["claim"] == "paper_verdict", "status"].iloc[0]) if (refined["claim"] == "paper_verdict").any() else "REVIEW"
    manifest = {
        "status": "PASS",
        "verdict": verdict,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": str(source_dir),
        "output_dir": str(out_dir),
        "bsm_source_level": bsm_source,
        "n_metric_rows": int(len(metrics)),
        "n_summary_rows": int(len(summary)),
        "n_prediction_rows": int(len(data["pred"])),
        "has_run_level_bsm": bool(not data["bsm"].empty),
        "has_prediction_bank": bool(not data["pred"].empty),
        "input_files": data["_paths"].to_dict(orient="records"),
        "interpretation": {
            "recommended_use": "deep stress-test anatomy / discussion support",
            "forbidden_use": "new CNN method, SOTA benchmark, proof that CBI solves all weak-class recall failures",
        },
    }
    write_json(out_dir / "08_deep_bsm_anatomy_manifest.json", manifest)
    write_readme(out_dir, source_dir, verdict)
    hash_path = write_hashes(out_dir)

    print("status=PASS")
    print("step=V7_06B_R20_mcc5_deep_bsm_anatomy_pack")
    print(f"verdict={verdict}")
    print(f"source_dir={source_dir}")
    print(f"output_dir={out_dir}")
    print(f"bsm_source_level={bsm_source}")
    print(f"metric_rows={len(metrics)}")
    print(f"prediction_rows={len(data['pred'])}")
    print(f"claim_refinement={out_dir / '07_deep_claim_refinement.csv'}")
    print(f"hashes={hash_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
