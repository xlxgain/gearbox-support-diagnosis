#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def _add_import_paths(root: Path) -> None:
    for p in [root, root / "src"]:
        ps = str(p.resolve())
        if ps not in sys.path:
            sys.path.insert(0, ps)


def _import_bsm_common(root: Path):
    _add_import_paths(root)
    try:
        from src.kcte_rra_v7.common.bsm_metrics import BSMConfig, compute_bsm_audit_from_reference, add_support_bucket
    except Exception:
        from kcte_rra_v7.common.bsm_metrics import BSMConfig, compute_bsm_audit_from_reference, add_support_bucket
    return BSMConfig, compute_bsm_audit_from_reference, add_support_bucket


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe_json(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def _output_hashes(paths: Mapping[str, Path]) -> pd.DataFrame:
    rows = []
    for name, path in paths.items():
        rows.append({
            "name": name,
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": int(path.stat().st_size) if path.exists() and path.is_file() else 0,
            "sha256": _sha256_file(path),
        })
    return pd.DataFrame(rows)


def _detect_col(df: pd.DataFrame, candidates: Sequence[str], role: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot detect {role}; tried {list(candidates)}; available={list(df.columns[:50])}")


def _detect_file_col(df: pd.DataFrame) -> str:
    return _detect_col(
        df,
        ["file_key", "record_id", "relative_path", "source_relative_path", "file_name", "filename"],
        "file_col",
    )


def _detect_split_col(df: pd.DataFrame) -> str:
    return _detect_col(df, ["effective_split", "fixed_split", "split", "data_split"], "split_col")


def _load_feature_and_split(feature_csv: Path, split_csv: Path) -> Tuple[pd.DataFrame, str, str, str]:
    feature_df = pd.read_csv(feature_csv)
    file_col = _detect_file_col(feature_df)
    label_col = _detect_col(feature_df, ["label_8class", "label", "fault_label"], "label_col")

    if "effective_split" in feature_df.columns:
        split_col = "effective_split"
    elif "fixed_split" in feature_df.columns:
        feature_df["effective_split"] = feature_df["fixed_split"].astype(str)
        split_col = "effective_split"
    else:
        split_df = pd.read_csv(split_csv)
        split_file_col = file_col if file_col in split_df.columns else _detect_file_col(split_df)
        raw_split_col = _detect_split_col(split_df)
        split_use = split_df[[split_file_col, raw_split_col]].drop_duplicates(split_file_col).copy()
        if split_file_col != file_col:
            split_use = split_use.rename(columns={split_file_col: file_col})
        split_use = split_use.rename(columns={raw_split_col: "effective_split"})
        feature_df = feature_df.merge(split_use, on=file_col, how="left", validate="many_to_one")
        if feature_df["effective_split"].isna().any():
            bad = feature_df.loc[feature_df["effective_split"].isna(), file_col].astype(str).head(10).tolist()
            raise ValueError(f"Missing split after split merge, examples={bad}")
        split_col = "effective_split"

    feature_df[split_col] = feature_df[split_col].astype(str)
    return feature_df, file_col, label_col, split_col


def _build_file_meta(feature_df: pd.DataFrame, file_col: str, label_col: str, split_col: str) -> pd.DataFrame:
    required = [file_col, split_col, label_col, "speed_condition", "load_condition"]
    missing = [c for c in required if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns for MCC5 BSM: {missing}")

    meta = feature_df[required].drop_duplicates().copy()
    nunique = meta.groupby(file_col, dropna=False)[[split_col, label_col, "speed_condition", "load_condition"]].nunique(dropna=False)
    bad = nunique[(nunique > 1).any(axis=1)]
    if len(bad):
        examples = list(map(str, list(bad.index[:10])))
        raise ValueError(f"Metadata are not file-stable for file_col={file_col}; examples={examples}")
    return meta.drop_duplicates(file_col).reset_index(drop=True)


def _find_file_predictions_path(out_dir: Path) -> Path:
    preferred = [
        out_dir / "filelevel_eval" / "08_filelevel_eval_file_predictions.csv",
        out_dir / "filelevel_eval" / "07_filelevel_eval_file_predictions.csv",
        out_dir / "filelevel_eval" / "05_filelevel_eval_file_predictions.csv",
    ]
    for p in preferred:
        if p.exists():
            return p

    candidates = []
    for p in out_dir.rglob("*file_predictions*.csv"):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        needed = {"file_key", "y_true", "y_pred", "selector", "classifier", "fraction", "budget", "repeat_id", "seed"}
        if needed.issubset(cols):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(f"Cannot find file_predictions csv under {out_dir}")
    candidates.sort(reverse=True)
    return candidates[0][1]


def _find_selected_assignments_path(out_dir: Path) -> Path:
    candidates = [
        out_dir / "01_selected_assignments.csv",
        out_dir / "01_cbi_lucf_selected_assignments.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    for p in out_dir.rglob("*selected*assignments*.csv"):
        return p
    raise FileNotFoundError(f"Cannot find selected assignments under {out_dir}")


def _normalize_correct(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "correct" not in out.columns:
        if "is_correct" in out.columns:
            out["correct"] = out["is_correct"].astype(int)
        elif "is_correct_num" in out.columns:
            out["correct"] = out["is_correct_num"].astype(int)
        else:
            out["correct"] = (out["y_true"].astype(str) == out["y_pred"].astype(str)).astype(int)
    out["correct"] = out["correct"].astype(int)
    out["wrong"] = 1 - out["correct"]
    return out


def _density_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("density_bsm_alpha_")]


def _safe_spearman(x: pd.Series, y: pd.Series) -> Tuple[float, float]:
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 3 or x[mask].nunique() <= 1 or y[mask].nunique() <= 1:
        return np.nan, np.nan
    r, p = spearmanr(x[mask], y[mask])
    return float(r), float(p)


def _safe_auc(y_true: pd.Series, score: pd.Series) -> float:
    y = pd.to_numeric(y_true, errors="coerce")
    s = pd.to_numeric(score, errors="coerce")
    mask = y.notna() & s.notna()
    if mask.sum() < 3 or y[mask].nunique() <= 1 or s[mask].nunique() <= 1:
        return np.nan
    try:
        return float(roc_auc_score(y[mask].astype(int), s[mask]))
    except Exception:
        return np.nan


def _mean_sem_ci(vals: pd.Series) -> Tuple[float, float, float, float]:
    x = pd.to_numeric(vals, errors="coerce").dropna()
    if len(x) == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    sem = std / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return mean, std, mean - 1.96 * sem, mean + 1.96 * sem


def _error_by_bucket(file_bank: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["selector", "classifier", "fraction", "budget", "support_bucket"]
    rows = []
    for key, g in file_bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g["file_key"].nunique())
        row["n_repeats"] = int(g["repeat_id"].nunique())
        row["wrong_rate"] = float(g["wrong"].mean())
        row["correct_rate"] = float(g["correct"].mean())
        row["mean_support"] = float(pd.to_numeric(g["same_concept_support"], errors="coerce").mean())
        row["mean_density_a1p0"] = float(pd.to_numeric(g.get("density_bsm_alpha_1p0", pd.Series([np.nan] * len(g))), errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _association_summary(file_bank: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["selector", "classifier", "fraction", "budget"]
    rows = []
    for key, g in file_bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g["file_key"].nunique())
        row["n_repeats"] = int(g["repeat_id"].nunique())
        row["overall_wrong_rate"] = float(g["wrong"].mean())

        for flag in ["bsm0", "lowcov_le1", "lowcov_le2"]:
            high = g.loc[pd.to_numeric(g[flag], errors="coerce").eq(1), "wrong"]
            low = g.loc[pd.to_numeric(g[flag], errors="coerce").eq(0), "wrong"]
            h_mean, h_std, h_lo, h_hi = _mean_sem_ci(high)
            l_mean, l_std, l_lo, l_hi = _mean_sem_ci(low)
            row[f"{flag}_wrong_rate"] = h_mean
            row[f"non_{flag}_wrong_rate"] = l_mean
            row[f"{flag}_wrong_gap"] = h_mean - l_mean if pd.notna(h_mean) and pd.notna(l_mean) else np.nan
            row[f"{flag}_n"] = int(len(high))
            row[f"non_{flag}_n"] = int(len(low))

        r_support, p_support = _safe_spearman(g["same_concept_support"], g["wrong"])
        row["spearman_support_vs_wrong"] = r_support
        row["spearman_support_vs_wrong_p"] = p_support

        if "density_bsm_alpha_1p0" in g.columns:
            r_dr, p_dr = _safe_spearman(g["density_bsm_alpha_1p0"], g["wrong"])
            row["spearman_density_a1p0_vs_wrong"] = r_dr
            row["spearman_density_a1p0_vs_wrong_p"] = p_dr
            row["auc_density_a1p0_predict_wrong"] = _safe_auc(g["wrong"], g["density_bsm_alpha_1p0"])

        rows.append(row)
    return pd.DataFrame(rows)


def _alpha_family(file_bank: pd.DataFrame) -> pd.DataFrame:
    dcols = _density_cols(file_bank)
    group_cols = ["selector", "classifier", "fraction", "budget"]
    rows = []
    for key, g in file_bank.groupby(group_cols, dropna=False, sort=True):
        base = dict(zip(group_cols, key))
        for col in dcols:
            r, p = _safe_spearman(g[col], g["wrong"])
            rows.append({
                **base,
                "density_col": col,
                "spearman_density_vs_wrong": r,
                "spearman_p": p,
                "auc_density_predict_wrong": _safe_auc(g["wrong"], g[col]),
                "density_mean": float(pd.to_numeric(g[col], errors="coerce").mean()),
                "n_rows": int(len(g)),
                "n_repeats": int(g["repeat_id"].nunique()),
            })
    return pd.DataFrame(rows)


def _stratified_interaction(file_bank: pd.DataFrame) -> pd.DataFrame:
    rows = []
    strata_sets = [
        ("label", ["y_true"]),
        ("speed", ["speed_condition"]),
        ("load", ["load_condition"]),
        ("label_speed", ["y_true", "speed_condition"]),
        ("label_load", ["y_true", "load_condition"]),
        ("label_speed_load", ["y_true", "speed_condition", "load_condition"]),
    ]
    for stratum_name, cols in strata_sets:
        missing = [c for c in cols if c not in file_bank.columns]
        if missing:
            continue
        group_cols = ["selector", "classifier", "fraction", "budget"] + cols + ["support_bucket"]
        for key, g in file_bank.groupby(group_cols, dropna=False, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            row = dict(zip(group_cols, key))
            row["stratum_type"] = stratum_name
            row["n_rows"] = int(len(g))
            row["n_unique_files"] = int(g["file_key"].nunique())
            row["wrong_rate"] = float(g["wrong"].mean())
            row["mean_density_a1p0"] = float(pd.to_numeric(g.get("density_bsm_alpha_1p0", pd.Series([np.nan] * len(g))), errors="coerce").mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _selector_level_bsm_profile(file_bsm_by_run: pd.DataFrame) -> pd.DataFrame:
    value_cols = ["bsm0", "support1", "support2", "support_ge3", "lowcov_le1", "lowcov_le2", "same_concept_support"]
    if "density_bsm_alpha_1p0" in file_bsm_by_run.columns:
        value_cols.append("density_bsm_alpha_1p0")
    rows = []
    for key, g in file_bsm_by_run.groupby(["selector", "fraction", "budget", "repeat_id", "seed"], dropna=False, sort=True):
        row = dict(zip(["selector", "fraction", "budget", "repeat_id", "seed"], key))
        for c in value_cols:
            row[f"{c}_mean"] = float(pd.to_numeric(g[c], errors="coerce").mean())
        rows.append(row)
    by_run = pd.DataFrame(rows)

    summary_rows = []
    metric_cols = [c for c in by_run.columns if c.endswith("_mean")]
    for key, g in by_run.groupby(["selector", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["selector", "fraction", "budget"], key))
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for c in metric_cols:
            m, s, lo, hi = _mean_sem_ci(g[c])
            row[f"{c}_across_repeat_mean"] = m
            row[f"{c}_across_repeat_std"] = s
            row[f"{c}_ci95_low"] = lo
            row[f"{c}_ci95_high"] = hi
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def _write_readme(path: Path, manifest: Dict[str, Any], assoc: pd.DataFrame, alpha: pd.DataFrame) -> None:
    preview_cols = [
        "selector", "classifier", "fraction", "budget", "overall_wrong_rate",
        "bsm0_wrong_gap", "lowcov_le1_wrong_gap", "lowcov_le2_wrong_gap",
        "spearman_density_a1p0_vs_wrong", "auc_density_a1p0_predict_wrong",
    ]
    assoc_preview = assoc[[c for c in preview_cols if c in assoc.columns]].head(40).to_string(index=False) if len(assoc) else "_EMPTY_"

    text = f"""# V7_02A_mcc5_bsm_error_association_from_03B

## 做什么

本步骤不重新训练模型。它读取已经完成的 03B same-budget selector comparison 输出，将每个 run 的 selected training files 作为 BSM reference，对 val files 重新计算 per-file BSM，并与 file-level predictions 合并。

目标是为 BSM 章节提供独立证据：

```text
BSM0 / lowcov / density-risk 是否与文件级错误结构相关？
这种关联是否在 random / label-uniform / condition-balanced 小文件训练下已经存在？
```

## 输入

```text
source_03B_out_dir = {manifest.get("source_03b_out_dir")}
feature_csv = {manifest.get("feature_csv")}
split_csv = {manifest.get("split_csv")}
```

## 输出

```text
01_file_bsm_prediction_bank.csv
02_bsm_error_by_support_bucket.csv
03_bsm_error_association_summary.csv
04_density_bsm_alpha_family.csv
05_bsm_error_stratified_interaction.csv
06_selector_bsm_profile.csv
run_manifest.json
README.md
output_hashes.csv
```

## 指标方向

```text
wrong_rate：越小越好
bsm0 / lowcov_le1 / lowcov_le2 / density_BSM：风险项，越低越好
same_concept_support / support_ge3：支持厚度，越高越好
AUC_density_predict_wrong：越高说明 density-risk 对错误排序越强
spearman_density_vs_wrong：越正说明 density-risk 越高越容易错
spearman_support_vs_wrong：越负说明 support 越厚越不容易错
```

## 关联摘要预览

```text
{assoc_preview}
```

## 当前边界

本步骤是 BSM-error association before CBI / independent BSM evidence。它不证明因果，不使用 test，不进行 selector 选择，不调参。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--source_03b_out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel",
    )
    parser.add_argument(
        "--feature_csv",
        type=str,
        default=r"data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv",
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default=r"data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02A_mcc5_bsm_error_association_from_03B",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_03b_out_dir = Path(args.source_03b_out_dir)
    feature_csv = Path(args.feature_csv)
    split_csv = Path(args.split_csv)
    out_dir = Path(args.out_dir)

    if not source_03b_out_dir.is_absolute():
        source_03b_out_dir = (root / source_03b_out_dir).resolve()
    if not feature_csv.is_absolute():
        feature_csv = (root / feature_csv).resolve()
    if not split_csv.is_absolute():
        split_csv = (root / split_csv).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    BSMConfig, compute_bsm_audit_from_reference, add_support_bucket = _import_bsm_common(root)

    selected_path = _find_selected_assignments_path(source_03b_out_dir)
    file_predictions_path = _find_file_predictions_path(source_03b_out_dir)

    feature_df, raw_file_col, label_col, split_col = _load_feature_and_split(feature_csv, split_csv)
    file_meta = _build_file_meta(feature_df, raw_file_col, label_col, split_col)

    val_meta = file_meta.loc[file_meta[split_col].astype(str).eq("val")].copy()
    if val_meta.empty:
        raise ValueError("No val files in file metadata.")

    selected = pd.read_csv(selected_path)
    selected_file_col = raw_file_col if raw_file_col in selected.columns else _detect_file_col(selected)

    needed_sel_cols = ["selector", "fraction", "budget", "repeat_id", "seed", selected_file_col]
    missing_sel = [c for c in needed_sel_cols if c not in selected.columns]
    if missing_sel:
        raise ValueError(f"selected_assignments missing columns: {missing_sel}")

    selected_small = selected[needed_sel_cols].drop_duplicates().copy()

    fp = pd.read_csv(file_predictions_path)
    fp = _normalize_correct(fp)
    if "file_key" not in fp.columns:
        fp_file_col = _detect_file_col(fp)
        fp = fp.rename(columns={fp_file_col: "file_key"})
    needed_fp = ["file_key", "selector", "classifier", "fraction", "budget", "repeat_id", "seed", "y_true", "y_pred", "correct", "wrong"]
    missing_fp = [c for c in needed_fp if c not in fp.columns]
    if missing_fp:
        raise ValueError(f"file_predictions missing columns: {missing_fp}")

    fp_use = fp[needed_fp + [c for c in fp.columns if c.startswith("prob__") or c in ["confidence"]]].copy()
    # Keep one file-level row per run/classifier/file.
    fp_use = fp_use.drop_duplicates(["selector", "classifier", "fraction", "budget", "repeat_id", "seed", "file_key"]).copy()

    # File prediction tables use y_true; BSM metadata uses the raw label column.
    if raw_file_col != "file_key":
        file_meta_bsm = file_meta.rename(columns={raw_file_col: "file_key"}).copy()
        val_meta_bsm = val_meta.rename(columns={raw_file_col: "file_key"}).copy()
    else:
        file_meta_bsm = file_meta.copy()
        val_meta_bsm = val_meta.copy()

    label_col_bsm = label_col
    config = BSMConfig(
        dataset="MCC5",
        file_col="file_key",
        split_col=split_col,
        label_col=label_col_bsm,
        concept_cols=(label_col_bsm, "speed_condition", "load_condition"),
        concept_col="v7_bsm_lsl_concept",
        concept_existing_policy="overwrite",
        density_alphas=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
        metadata_support_target=3,
    )

    bsm_parts: List[pd.DataFrame] = []
    run_keys = selected_small[["selector", "fraction", "budget", "repeat_id", "seed"]].drop_duplicates().sort_values(
        ["selector", "fraction", "budget", "repeat_id", "seed"]
    )

    file_meta_lookup = file_meta_bsm.copy().reset_index(drop=True)
    file_meta_lookup["file_key"] = file_meta_lookup["file_key"].astype(str)
    val_meta_bsm = val_meta_bsm.copy().reset_index(drop=True)
    val_meta_bsm["file_key"] = val_meta_bsm["file_key"].astype(str)

    for _, run in run_keys.iterrows():
        selector = str(run["selector"])
        fraction = float(run["fraction"])
        budget = int(run["budget"])
        repeat_id = int(run["repeat_id"])
        seed = int(run["seed"])

        sel_files = selected_small.loc[
            (selected_small["selector"].astype(str) == selector)
            & (selected_small["fraction"].astype(float) == fraction)
            & (selected_small["budget"].astype(int) == budget)
            & (selected_small["repeat_id"].astype(int) == repeat_id)
            & (selected_small["seed"].astype(int) == seed),
            selected_file_col,
        ].astype(str).drop_duplicates().tolist()

        ref = file_meta_lookup.loc[file_meta_lookup["file_key"].isin(sel_files)].copy().reset_index(drop=True)
        if ref.empty:
            raise ValueError(f"Empty reference for run selector={selector}, fraction={fraction}, budget={budget}, repeat={repeat_id}, seed={seed}")

        res = compute_bsm_audit_from_reference(
            reference_meta=ref,
            target_meta=val_meta_bsm,
            config=config,
            dataset="MCC5",
            reference_name=f"{selector}_f{fraction}_b{budget}_r{repeat_id}",
            target_name="val",
            support_reference_role="selected_training_subset",
            predictions=None,
            input_paths={
                "selected_assignments": selected_path,
                "feature_csv": feature_csv,
                "file_predictions": file_predictions_path,
            },
        )
        fb = res.file_bsm.copy()
        fb = add_support_bucket(fb)
        fb["selector"] = selector
        fb["fraction"] = fraction
        fb["budget"] = budget
        fb["repeat_id"] = repeat_id
        fb["seed"] = seed
        bsm_parts.append(fb)

    file_bsm_by_run = pd.concat(bsm_parts, ignore_index=True)

    merge_cols = ["selector", "fraction", "budget", "repeat_id", "seed", "file_key"]
    bank = fp_use.merge(file_bsm_by_run, on=merge_cols, how="left", validate="many_to_one", suffixes=("", "_bsm"))
    if bank["same_concept_support"].isna().any():
        bad = bank.loc[bank["same_concept_support"].isna(), merge_cols].head(10).to_dict("records")
        raise ValueError(f"BSM merge missing for some predictions, examples={bad}")

    # Standardize y_true / label metadata consistency.
    if label_col_bsm in bank.columns:
        mismatch = bank.loc[bank["y_true"].astype(str) != bank[label_col_bsm].astype(str)]
        if len(mismatch):
            examples = mismatch[["file_key", "y_true", label_col_bsm]].head(10).to_dict("records")
            raise ValueError(f"Prediction y_true mismatches metadata label, examples={examples}")

    bucket_table = _error_by_bucket(bank)
    assoc = _association_summary(bank)
    alpha = _alpha_family(bank)
    strat = _stratified_interaction(bank)
    bsm_profile = _selector_level_bsm_profile(file_bsm_by_run)

    paths: Dict[str, Path] = {
        "file_bsm_prediction_bank": out_dir / "01_file_bsm_prediction_bank.csv",
        "error_by_support_bucket": out_dir / "02_bsm_error_by_support_bucket.csv",
        "bsm_error_association_summary": out_dir / "03_bsm_error_association_summary.csv",
        "density_bsm_alpha_family": out_dir / "04_density_bsm_alpha_family.csv",
        "bsm_error_stratified_interaction": out_dir / "05_bsm_error_stratified_interaction.csv",
        "selector_bsm_profile": out_dir / "06_selector_bsm_profile.csv",
    }

    bank.to_csv(paths["file_bsm_prediction_bank"], index=False, encoding="utf-8-sig")
    bucket_table.to_csv(paths["error_by_support_bucket"], index=False, encoding="utf-8-sig")
    assoc.to_csv(paths["bsm_error_association_summary"], index=False, encoding="utf-8-sig")
    alpha.to_csv(paths["density_bsm_alpha_family"], index=False, encoding="utf-8-sig")
    strat.to_csv(paths["bsm_error_stratified_interaction"], index=False, encoding="utf-8-sig")
    bsm_profile.to_csv(paths["selector_bsm_profile"], index=False, encoding="utf-8-sig")

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_02A_mcc5_bsm_error_association_from_03B",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "source_03b_out_dir": source_03b_out_dir,
        "selected_assignments": selected_path,
        "selected_assignments_sha256": _sha256_file(selected_path),
        "file_predictions": file_predictions_path,
        "file_predictions_sha256": _sha256_file(file_predictions_path),
        "feature_csv": feature_csv,
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": split_csv,
        "split_csv_sha256": _sha256_file(split_csv),
        "out_dir": out_dir,
        "raw_file_col": raw_file_col,
        "label_col": label_col,
        "split_col": split_col,
        "n_selected_rows_raw": int(len(selected)),
        "n_selected_rows_dedup": int(len(selected_small)),
        "n_file_prediction_rows": int(len(fp_use)),
        "n_bsm_run_rows": int(len(file_bsm_by_run)),
        "n_file_bsm_prediction_rows": int(len(bank)),
        "n_runs_bsm": int(run_keys.shape[0]),
        "n_selectors": int(run_keys["selector"].nunique()),
        "n_budgets": int(run_keys[["fraction", "budget"]].drop_duplicates().shape[0]),
        "n_repeats": int(run_keys["repeat_id"].nunique()),
        "n_classifiers": int(fp_use["classifier"].nunique()),
        "n_val_files": int(val_meta_bsm["file_key"].nunique()),
        "density_alphas": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        "claim_role": "independent BSM-error association before CBI interpretation",
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
    }

    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, assoc, alpha)

    paths["output_hashes"] = out_dir / "07_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_02A MCC5 BSM-error association from 03B completed.")
    print(f"out_dir={out_dir}")
    print(f"n_bsm_runs={manifest['n_runs_bsm']}")
    print(f"n_file_bsm_prediction_rows={len(bank)}")
    print(f"association_summary={paths['bsm_error_association_summary']}")
    print(f"alpha_family={paths['density_bsm_alpha_family']}")


if __name__ == "__main__":
    main()
