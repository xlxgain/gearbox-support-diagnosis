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
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def _mean_std(vals: pd.Series) -> Tuple[float, float]:
    x = pd.to_numeric(vals, errors="coerce").dropna()
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _load_02a_bank(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "wrong" not in df.columns:
        if "correct" in df.columns:
            df["wrong"] = 1 - df["correct"].astype(int)
        else:
            df["wrong"] = (df["y_true"].astype(str) != df["y_pred"].astype(str)).astype(int)
    if "correct" not in df.columns:
        df["correct"] = 1 - df["wrong"].astype(int)
    if "label_8class" not in df.columns and "y_true" in df.columns:
        df["label_8class"] = df["y_true"].astype(str)
    for c in ["selector", "classifier", "fraction", "budget", "repeat_id", "seed", "file_key", "y_true", "speed_condition", "load_condition", "support_bucket"]:
        if c not in df.columns:
            raise ValueError(f"02A file bank missing required column: {c}")
    for c in ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2"]:
        if c not in df.columns:
            raise ValueError(f"02A file bank missing BSM column: {c}")
    if "density_bsm_alpha_1p0" not in df.columns:
        if "density_risk_a1p0" in df.columns:
            df["density_bsm_alpha_1p0"] = df["density_risk_a1p0"]
        else:
            df["density_bsm_alpha_1p0"] = np.exp(-pd.to_numeric(df["same_concept_support"], errors="coerce").fillna(0.0))
    df["wrong"] = df["wrong"].astype(int)
    df["correct"] = df["correct"].astype(int)
    df["fraction"] = pd.to_numeric(df["fraction"], errors="coerce")
    df["budget"] = pd.to_numeric(df["budget"], errors="coerce").astype(int)
    return df


def _baseline_only(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["selector"].isin(["random_budget", "label_uniform_random", "condition_balanced_random"])].copy()


def _stratified_support_gradient(df: pd.DataFrame) -> pd.DataFrame:
    strata_defs = {
        "label": ["label_8class"],
        "speed": ["speed_condition"],
        "load": ["load_condition"],
        "label_speed": ["label_8class", "speed_condition"],
        "label_load": ["label_8class", "load_condition"],
        "speed_load": ["speed_condition", "load_condition"],
        "label_speed_load": ["label_8class", "speed_condition", "load_condition"],
    }

    rows = []
    for stratum_type, cols in strata_defs.items():
        group_cols = ["selector", "classifier", "fraction", "budget"] + cols + ["support_bucket"]
        for key, g in df.groupby(group_cols, dropna=False, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            row = dict(zip(group_cols, key))
            row["stratum_type"] = stratum_type
            row["n_rows"] = int(len(g))
            row["n_unique_files"] = int(g["file_key"].nunique())
            row["n_repeats"] = int(g["repeat_id"].nunique())
            row["wrong_rate"] = float(g["wrong"].mean())
            row["support_mean"] = float(pd.to_numeric(g["same_concept_support"], errors="coerce").mean())
            row["density_a1p0_mean"] = float(pd.to_numeric(g["density_bsm_alpha_1p0"], errors="coerce").mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _axis_importance_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare support-risk association by full vs partial axes.

    Uses derived supports already in 02B would be ideal, but here we infer axis effect
    through stratified gradients in 02A full-LSL bank:
    - speed-dominance: association remains strong within label/speed strata.
    - load weakness: load-level aggregation has lower association.
    """
    rows = []
    axis_sets = {
        "overall": [],
        "within_label": ["label_8class"],
        "within_speed": ["speed_condition"],
        "within_load": ["load_condition"],
        "within_label_speed": ["label_8class", "speed_condition"],
        "within_label_load": ["label_8class", "load_condition"],
        "within_speed_load": ["speed_condition", "load_condition"],
    }

    for axis_name, strata_cols in axis_sets.items():
        if strata_cols:
            group_cols = ["selector", "classifier", "fraction", "budget"] + strata_cols
        else:
            group_cols = ["selector", "classifier", "fraction", "budget"]

        per_stratum = []
        for key, g in df.groupby(group_cols, dropna=False, sort=True):
            r_d, _ = _safe_spearman(g["density_bsm_alpha_1p0"], g["wrong"])
            r_s, _ = _safe_spearman(g["same_concept_support"], g["wrong"])
            auc_d = _safe_auc(g["wrong"], g["density_bsm_alpha_1p0"])
            if pd.notna(r_d) or pd.notna(auc_d):
                per_stratum.append({
                    "selector": key[0] if isinstance(key, tuple) else key,
                    "classifier": key[1] if isinstance(key, tuple) and len(group_cols) > 1 else np.nan,
                    "fraction": key[2] if isinstance(key, tuple) and len(group_cols) > 2 else np.nan,
                    "budget": key[3] if isinstance(key, tuple) and len(group_cols) > 3 else np.nan,
                    "spearman_density": r_d,
                    "spearman_support": r_s,
                    "auc_density": auc_d,
                    "n_rows": len(g),
                })
        tmp = pd.DataFrame(per_stratum)
        if tmp.empty:
            continue
        agg_cols = ["selector", "classifier", "fraction", "budget"]
        for key, g in tmp.groupby(agg_cols, dropna=False, sort=True):
            row = dict(zip(agg_cols, key))
            row["axis_conditioning"] = axis_name
            row["n_valid_strata"] = int(len(g))
            row["mean_spearman_density"] = float(pd.to_numeric(g["spearman_density"], errors="coerce").mean())
            row["mean_spearman_support"] = float(pd.to_numeric(g["spearman_support"], errors="coerce").mean())
            row["mean_auc_density"] = float(pd.to_numeric(g["auc_density"], errors="coerce").mean())
            row["total_rows"] = int(g["n_rows"].sum())
            rows.append(row)

    return pd.DataFrame(rows)


def _residual_hotspots(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "selector", "classifier", "fraction", "budget",
        "label_8class", "speed_condition", "load_condition", "support_bucket",
    ]
    rows = []
    for key, g in df.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g["file_key"].nunique())
        row["n_repeats"] = int(g["repeat_id"].nunique())
        row["wrong_rate"] = float(g["wrong"].mean())
        row["wrong_count"] = int(g["wrong"].sum())
        row["density_a1p0_mean"] = float(pd.to_numeric(g["density_bsm_alpha_1p0"], errors="coerce").mean())
        row["support_mean"] = float(pd.to_numeric(g["same_concept_support"], errors="coerce").mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Residual risk score: high wrong rate × support-adjusted enough rows.
    out["residual_hotspot_score"] = out["wrong_rate"] * np.log1p(out["n_rows"])
    return out.sort_values(["residual_hotspot_score", "wrong_rate", "n_rows"], ascending=[False, False, False])


def _model_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, proba))


def _fit_cv_wrong_risk_models(df: pd.DataFrame, baseline_only: bool, max_splits: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validated wrong-risk models.

    Model A controls only:
      label + speed + load + selector + classifier + budget + fraction
    Model B controls + BSM:
      controls + same_concept_support + bsm0 + lowcov flags + density risk
    Grouped by file_key to avoid using the same file in train and validation folds.
    """
    data = df.copy()
    if baseline_only:
        data = _baseline_only(data)
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()

    cat_cols_controls = ["label_8class", "speed_condition", "load_condition", "selector", "classifier", "budget", "fraction"]
    num_cols_bsm = ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_bsm_alpha_1p0"]

    for c in cat_cols_controls:
        data[c] = data[c].astype(str)
    for c in num_cols_bsm:
        data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0.0)

    # Keep deterministic row id.
    data = data.reset_index(drop=True)
    y = data["wrong"].astype(int).to_numpy()
    groups = data["file_key"].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    n_splits = min(max_splits, n_groups)
    if n_splits < 3 or len(np.unique(y)) < 2:
        return pd.DataFrame(), pd.DataFrame()

    specs = {
        "controls_only": (cat_cols_controls, []),
        "controls_plus_bsm": (cat_cols_controls, num_cols_bsm),
        "bsm_only": ([], num_cols_bsm),
    }

    fold_rows = []
    pred_parts = []

    gkf = GroupKFold(n_splits=n_splits)
    for fold_id, (tr, va) in enumerate(gkf.split(data, y, groups=groups)):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            continue

        for model_name, (cat_cols, num_cols) in specs.items():
            transformers = []
            if cat_cols:
                transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
            if num_cols:
                transformers.append(("num", StandardScaler(), num_cols))

            pre = ColumnTransformer(transformers=transformers, remainder="drop")
            clf = LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                class_weight="balanced",
            )
            pipe = Pipeline([("pre", pre), ("clf", clf)])
            X_train = data.iloc[tr][cat_cols + num_cols].copy()
            X_val = data.iloc[va][cat_cols + num_cols].copy()
            pipe.fit(X_train, y[tr])
            prob = pipe.predict_proba(X_val)[:, 1]

            auc = _model_auc(y[va], prob)
            ap = float(average_precision_score(y[va], prob)) if len(np.unique(y[va])) > 1 else np.nan
            ll = float(log_loss(y[va], prob, labels=[0, 1]))
            fold_rows.append({
                "scope": "baseline_selectors_only" if baseline_only else "all_selectors",
                "fold_id": int(fold_id),
                "model_name": model_name,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "n_val_positive": int(y[va].sum()),
                "auc": auc,
                "average_precision": ap,
                "log_loss": ll,
            })

            tmp = data.iloc[va][["file_key", "selector", "classifier", "fraction", "budget", "repeat_id", "seed", "wrong"]].copy()
            tmp["scope"] = "baseline_selectors_only" if baseline_only else "all_selectors"
            tmp["fold_id"] = int(fold_id)
            tmp["model_name"] = model_name
            tmp["wrong_risk_score"] = prob
            pred_parts.append(tmp)

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()

    if fold_df.empty:
        return fold_df, pred_df

    # Add within-fold deltas against controls_only.
    base = fold_df.loc[fold_df["model_name"].eq("controls_only"), ["scope", "fold_id", "auc", "average_precision", "log_loss"]].rename(
        columns={"auc": "controls_auc", "average_precision": "controls_average_precision", "log_loss": "controls_log_loss"}
    )
    fold_df = fold_df.merge(base, on=["scope", "fold_id"], how="left", validate="many_to_one")
    fold_df["delta_auc_vs_controls"] = fold_df["auc"] - fold_df["controls_auc"]
    fold_df["delta_ap_vs_controls"] = fold_df["average_precision"] - fold_df["controls_average_precision"]
    fold_df["delta_logloss_vs_controls"] = fold_df["log_loss"] - fold_df["controls_log_loss"]
    return fold_df, pred_df


def _summarize_cv(fold_df: pd.DataFrame) -> pd.DataFrame:
    if fold_df.empty:
        return pd.DataFrame()
    rows = []
    metric_cols = ["auc", "average_precision", "log_loss", "delta_auc_vs_controls", "delta_ap_vs_controls", "delta_logloss_vs_controls"]
    for key, g in fold_df.groupby(["scope", "model_name"], dropna=False, sort=True):
        row = dict(zip(["scope", "model_name"], key))
        row["n_folds"] = int(g["fold_id"].nunique())
        for c in metric_cols:
            mean, std = _mean_std(g[c])
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def _selector_budget_adjusted_assoc(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(["selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["selector", "classifier", "fraction", "budget"], key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g["file_key"].nunique())
        row["wrong_rate"] = float(g["wrong"].mean())
        r_d, p_d = _safe_spearman(g["density_bsm_alpha_1p0"], g["wrong"])
        r_s, p_s = _safe_spearman(g["same_concept_support"], g["wrong"])
        row["spearman_density_vs_wrong"] = r_d
        row["spearman_density_p"] = p_d
        row["spearman_support_vs_wrong"] = r_s
        row["spearman_support_p"] = p_s
        row["auc_density_predict_wrong"] = _safe_auc(g["wrong"], g["density_bsm_alpha_1p0"])
        rows.append(row)
    return pd.DataFrame(rows)


def _write_readme(path: Path, manifest: Dict[str, Any], cv_summary: pd.DataFrame, hotspot: pd.DataFrame) -> None:
    cv_preview = cv_summary.to_string(index=False) if len(cv_summary) else "_EMPTY_"
    hot_cols = [
        "selector", "classifier", "fraction", "budget", "label_8class", "speed_condition", "load_condition",
        "support_bucket", "n_rows", "wrong_rate", "density_a1p0_mean", "residual_hotspot_score",
    ]
    hot_preview = hotspot[[c for c in hot_cols if c in hotspot.columns]].head(40).to_string(index=False) if len(hotspot) else "_EMPTY_"

    text = f"""# V7_02C_mcc5_bsm_orthogonal_interaction_from_02A

## 做什么

本步骤不重新训练诊断模型。它读取 02A 的 file-level BSM × prediction bank，进行分层相互分析和正交调整分析。

核心问题：

```text
1. BSM-error association 是否在控制 label / speed / load / selector / classifier / budget 后仍然提供增量信息？
2. speed 是否是 MCC5 中比 load 更关键的 condition fracture axis？
3. 哪些 label-speed-load 组合构成 residual high-risk hotspots？
```

## 输入

```text
source_02A_file_bank = {manifest.get("source_02a_file_bank")}
```

## 输出

```text
01_stratified_support_gradient.csv
02_axis_conditioned_association.csv
03_residual_hotspots.csv
04_wrong_risk_cv_fold_metrics.csv
05_wrong_risk_cv_summary.csv
06_wrong_risk_cv_predictions.csv
07_selector_budget_adjusted_association.csv
run_manifest.json
README.md
output_hashes.csv
```

## 判断标准

```text
controls_plus_bsm 的 AUC / AP 高于 controls_only，且 log-loss 更低：
  说明 BSM 在 label/speed/load/classifier/budget 控制后仍有增量解释力。

support_bucket 梯度在 baseline selectors 的多个 strata 中保持：
  说明 BSM 不是单一标签或单一工况驱动的偶然现象。

residual hotspots：
  用于后续 Failure Anatomy 章节解释 CBI 后剩余错误。
```

## CV summary preview

```text
{cv_preview}
```

## Residual hotspot preview

```text
{hot_preview}
```
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--source_02a_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02A_mcc5_bsm_error_association_from_03B",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02C_mcc5_bsm_orthogonal_interaction_from_02A",
    )
    parser.add_argument("--max_cv_splits", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_02a_dir = Path(args.source_02a_dir)
    out_dir = Path(args.out_dir)
    if not source_02a_dir.is_absolute():
        source_02a_dir = (root / source_02a_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    source_bank = source_02a_dir / "01_file_bsm_prediction_bank.csv"
    if not source_bank.exists():
        raise FileNotFoundError(f"Cannot find 02A file bank: {source_bank}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = _load_02a_bank(source_bank)
    baseline_bank = _baseline_only(bank)

    stratified = _stratified_support_gradient(bank)
    axis_assoc = _axis_importance_summary(baseline_bank)
    hotspot = _residual_hotspots(bank)
    adjusted_assoc = _selector_budget_adjusted_assoc(bank)

    fold_all, pred_all = _fit_cv_wrong_risk_models(bank, baseline_only=False, max_splits=int(args.max_cv_splits))
    fold_base, pred_base = _fit_cv_wrong_risk_models(bank, baseline_only=True, max_splits=int(args.max_cv_splits))
    cv_fold = pd.concat([fold_all, fold_base], ignore_index=True)
    cv_pred = pd.concat([pred_all, pred_base], ignore_index=True)
    cv_summary = _summarize_cv(cv_fold)

    paths: Dict[str, Path] = {
        "stratified_support_gradient": out_dir / "01_stratified_support_gradient.csv",
        "axis_conditioned_association": out_dir / "02_axis_conditioned_association.csv",
        "residual_hotspots": out_dir / "03_residual_hotspots.csv",
        "wrong_risk_cv_fold_metrics": out_dir / "04_wrong_risk_cv_fold_metrics.csv",
        "wrong_risk_cv_summary": out_dir / "05_wrong_risk_cv_summary.csv",
        "wrong_risk_cv_predictions": out_dir / "06_wrong_risk_cv_predictions.csv",
        "selector_budget_adjusted_association": out_dir / "07_selector_budget_adjusted_association.csv",
    }

    stratified.to_csv(paths["stratified_support_gradient"], index=False, encoding="utf-8-sig")
    axis_assoc.to_csv(paths["axis_conditioned_association"], index=False, encoding="utf-8-sig")
    hotspot.to_csv(paths["residual_hotspots"], index=False, encoding="utf-8-sig")
    cv_fold.to_csv(paths["wrong_risk_cv_fold_metrics"], index=False, encoding="utf-8-sig")
    cv_summary.to_csv(paths["wrong_risk_cv_summary"], index=False, encoding="utf-8-sig")
    cv_pred.to_csv(paths["wrong_risk_cv_predictions"], index=False, encoding="utf-8-sig")
    adjusted_assoc.to_csv(paths["selector_budget_adjusted_association"], index=False, encoding="utf-8-sig")

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_02C_mcc5_bsm_orthogonal_interaction_from_02A",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "source_02a_dir": source_02a_dir,
        "source_02a_file_bank": source_bank,
        "source_02a_file_bank_sha256": _sha256_file(source_bank),
        "out_dir": out_dir,
        "n_input_rows": int(len(bank)),
        "n_baseline_rows": int(len(baseline_bank)),
        "n_unique_files": int(bank["file_key"].nunique()),
        "n_selectors": int(bank["selector"].nunique()),
        "n_classifiers": int(bank["classifier"].nunique()),
        "n_fractions": int(bank["fraction"].nunique()),
        "max_cv_splits": int(args.max_cv_splits),
        "cv_scopes": sorted(cv_summary["scope"].unique().tolist()) if len(cv_summary) and "scope" in cv_summary.columns else [],
        "claim_role": "orthogonal interaction and adjusted BSM-error association",
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
    }

    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, cv_summary, hotspot)

    paths["output_hashes"] = out_dir / "08_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_02C MCC5 BSM orthogonal interaction from 02A completed.")
    print(f"out_dir={out_dir}")
    print(f"n_input_rows={len(bank)}")
    print(f"n_baseline_rows={len(baseline_bank)}")
    print(f"cv_summary={paths['wrong_risk_cv_summary']}")
    print(f"residual_hotspots={paths['residual_hotspots']}")
    print(f"axis_conditioned_association={paths['axis_conditioned_association']}")


if __name__ == "__main__":
    main()
