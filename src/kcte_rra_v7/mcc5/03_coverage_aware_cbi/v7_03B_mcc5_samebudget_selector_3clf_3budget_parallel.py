#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from joblib import Parallel, delayed

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression


def _add_import_paths(root: Path) -> None:
    for p in [root, root / "src"]:
        ps = str(p.resolve())
        if ps not in sys.path:
            sys.path.insert(0, ps)


def _import_v7_common(root: Path):
    _add_import_paths(root)
    try:
        from src.kcte_rra_v7.common.v5_common_cbi_selectors import (
            CBIConfig,
            select_random_budget,
            select_label_uniform_random,
            select_condition_balanced_random,
            select_cbi_lucf,
        )
        from src.kcte_rra_v7.common.v5_common_filelevel_eval import (
            EvalConfig,
            evaluate_prediction_bank_by_run,
            save_prediction_bank_eval_result,
        )
        from src.kcte_rra_v7.common.v5_common_signal_feature_contract import (
            build_dataset_contract,
            feature_names_for_sensors,
        )
    except Exception:
        from kcte_rra_v7.common.v5_common_cbi_selectors import (
            CBIConfig,
            select_random_budget,
            select_label_uniform_random,
            select_condition_balanced_random,
            select_cbi_lucf,
        )
        from kcte_rra_v7.common.v5_common_filelevel_eval import (
            EvalConfig,
            evaluate_prediction_bank_by_run,
            save_prediction_bank_eval_result,
        )
        from kcte_rra_v7.common.v5_common_signal_feature_contract import (
            build_dataset_contract,
            feature_names_for_sensors,
        )
    return {
        "CBIConfig": CBIConfig,
        "select_random_budget": select_random_budget,
        "select_label_uniform_random": select_label_uniform_random,
        "select_condition_balanced_random": select_condition_balanced_random,
        "select_cbi_lucf": select_cbi_lucf,
        "EvalConfig": EvalConfig,
        "evaluate_prediction_bank_by_run": evaluate_prediction_bank_by_run,
        "save_prediction_bank_eval_result": save_prediction_bank_eval_result,
        "build_dataset_contract": build_dataset_contract,
        "feature_names_for_sensors": feature_names_for_sensors,
    }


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
    raise ValueError(f"Cannot detect {role}. Tried {list(candidates)}. Available preview={list(df.columns[:40])}")


def _detect_file_col(df: pd.DataFrame) -> str:
    return _detect_col(df, ["file_key", "record_id", "relative_path", "source_relative_path", "file_name", "filename"], "file_col")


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
            raise ValueError(f"Missing split after merge. examples={bad}")
        split_col = "effective_split"

    feature_df[split_col] = feature_df[split_col].astype(str)
    return feature_df, file_col, label_col, split_col


def _get_feature_cols(feature_df: pd.DataFrame, build_dataset_contract, feature_names_for_sensors) -> List[str]:
    contract = build_dataset_contract("MCC5")
    expected = feature_names_for_sensors(contract.sensor_names(), "C63_no_constant_time")
    missing = [c for c in expected if c not in feature_df.columns]
    if not missing:
        return expected
    fallback = [c for c in feature_df.columns if "__time__" in c or "__wpt__" in c]
    if len(fallback) == 63:
        return fallback
    raise ValueError(f"C63 feature columns not found. expected_missing={missing[:10]}, fallback_n={len(fallback)}")


def _file_meta(feature_df: pd.DataFrame, file_col: str, label_col: str, split_col: str) -> pd.DataFrame:
    concept_cols = [label_col, "speed_condition", "load_condition"]
    missing = [c for c in concept_cols if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing MCC5 concept columns: {missing}")
    cols = [file_col, split_col] + concept_cols
    meta = feature_df[cols].drop_duplicates().copy()
    nunique = meta.groupby(file_col, dropna=False)[cols[1:]].nunique(dropna=False)
    bad = nunique[(nunique > 1).any(axis=1)]
    if len(bad):
        examples = list(bad.index.astype(str)[:10])
        raise ValueError(f"File metadata are not stable within file_col={file_col}. examples={examples}")
    return meta.drop_duplicates(file_col).reset_index(drop=True)


def _build_classifier(name: str, seed: int, inner_n_jobs: int):
    if name == "LightGBM":
        try:
            from lightgbm import LGBMClassifier
        except Exception as exc:
            raise ImportError("LightGBM is not installed. Run: pip install lightgbm") from exc
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multiclass",
            class_weight="balanced",
            random_state=seed,
            n_jobs=inner_n_jobs,
            verbose=-1,
        )
    if name == "SVM_RBF":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=10.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )),
        ])
    if name == "LogisticRegression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0,
                max_iter=5000,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=inner_n_jobs,
                random_state=seed,
            )),
        ])
    raise ValueError(f"Unknown classifier: {name}")


def _classifier_classes(model) -> List[str]:
    if hasattr(model, "classes_"):
        return [str(x) for x in model.classes_]
    if hasattr(model, "named_steps") and "clf" in model.named_steps and hasattr(model.named_steps["clf"], "classes_"):
        return [str(x) for x in model.named_steps["clf"].classes_]
    raise ValueError("Cannot read classifier classes_.")


def _predict_window_bank(
    model,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    labels_all: List[str],
    *,
    file_col: str,
    label_col: str,
    split_col: str,
    classifier: str,
    selector: str,
    fraction: float,
    budget: int,
    repeat_id: int,
    seed: int,
) -> pd.DataFrame:
    X_val = val_df[feature_cols].copy()
    pred = model.predict(X_val).astype(str)
    proba = model.predict_proba(X_val)
    model_classes = _classifier_classes(model)

    rows = val_df[[file_col, split_col, label_col]].copy()
    rows = rows.rename(columns={label_col: "y_true"})
    rows["y_pred"] = pred
    rows["dataset"] = "MCC5"
    rows["protocol"] = "V7_03B_samebudget_selector_comparison_parallel"
    rows["selector"] = selector
    rows["classifier"] = classifier
    rows["model"] = classifier
    rows["fraction"] = float(fraction)
    rows["budget"] = int(budget)
    rows["repeat_id"] = int(repeat_id)
    rows["seed"] = int(seed)
    rows["eval_scope"] = "val"
    rows["window_row_id"] = np.arange(len(rows), dtype=int)

    class_to_idx = {lab: i for i, lab in enumerate(model_classes)}
    for lab in labels_all:
        rows[f"prob__{lab}"] = proba[:, class_to_idx[lab]] if lab in class_to_idx else 0.0

    rows = rows.rename(columns={file_col: "file_key", split_col: "effective_split"})
    return rows


def _selector_call(selector_name: str, funcs: Mapping[str, Any], candidate_pool: pd.DataFrame, budget: int, config, seed: int):
    if selector_name == "random_budget":
        return funcs["select_random_budget"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "label_uniform_random":
        return funcs["select_label_uniform_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "condition_balanced_random":
        return funcs["select_condition_balanced_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "cbi_lucf_v1":
        return funcs["select_cbi_lucf"](candidate_pool, budget, config, seed=seed, u_source="train_pool", alpha=1.0)
    raise ValueError(f"Unsupported selector: {selector_name}")


def _one_task(
    task: Dict[str, Any],
    funcs: Mapping[str, Any],
    train_meta: pd.DataFrame,
    feature_df_trainval: pd.DataFrame,
    val_rows: pd.DataFrame,
    feature_cols: List[str],
    labels_all: List[str],
    cbi_config,
    file_col_raw: str,
    label_col: str,
    split_col_raw: str,
    inner_n_jobs: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    selector = task["selector"]
    classifier = task["classifier"]
    fraction = task["fraction"]
    budget = task["budget"]
    repeat_id = task["repeat_id"]
    seed = task["seed"]

    sel = _selector_call(selector, funcs, train_meta, budget, cbi_config, seed)

    selected = sel.selected.copy()
    selected["selector"] = selector
    selected["fraction"] = float(fraction)
    selected["budget"] = int(budget)
    selected["repeat_id"] = int(repeat_id)
    selected["seed"] = int(seed)

    ssum = dict(sel.support_summary)
    ssum.update({
        "selector": selector,
        "fraction": float(fraction),
        "budget": int(budget),
        "repeat_id": int(repeat_id),
        "seed": int(seed),
    })

    selected_files = set(selected[file_col_raw].astype(str).tolist())
    train_rows = feature_df_trainval.loc[
        feature_df_trainval[split_col_raw].astype(str).isin(["train_pool", "train"])
        & feature_df_trainval[file_col_raw].astype(str).isin(selected_files)
    ].copy()

    X_train = train_rows[feature_cols].copy()
    y_train = train_rows[label_col].astype(str).to_numpy()

    model = _build_classifier(classifier, seed=seed, inner_n_jobs=inner_n_jobs)
    model.fit(X_train, y_train)

    bank = _predict_window_bank(
        model,
        val_rows,
        feature_cols,
        labels_all,
        file_col=file_col_raw,
        label_col=label_col,
        split_col=split_col_raw,
        classifier=classifier,
        selector=selector,
        fraction=float(fraction),
        budget=budget,
        repeat_id=repeat_id,
        seed=seed,
    )
    return bank, selected, ssum


def _make_bsm_summary_by_run(support_summary: pd.DataFrame) -> pd.DataFrame:
    df = support_summary.copy()
    if "selector" not in df.columns and "selector_name" in df.columns:
        df["selector"] = df["selector_name"]
    if "support0_rate" in df.columns and "bsm0_rate" not in df.columns:
        df["bsm0_rate"] = df["support0_rate"]
    if "density_risk_a1p0" not in df.columns:
        for c in ["density_risk_alpha_1", "density_risk_alpha_1p0", "density_risk_alpha_1.0", "density_bsm_alpha_1p0_mean"]:
            if c in df.columns:
                df["density_risk_a1p0"] = df[c]
                break
    if "mean_support_count" not in df.columns:
        for c in ["support_mean", "same_concept_support_mean"]:
            if c in df.columns:
                df["mean_support_count"] = df[c]
                break
    defaults = {
        "bsm0_rate": np.nan,
        "support0_reachable_rate": np.nan,
        "support1_rate": np.nan,
        "support2_rate": np.nan,
        "support_ge3_rate": np.nan,
        "lowcov_le1_rate": np.nan,
        "lowcov_le2_rate": np.nan,
        "mean_support_count": np.nan,
        "density_risk_a1p0": np.nan,
        "label_count_range": np.nan,
    }
    for c, v in defaults.items():
        if c not in df.columns:
            df[c] = v
    keep = ["selector", "fraction", "budget", "repeat_id", "seed"] + list(defaults.keys())
    return df[keep].drop_duplicates(["selector", "fraction", "budget", "repeat_id", "seed"]).copy()


def _mean_std(g: pd.DataFrame, col: str) -> Tuple[float, float]:
    vals = pd.to_numeric(g[col], errors="coerce")
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def _summarize_table(df: pd.DataFrame, group_cols: List[str], value_cols: List[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n_repeats"] = int(g["repeat_id"].nunique()) if "repeat_id" in g.columns else int(len(g))
        for c in value_cols:
            if c in g.columns:
                mean, std = _mean_std(g, c)
                row[f"{c}_mean"] = mean
                row[f"{c}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_metrics_with_bsm(metrics_df: pd.DataFrame, bsm_by_run: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    merge_cols = ["selector", "fraction", "budget", "repeat_id", "seed"]
    merged = metrics_df.merge(
        bsm_by_run,
        on=merge_cols,
        how="left",
        validate="many_to_one",
        suffixes=("", "_bsm"),
    )
    if merged["bsm0_rate"].isna().all():
        raise ValueError("BSM join produced all-NaN bsm0_rate.")
    perf_cols = ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]
    bsm_cols = [
        "bsm0_rate",
        "support0_reachable_rate",
        "support1_rate",
        "support2_rate",
        "support_ge3_rate",
        "lowcov_le1_rate",
        "lowcov_le2_rate",
        "mean_support_count",
        "density_risk_a1p0",
        "label_count_range",
    ]
    summary = _summarize_table(
        merged,
        group_cols=["selector", "classifier", "fraction", "budget"],
        value_cols=perf_cols + bsm_cols,
    )
    summary["bsm_note"] = (
        "lower-is-better: bsm0_rate, support0_reachable_rate, lowcov_le1_rate, "
        "lowcov_le2_rate, density_risk_a1p0, label_count_range; "
        "higher-is-better: mean_support_count, support_ge3_rate"
    )
    return summary, merged


def _df_preview(df: pd.DataFrame, n: int = 20) -> str:
    if df.empty:
        return "_EMPTY_"
    return df.head(n).to_string(index=False)


def _write_readme(path: Path, args: argparse.Namespace, paper_summary: pd.DataFrame, bsm_summary: pd.DataFrame) -> None:
    text = f"""# V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel

## 做什么

MCC5 V7 same-budget selector comparison，并行版本。

外层任务并行：selector × budget × repeat × classifier。  
模型内部建议少开核，避免 oversubscription。

## Parallel settings

```text
parallel_jobs = {args.parallel_jobs}
inner_n_jobs = {args.inner_n_jobs}
backend = {args.backend}
```

## Selectors

```text
{", ".join(args.selectors)}
```

## Classifiers

```text
{", ".join(args.classifiers)}
```

## Fractions

```text
{", ".join(map(str, args.fractions))}
```

## BSM 摘要预览

```text
{_df_preview(bsm_summary, 30)}
```

## Paper summary 预览

```text
{_df_preview(paper_summary, 40)}
```
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--feature_csv", type=str, default=r"data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv")
    parser.add_argument("--split_csv", type=str, default=r"data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv")
    parser.add_argument("--out_dir", type=str, default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.4, 0.6])
    parser.add_argument("--selectors", type=str, nargs="+", default=["random_budget", "label_uniform_random", "condition_balanced_random", "cbi_lucf_v1"])
    parser.add_argument("--classifiers", type=str, nargs="+", default=["LightGBM", "SVM_RBF", "LogisticRegression"])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260514)
    parser.add_argument("--parallel_jobs", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--inner_n_jobs", type=int, default=1)
    parser.add_argument("--backend", type=str, default="loky", choices=["loky", "threading"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    feature_csv = Path(args.feature_csv)
    split_csv = Path(args.split_csv)
    out_dir = Path(args.out_dir)
    if not feature_csv.is_absolute():
        feature_csv = (root / feature_csv).resolve()
    if not split_csv.is_absolute():
        split_csv = (root / split_csv).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if args.smoke:
        args.repeats = 1
        args.fractions = [args.fractions[0]]
        args.classifiers = [args.classifiers[0]]
        args.selectors = args.selectors[:2]
        args.parallel_jobs = min(args.parallel_jobs, 2)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output dir already exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    funcs = _import_v7_common(root)
    feature_df, file_col_raw, label_col, split_col_raw = _load_feature_and_split(feature_csv, split_csv)
    feature_cols = _get_feature_cols(feature_df, funcs["build_dataset_contract"], funcs["feature_names_for_sensors"])
    meta = _file_meta(feature_df, file_col_raw, label_col, split_col_raw)

    train_meta = meta.loc[meta[split_col_raw].astype(str).isin(["train_pool", "train"])].copy()
    val_meta = meta.loc[meta[split_col_raw].astype(str).eq("val")].copy()
    if train_meta.empty or val_meta.empty:
        raise ValueError(f"Empty train/val meta. split counts={meta[split_col_raw].value_counts(dropna=False).to_dict()}")

    labels_all = sorted(train_meta[label_col].astype(str).unique().tolist())
    n_train_files = int(train_meta[file_col_raw].nunique())

    CBIConfig = funcs["CBIConfig"]
    cbi_config = CBIConfig(
        dataset="MCC5",
        file_col=file_col_raw,
        split_col=split_col_raw,
        label_col=label_col,
        concept_cols=(label_col, "speed_condition", "load_condition"),
        speed_col="speed_condition",
        load_col="load_condition",
        allowed_candidate_splits=("train_pool", "train"),
        random_state=args.seed,
    )

    budgets = {}
    for fraction in args.fractions:
        budget = int(round(float(fraction) * n_train_files))
        budget = max(budget, len(labels_all))
        budget = min(budget, n_train_files)
        budgets[float(fraction)] = int(budget)

    tasks = []
    for fraction in args.fractions:
        for repeat_id in range(int(args.repeats)):
            seed = int(args.seed + repeat_id)
            for selector in args.selectors:
                for classifier in args.classifiers:
                    tasks.append({
                        "selector": selector,
                        "classifier": classifier,
                        "fraction": float(fraction),
                        "budget": budgets[float(fraction)],
                        "repeat_id": int(repeat_id),
                        "seed": seed,
                    })

    feature_df_trainval = feature_df.loc[feature_df[split_col_raw].astype(str).isin(["train_pool", "train", "val"])].copy()
    val_rows = feature_df_trainval.loc[feature_df_trainval[split_col_raw].astype(str).eq("val")].copy()

    print(f"Running {len(tasks)} tasks with parallel_jobs={args.parallel_jobs}, inner_n_jobs={args.inner_n_jobs}, backend={args.backend}")

    results = Parallel(n_jobs=int(args.parallel_jobs), backend=args.backend, verbose=10, batch_size=1)(
        delayed(_one_task)(
            task,
            funcs,
            train_meta,
            feature_df_trainval,
            val_rows,
            feature_cols,
            labels_all,
            cbi_config,
            file_col_raw,
            label_col,
            split_col_raw,
            int(args.inner_n_jobs),
        )
        for task in tasks
    )

    prediction_parts = [r[0] for r in results]
    selection_rows = [r[1] for r in results]
    support_rows = [r[2] for r in results]

    prediction_bank = pd.concat(prediction_parts, ignore_index=True) if prediction_parts else pd.DataFrame()
    selected_assignments = pd.concat(selection_rows, ignore_index=True) if selection_rows else pd.DataFrame()
    support_summary = pd.DataFrame(support_rows).drop_duplicates(["selector", "fraction", "budget", "repeat_id", "seed"])

    bsm_by_run = _make_bsm_summary_by_run(support_summary)
    bsm_summary = _summarize_table(
        bsm_by_run,
        group_cols=["selector", "fraction", "budget"],
        value_cols=[
            "bsm0_rate",
            "support0_reachable_rate",
            "support1_rate",
            "support2_rate",
            "support_ge3_rate",
            "lowcov_le1_rate",
            "lowcov_le2_rate",
            "mean_support_count",
            "density_risk_a1p0",
            "label_count_range",
        ],
    )

    EvalConfig = funcs["EvalConfig"]
    evaluate_prediction_bank_by_run = funcs["evaluate_prediction_bank_by_run"]
    save_prediction_bank_eval_result = funcs["save_prediction_bank_eval_result"]

    eval_config = EvalConfig(
        dataset="MCC5",
        file_col="file_key",
        label_col="y_true",
        pred_col="y_pred",
        split_col="effective_split",
        eval_splits=("val",),
        aggregation_method="mean_proba",
    )

    metrics_df, file_predictions, wrong_files, eval_manifest = evaluate_prediction_bank_by_run(
        predictions=prediction_bank,
        config=eval_config,
        input_role="V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel_prediction_bank",
    )

    paper_summary, metric_by_run_with_bsm = _summarize_metrics_with_bsm(metrics_df, bsm_by_run)

    paths: Dict[str, Path] = {
        "selected_assignments": out_dir / "01_selected_assignments.csv",
        "selector_support_summary_raw": out_dir / "02_selector_support_summary_raw.csv",
        "bsm_by_run": out_dir / "03_bsm_by_run.csv",
        "bsm_summary": out_dir / "04_bsm_summary.csv",
        "window_prediction_bank": out_dir / "05_window_prediction_bank.csv",
        "metric_by_run_with_bsm": out_dir / "06_metric_by_run_with_bsm.csv",
        "paper_metric_summary_with_bsm": out_dir / "07_paper_metric_summary_with_bsm.csv",
    }

    selected_assignments.to_csv(paths["selected_assignments"], index=False, encoding="utf-8-sig")
    support_summary.to_csv(paths["selector_support_summary_raw"], index=False, encoding="utf-8-sig")
    bsm_by_run.to_csv(paths["bsm_by_run"], index=False, encoding="utf-8-sig")
    bsm_summary.to_csv(paths["bsm_summary"], index=False, encoding="utf-8-sig")
    prediction_bank.to_csv(paths["window_prediction_bank"], index=False, encoding="utf-8-sig")
    metric_by_run_with_bsm.to_csv(paths["metric_by_run_with_bsm"], index=False, encoding="utf-8-sig")
    paper_summary.to_csv(paths["paper_metric_summary_with_bsm"], index=False, encoding="utf-8-sig")

    eval_out = out_dir / "filelevel_eval"
    eval_paths = save_prediction_bank_eval_result(
        metrics_df=metrics_df,
        file_predictions=file_predictions,
        wrong_files=wrong_files,
        manifest=eval_manifest,
        out_dir=eval_out,
        prefix="08_filelevel_eval",
        summary_group_cols=["selector", "classifier", "fraction", "budget"],
    )
    for k, v in eval_paths.items():
        paths[f"eval_{k}"] = Path(v)

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": str(root),
        "feature_csv": str(feature_csv),
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": str(split_csv),
        "split_csv_sha256": _sha256_file(split_csv),
        "out_dir": str(out_dir),
        "file_col_raw": file_col_raw,
        "label_col": label_col,
        "split_col_raw": split_col_raw,
        "feature_set_name": "C63_no_constant_time",
        "n_feature_cols": len(feature_cols),
        "n_train_pool_files": n_train_files,
        "n_val_files": int(val_meta[file_col_raw].nunique()),
        "fractions": [float(x) for x in args.fractions],
        "selectors": list(args.selectors),
        "classifiers": list(args.classifiers),
        "repeats": int(args.repeats),
        "seed_base": int(args.seed),
        "parallel_jobs": int(args.parallel_jobs),
        "inner_n_jobs": int(args.inner_n_jobs),
        "backend": args.backend,
        "n_tasks": int(len(tasks)),
        "n_prediction_rows": int(len(prediction_bank)),
        "n_metric_runs": int(len(metrics_df)),
        "n_paper_summary_rows": int(len(paper_summary)),
        "same_budget_control": True,
        "n_test_rows_used": 0,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "uses_old_outputs_or_experiments": False,
        "python": sys.version,
        "platform": platform.platform(),
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], args, paper_summary, bsm_summary)

    paths["output_hashes"] = out_dir / "09_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7 03B MCC5 same-budget selector comparison parallel completed.")
    print(f"out_dir={out_dir}")
    print(f"n_tasks={len(tasks)}")
    print(f"n_prediction_rows={len(prediction_bank)}")
    print(f"n_metric_runs={len(metrics_df)}")
    print(f"n_paper_summary_rows={len(paper_summary)}")
    print(f"paper_summary_with_bsm={paths['paper_metric_summary_with_bsm']}")


if __name__ == "__main__":
    main()
