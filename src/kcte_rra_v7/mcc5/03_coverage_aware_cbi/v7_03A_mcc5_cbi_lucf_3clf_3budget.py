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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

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
        from src.kcte_rra_v7.common.v5_common_cbi_selectors import CBIConfig, select_cbi_lucf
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
        from kcte_rra_v7.common.v5_common_cbi_selectors import CBIConfig, select_cbi_lucf
        from kcte_rra_v7.common.v5_common_filelevel_eval import (
            EvalConfig,
            evaluate_prediction_bank_by_run,
            save_prediction_bank_eval_result,
        )
        from kcte_rra_v7.common.v5_common_signal_feature_contract import (
            build_dataset_contract,
            feature_names_for_sensors,
        )
    return CBIConfig, select_cbi_lucf, EvalConfig, evaluate_prediction_bank_by_run, save_prediction_bank_eval_result, build_dataset_contract, feature_names_for_sensors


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


def _output_hashes(paths: Dict[str, Path]) -> pd.DataFrame:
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
    return _detect_col(
        df,
        ["file_key", "record_id", "relative_path", "source_relative_path", "file_name", "filename"],
        "file_col",
    )


def _detect_split_col(df: pd.DataFrame) -> str:
    return _detect_col(df, ["effective_split", "fixed_split", "split", "data_split"], "split_col")


def _load_feature_and_split(root: Path, feature_csv: Path, split_csv: Path) -> Tuple[pd.DataFrame, str, str, str]:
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
        keep = [split_file_col, raw_split_col]
        split_use = split_df[keep].drop_duplicates(split_file_col).copy()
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
    meta = meta.drop_duplicates(file_col).reset_index(drop=True)
    return meta


def _build_classifier(name: str, seed: int, n_jobs: int):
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
            n_jobs=n_jobs,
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
                n_jobs=n_jobs,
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
    X_val = val_df[feature_cols].to_numpy(dtype=float)
    pred = model.predict(X_val).astype(str)
    proba = model.predict_proba(X_val)
    model_classes = _classifier_classes(model)

    rows = val_df[[file_col, split_col, label_col]].copy()
    rows = rows.rename(columns={label_col: "y_true"})
    rows["y_pred"] = pred
    rows["dataset"] = "MCC5"
    rows["protocol"] = "V7_CBI_LUCF_3CLF_3BUDGET"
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
        if lab in class_to_idx:
            rows[f"prob__{lab}"] = proba[:, class_to_idx[lab]]
        else:
            rows[f"prob__{lab}"] = 0.0
    rows = rows.rename(columns={file_col: "file_key", split_col: "effective_split"})
    return rows


def _summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["selector", "classifier", "fraction", "budget"]
    metric_cols = ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]
    rows = []
    for key, g in metrics_df.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_repeats"] = int(g["repeat_id"].nunique()) if "repeat_id" in g.columns else int(len(g))
        for c in metric_cols:
            if c in g.columns:
                row[f"{c}_mean"] = float(pd.to_numeric(g[c], errors="coerce").mean())
                row[f"{c}_std"] = float(pd.to_numeric(g[c], errors="coerce").std(ddof=1)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _write_readme(path: Path, args: argparse.Namespace, summary: pd.DataFrame) -> None:
    lines = [
        "# V7 MCC5 CBI-LUCF three classifiers × three budgets",
        "",
        "## 做什么",
        "",
        "使用 V7 common 函数重跑 MCC5：CBI-LUCF selected files，在 20% / 40% / 60% 训练文件预算下训练三个传统分类器，并统一输出 file-level metrics。",
        "",
        "## 分类器",
        "",
        "```text",
        "LightGBM",
        "SVM_RBF",
        "LogisticRegression",
        "```",
        "",
        "## 四个核心评价分",
        "",
        "```text",
        "file_acc",
        "file_macro_f1",
        "file_balanced_acc",
        "file_gmean",
        "```",
        "",
        "同时保留 `n_wrong_files`，越小越好。",
        "",
        "## 预算比例",
        "",
        "```text",
        "0.2, 0.4, 0.6",
        "```",
        "",
        "预算按 train_pool 文件数计算：`budget = round(fraction × n_train_pool_files)`。",
        "",
        "## 输入",
        "",
        "```text",
        f"feature_csv = {args.feature_csv}",
        f"split_csv = {args.split_csv}",
        "```",
        "",
        "## 输出",
        "",
        "```text",
        f"out_dir = {args.out_dir}",
        "```",
        "",
        "## 结果摘要",
        "",
        summary.to_markdown(index=False) if len(summary) else "_No summary generated._",
        "",
        "## 注意",
        "",
        "本步骤不使用 test 训练、不使用 test 选择、不使用旧 outputs / experiments 作为正式输入。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--feature_csv", type=str, default=r"data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv")
    parser.add_argument("--split_csv", type=str, default=r"data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv")
    parser.add_argument("--out_dir", type=str, default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03A_mcc5_cbi_lucf_3clf_3budget")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.4, 0.6])
    parser.add_argument("--classifiers", type=str, nargs="+", default=["LightGBM", "SVM_RBF", "LogisticRegression"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260514)
    parser.add_argument("--n_jobs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    args.feature_csv = str((root / args.feature_csv).resolve() if not Path(args.feature_csv).is_absolute() else Path(args.feature_csv).resolve())
    args.split_csv = str((root / args.split_csv).resolve() if not Path(args.split_csv).is_absolute() else Path(args.split_csv).resolve())
    args.out_dir = str((root / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir).resolve())

    if args.smoke:
        args.repeats = min(args.repeats, 1)

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output dir already exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    (
        CBIConfig,
        select_cbi_lucf,
        EvalConfig,
        evaluate_prediction_bank_by_run,
        save_prediction_bank_eval_result,
        build_dataset_contract,
        feature_names_for_sensors,
    ) = _import_v7_common(root)

    feature_csv = Path(args.feature_csv)
    split_csv = Path(args.split_csv)
    feature_df, file_col_raw, label_col, split_col_raw = _load_feature_and_split(root, feature_csv, split_csv)
    feature_cols = _get_feature_cols(feature_df, build_dataset_contract, feature_names_for_sensors)
    meta = _file_meta(feature_df, file_col_raw, label_col, split_col_raw)

    train_meta = meta.loc[meta[split_col_raw].astype(str).isin(["train_pool", "train"])].copy()
    val_meta = meta.loc[meta[split_col_raw].astype(str).eq("val")].copy()
    if train_meta.empty or val_meta.empty:
        raise ValueError(f"Empty train/val meta. split counts={meta[split_col_raw].value_counts(dropna=False).to_dict()}")

    labels_all = sorted(train_meta[label_col].astype(str).unique().tolist())
    n_train_files = int(train_meta[file_col_raw].nunique())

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

    prediction_parts: List[pd.DataFrame] = []
    selection_rows: List[pd.DataFrame] = []
    support_rows: List[Dict[str, Any]] = []

    for fraction in args.fractions:
        budget = int(round(float(fraction) * n_train_files))
        budget = max(budget, len(labels_all))
        budget = min(budget, n_train_files)

        for repeat_id in range(int(args.repeats)):
            seed = int(args.seed + repeat_id)
            sel = select_cbi_lucf(
                candidate_pool=train_meta,
                budget=budget,
                config=cbi_config,
                seed=seed,
                u_source="train_pool",
                alpha=1.0,
            )

            selected = sel.selected.copy()
            selected["fraction"] = float(fraction)
            selected["budget"] = int(budget)
            selected["repeat_id"] = int(repeat_id)
            selected["seed"] = int(seed)
            selection_rows.append(selected)

            ssum = dict(sel.support_summary)
            ssum.update({
                "fraction": float(fraction),
                "budget": int(budget),
                "repeat_id": int(repeat_id),
                "seed": int(seed),
                "selector": "cbi_lucf_v1",
            })
            support_rows.append(ssum)

            selected_files = set(selected[file_col_raw].astype(str).tolist())
            train_rows = feature_df.loc[
                feature_df[split_col_raw].astype(str).isin(["train_pool", "train"])
                & feature_df[file_col_raw].astype(str).isin(selected_files)
            ].copy()
            val_rows = feature_df.loc[feature_df[split_col_raw].astype(str).eq("val")].copy()

            X_train = train_rows[feature_cols].to_numpy(dtype=float)
            y_train = train_rows[label_col].astype(str).to_numpy()

            for classifier in args.classifiers:
                model = _build_classifier(classifier, seed=seed, n_jobs=int(args.n_jobs))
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
                    selector="cbi_lucf_v1",
                    fraction=float(fraction),
                    budget=budget,
                    repeat_id=repeat_id,
                    seed=seed,
                )
                prediction_parts.append(bank)

    prediction_bank = pd.concat(prediction_parts, ignore_index=True) if prediction_parts else pd.DataFrame()
    selected_assignments = pd.concat(selection_rows, ignore_index=True) if selection_rows else pd.DataFrame()
    support_summary = pd.DataFrame(support_rows)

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
        input_role="V7_MCC5_CBI_LUCF_3CLF_3BUDGET_prediction_bank",
    )

    summary = _summarize_metrics(metrics_df)

    paths: Dict[str, Path] = {}
    paths["selected_assignments"] = out_dir / "01_cbi_lucf_selected_assignments.csv"
    paths["selector_support_summary"] = out_dir / "02_cbi_lucf_support_summary.csv"
    paths["window_prediction_bank"] = out_dir / "03_window_prediction_bank.csv"
    paths["paper_metric_summary"] = out_dir / "04_paper_metric_summary.csv"

    selected_assignments.to_csv(paths["selected_assignments"], index=False, encoding="utf-8-sig")
    support_summary.to_csv(paths["selector_support_summary"], index=False, encoding="utf-8-sig")
    prediction_bank.to_csv(paths["window_prediction_bank"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["paper_metric_summary"], index=False, encoding="utf-8-sig")

    eval_out = out_dir / "filelevel_eval"
    eval_paths = save_prediction_bank_eval_result(
        metrics_df=metrics_df,
        file_predictions=file_predictions,
        wrong_files=wrong_files,
        manifest=eval_manifest,
        out_dir=eval_out,
        prefix="05_filelevel_eval",
        summary_group_cols=["selector", "classifier", "fraction", "budget"],
    )
    for k, v in eval_paths.items():
        paths[f"eval_{k}"] = Path(v)

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_03A_mcc5_cbi_lucf_3clf_3budget",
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
        "classifiers": list(args.classifiers),
        "repeats": int(args.repeats),
        "seed_base": int(args.seed),
        "n_jobs": int(args.n_jobs),
        "selector": "cbi_lucf_v1",
        "four_scores": ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean"],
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
    _write_readme(paths["README"], args, summary)

    paths["output_hashes"] = out_dir / "06_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7 MCC5 CBI-LUCF 3 classifiers × 3 budgets completed.")
    print(f"out_dir={out_dir}")
    print(f"n_prediction_rows={len(prediction_bank)}")
    print(f"n_metric_runs={len(metrics_df)}")
    print(f"summary={paths['paper_metric_summary']}")


if __name__ == "__main__":
    main()
