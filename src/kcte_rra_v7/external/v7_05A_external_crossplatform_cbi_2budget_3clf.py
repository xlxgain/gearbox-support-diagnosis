#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression


PERF_METRICS = ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean"]
LOWER_BETTER = [
    "n_wrong_files",
    "bsm0_rate",
    "support0_reachable_rate",
    "lowcov_le1_rate",
    "lowcov_le2_rate",
    "density_risk_a1p0",
    "label_count_range",
]
HIGHER_BETTER = ["mean_support_count", "support_ge3_rate"]


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    feature_csv: str
    split_csv: str
    label_col: str
    condition_cols: Tuple[str, ...]
    speed_col: Optional[str]
    load_col: Optional[str]
    file_col_candidates: Tuple[str, ...]
    split_file_col_candidates: Tuple[str, ...]
    feature_set_name: str
    output_name: str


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
            select_label_speed_balanced_random,
            select_label_load_balanced_random,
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
            select_label_speed_balanced_random,
            select_label_load_balanced_random,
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
        "select_label_speed_balanced_random": select_label_speed_balanced_random,
        "select_label_load_balanced_random": select_label_load_balanced_random,
        "select_cbi_lucf": select_cbi_lucf,
        "EvalConfig": EvalConfig,
        "evaluate_prediction_bank_by_run": evaluate_prediction_bank_by_run,
        "save_prediction_bank_eval_result": save_prediction_bank_eval_result,
        "build_dataset_contract": build_dataset_contract,
        "feature_names_for_sensors": feature_names_for_sensors,
    }


def _dataset_spec(dataset: str) -> DatasetSpec:
    key = dataset.strip().lower()
    if key == "aalto":
        return DatasetSpec(
            dataset="Aalto",
            feature_csv=r"data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\C63_no_constant_time.csv",
            split_csv="",
            label_col="label_detail",
            condition_cols=("speed_condition", "load_condition"),
            speed_col="speed_condition",
            load_col="load_condition",
            file_col_candidates=("relative_path", "source_relative_path", "record_id", "file_key"),
            split_file_col_candidates=("relative_path", "source_relative_path", "record_id", "file_key"),
            feature_set_name="C63_no_constant_time__main_acc_top3_v5_00M",
            output_name="Aalto",
        )
    if key == "paderborn":
        return DatasetSpec(
            dataset="Paderborn",
            feature_csv=r"data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv",
            split_csv=r"data\kcte_rra_v5\Paderborn\02_splits\paderborn_fixed_split_assignments.csv",
            label_col="label_family4",
            condition_cols=("condition_id",),
            speed_col=None,
            load_col=None,
            file_col_candidates=("record_id", "file_key", "relative_path", "source_relative_path"),
            split_file_col_candidates=("record_id", "file_key", "relative_path", "bearing_code"),
            feature_set_name="C63_native_time_wpt_w8192_s8192_SIGNAL_OK",
            output_name="Paderborn",
        )
    raise ValueError(f"Unsupported dataset={dataset}. Use Aalto and/or Paderborn.")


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


def _first_existing_col(df: pd.DataFrame, candidates: Sequence[str], role: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot detect {role}. candidates={list(candidates)}, columns_preview={list(df.columns[:80])}")


def _detect_split_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["effective_split", "fixed_split", "split", "data_split"]:
        if c in df.columns:
            return c
    return None


def _load_feature_table(root: Path, spec: DatasetSpec) -> Tuple[pd.DataFrame, str, str, str, Path, Optional[Path]]:
    feature_csv = Path(spec.feature_csv)
    if not feature_csv.is_absolute():
        feature_csv = (root / feature_csv).resolve()
    if not feature_csv.exists():
        raise FileNotFoundError(f"{spec.dataset} feature_csv not found: {feature_csv}")

    feature_df = pd.read_csv(feature_csv)
    file_col = _first_existing_col(feature_df, spec.file_col_candidates, f"{spec.dataset} file_col")

    label_col = spec.label_col
    if label_col not in feature_df.columns:
        label_col = _first_existing_col(feature_df, [spec.label_col, "label", "fault_label", "label_detail", "label_family4"], f"{spec.dataset} label_col")

    split_col = _detect_split_col(feature_df)
    split_csv_path: Optional[Path] = None

    if split_col is None:
        if not spec.split_csv:
            raise ValueError(f"{spec.dataset} feature table has no split column and no split_csv is configured.")
        split_csv_path = Path(spec.split_csv)
        if not split_csv_path.is_absolute():
            split_csv_path = (root / split_csv_path).resolve()
        if not split_csv_path.exists():
            raise FileNotFoundError(f"{spec.dataset} split_csv not found: {split_csv_path}")

        split_df = pd.read_csv(split_csv_path)
        split_col_raw = _detect_split_col(split_df)
        if split_col_raw is None:
            raise ValueError(f"{spec.dataset} split csv has no split column: {split_csv_path}")

        # Try direct file key first. If Paderborn split is bearing-code based, merge by bearing_code.
        feature_split_key = None
        split_split_key = None

        for c in spec.split_file_col_candidates:
            if c in feature_df.columns and c in split_df.columns:
                feature_split_key = c
                split_split_key = c
                break

        if feature_split_key is None:
            # Allow bearing_code split table when feature has bearing_code.
            if "bearing_code" in feature_df.columns and "bearing_code" in split_df.columns:
                feature_split_key = "bearing_code"
                split_split_key = "bearing_code"
            else:
                fcols = [c for c in spec.split_file_col_candidates if c in feature_df.columns]
                scols = [c for c in spec.split_file_col_candidates if c in split_df.columns]
                raise ValueError(f"Cannot find split merge key for {spec.dataset}. feature_keys={fcols}, split_keys={scols}")

        split_use = split_df[[split_split_key, split_col_raw]].drop_duplicates(split_split_key).copy()
        if split_split_key != feature_split_key:
            split_use = split_use.rename(columns={split_split_key: feature_split_key})
        split_use = split_use.rename(columns={split_col_raw: "effective_split"})
        feature_df = feature_df.merge(split_use, on=feature_split_key, how="left", validate="many_to_one")
        if feature_df["effective_split"].isna().any():
            bad = feature_df.loc[feature_df["effective_split"].isna(), [file_col, feature_split_key]].head(10).to_dict("records")
            raise ValueError(f"{spec.dataset} missing split after merge. examples={bad}")
        split_col = "effective_split"
    else:
        if split_col != "effective_split":
            feature_df["effective_split"] = feature_df[split_col].astype(str)
            split_col = "effective_split"

    feature_df[split_col] = feature_df[split_col].astype(str)
    return feature_df, file_col, label_col, split_col, feature_csv, split_csv_path


def _get_feature_cols(feature_df: pd.DataFrame, spec: DatasetSpec, funcs: Mapping[str, Any], file_col: str, label_col: str, split_col: str) -> List[str]:
    try:
        contract = funcs["build_dataset_contract"](spec.dataset)
        expected = funcs["feature_names_for_sensors"](contract.sensor_names(), "C63_no_constant_time")
        missing = [c for c in expected if c not in feature_df.columns]
        if not missing:
            return expected
    except Exception:
        expected = []

    meta_cols = {
        file_col,
        label_col,
        split_col,
        "effective_split",
        "fixed_split",
        "split",
        "data_split",
        "file_name",
        "filename",
        "relative_path",
        "source_relative_path",
        "record_id",
        "bearing_code",
        "dataset",
        "label",
        "fault_label",
        "label_detail",
        "label_family4",
        "condition_id",
        "speed_condition",
        "load_condition",
        "concept_main_condition",
        "label_speed_load",
        "window_index",
        "window_index_in_record",
        "window_start",
        "window_end",
        "start",
        "end",
    }
    numeric_cols = []
    for c in feature_df.columns:
        if c in meta_cols:
            continue
        if pd.api.types.is_numeric_dtype(feature_df[c]):
            numeric_cols.append(c)

    # Prefer canonical-looking feature columns.
    canonical = [c for c in numeric_cols if "__time__" in c or "__wpt__" in c]
    if len(canonical) == 63:
        return canonical
    if len(numeric_cols) == 63:
        return numeric_cols
    if len(canonical) >= 63:
        return canonical[:63]

    raise ValueError(
        f"{spec.dataset} cannot determine 63 feature columns. "
        f"expected_missing_preview={expected[:5] if expected else []}, canonical_n={len(canonical)}, numeric_n={len(numeric_cols)}"
    )


def _file_meta(feature_df: pd.DataFrame, spec: DatasetSpec, file_col: str, label_col: str, split_col: str) -> pd.DataFrame:
    cols = [file_col, split_col, label_col] + list(spec.condition_cols)
    missing = [c for c in cols if c not in feature_df.columns]
    if missing:
        raise ValueError(f"{spec.dataset} missing required file metadata columns: {missing}")

    meta = feature_df[cols].drop_duplicates().copy()
    nunique = meta.groupby(file_col, dropna=False)[[split_col, label_col] + list(spec.condition_cols)].nunique(dropna=False)
    bad = nunique[(nunique > 1).any(axis=1)]
    if len(bad):
        examples = list(map(str, list(bad.index[:10])))
        raise ValueError(f"{spec.dataset} metadata are not stable within file_col={file_col}. examples={examples}")
    return meta.drop_duplicates(file_col).reset_index(drop=True)


def _build_cbi_config(spec: DatasetSpec, funcs: Mapping[str, Any], file_col: str, label_col: str, split_col: str, seed: int):
    CBIConfig = funcs["CBIConfig"]
    dataset_name = "Aalto_3012Hz" if spec.dataset.lower() == "aalto" else spec.dataset
    allow_basename = file_col.lower() in {"file_name", "filename", "basename"}
    return CBIConfig(
        dataset=dataset_name,
        file_col=file_col,
        split_col=split_col,
        label_col=label_col,
        concept_cols=(label_col, *spec.condition_cols),
        speed_col=spec.speed_col,
        load_col=spec.load_col,
        allowed_candidate_splits=("train_pool", "train"),
        random_state=seed,
        allow_basename_file_col=allow_basename,
    )


def _allowed_selectors(spec: DatasetSpec, selector_mode: str) -> List[str]:
    base = ["random_budget", "label_uniform_random", "cbi_lucf_v1"]
    if selector_mode == "minimal":
        return base
    if selector_mode == "expanded":
        out = ["random_budget", "label_uniform_random"]
        if spec.speed_col and spec.load_col:
            out.append("condition_balanced_random")
        if spec.speed_col:
            out.append("label_speed_balanced_random")
        if spec.load_col:
            out.append("label_load_balanced_random")
        out.append("cbi_lucf_v1")
        return out
    raise ValueError(f"Unknown selector_mode={selector_mode}")


def _selector_call(selector_name: str, funcs: Mapping[str, Any], candidate_pool: pd.DataFrame, budget: int, config, seed: int):
    if selector_name == "random_budget":
        return funcs["select_random_budget"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "label_uniform_random":
        return funcs["select_label_uniform_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "condition_balanced_random":
        return funcs["select_condition_balanced_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "label_speed_balanced_random":
        return funcs["select_label_speed_balanced_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "label_load_balanced_random":
        return funcs["select_label_load_balanced_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "cbi_lucf_v1":
        return funcs["select_cbi_lucf"](candidate_pool, budget, config, seed=seed, u_source="train_pool", alpha=1.0)
    raise ValueError(f"Unsupported selector={selector_name}")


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
    raise ValueError(f"Unknown classifier={name}")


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
    spec: DatasetSpec,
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

    cols = [file_col, split_col, label_col] + [c for c in spec.condition_cols if c in val_df.columns]
    rows = val_df[cols].copy()
    rows = rows.rename(columns={label_col: "y_true"})
    rows["y_pred"] = pred
    rows["dataset"] = spec.dataset
    rows["protocol"] = "V7_05A_external_crossplatform_cbi_2budget_3clf"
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


def _one_task(
    task: Dict[str, Any],
    funcs: Mapping[str, Any],
    spec: DatasetSpec,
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
    fraction = float(task["fraction"])
    budget = int(task["budget"])
    repeat_id = int(task["repeat_id"])
    seed = int(task["seed"])

    sel = _selector_call(selector, funcs, train_meta, budget, cbi_config, seed)

    selected = sel.selected.copy()
    selected["dataset"] = spec.dataset
    selected["selector"] = selector
    selected["fraction"] = fraction
    selected["budget"] = budget
    selected["repeat_id"] = repeat_id
    selected["seed"] = seed

    ssum = dict(sel.support_summary)
    ssum.update({
        "dataset": spec.dataset,
        "selector": selector,
        "fraction": fraction,
        "budget": budget,
        "repeat_id": repeat_id,
        "seed": seed,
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
        spec=spec,
        file_col=file_col_raw,
        label_col=label_col,
        split_col=split_col_raw,
        classifier=classifier,
        selector=selector,
        fraction=fraction,
        budget=budget,
        repeat_id=repeat_id,
        seed=seed,
    )
    return bank, selected, ssum


def _make_bsm_summary_by_run(support_summary: pd.DataFrame) -> pd.DataFrame:
    df = support_summary.copy()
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

    keep = ["dataset", "selector", "fraction", "budget", "repeat_id", "seed"] + list(defaults.keys())
    return df[keep].drop_duplicates(["dataset", "selector", "fraction", "budget", "repeat_id", "seed"]).copy()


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
    merge_cols = ["dataset", "selector", "fraction", "budget", "repeat_id", "seed"]
    merged = metrics_df.merge(
        bsm_by_run,
        on=merge_cols,
        how="left",
        validate="many_to_one",
        suffixes=("", "_bsm"),
    )
    if merged["bsm0_rate"].isna().all():
        raise ValueError("BSM join produced all-NaN bsm0_rate.")

    value_cols = [c for c in PERF_METRICS + LOWER_BETTER + HIGHER_BETTER if c in merged.columns]
    summary = _summarize_table(
        merged,
        group_cols=["dataset", "selector", "classifier", "fraction", "budget"],
        value_cols=value_cols,
    )
    summary["bsm_note"] = (
        "lower-is-better: bsm0_rate, support0_reachable_rate, lowcov_le1_rate, "
        "lowcov_le2_rate, density_risk_a1p0, label_count_range; "
        "higher-is-better: mean_support_count, support_ge3_rate"
    )
    return summary, merged


def _paired_delta_by_run(metric_by_run: pd.DataFrame, baseline: str = "label_uniform_random") -> pd.DataFrame:
    df = metric_by_run.copy()
    id_cols = ["dataset", "classifier", "fraction", "budget", "repeat_id", "seed"]
    metric_cols = [c for c in PERF_METRICS + LOWER_BETTER + HIGHER_BETTER if c in df.columns]

    cbi = df.loc[df["selector"].eq("cbi_lucf_v1"), id_cols + metric_cols].copy()
    cbi = cbi.rename(columns={c: f"cbi_{c}" for c in metric_cols})
    base = df.loc[df["selector"].eq(baseline), id_cols + metric_cols].copy()
    base = base.rename(columns={c: f"baseline_{c}" for c in metric_cols})
    merged = cbi.merge(base, on=id_cols, how="inner", validate="one_to_one")
    merged["baseline_selector"] = baseline
    merged["cbi_selector"] = "cbi_lucf_v1"

    for c in metric_cols:
        merged[f"delta_raw_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
        if c in PERF_METRICS or c in HIGHER_BETTER:
            merged[f"improvement_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
        else:
            merged[f"improvement_{c}"] = merged[f"baseline_{c}"] - merged[f"cbi_{c}"]
    return merged


def _summarize_delta(delta_run: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c.replace("improvement_", "") for c in delta_run.columns if c.startswith("improvement_")]
    rows = []
    for key, g in delta_run.groupby(["dataset", "baseline_selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["dataset", "baseline_selector", "classifier", "fraction", "budget"], key))
        row["n_pairs"] = int(len(g))
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for c in metric_cols:
            vals = pd.to_numeric(g[f"improvement_{c}"], errors="coerce")
            row[f"improvement_{c}_mean"] = float(vals.mean())
            row[f"improvement_{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"improvement_{c}_positive_rate"] = float((vals > 0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _claim_gate(delta_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if delta_summary.empty or "dataset" not in delta_summary.columns:
        return pd.DataFrame([{
            "dataset": "UNKNOWN",
            "claim": "CBI-LUCF external paired-delta claim gate",
            "status": "FAIL",
            "evidence": "empty delta_summary; check that smoke/full run includes both cbi_lucf_v1 and label_uniform_random with matched dataset/classifier/fraction/budget/repeat_id/seed",
            "caveat": "This is a protocol assembly failure, not a scientific result."
        }])
    for dataset, g in delta_summary.groupby("dataset", sort=True):
        def ok(metric: str) -> bool:
            col = f"improvement_{metric}_mean"
            return col in g.columns and bool((pd.to_numeric(g[col], errors="coerce") > 0).all())

        def r(metric: str) -> str:
            col = f"improvement_{metric}_mean"
            if col not in g.columns:
                return "missing"
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            if vals.empty:
                return "all_nan"
            return f"{vals.min():.3f} to {vals.max():.3f}"

        rows.append({
            "dataset": dataset,
            "claim": "CBI-LUCF improves file-level reliability over label-uniform random at equal budget",
            "status": "PASS" if ok("file_macro_f1") and ok("file_gmean") else "PARTIAL",
            "evidence": f"Δmacro-F1={r('file_macro_f1')}; ΔG-mean={r('file_gmean')}; Δfile_acc={r('file_acc')}",
            "caveat": "External datasets are cross-platform support; do not overclaim SOTA.",
        })
        rows.append({
            "dataset": dataset,
            "claim": "CBI-LUCF reduces BSM blind/density risk over label-uniform random",
            "status": "PASS" if ok("bsm0_rate") and ok("density_risk_a1p0") else "PARTIAL",
            "evidence": f"BSM0 reduction={r('bsm0_rate')}; density-risk reduction={r('density_risk_a1p0')}",
            "caveat": "BSM0/density-risk are lower-is-better; positive improvement means baseline minus CBI.",
        })
        rows.append({
            "dataset": dataset,
            "claim": "CBI-LUCF does not rely on label-count sacrifice",
            "status": "PASS" if ok("label_count_range") or r("label_count_range") == "0.000 to 0.000" else "REVIEW",
            "evidence": f"label-count-range improvement={r('label_count_range')}",
            "caveat": "If REVIEW, inspect per-label recall before writing strong no-sacrifice claim.",
        })
    return pd.DataFrame(rows)


def _run_dataset(
    *,
    spec: DatasetSpec,
    root: Path,
    funcs: Mapping[str, Any],
    args: argparse.Namespace,
    out_root: Path,
) -> Dict[str, Any]:
    dataset_out = out_root / spec.output_name
    dataset_out.mkdir(parents=True, exist_ok=True)

    feature_df, file_col_raw, label_col, split_col_raw, feature_csv, split_csv = _load_feature_table(root, spec)
    feature_cols = _get_feature_cols(feature_df, spec, funcs, file_col_raw, label_col, split_col_raw)
    meta = _file_meta(feature_df, spec, file_col_raw, label_col, split_col_raw)

    if spec.dataset == "Aalto" and file_col_raw == "file_key":
        raise ValueError(
            "Aalto file_col resolved to file_key, but contract audit showed file_key is not stable. "
            "Use relative_path as audited file-level ID."
        )

    train_meta = meta.loc[meta[split_col_raw].astype(str).isin(["train_pool", "train"])].copy()
    val_meta = meta.loc[meta[split_col_raw].astype(str).eq("val")].copy()
    if train_meta.empty or val_meta.empty:
        raise ValueError(f"{spec.dataset} empty train/val meta. split_counts={meta[split_col_raw].value_counts(dropna=False).to_dict()}")

    labels_all = sorted(train_meta[label_col].astype(str).unique().tolist())
    n_train_files = int(train_meta[file_col_raw].nunique())

    cbi_config = _build_cbi_config(spec, funcs, file_col_raw, label_col, split_col_raw, int(args.seed))
    selectors = _allowed_selectors(spec, args.selector_mode)

    budgets: Dict[float, int] = {}
    for fraction in args.fractions:
        budget = int(round(float(fraction) * n_train_files))
        budget = max(budget, len(labels_all))
        budget = min(budget, n_train_files)
        budgets[float(fraction)] = int(budget)

    tasks = []
    for fraction in args.fractions:
        for repeat_id in range(int(args.repeats)):
            seed = int(args.seed + repeat_id)
            for selector in selectors:
                for classifier in args.classifiers:
                    tasks.append({
                        "dataset": spec.dataset,
                        "selector": selector,
                        "classifier": classifier,
                        "fraction": float(fraction),
                        "budget": budgets[float(fraction)],
                        "repeat_id": int(repeat_id),
                        "seed": seed,
                    })

    if args.smoke:
        # Smoke must still include random / label-uniform / CBI so paired-delta and claim-gate can run.
        # args.smoke already reduces repeats=1, fractions=first, classifiers=first in main().
        # Do not slice to only the first task.
        pass

    feature_df_trainval = feature_df.loc[feature_df[split_col_raw].astype(str).isin(["train_pool", "train", "val"])].copy()
    val_rows = feature_df_trainval.loc[feature_df_trainval[split_col_raw].astype(str).eq("val")].copy()

    print(f"[{spec.dataset}] running {len(tasks)} tasks; selectors={selectors}; budgets={budgets}; val_files={val_meta[file_col_raw].nunique()}")

    results = Parallel(n_jobs=int(args.parallel_jobs), backend=args.backend, verbose=10, batch_size=1)(
        delayed(_one_task)(
            task,
            funcs,
            spec,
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

    prediction_bank = pd.concat([r[0] for r in results], ignore_index=True) if results else pd.DataFrame()
    selected_assignments = pd.concat([r[1] for r in results], ignore_index=True) if results else pd.DataFrame()
    support_summary = pd.DataFrame([r[2] for r in results]).drop_duplicates(["dataset", "selector", "fraction", "budget", "repeat_id", "seed"])

    bsm_by_run = _make_bsm_summary_by_run(support_summary)
    bsm_summary = _summarize_table(
        bsm_by_run,
        group_cols=["dataset", "selector", "fraction", "budget"],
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
    eval_config = EvalConfig(
        dataset=spec.dataset,
        file_col="file_key",
        label_col="y_true",
        pred_col="y_pred",
        split_col="effective_split",
        eval_splits=("val",),
        aggregation_method="mean_proba",
    )
    metrics_df, file_predictions, wrong_files, eval_manifest = funcs["evaluate_prediction_bank_by_run"](
        predictions=prediction_bank,
        config=eval_config,
        input_role=f"V7_05A_{spec.dataset}_external_crossplatform_prediction_bank",
    )
    metrics_df["dataset"] = spec.dataset

    paper_summary, metric_by_run_with_bsm = _summarize_metrics_with_bsm(metrics_df, bsm_by_run)
    delta_run = _paired_delta_by_run(metric_by_run_with_bsm, baseline="label_uniform_random")
    delta_summary = _summarize_delta(delta_run)
    claim_gate = _claim_gate(delta_summary)

    paths: Dict[str, Path] = {
        "selected_assignments": dataset_out / "01_selected_assignments.csv",
        "selector_support_summary_raw": dataset_out / "02_selector_support_summary_raw.csv",
        "bsm_by_run": dataset_out / "03_bsm_by_run.csv",
        "bsm_summary": dataset_out / "04_bsm_summary.csv",
        "window_prediction_bank": dataset_out / "05_window_prediction_bank.csv",
        "metric_by_run_with_bsm": dataset_out / "06_metric_by_run_with_bsm.csv",
        "paper_metric_summary_with_bsm": dataset_out / "07_paper_metric_summary_with_bsm.csv",
        "cbi_vs_label_uniform_delta_by_run": dataset_out / "08_cbi_vs_label_uniform_delta_by_run.csv",
        "cbi_vs_label_uniform_delta_summary": dataset_out / "09_cbi_vs_label_uniform_delta_summary.csv",
        "external_claim_gate": dataset_out / "10_external_claim_gate.csv",
    }

    selected_assignments.to_csv(paths["selected_assignments"], index=False, encoding="utf-8-sig")
    support_summary.to_csv(paths["selector_support_summary_raw"], index=False, encoding="utf-8-sig")
    bsm_by_run.to_csv(paths["bsm_by_run"], index=False, encoding="utf-8-sig")
    bsm_summary.to_csv(paths["bsm_summary"], index=False, encoding="utf-8-sig")
    prediction_bank.to_csv(paths["window_prediction_bank"], index=False, encoding="utf-8-sig")
    metric_by_run_with_bsm.to_csv(paths["metric_by_run_with_bsm"], index=False, encoding="utf-8-sig")
    paper_summary.to_csv(paths["paper_metric_summary_with_bsm"], index=False, encoding="utf-8-sig")
    delta_run.to_csv(paths["cbi_vs_label_uniform_delta_by_run"], index=False, encoding="utf-8-sig")
    delta_summary.to_csv(paths["cbi_vs_label_uniform_delta_summary"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["external_claim_gate"], index=False, encoding="utf-8-sig")

    eval_out = dataset_out / "filelevel_eval"
    eval_paths = funcs["save_prediction_bank_eval_result"](
        metrics_df=metrics_df,
        file_predictions=file_predictions,
        wrong_files=wrong_files,
        manifest=eval_manifest,
        out_dir=eval_out,
        prefix="11_filelevel_eval",
        summary_group_cols=["dataset", "selector", "classifier", "fraction", "budget"],
    )
    for k, v in eval_paths.items():
        paths[f"eval_{k}"] = Path(v)

    # Audits.
    u_manifest = {
        "dataset": spec.dataset,
        "step": "V7_05A_external_crossplatform_cbi_2budget_3clf",
        "role": "external cross-platform CBI/BSM validation",
        "feature_csv": str(feature_csv),
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": str(split_csv) if split_csv else "",
        "split_csv_sha256": _sha256_file(split_csv) if split_csv else "",
        "file_col": file_col_raw,
        "label_col": label_col,
        "split_col": split_col_raw,
        "condition_cols": list(spec.condition_cols),
        "feature_set_name": spec.feature_set_name,
        "n_feature_cols": int(len(feature_cols)),
        "n_train_pool_files": int(train_meta[file_col_raw].nunique()),
        "n_val_files": int(val_meta[file_col_raw].nunique()),
        "n_labels": int(train_meta[label_col].nunique()),
        "n_concepts_train_pool": int(train_meta[[label_col, *spec.condition_cols]].drop_duplicates().shape[0]),
        "fractions": [float(x) for x in args.fractions],
        "budgets": {str(k): int(v) for k, v in budgets.items()},
        "selectors": selectors,
        "classifiers": list(args.classifiers),
        "repeats": int(args.repeats),
        "seed_base": int(args.seed),
        "U_select_source": "train_pool",
        "selection_uses_val_or_test": False,
        "test_used_for_selection": False,
        "test_used_for_training": False,
        "test_used_for_tuning": False,
    }
    paths["U_select_manifest"] = dataset_out / "12_U_select_manifest.json"
    _write_json(paths["U_select_manifest"], u_manifest)

    selected_files = set(selected_assignments[file_col_raw].astype(str)) if file_col_raw in selected_assignments.columns else set()
    train_files = set(train_meta[file_col_raw].astype(str))
    outside = sorted(selected_files - train_files)
    audit_lines = [
        f"# {spec.dataset} V7_05A no-target-leak audit",
        "",
        f"- selected_files_subset_of_train_pool: {'PASS' if not outside else 'FAIL'}",
        f"- n_selected_files_outside_train_pool: {len(outside)}",
        "- selection uses val/test metrics: PASS (False)",
        "- evaluation split: val-only",
        "- test used for selection/training/tuning: PASS (False)",
        f"- feature_csv_sha256: `{_sha256_file(feature_csv)}`",
        f"- split_csv_sha256: `{_sha256_file(split_csv) if split_csv else ''}`",
        "",
    ]
    if outside[:20]:
        audit_lines += ["## Outside examples", "", "```text", *outside[:20], "```"]
    paths["no_target_leak_audit"] = dataset_out / "13_no_target_leak_audit.md"
    paths["no_target_leak_audit"].write_text("\n".join(audit_lines), encoding="utf-8")

    paths["output_hashes"] = dataset_out / "14_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    return {
        "dataset": spec.dataset,
        "out_dir": str(dataset_out),
        "paths": {k: str(v) for k, v in paths.items()},
        "n_tasks": len(tasks),
        "n_metric_runs": int(len(metrics_df)),
        "n_prediction_rows": int(len(prediction_bank)),
        "n_summary_rows": int(len(paper_summary)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "selectors": selectors,
        "budgets": budgets,
        "feature_csv": str(feature_csv),
        "split_csv": str(split_csv) if split_csv else "",
        "n_train_pool_files": int(train_meta[file_col_raw].nunique()),
        "n_val_files": int(val_meta[file_col_raw].nunique()),
        "n_feature_cols": int(len(feature_cols)),
    }


def _write_combined_outputs(out_root: Path, dataset_results: List[Dict[str, Any]]) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    metric_parts = []
    summary_parts = []
    delta_parts = []
    claim_parts = []
    bsm_parts = []

    for res in dataset_results:
        p = res["paths"]
        metric_parts.append(pd.read_csv(p["metric_by_run_with_bsm"]))
        summary_parts.append(pd.read_csv(p["paper_metric_summary_with_bsm"]))
        delta_parts.append(pd.read_csv(p["cbi_vs_label_uniform_delta_summary"]))
        claim_parts.append(pd.read_csv(p["external_claim_gate"]))
        bsm_parts.append(pd.read_csv(p["bsm_summary"]))

    combined_metric = pd.concat(metric_parts, ignore_index=True, sort=False)
    combined_summary = pd.concat(summary_parts, ignore_index=True, sort=False)
    combined_delta = pd.concat(delta_parts, ignore_index=True, sort=False)
    combined_claim = pd.concat(claim_parts, ignore_index=True, sort=False)
    combined_bsm = pd.concat(bsm_parts, ignore_index=True, sort=False)

    paths["combined_metric_by_run_with_bsm"] = out_root / "01_combined_metric_by_run_with_bsm.csv"
    paths["combined_paper_metric_summary_with_bsm"] = out_root / "02_combined_paper_metric_summary_with_bsm.csv"
    paths["combined_cbi_vs_label_uniform_delta_summary"] = out_root / "03_combined_cbi_vs_label_uniform_delta_summary.csv"
    paths["combined_bsm_summary"] = out_root / "04_combined_bsm_summary.csv"
    paths["combined_external_claim_gate"] = out_root / "05_combined_external_claim_gate.csv"

    combined_metric.to_csv(paths["combined_metric_by_run_with_bsm"], index=False, encoding="utf-8-sig")
    combined_summary.to_csv(paths["combined_paper_metric_summary_with_bsm"], index=False, encoding="utf-8-sig")
    combined_delta.to_csv(paths["combined_cbi_vs_label_uniform_delta_summary"], index=False, encoding="utf-8-sig")
    combined_bsm.to_csv(paths["combined_bsm_summary"], index=False, encoding="utf-8-sig")
    combined_claim.to_csv(paths["combined_external_claim_gate"], index=False, encoding="utf-8-sig")

    key_claims = [
        "# V7_05A external cross-platform CBI/BSM validation",
        "",
        "## Status",
        "",
        "```text",
        "External datasets: Aalto + Paderborn",
        "Budgets: 20%, 40%",
        "Repeats: 20",
        "Classifiers: LightGBM, SVM_RBF, LogisticRegression",
        "Main selector: cbi_lucf_v1",
        "Primary baseline: label_uniform_random",
        "BSM metrics: included in all metric summaries",
        "```",
        "",
        "## Claim gate",
        "",
        combined_claim.to_markdown(index=False),
        "",
        "## Use in paper",
        "",
        "Use this as cross-platform external support, not as a replacement for the MCC5 main evidence chain. If any classifier/dataset row is PARTIAL, report it as directional external support rather than forcing a universal claim.",
        "",
    ]
    paths["key_claims"] = out_root / "06_key_claims.md"
    paths["key_claims"].write_text("\n".join(key_claims), encoding="utf-8")

    paths["output_hashes"] = out_root / "07_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--datasets", type=str, nargs="+", default=["Aalto", "Paderborn"])
    parser.add_argument("--out_dir", type=str, default=r"outputs\kcte_rra_v7\external_support\main\results\V7_05A_external_crossplatform_cbi_2budget_3clf")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.4])
    parser.add_argument("--classifiers", type=str, nargs="+", default=["LightGBM", "SVM_RBF", "LogisticRegression"])
    parser.add_argument("--selector_mode", type=str, default="minimal", choices=["minimal", "expanded"])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260514)
    parser.add_argument("--parallel_jobs", type=int, default=min(10, os.cpu_count() or 1))
    parser.add_argument("--inner_n_jobs", type=int, default=1)
    parser.add_argument("--backend", type=str, default="loky", choices=["loky", "threading"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = (root / out_root).resolve()

    if args.smoke:
        args.repeats = 1
        args.fractions = [args.fractions[0]]
        args.classifiers = [args.classifiers[0]]
        args.parallel_jobs = min(int(args.parallel_jobs), 2)

    if out_root.exists() and any(out_root.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_root}. Use --overwrite.")
    out_root.mkdir(parents=True, exist_ok=True)

    funcs = _import_v7_common(root)
    specs = [_dataset_spec(d) for d in args.datasets]

    dataset_results = []
    for spec in specs:
        res = _run_dataset(spec=spec, root=root, funcs=funcs, args=args, out_root=out_root)
        dataset_results.append(res)

    combined_paths = _write_combined_outputs(out_root, dataset_results)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_05A_external_crossplatform_cbi_2budget_3clf",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": str(root),
        "out_dir": str(out_root),
        "datasets": [r["dataset"] for r in dataset_results],
        "dataset_results": dataset_results,
        "fractions": [float(x) for x in args.fractions],
        "classifiers": list(args.classifiers),
        "selector_mode": args.selector_mode,
        "repeats": int(args.repeats),
        "seed_base": int(args.seed),
        "parallel_jobs": int(args.parallel_jobs),
        "inner_n_jobs": int(args.inner_n_jobs),
        "combined_paths": {k: str(v) for k, v in combined_paths.items()},
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "training_run": True,
        "feature_extraction_done": False,
        "split_created": False,
        "claim_role": "cross-platform external support for BSM/CBI under same-budget small-file setting",
        "python": sys.version,
        "platform": platform.platform(),
    }
    manifest_path = out_root / "run_manifest.json"
    _write_json(manifest_path, manifest)

    print("PASS: V7_05A external cross-platform CBI/BSM validation completed.")
    print(f"out_dir={out_root}")
    for r in dataset_results:
        print(f"{r['dataset']}: n_tasks={r['n_tasks']}, n_metric_runs={r['n_metric_runs']}, n_prediction_rows={r['n_prediction_rows']}, status_counts={r['claim_status_counts']}")
    print(f"combined_claim_gate={combined_paths['combined_external_claim_gate']}")
    print(f"key_claims={combined_paths['key_claims']}")


if __name__ == "__main__":
    main()
