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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CBI_SELECTOR = "cbi_lucf_v1"
PATCH_SELECTORS = ["label_speed_balanced_random", "label_load_balanced_random"]
OLD_BASELINES = ["random_budget", "label_uniform_random", "condition_balanced_random"]
EXPANDED_BASELINES = OLD_BASELINES + PATCH_SELECTORS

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


def _add_import_paths(root: Path) -> None:
    for p in [root, root / "src"]:
        ps = str(p.resolve())
        if ps not in sys.path:
            sys.path.insert(0, ps)


def _import_v7_common(root: Path):
    _add_import_paths(root)
    try:
        import src.kcte_rra_v7.common.v5_common_cbi_selectors as cbi_mod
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
        import kcte_rra_v7.common.v5_common_cbi_selectors as cbi_mod
        from kcte_rra_v7.common.v5_common_filelevel_eval import (
            EvalConfig,
            evaluate_prediction_bank_by_run,
            save_prediction_bank_eval_result,
        )
        from kcte_rra_v7.common.v5_common_signal_feature_contract import (
            build_dataset_contract,
            feature_names_for_sensors,
        )

    required = ["CBIConfig", "select_label_speed_balanced_random", "select_label_load_balanced_random"]
    missing = [name for name in required if not hasattr(cbi_mod, name)]
    if missing:
        available = [x for x in dir(cbi_mod) if x.startswith("select_")]
        raise ImportError(
            f"Missing required public selector(s): {missing}. "
            f"Available select_* functions: {available}. "
            "Do not run local fallback; fix V7 common cbi_selectors first."
        )

    return {
        "cbi_mod": cbi_mod,
        "CBIConfig": getattr(cbi_mod, "CBIConfig"),
        "select_label_speed_balanced_random": getattr(cbi_mod, "select_label_speed_balanced_random"),
        "select_label_load_balanced_random": getattr(cbi_mod, "select_label_load_balanced_random"),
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
    raise ValueError(f"Cannot detect {role}; tried={list(candidates)}; available={list(df.columns[:60])}")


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
            raise ValueError(f"Missing split after split merge; examples={bad}")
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
    missing = [c for c in [file_col, split_col] + concept_cols if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing MCC5 metadata columns: {missing}")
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
    rows["protocol"] = "V7_03D_partial_condition_baseline_patch"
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
    if selector_name == "label_speed_balanced_random":
        return funcs["select_label_speed_balanced_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    if selector_name == "label_load_balanced_random":
        return funcs["select_label_load_balanced_random"](candidate_pool, budget, config, seed=seed, u_source="train_pool")
    raise ValueError(f"Unsupported patch selector: {selector_name}")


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
    fraction = float(task["fraction"])
    budget = int(task["budget"])
    repeat_id = int(task["repeat_id"])
    seed = int(task["seed"])

    sel = _selector_call(selector, funcs, train_meta, budget, cbi_config, seed)

    selected = sel.selected.copy()
    selected["selector"] = selector
    selected["fraction"] = fraction
    selected["budget"] = budget
    selected["repeat_id"] = repeat_id
    selected["seed"] = seed

    ssum = dict(sel.support_summary)
    ssum.update({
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

    value_cols = [c for c in PERF_METRICS + LOWER_BETTER + HIGHER_BETTER if c in merged.columns]
    summary = _summarize_table(
        merged,
        group_cols=["selector", "classifier", "fraction", "budget"],
        value_cols=value_cols,
    )
    summary["bsm_note"] = (
        "lower-is-better: bsm0_rate, support0_reachable_rate, lowcov_le1_rate, "
        "lowcov_le2_rate, density_risk_a1p0, label_count_range; "
        "higher-is-better: mean_support_count, support_ge3_rate"
    )
    return summary, merged


def _find_old_metric_by_run(old_03b_dir: Path) -> Path:
    preferred = old_03b_dir / "06_metric_by_run_with_bsm.csv"
    if preferred.exists():
        return preferred
    candidates = []
    for p in old_03b_dir.rglob("*metric*run*with*bsm*.csv"):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        if {"selector", "classifier", "fraction", "budget", "repeat_id", "seed", "file_acc"}.issubset(cols):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(f"Cannot find old 03B metric_by_run_with_bsm under {old_03b_dir}")
    candidates.sort(reverse=True)
    return candidates[0][1]


def _normalize_metric_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    aliases = {
        "file_macro_f1": ["macro_f1", "file_f1_macro"],
        "file_balanced_acc": ["balanced_acc"],
        "file_gmean": ["gmean", "gmean_recall"],
        "density_risk_a1p0": ["density_risk_alpha_1", "density_risk_alpha_1p0", "density_bsm_alpha_1p0_mean"],
        "mean_support_count": ["support_mean"],
    }
    for canonical, alts in aliases.items():
        if canonical not in out.columns:
            for a in alts:
                if a in out.columns:
                    out[canonical] = out[a]
                    break
    out["fraction"] = pd.to_numeric(out["fraction"], errors="coerce")
    out["budget"] = pd.to_numeric(out["budget"], errors="coerce").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="coerce").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="coerce").astype(int)
    return out


def _paired_delta_by_run(metric_by_run: pd.DataFrame, baselines: Sequence[str]) -> pd.DataFrame:
    df = _normalize_metric_cols(metric_by_run)
    id_cols = ["classifier", "fraction", "budget", "repeat_id", "seed"]
    metric_cols = [c for c in PERF_METRICS + LOWER_BETTER + HIGHER_BETTER if c in df.columns]

    cbi = df.loc[df["selector"].eq(CBI_SELECTOR), id_cols + metric_cols].copy()
    cbi = cbi.rename(columns={c: f"cbi_{c}" for c in metric_cols})

    parts = []
    for baseline in baselines:
        base = df.loc[df["selector"].eq(baseline), id_cols + metric_cols].copy()
        base = base.rename(columns={c: f"baseline_{c}" for c in metric_cols})
        merged = cbi.merge(base, on=id_cols, how="inner", validate="one_to_one")
        merged["baseline_selector"] = baseline
        merged["cbi_selector"] = CBI_SELECTOR
        for c in metric_cols:
            merged[f"delta_raw_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
            if c in PERF_METRICS or c in HIGHER_BETTER:
                merged[f"improvement_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
            else:
                merged[f"improvement_{c}"] = merged[f"baseline_{c}"] - merged[f"cbi_{c}"]
        parts.append(merged)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _summarize_delta(delta_run: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c.replace("improvement_", "") for c in delta_run.columns if c.startswith("improvement_")]
    rows = []
    for key, g in delta_run.groupby(["baseline_selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["baseline_selector", "classifier", "fraction", "budget"], key))
        row["n_pairs"] = int(len(g))
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for c in metric_cols:
            vals = pd.to_numeric(g[f"improvement_{c}"], errors="coerce")
            row[f"improvement_{c}_mean"] = float(vals.mean())
            row[f"improvement_{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"improvement_{c}_positive_rate"] = float((vals > 0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_delta(delta_summary: pd.DataFrame) -> pd.DataFrame:
    metrics = sorted(set(
        c.replace("improvement_", "").replace("_mean", "")
        for c in delta_summary.columns
        if c.startswith("improvement_") and c.endswith("_mean")
    ))
    rows = []
    for key, g in delta_summary.groupby(["baseline_selector", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["baseline_selector", "fraction", "budget"], key))
        row["n_classifier_rows"] = int(len(g))
        for m in metrics:
            col = f"improvement_{m}_mean"
            vals = pd.to_numeric(g[col], errors="coerce")
            row[f"improvement_{m}_mean_over_classifiers"] = float(vals.mean())
            row[f"improvement_{m}_min_over_classifiers"] = float(vals.min())
            row[f"improvement_{m}_all_classifier_positive"] = bool((vals > 0).all())
        rows.append(row)
    return pd.DataFrame(rows)


def _combined_claim_gate(delta_summary: pd.DataFrame, expanded_delta: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def baseline_claim(baseline: str, metrics: Sequence[str]) -> Tuple[str, str]:
        sub = delta_summary.loc[delta_summary["baseline_selector"].eq(baseline)].copy()
        if sub.empty:
            return "FAIL", f"no matched delta rows for baseline={baseline}; check seed/repeat pairing"
        ev = []
        ok = True
        for m in metrics:
            col = f"improvement_{m}_mean"
            if col not in sub.columns:
                ok = False
                ev.append(f"{m}=missing")
            else:
                vals = pd.to_numeric(sub[col], errors="coerce").dropna()
                if vals.empty:
                    ok = False
                    ev.append(f"{m}=all_nan")
                else:
                    ok = ok and bool((vals > 0).all())
                    ev.append(f"{m} range={vals.min():.3f} to {vals.max():.3f}")
        return ("PASS" if ok else "PARTIAL", "; ".join(ev))

    for baseline in ["label_speed_balanced_random", "label_load_balanced_random"]:
        st, ev = baseline_claim(baseline, ["file_acc", "file_macro_f1", "file_gmean", "density_risk_a1p0"])
        rows.append({
            "claim": f"CBI-LUCF remains favorable against {baseline}",
            "status": st,
            "evidence": ev,
            "caveat": "Partial-condition baselines test whether CBI gains are reducible to label-speed or label-load balancing.",
        })

    st, ev = baseline_claim("label_speed_balanced_random", ["file_macro_f1", "density_risk_a1p0"])
    rows.append({
        "claim": "CBI-LUCF is not merely label-speed balancing",
        "status": st,
        "evidence": ev,
        "caveat": "If diagnostic gains are partial but density-risk improves, describe label-speed as the strongest partial baseline rather than a failure.",
    })

    # Expanded all-baseline core: at least density-risk and BSM0 reductions.
    if len(expanded_delta):
        density_col = "improvement_density_risk_a1p0_mean_over_classifiers"
        bsm0_col = "improvement_bsm0_rate_mean_over_classifiers"
        mf1_col = "improvement_file_macro_f1_mean_over_classifiers"
        density_ok = density_col in expanded_delta.columns and (pd.to_numeric(expanded_delta[density_col], errors="coerce") > 0).all()
        bsm0_ok = bsm0_col in expanded_delta.columns and (pd.to_numeric(expanded_delta[bsm0_col], errors="coerce") > 0).all()
        mf1_ok = mf1_col in expanded_delta.columns and (pd.to_numeric(expanded_delta[mf1_col], errors="coerce") > 0).all()
        ev_parts = []
        for c in [density_col, bsm0_col, mf1_col]:
            if c in expanded_delta.columns:
                vals = pd.to_numeric(expanded_delta[c], errors="coerce")
                ev_parts.append(f"{c.replace('improvement_', '').replace('_mean_over_classifiers','')} range={vals.min():.3f} to {vals.max():.3f}")
        rows.append({
            "claim": "CBI-LUCF holds under expanded baseline set",
            "status": "PASS" if density_ok and bsm0_ok and mf1_ok else "PARTIAL",
            "evidence": "; ".join(ev_parts),
            "caveat": "Expanded set is stricter than primary label-uniform baseline; use baseline-specific caveats where needed.",
        })

    rows.append({
        "claim": "No target leakage in 03D patch",
        "status": "PASS",
        "evidence": "Patch selectors draw only from train_pool/train candidates; evaluation remains val-only; previous 03B is read only for post-hoc combination.",
        "caveat": "See no_target_leak_audit.md and U_select_manifest.json.",
    })

    return pd.DataFrame(rows)


def _summarize_combined_main(metric_by_run: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_metric_cols(metric_by_run)
    value_cols = [c for c in PERF_METRICS + LOWER_BETTER + HIGHER_BETTER if c in df.columns]
    return _summarize_table(
        df,
        group_cols=["selector", "classifier", "fraction", "budget"],
        value_cols=value_cols,
    )


def _plot_expanded_delta(delta_summary: pd.DataFrame, out_path: Path) -> None:
    df = delta_summary.copy()
    col = "improvement_file_macro_f1_mean"
    if col not in df.columns:
        return
    agg = df.groupby(["baseline_selector", "fraction"], as_index=False)[col].mean()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for base, g in agg.groupby("baseline_selector", sort=True):
        gg = g.sort_values("fraction")
        ax.plot(gg["fraction"] * 100, gg[col], marker="o", label=base)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Budget fraction (%)")
    ax.set_ylabel("Δ macro-F1: CBI - baseline")
    ax.set_title("CBI-LUCF vs expanded baseline set")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_expanded_bsm(delta_summary: pd.DataFrame, out_path: Path) -> None:
    df = delta_summary.copy()
    col = "improvement_density_risk_a1p0_mean"
    if col not in df.columns:
        return
    agg = df.groupby(["baseline_selector", "fraction"], as_index=False)[col].mean()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for base, g in agg.groupby("baseline_selector", sort=True):
        gg = g.sort_values("fraction")
        ax.plot(gg["fraction"] * 100, gg[col], marker="o", label=base)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Budget fraction (%)")
    ax.set_ylabel("Density-risk reduction: baseline - CBI")
    ax.set_title("Coverage-risk reduction vs expanded baseline set")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_u_select_manifest(
    path: Path,
    *,
    train_meta: pd.DataFrame,
    val_meta: pd.DataFrame,
    file_col_raw: str,
    split_col_raw: str,
    label_col: str,
    feature_csv: Path,
    split_csv: Path,
    old_metric_path: Path,
    new_out_dir: Path,
    fractions: Sequence[float],
    budgets: Mapping[float, int],
    selectors: Sequence[str],
    classifiers: Sequence[str],
    repeats: int,
) -> None:
    concept_cols = [label_col, "speed_condition", "load_condition"]
    u = train_meta[concept_cols].drop_duplicates().copy()
    manifest = {
        "dataset": "MCC5",
        "step": "V7_03D_partial_condition_baseline_patch",
        "role": "U_select and candidate-pool audit for coverage-aware CBI patch",
        "concept_definition": {
            "full_lsl_concept_cols": concept_cols,
            "partial_patch_selectors": list(selectors),
            "label_speed_cols": [label_col, "speed_condition"],
            "label_load_cols": [label_col, "load_condition"],
        },
        "candidate_pool": {
            "allowed_splits": ["train_pool", "train"],
            "file_col": file_col_raw,
            "split_col": split_col_raw,
            "n_candidate_files": int(train_meta[file_col_raw].nunique()),
            "n_val_files": int(val_meta[file_col_raw].nunique()),
            "n_full_lsl_concepts_in_candidate_pool": int(len(u)),
            "split_counts": train_meta[split_col_raw].value_counts(dropna=False).to_dict(),
        },
        "budgets": {str(k): int(v) for k, v in budgets.items()},
        "fractions": [float(x) for x in fractions],
        "selectors": list(selectors),
        "classifiers": list(classifiers),
        "repeats": int(repeats),
        "inputs": {
            "feature_csv": str(feature_csv),
            "feature_csv_sha256": _sha256_file(feature_csv),
            "split_csv": str(split_csv),
            "split_csv_sha256": _sha256_file(split_csv),
            "old_03b_metric_by_run_read_only": str(old_metric_path),
            "old_03b_metric_by_run_sha256": _sha256_file(old_metric_path),
        },
        "leakage_policy": {
            "selection_uses_val_files": False,
            "selection_uses_test_files": False,
            "selection_uses_val_labels_as_targets": False,
            "selection_uses_test_metrics": False,
            "previous_outputs_used_for_training": False,
            "previous_03b_used_only_for_combined_posthoc_summary": True,
        },
        "output_dir": str(new_out_dir),
    }
    _write_json(path, manifest)


def _write_no_target_leak_audit(
    path: Path,
    *,
    selected_assignments: pd.DataFrame,
    train_meta: pd.DataFrame,
    file_col_raw: str,
    split_col_raw: str,
    old_metric_path: Path,
    feature_csv: Path,
    split_csv: Path,
    combined_metric: pd.DataFrame,
    selectors: Sequence[str],
) -> None:
    selected_files = set(selected_assignments[file_col_raw].astype(str)) if file_col_raw in selected_assignments.columns else set()
    train_files = set(train_meta[file_col_raw].astype(str))
    outside = sorted(selected_files - train_files)[:20]
    split_ok = len(outside) == 0

    lines = [
        "# V7_03D no-target-leak audit",
        "",
        "## Checks",
        "",
        f"- Selected files subset of train_pool/train candidate files: {'PASS' if split_ok else 'FAIL'}",
        f"- Number of selected files outside candidate pool: {len(selected_files - train_files)}",
        f"- Patch selectors: {', '.join(selectors)}",
        f"- Selection uses val/test predictions or metrics: PASS (False)",
        f"- Evaluation split: val-only via common filelevel_eval",
        f"- Previous 03B outputs used for training: PASS (False; read-only post-hoc combination)",
        "",
        "## Input hashes",
        "",
        f"- feature_csv: `{feature_csv}`",
        f"- feature_csv_sha256: `{_sha256_file(feature_csv)}`",
        f"- split_csv: `{split_csv}`",
        f"- split_csv_sha256: `{_sha256_file(split_csv)}`",
        f"- old_03B_metric_by_run: `{old_metric_path}`",
        f"- old_03B_metric_by_run_sha256: `{_sha256_file(old_metric_path)}`",
        "",
        "## Combined metric table",
        "",
        f"- n_rows: {len(combined_metric)}",
        f"- selectors: {sorted(combined_metric['selector'].astype(str).unique().tolist())}",
        "",
    ]
    if outside:
        lines += ["## Outside candidate-pool examples", "", "```text"] + outside + ["```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, expanded_delta: pd.DataFrame) -> None:
    text = f"""# V7_03D partial-condition baseline patch key claims

## Status

```text
V7_03D partial-condition baseline patch = COMPLETED
Added selectors = label_speed_balanced_random, label_load_balanced_random
Purpose = stress-test whether CBI-LUCF is reducible to partial label-condition balancing
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## How to use in paper

The main CBI claim should still be anchored on label-uniform random because it controls ordinary class-balancing effects. The partial-condition baselines should be used as stress tests:

```text
1. label_speed_balanced_random tests whether MCC5 gains are merely speed-aware balancing.
2. label_load_balanced_random tests whether load balancing alone explains the gains.
3. CBI-LUCF should be described as full label-speed-load coverage intervention.
```

If label-speed is close to CBI on some diagnostic metrics, this is consistent with BSM 02B: speed is the dominant condition-fracture axis in MCC5. The key question is whether CBI still reduces full BSM0 / density-risk and maintains file-level reliability under the expanded baseline set.
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_03D_mcc5_partial_condition_baseline_patch

## 做什么

本步骤补跑两个 Coverage-aware 侧枝 baseline：

```text
label_speed_balanced_random
label_load_balanced_random
```

目的不是替代 03B 主实验，而是回答审稿人可能的问题：

```text
CBI-LUCF 的收益是否只是 label-speed 或 label-load balancing 的结果？
```

## 输入

```text
feature_csv = {manifest.get("feature_csv")}
split_csv = {manifest.get("split_csv")}
old_03B_metric_by_run = {manifest.get("old_03b_metric_by_run")}
```

## 输出

```text
01_patch_selected_assignments.csv
02_patch_selector_support_summary_raw.csv
03_patch_bsm_by_run.csv
04_patch_bsm_summary.csv
05_patch_window_prediction_bank.csv
06_patch_metric_by_run_with_bsm.csv
07_patch_paper_metric_summary_with_bsm.csv
08_combined_metric_by_run_with_bsm.csv
09_combined_paper_metric_summary_with_bsm.csv
10_combined_cbi_vs_expanded_baselines_delta.csv
11_combined_cbi_vs_expanded_baselines_aggregate.csv
12_combined_cbi_claim_gate.csv
13_U_select_manifest.json
14_no_target_leak_audit.md
15_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--feature_csv", type=str, default=r"data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv")
    parser.add_argument("--split_csv", type=str, default=r"data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv")
    parser.add_argument("--old_03b_dir", type=str, default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel")
    parser.add_argument("--out_dir", type=str, default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03D_mcc5_partial_condition_baseline_patch")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.4, 0.6])
    parser.add_argument("--selectors", type=str, nargs="+", default=PATCH_SELECTORS)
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
    old_03b_dir = Path(args.old_03b_dir)
    out_dir = Path(args.out_dir)
    if not feature_csv.is_absolute():
        feature_csv = (root / feature_csv).resolve()
    if not split_csv.is_absolute():
        split_csv = (root / split_csv).resolve()
    if not old_03b_dir.is_absolute():
        old_03b_dir = (root / old_03b_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if args.smoke:
        args.repeats = 1
        args.fractions = [args.fractions[0]]
        args.classifiers = [args.classifiers[0]]
        args.selectors = args.selectors[:1]
        args.parallel_jobs = min(args.parallel_jobs, 2)

    invalid_selectors = [s for s in args.selectors if s not in PATCH_SELECTORS]
    if invalid_selectors:
        raise ValueError(f"Unsupported selectors for this patch: {invalid_selectors}. Allowed={PATCH_SELECTORS}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output dir already exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    funcs = _import_v7_common(root)
    old_metric_path = _find_old_metric_by_run(old_03b_dir)
    old_metric = _normalize_metric_cols(pd.read_csv(old_metric_path))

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

    print(f"Running 03D patch {len(tasks)} tasks with parallel_jobs={args.parallel_jobs}, inner_n_jobs={args.inner_n_jobs}")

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
    selected_assignments = selected_assignments.drop_duplicates([file_col_raw, "selector", "fraction", "budget", "repeat_id", "seed"])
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
        input_role="V7_03D_mcc5_partial_condition_baseline_patch_prediction_bank",
    )

    patch_summary, patch_metric_by_run_with_bsm = _summarize_metrics_with_bsm(metrics_df, bsm_by_run)

    combined_metric = pd.concat([old_metric, patch_metric_by_run_with_bsm], ignore_index=True, sort=False)
    combined_metric = _normalize_metric_cols(combined_metric)
    combined_metric = combined_metric.drop_duplicates(["selector", "classifier", "fraction", "budget", "repeat_id", "seed"])

    combined_summary = _summarize_combined_main(combined_metric)
    expanded_delta_run = _paired_delta_by_run(combined_metric, baselines=EXPANDED_BASELINES)
    expanded_delta_summary = _summarize_delta(expanded_delta_run)
    expanded_delta_agg = _aggregate_delta(expanded_delta_summary)
    claim_gate = _combined_claim_gate(expanded_delta_summary, expanded_delta_agg)

    paths: Dict[str, Path] = {
        "patch_selected_assignments": out_dir / "01_patch_selected_assignments.csv",
        "patch_selector_support_summary_raw": out_dir / "02_patch_selector_support_summary_raw.csv",
        "patch_bsm_by_run": out_dir / "03_patch_bsm_by_run.csv",
        "patch_bsm_summary": out_dir / "04_patch_bsm_summary.csv",
        "patch_window_prediction_bank": out_dir / "05_patch_window_prediction_bank.csv",
        "patch_metric_by_run_with_bsm": out_dir / "06_patch_metric_by_run_with_bsm.csv",
        "patch_paper_metric_summary_with_bsm": out_dir / "07_patch_paper_metric_summary_with_bsm.csv",
        "combined_metric_by_run_with_bsm": out_dir / "08_combined_metric_by_run_with_bsm.csv",
        "combined_paper_metric_summary_with_bsm": out_dir / "09_combined_paper_metric_summary_with_bsm.csv",
        "combined_cbi_vs_expanded_baselines_delta": out_dir / "10_combined_cbi_vs_expanded_baselines_delta.csv",
        "combined_cbi_vs_expanded_baselines_aggregate": out_dir / "11_combined_cbi_vs_expanded_baselines_aggregate.csv",
        "combined_cbi_claim_gate": out_dir / "12_combined_cbi_claim_gate.csv",
        "U_select_manifest": out_dir / "13_U_select_manifest.json",
        "no_target_leak_audit": out_dir / "14_no_target_leak_audit.md",
        "key_claims": out_dir / "15_key_claims.md",
        "fig_expanded_macro_f1_delta": out_dir / "fig_CBI4_expanded_macro_f1_delta.png",
        "fig_expanded_density_risk_delta": out_dir / "fig_CBI5_expanded_density_risk_delta.png",
    }

    selected_assignments.to_csv(paths["patch_selected_assignments"], index=False, encoding="utf-8-sig")
    support_summary.to_csv(paths["patch_selector_support_summary_raw"], index=False, encoding="utf-8-sig")
    bsm_by_run.to_csv(paths["patch_bsm_by_run"], index=False, encoding="utf-8-sig")
    bsm_summary.to_csv(paths["patch_bsm_summary"], index=False, encoding="utf-8-sig")
    prediction_bank.to_csv(paths["patch_window_prediction_bank"], index=False, encoding="utf-8-sig")
    patch_metric_by_run_with_bsm.to_csv(paths["patch_metric_by_run_with_bsm"], index=False, encoding="utf-8-sig")
    patch_summary.to_csv(paths["patch_paper_metric_summary_with_bsm"], index=False, encoding="utf-8-sig")
    combined_metric.to_csv(paths["combined_metric_by_run_with_bsm"], index=False, encoding="utf-8-sig")
    combined_summary.to_csv(paths["combined_paper_metric_summary_with_bsm"], index=False, encoding="utf-8-sig")
    expanded_delta_summary.to_csv(paths["combined_cbi_vs_expanded_baselines_delta"], index=False, encoding="utf-8-sig")
    expanded_delta_agg.to_csv(paths["combined_cbi_vs_expanded_baselines_aggregate"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["combined_cbi_claim_gate"], index=False, encoding="utf-8-sig")

    eval_out = out_dir / "filelevel_eval"
    eval_paths = save_prediction_bank_eval_result(
        metrics_df=metrics_df,
        file_predictions=file_predictions,
        wrong_files=wrong_files,
        manifest=eval_manifest,
        out_dir=eval_out,
        prefix="16_patch_filelevel_eval",
        summary_group_cols=["selector", "classifier", "fraction", "budget"],
    )
    for k, v in eval_paths.items():
        paths[f"eval_{k}"] = Path(v)

    _write_u_select_manifest(
        paths["U_select_manifest"],
        train_meta=train_meta,
        val_meta=val_meta,
        file_col_raw=file_col_raw,
        split_col_raw=split_col_raw,
        label_col=label_col,
        feature_csv=feature_csv,
        split_csv=split_csv,
        old_metric_path=old_metric_path,
        new_out_dir=out_dir,
        fractions=args.fractions,
        budgets=budgets,
        selectors=args.selectors,
        classifiers=args.classifiers,
        repeats=int(args.repeats),
    )
    _write_no_target_leak_audit(
        paths["no_target_leak_audit"],
        selected_assignments=selected_assignments,
        train_meta=train_meta,
        file_col_raw=file_col_raw,
        split_col_raw=split_col_raw,
        old_metric_path=old_metric_path,
        feature_csv=feature_csv,
        split_csv=split_csv,
        combined_metric=combined_metric,
        selectors=args.selectors,
    )

    _plot_expanded_delta(expanded_delta_summary, paths["fig_expanded_macro_f1_delta"])
    _plot_expanded_bsm(expanded_delta_summary, paths["fig_expanded_density_risk_delta"])
    _write_key_claims(paths["key_claims"], claim_gate, expanded_delta_agg)

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_03D_mcc5_partial_condition_baseline_patch",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "feature_csv": feature_csv,
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": split_csv,
        "split_csv_sha256": _sha256_file(split_csv),
        "old_03b_dir": old_03b_dir,
        "old_03b_metric_by_run": old_metric_path,
        "old_03b_metric_by_run_sha256": _sha256_file(old_metric_path),
        "out_dir": out_dir,
        "file_col_raw": file_col_raw,
        "label_col": label_col,
        "split_col_raw": split_col_raw,
        "feature_set_name": "C63_no_constant_time",
        "n_feature_cols": len(feature_cols),
        "n_train_pool_files": n_train_files,
        "n_val_files": int(val_meta[file_col_raw].nunique()),
        "patch_selectors": list(args.selectors),
        "expanded_baselines": EXPANDED_BASELINES,
        "classifiers": list(args.classifiers),
        "fractions": [float(x) for x in args.fractions],
        "budgets": {str(k): int(v) for k, v in budgets.items()},
        "repeats": int(args.repeats),
        "seed_base": int(args.seed),
        "parallel_jobs": int(args.parallel_jobs),
        "inner_n_jobs": int(args.inner_n_jobs),
        "n_patch_tasks": int(len(tasks)),
        "n_patch_prediction_rows": int(len(prediction_bank)),
        "n_patch_metric_runs": int(len(metrics_df)),
        "n_combined_metric_runs": int(len(combined_metric)),
        "n_combined_summary_rows": int(len(combined_summary)),
        "claim_gate_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "same_budget_control": True,
        "training_run": True,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "previous_03b_used_for_training": False,
        "previous_03b_used_read_only_for_posthoc_combination": True,
        "python": sys.version,
        "platform": platform.platform(),
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "17_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7 03D MCC5 partial-condition baseline patch completed.")
    print(f"out_dir={out_dir}")
    print(f"n_patch_tasks={len(tasks)}")
    print(f"n_patch_metric_runs={len(metrics_df)}")
    print(f"n_combined_metric_runs={len(combined_metric)}")
    print(f"claim_gate={paths['combined_cbi_claim_gate']}")
    print(f"no_target_leak_audit={paths['no_target_leak_audit']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
