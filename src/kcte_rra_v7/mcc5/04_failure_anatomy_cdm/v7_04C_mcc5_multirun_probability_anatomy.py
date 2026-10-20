#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_04A_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank"
DEFAULT_04B_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04B_mcc5_error_concentration_negative_controls"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy"

PRIMARY_SELECTORS = ["random_budget", "label_uniform_random", "cbi_lucf_v1"]
PRIMARY_TRANSITIONS = ["random_to_label_uniform", "label_uniform_to_cbi", "random_to_cbi"]

STATE_ORDER = ["rescued", "persistent_wrong", "regressed", "stable_correct"]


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


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = (root / path).resolve()
    return path


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    return pd.read_csv(path)


def _detect_file_col(df: pd.DataFrame) -> str:
    for c in ["file_key", "file_name", "record_id", "relative_path", "source_relative_path", "filename"]:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["file", "record", "relative", "source"]) and df[c].nunique(dropna=False) > 1:
            return c
    raise ValueError(f"Cannot detect file-level id column. columns={list(df.columns[:80])}")


def _normalize_file_state(df: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = df.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        file_col, "selector", "classifier", "fraction", "budget", "repeat_id", "seed",
        "correct", "wrong", "y_true", "y_pred",
        "label_8class", "speed_condition", "load_condition",
        "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "support_bucket", "density_risk_a1p0",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"file_state missing columns: {missing}")

    out[file_col] = out[file_col].astype(str)
    out["selector"] = out["selector"].astype(str)
    out["classifier"] = out["classifier"].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    out["correct"] = pd.to_numeric(out["correct"], errors="raise").astype(int)
    out["wrong"] = pd.to_numeric(out["wrong"], errors="raise").astype(int)
    for c in ["label_8class", "speed_condition", "load_condition", "y_true", "y_pred", "support_bucket"]:
        out[c] = out[c].astype(str)
    for c in ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _normalize_transition_bank(df: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = df.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        file_col, "transition", "left_selector", "right_selector", "classifier", "fraction", "budget", "repeat_id", "seed",
        "left_wrong", "right_wrong", "left_correct", "right_correct", "transition_state", "delta_correct",
        "label_8class", "speed_condition", "load_condition",
        "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "support_bucket", "density_risk_a1p0",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"transition_bank missing columns: {missing}")
    out[file_col] = out[file_col].astype(str)
    for c in ["transition", "left_selector", "right_selector", "classifier", "transition_state", "label_8class", "speed_condition", "load_condition", "support_bucket"]:
        out[c] = out[c].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    for c in ["left_wrong", "right_wrong", "left_correct", "right_correct", "delta_correct", "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _file_correct_probability_by_selector(file_state: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    group_cols = ["selector", "classifier", "fraction", "budget", file_col]
    meta_cols = ["y_true", "label_8class", "speed_condition", "load_condition"]
    risk_cols = ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]
    for key, g in file_state.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        for c in meta_cols:
            row[c] = g[c].astype(str).iloc[0]
        row["n_repeats"] = int(g["repeat_id"].nunique())
        row["p_correct"] = float(g["correct"].mean())
        row["p_wrong"] = float(g["wrong"].mean())
        row["n_correct"] = int(g["correct"].sum())
        row["n_wrong"] = int(g["wrong"].sum())
        for c in risk_cols:
            row[f"{c}_mean"] = float(pd.to_numeric(g[c], errors="coerce").mean())
        # Use modal bucket for interpretability.
        row["support_bucket_mode"] = g["support_bucket"].mode().iloc[0] if len(g["support_bucket"].mode()) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def _selector_probability_wide(prob: pd.DataFrame, file_col: str) -> pd.DataFrame:
    id_cols = ["classifier", "fraction", "budget", file_col]
    meta_cols = ["y_true", "label_8class", "speed_condition", "load_condition"]
    frames = []
    for selector in PRIMARY_SELECTORS:
        sub = prob.loc[prob["selector"].eq(selector)].copy()
        keep = id_cols + meta_cols + ["n_repeats", "p_correct", "p_wrong", "same_concept_support_mean", "bsm0_mean", "lowcov_le1_mean", "lowcov_le2_mean", "density_risk_a1p0_mean", "support_bucket_mode"]
        keep = [c for c in keep if c in sub.columns]
        sub = sub[keep].copy()
        rename = {
            "n_repeats": f"{selector}_n_repeats",
            "p_correct": f"{selector}_p_correct",
            "p_wrong": f"{selector}_p_wrong",
            "same_concept_support_mean": f"{selector}_support_mean",
            "bsm0_mean": f"{selector}_bsm0_mean",
            "lowcov_le1_mean": f"{selector}_lowcov_le1_mean",
            "lowcov_le2_mean": f"{selector}_lowcov_le2_mean",
            "density_risk_a1p0_mean": f"{selector}_density_risk_mean",
            "support_bucket_mode": f"{selector}_support_bucket_mode",
        }
        sub = sub.rename(columns=rename)
        # Keep meta only for first frame to avoid suffix mess.
        if frames:
            sub = sub.drop(columns=[c for c in meta_cols if c in sub.columns], errors="ignore")
        frames.append(sub)

    if not frames:
        return pd.DataFrame()

    wide = frames[0]
    for sub in frames[1:]:
        wide = wide.merge(sub, on=id_cols, how="outer", validate="one_to_one")

    if "random_budget_p_correct" in wide.columns and "label_uniform_random_p_correct" in wide.columns:
        wide["delta_p_correct_random_to_label_uniform"] = wide["label_uniform_random_p_correct"] - wide["random_budget_p_correct"]
    if "label_uniform_random_p_correct" in wide.columns and "cbi_lucf_v1_p_correct" in wide.columns:
        wide["delta_p_correct_label_uniform_to_cbi"] = wide["cbi_lucf_v1_p_correct"] - wide["label_uniform_random_p_correct"]
    if "random_budget_p_correct" in wide.columns and "cbi_lucf_v1_p_correct" in wide.columns:
        wide["delta_p_correct_random_to_cbi"] = wide["cbi_lucf_v1_p_correct"] - wide["random_budget_p_correct"]
    return wide


def _file_transition_probability(transition_bank: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget", file_col]
    meta_cols = ["label_8class", "speed_condition", "load_condition"]
    risk_cols = ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]
    for key, g in transition_bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        for c in meta_cols:
            row[c] = g[c].astype(str).iloc[0]
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for state in STATE_ORDER:
            row[f"p_{state}"] = float(g["transition_state"].eq(state).mean())
            row[f"n_{state}"] = int(g["transition_state"].eq(state).sum())
        row["mean_delta_correct"] = float(pd.to_numeric(g["delta_correct"], errors="coerce").mean())
        for c in risk_cols:
            row[f"{c}_mean_left"] = float(pd.to_numeric(g[c], errors="coerce").mean())
        row["support_bucket_mode_left"] = g["support_bucket"].mode().iloc[0] if len(g["support_bucket"].mode()) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def _transition_state_probability_summary(trans_prob: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget"]
    for key, g in trans_prob.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_files"] = int(len(g))
        row["mean_p_rescued"] = float(g["p_rescued"].mean())
        row["mean_p_persistent_wrong"] = float(g["p_persistent_wrong"].mean())
        row["mean_p_regressed"] = float(g["p_regressed"].mean())
        row["mean_p_stable_correct"] = float(g["p_stable_correct"].mean())
        row["mean_delta_correct"] = float(g["mean_delta_correct"].mean())
        row["n_files_rescue_prob_ge_0p5"] = int((g["p_rescued"] >= 0.5).sum())
        row["n_files_persistent_wrong_prob_ge_0p5"] = int((g["p_persistent_wrong"] >= 0.5).sum())
        row["n_files_regressed_prob_ge_0p5"] = int((g["p_regressed"] >= 0.5).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _quantile_bin(s: pd.Series, q: int = 4) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce")
    if vals.nunique(dropna=True) < 2:
        return pd.Series(["all"] * len(vals), index=s.index)
    return pd.qcut(vals.rank(method="first"), q=q, labels=[f"Q{i+1}" for i in range(q)], duplicates="drop").astype(str)


def _rescue_enrichment_by_risk(trans_prob: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget"]

    for key, g0 in trans_prob.groupby(group_cols, dropna=False, sort=True):
        g = g0.copy()
        g["density_risk_quantile"] = _quantile_bin(g["density_risk_a1p0_mean_left"], q=4)
        g["support_bin"] = g["support_bucket_mode_left"].astype(str)

        for bin_col in ["support_bin", "density_risk_quantile"]:
            for bin_val, gg in g.groupby(bin_col, dropna=False, sort=True):
                row = dict(zip(group_cols, key))
                row["risk_partition"] = bin_col
                row["risk_bin"] = str(bin_val)
                row["n_files"] = int(len(gg))
                row["mean_p_rescued"] = float(gg["p_rescued"].mean())
                row["mean_p_persistent_wrong"] = float(gg["p_persistent_wrong"].mean())
                row["mean_p_regressed"] = float(gg["p_regressed"].mean())
                row["mean_delta_correct"] = float(gg["mean_delta_correct"].mean())
                row["mean_left_support"] = float(pd.to_numeric(gg["same_concept_support_mean_left"], errors="coerce").mean())
                row["mean_left_density_risk"] = float(pd.to_numeric(gg["density_risk_a1p0_mean_left"], errors="coerce").mean())
                rows.append(row)
    return pd.DataFrame(rows)


def _dynamic_file_classes(trans_prob: pd.DataFrame) -> pd.DataFrame:
    out = trans_prob.copy()

    def classify(row: pd.Series) -> str:
        vals = {
            "stable_rescued": row.get("p_rescued", 0),
            "stable_persistent_wrong": row.get("p_persistent_wrong", 0),
            "stable_regressed": row.get("p_regressed", 0),
            "stable_correct": row.get("p_stable_correct", 0),
        }
        best = max(vals, key=vals.get)
        if vals[best] >= 0.5:
            return best
        if row.get("mean_delta_correct", 0) > 0.15:
            return "probabilistic_improved"
        if row.get("mean_delta_correct", 0) < -0.15:
            return "probabilistic_regressed"
        return "unstable_mixed"

    out["dynamic_class"] = out.apply(classify, axis=1)
    out["high_risk_left"] = (
        (pd.to_numeric(out["bsm0_mean_left"], errors="coerce") > 0)
        | (pd.to_numeric(out["lowcov_le1_mean_left"], errors="coerce") > 0)
        | (pd.to_numeric(out["density_risk_a1p0_mean_left"], errors="coerce") >= pd.to_numeric(out["density_risk_a1p0_mean_left"], errors="coerce").quantile(0.75))
    ).astype(int)
    return out


def _dynamic_class_summary(dynamic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget", "dynamic_class"]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_files"] = int(len(g))
        row["mean_p_rescued"] = float(g["p_rescued"].mean())
        row["mean_p_persistent_wrong"] = float(g["p_persistent_wrong"].mean())
        row["mean_p_regressed"] = float(g["p_regressed"].mean())
        row["mean_delta_correct"] = float(g["mean_delta_correct"].mean())
        row["high_risk_left_rate"] = float(g["high_risk_left"].mean())
        row["mean_left_support"] = float(pd.to_numeric(g["same_concept_support_mean_left"], errors="coerce").mean())
        row["mean_left_density_risk"] = float(pd.to_numeric(g["density_risk_a1p0_mean_left"], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _label_speed_load_transition_summary(dynamic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "classifier", "fraction", "budget", "label_8class", "speed_condition", "load_condition"]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["concept_lsl"] = f"{row['label_8class']}|{row['speed_condition']}|{row['load_condition']}"
        row["n_files"] = int(len(g))
        row["mean_p_rescued"] = float(g["p_rescued"].mean())
        row["mean_p_persistent_wrong"] = float(g["p_persistent_wrong"].mean())
        row["mean_p_regressed"] = float(g["p_regressed"].mean())
        row["mean_delta_correct"] = float(g["mean_delta_correct"].mean())
        row["mean_left_support"] = float(pd.to_numeric(g["same_concept_support_mean_left"], errors="coerce").mean())
        row["mean_left_density_risk"] = float(pd.to_numeric(g["density_risk_a1p0_mean_left"], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or len(np.unique(score)) < 2:
        return np.nan
    return float(roc_auc_score(y, score))


def _safe_ap(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, score))


def _probability_risk_association(dynamic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget"]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_files"] = int(len(g))
        density = pd.to_numeric(g["density_risk_a1p0_mean_left"], errors="coerce").to_numpy(dtype=float)
        support = pd.to_numeric(g["same_concept_support_mean_left"], errors="coerce").to_numpy(dtype=float)
        low1 = pd.to_numeric(g["lowcov_le1_mean_left"], errors="coerce").to_numpy(dtype=float)
        for target in ["p_rescued", "p_persistent_wrong", "p_regressed", "mean_delta_correct"]:
            vals = pd.to_numeric(g[target], errors="coerce").to_numpy(dtype=float)
            if len(np.unique(density[np.isfinite(density)])) > 1 and len(np.unique(vals[np.isfinite(vals)])) > 1:
                r, p = spearmanr(density, vals, nan_policy="omit")
                row[f"spearman_density_vs_{target}"] = float(r)
                row[f"spearman_density_vs_{target}_p"] = float(p)
            else:
                row[f"spearman_density_vs_{target}"] = np.nan
                row[f"spearman_density_vs_{target}_p"] = np.nan
            if len(np.unique(support[np.isfinite(support)])) > 1 and len(np.unique(vals[np.isfinite(vals)])) > 1:
                r, p = spearmanr(support, vals, nan_policy="omit")
                row[f"spearman_support_vs_{target}"] = float(r)
                row[f"spearman_support_vs_{target}_p"] = float(p)
            else:
                row[f"spearman_support_vs_{target}"] = np.nan
                row[f"spearman_support_vs_{target}_p"] = np.nan

        # Binary event screens.
        for event_name, event_col in [
            ("rescued_ge_0p5", "p_rescued"),
            ("persistent_wrong_ge_0p5", "p_persistent_wrong"),
            ("regressed_ge_0p5", "p_regressed"),
        ]:
            y = (pd.to_numeric(g[event_col], errors="coerce") >= 0.5).astype(int).to_numpy()
            row[f"auc_density_for_{event_name}"] = _safe_auc(y, density)
            row[f"ap_density_for_{event_name}"] = _safe_ap(y, density)
            row[f"auc_lowcov_le1_for_{event_name}"] = _safe_auc(y, low1)
        rows.append(row)
    return pd.DataFrame(rows)


def _prepare_regression_data(dynamic: pd.DataFrame, transition: str) -> pd.DataFrame:
    sub = dynamic.loc[dynamic["transition"].astype(str).eq(transition)].copy()
    if sub.empty:
        return sub
    sub["label_8class"] = sub["label_8class"].astype(str)
    sub["speed_condition"] = sub["speed_condition"].astype(str)
    sub["load_condition"] = sub["load_condition"].astype(str)
    sub["classifier"] = sub["classifier"].astype(str)
    sub["fraction_str"] = sub["fraction"].map(lambda x: f"{float(x):.1f}")
    sub["target_rescued_ge_0p5"] = (pd.to_numeric(sub["p_rescued"], errors="coerce") >= 0.5).astype(int)
    sub["target_persistent_wrong_ge_0p5"] = (pd.to_numeric(sub["p_persistent_wrong"], errors="coerce") >= 0.5).astype(int)
    sub["target_regressed_ge_0p5"] = (pd.to_numeric(sub["p_regressed"], errors="coerce") >= 0.5).astype(int)
    sub["risk_density"] = pd.to_numeric(sub["density_risk_a1p0_mean_left"], errors="coerce").fillna(0.0)
    sub["risk_support"] = pd.to_numeric(sub["same_concept_support_mean_left"], errors="coerce").fillna(0.0)
    sub["risk_lowcov_le1"] = pd.to_numeric(sub["lowcov_le1_mean_left"], errors="coerce").fillna(0.0)
    sub["risk_lowcov_le2"] = pd.to_numeric(sub["lowcov_le2_mean_left"], errors="coerce").fillna(0.0)
    sub["risk_inverse_support"] = 1.0 / (1.0 + sub["risk_support"].astype(float))
    return sub


def _make_preprocessor(include_risk: bool) -> Tuple[ColumnTransformer, List[str], List[str]]:
    cat_cols = ["label_8class", "speed_condition", "load_condition", "classifier", "fraction_str"]
    num_cols = []
    if include_risk:
        num_cols = ["risk_density", "risk_lowcov_le1", "risk_lowcov_le2", "risk_inverse_support"]
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)]
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    return ColumnTransformer(transformers), cat_cols, num_cols


def _cv_logistic_eval(sub: pd.DataFrame, target_col: str, include_risk: bool, file_col: str, seed: int) -> Dict[str, float]:
    y = sub[target_col].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "ap": np.nan, "log_loss": np.nan}
    pre, cat_cols, num_cols = _make_preprocessor(include_risk=include_risk)
    X = sub[cat_cols + num_cols].copy()
    groups = sub[file_col].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        return {"auc": np.nan, "ap": np.nan, "log_loss": np.nan}

    proba = np.full(len(sub), np.nan, dtype=float)
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, te_idx in gkf.split(X, y, groups=groups):
        if len(np.unique(y[tr_idx])) < 2:
            proba[te_idx] = y[tr_idx].mean()
            continue
        model = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced", random_state=seed)),
        ])
        model.fit(X.iloc[tr_idx], y[tr_idx])
        proba[te_idx] = model.predict_proba(X.iloc[te_idx])[:, 1]
    mask = np.isfinite(proba)
    yy = y[mask]
    pp = np.clip(proba[mask], 1e-6, 1 - 1e-6)
    return {
        "auc": _safe_auc(yy, pp),
        "ap": _safe_ap(yy, pp),
        "log_loss": float(log_loss(yy, pp, labels=[0, 1])),
    }


def _fit_full_coef(sub: pd.DataFrame, target_col: str, file_col: str, seed: int) -> Dict[str, float]:
    y = sub[target_col].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {}
    pre, cat_cols, num_cols = _make_preprocessor(include_risk=True)
    X = sub[cat_cols + num_cols].copy()
    model = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced", random_state=seed)),
    ])
    model.fit(X, y)
    out = {}
    try:
        names = model.named_steps["pre"].get_feature_names_out()
        coef = model.named_steps["clf"].coef_[0]
        for name in ["num__risk_density", "num__risk_lowcov_le1", "num__risk_lowcov_le2", "num__risk_inverse_support"]:
            if name in names:
                out[f"coef_{name.replace('num__', '')}"] = float(coef[list(names).index(name)])
    except Exception:
        pass
    return out


def _probability_event_regression(dynamic: pd.DataFrame, file_col: str, seed: int) -> pd.DataFrame:
    rows = []
    for transition in PRIMARY_TRANSITIONS:
        sub = _prepare_regression_data(dynamic, transition)
        if sub.empty:
            continue
        for target_col in ["target_rescued_ge_0p5", "target_persistent_wrong_ge_0p5", "target_regressed_ge_0p5"]:
            base = _cv_logistic_eval(sub, target_col=target_col, include_risk=False, file_col=file_col, seed=seed)
            risk = _cv_logistic_eval(sub, target_col=target_col, include_risk=True, file_col=file_col, seed=seed)
            coef = _fit_full_coef(sub, target_col=target_col, file_col=file_col, seed=seed)
            rows.append({
                "transition": transition,
                "target": target_col.replace("target_", ""),
                "n_files": int(len(sub)),
                "event_rate": float(sub[target_col].mean()),
                "base_auc": base["auc"],
                "risk_auc": risk["auc"],
                "delta_auc": risk["auc"] - base["auc"] if pd.notna(risk["auc"]) and pd.notna(base["auc"]) else np.nan,
                "base_ap": base["ap"],
                "risk_ap": risk["ap"],
                "delta_ap": risk["ap"] - base["ap"] if pd.notna(risk["ap"]) and pd.notna(base["ap"]) else np.nan,
                "base_log_loss": base["log_loss"],
                "risk_log_loss": risk["log_loss"],
                "delta_log_loss_improvement": base["log_loss"] - risk["log_loss"] if pd.notna(risk["log_loss"]) and pd.notna(base["log_loss"]) else np.nan,
                **coef,
            })
    return pd.DataFrame(rows)


def _make_claim_gate(
    summary: pd.DataFrame,
    enrichment: pd.DataFrame,
    assoc: pd.DataFrame,
    event_reg: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    lu_cbi = summary.loc[summary["transition"].eq("label_uniform_to_cbi")].copy()
    if len(lu_cbi):
        mean_delta = float(pd.to_numeric(lu_cbi["mean_delta_correct"], errors="coerce").mean())
        mean_rescue = float(pd.to_numeric(lu_cbi["mean_p_rescued"], errors="coerce").mean())
        mean_regress = float(pd.to_numeric(lu_cbi["mean_p_regressed"], errors="coerce").mean())
        add(
            "CBI changes multi-run file correctness probability over label-uniform",
            "PASS" if mean_delta > 0 else "PARTIAL",
            f"mean Δp_correct={mean_delta:.4f}; mean p_rescued={mean_rescue:.4f}; mean p_regressed={mean_regress:.4f}",
            "This is a probability anatomy result, not a single-run rescued-file story.",
        )
    else:
        add("CBI changes multi-run file correctness probability over label-uniform", "FAIL", "missing label_uniform_to_cbi rows", "")

    enr = enrichment.loc[
        enrichment["transition"].eq("label_uniform_to_cbi")
        & enrichment["risk_partition"].eq("support_bin")
    ].copy()
    if len(enr):
        high = enr.loc[enr["risk_bin"].isin(["support0", "support1", "support2"])]
        low = enr.loc[enr["risk_bin"].eq("support_ge3")]
        high_rescue = float(pd.to_numeric(high["mean_p_rescued"], errors="coerce").mean()) if len(high) else np.nan
        low_rescue = float(pd.to_numeric(low["mean_p_rescued"], errors="coerce").mean()) if len(low) else np.nan
        add(
            "CBI rescue probability is enriched in blind/thin left-support regions",
            "PASS" if pd.notna(high_rescue) and pd.notna(low_rescue) and high_rescue > low_rescue else "PARTIAL",
            f"mean p_rescued blind/thin={high_rescue:.4f}; support_ge3={low_rescue:.4f}",
            "If PARTIAL at higher budgets, interpret as risk already repaired or residual becoming covered-but-hard.",
        )

    assoc_lu = assoc.loc[assoc["transition"].eq("label_uniform_to_cbi")].copy()
    if len(assoc_lu):
        rho_rescue = float(pd.to_numeric(assoc_lu["spearman_density_vs_p_rescued"], errors="coerce").mean())
        rho_persist = float(pd.to_numeric(assoc_lu["spearman_density_vs_p_persistent_wrong"], errors="coerce").mean())
        add(
            "Left-selector density risk is associated with dynamic transition probabilities",
            "PASS" if rho_rescue > 0 or rho_persist > 0 else "PARTIAL",
            f"mean Spearman density~p_rescued={rho_rescue:.4f}; density~p_persistent_wrong={rho_persist:.4f}",
            "Association can weaken after CBI repair or at larger budgets.",
        )

    er = event_reg.loc[
        event_reg["transition"].eq("label_uniform_to_cbi")
        & event_reg["target"].eq("rescued_ge_0p5")
    ].copy()
    if len(er):
        dauc = float(pd.to_numeric(er["delta_auc"], errors="coerce").mean())
        dll = float(pd.to_numeric(er["delta_log_loss_improvement"], errors="coerce").mean())
        coef = float(pd.to_numeric(er.get("coef_risk_density", pd.Series([np.nan])), errors="coerce").mean())
        add(
            "Risk variables add label-controlled explanatory signal for stable rescue events",
            "PASS" if (dauc > 0 or dll > 0 or coef > 0) else "PARTIAL",
            f"ΔAUC={dauc:.4f}; Δlogloss_improvement={dll:.4f}; coef_density={coef:.4f}",
            "This supports error-structure alignment; it is not a causal proof.",
        )

    reg = event_reg.loc[
        event_reg["transition"].eq("label_uniform_to_cbi")
        & event_reg["target"].eq("regressed_ge_0p5")
    ].copy()
    if len(reg):
        event_rate = float(pd.to_numeric(reg["event_rate"], errors="coerce").mean())
        add(
            "Stable regressions are monitored as a safety counterweight",
            "PASS" if event_rate < 0.25 else "REVIEW",
            f"mean stable-regressed event rate={event_rate:.4f}",
            "Report regressions separately; do not hide trade-offs.",
        )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, summary: pd.DataFrame, regression: pd.DataFrame) -> None:
    text = f"""# V7_04C MCC5 multi-run probability anatomy

## Status

```text
V7_04C = MULTI_RUN_PROBABILITY_ANATOMY_READY
```

This step replaces single-run rescued-file storytelling with probability-level anatomy across the 20 repeats.

## Claim gate

{claim_gate.to_markdown(index=False)}

## Transition probability summary preview

{summary.head(30).to_markdown(index=False) if len(summary) else "_No transition summary rows._"}

## Label-controlled event regression

{regression.to_markdown(index=False) if len(regression) else "_No regression rows._"}

## Allowed wording

```text
CBI changes the multi-run probability of file-level correctness.
The rescue probability is enriched in files that were blind/thin or high-density-risk under the left selector.
Persistent residual errors and regressions are monitored separately.
```

## Forbidden wording

```text
A single run rescued this file.
CBI causally fixes all high-BSM files.
Regressed files do not matter.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04C_mcc5_multirun_probability_anatomy

## 做什么

读取 V7_04A 的 file-state bank 和 transition bank，使用 20 repeats 计算文件级正确概率和动态状态概率：

```text
p_correct_random
p_correct_label_uniform
p_correct_cbi
p_rescued
p_persistent_wrong
p_regressed
p_stable_correct
```

本步骤不重训模型，不读取旧 V5/V6 实验输出。

## 输入

```text
dir_04a = {manifest.get("dir_04a")}
dir_04b = {manifest.get("dir_04b")}
```

## 输出

```text
01_file_correct_probability_by_selector.csv
02_selector_probability_wide.csv
03_file_transition_probability.csv
04_transition_state_probability_summary.csv
05_rescue_enrichment_by_risk_bucket.csv
06_dynamic_file_classes.csv
07_dynamic_class_summary.csv
08_label_speed_load_transition_summary.csv
09_probability_risk_association.csv
10_probability_event_regression.csv
11_probability_anatomy_claim_gate.csv
12_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04a", type=str, default=DEFAULT_04A_DIR)
    parser.add_argument("--dir_04b", type=str, default=DEFAULT_04B_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20260517)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04a = _resolve(root, args.dir_04a)
    dir_04b = _resolve(root, args.dir_04b)
    out_dir = _resolve(root, args.out_dir)

    if not dir_04a.exists():
        raise FileNotFoundError(f"04A output dir not found: {dir_04a}")
    if "outputs" not in str(dir_04a).lower() or "kcte_rra_v7" not in str(dir_04a).lower():
        raise ValueError(f"04C must read current V7_04A outputs, got: {dir_04a}")
    if dir_04b.exists() and ("kcte_rra_v7" not in str(dir_04b).lower()):
        raise ValueError(f"04B dir is not a V7 output dir: {dir_04b}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    file_state_path = dir_04a / "05_file_state_bank_with_bsm.csv"
    transition_bank_path = dir_04a / "07_transition_bank_primary.csv"

    file_state_raw = _read_csv(file_state_path, "04A file-state bank")
    file_col = _detect_file_col(file_state_raw)
    file_state = _normalize_file_state(file_state_raw, file_col=file_col)
    transition_bank = _normalize_transition_bank(_read_csv(transition_bank_path, "04A transition bank"), file_col=file_col)

    prob = _file_correct_probability_by_selector(file_state, file_col=file_col)
    wide = _selector_probability_wide(prob, file_col=file_col)
    trans_prob = _file_transition_probability(transition_bank, file_col=file_col)
    trans_summary = _transition_state_probability_summary(trans_prob)
    enrichment = _rescue_enrichment_by_risk(trans_prob)
    dynamic = _dynamic_file_classes(trans_prob)
    dynamic_summary = _dynamic_class_summary(dynamic)
    lsl_transition = _label_speed_load_transition_summary(dynamic)
    assoc = _probability_risk_association(dynamic)
    event_reg = _probability_event_regression(dynamic, file_col=file_col, seed=int(args.seed))
    claim_gate = _make_claim_gate(trans_summary, enrichment, assoc, event_reg)

    paths: Dict[str, Path] = {
        "file_correct_probability_by_selector": out_dir / "01_file_correct_probability_by_selector.csv",
        "selector_probability_wide": out_dir / "02_selector_probability_wide.csv",
        "file_transition_probability": out_dir / "03_file_transition_probability.csv",
        "transition_state_probability_summary": out_dir / "04_transition_state_probability_summary.csv",
        "rescue_enrichment_by_risk_bucket": out_dir / "05_rescue_enrichment_by_risk_bucket.csv",
        "dynamic_file_classes": out_dir / "06_dynamic_file_classes.csv",
        "dynamic_class_summary": out_dir / "07_dynamic_class_summary.csv",
        "label_speed_load_transition_summary": out_dir / "08_label_speed_load_transition_summary.csv",
        "probability_risk_association": out_dir / "09_probability_risk_association.csv",
        "probability_event_regression": out_dir / "10_probability_event_regression.csv",
        "probability_anatomy_claim_gate": out_dir / "11_probability_anatomy_claim_gate.csv",
        "key_claims": out_dir / "12_key_claims.md",
    }

    prob.to_csv(paths["file_correct_probability_by_selector"], index=False, encoding="utf-8-sig")
    wide.to_csv(paths["selector_probability_wide"], index=False, encoding="utf-8-sig")
    trans_prob.to_csv(paths["file_transition_probability"], index=False, encoding="utf-8-sig")
    trans_summary.to_csv(paths["transition_state_probability_summary"], index=False, encoding="utf-8-sig")
    enrichment.to_csv(paths["rescue_enrichment_by_risk_bucket"], index=False, encoding="utf-8-sig")
    dynamic.to_csv(paths["dynamic_file_classes"], index=False, encoding="utf-8-sig")
    dynamic_summary.to_csv(paths["dynamic_class_summary"], index=False, encoding="utf-8-sig")
    lsl_transition.to_csv(paths["label_speed_load_transition_summary"], index=False, encoding="utf-8-sig")
    assoc.to_csv(paths["probability_risk_association"], index=False, encoding="utf-8-sig")
    event_reg.to_csv(paths["probability_event_regression"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["probability_anatomy_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, trans_summary, event_reg)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04C_mcc5_multirun_probability_anatomy",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "dir_04a": dir_04a,
        "dir_04b": dir_04b if dir_04b.exists() else "",
        "file_state_path": file_state_path,
        "file_state_sha256": _sha256_file(file_state_path),
        "transition_bank_path": transition_bank_path,
        "transition_bank_sha256": _sha256_file(transition_bank_path),
        "out_dir": out_dir,
        "file_col": file_col,
        "n_file_state_rows": int(len(file_state)),
        "n_file_probability_rows": int(len(prob)),
        "n_selector_probability_wide_rows": int(len(wide)),
        "n_file_transition_probability_rows": int(len(trans_prob)),
        "n_dynamic_rows": int(len(dynamic)),
        "n_event_regression_rows": int(len(event_reg)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "input_policy": "Reads only current V7_04A MCC5 outputs; no V5/V6 result outputs.",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "13_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04C MCC5 multi-run probability anatomy completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}")
    print(f"n_file_probability_rows={len(prob)}")
    print(f"n_file_transition_probability_rows={len(trans_prob)}")
    print(f"n_dynamic_rows={len(dynamic)}")
    print(f"n_event_regression_rows={len(event_reg)}")
    print(f"claim_gate={paths['probability_anatomy_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
