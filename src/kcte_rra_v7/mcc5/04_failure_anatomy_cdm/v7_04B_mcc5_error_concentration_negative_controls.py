#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04B_mcc5_error_concentration_negative_controls"

RISK_FAMILIES = {
    "label_only": ["label_8class"],
    "speed_only": ["speed_condition"],
    "load_only": ["load_condition"],
    "condition_speed_load": ["speed_condition", "load_condition"],
    "partial_label_speed": ["label_8class", "speed_condition"],
    "partial_label_load": ["label_8class", "load_condition"],
    "full_lsl": ["label_8class", "speed_condition", "load_condition"],
    "placebo_shuffled_lsl": ["label_8class", "speed_condition", "load_condition"],
}

PRIMARY_SELECTORS = ["random_budget", "label_uniform_random", "cbi_lucf_v1"]
ANCHOR_SELECTOR = "label_uniform_random"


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
    for c in ["file_key", "record_id", "relative_path", "source_relative_path", "filename", "file_name"]:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["file", "record", "relative_path", "source"]) and df[c].nunique(dropna=False) > 1:
            return c
    raise ValueError(f"Cannot detect file-level id column. columns={list(df.columns[:80])}")


def _ensure_required_cols(df: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}; columns={list(df.columns[:80])}")


def _normalize_inputs(
    file_state: pd.DataFrame,
    selected: pd.DataFrame,
    val_support: pd.DataFrame,
    file_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Normalize types.
    for df in [file_state, selected, val_support]:
        if file_col not in df.columns and "file_key" in df.columns:
            df.rename(columns={"file_key": file_col}, inplace=True)

    meta_cols = ["label_8class", "speed_condition", "load_condition"]
    for df, name in [(file_state, "file_state"), (selected, "selected"), (val_support, "val_support")]:
        _ensure_required_cols(df, [file_col, "selector", "fraction", "budget", "repeat_id", "seed"], name)
        for c in ["selector"]:
            df[c] = df[c].astype(str)
        df[file_col] = df[file_col].astype(str)
        df["fraction"] = pd.to_numeric(df["fraction"], errors="raise").astype(float)
        df["budget"] = pd.to_numeric(df["budget"], errors="raise").astype(int)
        df["repeat_id"] = pd.to_numeric(df["repeat_id"], errors="raise").astype(int)
        df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
        for c in meta_cols:
            if c in df.columns:
                df[c] = df[c].astype(str)

    _ensure_required_cols(
        file_state,
        [file_col, "selector", "classifier", "fraction", "budget", "repeat_id", "seed", "wrong", *meta_cols],
        "file_state",
    )
    file_state["classifier"] = file_state["classifier"].astype(str)
    file_state["wrong"] = pd.to_numeric(file_state["wrong"], errors="raise").astype(int)
    file_state["correct"] = 1 - file_state["wrong"]

    _ensure_required_cols(selected, [file_col, *meta_cols], "selected")
    _ensure_required_cols(val_support, [file_col, *meta_cols], "val_support")

    return file_state, selected, val_support


def _stable_val_meta(file_state: pd.DataFrame, file_col: str) -> pd.DataFrame:
    cols = [file_col, "label_8class", "speed_condition", "load_condition"]
    val_meta = file_state[cols].drop_duplicates().copy()
    nun = val_meta.groupby(file_col, dropna=False)[cols[1:]].nunique(dropna=False)
    bad = nun[(nun > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"Validation metadata are not stable within {file_col}. examples={list(bad.index[:10])}")
    val_meta = val_meta.drop_duplicates(file_col).reset_index(drop=True)
    val_meta["concept_lsl"] = (
        val_meta["label_8class"].astype(str)
        + "|"
        + val_meta["speed_condition"].astype(str)
        + "|"
        + val_meta["load_condition"].astype(str)
    )
    return val_meta


def _rng_for_run(seed: int, repeat_id: int, budget: int, selector: str, risk_family: str) -> np.random.Generator:
    token = f"{seed}|{repeat_id}|{budget}|{selector}|{risk_family}"
    h = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def _risk_bucket(count: np.ndarray) -> np.ndarray:
    out = np.full(len(count), "support_ge3", dtype=object)
    out[count == 0] = "support0"
    out[count == 1] = "support1"
    out[count == 2] = "support2"
    return out


def _build_risk_family_bank(
    selected: pd.DataFrame,
    file_state: pd.DataFrame,
    file_col: str,
) -> pd.DataFrame:
    val_meta = _stable_val_meta(file_state, file_col)
    run_cols = ["selector", "fraction", "budget", "repeat_id", "seed"]
    rows: List[pd.DataFrame] = []

    # Use only selected runs that actually appear in file_state, avoiding stray patch rows.
    valid_runs = file_state[run_cols].drop_duplicates()
    selected = selected.merge(valid_runs, on=run_cols, how="inner")

    for key, gsel in selected.groupby(run_cols, dropna=False, sort=True):
        run = dict(zip(run_cols, key))
        vv_base = val_meta.copy()
        for family, concept_cols in RISK_FAMILIES.items():
            if family == "placebo_shuffled_lsl":
                # First compute true full LSL distribution, then shuffle support counts across validation files.
                true_counts = gsel.groupby(RISK_FAMILIES["full_lsl"], dropna=False)[file_col].nunique()
                idx = pd.MultiIndex.from_frame(vv_base[RISK_FAMILIES["full_lsl"]])
                counts = true_counts.reindex(idx, fill_value=0).to_numpy(dtype=int)
                rng = _rng_for_run(
                    seed=int(run["seed"]),
                    repeat_id=int(run["repeat_id"]),
                    budget=int(run["budget"]),
                    selector=str(run["selector"]),
                    risk_family=family,
                )
                counts = counts.copy()
                rng.shuffle(counts)
            else:
                counts_by_concept = gsel.groupby(concept_cols, dropna=False)[file_col].nunique()
                idx = pd.MultiIndex.from_frame(vv_base[concept_cols])
                counts = counts_by_concept.reindex(idx, fill_value=0).to_numpy(dtype=int)

            vv = vv_base.copy()
            vv["risk_family"] = family
            vv["support_count"] = counts.astype(int)
            vv["bsm0"] = (vv["support_count"] == 0).astype(int)
            vv["lowcov_le1"] = (vv["support_count"] <= 1).astype(int)
            vv["lowcov_le2"] = (vv["support_count"] <= 2).astype(int)
            vv["support_bucket"] = _risk_bucket(vv["support_count"].to_numpy(dtype=int))
            vv["density_risk_a1p0"] = np.exp(-vv["support_count"].astype(float))
            vv["inverse_support_risk"] = 1.0 / (1.0 + vv["support_count"].astype(float))
            for k, v in run.items():
                vv[k] = v
            rows.append(vv)

    if not rows:
        raise ValueError("No rows generated for risk family bank.")
    out = pd.concat(rows, ignore_index=True, sort=False)
    out["fraction"] = pd.to_numeric(out["fraction"]).astype(float)
    out["budget"] = pd.to_numeric(out["budget"]).astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"]).astype(int)
    out["seed"] = pd.to_numeric(out["seed"]).astype(int)
    return out


def _join_error_risk_long(file_state: pd.DataFrame, risk_bank: pd.DataFrame, file_col: str) -> pd.DataFrame:
    run_cols = ["selector", "fraction", "budget", "repeat_id", "seed", file_col]
    risk_cols = run_cols + [
        "risk_family",
        "support_count",
        "bsm0",
        "lowcov_le1",
        "lowcov_le2",
        "support_bucket",
        "density_risk_a1p0",
        "inverse_support_risk",
    ]
    fs_cols = run_cols + ["classifier", "wrong", "correct", "y_true", "y_pred", "label_8class", "speed_condition", "load_condition"]
    fs_cols = [c for c in fs_cols if c in file_state.columns]
    merged = file_state[fs_cols].merge(
        risk_bank[risk_cols],
        on=run_cols,
        how="left",
        validate="many_to_many",
    )
    if merged["risk_family"].isna().any():
        bad = merged.loc[merged["risk_family"].isna(), run_cols].head(20).to_dict("records")
        raise ValueError(f"Missing risk family join. examples={bad}")
    return merged


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _error_concentration_by_bucket(error_risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["risk_family", "selector", "classifier", "fraction", "budget", "support_bucket"]
    for key, g in error_risk.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        n = int(len(g))
        k = int(g["wrong"].sum())
        lo, hi = _wilson_ci(k, n)
        row.update({
            "n_rows": n,
            "n_wrong": k,
            "wrong_rate": float(k / n) if n else np.nan,
            "wrong_rate_ci_low": lo,
            "wrong_rate_ci_high": hi,
            "support_count_mean": float(pd.to_numeric(g["support_count"], errors="coerce").mean()),
            "density_risk_mean": float(pd.to_numeric(g["density_risk_a1p0"], errors="coerce").mean()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _odds_ratio_for_flag(g: pd.DataFrame, flag_col: str) -> Dict[str, float]:
    x = pd.to_numeric(g[flag_col], errors="coerce").fillna(0).astype(int)
    y = pd.to_numeric(g["wrong"], errors="coerce").fillna(0).astype(int)
    high = x == 1
    low = x == 0
    a = int((y[high] == 1).sum())
    b = int((y[high] == 0).sum())
    c = int((y[low] == 1).sum())
    d = int((y[low] == 0).sum())
    # Haldane correction.
    or_val = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    high_rate = float(a / max(a + b, 1))
    low_rate = float(c / max(c + d, 1))
    return {
        f"{flag_col}_n_high": int(a + b),
        f"{flag_col}_n_low": int(c + d),
        f"{flag_col}_wrong_rate_high": high_rate,
        f"{flag_col}_wrong_rate_low": low_rate,
        f"{flag_col}_risk_difference": high_rate - low_rate,
        f"{flag_col}_odds_ratio": float(or_val),
    }


def _overrepresentation_summary(error_risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["risk_family", "selector", "classifier", "fraction", "budget"]
    for key, g in error_risk.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["wrong_rate"] = float(g["wrong"].mean())

        for flag in ["bsm0", "lowcov_le1", "lowcov_le2"]:
            row.update(_odds_ratio_for_flag(g, flag))

        dens = pd.to_numeric(g["density_risk_a1p0"], errors="coerce")
        if dens.nunique(dropna=True) > 1:
            q75 = float(dens.quantile(0.75))
            gg = g.copy()
            gg["top_density_q25"] = (dens >= q75).astype(int)
            row["density_q75_threshold"] = q75
            row.update(_odds_ratio_for_flag(gg, "top_density_q25"))
        else:
            row["density_q75_threshold"] = np.nan
            for c in [
                "top_density_q25_n_high",
                "top_density_q25_n_low",
                "top_density_q25_wrong_rate_high",
                "top_density_q25_wrong_rate_low",
                "top_density_q25_risk_difference",
                "top_density_q25_odds_ratio",
            ]:
                row[c] = np.nan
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


def _negative_control_explanatory_power(error_risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["risk_family", "selector", "classifier", "fraction", "budget"]
    for key, g in error_risk.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        y = pd.to_numeric(g["wrong"], errors="coerce").to_numpy(dtype=int)
        density = pd.to_numeric(g["density_risk_a1p0"], errors="coerce").to_numpy(dtype=float)
        inv = pd.to_numeric(g["inverse_support_risk"], errors="coerce").to_numpy(dtype=float)
        low1 = pd.to_numeric(g["lowcov_le1"], errors="coerce").to_numpy(dtype=float)
        low2 = pd.to_numeric(g["lowcov_le2"], errors="coerce").to_numpy(dtype=float)
        row["n_rows"] = int(len(g))
        row["n_wrong"] = int(y.sum())
        row["wrong_rate"] = float(y.mean())
        row["auc_density"] = _safe_auc(y, density)
        row["ap_density"] = _safe_ap(y, density)
        row["auc_inverse_support"] = _safe_auc(y, inv)
        row["auc_lowcov_le1"] = _safe_auc(y, low1)
        row["auc_lowcov_le2"] = _safe_auc(y, low2)
        if len(np.unique(y)) > 1 and len(np.unique(density)) > 1:
            r, p = spearmanr(density, y)
            row["spearman_density_wrong"] = float(r)
            row["spearman_density_wrong_p"] = float(p)
        else:
            row["spearman_density_wrong"] = np.nan
            row["spearman_density_wrong_p"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _prepare_regression_matrix(df: pd.DataFrame, risk_family: str) -> pd.DataFrame:
    sub = df.loc[df["risk_family"].astype(str).eq(risk_family)].copy()
    sub = sub.loc[sub["selector"].astype(str).eq(ANCHOR_SELECTOR)].copy()
    if sub.empty:
        return sub
    sub["label_8class"] = sub["label_8class"].astype(str)
    sub["speed_condition"] = sub["speed_condition"].astype(str)
    sub["load_condition"] = sub["load_condition"].astype(str)
    sub["classifier"] = sub["classifier"].astype(str)
    sub["fraction_str"] = sub["fraction"].map(lambda x: f"{float(x):.1f}")
    sub["budget_str"] = sub["budget"].astype(str)
    sub["risk_density"] = pd.to_numeric(sub["density_risk_a1p0"], errors="coerce").fillna(0.0)
    sub["risk_lowcov_le1"] = pd.to_numeric(sub["lowcov_le1"], errors="coerce").fillna(0.0)
    sub["risk_lowcov_le2"] = pd.to_numeric(sub["lowcov_le2"], errors="coerce").fillna(0.0)
    sub["risk_inverse_support"] = pd.to_numeric(sub["inverse_support_risk"], errors="coerce").fillna(0.0)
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


def _cv_logistic_eval(sub: pd.DataFrame, include_risk: bool, file_col: str, seed: int) -> Dict[str, float]:
    y = sub["wrong"].astype(int).to_numpy()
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


def _fit_full_model_coef(sub: pd.DataFrame, include_risk: bool, file_col: str, seed: int) -> Dict[str, float]:
    y = sub["wrong"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {}
    pre, cat_cols, num_cols = _make_preprocessor(include_risk=include_risk)
    X = sub[cat_cols + num_cols].copy()
    model = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced", random_state=seed)),
    ])
    model.fit(X, y)
    out = {}
    if include_risk:
        try:
            feature_names = model.named_steps["pre"].get_feature_names_out()
            coefs = model.named_steps["clf"].coef_[0]
            for target in ["num__risk_density", "num__risk_lowcov_le1", "num__risk_lowcov_le2", "num__risk_inverse_support"]:
                if target in feature_names:
                    out[f"coef_{target.replace('num__', '')}"] = float(coefs[list(feature_names).index(target)])
        except Exception:
            pass
    return out


def _label_controlled_regression(error_risk: pd.DataFrame, file_col: str, seed: int) -> pd.DataFrame:
    rows = []
    for family in RISK_FAMILIES.keys():
        sub = _prepare_regression_matrix(error_risk, family)
        if sub.empty:
            continue
        base = _cv_logistic_eval(sub, include_risk=False, file_col=file_col, seed=seed)
        risk = _cv_logistic_eval(sub, include_risk=True, file_col=file_col, seed=seed)
        coef = _fit_full_model_coef(sub, include_risk=True, file_col=file_col, seed=seed)
        rows.append({
            "risk_family": family,
            "selector": ANCHOR_SELECTOR,
            "n_rows": int(len(sub)),
            "n_files": int(sub[file_col].nunique()),
            "n_wrong": int(sub["wrong"].sum()),
            "wrong_rate": float(sub["wrong"].mean()),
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


def _bootstrap_regression_ci(error_risk: pd.DataFrame, file_col: str, n_bootstrap: int, seed: int) -> pd.DataFrame:
    if n_bootstrap <= 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for family in RISK_FAMILIES.keys():
        sub = _prepare_regression_matrix(error_risk, family)
        if sub.empty or sub[file_col].nunique() < 3:
            continue
        files = np.array(sorted(sub[file_col].astype(str).unique().tolist()))
        boot_delta_auc = []
        boot_delta_logloss = []
        boot_coef_density = []
        # Bootstrap by file to avoid pretending repeated rows are independent.
        for b in range(n_bootstrap):
            sample_files = rng.choice(files, size=len(files), replace=True)
            # Keep duplicate sampled files by adding a bootstrap copy index.
            parts = []
            for j, f in enumerate(sample_files):
                part = sub.loc[sub[file_col].astype(str).eq(str(f))].copy()
                part["_boot_file"] = f"{f}__{j}"
                parts.append(part)
            boot = pd.concat(parts, ignore_index=True)
            if boot["wrong"].nunique() < 2:
                continue
            base = _cv_logistic_eval(boot.rename(columns={"_boot_file": "_group_file"}), include_risk=False, file_col="_group_file", seed=seed + b)
            risk = _cv_logistic_eval(boot.rename(columns={"_boot_file": "_group_file"}), include_risk=True, file_col="_group_file", seed=seed + b)
            if pd.notna(base["auc"]) and pd.notna(risk["auc"]):
                boot_delta_auc.append(risk["auc"] - base["auc"])
            if pd.notna(base["log_loss"]) and pd.notna(risk["log_loss"]):
                boot_delta_logloss.append(base["log_loss"] - risk["log_loss"])
            coef = _fit_full_model_coef(boot, include_risk=True, file_col=file_col, seed=seed + b)
            if "coef_risk_density" in coef:
                boot_coef_density.append(coef["coef_risk_density"])

        def ci(vals: List[float]) -> Tuple[float, float, float]:
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            if len(arr) == 0:
                return np.nan, np.nan, np.nan
            return float(np.mean(arr)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

        mean_auc, lo_auc, hi_auc = ci(boot_delta_auc)
        mean_ll, lo_ll, hi_ll = ci(boot_delta_logloss)
        mean_coef, lo_coef, hi_coef = ci(boot_coef_density)
        rows.append({
            "risk_family": family,
            "selector": ANCHOR_SELECTOR,
            "n_bootstrap_requested": int(n_bootstrap),
            "n_bootstrap_effective_delta_auc": int(len(boot_delta_auc)),
            "delta_auc_mean": mean_auc,
            "delta_auc_ci_low": lo_auc,
            "delta_auc_ci_high": hi_auc,
            "n_bootstrap_effective_delta_logloss": int(len(boot_delta_logloss)),
            "delta_log_loss_improvement_mean": mean_ll,
            "delta_log_loss_improvement_ci_low": lo_ll,
            "delta_log_loss_improvement_ci_high": hi_ll,
            "n_bootstrap_effective_coef_density": int(len(boot_coef_density)),
            "coef_density_mean": mean_coef,
            "coef_density_ci_low": lo_coef,
            "coef_density_ci_high": hi_coef,
        })
    return pd.DataFrame(rows)


def _concept_error_map(error_risk: pd.DataFrame) -> pd.DataFrame:
    sub = error_risk.loc[error_risk["risk_family"].eq("full_lsl")].copy()
    rows = []
    group_cols = ["selector", "classifier", "fraction", "budget", "label_8class", "speed_condition", "load_condition"]
    for key, g in sub.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["concept_lsl"] = f"{row['label_8class']}|{row['speed_condition']}|{row['load_condition']}"
        row["n_rows"] = int(len(g))
        row["n_files"] = int(g[_detect_file_col(g)].nunique()) if len(g) else 0
        row["n_wrong"] = int(g["wrong"].sum())
        row["wrong_rate"] = float(g["wrong"].mean())
        row["support_count_mean"] = float(pd.to_numeric(g["support_count"], errors="coerce").mean())
        row["support_count_min"] = float(pd.to_numeric(g["support_count"], errors="coerce").min())
        row["density_risk_mean"] = float(pd.to_numeric(g["density_risk_a1p0"], errors="coerce").mean())
        row["bsm0_rate"] = float(pd.to_numeric(g["bsm0"], errors="coerce").mean())
        row["lowcov_le1_rate"] = float(pd.to_numeric(g["lowcov_le1"], errors="coerce").mean())
        row["lowcov_le2_rate"] = float(pd.to_numeric(g["lowcov_le2"], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _make_claim_gate(
    concentration: pd.DataFrame,
    overrep: pd.DataFrame,
    explanatory: pd.DataFrame,
    regression: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    # 1. Structural high-risk buckets exist under label-uniform/full LSL.
    fu = overrep.loc[
        overrep["risk_family"].eq("full_lsl")
        & overrep["selector"].eq(ANCHOR_SELECTOR)
    ].copy()
    if len(fu):
        low1_n_high_mean = float(pd.to_numeric(fu["lowcov_le1_n_high"], errors="coerce").mean())
        low2_n_high_mean = float(pd.to_numeric(fu["lowcov_le2_n_high"], errors="coerce").mean())
        add(
            "Blind/thin full-LSL support structure exists under label-uniform baseline",
            "PASS" if low1_n_high_mean > 0 or low2_n_high_mean > 0 else "REVIEW",
            f"mean lowcov≤1 rows={low1_n_high_mean:.1f}; mean lowcov≤2 rows={low2_n_high_mean:.1f}",
            "This is a structure-existence check, not an accuracy claim.",
        )
    else:
        add("Blind/thin full-LSL support structure exists under label-uniform baseline", "FAIL", "no full_lsl label-uniform rows", "")

    # 2. Error concentration in high risk regions.
    if len(fu):
        or_low1 = float(pd.to_numeric(fu["lowcov_le1_odds_ratio"], errors="coerce").replace([np.inf, -np.inf], np.nan).mean())
        rd_low1 = float(pd.to_numeric(fu["lowcov_le1_risk_difference"], errors="coerce").mean())
        dens_rd = float(pd.to_numeric(fu["top_density_q25_risk_difference"], errors="coerce").mean())
        add(
            "Errors are over-represented in high full-LSL BSM regions",
            "PASS" if (or_low1 > 1.0 or dens_rd > 0) else "PARTIAL",
            f"mean OR(lowcov≤1)={or_low1:.3f}; mean RD(lowcov≤1)={rd_low1:.3f}; mean RD(top-density)={dens_rd:.3f}",
            "Over-representation does not mean coverage explains all errors.",
        )

    # 3. Full LSL vs negative controls.
    anchor = explanatory.loc[explanatory["selector"].eq(ANCHOR_SELECTOR)].copy()
    full_auc = float(pd.to_numeric(anchor.loc[anchor["risk_family"].eq("full_lsl"), "auc_density"], errors="coerce").mean())
    label_auc = float(pd.to_numeric(anchor.loc[anchor["risk_family"].eq("label_only"), "auc_density"], errors="coerce").mean())
    cond_auc = float(pd.to_numeric(anchor.loc[anchor["risk_family"].eq("condition_speed_load"), "auc_density"], errors="coerce").mean())
    placebo_auc = float(pd.to_numeric(anchor.loc[anchor["risk_family"].eq("placebo_shuffled_lsl"), "auc_density"], errors="coerce").mean())
    add(
        "Full label-speed-load BSM is stronger than label-only / condition-only / placebo risk",
        "PASS" if full_auc > max(label_auc, cond_auc, placebo_auc) else "PARTIAL",
        f"AUC full_lsl={full_auc:.3f}; label_only={label_auc:.3f}; condition={cond_auc:.3f}; placebo={placebo_auc:.3f}",
        "AUC is an explanatory association screen, not a diagnostic model claim.",
    )

    # 4. Label-controlled regression.
    reg_full = regression.loc[regression["risk_family"].eq("full_lsl")].copy()
    if len(reg_full):
        dauc = float(pd.to_numeric(reg_full["delta_auc"], errors="coerce").mean())
        dll = float(pd.to_numeric(reg_full["delta_log_loss_improvement"], errors="coerce").mean())
        coef = float(pd.to_numeric(reg_full.get("coef_risk_density", pd.Series([np.nan])), errors="coerce").mean())
        add(
            "Full-LSL risk retains explanatory signal after label/condition/classifier/budget controls",
            "PASS" if (dauc > 0 or dll > 0 or coef > 0) else "PARTIAL",
            f"ΔAUC={dauc:.4f}; Δlogloss_improvement={dll:.4f}; coef_density={coef:.4f}",
            "Controls reduce confounding by label and condition, but this remains observational association.",
        )
    else:
        add("Full-LSL risk retains explanatory signal after controls", "FAIL", "missing full_lsl regression row", "")

    if len(bootstrap):
        boot_full = bootstrap.loc[bootstrap["risk_family"].eq("full_lsl")].copy()
        if len(boot_full):
            coef_lo = float(pd.to_numeric(boot_full["coef_density_ci_low"], errors="coerce").mean())
            coef_hi = float(pd.to_numeric(boot_full["coef_density_ci_high"], errors="coerce").mean())
            dauc_lo = float(pd.to_numeric(boot_full["delta_auc_ci_low"], errors="coerce").mean())
            dauc_hi = float(pd.to_numeric(boot_full["delta_auc_ci_high"], errors="coerce").mean())
            add(
                "Bootstrap uncertainty for full-LSL label-controlled regression is available",
                "PASS" if pd.notna(coef_lo) else "REVIEW",
                f"coef_density_CI=[{coef_lo:.4f}, {coef_hi:.4f}]; ΔAUC_CI=[{dauc_lo:.4f}, {dauc_hi:.4f}]",
                "Use CI as uncertainty context; do not require every interval to exclude zero for narrative use.",
            )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, regression: pd.DataFrame) -> None:
    text = f"""# V7_04B MCC5 error concentration and negative-control explanatory comparison

## Status

```text
V7_04B = ERROR_CONCENTRATION_AND_NEGATIVE_CONTROLS_READY
```

This step uses the V7_04A file-state bank and does not retrain classifiers.

## Claim gate

{claim_gate.to_markdown(index=False)}

## What this step tests

```text
1. Whether blind/thin joint label-speed-load support regions exist under label-controlled small-sample baselines.
2. Whether wrong files are over-represented in high full-LSL BSM regions.
3. Whether full LSL-BSM is more informative than label-only, condition-only, partial, and placebo shuffled risks.
4. Whether full LSL risk retains explanatory signal after controlling label, speed, load, classifier, and budget.
```

## Label-controlled regression summary

{regression.to_markdown(index=False) if len(regression) else "_No regression rows._"}

## Wording boundary

Allowed:

```text
Errors are over-represented in blind/thin joint label-condition support regions.
The full label-speed-load BSM provides stronger error-structure evidence than label-only or condition-only risks.
```

Forbidden:

```text
Coverage fracture explains all errors.
Feature-space support gap proves coverage fracture.
CBI rescues the failed files.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04B_mcc5_error_concentration_negative_controls

## 做什么

读取 V7_04A 的 file-state bank，不重训模型，执行 Failure Anatomy / CDM 模块中的：

```text
E02 label-uniform anchored error concentration
E03 negative-control explanatory comparison
E04 label-controlled regression
```

## 输入

```text
dir_04a = {manifest.get("dir_04a")}
```

## 输出

```text
01_risk_family_file_bank.csv
02_error_risk_long.csv
03_error_concentration_by_bucket.csv
04_error_overrepresentation_summary.csv
05_negative_control_explanatory_power.csv
06_label_controlled_logistic_regression.csv
07_regression_bootstrap_ci.csv
08_concept_error_map_full_lsl.csv
09_error_concentration_claim_gate.csv
10_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04a", type=str, default=DEFAULT_04A_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n_bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260517)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04a = _resolve(root, args.dir_04a)
    out_dir = _resolve(root, args.out_dir)

    if not dir_04a.exists():
        raise FileNotFoundError(f"04A output dir not found: {dir_04a}")
    if "outputs" not in str(dir_04a).lower() or "kcte_rra_v7" not in str(dir_04a).lower():
        raise ValueError(f"04B must read current V7 04A outputs, got: {dir_04a}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    file_state_path = dir_04a / "05_file_state_bank_with_bsm.csv"
    selected_path = dir_04a / "02_selected_assignments_unified.csv"
    val_support_path = dir_04a / "03_val_file_support_bank.csv"

    file_state = _read_csv(file_state_path, "04A file-state bank")
    selected = _read_csv(selected_path, "04A selected assignments")
    val_support = _read_csv(val_support_path, "04A val support bank")

    file_col = _detect_file_col(file_state)
    file_state, selected, val_support = _normalize_inputs(file_state, selected, val_support, file_col=file_col)

    risk_family_bank = _build_risk_family_bank(selected, file_state, file_col=file_col)
    error_risk_long = _join_error_risk_long(file_state, risk_family_bank, file_col=file_col)
    concentration = _error_concentration_by_bucket(error_risk_long)
    overrep = _overrepresentation_summary(error_risk_long)
    explanatory = _negative_control_explanatory_power(error_risk_long)
    regression = _label_controlled_regression(error_risk_long, file_col=file_col, seed=int(args.seed))
    bootstrap = _bootstrap_regression_ci(error_risk_long, file_col=file_col, n_bootstrap=int(args.n_bootstrap), seed=int(args.seed))
    concept_map = _concept_error_map(error_risk_long)
    claim_gate = _make_claim_gate(concentration, overrep, explanatory, regression, bootstrap)

    paths: Dict[str, Path] = {
        "risk_family_file_bank": out_dir / "01_risk_family_file_bank.csv",
        "error_risk_long": out_dir / "02_error_risk_long.csv",
        "error_concentration_by_bucket": out_dir / "03_error_concentration_by_bucket.csv",
        "error_overrepresentation_summary": out_dir / "04_error_overrepresentation_summary.csv",
        "negative_control_explanatory_power": out_dir / "05_negative_control_explanatory_power.csv",
        "label_controlled_logistic_regression": out_dir / "06_label_controlled_logistic_regression.csv",
        "regression_bootstrap_ci": out_dir / "07_regression_bootstrap_ci.csv",
        "concept_error_map_full_lsl": out_dir / "08_concept_error_map_full_lsl.csv",
        "error_concentration_claim_gate": out_dir / "09_error_concentration_claim_gate.csv",
        "key_claims": out_dir / "10_key_claims.md",
    }

    risk_family_bank.to_csv(paths["risk_family_file_bank"], index=False, encoding="utf-8-sig")
    error_risk_long.to_csv(paths["error_risk_long"], index=False, encoding="utf-8-sig")
    concentration.to_csv(paths["error_concentration_by_bucket"], index=False, encoding="utf-8-sig")
    overrep.to_csv(paths["error_overrepresentation_summary"], index=False, encoding="utf-8-sig")
    explanatory.to_csv(paths["negative_control_explanatory_power"], index=False, encoding="utf-8-sig")
    regression.to_csv(paths["label_controlled_logistic_regression"], index=False, encoding="utf-8-sig")
    bootstrap.to_csv(paths["regression_bootstrap_ci"], index=False, encoding="utf-8-sig")
    concept_map.to_csv(paths["concept_error_map_full_lsl"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["error_concentration_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, regression)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04B_mcc5_error_concentration_negative_controls",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "dir_04a": dir_04a,
        "file_state_path": file_state_path,
        "file_state_sha256": _sha256_file(file_state_path),
        "selected_path": selected_path,
        "selected_sha256": _sha256_file(selected_path),
        "val_support_path": val_support_path,
        "val_support_sha256": _sha256_file(val_support_path),
        "out_dir": out_dir,
        "file_col": file_col,
        "n_file_state_rows": int(len(file_state)),
        "n_risk_family_rows": int(len(risk_family_bank)),
        "n_error_risk_rows": int(len(error_risk_long)),
        "n_concentration_rows": int(len(concentration)),
        "n_overrep_rows": int(len(overrep)),
        "n_explanatory_rows": int(len(explanatory)),
        "n_regression_rows": int(len(regression)),
        "n_bootstrap_requested": int(args.n_bootstrap),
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

    paths["output_hashes"] = out_dir / "11_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04B MCC5 error concentration and negative controls completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}")
    print(f"n_file_state_rows={len(file_state)}")
    print(f"n_error_risk_rows={len(error_risk_long)}")
    print(f"n_explanatory_rows={len(explanatory)}")
    print(f"n_regression_rows={len(regression)}")
    print(f"claim_gate={paths['error_concentration_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
