#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample

warnings.filterwarnings("ignore")

try:
    from lightgbm import LGBMClassifier
except Exception as e:
    LGBMClassifier = None
    LIGHTGBM_IMPORT_ERROR = repr(e)
else:
    LIGHTGBM_IMPORT_ERROR = ""


PROJECT = "kcte_rra_v5"
DATASET = "MCC5"
STEP = "V5-00F_trainval_only_sensor_selection"

SENSORS = [
    "motor_vibration_x",
    "motor_vibration_y",
    "motor_vibration_z",
    "gearbox_vibration_x",
    "gearbox_vibration_y",
    "gearbox_vibration_z",
]

FORMAL_EXPECTED_SENSORS = [
    "gearbox_vibration_x",
    "gearbox_vibration_y",
    "gearbox_vibration_z",
]

TIME_STATS = [
    "mean", "std", "rms", "abs_mean", "max_abs", "peak_to_peak",
    "skewness", "kurtosis", "crest_factor", "impulse_factor",
    "waveform_factor", "clearance_factor",
]

N_FFT_BANDS = 8
RANDOM_STATE = 20260509
TOP_K = 3
STABILITY_THRESHOLD = 0.70
ALPHA_DISCRIMINABILITY = 0.35
BETA_MODEL_CONTRIBUTION = 0.35
GAMMA_STABILITY = 0.30

FORBIDDEN_TOKENS = [
    "data/v3", "data\\v3",
    "data/kcte_rra_v3", "data\\kcte_rra_v3",
    "outputs/kcte_rra_v3", "outputs\\kcte_rra_v3",
    "archive_before_rebuild",
    "archive_v3_contaminated",
    "old_data", "old_outputs", "old_src",
    "cache", "caches",
    "kcte_rra_v4_rawlocked",
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def sha256_file(path, max_size=512 * 1024 * 1024):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, index=False, encoding="utf-8-sig")
        return
    if not rows and fieldnames is None:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def check_formal_input_path(path):
    p = str(path).replace("\\", "/").lower()
    if "mcc5-thu gearbox fault diagnosis datasets" in p:
        return
    if "data/kcte_rra_v5" in p:
        return
    for token in FORBIDDEN_TOKENS:
        if token.replace("\\", "/").lower() in p:
            raise RuntimeError(f"Forbidden formal input path detected: {path}")


def get_feature_columns(df):
    return [c for c in df.columns if "__" in c and c.split("__", 1)[0] in SENSORS]


def get_sensor_from_feature(feature_name):
    return feature_name.split("__", 1)[0]


def normalize_series(s):
    s = pd.Series(s, dtype=float)
    lo = s.min()
    hi = s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.ones(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def safe_divide(a, b, eps=1e-12):
    return float(a / (b + eps))


def one_sensor_features(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    abs_x = np.abs(x)
    mean = float(np.mean(x))
    std = float(np.std(x))
    rms = float(np.sqrt(np.mean(x * x)))
    abs_mean = float(np.mean(abs_x))
    max_abs = float(np.max(abs_x))
    ptp = float(np.ptp(x))

    if std > 1e-12:
        z = (x - mean) / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        skew = 0.0
        kurt = 0.0

    out = {
        "mean": mean,
        "std": std,
        "rms": rms,
        "abs_mean": abs_mean,
        "max_abs": max_abs,
        "peak_to_peak": ptp,
        "skewness": skew,
        "kurtosis": kurt,
        "crest_factor": safe_divide(max_abs, rms),
        "impulse_factor": safe_divide(max_abs, abs_mean),
        "waveform_factor": safe_divide(rms, abs_mean),
        "clearance_factor": safe_divide(max_abs, (np.mean(np.sqrt(abs_x)) + 1e-12) ** 2),
    }

    xx = x - mean
    spec = np.fft.rfft(xx)
    energy = np.abs(spec) ** 2
    if energy.size > 1:
        energy[0] = 0.0
    total = float(np.sum(energy)) + 1e-12

    for i, part in enumerate(np.array_split(energy, N_FFT_BANDS)):
        out[f"fft_band_{i:02d}_ratio"] = float(np.sum(part) / total)

    return out


def extract_one_file(task):
    file_name = task["file_name"]
    source_path = Path(task["source_absolute_path"])
    rows = task["rows"]

    check_formal_input_path(source_path)

    audit = {
        "file_name": file_name,
        "source_absolute_path": norm(source_path),
        "fixed_split": rows[0]["fixed_split"] if rows else "",
        "n_windows": len(rows),
        "status": "PASS",
        "error": "",
    }

    try:
        raw = pd.read_csv(source_path, usecols=SENSORS, encoding="utf-8-sig")
        out_rows = []

        for r in rows:
            base = {
                "window_uid": r["window_uid"],
                "file_name": r["file_name"],
                "window_id_in_file": int(r["window_id_in_file"]),
                "window_id_global": int(r["window_id_global"]),
                "fixed_split": r["fixed_split"],
                "label_8class": r["label_8class"],
                "severity": r["severity"],
                "condition_type": r["condition_type"],
                "speed_condition": r["speed_condition"],
                "load_condition": r["load_condition"],
                "label_speed_load": r["label_speed_load"],
                "label_speed_load_severity": r["label_speed_load_severity"],
            }

            start = int(r["window_start"])
            end = int(r["window_end"])

            for sensor in SENSORS:
                vals = one_sensor_features(raw[sensor].iloc[start:end].to_numpy(dtype=np.float64, copy=False))
                for stat, value in vals.items():
                    base[f"{sensor}__audit__{stat}"] = value

            out_rows.append(base)

        return audit, out_rows

    except Exception as e:
        audit["status"] = "FAIL"
        audit["error"] = repr(e)
        return audit, []


def extract_features_trainval_only(window_index_df, n_jobs):
    keep = window_index_df[window_index_df["fixed_split"].isin(["train_pool", "val"])].copy()
    if (keep["fixed_split"] == "test").any():
        raise RuntimeError("test rows detected after train/val filter")

    tasks = []
    for file_name, g in keep.groupby("file_name", sort=True):
        tasks.append({
            "file_name": file_name,
            "source_absolute_path": g["source_absolute_path"].iloc[0],
            "rows": g.sort_values("window_id_in_file").to_dict("records"),
        })

    audits = []
    feature_rows = []

    with ProcessPoolExecutor(max_workers=max(1, n_jobs)) as ex:
        futs = [ex.submit(extract_one_file, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), start=1):
            audit, rows = fut.result()
            audits.append(audit)
            feature_rows.extend(rows)
            if i % 20 == 0 or i == len(tasks):
                print(f"  train/val sensor feature extraction files {i}/{len(tasks)}", flush=True)

    audits = sorted(audits, key=lambda x: x["file_name"])
    feat = pd.DataFrame(feature_rows).sort_values(["fixed_split", "file_name", "window_id_in_file"]).reset_index(drop=True)
    return feat, audits


def prepare_xy(df, feature_cols, label_encoder=None):
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    med = X_df.median(numeric_only=True)
    X_df = X_df.fillna(med).fillna(0.0)

    if label_encoder is None:
        le = LabelEncoder()
        y = le.fit_transform(df["label_8class"].astype(str))
    else:
        le = label_encoder
        y = le.transform(df["label_8class"].astype(str))
    return X_df.to_numpy(dtype=np.float32), y, le, med


def apply_xy(df, feature_cols, le, med):
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(med).fillna(0.0)
    y = le.transform(df["label_8class"].astype(str))
    return X_df.to_numpy(dtype=np.float32), y


def compute_discriminability(X, y, feature_cols):
    rows = []
    classes = np.unique(y)

    for j, feat in enumerate(feature_cols):
        groups = [X[y == c, j] for c in classes]
        try:
            h_stat, p_value = kruskal(*groups)
        except Exception:
            h_stat, p_value = 0.0, 1.0

        rows.append({
            "feature_name": feat,
            "sensor": get_sensor_from_feature(feat),
            "kw_h": float(np.nan_to_num(h_stat, nan=0.0, posinf=0.0, neginf=0.0)),
            "kw_p": float(np.nan_to_num(p_value, nan=1.0, posinf=1.0, neginf=1.0)),
        })

    out = pd.DataFrame(rows)
    mi = mutual_info_classif(X, y, discrete_features=False, random_state=RANDOM_STATE, n_neighbors=3)
    out["mutual_info"] = mi
    out["kw_h_norm"] = normalize_series(out["kw_h"])
    out["mi_norm"] = normalize_series(out["mutual_info"])
    out["feature_discriminability"] = 0.5 * out["kw_h_norm"] + 0.5 * out["mi_norm"]
    return out


def make_lgbm(num_classes, n_jobs, seed):
    if LGBMClassifier is None:
        raise RuntimeError(f"LightGBM import failed: {LIGHTGBM_IMPORT_ERROR}")

    return LGBMClassifier(
        objective="multiclass",
        num_class=num_classes,
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.01,
        reg_lambda=1.0,
        random_state=int(seed),
        n_jobs=max(1, int(n_jobs)),
        verbose=-1,
    )


def compute_model_contribution(X, y, feature_cols, n_jobs):
    clf = make_lgbm(len(np.unique(y)), n_jobs, RANDOM_STATE)
    clf.fit(X, y)

    gain = clf.booster_.feature_importance(importance_type="gain")
    split = clf.booster_.feature_importance(importance_type="split")

    out = pd.DataFrame({
        "feature_name": feature_cols,
        "sensor": [get_sensor_from_feature(f) for f in feature_cols],
        "gain_importance": gain,
        "split_importance": split,
    })
    out["gain_importance_norm"] = normalize_series(out["gain_importance"])
    out["split_importance_norm"] = normalize_series(out["split_importance"])
    return out


def compute_file_bootstrap_stability(train_df, feature_cols, le, med, n_bootstrap, top_k, lgbm_n_jobs):
    sensors = sorted(set(get_sensor_from_feature(f) for f in feature_cols))
    selected_count = {s: 0 for s in sensors}
    rank_records = []

    file_labels = train_df[["file_name", "label_8class"]].drop_duplicates("file_name").reset_index(drop=True)
    rng = np.random.RandomState(RANDOM_STATE)

    for b in range(n_bootstrap):
        sampled_files = []
        for label, group in file_labels.groupby("label_8class", sort=True):
            sampled = resample(
                group,
                replace=True,
                n_samples=len(group),
                random_state=int(rng.randint(0, 1_000_000)),
            )
            sampled_files.extend(sampled["file_name"].tolist())

        sampled_df = pd.concat([train_df[train_df["file_name"] == f] for f in sampled_files], ignore_index=True)
        X_b, y_b = apply_xy(sampled_df, feature_cols, le, med)

        clf = make_lgbm(len(le.classes_), lgbm_n_jobs, RANDOM_STATE + b)
        clf.fit(X_b, y_b)

        gain = clf.booster_.feature_importance(importance_type="gain")
        gain_df = pd.DataFrame({
            "feature_name": feature_cols,
            "sensor": [get_sensor_from_feature(f) for f in feature_cols],
            "gain": gain,
        })

        sensor_gain = gain_df.groupby("sensor")["gain"].sum().sort_values(ascending=False)
        ranked = sensor_gain.index.tolist()
        top_sensors = ranked[:top_k]

        for s in top_sensors:
            selected_count[s] += 1

        for rank, sensor in enumerate(ranked, start=1):
            rank_records.append({
                "bootstrap_id": b,
                "sensor": sensor,
                "rank": rank,
                "gain": float(sensor_gain.loc[sensor]),
                "in_top_k": int(sensor in top_sensors),
            })

        print(f"  bootstrap {b + 1:02d}/{n_bootstrap} top-{top_k}: {top_sensors}", flush=True)

    stability = pd.DataFrame({
        "sensor": sensors,
        "selected_count": [selected_count[s] for s in sensors],
        "stability": [selected_count[s] / n_bootstrap for s in sensors],
    })

    rank_df = pd.DataFrame(rank_records)
    rank_summary = (
        rank_df.groupby("sensor")["rank"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .rename(columns={"mean": "mean_rank", "std": "std_rank", "min": "best_rank", "max": "worst_rank"})
    )
    stability = stability.merge(rank_summary, on="sensor", how="left")
    return stability, rank_df


def aggregate_sensor_scores(df_disc, df_imp, df_stability):
    sensor_disc = (
        df_disc.groupby("sensor")["feature_discriminability"]
        .sum()
        .reset_index()
        .rename(columns={"feature_discriminability": "discriminability_raw"})
    )

    sensor_imp = (
        df_imp.groupby("sensor")["gain_importance"]
        .sum()
        .reset_index()
        .rename(columns={"gain_importance": "model_contribution_raw"})
    )

    df_sensor = sensor_disc.merge(sensor_imp, on="sensor", how="outer")
    df_sensor = df_sensor.merge(df_stability, on="sensor", how="outer")
    df_sensor = df_sensor.fillna(0.0)

    df_sensor["discriminability"] = normalize_series(df_sensor["discriminability_raw"])
    df_sensor["model_contribution"] = normalize_series(df_sensor["model_contribution_raw"])
    df_sensor["stability_norm"] = normalize_series(df_sensor["stability"])

    df_sensor["sensor_score"] = (
        ALPHA_DISCRIMINABILITY * df_sensor["discriminability"]
        + BETA_MODEL_CONTRIBUTION * df_sensor["model_contribution"]
        + GAMMA_STABILITY * df_sensor["stability_norm"]
    )

    df_sensor = df_sensor.sort_values(["sensor_score", "model_contribution", "discriminability"], ascending=False).reset_index(drop=True)
    df_sensor["rank"] = np.arange(1, len(df_sensor) + 1)
    return df_sensor


def file_level_metrics(val_df, proba, classes):
    p = pd.DataFrame(proba, columns=classes)
    p["file_name"] = val_df["file_name"].to_numpy()
    p["y_true"] = val_df["label_8class"].to_numpy()
    agg = p.groupby("file_name", sort=True)[classes].mean()
    true = p.groupby("file_name", sort=True)["y_true"].first()
    pred = agg.idxmax(axis=1)
    return {
        "val_file_acc": float(accuracy_score(true, pred)),
        "val_file_macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
    }


def single_sensor_val_metrics(train_df, val_df, feature_cols, le, med, n_jobs):
    rows = []

    for sensor in sorted(set(get_sensor_from_feature(f) for f in feature_cols)):
        cols = [c for c in feature_cols if get_sensor_from_feature(c) == sensor]
        Xtr, ytr = apply_xy(train_df, cols, le, med)
        Xv, yv = apply_xy(val_df, cols, le, med)

        clf = make_lgbm(len(le.classes_), n_jobs, RANDOM_STATE)
        clf.fit(Xtr, ytr)

        pred = clf.predict(Xv)
        proba = clf.predict_proba(Xv)
        fm = file_level_metrics(val_df, proba, list(le.classes_))

        rows.append({
            "sensor": sensor,
            "val_window_acc": float(accuracy_score(yv, pred)),
            "val_window_macro_f1": float(f1_score(yv, pred, average="macro", zero_division=0)),
            "val_window_balanced_acc": float(balanced_accuracy_score(yv, pred)),
            **fm,
        })

    return pd.DataFrame(rows)


def output_hash_rows(files):
    rows = []
    for p in files:
        p = Path(p)
        rows.append({
            "path": norm(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


def write_readme(path, window_index, data_dir, out_dir, summary):
    text = f"""# V5-00F train/val-only sensor selection

## 1. 在做什么

在完全不读取 test split 的前提下，基于 V5 RAW CSV 和 V5 window_index 对六个振动传感器做 train/val-only 传感器审计，并锁定 strict core sensors 与 formal top-3 sensors。

## 2. 输入

```text
输入地址：
{norm(window_index)}
RAW CSV 路径来自 window_index.source_absolute_path
```

## 3. 输出

```text
输出地址：
{norm(data_dir)}
{norm(out_dir)}
```

## 4. 输出结果

```text
status = {summary["status"]}
n_train_windows = {summary["n_train_windows"]}
n_val_windows = {summary["n_val_windows"]}
n_test_windows_used = {summary["n_test_windows_used"]}
strict_core_sensors = {summary["strict_core_sensors"]}
formal_top3_sensors = {summary["formal_top3_sensors"]}
formal_matches_gearbox_xyz = {summary["formal_matches_gearbox_xyz"]}
```
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--n_jobs", type=int, default=16)
    parser.add_argument("--n_bootstrap", type=int, default=30)
    parser.add_argument("--top_k", type=int, default=TOP_K)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_root = root / "data" / PROJECT / DATASET
    window_index = data_root / "03_windows" / "window_index.csv"

    data_dir = data_root / "05_feature_sets" / "sensor_selection_trainval_only"
    out_dir = root / "outputs" / PROJECT / DATASET / "00_data_contract" / "main" / "results" / "V5_00F_trainval_only_sensor_selection"

    if not window_index.exists():
        raise SystemExit(f"window_index not found: {norm(window_index)}")
    check_formal_input_path(window_index)

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm(out_dir)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    wi_all = pd.read_csv(window_index, encoding="utf-8-sig")
    n_test_total = int((wi_all["fixed_split"] == "test").sum())

    wi = wi_all[wi_all["fixed_split"].isin(["train_pool", "val"])].copy()
    if (wi["fixed_split"] == "test").any():
        raise SystemExit("test split leakage detected in sensor selection input")

    feature_df, audit_rows = extract_features_trainval_only(wi, args.n_jobs)
    if (feature_df["fixed_split"] == "test").any():
        raise SystemExit("test split leakage detected in extracted feature table")

    n_file_fail = sum(1 for r in audit_rows if r["status"] != "PASS")
    feature_cols = get_feature_columns(feature_df)

    train_df = feature_df[feature_df["fixed_split"] == "train_pool"].copy()
    val_df = feature_df[feature_df["fixed_split"] == "val"].copy()

    X_train, y_train, le, med = prepare_xy(train_df, feature_cols)

    print("  computing train-only discriminability", flush=True)
    disc = compute_discriminability(X_train, y_train, feature_cols)

    print("  computing train-only model contribution", flush=True)
    imp = compute_model_contribution(X_train, y_train, feature_cols, args.n_jobs)

    print("  computing train-only file-level bootstrap stability", flush=True)
    stability, rank_records = compute_file_bootstrap_stability(
        train_df=train_df,
        feature_cols=feature_cols,
        le=le,
        med=med,
        n_bootstrap=args.n_bootstrap,
        top_k=args.top_k,
        lgbm_n_jobs=max(1, args.n_jobs),
    )

    sensor_scores = aggregate_sensor_scores(disc, imp, stability)

    val_metrics = single_sensor_val_metrics(train_df, val_df, feature_cols, le, med, args.n_jobs)
    sensor_scores = sensor_scores.merge(val_metrics, on="sensor", how="left")
    sensor_scores = sensor_scores.sort_values(["rank"], ascending=True).reset_index(drop=True)

    strict_core = sensor_scores[
        (sensor_scores["rank"] <= args.top_k)
        & (sensor_scores["stability"].astype(float) >= STABILITY_THRESHOLD)
    ]["sensor"].tolist()

    formal_top3 = sensor_scores.head(args.top_k)["sensor"].tolist()

    formal_matches = set(formal_top3) == set(FORMAL_EXPECTED_SENSORS)
    formal_group_name = "gearbox_xyz" if formal_matches else "sensor_top3_trainval_only"

    sensor_scores["is_strict_core_sensor"] = sensor_scores["sensor"].isin(strict_core).astype(int)
    sensor_scores["is_formal_top3_sensor"] = sensor_scores["sensor"].isin(formal_top3).astype(int)
    sensor_scores["formal_group_name"] = formal_group_name

    feature_csv = data_dir / "sensor_selection_trainval_features.csv"
    audit_csv = out_dir / "01_sensor_selection_file_audit_trainval_only.csv"
    feature_copy_csv = out_dir / "02_sensor_selection_trainval_features.csv"
    disc_csv = out_dir / "03_feature_discriminability_scores_train_only.csv"
    imp_csv = out_dir / "04_feature_model_contribution_scores_train_only.csv"
    stability_csv = out_dir / "05_sensor_bootstrap_stability_train_only.csv"
    rank_csv = out_dir / "06_sensor_bootstrap_rank_records_train_only.csv"
    score_csv = out_dir / "07_sensor_selection_scores_trainval_only.csv"
    val_csv = out_dir / "08_single_sensor_val_sanity_metrics.csv"

    write_csv(feature_csv, feature_df)
    write_csv(audit_csv, audit_rows)
    write_csv(feature_copy_csv, feature_df)
    write_csv(disc_csv, disc)
    write_csv(imp_csv, imp)
    write_csv(stability_csv, stability)
    write_csv(rank_csv, rank_records)
    write_csv(score_csv, sensor_scores)
    write_csv(val_csv, val_metrics)

    selected_info = {
        "status": "PASS",
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "created_at": now_str(),
        "input_window_index": norm(window_index),
        "input_window_index_sha256": sha256_file(window_index),
        "n_test_windows_available_but_not_used": n_test_total,
        "n_test_windows_used": 0,
        "strict_core_sensors": strict_core,
        "strict_core_rule": f"rank <= {args.top_k} and stability >= {STABILITY_THRESHOLD}",
        "formal_top3_sensors": formal_top3,
        "formal_top3_rule": f"top-{args.top_k} by train-only sensor_score ranking; validation only for sanity audit",
        "formal_group_name": formal_group_name,
        "formal_expected_sensors": FORMAL_EXPECTED_SENSORS,
        "formal_matches_gearbox_xyz": bool(formal_matches),
        "no_test_rule": "No test windows are read into sensor scoring, bootstrap, validation sanity metrics, or lock decision.",
        "paper_use": {
            "strict_core_sensors": "说明最稳定核心通道。",
            "formal_top3_sensors": "用于正式 F75/time-WPT 特征管线。",
            "external_dataset_rule": "外部数据集必须独立做 train/val-only channel contract，不硬套 MCC5 通道名。"
        },
    }

    lock_json = data_dir / "sensor_selection_trainval_only_lock.json"
    strict_json = data_dir / "strict_core_sensors_trainval_only.json"
    formal_json = data_dir / "formal_top3_sensors_trainval_only.json"
    out_lock_json = out_dir / "09_sensor_selection_trainval_only_lock.json"

    write_json(lock_json, selected_info)
    write_json(strict_json, {"strict_core_sensors": strict_core, "rule": selected_info["strict_core_rule"]})
    write_json(formal_json, {"formal_top3_sensors": formal_top3, "formal_group_name": formal_group_name, "rule": selected_info["formal_top3_rule"]})
    write_json(out_lock_json, selected_info)

    issues = []
    if n_file_fail:
        issues.append(f"file_audit_fail_{n_file_fail}")
    if (feature_df["fixed_split"] == "test").any():
        issues.append("test_split_rows_in_feature_df")
    if len(train_df) == 0 or len(val_df) == 0:
        issues.append("missing_train_or_val_windows")

    status = "PASS" if not issues else "REVIEW_REQUIRED"

    summary = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "root": norm(root),
        "input_window_index": norm(window_index),
        "data_dir": norm(data_dir),
        "output_dir": norm(out_dir),
        "n_jobs": int(args.n_jobs),
        "n_bootstrap": int(args.n_bootstrap),
        "top_k": int(args.top_k),
        "n_windows_available_total": int(len(wi_all)),
        "n_test_windows_available_but_not_used": int(n_test_total),
        "n_test_windows_used": 0,
        "n_train_windows": int(len(train_df)),
        "n_val_windows": int(len(val_df)),
        "n_feature_rows": int(len(feature_df)),
        "n_feature_cols": int(len(feature_cols)),
        "n_file_audit_fail": int(n_file_fail),
        "strict_core_sensors": strict_core,
        "formal_top3_sensors": formal_top3,
        "formal_group_name": formal_group_name,
        "formal_matches_gearbox_xyz": bool(formal_matches),
        "issues": issues,
    }

    manifest = out_dir / "run_manifest.json"
    data_manifest = data_dir / "run_manifest.json"
    readme = out_dir / "README.md"
    ledger = out_dir / "v5_00F_trainval_only_sensor_selection_ledger.md"

    write_json(manifest, summary)
    write_json(data_manifest, summary)
    write_readme(readme, window_index, data_dir, out_dir, summary)
    write_readme(ledger, window_index, data_dir, out_dir, summary)

    outputs = [
        feature_csv, lock_json, strict_json, formal_json, data_manifest,
        audit_csv, feature_copy_csv, disc_csv, imp_csv, stability_csv, rank_csv,
        score_csv, val_csv, out_lock_json, manifest, readme, ledger,
    ]
    hash_csv = out_dir / "10_output_hashes.csv"
    write_csv(hash_csv, output_hash_rows(outputs))

    print(f"status = {status}")
    print(f"project = {PROJECT}")
    print(f"step = {STEP}")
    print(f"dataset = {DATASET}")
    print(f"n_jobs = {args.n_jobs}")
    print(f"n_bootstrap = {args.n_bootstrap}")
    print(f"top_k = {args.top_k}")
    print(f"n_windows_available_total = {len(wi_all)}")
    print(f"n_test_windows_available_but_not_used = {n_test_total}")
    print("n_test_windows_used = 0")
    print(f"n_train_windows = {len(train_df)}")
    print(f"n_val_windows = {len(val_df)}")
    print(f"n_feature_rows = {len(feature_df)}")
    print(f"n_feature_cols = {len(feature_cols)}")
    print(f"n_file_audit_fail = {n_file_fail}")
    print(f"strict_core_sensors = {strict_core}")
    print(f"formal_top3_sensors = {formal_top3}")
    print(f"formal_group_name = {formal_group_name}")
    print(f"formal_matches_gearbox_xyz = {formal_matches}")
    print(f"issues = {issues}")
    print(f"score_csv = {norm(score_csv)}")
    print(f"val_sanity_csv = {norm(val_csv)}")
    print(f"lock_json = {norm(lock_json)}")
    print(f"formal_top3_json = {norm(formal_json)}")
    print(f"output_dir = {norm(out_dir)}")
    print(f"manifest = {norm(manifest)}")
    print(f"ledger = {norm(ledger)}")
    print(f"output_hashes = {norm(hash_csv)}")


if __name__ == "__main__":
    main()
