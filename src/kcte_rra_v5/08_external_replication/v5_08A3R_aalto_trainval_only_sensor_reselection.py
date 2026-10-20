#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
import re
import sys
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
DATASET = "Aalto"
STEP = "V5_08A3R_Aalto_trainval_only_sensor_reselection"

RANDOM_STATE = 20260509
TIME_STATS = [
    "mean", "std", "rms", "abs_mean", "max_abs", "peak_to_peak",
    "skewness", "kurtosis", "crest_factor", "impulse_factor",
    "waveform_factor", "clearance_factor",
]
N_FFT_BANDS = 8

ALPHA_DISCRIMINABILITY = 0.35
BETA_MODEL_CONTRIBUTION = 0.35
GAMMA_STABILITY = 0.30
STABILITY_THRESHOLD = 0.70


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm_path(path):
    return str(Path(path)).replace("/", os.sep)


def stable_int_seed(*parts, modulo=1_000_000):
    text = "||".join(map(str, parts))
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % modulo


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(obj).to_csv(path, index=False, encoding="utf-8-sig")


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


def output_hash_rows(files):
    rows = []
    for p in files:
        p = Path(p)
        rows.append({
            "path": norm_path(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


def normalize_series(s):
    s = pd.Series(s, dtype=float)
    lo = s.min()
    hi = s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return pd.Series(np.ones(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def safe_divide(a, b, eps=1e-12):
    return float(a / (b + eps))


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def find_default_raw_dir(root: Path):
    skip = {"outputs", "data", "src", "ledger", ".venv", ".git", "__pycache__"}
    terms = ["aalto", "gear failure", "3012", "agfd"]
    candidates = []
    for p in root.iterdir():
        if not p.is_dir() or p.name.lower() in skip:
            continue
        lname = p.name.lower()
        score = sum(1 for t in terms if t in lname)
        if score <= 0:
            continue
        try:
            n_csv = sum(1 for _ in p.rglob("*.csv"))
        except Exception:
            n_csv = 0
        if n_csv > 0:
            candidates.append((score, n_csv, p))
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2] if candidates else None


def detect_delimiter(path: Path):
    try:
        text = path.read_bytes()[:8192].decode("utf-8", errors="ignore")
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t")
        return dialect.delimiter
    except Exception:
        return ","


def read_csv_any(path: Path, usecols=None, nrows=None):
    sep = detect_delimiter(path)
    last = ""
    for enc in ["utf-8-sig", "utf-8", "latin1"]:
        try:
            return pd.read_csv(path, sep=sep, encoding=enc, usecols=usecols, nrows=nrows), sep, enc, ""
        except Exception as e:
            last = repr(e)
    return None, sep, "", last


def parse_speed_load(path: Path, raw_dir: Path):
    parts = list(path.relative_to(raw_dir).parts)
    speed = "unknown"
    load = "unknown"

    for token in parts + [path.stem]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*rpm", token, flags=re.I)
        if m:
            speed = f"{m.group(1)}rpm"
            break
    for token in parts + [path.stem]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*nm", token, flags=re.I)
        if m:
            load = f"{m.group(1)}Nm"
            break

    condition = f"{speed}|{load}" if speed != "unknown" and load != "unknown" else "unknown_condition"
    return speed, load, condition


def parse_label(path: Path, raw_dir: Path):
    rel = str(path.relative_to(raw_dir)).replace("\\", "/")
    rel_l = f"/{rel.lower()}/"
    stem_n = norm_name(path.stem)
    tokens = [t for t in stem_n.split("_") if t]

    if "/healthy/" in rel_l or "healthy" in stem_n:
        return "healthy", "healthy", "healthy", "healthy", "healthy_folder_or_name"

    label_binary = "faulty" if "/faulty/" in rel_l else "faulty"
    severity_set = {"mild", "severe", "medium", "moderate", "light", "heavy", "low", "high"}
    severity = next((t for t in tokens if t in severity_set), "unknown")
    gear_pair = next((t.upper() for t in tokens if re.fullmatch(r"gp\d+", t)), "unknown")

    mode_tokens = []
    for t in tokens:
        if t in severity_set:
            continue
        if re.fullmatch(r"gp\d+", t):
            continue
        mode_tokens.append(t)
    fault_mode = "_".join(mode_tokens).strip("_") if mode_tokens else "faulty_unknown"

    label_detail = f"{fault_mode}_{severity}" if severity != "unknown" else fault_mode
    return label_binary, label_detail, fault_mode, severity, gear_pair


def infer_candidate_sensors(sample_df: pd.DataFrame):
    cols = []
    for c in sample_df.columns:
        n = norm_name(c)
        if n in {"time", "timestamp", "index", "unnamed_0"}:
            continue
        if n.startswith("acc") or "acc" in n or "accelerometer" in n or "vibration" in n or "vib" in n:
            cols.append(str(c))
    return cols


def build_raw_metadata(raw_dir: Path, sample_rows=64):
    rows = []
    all_candidate_sensors = Counter()
    readable = 0

    csvs = sorted(raw_dir.rglob("*.csv"))
    for file_id, p in enumerate(csvs):
        head, sep, enc, err = read_csv_any(p, nrows=sample_rows)
        is_readable = head is not None
        if is_readable:
            readable += 1
            for c in infer_candidate_sensors(head):
                all_candidate_sensors[c] += 1

        speed, load, condition_id = parse_speed_load(p, raw_dir)
        label_binary, label_detail, fault_mode, severity, gear_pair = parse_label(p, raw_dir)
        rows.append({
            "file_id": file_id,
            "file_name": p.name,
            "relative_path": str(p.relative_to(raw_dir)),
            "source_absolute_path": norm_path(p),
            "readable": bool(is_readable),
            "read_error": err,
            "label_binary": label_binary,
            "label_detail": label_detail,
            "fault_mode": fault_mode,
            "severity": severity,
            "gear_pair": gear_pair,
            "speed_condition": speed,
            "load_condition": load,
            "condition_id": condition_id,
            "label_speed_load": f"{label_detail}|{speed}|{load}",
            "label_condition": f"{label_detail}|{condition_id}",
            "concept_detail": f"{label_detail}|{condition_id}",
        })

    meta = pd.DataFrame(rows)
    n_files = len(meta)
    sensor_candidates = [
        c for c, cnt in all_candidate_sensors.items()
        if cnt >= max(1, int(0.95 * max(1, readable)))
    ]
    sensor_candidates = sorted(sensor_candidates, key=lambda x: norm_name(x))
    return meta, sensor_candidates


def make_file_split(meta: pd.DataFrame):
    # Deterministic file-level split for sensor selection.
    # It is not a model test result; test is reserved and never used by sensor scoring.
    rng = np.random.RandomState(RANDOM_STATE)
    rows = []

    for concept, g in meta[meta["readable"] == True].groupby("concept_detail", sort=True):
        idx = list(g.index)
        idx = sorted(idx, key=lambda i: stable_int_seed(meta.loc[i, "relative_path"], concept))
        n = len(idx)

        if n >= 4:
            test_idx = [idx[0]]
            val_idx = [idx[1]]
            train_idx = idx[2:]
        elif n == 3:
            test_idx = [idx[0]]
            val_idx = [idx[1]]
            train_idx = [idx[2]]
        elif n == 2:
            test_idx = []
            val_idx = [idx[0]]
            train_idx = [idx[1]]
        else:
            test_idx = []
            val_idx = []
            train_idx = idx

        for i in train_idx:
            rows.append({"file_id": int(meta.loc[i, "file_id"]), "fixed_split": "train_pool"})
        for i in val_idx:
            rows.append({"file_id": int(meta.loc[i, "file_id"]), "fixed_split": "val"})
        for i in test_idx:
            rows.append({"file_id": int(meta.loc[i, "file_id"]), "fixed_split": "test"})

    split = pd.DataFrame(rows)
    out = meta.merge(split, on="file_id", how="left")
    out["fixed_split"] = out["fixed_split"].fillna("unused_unreadable")
    return out


def count_rows_fast(path: Path, encoding_hint="utf-8-sig"):
    # count data rows excluding header
    last = None
    for enc in [encoding_hint, "utf-8-sig", "utf-8", "latin1"]:
        if not enc:
            continue
        try:
            with path.open("r", encoding=enc, errors="ignore") as f:
                return max(0, sum(1 for _ in f) - 1)
        except Exception as e:
            last = e
    return 0


def build_window_index(meta_split: pd.DataFrame, window_size: int, step_size: int):
    rows = []
    global_id = 0
    for _, r in meta_split.iterrows():
        if not bool(r["readable"]):
            continue
        p = Path(r["source_absolute_path"])
        n_rows = count_rows_fast(p)
        if n_rows < window_size:
            n_windows = 0
        else:
            n_windows = int((n_rows - window_size) // step_size + 1)

        for w in range(n_windows):
            start = int(w * step_size)
            end = int(start + window_size)
            rows.append({
                "window_uid": f"{r['file_id']:04d}_{w:04d}",
                "file_id": int(r["file_id"]),
                "file_name": r["file_name"],
                "relative_path": r["relative_path"],
                "source_absolute_path": r["source_absolute_path"],
                "window_id_in_file": int(w),
                "window_id_global": int(global_id),
                "window_start": start,
                "window_end": end,
                "window_size": int(window_size),
                "step_size": int(step_size),
                "fixed_split": r["fixed_split"],
                "label_detail": r["label_detail"],
                "label_binary": r["label_binary"],
                "fault_mode": r["fault_mode"],
                "severity": r["severity"],
                "gear_pair": r["gear_pair"],
                "speed_condition": r["speed_condition"],
                "load_condition": r["load_condition"],
                "condition_id": r["condition_id"],
                "label_speed_load": r["label_speed_load"],
                "concept_detail": r["concept_detail"],
            })
            global_id += 1
    return pd.DataFrame(rows)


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
    sensors = task["sensors"]

    audit = {
        "file_name": file_name,
        "source_absolute_path": norm_path(source_path),
        "fixed_split": rows[0]["fixed_split"] if rows else "",
        "n_windows": len(rows),
        "status": "PASS",
        "error": "",
    }

    try:
        raw, _, _, err = read_csv_any(source_path, usecols=sensors)
        if raw is None:
            raise RuntimeError(err)

        out_rows = []
        for r in rows:
            base = {
                "window_uid": r["window_uid"],
                "file_id": int(r["file_id"]),
                "file_name": r["file_name"],
                "window_id_in_file": int(r["window_id_in_file"]),
                "window_id_global": int(r["window_id_global"]),
                "window_start": int(r["window_start"]),
                "window_end": int(r["window_end"]),
                "window_size": int(r["window_size"]),
                "step_size": int(r["step_size"]),
                "fixed_split": r["fixed_split"],
                "label_detail": r["label_detail"],
                "label_binary": r["label_binary"],
                "severity": r["severity"],
                "fault_mode": r["fault_mode"],
                "gear_pair": r["gear_pair"],
                "speed_condition": r["speed_condition"],
                "load_condition": r["load_condition"],
                "condition_id": r["condition_id"],
                "label_speed_load": r["label_speed_load"],
                "concept_detail": r["concept_detail"],
            }

            start = int(r["window_start"])
            end = int(r["window_end"])
            for sensor in sensors:
                vals = one_sensor_features(raw[sensor].iloc[start:end].to_numpy(dtype=np.float64, copy=False))
                for stat, value in vals.items():
                    base[f"{sensor}__audit__{stat}"] = value
            out_rows.append(base)

        return audit, out_rows
    except Exception as e:
        audit["status"] = "FAIL"
        audit["error"] = repr(e)
        return audit, []


def extract_features_trainval_only(window_index_df, sensors, n_jobs):
    keep = window_index_df[window_index_df["fixed_split"].isin(["train_pool", "val"])].copy()
    if (keep["fixed_split"] == "test").any():
        raise RuntimeError("test rows detected after train/val filter")

    tasks = []
    for file_name, g in keep.groupby("file_name", sort=True):
        tasks.append({
            "file_name": file_name,
            "source_absolute_path": g["source_absolute_path"].iloc[0],
            "rows": g.sort_values("window_id_in_file").to_dict("records"),
            "sensors": sensors,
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
                print(f"  Aalto train/val sensor feature extraction files {i}/{len(tasks)}", flush=True)

    audits = sorted(audits, key=lambda x: x["file_name"])
    feat = pd.DataFrame(feature_rows).sort_values(["fixed_split", "file_name", "window_id_in_file"]).reset_index(drop=True)
    return feat, audits


def get_feature_columns(df, sensors):
    return [c for c in df.columns if "__" in c and c.split("__", 1)[0] in sensors]


def get_sensor_from_feature(feature_name):
    return feature_name.split("__", 1)[0]


def prepare_xy(df, feature_cols, label_encoder=None):
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    med = X_df.median(numeric_only=True)
    X_df = X_df.fillna(med).fillna(0.0)

    if label_encoder is None:
        le = LabelEncoder()
        y = le.fit_transform(df["label_detail"].astype(str))
    else:
        le = label_encoder
        y = le.transform(df["label_detail"].astype(str))
    return X_df.to_numpy(dtype=np.float32), y, le, med


def apply_xy(df, feature_cols, le, med):
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(med).fillna(0.0)
    y = le.transform(df["label_detail"].astype(str))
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
        num_class=int(num_classes),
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


def compute_file_bootstrap_stability(train_df, feature_cols, le, med, n_bootstrap, top_k, n_jobs):
    sensors = sorted(set(get_sensor_from_feature(f) for f in feature_cols))
    top_k = min(int(top_k), len(sensors))
    selected_count = {s: 0 for s in sensors}
    rank_records = []
    file_labels = train_df[["file_name", "label_detail"]].drop_duplicates("file_name").reset_index(drop=True)
    rng = np.random.RandomState(RANDOM_STATE)

    for b in range(n_bootstrap):
        sampled_files = []
        for label, group in file_labels.groupby("label_detail", sort=True):
            sampled = resample(
                group,
                replace=True,
                n_samples=len(group),
                random_state=int(rng.randint(0, 1_000_000)),
            )
            sampled_files.extend(sampled["file_name"].tolist())

        sampled_df = pd.concat([train_df[train_df["file_name"] == f] for f in sampled_files], ignore_index=True)
        X_b, y_b = apply_xy(sampled_df, feature_cols, le, med)
        clf = make_lgbm(len(le.classes_), n_jobs, RANDOM_STATE + b)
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
        "stability": [selected_count[s] / max(1, n_bootstrap) for s in sensors],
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
    df_sensor = df_sensor.sort_values("sensor_score", ascending=False).reset_index(drop=True)
    df_sensor["rank"] = np.arange(1, len(df_sensor) + 1)
    return df_sensor


def file_level_metrics(df, proba, classes):
    p = pd.DataFrame(proba, columns=classes)
    p["file_name"] = df["file_name"].to_numpy()
    p["y_true"] = df["label_detail"].to_numpy()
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


def group_val_metrics(train_df, val_df, feature_cols, le, med, groups, n_jobs):
    rows = []
    for group_name, sensors in groups.items():
        sensors = list(sensors)
        cols = [c for c in feature_cols if get_sensor_from_feature(c) in set(sensors)]
        if not cols:
            continue
        Xtr, ytr = apply_xy(train_df, cols, le, med)
        Xv, yv = apply_xy(val_df, cols, le, med)
        clf = make_lgbm(len(le.classes_), n_jobs, RANDOM_STATE)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xv)
        proba = clf.predict_proba(Xv)
        fm = file_level_metrics(val_df, proba, list(le.classes_))
        rows.append({
            "group_name": group_name,
            "sensors": ",".join(sensors),
            "n_sensors": len(sensors),
            "n_features": len(cols),
            "val_window_acc": float(accuracy_score(yv, pred)),
            "val_window_macro_f1": float(f1_score(yv, pred, average="macro", zero_division=0)),
            "val_window_balanced_acc": float(balanced_accuracy_score(yv, pred)),
            **fm,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--raw_dir", default="")
    parser.add_argument("--n_jobs", type=int, default=14)
    parser.add_argument("--n_bootstrap", type=int, default=30)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--window_size", type=int, default=4096)
    parser.add_argument("--overlap_ratio", type=float, default=0.5)
    parser.add_argument("--max_windows_per_file", type=int, default=0, help="0 means use all windows.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else find_default_raw_dir(root)

    out_base = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    data_dir = root / "data" / PROJECT / DATASET / "05_feature_sets" / "sensor_selection_trainval_only"
    ledger_dir = root / "ledger" / PROJECT / DATASET / "phase2_steps"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm_path(out_dir)}")
    for p in [out_dir, table_dir, log_dir, data_dir, ledger_dir]:
        ensure_dir(p)

    status = "PASS"
    issues = []
    fatal_issues = []

    if raw_dir is None or not raw_dir.exists():
        raise SystemExit("Aalto raw_dir not found. Provide --raw_dir.")

    step_size = int(round(args.window_size * (1.0 - args.overlap_ratio)))
    if step_size <= 0:
        raise SystemExit("Invalid step_size from window_size and overlap_ratio.")

    print("  building Aalto raw metadata and candidate sensors", flush=True)
    meta, sensors = build_raw_metadata(raw_dir)
    if len(sensors) == 0:
        raise SystemExit("No accelerometer/vibration sensor columns found.")
    if len(sensors) < 2:
        issues.append("very_few_candidate_sensors")

    meta_split = make_file_split(meta)
    split_counts = meta_split["fixed_split"].value_counts().to_dict()

    print("  building Aalto window index for sensor selection", flush=True)
    wi = build_window_index(meta_split, args.window_size, step_size)

    if args.max_windows_per_file and args.max_windows_per_file > 0:
        wi = (
            wi.sort_values(["file_name", "window_id_in_file"])
            .groupby("file_name", group_keys=False)
            .head(int(args.max_windows_per_file))
            .reset_index(drop=True)
        )
        issues.append(f"max_windows_per_file_applied_{args.max_windows_per_file}")

    n_test_windows_available = int((wi["fixed_split"] == "test").sum()) if not wi.empty else 0
    n_test_windows_used = 0

    trainval_wi = wi[wi["fixed_split"].isin(["train_pool", "val"])].copy()
    if (trainval_wi["fixed_split"] == "test").any():
        raise SystemExit("test leakage detected in train/val sensor selection window index.")

    write_csv(out_dir / "01_aalto_raw_metadata_with_selection_split.csv", meta_split)
    write_csv(out_dir / "02_aalto_window_index_for_sensor_selection.csv", wi)

    print("  extracting Aalto train/val-only sensor audit features", flush=True)
    feature_df, audit_rows = extract_features_trainval_only(trainval_wi, sensors, args.n_jobs)
    if not feature_df.empty and (feature_df["fixed_split"] == "test").any():
        raise SystemExit("test leakage detected in sensor selection feature table")

    n_file_fail = sum(1 for r in audit_rows if r["status"] != "PASS")
    feature_cols = get_feature_columns(feature_df, sensors)

    if n_file_fail:
        status = "REVIEW_REQUIRED"
        issues.append(f"file_feature_extraction_fail_{n_file_fail}")
    if len(feature_cols) == 0:
        raise SystemExit("No sensor audit features extracted.")

    train_df = feature_df[feature_df["fixed_split"] == "train_pool"].copy()
    val_df = feature_df[feature_df["fixed_split"] == "val"].copy()

    if train_df.empty or val_df.empty:
        raise SystemExit("Empty train_pool or val after selection split.")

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
        n_jobs=max(1, args.n_jobs),
    )

    sensor_scores = aggregate_sensor_scores(disc, imp, stability)
    val_metrics = single_sensor_val_metrics(train_df, val_df, feature_cols, le, med, args.n_jobs)
    sensor_scores = sensor_scores.merge(val_metrics, on="sensor", how="left")
    sensor_scores = sensor_scores.sort_values("rank").reset_index(drop=True)

    top_k = min(int(args.top_k), len(sensor_scores))
    formal_topk = sensor_scores.head(top_k)["sensor"].tolist()
    strict_core = sensor_scores[
        (sensor_scores["rank"] <= top_k)
        & (sensor_scores["stability"].astype(float) >= STABILITY_THRESHOLD)
    ]["sensor"].tolist()

    # For Aalto, do not force MCC5's 3-sensor contract. Report both train-only top-k and all dataset-native accelerometers.
    all_acc = sensors
    groups = {}
    for k in range(1, len(sensor_scores) + 1):
        groups[f"top{k}_by_train_only_score"] = sensor_scores.head(k)["sensor"].tolist()
    groups["all_dataset_native_accelerometers"] = all_acc
    if strict_core:
        groups["strict_core_rank_topk_stable"] = strict_core
    group_metrics = group_val_metrics(train_df, val_df, feature_cols, le, med, groups, args.n_jobs)

    # Recommendation: default to train-only top-k as the direct analogue of MCC5; if all-acc is clearly better on val,
    # record it as human-review candidate instead of silently switching.
    recommended = formal_topk
    recommendation_policy = f"top-{top_k} by train-only sensor_score; validation only reported for sanity/human review"
    human_review_required = False

    if not group_metrics.empty:
        topk_name = f"top{top_k}_by_train_only_score"
        topk_row = group_metrics[group_metrics["group_name"] == topk_name]
        all_row = group_metrics[group_metrics["group_name"] == "all_dataset_native_accelerometers"]
        if len(topk_row) and len(all_row):
            topk_acc = float(topk_row["val_file_acc"].iloc[0])
            all_acc_val = float(all_row["val_file_acc"].iloc[0])
            topk_f1 = float(topk_row["val_file_macro_f1"].iloc[0])
            all_f1 = float(all_row["val_file_macro_f1"].iloc[0])
            if all_acc_val > topk_acc + 1e-9 or all_f1 > topk_f1 + 1e-9:
                human_review_required = True
                issues.append("all_accelerometers_val_sanity_better_than_topk_review_before_lock")

    feature_csv = data_dir / "aalto_sensor_selection_trainval_features.csv"
    audit_csv = out_dir / "03_sensor_selection_file_audit_trainval_only.csv"
    feature_copy_csv = out_dir / "04_sensor_selection_trainval_features.csv"
    disc_csv = table_dir / "01_feature_discriminability_scores_train_only.csv"
    imp_csv = table_dir / "02_feature_model_contribution_scores_train_only.csv"
    stability_csv = table_dir / "03_sensor_bootstrap_stability_train_only.csv"
    rank_csv = table_dir / "04_sensor_bootstrap_rank_records_train_only.csv"
    score_csv = table_dir / "05_sensor_selection_scores_trainval_only.csv"
    val_csv = table_dir / "06_single_sensor_val_sanity_metrics.csv"
    group_val_csv = table_dir / "07_sensor_group_val_sanity_metrics.csv"

    write_csv(feature_csv, feature_df)
    write_csv(audit_csv, audit_rows)
    write_csv(feature_copy_csv, feature_df)
    write_csv(disc_csv, disc)
    write_csv(imp_csv, imp)
    write_csv(stability_csv, stability)
    write_csv(rank_csv, rank_records)
    write_csv(score_csv, sensor_scores)
    write_csv(val_csv, val_metrics)
    write_csv(group_val_csv, group_metrics)

    lock = {
        "status": status,
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "created_at": now_str(),
        "raw_dir": norm_path(raw_dir),
        "candidate_sensor_columns": sensors,
        "candidate_sensor_policy": "dataset-native accelerometer/vibration columns only; torque/encoder/time columns are not main diagnostic sensors",
        "selection_method": "MCC5 V5-00F analogue: train/val-only audit features; train-only discriminability + train-only LightGBM gain + train-only file-bootstrap stability; validation only sanity/human review.",
        "window_policy_for_selection": {
            "window_size": int(args.window_size),
            "step_size": int(step_size),
            "overlap_ratio": float(args.overlap_ratio),
            "note": "This is the window construction used for sensor selection. It should be aligned with the later Aalto window contract before formal feature extraction."
        },
        "n_raw_files": int(len(meta)),
        "n_readable_raw_files": int(meta["readable"].sum()) if "readable" in meta else 0,
        "split_counts_files": {str(k): int(v) for k, v in split_counts.items()},
        "n_windows_total_selection_index": int(len(wi)),
        "n_train_windows": int((feature_df["fixed_split"] == "train_pool").sum()) if not feature_df.empty else 0,
        "n_val_windows": int((feature_df["fixed_split"] == "val").sum()) if not feature_df.empty else 0,
        "n_test_windows_available_but_not_used": n_test_windows_available,
        "n_test_windows_used": n_test_windows_used,
        "n_feature_rows": int(len(feature_df)),
        "n_feature_cols": int(len(feature_cols)),
        "n_file_audit_fail": int(n_file_fail),
        "method_weights": {
            "alpha_discriminability": ALPHA_DISCRIMINABILITY,
            "beta_model_contribution": BETA_MODEL_CONTRIBUTION,
            "gamma_stability": GAMMA_STABILITY,
        },
        "top_k": int(top_k),
        "stability_threshold": STABILITY_THRESHOLD,
        "formal_topk_sensors": formal_topk,
        "strict_core_sensors": strict_core,
        "all_dataset_native_accelerometers": all_acc,
        "recommended_sensors_pending_review": recommended,
        "recommendation_policy": recommendation_policy,
        "human_review_required": bool(human_review_required),
        "score_csv": norm_path(score_csv),
        "group_val_sanity_csv": norm_path(group_val_csv),
        "feature_extraction_done": False,
        "final_feature_set_created": False,
        "training_for_paper_result_done": False,
        "n_test_rows_used": 0,
        "issues": issues,
        "fatal_issues": fatal_issues,
    }

    lock_path = data_dir / "aalto_sensor_selection_trainval_only_lock.json"
    write_json(lock_path, lock)
    write_json(out_dir / "05_aalto_sensor_selection_trainval_only_lock.json", lock)
    write_json(out_dir / "run_manifest.json", lock)

    readme = f"""# {STEP}

## 做什么
按 MCC5 V5-00F 的 train/val-only 传感器筛选逻辑，重新对 Aalto dataset-native accelerometer 传感器做正式重选。

## 输入
- raw_dir: `{norm_path(raw_dir)}`
- raw CSV only

## 方法边界
- 只使用 train_pool + val。
- test 文件/窗口保留但不进入 sensor scoring。
- sensor score = train-only discriminability + train-only LightGBM contribution + train-only bootstrap stability。
- validation 只作为 sanity / human review，不自动替代 train-only top-k。
- 不提取正式 time-WPT 特征，不训练论文结果模型。

## 输出
- `{norm_path(lock_path)}`
- `{norm_path(score_csv)}`
- `{norm_path(group_val_csv)}`

## 结果
- status = `{status}`
- candidate_sensor_columns = `{sensors}`
- formal_topk_sensors = `{formal_topk}`
- strict_core_sensors = `{strict_core}`
- all_dataset_native_accelerometers = `{all_acc}`
- human_review_required = `{human_review_required}`
- n_test_rows_used = `0`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 状态

```text
status = {status}
issues = {issues}
fatal_issues = {fatal_issues}
```

## 这一步做什么

重新按照 MCC5 V5-00F 的方法对 Aalto 传感器进行 train/val-only 重选，而不是沿用前面的可用性筛选。

## 关键结果

```text
candidate_sensor_columns = {sensors}
top_k = {top_k}
formal_topk_sensors = {formal_topk}
strict_core_sensors = {strict_core}
all_dataset_native_accelerometers = {all_acc}
n_train_windows = {lock["n_train_windows"]}
n_val_windows = {lock["n_val_windows"]}
n_test_windows_available_but_not_used = {n_test_windows_available}
n_test_windows_used = 0
human_review_required = {human_review_required}
```

## 注意

本步骤不创建正式 feature set；后续 Aalto 特征提取必须另起一步，并读取本步骤人工确认后的 sensor lock。
"""
    ledger_path = ledger_dir / "41_V5_08A3R_Aalto_trainval_only_sensor_reselection.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    hash_csv = out_dir / "06_output_hashes.csv"
    output_files = [
        out_dir / "01_aalto_raw_metadata_with_selection_split.csv",
        out_dir / "02_aalto_window_index_for_sensor_selection.csv",
        audit_csv,
        feature_copy_csv,
        disc_csv,
        imp_csv,
        stability_csv,
        rank_csv,
        score_csv,
        val_csv,
        group_val_csv,
        lock_path,
        out_dir / "05_aalto_sensor_selection_trainval_only_lock.json",
        out_dir / "run_manifest.json",
        out_dir / "README.md",
        ledger_path,
    ]
    write_csv(hash_csv, output_hash_rows(output_files))

    print(f"status={status}")
    print(f"main_status=AALTO_TRAINVAL_ONLY_SENSOR_RESELECTION_READY")
    print(f"raw_dir={norm_path(raw_dir)}")
    print(f"candidate_sensor_columns={sensors}")
    print(f"window_size={args.window_size}")
    print(f"step_size={step_size}")
    print(f"overlap_ratio={args.overlap_ratio}")
    print(f"n_raw_files={len(meta)}")
    print(f"n_readable_raw_files={int(meta['readable'].sum())}")
    print(f"split_counts_files={lock['split_counts_files']}")
    print(f"n_train_windows={lock['n_train_windows']}")
    print(f"n_val_windows={lock['n_val_windows']}")
    print(f"n_test_windows_available_but_not_used={n_test_windows_available}")
    print(f"n_test_windows_used=0")
    print(f"n_feature_rows={len(feature_df)}")
    print(f"n_feature_cols={len(feature_cols)}")
    print(f"formal_topk_sensors={formal_topk}")
    print(f"strict_core_sensors={strict_core}")
    print(f"all_dataset_native_accelerometers={all_acc}")
    print(f"human_review_required={human_review_required}")
    print("feature_extraction_done=False")
    print("final_feature_set_created=False")
    print("training_for_paper_result_done=False")
    print(f"score_csv={norm_path(score_csv)}")
    print(f"group_val_sanity_csv={norm_path(group_val_csv)}")
    print(f"lock_path={norm_path(lock_path)}")
    print(f"output_dir={norm_path(out_dir)}")
    print(f"ledger_file={norm_path(ledger_path)}")

    if status not in {"PASS", "REVIEW_REQUIRED"}:
        sys.exit(1)


if __name__ == "__main__":
    main()
