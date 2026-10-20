#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09E_paderborn_c63_native_time_wpt_feature_extraction.py

Paderborn second external dataset:
C63-native raw-derived compact time-WPT feature extraction.

This is the FIFTH step for the second external dataset.

It DOES:
    - read SIGNAL_OK metadata and window index locked by 09D2
    - load raw .mat files from ./Paderborn
    - extract compact time-WPT features from locked channels
    - write one formal C63-native feature table

It DOES NOT:
    - train
    - create train/val/test split
    - use test
    - read Aalto / V3 / archive / old outputs / cache

Formal inputs from 09D2:
    data/kcte_rra_v5/Paderborn/01_metadata/
      paderborn_metadata_contract_filtered_signal_ok.csv

    data/kcte_rra_v5/Paderborn/03_windows/
      paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv

    data/kcte_rra_v5/Paderborn/06_locks/
      paderborn_signal_window_contract_lock_SIGNAL_OK.json

Main output:
    data/kcte_rra_v5/Paderborn/04_features/
      paderborn_C63_native_time_wpt_w8192_s8192.csv

Feature contract:
    phase_current_1, phase_current_2, vibration_1
    each channel:
      11 time features + 14 WPT features
    total:
      3 × 21 = 63 features

Important:
    Each window is standardized independently before feature extraction,
    following the MCC5/Aalto v5_00M-derived feature formula.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import shutil
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy import stats


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09E_Paderborn_C63_native_time_WPT_feature_extraction"

# C63 rule:
# The raw window is standardized before feature extraction, so mean/std/rms/variance
# are near-constant and are excluded, matching the main C63_no_constant_time policy.
# Per channel: 7 effective time features + 14 WPT features = 21.
TIME_FEATURE_NAMES = [
    "skewness",
    "kurtosis",
    "peak_to_peak",
    "crest_factor",
    "impulse_factor",
    "clearance_factor",
    "waveform_factor",
]

WPT_FEATURE_NAMES = [
    "wpt_band_0_energy_ratio",
    "wpt_band_1_energy_ratio",
    "wpt_band_2_energy_ratio",
    "wpt_band_3_energy_ratio",
    "wpt_band_4_energy_ratio",
    "wpt_band_5_energy_ratio",
    "wpt_band_6_energy_ratio",
    "wpt_band_7_energy_ratio",
    "wpt_low_band_energy_ratio",
    "wpt_mid_band_energy_ratio",
    "wpt_high_band_energy_ratio",
    "wpt_energy_entropy",
    "wpt_max_band_energy_ratio",
    "wpt_max_band_index",
]

FORBIDDEN_INPUT_TOKENS = [
    "data/v3", "data\\v3",
    "data/kcte_rra_v3", "data\\kcte_rra_v3",
    "outputs/kcte_rra_v3", "outputs\\kcte_rra_v3",
    "archive_before_rebuild",
    "archive_v3_contaminated",
    "old_data", "old_outputs", "old_src",
    "cache", "caches",
    "Aalto Gear Failure Dataset 3012Hz",
    "08_external_replication",
]

DEFAULT_CHANNELS = [
    {"channel_name": "phase_current_1", "mat_path": "Y[1].Data", "role": "high_frequency_current"},
    {"channel_name": "phase_current_2", "mat_path": "Y[2].Data", "role": "high_frequency_current"},
    {"channel_name": "vibration_1", "mat_path": "Y[6].Data", "role": "high_frequency_vibration"},
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def sha256_file(path, max_size=256 * 1024 * 1024):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large_gt_256MB"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def check_input_path(path):
    p = str(path).replace("\\", "/").lower()
    for token in FORBIDDEN_INPUT_TOKENS:
        if token.replace("\\", "/").lower() in p:
            raise SystemExit(f"Forbidden input path detected: {path}")
    if "paderborn" not in p and "kcte_rra_v5" not in p:
        raise SystemExit(f"Input path is not a Paderborn/V5 path: {path}")


def read_csv(path, label):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing {label}: {norm(path)}")
    check_input_path(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def read_json(path, label):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing {label}: {norm(path)}")
    check_input_path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def output_hash_rows(paths):
    rows = []
    for p in paths:
        p = Path(p)
        rows.append({
            "path": norm(p),
            "exists": bool(p.exists()),
            "size_bytes": int(p.stat().st_size) if p.exists() else "",
            "sha256": sha256_file(p) if p.exists() and p.is_file() else "",
        })
    return pd.DataFrame(rows)


def clean_signal(x):
    x = np.asarray(x, dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def standardize_clean(x):
    x = clean_signal(x)
    x = x - np.mean(x)
    sd = np.std(x)
    if sd > 1e-12:
        x = x / sd
    return x


def safe_divide(a, b, eps=1e-12):
    return float(a / (b + eps))


def extract_time_features(x):
    x = np.asarray(x, dtype=np.float64)
    abs_x = np.abs(x)

    mean_val = np.mean(x)
    rms = np.sqrt(np.mean(x ** 2))
    std = np.std(x)
    var = np.var(x)
    sk = stats.skew(x)
    ku = stats.kurtosis(x, fisher=False)
    peak_to_peak = np.ptp(x)
    peak = np.max(abs_x)
    mean_abs = np.mean(abs_x)
    sqrt_abs_mean = np.mean(np.sqrt(abs_x))

    return {
        "mean": float(mean_val),
        "std": float(std),
        "rms": float(rms),
        "variance": float(var),
        "skewness": float(np.nan_to_num(sk, nan=0.0, posinf=0.0, neginf=0.0)),
        "kurtosis": float(np.nan_to_num(ku, nan=0.0, posinf=0.0, neginf=0.0)),
        "peak_to_peak": float(peak_to_peak),
        "crest_factor": safe_divide(peak, rms),
        "impulse_factor": safe_divide(peak, mean_abs),
        "clearance_factor": safe_divide(peak, sqrt_abs_mean ** 2),
        "waveform_factor": safe_divide(rms, mean_abs),
    }


def extract_wpt_features(x, eps=1e-12):
    x = clean_signal(x)
    wp = pywt.WaveletPacket(data=x, wavelet="db4", mode="symmetric", maxlevel=3)

    try:
        nodes = wp.get_level(3, order="freq")
    except Exception:
        nodes = wp.get_level(3, order="natural")

    energies = np.array([np.sum(np.asarray(node.data, dtype=np.float64) ** 2) for node in nodes], dtype=np.float64)
    total_energy = np.sum(energies) + eps
    ratios = energies / total_energy
    ratio_safe = np.clip(ratios, eps, 1.0)
    entropy = -np.sum(ratio_safe * np.log(ratio_safe))

    out = {}
    for i, r in enumerate(ratios):
        out[f"wpt_band_{i}_energy_ratio"] = float(r)

    out["wpt_low_band_energy_ratio"] = float(np.sum(ratios[0:2]))
    out["wpt_mid_band_energy_ratio"] = float(np.sum(ratios[2:6]))
    out["wpt_high_band_energy_ratio"] = float(np.sum(ratios[6:8]))
    out["wpt_energy_entropy"] = float(entropy)
    out["wpt_max_band_energy_ratio"] = float(np.max(ratios))
    out["wpt_max_band_index"] = float(np.argmax(ratios))

    return {k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)) for k, v in out.items()}


def feature_names_for_channels(channels):
    names = []
    for ch in channels:
        channel_name = ch["channel_name"]
        for f in TIME_FEATURE_NAMES:
            names.append(f"{channel_name}__time__{f}")
        for f in WPT_FEATURE_NAMES:
            names.append(f"{channel_name}__wpt__{f}")
    return names


def loadmat_simplified(path):
    try:
        import scipy.io
    except Exception as e:
        raise RuntimeError(f"scipy is required to read .mat files: {repr(e)}")

    try:
        return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False, simplify_cells=True)
    except TypeError:
        return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)


def matlab_obj_to_python(obj):
    if hasattr(obj, "_fieldnames"):
        return {f: matlab_obj_to_python(getattr(obj, f)) for f in obj._fieldnames}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            if obj.shape == ():
                return matlab_obj_to_python(obj.item())
            return [matlab_obj_to_python(x) for x in obj.flat]
        return obj
    if isinstance(obj, (list, tuple)):
        return [matlab_obj_to_python(x) for x in obj]
    return obj


def get_single_root(mat):
    keys = [k for k in mat.keys() if not str(k).startswith("__")]
    if len(keys) == 1:
        return matlab_obj_to_python(mat[keys[0]]), keys[0]
    return matlab_obj_to_python(mat), ""


def parse_path_tokens(path):
    tokens = []
    for part in str(path).split("."):
        m = __import__("re").fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]", part)
        if m:
            tokens.append((m.group(1), int(m.group(2))))
        else:
            tokens.append((part, None))
    return tokens


def resolve_path(root, path):
    obj = root
    for name, idx in parse_path_tokens(path):
        if isinstance(obj, dict):
            if name not in obj:
                raise KeyError(f"Missing key {name} in path {path}")
            obj = obj[name]
        else:
            if hasattr(obj, name):
                obj = getattr(obj, name)
            else:
                raise KeyError(f"Missing attribute {name} in path {path}")

        obj = matlab_obj_to_python(obj)

        if idx is not None:
            if isinstance(obj, (list, tuple)):
                obj = obj[idx]
            elif isinstance(obj, np.ndarray):
                obj = obj[idx]
            else:
                raise KeyError(f"Object at {name} is not indexable in path {path}")
            obj = matlab_obj_to_python(obj)

    return obj


def get_1d_signal(root, mat_path):
    arr = resolve_path(root, mat_path)
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Path {mat_path} is not numeric: dtype={arr.dtype}")
    arr = arr.astype(np.float64, copy=False)
    return arr


def extract_window_features(signals, start_idx, end_idx, channels):
    feats = {}
    for ch in channels:
        channel_name = ch["channel_name"]
        x = signals[channel_name][int(start_idx):int(end_idx)]
        if len(x) != int(end_idx) - int(start_idx):
            raise RuntimeError(f"Bad slice length for {channel_name}: {len(x)} vs {int(end_idx)-int(start_idx)}")
        x = standardize_clean(x)

        t = extract_time_features(x)
        w = extract_wpt_features(x)

        for k in TIME_FEATURE_NAMES:
            feats[f"{channel_name}__time__{k}"] = t[k]
        for k in WPT_FEATURE_NAMES:
            feats[f"{channel_name}__wpt__{k}"] = w[k]

    return feats


def metadata_for_window_row(r, channels, feature_contract_id):
    label_main = str(r.get("label_main", ""))
    condition_id = str(r.get("condition_id", ""))
    bearing_code = str(r.get("bearing_code", ""))

    return {
        "window_id": str(r.get("file_key", "")) + f"__w{int(r.get('window_id_in_record', 0)):04d}",
        "record_id": r.get("record_id", ""),
        "file_key": r.get("file_key", ""),
        "relative_path": r.get("relative_path", ""),
        "bearing_code": bearing_code,
        "label_main": label_main,
        "label_binary": r.get("label_binary", ""),
        "label_family4": r.get("label_family4", label_main),
        "label_code32": r.get("label_code32", bearing_code),
        "condition_id": condition_id,
        "N_token": r.get("N_token", ""),
        "M_token": r.get("M_token", ""),
        "F_token": r.get("F_token", ""),
        "concept_main_condition": r.get("concept_main_condition", f"{label_main}__{condition_id}"),
        "concept_binary_condition": r.get("concept_binary_condition", ""),
        "concept_code_condition": r.get("concept_code_condition", ""),
        "window_id_in_record": int(r.get("window_id_in_record", 0)),
        "window_id_global": int(r.get("window_id_global", 0)),
        "window_start": int(r.get("window_start", 0)),
        "window_end": int(r.get("window_end", 0)),
        "window_size": int(r.get("window_size", 8192)),
        "step_size": int(r.get("step_size", 8192)),
        "signal_length": int(r.get("signal_length", 0)),
        "sensor_group_name": "paderborn_hf3",
        "sensor_list": ",".join([c["channel_name"] for c in channels]),
        "n_sensors": len(channels),
        "feature_contract_id": feature_contract_id,
        "feature_family": "paderborn_C63_native_time_wpt",
    }


def extract_record_task(task):
    file_key = str(task["file_key"])
    relative_path = str(task["relative_path"])
    source_path = Path(task["source_path"])
    rows_meta = task["rows_meta"]
    channels = task["channels"]
    feature_names = task["feature_names"]
    feature_contract_id = task["feature_contract_id"]
    temp_root = Path(task["temp_root"])
    part_idx = int(task["part_idx"])

    audit = {
        "part_idx": part_idx,
        "file_key": file_key,
        "relative_path": relative_path,
        "n_windows": len(rows_meta),
        "status": "PASS",
        "error": "",
        "temp_part_path": "",
    }

    try:
        mat = loadmat_simplified(source_path)
        root_obj, root_key = get_single_root(mat)

        signals = {}
        for ch in channels:
            channel_name = ch["channel_name"]
            signal = get_1d_signal(root_obj, ch["mat_path"])
            signals[channel_name] = signal

        out_rows = []
        for r in rows_meta:
            start_idx = int(r["window_start"])
            end_idx = int(r["window_end"])
            if end_idx <= start_idx:
                raise RuntimeError(f"bad window range: {file_key}, {start_idx}, {end_idx}")

            for ch in channels:
                if end_idx > len(signals[ch["channel_name"]]):
                    raise RuntimeError(
                        f"window exceeds signal length: {file_key}, {ch['channel_name']}, end={end_idx}, n={len(signals[ch['channel_name']])}"
                    )

            meta = metadata_for_window_row(r, channels, feature_contract_id)
            feats = extract_window_features(signals, start_idx, end_idx, channels)
            for c in feature_names:
                meta[c] = feats[c]
            out_rows.append(meta)

        temp_root.mkdir(parents=True, exist_ok=True)
        safe_stem = Path(relative_path).stem.replace(" ", "_").replace("/", "_").replace("\\", "_")
        out_path = temp_root / f"{part_idx:05d}_{safe_stem}.csv"
        pd.DataFrame(out_rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        audit["temp_part_path"] = norm(out_path)

    except Exception as e:
        audit["status"] = "FAIL"
        audit["error"] = repr(e) + "\n" + traceback.format_exc()
        audit["temp_part_path"] = ""

    return audit


def build_tasks(window_df, metadata_df, raw_dir, temp_root, channels, feature_names, feature_contract_id, max_records=None):
    meta_cols = [
        "record_id", "file_key", "relative_path", "bearing_code",
        "label_binary", "label_family4", "label_code32", "label_main",
        "N_token", "M_token", "F_token", "condition_id",
        "concept_main_condition", "concept_binary_condition", "concept_code_condition",
    ]
    for c in meta_cols:
        if c not in metadata_df.columns:
            metadata_df[c] = ""

    meta_small = metadata_df[meta_cols].copy()
    df = window_df.merge(meta_small, on=["record_id", "file_key", "relative_path", "bearing_code", "label_main", "condition_id"], how="left", suffixes=("", "_meta"))

    tasks = []
    groups = list(df.groupby("file_key", sort=True))
    if max_records is not None:
        groups = groups[: int(max_records)]

    for part_idx, (file_key, g) in enumerate(groups):
        r0 = g.iloc[0]
        source_path = Path(raw_dir) / str(r0["relative_path"])
        tasks.append({
            "part_idx": part_idx,
            "file_key": str(file_key),
            "relative_path": str(r0["relative_path"]),
            "source_path": norm(source_path),
            "rows_meta": g.sort_values("window_id_in_record").to_dict(orient="records"),
            "channels": channels,
            "feature_names": feature_names,
            "feature_contract_id": feature_contract_id,
            "temp_root": norm(temp_root),
        })
    return tasks


def concat_parts(audit_df, output_csv, feature_names):
    ok = audit_df[audit_df["status"] == "PASS"].copy()
    if ok.empty:
        raise RuntimeError("No successful temp parts to concatenate.")

    frames = []
    for p in ok["temp_part_path"].tolist():
        frames.append(pd.read_csv(p, encoding="utf-8-sig"))

    out = pd.concat(frames, axis=0, ignore_index=True)
    out = out.sort_values("window_id_global").reset_index(drop=True)

    # Ensure feature cols are numeric and in expected count.
    missing = [c for c in feature_names if c not in out.columns]
    if missing:
        raise RuntimeError(f"Missing extracted feature columns: {missing[:20]}")

    for c in feature_names:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return out


def feature_table_audit(df, feature_names, expected_windows):
    values = df[feature_names].to_numpy(dtype=np.float64)
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())

    rows = [
        {"metric": "n_rows", "value": int(len(df))},
        {"metric": "expected_n_windows", "value": int(expected_windows)},
        {"metric": "n_features", "value": int(len(feature_names))},
        {"metric": "n_nan", "value": nan_count},
        {"metric": "n_inf", "value": inf_count},
        {"metric": "n_records", "value": int(df["file_key"].nunique())},
        {"metric": "n_label_main", "value": int(df["label_main"].nunique())},
        {"metric": "n_conditions", "value": int(df["condition_id"].nunique())},
        {"metric": "n_concept_main_condition", "value": int(df["concept_main_condition"].nunique())},
    ]

    per_record = df.groupby("file_key").size()
    rows += [
        {"metric": "per_record_windows_min", "value": int(per_record.min())},
        {"metric": "per_record_windows_median", "value": float(per_record.median())},
        {"metric": "per_record_windows_max", "value": int(per_record.max())},
    ]
    return pd.DataFrame(rows)


def count_table(df, cols, name):
    if df.empty:
        return pd.DataFrame(columns=cols + [name])
    return df.groupby(cols, dropna=False).size().reset_index(name=name).sort_values(cols).reset_index(drop=True)


def write_readme(path, out_dir, feature_csv, summary, status):
    text = f"""# {STEP}

## 做什么
从 Paderborn SIGNAL_OK raw `.mat` records 中提取 C63-native compact time-WPT 特征。输入来自 09D2 的 SIGNAL_OK metadata/window index。

## 输入
```text
data\\kcte_rra_v5\\Paderborn\\01_metadata\\paderborn_metadata_contract_filtered_signal_ok.csv
data\\kcte_rra_v5\\Paderborn\\03_windows\\paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv
data\\kcte_rra_v5\\Paderborn\\06_locks\\paderborn_signal_window_contract_lock_SIGNAL_OK.json
```

## 输出
```text
feature_csv = {norm(feature_csv)}
output_dir = {norm(out_dir)}
```

## 输出结果
```text
status = {status}
training_run = False
split_created = False
n_test_rows_used = 0
```

## 特征
```text
phase_current_1, phase_current_2, vibration_1
每通道 11 个 time + 14 个 WPT
总特征数 = 63
```
"""
    write_text(path, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw_dir", default="Paderborn")
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--max_records", type=int, default=None, help="Optional smoke test: only process first N records.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    raw_dir = root / args.raw_dir
    if not raw_dir.exists():
        raise SystemExit(f"Missing raw dir: {norm(raw_dir)}")
    check_input_path(raw_dir)

    # Formal SIGNAL_OK inputs from 09D2.
    meta_csv = root / "data" / PROJECT / DATASET / "01_metadata" / "paderborn_metadata_contract_filtered_signal_ok.csv"
    window_csv = root / "data" / PROJECT / DATASET / "03_windows" / "paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv"
    signal_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_signal_window_contract_lock_SIGNAL_OK.json"
    exception_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_bad_record_exception_lock.json"

    meta = read_csv(meta_csv, "09D2 filtered SIGNAL_OK metadata")
    window = read_csv(window_csv, "09D2 SIGNAL_OK window index")
    signal_lock = read_json(signal_lock_json, "09D2 SIGNAL_OK signal/window lock")
    exception_lock = read_json(exception_lock_json, "09D2 bad-record exception lock")

    channels = signal_lock.get("channels", DEFAULT_CHANNELS)
    if not channels:
        channels = DEFAULT_CHANNELS

    feature_contract_id = "paderborn_C63_native_time_wpt_w8192_s8192_v1"
    feature_names = feature_names_for_channels(channels)

    expected_n_features = int(len(channels) * (len(TIME_FEATURE_NAMES) + len(WPT_FEATURE_NAMES)))
    if expected_n_features != len(feature_names):
        raise SystemExit("Internal feature name count error.")
    if expected_n_features != 63:
        raise SystemExit(f"Expected C63 = 63 features, got {expected_n_features}. Check selected channels.")

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    data_feature_dir = root / "data" / PROJECT / DATASET / "04_features"
    data_feature_set_dir = root / "data" / PROJECT / DATASET / "05_feature_sets"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, data_feature_dir, data_feature_set_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    temp_root = out_dir / "_tmp_parts"
    if temp_root.exists() and args.overwrite:
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    feature_csv = data_feature_dir / "paderborn_C63_native_time_wpt_w8192_s8192.csv"
    feature_names_json = data_feature_set_dir / "F_paderborn_C63_native_feature_names.json"
    feature_lock_json = lock_dir / "paderborn_C63_native_feature_contract_lock.json"

    tasks = build_tasks(
        window_df=window,
        metadata_df=meta,
        raw_dir=raw_dir,
        temp_root=temp_root,
        channels=channels,
        feature_names=feature_names,
        feature_contract_id=feature_contract_id,
        max_records=args.max_records,
    )

    print(f"[start] n_tasks={len(tasks)}, n_jobs={args.n_jobs}, n_windows={len(window)}")

    audits = []
    if int(args.n_jobs) <= 1:
        for i, t in enumerate(tasks):
            audits.append(extract_record_task(t))
            if (i + 1) % 50 == 0 or i == len(tasks) - 1:
                print(f"[extract] {i+1}/{len(tasks)} records done")
    else:
        with cf.ProcessPoolExecutor(max_workers=int(args.n_jobs)) as ex:
            future_map = {ex.submit(extract_record_task, t): i for i, t in enumerate(tasks)}
            done = 0
            for fut in cf.as_completed(future_map):
                audits.append(fut.result())
                done += 1
                if done % 50 == 0 or done == len(tasks):
                    print(f"[extract] {done}/{len(tasks)} records done")

    audit_df = pd.DataFrame(audits).sort_values("part_idx").reset_index(drop=True)
    n_failed = int((audit_df["status"] != "PASS").sum())

    f01 = out_dir / "01_record_feature_extraction_audit.csv"
    write_csv(f01, audit_df)

    if n_failed > 0:
        status = "FAIL"
        out_df = pd.DataFrame()
        summary = pd.DataFrame([
            {"metric": "status", "value": status},
            {"metric": "n_failed_record_tasks", "value": n_failed},
        ])
    else:
        print("[concat] concatenating temp parts")
        out_df = concat_parts(audit_df, feature_csv, feature_names)

        expected_rows = len(window) if args.max_records is None else int(sum(audit_df["n_windows"]))
        summary = feature_table_audit(out_df, feature_names, expected_rows)
        n_nan = int(summary[summary["metric"] == "n_nan"]["value"].iloc[0])
        n_inf = int(summary[summary["metric"] == "n_inf"]["value"].iloc[0])
        n_rows = int(summary[summary["metric"] == "n_rows"]["value"].iloc[0])
        status = "PASS" if (n_nan == 0 and n_inf == 0 and n_rows == expected_rows and len(feature_names) == 63) else "REVIEW_REQUIRED"

    f02 = table_dir / "01_feature_extraction_summary.csv"
    f03 = table_dir / "02_feature_label_condition_counts.csv"
    f04 = out_dir / "02_feature_contract_decision.json"
    f05 = out_dir / "README.md"
    f06 = out_dir / "run_manifest.json"
    f07 = ledger_dir / "07_V5_09E_Paderborn_C63_native_time_WPT_feature_extraction.md"

    write_csv(f02, summary)

    if status != "FAIL":
        label_condition_counts = count_table(out_df, ["label_main", "condition_id"], "n_windows")
        write_csv(f03, label_condition_counts)
    else:
        label_condition_counts = pd.DataFrame()
        write_csv(f03, label_condition_counts)

    feature_name_obj = {
        "project": PROJECT,
        "dataset": DATASET,
        "feature_set": "paderborn_C63_native",
        "feature_contract_id": feature_contract_id,
        "n_features": len(feature_names),
        "channels": channels,
        "time_feature_names": TIME_FEATURE_NAMES,
        "wpt_feature_names": WPT_FEATURE_NAMES,
        "feature_names": feature_names,
        "source_step": STEP,
    }
    write_json(feature_names_json, feature_name_obj)

    decision = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "feature_contract_id": feature_contract_id,
        "feature_csv": norm(feature_csv) if status != "FAIL" else "",
        "feature_names_json": norm(feature_names_json),
        "n_features": len(feature_names),
        "n_rows": int(len(out_df)) if status != "FAIL" else 0,
        "n_failed_record_tasks": n_failed,
        "channels": channels,
        "window_size": signal_lock.get("window_size", 8192),
        "step_size": signal_lock.get("step_size", 8192),
        "source_metadata_signal_ok": norm(meta_csv),
        "source_window_index_signal_ok": norm(window_csv),
        "source_signal_window_lock_signal_ok": norm(signal_lock_json),
        "source_bad_record_exception_lock": norm(exception_lock_json),
        "ready_for_09F_feature_contract_audit": status == "PASS",
        "n_test_rows_used": 0,
        "training_run": False,
        "split_created": False,
        "issues": [] if status == "PASS" else ["Feature extraction did not reach clean PASS; inspect summary/audit."],
        "warnings": [] if args.max_records is None else ["max_records smoke test was used; do not treat as formal full feature table."],
    }
    write_json(f04, decision)
    write_json(feature_lock_json, decision)

    manifest = {
        **decision,
        "input_hashes": {
            "metadata_signal_ok": sha256_file(meta_csv),
            "window_index_signal_ok": sha256_file(window_csv),
            "signal_window_lock_signal_ok": sha256_file(signal_lock_json),
            "bad_record_exception_lock": sha256_file(exception_lock_json),
        },
        "data_output_hashes": {
            "feature_csv": sha256_file(feature_csv) if status != "FAIL" else "",
            "feature_names_json": sha256_file(feature_names_json),
            "feature_lock_json": sha256_file(feature_lock_json),
        },
        "result_outputs": {
            "record_extraction_audit": norm(f01),
            "feature_extraction_summary": norm(f02),
            "feature_label_condition_counts": norm(f03),
            "decision": norm(f04),
        },
    }
    write_json(f06, manifest)
    write_readme(f05, out_dir, feature_csv, summary, status)
    write_readme(f07, out_dir, feature_csv, summary, status)

    f08 = out_dir / "03_output_hashes.csv"
    write_csv(f08, output_hash_rows([feature_csv, feature_names_json, feature_lock_json, f01, f02, f03, f04, f05, f06, f07]))

    print("status=" + status)
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"feature_contract_id={feature_contract_id}")
    print(f"channels={[c['channel_name'] + '=' + c['mat_path'] for c in channels]}")
    print(f"n_features={len(feature_names)}")
    print(f"n_record_tasks={len(tasks)}")
    print(f"n_failed_record_tasks={n_failed}")
    print(f"feature_csv={norm(feature_csv) if status != 'FAIL' else ''}")
    print(f"feature_names_json={norm(feature_names_json)}")
    print(f"feature_lock_json={norm(feature_lock_json)}")
    print(f"ready_for_09F_feature_contract_audit={decision['ready_for_09F_feature_contract_audit']}")
    print(f"issues={decision['issues']}")
    print(f"warnings={decision['warnings']}")

    print("\nfeature_extraction_summary:")
    print(summary.to_string(index=False))

    if n_failed > 0:
        print("\nfailed_record_tasks:")
        print(audit_df[audit_df["status"] != "PASS"].head(20).to_string(index=False))

    print(f"\noutput_dir={norm(out_dir)}")
    print(f"audit_csv={norm(f01)}")
    print(f"summary_csv={norm(f02)}")
    print(f"decision_json={norm(f04)}")
    print(f"ledger={norm(f07)}")


if __name__ == "__main__":
    main()
