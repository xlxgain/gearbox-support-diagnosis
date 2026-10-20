#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
V5_08C_Aalto_v5_00M_derived_feature_sets.py

Aalto formal feature extraction derived from MCC5 v5_00M_main_gearbox_xyz_f75_feature_sets.py.

Do not treat this as a new feature method. The feature definitions are kept aligned with v5_00M:
- clean_signal
- window-level zero-mean / unit-std
- 11 time features per channel
- WPT db4 / symmetric / maxlevel=3 / order=freq
- 14 WPT features per channel
- C75/C63/C54/C39 derived with the same policies

Aalto-specific adaptations:
- read Aalto formal sensor contract
- read Aalto formal window_index
- group raw files by file_id / relative_path, not by file_name
- read only selected Aalto vibration channels, e.g. acc3, acc4, acc1
- keep C63_no_constant_time as the policy-aligned main external feature set, not selected by validation
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from scipy import stats


PROJECT = "kcte_rra_v5"
DATASET = "Aalto"
STEP = "V5_08C_Aalto_v5_00M_derived_feature_sets"

MAIN_EXTERNAL_FEATURE_SET = "C63_no_constant_time"

TIME_FEATURE_NAMES = [
    "mean",
    "std",
    "rms",
    "variance",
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

TIME_KEEP_SHAPE_IMPULSIVE = [
    "skewness",
    "kurtosis",
    "peak_to_peak",
    "crest_factor",
    "impulse_factor",
    "clearance_factor",
    "waveform_factor",
]

WPT_BAND_RATIO_FEATURES = [f"wpt_band_{i}_energy_ratio" for i in range(8)]
WPT_DERIVED_LOW_MID_HIGH = [
    "wpt_low_band_energy_ratio",
    "wpt_mid_band_energy_ratio",
    "wpt_high_band_energy_ratio",
]
WPT_SUMMARY_FEATURES = [
    "wpt_energy_entropy",
    "wpt_max_band_energy_ratio",
    "wpt_max_band_index",
]
WPT_NONREDUNDANT_KEEP = WPT_BAND_RATIO_FEATURES + WPT_SUMMARY_FEATURES
WPT_PHYSICAL_SUMMARY_KEEP = WPT_DERIVED_LOW_MID_HIGH + WPT_SUMMARY_FEATURES

FORBIDDEN_TOKENS = [
    "data/v3",
    "data\\v3",
    "data/kcte_rra_v3",
    "data\\kcte_rra_v3",
    "outputs/kcte_rra_v3",
    "outputs\\kcte_rra_v3",
    "src/kcte_rra_v3",
    "src\\kcte_rra_v3",
    "archive_before_rebuild",
    "archive_v3_contaminated",
    "old_data",
    "old_outputs",
    "old_src",
    "cache",
    "caches",
    "kcte_rra_v4_rawlocked",
    "raw_derived_c63_like",
    "dataset_native_compact_time_wpt",
    "sensor_selection_trainval_only",
]

META_COLS = [
    "window_id",
    "window_uid",
    "file_id",
    "file_key",
    "file_name",
    "relative_path",
    "window_index_in_file",
    "window_id_in_file",
    "window_id_global",
    "start_idx",
    "end_idx",
    "window_start",
    "window_end",
    "window_size",
    "step_size",
    "sampling_rate_hz",
    "base_split",
    "effective_split",
    "fixed_split",
    "label_binary",
    "label_detail",
    "fault_mode",
    "severity",
    "gear_pair",
    "installation",
    "speed_condition",
    "load_condition",
    "condition_id",
    "label_speed",
    "label_load",
    "label_condition",
    "label_speed_load",
    "concept_binary",
    "concept_detail",
    "source_absolute_path",
    "sensor_group_name",
    "sensor_list",
    "n_sensors",
    "feature_family",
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


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        if fieldnames:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)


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


def check_formal_input_path(path):
    p = str(path).replace("\\", "/").lower()

    # Aalto raw source is allowed.
    if "aalto" in p and ("gear failure dataset" in p or "3012" in p):
        return

    # Aalto V5 formal data chain is allowed, but experiments are not.
    if "data/kcte_rra_v5/aalto" in p and "experiments" not in p:
        return

    for token in FORBIDDEN_TOKENS:
        if token.replace("\\", "/").lower() in p:
            raise RuntimeError(f"Forbidden formal input path detected: {path}")

    raise RuntimeError(f"Input path is not approved for Aalto formal feature extraction: {path}")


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


def feature_names_for_sensors(sensors):
    names = []
    for ch in sensors:
        for f in TIME_FEATURE_NAMES:
            names.append(f"{ch}__time__{f}")
        for f in WPT_FEATURE_NAMES:
            names.append(f"{ch}__wpt__{f}")
    return names


def detect_delimiter(path):
    path = Path(path)
    try:
        text = path.read_bytes()[:8192].decode("utf-8", errors="ignore")
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t")
        return dialect.delimiter
    except Exception:
        return ","


def read_signal_csv(path, sensors):
    check_formal_input_path(path)
    sep = detect_delimiter(path)
    last = ""
    for enc in ["utf-8-sig", "utf-8", "latin1"]:
        try:
            df = pd.read_csv(path, sep=sep, usecols=sensors, encoding=enc)
            missing = [c for c in sensors if c not in df.columns]
            if missing:
                raise RuntimeError(f"raw CSV missing selected sensors {missing}: {path}")
            return df
        except Exception as e:
            last = repr(e)
    raise RuntimeError(f"cannot read Aalto raw signal CSV: {path}; last_error={last}")


def meta_from_window_row(r, main_sensor_group, sensors):
    fixed_split = r.get("fixed_split", "")
    window_uid = r.get("window_uid", "")

    return {
        "window_id": window_uid,
        "window_uid": window_uid,
        "file_id": int(r.get("file_id", 0)),
        "file_key": r.get("file_key", ""),
        "file_name": r.get("file_name", ""),
        "relative_path": r.get("relative_path", ""),
        "window_index_in_file": int(r.get("window_id_in_file", 0)),
        "window_id_in_file": int(r.get("window_id_in_file", 0)),
        "window_id_global": int(r.get("window_id_global", 0)),
        "start_idx": int(r.get("window_start", 0)),
        "end_idx": int(r.get("window_end", 0)),
        "window_start": int(r.get("window_start", 0)),
        "window_end": int(r.get("window_end", 0)),
        "window_size": int(r.get("window_size", 0)),
        "step_size": int(r.get("step_size", 0)),
        "sampling_rate_hz": float(r.get("sampling_rate_hz", 3012.0)),
        "base_split": fixed_split,
        "effective_split": fixed_split,
        "fixed_split": fixed_split,
        "label_binary": r.get("label_binary", ""),
        "label_detail": r.get("label_detail", ""),
        "fault_mode": r.get("fault_mode", ""),
        "severity": r.get("severity", ""),
        "gear_pair": r.get("gear_pair", ""),
        "installation": r.get("installation", ""),
        "speed_condition": r.get("speed_condition", ""),
        "load_condition": r.get("load_condition", ""),
        "condition_id": r.get("condition_id", ""),
        "label_speed": r.get("label_speed", ""),
        "label_load": r.get("label_load", ""),
        "label_condition": r.get("label_condition", ""),
        "label_speed_load": r.get("label_speed_load", ""),
        "concept_binary": r.get("concept_binary", ""),
        "concept_detail": r.get("concept_detail", ""),
        "source_absolute_path": r.get("source_absolute_path", ""),
        "sensor_group_name": main_sensor_group,
        "sensor_list": ",".join(sensors),
        "n_sensors": len(sensors),
        "feature_family": "Aalto_F75_v5_00M_derived_clean_time_wpt",
    }


def extract_window_features(signal_df, start_idx, end_idx, sensors):
    features = {}
    for ch in sensors:
        x = signal_df[ch].iloc[int(start_idx):int(end_idx)].to_numpy(dtype=np.float64)
        x = standardize_clean(x)

        t = extract_time_features(x)
        w = extract_wpt_features(x)

        for k in TIME_FEATURE_NAMES:
            features[f"{ch}__time__{k}"] = t[k]
        for k in WPT_FEATURE_NAMES:
            features[f"{ch}__wpt__{k}"] = w[k]

    return features


def extract_file_task(task):
    file_id = int(task["file_id"])
    file_name = task["file_name"]
    relative_path = task["relative_path"]
    source_path = Path(task["source_absolute_path"])
    rows_meta = task["rows_meta"]
    temp_root = Path(task["temp_root"])
    feature_names = task["feature_names"]
    sensors = task["sensors"]
    main_sensor_group = task["main_sensor_group"]

    audit = {
        "file_id": file_id,
        "file_name": file_name,
        "relative_path": relative_path,
        "source_absolute_path": norm(source_path),
        "n_windows": len(rows_meta),
        "status": "PASS",
        "error": "",
    }

    try:
        signal_df = read_signal_csv(source_path, sensors)
        out_rows = []

        for r in rows_meta:
            start_idx = int(r["window_start"])
            end_idx = int(r["window_end"])

            if end_idx <= start_idx:
                raise RuntimeError(f"bad window range: file_id={file_id}, {start_idx}, {end_idx}")
            if end_idx > len(signal_df):
                raise RuntimeError(f"window exceeds raw length: file_id={file_id}, end={end_idx}, n={len(signal_df)}")

            meta = meta_from_window_row(r, main_sensor_group, sensors)
            feats = extract_window_features(signal_df, start_idx, end_idx, sensors)
            for c in feature_names:
                meta[c] = feats[c]
            out_rows.append(meta)

        temp_root.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{file_id:04d}_{Path(file_name).stem}")
        out_path = temp_root / f"{safe_name}.csv"
        pd.DataFrame(out_rows).to_csv(out_path, index=False, encoding="utf-8-sig")
        audit["temp_part_path"] = norm(out_path)

    except Exception as e:
        audit["status"] = "FAIL"
        audit["error"] = repr(e)
        audit["temp_part_path"] = ""

    return audit


def build_tasks(window_df, temp_root, feature_names, sensors, main_sensor_group):
    tasks = []
    for file_id, g in window_df.groupby("file_id", sort=True):
        g = g.sort_values("window_id_in_file")
        source_path = str(g["source_absolute_path"].iloc[0])
        check_formal_input_path(source_path)
        tasks.append({
            "file_id": int(file_id),
            "file_name": str(g["file_name"].iloc[0]),
            "relative_path": str(g["relative_path"].iloc[0]),
            "source_absolute_path": source_path,
            "rows_meta": g.to_dict("records"),
            "temp_root": norm(temp_root),
            "feature_names": feature_names,
            "sensors": sensors,
            "main_sensor_group": main_sensor_group,
        })
    return tasks


def parse_feature_name(col):
    if "__time__" in col:
        sensor, stat = col.split("__time__", 1)
        return sensor, "time", stat
    if "__wpt__" in col:
        sensor, stat = col.split("__wpt__", 1)
        return sensor, "wpt", stat
    return "", "", ""


def all_feature_cols(df):
    cols = [c for c in df.columns if "__time__" in c or "__wpt__" in c]
    order = {c: i for i, c in enumerate(cols)}
    return cols, order


def feature_cols_by_policy(df, policy):
    cols, order = all_feature_cols(df)
    selected = []

    for c in cols:
        _, family, stat = parse_feature_name(c)

        if policy == "C75_full":
            selected.append(c)
        elif policy == "C63_no_constant_time":
            if family == "time" and stat in TIME_KEEP_SHAPE_IMPULSIVE:
                selected.append(c)
            elif family == "wpt":
                selected.append(c)
        elif policy == "C54_nonredundant_wpt":
            if family == "time" and stat in TIME_KEEP_SHAPE_IMPULSIVE:
                selected.append(c)
            elif family == "wpt" and stat in WPT_NONREDUNDANT_KEEP:
                selected.append(c)
        elif policy == "C39_physical_summary":
            if family == "time" and stat in TIME_KEEP_SHAPE_IMPULSIVE:
                selected.append(c)
            elif family == "wpt" and stat in WPT_PHYSICAL_SUMMARY_KEEP:
                selected.append(c)
        else:
            raise ValueError(policy)

    return sorted(selected, key=lambda c: order[c])


def expected_count_for(policy, n_sensors):
    if policy == "C75_full":
        return n_sensors * 25
    if policy == "C63_no_constant_time":
        return n_sensors * (7 + 14)
    if policy == "C54_nonredundant_wpt":
        return n_sensors * (7 + 11)
    if policy == "C39_physical_summary":
        return n_sensors * (7 + 6)
    raise ValueError(policy)


def audit_table(df, feature_cols, feature_set_name, expected_count, main_sensor_group):
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    arr = x.to_numpy(dtype=float)
    per_file_windows = df.groupby("file_id").size()
    split_counts = df["effective_split"].value_counts().sort_index().to_dict()
    sensors = sorted({parse_feature_name(c)[0] for c in feature_cols if parse_feature_name(c)[0]})
    time_cols = [c for c in feature_cols if "__time__" in c]
    wpt_cols = [c for c in feature_cols if "__wpt__" in c]
    low_mid_high = [c for c in feature_cols if any(z in c for z in WPT_DERIVED_LOW_MID_HIGH)]

    issues = []
    if int(x.isna().sum().sum()) > 0:
        issues.append(f"nan_{int(x.isna().sum().sum())}")
    if int(np.isinf(arr).sum()) > 0:
        issues.append(f"inf_{int(np.isinf(arr).sum())}")
    if len(feature_cols) != expected_count:
        issues.append(f"expected_features_{expected_count}_got_{len(feature_cols)}")
    if int(per_file_windows.min()) <= 0:
        issues.append("zero_windows_per_file")

    return {
        "feature_set_name": feature_set_name,
        "status": "PASS" if not issues else "REVIEW_REQUIRED",
        "n_rows": int(len(df)),
        "n_features": int(len(feature_cols)),
        "expected_n_features": int(expected_count),
        "sensor_group_name": main_sensor_group,
        "n_sensors": int(len(sensors)),
        "sensors": ",".join(sensors),
        "n_time_features": int(len(time_cols)),
        "n_wpt_features": int(len(wpt_cols)),
        "n_wpt_derived_low_mid_high_retained": int(len(low_mid_high)),
        "n_nan": int(x.isna().sum().sum()),
        "n_inf": int(np.isinf(arr).sum()),
        "per_file_windows_min": int(per_file_windows.min()),
        "per_file_windows_mean": float(per_file_windows.mean()),
        "per_file_windows_max": int(per_file_windows.max()),
        "split_counts": json.dumps({str(k): int(v) for k, v in split_counts.items()}, ensure_ascii=False),
        "issues": ";".join(issues),
    }


def write_readme(path, contract_path, window_index, feature_set_dir, out_dir, summary):
    text = f"""# {STEP}

## 1. 在做什么

从 Aalto formal sensor contract、Aalto formal window_index 和 Aalto RAW CSV 重新提取 v5_00M-derived clean time-WPT 特征，并生成 C75/C63/C54/C39 特征集。

## 2. 输入

```text
输入地址：
{norm(contract_path)}
{norm(window_index)}
RAW CSV 路径来自 window_index.source_absolute_path
```

## 3. 输出

```text
输出地址：
{norm(feature_set_dir)}
{norm(out_dir)}
```

## 4. 输出结果

```text
status = {summary["status"]}
main_sensor_group = {summary["main_sensor_group"]}
main_external_feature_set = {summary["main_external_feature_set"]}
n_file_tasks = {summary["n_file_tasks"]}
n_task_fail = {summary["n_task_fail"]}
n_feature_sets = {summary["n_feature_sets"]}
n_test_rows_used = 0
main_status = {summary["main_status"]}
```
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--n_jobs", type=int, default=14)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep_temp", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()

    contract_path = root / "data" / PROJECT / DATASET / "05_feature_sets" / "main_sensor_contract.json"
    fallback_contract_path = root / "data" / PROJECT / DATASET / "06_locks" / "aalto_formal_sensor_contract_lock.json"
    window_contract_path = root / "data" / PROJECT / DATASET / "06_locks" / "aalto_formal_window_contract_lock.json"
    window_index = root / "data" / PROJECT / DATASET / "03_window_index" / "window_index.csv"

    if not contract_path.exists() and fallback_contract_path.exists():
        contract_path = fallback_contract_path

    data_dir = root / "data" / PROJECT / DATASET / "04_features" / "main_acc_top3_v5_00M_time_wpt"
    feature_set_dir = root / "data" / PROJECT / DATASET / "05_feature_sets" / "main_acc_top3_v5_00M"
    out_dir = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main" / "results" / STEP
    temp_root = out_dir / "_temp_raw_parts"

    if not contract_path.exists():
        raise SystemExit(f"Aalto formal sensor contract not found: {norm(contract_path)}")
    if not window_contract_path.exists():
        raise SystemExit(f"Aalto formal window contract not found: {norm(window_contract_path)}")
    if not window_index.exists():
        raise SystemExit(f"Aalto window_index not found: {norm(window_index)}")
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm(out_dir)}")

    check_formal_input_path(contract_path)
    check_formal_input_path(window_contract_path)
    check_formal_input_path(window_index)

    contract = read_json(contract_path)
    window_contract = read_json(window_contract_path)

    sensors = contract.get("main_sensors", [])
    if not isinstance(sensors, list) or not sensors:
        raise SystemExit(f"main_sensors is empty in contract: {norm(contract_path)}")
    sensors = [str(s) for s in sensors]

    wc_sensors = window_contract.get("main_sensors", [])
    if wc_sensors and list(wc_sensors) != sensors:
        raise SystemExit(f"sensor mismatch between sensor/window contracts: {sensors} vs {wc_sensors}")

    main_sensor_group = contract.get("sensor_group_name", "aalto_acc_top3_trainval_only")
    if not isinstance(main_sensor_group, str) or not main_sensor_group:
        main_sensor_group = "aalto_acc_top3_trainval_only"

    data_dir.mkdir(parents=True, exist_ok=True)
    feature_set_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    feature_names = feature_names_for_sensors(sensors)
    expected_f = len(sensors) * 25
    if len(feature_names) != expected_f:
        raise SystemExit(f"F feature name count mismatch: expected {expected_f}, got {len(feature_names)}")

    feature_name_obj = {
        "feature_set_name": "F75_Aalto_main_acc_top3_v5_00M_derived_clean",
        "feature_pipeline_id": "v5_aalto_acc_top3_v5_00M_derived_time_wpt_v1",
        "main_sensor_group": main_sensor_group,
        "main_sensors": sensors,
        "source": "Aalto RAW CSV + Aalto formal window_index + Aalto formal main_sensor_contract",
        "derived_from": "v5_00M_main_gearbox_xyz_f75_feature_sets.py",
        "preprocessing": "clean_signal -> zero_mean -> unit_std -> time + WPT",
        "wavelet": "db4",
        "wpt_level": 3,
        "wpt_order": "freq",
        "wpt_mode": "symmetric",
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "main_external_feature_set_policy": "C63_no_constant_time by MCC5 policy alignment, not validation selection",
    }

    write_json(data_dir / "F75_Aalto_main_acc_top3_feature_names.json", feature_name_obj)
    write_json(out_dir / "00_F75_Aalto_main_acc_top3_feature_names.json", feature_name_obj)

    wi = pd.read_csv(window_index, encoding="utf-8-sig")
    required_cols = ["file_id", "source_absolute_path", "window_start", "window_end", "window_id_in_file", "fixed_split"]
    missing = [c for c in required_cols if c not in wi.columns]
    if missing:
        raise SystemExit(f"window_index missing required columns: {missing}")

    tasks = build_tasks(wi, temp_root, feature_names, sensors, main_sensor_group)

    print(f"  Aalto v5_00M-derived F features: files={len(tasks)}, windows={len(wi)}, sensors={sensors}", flush=True)

    audit_rows = []
    with ProcessPoolExecutor(max_workers=max(1, args.n_jobs)) as ex:
        futures = [ex.submit(extract_file_task, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), start=1):
            audit = fut.result()
            audit_rows.append(audit)
            if i % 20 == 0 or i == len(tasks):
                print(f"  Aalto v5_00M-derived feature files done {i}/{len(tasks)}", flush=True)

    audit_rows = sorted(audit_rows, key=lambda r: int(r["file_id"]))
    n_task_fail = sum(1 for r in audit_rows if r["status"] != "PASS")

    file_audit_csv = out_dir / "01_file_extraction_audit.csv"
    write_csv(file_audit_csv, audit_rows)

    feature_files = []
    feature_set_rows = []
    feature_set_audits = []
    output_files = [
        data_dir / "F75_Aalto_main_acc_top3_feature_names.json",
        out_dir / "00_F75_Aalto_main_acc_top3_feature_names.json",
        file_audit_csv,
    ]

    if n_task_fail:
        status = "REVIEW_REQUIRED"
        f75 = pd.DataFrame()
    else:
        part_paths = sorted(temp_root.glob("*.csv"))
        f75 = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in part_paths], ignore_index=True)
        f75 = f75.sort_values(["file_id", "window_index_in_file"]).reset_index(drop=True)

        f75_data_path = data_dir / "F75_Aalto_main_acc_top3_v5_00M_clean.csv"
        f75_out_path = out_dir / "features" / "F75_Aalto_main_acc_top3_v5_00M_clean.csv"
        f75_out_path.parent.mkdir(parents=True, exist_ok=True)
        f75.to_csv(f75_data_path, index=False, encoding="utf-8-sig")
        f75.to_csv(f75_out_path, index=False, encoding="utf-8-sig")
        output_files.extend([f75_data_path, f75_out_path])

        feature_policies = [
            "C75_full",
            "C63_no_constant_time",
            "C54_nonredundant_wpt",
            "C39_physical_summary",
        ]

        for policy in feature_policies:
            cols = feature_cols_by_policy(f75, policy)
            expected = expected_count_for(policy, len(sensors))
            meta_cols = [c for c in META_COLS if c in f75.columns]
            out_df = f75[meta_cols + cols].copy()

            feature_set_path = feature_set_dir / f"{policy}.csv"
            feature_set_out_path = out_dir / "feature_sets" / f"{policy}.csv"
            names_path = feature_set_dir / f"{policy}_feature_names.json"
            names_out_path = out_dir / "feature_names" / f"{policy}_feature_names.json"

            feature_set_out_path.parent.mkdir(parents=True, exist_ok=True)
            names_out_path.parent.mkdir(parents=True, exist_ok=True)

            out_df.to_csv(feature_set_path, index=False, encoding="utf-8-sig")
            out_df.to_csv(feature_set_out_path, index=False, encoding="utf-8-sig")

            names_obj = {
                "feature_set_name": policy,
                "main_sensor_group": main_sensor_group,
                "main_sensors": sensors,
                "n_features": len(cols),
                "expected_n_features": expected,
                "feature_names": cols,
                "source_f75_path": norm(f75_data_path),
                "derived_from": "v5_00M_main_gearbox_xyz_f75_feature_sets.py",
                "policy": {
                    "C75_full": "retain all 11 time + 14 WPT per sensor",
                    "C63_no_constant_time": "retain 7 shape/impulsive time + all 14 WPT per sensor",
                    "C54_nonredundant_wpt": "retain 7 shape/impulsive time + 8 WPT band ratios + entropy/max_ratio/max_index per sensor",
                    "C39_physical_summary": "retain 7 shape/impulsive time + low/mid/high + entropy/max_ratio/max_index per sensor",
                }[policy],
                "main_external_feature_set": policy == MAIN_EXTERNAL_FEATURE_SET,
                "selection_note": "C63_no_constant_time is the policy-aligned main external feature set; no validation/test feature-set selection is performed.",
            }
            write_json(names_path, names_obj)
            write_json(names_out_path, names_obj)

            audit = audit_table(out_df, cols, policy, expected, main_sensor_group)
            audit["feature_set_path"] = norm(feature_set_path)
            audit["feature_set_output_copy"] = norm(feature_set_out_path)
            audit["feature_names_path"] = norm(names_path)
            audit["main_external_feature_set"] = policy == MAIN_EXTERNAL_FEATURE_SET
            feature_set_audits.append(audit)

            feature_set_rows.append({
                "feature_set_name": policy,
                "main_sensor_group": main_sensor_group,
                "feature_set_path": norm(feature_set_path),
                "feature_set_output_copy": norm(feature_set_out_path),
                "feature_names_path": norm(names_path),
                "n_features": len(cols),
                "main_external_feature_set": policy == MAIN_EXTERNAL_FEATURE_SET,
                "sha256": sha256_file(feature_set_path),
            })

            output_files.extend([feature_set_path, feature_set_out_path, names_path, names_out_path])

        feature_files.append({
            "feature_family": "F75_Aalto_main_acc_top3_v5_00M_clean",
            "feature_path": norm(f75_data_path),
            "output_copy": norm(f75_out_path),
            "n_features": len(feature_names),
            "sha256": sha256_file(f75_data_path),
        })

        status = "PASS" if all(r["status"] == "PASS" for r in feature_set_audits) else "REVIEW_REQUIRED"

    feature_file_csv = out_dir / "02_aalto_f75_feature_file.csv"
    feature_set_csv = out_dir / "03_aalto_feature_set_files.csv"
    feature_set_audit_csv = out_dir / "04_aalto_feature_set_audit.csv"

    write_csv(feature_file_csv, feature_files)
    write_csv(feature_set_csv, feature_set_rows)
    write_csv(feature_set_audit_csv, feature_set_audits)
    output_files.extend([feature_file_csv, feature_set_csv, feature_set_audit_csv])

    split_counts = f75["effective_split"].value_counts().sort_index().to_dict() if not f75.empty else {}
    n_test_feature_rows_created = int((f75["effective_split"] == "test").sum()) if not f75.empty else 0

    registry = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "main_sensor_group": main_sensor_group,
        "main_sensors": sensors,
        "derived_from": "v5_00M_main_gearbox_xyz_f75_feature_sets.py",
        "input_main_sensor_contract": norm(contract_path),
        "input_main_sensor_contract_sha256": sha256_file(contract_path),
        "input_formal_window_contract": norm(window_contract_path),
        "input_formal_window_contract_sha256": sha256_file(window_contract_path),
        "input_window_index": norm(window_index),
        "input_window_index_sha256": sha256_file(window_index),
        "feature_family": feature_files,
        "feature_sets": feature_set_rows,
        "feature_set_audit": feature_set_audits,
        "main_external_feature_set": MAIN_EXTERNAL_FEATURE_SET,
        "main_external_feature_set_path": norm(feature_set_dir / f"{MAIN_EXTERNAL_FEATURE_SET}.csv"),
        "main_external_feature_set_policy": "policy aligned to MCC5 C63_no_constant_time; not selected by validation or test",
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "n_test_feature_rows_created": n_test_feature_rows_created,
        "n_test_rows_used": 0,
        "feature_set_selection_done": False,
        "training_for_feature_selection_done": False,
        "training_for_paper_result_done": False,
        "main_status": "AALTO_V5_00M_DERIVED_FEATURE_SETS_READY" if status == "PASS" else "REVIEW_REQUIRED",
        "forbidden_note": "This step regenerated Aalto features from RAW CSV and did not use old C63-like, validation-selected, or sensor-selection audit feature outputs.",
    }

    registry_json = feature_set_dir / "Aalto_v5_00M_derived_feature_set_registry.json"
    registry_out_json = out_dir / "05_Aalto_v5_00M_derived_feature_set_registry.json"
    write_json(registry_json, registry)
    write_json(registry_out_json, registry)
    output_files.extend([registry_json, registry_out_json])

    summary = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "root": norm(root),
        "input_main_sensor_contract": norm(contract_path),
        "input_window_index": norm(window_index),
        "data_dir": norm(data_dir),
        "feature_set_dir": norm(feature_set_dir),
        "output_dir": norm(out_dir),
        "n_jobs": int(args.n_jobs),
        "main_sensor_group": main_sensor_group,
        "main_sensors": sensors,
        "main_external_feature_set": MAIN_EXTERNAL_FEATURE_SET,
        "n_file_tasks": int(len(tasks)),
        "n_task_fail": int(n_task_fail),
        "n_feature_sets": int(len(feature_set_rows)),
        "split_counts": registry["split_counts"],
        "n_test_feature_rows_created": n_test_feature_rows_created,
        "n_test_rows_used": 0,
        "feature_set_selection_done": False,
        "training_for_feature_selection_done": False,
        "training_for_paper_result_done": False,
        "main_status": registry["main_status"],
    }

    manifest = out_dir / "run_manifest.json"
    readme = out_dir / "README.md"
    ledger = out_dir / "v5_08C_aalto_v5_00M_derived_feature_sets_ledger.md"

    write_json(manifest, summary)
    write_readme(readme, contract_path, window_index, feature_set_dir, out_dir, summary)
    write_readme(ledger, contract_path, window_index, feature_set_dir, out_dir, summary)
    output_files.extend([manifest, readme, ledger])

    hash_csv = out_dir / "06_output_hashes.csv"
    write_csv(hash_csv, output_hash_rows(output_files))

    if not args.keep_temp and temp_root.exists():
        shutil.rmtree(temp_root)

    print(f"status={status}")
    print(f"project={PROJECT}")
    print(f"step={STEP}")
    print(f"dataset={DATASET}")
    print(f"n_jobs={args.n_jobs}")
    print(f"derived_from=v5_00M_main_gearbox_xyz_f75_feature_sets.py")
    print(f"main_sensor_group={main_sensor_group}")
    print(f"main_sensors={sensors}")
    print(f"main_external_feature_set={MAIN_EXTERNAL_FEATURE_SET}")
    print(f"n_file_tasks={len(tasks)}")
    print(f"n_task_fail={n_task_fail}")
    print(f"n_feature_sets={len(feature_set_rows)}")
    print(f"feature_sets={[r['feature_set_name'] for r in feature_set_rows]}")
    for audit in feature_set_audits:
        print(
            f"{audit['feature_set_name']}: status={audit['status']} "
            f"n_features={audit['n_features']} expected={audit['expected_n_features']} "
            f"n_nan={audit['n_nan']} n_inf={audit['n_inf']} "
            f"main_external={audit['main_external_feature_set']}"
        )
    print(f"split_counts={registry['split_counts']}")
    print(f"n_test_feature_rows_created={n_test_feature_rows_created}")
    print("n_test_rows_used=0")
    print("feature_set_selection_done=False")
    print("training_for_feature_selection_done=False")
    print("training_for_paper_result_done=False")
    print(f"main_status={registry['main_status']}")
    print(f"feature_file_csv={norm(feature_file_csv)}")
    print(f"feature_set_csv={norm(feature_set_csv)}")
    print(f"feature_set_audit_csv={norm(feature_set_audit_csv)}")
    print(f"registry_json={norm(registry_json)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"manifest={norm(manifest)}")
    print(f"ledger={norm(ledger)}")
    print(f"output_hashes={norm(hash_csv)}")

    if status == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
