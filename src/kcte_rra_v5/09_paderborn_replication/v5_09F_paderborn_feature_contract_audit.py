#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09F_paderborn_feature_contract_audit.py

Paderborn second external dataset:
formal C63-native feature contract audit.

This is the SIXTH step for the second external dataset.

It DOES:
    - audit the full 09E feature table
    - verify C63 feature names and numeric values
    - verify feature rows match SIGNAL_OK window index
    - verify metadata/window lineage consistency
    - write a formal feature audit lock

It DOES NOT:
    - train
    - create train/val/test split
    - use test
    - alter the feature table

Formal inputs:
    data/kcte_rra_v5/Paderborn/04_features/
      paderborn_C63_native_time_wpt_w8192_s8192.csv

    data/kcte_rra_v5/Paderborn/05_feature_sets/
      F_paderborn_C63_native_feature_names.json

    data/kcte_rra_v5/Paderborn/06_locks/
      paderborn_C63_native_feature_contract_lock.json

    data/kcte_rra_v5/Paderborn/01_metadata/
      paderborn_metadata_contract_filtered_signal_ok.csv

    data/kcte_rra_v5/Paderborn/03_windows/
      paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv
"""

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09F_Paderborn_feature_contract_audit"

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

EXPECTED_FEATURE_PREFIXES = [
    "phase_current_1__",
    "phase_current_2__",
    "vibration_1__",
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def sha256_file(path, max_size=None):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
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


def count_table(df, cols, name):
    if df.empty:
        return pd.DataFrame(columns=cols + [name])
    return df.groupby(cols, dropna=False).size().reset_index(name=name).sort_values(cols).reset_index(drop=True)


def audit_feature_names(feature_names):
    rows = []
    for name in feature_names:
        prefix = ""
        family = ""
        if "__time__" in name:
            family = "time"
        elif "__wpt__" in name:
            family = "wpt"
        else:
            family = "unknown"

        for p in EXPECTED_FEATURE_PREFIXES:
            if name.startswith(p):
                prefix = p.rstrip("__")
                break

        rows.append({
            "feature": name,
            "channel": prefix,
            "family": family,
            "is_expected_channel": bool(prefix),
            "is_expected_family": family in {"time", "wpt"},
        })

    return pd.DataFrame(rows)


def numeric_feature_audit(df, feature_names):
    rows = []
    arr = df[feature_names].to_numpy(dtype=np.float64)

    for col in feature_names:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        finite = x[np.isfinite(x)]
        rows.append({
            "feature": col,
            "n_rows": int(len(x)),
            "n_nan": int(np.isnan(x).sum()),
            "n_inf": int(np.isinf(x).sum()),
            "finite_min": float(np.min(finite)) if len(finite) else np.nan,
            "finite_max": float(np.max(finite)) if len(finite) else np.nan,
            "finite_mean": float(np.mean(finite)) if len(finite) else np.nan,
            "finite_std": float(np.std(finite)) if len(finite) else np.nan,
            "near_constant_std_lt_1e_12": bool(len(finite) > 0 and np.std(finite) < 1e-12),
        })

    global_summary = pd.DataFrame([
        {"metric": "n_feature_values", "value": int(arr.size)},
        {"metric": "n_nan_total", "value": int(np.isnan(arr).sum())},
        {"metric": "n_inf_total", "value": int(np.isinf(arr).sum())},
        {"metric": "n_near_constant_features", "value": int(sum(r["near_constant_std_lt_1e_12"] for r in rows))},
    ])
    return pd.DataFrame(rows), global_summary


def lineage_join_audit(feature_df, window_df, meta_df):
    issues = []

    key_cols = ["record_id", "file_key", "relative_path", "window_id_global", "window_id_in_record"]
    missing_feature = [c for c in key_cols if c not in feature_df.columns]
    missing_window = [c for c in key_cols if c not in window_df.columns]
    if missing_feature:
        issues.append(f"feature table missing key cols: {missing_feature}")
    if missing_window:
        issues.append(f"window index missing key cols: {missing_window}")

    out_rows = []

    if not missing_feature and not missing_window:
        f_keys = feature_df[key_cols].copy()
        w_keys = window_df[key_cols].copy()

        out_rows += [
            {"metric": "feature_rows", "value": int(len(f_keys))},
            {"metric": "window_rows", "value": int(len(w_keys))},
            {"metric": "feature_window_id_global_unique", "value": int(f_keys["window_id_global"].nunique())},
            {"metric": "window_window_id_global_unique", "value": int(w_keys["window_id_global"].nunique())},
            {"metric": "feature_duplicate_window_id_global", "value": int(f_keys["window_id_global"].duplicated().sum())},
            {"metric": "window_duplicate_window_id_global", "value": int(w_keys["window_id_global"].duplicated().sum())},
        ]

        f_ids = set(f_keys["window_id_global"].astype(int).tolist())
        w_ids = set(w_keys["window_id_global"].astype(int).tolist())
        out_rows += [
            {"metric": "missing_feature_ids_vs_window", "value": int(len(w_ids - f_ids))},
            {"metric": "extra_feature_ids_vs_window", "value": int(len(f_ids - w_ids))},
        ]

        if f_ids != w_ids:
            issues.append("feature/window window_id_global sets do not match.")

    if "file_key" in feature_df.columns and "file_key" in meta_df.columns:
        f_files = set(feature_df["file_key"].astype(str).unique().tolist())
        m_files = set(meta_df["file_key"].astype(str).unique().tolist())
        out_rows += [
            {"metric": "feature_n_records", "value": int(len(f_files))},
            {"metric": "metadata_n_records", "value": int(len(m_files))},
            {"metric": "missing_feature_records_vs_metadata", "value": int(len(m_files - f_files))},
            {"metric": "extra_feature_records_vs_metadata", "value": int(len(f_files - m_files))},
        ]
        if f_files != m_files:
            issues.append("feature record set does not match SIGNAL_OK metadata record set.")

    return pd.DataFrame(out_rows), issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    feature_csv = root / "data" / PROJECT / DATASET / "04_features" / "paderborn_C63_native_time_wpt_w8192_s8192.csv"
    feature_names_json = root / "data" / PROJECT / DATASET / "05_feature_sets" / "F_paderborn_C63_native_feature_names.json"
    feature_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_C63_native_feature_contract_lock.json"
    meta_csv = root / "data" / PROJECT / DATASET / "01_metadata" / "paderborn_metadata_contract_filtered_signal_ok.csv"
    window_csv = root / "data" / PROJECT / DATASET / "03_windows" / "paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv"
    exception_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_bad_record_exception_lock.json"
    signal_window_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_signal_window_contract_lock_SIGNAL_OK.json"

    print("[load] reading feature table")
    feature_df = read_csv(feature_csv, "09E feature table")
    feature_name_obj = read_json(feature_names_json, "09E feature names json")
    feature_lock = read_json(feature_lock_json, "09E feature lock json")
    meta_df = read_csv(meta_csv, "SIGNAL_OK metadata")
    window_df = read_csv(window_csv, "SIGNAL_OK window index")
    exception_lock = read_json(exception_lock_json, "09D2 bad-record exception lock")
    signal_window_lock = read_json(signal_window_lock_json, "SIGNAL_OK signal/window lock")

    feature_names = feature_name_obj.get("feature_names", [])
    if not feature_names:
        raise SystemExit("feature_names JSON has no feature_names list.")

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    issues = []
    warnings = []

    if len(feature_names) != 63:
        issues.append(f"Expected 63 feature names, got {len(feature_names)}.")

    missing_feature_cols = [c for c in feature_names if c not in feature_df.columns]
    if missing_feature_cols:
        issues.append(f"Feature table missing feature cols: {missing_feature_cols[:20]}")

    name_audit = audit_feature_names(feature_names)
    if not name_audit["is_expected_channel"].all():
        issues.append("Some feature names do not belong to expected Paderborn channels.")
    if not name_audit["is_expected_family"].all():
        issues.append("Some feature names are not time/WPT family.")

    if len(feature_df) != len(window_df):
        issues.append(f"Feature row count {len(feature_df)} != window row count {len(window_df)}.")

    numeric_audit, global_numeric_summary = numeric_feature_audit(feature_df, feature_names)
    n_nan_total = int(global_numeric_summary[global_numeric_summary["metric"] == "n_nan_total"]["value"].iloc[0])
    n_inf_total = int(global_numeric_summary[global_numeric_summary["metric"] == "n_inf_total"]["value"].iloc[0])
    n_near_constant = int(global_numeric_summary[global_numeric_summary["metric"] == "n_near_constant_features"]["value"].iloc[0])

    if n_nan_total > 0:
        issues.append(f"Feature table has NaN values: {n_nan_total}")
    if n_inf_total > 0:
        issues.append(f"Feature table has Inf values: {n_inf_total}")
    if n_near_constant > 0:
        warnings.append(f"{n_near_constant} near-constant features detected; inspect feature_numeric_audit.")

    lineage_summary, lineage_issues = lineage_join_audit(feature_df, window_df, meta_df)
    issues.extend(lineage_issues)

    label_condition_counts = count_table(feature_df, ["label_main", "condition_id"], "n_windows")
    record_counts = count_table(feature_df, ["label_main", "condition_id", "file_key"], "n_windows")

    summary_rows = [
        {"metric": "n_rows", "value": int(len(feature_df))},
        {"metric": "expected_n_windows", "value": int(len(window_df))},
        {"metric": "n_features", "value": int(len(feature_names))},
        {"metric": "n_records", "value": int(feature_df["file_key"].nunique())},
        {"metric": "n_label_main", "value": int(feature_df["label_main"].nunique())},
        {"metric": "n_conditions", "value": int(feature_df["condition_id"].nunique())},
        {"metric": "n_concept_main_condition", "value": int(feature_df["concept_main_condition"].nunique())},
        {"metric": "n_nan_total", "value": n_nan_total},
        {"metric": "n_inf_total", "value": n_inf_total},
        {"metric": "n_near_constant_features", "value": n_near_constant},
        {"metric": "bad_records_excluded_by_09D2", "value": int(exception_lock.get("n_records_excluded", -1))},
        {"metric": "n_test_rows_used", "value": 0},
        {"metric": "training_run", "value": False},
        {"metric": "split_created", "value": False},
    ]
    summary = pd.DataFrame(summary_rows)

    status = "PASS" if not issues else "REVIEW_REQUIRED"
    ready = status == "PASS"

    audit_lock_path = lock_dir / "paderborn_C63_native_feature_contract_audit_lock.json"

    decision = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "feature_csv": norm(feature_csv),
        "feature_names_json": norm(feature_names_json),
        "feature_contract_lock_json": norm(feature_lock_json),
        "feature_contract_audit_lock_json": norm(audit_lock_path),
        "n_rows": int(len(feature_df)),
        "n_features": int(len(feature_names)),
        "n_records": int(feature_df["file_key"].nunique()),
        "n_label_main": int(feature_df["label_main"].nunique()),
        "n_conditions": int(feature_df["condition_id"].nunique()),
        "n_concept_main_condition": int(feature_df["concept_main_condition"].nunique()),
        "n_nan_total": n_nan_total,
        "n_inf_total": n_inf_total,
        "n_near_constant_features": n_near_constant,
        "ready_for_09G_split_contract": ready,
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "source_metadata_signal_ok": norm(meta_csv),
        "source_window_index_signal_ok": norm(window_csv),
        "source_exception_lock": norm(exception_lock_json),
        "source_signal_window_lock": norm(signal_window_lock_json),
        "issues": issues,
        "warnings": warnings,
    }

    f01 = table_dir / "01_feature_contract_audit_summary.csv"
    f02 = table_dir / "02_feature_name_audit.csv"
    f03 = table_dir / "03_feature_numeric_audit.csv"
    f04 = table_dir / "04_feature_lineage_audit_summary.csv"
    f05 = table_dir / "05_feature_label_condition_counts.csv"
    f06 = table_dir / "06_feature_record_window_counts.csv"
    f07 = out_dir / "01_feature_contract_audit_decision.json"
    f08 = out_dir / "README.md"
    f09 = out_dir / "run_manifest.json"
    f10 = ledger_dir / "08_V5_09F_Paderborn_feature_contract_audit.md"

    write_csv(f01, summary)
    write_csv(f02, name_audit)
    write_csv(f03, numeric_audit)
    write_csv(f04, lineage_summary)
    write_csv(f05, label_condition_counts)
    write_csv(f06, record_counts)
    write_json(f07, decision)
    write_json(audit_lock_path, decision)

    manifest = {
        **decision,
        "input_hashes": {
            "feature_csv": sha256_file(feature_csv),
            "feature_names_json": sha256_file(feature_names_json),
            "feature_lock_json": sha256_file(feature_lock_json),
            "metadata_signal_ok": sha256_file(meta_csv),
            "window_index_signal_ok": sha256_file(window_csv),
            "exception_lock_json": sha256_file(exception_lock_json),
            "signal_window_lock_json": sha256_file(signal_window_lock_json),
        },
        "output_hashes": {
            "feature_contract_audit_lock_json": sha256_file(audit_lock_path),
        },
    }
    write_json(f09, manifest)

    readme = f"""# {STEP}

## 做什么
审计 Paderborn C63-native 特征表是否满足正式合同。只读不改，不训练、不建 split。

## 输入
```text
{norm(feature_csv)}
{norm(feature_names_json)}
{norm(meta_csv)}
{norm(window_csv)}
```

## 输出
```text
{norm(out_dir)}
{norm(audit_lock_path)}
```

## 输出结果
```text
status = {status}
n_rows = {len(feature_df)}
n_features = {len(feature_names)}
n_records = {feature_df["file_key"].nunique()}
n_label_main = {feature_df["label_main"].nunique()}
n_conditions = {feature_df["condition_id"].nunique()}
n_concept_main_condition = {feature_df["concept_main_condition"].nunique()}
n_nan_total = {n_nan_total}
n_inf_total = {n_inf_total}
ready_for_09G_split_contract = {ready}
n_test_rows_used = 0
training_run = False
```
"""
    write_text(f08, readme)
    write_text(f10, readme)

    f11 = out_dir / "02_output_hashes.csv"
    write_csv(f11, output_hash_rows([audit_lock_path, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10]))

    print("status=" + status)
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"n_rows={len(feature_df)}")
    print(f"n_features={len(feature_names)}")
    print(f"n_records={feature_df['file_key'].nunique()}")
    print(f"n_label_main={feature_df['label_main'].nunique()}")
    print(f"n_conditions={feature_df['condition_id'].nunique()}")
    print(f"n_concept_main_condition={feature_df['concept_main_condition'].nunique()}")
    print(f"n_nan_total={n_nan_total}")
    print(f"n_inf_total={n_inf_total}")
    print(f"n_near_constant_features={n_near_constant}")
    print(f"ready_for_09G_split_contract={ready}")
    print(f"issues={issues}")
    print(f"warnings={warnings}")

    print("\nfeature_contract_audit_summary:")
    print(summary.to_string(index=False))

    print("\nfeature_label_condition_counts:")
    print(label_condition_counts.to_string(index=False))

    print(f"\nfeature_contract_audit_lock_json={norm(audit_lock_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"decision_json={norm(f07)}")
    print(f"ledger={norm(f10)}")


if __name__ == "__main__":
    main()
