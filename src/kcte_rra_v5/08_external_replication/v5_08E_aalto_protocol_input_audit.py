#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
V5_08E_Aalto_protocol_input_audit.py

Purpose
-------
Audit Aalto protocol experiment inputs before any protocol-ladder / coverage-aware
training starts.

This step does NOT train models and does NOT select/tune anything.

It verifies that downstream Aalto protocol scripts must read only:
- data/kcte_rra_v5/Aalto/06_locks/aalto_main_external_feature_contract.json
- data/kcte_rra_v5/Aalto/05_feature_sets/main_acc_top3_v5_00M/C63_no_constant_time.csv

It also blocks known deprecated Aalto feature/lock inputs:
- old main_acc_top3_time_wpt
- raw_derived_c63_like
- validation-selected feature-set locks
- sensor-selection audit features as protocol input
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Aalto"
STEP = "V5_08E_Aalto_protocol_input_audit"

EXPECTED_MAIN_FEATURE_SET = "C63_no_constant_time"
EXPECTED_FEATURE_DIR = "main_acc_top3_v5_00M"
EXPECTED_N_FEATURES = 63
EXPECTED_SENSORS = ["acc3", "acc4", "acc1"]

META_COLS = {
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
}

DEPRECATED_PATHS_REL = [
    "data/kcte_rra_v5/Aalto/04_features/main_acc_top3_time_wpt",
    "data/kcte_rra_v5/Aalto/05_feature_sets/main_acc_top3_time_wpt",
    "data/kcte_rra_v5/Aalto/06_locks/aalto_trainval_feature_set_lock.json",
    "data/kcte_rra_v5/Aalto/06_locks/aalto_feature_set_policy_lock.json",
    "data/kcte_rra_v5/Aalto/06_locks/aalto_sensor_whitelist_lock.json",
    "data/kcte_rra_v5/Aalto/06_locks/aalto_window_contract_lock.json",
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, obj):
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
            "path": norm(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


def feature_columns(df_columns):
    return [c for c in df_columns if ("__time__" in c or "__wpt__" in c) and c not in META_COLS]


def parse_feature_name(name: str):
    if "__time__" in name:
        sensor, stat = name.split("__time__", 1)
        return sensor, "time", stat
    if "__wpt__" in name:
        sensor, stat = name.split("__wpt__", 1)
        return sensor, "wpt", stat
    return "", "", ""


def scan_deprecated_paths(root: Path):
    rows = []
    for rel in DEPRECATED_PATHS_REL:
        p = root / rel
        rows.append({
            "path": norm(p),
            "exists": p.exists(),
            "kind": "dir" if p.exists() and p.is_dir() else "file" if p.exists() else "missing",
            "blocking": bool(p.exists()),
            "reason": "deprecated Aalto artifact must not remain as possible protocol input",
        })
    return pd.DataFrame(rows)


def validate_main_feature_table(feature_csv: Path, expected_names):
    head = pd.read_csv(feature_csv, encoding="utf-8-sig", nrows=5000)
    header = pd.read_csv(feature_csv, encoding="utf-8-sig", nrows=0)
    cols = feature_columns(list(header.columns))

    fatal = []
    issues = []

    if cols != expected_names:
        fatal.append("feature CSV feature columns do not match feature_names_json ordering/content")

    if len(cols) != EXPECTED_N_FEATURES:
        fatal.append(f"expected {EXPECTED_N_FEATURES} feature columns, got {len(cols)}")

    sensors = []
    n_time = 0
    n_wpt = 0
    bad_time = []
    for c in cols:
        sensor, family, stat = parse_feature_name(c)
        if sensor and sensor not in sensors:
            sensors.append(sensor)
        if family == "time":
            n_time += 1
            if stat in {"mean", "std", "rms", "variance"}:
                bad_time.append(c)
        elif family == "wpt":
            n_wpt += 1

    if sensors != EXPECTED_SENSORS:
        fatal.append(f"expected sensors {EXPECTED_SENSORS}, got {sensors}")
    if n_time != 21:
        fatal.append(f"expected 21 time features, got {n_time}")
    if n_wpt != 42:
        fatal.append(f"expected 42 WPT features, got {n_wpt}")
    if bad_time:
        fatal.append(f"C63 contains removed constant time stats: {bad_time[:10]}")

    x = head[cols].replace([np.inf, -np.inf], np.nan)
    n_nan_head = int(x.isna().sum().sum())
    n_inf_head = int(np.isinf(x.to_numpy(dtype=float)).sum())
    if n_nan_head:
        fatal.append(f"NaN in first 5000 feature rows: {n_nan_head}")
    if n_inf_head:
        fatal.append(f"Inf in first 5000 feature rows: {n_inf_head}")

    split_col = "effective_split" if "effective_split" in header.columns else "fixed_split"
    split_df = pd.read_csv(feature_csv, encoding="utf-8-sig", usecols=[split_col, "file_id", "label_detail", "concept_detail"])
    split_counts = split_df[split_col].value_counts().sort_index().to_dict()

    return {
        "n_rows": int(len(split_df)),
        "n_files": int(split_df["file_id"].nunique()),
        "n_labels": int(split_df["label_detail"].nunique()),
        "n_concepts": int(split_df["concept_detail"].nunique()),
        "split_col": split_col,
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "n_features": int(len(cols)),
        "n_time_features": int(n_time),
        "n_wpt_features": int(n_wpt),
        "sensors": sensors,
        "n_nan_head": n_nan_head,
        "n_inf_head": n_inf_head,
        "issues": issues,
        "fatal_issues": fatal,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--n_jobs", type=int, default=14)  # accepted for command consistency; not used
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_root = root / "data" / PROJECT / DATASET
    out_root = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"

    out_dir = ensure_dir(out_root / "results" / STEP)
    table_dir = ensure_dir(out_root / "tables" / STEP)
    log_dir = ensure_dir(out_root / "logs" / STEP)
    ledger_dir = ensure_dir(root / "ledger" / PROJECT / DATASET / "phase2_steps")
    lock_dir = ensure_dir(data_root / "06_locks")

    status = "PASS"
    issues = []
    fatal_issues = []

    main_feature_contract = lock_dir / "aalto_main_external_feature_contract.json"
    feature_input_contract = lock_dir / "aalto_feature_input_contract.json"

    if not main_feature_contract.exists():
        status = "FAIL"
        fatal_issues.append(f"missing main feature contract: {norm(main_feature_contract)}")
        contract = {}
    else:
        contract = read_json(main_feature_contract)

    if not feature_input_contract.exists():
        issues.append(f"compatibility feature input contract missing: {norm(feature_input_contract)}")

    if status != "FAIL":
        if contract.get("status") != "PASS":
            status = "FAIL"
            fatal_issues.append(f"main feature contract status is not PASS: {contract.get('status')}")
        if contract.get("main_external_feature_set") != EXPECTED_MAIN_FEATURE_SET:
            status = "FAIL"
            fatal_issues.append("main_external_feature_set is not C63_no_constant_time")
        if contract.get("derived_from") != "v5_00M_main_gearbox_xyz_f75_feature_sets.py":
            status = "FAIL"
            fatal_issues.append("main feature contract is not derived from v5_00M")
        if bool(contract.get("feature_set_selection_done", True)):
            status = "FAIL"
            fatal_issues.append("feature_set_selection_done must be False")
        if bool(contract.get("training_for_feature_selection_done", True)):
            status = "FAIL"
            fatal_issues.append("training_for_feature_selection_done must be False")
        if int(contract.get("n_test_rows_used", 999999)) != 0:
            status = "FAIL"
            fatal_issues.append("main feature contract reports nonzero n_test_rows_used")

    feature_csv = Path(contract.get("main_external_feature_set_path", "")) if contract else Path("")
    feature_names_json = Path(contract.get("main_external_feature_names_path", "")) if contract else Path("")

    if status != "FAIL":
        if not feature_csv.exists():
            status = "FAIL"
            fatal_issues.append(f"main feature CSV missing: {norm(feature_csv)}")
        if not feature_names_json.exists():
            status = "FAIL"
            fatal_issues.append(f"main feature names JSON missing: {norm(feature_names_json)}")
        if EXPECTED_FEATURE_DIR not in str(feature_csv):
            status = "FAIL"
            fatal_issues.append(f"main feature CSV is not under {EXPECTED_FEATURE_DIR}: {norm(feature_csv)}")

    if status != "FAIL":
        names_obj = read_json(feature_names_json)
        expected_names = names_obj.get("feature_names", [])
        if not isinstance(expected_names, list):
            status = "FAIL"
            fatal_issues.append("feature_names_json invalid")
            expected_names = []

        table_audit = validate_main_feature_table(feature_csv, expected_names)
        issues.extend(table_audit["issues"])
        fatal_issues.extend(table_audit["fatal_issues"])
        if table_audit["fatal_issues"]:
            status = "FAIL"
    else:
        table_audit = {
            "n_rows": 0,
            "n_files": 0,
            "n_labels": 0,
            "n_concepts": 0,
            "split_col": "",
            "split_counts": {},
            "n_features": 0,
            "n_time_features": 0,
            "n_wpt_features": 0,
            "sensors": [],
            "n_nan_head": 0,
            "n_inf_head": 0,
            "issues": [],
            "fatal_issues": [],
        }

    deprecated_df = scan_deprecated_paths(root)
    write_csv(table_dir / "01_deprecated_aalto_artifact_audit.csv", deprecated_df)
    n_deprecated_blocking = int(deprecated_df["blocking"].sum()) if not deprecated_df.empty else 0
    if n_deprecated_blocking > 0:
        status = "FAIL"
        fatal_issues.append(f"deprecated Aalto artifacts still exist: {n_deprecated_blocking}")

    main_status = "AALTO_PROTOCOL_INPUT_AUDIT_READY"
    if fatal_issues:
        main_status = "AALTO_PROTOCOL_INPUT_AUDIT_FAILED"
    elif issues:
        main_status = "AALTO_PROTOCOL_INPUT_AUDIT_REVIEW_NEEDED"

    audit_lock = {
        "status": status,
        "main_status": main_status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "protocol_input_ready": status == "PASS",
        "allowed_main_feature_contract": norm(main_feature_contract),
        "allowed_feature_input_contract": norm(feature_input_contract),
        "allowed_main_feature_csv": norm(feature_csv) if str(feature_csv) else "",
        "allowed_main_feature_names_json": norm(feature_names_json) if str(feature_names_json) else "",
        "allowed_main_feature_sha256": sha256_file(feature_csv) if feature_csv.exists() else "",
        "allowed_main_feature_names_sha256": sha256_file(feature_names_json) if feature_names_json.exists() else "",
        "main_external_feature_set": EXPECTED_MAIN_FEATURE_SET,
        "derived_from": "v5_00M_main_gearbox_xyz_f75_feature_sets.py",
        "main_sensors": EXPECTED_SENSORS,
        "n_rows": table_audit["n_rows"],
        "n_files": table_audit["n_files"],
        "n_labels": table_audit["n_labels"],
        "n_concepts": table_audit["n_concepts"],
        "split_col": table_audit["split_col"],
        "split_counts": table_audit["split_counts"],
        "n_features": table_audit["n_features"],
        "expected_n_features": EXPECTED_N_FEATURES,
        "n_time_features": table_audit["n_time_features"],
        "n_wpt_features": table_audit["n_wpt_features"],
        "n_deprecated_blocking_artifacts": n_deprecated_blocking,
        "deprecated_artifact_audit_csv": norm(table_dir / "01_deprecated_aalto_artifact_audit.csv"),
        "n_test_feature_rows_created": int(table_audit["split_counts"].get("test", 0)),
        "n_test_rows_used": 0,
        "feature_set_selection_done": False,
        "training_for_feature_selection_done": False,
        "training_for_paper_result_done": False,
        "downstream_protocol_rule": [
            "Protocol scripts must read aalto_protocol_input_audit_lock.json or aalto_main_external_feature_contract.json.",
            "Main feature input must be C63_no_constant_time under main_acc_top3_v5_00M.",
            "C75/C54/C39 are sensitivity-only and must not be used as main inputs.",
            "No validation-selected feature-set lock may be read downstream.",
            "No sensor-selection audit feature table may be read downstream.",
        ],
        "issues": issues,
        "fatal_issues": fatal_issues,
    }

    lock_path = lock_dir / "aalto_protocol_input_audit_lock.json"
    if lock_path.exists() and not args.overwrite:
        audit_lock["status"] = "FAIL"
        audit_lock["main_status"] = "AALTO_PROTOCOL_INPUT_AUDIT_LOCK_EXISTS_USE_OVERWRITE"
        audit_lock["protocol_input_ready"] = False
        audit_lock["fatal_issues"] = fatal_issues + [f"lock exists: {norm(lock_path)}"]
    else:
        write_json(lock_path, audit_lock)

    out_lock = out_dir / "02_aalto_protocol_input_audit_lock.json"
    manifest = out_dir / "run_manifest.json"
    write_json(out_lock, audit_lock)
    write_json(manifest, {**audit_lock, "args": vars(args), "output_dir": norm(out_dir), "table_dir": norm(table_dir)})

    summary = pd.DataFrame([{
        "status": audit_lock["status"],
        "main_status": audit_lock["main_status"],
        "protocol_input_ready": audit_lock["protocol_input_ready"],
        "main_external_feature_set": EXPECTED_MAIN_FEATURE_SET,
        "n_features": table_audit["n_features"],
        "n_rows": table_audit["n_rows"],
        "n_files": table_audit["n_files"],
        "split_counts": json.dumps(table_audit["split_counts"], ensure_ascii=False),
        "n_deprecated_blocking_artifacts": n_deprecated_blocking,
        "n_test_rows_used": 0,
    }])
    write_csv(table_dir / "02_protocol_input_audit_summary.csv", summary)

    readme = f"""# {STEP}

## 做什么
审计 Aalto 后续 protocol / coverage-aware 外部复现的唯一主输入。

## 允许输入
```text
{norm(main_feature_contract)}
{norm(feature_csv) if str(feature_csv) else ""}
```

## 输出
```text
{norm(lock_path)}
{norm(out_lock)}
```

## 结果
```text
status = {audit_lock["status"]}
main_status = {audit_lock["main_status"]}
protocol_input_ready = {audit_lock["protocol_input_ready"]}
main_external_feature_set = {EXPECTED_MAIN_FEATURE_SET}
n_features = {table_audit["n_features"]}
n_rows = {table_audit["n_rows"]}
n_files = {table_audit["n_files"]}
split_counts = {table_audit["split_counts"]}
n_deprecated_blocking_artifacts = {n_deprecated_blocking}
n_test_rows_used = 0
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 状态
```text
status = {audit_lock["status"]}
main_status = {audit_lock["main_status"]}
protocol_input_ready = {audit_lock["protocol_input_ready"]}
issues = {issues}
fatal_issues = {fatal_issues}
```

## 关键结果
```text
main_external_feature_set = {EXPECTED_MAIN_FEATURE_SET}
derived_from = v5_00M_main_gearbox_xyz_f75_feature_sets.py
main_sensors = {EXPECTED_SENSORS}
n_features = {table_audit["n_features"]}
n_time_features = {table_audit["n_time_features"]}
n_wpt_features = {table_audit["n_wpt_features"]}
n_rows = {table_audit["n_rows"]}
n_files = {table_audit["n_files"]}
split_counts = {table_audit["split_counts"]}
n_deprecated_blocking_artifacts = {n_deprecated_blocking}
n_test_rows_used = 0
feature_set_selection_done = False
training_for_feature_selection_done = False
training_for_paper_result_done = False
```

## 后续规则
Aalto protocol 脚本只允许读取此 lock 或 main external feature contract。
"""
    ledger_path = ledger_dir / "47_V5_08E_Aalto_protocol_input_audit.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    hash_csv = out_dir / "03_output_hashes.csv"
    write_csv(hash_csv, output_hash_rows([
        main_feature_contract,
        feature_input_contract,
        feature_csv,
        feature_names_json,
        table_dir / "01_deprecated_aalto_artifact_audit.csv",
        table_dir / "02_protocol_input_audit_summary.csv",
        lock_path,
        out_lock,
        manifest,
        out_dir / "README.md",
        ledger_path,
    ]))

    print(f"status={audit_lock['status']}")
    print(f"main_status={audit_lock['main_status']}")
    print(f"protocol_input_ready={audit_lock['protocol_input_ready']}")
    print(f"main_external_feature_set={EXPECTED_MAIN_FEATURE_SET}")
    print(f"main_feature_csv={norm(feature_csv) if str(feature_csv) else ''}")
    print(f"derived_from=v5_00M_main_gearbox_xyz_f75_feature_sets.py")
    print(f"main_sensors={EXPECTED_SENSORS}")
    print(f"n_features={table_audit['n_features']}")
    print(f"expected_n_features={EXPECTED_N_FEATURES}")
    print(f"n_time_features={table_audit['n_time_features']}")
    print(f"n_wpt_features={table_audit['n_wpt_features']}")
    print(f"n_rows={table_audit['n_rows']}")
    print(f"n_files={table_audit['n_files']}")
    print(f"n_labels={table_audit['n_labels']}")
    print(f"n_concepts={table_audit['n_concepts']}")
    print(f"split_counts={table_audit['split_counts']}")
    print(f"n_deprecated_blocking_artifacts={n_deprecated_blocking}")
    print(f"n_test_feature_rows_created={audit_lock['n_test_feature_rows_created']}")
    print("n_test_rows_used=0")
    print("feature_set_selection_done=False")
    print("training_for_feature_selection_done=False")
    print("training_for_paper_result_done=False")
    print(f"lock_path={norm(lock_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"ledger_file={norm(ledger_path)}")

    if audit_lock["status"] == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
