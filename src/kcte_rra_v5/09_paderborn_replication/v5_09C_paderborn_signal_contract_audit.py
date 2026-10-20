#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09C_paderborn_signal_contract_audit.py

Paderborn second external dataset:
MAT signal-structure / channel contract audit.

This is the THIRD step for the second external dataset.
It DOES NOT train.
It DOES NOT extract final features.
It DOES NOT create split.
It DOES NOT use test.

Inputs:
    data/kcte_rra_v5/Paderborn/01_metadata/paderborn_metadata_contract.csv
    data/kcte_rra_v5/Paderborn/06_locks/paderborn_label_condition_contract_lock.json
    raw files under ./Paderborn

Outputs:
    outputs/kcte_rra_v5/Paderborn/09_paderborn_replication/main/results/
      V5_09C_Paderborn_signal_contract_audit/

Purpose
-------
1. Inspect Paderborn .mat file structures.
2. Detect numeric signal arrays inside MATLAB structs.
3. Summarize candidate signal variable paths, shapes, lengths, and coverage.
4. Recommend a conservative signal contract for later feature extraction.

Important
---------
This script only audits signal availability.
It does not decide train/val/test split and does not train any model.

Paderborn files are often MATLAB structs whose useful signal arrays are nested.
This script uses scipy.io.loadmat(..., simplify_cells=True) when available and
recursively searches numeric arrays.
"""

import argparse
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09C_Paderborn_signal_contract_audit"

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


def safe_float(x):
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return np.nan


def loadmat_simplified(path):
    try:
        import scipy.io
    except Exception as e:
        raise RuntimeError(f"scipy is required to read .mat files: {repr(e)}")

    try:
        return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False, simplify_cells=True)
    except TypeError:
        # Older scipy fallback without simplify_cells.
        return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as e:
        raise RuntimeError(f"MAT file may be v7.3/HDF5 and unsupported by scipy: {repr(e)}")


def matlab_obj_to_dict(obj):
    # Best-effort conversion for scipy mat_struct fallback.
    if hasattr(obj, "_fieldnames"):
        return {f: matlab_obj_to_dict(getattr(obj, f)) for f in obj._fieldnames}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            if obj.shape == ():
                return matlab_obj_to_dict(obj.item())
            return [matlab_obj_to_dict(x) for x in obj.flat]
        return obj
    if isinstance(obj, (list, tuple)):
        return [matlab_obj_to_dict(x) for x in obj]
    return obj


def recursive_numeric_arrays(obj, prefix="", max_arrays=200):
    arrays = []

    def rec(x, path):
        if len(arrays) >= max_arrays:
            return

        x = matlab_obj_to_dict(x)

        if isinstance(x, dict):
            for k, v in x.items():
                if str(k).startswith("__"):
                    continue
                rec(v, f"{path}.{k}" if path else str(k))
            return

        if isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                rec(v, f"{path}[{i}]")
            return

        if isinstance(x, np.ndarray):
            if x.dtype == object:
                for i, v in enumerate(x.flat):
                    rec(v, f"{path}[{i}]")
                return

            if np.issubdtype(x.dtype, np.number):
                arr = np.asarray(x)
                arrays.append((path, arr))
            return

        if isinstance(x, (int, float, np.integer, np.floating)):
            # Scalar metadata is not a signal; ignore.
            return

    rec(obj, prefix)
    return arrays


def signal_name_score(path):
    s = str(path).lower()
    score = 0

    # Paderborn often contains Y channels with names such as:
    # force, phase_current_1, phase_current_2, speed, temp_2_bearing_module,
    # torque, vibration_1.
    if "vibration" in s or "acc" in s or "beschleun" in s:
        score += 100
    if "current" in s or "strom" in s or "phase" in s:
        score += 70
    if "force" in s or "kraft" in s:
        score += 55
    if "torque" in s or "moment" in s:
        score += 45
    if "speed" in s or "rpm" in s or "n_" in s:
        score += 30
    if "temp" in s or "temperature" in s:
        score += 5

    if "data" in s or "values" in s or "signal" in s:
        score += 20

    return score


def is_signal_candidate(path, arr, min_len):
    arr = np.asarray(arr)
    if arr.size < int(min_len):
        return False
    if not np.issubdtype(arr.dtype, np.number):
        return False

    # Scalars or tiny vectors are metadata.
    shape = tuple(arr.shape)
    if arr.ndim == 0:
        return False

    # Signal can be vector or matrix. If matrix, one dimension should be long.
    if max(shape) < int(min_len):
        return False

    # Exclude obvious metadata paths.
    s = str(path).lower()
    bad_tokens = ["name", "unit", "description", "time_stamp", "timestamp"]
    if any(tok in s for tok in bad_tokens):
        return False

    return True


def summarize_array(path, arr):
    a = np.asarray(arr)
    flat = a.astype(float, copy=False).ravel() if np.issubdtype(a.dtype, np.number) else np.array([])
    finite = flat[np.isfinite(flat)]
    return {
        "variable_path": str(path),
        "dtype": str(a.dtype),
        "ndim": int(a.ndim),
        "shape": "x".join(map(str, a.shape)),
        "size": int(a.size),
        "max_dim": int(max(a.shape)) if a.shape else 0,
        "min_dim": int(min(a.shape)) if a.shape else 0,
        "n_finite": int(len(finite)),
        "mean_abs_preview": float(np.mean(np.abs(finite[: min(len(finite), 20000)]))) if len(finite) else np.nan,
        "std_preview": float(np.std(finite[: min(len(finite), 20000)])) if len(finite) else np.nan,
        "name_score": int(signal_name_score(path)),
    }


def inspect_one_file(mat_path, record, min_len, max_arrays):
    try:
        mat = loadmat_simplified(mat_path)
        arrays = recursive_numeric_arrays(mat, prefix="", max_arrays=max_arrays)

        rows = []
        for path, arr in arrays:
            row = summarize_array(path, arr)
            row.update({
                "record_id": record["record_id"],
                "file_key": record["file_key"],
                "relative_path": record["relative_path"],
                "bearing_code": record["bearing_code"],
                "label_main": record["label_main"],
                "condition_id": record["condition_id"],
                "is_signal_candidate": bool(is_signal_candidate(path, arr, min_len)),
            })
            rows.append(row)

        return rows, ""
    except Exception as e:
        return [], repr(e)


def choose_sample_records(meta, max_files):
    # Cover all label_main × condition_id when possible, then fill by bearing_code.
    samples = []
    seen = set()

    for _, g in meta.groupby(["label_main", "condition_id"], sort=True):
        r = g.iloc[0]
        samples.append(r)
        seen.add(str(r["file_key"]))

    for _, g in meta.groupby(["bearing_code", "condition_id"], sort=True):
        if len(samples) >= int(max_files):
            break
        r = g.iloc[0]
        if str(r["file_key"]) not in seen:
            samples.append(r)
            seen.add(str(r["file_key"]))

    if len(samples) < int(max_files):
        for _, r in meta.iterrows():
            if len(samples) >= int(max_files):
                break
            if str(r["file_key"]) not in seen:
                samples.append(r)
                seen.add(str(r["file_key"]))

    return pd.DataFrame(samples).reset_index(drop=True)


def aggregate_candidate_paths(candidate_rows, n_sample_files):
    df = pd.DataFrame(candidate_rows)
    if df.empty:
        return pd.DataFrame()

    grp = (
        df[df["is_signal_candidate"] == True]
        .groupby("variable_path", sort=True)
        .agg(
            n_files_seen=("file_key", "nunique"),
            n_label_main=("label_main", "nunique"),
            n_conditions=("condition_id", "nunique"),
            shape_modes=("shape", lambda x: ";".join([f"{k}:{v}" for k, v in x.value_counts().head(5).to_dict().items()])),
            size_min=("size", "min"),
            size_median=("size", "median"),
            size_max=("size", "max"),
            max_dim_median=("max_dim", "median"),
            mean_name_score=("name_score", "mean"),
            mean_abs_preview=("mean_abs_preview", "mean"),
            std_preview=("std_preview", "mean"),
        )
        .reset_index()
    )
    grp["sample_file_coverage_rate"] = grp["n_files_seen"] / max(1, int(n_sample_files))
    grp = grp.sort_values(
        ["sample_file_coverage_rate", "mean_name_score", "max_dim_median"],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    return grp


def recommend_signal_contract(path_summary, min_coverage_rate=0.95):
    if path_summary.empty:
        return {
            "recommended_status": "REVIEW_REQUIRED",
            "recommended_signal_paths": [],
            "reason": "No signal candidate paths found.",
        }

    stable = path_summary[path_summary["sample_file_coverage_rate"] >= float(min_coverage_rate)].copy()
    if stable.empty:
        stable = path_summary.copy()

    # Prefer vibration-like channels when present, otherwise current-like, otherwise top numeric signals.
    vibration = stable[stable["variable_path"].astype(str).str.lower().str.contains("vibration|acc|beschleun", regex=True)]
    current = stable[stable["variable_path"].astype(str).str.lower().str.contains("current|phase|strom", regex=True)]

    if len(vibration) >= 1:
        selected = vibration.sort_values(["mean_name_score", "max_dim_median"], ascending=[False, False]).head(3)
        reason = "Vibration-like signal paths were detected and prioritized for feature extraction."
    elif len(current) >= 1:
        selected = current.sort_values(["mean_name_score", "max_dim_median"], ascending=[False, False]).head(3)
        reason = "No vibration-like path was detected; current/phase signal paths were prioritized."
    else:
        selected = stable.sort_values(["mean_name_score", "max_dim_median"], ascending=[False, False]).head(3)
        reason = "No named vibration/current path was detected; top stable numeric signal paths were selected for review."

    return {
        "recommended_status": "PASS_WITH_REVIEW",
        "recommended_signal_paths": selected["variable_path"].astype(str).tolist(),
        "reason": reason,
    }


def write_readme(path, out_dir, decision):
    text = f"""# {STEP}

## 做什么
审计 Paderborn `.mat` 文件内部信号结构，找出稳定 numeric signal paths。只审计，不训练、不提最终特征、不建 split。

## 输出
```text
{norm(out_dir)}
```

## 输出结果
```text
status = {decision.get("status")}
ready_for_09D_window_feature_contract = {decision.get("ready_for_09D_window_feature_contract")}
recommended_signal_paths = {decision.get("recommended_signal_paths")}
n_test_rows_used = 0
training_run = False
```

## 注意
recommended_signal_paths 是信号候选合同，需要人工看一眼变量名是否符合 Paderborn 官方语义。09D 才会正式做窗口/特征合同。
"""
    write_text(path, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw_dir", default="Paderborn")
    ap.add_argument("--max_files", type=int, default=160)
    ap.add_argument("--min_len", type=int, default=1024)
    ap.add_argument("--max_arrays_per_file", type=int, default=300)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    raw_dir = root / args.raw_dir
    if not raw_dir.exists():
        raise SystemExit(f"Missing raw dir: {norm(raw_dir)}")
    check_input_path(raw_dir)

    meta_csv = root / "data" / PROJECT / DATASET / "01_metadata" / "paderborn_metadata_contract.csv"
    lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_label_condition_contract_lock.json"

    meta = read_csv(meta_csv, "09B metadata contract")
    lock = read_json(lock_json, "09B label condition lock")

    required = ["record_id", "file_key", "relative_path", "bearing_code", "label_main", "condition_id"]
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise SystemExit(f"Metadata contract missing columns: {missing}")

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir]:
        d.mkdir(parents=True, exist_ok=True)

    sample_meta = choose_sample_records(meta, args.max_files)

    rows = []
    errors = []
    for i, r in sample_meta.iterrows():
        mat_path = raw_dir / str(r["relative_path"])
        file_rows, issue = inspect_one_file(mat_path, r, args.min_len, args.max_arrays_per_file)
        rows.extend(file_rows)
        if issue:
            errors.append({
                "record_id": str(r["record_id"]),
                "relative_path": str(r["relative_path"]),
                "issue": issue,
            })
        if (i + 1) % 20 == 0 or i == len(sample_meta) - 1:
            print(f"[inspect] {i+1}/{len(sample_meta)} files inspected")

    signal_df = pd.DataFrame(rows)
    error_df = pd.DataFrame(errors)

    path_summary = aggregate_candidate_paths(rows, n_sample_files=len(sample_meta))
    recommendation = recommend_signal_contract(path_summary)

    n_signal_candidates = int(signal_df["is_signal_candidate"].sum()) if not signal_df.empty else 0
    n_error_files = int(error_df["record_id"].nunique()) if not error_df.empty else 0

    issues = []
    warnings = []
    if n_error_files > 0:
        warnings.append(f"{n_error_files} sampled .mat files failed inspection.")
    if n_signal_candidates == 0:
        issues.append("No signal candidate arrays detected.")
    if not recommendation["recommended_signal_paths"]:
        issues.append("No recommended signal path.")

    status = "REVIEW_REQUIRED" if issues else "PASS_WITH_REVIEW"

    decision = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "n_metadata_records": int(len(meta)),
        "n_sampled_records": int(len(sample_meta)),
        "n_signal_candidate_rows": n_signal_candidates,
        "n_failed_sample_files": n_error_files,
        "recommended_signal_paths": recommendation["recommended_signal_paths"],
        "recommendation_reason": recommendation["reason"],
        "ready_for_09D_window_feature_contract": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "source_metadata_contract": norm(meta_csv),
        "source_label_condition_lock": norm(lock_json),
    }

    f01 = out_dir / "01_sampled_record_list.csv"
    f02 = out_dir / "02_signal_array_inventory_by_sample.csv"
    f03 = out_dir / "03_signal_inspection_errors.csv"
    f04 = table_dir / "01_signal_candidate_path_summary.csv"
    f05 = out_dir / "04_signal_contract_decision.json"
    f06 = out_dir / "README.md"
    f07 = out_dir / "run_manifest.json"
    f08 = ledger_dir / "03_V5_09C_Paderborn_signal_contract_audit.md"

    write_csv(f01, sample_meta)
    write_csv(f02, signal_df)
    write_csv(f03, error_df)
    write_csv(f04, path_summary)
    write_json(f05, decision)

    manifest = {
        **decision,
        "input_hashes": {
            "metadata_contract_csv": sha256_file(meta_csv),
            "label_condition_lock_json": sha256_file(lock_json),
        },
        "outputs": {
            "sampled_record_list": norm(f01),
            "signal_array_inventory": norm(f02),
            "inspection_errors": norm(f03),
            "signal_candidate_path_summary": norm(f04),
            "decision": norm(f05),
        },
    }
    write_json(f07, manifest)
    write_readme(f06, out_dir, decision)
    write_readme(f08, out_dir, decision)

    f09 = out_dir / "05_output_hashes.csv"
    write_csv(f09, output_hash_rows([f01, f02, f03, f04, f05, f06, f07, f08]))

    print("status=" + str(decision["status"]))
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"n_metadata_records={len(meta)}")
    print(f"n_sampled_records={len(sample_meta)}")
    print(f"n_signal_candidate_rows={n_signal_candidates}")
    print(f"n_failed_sample_files={n_error_files}")
    print(f"recommended_signal_paths={decision['recommended_signal_paths']}")
    print(f"recommendation_reason={decision['recommendation_reason']}")
    print(f"ready_for_09D_window_feature_contract={decision['ready_for_09D_window_feature_contract']}")
    print(f"issues={issues}")
    print(f"warnings={warnings}")

    print("\nsignal_candidate_path_summary:")
    if path_summary.empty:
        print("<empty>")
    else:
        print(path_summary.head(30).to_string(index=False))

    if not error_df.empty:
        print("\ninspection_errors:")
        print(error_df.head(20).to_string(index=False))

    print(f"\noutput_dir={norm(out_dir)}")
    print(f"path_summary_csv={norm(f04)}")
    print(f"decision_json={norm(f05)}")
    print(f"ledger={norm(f08)}")


if __name__ == "__main__":
    main()
