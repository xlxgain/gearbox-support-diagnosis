#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09B_paderborn_label_condition_contract_lock.py

Paderborn second external dataset:
formal label / condition contract lock.

This is the SECOND step for the second external dataset.
It DOES NOT train.
It DOES NOT extract features.
It DOES NOT create final train/val/test split.
It DOES NOT use test for any selection/tuning.

Input:
    outputs/kcte_rra_v5/Paderborn/09_paderborn_replication/main/results/
      V5_09A_Paderborn_contract_audit/01_raw_file_inventory.csv

Outputs:
    data/kcte_rra_v5/Paderborn/01_metadata/paderborn_metadata_contract.csv
    data/kcte_rra_v5/Paderborn/06_locks/paderborn_label_condition_contract_lock.json

    outputs/kcte_rra_v5/Paderborn/09_paderborn_replication/main/results/
      V5_09B_Paderborn_label_condition_contract_lock/

Important label policy
----------------------
Paderborn is NOT MCC5 and NOT Aalto.

For this project, 09B locks a conservative external-replication task:

    main_label = label_family4

where:
    K***  -> healthy
    KA**  -> KA_damage_family
    KI**  -> KI_damage_family
    KB**  -> KB_damage_family

This avoids using each bearing code as the main label because 32-code classification
is closer to bearing-instance identification and may inflate instance memorization risk.

The script still outputs:
    label_binary
    label_family4
    label_code32

so later steps can audit alternatives, but the recommended downstream main label is
label_family4.

Condition policy
----------------
The main condition token is:

    condition_id = N_token + M_token + F_token

Example:
    N15__M07__F10

This is metadata-only and independent of signal features.
"""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09B_Paderborn_label_condition_contract_lock"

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


def read_csv(path, label):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing {label}: {norm(path)}")
    check_input_path(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def check_input_path(path):
    p = str(path).replace("\\", "/").lower()
    for token in FORBIDDEN_INPUT_TOKENS:
        if token.replace("\\", "/").lower() in p:
            raise SystemExit(f"Forbidden input path detected: {path}")
    if "paderborn" not in p and "kcte_rra_v5" not in p:
        raise SystemExit(f"Input path is not a Paderborn/V5 path: {path}")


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


def label_family_from_code(code):
    code = str(code).upper()
    if re.fullmatch(r"K00[1-6]", code):
        return "healthy"
    if re.fullmatch(r"KA\d{2}", code):
        return "KA_damage_family"
    if re.fullmatch(r"KI\d{2}", code):
        return "KI_damage_family"
    if re.fullmatch(r"KB\d{2}", code):
        return "KB_damage_family"
    return "unknown_family"


def label_binary_from_family(fam):
    return "healthy" if str(fam) == "healthy" else "damaged"


def validate_09a_inventory(inv):
    required = [
        "file_id", "relative_path", "file_name", "suffix",
        "is_measurement_candidate", "bearing_code_prelim",
        "N_token", "M_token", "F_token", "condition_id_prelim",
    ]
    missing = [c for c in required if c not in inv.columns]
    if missing:
        raise SystemExit(f"09A inventory missing required columns: {missing}")

    meas = inv[inv["is_measurement_candidate"].astype(str).str.lower().isin(["true", "1"])]
    if meas.empty:
        # pandas may read bool already
        meas = inv[inv["is_measurement_candidate"] == True]

    if meas.empty:
        raise SystemExit("09A inventory has no measurement candidate rows.")

    bad_suffix = sorted(set(meas["suffix"].astype(str).str.lower()) - {".mat"})
    if bad_suffix:
        raise SystemExit(f"09B currently expects .mat measurement files only; got unexpected suffixes: {bad_suffix}")

    if (meas["bearing_code_prelim"].fillna("").astype(str).str.len() == 0).any():
        raise SystemExit("Some measurement candidate files have missing bearing_code_prelim.")

    if (meas["condition_id_prelim"].fillna("").astype(str).str.len() == 0).any():
        raise SystemExit("Some measurement candidate files have missing condition_id_prelim.")

    return meas.copy()


def build_metadata(meas):
    df = meas.copy()

    df["record_id"] = df["relative_path"].astype(str)
    df["file_key"] = df["record_id"].astype(str)
    df["relative_path"] = df["relative_path"].astype(str)
    df["file_name"] = df["file_name"].astype(str)

    df["bearing_code"] = df["bearing_code_prelim"].astype(str).str.upper()
    df["N_token"] = df["N_token"].astype(str)
    df["M_token"] = df["M_token"].astype(str)
    df["F_token"] = df["F_token"].astype(str)
    df["condition_id"] = df["condition_id_prelim"].astype(str)

    df["label_binary"] = ""
    df["label_family4"] = df["bearing_code"].map(label_family_from_code)
    df["label_binary"] = df["label_family4"].map(label_binary_from_family)
    df["label_code32"] = df["bearing_code"].astype(str)

    # Main recommended task for this external dataset.
    df["label_main"] = df["label_family4"].astype(str)

    df["concept_main_condition"] = df["label_main"].astype(str) + "__" + df["condition_id"].astype(str)
    df["concept_binary_condition"] = df["label_binary"].astype(str) + "__" + df["condition_id"].astype(str)
    df["concept_code_condition"] = df["label_code32"].astype(str) + "__" + df["condition_id"].astype(str)

    # Keep enough lineage for later raw signal loading.
    keep = [
        "record_id", "file_key", "file_id", "relative_path", "file_name",
        "suffix", "size_bytes", "sha256",
        "bearing_code",
        "label_binary", "label_family4", "label_code32", "label_main",
        "N_token", "M_token", "F_token", "condition_id",
        "concept_main_condition", "concept_binary_condition", "concept_code_condition",
        "mat_n_vars", "mat_variables_preview", "mat_shapes_preview", "mat_inspect_issue",
    ]
    for c in keep:
        if c not in df.columns:
            df[c] = ""
    df = df[keep].copy()

    # Stable ordering.
    df = df.sort_values(["bearing_code", "condition_id", "relative_path"]).reset_index(drop=True)
    df["paderborn_record_index"] = np.arange(len(df), dtype=int)

    return df


def count_table(df, cols, name):
    out = df.groupby(cols, dropna=False).size().reset_index(name=name)
    return out.sort_values(cols).reset_index(drop=True)


def contract_audit(meta):
    rows = []
    rows.append({"metric": "n_records", "value": int(len(meta))})
    rows.append({"metric": "n_mat_records", "value": int((meta["suffix"].astype(str).str.lower() == ".mat").sum())})
    rows.append({"metric": "n_bearing_codes", "value": int(meta["bearing_code"].nunique())})
    rows.append({"metric": "n_label_binary", "value": int(meta["label_binary"].nunique())})
    rows.append({"metric": "n_label_family4", "value": int(meta["label_family4"].nunique())})
    rows.append({"metric": "n_label_code32", "value": int(meta["label_code32"].nunique())})
    rows.append({"metric": "n_conditions", "value": int(meta["condition_id"].nunique())})
    rows.append({"metric": "n_main_concepts", "value": int(meta["concept_main_condition"].nunique())})
    rows.append({"metric": "n_binary_concepts", "value": int(meta["concept_binary_condition"].nunique())})
    rows.append({"metric": "n_code32_concepts", "value": int(meta["concept_code_condition"].nunique())})
    rows.append({"metric": "min_records_per_bearing_code", "value": int(meta.groupby("bearing_code").size().min())})
    rows.append({"metric": "max_records_per_bearing_code", "value": int(meta.groupby("bearing_code").size().max())})
    rows.append({"metric": "min_records_per_condition", "value": int(meta.groupby("condition_id").size().min())})
    rows.append({"metric": "max_records_per_condition", "value": int(meta.groupby("condition_id").size().max())})
    rows.append({"metric": "min_records_per_main_concept", "value": int(meta.groupby("concept_main_condition").size().min())})
    rows.append({"metric": "max_records_per_main_concept", "value": int(meta.groupby("concept_main_condition").size().max())})
    rows.append({"metric": "min_records_per_code_condition", "value": int(meta.groupby("concept_code_condition").size().min())})
    rows.append({"metric": "max_records_per_code_condition", "value": int(meta.groupby("concept_code_condition").size().max())})
    return pd.DataFrame(rows)


def make_decision(meta):
    issues = []
    warnings = []

    if len(meta) != 2560:
        warnings.append(f"Expected 2560 measurement records based on 09A, got {len(meta)}.")

    if meta["label_family4"].eq("unknown_family").any():
        issues.append("Unknown label_family4 exists; cannot lock main label.")

    if meta["condition_id"].fillna("").astype(str).str.len().eq(0).any():
        issues.append("Missing condition_id exists; cannot lock condition contract.")

    if meta["file_key"].duplicated().any():
        issues.append("Duplicated file_key exists.")

    code_counts = meta.groupby("bearing_code").size()
    if int(code_counts.min()) != int(code_counts.max()):
        warnings.append("Bearing-code record counts are not uniform.")

    main_concept_counts = meta.groupby("concept_main_condition").size()
    if int(main_concept_counts.min()) < 20:
        warnings.append("Some main label-condition concepts have fewer than 20 records.")

    code_concept_counts = meta.groupby("concept_code_condition").size()
    if int(code_concept_counts.min()) < 10:
        warnings.append("Some bearing-code-condition cells have fewer than 10 records.")

    # Main downstream label recommendation.
    recommended_label = "label_family4"
    reason = (
        "label_family4 gives a conservative 4-class Paderborn external task "
        "(healthy / KA / KI / KB families). "
        "label_code32 is retained for audit but not recommended as main task because it may become bearing-instance identification. "
        "label_binary is retained as a coarse sanity task but is too simple for the main coverage-risk protocol."
    )

    if issues:
        status = "REVIEW_REQUIRED"
        ready = False
    else:
        status = "PASS_WITH_REVIEW" if warnings else "PASS"
        ready = True

    return {
        "status": status,
        "ready_for_09C_signal_column_audit": ready,
        "recommended_main_label_column": recommended_label,
        "recommended_main_condition_column": "condition_id",
        "recommended_main_concept_column": "concept_main_condition",
        "label_policy_reason": reason,
        "issues": issues,
        "warnings": warnings,
    }


def write_readme(path, out_dir, decision, meta_path, lock_path):
    text = f"""# {STEP}

## 做什么
锁定 Paderborn 第二副数据集的 label / condition 合同。只使用 09A inventory，不训练、不提特征、不建 split。

## 输入
```text
09A inventory
```

## 输出
```text
metadata_contract = {norm(meta_path)}
lock_json = {norm(lock_path)}
output_dir = {norm(out_dir)}
```

## 输出结果
```text
status = {decision.get("status")}
ready_for_09C_signal_column_audit = {decision.get("ready_for_09C_signal_column_audit")}
recommended_main_label_column = {decision.get("recommended_main_label_column")}
recommended_main_condition_column = {decision.get("recommended_main_condition_column")}
recommended_main_concept_column = {decision.get("recommended_main_concept_column")}
n_test_rows_used = 0
training_run = False
```

## 注意
主任务暂定为 label_family4，不把 label_code32 作为主任务，避免把第二副数据集变成具体 bearing instance 识别。
"""
    write_text(path, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    in_dir = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main" / "results" / "V5_09A_Paderborn_contract_audit"
    inventory_csv = in_dir / "01_raw_file_inventory.csv"

    inv = read_csv(inventory_csv, "09A raw file inventory")
    meas = validate_09a_inventory(inv)
    meta = build_metadata(meas)

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    data_meta_dir = root / "data" / PROJECT / DATASET / "01_metadata"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, data_meta_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    audit = contract_audit(meta)
    decision = make_decision(meta)

    meta_path = data_meta_dir / "paderborn_metadata_contract.csv"
    lock_path = lock_dir / "paderborn_label_condition_contract_lock.json"

    label_binary_counts = count_table(meta, ["label_binary"], "n_records")
    label_family_counts = count_table(meta, ["label_family4"], "n_records")
    label_code_counts = count_table(meta, ["label_code32"], "n_records")
    condition_counts = count_table(meta, ["condition_id"], "n_records")
    family_condition_counts = count_table(meta, ["label_family4", "condition_id"], "n_records")
    code_condition_counts = count_table(meta, ["label_code32", "condition_id"], "n_records")

    lock = {
        "status": decision["status"],
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "metadata_contract_csv": norm(meta_path),
        "source_inventory_csv": norm(inventory_csv),
        "recommended_main_label_column": decision["recommended_main_label_column"],
        "recommended_main_condition_column": decision["recommended_main_condition_column"],
        "recommended_main_concept_column": decision["recommended_main_concept_column"],
        "available_label_columns": ["label_binary", "label_family4", "label_code32"],
        "file_unit": "one .mat measurement record",
        "file_key_column": "file_key",
        "raw_signal_file_relative_path_column": "relative_path",
        "n_records": int(len(meta)),
        "n_label_family4": int(meta["label_family4"].nunique()),
        "n_conditions": int(meta["condition_id"].nunique()),
        "n_main_concepts": int(meta["concept_main_condition"].nunique()),
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "issues": decision["issues"],
        "warnings": decision["warnings"],
        "label_policy_reason": decision["label_policy_reason"],
    }

    f01 = out_dir / "01_paderborn_metadata_contract.csv"
    f02 = table_dir / "01_contract_audit_summary.csv"
    f03 = table_dir / "02_label_binary_counts.csv"
    f04 = table_dir / "03_label_family4_counts.csv"
    f05 = table_dir / "04_label_code32_counts.csv"
    f06 = table_dir / "05_condition_counts.csv"
    f07 = table_dir / "06_label_family4_condition_counts.csv"
    f08 = table_dir / "07_label_code32_condition_counts.csv"
    f09 = out_dir / "02_label_condition_contract_decision.json"
    f10 = out_dir / "README.md"
    f11 = out_dir / "run_manifest.json"
    f12 = ledger_dir / "02_V5_09B_Paderborn_label_condition_contract_lock.md"

    write_csv(meta_path, meta)
    write_json(lock_path, lock)

    write_csv(f01, meta)
    write_csv(f02, audit)
    write_csv(f03, label_binary_counts)
    write_csv(f04, label_family_counts)
    write_csv(f05, label_code_counts)
    write_csv(f06, condition_counts)
    write_csv(f07, family_condition_counts)
    write_csv(f08, code_condition_counts)
    write_json(f09, {**decision, **lock})

    manifest = {
        **lock,
        "input_hashes": {
            "09A_inventory_csv": sha256_file(inventory_csv),
        },
        "data_outputs": {
            "metadata_contract_csv": norm(meta_path),
            "label_condition_lock_json": norm(lock_path),
            "metadata_contract_sha256": sha256_file(meta_path),
            "label_condition_lock_sha256": sha256_file(lock_path),
        },
        "result_outputs": {
            "metadata_contract_copy": norm(f01),
            "audit_summary": norm(f02),
            "label_family4_condition_counts": norm(f07),
            "decision": norm(f09),
        },
    }
    write_json(f11, manifest)

    write_readme(f10, out_dir, decision, meta_path, lock_path)
    write_readme(f12, out_dir, decision, meta_path, lock_path)

    f13 = out_dir / "03_output_hashes.csv"
    write_csv(f13, output_hash_rows([meta_path, lock_path, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12]))

    print("status=" + str(decision["status"]))
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"ready_for_09C_signal_column_audit={decision['ready_for_09C_signal_column_audit']}")
    print(f"recommended_main_label_column={decision['recommended_main_label_column']}")
    print(f"recommended_main_condition_column={decision['recommended_main_condition_column']}")
    print(f"recommended_main_concept_column={decision['recommended_main_concept_column']}")
    print(f"issues={decision['issues']}")
    print(f"warnings={decision['warnings']}")

    print("\ncontract_audit_summary:")
    print(audit.to_string(index=False))

    print("\nlabel_family4_counts:")
    print(label_family_counts.to_string(index=False))

    print("\ncondition_counts:")
    print(condition_counts.to_string(index=False))

    print("\nlabel_family4_condition_counts:")
    print(family_condition_counts.to_string(index=False))

    print(f"\nmetadata_contract_csv={norm(meta_path)}")
    print(f"lock_json={norm(lock_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"decision_json={norm(f09)}")
    print(f"ledger={norm(f12)}")


if __name__ == "__main__":
    main()
