#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09G_paderborn_fixed_split_contract.py

Paderborn second external dataset:
record-level fixed split contract.

This is the SEVENTH step for the second external dataset.

It DOES:
    - create a fixed train_pool / val / test split at bearing-code level
    - keep bearing_code disjoint across train_pool / val / test
    - keep label_family4 and condition coverage in each split
    - create record-level and window-level split assignment files
    - write a formal split contract lock

It DOES NOT:
    - train
    - use feature values
    - use test performance
    - create small-sample selections

Why bearing-code-level split?
-----------------------------
Paderborn has repeated records from the same physical bearing code. If records from
the same bearing code appear in both training and test, the task may partially become
bearing-instance memorization. Therefore 09G uses disjoint bearing_code groups.

Inputs:
    data/kcte_rra_v5/Paderborn/01_metadata/
      paderborn_metadata_contract_filtered_signal_ok.csv

    data/kcte_rra_v5/Paderborn/03_windows/
      paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv

    data/kcte_rra_v5/Paderborn/06_locks/
      paderborn_C63_native_feature_contract_audit_lock.json

Outputs:
    data/kcte_rra_v5/Paderborn/02_splits/
      paderborn_fixed_split_assignments.csv
      paderborn_window_split_assignments.csv

    data/kcte_rra_v5/Paderborn/06_locks/
      paderborn_fixed_split_contract_lock.json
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
STEP = "V5_09G_Paderborn_fixed_split_contract"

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


def natural_code_key(code):
    code = str(code)
    # Sort K001, KA01, KB23, KI01 naturally enough.
    prefix = ''.join([c for c in code if not c.isdigit()])
    nums = ''.join([c for c in code if c.isdigit()])
    return (prefix, int(nums) if nums else -1, code)


def split_counts_for_family(n_codes):
    """
    Target roughly 60/20/20 while guaranteeing at least one code in each split.
    """
    if n_codes < 3:
        raise ValueError(f"Need at least 3 bearing codes per label family, got {n_codes}")

    n_val = max(1, int(round(0.2 * n_codes)))
    n_test = max(1, int(round(0.2 * n_codes)))
    n_train = n_codes - n_val - n_test

    while n_train < 1:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
        n_train = n_codes - n_val - n_test

    return n_train, n_val, n_test


def make_bearing_code_split(meta, seed):
    rng = np.random.default_rng(int(seed))
    rows = []

    for label_main, g in meta.groupby("label_main", sort=True):
        codes = sorted(g["bearing_code"].astype(str).unique().tolist(), key=natural_code_key)
        n_codes = len(codes)
        n_train, n_val, n_test = split_counts_for_family(n_codes)

        # Deterministic seeded shuffle inside each label family.
        codes_shuffled = list(codes)
        rng.shuffle(codes_shuffled)

        val_codes = sorted(codes_shuffled[:n_val], key=natural_code_key)
        test_codes = sorted(codes_shuffled[n_val:n_val + n_test], key=natural_code_key)
        train_codes = sorted(codes_shuffled[n_val + n_test:], key=natural_code_key)

        for split_name, split_codes in [
            ("train_pool", train_codes),
            ("val", val_codes),
            ("test", test_codes),
        ]:
            for code in split_codes:
                rows.append({
                    "label_main": label_main,
                    "bearing_code": code,
                    "effective_split": split_name,
                    "split_seed": int(seed),
                })

    return pd.DataFrame(rows)


def attach_record_split(meta, code_split):
    df = meta.merge(
        code_split[["bearing_code", "effective_split", "split_seed"]],
        on="bearing_code",
        how="left",
    )
    if df["effective_split"].isna().any():
        missing = sorted(df[df["effective_split"].isna()]["bearing_code"].unique().tolist())
        raise RuntimeError(f"Missing split assignment for bearing codes: {missing}")

    df = df.sort_values(["effective_split", "label_main", "condition_id", "bearing_code", "file_key"]).reset_index(drop=True)
    df["split_assignment_id"] = np.arange(len(df), dtype=int)
    return df


def attach_window_split(window, record_split):
    cols = [
        "record_id", "file_key", "relative_path", "bearing_code",
        "label_main", "condition_id", "effective_split", "split_seed",
    ]
    small = record_split[cols].drop_duplicates("file_key")
    df = window.merge(
        small,
        on=["record_id", "file_key", "relative_path", "bearing_code", "label_main", "condition_id"],
        how="left",
    )
    if df["effective_split"].isna().any():
        raise RuntimeError("Some window rows failed to receive effective_split.")
    df = df.sort_values("window_id_global").reset_index(drop=True)
    return df


def count_table(df, cols, name):
    if df.empty:
        return pd.DataFrame(columns=cols + [name])
    return df.groupby(cols, dropna=False).size().reset_index(name=name).sort_values(cols).reset_index(drop=True)


def overlap_audit(record_split, window_split):
    rows = []

    split_names = ["train_pool", "val", "test"]

    for unit_col in ["file_key", "bearing_code"]:
        split_sets = {
            s: set(record_split[record_split["effective_split"] == s][unit_col].astype(str).unique().tolist())
            for s in split_names
        }
        for i, a in enumerate(split_names):
            for b in split_names[i + 1:]:
                rows.append({
                    "unit": unit_col,
                    "split_a": a,
                    "split_b": b,
                    "n_overlap": int(len(split_sets[a] & split_sets[b])),
                })

    # Window rows should be assigned to exactly one split by construction.
    if "window_id_global" in window_split.columns:
        dup = int(window_split["window_id_global"].duplicated().sum())
        rows.append({
            "unit": "window_id_global",
            "split_a": "all",
            "split_b": "all",
            "n_overlap": dup,
        })

    return pd.DataFrame(rows)


def coverage_audit(record_split):
    rows = []
    all_labels = set(record_split["label_main"].astype(str).unique().tolist())
    all_conditions = set(record_split["condition_id"].astype(str).unique().tolist())
    all_concepts = set((record_split["label_main"].astype(str) + "__" + record_split["condition_id"].astype(str)).unique().tolist())

    for s, g in record_split.groupby("effective_split", sort=True):
        labels = set(g["label_main"].astype(str).unique().tolist())
        conditions = set(g["condition_id"].astype(str).unique().tolist())
        concepts = set((g["label_main"].astype(str) + "__" + g["condition_id"].astype(str)).unique().tolist())
        rows.append({
            "effective_split": s,
            "n_records": int(len(g)),
            "n_bearing_codes": int(g["bearing_code"].nunique()),
            "n_label_main": int(len(labels)),
            "n_conditions": int(len(conditions)),
            "n_concept_main_condition": int(len(concepts)),
            "missing_labels": ";".join(sorted(all_labels - labels)),
            "missing_conditions": ";".join(sorted(all_conditions - conditions)),
            "missing_concepts": ";".join(sorted(all_concepts - concepts)),
        })

    return pd.DataFrame(rows)


def make_decision(record_split, window_split, code_split, overlap, coverage, feature_audit_lock):
    issues = []
    warnings = []

    if feature_audit_lock.get("status") != "PASS":
        issues.append(f"Feature audit lock is not PASS: {feature_audit_lock.get('status')}")

    # No overlap allowed at record or bearing-code level.
    bad_overlap = overlap[(overlap["unit"].isin(["file_key", "bearing_code"])) & (overlap["n_overlap"] > 0)]
    if not bad_overlap.empty:
        issues.append("Record or bearing_code overlap exists across splits.")

    if int(window_split["window_id_global"].duplicated().sum()) > 0:
        issues.append("Duplicated window_id_global in window split assignment.")

    # Each split should contain all labels/conditions/concepts.
    if (coverage["missing_labels"].astype(str).str.len() > 0).any():
        issues.append("At least one split misses label_main.")
    if (coverage["missing_conditions"].astype(str).str.len() > 0).any():
        issues.append("At least one split misses condition_id.")
    if (coverage["missing_concepts"].astype(str).str.len() > 0).any():
        issues.append("At least one split misses label_main × condition_id concept.")

    split_counts = record_split["effective_split"].value_counts().to_dict()
    if min(split_counts.values()) <= 0:
        issues.append("At least one split is empty.")

    # Because split is bearing-code disjoint, record ratios may not be exactly 60/20/20.
    warnings.append("Split is bearing-code-disjoint; record ratios may differ from exact 60/20/20.")

    status = "PASS_WITH_REVIEW" if not issues else "REVIEW_REQUIRED"
    ready = len(issues) == 0

    return {
        "status": status,
        "ready_for_09H_protocol_input_audit": ready,
        "issues": issues,
        "warnings": warnings,
    }


def write_readme(path, out_dir, decision):
    text = f"""# {STEP}

## 做什么
为 Paderborn 第二副数据集构造 record-level fixed split。按 bearing_code 分组划分，保证 train_pool / val / test 之间没有 bearing_code 重叠，避免同一实体轴承跨 split 的实例记忆风险。

## 输出
```text
{norm(out_dir)}
```

## 输出结果
```text
status = {decision.get("status")}
ready_for_09H_protocol_input_audit = {decision.get("ready_for_09H_protocol_input_audit")}
training_run = False
feature_values_used = False
n_test_rows_used_for_model_selection = 0
```

## 注意
本步骤只创建固定 split。small-sample random / label_guarded / AF2-LUCF 选择还没有创建，后续必须只从 train_pool 内部抽取。
"""
    write_text(path, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--seed", type=int, default=20260511)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    meta_csv = root / "data" / PROJECT / DATASET / "01_metadata" / "paderborn_metadata_contract_filtered_signal_ok.csv"
    window_csv = root / "data" / PROJECT / DATASET / "03_windows" / "paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv"
    feature_audit_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_C63_native_feature_contract_audit_lock.json"
    feature_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_C63_native_feature_contract_lock.json"
    signal_window_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_signal_window_contract_lock_SIGNAL_OK.json"

    meta = read_csv(meta_csv, "SIGNAL_OK metadata")
    window = read_csv(window_csv, "SIGNAL_OK window index")
    feature_audit_lock = read_json(feature_audit_lock_json, "09F feature audit lock")
    feature_lock = read_json(feature_lock_json, "09E feature lock")
    signal_window_lock = read_json(signal_window_lock_json, "09D2 SIGNAL_OK signal/window lock")

    required_meta = ["file_key", "record_id", "relative_path", "bearing_code", "label_main", "condition_id"]
    missing_meta = [c for c in required_meta if c not in meta.columns]
    if missing_meta:
        raise SystemExit(f"Metadata missing columns: {missing_meta}")

    required_window = ["file_key", "record_id", "relative_path", "bearing_code", "label_main", "condition_id", "window_id_global"]
    missing_window = [c for c in required_window if c not in window.columns]
    if missing_window:
        raise SystemExit(f"Window index missing columns: {missing_window}")

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    split_dir = root / "data" / PROJECT / DATASET / "02_splits"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, split_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    code_split = make_bearing_code_split(meta, seed=args.seed)
    record_split = attach_record_split(meta, code_split)
    window_split = attach_window_split(window, record_split)

    overlap = overlap_audit(record_split, window_split)
    coverage = coverage_audit(record_split)

    record_split_counts = count_table(record_split, ["effective_split"], "n_records")
    code_split_counts = count_table(record_split.drop_duplicates("bearing_code"), ["effective_split", "label_main"], "n_bearing_codes")
    record_label_counts = count_table(record_split, ["effective_split", "label_main"], "n_records")
    record_label_condition_counts = count_table(record_split, ["effective_split", "label_main", "condition_id"], "n_records")
    window_label_condition_counts = count_table(window_split, ["effective_split", "label_main", "condition_id"], "n_windows")

    decision = make_decision(record_split, window_split, code_split, overlap, coverage, feature_audit_lock)
    decision.update({
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "split_seed": int(args.seed),
        "split_unit": "bearing_code",
        "effective_splits": ["train_pool", "val", "test"],
        "n_records": int(len(record_split)),
        "n_windows": int(len(window_split)),
        "n_bearing_codes": int(record_split["bearing_code"].nunique()),
        "n_label_main": int(record_split["label_main"].nunique()),
        "n_conditions": int(record_split["condition_id"].nunique()),
        "n_concept_main_condition": int((record_split["label_main"].astype(str) + "__" + record_split["condition_id"].astype(str)).nunique()),
        "training_run": False,
        "feature_values_used": False,
        "n_test_rows_used_for_model_selection": 0,
        "source_metadata_signal_ok": norm(meta_csv),
        "source_window_index_signal_ok": norm(window_csv),
        "source_feature_audit_lock": norm(feature_audit_lock_json),
        "source_feature_lock": norm(feature_lock_json),
        "source_signal_window_lock": norm(signal_window_lock_json),
    })

    record_split_csv = split_dir / "paderborn_fixed_split_assignments.csv"
    window_split_csv = split_dir / "paderborn_window_split_assignments.csv"
    split_lock_json = lock_dir / "paderborn_fixed_split_contract_lock.json"

    f01 = out_dir / "01_bearing_code_split_assignments.csv"
    f02 = out_dir / "02_record_split_assignments_copy.csv"
    f03 = out_dir / "03_window_split_assignments_copy.csv"
    f04 = table_dir / "01_split_record_counts.csv"
    f05 = table_dir / "02_split_bearing_code_counts.csv"
    f06 = table_dir / "03_split_record_label_counts.csv"
    f07 = table_dir / "04_split_record_label_condition_counts.csv"
    f08 = table_dir / "05_split_window_label_condition_counts.csv"
    f09 = table_dir / "06_split_overlap_audit.csv"
    f10 = table_dir / "07_split_coverage_audit.csv"
    f11 = out_dir / "04_fixed_split_contract_decision.json"
    f12 = out_dir / "README.md"
    f13 = out_dir / "run_manifest.json"
    f14 = ledger_dir / "09_V5_09G_Paderborn_fixed_split_contract.md"

    write_csv(record_split_csv, record_split)
    write_csv(window_split_csv, window_split)
    write_json(split_lock_json, decision)

    write_csv(f01, code_split)
    write_csv(f02, record_split)
    write_csv(f03, window_split)
    write_csv(f04, record_split_counts)
    write_csv(f05, code_split_counts)
    write_csv(f06, record_label_counts)
    write_csv(f07, record_label_condition_counts)
    write_csv(f08, window_label_condition_counts)
    write_csv(f09, overlap)
    write_csv(f10, coverage)
    write_json(f11, decision)

    manifest = {
        **decision,
        "data_outputs": {
            "record_split_csv": norm(record_split_csv),
            "window_split_csv": norm(window_split_csv),
            "split_lock_json": norm(split_lock_json),
        },
        "input_hashes": {
            "metadata_signal_ok": sha256_file(meta_csv),
            "window_index_signal_ok": sha256_file(window_csv),
            "feature_audit_lock": sha256_file(feature_audit_lock_json),
            "feature_lock": sha256_file(feature_lock_json),
            "signal_window_lock": sha256_file(signal_window_lock_json),
        },
        "output_hashes": {
            "record_split_csv": sha256_file(record_split_csv),
            "window_split_csv": sha256_file(window_split_csv),
            "split_lock_json": sha256_file(split_lock_json),
        },
    }
    write_json(f13, manifest)
    write_readme(f12, out_dir, decision)
    write_readme(f14, out_dir, decision)

    f15 = out_dir / "05_output_hashes.csv"
    write_csv(f15, output_hash_rows([record_split_csv, window_split_csv, split_lock_json, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14]))

    print("status=" + str(decision["status"]))
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("feature_values_used=False")
    print("n_test_rows_used_for_model_selection=0")
    print(f"split_seed={args.seed}")
    print("split_unit=bearing_code")
    print(f"n_records={len(record_split)}")
    print(f"n_windows={len(window_split)}")
    print(f"n_bearing_codes={record_split['bearing_code'].nunique()}")
    print(f"ready_for_09H_protocol_input_audit={decision['ready_for_09H_protocol_input_audit']}")
    print(f"issues={decision['issues']}")
    print(f"warnings={decision['warnings']}")

    print("\nsplit_record_counts:")
    print(record_split_counts.to_string(index=False))

    print("\nsplit_bearing_code_counts:")
    print(code_split_counts.to_string(index=False))

    print("\nsplit_record_label_condition_counts:")
    print(record_label_condition_counts.to_string(index=False))

    print("\nsplit_overlap_audit:")
    print(overlap.to_string(index=False))

    print("\nsplit_coverage_audit:")
    print(coverage.to_string(index=False))

    print(f"\nrecord_split_csv={norm(record_split_csv)}")
    print(f"window_split_csv={norm(window_split_csv)}")
    print(f"split_lock_json={norm(split_lock_json)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"decision_json={norm(f11)}")
    print(f"ledger={norm(f14)}")


if __name__ == "__main__":
    main()
