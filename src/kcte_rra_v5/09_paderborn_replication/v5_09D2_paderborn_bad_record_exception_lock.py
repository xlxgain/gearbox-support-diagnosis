#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09D2_paderborn_bad_record_exception_lock.py

Paderborn second external dataset:
formal bad-record exception lock after 09D.

Why this step?
--------------
09D found that 2559/2560 records have all selected high-frequency channels.
Exactly 1 record failed scipy/load/channel audit. This script makes that
exception explicit instead of silently ignoring it.

It DOES NOT train.
It DOES NOT extract features.
It DOES NOT create train/val/test split.
It DOES NOT use test.

Inputs:
    09D signal channel audit by record
    09D bad/unreadable record audit
    09D window index copy
    09B metadata contract
    09B label-condition lock

Outputs:
    data/kcte_rra_v5/Paderborn/01_metadata/paderborn_metadata_contract_filtered_signal_ok.csv
    data/kcte_rra_v5/Paderborn/03_windows/paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv
    data/kcte_rra_v5/Paderborn/06_locks/paderborn_bad_record_exception_lock.json
    data/kcte_rra_v5/Paderborn/06_locks/paderborn_signal_window_contract_lock_SIGNAL_OK.json

Decision rule:
    Accept the exception only if:
      - bad_records <= --max_bad_records (default 1)
      - bad_rate <= --max_bad_rate (default 0.001)
      - no label_main × condition_id concept is completely removed
      - all remaining selected records have all_channels_present=True
"""

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09D2_Paderborn_bad_record_exception_lock"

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--max_bad_records", type=int, default=1)
    ap.add_argument("--max_bad_rate", type=float, default=0.001)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    # Inputs.
    meta_csv = root / "data" / PROJECT / DATASET / "01_metadata" / "paderborn_metadata_contract.csv"
    label_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_label_condition_contract_lock.json"

    in_09d = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main" / "results" / "V5_09D_Paderborn_signal_window_contract_lock"
    audit_csv = in_09d / "01_signal_channel_audit_by_record.csv"
    window_csv = in_09d / "02_window_index_copy.csv"
    bad_csv = in_09d / "03_bad_or_unreadable_record_audit.csv"
    decision_json = in_09d / "04_signal_window_contract_decision.json"

    meta = read_csv(meta_csv, "09B metadata contract")
    label_lock = read_json(label_lock_json, "09B label-condition lock")
    audit = read_csv(audit_csv, "09D signal channel audit")
    window = read_csv(window_csv, "09D window index copy")
    bad = read_csv(bad_csv, "09D bad/unreadable record audit")
    prev_decision = read_json(decision_json, "09D decision json")

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    data_meta_dir = root / "data" / PROJECT / DATASET / "01_metadata"
    data_win_dir = root / "data" / PROJECT / DATASET / "03_windows"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, data_meta_dir, data_win_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if "all_channels_present" not in audit.columns:
        raise SystemExit("09D audit missing all_channels_present column.")

    # Interpret boolean robustly.
    ok_mask = audit["all_channels_present"].astype(str).str.lower().isin(["true", "1"])
    good_audit = audit[ok_mask].copy()
    bad_audit = audit[~ok_mask].copy()

    n_total = int(len(audit))
    n_good = int(len(good_audit))
    n_bad = int(len(bad_audit))
    bad_rate = n_bad / max(1, n_total)

    # Filter metadata and window index.
    good_file_keys = set(good_audit["file_key"].astype(str))
    meta_good = meta[meta["file_key"].astype(str).isin(good_file_keys)].copy()
    window_good = window[window["file_key"].astype(str).isin(good_file_keys)].copy()

    # Concept preservation check.
    before_concepts = set((meta["label_main"].astype(str) + "__" + meta["condition_id"].astype(str)).unique())
    after_concepts = set((meta_good["label_main"].astype(str) + "__" + meta_good["condition_id"].astype(str)).unique())
    removed_concepts = sorted(before_concepts - after_concepts)

    before_counts = count_table(meta, ["label_main", "condition_id"], "n_records_before")
    after_counts = count_table(meta_good, ["label_main", "condition_id"], "n_records_after")
    concept_compare = before_counts.merge(after_counts, on=["label_main", "condition_id"], how="outer").fillna(0)
    concept_compare["n_records_removed"] = concept_compare["n_records_before"].astype(int) - concept_compare["n_records_after"].astype(int)

    window_counts = count_table(window_good, ["label_main", "condition_id"], "n_windows_after_filter")

    issues = []
    warnings = []

    if n_bad > int(args.max_bad_records):
        issues.append(f"Too many bad records: {n_bad} > max_bad_records={args.max_bad_records}")
    if bad_rate > float(args.max_bad_rate):
        issues.append(f"Bad record rate too high: {bad_rate:.6f} > max_bad_rate={args.max_bad_rate}")
    if removed_concepts:
        issues.append(f"Filtering bad records removed entire concepts: {removed_concepts}")
    if len(meta_good) != n_good:
        issues.append(f"Filtered metadata count {len(meta_good)} != good audit count {n_good}")
    if window_good.empty:
        issues.append("Filtered window index is empty.")

    # Keep warning if any concept lost records, but not an issue if concept still exists.
    if int(concept_compare["n_records_removed"].max()) > 0:
        warnings.append("At least one label_main × condition_id cell lost records due to bad-record exclusion.")

    status = "REVIEW_REQUIRED" if issues else "PASS_WITH_REVIEW"
    ready = len(issues) == 0

    meta_filtered_path = data_meta_dir / "paderborn_metadata_contract_filtered_signal_ok.csv"
    window_filtered_path = data_win_dir / "paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv"
    exception_lock_path = lock_dir / "paderborn_bad_record_exception_lock.json"
    signal_window_lock_ok_path = lock_dir / "paderborn_signal_window_contract_lock_SIGNAL_OK.json"

    decision = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "source_09d_status": prev_decision.get("status", ""),
        "exception_policy": {
            "max_bad_records": int(args.max_bad_records),
            "max_bad_rate": float(args.max_bad_rate),
            "requires_no_removed_concepts": True,
            "requires_all_remaining_records_signal_ok": True,
        },
        "n_records_before": n_total,
        "n_records_signal_ok": n_good,
        "n_records_excluded": n_bad,
        "bad_record_rate": bad_rate,
        "removed_concepts": removed_concepts,
        "metadata_filtered_csv": norm(meta_filtered_path),
        "window_index_signal_ok_csv": norm(window_filtered_path),
        "bad_record_exception_lock_json": norm(exception_lock_path),
        "signal_window_contract_lock_signal_ok_json": norm(signal_window_lock_ok_path),
        "ready_for_09E_feature_extraction": ready,
        "n_window_rows_after_filter": int(len(window_good)),
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "issues": issues,
        "warnings": warnings,
        "bad_records": bad_audit[["record_id", "file_key", "relative_path", "bearing_code", "label_main", "condition_id", "issue"]].to_dict(orient="records") if not bad_audit.empty else [],
    }

    signal_lock_ok = dict(prev_decision)
    signal_lock_ok.update({
        "status": status,
        "parent_09d_status": prev_decision.get("status", ""),
        "exception_lock_applied": True,
        "bad_record_exception_lock_json": norm(exception_lock_path),
        "metadata_contract_csv": norm(meta_filtered_path),
        "window_index_csv": norm(window_filtered_path),
        "n_records": n_good,
        "n_records_excluded": n_bad,
        "n_window_rows": int(len(window_good)),
        "ready_for_09E_feature_extraction": ready,
        "issues": issues,
        "warnings": warnings,
    })

    f01 = out_dir / "01_bad_record_exception_audit.csv"
    f02 = out_dir / "02_metadata_filtered_signal_ok.csv"
    f03 = out_dir / "03_window_index_signal_ok_copy.csv"
    f04 = table_dir / "01_label_condition_record_count_before_after.csv"
    f05 = table_dir / "02_window_label_condition_counts_after_filter.csv"
    f06 = out_dir / "04_bad_record_exception_decision.json"
    f07 = out_dir / "README.md"
    f08 = out_dir / "run_manifest.json"
    f09 = ledger_dir / "06_V5_09D2_Paderborn_bad_record_exception_lock.md"

    write_csv(meta_filtered_path, meta_good)
    write_csv(window_filtered_path, window_good)
    write_json(exception_lock_path, decision)
    write_json(signal_window_lock_ok_path, signal_lock_ok)

    write_csv(f01, bad_audit)
    write_csv(f02, meta_good)
    write_csv(f03, window_good)
    write_csv(f04, concept_compare)
    write_csv(f05, window_counts)
    write_json(f06, decision)

    readme = f"""# {STEP}

## 做什么
对 09D 发现的坏记录进行显式例外锁定。只排除 signal audit 失败的 raw record，不训练、不提特征、不建 split。

## 输入
```text
09D signal_channel_audit_by_record
09D window_index_copy
09B metadata contract
```

## 输出
```text
metadata_filtered_signal_ok = {norm(meta_filtered_path)}
window_index_signal_ok = {norm(window_filtered_path)}
exception_lock = {norm(exception_lock_path)}
signal_window_lock_signal_ok = {norm(signal_window_lock_ok_path)}
```

## 输出结果
```text
status = {status}
n_records_before = {n_total}
n_records_signal_ok = {n_good}
n_records_excluded = {n_bad}
bad_record_rate = {bad_rate:.8f}
ready_for_09E_feature_extraction = {ready}
n_test_rows_used = 0
training_run = False
```

## 注意
被排除记录已经在 `01_bad_record_exception_audit.csv` 和 lock JSON 中明示。后续 09E 必须使用 SIGNAL_OK metadata/window_index，不得使用原始 2560 全量 metadata 直接提特征。
"""
    write_text(f07, readme)
    write_text(f09, readme)

    manifest = {
        **decision,
        "input_hashes": {
            "09B_metadata_contract": sha256_file(meta_csv),
            "09B_label_lock": sha256_file(label_lock_json),
            "09D_audit": sha256_file(audit_csv),
            "09D_window_copy": sha256_file(window_csv),
            "09D_bad_csv": sha256_file(bad_csv),
            "09D_decision_json": sha256_file(decision_json),
        },
        "data_output_hashes": {
            "metadata_filtered_signal_ok": sha256_file(meta_filtered_path),
            "window_index_signal_ok": sha256_file(window_filtered_path),
            "exception_lock": sha256_file(exception_lock_path),
            "signal_window_lock_signal_ok": sha256_file(signal_window_lock_ok_path),
        },
    }
    write_json(f08, manifest)

    f10 = out_dir / "05_output_hashes.csv"
    write_csv(f10, output_hash_rows([
        meta_filtered_path, window_filtered_path, exception_lock_path, signal_window_lock_ok_path,
        f01, f02, f03, f04, f05, f06, f07, f08, f09
    ]))

    print("status=" + status)
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"source_09d_status={prev_decision.get('status', '')}")
    print(f"n_records_before={n_total}")
    print(f"n_records_signal_ok={n_good}")
    print(f"n_records_excluded={n_bad}")
    print(f"bad_record_rate={bad_rate:.8f}")
    print(f"removed_concepts={removed_concepts}")
    print(f"n_window_rows_after_filter={len(window_good)}")
    print(f"ready_for_09E_feature_extraction={ready}")
    print(f"issues={issues}")
    print(f"warnings={warnings}")

    print("\nbad_records:")
    if bad_audit.empty:
        print("<empty>")
    else:
        cols = [c for c in ["record_id", "file_key", "relative_path", "bearing_code", "label_main", "condition_id", "issue"] if c in bad_audit.columns]
        print(bad_audit[cols].to_string(index=False))

    print("\nlabel_condition_record_count_before_after:")
    print(concept_compare.to_string(index=False))

    print(f"\nmetadata_filtered_signal_ok_csv={norm(meta_filtered_path)}")
    print(f"window_index_signal_ok_csv={norm(window_filtered_path)}")
    print(f"exception_lock_json={norm(exception_lock_path)}")
    print(f"signal_window_lock_SIGNAL_OK_json={norm(signal_window_lock_ok_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"decision_json={norm(f06)}")
    print(f"ledger={norm(f09)}")


if __name__ == "__main__":
    main()
