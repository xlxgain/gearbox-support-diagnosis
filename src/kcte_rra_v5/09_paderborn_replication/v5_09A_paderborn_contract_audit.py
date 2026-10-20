#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09A_paderborn_contract_audit.py

Paderborn second external dataset contract audit.

This is the FIRST step for the second external dataset.
It DOES NOT train.
It DOES NOT create feature sets.
It DOES NOT create final splits.
It DOES NOT use test for any selection/tuning.

Data location is relative to project root:
    ./Paderborn

Code location recommendation:
    src/kcte_rra_v5/09_paderborn_replication/v5_09A_paderborn_contract_audit.py

Output location:
    outputs/kcte_rra_v5/Paderborn/09_paderborn_replication/main/results/V5_09A_Paderborn_contract_audit/

Purpose
-------
1. Inventory Paderborn raw files.
2. Detect file types and candidate measurement files.
3. Parse bearing code from folder/file names.
4. Parse operating condition tokens such as N15_M07_F10.
5. Produce preliminary label/condition audit.
6. Check whether the dataset can support later file-level split and coverage-risk concepts.

Important
---------
This script is intentionally conservative.
The label parser here is NOT the final label contract.
It only creates an audit table for human review before any feature extraction.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09A_Paderborn_contract_audit"

ALLOWED_RAW_ROOT_NAME = "Paderborn"

MEASUREMENT_EXTS = {
    ".mat", ".csv", ".txt", ".tsv", ".dat", ".xlsx", ".xls",
    ".h5", ".hdf5", ".npy", ".npz",
}

IGNORE_EXTS = {
    ".pdf", ".doc", ".docx", ".png", ".jpg", ".jpeg", ".bmp", ".gif",
    ".zip", ".rar", ".7z", ".md", ".json",
}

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


def rel(path, root):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve())).replace("/", os.sep)
    except Exception:
        return norm(path)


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
    return rows


def check_raw_dir(raw_dir, root):
    raw_dir = Path(raw_dir).resolve()
    root = Path(root).resolve()

    if not raw_dir.exists() or not raw_dir.is_dir():
        raise SystemExit(f"Paderborn raw directory does not exist: {norm(raw_dir)}")

    if raw_dir.name != ALLOWED_RAW_ROOT_NAME:
        raise SystemExit(
            f"Expected raw directory name '{ALLOWED_RAW_ROOT_NAME}', got '{raw_dir.name}'. "
            f"Path={norm(raw_dir)}"
        )

    raw_str = str(raw_dir).replace("\\", "/").lower()
    for token in FORBIDDEN_INPUT_TOKENS:
        if token.replace("\\", "/").lower() in raw_str:
            raise SystemExit(f"Forbidden input path detected: {norm(raw_dir)}")

    try:
        raw_dir.relative_to(root)
    except ValueError:
        raise SystemExit(f"Raw directory must be inside project root. raw_dir={norm(raw_dir)} root={norm(root)}")

    return raw_dir


def parse_bearing_code_from_text(text):
    s = str(text)
    # Common Paderborn bearing codes include K001... and KAxx/KIxx.
    patterns = [
        r"\bK\d{3}\b",
        r"\bKA\d{2}\b",
        r"\bKI\d{2}\b",
        r"\bKB\d{2}\b",
    ]
    for pat in patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            return m.group(0).upper()
    return ""


def parse_condition_from_text(text):
    s = str(text)
    # Typical Paderborn file tokens: N15_M07_F10...
    n = re.search(r"(?<![A-Za-z0-9])N(\d{2})(?![A-Za-z0-9])", s, flags=re.IGNORECASE)
    m = re.search(r"(?<![A-Za-z0-9])M(\d{2})(?![A-Za-z0-9])", s, flags=re.IGNORECASE)
    f = re.search(r"(?<![A-Za-z0-9])F(\d{2})(?![A-Za-z0-9])", s, flags=re.IGNORECASE)

    n_token = f"N{n.group(1)}" if n else ""
    m_token = f"M{m.group(1)}" if m else ""
    f_token = f"F{f.group(1)}" if f else ""

    condition_id = "__".join([x for x in [n_token, m_token, f_token] if x])
    return n_token, m_token, f_token, condition_id


def preliminary_label_from_code(code):
    code = str(code).upper()

    # Conservative preliminary mapping only.
    # Final labels must be locked in 09B after checking the official file/folder definitions.
    if re.fullmatch(r"K00[1-6]", code):
        return "healthy_prelim", "healthy"
    if re.fullmatch(r"KA\d{2}", code):
        return "outer_or_artificial_prelim", "faulty"
    if re.fullmatch(r"KI\d{2}", code):
        return "inner_or_artificial_prelim", "faulty"
    if re.fullmatch(r"KB\d{2}", code):
        return "real_damage_prelim", "faulty"
    if code:
        return "unknown_bearing_code_prelim", "unknown"
    return "unparsed", "unknown"


def detect_top_level_under_raw(path, raw_dir):
    p = Path(path).resolve()
    raw_dir = Path(raw_dir).resolve()
    try:
        parts = p.relative_to(raw_dir).parts
    except Exception:
        return ""
    return parts[0] if parts else ""


def maybe_mat_variables(path):
    path = Path(path)
    if path.suffix.lower() != ".mat":
        return "", "", 0, ""

    try:
        import scipy.io
        info = scipy.io.whosmat(path)
        names = [x[0] for x in info]
        shapes = [f"{x[0]}:{x[1]}:{x[2]}" for x in info]
        return ";".join(names[:20]), ";".join(shapes[:20]), len(info), ""
    except Exception as e1:
        return "", "", 0, f"mat_inspect_failed_by_scipy_only: scipy={repr(e1)}"


def maybe_text_csv_preview(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in {".csv", ".txt", ".tsv", ".dat"}:
        return "", "", ""

    try:
        # Only read a small sample.
        sep = "\t" if ext == ".tsv" else None
        df = pd.read_csv(path, nrows=5, sep=sep, engine="python")
        return str(df.shape[1]), ";".join(map(str, df.columns[:20])), ""
    except Exception as e:
        return "", "", repr(e)


def inventory_files(raw_dir, inspect_mat=True):
    rows = []
    all_paths = sorted([p for p in raw_dir.rglob("*") if p.is_file()])

    for idx, p in enumerate(all_paths):
        ext = p.suffix.lower()
        relative_path = rel(p, raw_dir)
        top_dir = detect_top_level_under_raw(p, raw_dir)

        searchable_text = " ".join([relative_path, p.name, top_dir, str(p.parent.name)])
        code = parse_bearing_code_from_text(searchable_text)
        label_prelim, label_binary_prelim = preliminary_label_from_code(code)
        n_token, m_token, f_token, condition_id = parse_condition_from_text(searchable_text)

        is_measurement_candidate = ext in MEASUREMENT_EXTS
        is_ignored_document = ext in IGNORE_EXTS

        mat_vars = ""
        mat_shapes = ""
        mat_n_vars = 0
        mat_issue = ""
        if inspect_mat and ext == ".mat":
            mat_vars, mat_shapes, mat_n_vars, mat_issue = maybe_mat_variables(p)

        text_n_cols = ""
        text_cols = ""
        text_issue = ""
        if ext in {".csv", ".txt", ".tsv", ".dat"}:
            text_n_cols, text_cols, text_issue = maybe_text_csv_preview(p)

        rows.append({
            "file_id": idx,
            "relative_path": relative_path,
            "file_name": p.name,
            "top_dir": top_dir,
            "parent_dir": p.parent.name,
            "suffix": ext,
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "is_measurement_candidate": bool(is_measurement_candidate),
            "is_ignored_document": bool(is_ignored_document),
            "bearing_code_prelim": code,
            "label_prelim": label_prelim,
            "label_binary_prelim": label_binary_prelim,
            "N_token": n_token,
            "M_token": m_token,
            "F_token": f_token,
            "condition_id_prelim": condition_id,
            "mat_n_vars": mat_n_vars,
            "mat_variables_preview": mat_vars,
            "mat_shapes_preview": mat_shapes,
            "mat_inspect_issue": mat_issue,
            "text_n_columns_preview": text_n_cols,
            "text_columns_preview": text_cols,
            "text_preview_issue": text_issue,
        })

    return pd.DataFrame(rows)


def summarize_inventory(inv):
    if inv.empty:
        return pd.DataFrame([{"metric": "n_files", "value": 0}])

    measurement = inv[inv["is_measurement_candidate"] == True]
    rows = [
        {"metric": "n_files_total", "value": int(len(inv))},
        {"metric": "n_measurement_candidate_files", "value": int(len(measurement))},
        {"metric": "n_mat_files", "value": int((inv["suffix"] == ".mat").sum())},
        {"metric": "n_csv_files", "value": int((inv["suffix"] == ".csv").sum())},
        {"metric": "n_top_dirs", "value": int(inv["top_dir"].nunique())},
        {"metric": "n_bearing_codes_prelim", "value": int(measurement["bearing_code_prelim"].replace("", np.nan).nunique()) if len(measurement) else 0},
        {"metric": "n_condition_ids_prelim", "value": int(measurement["condition_id_prelim"].replace("", np.nan).nunique()) if len(measurement) else 0},
        {"metric": "n_unparsed_bearing_code_files", "value": int((measurement["bearing_code_prelim"].astype(str) == "").sum()) if len(measurement) else 0},
        {"metric": "n_unparsed_condition_files", "value": int((measurement["condition_id_prelim"].astype(str) == "").sum()) if len(measurement) else 0},
        {"metric": "total_measurement_size_gb", "value": float(measurement["size_bytes"].sum() / (1024 ** 3)) if len(measurement) else 0.0},
    ]
    return pd.DataFrame(rows)


def grouped_counts(df, col, out_col="count"):
    if df.empty or col not in df.columns:
        return pd.DataFrame(columns=[col, out_col])
    return (
        df[col].fillna("").astype(str).value_counts(dropna=False)
        .rename_axis(col).reset_index(name=out_col)
    )


def make_contract_decision(inv):
    measurement = inv[inv["is_measurement_candidate"] == True].copy()
    issues = []
    warnings = []

    if inv.empty:
        issues.append("Paderborn folder contains no files.")
    if measurement.empty:
        issues.append("No measurement candidate files detected.")

    if not measurement.empty:
        n_code = int(measurement["bearing_code_prelim"].replace("", np.nan).nunique())
        n_cond = int(measurement["condition_id_prelim"].replace("", np.nan).nunique())
        n_unparsed_code = int((measurement["bearing_code_prelim"].astype(str) == "").sum())
        n_unparsed_cond = int((measurement["condition_id_prelim"].astype(str) == "").sum())

        if n_code == 0:
            issues.append("No bearing codes parsed from measurement file paths.")
        if n_cond == 0:
            warnings.append("No N/M/F operating-condition tokens parsed from measurement file paths.")
        if n_unparsed_code > 0:
            warnings.append(f"{n_unparsed_code} measurement candidate files have no parsed bearing code.")
        if n_unparsed_cond > 0:
            warnings.append(f"{n_unparsed_cond} measurement candidate files have no parsed N/M/F condition.")

        ext_counts = measurement["suffix"].value_counts().to_dict()
        if ".mat" not in ext_counts and ".csv" not in ext_counts:
            warnings.append(f"Measurement candidates are not .mat/.csv dominant: {ext_counts}")

    if issues:
        status = "REVIEW_REQUIRED"
        ready_next = False
    else:
        status = "PASS_WITH_REVIEW" if warnings else "PASS"
        ready_next = True

    return {
        "status": status,
        "ready_for_09B_label_condition_parser_audit": ready_next,
        "issues": issues,
        "warnings": warnings,
    }


def write_readme(path, out_dir, decision, raw_dir):
    text = f"""# {STEP}

## 做什么
Paderborn 第二副数据集 raw inventory / contract audit。只扫描相对路径 `./Paderborn`，解析候选 bearing code 与 N/M/F 工况 token，不训练、不提特征、不做 split。

## 输入
```text
{norm(raw_dir)}
```

## 输出
```text
{norm(out_dir)}
```

## 输出结果
```text
status = {decision.get("status")}
ready_for_09B_label_condition_parser_audit = {decision.get("ready_for_09B_label_condition_parser_audit")}
n_test_rows_used = 0
training_run = False
```

## 注意
本步骤的 label 只是 preliminary parser，不是正式标签合同。正式标签/condition 必须在 09B 单独锁定。
"""
    write_text(path, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw_dir", default="Paderborn")
    ap.add_argument("--no_mat_inspect", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    raw_dir = check_raw_dir(root / args.raw_dir, root)

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir]:
        d.mkdir(parents=True, exist_ok=True)

    inv = inventory_files(raw_dir, inspect_mat=not args.no_mat_inspect)
    summary = summarize_inventory(inv)
    measurement = inv[inv["is_measurement_candidate"] == True].copy()

    ext_counts = grouped_counts(inv, "suffix")
    topdir_counts = grouped_counts(inv, "top_dir")
    code_counts = grouped_counts(measurement, "bearing_code_prelim")
    label_counts = grouped_counts(measurement, "label_prelim")
    binary_counts = grouped_counts(measurement, "label_binary_prelim")
    condition_counts = grouped_counts(measurement, "condition_id_prelim")
    matvar_counts = grouped_counts(measurement, "mat_variables_preview")

    decision = make_contract_decision(inv)
    decision.update({
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "raw_dir": norm(raw_dir),
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "label_contract_locked": False,
        "condition_contract_locked": False,
    })

    f01 = out_dir / "01_raw_file_inventory.csv"
    f02 = table_dir / "01_inventory_summary.csv"
    f03 = table_dir / "02_extension_counts.csv"
    f04 = table_dir / "03_top_dir_counts.csv"
    f05 = table_dir / "04_bearing_code_prelim_counts.csv"
    f06 = table_dir / "05_label_prelim_counts.csv"
    f07 = table_dir / "06_label_binary_prelim_counts.csv"
    f08 = table_dir / "07_condition_prelim_counts.csv"
    f09 = table_dir / "08_mat_variable_preview_counts.csv"
    f10 = out_dir / "02_contract_decision.json"
    f11 = out_dir / "README.md"
    f12 = out_dir / "run_manifest.json"
    f13 = ledger_dir / "01_V5_09A_Paderborn_contract_audit.md"

    write_csv(f01, inv)
    write_csv(f02, summary)
    write_csv(f03, ext_counts)
    write_csv(f04, topdir_counts)
    write_csv(f05, code_counts)
    write_csv(f06, label_counts)
    write_csv(f07, binary_counts)
    write_csv(f08, condition_counts)
    write_csv(f09, matvar_counts)
    write_json(f10, decision)

    manifest = {
        **decision,
        "input_hashes": {
            "raw_dir": norm(raw_dir),
            "inventory_self_hash_after_write": "",
        },
        "outputs": {
            "inventory": norm(f01),
            "summary": norm(f02),
            "extension_counts": norm(f03),
            "top_dir_counts": norm(f04),
            "bearing_code_counts": norm(f05),
            "label_counts": norm(f06),
            "condition_counts": norm(f08),
            "decision": norm(f10),
        },
    }
    write_json(f12, manifest)
    write_readme(f11, out_dir, decision, raw_dir)
    write_readme(f13, out_dir, decision, raw_dir)

    f14 = out_dir / "03_output_hashes.csv"
    hashes = output_hash_rows([f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13])
    write_csv(f14, pd.DataFrame(hashes))

    print("status=" + str(decision["status"]))
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print(f"raw_dir={norm(raw_dir)}")
    print("training_run=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"ready_for_09B_label_condition_parser_audit={decision['ready_for_09B_label_condition_parser_audit']}")
    print(f"issues={decision['issues']}")
    print(f"warnings={decision['warnings']}")

    print("\ninventory_summary:")
    print(summary.to_string(index=False))

    print("\nextension_counts:")
    print(ext_counts.head(30).to_string(index=False))

    print("\nbearing_code_prelim_counts:")
    print(code_counts.head(50).to_string(index=False))

    print("\nlabel_prelim_counts:")
    print(label_counts.to_string(index=False))

    print("\ncondition_prelim_counts:")
    print(condition_counts.head(50).to_string(index=False))

    print(f"\noutput_dir={norm(out_dir)}")
    print(f"inventory_csv={norm(f01)}")
    print(f"summary_csv={norm(f02)}")
    print(f"decision_json={norm(f10)}")
    print(f"ledger={norm(f13)}")


if __name__ == "__main__":
    main()

