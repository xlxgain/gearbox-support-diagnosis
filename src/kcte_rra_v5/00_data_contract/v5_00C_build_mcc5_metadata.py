#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


LABELS = [
    "teeth_break_and_bearing_inner",
    "teeth_break_and_bearing_outer",
    "gear_pitting",
    "gear_wear",
    "miss_teeth",
    "teeth_break",
    "teeth_crack",
    "health",
]

EXPECTED_LABEL_COUNTS = {
    "gear_pitting": 36,
    "gear_wear": 36,
    "health": 12,
    "miss_teeth": 12,
    "teeth_break": 36,
    "teeth_break_and_bearing_inner": 36,
    "teeth_break_and_bearing_outer": 36,
    "teeth_crack": 36,
}

EXPECTED_N_FILES = 240
EXPECTED_N_LSL = 48
EXPECTED_N_LSLS = 120


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path: Path) -> str:
    return str(path).replace("/", os.sep)


def rel_norm(path: Path, root: Path) -> str:
    try:
        return norm(path.relative_to(root))
    except Exception:
        return norm(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_dict(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def detect_label(stem: str):
    for label in LABELS:
        if stem == label or stem.startswith(label + "_"):
            return label
    return "UNKNOWN"


def parse_metadata(row):
    file_name = row["file_name"]
    stem = Path(file_name).stem
    label = detect_label(stem)
    lower = stem.lower()

    if "_speed_circulation_" in lower:
        condition_type = "speed_circulation"
    elif "_torque_circulation_" in lower:
        condition_type = "torque_circulation"
    else:
        condition_type = "UNKNOWN"

    speed_match = re.search(r"(\d{4}rpm)", stem)
    load_match = re.search(r"(\d+Nm)", stem)
    speed = speed_match.group(1) if speed_match else "UNKNOWN"
    load = load_match.group(1) if load_match else "UNKNOWN"

    severity = "unknown"
    if label == "health":
        severity = "health"
    elif label != "UNKNOWN":
        rest = stem[len(label):].lstrip("_")
        first_token = rest.split("_", 1)[0] if rest else ""
        if first_token in {"H", "M", "L"}:
            severity = first_token

    lsl = f"{label}|{speed}|{load}"
    lsls = f"{label}|{speed}|{load}|{severity}"

    parsed = {
        "_file_key": file_name,
        "file_id": row.get("file_id", ""),
        "file_name": file_name,
        "relative_path": row.get("relative_path", ""),
        "absolute_path": row.get("absolute_path", ""),
        "sha256": row.get("sha256", ""),
        "label_8class": label,
        "severity": severity,
        "condition_type": condition_type,
        "speed_condition": speed,
        "load_condition": load,
        "label_speed_load": lsl,
        "label_speed_load_severity": lsls,
        "parse_ok": (
            label != "UNKNOWN"
            and condition_type != "UNKNOWN"
            and speed != "UNKNOWN"
            and load != "UNKNOWN"
        ),
        "parse_issue": "",
    }

    issues = []
    for key in ["label_8class", "condition_type", "speed_condition", "load_condition"]:
        if parsed[key] == "UNKNOWN":
            issues.append(key)
    parsed["parse_issue"] = ";".join(issues)
    return parsed


def count_rows(rows, key):
    return [{"value": k, "count": v} for k, v in sorted(Counter(r[key] for r in rows).items())]


def output_hashes(root: Path, files):
    rows = []
    for p in files:
        rows.append({
            "path": norm(p),
            "relative_path": rel_norm(p, root),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p) if p.exists() else "",
        })
    return rows


def write_readme(path: Path, manifest_path: Path, data_dir: Path, out_dir: Path, summary):
    text = f"""# V5-00C MCC5 metadata

## 1. 在做什么

从 V5 RAW manifest 的文件名重建 MCC5 metadata，包括 label、severity、condition_type、speed、load 和 label-speed-load concept。

## 2. 输入

```text
输入地址：
{norm(manifest_path)}
```

## 3. 输出

```text
输出地址：
{norm(data_dir)}
{norm(out_dir)}
```

## 4. 输出结果

```text
status = {summary["status"]}
n_files = {summary["n_files"]}
n_unknown_labels = {summary["n_unknown_labels"]}
n_unknown_condition_type = {summary["n_unknown_condition_type"]}
n_unknown_speed = {summary["n_unknown_speed"]}
n_unknown_load = {summary["n_unknown_load"]}
n_label_speed_load = {summary["n_label_speed_load"]}
n_label_speed_load_severity = {summary["n_label_speed_load_severity"]}
```
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_manifest = root / "data" / "kcte_rra_v5" / "MCC5" / "00_raw" / "raw_manifest.csv"
    data_dir = root / "data" / "kcte_rra_v5" / "MCC5" / "01_metadata"
    out_dir = root / "outputs" / "kcte_rra_v5" / "MCC5" / "00_data_contract" / "main" / "results" / "V5_00C_metadata"

    if not raw_manifest.exists():
        raise SystemExit(f"RAW manifest not found: {norm(raw_manifest)}")
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm(out_dir)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = read_csv_dict(raw_manifest)
    rows = [parse_metadata(r) for r in raw_rows]

    n_files = len(rows)
    n_unknown_labels = sum(1 for r in rows if r["label_8class"] == "UNKNOWN")
    n_unknown_condition = sum(1 for r in rows if r["condition_type"] == "UNKNOWN")
    n_unknown_speed = sum(1 for r in rows if r["speed_condition"] == "UNKNOWN")
    n_unknown_load = sum(1 for r in rows if r["load_condition"] == "UNKNOWN")
    n_lsl = len(set(r["label_speed_load"] for r in rows))
    n_lsls = len(set(r["label_speed_load_severity"] for r in rows))

    label_counts = Counter(r["label_8class"] for r in rows)
    expected_label_match = all(label_counts.get(k, 0) == v for k, v in EXPECTED_LABEL_COUNTS.items())

    issues = []
    if n_files != EXPECTED_N_FILES:
        issues.append(f"n_files_expected_{EXPECTED_N_FILES}_got_{n_files}")
    if n_unknown_labels:
        issues.append(f"unknown_labels_{n_unknown_labels}")
    if n_unknown_condition:
        issues.append(f"unknown_condition_type_{n_unknown_condition}")
    if n_unknown_speed:
        issues.append(f"unknown_speed_{n_unknown_speed}")
    if n_unknown_load:
        issues.append(f"unknown_load_{n_unknown_load}")
    if n_lsl != EXPECTED_N_LSL:
        issues.append(f"n_label_speed_load_expected_{EXPECTED_N_LSL}_got_{n_lsl}")
    if n_lsls != EXPECTED_N_LSLS:
        issues.append(f"n_label_speed_load_severity_expected_{EXPECTED_N_LSLS}_got_{n_lsls}")
    if not expected_label_match:
        issues.append("label_counts_not_expected")

    status = "PASS" if not issues else "REVIEW_REQUIRED"

    metadata_csv = data_dir / "metadata.csv"
    write_csv(metadata_csv, rows)

    metadata_copy_csv = out_dir / "01_metadata.csv"
    write_csv(metadata_copy_csv, rows)

    summary_tables = {
        "02_label_counts.csv": count_rows(rows, "label_8class"),
        "03_condition_type_counts.csv": count_rows(rows, "condition_type"),
        "04_speed_counts.csv": count_rows(rows, "speed_condition"),
        "05_load_counts.csv": count_rows(rows, "load_condition"),
        "06_severity_counts.csv": count_rows(rows, "severity"),
    }

    output_files = [metadata_csv, metadata_copy_csv]
    for name, table in summary_tables.items():
        p = out_dir / name
        write_csv(p, table)
        output_files.append(p)

    issue_rows = [r for r in rows if not r["parse_ok"]]
    issue_csv = out_dir / "07_parse_issues.csv"
    write_csv(issue_csv, issue_rows, fieldnames=list(rows[0].keys()) if rows else None)
    output_files.append(issue_csv)

    summary = {
        "status": status,
        "created_at": now_str(),
        "project": "kcte_rra_v5",
        "step": "V5-00C_metadata",
        "dataset": "MCC5",
        "root": norm(root),
        "input_raw_manifest": norm(raw_manifest),
        "data_dir": norm(data_dir),
        "output_dir": norm(out_dir),
        "n_files": n_files,
        "expected_n_files": EXPECTED_N_FILES,
        "n_unknown_labels": n_unknown_labels,
        "n_unknown_condition_type": n_unknown_condition,
        "n_unknown_speed": n_unknown_speed,
        "n_unknown_load": n_unknown_load,
        "n_label_speed_load": n_lsl,
        "n_label_speed_load_severity": n_lsls,
        "label_counts": dict(sorted(label_counts.items())),
        "condition_counts": dict(sorted(Counter(r["condition_type"] for r in rows).items())),
        "speed_counts": dict(sorted(Counter(r["speed_condition"] for r in rows).items())),
        "load_counts": dict(sorted(Counter(r["load_condition"] for r in rows).items())),
        "severity_counts": dict(sorted(Counter(r["severity"] for r in rows).items())),
        "issues": issues,
    }

    data_manifest = data_dir / "run_manifest.json"
    data_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    output_files.append(data_manifest)

    run_manifest = out_dir / "run_manifest.json"
    run_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    output_files.append(run_manifest)

    readme = out_dir / "README.md"
    ledger = out_dir / "v5_00C_metadata_ledger.md"
    write_readme(readme, raw_manifest, data_dir, out_dir, summary)
    write_readme(ledger, raw_manifest, data_dir, out_dir, summary)
    output_files.extend([readme, ledger])

    hash_csv = out_dir / "08_output_hashes.csv"
    write_csv(hash_csv, output_hashes(root, output_files))

    print(f"status = {status}")
    print("project = kcte_rra_v5")
    print("step = V5-00C_metadata")
    print("dataset = MCC5")
    print(f"n_files = {n_files}")
    print(f"n_unknown_labels = {n_unknown_labels}")
    print(f"n_unknown_condition_type = {n_unknown_condition}")
    print(f"n_unknown_speed = {n_unknown_speed}")
    print(f"n_unknown_load = {n_unknown_load}")
    print(f"n_label_speed_load = {n_lsl}")
    print(f"n_label_speed_load_severity = {n_lsls}")
    print(f"label_counts = {dict(sorted(label_counts.items()))}")
    print(f"condition_counts = {summary['condition_counts']}")
    print(f"speed_counts = {summary['speed_counts']}")
    print(f"load_counts = {summary['load_counts']}")
    print(f"severity_counts = {summary['severity_counts']}")
    print(f"issues = {issues}")
    print(f"metadata = {norm(metadata_csv)}")
    print(f"output_dir = {norm(out_dir)}")
    print(f"manifest = {norm(run_manifest)}")
    print(f"ledger = {norm(ledger)}")
    print(f"output_hashes = {norm(hash_csv)}")


if __name__ == "__main__":
    main()
