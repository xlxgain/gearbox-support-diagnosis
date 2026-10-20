#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


WINDOW_SIZE = 8192
STEP_SIZE = 16384
DROP_LAST = True
EXPECTED_N_FILES = 240
EXPECTED_WINDOWS_PER_FILE = 47
EXPECTED_N_WINDOWS = 11280
REQUIRED_SIGNAL_COLUMNS = [
    "gearbox_vibration_x",
    "gearbox_vibration_y",
    "gearbox_vibration_z",
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path: Path) -> str:
    return str(path).replace("/", os.sep)


def rel_norm(path: Path, root: Path) -> str:
    try:
        return norm(path.resolve().relative_to(root.resolve()))
    except Exception:
        return norm(path)


def sha256_file(path: Path, max_size=512 * 1024 * 1024):
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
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
    if not rows and fieldnames is None:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def count_lines_binary(path: Path):
    n = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            n += chunk.count(b"\n")
    return n


def read_header(path: Path):
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        first = f.readline()
    if not first:
        return []
    return next(csv.reader([first]))


def n_windows_from_rows(n_data_rows):
    if n_data_rows < WINDOW_SIZE:
        return 0
    if DROP_LAST:
        return 1 + (n_data_rows - WINDOW_SIZE) // STEP_SIZE
    return 1 + max(0, (n_data_rows - WINDOW_SIZE + STEP_SIZE - 1) // STEP_SIZE)


def inspect_file(row, split_by_file, metadata_by_file):
    file_name = row["file_name"]
    path = Path(row["absolute_path"])
    header = read_header(path)
    missing_cols = [c for c in REQUIRED_SIGNAL_COLUMNS if c not in header]

    n_lines = count_lines_binary(path)
    n_data_rows = max(0, n_lines - 1)
    n_windows = n_windows_from_rows(n_data_rows)

    split_row = split_by_file.get(file_name, {})
    meta = metadata_by_file.get(file_name, {})

    audit = {
        "file_name": file_name,
        "absolute_path": norm(path),
        "csv_n_columns": len(header),
        "n_lines": n_lines,
        "n_data_rows": n_data_rows,
        "n_windows": n_windows,
        "missing_required_signal_columns": ";".join(missing_cols),
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "drop_last": DROP_LAST,
        "fixed_split": split_row.get("fixed_split", ""),
        "label_8class": meta.get("label_8class", ""),
        "severity": meta.get("severity", ""),
        "condition_type": meta.get("condition_type", ""),
        "speed_condition": meta.get("speed_condition", ""),
        "load_condition": meta.get("load_condition", ""),
        "label_speed_load": meta.get("label_speed_load", ""),
        "label_speed_load_severity": meta.get("label_speed_load_severity", ""),
        "file_audit_ok": (
            len(missing_cols) == 0
            and n_windows == EXPECTED_WINDOWS_PER_FILE
            and split_row.get("fixed_split", "") in {"train_pool", "val", "test"}
            and meta.get("label_8class", "") != ""
        ),
    }

    window_rows = []
    for w in range(n_windows):
        start = w * STEP_SIZE
        end = start + WINDOW_SIZE
        window_rows.append({
            "file_name": file_name,
            "_file_key": file_name,
            "window_id_in_file": w,
            "window_start": start,
            "window_end": end,
            "window_size": WINDOW_SIZE,
            "step_size": STEP_SIZE,
            "drop_last": DROP_LAST,
            "fixed_split": audit["fixed_split"],
            "label_8class": audit["label_8class"],
            "severity": audit["severity"],
            "condition_type": audit["condition_type"],
            "speed_condition": audit["speed_condition"],
            "load_condition": audit["load_condition"],
            "label_speed_load": audit["label_speed_load"],
            "label_speed_load_severity": audit["label_speed_load_severity"],
            "source_absolute_path": norm(path),
        })

    return audit, window_rows


def output_hashes(root: Path, files):
    rows = []
    for p in files:
        rows.append({
            "path": norm(p),
            "relative_path": rel_norm(p, root),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


def count_table(rows, keys):
    c = Counter(tuple(str(r[k]) for k in keys) for r in rows)
    out = []
    for vals, n in sorted(c.items()):
        d = {k: v for k, v in zip(keys, vals)}
        d["count"] = n
        out.append(d)
    return out


def write_readme(path: Path, raw_manifest: Path, fixed_split: Path, metadata: Path, data_dir: Path, out_dir: Path, summary):
    text = f"""# V5-00E MCC5 window index

## 1. 在做什么

按文件级 split 之后生成 MCC5 正式窗口索引。窗口只作为文件内证据，不进行窗口随机泄漏划分。

## 2. 输入

```text
输入地址：
{norm(raw_manifest)}
{norm(metadata)}
{norm(fixed_split)}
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
window_size = {summary["window_size"]}
step_size = {summary["step_size"]}
drop_last = {summary["drop_last"]}
n_files = {summary["n_files"]}
n_windows = {summary["n_windows"]}
per_file_windows_min = {summary["per_file_windows_min"]}
per_file_windows_mean = {summary["per_file_windows_mean"]}
per_file_windows_max = {summary["per_file_windows_max"]}
n_file_audit_fail = {summary["n_file_audit_fail"]}
```
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--n_jobs", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_root = root / "data" / "kcte_rra_v5" / "MCC5"
    raw_manifest = data_root / "00_raw" / "raw_manifest.csv"
    metadata_path = data_root / "01_metadata" / "metadata.csv"
    fixed_split_path = data_root / "02_splits" / "fixed_split_assignments.csv"
    data_dir = data_root / "03_windows"
    out_dir = root / "outputs" / "kcte_rra_v5" / "MCC5" / "00_data_contract" / "main" / "results" / "V5_00E_window_index"

    if not raw_manifest.exists():
        raise SystemExit(f"RAW manifest not found: {norm(raw_manifest)}")
    if not metadata_path.exists():
        raise SystemExit(f"Metadata not found: {norm(metadata_path)}")
    if not fixed_split_path.exists():
        raise SystemExit(f"Fixed split not found: {norm(fixed_split_path)}")
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm(out_dir)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = read_csv_dict(raw_manifest)
    meta_rows = read_csv_dict(metadata_path)
    split_rows = read_csv_dict(fixed_split_path)

    metadata_by_file = {r["file_name"]: r for r in meta_rows}
    split_by_file = {r["file_name"]: r for r in split_rows if "file_name" in r}
    if len(split_by_file) == 0:
        split_by_file = {r["_file_key"]: r for r in split_rows}

    audits = []
    all_windows = []

    with ThreadPoolExecutor(max_workers=max(1, args.n_jobs)) as ex:
        futures = [ex.submit(inspect_file, r, split_by_file, metadata_by_file) for r in raw_rows]
        for fut in as_completed(futures):
            audit, windows = fut.result()
            audits.append(audit)
            all_windows.extend(windows)

    audits.sort(key=lambda r: r["file_name"])
    all_windows.sort(key=lambda r: (r["file_name"], int(r["window_id_in_file"])))

    for i, r in enumerate(all_windows):
        r["window_id_global"] = i
        r["window_uid"] = f'{r["file_name"]}::w{int(r["window_id_in_file"]):03d}'

    n_files = len(audits)
    n_windows = len(all_windows)
    per_counts = [int(r["n_windows"]) for r in audits]
    split_counts = Counter(r["fixed_split"] for r in all_windows)
    n_file_audit_fail = sum(1 for r in audits if not r["file_audit_ok"])

    issues = []
    if n_files != EXPECTED_N_FILES:
        issues.append(f"n_files_expected_{EXPECTED_N_FILES}_got_{n_files}")
    if n_windows != EXPECTED_N_WINDOWS:
        issues.append(f"n_windows_expected_{EXPECTED_N_WINDOWS}_got_{n_windows}")
    if min(per_counts) != EXPECTED_WINDOWS_PER_FILE or max(per_counts) != EXPECTED_WINDOWS_PER_FILE:
        issues.append("per_file_windows_not_all_expected")
    if n_file_audit_fail:
        issues.append(f"file_audit_fail_{n_file_audit_fail}")

    expected_split_windows = {"train_pool": 144 * 47, "val": 48 * 47, "test": 48 * 47}
    if dict(split_counts) != expected_split_windows:
        issues.append(f"split_window_counts_expected_{expected_split_windows}_got_{dict(split_counts)}")

    status = "PASS" if not issues else "REVIEW_REQUIRED"

    window_index_csv = data_dir / "window_index.csv"
    file_audit_csv = data_dir / "window_file_audit.csv"
    write_csv(window_index_csv, all_windows)
    write_csv(file_audit_csv, audits)

    out_window_csv = out_dir / "01_window_index.csv"
    out_audit_csv = out_dir / "02_window_file_audit.csv"
    out_split_summary_csv = out_dir / "03_split_window_counts.csv"
    out_label_summary_csv = out_dir / "04_label_window_counts.csv"
    out_lsl_summary_csv = out_dir / "05_lsl_window_counts.csv"

    write_csv(out_window_csv, all_windows)
    write_csv(out_audit_csv, audits)
    write_csv(out_split_summary_csv, count_table(all_windows, ["fixed_split"]))
    write_csv(out_label_summary_csv, count_table(all_windows, ["label_8class", "fixed_split"]))
    write_csv(out_lsl_summary_csv, count_table(all_windows, ["label_speed_load", "fixed_split"]))

    summary = {
        "status": status,
        "created_at": now_str(),
        "project": "kcte_rra_v5",
        "step": "V5-00E_window_index",
        "dataset": "MCC5",
        "root": norm(root),
        "input_raw_manifest": norm(raw_manifest),
        "input_metadata": norm(metadata_path),
        "input_fixed_split": norm(fixed_split_path),
        "data_dir": norm(data_dir),
        "output_dir": norm(out_dir),
        "n_jobs": args.n_jobs,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "drop_last": DROP_LAST,
        "n_files": n_files,
        "n_windows": n_windows,
        "expected_n_windows": EXPECTED_N_WINDOWS,
        "per_file_windows_min": min(per_counts) if per_counts else 0,
        "per_file_windows_mean": sum(per_counts) / len(per_counts) if per_counts else 0,
        "per_file_windows_max": max(per_counts) if per_counts else 0,
        "split_window_counts": dict(sorted(split_counts.items())),
        "n_file_audit_fail": n_file_audit_fail,
        "required_signal_columns": REQUIRED_SIGNAL_COLUMNS,
        "issues": issues,
        "note": "V5 formal main uses file-level split first, then window index. Window-random is reserved for protocol-ladder unsafe/optimistic reference only.",
    }

    data_manifest = data_dir / "run_manifest.json"
    data_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    run_manifest = out_dir / "run_manifest.json"
    run_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = out_dir / "README.md"
    ledger = out_dir / "v5_00E_window_index_ledger.md"
    write_readme(readme, raw_manifest, fixed_split_path, metadata_path, data_dir, out_dir, summary)
    write_readme(ledger, raw_manifest, fixed_split_path, metadata_path, data_dir, out_dir, summary)

    output_files = [
        window_index_csv, file_audit_csv, data_manifest,
        out_window_csv, out_audit_csv, out_split_summary_csv, out_label_summary_csv, out_lsl_summary_csv,
        run_manifest, readme, ledger,
    ]
    hash_csv = out_dir / "06_output_hashes.csv"
    write_csv(hash_csv, output_hashes(root, output_files))

    print(f"status = {status}")
    print("project = kcte_rra_v5")
    print("step = V5-00E_window_index")
    print("dataset = MCC5")
    print(f"n_jobs = {args.n_jobs}")
    print(f"window_size = {WINDOW_SIZE}")
    print(f"step_size = {STEP_SIZE}")
    print(f"drop_last = {DROP_LAST}")
    print(f"n_files = {n_files}")
    print(f"n_windows = {n_windows}")
    print(f"per_file_windows_min = {summary['per_file_windows_min']}")
    print(f"per_file_windows_mean = {summary['per_file_windows_mean']}")
    print(f"per_file_windows_max = {summary['per_file_windows_max']}")
    print(f"split_window_counts = {summary['split_window_counts']}")
    print(f"n_file_audit_fail = {n_file_audit_fail}")
    print(f"issues = {issues}")
    print(f"window_index = {norm(window_index_csv)}")
    print(f"file_audit = {norm(file_audit_csv)}")
    print(f"output_dir = {norm(out_dir)}")
    print(f"manifest = {norm(run_manifest)}")
    print(f"ledger = {norm(ledger)}")
    print(f"output_hashes = {norm(hash_csv)}")


if __name__ == "__main__":
    main()
