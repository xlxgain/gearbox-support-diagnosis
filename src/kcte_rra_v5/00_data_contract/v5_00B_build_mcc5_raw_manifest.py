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


EXPECTED_MIN_CSV = 200
EXPECTED_N_CSV = 240
EXPECTED_MAIN_COLUMNS = 8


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


def sniff_csv(path: Path):
    readable = False
    n_columns = None
    header = ""
    error = ""
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            sample = f.readline()
            if sample:
                row = next(csv.reader([sample]))
                n_columns = len(row)
                header = "|".join(row[:20])
            readable = True
    except Exception as e:
        error = repr(e)
    return readable, n_columns, header, error


def inspect_one_csv(path: Path, raw_dir: Path, file_id: int):
    readable, n_columns, header, error = sniff_csv(path)
    sha = ""
    if readable:
        sha = sha256_file(path)

    return {
        "file_id": file_id,
        "file_name": path.name,
        "relative_path": rel_norm(path, raw_dir),
        "absolute_path": norm(path.resolve()),
        "size_bytes": path.stat().st_size if path.exists() else "",
        "csv_readable": readable,
        "csv_n_columns": n_columns if n_columns is not None else "",
        "expected_main_columns_ok": n_columns == EXPECTED_MAIN_COLUMNS,
        "sha256": sha,
        "header_preview": header,
        "read_error": error,
    }


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def output_hashes(root: Path, files):
    rows = []
    for p in files:
        sha = ""
        if p.exists() and p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            sha = h.hexdigest()
        rows.append({
            "path": norm(p),
            "relative_path": rel_norm(p, root),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha,
        })
    return rows


def write_readme(path: Path, root: Path, raw_dir: Path, data_dir: Path, out_dir: Path, summary):
    text = f"""# V5-00B MCC5 RAW manifest

## 1. 在做什么

从 MCC5 原始 CSV 直接重建 V5 RAW manifest，记录每个 RAW CSV 的路径、可读性、列数、大小和 SHA256。

## 2. 输入

```text
输入地址：
{norm(raw_dir)}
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
n_csv = {summary["n_csv"]}
n_readable_csv = {summary["n_readable_csv"]}
n_unreadable_csv = {summary["n_unreadable_csv"]}
n_unique_sha256 = {summary["n_unique_sha256"]}
n_duplicate_sha256 = {summary["n_duplicate_sha256"]}
n_expected_main_columns_ok = {summary["n_expected_main_columns_ok"]}
```
"""
    path.write_text(text, encoding="utf-8")


def write_ledger(path: Path, root: Path, raw_dir: Path, data_dir: Path, out_dir: Path, summary):
    col_summary = "\n".join([f"{k}: {v}" for k, v in summary["column_count_summary"].items()])
    text = f"""# V5-00B MCC5 RAW manifest ledger

## 1. 在做什么

从 MCC5 原始 CSV 直接重建 V5 RAW manifest。此步骤只读取 RAW CSV，不读取 V3/V4/old/archive/cache。

## 2. 输入

```text
输入地址：
{norm(raw_dir)}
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
n_csv = {summary["n_csv"]}
n_readable_csv = {summary["n_readable_csv"]}
n_unreadable_csv = {summary["n_unreadable_csv"]}
n_unique_sha256 = {summary["n_unique_sha256"]}
n_duplicate_sha256 = {summary["n_duplicate_sha256"]}
n_expected_main_columns_ok = {summary["n_expected_main_columns_ok"]}
column_count_summary =
{col_summary}
```
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--raw_dir", default="MCC5-THU gearbox fault diagnosis datasets")
    parser.add_argument("--n_jobs", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_dir = (root / args.raw_dir).resolve()
    data_dir = root / "data" / "kcte_rra_v5" / "MCC5" / "00_raw"
    out_dir = root / "outputs" / "kcte_rra_v5" / "MCC5" / "00_data_contract" / "main" / "results" / "V5_00B_raw_manifest"

    if not raw_dir.exists():
        raise SystemExit(f"RAW dir not found: {norm(raw_dir)}")
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm(out_dir)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted(raw_dir.rglob("*.csv"))
    rows = []

    with ThreadPoolExecutor(max_workers=max(1, args.n_jobs)) as ex:
        futures = [ex.submit(inspect_one_csv, p, raw_dir, i) for i, p in enumerate(csv_paths)]
        for fut in as_completed(futures):
            rows.append(fut.result())

    rows.sort(key=lambda x: x["file_id"])

    n_csv = len(rows)
    n_readable = sum(1 for r in rows if r["csv_readable"])
    n_unreadable = n_csv - n_readable
    sha_values = [r["sha256"] for r in rows if r["sha256"]]
    n_unique_sha = len(set(sha_values))
    n_duplicate_sha = len(sha_values) - n_unique_sha
    n_col_ok = sum(1 for r in rows if r["expected_main_columns_ok"])
    col_counter = Counter(str(r["csv_n_columns"]) for r in rows)

    issues = []
    if n_csv != EXPECTED_N_CSV:
        issues.append(f"n_csv_expected_{EXPECTED_N_CSV}_got_{n_csv}")
    if n_csv < EXPECTED_MIN_CSV:
        issues.append(f"n_csv_below_min_{EXPECTED_MIN_CSV}")
    if n_unreadable > 0:
        issues.append(f"unreadable_csv_{n_unreadable}")
    if n_duplicate_sha > 0:
        issues.append(f"duplicate_sha256_{n_duplicate_sha}")
    if n_col_ok < EXPECTED_MIN_CSV:
        issues.append(f"expected_main_columns_ok_below_min_{EXPECTED_MIN_CSV}")

    status = "PASS" if not issues else "REVIEW_REQUIRED"

    manifest_csv = data_dir / "raw_manifest.csv"
    write_csv(manifest_csv, rows)

    manifest_copy_csv = out_dir / "01_raw_manifest.csv"
    write_csv(manifest_copy_csv, rows)

    col_rows = [{"csv_n_columns": k, "count": v} for k, v in sorted(col_counter.items())]
    col_summary_csv = out_dir / "02_column_count_summary.csv"
    write_csv(col_summary_csv, col_rows)

    duplicate_rows = []
    sha_counts = Counter(sha_values)
    for r in rows:
        if r["sha256"] and sha_counts[r["sha256"]] > 1:
            duplicate_rows.append(r)
    duplicate_csv = out_dir / "03_duplicate_sha256_files.csv"
    write_csv(duplicate_csv, duplicate_rows)

    summary = {
        "status": status,
        "created_at": now_str(),
        "project": "kcte_rra_v5",
        "step": "V5-00B_raw_manifest",
        "dataset": "MCC5",
        "root": norm(root),
        "raw_dir": norm(raw_dir),
        "data_dir": norm(data_dir),
        "output_dir": norm(out_dir),
        "n_jobs": args.n_jobs,
        "expected_n_csv": EXPECTED_N_CSV,
        "n_csv": n_csv,
        "n_readable_csv": n_readable,
        "n_unreadable_csv": n_unreadable,
        "n_unique_sha256": n_unique_sha,
        "n_duplicate_sha256": n_duplicate_sha,
        "n_expected_main_columns_ok": n_col_ok,
        "column_count_summary": dict(sorted(col_counter.items())),
        "issues": issues,
    }

    summary_json = data_dir / "run_manifest.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_json = out_dir / "run_manifest.json"
    manifest_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme_path = out_dir / "README.md"
    ledger_path = out_dir / "v5_00B_raw_manifest_ledger.md"
    write_readme(readme_path, root, raw_dir, data_dir, out_dir, summary)
    write_ledger(ledger_path, root, raw_dir, data_dir, out_dir, summary)

    output_hash_csv = out_dir / "04_output_hashes.csv"
    hash_rows = output_hashes(root, [
        manifest_csv,
        summary_json,
        manifest_copy_csv,
        col_summary_csv,
        duplicate_csv,
        manifest_json,
        readme_path,
        ledger_path,
    ])
    write_csv(output_hash_csv, hash_rows)

    print(f"status = {status}")
    print("project = kcte_rra_v5")
    print("step = V5-00B_raw_manifest")
    print("dataset = MCC5")
    print(f"root = {norm(root)}")
    print(f"raw_dir = {norm(raw_dir)}")
    print(f"n_jobs = {args.n_jobs}")
    print(f"n_csv = {n_csv}")
    print(f"n_readable_csv = {n_readable}")
    print(f"n_unreadable_csv = {n_unreadable}")
    print(f"n_unique_sha256 = {n_unique_sha}")
    print(f"n_duplicate_sha256 = {n_duplicate_sha}")
    print(f"n_expected_main_columns_ok = {n_col_ok}")
    print(f"column_count_summary = {dict(sorted(col_counter.items()))}")
    print(f"issues = {issues}")
    print(f"data_manifest = {norm(manifest_csv)}")
    print(f"output_dir = {norm(out_dir)}")
    print(f"manifest = {norm(manifest_json)}")
    print(f"ledger = {norm(ledger_path)}")
    print(f"output_hashes = {norm(output_hash_csv)}")


if __name__ == "__main__":
    main()
