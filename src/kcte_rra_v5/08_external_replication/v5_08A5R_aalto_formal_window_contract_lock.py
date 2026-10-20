#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Aalto"
STEP = "V5_08A5R_Aalto_formal_window_contract_lock"


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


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


def find_default_raw_dir(root: Path):
    skip = {"outputs", "data", "src", "ledger", ".venv", ".git", "__pycache__"}
    terms = ["aalto", "gear failure", "3012", "agfd"]
    candidates = []
    for p in root.iterdir():
        if not p.is_dir() or p.name.lower() in skip:
            continue
        lname = p.name.lower()
        score = sum(1 for t in terms if t in lname)
        if score <= 0:
            continue
        try:
            n_csv = sum(1 for _ in p.rglob("*.csv"))
        except Exception:
            n_csv = 0
        if n_csv > 0:
            candidates.append((score, n_csv, p))
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2] if candidates else None


def detect_delimiter(path: Path):
    try:
        text = path.read_bytes()[:8192].decode("utf-8", errors="ignore")
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t")
        return dialect.delimiter
    except Exception:
        return ","


def read_header(path: Path):
    sep = detect_delimiter(path)
    last = ""
    for enc in ["utf-8-sig", "utf-8", "latin1"]:
        try:
            df = pd.read_csv(path, sep=sep, encoding=enc, nrows=8)
            return df, sep, enc, ""
        except Exception as e:
            last = repr(e)
    return None, sep, "", last


def count_rows(path: Path, encoding_hint="utf-8-sig"):
    for enc in [encoding_hint, "utf-8-sig", "utf-8", "latin1"]:
        if not enc:
            continue
        try:
            with path.open("r", encoding=enc, errors="ignore") as f:
                return max(0, sum(1 for _ in f) - 1)
        except Exception:
            pass
    return 0


def norm_col(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def count_windows(n_rows, window_size, step_size):
    if n_rows < window_size:
        return 0
    return int((n_rows - window_size) // step_size + 1)


def inspect_file(path: Path, raw_dir: Path, main_sensors, window_size, step_size):
    head, sep, enc, err = read_header(path)
    rel = str(path.relative_to(raw_dir))
    row = {
        "relative_path": rel,
        "file_name": path.name,
        "readable": head is not None,
        "delimiter": sep,
        "encoding": enc,
        "read_error": err,
        "n_rows": 0,
        "n_windows": 0,
        "all_main_sensors_present": False,
    }
    for s in main_sensors:
        row[f"{s}_present"] = False

    if head is None:
        return row

    col_map = {norm_col(c): c for c in head.columns}
    present_all = True
    for s in main_sensors:
        real_col = s if s in head.columns else col_map.get(norm_col(s))
        ok = real_col is not None
        row[f"{s}_present"] = bool(ok)
        if not ok:
            present_all = False

    n_rows = count_rows(path, enc)
    row["n_rows"] = int(n_rows)
    row["n_windows"] = int(count_windows(n_rows, window_size, step_size))
    row["all_main_sensors_present"] = bool(present_all)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--raw_dir", default="")
    parser.add_argument("--n_jobs", type=int, default=14)
    parser.add_argument("--sampling_rate_hz", type=float, default=3012.0)
    parser.add_argument("--window_size", type=int, default=4096)
    parser.add_argument("--overlap_ratio", type=float, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else find_default_raw_dir(root)

    data_root = root / "data" / PROJECT / DATASET
    output_root = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"
    out_dir = ensure_dir(output_root / "results" / STEP)
    table_dir = ensure_dir(output_root / "tables" / STEP)
    log_dir = ensure_dir(output_root / "logs" / STEP)
    lock_dir = ensure_dir(data_root / "06_locks")
    ledger_dir = ensure_dir(root / "ledger" / PROJECT / DATASET / "phase2_steps")

    status = "PASS"
    issues = []
    fatal_issues = []

    sensor_contract_path = data_root / "05_feature_sets" / "main_sensor_contract.json"
    sensor_lock_path = lock_dir / "aalto_formal_sensor_contract_lock.json"

    if sensor_contract_path.exists():
        sensor_contract = read_json(sensor_contract_path)
    elif sensor_lock_path.exists():
        sensor_contract = read_json(sensor_lock_path)
        issues.append("main_sensor_contract_missing_used_formal_sensor_lock")
    else:
        sensor_contract = {}
        status = "FAIL"
        fatal_issues.append("Missing Aalto formal sensor contract. Run 08A4R first.")

    main_sensors = sensor_contract.get("main_sensors", [])
    if not isinstance(main_sensors, list):
        main_sensors = []
    main_sensors = [str(s) for s in main_sensors]

    if not main_sensors:
        status = "FAIL"
        fatal_issues.append("formal main_sensors is empty.")

    if raw_dir is None or not raw_dir.exists():
        status = "FAIL"
        fatal_issues.append("Aalto raw_dir not found. Provide --raw_dir.")
        csvs = []
    else:
        csvs = sorted(raw_dir.rglob("*.csv"))

    if not csvs:
        status = "FAIL"
        fatal_issues.append("No Aalto raw CSV files found.")

    step_size = int(round(args.window_size * (1.0 - args.overlap_ratio)))
    if step_size <= 0:
        status = "FAIL"
        fatal_issues.append("Invalid step_size. Check window_size and overlap_ratio.")

    rows = []
    if csvs and main_sensors:
        with ThreadPoolExecutor(max_workers=max(1, int(args.n_jobs))) as ex:
            futs = [
                ex.submit(inspect_file, p, raw_dir, main_sensors, int(args.window_size), int(step_size))
                for p in csvs
            ]
            for fut in as_completed(futs):
                rows.append(fut.result())

    file_df = pd.DataFrame(rows).sort_values("relative_path") if rows else pd.DataFrame()
    write_csv(out_dir / "01_formal_window_file_audit.csv", file_df)

    if not file_df.empty:
        n_raw_files = int(len(file_df))
        n_readable = int(file_df["readable"].sum())
        n_all_sensor_present = int(file_df["all_main_sensors_present"].sum())
        n_zero_windows = int((file_df["n_windows"] <= 0).sum())
        total_windows = int(file_df["n_windows"].sum())
        min_windows = int(file_df["n_windows"].min())
        median_windows = float(file_df["n_windows"].median())
        min_rows = int(file_df["n_rows"].min())
        median_rows = float(file_df["n_rows"].median())
    else:
        n_raw_files = n_readable = n_all_sensor_present = n_zero_windows = total_windows = min_windows = 0
        median_windows = min_rows = median_rows = 0

    if status == "PASS":
        if n_readable != n_raw_files:
            status = "FAIL"
            fatal_issues.append(f"Unreadable CSV files: {n_raw_files - n_readable}")
        if n_all_sensor_present != n_raw_files:
            status = "FAIL"
            fatal_issues.append(f"Formal sensors missing in {n_raw_files - n_all_sensor_present} files.")
        if n_zero_windows > 0:
            status = "FAIL"
            fatal_issues.append(f"Files with zero windows under contract: {n_zero_windows}")

    candidate_rows = []
    for ws in [1024, 2048, 4096, 8192, 16384]:
        for ov in [0.0, 0.5]:
            ss = int(round(ws * (1.0 - ov)))
            if ss <= 0:
                continue
            if not file_df.empty:
                counts = file_df["n_rows"].apply(lambda x: count_windows(int(x), ws, ss))
                candidate_rows.append({
                    "window_size": ws,
                    "step_size": ss,
                    "overlap_ratio": ov,
                    "window_duration_sec": ws / float(args.sampling_rate_hz),
                    "step_duration_sec": ss / float(args.sampling_rate_hz),
                    "total_windows": int(counts.sum()),
                    "min_windows_per_file": int(counts.min()),
                    "median_windows_per_file": float(counts.median()),
                    "n_zero_window_files": int((counts <= 0).sum()),
                    "role": "formal_locked" if (ws == args.window_size and ss == step_size) else "candidate_audit_only",
                })
    candidate_df = pd.DataFrame(candidate_rows)
    write_csv(table_dir / "01_window_candidate_audit.csv", candidate_df)

    summary = {
        "status": status,
        "main_status": "AALTO_FORMAL_WINDOW_CONTRACT_LOCK_READY" if status == "PASS" else "AALTO_FORMAL_WINDOW_CONTRACT_LOCK_FAILED",
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "raw_dir": norm(raw_dir) if raw_dir else "",
        "sensor_contract_path": norm(sensor_contract_path),
        "main_sensors": main_sensors,
        "sampling_rate_hz": float(args.sampling_rate_hz),
        "window_size": int(args.window_size),
        "step_size": int(step_size),
        "overlap_ratio": float(args.overlap_ratio),
        "window_duration_sec": float(args.window_size / args.sampling_rate_hz),
        "step_duration_sec": float(step_size / args.sampling_rate_hz),
        "window_policy": "Aalto dataset-native common-practice 50%-overlap window construction. Later window-random uses window-level random split as common-practice baseline; ordinary file-level uses the same windows but raw-file-isolated split.",
        "n_raw_files": n_raw_files,
        "n_readable_raw_files": n_readable,
        "n_files_all_formal_sensors_present": n_all_sensor_present,
        "min_rows_per_file": min_rows,
        "median_rows_per_file": median_rows,
        "total_windows_under_contract": total_windows,
        "min_windows_per_file": min_windows,
        "median_windows_per_file": median_windows,
        "n_zero_window_files": n_zero_windows,
        "window_contract_created": status == "PASS",
        "metadata_created": False,
        "split_created": False,
        "feature_extraction_done": False,
        "final_feature_set_created": False,
        "training_for_paper_result_done": False,
        "n_test_rows_used": 0,
        "issues": issues,
        "fatal_issues": fatal_issues,
    }

    lock_path = lock_dir / "aalto_formal_window_contract_lock.json"
    compat_path = lock_dir / "aalto_window_contract_lock.json"
    if lock_path.exists() and not args.overwrite:
        status = "FAIL"
        summary["status"] = status
        summary["main_status"] = "AALTO_FORMAL_WINDOW_CONTRACT_EXISTS_USE_OVERWRITE"
        summary["fatal_issues"] = fatal_issues + [f"Window contract already exists: {norm(lock_path)}"]
    else:
        write_json(lock_path, summary)
        write_json(compat_path, summary)

    write_json(out_dir / "02_aalto_formal_window_contract_lock.json", summary)
    write_json(out_dir / "run_manifest.json", {**summary, "args": vars(args), "output_dir": norm(out_dir), "table_dir": norm(table_dir)})
    write_csv(table_dir / "02_formal_window_contract_summary.csv", pd.DataFrame([summary]))

    readme = f"""# {STEP}

## 做什么
锁定 Aalto 正式 window construction contract。只锁窗口构造，不建 metadata/split/window_index，不提特征，不训练。

## 输入
- raw_dir = `{norm(raw_dir) if raw_dir else ""}`
- sensor contract = `{norm(sensor_contract_path)}`

## 输出
- `{norm(lock_path)}`
- `{norm(compat_path)}`
- `01_formal_window_file_audit.csv`
- `01_window_candidate_audit.csv`

## 结果
- status = `{summary["status"]}`
- main_status = `{summary["main_status"]}`
- main_sensors = `{main_sensors}`
- window_size = `{args.window_size}`
- step_size = `{step_size}`
- overlap_ratio = `{args.overlap_ratio}`
- total_windows_under_contract = `{total_windows}`
- n_test_rows_used = `0`

## 边界
window-random 后续按 window-level random split 作为常见宽松对照；ordinary file-level 后续必须 raw-file isolated。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 状态

```text
status = {summary["status"]}
main_status = {summary["main_status"]}
issues = {summary["issues"]}
fatal_issues = {summary["fatal_issues"]}
```

## 这一步做什么

锁定 Aalto window construction contract。该合同只规定 raw CSV 如何切成窗口，不规定 split。

## 关键结果

```text
main_sensors = {main_sensors}
sampling_rate_hz = {args.sampling_rate_hz}
window_size = {args.window_size}
step_size = {step_size}
overlap_ratio = {args.overlap_ratio}
window_duration_sec = {args.window_size / args.sampling_rate_hz:.6f}
step_duration_sec = {step_size / args.sampling_rate_hz:.6f}
n_raw_files = {n_raw_files}
n_readable_raw_files = {n_readable}
n_files_all_formal_sensors_present = {n_all_sensor_present}
total_windows_under_contract = {total_windows}
min_windows_per_file = {min_windows}
median_windows_per_file = {median_windows}
window_contract_created = {status == "PASS"}
metadata_created = False
split_created = False
feature_extraction_done = False
n_test_rows_used = 0
```

## 协议边界

后续 `window-random` 和 `ordinary file-level` 的区别是 split protocol，不是窗口提取本身。
"""
    ledger_path = ledger_dir / "43_V5_08A5R_Aalto_formal_window_contract_lock.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    print(f"status={summary['status']}")
    print(f"main_status={summary['main_status']}")
    print(f"main_sensors={main_sensors}")
    print(f"sampling_rate_hz={args.sampling_rate_hz}")
    print(f"window_size={args.window_size}")
    print(f"step_size={step_size}")
    print(f"overlap_ratio={args.overlap_ratio}")
    print(f"window_duration_sec={args.window_size / args.sampling_rate_hz:.6f}")
    print(f"step_duration_sec={step_size / args.sampling_rate_hz:.6f}")
    print(f"n_raw_files={n_raw_files}")
    print(f"n_readable_raw_files={n_readable}")
    print(f"n_files_all_formal_sensors_present={n_all_sensor_present}")
    print(f"total_windows_under_contract={total_windows}")
    print(f"min_windows_per_file={min_windows}")
    print(f"median_windows_per_file={median_windows}")
    print(f"n_zero_window_files={n_zero_windows}")
    print(f"window_contract_created={summary['window_contract_created']}")
    print("metadata_created=False")
    print("split_created=False")
    print("feature_extraction_done=False")
    print("final_feature_set_created=False")
    print("training_for_paper_result_done=False")
    print("n_test_rows_used=0")
    print(f"lock_path={norm(lock_path)}")
    print(f"compatibility_lock_path={norm(compat_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"ledger_file={norm(ledger_path)}")

    if summary["status"] == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
