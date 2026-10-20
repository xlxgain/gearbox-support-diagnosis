#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd


STEP = "V5_08A0_Aalto_dataset_reading_note_and_raw_inventory"
PROJECT = "kcte_rra_v5"
DATASET = "Aalto"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def norm(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def sha256_file(path: Path, block=1024 * 1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe_write_json(obj, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_to_csv(rows, path: Path):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def find_default_raw_dir(root: Path):
    candidates = []
    name_terms = ["aalto", "gear failure", "3012", "agfd", "gear_fault", "gear fault"]
    skip_terms = {"outputs", "data", "src", "ledger", ".venv", "__pycache__", ".git"}

    for p in root.iterdir():
        if not p.is_dir():
            continue
        if p.name.lower() in skip_terms:
            continue
        lname = p.name.lower()
        score = sum(1 for t in name_terms if t in lname)
        if score <= 0:
            continue
        try:
            n_csv = sum(1 for _ in p.rglob("*.csv"))
        except Exception:
            n_csv = 0
        if n_csv > 0:
            candidates.append((score, n_csv, p))

    if not candidates:
        for p in root.rglob("*"):
            if not p.is_dir():
                continue
            rel = str(p.relative_to(root)).lower()
            if any(x in rel.split(os.sep) for x in skip_terms):
                continue
            if any(t in rel for t in name_terms):
                try:
                    n_csv = sum(1 for _ in p.rglob("*.csv"))
                except Exception:
                    n_csv = 0
                if n_csv > 0:
                    candidates.append((sum(1 for t in name_terms if t in rel), n_csv, p))

    if not candidates:
        return None, []
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2], [{"path": str(c[2]), "score": c[0], "n_csv": c[1]} for c in candidates[:10]]


def detect_delimiter(path: Path):
    try:
        sample = path.read_bytes()[:4096]
        text = sample.decode("utf-8", errors="ignore")
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t")
        return dialect.delimiter
    except Exception:
        return ","


def read_sample(path: Path, nrows=256):
    sep = detect_delimiter(path)
    encodings = ["utf-8-sig", "utf-8", "latin1"]
    last = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, nrows=nrows, sep=sep, encoding=enc)
            return df, sep, enc, None
        except Exception as e:
            last = repr(e)
    return None, sep, None, last


def infer_path_fields(path: Path, raw_dir: Path):
    rel = path.relative_to(raw_dir)
    parts = list(rel.parts)
    joined = "/".join(parts).lower()
    fname = path.stem

    speed = None
    load = None
    for token in parts + [fname]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*rpm", token, flags=re.I)
        if m:
            speed = f"{m.group(1)}rpm"
            break
    for token in parts + [fname]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*nm", token, flags=re.I)
        if m:
            load = f"{m.group(1)}Nm"
            break

    label_binary = "unknown"
    if re.search(r"(^|/|\\)healthy($|/|\\)|healthy", joined):
        label_binary = "healthy"
    elif re.search(r"(^|/|\\)faulty($|/|\\)|faulty", joined):
        label_binary = "faulty"

    installation = "unknown"
    for token in parts:
        m = re.search(r"inst(?:allation)?[\s_\-]*(\d+)", token, flags=re.I)
        if m:
            installation = f"Inst_{m.group(1)}"
            break

    label_detail = "unknown"
    severity = "unknown"
    gear_pair = "unknown"

    if label_binary == "healthy":
        label_detail = "healthy"
        severity = "healthy"
    else:
        base = fname
        base_norm = norm(base)
        gp = re.search(r"(?:^|_)(gp\d+)(?:_|$)", base_norm)
        if gp:
            gear_pair = gp.group(1).upper()
        sev = re.search(r"(mild|severe|medium|moderate|light|heavy|low|high)", base_norm)
        if sev:
            severity = sev.group(1)
        tmp = re.sub(r"(?:^|_)(gp\d+)(?:_|$)", "_", base_norm)
        tmp = re.sub(r"(mild|severe|medium|moderate|light|heavy|low|high)", "", tmp)
        tmp = re.sub(r"_+", "_", tmp).strip("_")
        label_detail = tmp if tmp else "faulty_unknown"

    condition_id = "__".join([x for x in [speed, load] if x]) or "unknown_condition"
    concept_binary = f"{label_binary}__{condition_id}"
    concept_detail = f"{label_detail}__{condition_id}"

    return {
        "relative_path": str(rel),
        "file_name": path.name,
        "stem": fname,
        "label_binary_parse": label_binary,
        "label_detail_parse": label_detail,
        "severity_parse": severity,
        "gear_pair_parse": gear_pair,
        "installation_parse": installation,
        "speed_parse": speed or "unknown",
        "load_parse": load or "unknown",
        "condition_id_parse": condition_id,
        "concept_binary_parse": concept_binary,
        "concept_detail_parse": concept_detail,
        "folder_depth": len(parts),
    }


def classify_column(name, series):
    n = norm(name)
    numeric = pd.api.types.is_numeric_dtype(series)
    role = "unknown"
    if any(k in n for k in ["time", "timestamp", "index", "sample"]):
        role = "time_or_index"
    elif any(k in n for k in ["acc", "vib", "vibration", "accelerometer", "acceleration"]):
        role = "candidate_vibration_accelerometer"
    elif any(k in n for k in ["torque", "load"]):
        role = "candidate_torque_load"
    elif any(k in n for k in ["rpm", "speed", "rot", "encoder", "angle", "shaft"]):
        role = "candidate_speed_encoder"
    elif numeric:
        role = "candidate_numeric_signal"
    else:
        role = "non_numeric_or_metadata_like"
    return role, bool(numeric)


def inspect_csv(path: Path, raw_dir: Path, sample_rows=256, hash_files=False):
    item = infer_path_fields(path, raw_dir)
    item["path"] = str(path)
    item["size_bytes"] = path.stat().st_size if path.exists() else None
    item["readable"] = False
    item["n_columns"] = 0
    item["delimiter"] = None
    item["encoding"] = None
    item["read_error"] = ""
    item["sha256"] = ""

    if hash_files:
        try:
            item["sha256"] = sha256_file(path)
        except Exception as e:
            item["sha256"] = f"HASH_ERROR:{e}"

    df, sep, enc, err = read_sample(path, nrows=sample_rows)
    item["delimiter"] = sep
    item["encoding"] = enc or ""
    if df is None:
        item["read_error"] = err or "unknown_read_error"
        return item, []

    item["readable"] = True
    item["n_columns"] = int(df.shape[1])
    item["sample_n_rows"] = int(df.shape[0])

    col_rows = []
    for c in df.columns:
        role, is_num = classify_column(c, df[c])
        col_rows.append({
            "relative_path": item["relative_path"],
            "file_name": item["file_name"],
            "column_name": str(c),
            "column_norm": norm(c),
            "inferred_role": role,
            "is_numeric_sample": is_num,
            "sample_non_na": int(df[c].notna().sum()),
        })

    return item, col_rows


def summarize_counter(counter):
    return [{"value": k, "count": v} for k, v in counter.most_common()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw_dir", default="")
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--sample_rows", type=int, default=256)
    ap.add_argument("--hash_files", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    if args.raw_dir:
        raw_dir = Path(args.raw_dir).resolve()
        search_candidates = [{"path": str(raw_dir), "score": "manual", "n_csv": None}]
    else:
        raw_dir, search_candidates = find_default_raw_dir(root)

    out_base = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"
    out_dir = ensure_dir(out_base / "results" / STEP)
    table_dir = ensure_dir(out_base / "tables" / STEP)
    log_dir = ensure_dir(out_base / "logs" / STEP)
    ledger_dir = ensure_dir(root / "ledger" / PROJECT / DATASET / "phase2_steps")

    status = "PASS"
    issues = []
    fatal_issues = []

    if raw_dir is None or not raw_dir.exists():
        status = "FAIL"
        fatal_issues.append("Aalto raw_dir not found. Provide --raw_dir.")
        csv_files = []
    else:
        csv_files = sorted(raw_dir.rglob("*.csv"))

    if len(csv_files) == 0:
        status = "FAIL"
        fatal_issues.append("No CSV files found under Aalto raw_dir.")

    file_rows = []
    col_rows = []
    if csv_files:
        workers = max(1, int(args.n_jobs))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(inspect_csv, p, raw_dir, args.sample_rows, args.hash_files)
                for p in csv_files
            ]
            for fut in as_completed(futs):
                row, cols = fut.result()
                file_rows.append(row)
                col_rows.extend(cols)

    file_rows = sorted(file_rows, key=lambda x: x.get("relative_path", ""))
    raw_df = safe_to_csv(file_rows, out_dir / "01_raw_file_inventory.csv")
    col_df = safe_to_csv(col_rows, out_dir / "02_column_inventory_by_file.csv")

    readable = raw_df[raw_df["readable"] == True] if not raw_df.empty else raw_df
    n_readable = int(len(readable))
    n_files = int(len(raw_df))

    label_bin = Counter(readable["label_binary_parse"]) if n_readable else Counter()
    label_detail = Counter(readable["label_detail_parse"]) if n_readable else Counter()
    severity = Counter(readable["severity_parse"]) if n_readable else Counter()
    speed = Counter(readable["speed_parse"]) if n_readable else Counter()
    load = Counter(readable["load_parse"]) if n_readable else Counter()
    condition = Counter(readable["condition_id_parse"]) if n_readable else Counter()
    concept_bin = Counter(readable["concept_binary_parse"]) if n_readable else Counter()
    concept_detail = Counter(readable["concept_detail_parse"]) if n_readable else Counter()

    summary_rows = [
        {"metric": "n_csv_files", "value": n_files},
        {"metric": "n_readable_csv", "value": n_readable},
        {"metric": "n_unreadable_csv", "value": n_files - n_readable},
        {"metric": "n_label_binary_parse", "value": len([k for k in label_bin if k != "unknown"])},
        {"metric": "n_label_detail_parse", "value": len([k for k in label_detail if k != "unknown"])},
        {"metric": "n_severity_parse", "value": len([k for k in severity if k != "unknown"])},
        {"metric": "n_speed_parse", "value": len([k for k in speed if k != "unknown"])},
        {"metric": "n_load_parse", "value": len([k for k in load if k != "unknown"])},
        {"metric": "n_condition_parse", "value": len([k for k in condition if k != "unknown_condition"])},
        {"metric": "n_concept_binary_parse", "value": len([k for k in concept_bin if "unknown" not in k])},
        {"metric": "n_concept_detail_parse", "value": len([k for k in concept_detail if "unknown" not in k])},
    ]
    summary_df = safe_to_csv(summary_rows, table_dir / "01_aalto_raw_inventory_summary.csv")

    dist_rows = []
    for name, counter in [
        ("label_binary_parse", label_bin),
        ("label_detail_parse", label_detail),
        ("severity_parse", severity),
        ("speed_parse", speed),
        ("load_parse", load),
        ("condition_id_parse", condition),
        ("concept_binary_parse", concept_bin),
        ("concept_detail_parse", concept_detail),
    ]:
        for k, v in counter.most_common():
            dist_rows.append({"field": name, "value": k, "count": int(v)})
    safe_to_csv(dist_rows, table_dir / "02_aalto_parsed_field_distributions.csv")

    if not col_df.empty:
        column_summary = (
            col_df.groupby(["column_norm", "column_name", "inferred_role"], dropna=False)
            .agg(
                n_files=("relative_path", "nunique"),
                numeric_file_count=("is_numeric_sample", "sum"),
                sample_non_na_mean=("sample_non_na", "mean"),
            )
            .reset_index()
            .sort_values(["n_files", "numeric_file_count", "column_norm"], ascending=[False, False, True])
        )
    else:
        column_summary = pd.DataFrame()
    column_summary.to_csv(table_dir / "03_aalto_column_summary.csv", index=False, encoding="utf-8-sig")

    sensor_candidates = pd.DataFrame()
    if not column_summary.empty:
        sensor_candidates = column_summary[
            column_summary["inferred_role"].isin([
                "candidate_vibration_accelerometer",
                "candidate_torque_load",
                "candidate_speed_encoder",
                "candidate_numeric_signal",
            ])
        ].copy()
        sensor_candidates.to_csv(table_dir / "04_aalto_candidate_signal_columns.csv", index=False, encoding="utf-8-sig")
    else:
        safe_to_csv([], table_dir / "04_aalto_candidate_signal_columns.csv")

    framework_note = f"""# {STEP}

Created at: {now()}

## Purpose

Restart Aalto external replication from a clean inventory-only step.

This step only reads Aalto raw CSV headers / small samples and records the folder, label, condition, and candidate signal-column structure. It does **not** create a formal metadata lock, sensor lock, window contract, feature table, split, or model result.

## Framework rule

The framework must be consistent across datasets:

- raw-locked data chain
- file-level diagnosis unit
- protocol ladder
- common-practice window-random baseline
- strictly isolated ordinary file-level evaluation
- small-sample random
- AF2 / coverage-aware same-budget control
- BSM / density / support-risk audit
- train / val / test anti-leakage

Dataset-native parts should be optimized per dataset:

- sensor whitelist
- window length / step
- feature dimension
- feature details
- sampling-rate adaptation
- label / condition definition

## Current step boundary

- no data moved
- no training run
- no feature extraction
- no sensor selection
- no window contract lock
- no split creation
- no test usage

## Next intended steps

1. 08A1 sensor-column audit from this inventory
2. 08A2 train/val-only sensor whitelist lock
3. 08A3 window contract lock
4. 08B metadata / split / window index
5. 08C dataset-native feature extraction
"""

    (out_dir / "03_framework_boundary_and_dataset_reading_note.md").write_text(framework_note, encoding="utf-8")

    decision = {
        "status": status,
        "main_status": "AALTO_RESTART_RAW_INVENTORY_READY" if status == "PASS" else "AALTO_RESTART_RAW_INVENTORY_FAILED",
        "created_at": now(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "raw_dir": str(raw_dir) if raw_dir else "",
        "n_csv_files": n_files,
        "n_readable_csv": n_readable,
        "n_label_binary_parse": int(summary_df.loc[summary_df["metric"] == "n_label_binary_parse", "value"].iloc[0]) if not summary_df.empty else 0,
        "n_label_detail_parse": int(summary_df.loc[summary_df["metric"] == "n_label_detail_parse", "value"].iloc[0]) if not summary_df.empty else 0,
        "n_condition_parse": int(summary_df.loc[summary_df["metric"] == "n_condition_parse", "value"].iloc[0]) if not summary_df.empty else 0,
        "n_concept_detail_parse": int(summary_df.loc[summary_df["metric"] == "n_concept_detail_parse", "value"].iloc[0]) if not summary_df.empty else 0,
        "n_candidate_signal_columns": int(len(sensor_candidates)) if sensor_candidates is not None else 0,
        "inventory_only": True,
        "sensor_lock_created": False,
        "window_contract_created": False,
        "feature_extraction_done": False,
        "split_created": False,
        "training_run": False,
        "data_moved": False,
        "n_test_rows_used": 0,
        "issues": issues,
        "fatal_issues": fatal_issues,
    }
    safe_write_json(decision, out_dir / "04_aalto_restart_raw_inventory_decision.json")

    input_hashes = []
    if raw_dir:
        input_hashes.append({"path": str(raw_dir), "kind": "raw_dir", "exists": raw_dir.exists(), "sha256": ""})
    safe_to_csv(input_hashes, log_dir / "01_input_sources.csv")

    manifest = {
        **decision,
        "args": vars(args),
        "search_candidates": search_candidates,
        "output_dir": str(out_dir),
        "table_dir": str(table_dir),
        "log_dir": str(log_dir),
    }
    safe_write_json(manifest, out_dir / "run_manifest.json")

    readme = f"""# {STEP}

## 做什么
Aalto 外部复现重新开始后的 raw inventory / 数据集解读入口。只做读取审计，不做训练、不提特征、不建 split、不锁传感器。

## 输入
- raw_dir = `{str(raw_dir) if raw_dir else ""}`

## 输出
- `01_raw_file_inventory.csv`
- `02_column_inventory_by_file.csv`
- `01_aalto_raw_inventory_summary.csv`
- `02_aalto_parsed_field_distributions.csv`
- `03_aalto_column_summary.csv`
- `04_aalto_candidate_signal_columns.csv`
- `03_framework_boundary_and_dataset_reading_note.md`
- `04_aalto_restart_raw_inventory_decision.json`
- `run_manifest.json`

## 结果
- status = `{status}`
- main_status = `{decision["main_status"]}`
- n_csv_files = `{n_files}`
- n_readable_csv = `{n_readable}`
- n_test_rows_used = `0`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 1. 步骤状态

```text
status = {status}
main_status = {decision["main_status"]}
issues = {issues}
fatal_issues = {fatal_issues}
```

## 2. 所属模块

```text
08_external_replication / Aalto / restart inventory
```

## 3. 这一步做什么

重新开始 Aalto 外部复现，只做 raw folder inventory、CSV 可读性、路径解析、列名审计和候选信号列统计。

## 4. 允许输入

- Aalto raw CSV folder
- 不读取 MCC5 中间特征
- 不读取旧 Aalto 生成链路

## 5. 输出位置

```text
{out_dir}
{table_dir}
{log_dir}
```

## 6. 关键结果 / 结论

```text
n_csv_files = {n_files}
n_readable_csv = {n_readable}
n_label_binary_parse = {decision["n_label_binary_parse"]}
n_label_detail_parse = {decision["n_label_detail_parse"]}
n_condition_parse = {decision["n_condition_parse"]}
n_concept_detail_parse = {decision["n_concept_detail_parse"]}
n_candidate_signal_columns = {decision["n_candidate_signal_columns"]}
n_test_rows_used = 0
```

## 7. 注意事项

- 这是 inventory-only，不是正式 metadata/split/window/feature lock。
- 后续必须先做 sensor whitelist 和 window contract，再做特征。
- window-random 要作为 common-practice baseline；ordinary file-level 必须严格文件隔离。
"""
    ledger_path = ledger_dir / "34_V5_08A0_Aalto_restart_raw_inventory.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    print(f"status={status}")
    print(f"main_status={decision['main_status']}")
    print(f"raw_dir={str(raw_dir) if raw_dir else ''}")
    print(f"n_csv_files={n_files}")
    print(f"n_readable_csv={n_readable}")
    print(f"n_label_binary_parse={decision['n_label_binary_parse']}")
    print(f"n_label_detail_parse={decision['n_label_detail_parse']}")
    print(f"n_condition_parse={decision['n_condition_parse']}")
    print(f"n_concept_detail_parse={decision['n_concept_detail_parse']}")
    print(f"n_candidate_signal_columns={decision['n_candidate_signal_columns']}")
    print("inventory_only=True")
    print("sensor_lock_created=False")
    print("window_contract_created=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("training_run=False")
    print("n_test_rows_used=0")
    print(f"output_dir={out_dir}")
    print(f"ledger_file={ledger_path}")

    if status != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
