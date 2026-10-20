#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Aalto"
STEP = "V5_08B_Aalto_formal_metadata_split_window_index"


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


def sha256_file(path, max_size=512 * 1024 * 1024):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def output_hash_rows(files):
    rows = []
    for p in files:
        p = Path(p)
        rows.append({
            "path": norm(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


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


def stable_seed(*parts):
    text = "||".join(map(str, parts))
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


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


def parse_speed_load(path: Path, raw_dir: Path):
    parts = list(path.relative_to(raw_dir).parts)
    speed = "unknown"
    load = "unknown"

    for token in parts + [path.stem]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*rpm", token, flags=re.I)
        if m:
            speed = f"{m.group(1)}rpm"
            break

    for token in parts + [path.stem]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*nm", token, flags=re.I)
        if m:
            load = f"{m.group(1)}Nm"
            break

    condition_id = f"{speed}|{load}" if speed != "unknown" and load != "unknown" else "unknown_condition"
    return speed, load, condition_id


def parse_installation(path: Path, raw_dir: Path):
    for token in path.relative_to(raw_dir).parts:
        m = re.search(r"inst(?:allation)?[\s_\-]*(\d+)", token, flags=re.I)
        if m:
            return f"Inst_{m.group(1)}"
    return "healthy_or_unknown_installation"


def parse_label(path: Path, raw_dir: Path):
    rel = str(path.relative_to(raw_dir)).replace("\\", "/")
    rel_l = f"/{rel.lower()}/"
    stem_n = norm_name(path.stem)
    tokens = [t for t in stem_n.split("_") if t]

    gp = next((t.upper() for t in tokens if re.fullmatch(r"gp\d+", t)), "unknown")

    if "/healthy/" in rel_l or "healthy" in stem_n:
        return {
            "label_binary": "healthy",
            "label_detail": "healthy",
            "fault_mode": "healthy",
            "severity": "healthy",
            "gear_pair": gp,
            "parse_rule": "healthy_folder_or_filename",
        }

    severity_set = {"mild", "severe", "medium", "moderate", "light", "heavy", "low", "high"}
    severity = next((t for t in tokens if t in severity_set), "unknown")

    mode_tokens = []
    for t in tokens:
        if t in severity_set:
            continue
        if re.fullmatch(r"gp\d+", t):
            continue
        mode_tokens.append(t)

    fault_mode = "_".join(mode_tokens).strip("_") if mode_tokens else "faulty_unknown"
    label_detail = f"{fault_mode}_{severity}" if severity != "unknown" else fault_mode

    return {
        "label_binary": "faulty",
        "label_detail": label_detail,
        "fault_mode": fault_mode,
        "severity": severity,
        "gear_pair": gp,
        "parse_rule": "fault_mode_plus_severity_from_filename",
    }


def build_raw_manifest_metadata(raw_dir: Path, main_sensors):
    rows = []
    csvs = sorted(raw_dir.rglob("*.csv"))
    for file_id, p in enumerate(csvs):
        head, sep, enc, err = read_header(p)
        readable = head is not None
        col_map = {norm_name(c): c for c in head.columns} if readable else {}
        sensor_present = {}
        for s in main_sensors:
            sensor_present[f"{s}_present"] = bool(readable and (s in head.columns or norm_name(s) in col_map))

        speed, load, condition_id = parse_speed_load(p, raw_dir)
        label = parse_label(p, raw_dir)
        installation = parse_installation(p, raw_dir)

        rows.append({
            "file_id": int(file_id),
            "file_key": p.stem,
            "file_name": p.name,
            "relative_path": str(p.relative_to(raw_dir)),
            "source_absolute_path": norm(p),
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
            "csv_readable": bool(readable),
            "csv_n_columns": int(head.shape[1]) if readable else 0,
            "delimiter": sep,
            "encoding": enc,
            "read_error": err,
            "n_rows": int(count_rows(p, enc)) if readable else 0,
            "label_binary": label["label_binary"],
            "label_detail": label["label_detail"],
            "fault_mode": label["fault_mode"],
            "severity": label["severity"],
            "gear_pair": label["gear_pair"],
            "installation": installation,
            "speed_condition": speed,
            "load_condition": load,
            "condition_id": condition_id,
            "label_speed": f"{label['label_detail']}|{speed}",
            "label_load": f"{label['label_detail']}|{load}",
            "label_speed_load": f"{label['label_detail']}|{speed}|{load}",
            "label_condition": f"{label['label_detail']}|{condition_id}",
            "concept_binary": f"{label['label_binary']}|{condition_id}",
            "concept_detail": f"{label['label_detail']}|{condition_id}",
            "parse_rule": label["parse_rule"],
            **sensor_present,
        })
    return pd.DataFrame(rows)


def assign_file_split(meta: pd.DataFrame):
    rows = []
    readable = meta[meta["csv_readable"] == True].copy()
    for concept, g in readable.groupby("concept_detail", sort=True):
        idx = list(g.index)
        idx = sorted(idx, key=lambda i: stable_seed(meta.loc[i, "relative_path"], concept))
        n = len(idx)

        if n >= 4:
            test_idx = [idx[0]]
            val_idx = [idx[1]]
            train_idx = idx[2:]
        elif n == 3:
            test_idx = [idx[0]]
            val_idx = [idx[1]]
            train_idx = [idx[2]]
        elif n == 2:
            test_idx = []
            val_idx = [idx[0]]
            train_idx = [idx[1]]
        else:
            test_idx = []
            val_idx = []
            train_idx = idx

        for i in train_idx:
            rows.append({"file_id": int(meta.loc[i, "file_id"]), "fixed_split": "train_pool", "split_reason": f"concept_{concept}_train_pool"})
        for i in val_idx:
            rows.append({"file_id": int(meta.loc[i, "file_id"]), "fixed_split": "val", "split_reason": f"concept_{concept}_val"})
        for i in test_idx:
            rows.append({"file_id": int(meta.loc[i, "file_id"]), "fixed_split": "test", "split_reason": f"concept_{concept}_test"})

    split = pd.DataFrame(rows)
    out = meta[["file_id", "file_key", "file_name", "relative_path", "concept_detail", "label_detail", "condition_id"]].merge(split, on="file_id", how="left")
    out["fixed_split"] = out["fixed_split"].fillna("unused_unreadable")
    out["split_reason"] = out["split_reason"].fillna("unreadable_or_unassigned")
    return out


def build_window_index(meta_split: pd.DataFrame, window_size, step_size, sampling_rate_hz, main_sensors):
    rows = []
    global_id = 0
    for _, r in meta_split.iterrows():
        if not bool(r["csv_readable"]):
            continue
        n_rows = int(r["n_rows"])
        if n_rows < window_size:
            n_windows = 0
        else:
            n_windows = int((n_rows - window_size) // step_size + 1)

        for w in range(n_windows):
            start = int(w * step_size)
            end = int(start + window_size)
            rows.append({
                "window_uid": f"{int(r['file_id']):04d}_{w:04d}",
                "file_id": int(r["file_id"]),
                "file_key": r["file_key"],
                "file_name": r["file_name"],
                "relative_path": r["relative_path"],
                "source_absolute_path": r["source_absolute_path"],
                "window_id_in_file": int(w),
                "window_id_global": int(global_id),
                "window_start": start,
                "window_end": end,
                "window_size": int(window_size),
                "step_size": int(step_size),
                "sampling_rate_hz": float(sampling_rate_hz),
                "fixed_split": r["fixed_split"],
                "label_binary": r["label_binary"],
                "label_detail": r["label_detail"],
                "fault_mode": r["fault_mode"],
                "severity": r["severity"],
                "gear_pair": r["gear_pair"],
                "installation": r["installation"],
                "speed_condition": r["speed_condition"],
                "load_condition": r["load_condition"],
                "condition_id": r["condition_id"],
                "label_speed": r["label_speed"],
                "label_load": r["label_load"],
                "label_speed_load": r["label_speed_load"],
                "label_condition": r["label_condition"],
                "concept_binary": r["concept_binary"],
                "concept_detail": r["concept_detail"],
                "main_sensor_group": "aalto_acc_top3_trainval_only",
                "main_sensors": ",".join(main_sensors),
                "n_main_sensors": len(main_sensors),
            })
            global_id += 1
    return pd.DataFrame(rows)


def window_random_assignment(window_index: pd.DataFrame):
    # Common-practice baseline: windows are randomly split without raw-file isolation.
    # This is intentionally unsafe as a baseline, and must not be used as the file-level claim.
    rows = []
    if window_index.empty:
        return pd.DataFrame(rows)

    for label, g in window_index.groupby("label_detail", sort=True):
        idx = list(g.index)
        idx = sorted(idx, key=lambda i: stable_seed(window_index.loc[i, "window_uid"], label, "window_random"))
        n = len(idx)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]
        for i in train_idx:
            rows.append({"window_uid": window_index.loc[i, "window_uid"], "window_random_split": "train"})
        for i in val_idx:
            rows.append({"window_uid": window_index.loc[i, "window_uid"], "window_random_split": "val"})
        for i in test_idx:
            rows.append({"window_uid": window_index.loc[i, "window_uid"], "window_random_split": "test"})

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--raw_dir", default="")
    parser.add_argument("--n_jobs", type=int, default=14)  # accepted for consistent commands, not used
    parser.add_argument("--create_window_random_baseline_index", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else find_default_raw_dir(root)

    data_root = root / "data" / PROJECT / DATASET
    out_root = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"
    out_dir = ensure_dir(out_root / "results" / STEP)
    table_dir = ensure_dir(out_root / "tables" / STEP)
    log_dir = ensure_dir(out_root / "logs" / STEP)
    ledger_dir = ensure_dir(root / "ledger" / PROJECT / DATASET / "phase2_steps")

    raw_manifest_dir = ensure_dir(data_root / "00_raw_manifest")
    metadata_dir = ensure_dir(data_root / "01_metadata")
    split_dir = ensure_dir(data_root / "02_splits")
    window_dir = ensure_dir(data_root / "03_window_index")
    lock_dir = ensure_dir(data_root / "06_locks")

    status = "PASS"
    issues = []
    fatal_issues = []

    sensor_lock_path = lock_dir / "aalto_formal_sensor_contract_lock.json"
    window_lock_path = lock_dir / "aalto_formal_window_contract_lock.json"

    if not sensor_lock_path.exists():
        status = "FAIL"
        fatal_issues.append("Missing formal sensor lock. Run 08A4R.")
        sensor_lock = {}
    else:
        sensor_lock = read_json(sensor_lock_path)

    if not window_lock_path.exists():
        status = "FAIL"
        fatal_issues.append("Missing formal window contract lock. Run 08A5R.")
        window_lock = {}
    else:
        window_lock = read_json(window_lock_path)

    main_sensors = sensor_lock.get("main_sensors", [])
    if not isinstance(main_sensors, list):
        main_sensors = []
    main_sensors = [str(s) for s in main_sensors]

    window_size = int(window_lock.get("window_size", 0))
    step_size = int(window_lock.get("step_size", 0))
    sampling_rate_hz = float(window_lock.get("sampling_rate_hz", 3012.0))

    if not main_sensors:
        status = "FAIL"
        fatal_issues.append("main_sensors empty in formal sensor lock.")
    if window_size <= 0 or step_size <= 0:
        status = "FAIL"
        fatal_issues.append("invalid window_size / step_size in formal window lock.")

    if raw_dir is None or not raw_dir.exists():
        status = "FAIL"
        fatal_issues.append("Aalto raw_dir not found. Provide --raw_dir.")

    if status == "FAIL":
        meta = pd.DataFrame()
        split = pd.DataFrame()
        wi = pd.DataFrame()
    else:
        meta = build_raw_manifest_metadata(raw_dir, main_sensors)
        required_sensor_flags = [f"{s}_present" for s in main_sensors]
        n_missing_sensor_files = int((~meta[required_sensor_flags].all(axis=1)).sum()) if required_sensor_flags else len(meta)

        if int(meta["csv_readable"].sum()) != len(meta):
            status = "FAIL"
            fatal_issues.append(f"Unreadable CSV files: {len(meta) - int(meta['csv_readable'].sum())}")
        if n_missing_sensor_files != 0:
            status = "FAIL"
            fatal_issues.append(f"formal sensors missing in files: {n_missing_sensor_files}")
        if int((meta["label_detail"] == "unknown").sum()) != 0:
            status = "FAIL"
            fatal_issues.append("unknown label_detail found.")
        if int((meta["condition_id"] == "unknown_condition").sum()) != 0:
            status = "FAIL"
            fatal_issues.append("unknown condition_id found.")

        split = assign_file_split(meta)
        meta_split = meta.merge(split[["file_id", "fixed_split", "split_reason"]], on="file_id", how="left")
        wi = build_window_index(meta_split, window_size, step_size, sampling_rate_hz, main_sensors)

    raw_manifest_path = raw_manifest_dir / "raw_manifest.csv"
    metadata_path = metadata_dir / "metadata.csv"
    split_path = split_dir / "fixed_split_assignments.csv"
    window_index_path = window_dir / "window_index.csv"

    if any(p.exists() for p in [raw_manifest_path, metadata_path, split_path, window_index_path]) and not args.overwrite:
        status = "FAIL"
        fatal_issues.append("Formal Aalto metadata/split/window files already exist. Use --overwrite.")

    if status != "FAIL":
        write_csv(raw_manifest_path, meta)
        write_csv(metadata_path, meta)
        write_csv(split_path, split)
        write_csv(window_index_path, wi)

    # Optional window-random baseline assignment table.
    wr_path = split_dir / "window_random_split_assignments.csv"
    wr = pd.DataFrame()
    if args.create_window_random_baseline_index and status != "FAIL":
        wr = window_random_assignment(wi)
        write_csv(wr_path, wr)

    # Output copies for easy review.
    write_csv(out_dir / "01_raw_manifest.csv", meta)
    write_csv(out_dir / "02_metadata.csv", meta)
    write_csv(out_dir / "03_fixed_split_assignments.csv", split)
    write_csv(out_dir / "04_window_index_head.csv", wi.head(5000) if not wi.empty else wi)
    if args.create_window_random_baseline_index:
        write_csv(out_dir / "05_window_random_split_assignments_head.csv", wr.head(5000) if not wr.empty else wr)

    n_files = int(len(meta))
    n_readable = int(meta["csv_readable"].sum()) if not meta.empty else 0
    n_labels_detail = int(meta["label_detail"].nunique()) if not meta.empty else 0
    n_conditions = int(meta["condition_id"].nunique()) if not meta.empty else 0
    n_concepts_detail = int(meta["concept_detail"].nunique()) if not meta.empty else 0
    split_counts_files = split["fixed_split"].value_counts().to_dict() if not split.empty else {}
    split_counts_windows = wi["fixed_split"].value_counts().to_dict() if not wi.empty else {}
    n_windows = int(len(wi))
    min_windows_per_file = int(wi.groupby("file_id")["window_uid"].count().min()) if not wi.empty else 0
    median_windows_per_file = float(wi.groupby("file_id")["window_uid"].count().median()) if not wi.empty else 0
    n_test_rows_used = 0

    if status == "PASS":
        if n_labels_detail != 9:
            issues.append(f"label_detail_count_review_expected_9_got_{n_labels_detail}")
        if n_conditions != 18:
            issues.append(f"condition_count_review_expected_18_got_{n_conditions}")
        if n_concepts_detail != 162:
            issues.append(f"concept_detail_count_review_expected_162_got_{n_concepts_detail}")
        if split_counts_files.get("train_pool", 0) <= 0 or split_counts_files.get("val", 0) <= 0:
            status = "FAIL"
            fatal_issues.append("train_pool or val split is empty.")
        if n_windows <= 0:
            status = "FAIL"
            fatal_issues.append("window_index is empty.")

    main_status = "AALTO_FORMAL_METADATA_SPLIT_WINDOW_INDEX_READY"
    if fatal_issues:
        main_status = "AALTO_FORMAL_METADATA_SPLIT_WINDOW_INDEX_FAILED"
    elif issues:
        main_status = "AALTO_FORMAL_METADATA_SPLIT_WINDOW_INDEX_REVIEW_NEEDED"

    summary = {
        "status": status,
        "main_status": main_status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "raw_dir": norm(raw_dir) if raw_dir else "",
        "main_sensors": main_sensors,
        "sensor_lock_path": norm(sensor_lock_path),
        "window_lock_path": norm(window_lock_path),
        "sampling_rate_hz": sampling_rate_hz,
        "window_size": window_size,
        "step_size": step_size,
        "n_files": n_files,
        "n_readable_files": n_readable,
        "n_label_binary": int(meta["label_binary"].nunique()) if not meta.empty else 0,
        "n_label_detail": n_labels_detail,
        "n_conditions": n_conditions,
        "n_concepts_detail": n_concepts_detail,
        "split_counts_files": {str(k): int(v) for k, v in split_counts_files.items()},
        "split_counts_windows": {str(k): int(v) for k, v in split_counts_windows.items()},
        "n_windows": n_windows,
        "min_windows_per_file": min_windows_per_file,
        "median_windows_per_file": median_windows_per_file,
        "window_random_baseline_assignment_created": bool(args.create_window_random_baseline_index),
        "ordinary_file_level_split_created": True if status != "FAIL" else False,
        "metadata_created": True if status != "FAIL" else False,
        "window_index_created": True if status != "FAIL" else False,
        "feature_extraction_done": False,
        "final_feature_set_created": False,
        "training_for_paper_result_done": False,
        "n_test_rows_used": n_test_rows_used,
        "issues": issues,
        "fatal_issues": fatal_issues,
    }
    write_json(lock_dir / "aalto_formal_data_index_lock.json", summary)
    write_json(out_dir / "06_aalto_formal_metadata_split_window_index_decision.json", summary)
    write_json(out_dir / "run_manifest.json", {**summary, "args": vars(args), "output_dir": norm(out_dir), "table_dir": norm(table_dir)})

    summary_table = pd.DataFrame([{
        "status": status,
        "main_status": main_status,
        "n_files": n_files,
        "n_label_detail": n_labels_detail,
        "n_conditions": n_conditions,
        "n_concepts_detail": n_concepts_detail,
        "n_trainpool_files": split_counts_files.get("train_pool", 0),
        "n_val_files": split_counts_files.get("val", 0),
        "n_test_files": split_counts_files.get("test", 0),
        "n_windows": n_windows,
        "n_trainpool_windows": split_counts_windows.get("train_pool", 0),
        "n_val_windows": split_counts_windows.get("val", 0),
        "n_test_windows": split_counts_windows.get("test", 0),
        "min_windows_per_file": min_windows_per_file,
        "median_windows_per_file": median_windows_per_file,
        "n_test_rows_used": n_test_rows_used,
    }])
    write_csv(table_dir / "01_formal_metadata_split_window_summary.csv", summary_table)

    if not meta.empty:
        dist_rows = []
        for col in ["label_binary", "label_detail", "condition_id", "concept_detail", "fixed_split"]:
            src = meta.merge(split[["file_id", "fixed_split"]], on="file_id", how="left") if col == "fixed_split" else meta
            if col in src:
                for k, v in src[col].value_counts().items():
                    dist_rows.append({"field": col, "value": k, "count": int(v)})
        write_csv(table_dir / "02_metadata_split_distributions.csv", dist_rows)

    hash_files = [
        raw_manifest_path,
        metadata_path,
        split_path,
        window_index_path,
        lock_dir / "aalto_formal_data_index_lock.json",
        out_dir / "run_manifest.json",
    ]
    if args.create_window_random_baseline_index:
        hash_files.append(wr_path)
    write_csv(out_dir / "07_output_hashes.csv", output_hash_rows(hash_files))

    readme = f"""# {STEP}

## 做什么
生成 Aalto 正式 raw manifest、metadata、ordinary file-level fixed split 和 formal window index。

## 输入
- raw_dir = `{norm(raw_dir) if raw_dir else ""}`
- formal sensor lock = `{norm(sensor_lock_path)}`
- formal window lock = `{norm(window_lock_path)}`

## 输出
- `{norm(raw_manifest_path)}`
- `{norm(metadata_path)}`
- `{norm(split_path)}`
- `{norm(window_index_path)}`

## 结果
- status = `{status}`
- main_status = `{main_status}`
- n_files = `{n_files}`
- n_label_detail = `{n_labels_detail}`
- n_conditions = `{n_conditions}`
- n_concepts_detail = `{n_concepts_detail}`
- n_windows = `{n_windows}`
- n_test_rows_used = `0`

## 边界
这一步只建正式索引，不提特征、不训练。window-random 后续是 common-practice baseline；ordinary file-level 必须按 raw file 隔离。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 状态

```text
status = {status}
main_status = {main_status}
issues = {issues}
fatal_issues = {fatal_issues}
```

## 这一步做什么

生成 Aalto 正式 metadata / split / window index。该步骤建立 file-level raw-locked 外部数据链，但不提特征、不训练。

## 关键结果

```text
main_sensors = {main_sensors}
window_size = {window_size}
step_size = {step_size}
n_files = {n_files}
n_readable_files = {n_readable}
n_label_detail = {n_labels_detail}
n_conditions = {n_conditions}
n_concepts_detail = {n_concepts_detail}
split_counts_files = {split_counts_files}
split_counts_windows = {split_counts_windows}
n_windows = {n_windows}
min_windows_per_file = {min_windows_per_file}
median_windows_per_file = {median_windows_per_file}
n_test_rows_used = 0
feature_extraction_done = False
training_for_paper_result_done = False
```

## 协议边界

- `fixed_split_assignments.csv` 是 ordinary file-level / small-sample / coverage-aware 的文件级基础。
- `window_random_split_assignments.csv` 如果生成，只用于 common-practice window-random baseline。
- 后续正式 feature extraction 必须从 raw CSV + window_index + formal sensor/window locks 重新提取。
"""
    ledger_path = ledger_dir / "44_V5_08B_Aalto_formal_metadata_split_window_index.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    print(f"status={status}")
    print(f"main_status={main_status}")
    print(f"main_sensors={main_sensors}")
    print(f"window_size={window_size}")
    print(f"step_size={step_size}")
    print(f"n_files={n_files}")
    print(f"n_readable_files={n_readable}")
    print(f"n_label_binary={summary['n_label_binary']}")
    print(f"n_label_detail={n_labels_detail}")
    print(f"n_conditions={n_conditions}")
    print(f"n_concepts_detail={n_concepts_detail}")
    print(f"split_counts_files={summary['split_counts_files']}")
    print(f"split_counts_windows={summary['split_counts_windows']}")
    print(f"n_windows={n_windows}")
    print(f"min_windows_per_file={min_windows_per_file}")
    print(f"median_windows_per_file={median_windows_per_file}")
    print(f"metadata_created={summary['metadata_created']}")
    print(f"ordinary_file_level_split_created={summary['ordinary_file_level_split_created']}")
    print(f"window_index_created={summary['window_index_created']}")
    print(f"window_random_baseline_assignment_created={summary['window_random_baseline_assignment_created']}")
    print("feature_extraction_done=False")
    print("final_feature_set_created=False")
    print("training_for_paper_result_done=False")
    print("n_test_rows_used=0")
    print(f"metadata_path={norm(metadata_path)}")
    print(f"split_path={norm(split_path)}")
    print(f"window_index_path={norm(window_index_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"ledger_file={norm(ledger_path)}")

    if status == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
