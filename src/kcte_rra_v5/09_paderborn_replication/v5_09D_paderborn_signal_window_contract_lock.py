#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09D_paderborn_signal_window_contract_lock.py

Paderborn second external dataset:
formal signal profile + window index contract lock.

This is the FOURTH step for the second external dataset.
It DOES NOT train.
It DOES NOT extract time-WPT features.
It DOES NOT create train/val/test split.
It DOES NOT use test.

Inputs:
    data/kcte_rra_v5/Paderborn/01_metadata/paderborn_metadata_contract.csv
    data/kcte_rra_v5/Paderborn/06_locks/paderborn_label_condition_contract_lock.json
    outputs/kcte_rra_v5/Paderborn/09_paderborn_replication/main/tables/
      V5_09C2_Paderborn_signal_contract_audit_normalized/
      01_normalized_signal_candidate_path_summary.csv
    raw files under ./Paderborn

Default signal profile:
    paderborn_hf3_C63_native

Channels:
    phase_current_1 -> Y[1].Data
    phase_current_2 -> Y[2].Data
    vibration_1     -> Y[6].Data

Why this default:
    09C2 showed these three high-frequency channels are stable across sampled files.
    It keeps the same compact time-WPT feature formula as the main project:
        3 channels × 21 features = C63-native
    X[1].Data is treated as time axis, not a diagnostic channel.
    Y[0]/Y[3]/Y[5] are lower-rate force/speed/torque context signals, not main C63 channels.

Alternative:
    --profile vib1_C21
    Uses vibration_1 only. This is a backup, not the default main profile.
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
STEP = "V5_09D_Paderborn_signal_window_contract_lock"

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

PROFILES = {
    "hf3_C63": {
        "profile_id": "paderborn_hf3_C63_native",
        "n_channels": 3,
        "feature_contract": "C63_native = 3 channels x 21 raw-derived compact time-WPT features",
        "channels": [
            {"channel_name": "phase_current_1", "mat_path": "Y[1].Data", "role": "high_frequency_current"},
            {"channel_name": "phase_current_2", "mat_path": "Y[2].Data", "role": "high_frequency_current"},
            {"channel_name": "vibration_1", "mat_path": "Y[6].Data", "role": "high_frequency_vibration"},
        ],
        "reason": (
            "Uses the three stable high-frequency diagnostic channels confirmed by 09C2. "
            "This preserves the 3-channel C63 feature contract used by the V5 main/external pipeline."
        ),
    },
    "vib1_C21": {
        "profile_id": "paderborn_vib1_C21_native",
        "n_channels": 1,
        "feature_contract": "C21_native = 1 channel x 21 raw-derived compact time-WPT features",
        "channels": [
            {"channel_name": "vibration_1", "mat_path": "Y[6].Data", "role": "high_frequency_vibration"},
        ],
        "reason": (
            "Uses only the stable vibration channel confirmed by 09C2. "
            "This is conservative but no longer C63-dimensional."
        ),
    },
}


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


def loadmat_simplified(path):
    try:
        import scipy.io
    except Exception as e:
        raise RuntimeError(f"scipy is required to read .mat files: {repr(e)}")

    try:
        return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False, simplify_cells=True)
    except TypeError:
        return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)


def matlab_obj_to_python(obj):
    if hasattr(obj, "_fieldnames"):
        return {f: matlab_obj_to_python(getattr(obj, f)) for f in obj._fieldnames}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            if obj.shape == ():
                return matlab_obj_to_python(obj.item())
            return [matlab_obj_to_python(x) for x in obj.flat]
        return obj
    if isinstance(obj, (list, tuple)):
        return [matlab_obj_to_python(x) for x in obj]
    return obj


def get_single_root(mat):
    keys = [k for k in mat.keys() if not str(k).startswith("__")]
    if len(keys) == 1:
        return matlab_obj_to_python(mat[keys[0]]), keys[0]
    return matlab_obj_to_python(mat), ""


def parse_path_tokens(path):
    # Supports paths like Y[6].Data
    tokens = []
    for part in str(path).split("."):
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]", part)
        if m:
            tokens.append((m.group(1), int(m.group(2))))
        else:
            tokens.append((part, None))
    return tokens


def resolve_path(root, path):
    obj = root
    for name, idx in parse_path_tokens(path):
        if isinstance(obj, dict):
            if name not in obj:
                raise KeyError(f"Missing key {name} in path {path}")
            obj = obj[name]
        else:
            if hasattr(obj, name):
                obj = getattr(obj, name)
            else:
                raise KeyError(f"Missing attribute {name} in path {path}")

        obj = matlab_obj_to_python(obj)

        if idx is not None:
            if isinstance(obj, (list, tuple)):
                obj = obj[idx]
            elif isinstance(obj, np.ndarray):
                obj = obj[idx]
            else:
                raise KeyError(f"Object at {name} is not indexable in path {path}")
            obj = matlab_obj_to_python(obj)

    return obj


def get_1d_signal(root, mat_path):
    arr = resolve_path(root, mat_path)
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Path {mat_path} is not numeric: dtype={arr.dtype}")
    arr = arr.astype(np.float32, copy=False)
    finite_rate = float(np.isfinite(arr).mean()) if arr.size else 0.0
    return arr, finite_rate


def audit_record(record, raw_dir, profile):
    mat_path = Path(raw_dir) / str(record["relative_path"])

    row = {
        "record_id": record["record_id"],
        "file_key": record["file_key"],
        "relative_path": record["relative_path"],
        "bearing_code": record["bearing_code"],
        "label_main": record["label_main"],
        "condition_id": record["condition_id"],
        "root_key": "",
        "read_ok": True,
        "issue": "",
    }

    # Initialize channel fields so even unreadable/special .mat files produce a complete audit row.
    for ch in profile["channels"]:
        name = ch["channel_name"]
        path = ch["mat_path"]
        row[f"{name}__path"] = path
        row[f"{name}__length"] = 0
        row[f"{name}__finite_rate"] = 0.0
        row[f"{name}__mean_abs_preview"] = np.nan
        row[f"{name}__std_preview"] = np.nan

    try:
        mat = loadmat_simplified(mat_path)
        root_obj, root_key = get_single_root(mat)
        row["root_key"] = root_key
    except Exception as e:
        # Some Paderborn .mat files can trigger scipy's "Expecting matrix here".
        # Do not crash the whole contract audit; record the problematic file and continue.
        row["read_ok"] = False
        row["issue"] = f"loadmat_failed:{repr(e)}"
        row["min_channel_length"] = 0
        row["max_channel_length"] = 0
        row["min_finite_rate"] = 0.0
        row["all_channels_present"] = False
        return row

    lengths = []
    finite_rates = []

    for ch in profile["channels"]:
        name = ch["channel_name"]
        path = ch["mat_path"]
        try:
            sig, finite_rate = get_1d_signal(root_obj, path)
            row[f"{name}__length"] = int(sig.size)
            row[f"{name}__finite_rate"] = finite_rate
            row[f"{name}__mean_abs_preview"] = float(np.mean(np.abs(sig[: min(sig.size, 20000)]))) if sig.size else np.nan
            row[f"{name}__std_preview"] = float(np.std(sig[: min(sig.size, 20000)])) if sig.size else np.nan
            lengths.append(int(sig.size))
            finite_rates.append(finite_rate)
        except Exception as e:
            row["read_ok"] = False
            row["issue"] += f"{name}:{repr(e)}; "

    row["min_channel_length"] = int(min(lengths)) if lengths else 0
    row["max_channel_length"] = int(max(lengths)) if lengths else 0
    row["min_finite_rate"] = float(min(finite_rates)) if finite_rates else 0.0
    row["all_channels_present"] = bool(row["read_ok"] and row["min_channel_length"] > 0 and row["min_finite_rate"] >= 0.999)
    return row


def build_window_index(audit_df, metadata_df, window_size, step_size, drop_last=True):
    rows = []
    for _, r in audit_df.iterrows():
        n = int(r["min_channel_length"])
        if n < int(window_size):
            continue
        if drop_last:
            n_windows = int((n - int(window_size)) // int(step_size) + 1)
        else:
            n_windows = int(np.ceil(max(1, (n - int(window_size)) / int(step_size))) + 1)

        for wi in range(n_windows):
            start = int(wi * int(step_size))
            end = int(start + int(window_size))
            if end > n:
                if drop_last:
                    continue
                start = max(0, n - int(window_size))
                end = n
            rows.append({
                "record_id": r["record_id"],
                "file_key": r["file_key"],
                "relative_path": r["relative_path"],
                "bearing_code": r["bearing_code"],
                "label_main": r["label_main"],
                "condition_id": r["condition_id"],
                "concept_main_condition": str(r["label_main"]) + "__" + str(r["condition_id"]),
                "window_id_in_record": wi,
                "window_start": start,
                "window_end": end,
                "window_size": int(window_size),
                "step_size": int(step_size),
                "signal_length": n,
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["window_id_global"] = np.arange(len(out), dtype=int)
    return out


def make_summary(audit_df, window_df, profile, window_size, step_size):
    rows = []
    rows.append({"metric": "profile_id", "value": profile["profile_id"]})
    rows.append({"metric": "n_channels", "value": int(profile["n_channels"])})
    rows.append({"metric": "window_size", "value": int(window_size)})
    rows.append({"metric": "step_size", "value": int(step_size)})
    rows.append({"metric": "n_records_audited", "value": int(len(audit_df))})
    rows.append({"metric": "n_records_all_channels_present", "value": int(audit_df["all_channels_present"].sum())})
    rows.append({"metric": "n_records_missing_or_bad", "value": int((~audit_df["all_channels_present"]).sum())})
    rows.append({"metric": "min_signal_length", "value": int(audit_df["min_channel_length"].min())})
    rows.append({"metric": "median_signal_length", "value": float(audit_df["min_channel_length"].median())})
    rows.append({"metric": "max_signal_length", "value": int(audit_df["min_channel_length"].max())})
    rows.append({"metric": "n_window_rows", "value": int(len(window_df))})
    if not window_df.empty:
        per_rec = window_df.groupby("record_id").size()
        rows.append({"metric": "per_record_windows_min", "value": int(per_rec.min())})
        rows.append({"metric": "per_record_windows_median", "value": float(per_rec.median())})
        rows.append({"metric": "per_record_windows_max", "value": int(per_rec.max())})
    else:
        rows.append({"metric": "per_record_windows_min", "value": 0})
        rows.append({"metric": "per_record_windows_median", "value": 0})
        rows.append({"metric": "per_record_windows_max", "value": 0})
    return pd.DataFrame(rows)


def count_table(df, cols, name):
    if df.empty:
        return pd.DataFrame(columns=cols + [name])
    return df.groupby(cols, dropna=False).size().reset_index(name=name).sort_values(cols).reset_index(drop=True)


def write_readme(path, out_dir, decision):
    text = f"""# {STEP}

## 做什么
锁定 Paderborn 第二副数据集的正式信号 profile 和 window index。只建立信号/窗口合同，不训练、不提 time-WPT 特征、不建 split。

## 输入
```text
data\\kcte_rra_v5\\Paderborn\\01_metadata\\paderborn_metadata_contract.csv
data\\kcte_rra_v5\\Paderborn\\06_locks\\paderborn_label_condition_contract_lock.json
```

## 输出
```text
{norm(out_dir)}
```

## 输出结果
```text
status = {decision.get("status")}
signal_profile = {decision.get("signal_profile_id")}
window_index_csv = {decision.get("window_index_csv")}
n_window_rows = {decision.get("n_window_rows")}
n_test_rows_used = 0
training_run = False
```

## 注意
这一步只锁信号和窗口。后续 09E 才能从 window_index + raw `.mat` 重新提取 compact time-WPT 特征。
"""
    write_text(path, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw_dir", default="Paderborn")
    ap.add_argument("--profile", choices=sorted(PROFILES.keys()), default="hf3_C63")
    ap.add_argument("--window_size", type=int, default=8192)
    ap.add_argument("--step_size", type=int, default=8192)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    raw_dir = root / args.raw_dir
    if not raw_dir.exists():
        raise SystemExit(f"Missing raw dir: {norm(raw_dir)}")
    check_input_path(raw_dir)

    profile = PROFILES[args.profile]

    meta_csv = root / "data" / PROJECT / DATASET / "01_metadata" / "paderborn_metadata_contract.csv"
    label_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_label_condition_contract_lock.json"
    signal_summary_csv = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main" / "tables" / "V5_09C2_Paderborn_signal_contract_audit_normalized" / "01_normalized_signal_candidate_path_summary.csv"

    meta = read_csv(meta_csv, "09B metadata contract")
    label_lock = read_json(label_lock_json, "09B label condition lock")
    signal_summary = read_csv(signal_summary_csv, "09C2 normalized signal path summary")

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"

    data_window_dir = root / "data" / PROJECT / DATASET / "03_windows"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, data_window_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Verify selected paths exist in 09C2 stable summary.
    stable_paths = set(signal_summary["normalized_variable_path"].astype(str).tolist())
    missing_stable = [ch["mat_path"] for ch in profile["channels"] if ch["mat_path"] not in stable_paths]

    audit_rows = []
    for i, r in meta.iterrows():
        audit_rows.append(audit_record(r, raw_dir, profile))
        if (i + 1) % 100 == 0 or i == len(meta) - 1:
            print(f"[audit] {i+1}/{len(meta)} records audited")

    audit_df = pd.DataFrame(audit_rows)
    bad_record_df = audit_df[audit_df["all_channels_present"] != True].copy()
    window_df = build_window_index(audit_df[audit_df["all_channels_present"] == True].copy(), meta, args.window_size, args.step_size, drop_last=True)
    summary = make_summary(audit_df, window_df, profile, args.window_size, args.step_size)
    window_label_condition_counts = count_table(window_df, ["label_main", "condition_id"], "n_windows")
    record_label_condition_counts = count_table(audit_df, ["label_main", "condition_id"], "n_records")

    issues = []
    warnings = []
    if missing_stable:
        issues.append(f"Selected paths missing from 09C2 stable path summary: {missing_stable}")
    if int((~audit_df["all_channels_present"]).sum()) > 0:
        issues.append(f"{int((~audit_df['all_channels_present']).sum())} records have missing/bad selected channels.")
    if window_df.empty:
        issues.append("No windows generated.")
    if not window_df.empty:
        per_rec = window_df.groupby("record_id").size()
        if int(per_rec.min()) < 10:
            warnings.append(f"Some records have fewer than 10 windows: min={int(per_rec.min())}")

    status = "REVIEW_REQUIRED" if issues else ("PASS_WITH_REVIEW" if warnings else "PASS")

    window_index_path = data_window_dir / f"paderborn_window_index_{profile['profile_id']}_w{args.window_size}_s{args.step_size}.csv"
    signal_window_lock_path = lock_dir / "paderborn_signal_window_contract_lock.json"

    decision = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "signal_profile_id": profile["profile_id"],
        "signal_profile_key": args.profile,
        "channels": profile["channels"],
        "feature_contract": profile["feature_contract"],
        "profile_reason": profile["reason"],
        "window_size": int(args.window_size),
        "step_size": int(args.step_size),
        "drop_last": True,
        "window_index_csv": norm(window_index_path),
        "n_records": int(len(meta)),
        "n_records_all_channels_present": int(audit_df["all_channels_present"].sum()),
        "n_window_rows": int(len(window_df)),
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "ready_for_09E_feature_extraction": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "source_metadata_contract": norm(meta_csv),
        "source_label_condition_lock": norm(label_lock_json),
        "source_09C2_signal_summary": norm(signal_summary_csv),
    }

    f01 = out_dir / "01_signal_channel_audit_by_record.csv"
    f02 = out_dir / "02_window_index_copy.csv"
    f03 = out_dir / "03_bad_or_unreadable_record_audit.csv"
    f04 = table_dir / "01_signal_window_contract_summary.csv"
    f05 = table_dir / "02_record_label_condition_counts.csv"
    f06 = table_dir / "03_window_label_condition_counts.csv"
    f07 = out_dir / "04_signal_window_contract_decision.json"
    f08 = out_dir / "README.md"
    f09 = out_dir / "run_manifest.json"
    f10 = ledger_dir / "05_V5_09D_Paderborn_signal_window_contract_lock.md"

    write_csv(window_index_path, window_df)
    write_json(signal_window_lock_path, decision)

    write_csv(f01, audit_df)
    write_csv(f02, window_df)
    write_csv(f03, bad_record_df)
    write_csv(f04, summary)
    write_csv(f05, record_label_condition_counts)
    write_csv(f06, window_label_condition_counts)
    write_json(f07, decision)

    manifest = {
        **decision,
        "input_hashes": {
            "metadata_contract_csv": sha256_file(meta_csv),
            "label_condition_lock_json": sha256_file(label_lock_json),
            "09C2_signal_summary_csv": sha256_file(signal_summary_csv),
        },
        "data_outputs": {
            "window_index_csv": norm(window_index_path),
            "signal_window_lock_json": norm(signal_window_lock_path),
            "window_index_sha256": sha256_file(window_index_path),
            "signal_window_lock_sha256": sha256_file(signal_window_lock_path),
        },
        "result_outputs": {
            "signal_channel_audit": norm(f01),
            "window_index_copy": norm(f02),
            "bad_record_audit": norm(f03),
            "summary": norm(f04),
            "decision": norm(f07),
        },
    }
    write_json(f09, manifest)
    write_readme(f08, out_dir, decision)
    write_readme(f10, out_dir, decision)

    f11 = out_dir / "05_output_hashes.csv"
    write_csv(f11, output_hash_rows([window_index_path, signal_window_lock_path, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10]))

    print("status=" + str(status))
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("n_test_rows_used=0")
    print(f"signal_profile_id={profile['profile_id']}")
    print(f"channels={[c['channel_name'] + '=' + c['mat_path'] for c in profile['channels']]}")
    print(f"window_size={args.window_size}")
    print(f"step_size={args.step_size}")
    print(f"n_records={len(meta)}")
    print(f"n_records_all_channels_present={int(audit_df['all_channels_present'].sum())}")
    print(f"n_window_rows={len(window_df)}")
    if not window_df.empty:
        per_rec = window_df.groupby("record_id").size()
        print(f"per_record_windows_min={int(per_rec.min())}")
        print(f"per_record_windows_median={float(per_rec.median())}")
        print(f"per_record_windows_max={int(per_rec.max())}")
    print(f"ready_for_09E_feature_extraction={decision['ready_for_09E_feature_extraction']}")
    print(f"issues={issues}")
    print(f"warnings={warnings}")

    print("\nsignal_window_contract_summary:")
    print(summary.to_string(index=False))

    print("\nrecord_label_condition_counts:")
    print(record_label_condition_counts.to_string(index=False))

    print("\nwindow_label_condition_counts:")
    print(window_label_condition_counts.to_string(index=False))

    print(f"\nwindow_index_csv={norm(window_index_path)}")
    print(f"signal_window_lock_json={norm(signal_window_lock_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"bad_record_audit_csv={norm(f03)}")
    print(f"decision_json={norm(f07)}")
    print(f"ledger={norm(f10)}")


if __name__ == "__main__":
    main()
