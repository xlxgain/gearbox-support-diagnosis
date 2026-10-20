from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STEP = "V5_06B_deep_raw_window_tensor_bank"
PROJECT = "kcte_rra_v5"
DATASET = "MCC5"
CHANNELS = ["gearbox_vibration_x", "gearbox_vibration_y", "gearbox_vibration_z"]
LABEL_CANDIDATES = ["label_8class", "label", "fault_label", "class"]
FILE_CANDIDATES = ["file_name", "file_key", "raw_file", "csv_file", "filename"]
ROLE_CANDIDATES = ["fixed_split", "fixed_split_role", "split", "role", "split_role"]
PATH_CANDIDATES = ["raw_path", "file_path", "csv_path", "path", "abs_path", "absolute_path"]
START_CANDIDATES = ["start_idx", "window_start", "window_start_idx", "start", "start_sample"]
END_CANDIDATES = ["end_idx", "window_end", "window_end_idx", "end", "end_sample"]
WIN_CANDIDATES = ["window_id", "window_idx", "window_index", "win_id", "idx"]


def norm_key(x: Any) -> str:
    s = str(x).strip().replace("\\", "/")
    return os.path.basename(s).lower()


def pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True, name: str = "column") -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise ValueError(f"Missing {name}; candidates={candidates}; columns={list(df.columns)}")
    return None


def find_file(root: Path, candidates: list[Path], pattern_keywords: list[str] | None = None) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    if not pattern_keywords:
        return None
    base = root / "data" / PROJECT / DATASET
    if not base.exists():
        return None
    hits = []
    for p in base.rglob("*.csv"):
        n = p.name.lower()
        if all(k.lower() in n for k in pattern_keywords):
            hits.append(p)
    hits = sorted(hits, key=lambda x: (len(str(x)), str(x)))
    return hits[0] if hits else None


def sha256_file(path: Path, limit_mb: int | None = None) -> str:
    h = hashlib.sha256()
    read_bytes = 0
    limit = None if limit_mb is None else limit_mb * 1024 * 1024
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            read_bytes += len(chunk)
            if limit is not None and read_bytes >= limit:
                break
    return h.hexdigest()


def resolve_path(root: Path, p: Any) -> Path:
    s = str(p).strip().strip('"').strip("'")
    pp = Path(s)
    if pp.is_absolute():
        return pp
    return root / s


def load_raw_map(root: Path, raw_manifest: Path) -> tuple[dict[str, Path], pd.DataFrame, list[str]]:
    raw = pd.read_csv(raw_manifest)
    file_col = pick_col(raw, FILE_CANDIDATES, required=False, name="raw file id")
    path_col = pick_col(raw, PATH_CANDIDATES, required=False, name="raw path")
    issues = []
    raw_map: dict[str, Path] = {}

    if path_col is not None:
        for _, r in raw.iterrows():
            p = resolve_path(root, r[path_col])
            keys = []
            if file_col is not None:
                keys.append(norm_key(r[file_col]))
            keys.append(norm_key(p))
            for k in keys:
                raw_map.setdefault(k, p)
    else:
        base = root / "MCC5-THU gearbox fault diagnosis datasets"
        if not base.exists():
            issues.append("raw_manifest_has_no_path_col_and_default_raw_dir_missing")
        for p in base.rglob("*.csv") if base.exists() else []:
            raw_map.setdefault(norm_key(p), p)

    missing = [str(p) for p in raw_map.values() if not Path(p).exists()]
    if missing:
        issues.append(f"missing_raw_paths={min(len(missing), 5)}_shown:{missing[:5]}")
    return raw_map, raw, issues


def merge_file_metadata(root: Path, win: pd.DataFrame, fixed: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    issues = []
    file_col_w = pick_col(win, FILE_CANDIDATES, name="window file id")
    file_col_f = pick_col(fixed, FILE_CANDIDATES, name="split file id")
    role_col = pick_col(fixed, ROLE_CANDIDATES, name="split role")
    fixed = fixed.copy()
    win = win.copy()
    fixed["__file_key"] = fixed[file_col_f].map(norm_key)
    win["__file_key"] = win[file_col_w].map(norm_key)

    keep_cols = ["__file_key", role_col]
    for cands in [LABEL_CANDIDATES, ["speed_condition", "speed"], ["load_condition", "load"], ["condition_type"], ["severity"]]:
        c = pick_col(fixed, cands, required=False)
        if c and c not in keep_cols:
            keep_cols.append(c)
    fixed_s = fixed[keep_cols].drop_duplicates("__file_key")

    # If window_index already carries split/label metadata, avoid pandas _x/_y suffixes.
    # The fixed split / metadata table is the canonical source for role and labels here.
    conflict_cols = [c for c in keep_cols if c != "__file_key" and c in win.columns]
    if conflict_cols:
        win = win.drop(columns=conflict_cols)
        issues.append("dropped_window_index_metadata_conflicts=" + ";".join(conflict_cols))

    out = win.merge(fixed_s, on="__file_key", how="left", validate="many_to_one")

    if role_col not in out.columns:
        raise ValueError(f"merged split role column missing after merge: {role_col}; columns={list(out.columns)}")
    if out[role_col].isna().any():
        issues.append(f"window_rows_missing_split_role={int(out[role_col].isna().sum())}")

    label_col = pick_col(out, LABEL_CANDIDATES, required=False)
    if label_col is None:
        meta_path = find_file(root, [root / "data" / PROJECT / DATASET / "01_metadata" / "metadata.csv"], ["metadata"])
        if meta_path and meta_path.exists():
            meta = pd.read_csv(meta_path)
            file_col_m = pick_col(meta, FILE_CANDIDATES, name="metadata file id")
            label_col_m = pick_col(meta, LABEL_CANDIDATES, name="metadata label")
            meta["__file_key"] = meta[file_col_m].map(norm_key)
            mkeep = ["__file_key", label_col_m]
            for cands in [["speed_condition", "speed"], ["load_condition", "load"], ["condition_type"], ["severity"]]:
                c = pick_col(meta, cands, required=False)
                if c and c not in mkeep:
                    mkeep.append(c)
            out = out.merge(meta[mkeep].drop_duplicates("__file_key"), on="__file_key", how="left", suffixes=("", "_meta"))
        else:
            issues.append("label_missing_and_metadata_not_found")

    return out, issues


def add_window_bounds(win: pd.DataFrame, window_size: int, step_size: int) -> tuple[pd.DataFrame, list[str]]:
    issues = []
    win = win.copy()
    s_col = pick_col(win, START_CANDIDATES, required=False)
    e_col = pick_col(win, END_CANDIDATES, required=False)
    if s_col is not None:
        win["__start"] = pd.to_numeric(win[s_col], errors="coerce").astype("Int64")
    else:
        w_col = pick_col(win, WIN_CANDIDATES, required=False)
        if w_col is not None:
            win["__start"] = pd.to_numeric(win[w_col], errors="coerce").astype("Int64") * step_size
        else:
            win["__local_idx"] = win.groupby("__file_key").cumcount()
            win["__start"] = win["__local_idx"].astype(int) * step_size
            issues.append("window_start_missing_computed_from_group_order")
    if e_col is not None:
        end_raw = pd.to_numeric(win[e_col], errors="coerce").astype("Int64")
        start = win["__start"].astype("Int64")
        diff = (end_raw - start).dropna()
        if len(diff) and int(diff.mode().iloc[0]) == window_size - 1:
            win["__end"] = end_raw + 1
        else:
            win["__end"] = end_raw
    else:
        win["__end"] = win["__start"].astype("Int64") + window_size
    bad = win["__start"].isna().sum() + win["__end"].isna().sum()
    if bad:
        issues.append(f"bad_window_bounds_rows={int(bad)}")
    return win, issues


def detect_signal_cols(raw_path: str, wanted: list[str]) -> tuple[list[str], list[str]]:
    head = pd.read_csv(raw_path, nrows=0)
    lower = {c.lower(): c for c in head.columns}
    cols, missing = [], []
    for w in wanted:
        if w.lower() in lower:
            cols.append(lower[w.lower()])
        else:
            missing.append(w)
    return cols, missing


def build_file_tensor(task: dict[str, Any]) -> dict[str, Any]:
    raw_path = task["raw_path"]
    signal_cols = task["signal_cols"]
    window_size = task["window_size"]
    normalize = task["normalize"]
    rows = task["rows"]
    issues = []
    try:
        df = pd.read_csv(raw_path, usecols=signal_cols)
        sig = df[signal_cols].to_numpy(dtype=np.float32, copy=False)
        arrs, positions = [], []
        n = sig.shape[0]
        for r in rows:
            start, end, pos = int(r["start"]), int(r["end"]), int(r["tensor_row"])
            if start < 0 or end > n or end <= start:
                issues.append(f"bad_slice:{start}:{end}:n={n}")
                continue
            x = sig[start:end]
            if x.shape[0] != window_size:
                issues.append(f"bad_window_size:{x.shape[0]}:{start}:{end}")
                continue
            x = x.T.astype(np.float32, copy=True)
            if normalize:
                mu = x.mean(axis=1, keepdims=True)
                sd = x.std(axis=1, keepdims=True)
                x = (x - mu) / (sd + 1e-6)
            arrs.append(x)
            positions.append(pos)
        if arrs:
            X = np.stack(arrs, axis=0)
        else:
            X = np.zeros((0, len(signal_cols), window_size), dtype=np.float32)
        return {"file_key": task["file_key"], "positions": positions, "X": X, "issues": issues, "ok": True}
    except Exception as e:
        return {"file_key": task["file_key"], "positions": [], "X": np.zeros((0, len(signal_cols), window_size), dtype=np.float32), "issues": [repr(e)], "ok": False}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--include_test", action="store_true")
    ap.add_argument("--window_size", type=int, default=8192)
    ap.add_argument("--step_size", type=int, default=16384)
    ap.add_argument("--normalize_per_window", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_base = root / "outputs" / PROJECT / DATASET / "06_deep_support" / "main"
    result_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    data_dir = root / "data" / PROJECT / DATASET / "07_deep_tensors" / STEP
    ledger_file = root / "ledger" / PROJECT / DATASET / "phase2_steps" / "27_V5_06B_deep_raw_window_tensor_bank.md"
    for d in [result_dir, table_dir, log_dir, data_dir, ledger_file.parent]:
        d.mkdir(parents=True, exist_ok=True)
    if result_dir.exists() and any(result_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {result_dir}")

    data_root = root / "data" / PROJECT / DATASET
    raw_manifest = find_file(root, [data_root / "00_raw_manifest" / "raw_manifest.csv"], ["raw", "manifest"])
    window_index = find_file(root, [data_root / "03_window_index" / "window_index.csv", data_root / "03_windows" / "window_index.csv"], ["window", "index"])
    fixed_split = find_file(root, [data_root / "02_splits" / "fixed_split_assignments.csv"], ["fixed", "split"])

    issues, fatal = [], []
    for name, p in [("raw_manifest", raw_manifest), ("window_index", window_index), ("fixed_split", fixed_split)]:
        if not p or not p.exists():
            fatal.append(f"missing_{name}")
    if fatal:
        decision = {"status": "FAIL", "fatal_issues": fatal, "issues": issues, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        write_text(result_dir / "05_deep_tensor_bank_decision.json", json.dumps(decision, ensure_ascii=False, indent=2))
        print("status=FAIL")
        print("fatal_issues=" + str(fatal))
        return 2

    raw_map, raw_df, raw_issues = load_raw_map(root, raw_manifest)  # type: ignore[arg-type]
    issues += raw_issues
    win = pd.read_csv(window_index)  # type: ignore[arg-type]
    fixed = pd.read_csv(fixed_split)  # type: ignore[arg-type]
    win, merge_issues = merge_file_metadata(root, win, fixed)
    issues += merge_issues
    win, bound_issues = add_window_bounds(win, args.window_size, args.step_size)
    issues += bound_issues

    role_col = pick_col(win, ROLE_CANDIDATES, name="merged role")
    label_col = pick_col(win, LABEL_CANDIDATES, name="merged label")
    win["__role_norm"] = win[role_col].astype(str).str.lower().str.strip()
    roles_keep = {"train_pool", "train", "val", "validation"}
    if args.include_test:
        roles_keep.add("test")
    bank = win[win["__role_norm"].isin(roles_keep)].copy()
    bank = bank[~bank["__start"].isna() & ~bank["__end"].isna()].copy()
    bank["tensor_row"] = np.arange(len(bank), dtype=np.int64)
    bank["raw_path"] = bank["__file_key"].map(raw_map)
    missing_raw = int(bank["raw_path"].isna().sum())
    if missing_raw:
        fatal.append(f"bank_rows_missing_raw_path={missing_raw}")

    if len(bank) == 0:
        fatal.append("empty_tensor_bank_after_role_filter")

    sample_path = next((str(p) for p in bank["raw_path"].dropna().unique() if Path(p).exists()), None)
    if sample_path is None:
        fatal.append("no_existing_raw_path_for_signal_detection")
        signal_cols = []
    else:
        signal_cols, missing_channels = detect_signal_cols(sample_path, CHANNELS)
        if missing_channels:
            fatal.append(f"missing_signal_channels={missing_channels}")

    if fatal:
        decision = {"status": "FAIL", "fatal_issues": fatal, "issues": issues, "n_rows_planned": int(len(bank)), "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        write_text(result_dir / "05_deep_tensor_bank_decision.json", json.dumps(decision, ensure_ascii=False, indent=2))
        print("status=FAIL")
        print("fatal_issues=" + str(fatal))
        return 2

    labels = sorted(bank[label_col].astype(str).dropna().unique().tolist())
    label_to_id = {lab: i for i, lab in enumerate(labels)}
    bank["label_id"] = bank[label_col].astype(str).map(label_to_id).astype(int)

    n_rows = int(len(bank))
    n_channels = len(signal_cols)
    x_path = data_dir / "X_raw_windows_float32.npy"
    y_path = data_dir / "y_label_id_int64.npy"
    X = np.lib.format.open_memmap(x_path, mode="w+", dtype="float32", shape=(n_rows, n_channels, args.window_size))
    y = np.asarray(bank["label_id"].values, dtype=np.int64)
    np.save(y_path, y)

    tasks = []
    for fk, g in bank.groupby("__file_key", sort=False):
        rp = str(g["raw_path"].iloc[0])
        start_col = "__start" if "__start" in g.columns else "_start" if "_start" in g.columns else "start"
        end_col = "__end" if "__end" in g.columns else "_end" if "_end" in g.columns else "end"

        rows = [
            {
                "tensor_row": int(row["tensor_row"]),
                "start": int(row[start_col]),
                "end": int(row[end_col]),
            }
            for row in g[["tensor_row", start_col, end_col]].to_dict("records")
        ]   
        tasks.append({"file_key": fk, "raw_path": rp, "signal_cols": signal_cols, "window_size": args.window_size, "normalize": args.normalize_per_window, "rows": rows})

    file_issues = []
    ok_files = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.n_jobs))) as ex:
        futs = [ex.submit(build_file_tensor, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            if res["ok"]:
                ok_files += 1
            if res["issues"]:
                file_issues.append({"file_key": res["file_key"], "issues": res["issues"][:5]})
            pos = res["positions"]
            arr = res["X"]
            if len(pos) and arr.shape[0] == len(pos):
                X[np.asarray(pos, dtype=np.int64)] = arr
    X.flush()

    bank_index = bank.copy()
    bank_index["tensor_path"] = str(x_path)
    bank_index["label_map_path"] = str(data_dir / "label_map.json")
    keep = [
        "tensor_row", "__file_key", role_col, label_col, "label_id", "__start", "__end",
        "raw_path", "tensor_path", "label_map_path"
    ]
    for extra in ["speed_condition", "load_condition", "condition_type", "severity"]:
        if extra in bank_index.columns and extra not in keep:
            keep.append(extra)
    bank_index[keep].rename(columns={"__file_key": "file_key", "__start": "window_start", "__end": "window_end"}).to_csv(data_dir / "tensor_bank_index.csv", index=False)
    (data_dir / "label_map.json").write_text(json.dumps(label_to_id, ensure_ascii=False, indent=2), encoding="utf-8")

    role_summary = bank.groupby(role_col).agg(n_windows=("tensor_row", "count"), n_files=("__file_key", "nunique")).reset_index()
    label_summary = bank.groupby([role_col, label_col]).agg(n_windows=("tensor_row", "count"), n_files=("__file_key", "nunique")).reset_index()
    file_issue_df = pd.DataFrame(file_issues)
    tensor_summary = pd.DataFrame([{
        "tensor_path": str(x_path),
        "y_path": str(y_path),
        "index_path": str(data_dir / "tensor_bank_index.csv"),
        "shape": str((n_rows, n_channels, args.window_size)),
        "n_rows": n_rows,
        "n_channels": n_channels,
        "window_size": args.window_size,
        "n_files": int(bank["__file_key"].nunique()),
        "n_trainpool_files": int(bank.loc[bank["__role_norm"].isin(["train_pool", "train"]), "__file_key"].nunique()),
        "n_val_files": int(bank.loc[bank["__role_norm"].isin(["val", "validation"]), "__file_key"].nunique()),
        "n_test_files_in_bank": int(bank.loc[bank["__role_norm"].eq("test"), "__file_key"].nunique()),
        "normalize_per_window": bool(args.normalize_per_window),
        "channels": ";".join(signal_cols),
    }])

    tensor_summary.to_csv(result_dir / "01_deep_tensor_bank_summary.csv", index=False)
    role_summary.to_csv(result_dir / "02_deep_tensor_bank_role_summary.csv", index=False)
    label_summary.to_csv(result_dir / "03_deep_tensor_bank_label_summary.csv", index=False)
    file_issue_df.to_csv(result_dir / "04_deep_tensor_bank_file_issues.csv", index=False)
    tensor_summary.to_csv(table_dir / "01_deep_tensor_bank_summary.csv", index=False)
    role_summary.to_csv(table_dir / "02_deep_tensor_bank_role_summary.csv", index=False)

    status = "PASS" if not file_issues else "REVIEW"
    main_status = "DEEP_RAW_WINDOW_TENSOR_BANK_READY" if status == "PASS" else "DEEP_RAW_WINDOW_TENSOR_BANK_REVIEW"
    decision = {
        "status": status,
        "main_status": main_status,
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tensor_path": str(x_path),
        "y_path": str(y_path),
        "index_path": str(data_dir / "tensor_bank_index.csv"),
        "shape": [n_rows, n_channels, args.window_size],
        "n_files": int(bank["__file_key"].nunique()),
        "n_test_files_in_bank": int(bank.loc[bank["__role_norm"].eq("test"), "__file_key"].nunique()),
        "n_test_rows_used_for_selection": 0,
        "n_test_predictions_used_for_selection": 0,
        "n_test_correctness_used_for_selection": 0,
        "issues": issues,
        "file_issues_count": len(file_issues),
        "fatal_issues": [],
    }
    write_text(result_dir / "05_deep_tensor_bank_decision.json", json.dumps(decision, ensure_ascii=False, indent=2))
    manifest = {
        **decision,
        "raw_manifest": str(raw_manifest),
        "window_index": str(window_index),
        "fixed_split": str(fixed_split),
        "raw_manifest_sha256": sha256_file(raw_manifest),  # type: ignore[arg-type]
        "window_index_sha256": sha256_file(window_index),  # type: ignore[arg-type]
        "fixed_split_sha256": sha256_file(fixed_split),  # type: ignore[arg-type]
        "support_unit": "raw CSV file / record",
        "signal_channels": signal_cols,
        "include_test": bool(args.include_test),
        "n_jobs": int(args.n_jobs),
    }
    write_text(result_dir / "run_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    readme = f"""# {STEP}\n\n做什么：从 V5 raw manifest 和 window index 构建 deep raw-window tensor bank。\n\n输入：\n- {raw_manifest}\n- {window_index}\n- {fixed_split}\n\n输出：\n- {x_path}\n- {y_path}\n- {data_dir / 'tensor_bank_index.csv'}\n- {result_dir}\n\n结果：\n- status={status}\n- main_status={main_status}\n- shape={(n_rows, n_channels, args.window_size)}\n- n_test_files_in_bank={decision['n_test_files_in_bank']}\n"""
    write_text(result_dir / "README.md", readme)
    ledger = f"""# {STEP}\n\n## 1. 步骤状态\n\n```text\nstatus = {status}\nmain_status = {main_status}\nissues = {issues}\nfatal_issues = []\n```\n\n## 2. 所属模块\n\n```text\n06_deep_support\n```\n\n## 3. 这一步做什么\n\n构建 raw-window tensor bank，供后续 raw-signal 1D-CNN / ResNet stress test 使用。\n\n## 4. 允许输入\n\n- V5 raw manifest\n- V5 window index\n- V5 fixed split\n\n## 5. 输出位置\n\n```text\n{data_dir}\n{result_dir}\n```\n\n## 6. 关键结果 / 结论\n\n```text\nshape = {(n_rows, n_channels, args.window_size)}\nn_files = {int(bank['__file_key'].nunique())}\nn_test_files_in_bank = {decision['n_test_files_in_bank']}\nchannels = {signal_cols}\n```\n\n## 7. 注意事项\n\n- support unit 仍然是 raw CSV file / record，window 只是 deep model 输入片段。\n- 默认不包含 test；test 不参与 selection / tuning / candidate choice。\n- 后续 deep support 应读取本 tensor bank 和 AF2 main lock，不读 experiments。\n"""
    write_text(ledger_file, ledger)

    print("=" * 96)
    print(STEP)
    print(f"status={status}")
    print(f"main_status={main_status}")
    print(f"shape={(n_rows, n_channels, args.window_size)}")
    print(f"n_files={int(bank['__file_key'].nunique())}")
    print(f"n_trainpool_files={int(bank.loc[bank['__role_norm'].isin(['train_pool', 'train']), '__file_key'].nunique())}")
    print(f"n_val_files={int(bank.loc[bank['__role_norm'].isin(['val', 'validation']), '__file_key'].nunique())}")
    print(f"n_test_files_in_bank={decision['n_test_files_in_bank']}")
    print("channels=" + str(signal_cols))
    print("tensor_path=" + str(x_path))
    print("index_path=" + str(data_dir / "tensor_bank_index.csv"))
    print("output_dir=" + str(result_dir))
    print("ledger_file=" + str(ledger_file))
    print("=" * 96)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
