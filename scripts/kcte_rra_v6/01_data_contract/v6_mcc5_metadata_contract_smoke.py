#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V6 MCC5 metadata / sensor contract smoke check.

Purpose:
- Use the V6 raw inventory as the only input.
- Inspect MCC5 raw CSV headers/row counts.
- Build a file-level raw/sensor/window contract table for smoke testing.
- Verify file_key uniqueness, gearbox_xyz sensors, and window feasibility.

Important boundary:
- This common smoke script does NOT infer label_8class / speed_condition / load_condition.
- Dataset labels and operating-state metadata must come from an explicit MCC5
  dataset-specific metadata adapter or a locked metadata contract.
- This is not final paper data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

RUN_NAMESPACE_DEFAULT = "kcte_rra_v6"
STEP = "01b_mcc5_metadata_contract_smoke"
DATASET = "MCC5"
FORBIDDEN_OUTPUT_INPUT_TOKENS = {
    "kcte_rra_v5", "outputs", "experiments", "old_outputs", "cache", "cached", "archive", "archives", "v3", "deprecated"
}
DEFAULT_SENSORS = ["gearbox_vibration_x", "gearbox_vibration_y", "gearbox_vibration_z"]
DEFAULT_WINDOW_SIZE = 8192
DEFAULT_STEP_SIZE = 16384

LABEL_ALIASES: Dict[str, str] = {
    "health": "health",
    "healthy": "health",
    "normal": "health",
    "baseline": "health",
    "gearwear": "gear_wear",
    "gear_wear": "gear_wear",
    "wear": "gear_wear",
    "worn": "gear_wear",
    "teethwear": "gear_wear",
    "toothwear": "gear_wear",
    "teeth_wear": "gear_wear",
    "tooth_wear": "gear_wear",
    "crack": "teeth_crack",
    "cracked": "teeth_crack",
    "teethcrack": "teeth_crack",
    "toothcrack": "teeth_crack",
    "teeth_crack": "teeth_crack",
    "tooth_crack": "teeth_crack",
    "rootcrack": "teeth_crack",
    "root_crack": "teeth_crack",
    "break": "teeth_break",
    "broken": "teeth_break",
    "teethbreak": "teeth_break",
    "toothbreak": "teeth_break",
    "teeth_break": "teeth_break",
    "tooth_break": "teeth_break",
    "fracture": "teeth_break",
    "missing": "teeth_missing",
    "miss": "teeth_missing",
    "teethmissing": "teeth_missing",
    "toothmissing": "teeth_missing",
    "teeth_missing": "teeth_missing",
    "tooth_missing": "teeth_missing",
    "pitting": "pitting",
    "pit": "pitting",
    "spalling": "spalling",
    "spall": "spalling",
}

SPEED_TOKEN_RE = re.compile(r"(?:^|[_\-\s])(s\d+|speed\d+|\d+(?:\.\d+)?\s*(?:rpm|hz))(?:$|[_\-\s])", re.I)
LOAD_TOKEN_RE = re.compile(r"(?:^|[_\-\s])(l\d+|load\d+|\d+(?:\.\d+)?\s*(?:nm|n\.?m|torque))(?:$|[_\-\s])", re.I)


@dataclass
class FileMetaCandidate:
    file_key: str
    file_name: str
    relative_path: str
    source_path: str
    parent_dir: str
    suffix: str
    size_bytes: int
    n_header_fields: int
    header_read_status: str
    csv_encoding_used: str
    n_rows_data: int
    n_windows_estimated: int
    has_all_main_sensors: bool
    missing_main_sensors: str
    matched_sensor_columns: str
    label_8class: str
    speed_condition: str
    load_condition: str
    label_source: str
    speed_source: str
    load_source: str
    metadata_parse_status: str
    row_count_status: str
    concept_key: str
    warnings: str


@dataclass
class ColumnAudit:
    file_key: str
    column_name: str
    normalized_column_name: str
    is_main_sensor_exact: bool
    matched_main_sensor: str
    pandas_dtype_sample: str
    n_nonnull_sample: int


def json_default(x: Any) -> Any:
    try:
        import numpy as np
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
    except Exception:
        pass
    if isinstance(x, Path):
        return str(x)
    return str(x)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_output_hashes(paths: Sequence[Path], out_path: Path) -> None:
    rows = []
    for p in paths:
        if p == out_path:
            continue
        rows.append({
            "name": p.name,
            "path": str(p),
            "exists": bool(p.exists()),
            "size_bytes": int(p.stat().st_size) if p.exists() and p.is_file() else 0,
            "sha256": sha256_file(p) if p.exists() and p.is_file() else "",
        })
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")


def norm_col(c: Any) -> str:
    s = str(c).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def path_tokens(text: str) -> List[str]:
    base = text.replace("\\", "/").lower()
    toks: List[str] = []
    for part in re.split(r"[/]+", base):
        if not part:
            continue
        stem = re.sub(r"\.[a-z0-9]+$", "", part)
        toks.append(stem)
        toks.extend([t for t in re.split(r"[^a-z0-9]+", stem) if t])
    compact = []
    for t in toks:
        compact.append(t)
        compact.append(t.replace("_", ""))
        compact.append(t.replace("-", ""))
    return list(dict.fromkeys([t for t in compact if t]))


def read_csv_header_and_sample(path: Path, sample_rows: int) -> Tuple[List[str], pd.DataFrame, str, str, str]:
    encodings = ["utf-8-sig", "utf-8", "gbk", "latin1"]
    last_err = ""
    for enc in encodings:
        try:
            df = pd.read_csv(path, nrows=sample_rows, encoding=enc)
            return list(df.columns), df, enc, "ok", ""
        except Exception as e:
            last_err = repr(e)
    return [], pd.DataFrame(), "", "read_error", last_err[:1000]


def count_data_rows(path: Path) -> int:
    try:
        with path.open("rb") as f:
            n_lines = sum(1 for _ in f)
        return max(0, n_lines - 1)
    except Exception:
        return -1


def estimate_n_windows(n_rows: int, window_size: int, step_size: int) -> int:
    if n_rows < window_size or n_rows < 0:
        return 0
    return int((n_rows - window_size) // step_size + 1)


def match_sensor_columns(cols: Sequence[str], sensors: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    norm_to_orig = {norm_col(c): str(c) for c in cols}
    matches: Dict[str, str] = {}
    for s in sensors:
        ns = norm_col(s)
        if ns in norm_to_orig:
            matches[s] = norm_to_orig[ns]
            continue
        variants = [
            ns.replace("gearbox_vibration_", ""),
            ns.replace("gearbox_", ""),
            ns.replace("vibration_", ""),
        ]
        candidates = []
        for nc, orig in norm_to_orig.items():
            if nc == ns or nc.endswith("_" + variants[-1]) or nc in {"x", "y", "z"}:
                if s.endswith("_" + nc) or nc == variants[-1]:
                    candidates.append(orig)
        if candidates:
            matches[s] = sorted(candidates)[0]
    missing = [s for s in sensors if s not in matches]
    return matches, missing


def first_unique_from_cols(sample: pd.DataFrame, cols: Sequence[str]) -> Tuple[str, str]:
    for c in cols:
        if c in sample.columns:
            vals = sample[c].dropna().astype(str).unique().tolist()
            if len(vals) == 1:
                return vals[0], f"csv_col:{c}"
            if len(vals) > 1:
                return "", f"csv_col_not_file_stable:{c}"
    return "", "not_found"


def infer_label(rel_path: str) -> Tuple[str, str]:
    toks = path_tokens(rel_path)
    for t in toks:
        key = t.lower().replace("-", "_")
        compact = key.replace("_", "")
        if key in LABEL_ALIASES:
            return LABEL_ALIASES[key], f"path_token:{t}"
        if compact in LABEL_ALIASES:
            return LABEL_ALIASES[compact], f"path_token:{t}"
    return "", "not_found"


def normalize_condition_token(tok: str, prefix: str) -> str:
    t = tok.strip().lower().replace(" ", "")
    t = t.replace("speed", "s").replace("load", "l")
    t = t.replace("rpm", "rpm").replace("hz", "hz").replace("n.m", "nm")
    if prefix == "speed" and re.fullmatch(r"\d+(?:\.\d+)?(?:rpm|hz)", t):
        return t
    if prefix == "load" and re.fullmatch(r"\d+(?:\.\d+)?(?:nm|torque)", t):
        return t
    return t.upper() if re.fullmatch(r"[sl]\d+", t) else t


def infer_speed_load(rel_path: str) -> Tuple[str, str, str, str]:
    text = rel_path.replace("\\", "/")
    text2 = re.sub(r"[^A-Za-z0-9\.]+", "_", text)
    speed, speed_src = "", "not_found"
    load, load_src = "", "not_found"
    m = SPEED_TOKEN_RE.search("_" + text2 + "_")
    if m:
        speed = normalize_condition_token(m.group(1), "speed")
        speed_src = f"path_regex:{m.group(1)}"
    m = LOAD_TOKEN_RE.search("_" + text2 + "_")
    if m:
        load = normalize_condition_token(m.group(1), "load")
        load_src = f"path_regex:{m.group(1)}"
    return speed, speed_src, load, load_src


def inspect_one(args: Tuple[Dict[str, Any], str, int, int, int, List[str]]) -> Tuple[FileMetaCandidate, List[ColumnAudit]]:
    row, dataset_dir, sample_rows, window_size, step_size, sensors = args
    rel_path = str(row.get("rel_path") or row.get("relative_path") or "")
    abs_path = str(row.get("abs_path") or row.get("source_path") or row.get("path") or "")
    if not abs_path:
        abs_path = str(Path(dataset_dir) / rel_path)
    path = Path(abs_path)
    file_name = path.name
    file_key = rel_path.replace("\\", "/") if rel_path else file_name
    parent_dir = str(row.get("parent_dir") or path.parent.name)
    suffix = str(row.get("suffix") or path.suffix.lower())
    size_bytes = int(row.get("size_bytes") or (path.stat().st_size if path.exists() else 0))
    n_header_fields0 = int(float(row.get("n_header_fields") or 0)) if str(row.get("n_header_fields") or "").strip() else 0
    header_status0 = str(row.get("read_status") or "")

    warnings: List[str] = []
    cols, sample, enc, read_status, read_error = read_csv_header_and_sample(path, sample_rows)
    if read_status != "ok":
        warnings.append(f"read_error:{read_error}")
    n_header_fields = len(cols) if cols else n_header_fields0
    n_rows = count_data_rows(path)
    n_windows = estimate_n_windows(n_rows, window_size, step_size)
    row_count_status = "ok" if n_windows > 0 else "too_short_for_one_window"

    sensor_matches, missing_sensors = match_sensor_columns(cols, sensors)
    has_all = len(missing_sensors) == 0
    if not has_all:
        warnings.append("missing_main_sensors:" + ",".join(missing_sensors))

    # Boundary decision: common smoke scripts must not infer dataset labels or
    # operating-state metadata.  MCC5 label_8class / speed_condition /
    # load_condition must be supplied by a dataset-specific metadata adapter or
    # by a locked metadata contract.  We intentionally leave these fields blank
    # here, even if a generic-looking token appears in a path or CSV column.
    label, label_src = "", "not_inferred_by_common_smoke_requires_mcc5_adapter"
    speed, speed_src = "", "not_inferred_by_common_smoke_requires_mcc5_adapter"
    load, load_src = "", "not_inferred_by_common_smoke_requires_mcc5_adapter"

    complete = False
    metadata_parse_status = "not_attempted_common_boundary"
    warnings.append("metadata_adapter_required")
    concept_key = ""

    audits: List[ColumnAudit] = []
    for c in cols:
        nc = norm_col(c)
        matched = ""
        for s, mc in sensor_matches.items():
            if str(c) == str(mc):
                matched = s
                break
        dtype = ""
        nonnull = 0
        if c in sample.columns:
            dtype = str(sample[c].dtype)
            nonnull = int(sample[c].notna().sum())
        audits.append(ColumnAudit(
            file_key=file_key,
            column_name=str(c),
            normalized_column_name=nc,
            is_main_sensor_exact=bool(str(c) in sensors),
            matched_main_sensor=matched,
            pandas_dtype_sample=dtype,
            n_nonnull_sample=nonnull,
        ))

    meta = FileMetaCandidate(
        file_key=file_key,
        file_name=file_name,
        relative_path=rel_path,
        source_path=str(path.resolve()),
        parent_dir=parent_dir,
        suffix=suffix,
        size_bytes=size_bytes,
        n_header_fields=n_header_fields,
        header_read_status=header_status0 or read_status,
        csv_encoding_used=enc,
        n_rows_data=int(n_rows),
        n_windows_estimated=int(n_windows),
        has_all_main_sensors=bool(has_all),
        missing_main_sensors=",".join(missing_sensors),
        matched_sensor_columns=json.dumps(sensor_matches, ensure_ascii=False, sort_keys=True),
        label_8class=str(label),
        speed_condition=str(speed),
        load_condition=str(load),
        label_source=label_src,
        speed_source=speed_src,
        load_source=load_src,
        metadata_parse_status=metadata_parse_status,
        row_count_status=row_count_status,
        concept_key=concept_key,
        warnings=" | ".join(warnings),
    )
    return meta, audits


def maybe_load_contract(root: Path) -> Tuple[List[str], int, int, str]:
    try:
        sys.path.insert(0, str(root))
        from src.kcte_rra_v6.common.v5_common_signal_feature_contract import build_dataset_contract  # type: ignore
        c = build_dataset_contract("MCC5")
        return c.sensor_names(), int(c.window.window_size), int(c.window.step_size), c.sha256()
    except Exception:
        return DEFAULT_SENSORS, DEFAULT_WINDOW_SIZE, DEFAULT_STEP_SIZE, "fallback_contract_not_imported"


def forbidden_input_path_hits(path: Path, root: Path) -> List[str]:
    s = str(path).replace("\\", "/").lower()
    hits = []
    for tok in FORBIDDEN_OUTPUT_INPUT_TOKENS:
        if f"/{tok}/" in "/" + s + "/" or s.endswith("/" + tok):
            hits.append(tok)
    return sorted(set(hits))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="V6 MCC5 metadata/sensor contract smoke check")
    ap.add_argument("--root", default=".")
    ap.add_argument("--run_namespace", default=RUN_NAMESPACE_DEFAULT)
    ap.add_argument("--inventory_csv", default="", help="Defaults to data/<ns>/MCC5/01_preflight/mcc5_raw_file_inventory.csv")
    ap.add_argument("--dataset_dir", default="", help="Only used to resolve relative paths if needed")
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--sample_rows", type=int, default=32)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    ns = args.run_namespace
    t0 = time.time()

    inventory_csv = Path(args.inventory_csv) if args.inventory_csv else root / "data" / ns / "MCC5" / "01_preflight" / "mcc5_raw_file_inventory.csv"
    if not inventory_csv.is_absolute():
        inventory_csv = (root / inventory_csv).resolve()
    if not inventory_csv.exists():
        raise FileNotFoundError(f"inventory_csv not found: {inventory_csv}")

    dataset_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else None
    inv = pd.read_csv(inventory_csv, encoding="utf-8-sig")
    if inv.empty:
        raise ValueError("inventory_csv is empty.")
    if dataset_dir is None:
        first_abs = str(inv.iloc[0].get("abs_path") or "")
        first_rel = str(inv.iloc[0].get("rel_path") or "")
        dataset_dir = Path(first_abs)
        if first_rel:
            for _ in Path(first_rel).parts:
                dataset_dir = dataset_dir.parent
        else:
            dataset_dir = Path(first_abs).parent
        dataset_dir = dataset_dir.resolve()

    hits = forbidden_input_path_hits(inventory_csv, root)
    if hits:
        raise ValueError(f"inventory path appears to come from forbidden source tokens: {hits}; path={inventory_csv}")

    sensors, window_size, step_size, contract_sha = maybe_load_contract(root)

    out_data = root / "data" / ns / "MCC5" / "01_metadata_contract_smoke"
    out_outputs = root / "outputs" / ns / "MCC5" / "01_metadata_contract_smoke"
    out_ledger = root / "ledger" / ns
    for d in [out_data, out_outputs, out_ledger]:
        d.mkdir(parents=True, exist_ok=True)

    file_meta_csv = out_data / "mcc5_file_meta_candidate.csv"
    column_audit_csv = out_data / "mcc5_column_audit.csv"
    summary_json = out_outputs / "mcc5_metadata_contract_smoke_summary.json"
    status_csv = out_ledger / "mcc5_01b_metadata_contract_smoke_status.csv"
    readme_md = out_ledger / "MCC5_01b_metadata_contract_smoke_README.md"
    hashes_csv = out_outputs / "mcc5_01b_metadata_contract_smoke_output_hashes.csv"
    outputs = [file_meta_csv, column_audit_csv, summary_json, status_csv, readme_md, hashes_csv]
    if not args.overwrite:
        existing = [str(p) for p in outputs if p.exists()]
        if existing:
            raise FileExistsError("Outputs exist. Use --overwrite. Existing=" + repr(existing[:10]))

    rows = inv.to_dict(orient="records")
    jobs = [(r, str(dataset_dir), int(args.sample_rows), window_size, step_size, sensors) for r in rows]
    metas: List[FileMetaCandidate] = []
    audits: List[ColumnAudit] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.n_jobs))) as ex:
        futs = [ex.submit(inspect_one, j) for j in jobs]
        for fut in as_completed(futs):
            m, a = fut.result()
            metas.append(m)
            audits.extend(a)
    metas.sort(key=lambda x: x.file_key.lower())
    audits.sort(key=lambda x: (x.file_key.lower(), x.column_name.lower()))

    meta_df = pd.DataFrame([asdict(m) for m in metas])
    audit_df = pd.DataFrame([asdict(a) for a in audits])
    meta_df.to_csv(file_meta_csv, index=False, encoding="utf-8-sig")
    audit_df.to_csv(column_audit_csv, index=False, encoding="utf-8-sig")

    n_files = int(len(meta_df))
    n_unique_file_keys = int(meta_df["file_key"].nunique()) if n_files else 0
    n_sensor_ok = int(meta_df["has_all_main_sensors"].sum()) if n_files else 0
    n_window_ok = int((meta_df["n_windows_estimated"] > 0).sum()) if n_files else 0
    n_meta_complete = int(meta_df["metadata_parse_status"].eq("complete").sum()) if n_files else 0
    duplicate_file_key_count = int(n_files - n_unique_file_keys)
    sensor_ok_rate = float(n_sensor_ok / max(n_files, 1))
    window_ok_rate = float(n_window_ok / max(n_files, 1))
    metadata_complete_rate = float(n_meta_complete / max(n_files, 1))
    concept_count = int(meta_df.loc[meta_df["concept_key"].astype(str).ne(""), "concept_key"].nunique()) if n_files else 0
    label_counts = meta_df["label_8class"].replace("", pd.NA).value_counts(dropna=True).to_dict() if n_files else {}
    speed_counts = meta_df["speed_condition"].replace("", pd.NA).value_counts(dropna=True).to_dict() if n_files else {}
    load_counts = meta_df["load_condition"].replace("", pd.NA).value_counts(dropna=True).to_dict() if n_files else {}

    warnings: List[str] = []
    if duplicate_file_key_count:
        warnings.append("duplicate_file_key_detected")
    if sensor_ok_rate < 1.0:
        warnings.append("not_all_files_have_main_sensors")
    if window_ok_rate < 1.0:
        warnings.append("some_files_too_short_for_window_contract")
    # Metadata completeness is intentionally not part of this common smoke PASS
    # criterion.  Labels/conditions are dataset-specific and must be attached in
    # the next explicit MCC5 metadata-adapter step.
    if metadata_complete_rate < 1.0:
        warnings.append("metadata_adapter_required; generic label_and_condition inference intentionally disabled")

    status = "PASS" if (n_files > 0 and duplicate_file_key_count == 0 and sensor_ok_rate == 1.0 and window_ok_rate == 1.0) else "PARTIAL_OR_FAIL"
    summary = {
        "status": status,
        "project_root": str(root),
        "run_namespace": ns,
        "step": STEP,
        "paper_final_data": False,
        "experiment_role": "module_check_pre_experiment",
        "metadata_policy": "common_smoke_does_not_infer_labels_or_conditions",
        "metadata_adapter_required": True,
        "metadata_adapter_target_fields": ["label_8class", "speed_condition", "load_condition"],
        "dataset": DATASET,
        "inventory_csv": str(inventory_csv),
        "dataset_dir_inferred": str(dataset_dir),
        "contract_sha256": contract_sha,
        "main_sensors": sensors,
        "window_size": window_size,
        "step_size": step_size,
        "n_files": n_files,
        "n_unique_file_keys": n_unique_file_keys,
        "duplicate_file_key_count": duplicate_file_key_count,
        "n_sensor_ok": n_sensor_ok,
        "sensor_ok_rate": sensor_ok_rate,
        "n_window_ok": n_window_ok,
        "window_ok_rate": window_ok_rate,
        "n_metadata_complete": n_meta_complete,
        "metadata_complete_rate": metadata_complete_rate,
        "n_concepts_complete": concept_count,
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "speed_counts": {str(k): int(v) for k, v in speed_counts.items()},
        "load_counts": {str(k): int(v) for k, v in load_counts.items()},
        "warnings": warnings,
        "duration_sec": round(time.time() - t0, 3),
        "outputs": {
            "file_meta_candidate_csv": str(file_meta_csv),
            "column_audit_csv": str(column_audit_csv),
            "summary_json": str(summary_json),
            "status_csv": str(status_csv),
            "readme_md": str(readme_md),
            "output_hashes_csv": str(hashes_csv),
        },
        "next_step_if_pass": "Run the explicit MCC5 metadata adapter / locked metadata contract step before split, selector, or BSM smoke tests.",
        "next_step_if_partial": "Fix raw/sensor/window/file_key issues before metadata adapter.",
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    pd.DataFrame([summary | {"warnings": " | ".join(warnings)}]).to_csv(status_csv, index=False, encoding="utf-8-sig")

    readme = f"""# MCC5 V6 metadata contract smoke

- status: `{status}`
- run_namespace: `{ns}`
- step: `{STEP}`
- paper_final_data: `false`
- inventory_csv: `{inventory_csv}`
- n_files: `{n_files}`
- sensor_ok_rate: `{sensor_ok_rate:.6f}`
- window_ok_rate: `{window_ok_rate:.6f}`
- metadata_complete_rate: `{metadata_complete_rate:.6f}`
- n_concepts_complete: `{concept_count}`

## Purpose

This step checks whether V6 can read raw-locked MCC5 files, verify file_key uniqueness, inspect raw-signal sensor columns, and verify window feasibility. It intentionally does not infer label or operating-state metadata. It does not train models and does not create final paper data.

## Required for next step

- unique file_key
- all files contain gearbox_vibration_x/y/z or accepted equivalents
- all files produce at least one window under the MCC5 contract
- label_8class, speed_condition, and load_condition are intentionally not inferred here; they must be supplied by an explicit MCC5 metadata adapter or locked metadata contract.

## Warnings

{os.linesep.join('- ' + w for w in warnings) if warnings else '- none'}
"""
    readme_md.write_text(readme, encoding="utf-8")
    write_output_hashes([file_meta_csv, column_audit_csv, summary_json, status_csv, readme_md], hashes_csv)

    print(f"status={status}")
    print(f"project_root={root}")
    print(f"run_namespace={ns}")
    print(f"step={STEP}")
    print("paper_final_data=false")
    print("dataset=MCC5")
    print(f"n_files={n_files}")
    print(f"n_unique_file_keys={n_unique_file_keys}")
    print(f"duplicate_file_key_count={duplicate_file_key_count}")
    print(f"main_sensors={','.join(sensors)}")
    print(f"window_size={window_size}")
    print(f"step_size={step_size}")
    print(f"n_sensor_ok={n_sensor_ok}")
    print(f"sensor_ok_rate={sensor_ok_rate:.6f}")
    print(f"n_window_ok={n_window_ok}")
    print(f"window_ok_rate={window_ok_rate:.6f}")
    print(f"n_metadata_complete={n_meta_complete}")
    print(f"metadata_complete_rate={metadata_complete_rate:.6f}")
    print(f"n_concepts_complete={concept_count}")
    print("metadata_adapter_required=true")
    print(f"file_meta_candidate_csv={file_meta_csv}")
    print(f"column_audit_csv={column_audit_csv}")
    print(f"summary_json={summary_json}")
    print(f"status_csv={status_csv}")
    print(f"readme={readme_md}")
    if warnings:
        for w in warnings:
            print(f"warning={w}")


if __name__ == "__main__":
    main()
