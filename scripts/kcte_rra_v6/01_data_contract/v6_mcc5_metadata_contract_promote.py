#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V6 MCC5 metadata contract promoter for module-check/pre-experiment.

Purpose:
- Do NOT infer labels from filename/path.
- Import an explicit MCC5 metadata contract candidate into V6 only after raw-file matching and completeness checks.
- Optionally merge fixed split assignments.
- Mark outputs as paper_final_data=false and module_check_pre_experiment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

RUN_ROLE = "module_check_pre_experiment"
PAPER_FINAL_DATA = False
DATASET = "MCC5"
STEP = "01d_mcc5_metadata_contract_promote"

ID_COL_CANDIDATES = ["file_key", "relative_path", "source_path", "file_name", "filename", "basename"]
REQUIRED_META_COLS = ["label_8class", "speed_condition", "load_condition"]
SPLIT_COL_CANDIDATES = ["effective_split", "split", "fixed_split"]
FORBIDDEN_SOURCE_PARTS = {"outputs", "experiments", "archive", "archives", "old_outputs", "cache", "cached", "deprecated"}


def norm_key(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    return s.lower()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_csv_smart(path: Path) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def path_guard(path: Path, root: Path, allow_v5_metadata_contract: bool = True) -> Dict[str, Any]:
    try:
        rel = path.resolve().relative_to(root.resolve())
    except Exception:
        rel = Path(str(path))
    parts = {p.lower() for p in rel.parts}
    hits = sorted(parts & FORBIDDEN_SOURCE_PARTS)
    is_v5_data_contract = "data" in parts and "kcte_rra_v5" in parts and "mcc5" in parts
    allowed = (not hits) and (allow_v5_metadata_contract or "kcte_rra_v5" not in parts or is_v5_data_contract)
    return {
        "path": str(path),
        "relative_path": str(rel),
        "forbidden_token_hits": hits,
        "is_v5_data_contract_candidate": bool(is_v5_data_contract),
        "allowed": bool(allowed),
    }


def find_present_cols(df: pd.DataFrame, candidates: Iterable[str]) -> List[str]:
    cols_lower = {c.lower(): c for c in df.columns}
    out: List[str] = []
    for c in candidates:
        if c in df.columns:
            out.append(c)
        elif c.lower() in cols_lower:
            out.append(cols_lower[c.lower()])
    seen = []
    for c in out:
        if c not in seen:
            seen.append(c)
    return seen


def best_match(raw: pd.DataFrame, src: pd.DataFrame) -> Tuple[str, str, float, pd.DataFrame, pd.DataFrame]:
    raw_cols = find_present_cols(raw, ID_COL_CANDIDATES)
    src_cols = find_present_cols(src, ID_COL_CANDIDATES)
    if not raw_cols or not src_cols:
        raise ValueError(f"No usable ID columns. raw={raw_cols}, src={src_cols}")

    records: List[Dict[str, Any]] = []
    best = None
    best_cov = -1.0
    best_pair = ("", "")
    best_src = None

    raw_base = raw.copy()
    raw_base["__raw_row_id__"] = range(len(raw_base))

    for rc in raw_cols:
        raw_tmp = raw_base.copy()
        raw_tmp["__match_key__"] = raw_tmp[rc].map(norm_key)
        raw_tmp = raw_tmp[raw_tmp["__match_key__"] != ""].copy()
        for sc in src_cols:
            src_tmp = src.copy()
            src_tmp["__match_key__"] = src_tmp[sc].map(norm_key)
            src_tmp = src_tmp[src_tmp["__match_key__"] != ""].copy()
            src_tmp = src_tmp.drop_duplicates("__match_key__", keep="first")
            merged = raw_tmp[["__raw_row_id__", "__match_key__"]].merge(
                src_tmp[["__match_key__"]], on="__match_key__", how="left", indicator=True
            )
            cov = float((merged["_merge"] == "both").mean()) if len(raw_base) else 0.0
            records.append({"raw_id_col": rc, "source_id_col": sc, "match_rate": cov})
            if cov > best_cov:
                best_cov = cov
                best_pair = (rc, sc)
                best_src = src_tmp

    match_report = pd.DataFrame(records).sort_values(["match_rate", "raw_id_col", "source_id_col"], ascending=[False, True, True])
    if best_src is None:
        raise RuntimeError("Internal matching error")
    return best_pair[0], best_pair[1], best_cov, best_src, match_report


def merge_source(raw: pd.DataFrame, src: pd.DataFrame, suffix: str) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    rc, sc, cov, src_unique, match_report = best_match(raw, src)
    raw2 = raw.copy()
    raw2["__match_key__"] = raw2[rc].map(norm_key)
    src2 = src_unique.copy()
    # Prefix non-key source columns to avoid accidental overwrite, then rename wanted later.
    keep_cols = ["__match_key__"] + [c for c in src2.columns if c != "__match_key__"]
    merged = raw2.merge(src2[keep_cols], on="__match_key__", how="left", suffixes=("", f"__{suffix}"))
    info = {
        "raw_id_col": rc,
        "source_id_col": sc,
        "match_rate": cov,
        "n_raw_rows": int(len(raw)),
        "n_matched_rows": int(round(cov * len(raw))),
        "source_unique_keys": int(src_unique["__match_key__"].nunique()),
    }
    return merged, info, match_report


def choose_col(df: pd.DataFrame, name: str, suffix: str = "") -> Optional[str]:
    candidates = [name]
    if suffix:
        candidates.append(f"{name}__{suffix}")
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    # Also support duplicate suffixes from pandas like _x/_y or .1 not typical here
    for c in df.columns:
        if c.lower().startswith(name.lower()):
            return c
    return None



def choose_source_col(df: pd.DataFrame, name: str, suffix: str = "") -> Optional[str]:
    """Choose a column that should come from an explicit source table.

    When raw_candidate already has placeholder columns such as label_8class,
    pandas merge creates source columns like label_8class__meta.  For metadata
    promotion we must prefer the suffixed source column, otherwise empty raw
    placeholders make metadata_complete_rate become zero despite a perfect match.
    """
    candidates: List[str] = []
    if suffix:
        candidates.append(f"{name}__{suffix}")
    candidates.append(name)

    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]

    # Robust fallback for pandas-generated variants.
    wanted_prefixes = []
    if suffix:
        wanted_prefixes.append(f"{name}__{suffix}".lower())
    wanted_prefixes.append(name.lower())
    for prefix in wanted_prefixes:
        for c in df.columns:
            if c.lower().startswith(prefix):
                return c
    return None

def clean_value_series(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip()
    out = out.mask(out.isin(["", "<NA>", "nan", "None", "NaN"]))
    return out


def output_hashes(paths: Dict[str, Path], hash_path: Path) -> None:
    rows = []
    for name, p in paths.items():
        if p == hash_path:
            continue
        rows.append({
            "name": name,
            "path": str(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "sha256": sha256_file(p) if p.exists() else "",
        })
    pd.DataFrame(rows).to_csv(hash_path, index=False, encoding="utf-8-sig")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--run_namespace", default="kcte_rra_v6")
    ap.add_argument("--raw_candidate", default="")
    ap.add_argument("--metadata_source", default="")
    ap.add_argument("--split_source", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    ns = args.run_namespace
    raw_candidate = Path(args.raw_candidate) if args.raw_candidate else root / "data" / ns / "MCC5" / "01_metadata_contract_smoke" / "mcc5_file_meta_candidate.csv"
    metadata_source = Path(args.metadata_source) if args.metadata_source else root / "data" / "kcte_rra_v5" / "MCC5" / "01_metadata" / "metadata.csv"
    split_source = Path(args.split_source) if args.split_source else root / "data" / "kcte_rra_v5" / "MCC5" / "02_splits" / "fixed_split_assignments.csv"

    out_data = root / "data" / ns / "MCC5" / "01d_metadata_contract"
    out_outputs = root / "outputs" / ns / "MCC5" / "01d_metadata_contract"
    ledger = root / "ledger" / ns
    for p in [out_data, out_outputs, ledger]:
        p.mkdir(parents=True, exist_ok=True)

    for p in [raw_candidate, metadata_source]:
        if not p.exists():
            raise FileNotFoundError(str(p))

    metadata_guard = path_guard(metadata_source, root)
    split_guard = path_guard(split_source, root) if split_source.exists() else {"path": str(split_source), "exists": False, "allowed": False}
    if not metadata_guard["allowed"]:
        raise ValueError(f"metadata_source path blocked: {metadata_guard}")
    if split_source.exists() and not split_guard["allowed"]:
        raise ValueError(f"split_source path blocked: {split_guard}")

    raw = read_csv_smart(raw_candidate)
    meta = read_csv_smart(metadata_source)
    merged, meta_match_info, meta_match_report = merge_source(raw, meta, suffix="meta")

    contract = pd.DataFrame()
    # Preserve core raw observed columns if present.
    for c in ["file_key", "file_name", "relative_path", "source_path", "n_rows", "sensor_ok", "window_ok", "n_windows"]:
        col = choose_col(merged, c)
        if col is not None:
            contract[c] = merged[col]

    if "file_key" not in contract.columns:
        # Create stable key from relative_path, else file_name.
        src_col = "relative_path" if "relative_path" in contract.columns else "file_name"
        contract.insert(0, "file_key", contract[src_col].astype(str))

    for c in REQUIRED_META_COLS:
        col = choose_source_col(merged, c, suffix="meta")
        if col is None:
            contract[c] = pd.NA
        else:
            contract[c] = clean_value_series(merged[col])

    split_match_info = None
    split_match_report = pd.DataFrame()
    if split_source.exists():
        split_df = read_csv_smart(split_source)
        split_merged, split_match_info, split_match_report = merge_source(raw, split_df, suffix="split")
        split_col = None
        for c in SPLIT_COL_CANDIDATES:
            split_col = choose_source_col(split_merged, c, suffix="split")
            if split_col is not None:
                break
        if split_col is not None:
            contract["effective_split"] = clean_value_series(split_merged[split_col])
    if "effective_split" not in contract.columns:
        # fall back to metadata source if it has a split
        for c in SPLIT_COL_CANDIDATES:
            col = choose_source_col(merged, c, suffix="meta")
            if col is not None:
                contract["effective_split"] = clean_value_series(merged[col])
                break
    if "effective_split" not in contract.columns:
        contract["effective_split"] = pd.NA

    contract["label_speed_load"] = (
        contract["label_8class"].astype("string") + "|" +
        contract["speed_condition"].astype("string") + "|" +
        contract["load_condition"].astype("string")
    )
    contract["metadata_source"] = str(metadata_source.relative_to(root) if metadata_source.is_relative_to(root) else metadata_source)
    contract["split_source"] = str(split_source.relative_to(root) if split_source.exists() and split_source.is_relative_to(root) else split_source)
    contract["metadata_adapter"] = "explicit_contract_import_no_generic_label_inference"
    contract["experiment_role"] = RUN_ROLE
    contract["paper_final_data"] = PAPER_FINAL_DATA

    # Validation
    n_files = int(len(contract))
    duplicate_file_key_count = int(contract["file_key"].astype(str).duplicated().sum())
    required_complete = contract[REQUIRED_META_COLS].notna().all(axis=1)
    split_complete = contract["effective_split"].notna()
    complete_rate = float(required_complete.mean()) if n_files else 0.0
    split_complete_rate = float(split_complete.mean()) if n_files else 0.0
    n_concepts = int(contract.loc[required_complete, "label_speed_load"].nunique())
    split_counts = contract["effective_split"].value_counts(dropna=False).to_dict()
    label_counts = contract["label_8class"].value_counts(dropna=False).to_dict()
    speed_counts = contract["speed_condition"].value_counts(dropna=False).to_dict()
    load_counts = contract["load_condition"].value_counts(dropna=False).to_dict()

    status = "PASS" if (
        n_files == len(raw)
        and duplicate_file_key_count == 0
        and complete_rate == 1.0
        and split_complete_rate == 1.0
        and meta_match_info["match_rate"] == 1.0
        and (split_match_info is None or split_match_info["match_rate"] == 1.0)
    ) else "PARTIAL_OR_FAIL"

    paths: Dict[str, Path] = {
        "contract_csv": out_data / "mcc5_file_metadata_contract.csv",
        "concept_summary_csv": out_data / "mcc5_concept_summary.csv",
        "meta_match_report_csv": out_data / "mcc5_metadata_match_report.csv",
        "split_match_report_csv": out_data / "mcc5_split_match_report.csv",
        "summary_json": out_outputs / "mcc5_metadata_contract_summary.json",
        "status_csv": ledger / "mcc5_01d_metadata_contract_status.csv",
        "readme_md": ledger / "MCC5_01d_metadata_contract_README.md",
        "output_hashes_csv": out_outputs / "mcc5_01d_metadata_contract_output_hashes.csv",
    }

    contract.to_csv(paths["contract_csv"], index=False, encoding="utf-8-sig")
    concept_summary = (
        contract.groupby(["label_8class", "speed_condition", "load_condition", "label_speed_load"], dropna=False)
        .size().rename("n_files").reset_index().sort_values(["label_8class", "speed_condition", "load_condition"])
    )
    concept_summary.to_csv(paths["concept_summary_csv"], index=False, encoding="utf-8-sig")
    meta_match_report.to_csv(paths["meta_match_report_csv"], index=False, encoding="utf-8-sig")
    split_match_report.to_csv(paths["split_match_report_csv"], index=False, encoding="utf-8-sig")

    summary = {
        "status": status,
        "project_root": str(root),
        "run_namespace": ns,
        "step": STEP,
        "paper_final_data": PAPER_FINAL_DATA,
        "dataset": DATASET,
        "raw_candidate": str(raw_candidate),
        "metadata_source": str(metadata_source),
        "split_source": str(split_source),
        "metadata_source_guard": metadata_guard,
        "split_source_guard": split_guard,
        "n_files": n_files,
        "duplicate_file_key_count": duplicate_file_key_count,
        "metadata_match_info": meta_match_info,
        "split_match_info": split_match_info,
        "metadata_complete_rate": complete_rate,
        "split_complete_rate": split_complete_rate,
        "n_concepts": n_concepts,
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "speed_counts": {str(k): int(v) for k, v in speed_counts.items()},
        "load_counts": {str(k): int(v) for k, v in load_counts.items()},
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "notes": [
            "No generic label/speed/load inference was used.",
            "This is a V6 module-check/pre-experiment metadata contract, not final paper data.",
            "Source is reviewed as metadata/split contract candidate only; no outputs/experiments table is promoted.",
        ],
        "paths": {k: str(v) for k, v in paths.items()},
    }
    write_json(paths["summary_json"], summary)
    pd.DataFrame([{
        "status": status,
        "dataset": DATASET,
        "step": STEP,
        "n_files": n_files,
        "metadata_match_rate": meta_match_info["match_rate"],
        "split_match_rate": split_match_info["match_rate"] if split_match_info else None,
        "metadata_complete_rate": complete_rate,
        "split_complete_rate": split_complete_rate,
        "n_concepts": n_concepts,
        "contract_csv": str(paths["contract_csv"]),
        "summary_json": str(paths["summary_json"]),
    }]).to_csv(paths["status_csv"], index=False, encoding="utf-8-sig")

    readme = f"""# MCC5 V6 metadata contract promotion\n\nStatus: {status}\n\nThis step imports an explicit MCC5 metadata/split contract candidate into V6.\nIt does not infer label/speed/load from file names or paths.\n\n- paper_final_data: false\n- experiment_role: {RUN_ROLE}\n- metadata_source: `{metadata_source}`\n- split_source: `{split_source}`\n- n_files: {n_files}\n- metadata_complete_rate: {complete_rate:.6f}\n- split_complete_rate: {split_complete_rate:.6f}\n- n_concepts: {n_concepts}\n\nNext step only if PASS: build deterministic V6 selector/BSM smoke inputs from `mcc5_file_metadata_contract.csv`.\n"""
    paths["readme_md"].write_text(readme, encoding="utf-8")
    output_hashes(paths, paths["output_hashes_csv"])

    print(f"status={status}")
    print(f"project_root={root}")
    print(f"run_namespace={ns}")
    print(f"step={STEP}")
    print(f"paper_final_data={str(PAPER_FINAL_DATA).lower()}")
    print(f"dataset={DATASET}")
    print(f"n_files={n_files}")
    print(f"metadata_source={metadata_source}")
    print(f"metadata_match_rate={meta_match_info['match_rate']:.6f}")
    if split_match_info:
        print(f"split_source={split_source}")
        print(f"split_match_rate={split_match_info['match_rate']:.6f}")
    print(f"duplicate_file_key_count={duplicate_file_key_count}")
    print(f"metadata_complete_rate={complete_rate:.6f}")
    print(f"split_complete_rate={split_complete_rate:.6f}")
    print(f"n_concepts={n_concepts}")
    print(f"contract_csv={paths['contract_csv']}")
    print(f"summary_json={paths['summary_json']}")
    print(f"status_csv={paths['status_csv']}")
    print("note=no_generic_label_or_condition_inference_used")


if __name__ == "__main__":
    main()
