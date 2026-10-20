#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DATASET_DEFAULTS = {
    "Aalto": {
        "feature_csv": r"data\kcte_rra_v5\Aalto\05_feature_sets\main_acc_top3_v5_00M\C63_no_constant_time.csv",
        "split_csv": "",
        "label_candidates": ["label_detail", "label", "fault_label", "label_8class", "class_label"],
        "condition_candidates": [
            "speed_condition",
            "load_condition",
            "speed",
            "load",
            "torque",
            "rpm",
            "operating_condition",
            "condition_id",
            "condition",
        ],
        "preferred_conditions": ["speed_condition", "load_condition"],
        "known_bad_file_cols": ["file_key"],
    },
    "Paderborn": {
        "feature_csv": r"data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv",
        "split_csv": r"data\kcte_rra_v5\Paderborn\02_splits\paderborn_fixed_split_assignments.csv",
        "label_candidates": ["label_family4", "label", "fault_label", "label_detail", "label_8class"],
        "condition_candidates": [
            "condition_id",
            "speed_condition",
            "load_condition",
            "torque_condition",
            "load",
            "speed",
            "rpm",
            "operating_condition",
            "condition",
        ],
        "preferred_conditions": ["condition_id"],
        "known_bad_file_cols": [],
    },
}

FILE_COL_HINTS = [
    "record_id",
    "source_relative_path",
    "relative_path",
    "source_path",
    "file_path",
    "raw_path",
    "csv_path",
    "source_file",
    "raw_file",
    "file_name",
    "filename",
    "basename",
    "sample_id",
    "run_id",
    "signal_id",
    "bearing_code",
    "file_key",
]

SPLIT_COLS = ["effective_split", "fixed_split", "split", "data_split"]

META_NAME_PATTERNS = [
    "label",
    "fault",
    "class",
    "split",
    "condition",
    "speed",
    "load",
    "torque",
    "rpm",
    "file",
    "path",
    "record",
    "source",
    "bearing",
    "window",
    "index",
    "start",
    "end",
    "dataset",
    "sensor",
]


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(_safe_json(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_or_glob(root: Path, default_path: str, dataset: str) -> Optional[Path]:
    p = Path(default_path)
    if not p.is_absolute():
        p = (root / p).resolve()
    if p.exists():
        return p

    patterns = []
    if dataset == "Aalto":
        patterns = [
            "**/Aalto*/**/C63_no_constant_time.csv",
            "**/Aalto*/**/*C63*.csv",
        ]
    elif dataset == "Paderborn":
        patterns = [
            "**/Paderborn*/**/*C63*8192*.csv",
            "**/Paderborn*/**/*C63*.csv",
        ]

    hits = []
    for pat in patterns:
        hits.extend(root.glob(pat))
    hits = [x for x in hits if x.is_file()]
    if not hits:
        return None
    hits = sorted(hits, key=lambda x: (len(str(x)), str(x)))
    return hits[0].resolve()


def _detect_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _candidate_file_cols(df: pd.DataFrame) -> List[str]:
    cols = []
    for h in FILE_COL_HINTS:
        if h in df.columns:
            cols.append(h)

    for c in df.columns:
        lc = c.lower()
        if c in cols:
            continue
        if any(k in lc for k in ["file", "path", "record", "source", "bearing", "sample", "run", "signal"]):
            nunique = df[c].nunique(dropna=False)
            if 1 < nunique <= len(df):
                cols.append(c)

    # Include object-like columns with moderate/high uniqueness as fallback.
    for c in df.columns:
        if c in cols:
            continue
        nunique = df[c].nunique(dropna=False)
        if 1 < nunique <= len(df) and (df[c].dtype == "object" or nunique < min(len(df), 5000)):
            lc = c.lower()
            if not any(k in lc for k in ["label", "fault", "class", "condition", "speed", "load", "torque", "rpm", "split"]):
                cols.append(c)
    return cols


def _detect_conditions(df: pd.DataFrame, dataset: str, label_col: Optional[str]) -> List[str]:
    defaults = DATASET_DEFAULTS[dataset]
    out = []
    for c in defaults["preferred_conditions"]:
        if c in df.columns:
            out.append(c)
    for c in defaults["condition_candidates"]:
        if c in df.columns and c not in out and c != label_col:
            # Keep only likely categorical/condition columns.
            nunique = df[c].nunique(dropna=False)
            if 1 < nunique <= 100:
                out.append(c)
    return out


def _feature_columns(df: pd.DataFrame, file_col: Optional[str], label_col: Optional[str], split_col: Optional[str], condition_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    meta_cols = set(condition_cols)
    for c in [file_col, label_col, split_col, "effective_split", "fixed_split", "split", "data_split"]:
        if c:
            meta_cols.add(c)
    for c in df.columns:
        lc = c.lower()
        if any(p in lc for p in META_NAME_PATTERNS):
            meta_cols.add(c)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    canonical = [c for c in numeric_cols if "__time__" in c or "__wpt__" in c]
    numeric_nonmeta = [c for c in numeric_cols if c not in meta_cols]
    return canonical, numeric_nonmeta


def _merge_split_if_needed(df: pd.DataFrame, split_csv: Optional[Path], file_candidates: Sequence[str]) -> Tuple[pd.DataFrame, Optional[str], Optional[str], str]:
    split_col = _detect_col(df, SPLIT_COLS)
    if split_col:
        if split_col != "effective_split":
            df = df.copy()
            df["effective_split"] = df[split_col].astype(str)
            return df, "effective_split", None, "feature_table"
        return df, split_col, None, "feature_table"

    if split_csv is None or not split_csv.exists():
        return df, None, None, "missing"

    split_df = pd.read_csv(split_csv)
    split_col_raw = _detect_col(split_df, SPLIT_COLS)
    if not split_col_raw:
        return df, None, None, "split_csv_no_split_col"

    # Try same key.
    merge_key = None
    for c in file_candidates:
        if c in df.columns and c in split_df.columns:
            merge_key = c
            break
    if merge_key is None and "bearing_code" in df.columns and "bearing_code" in split_df.columns:
        merge_key = "bearing_code"

    if merge_key is None:
        return df, None, None, "split_csv_no_merge_key"

    split_use = split_df[[merge_key, split_col_raw]].drop_duplicates(merge_key).rename(columns={split_col_raw: "effective_split"})
    merged = df.merge(split_use, on=merge_key, how="left", validate="many_to_one")
    if merged["effective_split"].isna().any():
        return merged, "effective_split", merge_key, "split_csv_merge_with_missing"
    return merged, "effective_split", merge_key, "split_csv"


def _evaluate_file_col(
    df: pd.DataFrame,
    file_col: str,
    stable_cols: Sequence[str],
    split_col: Optional[str],
    known_bad: Sequence[str],
) -> Dict[str, Any]:
    g = df.groupby(file_col, dropna=False)
    n_groups = int(g.ngroups)
    n_rows = int(len(df))
    rows_per_group = g.size()
    bad_cols = []
    max_nunique = {}
    for c in stable_cols:
        if c not in df.columns:
            continue
        nun = g[c].nunique(dropna=False)
        mx = int(nun.max()) if len(nun) else 0
        max_nunique[c] = mx
        if mx > 1:
            bad_cols.append(c)

    bad_groups = []
    if bad_cols:
        mask = pd.Series(False, index=rows_per_group.index)
        for c in bad_cols:
            nun = g[c].nunique(dropna=False)
            mask = mask | (nun > 1)
        bad_groups = [str(x) for x in mask[mask].index[:20].tolist()]

    split_values = []
    if split_col and split_col in df.columns:
        split_values = sorted(df[split_col].astype(str).unique().tolist())

    unique_ratio = n_groups / max(n_rows, 1)
    median_rows = float(rows_per_group.median()) if len(rows_per_group) else np.nan
    max_rows = int(rows_per_group.max()) if len(rows_per_group) else 0

    # Score: stable first, then not known-bad, then more groups, then reasonable rows/group.
    stable = len(bad_cols) == 0
    score = 0.0
    if stable:
        score += 1000
    if file_col in known_bad:
        score -= 500
    score += min(n_groups, 10000) / 10
    if median_rows >= 1:
        score += max(0, 50 - abs(median_rows - 1))
    if unique_ratio < 0.01:
        score -= 100

    return {
        "file_col": file_col,
        "n_rows": n_rows,
        "n_file_groups": n_groups,
        "unique_ratio": unique_ratio,
        "median_rows_per_file": median_rows,
        "max_rows_per_file": max_rows,
        "stable": stable,
        "unstable_cols": ",".join(bad_cols),
        "max_nunique_by_stable_col": json.dumps(max_nunique, ensure_ascii=False),
        "bad_group_examples": ";".join(bad_groups),
        "known_bad_name": file_col in known_bad,
        "split_values_seen": ",".join(split_values),
        "score": score,
    }


def _split_profile(df: pd.DataFrame, file_col: Optional[str], label_col: Optional[str], condition_cols: Sequence[str], split_col: Optional[str]) -> pd.DataFrame:
    if not split_col or split_col not in df.columns:
        return pd.DataFrame([{"status": "missing_split"}])
    rows = []
    for split, g in df.groupby(split_col, dropna=False):
        row = {
            "split": str(split),
            "n_rows": int(len(g)),
            "n_files": int(g[file_col].nunique()) if file_col else np.nan,
            "n_labels": int(g[label_col].nunique()) if label_col else np.nan,
        }
        for c in condition_cols:
            row[f"n_{c}"] = int(g[c].nunique()) if c in g.columns else np.nan
        if label_col and all(c in g.columns for c in condition_cols):
            row["n_label_condition_concepts"] = int(g[[label_col, *condition_cols]].drop_duplicates().shape[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _label_condition_profile(df: pd.DataFrame, file_col: Optional[str], label_col: Optional[str], condition_cols: Sequence[str], split_col: Optional[str]) -> pd.DataFrame:
    if not file_col or not label_col or not split_col or not all(c in df.columns for c in condition_cols):
        return pd.DataFrame()
    group_cols = [split_col, label_col] + list(condition_cols)
    rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(["split", "label", *condition_cols], [str(x) for x in key]))
        row["n_files"] = int(g[file_col].nunique())
        row["n_rows"] = int(len(g))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "label", *condition_cols])


def _audit_dataset(root: Path, dataset: str, out_dir: Path) -> Dict[str, Any]:
    defaults = DATASET_DEFAULTS[dataset]
    feature_csv = _resolve_or_glob(root, defaults["feature_csv"], dataset)
    if feature_csv is None:
        raise FileNotFoundError(f"{dataset}: cannot find feature_csv. default={defaults['feature_csv']}")

    split_csv = None
    if defaults["split_csv"]:
        p = Path(defaults["split_csv"])
        if not p.is_absolute():
            p = (root / p).resolve()
        if p.exists():
            split_csv = p
        else:
            hits = sorted(root.glob(f"**/{dataset}*/**/*split*.csv"))
            split_csv = hits[0].resolve() if hits else None

    df_raw = pd.read_csv(feature_csv)
    label_col = _detect_col(df_raw, defaults["label_candidates"])
    initial_candidates = _candidate_file_cols(df_raw)
    df, split_col, split_merge_key, split_source = _merge_split_if_needed(df_raw, split_csv, initial_candidates)
    condition_cols = _detect_conditions(df, dataset, label_col)

    stable_cols = []
    for c in [label_col, split_col, *condition_cols]:
        if c and c in df.columns and c not in stable_cols:
            stable_cols.append(c)

    candidates = _candidate_file_cols(df)
    candidate_rows = []
    for c in candidates:
        try:
            candidate_rows.append(_evaluate_file_col(df, c, stable_cols, split_col, defaults["known_bad_file_cols"]))
        except Exception as exc:
            candidate_rows.append({"file_col": c, "error": str(exc), "score": -1e9, "stable": False})

    cand = pd.DataFrame(candidate_rows)
    if cand.empty:
        raise ValueError(f"{dataset}: no candidate file columns found.")
    cand = cand.sort_values(["stable", "score", "n_file_groups"], ascending=[False, False, False])

    stable_cand = cand.loc[cand["stable"].eq(True)].copy()
    if stable_cand.empty:
        recommended_file_col = None
        recommendation_status = "FAIL_NO_STABLE_FILE_COL"
    else:
        recommended_file_col = str(stable_cand.iloc[0]["file_col"])
        recommendation_status = "PASS"

    canonical_features, numeric_features = _feature_columns(df, recommended_file_col, label_col, split_col, condition_cols)
    if len(canonical_features) == 63:
        recommended_features = canonical_features
        feature_status = "PASS_CANONICAL_63"
    elif len(numeric_features) == 63:
        recommended_features = numeric_features
        feature_status = "PASS_NUMERIC_NONMETA_63"
    elif len(canonical_features) >= 63:
        recommended_features = canonical_features[:63]
        feature_status = f"REVIEW_CANONICAL_{len(canonical_features)}_TAKE_FIRST63"
    else:
        recommended_features = numeric_features
        feature_status = f"REVIEW_NUMERIC_NONMETA_{len(numeric_features)}"

    split_prof = _split_profile(df, recommended_file_col, label_col, condition_cols, split_col)
    concept_prof = _label_condition_profile(df, recommended_file_col, label_col, condition_cols, split_col)

    dataset_out = out_dir / dataset
    dataset_out.mkdir(parents=True, exist_ok=True)

    paths = {
        "candidate_file_col_stability": dataset_out / "01_candidate_file_col_stability.csv",
        "split_profile": dataset_out / "02_split_profile.csv",
        "label_condition_profile": dataset_out / "03_label_condition_profile.csv",
        "column_inventory": dataset_out / "04_column_inventory.csv",
        "recommended_config": dataset_out / "05_recommended_config.json",
    }

    cand.to_csv(paths["candidate_file_col_stability"], index=False, encoding="utf-8-sig")
    split_prof.to_csv(paths["split_profile"], index=False, encoding="utf-8-sig")
    concept_prof.to_csv(paths["label_condition_profile"], index=False, encoding="utf-8-sig")

    inv = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "nunique": [int(df[c].nunique(dropna=False)) for c in df.columns],
        "is_numeric": [bool(pd.api.types.is_numeric_dtype(df[c])) for c in df.columns],
        "is_recommended_feature": [c in set(recommended_features) for c in df.columns],
    })
    inv.to_csv(paths["column_inventory"], index=False, encoding="utf-8-sig")

    config = {
        "dataset": dataset,
        "status": recommendation_status,
        "feature_status": feature_status,
        "feature_csv": str(feature_csv),
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": str(split_csv) if split_csv else "",
        "split_csv_sha256": _sha256_file(split_csv) if split_csv else "",
        "split_source": split_source,
        "split_merge_key": split_merge_key,
        "recommended_file_col": recommended_file_col,
        "recommended_label_col": label_col,
        "recommended_split_col": split_col,
        "recommended_condition_cols": condition_cols,
        "recommended_feature_cols_count": len(recommended_features),
        "recommended_feature_cols_preview": recommended_features[:10],
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_files": int(df[recommended_file_col].nunique()) if recommended_file_col else None,
        "n_labels": int(df[label_col].nunique()) if label_col else None,
        "n_conditions": {c: int(df[c].nunique()) for c in condition_cols if c in df.columns},
        "split_values": sorted(df[split_col].astype(str).unique().tolist()) if split_col else [],
        "train_pool_files": int(df.loc[df[split_col].astype(str).isin(["train_pool", "train"]), recommended_file_col].nunique()) if split_col and recommended_file_col else None,
        "val_files": int(df.loc[df[split_col].astype(str).eq("val"), recommended_file_col].nunique()) if split_col and recommended_file_col else None,
        "candidate_top5": cand.head(5).to_dict("records"),
        "paths": {k: str(v) for k, v in paths.items()},
    }
    _write_json(paths["recommended_config"], config)

    # Markdown report.
    report_lines = [
        f"# {dataset} external dataset contract audit",
        "",
        f"status = `{recommendation_status}`",
        f"feature_status = `{feature_status}`",
        "",
        "## Selected input",
        "",
        f"- feature_csv: `{feature_csv}`",
        f"- feature_csv_sha256: `{_sha256_file(feature_csv)}`",
        f"- split_csv: `{split_csv if split_csv else ''}`",
        f"- split_source: `{split_source}`",
        f"- split_merge_key: `{split_merge_key}`",
        "",
        "## Recommended config",
        "",
        f"- file_col: `{recommended_file_col}`",
        f"- label_col: `{label_col}`",
        f"- split_col: `{split_col}`",
        f"- condition_cols: `{condition_cols}`",
        f"- feature_cols_count: `{len(recommended_features)}`",
        "",
        "## Split profile",
        "",
        split_prof.to_markdown(index=False) if len(split_prof) else "_EMPTY_",
        "",
        "## Candidate file-column stability top 10",
        "",
        cand.head(10).to_markdown(index=False),
        "",
    ]
    (dataset_out / "README.md").write_text("\n".join(report_lines), encoding="utf-8")

    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--datasets", type=str, nargs="+", default=["Aalto", "Paderborn"])
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\external_support\main\audit\V7_05A_external_dataset_contract_audit",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = []
    for dataset in args.datasets:
        configs.append(_audit_dataset(root, dataset, out_dir))

    combined = {
        "step": "V7_05A_external_dataset_contract_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(root),
        "out_dir": str(out_dir),
        "datasets": args.datasets,
        "configs": configs,
        "all_pass": all(c["status"] == "PASS" for c in configs),
    }
    _write_json(out_dir / "recommended_external_configs.json", combined)

    summary_rows = []
    for c in configs:
        summary_rows.append({
            "dataset": c["dataset"],
            "status": c["status"],
            "feature_status": c["feature_status"],
            "file_col": c["recommended_file_col"],
            "label_col": c["recommended_label_col"],
            "split_col": c["recommended_split_col"],
            "condition_cols": "|".join(c["recommended_condition_cols"]),
            "n_rows": c["n_rows"],
            "n_files": c["n_files"],
            "train_pool_files": c["train_pool_files"],
            "val_files": c["val_files"],
            "feature_cols_count": c["recommended_feature_cols_count"],
            "feature_csv": c["feature_csv"],
            "split_source": c["split_source"],
            "split_merge_key": c["split_merge_key"],
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "00_external_dataset_audit_summary.csv", index=False, encoding="utf-8-sig")

    report = [
        "# V7_05A external dataset contract audit summary",
        "",
        summary.to_markdown(index=False),
        "",
        "## Decision rule",
        "",
        "- Only datasets with `status=PASS` and stable file_col should be used for external CBI/BSM validation.",
        "- If a previous script used an unstable file_col, do not continue training; patch the dataset spec first.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(report), encoding="utf-8")

    print("PASS: V7_05A external dataset contract audit completed.")
    print(f"out_dir={out_dir}")
    print(summary.to_string(index=False))
    print(f"recommended_config={out_dir / 'recommended_external_configs.json'}")


if __name__ == "__main__":
    main()
