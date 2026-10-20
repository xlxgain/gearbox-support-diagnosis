#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DEFAULT_FEATURE_CSV = r"data\kcte_rra_v5\Paderborn\04_features\paderborn_C63_native_time_wpt_w8192_s8192.csv"
DEFAULT_SPLIT_CSV = r"data\kcte_rra_v5\Paderborn\02_splits\paderborn_fixed_split_assignments.csv"
DEFAULT_05A_DIR = r"outputs\kcte_rra_v7\external_support\main\results\V7_05A_external_crossplatform_cbi_2budget_3clf\Paderborn"
DEFAULT_05B_DIR = r"outputs\kcte_rra_v7\external_support\main\results\V7_05B_external_framework_evaluation_pack"

PRIMARY_SELECTORS = ["random_budget", "label_uniform_random", "cbi_lucf_v1"]
PAIR_SELECTORS = [("random_budget", "label_uniform_random"), ("label_uniform_random", "cbi_lucf_v1")]

LOWER_BETTER = {
    "bsm0_rate",
    "support0_reachable_rate",
    "lowcov_le1_rate",
    "lowcov_le2_rate",
    "density_risk_a1p0",
    "n_wrong_files",
    "label_count_range",
}
HIGHER_BETTER = {
    "file_acc",
    "file_macro_f1",
    "file_balanced_acc",
    "file_gmean",
    "window_acc",
    "window_macro_f1",
    "window_balanced_acc",
    "window_gmean",
    "mean_support_count",
    "support_ge3_rate",
}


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe_json(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def _output_hashes(paths: Mapping[str, Path]) -> pd.DataFrame:
    rows = []
    for name, path in paths.items():
        rows.append({
            "name": name,
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": int(path.stat().st_size) if path.exists() and path.is_file() else 0,
            "sha256": _sha256_file(path),
        })
    return pd.DataFrame(rows)


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = (root / path).resolve()
    return path


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    return pd.read_csv(path)


def _detect_col(df: pd.DataFrame, candidates: Sequence[str], role: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot detect {role}; candidates={list(candidates)}; columns={list(df.columns[:80])}")


def _detect_split_col(df: pd.DataFrame) -> str:
    return _detect_col(df, ["effective_split", "fixed_split", "split", "data_split"], "split_col")


def _load_feature_and_split(feature_csv: Path, split_csv: Path) -> Tuple[pd.DataFrame, str, str, str, str, List[str]]:
    feat = _read_csv(feature_csv, "Paderborn feature_csv")
    file_col = _detect_col(feat, ["record_id", "file_key", "relative_path", "source_relative_path"], "file_col")
    label_col = _detect_col(feat, ["label_family4", "label", "fault_label"], "label_col")
    condition_col = _detect_col(feat, ["condition_id", "speed_condition", "load_condition", "operating_condition"], "condition_col")

    split_col = None
    for c in ["effective_split", "fixed_split", "split", "data_split"]:
        if c in feat.columns:
            split_col = c
            break

    if split_col is None:
        split_df = _read_csv(split_csv, "Paderborn split_csv")
        split_col_raw = _detect_split_col(split_df)
        merge_key = None
        for c in ["record_id", "file_key", "relative_path", "source_relative_path", "bearing_code"]:
            if c in feat.columns and c in split_df.columns:
                merge_key = c
                break
        if merge_key is None:
            raise ValueError("Cannot merge split_csv: no common record/file/bearing key.")
        split_use = split_df[[merge_key, split_col_raw]].drop_duplicates(merge_key).rename(columns={split_col_raw: "effective_split"})
        feat = feat.merge(split_use, on=merge_key, how="left", validate="many_to_one")
        if feat["effective_split"].isna().any():
            bad = feat.loc[feat["effective_split"].isna(), [file_col, merge_key]].head(10).to_dict("records")
            raise ValueError(f"Missing split after merge. examples={bad}")
        split_col = "effective_split"
    else:
        if split_col != "effective_split":
            feat["effective_split"] = feat[split_col].astype(str)
            split_col = "effective_split"

    meta_names = {
        file_col, label_col, condition_col, split_col, "effective_split", "fixed_split", "split", "data_split",
        "bearing_code", "label_code32", "label_detail", "label", "fault_label",
        "dataset", "source_relative_path", "relative_path", "file_key", "record_id",
        "window_index", "window_start", "window_end", "start", "end",
    }
    numeric_cols = [c for c in feat.columns if pd.api.types.is_numeric_dtype(feat[c])]
    canonical = [c for c in numeric_cols if "__time__" in c or "__wpt__" in c]
    if len(canonical) == 63:
        feature_cols = canonical
    else:
        nonmeta = [c for c in numeric_cols if c not in meta_names and not any(k in c.lower() for k in ["label", "split", "condition", "file", "path", "record", "bearing", "window", "start", "end"])]
        feature_cols = nonmeta[:63] if len(nonmeta) >= 63 else nonmeta
    if len(feature_cols) != 63:
        raise ValueError(f"Expected 63 feature cols, got {len(feature_cols)}. examples={feature_cols[:10]}")

    feat[file_col] = feat[file_col].astype(str)
    feat[label_col] = feat[label_col].astype(str)
    feat[condition_col] = feat[condition_col].astype(str)
    feat[split_col] = feat[split_col].astype(str)
    return feat, file_col, label_col, condition_col, split_col, feature_cols


def _file_meta(feat: pd.DataFrame, file_col: str, label_col: str, condition_col: str, split_col: str) -> pd.DataFrame:
    cols = [file_col, split_col, label_col, condition_col]
    if "bearing_code" in feat.columns:
        cols.append("bearing_code")
    meta = feat[cols].drop_duplicates().copy()
    stable_cols = [split_col, label_col, condition_col] + (["bearing_code"] if "bearing_code" in meta.columns else [])
    nun = meta.groupby(file_col, dropna=False)[stable_cols].nunique(dropna=False)
    bad = nun[(nun > 1).any(axis=1)]
    if len(bad):
        examples = list(map(str, list(bad.index[:20])))
        raise ValueError(f"File metadata are not stable for file_col={file_col}. examples={examples}")
    return meta.drop_duplicates(file_col).reset_index(drop=True)


def _contract_audit(feat: pd.DataFrame, meta: pd.DataFrame, file_col: str, label_col: str, condition_col: str, split_col: str, feature_cols: List[str]) -> pd.DataFrame:
    rows = []
    def add(check: str, status: str, value: Any, expected: str, comment: str = "") -> None:
        rows.append({"check": check, "status": status, "value": value, "expected": expected, "comment": comment})

    add("file_col", "PASS" if file_col == "record_id" else "REVIEW", file_col, "record_id", "Paderborn should use record_id as file-level unit.")
    add("label_col", "PASS" if label_col == "label_family4" else "REVIEW", label_col, "label_family4", "")
    add("condition_col", "PASS" if condition_col == "condition_id" else "REVIEW", condition_col, "condition_id", "")
    add("feature_col_count", "PASS" if len(feature_cols) == 63 else "FAIL", len(feature_cols), "63", "")
    add("n_records", "PASS" if 2500 <= meta[file_col].nunique() <= 2600 else "REVIEW", int(meta[file_col].nunique()), "about 2559", "")
    split_counts = meta[split_col].value_counts(dropna=False).to_dict()
    add("split_values", "PASS" if {"train_pool", "val"}.issubset(set(meta[split_col].astype(str))) else "REVIEW", split_counts, "train_pool/val present", "")
    add("n_labels", "PASS" if meta[label_col].nunique() == 4 else "REVIEW", int(meta[label_col].nunique()), "4 label_family4 classes", "")
    add("n_conditions", "PASS" if meta[condition_col].nunique() == 4 else "REVIEW", int(meta[condition_col].nunique()), "4 condition_id levels", "")
    add("n_concepts", "PASS" if meta[[label_col, condition_col]].drop_duplicates().shape[0] == 16 else "REVIEW", int(meta[[label_col, condition_col]].drop_duplicates().shape[0]), "16 label_family4 × condition_id concepts", "")

    if "bearing_code" in meta.columns:
        by_split = {}
        for s, g in meta.groupby(split_col):
            by_split[str(s)] = set(g["bearing_code"].astype(str))
        overlaps = []
        splits = list(by_split.keys())
        for i, a in enumerate(splits):
            for b in splits[i + 1:]:
                inter = sorted(by_split[a] & by_split[b])
                overlaps.append({"pair": f"{a}|{b}", "n_overlap": len(inter), "examples": ";".join(inter[:5])})
        max_overlap = max([x["n_overlap"] for x in overlaps], default=0)
        add("bearing_code_disjoint", "PASS" if max_overlap == 0 else "FAIL", overlaps, "zero overlap between splits", "")
    else:
        add("bearing_code_disjoint", "REVIEW", "bearing_code missing", "bearing_code available and zero-overlap", "")

    return pd.DataFrame(rows)


def _split_concept_audit(meta: pd.DataFrame, file_col: str, label_col: str, condition_col: str, split_col: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_rows = []
    for split, g in meta.groupby(split_col, dropna=False):
        split_rows.append({
            "split": str(split),
            "n_files": int(g[file_col].nunique()),
            "n_labels": int(g[label_col].nunique()),
            "n_conditions": int(g[condition_col].nunique()),
            "n_label_condition_concepts": int(g[[label_col, condition_col]].drop_duplicates().shape[0]),
            "min_files_per_concept": int(g.groupby([label_col, condition_col])[file_col].nunique().min()),
            "median_files_per_concept": float(g.groupby([label_col, condition_col])[file_col].nunique().median()),
            "max_files_per_concept": int(g.groupby([label_col, condition_col])[file_col].nunique().max()),
        })
    split_profile = pd.DataFrame(split_rows)

    concept = meta.groupby([split_col, label_col, condition_col], dropna=False)[file_col].nunique().reset_index(name="n_files")
    concept = concept.rename(columns={split_col: "split", label_col: "label_family4", condition_col: "condition_id"})
    return split_profile, concept.sort_values(["split", "label_family4", "condition_id"])


def _normalize_bsm_by_run(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    aliases = {
        "bsm0_rate": ["support0_rate"],
        "density_risk_a1p0": ["density_risk_alpha_1", "density_risk_alpha_1p0", "density_bsm_alpha_1p0_mean"],
        "mean_support_count": ["support_mean", "same_concept_support_mean"],
    }
    for canonical, alts in aliases.items():
        if canonical not in out.columns:
            for a in alts:
                if a in out.columns:
                    out[canonical] = out[a]
                    break
    for c in ["fraction", "budget", "repeat_id", "seed"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if "budget" in out.columns:
        out["budget"] = out["budget"].astype(int)
    return out


def _bsm_saturation_summary(bsm_by_run: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_bsm_by_run(bsm_by_run)
    metric_cols = [c for c in [
        "bsm0_rate", "support0_reachable_rate", "support1_rate", "support2_rate", "support_ge3_rate",
        "lowcov_le1_rate", "lowcov_le2_rate", "mean_support_count", "density_risk_a1p0", "label_count_range"
    ] if c in df.columns]
    rows = []
    for key, g in df.groupby(["selector", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["selector", "fraction", "budget"], key))
        row["n_repeats"] = int(g["repeat_id"].nunique()) if "repeat_id" in g.columns else int(len(g))
        for c in metric_cols:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{c}_min"] = float(vals.min()) if len(vals) else np.nan
            row[f"{c}_max"] = float(vals.max()) if len(vals) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _selected_concept_profile(selected: pd.DataFrame, file_col: str, label_col: str, condition_col: str) -> pd.DataFrame:
    need = ["selector", "fraction", "budget", "repeat_id", "seed", file_col, label_col, condition_col]
    missing = [c for c in need if c not in selected.columns]
    if missing:
        raise ValueError(f"selected_assignments missing columns: {missing}")
    rows = []
    for key, g in selected.groupby(["selector", "fraction", "budget", "repeat_id", "seed"], dropna=False, sort=True):
        row = dict(zip(["selector", "fraction", "budget", "repeat_id", "seed"], key))
        counts = g.groupby([label_col, condition_col])[file_col].nunique()
        row["n_selected_files"] = int(g[file_col].nunique())
        row["n_selected_concepts"] = int(len(counts))
        row["min_selected_files_per_concept"] = int(counts.min()) if len(counts) else 0
        row["median_selected_files_per_concept"] = float(counts.median()) if len(counts) else np.nan
        row["max_selected_files_per_concept"] = int(counts.max()) if len(counts) else 0
        row["selected_concept_count_range"] = int(counts.max() - counts.min()) if len(counts) else 0
        row["n_zero_concepts_in_16"] = int(max(0, 16 - len(counts)))
        rows.append(row)
    return pd.DataFrame(rows)


def _selector_difference(selected: pd.DataFrame, file_col: str, label_col: str, condition_col: str) -> pd.DataFrame:
    rows = []
    idx_cols = ["fraction", "budget", "repeat_id", "seed"]
    for key, g in selected.groupby(idx_cols, dropna=False, sort=True):
        subsets = {}
        concepts = {}
        for selector, s in g.groupby("selector"):
            subsets[str(selector)] = set(s[file_col].astype(str))
            cc = s.groupby([label_col, condition_col])[file_col].nunique()
            concepts[str(selector)] = cc
        for left, right in PAIR_SELECTORS:
            if left not in subsets or right not in subsets:
                continue
            a, b = subsets[left], subsets[right]
            union = a | b
            inter = a & b
            row = dict(zip(idx_cols, key))
            row["left_selector"] = left
            row["right_selector"] = right
            row["jaccard_file_overlap"] = float(len(inter) / len(union)) if union else np.nan
            row["n_left_files"] = len(a)
            row["n_right_files"] = len(b)
            row["n_common_files"] = len(inter)
            row["n_changed_files"] = len(union - inter)

            ca = concepts[left]
            cb = concepts[right]
            all_idx = ca.index.union(cb.index)
            aa = ca.reindex(all_idx, fill_value=0)
            bb = cb.reindex(all_idx, fill_value=0)
            row["concept_count_l1_delta"] = float(np.abs(bb - aa).sum())
            row["concept_count_max_abs_delta"] = float(np.abs(bb - aa).max()) if len(all_idx) else 0.0
            row["left_n_zero_concepts"] = int((aa == 0).sum())
            row["right_n_zero_concepts"] = int((bb == 0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _find_file_predictions(paderborn_dir: Path) -> Optional[Path]:
    candidates = []
    for p in paderborn_dir.rglob("*file_predictions*.csv"):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        if {"selector", "classifier", "fraction", "budget", "repeat_id", "seed", "y_true", "y_pred"}.issubset(cols):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _compute_val_support_for_runs(
    selected: pd.DataFrame,
    val_meta: pd.DataFrame,
    *,
    file_col: str,
    label_col: str,
    condition_col: str,
) -> pd.DataFrame:
    val = val_meta[[file_col, label_col, condition_col]].drop_duplicates(file_col).copy()
    rows = []
    for key, g in selected.groupby(["selector", "fraction", "budget", "repeat_id", "seed"], dropna=False, sort=True):
        key_dict = dict(zip(["selector", "fraction", "budget", "repeat_id", "seed"], key))
        counts = g.groupby([label_col, condition_col])[file_col].nunique()
        vv = val.copy()
        tuples = pd.MultiIndex.from_frame(vv[[label_col, condition_col]])
        support = counts.reindex(tuples, fill_value=0).to_numpy()
        vv["same_concept_support"] = support.astype(int)
        vv["bsm0"] = (vv["same_concept_support"] == 0).astype(int)
        vv["support_bucket"] = pd.cut(
            vv["same_concept_support"],
            bins=[-1, 0, 1, 2, np.inf],
            labels=["support0", "support1", "support2", "support_ge3"],
        ).astype(str)
        vv["density_risk_a1p0"] = np.exp(-vv["same_concept_support"].astype(float))
        for k, v in key_dict.items():
            vv[k] = v
        rows.append(vv)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _failure_support_audit(
    file_predictions: pd.DataFrame,
    val_support: pd.DataFrame,
    *,
    file_col: str,
    label_col: str,
    condition_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fp = file_predictions.copy()
    if "file_key" in fp.columns:
        fp_file_col = "file_key"
    elif file_col in fp.columns:
        fp_file_col = file_col
    else:
        fp_file_col = _detect_col(fp, ["record_id", "relative_path", "source_relative_path"], "prediction_file_col")

    if "wrong" not in fp.columns:
        fp["wrong"] = (fp["y_true"].astype(str) != fp["y_pred"].astype(str)).astype(int)
    if "correct" not in fp.columns:
        fp["correct"] = 1 - fp["wrong"].astype(int)

    supp = val_support.rename(columns={file_col: fp_file_col})
    merge_cols = ["selector", "fraction", "budget", "repeat_id", "seed", fp_file_col]
    merged = fp.merge(
        supp[merge_cols + [label_col, condition_col, "same_concept_support", "bsm0", "support_bucket", "density_risk_a1p0"]],
        on=merge_cols,
        how="left",
        validate="many_to_one",
        suffixes=("", "_support"),
    )
    if merged["same_concept_support"].isna().any():
        miss = merged.loc[merged["same_concept_support"].isna(), merge_cols].head(10).to_dict("records")
        raise ValueError(f"Missing support merge for some file predictions. examples={miss}")

    bucket_rows = []
    for key, g in merged.groupby(["selector", "classifier", "fraction", "budget", "support_bucket"], dropna=False, sort=True):
        row = dict(zip(["selector", "classifier", "fraction", "budget", "support_bucket"], key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g[fp_file_col].nunique())
        row["wrong_rate"] = float(g["wrong"].mean())
        row["wrong_count"] = int(g["wrong"].sum())
        row["support_mean"] = float(pd.to_numeric(g["same_concept_support"], errors="coerce").mean())
        row["density_mean"] = float(pd.to_numeric(g["density_risk_a1p0"], errors="coerce").mean())
        bucket_rows.append(row)

    assoc_rows = []
    for key, g in merged.groupby(["selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["selector", "classifier", "fraction", "budget"], key))
        row["n_rows"] = int(len(g))
        row["wrong_rate"] = float(g["wrong"].mean())
        row["support_ge3_wrong_share"] = float(g.loc[g["wrong"].eq(1), "support_bucket"].eq("support_ge3").mean()) if g["wrong"].sum() > 0 else np.nan
        row["bsm0_wrong_share"] = float(g.loc[g["wrong"].eq(1), "bsm0"].eq(1).mean()) if g["wrong"].sum() > 0 else np.nan
        if g["wrong"].nunique() > 1 and pd.to_numeric(g["density_risk_a1p0"], errors="coerce").nunique() > 1:
            r, p = spearmanr(pd.to_numeric(g["density_risk_a1p0"], errors="coerce"), g["wrong"])
            row["spearman_density_vs_wrong"] = float(r)
            row["spearman_density_vs_wrong_p"] = float(p)
        else:
            row["spearman_density_vs_wrong"] = np.nan
            row["spearman_density_vs_wrong_p"] = np.nan
        assoc_rows.append(row)

    conf_rows = []
    for key, g in merged.groupby(["selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        labels = sorted(pd.concat([g["y_true"].astype(str), g["y_pred"].astype(str)]).unique().tolist())
        cm = confusion_matrix(g["y_true"].astype(str), g["y_pred"].astype(str), labels=labels)
        for i, yt in enumerate(labels):
            for j, yp in enumerate(labels):
                conf_rows.append({
                    "selector": key[0],
                    "classifier": key[1],
                    "fraction": key[2],
                    "budget": key[3],
                    "y_true": yt,
                    "y_pred": yp,
                    "count": int(cm[i, j]),
                })

    return pd.DataFrame(bucket_rows), pd.DataFrame(assoc_rows), pd.DataFrame(conf_rows)


def _file_level_features(feat: pd.DataFrame, file_col: str, label_col: str, condition_col: str, split_col: str, feature_cols: List[str]) -> pd.DataFrame:
    agg = feat.groupby(file_col, dropna=False)[feature_cols].mean().reset_index()
    meta = _file_meta(feat, file_col, label_col, condition_col, split_col)
    return meta.merge(agg, on=file_col, how="left", validate="one_to_one")


def _knn_feature_space_audit(
    feat_file: pd.DataFrame,
    selected: pd.DataFrame,
    val_meta: pd.DataFrame,
    file_predictions: Optional[pd.DataFrame],
    *,
    file_col: str,
    label_col: str,
    condition_col: str,
    split_col: str,
    feature_cols: List[str],
    k: int,
    max_runs: Optional[int],
) -> pd.DataFrame:
    val = feat_file.loc[feat_file[split_col].astype(str).eq("val")].copy()
    run_keys = selected[["selector", "fraction", "budget", "repeat_id", "seed"]].drop_duplicates().sort_values(
        ["selector", "fraction", "budget", "repeat_id", "seed"]
    )
    if max_runs is not None and max_runs > 0:
        run_keys = run_keys.head(max_runs)

    pred_key = None
    pred = None
    if file_predictions is not None and not file_predictions.empty:
        pred = file_predictions.copy()
        pred_key = "file_key" if "file_key" in pred.columns else file_col if file_col in pred.columns else None
        if pred_key:
            if "wrong" not in pred.columns:
                pred["wrong"] = (pred["y_true"].astype(str) != pred["y_pred"].astype(str)).astype(int)

    rows = []
    for _, run in run_keys.iterrows():
        selector = run["selector"]
        fraction = float(run["fraction"])
        budget = int(run["budget"])
        repeat_id = int(run["repeat_id"])
        seed = int(run["seed"])
        sel_files = selected.loc[
            (selected["selector"].astype(str) == str(selector))
            & (selected["fraction"].astype(float) == fraction)
            & (selected["budget"].astype(int) == budget)
            & (selected["repeat_id"].astype(int) == repeat_id)
            & (selected["seed"].astype(int) == seed),
            file_col,
        ].astype(str).tolist()
        tr = feat_file.loc[feat_file[file_col].astype(str).isin(sel_files)].copy()
        if tr.empty or len(tr) < k:
            continue

        scaler = StandardScaler()
        Xtr = scaler.fit_transform(tr[feature_cols].to_numpy(dtype=float))
        Xva = scaler.transform(val[feature_cols].to_numpy(dtype=float))
        nn = NearestNeighbors(n_neighbors=min(k, len(tr)), metric="euclidean")
        nn.fit(Xtr)
        dist, ind = nn.kneighbors(Xva)

        tr_labels = tr[label_col].astype(str).to_numpy()
        tr_concepts = (tr[label_col].astype(str) + "|" + tr[condition_col].astype(str)).to_numpy()
        val_labels = val[label_col].astype(str).to_numpy()
        val_concepts = (val[label_col].astype(str) + "|" + val[condition_col].astype(str)).to_numpy()

        same_label_ratio = []
        same_concept_ratio = []
        mean_dist = []
        for i in range(len(val)):
            idx = ind[i]
            same_label_ratio.append(float((tr_labels[idx] == val_labels[i]).mean()))
            same_concept_ratio.append(float((tr_concepts[idx] == val_concepts[i]).mean()))
            mean_dist.append(float(dist[i].mean()))

        tmp = val[[file_col, label_col, condition_col]].copy()
        tmp["selector"] = selector
        tmp["fraction"] = fraction
        tmp["budget"] = budget
        tmp["repeat_id"] = repeat_id
        tmp["seed"] = seed
        tmp["knn_k"] = int(min(k, len(tr)))
        tmp["knn_same_label_ratio"] = same_label_ratio
        tmp["knn_same_concept_ratio"] = same_concept_ratio
        tmp["knn_mean_distance"] = mean_dist

        if pred is not None and pred_key:
            pp = pred.loc[
                (pred["selector"].astype(str) == str(selector))
                & (pred["fraction"].astype(float) == fraction)
                & (pred["budget"].astype(int) == budget)
                & (pred["repeat_id"].astype(int) == repeat_id)
                & (pred["seed"].astype(int) == seed)
            ].copy()
            pp = pp[[pred_key, "classifier", "wrong"]].drop_duplicates()
            tmp = tmp.rename(columns={file_col: pred_key}).merge(pp, on=pred_key, how="left").rename(columns={pred_key: file_col})
        rows.append(tmp)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _knn_summary(knn: pd.DataFrame) -> pd.DataFrame:
    if knn.empty:
        return pd.DataFrame()
    group_cols = ["selector", "fraction", "budget"]
    if "classifier" in knn.columns:
        group_cols.append("classifier")
    if "wrong" in knn.columns:
        group_cols.append("wrong")

    rows = []
    for key, g in knn.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        row["n_rows"] = int(len(g))
        for c in ["knn_same_label_ratio", "knn_same_concept_ratio", "knn_mean_distance"]:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _claim_gate(
    contract: pd.DataFrame,
    bsm_summary: pd.DataFrame,
    selected_profile: pd.DataFrame,
    selector_diff: pd.DataFrame,
    failure_assoc: pd.DataFrame,
    knn_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    contract_fail = contract.loc[contract["status"].eq("FAIL")]
    add(
        "Paderborn data contract is valid",
        "PASS" if contract_fail.empty else "FAIL",
        f"fail_checks={contract_fail['check'].tolist() if len(contract_fail) else []}",
        "If FAIL, stop using Paderborn result until data contract is fixed.",
    )

    sub = bsm_summary.loc[bsm_summary["selector"].isin(["label_uniform_random", "cbi_lucf_v1"])].copy()
    if len(sub) and "bsm0_rate_mean" in sub.columns and "density_risk_a1p0_mean" in sub.columns:
        bsm0_max = float(pd.to_numeric(sub["bsm0_rate_mean"], errors="coerce").max())
        dr_max = float(pd.to_numeric(sub["density_risk_a1p0_mean"], errors="coerce").max())
        add(
            "Paderborn is coverage-saturated under label-uniform/CBI at 20%/40%",
            "PASS" if bsm0_max <= 0.005 and dr_max <= 0.001 else "REVIEW",
            f"max BSM0={bsm0_max:.6g}; max density-risk={dr_max:.6g}",
            "Thresholds are audit thresholds, not tuned model parameters.",
        )
    else:
        add("Paderborn is coverage-saturated under label-uniform/CBI at 20%/40%", "REVIEW", "missing BSM summary columns", "")

    if len(selected_profile):
        med_min = selected_profile.loc[selected_profile["selector"].isin(["label_uniform_random", "cbi_lucf_v1"]), "min_selected_files_per_concept"].min()
        med_concepts = selected_profile.loc[selected_profile["selector"].isin(["label_uniform_random", "cbi_lucf_v1"]), "n_selected_concepts"].min()
        add(
            "Selected subsets cover all 16 dataset-native concepts",
            "PASS" if med_concepts >= 16 and med_min > 0 else "REVIEW",
            f"min n_selected_concepts={med_concepts}; min files per concept={med_min}",
            "This explains why BSM0 is near zero.",
        )

    diff = selector_diff.loc[selector_diff["left_selector"].eq("label_uniform_random") & selector_diff["right_selector"].eq("cbi_lucf_v1")]
    if len(diff):
        mean_l1 = float(pd.to_numeric(diff["concept_count_l1_delta"], errors="coerce").mean())
        max_abs = float(pd.to_numeric(diff["concept_count_max_abs_delta"], errors="coerce").mean())
        jacc = float(pd.to_numeric(diff["jaccard_file_overlap"], errors="coerce").mean())
        add(
            "CBI and label-uniform have limited concept-level room to differ",
            "PASS" if mean_l1 < 20 or max_abs <= 3 else "REVIEW",
            f"mean concept-count L1 delta={mean_l1:.3f}; mean max abs concept delta={max_abs:.3f}; mean file Jaccard={jacc:.3f}",
            "Large file changes can still occur, but the concept support landscape is already saturated.",
        )

    if len(failure_assoc):
        subfa = failure_assoc.loc[failure_assoc["selector"].isin(["label_uniform_random", "cbi_lucf_v1"])].copy()
        ge3 = pd.to_numeric(subfa["support_ge3_wrong_share"], errors="coerce")
        bsm0 = pd.to_numeric(subfa["bsm0_wrong_share"], errors="coerce")
        add(
            "Residual wrong files are mostly covered-support errors, not blind-spot errors",
            "PASS" if ge3.mean() >= 0.8 and bsm0.max() <= 0.01 else "REVIEW",
            f"mean wrong-share at support_ge3={ge3.mean():.3f}; max wrong-share at BSM0={bsm0.max():.3f}",
            "This supports feature-space/domain-shift residual interpretation.",
        )

    if len(knn_summary) and "wrong" in knn_summary.columns:
        wrong = knn_summary.loc[knn_summary["wrong"].eq(1)]
        corr = knn_summary.loc[knn_summary["wrong"].eq(0)]
        if len(wrong) and len(corr):
            wd = float(pd.to_numeric(wrong["knn_mean_distance_mean"], errors="coerce").mean())
            cd = float(pd.to_numeric(corr["knn_mean_distance_mean"], errors="coerce").mean())
            wl = float(pd.to_numeric(wrong["knn_same_label_ratio_mean"], errors="coerce").mean())
            cl = float(pd.to_numeric(corr["knn_same_label_ratio_mean"], errors="coerce").mean())
            add(
                "Feature-space audit is consistent with residual boundary/domain-shift errors",
                "PASS" if wd >= cd or wl <= cl else "DIRECTIONAL",
                f"wrong mean kNN distance={wd:.3f}, correct={cd:.3f}; wrong same-label ratio={wl:.3f}, correct={cl:.3f}",
                "This is descriptive, not causal proof.",
            )
    else:
        add(
            "Feature-space audit is available",
            "REVIEW",
            "kNN summary missing or not merged with wrong/correct labels",
            "Use --skip_knn only if runtime is a concern.",
        )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, bsm_summary: pd.DataFrame, failure_assoc: pd.DataFrame) -> None:
    text = f"""# V7_05C Paderborn saturation boundary audit

## Purpose

This audit checks whether the weak Paderborn CBI gain is caused by data/selection/metric errors or by a genuine coverage-saturation regime.

## Claim gate

{claim_gate.to_markdown(index=False)}

## Interpretation

If the audit passes, Paderborn should not be written as a failed external validation. It should be written as a coverage-saturation boundary case:

```text
Paderborn's dataset-native label_family4 × condition_id concept space is already nearly fully covered under 20%/40% budgets.
BSM0 and density-risk therefore approach zero after label-uniform sampling.
CBI-LUCF has little uncovered risk left to repair.
Residual errors should be attributed to feature-space ambiguity, bearing-code-disjoint domain shift, or intrinsic diagnosability limits rather than metadata coverage fracture.
```

## Manuscript role

```text
MCC5: coverage-fracture positive case.
Aalto: class/health imbalance + coverage repair case.
Paderborn: coverage-saturation negative-control / specificity case.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_05C_paderborn_saturation_boundary_audit

## 做什么

本步骤不重新训练。它审计 Paderborn 外部结果弱的原因，检查是否存在：

```text
1. 数据合同错误；
2. split / record_id / bearing-code-disjoint 错误；
3. C63 特征缺漏；
4. selected files 越界；
5. BSM 饱和；
6. label-uniform 与 CBI 没有足够 coverage 差异；
7. 残余错误是否主要发生在 support_ge3 的 covered files。
```

## 输入

```text
feature_csv = {manifest.get("feature_csv")}
split_csv = {manifest.get("split_csv")}
source_05A_paderborn_dir = {manifest.get("source_05a_paderborn_dir")}
```

## 输出

```text
01_data_contract_audit.csv
02_split_profile.csv
03_label_condition_concept_profile.csv
04_bsm_saturation_summary.csv
05_selected_concept_profile_by_run.csv
06_selector_difference_labeluniform_cbi.csv
07_val_support_by_run.csv
08_wrong_by_support_bucket.csv
09_wrong_support_association.csv
10_confusion_long.csv
11_knn_feature_space_audit.csv
12_knn_feature_space_summary.csv
13_paderborn_boundary_claim_gate.csv
14_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--feature_csv", type=str, default=DEFAULT_FEATURE_CSV)
    parser.add_argument("--split_csv", type=str, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--source_05a_paderborn_dir", type=str, default=DEFAULT_05A_DIR)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\external_support\main\audit\V7_05C_paderborn_saturation_boundary_audit",
    )
    parser.add_argument("--knn_k", type=int, default=5)
    parser.add_argument("--max_knn_runs", type=int, default=0, help="0 means all selector/fraction/repeat runs; use small number for smoke.")
    parser.add_argument("--skip_knn", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    feature_csv = Path(args.feature_csv)
    split_csv = Path(args.split_csv)
    source_dir = Path(args.source_05a_paderborn_dir)
    out_dir = Path(args.out_dir)
    if not feature_csv.is_absolute():
        feature_csv = (root / feature_csv).resolve()
    if not split_csv.is_absolute():
        split_csv = (root / split_csv).resolve()
    if not source_dir.is_absolute():
        source_dir = (root / source_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_path = source_dir / "01_selected_assignments.csv"
    bsm_by_run_path = source_dir / "03_bsm_by_run.csv"
    metric_by_run_path = source_dir / "06_metric_by_run_with_bsm.csv"

    selected = _read_csv(selected_path, "Paderborn selected assignments")
    bsm_by_run = _read_csv(bsm_by_run_path, "Paderborn BSM by run")
    metric_by_run = _read_csv(metric_by_run_path, "Paderborn metric by run with BSM")

    feat, file_col, label_col, condition_col, split_col, feature_cols = _load_feature_and_split(feature_csv, split_csv)
    meta = _file_meta(feat, file_col, label_col, condition_col, split_col)
    train_meta = meta.loc[meta[split_col].astype(str).isin(["train_pool", "train"])].copy()
    val_meta = meta.loc[meta[split_col].astype(str).eq("val")].copy()

    # Normalize selected columns if needed.
    if file_col not in selected.columns and "file_key" in selected.columns:
        selected = selected.rename(columns={"file_key": file_col})
    if label_col not in selected.columns and "label_family4" in selected.columns:
        selected = selected.rename(columns={"label_family4": label_col})
    if condition_col not in selected.columns and "condition_id" in selected.columns:
        selected = selected.rename(columns={"condition_id": condition_col})

    # Hard candidate-pool audit.
    selected_files = set(selected[file_col].astype(str))
    train_files = set(train_meta[file_col].astype(str))
    outside = sorted(selected_files - train_files)
    if outside:
        raise ValueError(f"Selected files outside train_pool/train candidate pool. n={len(outside)}, examples={outside[:20]}")

    contract = _contract_audit(feat, meta, file_col, label_col, condition_col, split_col, feature_cols)
    split_profile, concept_profile = _split_concept_audit(meta, file_col, label_col, condition_col, split_col)
    bsm_summary = _bsm_saturation_summary(bsm_by_run)
    selected_profile = _selected_concept_profile(selected, file_col, label_col, condition_col)
    selector_diff = _selector_difference(selected, file_col, label_col, condition_col)
    val_support = _compute_val_support_for_runs(selected, val_meta, file_col=file_col, label_col=label_col, condition_col=condition_col)

    file_pred_path = _find_file_predictions(source_dir)
    file_predictions = pd.read_csv(file_pred_path) if file_pred_path else pd.DataFrame()
    if file_pred_path:
        wrong_bucket, failure_assoc, confusion_long = _failure_support_audit(
            file_predictions,
            val_support,
            file_col=file_col,
            label_col=label_col,
            condition_col=condition_col,
        )
    else:
        wrong_bucket = pd.DataFrame()
        failure_assoc = pd.DataFrame()
        confusion_long = pd.DataFrame()

    if args.skip_knn:
        knn = pd.DataFrame()
        knn_sum = pd.DataFrame()
    else:
        feat_file = _file_level_features(feat, file_col, label_col, condition_col, split_col, feature_cols)
        knn = _knn_feature_space_audit(
            feat_file,
            selected,
            val_meta,
            file_predictions if not file_predictions.empty else None,
            file_col=file_col,
            label_col=label_col,
            condition_col=condition_col,
            split_col=split_col,
            feature_cols=feature_cols,
            k=int(args.knn_k),
            max_runs=None if int(args.max_knn_runs) <= 0 else int(args.max_knn_runs),
        )
        knn_sum = _knn_summary(knn)

    claim_gate = _claim_gate(contract, bsm_summary, selected_profile, selector_diff, failure_assoc, knn_sum)

    paths: Dict[str, Path] = {
        "data_contract_audit": out_dir / "01_data_contract_audit.csv",
        "split_profile": out_dir / "02_split_profile.csv",
        "label_condition_concept_profile": out_dir / "03_label_condition_concept_profile.csv",
        "bsm_saturation_summary": out_dir / "04_bsm_saturation_summary.csv",
        "selected_concept_profile_by_run": out_dir / "05_selected_concept_profile_by_run.csv",
        "selector_difference_labeluniform_cbi": out_dir / "06_selector_difference_labeluniform_cbi.csv",
        "val_support_by_run": out_dir / "07_val_support_by_run.csv",
        "wrong_by_support_bucket": out_dir / "08_wrong_by_support_bucket.csv",
        "wrong_support_association": out_dir / "09_wrong_support_association.csv",
        "confusion_long": out_dir / "10_confusion_long.csv",
        "knn_feature_space_audit": out_dir / "11_knn_feature_space_audit.csv",
        "knn_feature_space_summary": out_dir / "12_knn_feature_space_summary.csv",
        "paderborn_boundary_claim_gate": out_dir / "13_paderborn_boundary_claim_gate.csv",
        "key_claims": out_dir / "14_key_claims.md",
    }

    contract.to_csv(paths["data_contract_audit"], index=False, encoding="utf-8-sig")
    split_profile.to_csv(paths["split_profile"], index=False, encoding="utf-8-sig")
    concept_profile.to_csv(paths["label_condition_concept_profile"], index=False, encoding="utf-8-sig")
    bsm_summary.to_csv(paths["bsm_saturation_summary"], index=False, encoding="utf-8-sig")
    selected_profile.to_csv(paths["selected_concept_profile_by_run"], index=False, encoding="utf-8-sig")
    selector_diff.to_csv(paths["selector_difference_labeluniform_cbi"], index=False, encoding="utf-8-sig")
    val_support.to_csv(paths["val_support_by_run"], index=False, encoding="utf-8-sig")
    wrong_bucket.to_csv(paths["wrong_by_support_bucket"], index=False, encoding="utf-8-sig")
    failure_assoc.to_csv(paths["wrong_support_association"], index=False, encoding="utf-8-sig")
    confusion_long.to_csv(paths["confusion_long"], index=False, encoding="utf-8-sig")
    knn.to_csv(paths["knn_feature_space_audit"], index=False, encoding="utf-8-sig")
    knn_sum.to_csv(paths["knn_feature_space_summary"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["paderborn_boundary_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, bsm_summary, failure_assoc)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_05C_paderborn_saturation_boundary_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "feature_csv": feature_csv,
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": split_csv,
        "split_csv_sha256": _sha256_file(split_csv),
        "source_05a_paderborn_dir": source_dir,
        "selected_assignments": selected_path,
        "selected_assignments_sha256": _sha256_file(selected_path),
        "bsm_by_run": bsm_by_run_path,
        "bsm_by_run_sha256": _sha256_file(bsm_by_run_path),
        "metric_by_run": metric_by_run_path,
        "metric_by_run_sha256": _sha256_file(metric_by_run_path),
        "file_predictions": file_pred_path,
        "file_predictions_sha256": _sha256_file(file_pred_path) if file_pred_path else "",
        "out_dir": out_dir,
        "file_col": file_col,
        "label_col": label_col,
        "condition_col": condition_col,
        "split_col": split_col,
        "n_feature_cols": int(len(feature_cols)),
        "n_records": int(meta[file_col].nunique()),
        "n_train_pool_files": int(train_meta[file_col].nunique()),
        "n_val_files": int(val_meta[file_col].nunique()),
        "n_concepts_total": int(meta[[label_col, condition_col]].drop_duplicates().shape[0]),
        "selected_files_outside_train_pool": int(len(outside)),
        "knn_k": int(args.knn_k),
        "max_knn_runs": None if int(args.max_knn_runs) <= 0 else int(args.max_knn_runs),
        "skip_knn": bool(args.skip_knn),
        "claim_gate_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "claim_role": "Paderborn saturation boundary audit and negative-control validation",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "15_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_05C Paderborn saturation boundary audit completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}, label_col={label_col}, condition_col={condition_col}, split_col={split_col}")
    print(f"n_records={meta[file_col].nunique()}, n_train_pool={train_meta[file_col].nunique()}, n_val={val_meta[file_col].nunique()}")
    print(f"claim_gate={paths['paderborn_boundary_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
