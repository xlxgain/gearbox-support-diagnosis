#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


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


def _detect_col(df: pd.DataFrame, candidates: Sequence[str], role: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot detect {role}; tried {list(candidates)}; available={list(df.columns[:60])}")


def _detect_file_col(df: pd.DataFrame) -> str:
    return _detect_col(
        df,
        ["file_key", "record_id", "relative_path", "source_relative_path", "file_name", "filename"],
        "file_col",
    )


def _detect_split_col(df: pd.DataFrame) -> str:
    return _detect_col(df, ["effective_split", "fixed_split", "split", "data_split"], "split_col")


def _load_feature_and_split(feature_csv: Path, split_csv: Path) -> Tuple[pd.DataFrame, str, str, str]:
    feature_df = pd.read_csv(feature_csv)
    file_col = _detect_file_col(feature_df)
    label_col = _detect_col(feature_df, ["label_8class", "label", "fault_label"], "label_col")

    if "effective_split" in feature_df.columns:
        split_col = "effective_split"
    elif "fixed_split" in feature_df.columns:
        feature_df["effective_split"] = feature_df["fixed_split"].astype(str)
        split_col = "effective_split"
    else:
        split_df = pd.read_csv(split_csv)
        split_file_col = file_col if file_col in split_df.columns else _detect_file_col(split_df)
        raw_split_col = _detect_split_col(split_df)
        split_use = split_df[[split_file_col, raw_split_col]].drop_duplicates(split_file_col).copy()
        if split_file_col != file_col:
            split_use = split_use.rename(columns={split_file_col: file_col})
        split_use = split_use.rename(columns={raw_split_col: "effective_split"})
        feature_df = feature_df.merge(split_use, on=file_col, how="left", validate="many_to_one")
        if feature_df["effective_split"].isna().any():
            bad = feature_df.loc[feature_df["effective_split"].isna(), file_col].astype(str).head(10).tolist()
            raise ValueError(f"Missing split after split merge, examples={bad}")
        split_col = "effective_split"

    feature_df[split_col] = feature_df[split_col].astype(str)
    return feature_df, file_col, label_col, split_col


def _build_file_meta(feature_df: pd.DataFrame, file_col: str, label_col: str, split_col: str) -> pd.DataFrame:
    required = [file_col, split_col, label_col, "speed_condition", "load_condition"]
    missing = [c for c in required if c not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns for MCC5 BSM negative control: {missing}")

    meta = feature_df[required].drop_duplicates().copy()
    nunique = meta.groupby(file_col, dropna=False)[[split_col, label_col, "speed_condition", "load_condition"]].nunique(dropna=False)
    bad = nunique[(nunique > 1).any(axis=1)]
    if len(bad):
        examples = list(map(str, list(bad.index[:10])))
        raise ValueError(f"Metadata are not file-stable for file_col={file_col}; examples={examples}")
    meta = meta.drop_duplicates(file_col).reset_index(drop=True)
    if file_col != "file_key":
        meta = meta.rename(columns={file_col: "file_key"})
    meta["file_key"] = meta["file_key"].astype(str)
    return meta


def _find_file_predictions_path(out_dir: Path) -> Path:
    preferred = [
        out_dir / "filelevel_eval" / "08_filelevel_eval_file_predictions.csv",
        out_dir / "filelevel_eval" / "07_filelevel_eval_file_predictions.csv",
        out_dir / "filelevel_eval" / "05_filelevel_eval_file_predictions.csv",
    ]
    for p in preferred:
        if p.exists():
            return p
    candidates = []
    for p in out_dir.rglob("*file_predictions*.csv"):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        needed = {"file_key", "y_true", "y_pred", "selector", "classifier", "fraction", "budget", "repeat_id", "seed"}
        if needed.issubset(cols):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(f"Cannot find file_predictions csv under {out_dir}")
    candidates.sort(reverse=True)
    return candidates[0][1]


def _find_selected_assignments_path(out_dir: Path) -> Path:
    preferred = [
        out_dir / "01_selected_assignments.csv",
        out_dir / "01_cbi_lucf_selected_assignments.csv",
    ]
    for p in preferred:
        if p.exists():
            return p
    for p in out_dir.rglob("*selected*assignments*.csv"):
        return p
    raise FileNotFoundError(f"Cannot find selected assignments under {out_dir}")


def _normalize_correct(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "correct" not in out.columns:
        if "is_correct" in out.columns:
            out["correct"] = out["is_correct"].astype(int)
        elif "is_correct_num" in out.columns:
            out["correct"] = out["is_correct_num"].astype(int)
        else:
            out["correct"] = (out["y_true"].astype(str) == out["y_pred"].astype(str)).astype(int)
    out["correct"] = out["correct"].astype(int)
    out["wrong"] = 1 - out["correct"]
    return out


def _make_key(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    if len(cols) == 1:
        return df[cols[0]].astype(str)
    return df[list(cols)].astype(str).agg("|".join, axis=1)


def _support_bucket(support: pd.Series) -> pd.Series:
    s = pd.to_numeric(support, errors="coerce").fillna(0).astype(int)
    return np.select(
        [s.eq(0), s.eq(1), s.eq(2), s.ge(3)],
        ["support0", "support1", "support2", "support_ge3"],
        default="unknown",
    )


def _concept_specs(label_col: str) -> Dict[str, Tuple[str, List[str]]]:
    return {
        "label_only": ("real_partial", [label_col]),
        "condition_only_speed_load": ("real_partial", ["speed_condition", "load_condition"]),
        "label_speed": ("real_partial", [label_col, "speed_condition"]),
        "label_load": ("real_partial", [label_col, "load_condition"]),
        "full_label_speed_load": ("real_full", [label_col, "speed_condition", "load_condition"]),
    }


def _compute_support_for_real_concept(
    ref_meta: pd.DataFrame,
    target_meta: pd.DataFrame,
    concept_name: str,
    concept_cols: Sequence[str],
    alpha: float,
) -> pd.DataFrame:
    ref_key = _make_key(ref_meta, concept_cols)
    target_key = _make_key(target_meta, concept_cols)
    counts = ref_key.value_counts(dropna=False).to_dict()

    base_cols = ["file_key", "label_8class", "speed_condition", "load_condition"]
    out_cols = list(dict.fromkeys(base_cols + list(concept_cols)))
    out = target_meta[out_cols].copy()
    out["concept_type"] = concept_name
    out["concept_family"] = "real"
    out["concept_key"] = target_key.values
    out["same_concept_support"] = target_key.map(counts).fillna(0).astype(int).values
    out["bsm0"] = out["same_concept_support"].eq(0).astype(int)
    out["support1"] = out["same_concept_support"].eq(1).astype(int)
    out["support2"] = out["same_concept_support"].eq(2).astype(int)
    out["support_ge3"] = out["same_concept_support"].ge(3).astype(int)
    out["lowcov_le1"] = out["same_concept_support"].le(1).astype(int)
    out["lowcov_le2"] = out["same_concept_support"].le(2).astype(int)
    out["density_bsm_alpha_1p0"] = np.exp(-alpha * out["same_concept_support"].astype(float))
    out["support_bucket"] = _support_bucket(out["same_concept_support"])
    out["concept_cols"] = "|".join(concept_cols)
    return out


def _compute_support_for_placebo(
    ref_meta: pd.DataFrame,
    target_meta: pd.DataFrame,
    all_meta: pd.DataFrame,
    *,
    concept_name: str,
    n_groups: int,
    seed: int,
    alpha: float,
    preserve_distribution: bool,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    all_files = all_meta["file_key"].astype(str).drop_duplicates().to_numpy()
    if preserve_distribution:
        full_keys = _make_key(all_meta.drop_duplicates("file_key"), ["label_8class", "speed_condition", "load_condition"]).astype(str).to_numpy()
        sampled_keys = rng.permutation(full_keys)
        if len(sampled_keys) < len(all_files):
            sampled_keys = rng.choice(full_keys, size=len(all_files), replace=True)
        placebo_map = dict(zip(all_files, sampled_keys[:len(all_files)]))
    else:
        groups = np.array([f"random_group_{i:03d}" for i in range(int(n_groups))])
        placebo_map = dict(zip(all_files, rng.choice(groups, size=len(all_files), replace=True)))

    ref_key = ref_meta["file_key"].astype(str).map(placebo_map).fillna("placebo_missing")
    target_key = target_meta["file_key"].astype(str).map(placebo_map).fillna("placebo_missing")
    counts = ref_key.value_counts(dropna=False).to_dict()

    out = target_meta[["file_key", "label_8class", "speed_condition", "load_condition"]].copy()
    out["concept_type"] = concept_name
    out["concept_family"] = "placebo"
    out["concept_key"] = target_key.values
    out["same_concept_support"] = target_key.map(counts).fillna(0).astype(int).values
    out["bsm0"] = out["same_concept_support"].eq(0).astype(int)
    out["support1"] = out["same_concept_support"].eq(1).astype(int)
    out["support2"] = out["same_concept_support"].eq(2).astype(int)
    out["support_ge3"] = out["same_concept_support"].ge(3).astype(int)
    out["lowcov_le1"] = out["same_concept_support"].le(1).astype(int)
    out["lowcov_le2"] = out["same_concept_support"].le(2).astype(int)
    out["density_bsm_alpha_1p0"] = np.exp(-alpha * out["same_concept_support"].astype(float))
    out["support_bucket"] = _support_bucket(out["same_concept_support"])
    out["concept_cols"] = "placebo"
    return out


def _safe_spearman(x: pd.Series, y: pd.Series) -> Tuple[float, float]:
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")
    mask = x.notna() & y.notna()
    if mask.sum() < 3 or x[mask].nunique() <= 1 or y[mask].nunique() <= 1:
        return np.nan, np.nan
    r, p = spearmanr(x[mask], y[mask])
    return float(r), float(p)


def _safe_auc(y_true: pd.Series, score: pd.Series) -> float:
    y = pd.to_numeric(y_true, errors="coerce")
    s = pd.to_numeric(score, errors="coerce")
    mask = y.notna() & s.notna()
    if mask.sum() < 3 or y[mask].nunique() <= 1 or s[mask].nunique() <= 1:
        return np.nan
    try:
        return float(roc_auc_score(y[mask].astype(int), s[mask]))
    except Exception:
        return np.nan


def _mean_std(vals: pd.Series) -> Tuple[float, float]:
    x = pd.to_numeric(vals, errors="coerce").dropna()
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _association_summary(bank: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["concept_type", "concept_family", "selector", "classifier", "fraction", "budget"]
    rows = []
    for key, g in bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g["file_key"].nunique())
        row["n_repeats"] = int(g["repeat_id"].nunique())
        row["overall_wrong_rate"] = float(g["wrong"].mean())
        row["support_mean"] = float(pd.to_numeric(g["same_concept_support"], errors="coerce").mean())
        row["bsm0_rate"] = float(pd.to_numeric(g["bsm0"], errors="coerce").mean())
        row["lowcov_le1_rate"] = float(pd.to_numeric(g["lowcov_le1"], errors="coerce").mean())
        row["density_a1p0_mean"] = float(pd.to_numeric(g["density_bsm_alpha_1p0"], errors="coerce").mean())

        for flag in ["bsm0", "lowcov_le1", "lowcov_le2"]:
            high = g.loc[pd.to_numeric(g[flag], errors="coerce").eq(1), "wrong"]
            low = g.loc[pd.to_numeric(g[flag], errors="coerce").eq(0), "wrong"]
            h_mean, h_std = _mean_std(high)
            l_mean, l_std = _mean_std(low)
            row[f"{flag}_wrong_rate"] = h_mean
            row[f"non_{flag}_wrong_rate"] = l_mean
            row[f"{flag}_wrong_gap"] = h_mean - l_mean if pd.notna(h_mean) and pd.notna(l_mean) else np.nan
            row[f"{flag}_n"] = int(len(high))
            row[f"non_{flag}_n"] = int(len(low))

        r_support, p_support = _safe_spearman(g["same_concept_support"], g["wrong"])
        r_density, p_density = _safe_spearman(g["density_bsm_alpha_1p0"], g["wrong"])
        row["spearman_support_vs_wrong"] = r_support
        row["spearman_support_vs_wrong_p"] = p_support
        row["spearman_density_a1p0_vs_wrong"] = r_density
        row["spearman_density_a1p0_vs_wrong_p"] = p_density
        row["auc_density_a1p0_predict_wrong"] = _safe_auc(g["wrong"], g["density_bsm_alpha_1p0"])
        rows.append(row)
    return pd.DataFrame(rows)


def _bucket_summary(bank: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["concept_type", "concept_family", "selector", "classifier", "fraction", "budget", "support_bucket"]
    rows = []
    for key, g in bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g["file_key"].nunique())
        row["n_repeats"] = int(g["repeat_id"].nunique())
        row["wrong_rate"] = float(g["wrong"].mean())
        row["support_mean"] = float(pd.to_numeric(g["same_concept_support"], errors="coerce").mean())
        row["density_a1p0_mean"] = float(pd.to_numeric(g["density_bsm_alpha_1p0"], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _concept_ranking(assoc: pd.DataFrame, baseline_selectors: Sequence[str]) -> pd.DataFrame:
    df = assoc.loc[assoc["selector"].isin(list(baseline_selectors))].copy()
    rows = []
    for key, g in df.groupby(["concept_type", "concept_family", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["concept_type", "concept_family", "classifier", "fraction", "budget"], key))
        for c in [
            "bsm0_wrong_gap",
            "lowcov_le1_wrong_gap",
            "spearman_support_vs_wrong",
            "spearman_density_a1p0_vs_wrong",
            "auc_density_a1p0_predict_wrong",
        ]:
            row[f"{c}_mean_over_baselines"] = float(pd.to_numeric(g[c], errors="coerce").mean())
        rows.append(row)
    rank = pd.DataFrame(rows)

    score_cols = {
        "bsm0_wrong_gap_mean_over_baselines": 1.0,
        "lowcov_le1_wrong_gap_mean_over_baselines": 1.0,
        "spearman_density_a1p0_vs_wrong_mean_over_baselines": 1.0,
        "auc_density_a1p0_predict_wrong_mean_over_baselines": 1.0,
        "spearman_support_vs_wrong_mean_over_baselines": -1.0,
    }

    def zscore(s: pd.Series) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        sd = x.std(ddof=0)
        if pd.isna(sd) or sd == 0:
            return pd.Series(np.zeros(len(x)), index=x.index)
        return (x - x.mean()) / sd

    rank_parts = []
    for key, g in rank.groupby(["classifier", "fraction", "budget"], dropna=False, sort=True):
        gg = g.copy()
        score = pd.Series(np.zeros(len(gg)), index=gg.index, dtype=float)
        for c, sign in score_cols.items():
            if c in gg.columns:
                score += sign * zscore(gg[c])
        gg["association_composite_z"] = score
        gg["rank_within_classifier_budget"] = gg["association_composite_z"].rank(ascending=False, method="min")
        rank_parts.append(gg)

    out = pd.concat(rank_parts, ignore_index=True) if rank_parts else rank
    return out.sort_values(["classifier", "fraction", "budget", "rank_within_classifier_budget"], na_position="last")


def _full_vs_controls_delta(assoc: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "bsm0_wrong_gap",
        "lowcov_le1_wrong_gap",
        "spearman_density_a1p0_vs_wrong",
        "auc_density_a1p0_predict_wrong",
    ]
    id_cols = ["selector", "classifier", "fraction", "budget"]
    full = assoc.loc[assoc["concept_type"].eq("full_label_speed_load"), id_cols + metric_cols].copy()
    full = full.rename(columns={c: f"full_{c}" for c in metric_cols})
    ctrl = assoc.loc[~assoc["concept_type"].eq("full_label_speed_load"), id_cols + ["concept_type", "concept_family"] + metric_cols].copy()
    merged = ctrl.merge(full, on=id_cols, how="left", validate="many_to_one")
    for c in metric_cols:
        merged[f"full_minus_control_{c}"] = merged[f"full_{c}"] - merged[c]
    return merged


def _write_readme(path: Path, manifest: Dict[str, Any], rank: pd.DataFrame, delta: pd.DataFrame) -> None:
    rank_cols = [
        "concept_type", "concept_family", "classifier", "fraction", "budget",
        "association_composite_z", "rank_within_classifier_budget",
        "auc_density_a1p0_predict_wrong_mean_over_baselines",
        "spearman_density_a1p0_vs_wrong_mean_over_baselines",
    ]
    rank_preview = rank[[c for c in rank_cols if c in rank.columns]].head(60).to_string(index=False) if len(rank) else "_EMPTY_"
    delta_cols = [
        "concept_type", "concept_family", "selector", "classifier", "fraction", "budget",
        "full_minus_control_bsm0_wrong_gap",
        "full_minus_control_spearman_density_a1p0_vs_wrong",
        "full_minus_control_auc_density_a1p0_predict_wrong",
    ]
    delta_preview = delta[[c for c in delta_cols if c in delta.columns]].head(60).to_string(index=False) if len(delta) else "_EMPTY_"

    text = f"""# V7_02B_mcc5_bsm_negative_controls_from_03B

## 做什么

本步骤不重新训练模型。它读取 03B same-budget selector comparison 的 selected files 和 file-level predictions，重新计算多种 concept definition 下的 BSM 支持结构，并比较这些 BSM 对 wrong file 的解释力。

核心问题：

```text
full label-speed-load BSM 是否强于 label-only / condition-only / partial concept / placebo？
BSM 是否只是 class imbalance 或 condition imbalance 的换皮？
```

## 输入

```text
source_03B_out_dir = {manifest.get("source_03b_out_dir")}
feature_csv = {manifest.get("feature_csv")}
split_csv = {manifest.get("split_csv")}
```

## Concept controls

```text
label_only
condition_only_speed_load
label_speed
label_load
full_label_speed_load
placebo_preserve_full_distribution
placebo_random_groups
```

## 输出

```text
01_negative_control_file_bank.csv
02_negative_control_association_summary.csv
03_negative_control_bucket_summary.csv
04_negative_control_concept_ranking.csv
05_full_vs_control_delta.csv
run_manifest.json
README.md
output_hashes.csv
```

## 判断标准

```text
如果 full_label_speed_load 在 baseline selectors 下的 AUC / density Spearman / wrong gap 高于 label-only、condition-only 和 placebo，
则说明 BSM 捕获的是 label-condition coverage fracture，而不是普通类别不平衡或工况不平衡。
```

## Ranking preview

```text
{rank_preview}
```

## Full-vs-control delta preview

```text
{delta_preview}
```
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--source_03b_out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel",
    )
    parser.add_argument(
        "--feature_csv",
        type=str,
        default=r"data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv",
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default=r"data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02B_mcc5_bsm_negative_controls_from_03B",
    )
    parser.add_argument("--placebo_repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_03b_out_dir = Path(args.source_03b_out_dir)
    feature_csv = Path(args.feature_csv)
    split_csv = Path(args.split_csv)
    out_dir = Path(args.out_dir)

    if not source_03b_out_dir.is_absolute():
        source_03b_out_dir = (root / source_03b_out_dir).resolve()
    if not feature_csv.is_absolute():
        feature_csv = (root / feature_csv).resolve()
    if not split_csv.is_absolute():
        split_csv = (root / split_csv).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_path = _find_selected_assignments_path(source_03b_out_dir)
    file_predictions_path = _find_file_predictions_path(source_03b_out_dir)

    feature_df, raw_file_col, label_col, split_col = _load_feature_and_split(feature_csv, split_csv)
    meta = _build_file_meta(feature_df, raw_file_col, label_col, split_col)
    if label_col != "label_8class":
        meta = meta.rename(columns={label_col: "label_8class"})
        label_col = "label_8class"

    trainval_meta = meta.loc[meta[split_col].astype(str).isin(["train_pool", "train", "val"])].copy()
    val_meta = trainval_meta.loc[trainval_meta[split_col].astype(str).eq("val")].copy()
    if val_meta.empty:
        raise ValueError("No val files found.")

    selected = pd.read_csv(selected_path)
    selected_file_col = raw_file_col if raw_file_col in selected.columns else "file_key" if "file_key" in selected.columns else _detect_file_col(selected)
    needed_sel_cols = ["selector", "fraction", "budget", "repeat_id", "seed", selected_file_col]
    missing_sel = [c for c in needed_sel_cols if c not in selected.columns]
    if missing_sel:
        raise ValueError(f"selected_assignments missing columns: {missing_sel}")
    selected_small = selected[needed_sel_cols].drop_duplicates().copy()
    selected_small[selected_file_col] = selected_small[selected_file_col].astype(str)

    fp = pd.read_csv(file_predictions_path)
    fp = _normalize_correct(fp)
    if "file_key" not in fp.columns:
        fp_file_col = _detect_file_col(fp)
        fp = fp.rename(columns={fp_file_col: "file_key"})
    needed_fp = ["file_key", "selector", "classifier", "fraction", "budget", "repeat_id", "seed", "y_true", "y_pred", "correct", "wrong"]
    missing_fp = [c for c in needed_fp if c not in fp.columns]
    if missing_fp:
        raise ValueError(f"file_predictions missing columns: {missing_fp}")
    fp_use = fp[needed_fp].drop_duplicates(["selector", "classifier", "fraction", "budget", "repeat_id", "seed", "file_key"]).copy()
    fp_use["file_key"] = fp_use["file_key"].astype(str)

    meta_lookup = trainval_meta.set_index("file_key", drop=False)
    n_full_groups = int(_make_key(trainval_meta.drop_duplicates("file_key"), ["label_8class", "speed_condition", "load_condition"]).nunique())

    concept_specs = _concept_specs(label_col="label_8class")
    alpha = 1.0

    run_keys = selected_small[["selector", "fraction", "budget", "repeat_id", "seed"]].drop_duplicates().sort_values(
        ["selector", "fraction", "budget", "repeat_id", "seed"]
    )

    support_parts: List[pd.DataFrame] = []

    for _, run in run_keys.iterrows():
        selector = str(run["selector"])
        fraction = float(run["fraction"])
        budget = int(run["budget"])
        repeat_id = int(run["repeat_id"])
        run_seed = int(run["seed"])

        sel_files = selected_small.loc[
            (selected_small["selector"].astype(str) == selector)
            & (selected_small["fraction"].astype(float) == fraction)
            & (selected_small["budget"].astype(int) == budget)
            & (selected_small["repeat_id"].astype(int) == repeat_id)
            & (selected_small["seed"].astype(int) == run_seed),
            selected_file_col,
        ].astype(str).drop_duplicates().tolist()

        ref_meta = meta_lookup.loc[meta_lookup.index.astype(str).isin(sel_files)].copy().reset_index(drop=True)
        if ref_meta.empty:
            raise ValueError(f"Empty reference for selector={selector}, fraction={fraction}, budget={budget}, repeat={repeat_id}, seed={run_seed}")

        for concept_name, (_, cols) in concept_specs.items():
            part = _compute_support_for_real_concept(ref_meta, val_meta, concept_name, cols, alpha=alpha)
            part["selector"] = selector
            part["fraction"] = fraction
            part["budget"] = budget
            part["repeat_id"] = repeat_id
            part["seed"] = run_seed
            part["placebo_id"] = "none"
            support_parts.append(part)

        for k in range(int(args.placebo_repeats)):
            pseed = int(args.seed + 100000 * k + run_seed)
            part = _compute_support_for_placebo(
                ref_meta,
                val_meta,
                trainval_meta,
                concept_name="placebo_preserve_full_distribution",
                n_groups=n_full_groups,
                seed=pseed,
                alpha=alpha,
                preserve_distribution=True,
            )
            part["selector"] = selector
            part["fraction"] = fraction
            part["budget"] = budget
            part["repeat_id"] = repeat_id
            part["seed"] = run_seed
            part["placebo_id"] = f"preserve_{k:02d}"
            support_parts.append(part)

            part = _compute_support_for_placebo(
                ref_meta,
                val_meta,
                trainval_meta,
                concept_name="placebo_random_groups",
                n_groups=n_full_groups,
                seed=pseed + 777,
                alpha=alpha,
                preserve_distribution=False,
            )
            part["selector"] = selector
            part["fraction"] = fraction
            part["budget"] = budget
            part["repeat_id"] = repeat_id
            part["seed"] = run_seed
            part["placebo_id"] = f"groups_{k:02d}"
            support_parts.append(part)

    support_bank = pd.concat(support_parts, ignore_index=True)

    merge_cols = ["selector", "fraction", "budget", "repeat_id", "seed", "file_key"]
    bank = fp_use.merge(support_bank, on=merge_cols, how="left", validate="many_to_many")
    if bank["same_concept_support"].isna().any():
        bad = bank.loc[bank["same_concept_support"].isna(), merge_cols].head(10).to_dict("records")
        raise ValueError(f"Missing negative-control support rows after merge, examples={bad}")

    if "label_8class" in bank.columns:
        label_mask = bank["label_8class"].notna()
        mismatch = bank.loc[label_mask & (bank["y_true"].astype(str) != bank["label_8class"].astype(str))]
        if len(mismatch):
            examples = mismatch[["file_key", "y_true", "label_8class"]].head(10).to_dict("records")
            raise ValueError(f"Prediction y_true mismatches metadata label, examples={examples}")

    assoc = _association_summary(bank)
    bucket = _bucket_summary(bank)
    rank = _concept_ranking(
        assoc,
        baseline_selectors=["random_budget", "label_uniform_random", "condition_balanced_random"],
    )
    delta = _full_vs_controls_delta(assoc)

    paths: Dict[str, Path] = {
        "negative_control_file_bank": out_dir / "01_negative_control_file_bank.csv",
        "negative_control_association_summary": out_dir / "02_negative_control_association_summary.csv",
        "negative_control_bucket_summary": out_dir / "03_negative_control_bucket_summary.csv",
        "negative_control_concept_ranking": out_dir / "04_negative_control_concept_ranking.csv",
        "full_vs_control_delta": out_dir / "05_full_vs_control_delta.csv",
    }

    bank.to_csv(paths["negative_control_file_bank"], index=False, encoding="utf-8-sig")
    assoc.to_csv(paths["negative_control_association_summary"], index=False, encoding="utf-8-sig")
    bucket.to_csv(paths["negative_control_bucket_summary"], index=False, encoding="utf-8-sig")
    rank.to_csv(paths["negative_control_concept_ranking"], index=False, encoding="utf-8-sig")
    delta.to_csv(paths["full_vs_control_delta"], index=False, encoding="utf-8-sig")

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_02B_mcc5_bsm_negative_controls_from_03B",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "source_03b_out_dir": source_03b_out_dir,
        "selected_assignments": selected_path,
        "selected_assignments_sha256": _sha256_file(selected_path),
        "file_predictions": file_predictions_path,
        "file_predictions_sha256": _sha256_file(file_predictions_path),
        "feature_csv": feature_csv,
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": split_csv,
        "split_csv_sha256": _sha256_file(split_csv),
        "out_dir": out_dir,
        "raw_file_col": raw_file_col,
        "label_col": label_col,
        "split_col": split_col,
        "n_runs": int(run_keys.shape[0]),
        "n_file_predictions": int(len(fp_use)),
        "n_support_bank_rows": int(len(support_bank)),
        "n_negative_control_file_bank_rows": int(len(bank)),
        "n_concept_types": int(bank["concept_type"].nunique()),
        "concept_types": sorted(bank["concept_type"].unique().tolist()),
        "placebo_repeats": int(args.placebo_repeats),
        "n_full_groups": int(n_full_groups),
        "claim_role": "negative control against label-only, condition-only and placebo explanations",
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
    }

    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, rank, delta)

    paths["output_hashes"] = out_dir / "06_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_02B MCC5 BSM negative controls from 03B completed.")
    print(f"out_dir={out_dir}")
    print(f"n_runs={manifest['n_runs']}")
    print(f"n_concept_types={manifest['n_concept_types']}")
    print(f"n_negative_control_file_bank_rows={len(bank)}")
    print(f"association_summary={paths['negative_control_association_summary']}")
    print(f"concept_ranking={paths['negative_control_concept_ranking']}")
    print(f"full_vs_control_delta={paths['full_vs_control_delta']}")


if __name__ == "__main__":
    main()
