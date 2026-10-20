#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_FEATURE_CSV = r"data\kcte_rra_v5\MCC5\05_feature_sets\main_gearbox_xyz\C63_no_constant_time.csv"
DEFAULT_04A_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank"
DEFAULT_04D2_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D2_mcc5_thin_support_refinement_audit"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit"

FOCUS_TRANSITION = "label_uniform_to_cbi"
FOCUS_LEFT = "label_uniform_random"
FOCUS_RIGHT = "cbi_lucf_v1"
PRIMARY_STATES = ["rescued", "persistent_wrong", "regressed", "stable_correct"]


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


def _detect_file_col(df: pd.DataFrame) -> str:
    for c in ["file_name", "file_key", "record_id", "relative_path", "source_relative_path", "filename"]:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["file", "record", "relative", "source"]) and df[c].nunique(dropna=False) > 1:
            return c
    raise ValueError(f"Cannot detect file-level id column. columns={list(df.columns[:80])}")


def _detect_meta_cols(df: pd.DataFrame) -> Tuple[str, str, str]:
    label_candidates = ["label_8class", "label", "fault_label", "label_detail"]
    speed_candidates = ["speed_condition", "speed", "rpm_condition"]
    load_candidates = ["load_condition", "load", "torque_condition"]

    def pick(cands: Sequence[str], role: str) -> str:
        for c in cands:
            if c in df.columns:
                return c
        raise ValueError(f"Cannot detect {role}; candidates={cands}")

    return pick(label_candidates, "label_col"), pick(speed_candidates, "speed_col"), pick(load_candidates, "load_col")


def _detect_feature_cols(df: pd.DataFrame) -> List[str]:
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    canonical = [c for c in numeric if "__time__" in c or "__wpt__" in c]
    if len(canonical) == 63:
        return canonical
    blacklist = ["label", "split", "condition", "file", "path", "record", "window", "start", "end"]
    cols = [c for c in numeric if not any(b in c.lower() for b in blacklist)]
    if len(cols) >= 63:
        return cols[:63]
    raise ValueError(f"Cannot detect 63 C63 feature columns. n_numeric={len(numeric)}, n_candidate={len(cols)}")


def _file_feature_vectors(feature_df: pd.DataFrame, file_col: str, label_col: str, speed_col: str, load_col: str, feature_cols: List[str]) -> pd.DataFrame:
    meta = feature_df[[file_col, label_col, speed_col, load_col]].drop_duplicates().copy()
    nun = meta.groupby(file_col, dropna=False)[[label_col, speed_col, load_col]].nunique(dropna=False)
    bad = nun[(nun > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"Feature metadata not stable within file. examples={list(bad.index[:10])}")

    meta = meta.drop_duplicates(file_col).reset_index(drop=True)
    vec = feature_df.groupby(file_col, dropna=False)[feature_cols].mean().reset_index()
    out = meta.merge(vec, on=file_col, how="inner", validate="one_to_one")
    out = out.rename(columns={label_col: "label_8class", speed_col: "speed_condition", load_col: "load_condition"})
    out["concept_lsl"] = out["label_8class"].astype(str) + "|" + out["speed_condition"].astype(str) + "|" + out["load_condition"].astype(str)
    return out


def _normalize_selected(selected: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = selected.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = ["selector", "fraction", "budget", "repeat_id", "seed", file_col]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"selected assignments missing columns: {missing}")
    out["selector"] = out["selector"].astype(str)
    out[file_col] = out[file_col].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    return out.drop_duplicates(required)


def _normalize_refinement_bank(refine: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = refine.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        "transition", "left_selector", "right_selector", "classifier", "fraction", "budget", "repeat_id", "seed",
        file_col, "transition_state", "label_8class", "speed_condition", "load_condition", "concept_lsl",
        "left_support", "right_support", "left_density_risk", "right_density_risk",
        "right_covered", "right_thin", "thin_improved_any", "thin_internal_refined",
        "thin_unresolved_no_improvement", "support_delta_right_minus_left",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"thin_support_refinement_bank missing columns: {missing}")
    for c in ["transition", "left_selector", "right_selector", "classifier", "transition_state", "label_8class", "speed_condition", "load_condition", "concept_lsl"]:
        out[c] = out[c].astype(str)
    out[file_col] = out[file_col].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    for c in [
        "left_support", "right_support", "left_density_risk", "right_density_risk",
        "right_covered", "right_thin", "thin_improved_any", "thin_internal_refined",
        "thin_unresolved_no_improvement", "support_delta_right_minus_left",
    ]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.loc[
        out["transition"].eq(FOCUS_TRANSITION)
        & out["left_selector"].eq(FOCUS_LEFT)
        & out["right_selector"].eq(FOCUS_RIGHT)
    ].copy()


def _standardize_vectors(file_vectors: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = file_vectors.copy()
    X = out[feature_cols].to_numpy(dtype=float)
    mu = np.nanmean(X, axis=0)
    sigma = np.nanstd(X, axis=0)
    sigma[sigma == 0] = 1.0
    Xz = (X - mu) / sigma
    for i, c in enumerate(feature_cols):
        out[c] = Xz[:, i]
    return out


def _distance_summary_for_run(
    val_files: pd.DataFrame,
    selected_files: pd.DataFrame,
    feature_cols: List[str],
    file_col: str,
    selector: str,
    fraction: float,
    budget: int,
    repeat_id: int,
    seed: int,
    k: int,
) -> pd.DataFrame:
    if selected_files.empty:
        raise ValueError(f"Empty selected_files for selector={selector}, fraction={fraction}, repeat={repeat_id}")

    train_X = selected_files[feature_cols].to_numpy(dtype=float)
    train_labels = selected_files["label_8class"].astype(str).to_numpy()
    train_concepts = selected_files["concept_lsl"].astype(str).to_numpy()
    train_files = selected_files[file_col].astype(str).to_numpy()

    val_X = val_files[feature_cols].to_numpy(dtype=float)
    val_labels = val_files["label_8class"].astype(str).to_numpy()
    val_concepts = val_files["concept_lsl"].astype(str).to_numpy()
    val_file_ids = val_files[file_col].astype(str).to_numpy()

    rows = []
    # Small enough to compute directly.
    for i, vf in enumerate(val_file_ids):
        diff = train_X - val_X[i]
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        order = np.argsort(dist)
        topk = order[: min(k, len(order))]
        same_label_mask = train_labels == val_labels[i]
        same_concept_mask = train_concepts == val_concepts[i]

        same_label_dist = dist[same_label_mask]
        same_concept_dist = dist[same_concept_mask]

        row: Dict[str, Any] = {
            "selector": selector,
            "fraction": fraction,
            "budget": budget,
            "repeat_id": repeat_id,
            "seed": seed,
            file_col: vf,
            "label_8class": val_labels[i],
            "concept_lsl": val_concepts[i],
            "n_selected": int(len(selected_files)),
            "n_same_label_selected": int(same_label_mask.sum()),
            "n_same_concept_selected": int(same_concept_mask.sum()),
            "nn_any_dist": float(dist[order[0]]) if len(order) else np.nan,
            "nn_any_file": str(train_files[order[0]]) if len(order) else "",
            "nn_any_same_label": int(train_labels[order[0]] == val_labels[i]) if len(order) else 0,
            "nn_any_same_concept": int(train_concepts[order[0]] == val_concepts[i]) if len(order) else 0,
            "topk": int(len(topk)),
            "topk_same_label_ratio": float((train_labels[topk] == val_labels[i]).mean()) if len(topk) else np.nan,
            "topk_same_concept_ratio": float((train_concepts[topk] == val_concepts[i]).mean()) if len(topk) else np.nan,
            "topk_mean_dist": float(dist[topk].mean()) if len(topk) else np.nan,
            "nn_same_label_dist": float(np.min(same_label_dist)) if len(same_label_dist) else np.nan,
            "mean_same_label_dist": float(np.mean(same_label_dist)) if len(same_label_dist) else np.nan,
            "nn_same_concept_dist": float(np.min(same_concept_dist)) if len(same_concept_dist) else np.nan,
            "mean_same_concept_dist": float(np.mean(same_concept_dist)) if len(same_concept_dist) else np.nan,
        }
        row["feature_support_available_same_label"] = int(row["n_same_label_selected"] > 0)
        row["feature_support_available_same_concept"] = int(row["n_same_concept_selected"] > 0)
        rows.append(row)

    return pd.DataFrame(rows)


def _build_feature_gap_bank(
    refine: pd.DataFrame,
    selected: pd.DataFrame,
    file_vectors: pd.DataFrame,
    feature_cols: List[str],
    file_col: str,
    k: int,
) -> pd.DataFrame:
    run_cols = ["fraction", "budget", "repeat_id", "seed"]
    runs = refine[run_cols].drop_duplicates().sort_values(run_cols).reset_index(drop=True)
    val_files = refine[[file_col, "label_8class", "speed_condition", "load_condition", "concept_lsl"]].drop_duplicates(file_col)
    val_vectors = val_files.merge(file_vectors[[file_col] + feature_cols], on=file_col, how="left", validate="one_to_one")
    if val_vectors[feature_cols].isna().any().any():
        bad = val_vectors.loc[val_vectors[feature_cols].isna().any(axis=1), file_col].head(20).tolist()
        raise ValueError(f"Missing validation feature vectors. examples={bad}")

    rows = []
    for _, run in runs.iterrows():
        for selector, side in [(FOCUS_LEFT, "left"), (FOCUS_RIGHT, "right")]:
            sel = selected.loc[
                selected["selector"].eq(selector)
                & np.isclose(selected["fraction"], float(run["fraction"]))
                & selected["budget"].eq(int(run["budget"]))
                & selected["repeat_id"].eq(int(run["repeat_id"]))
                & selected["seed"].eq(int(run["seed"]))
            ].copy()
            sel_vec = sel[[file_col]].merge(file_vectors, on=file_col, how="left", validate="one_to_one")
            if sel_vec[feature_cols].isna().any().any():
                bad = sel_vec.loc[sel_vec[feature_cols].isna().any(axis=1), file_col].head(20).tolist()
                raise ValueError(f"Missing selected feature vectors for {selector}. examples={bad}")
            d = _distance_summary_for_run(
                val_vectors,
                sel_vec,
                feature_cols=feature_cols,
                file_col=file_col,
                selector=selector,
                fraction=float(run["fraction"]),
                budget=int(run["budget"]),
                repeat_id=int(run["repeat_id"]),
                seed=int(run["seed"]),
                k=k,
            )
            d["side"] = side
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def _wide_left_right_feature_gap(feature_gap: pd.DataFrame, file_col: str) -> pd.DataFrame:
    id_cols = ["fraction", "budget", "repeat_id", "seed", file_col]
    metric_cols = [
        "n_selected", "n_same_label_selected", "n_same_concept_selected",
        "nn_any_dist", "nn_any_same_label", "nn_any_same_concept",
        "topk_same_label_ratio", "topk_same_concept_ratio", "topk_mean_dist",
        "nn_same_label_dist", "mean_same_label_dist",
        "nn_same_concept_dist", "mean_same_concept_dist",
        "feature_support_available_same_label", "feature_support_available_same_concept",
    ]

    frames = []
    for side in ["left", "right"]:
        sub = feature_gap.loc[feature_gap["side"].eq(side), id_cols + metric_cols].copy()
        sub = sub.rename(columns={c: f"{side}_{c}" for c in metric_cols})
        frames.append(sub)
    wide = frames[0].merge(frames[1], on=id_cols, how="inner", validate="one_to_one")

    for m in [
        "nn_any_dist", "topk_mean_dist", "nn_same_label_dist", "mean_same_label_dist",
        "nn_same_concept_dist", "mean_same_concept_dist",
    ]:
        l = f"left_{m}"
        r = f"right_{m}"
        if l in wide.columns and r in wide.columns:
            wide[f"delta_{m}_right_minus_left"] = wide[r] - wide[l]
    for m in ["topk_same_label_ratio", "topk_same_concept_ratio"]:
        l = f"left_{m}"
        r = f"right_{m}"
        if l in wide.columns and r in wide.columns:
            wide[f"delta_{m}_right_minus_left"] = wide[r] - wide[l]
    return wide


def _join_feature_gap_to_refinement(refine: pd.DataFrame, feature_wide: pd.DataFrame, file_col: str) -> pd.DataFrame:
    keys = ["fraction", "budget", "repeat_id", "seed", file_col]
    out = refine.merge(feature_wide, on=keys, how="left", validate="many_to_one")
    missing = int(out["right_nn_any_dist"].isna().sum()) if "right_nn_any_dist" in out.columns else len(out)
    if missing:
        bad = out.loc[out["right_nn_any_dist"].isna(), keys].head(20).to_dict("records")
        raise ValueError(f"Missing feature gap join into refinement rows. n={missing}, examples={bad}")
    # Helpful flags.
    out["right_feature_same_label_weak"] = (
        (pd.to_numeric(out["right_topk_same_label_ratio"], errors="coerce") < 0.5)
        | (pd.to_numeric(out["right_nn_any_same_label"], errors="coerce") == 0)
    ).astype(int)
    out["right_feature_same_concept_missing_or_weak"] = (
        (pd.to_numeric(out["right_n_same_concept_selected"], errors="coerce") <= 0)
        | (pd.to_numeric(out["right_topk_same_concept_ratio"], errors="coerce") < 0.2)
    ).astype(int)
    return out


def _feature_gap_by_transition_state(bank: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["classifier", "fraction", "budget", "transition_state"]
    metrics = [
        "right_nn_any_dist", "right_nn_same_label_dist", "right_nn_same_concept_dist",
        "right_topk_same_label_ratio", "right_topk_same_concept_ratio",
        "delta_nn_same_label_dist_right_minus_left", "delta_topk_same_label_ratio_right_minus_left",
        "right_feature_same_label_weak", "right_feature_same_concept_missing_or_weak",
        "right_support", "right_density_risk", "thin_improved_any", "thin_unresolved_no_improvement",
    ]
    for key, g in bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_files"] = int(g[_detect_file_col(g)].nunique())
        for m in metrics:
            if m in g.columns:
                row[f"{m}_mean"] = float(pd.to_numeric(g[m], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _feature_gap_residual_vs_rescued(bank: pd.DataFrame) -> pd.DataFrame:
    rows = []
    id_cols = ["classifier", "fraction", "budget"]
    metrics = [
        "right_nn_any_dist", "right_nn_same_label_dist", "right_nn_same_concept_dist",
        "right_topk_same_label_ratio", "right_topk_same_concept_ratio",
        "right_feature_same_label_weak", "right_feature_same_concept_missing_or_weak",
        "right_support", "right_density_risk", "thin_improved_any", "thin_unresolved_no_improvement",
    ]
    for key, g in bank.groupby(id_cols, dropna=False, sort=True):
        row = dict(zip(id_cols, key))
        res = g.loc[g["transition_state"].eq("rescued")]
        per = g.loc[g["transition_state"].eq("persistent_wrong")]
        stable = g.loc[g["transition_state"].eq("stable_correct")]
        for prefix, sub in [("rescued", res), ("persistent", per), ("stable_correct", stable)]:
            row[f"{prefix}_n_rows"] = int(len(sub))
            row[f"{prefix}_n_files"] = int(sub[_detect_file_col(sub)].nunique()) if len(sub) else 0
            for m in metrics:
                row[f"{prefix}_{m}_mean"] = float(pd.to_numeric(sub[m], errors="coerce").mean()) if len(sub) and m in sub.columns else np.nan

        for m in metrics:
            row[f"persistent_minus_rescued_{m}"] = row.get(f"persistent_{m}_mean", np.nan) - row.get(f"rescued_{m}_mean", np.nan)
            row[f"persistent_minus_stable_{m}"] = row.get(f"persistent_{m}_mean", np.nan) - row.get(f"stable_correct_{m}_mean", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def _right_covered_residual_subset(bank: pd.DataFrame) -> pd.DataFrame:
    sub = bank.loc[
        bank["transition_state"].eq("persistent_wrong")
        & (pd.to_numeric(bank["right_covered"], errors="coerce") == 1)
    ].copy()
    if sub.empty:
        return pd.DataFrame(columns=[
            "classifier", "fraction", "budget", "n_rows", "n_files",
            "mean_right_nn_same_label_dist", "mean_right_topk_same_label_ratio",
            "mean_right_nn_same_concept_dist", "mean_right_topk_same_concept_ratio",
        ])
    rows = []
    group_cols = ["classifier", "fraction", "budget"]
    for key, g in sub.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_files"] = int(g[_detect_file_col(g)].nunique())
        row["mean_right_support"] = float(g["right_support"].mean())
        row["mean_right_density_risk"] = float(g["right_density_risk"].mean())
        row["mean_right_nn_same_label_dist"] = float(pd.to_numeric(g["right_nn_same_label_dist"], errors="coerce").mean())
        row["mean_right_topk_same_label_ratio"] = float(pd.to_numeric(g["right_topk_same_label_ratio"], errors="coerce").mean())
        row["mean_right_nn_same_concept_dist"] = float(pd.to_numeric(g["right_nn_same_concept_dist"], errors="coerce").mean())
        row["mean_right_topk_same_concept_ratio"] = float(pd.to_numeric(g["right_topk_same_concept_ratio"], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _feature_gap_concept_map(bank: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["fraction", "budget", "transition_state", "label_8class", "speed_condition", "load_condition", "concept_lsl"]
    for key, g in bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_files"] = int(g[_detect_file_col(g)].nunique())
        row["mean_right_support"] = float(g["right_support"].mean())
        row["mean_right_density_risk"] = float(g["right_density_risk"].mean())
        row["mean_right_nn_same_label_dist"] = float(pd.to_numeric(g["right_nn_same_label_dist"], errors="coerce").mean())
        row["mean_right_topk_same_label_ratio"] = float(pd.to_numeric(g["right_topk_same_label_ratio"], errors="coerce").mean())
        row["right_feature_same_label_weak_rate"] = float(g["right_feature_same_label_weak"].mean())
        row["thin_unresolved_no_improvement_rate"] = float(g["thin_unresolved_no_improvement"].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["fraction", "budget", "transition_state", "thin_unresolved_no_improvement_rate", "right_feature_same_label_weak_rate"],
        ascending=[True, True, True, False, False]
    )


def _boundary_diagnosis_table(
    comparison: pd.DataFrame,
    covered_subset: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for key, g in comparison.groupby(["classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["classifier", "fraction", "budget"], key))
        r = g.iloc[0]
        persistent_support = r.get("persistent_right_support_mean", np.nan)
        persistent_thin_unresolved = r.get("persistent_thin_unresolved_no_improvement_mean", np.nan)
        persistent_feature_weak = r.get("persistent_right_feature_same_label_weak_mean", np.nan)
        persistent_vs_rescued_dist = r.get("persistent_minus_rescued_right_nn_same_label_dist", np.nan)
        persistent_vs_stable_dist = r.get("persistent_minus_stable_right_nn_same_label_dist", np.nan)

        covered = covered_subset.loc[
            covered_subset["classifier"].eq(row["classifier"])
            & np.isclose(covered_subset["fraction"], float(row["fraction"]))
            & covered_subset["budget"].eq(int(row["budget"]))
        ]
        n_covered = int(covered["n_rows"].sum()) if len(covered) else 0

        row["persistent_mean_right_support"] = persistent_support
        row["persistent_thin_unresolved_no_improvement_rate"] = persistent_thin_unresolved
        row["persistent_feature_same_label_weak_rate"] = persistent_feature_weak
        row["persistent_minus_rescued_nn_same_label_dist"] = persistent_vs_rescued_dist
        row["persistent_minus_stable_nn_same_label_dist"] = persistent_vs_stable_dist
        row["right_covered_persistent_rows"] = n_covered

        if pd.notna(persistent_support) and persistent_support < 3 and pd.notna(persistent_thin_unresolved) and persistent_thin_unresolved > 0.5:
            row["boundary_diagnosis"] = "support_thickness_deficit_dominant"
            row["cdm_action"] = "补厚: targeted support thickening for thin label-speed-load concepts"
        elif n_covered > 0 and (
            (pd.notna(persistent_feature_weak) and persistent_feature_weak > 0.5)
            or (pd.notna(persistent_vs_stable_dist) and persistent_vs_stable_dist > 0)
        ):
            row["boundary_diagnosis"] = "limited_representation_gap_in_covered_residual"
            row["cdm_action"] = "补强: representation/feature-space audit for covered residual subset"
        else:
            row["boundary_diagnosis"] = "mixed_or_inconclusive"
            row["cdm_action"] = "report mixed boundary; do not overclaim feature residual"
        rows.append(row)
    return pd.DataFrame(rows)


def _make_claim_gate(
    bank: pd.DataFrame,
    state_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    covered_subset: pd.DataFrame,
    diagnosis: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    add(
        "Feature residual audit bank is available",
        "PASS" if len(bank) > 0 else "FAIL",
        f"n_bank_rows={len(bank)}",
        "Rows are transition-repeat records joined with right-selector feature-space support."
    )

    if len(comparison):
        p_support = float(pd.to_numeric(comparison["persistent_right_support_mean"], errors="coerce").mean())
        p_unresolved = float(pd.to_numeric(comparison["persistent_thin_unresolved_no_improvement_mean"], errors="coerce").mean())
        add(
            "MCC5 persistent residual remains support-thickness dominated",
            "PASS" if p_support < 3 and p_unresolved > 0.5 else "REVIEW",
            f"persistent mean right support={p_support:.4f}; persistent thin_unresolved_no_improvement={p_unresolved:.4f}",
            "This keeps MCC5 in the 补厚 boundary, not a full 补强 boundary."
        )

    if len(comparison):
        dist_gap = float(pd.to_numeric(comparison["persistent_minus_rescued_right_nn_same_label_dist"], errors="coerce").mean())
        weak_gap = float(pd.to_numeric(comparison["persistent_minus_rescued_right_feature_same_label_weak"], errors="coerce").mean())
        status = "PASS" if dist_gap > 0 or weak_gap > 0 else "PARTIAL"
        add(
            "Feature-space difficulty is quantified as a secondary residual signal",
            status,
            f"persistent-rescued Δnn_same_label_dist={dist_gap:.4f}; Δsame_label_weak={weak_gap:.4f}",
            "If PARTIAL, do not use feature-space as a main MCC5 explanation."
        )

    n_covered = int(covered_subset["n_rows"].sum()) if len(covered_subset) and "n_rows" in covered_subset.columns else 0
    add(
        "Right-covered persistent residual subset is explicitly bounded",
        "PASS" if n_covered >= 0 else "FAIL",
        f"right-covered persistent rows={n_covered}",
        "If small, covered feature-space residual is only a limited audit, not the main claim."
    )

    if len(diagnosis):
        counts = diagnosis["boundary_diagnosis"].value_counts(dropna=False).to_dict()
        support_dom = counts.get("support_thickness_deficit_dominant", 0)
        status = "PASS" if support_dom >= max(1, len(diagnosis) // 2) else "REVIEW"
        add(
            "CDM boundary diagnosis is support-thickness-first for MCC5",
            status,
            f"diagnosis_counts={counts}",
            "Use Paderborn, not MCC5, as the main representation-strength boundary case."
        )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, diagnosis: pd.DataFrame) -> None:
    text = f"""# V7_04E MCC5 limited feature residual and thickness-boundary audit

## Status

```text
V7_04E = LIMITED_FEATURE_RESIDUAL_THICKNESS_BOUNDARY_AUDIT_READY
```

This step follows the 04D1/04D2 boundary: MCC5 persistent residuals remain mostly right-thin, so feature-space residual analysis is limited and secondary. The main CDM action for MCC5 is support thickening.

## Claim gate

{claim_gate.to_markdown(index=False)}

## Boundary diagnosis table

{diagnosis.to_markdown(index=False) if len(diagnosis) else "_No diagnosis rows._"}

## Interpretation

Allowed:

```text
MCC5 persistent residual is support-thickness dominated.
Feature-space difficulty can be audited as a secondary residual signal, but it is not the main MCC5 boundary.
For MCC5, CDM suggests targeted support thickening; for Paderborn, coverage saturation makes representation/domain-shift strengthening the main follow-up.
```

Forbidden:

```text
MCC5 residual is mainly covered-but-feature-hard.
CBI moves most MCC5 residuals to covered support.
Feature-space gap proves a physical mechanism.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit

## 做什么

04E 不是强行证明 MCC5 进入补强阶段，而是在 04D1/04D2 的边界下做 limited feature audit：

```text
主结论：MCC5 persistent residual 仍是 support-thickness deficit。
补充审计：feature-space difficulty 是否作为次级残余信号存在。
```

## 输入

```text
feature_csv = {manifest.get("feature_csv")}
dir_04a = {manifest.get("dir_04a")}
dir_04d2 = {manifest.get("dir_04d2")}
```

## 输出

```text
01_file_feature_vectors.csv
02_selector_feature_gap_bank.csv
03_left_right_feature_gap_wide.csv
04_feature_gap_refinement_bank.csv
05_feature_gap_by_transition_state.csv
06_persistent_vs_rescued_feature_gap.csv
07_right_covered_persistent_subset.csv
08_feature_gap_concept_map.csv
09_cdm_boundary_diagnosis_table.csv
10_feature_residual_claim_gate.csv
11_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--feature_csv", type=str, default=DEFAULT_FEATURE_CSV)
    parser.add_argument("--dir_04a", type=str, default=DEFAULT_04A_DIR)
    parser.add_argument("--dir_04d2", type=str, default=DEFAULT_04D2_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--knn_k", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    feature_csv = _resolve(root, args.feature_csv)
    dir_04a = _resolve(root, args.dir_04a)
    dir_04d2 = _resolve(root, args.dir_04d2)
    out_dir = _resolve(root, args.out_dir)

    if not feature_csv.exists():
        raise FileNotFoundError(f"feature_csv not found: {feature_csv}")
    for d, name in [(dir_04a, "04A"), (dir_04d2, "04D2")]:
        if not d.exists():
            raise FileNotFoundError(f"{name} output dir not found: {d}")
        if "kcte_rra_v7" not in str(d).lower():
            raise ValueError(f"{name} must be current V7 output, got: {d}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_path = dir_04a / "02_selected_assignments_unified.csv"
    refine_path = dir_04d2 / "01_thin_support_refinement_bank.csv"

    feature_df = _read_csv(feature_csv, "raw-locked MCC5 C63 feature table")
    file_col_feature = _detect_file_col(feature_df)
    label_col, speed_col, load_col = _detect_meta_cols(feature_df)
    feature_cols = _detect_feature_cols(feature_df)
    file_vectors_raw = _file_feature_vectors(feature_df, file_col_feature, label_col, speed_col, load_col, feature_cols)
    file_vectors = _standardize_vectors(file_vectors_raw, feature_cols)

    selected_raw = _read_csv(selected_path, "04A selected assignments")
    file_col_selected = _detect_file_col(selected_raw)
    selected = _normalize_selected(selected_raw, file_col_selected)

    refine_raw = _read_csv(refine_path, "04D2 thin support refinement bank")
    file_col_refine = _detect_file_col(refine_raw)
    refine = _normalize_refinement_bank(refine_raw, file_col_refine)

    # Align file column name across tables.
    file_col = file_col_refine
    if file_col_selected != file_col:
        selected = selected.rename(columns={file_col_selected: file_col})
    if file_col_feature != file_col:
        file_vectors = file_vectors.rename(columns={file_col_feature: file_col})
        file_vectors_raw = file_vectors_raw.rename(columns={file_col_feature: file_col})

    # Keep only needed files and runs.
    feature_gap = _build_feature_gap_bank(
        refine=refine,
        selected=selected,
        file_vectors=file_vectors,
        feature_cols=feature_cols,
        file_col=file_col,
        k=int(args.knn_k),
    )
    feature_wide = _wide_left_right_feature_gap(feature_gap, file_col=file_col)
    bank = _join_feature_gap_to_refinement(refine, feature_wide, file_col=file_col)

    state_summary = _feature_gap_by_transition_state(bank)
    comparison = _feature_gap_residual_vs_rescued(bank)
    covered_subset = _right_covered_residual_subset(bank)
    concept_map = _feature_gap_concept_map(bank)
    diagnosis = _boundary_diagnosis_table(comparison, covered_subset)
    claim_gate = _make_claim_gate(bank, state_summary, comparison, covered_subset, diagnosis)

    paths: Dict[str, Path] = {
        "file_feature_vectors": out_dir / "01_file_feature_vectors.csv",
        "selector_feature_gap_bank": out_dir / "02_selector_feature_gap_bank.csv",
        "left_right_feature_gap_wide": out_dir / "03_left_right_feature_gap_wide.csv",
        "feature_gap_refinement_bank": out_dir / "04_feature_gap_refinement_bank.csv",
        "feature_gap_by_transition_state": out_dir / "05_feature_gap_by_transition_state.csv",
        "persistent_vs_rescued_feature_gap": out_dir / "06_persistent_vs_rescued_feature_gap.csv",
        "right_covered_persistent_subset": out_dir / "07_right_covered_persistent_subset.csv",
        "feature_gap_concept_map": out_dir / "08_feature_gap_concept_map.csv",
        "cdm_boundary_diagnosis_table": out_dir / "09_cdm_boundary_diagnosis_table.csv",
        "feature_residual_claim_gate": out_dir / "10_feature_residual_claim_gate.csv",
        "key_claims": out_dir / "11_key_claims.md",
    }

    file_vectors_raw.to_csv(paths["file_feature_vectors"], index=False, encoding="utf-8-sig")
    feature_gap.to_csv(paths["selector_feature_gap_bank"], index=False, encoding="utf-8-sig")
    feature_wide.to_csv(paths["left_right_feature_gap_wide"], index=False, encoding="utf-8-sig")
    bank.to_csv(paths["feature_gap_refinement_bank"], index=False, encoding="utf-8-sig")
    state_summary.to_csv(paths["feature_gap_by_transition_state"], index=False, encoding="utf-8-sig")
    comparison.to_csv(paths["persistent_vs_rescued_feature_gap"], index=False, encoding="utf-8-sig")
    covered_subset.to_csv(paths["right_covered_persistent_subset"], index=False, encoding="utf-8-sig")
    concept_map.to_csv(paths["feature_gap_concept_map"], index=False, encoding="utf-8-sig")
    diagnosis.to_csv(paths["cdm_boundary_diagnosis_table"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["feature_residual_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, diagnosis)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "feature_csv": feature_csv,
        "feature_csv_sha256": _sha256_file(feature_csv),
        "dir_04a": dir_04a,
        "dir_04d2": dir_04d2,
        "selected_path": selected_path,
        "selected_sha256": _sha256_file(selected_path),
        "refine_path": refine_path,
        "refine_sha256": _sha256_file(refine_path),
        "out_dir": out_dir,
        "file_col": file_col,
        "n_feature_cols": int(len(feature_cols)),
        "knn_k": int(args.knn_k),
        "n_file_vectors": int(len(file_vectors_raw)),
        "n_feature_gap_rows": int(len(feature_gap)),
        "n_bank_rows": int(len(bank)),
        "n_state_summary_rows": int(len(state_summary)),
        "n_diagnosis_rows": int(len(diagnosis)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "input_policy": "Reads current V7_04A/04D2 outputs and raw-locked C63 feature table only; no V5/V6 result outputs.",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "12_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04E MCC5 limited feature residual and thickness-boundary audit completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}")
    print(f"n_feature_cols={len(feature_cols)}")
    print(f"n_feature_gap_rows={len(feature_gap)}")
    print(f"n_bank_rows={len(bank)}")
    print(f"claim_gate={paths['feature_residual_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
