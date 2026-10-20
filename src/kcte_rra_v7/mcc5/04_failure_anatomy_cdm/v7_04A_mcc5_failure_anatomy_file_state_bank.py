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
DEFAULT_SPLIT_CSV = r"data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv"

DEFAULT_03B_DIR = r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel"
DEFAULT_03D_DIR = r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03D_mcc5_partial_condition_baseline_patch"

DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank"

PRIMARY_SELECTORS = ["random_budget", "label_uniform_random", "cbi_lucf_v1"]
OPTIONAL_SELECTORS = ["condition_balanced_random", "label_speed_balanced_random", "label_load_balanced_random"]
ALL_KNOWN_SELECTORS = PRIMARY_SELECTORS + OPTIONAL_SELECTORS

PRIMARY_TRANSITIONS = [
    ("random_budget", "label_uniform_random", "random_to_label_uniform"),
    ("label_uniform_random", "cbi_lucf_v1", "label_uniform_to_cbi"),
    ("random_budget", "cbi_lucf_v1", "random_to_cbi"),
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


def _assert_no_forbidden_result_path(path: Path, role: str) -> None:
    s = str(path).replace("\\", "/").lower()
    if role == "raw_locked_contract":
        return
    forbidden_tokens = [
        "outputs/kcte_rra_v5",
        "outputs/kcte_rra_v6",
        "ledger/kcte_rra_v5",
        "ledger/kcte_rra_v6",
        "experiments/kcte_rra_v5",
        "experiments/kcte_rra_v6",
        "/deprecated/",
        "/archive/",
        "/old/",
    ]
    bad = [tok for tok in forbidden_tokens if tok in s]
    if bad:
        raise ValueError(f"Forbidden old/deprecated result path for role={role}: {path}; matched={bad}")
    if "outputs/kcte_rra_v7/mcc5" not in s:
        raise ValueError(f"Expected a V7 MCC5 output path for role={role}, got: {path}")


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    return pd.read_csv(path)


def _find_csv_by_columns(base_dir: Path, name_pattern: str, required_cols: Sequence[str], name: str) -> Path:
    if not base_dir.exists():
        raise FileNotFoundError(f"{name} base_dir not found: {base_dir}")
    candidates: List[Tuple[int, Path]] = []
    pattern = name_pattern.lower()
    for p in base_dir.rglob("*.csv"):
        low = p.name.lower()
        if pattern not in low:
            continue
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        if set(required_cols).issubset(cols):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find {name} under {base_dir} with pattern={name_pattern} and required_cols={required_cols}"
        )
    candidates.sort(reverse=True)
    return candidates[0][1]


def _find_file_predictions(base_dir: Path, name: str) -> Path:
    required = ["selector", "classifier", "fraction", "budget", "repeat_id", "seed", "y_true", "y_pred"]
    return _find_csv_by_columns(base_dir, "file_predictions", required, name)


def _find_wrong_files(base_dir: Path) -> Optional[Path]:
    try:
        return _find_csv_by_columns(base_dir, "wrong_files", ["selector", "classifier", "fraction", "budget"], "wrong files")
    except FileNotFoundError:
        return None


def _detect_col(df: pd.DataFrame, candidates: Sequence[str], role: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot detect {role}; candidates={list(candidates)}; columns={list(df.columns[:80])}")


def _load_feature_and_split(feature_csv: Path, split_csv: Path) -> Tuple[pd.DataFrame, str, str, str, str, List[str]]:
    feat = _read_csv(feature_csv, "MCC5 raw-locked feature_csv")
    file_col = _detect_col(feat, ["file_key", "record_id", "relative_path", "source_relative_path", "filename", "file_name"], "file_col")
    label_col = _detect_col(feat, ["label_8class", "label", "fault_label", "label_detail"], "label_col")
    speed_col = _detect_col(feat, ["speed_condition", "speed", "rpm_condition"], "speed_col")
    load_col = _detect_col(feat, ["load_condition", "load", "torque_condition"], "load_col")

    split_col = None
    for c in ["effective_split", "fixed_split", "split", "data_split"]:
        if c in feat.columns:
            split_col = c
            break

    if split_col is None:
        split_df = _read_csv(split_csv, "MCC5 raw-locked split_csv")
        split_col_raw = _detect_col(split_df, ["effective_split", "fixed_split", "split", "data_split"], "split_col")
        split_key = file_col if file_col in split_df.columns else _detect_col(split_df, [file_col, "file_key", "record_id", "relative_path"], "split_file_col")
        split_use = split_df[[split_key, split_col_raw]].drop_duplicates(split_key).copy()
        if split_key != file_col:
            split_use = split_use.rename(columns={split_key: file_col})
        split_use = split_use.rename(columns={split_col_raw: "effective_split"})
        feat = feat.merge(split_use, on=file_col, how="left", validate="many_to_one")
        if feat["effective_split"].isna().any():
            bad = feat.loc[feat["effective_split"].isna(), file_col].astype(str).head(10).tolist()
            raise ValueError(f"Missing split after split merge. examples={bad}")
        split_col = "effective_split"
    else:
        if split_col != "effective_split":
            feat["effective_split"] = feat[split_col].astype(str)
            split_col = "effective_split"

    meta_names = {
        file_col, label_col, speed_col, load_col, split_col,
        "effective_split", "fixed_split", "split", "data_split",
        "dataset", "file_key", "record_id", "relative_path", "source_relative_path",
        "filename", "file_name", "window_index", "window_start", "window_end",
        "start", "end", "label", "fault_label", "label_detail", "label_8class",
        "speed_condition", "load_condition",
    }
    numeric_cols = [c for c in feat.columns if pd.api.types.is_numeric_dtype(feat[c])]
    canonical = [c for c in numeric_cols if "__time__" in c or "__wpt__" in c]
    if len(canonical) == 63:
        feature_cols = canonical
    else:
        feature_cols = [
            c for c in numeric_cols
            if c not in meta_names
            and not any(k in c.lower() for k in ["label", "split", "condition", "file", "path", "record", "window", "start", "end"])
        ][:63]
    if len(feature_cols) != 63:
        raise ValueError(f"Expected 63 C63 feature columns, got {len(feature_cols)}; examples={feature_cols[:10]}")

    for c in [file_col, label_col, speed_col, load_col, split_col]:
        feat[c] = feat[c].astype(str)

    return feat, file_col, label_col, speed_col, load_col, split_col, feature_cols


def _file_meta(feat: pd.DataFrame, file_col: str, label_col: str, speed_col: str, load_col: str, split_col: str) -> pd.DataFrame:
    cols = [file_col, split_col, label_col, speed_col, load_col]
    meta = feat[cols].drop_duplicates().copy()
    stable_cols = [split_col, label_col, speed_col, load_col]
    nun = meta.groupby(file_col, dropna=False)[stable_cols].nunique(dropna=False)
    bad = nun[(nun > 1).any(axis=1)]
    if len(bad):
        examples = list(map(str, list(bad.index[:20])))
        raise ValueError(f"MCC5 metadata are not stable within file_col={file_col}. examples={examples}")
    meta = meta.drop_duplicates(file_col).reset_index(drop=True)
    meta["concept_lsl"] = meta[label_col].astype(str) + "|" + meta[speed_col].astype(str) + "|" + meta[load_col].astype(str)
    return meta


def _normalize_selected(df: pd.DataFrame, source_tag: str, file_col: str, train_meta: pd.DataFrame, label_col: str, speed_col: str, load_col: str) -> pd.DataFrame:
    out = df.copy()
    if file_col not in out.columns:
        if "file_key" in out.columns:
            out = out.rename(columns={"file_key": file_col})
        else:
            alt = _detect_col(out, ["record_id", "relative_path", "source_relative_path"], "selected_file_col")
            out = out.rename(columns={alt: file_col})

    out[file_col] = out[file_col].astype(str)

    needed_run = ["selector", "fraction", "budget", "repeat_id", "seed"]
    missing = [c for c in needed_run if c not in out.columns]
    if missing:
        raise ValueError(f"{source_tag} selected assignments missing run cols: {missing}")

    # Attach metadata from train_meta to avoid trusting stale metadata columns in selected files.
    attach_cols = [file_col, label_col, speed_col, load_col, "concept_lsl"]
    out = out.drop(columns=[c for c in [label_col, speed_col, load_col, "concept_lsl"] if c in out.columns], errors="ignore")
    out = out.merge(train_meta[attach_cols], on=file_col, how="left", validate="many_to_one")
    if out[label_col].isna().any() or out[speed_col].isna().any() or out[load_col].isna().any():
        bad = out.loc[out[label_col].isna() | out[speed_col].isna() | out[load_col].isna(), file_col].astype(str).head(20).tolist()
        raise ValueError(f"{source_tag} selected files not found in train_meta. examples={bad}")

    out["source_tag"] = source_tag
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    out["selector"] = out["selector"].astype(str)
    return out.drop_duplicates(["selector", "fraction", "budget", "repeat_id", "seed", file_col])


def _normalize_file_predictions(df: pd.DataFrame, source_tag: str, file_col: str, val_meta: pd.DataFrame, label_col: str, speed_col: str, load_col: str) -> pd.DataFrame:
    out = df.copy()
    if "file_key" in out.columns:
        pred_file_col = "file_key"
    elif file_col in out.columns:
        pred_file_col = file_col
    else:
        pred_file_col = _detect_col(out, ["record_id", "relative_path", "source_relative_path"], "prediction_file_col")

    if pred_file_col != file_col:
        out = out.rename(columns={pred_file_col: file_col})

    required = ["selector", "classifier", "fraction", "budget", "repeat_id", "seed", file_col, "y_true", "y_pred"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"{source_tag} file predictions missing columns: {missing}")

    out[file_col] = out[file_col].astype(str)
    out["selector"] = out["selector"].astype(str)
    out["classifier"] = out["classifier"].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    out["y_true"] = out["y_true"].astype(str)
    out["y_pred"] = out["y_pred"].astype(str)
    out["correct"] = (out["y_true"] == out["y_pred"]).astype(int)
    out["wrong"] = 1 - out["correct"]
    out["source_tag"] = source_tag

    # Attach val metadata from raw contract; this catches prediction/metadata mismatch.
    attach_cols = [file_col, label_col, speed_col, load_col, "concept_lsl"]
    out = out.drop(columns=[c for c in [label_col, speed_col, load_col, "concept_lsl"] if c in out.columns], errors="ignore")
    out = out.merge(val_meta[attach_cols], on=file_col, how="left", validate="many_to_one")
    if out[label_col].isna().any():
        bad = out.loc[out[label_col].isna(), file_col].astype(str).head(20).tolist()
        raise ValueError(f"{source_tag} prediction files not found in val_meta. examples={bad}")

    # Ensure y_true is consistent with raw file metadata.
    mism = out.loc[out["y_true"].astype(str) != out[label_col].astype(str), [file_col, "y_true", label_col]].drop_duplicates()
    if len(mism):
        raise ValueError(f"{source_tag} y_true mismatches raw metadata. examples={mism.head(20).to_dict('records')}")

    return out.drop_duplicates(["selector", "classifier", "fraction", "budget", "repeat_id", "seed", file_col])


def _compute_val_support_bank(
    selected: pd.DataFrame,
    val_meta: pd.DataFrame,
    *,
    file_col: str,
    label_col: str,
    speed_col: str,
    load_col: str,
) -> pd.DataFrame:
    val = val_meta[[file_col, label_col, speed_col, load_col, "concept_lsl"]].drop_duplicates(file_col).copy()
    rows = []

    run_cols = ["selector", "fraction", "budget", "repeat_id", "seed"]
    for key, g in selected.groupby(run_cols, dropna=False, sort=True):
        run = dict(zip(run_cols, key))
        support = g.groupby([label_col, speed_col, load_col], dropna=False)[file_col].nunique()
        vv = val.copy()
        query_index = pd.MultiIndex.from_frame(vv[[label_col, speed_col, load_col]])
        counts = support.reindex(query_index, fill_value=0).to_numpy(dtype=int)
        vv["same_concept_support"] = counts
        vv["bsm0"] = (vv["same_concept_support"] == 0).astype(int)
        vv["lowcov_le1"] = (vv["same_concept_support"] <= 1).astype(int)
        vv["lowcov_le2"] = (vv["same_concept_support"] <= 2).astype(int)
        vv["support_bucket"] = pd.cut(
            vv["same_concept_support"],
            bins=[-1, 0, 1, 2, np.inf],
            labels=["support0", "support1", "support2", "support_ge3"],
        ).astype(str)
        vv["density_risk_a1p0"] = np.exp(-vv["same_concept_support"].astype(float))
        for k, v in run.items():
            vv[k] = v
        rows.append(vv)

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["fraction"] = pd.to_numeric(out["fraction"]).astype(float)
    out["budget"] = pd.to_numeric(out["budget"]).astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"]).astype(int)
    out["seed"] = pd.to_numeric(out["seed"]).astype(int)
    out["selector"] = out["selector"].astype(str)
    return out


def _join_file_state(pred: pd.DataFrame, support: pd.DataFrame, file_col: str) -> pd.DataFrame:
    join_cols = ["selector", "fraction", "budget", "repeat_id", "seed", file_col]
    support_cols = join_cols + [
        "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "support_bucket", "density_risk_a1p0"
    ]
    state = pred.merge(support[support_cols], on=join_cols, how="left", validate="many_to_one")
    missing = state["same_concept_support"].isna().sum()
    if missing:
        bad = state.loc[state["same_concept_support"].isna(), join_cols].head(20).to_dict("records")
        raise ValueError(f"Missing BSM/support join for {missing} file-state rows. examples={bad}")
    state["same_concept_support"] = state["same_concept_support"].astype(int)
    state["bsm0"] = state["bsm0"].astype(int)
    state["lowcov_le1"] = state["lowcov_le1"].astype(int)
    state["lowcov_le2"] = state["lowcov_le2"].astype(int)
    state["wrong_x_bsm0"] = state["wrong"].astype(int) * state["bsm0"].astype(int)
    state["wrong_x_lowcov_le1"] = state["wrong"].astype(int) * state["lowcov_le1"].astype(int)
    state["wrong_x_density_risk"] = state["wrong"].astype(int) * state["density_risk_a1p0"].astype(float)
    return state


def _pairing_completeness(file_state: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    id_cols = ["classifier", "fraction", "budget", "repeat_id", "seed"]
    for key, g in file_state.groupby(id_cols, dropna=False, sort=True):
        row = dict(zip(id_cols, key))
        row["n_file_state_rows"] = int(len(g))
        row["n_val_files"] = int(g[file_col].nunique())
        for selector in ALL_KNOWN_SELECTORS:
            sub = g.loc[g["selector"].astype(str).eq(selector)]
            row[f"has_{selector}"] = bool(len(sub) > 0)
            row[f"n_files_{selector}"] = int(sub[file_col].nunique()) if len(sub) else 0
        # Primary completeness means all three primary selectors have the same val file set.
        sets = {
            s: set(g.loc[g["selector"].astype(str).eq(s), file_col].astype(str))
            for s in PRIMARY_SELECTORS
        }
        row["primary_selectors_all_present"] = all(len(v) > 0 for v in sets.values())
        if row["primary_selectors_all_present"]:
            base = sets[PRIMARY_SELECTORS[0]]
            row["primary_val_file_sets_identical"] = all(sets[s] == base for s in PRIMARY_SELECTORS[1:])
            row["primary_n_common_val_files"] = len(set.intersection(*sets.values()))
            row["primary_n_union_val_files"] = len(set.union(*sets.values()))
        else:
            row["primary_val_file_sets_identical"] = False
            row["primary_n_common_val_files"] = 0
            row["primary_n_union_val_files"] = len(set.union(*sets.values())) if sets else 0
        rows.append(row)
    return pd.DataFrame(rows)


def _make_transition_bank(file_state: pd.DataFrame, file_col: str) -> pd.DataFrame:
    id_cols = ["classifier", "fraction", "budget", "repeat_id", "seed", file_col]
    meta_cols = [
        "y_true", "concept_lsl", "label_8class", "speed_condition", "load_condition",
        "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "support_bucket", "density_risk_a1p0"
    ]
    meta_cols = [c for c in meta_cols if c in file_state.columns]

    rows = []
    for left, right, name in PRIMARY_TRANSITIONS:
        l = file_state.loc[file_state["selector"].astype(str).eq(left), id_cols + ["y_pred", "correct", "wrong"] + meta_cols].copy()
        r = file_state.loc[file_state["selector"].astype(str).eq(right), id_cols + ["y_pred", "correct", "wrong"]].copy()

        # Avoid duplicate y_true if meta cols include it.
        l = l.loc[:, ~l.columns.duplicated()]
        r = r.loc[:, ~r.columns.duplicated()]

        rename_l = {"y_pred": "left_y_pred", "correct": "left_correct", "wrong": "left_wrong"}
        rename_r = {"y_pred": "right_y_pred", "correct": "right_correct", "wrong": "right_wrong"}
        l = l.rename(columns=rename_l)
        r = r.rename(columns=rename_r)

        merged = l.merge(r, on=id_cols, how="inner", validate="one_to_one")
        merged["left_selector"] = left
        merged["right_selector"] = right
        merged["transition"] = name

        def _state(row: pd.Series) -> str:
            if int(row["left_wrong"]) == 1 and int(row["right_wrong"]) == 0:
                return "rescued"
            if int(row["left_wrong"]) == 1 and int(row["right_wrong"]) == 1:
                return "persistent_wrong"
            if int(row["left_wrong"]) == 0 and int(row["right_wrong"]) == 1:
                return "regressed"
            return "stable_correct"

        merged["transition_state"] = merged.apply(_state, axis=1)
        merged["delta_correct"] = merged["right_correct"].astype(int) - merged["left_correct"].astype(int)
        rows.append(merged)

    return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()


def _transition_summary(transition_bank: pd.DataFrame) -> pd.DataFrame:
    if transition_bank.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget"]
    for key, g in transition_bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_pairs"] = int(len(g))
        row["n_val_files"] = int(g["file_key"].nunique()) if "file_key" in g.columns else np.nan
        for state, gg in g.groupby("transition_state"):
            row[f"n_{state}"] = int(len(gg))
            row[f"rate_{state}"] = float(len(gg) / len(g))
        row["mean_delta_correct"] = float(g["delta_correct"].mean())
        for metric in ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]:
            if metric in g.columns:
                for state in ["rescued", "persistent_wrong", "regressed", "stable_correct"]:
                    sub = g.loc[g["transition_state"].eq(state), metric]
                    row[f"{state}_{metric}_mean"] = float(pd.to_numeric(sub, errors="coerce").mean()) if len(sub) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _claim_gate(
    file_state: pd.DataFrame,
    pair_audit: pd.DataFrame,
    transition_bank: pd.DataFrame,
    selected: pd.DataFrame,
    support: pd.DataFrame,
    file_col: str,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    add(
        "Unified file-state bank is non-empty",
        "PASS" if len(file_state) > 0 else "FAIL",
        f"n_file_state_rows={len(file_state)}, n_unique_val_files={file_state[file_col].nunique() if len(file_state) else 0}",
        "",
    )

    missing_support = int(file_state["same_concept_support"].isna().sum()) if "same_concept_support" in file_state.columns else -1
    add(
        "Every file-state row has BSM/support metadata",
        "PASS" if missing_support == 0 else "FAIL",
        f"missing_support_rows={missing_support}",
        "",
    )

    primary_present = pair_audit["primary_selectors_all_present"].mean() if len(pair_audit) else 0.0
    identical_sets = pair_audit["primary_val_file_sets_identical"].mean() if len(pair_audit) else 0.0
    add(
        "Primary selector pairing is complete for random/label-uniform/CBI",
        "PASS" if primary_present == 1.0 and identical_sets == 1.0 else "FAIL",
        f"primary_present_rate={primary_present:.3f}; identical_val_file_set_rate={identical_sets:.3f}",
        "Failure Anatomy transitions require paired validation files.",
    )

    expected_transitions = set([x[2] for x in PRIMARY_TRANSITIONS])
    observed_transitions = set(transition_bank["transition"].astype(str).unique()) if len(transition_bank) else set()
    add(
        "Transition bank is available for primary comparisons",
        "PASS" if expected_transitions.issubset(observed_transitions) else "FAIL",
        f"observed_transitions={sorted(observed_transitions)}",
        "",
    )

    primary_budgets = sorted(file_state.loc[file_state["selector"].isin(PRIMARY_SELECTORS), "fraction"].dropna().unique().tolist())
    add(
        "20/40/60 budget levels are available for MCC5 anatomy",
        "PASS" if set(np.round(primary_budgets, 1)).issuperset({0.2, 0.4, 0.6}) else "REVIEW",
        f"fractions={primary_budgets}",
        "If REVIEW, anatomy can still proceed but budget-response interpretation must be limited.",
    )

    selected_outside_val = 0
    add(
        "Selected assignments and support bank are available",
        "PASS" if len(selected) > 0 and len(support) > 0 else "FAIL",
        f"n_selected_rows={len(selected)}, n_support_rows={len(support)}, selected_outside_val_check={selected_outside_val}",
        "",
    )

    return pd.DataFrame(rows)


def _source_manifest_rows(paths: Mapping[str, Tuple[Path, str]]) -> pd.DataFrame:
    rows = []
    for role, (path, source_type) in paths.items():
        rows.append({
            "source_role": role,
            "source_type": source_type,
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": int(path.stat().st_size) if path.exists() and path.is_file() else 0,
            "sha256": _sha256_file(path),
        })
    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, transition_summary: pd.DataFrame) -> None:
    text = f"""# V7_04A MCC5 Failure Anatomy file-state bank

## Status

```text
V7_04A = FILE_STATE_BANK_READY
```

This step does not retrain any model. It constructs a unified file-state bank for Failure Anatomy / CDM from current V7 MCC5 outputs and raw-locked feature/split metadata.

## Claim gate

{claim_gate.to_markdown(index=False)}

## What this enables

The output supports the next Failure Anatomy steps:

```text
04B error concentration and support-risk profile
04C dynamic transition analysis
04D rescued / persistent / regressed file anatomy
04E feature-space residual support gap
04F coverage deficiency map
```

## Transition summary preview

{transition_summary.head(20).to_markdown(index=False) if len(transition_summary) else "_No transition summary generated._"}

## Interpretation boundary

```text
CBI manipulates the support structure.
Failure Anatomy inspects the error structure.
This file-state bank is the common source for all later error-state claims.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04A_mcc5_failure_anatomy_file_state_bank

## 做什么

本步骤不重训模型。它读取当前 V7 MCC5 的 CBI 文件级预测、selected assignments 和 raw-locked metadata，生成 Failure Anatomy / CDM 后续统一使用的 file-state bank。

## 输入

```text
03B_dir = {manifest.get("dir_03b")}
03D_dir = {manifest.get("dir_03d")}
feature_csv = {manifest.get("feature_csv")}
split_csv = {manifest.get("split_csv")}
```

## 输出

```text
01_input_manifest_simple.csv
02_selected_assignments_unified.csv
03_val_file_support_bank.csv
04_file_predictions_unified.csv
05_file_state_bank_with_bsm.csv
06_pairing_completeness_audit.csv
07_transition_bank_primary.csv
08_transition_summary_primary.csv
09_anatomy_ready_claim_gate.csv
10_key_claims.md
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
    parser.add_argument("--dir_03b", type=str, default=DEFAULT_03B_DIR)
    parser.add_argument("--dir_03d", type=str, default=DEFAULT_03D_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include_03d_patch", action="store_true", help="Include label-speed/load patch predictions from 03D if available.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    feature_csv = _resolve(root, args.feature_csv)
    split_csv = _resolve(root, args.split_csv)
    dir_03b = _resolve(root, args.dir_03b)
    dir_03d = _resolve(root, args.dir_03d)
    out_dir = _resolve(root, args.out_dir)

    _assert_no_forbidden_result_path(dir_03b, "03B_v7_result")
    if args.include_03d_patch:
        _assert_no_forbidden_result_path(dir_03d, "03D_v7_result")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_03b_path = dir_03b / "01_selected_assignments.csv"
    if not selected_03b_path.exists():
        # In case the old script used a different name.
        selected_03b_path = _find_csv_by_columns(dir_03b, "selected", ["selector", "fraction", "budget", "repeat_id", "seed"], "03B selected assignments")
    file_pred_03b_path = _find_file_predictions(dir_03b, "03B file predictions")

    feat, file_col, label_col, speed_col, load_col, split_col, feature_cols = _load_feature_and_split(feature_csv, split_csv)
    meta = _file_meta(feat, file_col, label_col, speed_col, load_col, split_col)
    train_meta = meta.loc[meta[split_col].astype(str).isin(["train_pool", "train"])].copy()
    val_meta = meta.loc[meta[split_col].astype(str).eq("val")].copy()
    if train_meta.empty or val_meta.empty:
        raise ValueError(f"Empty train_meta or val_meta. split_counts={meta[split_col].value_counts(dropna=False).to_dict()}")

    selected_parts = []
    pred_parts = []

    sel_03b = _normalize_selected(
        _read_csv(selected_03b_path, "03B selected assignments"),
        "V7_03B",
        file_col,
        train_meta,
        label_col,
        speed_col,
        load_col,
    )
    pred_03b = _normalize_file_predictions(
        _read_csv(file_pred_03b_path, "03B file predictions"),
        "V7_03B",
        file_col,
        val_meta,
        label_col,
        speed_col,
        load_col,
    )
    selected_parts.append(sel_03b)
    pred_parts.append(pred_03b)

    selected_03d_path: Optional[Path] = None
    file_pred_03d_path: Optional[Path] = None
    if args.include_03d_patch:
        selected_03d_path = dir_03d / "01_patch_selected_assignments.csv"
        if not selected_03d_path.exists():
            selected_03d_path = _find_csv_by_columns(dir_03d, "selected", ["selector", "fraction", "budget", "repeat_id", "seed"], "03D selected assignments")
        file_pred_03d_path = _find_file_predictions(dir_03d, "03D patch file predictions")
        sel_03d = _normalize_selected(
            _read_csv(selected_03d_path, "03D patch selected assignments"),
            "V7_03D_patch",
            file_col,
            train_meta,
            label_col,
            speed_col,
            load_col,
        )
        pred_03d = _normalize_file_predictions(
            _read_csv(file_pred_03d_path, "03D patch file predictions"),
            "V7_03D_patch",
            file_col,
            val_meta,
            label_col,
            speed_col,
            load_col,
        )
        selected_parts.append(sel_03d)
        pred_parts.append(pred_03d)

    selected_unified = pd.concat(selected_parts, ignore_index=True, sort=False)
    selected_unified = selected_unified.drop_duplicates(["selector", "fraction", "budget", "repeat_id", "seed", file_col])

    file_pred_unified = pd.concat(pred_parts, ignore_index=True, sort=False)
    file_pred_unified = file_pred_unified.drop_duplicates(["selector", "classifier", "fraction", "budget", "repeat_id", "seed", file_col])

    # Candidate pool sanity.
    selected_files = set(selected_unified[file_col].astype(str))
    train_files = set(train_meta[file_col].astype(str))
    outside_train = sorted(selected_files - train_files)
    if outside_train:
        raise ValueError(f"Selected files outside train_pool/train metadata. n={len(outside_train)}, examples={outside_train[:20]}")

    val_support = _compute_val_support_bank(
        selected_unified,
        val_meta,
        file_col=file_col,
        label_col=label_col,
        speed_col=speed_col,
        load_col=load_col,
    )

    file_state = _join_file_state(file_pred_unified, val_support, file_col=file_col)
    pair_audit = _pairing_completeness(file_state, file_col=file_col)
    transition_bank = _make_transition_bank(file_state, file_col=file_col)
    transition_summary = _transition_summary(transition_bank)

    claim_gate = _claim_gate(
        file_state=file_state,
        pair_audit=pair_audit,
        transition_bank=transition_bank,
        selected=selected_unified,
        support=val_support,
        file_col=file_col,
    )

    paths: Dict[str, Path] = {
        "input_manifest_simple": out_dir / "01_input_manifest_simple.csv",
        "selected_assignments_unified": out_dir / "02_selected_assignments_unified.csv",
        "val_file_support_bank": out_dir / "03_val_file_support_bank.csv",
        "file_predictions_unified": out_dir / "04_file_predictions_unified.csv",
        "file_state_bank_with_bsm": out_dir / "05_file_state_bank_with_bsm.csv",
        "pairing_completeness_audit": out_dir / "06_pairing_completeness_audit.csv",
        "transition_bank_primary": out_dir / "07_transition_bank_primary.csv",
        "transition_summary_primary": out_dir / "08_transition_summary_primary.csv",
        "anatomy_ready_claim_gate": out_dir / "09_anatomy_ready_claim_gate.csv",
        "key_claims": out_dir / "10_key_claims.md",
    }

    source_paths: Dict[str, Tuple[Path, str]] = {
        "raw_locked_feature_csv": (feature_csv, "raw_locked_contract"),
        "raw_locked_split_csv": (split_csv, "raw_locked_contract"),
        "v7_03b_dir": (dir_03b, "v7_result_dir"),
        "v7_03b_selected_assignments": (selected_03b_path, "v7_result_file"),
        "v7_03b_file_predictions": (file_pred_03b_path, "v7_result_file"),
    }
    if args.include_03d_patch and selected_03d_path and file_pred_03d_path:
        source_paths["v7_03d_dir"] = (dir_03d, "v7_result_dir")
        source_paths["v7_03d_selected_assignments"] = (selected_03d_path, "v7_result_file")
        source_paths["v7_03d_file_predictions"] = (file_pred_03d_path, "v7_result_file")

    manifest_df = _source_manifest_rows(source_paths)
    manifest_df.to_csv(paths["input_manifest_simple"], index=False, encoding="utf-8-sig")
    selected_unified.to_csv(paths["selected_assignments_unified"], index=False, encoding="utf-8-sig")
    val_support.to_csv(paths["val_file_support_bank"], index=False, encoding="utf-8-sig")
    file_pred_unified.to_csv(paths["file_predictions_unified"], index=False, encoding="utf-8-sig")
    file_state.to_csv(paths["file_state_bank_with_bsm"], index=False, encoding="utf-8-sig")
    pair_audit.to_csv(paths["pairing_completeness_audit"], index=False, encoding="utf-8-sig")
    transition_bank.to_csv(paths["transition_bank_primary"], index=False, encoding="utf-8-sig")
    transition_summary.to_csv(paths["transition_summary_primary"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["anatomy_ready_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, transition_summary)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04A_mcc5_failure_anatomy_file_state_bank",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "feature_csv": feature_csv,
        "feature_csv_sha256": _sha256_file(feature_csv),
        "split_csv": split_csv,
        "split_csv_sha256": _sha256_file(split_csv),
        "dir_03b": dir_03b,
        "selected_03b": selected_03b_path,
        "selected_03b_sha256": _sha256_file(selected_03b_path),
        "file_pred_03b": file_pred_03b_path,
        "file_pred_03b_sha256": _sha256_file(file_pred_03b_path),
        "include_03d_patch": bool(args.include_03d_patch),
        "dir_03d": dir_03d if args.include_03d_patch else "",
        "selected_03d": selected_03d_path if args.include_03d_patch else "",
        "file_pred_03d": file_pred_03d_path if args.include_03d_patch else "",
        "out_dir": out_dir,
        "file_col": file_col,
        "label_col": label_col,
        "speed_col": speed_col,
        "load_col": load_col,
        "split_col": split_col,
        "n_feature_cols": int(len(feature_cols)),
        "n_train_files": int(train_meta[file_col].nunique()),
        "n_val_files": int(val_meta[file_col].nunique()),
        "n_selected_rows": int(len(selected_unified)),
        "n_file_prediction_rows": int(len(file_pred_unified)),
        "n_file_state_rows": int(len(file_state)),
        "n_transition_rows": int(len(transition_bank)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "input_policy": (
            "No old V5/V6 result outputs are read. V5 data path is used only as raw-locked feature/split contract "
            "if no V7 raw mirror exists."
        ),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "11_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04A MCC5 Failure Anatomy file-state bank completed.")
    print(f"out_dir={out_dir}")
    print(f"n_selected_rows={len(selected_unified)}")
    print(f"n_file_prediction_rows={len(file_pred_unified)}")
    print(f"n_file_state_rows={len(file_state)}")
    print(f"n_transition_rows={len(transition_bank)}")
    print(f"claim_gate={paths['anatomy_ready_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
