#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_06J_mcc5_thin_support_utilization_audit_v3.py

Purpose
-------
Targeted supplement for the manuscript Panel B:

    When label-uniform (LU) support is zero/thin and CBI adds 1–2
    same-concept training files, how strongly do C63+LightGBM,
    TinyCNN, and TinyResNet convert that newly available evidence
    into file-level diagnostic response?

This script DOES NOT redesign CBI and DOES NOT regenerate selectors.
It reuses the locked R20 selected-file lists from the existing V7_06A
output and reruns only:

    protocols: label_uniform_random, cbi_lucf_v1
    models:    C63+LightGBM, TinyCNN, TinyResNet
    repeats:   locked R20 repeat IDs (normally 20)

Core outputs
------------
00_input_contract_audit.csv
00B_c63_to_deep_file_key_map.csv
00C_file_key_namespace_diagnostic.csv
00D_file_key_namespace_resolution.json
01_selected_file_parity_audit.csv
02_deep_file_probabilities_by_run.csv
02B_deep_file_embeddings_by_run.csv
03_lightgbm_file_probabilities_by_run.csv
03B_c63_file_embeddings.csv
04_support_transition_by_file_run.csv
05_paired_thin_support_response_long.csv
06_response_summary_by_model_transition.csv
07_cross_model_paired_contrasts.csv
08_repeat_variability_summary.csv
09_embedding_separability_summary.csv
10_panelB_plot_source.csv
11_claim_gate.csv
12_source_r20_parity_summary.csv
fig_panelB_thin_support_utilization.png/pdf
run_manifest.json

Run modes
---------
audit : validate paths, locked selections, tensor/feature contracts; no training
smoke : first repeat only, both deep architectures + LightGBM
full  : all locked R20 repeats

Important
---------
- Evaluation is validation/file-level, consistent with the existing deep stress test.
- Test rows are not used.
- Softmax probabilities are called model-assigned true-class probabilities,
  not calibrated probabilities.
- Cross-model absolute probability comparisons are guarded by standardized
  response, NLL response, hard transition response, and paired contrasts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


PROTOCOL_LU = "label_uniform_random"
PROTOCOL_CBI = "cbi_lucf_v1"
LOCKED_PROTOCOLS = (PROTOCOL_LU, PROTOCOL_CBI)
LOCKED_ARCHS = ("tiny_cnn", "tiny_resnet")

BASE_RESULTS_REL = Path(
    "outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results"
)
DEFAULT_OUT_PARENT_REL = BASE_RESULTS_REL

DEFAULT_FEATURE_REL = Path(
    "data/kcte_rra_v5/MCC5/05_feature_sets/main_gearbox_xyz/C63_no_constant_time.csv"
)
DEFAULT_SPLIT_REL = Path(
    "data/kcte_rra_v5/MCC5/02_splits/fixed_split_assignments.csv"
)

REQUIRED_R20_FILES = (
    "04_file_meta_used.csv",
    "05_selected_files_by_protocol_seed.csv",
    "08_filelevel_metrics_by_run.csv",
    "10_file_predictions_by_run.csv",
    "15_run_manifest.json",
)

EPS = 1e-12


# ---------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------

def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        xf = float(x)
        return None if math.isnan(xf) else xf
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault),
        encoding="utf-8",
    )


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    return {}


def read_csv_any(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    try:
        return pd.read_csv(path, engine="python", encoding_errors="ignore")
    except Exception:
        return pd.DataFrame()


def sha256_file(path: Path, max_bytes: int = 2 * 1024 * 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_bytes:
        return "SKIPPED_LARGE"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_string_list(values: Iterable[str]) -> str:
    text = "\n".join(sorted(map(str, values))).encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def write_hashes(out_dir: Path) -> None:
    rows = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append(
                {
                    "path": str(p),
                    "size_bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )
    pd.DataFrame(rows).to_csv(
        out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig"
    )


def resolve(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_module_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_project_script(root: Path, filename: str) -> Path:
    direct = [
        root / filename,
        root / "src" / "kcte_rra_v7" / "MCC5" / "06_robustness_external_support" / filename,
        root / "src" / "kcte_rra_v7" / "MCC5" / "01_protocol_ladder" / filename,
        root / "src" / "kcte_rra_v7" / filename,
    ]
    for p in direct:
        if p.exists():
            return p

    src = root / "src"
    if src.exists():
        hits = sorted(src.rglob(filename))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"Cannot locate {filename}. Put it under the current V7 src tree."
    )


# ---------------------------------------------------------------------
# Locked R20 source detection
# ---------------------------------------------------------------------

def inspect_r20_candidate(path: Path) -> Dict[str, Any]:
    missing = [name for name in REQUIRED_R20_FILES if not (path / name).exists()]
    row: Dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "missing": ",".join(missing),
        "has_required_files": len(missing) == 0,
        "n_metric_rows": 0,
        "n_repeats": 0,
        "n_architectures": 0,
        "n_protocols": 0,
        "n_pass_rows": 0,
        "max_test_rows_used": None,
        "mtime": path.stat().st_mtime if path.exists() else 0,
    }
    metrics_path = path / "08_filelevel_metrics_by_run.csv"
    if metrics_path.exists():
        df = read_csv_any(metrics_path)
        row["n_metric_rows"] = int(len(df))
        if "repeat_id" in df.columns:
            row["n_repeats"] = int(
                pd.to_numeric(df["repeat_id"], errors="coerce").dropna().nunique()
            )
        if "architecture" in df.columns:
            row["n_architectures"] = int(df["architecture"].astype(str).nunique())
        if "protocol" in df.columns:
            row["n_protocols"] = int(df["protocol"].astype(str).nunique())
        if "status" in df.columns:
            row["n_pass_rows"] = int((df["status"].astype(str) == "PASS").sum())
        if "n_test_rows_used" in df.columns:
            row["max_test_rows_used"] = int(
                pd.to_numeric(df["n_test_rows_used"], errors="coerce")
                .fillna(0)
                .max()
            )
    return row


def detect_r20_source(root: Path, explicit: str = "") -> Tuple[Path, pd.DataFrame]:
    base = root / BASE_RESULTS_REL
    if explicit:
        p = resolve(root, explicit)
        info = inspect_r20_candidate(p)
        if not info["has_required_files"]:
            raise FileNotFoundError(f"Invalid explicit R20 source: {info}")
        return p, pd.DataFrame([info])

    rows = []
    if not base.exists():
        raise FileNotFoundError(base)
    for p in base.iterdir():
        if p.is_dir():
            info = inspect_r20_candidate(p)
            if info["has_required_files"]:
                rows.append(info)
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        raise FileNotFoundError(f"No valid 06A output found under {base}")

    r20 = candidates[
        (candidates["n_repeats"].astype(int) >= 20)
        & (candidates["n_metric_rows"].astype(int) >= 120)
        & (candidates["n_architectures"].astype(int) >= 2)
        & (candidates["n_protocols"].astype(int) >= 3)
    ].copy()
    if r20.empty:
        raise RuntimeError(
            "No complete R20 06A source detected. "
            f"Candidates={candidates.to_dict(orient='records')}"
        )
    r20 = r20.sort_values(
        ["n_repeats", "n_metric_rows", "mtime"],
        ascending=[False, False, False],
    )
    return Path(str(r20.iloc[0]["path"])), candidates



# ---------------------------------------------------------------------
# Cross-representation file-key namespace reconciliation
# ---------------------------------------------------------------------

def _identifier_columns(df: pd.DataFrame) -> List[str]:
    """Return plausible file/record identifier columns, excluding window indices."""
    cols: List[str] = []
    deny = re.compile(r"(window|tensor|row|sample|fold|class|label|speed|load|split)", re.I)
    allow = re.compile(r"(file|record|source|path|name|key|id)", re.I)
    for c in df.columns:
        if deny.search(str(c)):
            continue
        if allow.search(str(c)) or str(c) == "file_key":
            cols.append(str(c))
    if "file_key" in df.columns and "file_key" not in cols:
        cols.insert(0, "file_key")
    return cols


def _canonical_identifier(value: Any, mode: str) -> str:
    s = "" if pd.isna(value) else str(value).strip()
    s = s.replace("\\\\", "/")
    s = re.sub(r"/+", "/", s)
    low = s.lower()

    base = low.rsplit("/", 1)[-1]
    stem = base
    for ext in (".csv", ".npy", ".npz", ".mat", ".txt", ".parquet", ".pkl", ".pickle"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break

    if mode == "raw":
        return low
    if mode == "basename":
        return base
    if mode == "stem":
        return stem
    if mode == "raw_compact":
        return re.sub(r"[^a-z0-9]+", "", low)
    if mode == "basename_compact":
        return re.sub(r"[^a-z0-9]+", "", base)
    if mode == "stem_compact":
        return re.sub(r"[^a-z0-9]+", "", stem)
    raise ValueError(mode)


def _file_level_identifier_frame(
    df: pd.DataFrame,
    file_key_col: str = "file_key",
) -> pd.DataFrame:
    if file_key_col not in df.columns:
        raise RuntimeError(f"Missing {file_key_col}")
    candidate_cols = _identifier_columns(df)
    keep = [file_key_col]
    for c in [
        "effective_split",
        "label_8class",
        "speed_condition",
        "load_condition",
    ]:
        if c in df.columns and c not in keep:
            keep.append(c)
    for c in candidate_cols:
        if c not in keep:
            keep.append(c)
    out = (
        df[keep]
        .sort_values(file_key_col)
        .groupby(file_key_col, as_index=False, sort=True)
        .first()
    )
    return out


def reconcile_c63_to_deep_file_keys(
    deep_file_meta: pd.DataFrame,
    feature_rows: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Resolve namespace-only differences between deep tensor file_key and C63 file_key.

    A mapping is accepted only when:
    1) all train_pool + val files match one-to-one;
    2) normalized identifiers are unique on both sides;
    3) split, label, speed and load metadata agree after mapping.

    No concept-order or fuzzy matching is used.
    """
    deep = _file_level_identifier_frame(deep_file_meta)
    feat = _file_level_identifier_frame(feature_rows)

    deep = deep[
        deep["effective_split"].astype(str).isin(["train_pool", "val"])
    ].copy()
    feat = feat[
        feat["effective_split"].astype(str).isin(["train_pool", "val"])
    ].copy()

    deep["file_key"] = deep["file_key"].astype(str)
    feat["file_key"] = feat["file_key"].astype(str)

    direct_deep = set(deep["file_key"])
    direct_feat = set(feat["file_key"])
    diagnostics: List[Dict[str, Any]] = []

    if direct_deep == direct_feat:
        mapping_df = pd.DataFrame(
            {
                "c63_file_key_original": sorted(direct_feat),
                "deep_file_key": sorted(direct_deep),
                "match_token": sorted(direct_deep),
                "deep_identifier_column": "file_key",
                "c63_identifier_column": "file_key",
                "normalization_mode": "direct",
            }
        )
        out = feature_rows.copy()
        out["file_key_original_06J"] = out["file_key"].astype(str)
        info = {
            "status": "PASS_DIRECT",
            "method": "direct file_key equality",
            "n_mapped": len(mapping_df),
            "metadata_mismatches": 0,
        }
        return out, mapping_df, pd.DataFrame(), info

    deep_cols = _identifier_columns(deep)
    feat_cols = _identifier_columns(feat)
    modes = [
        "raw",
        "basename",
        "stem",
        "raw_compact",
        "basename_compact",
        "stem_compact",
    ]
    valid_matches: List[Tuple[int, str, str, str, pd.DataFrame, int]] = []

    expected_n = len(deep)
    for dc in deep_cols:
        # Build an explicit identifier-value column.  When dc == "file_key",
        # selecting ["file_key", dc] would create duplicate column names and
        # d[dc] would return a DataFrame rather than a Series.
        dvals = deep[["file_key"]].copy()
        dvals["__identifier_value"] = deep[dc].to_numpy()
        dvals = dvals.dropna(subset=["file_key", "__identifier_value"]).copy()
        if len(dvals) != expected_n:
            continue
        for fc in feat_cols:
            fvals = feat[["file_key"]].copy()
            fvals["__identifier_value"] = feat[fc].to_numpy()
            fvals = fvals.dropna(subset=["file_key", "__identifier_value"]).copy()
            if len(fvals) != len(feat):
                continue
            for mode in modes:
                d = dvals.copy()
                f = fvals.copy()
                d["token"] = d["__identifier_value"].map(
                    lambda x: _canonical_identifier(x, mode)
                )
                f["token"] = f["__identifier_value"].map(
                    lambda x: _canonical_identifier(x, mode)
                )
                d = d[d["token"].astype(str) != ""]
                f = f[f["token"].astype(str) != ""]

                d_unique = int(d["token"].nunique()) == len(d)
                f_unique = int(f["token"].nunique()) == len(f)
                overlap = len(set(d["token"]) & set(f["token"]))
                exact = (
                    len(d) == expected_n
                    and len(f) == len(feat)
                    and d_unique
                    and f_unique
                    and set(d["token"]) == set(f["token"])
                    and len(d) == len(f)
                )
                diagnostics.append(
                    {
                        "deep_identifier_column": dc,
                        "c63_identifier_column": fc,
                        "normalization_mode": mode,
                        "n_deep_files": len(d),
                        "n_c63_files": len(f),
                        "n_token_overlap": overlap,
                        "deep_tokens_unique": d_unique,
                        "c63_tokens_unique": f_unique,
                        "exact_one_to_one_token_match": exact,
                    }
                )
                if not exact:
                    continue

                dmap = d.rename(
                    columns={
                        "file_key": "deep_file_key",
                        "token": "match_token",
                    }
                )[["deep_file_key", "match_token"]]
                fmap = f.rename(
                    columns={
                        "file_key": "c63_file_key_original",
                        "token": "match_token",
                    }
                )[["c63_file_key_original", "match_token"]]
                mapping = fmap.merge(
                    dmap,
                    on="match_token",
                    how="inner",
                    validate="one_to_one",
                )
                mapping["deep_identifier_column"] = dc
                mapping["c63_identifier_column"] = fc
                mapping["normalization_mode"] = mode

                # Metadata contract after mapping.
                fmeta = feat[
                    [
                        "file_key",
                        "effective_split",
                        "label_8class",
                        "speed_condition",
                        "load_condition",
                    ]
                ].rename(
                    columns={
                        "file_key": "c63_file_key_original",
                        "effective_split": "effective_split_c63",
                        "label_8class": "label_8class_c63",
                        "speed_condition": "speed_condition_c63",
                        "load_condition": "load_condition_c63",
                    }
                )
                dmeta = deep[
                    [
                        "file_key",
                        "effective_split",
                        "label_8class",
                        "speed_condition",
                        "load_condition",
                    ]
                ].rename(
                    columns={
                        "file_key": "deep_file_key",
                        "effective_split": "effective_split_deep",
                        "label_8class": "label_8class_deep",
                        "speed_condition": "speed_condition_deep",
                        "load_condition": "load_condition_deep",
                    }
                )
                check = mapping.merge(
                    fmeta, on="c63_file_key_original", validate="one_to_one"
                ).merge(dmeta, on="deep_file_key", validate="one_to_one")
                mismatch = np.zeros(len(check), dtype=bool)
                for left, right in [
                    ("effective_split_c63", "effective_split_deep"),
                    ("label_8class_c63", "label_8class_deep"),
                    ("speed_condition_c63", "speed_condition_deep"),
                    ("load_condition_c63", "load_condition_deep"),
                ]:
                    mismatch |= (
                        check[left].astype(str).str.strip().str.lower()
                        != check[right].astype(str).str.strip().str.lower()
                    ).to_numpy()
                n_mismatch = int(mismatch.sum())

                # Prefer semantically named same-column matches and less aggressive transforms.
                score = 0
                if dc == fc:
                    score += 100
                if dc == "file_key":
                    score += 25
                if fc == "file_key":
                    score += 25
                score += {
                    "raw": 60,
                    "basename": 50,
                    "stem": 45,
                    "raw_compact": 30,
                    "basename_compact": 20,
                    "stem_compact": 15,
                }[mode]
                score -= n_mismatch * 1000
                valid_matches.append((score, dc, fc, mode, mapping, n_mismatch))

    diag_df = pd.DataFrame(diagnostics)
    if not valid_matches:
        info = {
            "status": "FAIL_NO_SAFE_ONE_TO_ONE_MAPPING",
            "method": "",
            "n_mapped": 0,
            "metadata_mismatches": None,
            "n_deep_train_val_files": len(deep),
            "n_c63_train_val_files": len(feat),
        }
        return feature_rows.copy(), pd.DataFrame(), diag_df, info

    valid_matches.sort(key=lambda x: x[0], reverse=True)
    score, dc, fc, mode, mapping_df, n_mismatch = valid_matches[0]
    if n_mismatch != 0:
        info = {
            "status": "FAIL_METADATA_MISMATCH",
            "method": f"{dc}<->{fc} via {mode}",
            "n_mapped": len(mapping_df),
            "metadata_mismatches": n_mismatch,
        }
        return feature_rows.copy(), mapping_df, diag_df, info

    key_map = dict(
        zip(
            mapping_df["c63_file_key_original"].astype(str),
            mapping_df["deep_file_key"].astype(str),
        )
    )
    out = feature_rows.copy()
    out["file_key_original_06J"] = out["file_key"].astype(str)
    relevant = out["effective_split"].astype(str).isin(["train_pool", "val"])
    mapped = out.loc[relevant, "file_key"].astype(str).map(key_map)
    if mapped.isna().any():
        missing = sorted(
            out.loc[relevant & mapped.isna(), "file_key"]
            .astype(str)
            .unique()
        )
        raise RuntimeError(
            f"Safe namespace mapping found but some C63 rows were unmapped: {missing[:10]}"
        )
    out.loc[relevant, "file_key"] = mapped.to_numpy()

    info = {
        "status": "PASS_NAMESPACE_RECONCILED",
        "method": f"{dc}<->{fc} via {mode}",
        "n_mapped": len(mapping_df),
        "metadata_mismatches": 0,
        "score": score,
    }
    return out, mapping_df, diag_df, info


# ---------------------------------------------------------------------
# Support transition construction
# ---------------------------------------------------------------------

def normalize_source_selected(df: pd.DataFrame) -> pd.DataFrame:
    required = {"protocol", "repeat_id", "seed", "file_key"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Selected-file table missing columns: {sorted(missing)}")
    out = df.copy()
    out["protocol"] = out["protocol"].astype(str)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    out["file_key"] = out["file_key"].astype(str)
    return out[out["protocol"].isin(LOCKED_PROTOCOLS)].reset_index(drop=True)


def transition_label(n_lu: int, n_cbi: int) -> str:
    if n_lu == 0 and n_cbi == 1:
        return "newly_covered_0_to_1"
    if n_lu == 0 and n_cbi == 2:
        return "newly_covered_0_to_2"
    if n_lu == 0 and n_cbi in (1, 2):
        return "newly_covered_0_to_1or2"
    if n_lu == 1 and n_cbi == 2:
        return "thin_thickened_1_to_2"
    if n_lu == 1 and n_cbi >= 2:
        return "thin_thickened_1_to_ge2"
    if n_lu == 1 and n_cbi == 1:
        return "unchanged_thin_1_to_1"
    if n_lu >= 2 and n_cbi >= 2:
        return "stable_thicker_ge2_to_ge2"
    if n_cbi < n_lu:
        return "support_reallocated_down"
    if n_cbi > n_lu:
        return "support_increased_other"
    return "support_unchanged_other"


def build_support_transition(
    selected: pd.DataFrame,
    file_meta: pd.DataFrame,
    repeat_ids: Sequence[int],
) -> pd.DataFrame:
    fm = file_meta.copy()
    fm["file_key"] = fm["file_key"].astype(str)
    fm["concept"] = (
        fm["label_8class"].astype(str)
        + "|"
        + fm["speed_condition"].astype(str)
        + "|"
        + fm["load_condition"].astype(str)
    )
    train = fm[fm["effective_split"].astype(str) == "train_pool"].copy()
    val = fm[fm["effective_split"].astype(str) == "val"].copy()
    if train.empty or val.empty:
        raise RuntimeError("Empty train_pool or val file metadata.")

    rows = []
    train_idx = train.set_index("file_key", drop=False)
    for repeat_id in repeat_ids:
        sub = selected[selected["repeat_id"] == int(repeat_id)]
        seed_values = sorted(sub["seed"].unique())
        if len(seed_values) != 1:
            raise RuntimeError(
                f"repeat={repeat_id} has seed values={seed_values}; expected one."
            )
        seed = int(seed_values[0])
        sets: Dict[str, set[str]] = {}
        counts: Dict[str, Dict[str, int]] = {}
        for protocol in LOCKED_PROTOCOLS:
            files = set(
                sub.loc[sub["protocol"] == protocol, "file_key"].astype(str)
            )
            sets[protocol] = files
            missing_files = sorted(files - set(train_idx.index.astype(str)))
            if missing_files:
                raise RuntimeError(
                    f"repeat={repeat_id} protocol={protocol}: selected files "
                    f"not in train metadata: {missing_files[:10]}"
                )
            concept_counts = (
                train_idx.loc[sorted(files), "concept"].astype(str).value_counts()
            )
            counts[protocol] = concept_counts.to_dict()

        for _, r in val.iterrows():
            concept = str(r["concept"])
            n_lu = int(counts[PROTOCOL_LU].get(concept, 0))
            n_cbi = int(counts[PROTOCOL_CBI].get(concept, 0))
            primary = transition_label(n_lu, n_cbi)
            rows.append(
                {
                    "repeat_id": int(repeat_id),
                    "seed": seed,
                    "file_key": str(r["file_key"]),
                    "true_label": str(r["label_8class"]),
                    "speed_condition": str(r["speed_condition"]),
                    "load_condition": str(r["load_condition"]),
                    "concept": concept,
                    "support_lu": n_lu,
                    "support_cbi": n_cbi,
                    "delta_support": n_cbi - n_lu,
                    "transition_exact": f"{n_lu}_to_{n_cbi}",
                    "transition_primary": primary,
                    "is_newly_covered_0_to_1or2": int(
                        n_lu == 0 and n_cbi in (1, 2)
                    ),
                    "is_thin_thickened_1_to_ge2": int(
                        n_lu == 1 and n_cbi >= 2
                    ),
                    "selected_hash_lu": hash_string_list(sets[PROTOCOL_LU]),
                    "selected_hash_cbi": hash_string_list(sets[PROTOCOL_CBI]),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# File-level probability/embedding helpers
# ---------------------------------------------------------------------

def probability_diagnostics(
    probabilities: np.ndarray,
    true_ids: np.ndarray,
) -> Dict[str, np.ndarray]:
    p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1.0)
    y = np.asarray(true_ids, dtype=int)
    idx = np.arange(len(y))
    p_true = p[idx, y]
    p_max = p.max(axis=1)
    p_other = p.copy()
    p_other[idx, y] = -np.inf
    max_other = p_other.max(axis=1)
    margin = p_true - max_other
    entropy = -(p * np.log(p)).sum(axis=1)
    return {
        "p_true": p_true,
        "p_pred_max": p_max,
        "true_class_margin": margin,
        "prediction_entropy": entropy,
        "nll_true": -np.log(p_true),
    }


def aggregate_window_outputs(
    val_df: pd.DataFrame,
    tensor_rows: np.ndarray,
    probabilities: np.ndarray,
    embeddings: Optional[np.ndarray],
    label_to_id: Dict[str, int],
    id_to_label: Dict[int, str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tensor_rows = np.asarray(tensor_rows, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=float)
    if len(tensor_rows) != len(probs):
        raise RuntimeError("tensor_rows/probabilities length mismatch.")

    pcols = [f"p__{id_to_label[i]}" for i in range(probs.shape[1])]
    pred = pd.DataFrame(probs, columns=pcols)
    pred["tensor_row"] = tensor_rows

    base_cols = [
        "tensor_row",
        "file_key",
        "label_8class",
        "speed_condition",
        "load_condition",
        "window_id",
    ]
    base = val_df[base_cols].copy()
    merged = base.merge(pred, on="tensor_row", how="inner", validate="one_to_one")

    if embeddings is not None:
        emb = np.asarray(embeddings, dtype=float)
        if len(emb) != len(tensor_rows):
            raise RuntimeError("embedding/probability length mismatch.")
        ecols = [f"e__{i:03d}" for i in range(emb.shape[1])]
        edf = pd.DataFrame(emb, columns=ecols)
        edf["tensor_row"] = tensor_rows
        merged = merged.merge(edf, on="tensor_row", how="left", validate="one_to_one")
    else:
        ecols = []

    agg_cols = pcols + ecols
    file_agg = merged.groupby("file_key", sort=True)[agg_cols].mean().reset_index()
    meta = merged[
        ["file_key", "label_8class", "speed_condition", "load_condition"]
    ].drop_duplicates("file_key")
    file_agg = file_agg.merge(meta, on="file_key", how="left", validate="one_to_one")

    parr = file_agg[pcols].to_numpy(dtype=float)
    pred_ids = np.argmax(parr, axis=1)
    true_ids = (
        file_agg["label_8class"].astype(str).map(label_to_id).to_numpy(dtype=int)
    )
    diag = probability_diagnostics(parr, true_ids)

    file_prob = file_agg[
        ["file_key", "label_8class", "speed_condition", "load_condition"] + pcols
    ].copy()
    file_prob = file_prob.rename(columns={"label_8class": "true_label"})
    file_prob["true_label_id"] = true_ids
    file_prob["pred_label_id"] = pred_ids
    file_prob["pred_label"] = [id_to_label[int(i)] for i in pred_ids]
    file_prob["is_correct"] = (true_ids == pred_ids).astype(int)
    for k, v in diag.items():
        file_prob[k] = v
    file_prob["n_windows"] = (
        file_prob["file_key"]
        .map(merged.groupby("file_key").size().to_dict())
        .astype(int)
    )

    if ecols:
        file_emb = file_agg[
            ["file_key", "label_8class", "speed_condition", "load_condition"]
            + ecols
        ].copy()
        file_emb = file_emb.rename(columns={"label_8class": "true_label"})
    else:
        file_emb = pd.DataFrame()

    window_prob = merged[
        [
            "tensor_row",
            "file_key",
            "label_8class",
            "speed_condition",
            "load_condition",
            "window_id",
        ]
        + pcols
    ].copy()
    window_prob = window_prob.rename(columns={"label_8class": "true_label"})
    window_true_ids = (
        window_prob["true_label"].astype(str).map(label_to_id).to_numpy(dtype=int)
    )
    window_parr = window_prob[pcols].to_numpy(dtype=float)
    window_diag = probability_diagnostics(window_parr, window_true_ids)
    window_pred_ids = np.argmax(window_parr, axis=1)
    window_prob["pred_label_id"] = window_pred_ids
    window_prob["pred_label"] = [id_to_label[int(i)] for i in window_pred_ids]
    window_prob["is_correct"] = (window_pred_ids == window_true_ids).astype(int)
    for k, v in window_diag.items():
        window_prob[k] = v

    return file_prob, file_emb, window_prob


# ---------------------------------------------------------------------
# Deep rerun using the original 06A architecture/training contract
# ---------------------------------------------------------------------

def evaluate_deep(
    deep_mod: Any,
    model: Any,
    X: np.ndarray,
    val_df: pd.DataFrame,
    label_to_id: Dict[str, int],
    id_to_label: Dict[int, str],
    batch_size: int,
    loader_workers: int,
    device: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    torch, nn, F, Dataset, DataLoader = deep_mod.import_torch_modules()
    WindowDataset = deep_mod.build_dataset_class(X, label_to_id)
    loader = DataLoader(
        WindowDataset(val_df),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(loader_workers),
        pin_memory=str(device).startswith("cuda"),
    )

    embedding_parts: List[np.ndarray] = []

    def pre_fc_hook(_module, inputs):
        embedding_parts.append(inputs[0].detach().cpu().numpy())

    handle = model.fc.register_forward_pre_hook(pre_fc_hook)
    prob_parts: List[np.ndarray] = []
    row_parts: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for xb, _yb, tensor_rows in loader:
            xb = xb.to(device, non_blocking=True)
            prob = F.softmax(model(xb), dim=1).detach().cpu().numpy()
            prob_parts.append(prob)
            row_parts.append(tensor_rows.detach().cpu().numpy())
    handle.remove()

    probs = (
        np.concatenate(prob_parts, axis=0)
        if prob_parts
        else np.zeros((0, len(label_to_id)), dtype=float)
    )
    rows = (
        np.concatenate(row_parts)
        if row_parts
        else np.asarray([], dtype=np.int64)
    )
    embeddings = (
        np.concatenate(embedding_parts, axis=0)
        if embedding_parts
        else np.zeros((len(rows), 0), dtype=float)
    )
    return aggregate_window_outputs(
        val_df,
        rows,
        probs,
        embeddings,
        label_to_id,
        id_to_label,
    )


def train_deep_run(
    deep_mod: Any,
    X: np.ndarray,
    meta: pd.DataFrame,
    file_meta: pd.DataFrame,
    selected_files: Sequence[str],
    label_to_id: Dict[str, int],
    id_to_label: Dict[int, str],
    architecture: str,
    seed: int,
    args: argparse.Namespace,
    checkpoint_path: Optional[Path],
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    torch, nn, F, Dataset, DataLoader = deep_mod.import_torch_modules()
    deep_mod.seed_all(int(seed))

    selected = set(map(str, selected_files))
    train_df = meta[
        (meta["effective_split"].astype(str) == "train_pool")
        & (meta["file_key"].astype(str).isin(selected))
    ].copy()
    val_df = meta[meta["effective_split"].astype(str) == "val"].copy()
    train_file_meta = file_meta[
        (file_meta["effective_split"].astype(str) == "train_pool")
        & (file_meta["file_key"].astype(str).isin(selected))
    ].copy()

    actual = set(train_df["file_key"].astype(str).unique())
    if actual != selected:
        raise RuntimeError(
            f"Deep train files differ from locked selection. "
            f"missing={sorted(selected-actual)[:10]} extra={sorted(actual-selected)[:10]}"
        )

    WindowDataset = deep_mod.build_dataset_class(X, label_to_id)
    train_loader = DataLoader(
        WindowDataset(train_df),
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.loader_workers),
        pin_memory=str(args.device_resolved).startswith("cuda"),
    )
    val_loader = DataLoader(
        WindowDataset(val_df),
        batch_size=int(args.batch_size) * int(args.val_batch_multiplier),
        shuffle=False,
        num_workers=int(args.loader_workers),
        pin_memory=str(args.device_resolved).startswith("cuda"),
    )

    model = deep_mod.build_model(
        architecture,
        int(X.shape[1]),
        len(label_to_id),
        int(args.base_channels),
        float(args.dropout),
    ).to(args.device_resolved)
    weights, counts = deep_mod.class_weights_from_selected_files(
        train_file_meta, label_to_id
    )
    criterion = nn.CrossEntropyLoss(weight=weights.to(args.device_resolved))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    best_score = -np.inf
    best_epoch = 0
    best_state = None
    best_snapshot: Dict[str, Any] = {}
    wait = 0
    hist_rows = []

    for epoch in range(1, int(args.epochs) + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0

        for batch_id, (xb, yb, _rows) in enumerate(train_loader, start=1):
            xb = xb.to(args.device_resolved, non_blocking=True)
            yb = yb.to(args.device_resolved, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * int(yb.numel())
            pred = torch.argmax(logits, dim=1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())

            if int(args.log_every_batches) > 0 and (
                batch_id == 1
                or batch_id % int(args.log_every_batches) == 0
                or batch_id == len(train_loader)
            ):
                print(
                    f"[TRAIN] arch={architecture} epoch={epoch}/{args.epochs} "
                    f"batch={batch_id}/{len(train_loader)} "
                    f"loss={total_loss/max(total,1):.6f} "
                    f"acc={correct/max(total,1):.6f}",
                    flush=True,
                )

        model.eval()
        prob_parts = []
        row_parts = []
        val_loss_sum = 0.0
        val_total = 0
        with torch.no_grad():
            for xb, yb, row_ids in val_loader:
                xb = xb.to(args.device_resolved, non_blocking=True)
                yb = yb.to(args.device_resolved, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                prob = F.softmax(logits, dim=1)
                val_loss_sum += float(loss.item()) * int(yb.numel())
                val_total += int(yb.numel())
                prob_parts.append(prob.detach().cpu().numpy())
                row_parts.append(row_ids.detach().cpu().numpy())

        probs = np.concatenate(prob_parts, axis=0)
        row_ids = np.concatenate(row_parts)
        epoch_pred = deep_mod.file_predictions_from_prob_rows(
            val_df, row_ids, probs, label_to_id, id_to_label
        )
        fm = deep_mod.file_metrics(epoch_pred, len(label_to_id))
        early_map = {
            "val_file_acc": fm["file_acc"],
            "val_file_macro_f1": fm["file_macro_f1"],
            "val_file_balanced_acc": fm["file_balanced_acc"],
            "val_file_gmean": fm["file_gmean"],
            "val_file_min_recall": fm["file_min_recall"],
        }
        if args.early_metric not in early_map:
            raise RuntimeError(
                f"06J supports file-level early metrics only; got {args.early_metric}"
            )

        score = float(early_map[args.early_metric])
        hist_rows.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total, 1),
                "train_window_acc": correct / max(total, 1),
                "val_loss": val_loss_sum / max(val_total, 1),
                **early_map,
                "early_metric": args.early_metric,
                "early_metric_value": score,
                "elapsed_sec": time.time() - start,
            }
        )
        print(
            f"[EPOCH] arch={architecture} epoch={epoch}/{args.epochs} "
            f"macroF1={fm['file_macro_f1']:.6f} "
            f"gmean={fm['file_gmean']:.6f} "
            f"early={args.early_metric}:{score:.6f}",
            flush=True,
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_snapshot = dict(hist_rows[-1])
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if int(args.patience) > 0 and wait >= int(args.patience):
                break

    if best_state is None:
        raise RuntimeError("No deep best_state captured.")
    model.load_state_dict(best_state)

    file_prob, file_emb, window_prob = evaluate_deep(
        deep_mod,
        model,
        X,
        val_df,
        label_to_id,
        id_to_label,
        int(args.batch_size) * int(args.val_batch_multiplier),
        int(args.loader_workers),
        args.device_resolved,
    )
    metrics = deep_mod.file_metrics(
        file_prob.rename(
            columns={
                "true_label": "true_label",
            }
        ),
        len(label_to_id),
    )
    metrics.update(
        {
            "best_epoch": int(best_epoch),
            "best_early_metric": args.early_metric,
            "best_early_metric_value": float(best_score),
            "epochs_ran": len(hist_rows),
            "n_train_files": int(len(selected)),
            "n_train_windows": int(len(train_df)),
            "n_val_files": int(file_prob["file_key"].nunique()),
            "n_val_windows": int(len(val_df)),
            "class_counts_json": json.dumps(
                {
                    id_to_label[i]: int(counts[i])
                    for i in range(len(counts))
                },
                ensure_ascii=False,
            ),
        }
    )

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": architecture,
                "seed": int(seed),
                "state_dict": best_state,
                "label_to_id": label_to_id,
                "id_to_label": id_to_label,
                "best_epoch": int(best_epoch),
                "best_snapshot": best_snapshot,
                "selected_files": sorted(selected),
                "selected_files_hash": hash_string_list(selected),
                "hyperparameters": {
                    "epochs": int(args.epochs),
                    "patience": int(args.patience),
                    "early_metric": args.early_metric,
                    "batch_size": int(args.batch_size),
                    "lr": float(args.lr),
                    "weight_decay": float(args.weight_decay),
                    "base_channels": int(args.base_channels),
                    "dropout": float(args.dropout),
                },
            },
            checkpoint_path,
        )

    return (
        metrics,
        file_prob,
        file_emb,
        window_prob,
        pd.DataFrame(hist_rows),
    )


# ---------------------------------------------------------------------
# LightGBM run using original 01C contract
# ---------------------------------------------------------------------

def run_lightgbm(
    ladder_mod: Any,
    feat: pd.DataFrame,
    feature_cols: Sequence[str],
    selected_files: Sequence[str],
    label_to_id: Dict[str, int],
    id_to_label: Dict[int, str],
    seed: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    LGBMClassifier = ladder_mod.import_lightgbm()
    selected = set(map(str, selected_files))
    train = feat[
        (feat["effective_split"].astype(str) == "train_pool")
        & (feat["file_key"].astype(str).isin(selected))
    ].copy()
    val = feat[feat["effective_split"].astype(str) == "val"].copy()

    actual = set(train["file_key"].astype(str).unique())
    if actual != selected:
        raise RuntimeError(
            f"LightGBM train files differ from locked selection. "
            f"missing={sorted(selected-actual)[:10]} extra={sorted(actual-selected)[:10]}"
        )

    X_train = train[list(feature_cols)].to_numpy(dtype=float)
    y_train = (
        train["label_8class"].astype(str).map(label_to_id).to_numpy(dtype=int)
    )
    X_val = val[list(feature_cols)].to_numpy(dtype=float)

    model_args = SimpleNamespace(
        n_estimators=int(args.n_estimators),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        max_depth=int(args.max_depth),
        subsample=float(args.subsample),
        colsample_bytree=float(args.colsample_bytree),
        reg_alpha=float(args.reg_alpha),
        reg_lambda=float(args.reg_lambda),
        n_jobs=int(args.n_jobs),
    )
    model = ladder_mod.make_model(
        LGBMClassifier, int(seed), len(label_to_id), model_args
    )
    model.fit(X_train, y_train)

    raw = np.asarray(model.predict_proba(X_val), dtype=float)
    full = np.zeros((len(raw), len(label_to_id)), dtype=float)
    for j, cls in enumerate(model.classes_):
        full[:, int(cls)] = raw[:, j]

    pcols = [f"p__{id_to_label[i]}" for i in range(len(label_to_id))]
    bank = val[
        [
            "file_key",
            "label_8class",
            "speed_condition",
            "load_condition",
            "window_id",
        ]
    ].copy()
    for i, col in enumerate(pcols):
        bank[col] = full[:, i]

    file_prob = bank.groupby("file_key", sort=True)[pcols].mean().reset_index()
    meta = bank[
        ["file_key", "label_8class", "speed_condition", "load_condition"]
    ].drop_duplicates("file_key")
    file_prob = file_prob.merge(meta, on="file_key", how="left", validate="one_to_one")

    parr = file_prob[pcols].to_numpy(dtype=float)
    true_ids = (
        file_prob["label_8class"].astype(str)
        .map(label_to_id)
        .to_numpy(dtype=int)
    )
    pred_ids = np.argmax(parr, axis=1)
    diag = probability_diagnostics(parr, true_ids)

    out = file_prob[
        ["file_key", "label_8class", "speed_condition", "load_condition"] + pcols
    ].copy()
    out = out.rename(columns={"label_8class": "true_label"})
    out["true_label_id"] = true_ids
    out["pred_label_id"] = pred_ids
    out["pred_label"] = [id_to_label[int(i)] for i in pred_ids]
    out["is_correct"] = (true_ids == pred_ids).astype(int)
    for k, v in diag.items():
        out[k] = v
    out["n_windows"] = (
        out["file_key"].map(bank.groupby("file_key").size().to_dict()).astype(int)
    )

    metrics = {
        "file_acc": float(accuracy_score(true_ids, pred_ids)),
        "file_macro_f1": float(
            f1_score(
                true_ids,
                pred_ids,
                labels=list(range(len(label_to_id))),
                average="macro",
                zero_division=0,
            )
        ),
        "file_balanced_acc": float(
            balanced_accuracy_score(true_ids, pred_ids)
        ),
        "file_min_recall": float(
            np.min(
                recall_score(
                    true_ids,
                    pred_ids,
                    labels=list(range(len(label_to_id))),
                    average=None,
                    zero_division=0,
                )
            )
        ),
        "n_wrong_files": int((true_ids != pred_ids).sum()),
        "n_eval_files": int(len(out)),
        "n_train_files": int(len(selected)),
        "n_train_windows": int(len(train)),
        "n_val_windows": int(len(val)),
    }
    rec = recall_score(
        true_ids,
        pred_ids,
        labels=list(range(len(label_to_id))),
        average=None,
        zero_division=0,
    )
    metrics["file_gmean"] = (
        0.0
        if np.any(np.asarray(rec) <= 0)
        else float(np.exp(np.mean(np.log(rec))))
    )
    return metrics, out


def c63_file_embeddings(
    feat: pd.DataFrame,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    val = feat[feat["effective_split"].astype(str) == "val"].copy()
    file_emb = (
        val.groupby("file_key", sort=True)[list(feature_cols)]
        .mean()
        .reset_index()
    )
    meta = val[
        ["file_key", "label_8class", "speed_condition", "load_condition"]
    ].drop_duplicates("file_key")
    file_emb = file_emb.merge(meta, on="file_key", how="left", validate="one_to_one")
    rename = {
        col: f"e__{i:03d}"
        for i, col in enumerate(feature_cols)
    }
    file_emb = file_emb.rename(columns=rename)
    file_emb = file_emb.rename(columns={"label_8class": "true_label"})
    return file_emb


# ---------------------------------------------------------------------
# Pairing, variability, bootstrap
# ---------------------------------------------------------------------

def pair_lu_cbi(
    all_probabilities: pd.DataFrame,
    support_transition: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "model",
        "repeat_id",
        "seed",
        "file_key",
        "true_label",
        "speed_condition",
        "load_condition",
    ]
    value_cols = [
        "p_true",
        "p_pred_max",
        "true_class_margin",
        "prediction_entropy",
        "nll_true",
        "is_correct",
        "pred_label",
    ]
    lu = all_probabilities[
        all_probabilities["protocol"].astype(str) == PROTOCOL_LU
    ][keys + value_cols].copy()
    cbi = all_probabilities[
        all_probabilities["protocol"].astype(str) == PROTOCOL_CBI
    ][keys + value_cols].copy()
    paired = lu.merge(
        cbi,
        on=keys,
        how="inner",
        suffixes=("_lu", "_cbi"),
        validate="one_to_one",
    )
    paired = paired.merge(
        support_transition,
        on=[
            "repeat_id",
            "seed",
            "file_key",
            "true_label",
            "speed_condition",
            "load_condition",
        ],
        how="left",
        validate="many_to_one",
    )
    if paired["support_lu"].isna().any():
        raise RuntimeError("Some paired rows lack support-transition metadata.")

    paired["delta_p_true"] = paired["p_true_cbi"] - paired["p_true_lu"]
    paired["delta_true_class_margin"] = (
        paired["true_class_margin_cbi"] - paired["true_class_margin_lu"]
    )
    paired["delta_entropy"] = (
        paired["prediction_entropy_cbi"] - paired["prediction_entropy_lu"]
    )
    paired["delta_nll_improvement"] = (
        paired["nll_true_lu"] - paired["nll_true_cbi"]
    )
    paired["delta_correct"] = (
        paired["is_correct_cbi"] - paired["is_correct_lu"]
    )
    paired["rescued"] = (
        (paired["is_correct_lu"] == 0)
        & (paired["is_correct_cbi"] == 1)
    ).astype(int)
    paired["regressed"] = (
        (paired["is_correct_lu"] == 1)
        & (paired["is_correct_cbi"] == 0)
    ).astype(int)
    paired["stable_correct"] = (
        (paired["is_correct_lu"] == 1)
        & (paired["is_correct_cbi"] == 1)
    ).astype(int)
    paired["persistent_wrong"] = (
        (paired["is_correct_lu"] == 0)
        & (paired["is_correct_cbi"] == 0)
    ).astype(int)
    paired["positive_probability_response"] = (
        paired["delta_p_true"] > 0
    ).astype(int)

    sd = (
        paired.groupby(["model", "repeat_id"])["p_true_lu"]
        .std(ddof=1)
        .replace(0, np.nan)
        .rename("p_true_lu_repeat_sd")
        .reset_index()
    )
    paired = paired.merge(sd, on=["model", "repeat_id"], how="left")
    paired["delta_p_true_standardized"] = (
        paired["delta_p_true"]
        / paired["p_true_lu_repeat_sd"].fillna(1.0)
    )
    return paired


def hierarchical_bootstrap_mean(
    df: pd.DataFrame,
    value_col: str,
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    if df.empty or value_col not in df.columns:
        return np.nan, np.nan
    work = df[["repeat_id", value_col]].dropna()
    if work.empty:
        return np.nan, np.nan

    rng = np.random.default_rng(int(seed))
    repeat_ids = np.asarray(sorted(work["repeat_id"].unique()), dtype=int)
    boot = np.empty(int(n_boot), dtype=float)
    groups = {r: work[work["repeat_id"] == r][value_col].to_numpy(dtype=float)
              for r in repeat_ids}

    for b in range(int(n_boot)):
        sampled_repeats = rng.choice(
            repeat_ids, size=len(repeat_ids), replace=True
        )
        values = []
        for r in sampled_repeats:
            arr = groups[int(r)]
            values.append(rng.choice(arr, size=len(arr), replace=True))
        boot[b] = float(np.mean(np.concatenate(values)))
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def response_summary(
    paired: pd.DataFrame,
    bootstrap_reps: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    repeat_rows = []
    for (model, transition), sub in paired.groupby(
        ["model", "transition_primary"], sort=True
    ):
        for repeat_id, rs in sub.groupby("repeat_id", sort=True):
            repeat_rows.append(
                {
                    "model": model,
                    "transition_primary": transition,
                    "repeat_id": int(repeat_id),
                    "n_pairs": int(len(rs)),
                    "n_unique_files": int(rs["file_key"].nunique()),
                    "delta_p_true_mean": float(rs["delta_p_true"].mean()),
                    "delta_p_true_standardized_mean": float(
                        rs["delta_p_true_standardized"].mean()
                    ),
                    "delta_nll_improvement_mean": float(
                        rs["delta_nll_improvement"].mean()
                    ),
                    "delta_true_class_margin_mean": float(
                        rs["delta_true_class_margin"].mean()
                    ),
                    "positive_response_rate": float(
                        rs["positive_probability_response"].mean()
                    ),
                    "rescued_rate": float(rs["rescued"].mean()),
                    "regressed_rate": float(rs["regressed"].mean()),
                    "net_correction_rate": float(rs["delta_correct"].mean()),
                }
            )

        metrics = [
            "delta_p_true",
            "delta_p_true_standardized",
            "delta_nll_improvement",
            "delta_true_class_margin",
        ]
        row = {
            "model": model,
            "transition_primary": transition,
            "n_repeats": int(sub["repeat_id"].nunique()),
            "n_unique_files": int(sub["file_key"].nunique()),
            "n_file_repeat_pairs": int(len(sub)),
            "delta_p_true_mean": float(sub["delta_p_true"].mean()),
            "delta_p_true_median": float(sub["delta_p_true"].median()),
            "delta_p_true_q25": float(sub["delta_p_true"].quantile(0.25)),
            "delta_p_true_q75": float(sub["delta_p_true"].quantile(0.75)),
            "positive_response_rate": float(
                sub["positive_probability_response"].mean()
            ),
            "rescued_rate": float(sub["rescued"].mean()),
            "regressed_rate": float(sub["regressed"].mean()),
            "stable_correct_rate": float(sub["stable_correct"].mean()),
            "persistent_wrong_rate": float(sub["persistent_wrong"].mean()),
            "net_correction_rate": float(sub["delta_correct"].mean()),
        }
        for i, metric in enumerate(metrics):
            lo, hi = hierarchical_bootstrap_mean(
                sub, metric, int(bootstrap_reps), int(seed) + i
            )
            row[f"{metric}_mean"] = float(sub[metric].mean())
            row[f"{metric}_ci95_low"] = lo
            row[f"{metric}_ci95_high"] = hi
        rows.append(row)

    repeat_df = pd.DataFrame(repeat_rows)
    summary_df = pd.DataFrame(rows)
    if not repeat_df.empty:
        variability = (
            repeat_df.groupby(
                ["model", "transition_primary"], sort=True
            )
            .agg(
                n_repeats=("repeat_id", "nunique"),
                repeat_delta_p_true_mean=(
                    "delta_p_true_mean", "mean"
                ),
                repeat_delta_p_true_sd=(
                    "delta_p_true_mean", "std"
                ),
                repeat_delta_p_true_standardized_mean=(
                    "delta_p_true_standardized_mean", "mean"
                ),
                repeat_delta_p_true_standardized_sd=(
                    "delta_p_true_standardized_mean", "std"
                ),
                repeat_delta_nll_mean=(
                    "delta_nll_improvement_mean", "mean"
                ),
                repeat_delta_nll_sd=(
                    "delta_nll_improvement_mean", "std"
                ),
                repeat_positive_response_rate_mean=(
                    "positive_response_rate", "mean"
                ),
                repeat_positive_response_rate_sd=(
                    "positive_response_rate", "std"
                ),
                repeat_net_correction_rate_mean=(
                    "net_correction_rate", "mean"
                ),
                repeat_net_correction_rate_sd=(
                    "net_correction_rate", "std"
                ),
            )
            .reset_index()
        )
    else:
        variability = pd.DataFrame()
    return summary_df, variability.merge(
        repeat_df.groupby(["model", "transition_primary"], sort=True)
        .size()
        .reset_index(name="n_repeat_rows"),
        on=["model", "transition_primary"],
        how="left",
    ) if not variability.empty else variability


def cross_model_contrasts(
    paired: pd.DataFrame,
    bootstrap_reps: int,
    seed: int,
) -> pd.DataFrame:
    metrics = [
        "delta_p_true",
        "delta_p_true_standardized",
        "delta_nll_improvement",
        "delta_true_class_margin",
        "delta_correct",
        "positive_probability_response",
    ]
    key = [
        "repeat_id",
        "seed",
        "file_key",
        "true_label",
        "transition_primary",
    ]
    rows = []
    for deep_model in LOCKED_ARCHS:
        deep = paired[paired["model"] == deep_model][key + metrics].copy()
        base = paired[paired["model"] == "c63_lightgbm"][key + metrics].copy()
        m = deep.merge(
            base,
            on=key,
            how="inner",
            suffixes=("_deep", "_lgbm"),
            validate="one_to_one",
        )
        for transition, sub in m.groupby("transition_primary", sort=True):
            for i, metric in enumerate(metrics):
                diff_col = f"diff_{metric}"
                sub = sub.copy()
                sub[diff_col] = (
                    sub[f"{metric}_deep"] - sub[f"{metric}_lgbm"]
                )
                lo, hi = hierarchical_bootstrap_mean(
                    sub.rename(columns={diff_col: "value"}),
                    "value",
                    int(bootstrap_reps),
                    int(seed) + 100 + i,
                )
                rows.append(
                    {
                        "deep_model": deep_model,
                        "baseline_model": "c63_lightgbm",
                        "transition_primary": transition,
                        "metric": metric,
                        "n_repeats": int(sub["repeat_id"].nunique()),
                        "n_unique_files": int(sub["file_key"].nunique()),
                        "n_pairs": int(len(sub)),
                        "deep_mean": float(sub[f"{metric}_deep"].mean()),
                        "lgbm_mean": float(sub[f"{metric}_lgbm"].mean()),
                        "paired_difference_deep_minus_lgbm": float(
                            sub[diff_col].mean()
                        ),
                        "ci95_low": lo,
                        "ci95_high": hi,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Embedding geometry
# ---------------------------------------------------------------------

def geometry_for_target_group(
    embeddings: pd.DataFrame,
    target_files: set[str],
    k: int,
) -> Dict[str, Any]:
    ecols = [c for c in embeddings.columns if c.startswith("e__")]
    if not ecols or embeddings.empty:
        return {
            "n_all_files": 0,
            "n_target_files": 0,
            "same_label_knn_purity": np.nan,
            "same_concept_knn_purity": np.nan,
            "nearest_same_label_distance": np.nan,
            "nearest_other_label_distance": np.nan,
            "distance_ratio_same_over_other": np.nan,
        }

    df = embeddings.drop_duplicates("file_key").reset_index(drop=True).copy()
    X = StandardScaler().fit_transform(df[ecols].to_numpy(dtype=float))
    n = len(df)
    if n < 3:
        return {"n_all_files": n, "n_target_files": 0}

    nn_k = min(int(k) + 1, n)
    nbrs = NearestNeighbors(n_neighbors=nn_k, metric="euclidean").fit(X)
    distances, indices = nbrs.kneighbors(X)

    labels = df["true_label"].astype(str).to_numpy()
    concepts = (
        df["true_label"].astype(str)
        + "|"
        + df["speed_condition"].astype(str)
        + "|"
        + df["load_condition"].astype(str)
    ).to_numpy()
    file_keys = df["file_key"].astype(str).to_numpy()
    target_mask = np.asarray([f in target_files for f in file_keys], dtype=bool)

    label_purity = []
    concept_purity = []
    nearest_same = []
    nearest_other = []

    for i in np.where(target_mask)[0]:
        neigh = indices[i, 1:]
        label_purity.append(float(np.mean(labels[neigh] == labels[i])))
        concept_purity.append(float(np.mean(concepts[neigh] == concepts[i])))

        all_dist = np.linalg.norm(X - X[i], axis=1)
        all_dist[i] = np.inf
        same_mask = labels == labels[i]
        same_mask[i] = False
        other_mask = labels != labels[i]
        if np.any(same_mask):
            nearest_same.append(float(np.min(all_dist[same_mask])))
        if np.any(other_mask):
            nearest_other.append(float(np.min(all_dist[other_mask])))

    same_mean = float(np.mean(nearest_same)) if nearest_same else np.nan
    other_mean = float(np.mean(nearest_other)) if nearest_other else np.nan
    return {
        "n_all_files": int(n),
        "n_target_files": int(target_mask.sum()),
        "same_label_knn_purity": float(np.mean(label_purity))
        if label_purity else np.nan,
        "same_concept_knn_purity": float(np.mean(concept_purity))
        if concept_purity else np.nan,
        "nearest_same_label_distance": same_mean,
        "nearest_other_label_distance": other_mean,
        "distance_ratio_same_over_other": (
            same_mean / other_mean
            if np.isfinite(same_mean) and np.isfinite(other_mean) and other_mean > 0
            else np.nan
        ),
    }


def embedding_separability(
    deep_embeddings: pd.DataFrame,
    c63_embeddings_df: pd.DataFrame,
    support_transition: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    primary_groups = [
        "newly_covered_0_to_1",
        "newly_covered_0_to_2",
        "thin_thickened_1_to_2",
        "thin_thickened_1_to_ge2",
    ]
    rows = []
    for repeat_id in sorted(support_transition["repeat_id"].unique()):
        trans_r = support_transition[
            support_transition["repeat_id"] == repeat_id
        ]
        for transition in primary_groups:
            target = set(
                trans_r.loc[
                    trans_r["transition_primary"] == transition,
                    "file_key",
                ].astype(str)
            )
            if not target:
                continue

            c63_stats = geometry_for_target_group(
                c63_embeddings_df, target, k
            )
            rows.append(
                {
                    "model": "c63_fixed",
                    "protocol": "fixed_representation",
                    "repeat_id": int(repeat_id),
                    "transition_primary": transition,
                    **c63_stats,
                }
            )

            for (model, protocol), emb in deep_embeddings[
                deep_embeddings["repeat_id"] == repeat_id
            ].groupby(["model", "protocol"], sort=True):
                stats = geometry_for_target_group(emb, target, k)
                rows.append(
                    {
                        "model": model,
                        "protocol": protocol,
                        "repeat_id": int(repeat_id),
                        "transition_primary": transition,
                        **stats,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Figure and claim gate
# ---------------------------------------------------------------------

def make_panel_b_figure(
    repeat_source: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    groups = [
        "newly_covered_0_to_1",
        "newly_covered_0_to_2",
        "thin_thickened_1_to_2",
    ]
    models = ["c63_lightgbm", "tiny_cnn", "tiny_resnet"]
    data = repeat_source[
        repeat_source["transition_primary"].isin(groups)
        & repeat_source["model"].isin(models)
    ].copy()
    if data.empty:
        return

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    base_x = np.arange(len(groups), dtype=float)
    offsets = {
        "c63_lightgbm": -0.24,
        "tiny_cnn": 0.0,
        "tiny_resnet": 0.24,
    }
    markers = {
        "c63_lightgbm": "o",
        "tiny_cnn": "s",
        "tiny_resnet": "^",
    }

    rng = np.random.default_rng(20260617)
    for model in models:
        sub = data[data["model"] == model]
        for gi, group in enumerate(groups):
            g = sub[sub["transition_primary"] == group]
            if g.empty:
                continue
            x = (
                np.full(len(g), base_x[gi] + offsets[model])
                + rng.normal(0, 0.018, len(g))
            )
            ax.scatter(
                x,
                g["delta_p_true_standardized_mean"],
                alpha=0.45,
                s=22,
                marker=markers[model],
                label=model if gi == 0 else None,
            )

            s = summary[
                (summary["model"] == model)
                & (summary["transition_primary"] == group)
            ]
            if not s.empty:
                r = s.iloc[0]
                mean = float(r["delta_p_true_standardized_mean"])
                lo = float(r["delta_p_true_standardized_ci95_low"])
                hi = float(r["delta_p_true_standardized_ci95_high"])
                ax.errorbar(
                    base_x[gi] + offsets[model],
                    mean,
                    yerr=[[mean - lo], [hi - mean]],
                    fmt=markers[model],
                    capsize=3,
                    markersize=7,
                )

    ax.axhline(0.0, linewidth=1.0, linestyle="--")
    ax.set_xticks(base_x)
    ax.set_xticklabels(["0→1", "0→2", "1→2"])
    ax.set_xlabel("Label-uniform → CBI same-concept support transition")
    ax.set_ylabel("Standardized Δ true-class probability (CBI − LU)")
    ax.set_title("Utilization of newly available thin support")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_panelB_thin_support_utilization.png", dpi=300)
    fig.savefig(out_dir / "fig_panelB_thin_support_utilization.pdf")
    plt.close(fig)


def build_claim_gate(
    audit: pd.DataFrame,
    selected_audit: pd.DataFrame,
    probabilities: pd.DataFrame,
    paired: pd.DataFrame,
    summary: pd.DataFrame,
    contrasts: pd.DataFrame,
    expected_repeats: int,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, boundary: str):
        rows.append(
            {
                "claim": claim,
                "status": status,
                "evidence": evidence,
                "writing_boundary": boundary,
            }
        )

    input_fail = int((audit["status"].astype(str) == "FAIL").sum()) if not audit.empty else 1
    add(
        "Input contracts and locked R20 source are valid.",
        "PASS" if input_fail == 0 else "FAIL",
        f"input_fail_rows={input_fail}",
        "Do not run or write Panel B when any contract fails.",
    )

    selection_fail = int(
        (selected_audit["status"].astype(str) == "FAIL").sum()
    ) if not selected_audit.empty else 1
    add(
        "LU/CBI selected files are reused exactly from locked R20.",
        "PASS" if selection_fail == 0 else "FAIL",
        f"selection_fail_rows={selection_fail}",
        "No selector regeneration is allowed.",
    )

    model_repeats = (
        probabilities.groupby("model")["repeat_id"].nunique().to_dict()
        if not probabilities.empty else {}
    )
    complete = all(
        int(model_repeats.get(m, 0)) == int(expected_repeats)
        for m in ["c63_lightgbm", "tiny_cnn", "tiny_resnet"]
    )
    add(
        "All three models have complete paired LU/CBI probability outputs.",
        "PASS" if complete else "FAIL",
        f"repeat_counts={model_repeats}; expected={expected_repeats}",
        "Incomplete models cannot enter cross-model comparison.",
    )

    n_primary = int(
        paired[
            paired["transition_primary"].isin(
                [
                    "newly_covered_0_to_1",
                    "newly_covered_0_to_2",
                    "thin_thickened_1_to_2",
                ]
            )
        ].shape[0]
    ) if not paired.empty else 0
    add(
        "Primary support-transition groups contain paired observations.",
        "PASS" if n_primary > 0 else "FAIL",
        f"primary_file_repeat_rows={n_primary}",
        "If a transition group is sparse, move it to Supplementary.",
    )

    for deep_model in LOCKED_ARCHS:
        for transition in [
            "newly_covered_0_to_1",
            "newly_covered_0_to_2",
            "thin_thickened_1_to_2",
        ]:
            c = contrasts[
                (contrasts["deep_model"] == deep_model)
                & (contrasts["transition_primary"] == transition)
            ] if not contrasts.empty else pd.DataFrame()
            if c.empty:
                continue
            score = 0
            details = []
            for metric in [
                "delta_p_true_standardized",
                "delta_nll_improvement",
                "delta_correct",
                "positive_probability_response",
            ]:
                r = c[c["metric"] == metric]
                if r.empty:
                    continue
                rr = r.iloc[0]
                positive = float(rr["paired_difference_deep_minus_lgbm"]) > 0
                if metric in {
                    "delta_p_true_standardized",
                    "delta_nll_improvement",
                }:
                    positive = positive and float(rr["ci95_low"]) > 0
                score += int(positive)
                details.append(
                    f"{metric}:diff={float(rr['paired_difference_deep_minus_lgbm']):.6f},"
                    f"CI=[{float(rr['ci95_low']):.6f},{float(rr['ci95_high']):.6f}]"
                )
            status = "PASS" if score >= 4 else ("PARTIAL" if score >= 2 else "REVIEW")
            add(
                f"{deep_model} converts newly available support more strongly than C63+LightGBM for {transition}.",
                status,
                f"criteria_passed={score}/4; " + " | ".join(details),
                "Only PASS supports a strong utilization advantage. PARTIAL/REVIEW requires architecture-dependent wording.",
            )

    add(
        "Panel B is a support-conditioned utilization audit, not a model benchmark.",
        "PASS",
        "Comparison is restricted to paired support-transition files/repeats.",
        "Do not claim overall deep superiority or SOTA.",
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--mode", choices=["audit", "smoke", "full"], default="audit")
    ap.add_argument("--source_r20_06a", default="")
    ap.add_argument("--feature_csv", default=str(DEFAULT_FEATURE_REL))
    ap.add_argument("--split_csv", default=str(DEFAULT_SPLIT_REL))
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--rerun_existing", action="store_true")
    ap.add_argument("--save_checkpoints", action="store_true")
    ap.add_argument("--save_window_probabilities", action="store_true")

    # Locked deep defaults: match current 06A setup unless explicitly overridden.
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--early_metric", default="val_file_macro_f1")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--val_batch_multiplier", type=int, default=2)
    ap.add_argument("--loader_workers", type=int, default=0)
    ap.add_argument("--torch_threads", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--log_every_batches", type=int, default=20)

    # Locked LightGBM defaults from 01C.
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--learning_rate", type=float, default=0.05)
    ap.add_argument("--num_leaves", type=int, default=31)
    ap.add_argument("--max_depth", type=int, default=-1)
    ap.add_argument("--subsample", type=float, default=0.9)
    ap.add_argument("--colsample_bytree", type=float, default=0.9)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--n_jobs", type=int, default=14)

    ap.add_argument("--bootstrap_reps", type=int, default=5000)
    ap.add_argument("--bootstrap_seed", type=int, default=20260617)
    ap.add_argument("--knn_k", type=int, default=5)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_r20, candidates = detect_r20_source(root, args.source_r20_06a)

    default_name = f"V7_06J_mcc5_thin_support_utilization_audit_R20_{args.mode.upper()}"
    out_dir = (
        resolve(root, args.out_dir)
        if args.out_dir
        else root / DEFAULT_OUT_PARENT_REL / default_name
    )
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / "run_shards"
    run_dir.mkdir(parents=True, exist_ok=True)

    deep_script = find_project_script(
        root, "v7_06A_mcc5_rawsignal_deep_stress.py"
    )
    ladder_script = find_project_script(
        root, "v7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi.py"
    )
    deep_mod = load_module_from_path(deep_script, "v7_06J_deep_base")
    ladder_mod = load_module_from_path(ladder_script, "v7_06J_lgbm_base")

    selected_raw = read_csv_any(
        source_r20 / "05_selected_files_by_protocol_seed.csv"
    )
    selected = normalize_source_selected(selected_raw)
    source_metrics = read_csv_any(
        source_r20 / "08_filelevel_metrics_by_run.csv"
    )
    source_manifest = read_json(source_r20 / "15_run_manifest.json")
    source_file_meta = read_csv_any(source_r20 / "04_file_meta_used.csv")

    repeat_ids_all = sorted(selected["repeat_id"].unique())
    if len(repeat_ids_all) < 20:
        raise RuntimeError(
            f"Locked source has {len(repeat_ids_all)} repeats, expected at least 20."
        )
    repeat_ids = repeat_ids_all[:1] if args.mode == "smoke" else repeat_ids_all
    expected_repeats = len(repeat_ids)

    # Selected-file parity audit.
    selected_audit_rows = []
    budget_values = []
    for repeat_id in repeat_ids:
        sub = selected[selected["repeat_id"] == repeat_id]
        seeds = sorted(sub["seed"].unique())
        for protocol in LOCKED_PROTOCOLS:
            files = sorted(
                sub.loc[sub["protocol"] == protocol, "file_key"].astype(str)
            )
            budget_values.append(len(files))
            selected_audit_rows.append(
                {
                    "repeat_id": int(repeat_id),
                    "seed": seeds[0] if len(seeds) == 1 else np.nan,
                    "protocol": protocol,
                    "n_selected_files": int(len(files)),
                    "selected_files_hash": hash_string_list(files),
                    "status": "PASS"
                    if len(seeds) == 1 and len(files) == len(set(files))
                    else "FAIL",
                    "detail": "locked source list; no selector regeneration",
                }
            )
    selected_audit = pd.DataFrame(selected_audit_rows)
    budgets = sorted(set(budget_values))
    if len(budgets) != 1:
        selected_audit.loc[:, "status"] = "FAIL"
        selected_audit.loc[:, "detail"] = (
            "Budget is not constant across repeats/protocols."
        )
    budget = int(budgets[0])

    # Load raw tensor contract.
    if args.mode != "audit":
        import torch
        deep_mod.set_torch_threads(int(args.torch_threads))
        args.device_resolved = deep_mod.infer_device(args.device)
    else:
        args.device_resolved = "not_used"

    tensor_dir, x_path, meta_path, label_map_path = deep_mod.find_tensor_bank(
        root, ""
    )
    X = np.load(x_path, mmap_mode="r")
    raw_meta = pd.read_csv(meta_path, encoding="utf-8-sig")
    meta = deep_mod.normalize_tensor_meta(raw_meta)
    tensor_checks = pd.DataFrame(deep_mod.validate_tensor_and_meta(X, meta))
    file_meta = deep_mod.build_file_meta(meta)
    split_checks = deep_mod.split_integrity(file_meta)
    label_to_id, id_to_label = deep_mod.make_label_maps(
        meta, label_map_path
    )

    # Compare current tensor file metadata to locked source metadata.
    source_meta_keys = set(source_file_meta.get("file_key", pd.Series(dtype=str)).astype(str))
    current_meta_keys = set(file_meta["file_key"].astype(str))
    meta_key_match = source_meta_keys == current_meta_keys

    # Load C63 feature contract.
    signal_common, signal_source = ladder_mod.import_signal_contract(root)
    feature_csv = resolve(root, args.feature_csv)
    split_csv = resolve(root, args.split_csv)
    feat, feature_cols, feature_validation = ladder_mod.load_formal_feature_table(
        feature_csv, split_csv, signal_common
    )
    # C63 and deep tensor banks may use different string namespaces for the
    # same physical files (for example full path versus basename). Reconcile
    # only through a strict one-to-one identifier and metadata contract.
    feat, file_key_map, file_key_diag, file_key_info = (
        reconcile_c63_to_deep_file_keys(file_meta, feat)
    )
    feature_file_meta = ladder_mod.build_file_meta(feat)
    file_key_map.to_csv(
        out_dir / "00B_c63_to_deep_file_key_map.csv",
        index=False,
        encoding="utf-8-sig",
    )
    file_key_diag.to_csv(
        out_dir / "00C_file_key_namespace_diagnostic.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_json(
        out_dir / "00D_file_key_namespace_resolution.json",
        file_key_info,
    )

    # Cross-representation file/metadata parity after safe reconciliation.
    deep_val_keys = set(
        file_meta.loc[
            file_meta["effective_split"].astype(str) == "val", "file_key"
        ].astype(str)
    )
    feat_val_keys = set(
        feature_file_meta.loc[
            feature_file_meta["effective_split"].astype(str) == "val", "file_key"
        ].astype(str)
    )
    deep_train_keys = set(
        file_meta.loc[
            file_meta["effective_split"].astype(str) == "train_pool", "file_key"
        ].astype(str)
    )
    feat_train_keys = set(
        feature_file_meta.loc[
            feature_file_meta["effective_split"].astype(str) == "train_pool", "file_key"
        ].astype(str)
    )

    audit_rows = [
        {
            "check": "r20_source_complete",
            "status": "PASS"
            if len(repeat_ids_all) >= 20
            and len(source_metrics) >= 120
            else "FAIL",
            "value": f"repeats={len(repeat_ids_all)}; metric_rows={len(source_metrics)}",
            "detail": str(source_r20),
        },
        {
            "check": "r20_no_test_rows_used",
            "status": "PASS"
            if int(
                pd.to_numeric(
                    source_metrics.get("n_test_rows_used", pd.Series([0])),
                    errors="coerce",
                ).fillna(0).max()
            ) == 0
            else "FAIL",
            "value": int(
                pd.to_numeric(
                    source_metrics.get("n_test_rows_used", pd.Series([0])),
                    errors="coerce",
                ).fillna(0).max()
            ),
            "detail": "locked R20 deep source",
        },
        {
            "check": "budget_constant",
            "status": "PASS" if len(budgets) == 1 else "FAIL",
            "value": budgets,
            "detail": "same budget across LU/CBI and repeats",
        },
        {
            "check": "tensor_contract",
            "status": "PASS"
            if not (tensor_checks["status"].astype(str) == "FAIL").any()
            else "FAIL",
            "value": tuple(X.shape),
            "detail": str(tensor_dir),
        },
        {
            "check": "split_integrity",
            "status": "PASS"
            if not (split_checks["status"].astype(str) == "FAIL").any()
            else "FAIL",
            "value": int((split_checks["status"].astype(str) == "FAIL").sum()),
            "detail": "deep tensor file-level split",
        },
        {
            "check": "current_tensor_meta_matches_locked_source",
            "status": "PASS" if meta_key_match else "FAIL",
            "value": {
                "locked": len(source_meta_keys),
                "current": len(current_meta_keys),
                "symmetric_diff": len(source_meta_keys ^ current_meta_keys),
            },
            "detail": "file_key universe parity",
        },
        {
            "check": "c63_feature_contract",
            "status": "PASS"
            if str(feature_validation.get("status")) == "PASS"
            and len(feature_cols) == 63
            else "FAIL",
            "value": {
                "status": feature_validation.get("status"),
                "n_features": len(feature_cols),
            },
            "detail": f"source={signal_source}; feature_csv={feature_csv}",
        },
        {
            "check": "c63_to_deep_file_key_namespace",
            "status": "PASS"
            if str(file_key_info.get("status", "")).startswith("PASS")
            else "FAIL",
            "value": file_key_info,
            "detail": "strict one-to-one mapping; no fuzzy or concept-order matching",
        },
        {
            "check": "deep_vs_c63_train_file_universe",
            "status": "PASS" if deep_train_keys == feat_train_keys else "FAIL",
            "value": len(deep_train_keys ^ feat_train_keys),
            "detail": "train_pool symmetric difference",
        },
        {
            "check": "deep_vs_c63_val_file_universe",
            "status": "PASS" if deep_val_keys == feat_val_keys else "FAIL",
            "value": len(deep_val_keys ^ feat_val_keys),
            "detail": "val symmetric difference",
        },
        {
            "check": "test_not_used_in_06J",
            "status": "PASS",
            "value": 0,
            "detail": "06J trains on locked train_pool selections and evaluates val only",
        },
    ]
    input_audit = pd.DataFrame(audit_rows)

    support_transition = build_support_transition(
        selected, file_meta, repeat_ids
    )

    candidates.to_csv(
        out_dir / "source_06A_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    input_audit.to_csv(
        out_dir / "00_input_contract_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selected_audit.to_csv(
        out_dir / "01_selected_file_parity_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    support_transition.to_csv(
        out_dir / "04_support_transition_by_file_run.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if (input_audit["status"].astype(str) == "FAIL").any() or (
        selected_audit["status"].astype(str) == "FAIL"
    ).any():
        manifest = {
            "status": "FAIL_INPUT_AUDIT",
            "step": "V7_06J_mcc5_thin_support_utilization_audit",
            "mode": args.mode,
            "source_r20_06a": str(source_r20),
            "out_dir": str(out_dir),
        }
        write_json(out_dir / "run_manifest.json", manifest)
        print("status=FAIL_INPUT_AUDIT")
        print(f"out_dir={out_dir}")
        return 2

    if args.mode == "audit":
        claim_gate = pd.DataFrame(
            [
                {
                    "claim": "Input contracts and locked R20 source are valid.",
                    "status": "PASS",
                    "evidence": "All 00_input_contract_audit rows passed.",
                    "writing_boundary": "Proceed to smoke; no result claim is made in audit mode.",
                },
                {
                    "claim": "LU/CBI selections are reused from locked R20 without regeneration.",
                    "status": "PASS",
                    "evidence": f"budget={budget}; repeats_available={len(repeat_ids_all)}.",
                    "writing_boundary": "Smoke/full runs must keep these hashes unchanged.",
                },
                {
                    "claim": "Panel-B utilization result is established.",
                    "status": "PENDING",
                    "evidence": "Audit mode performs no model training.",
                    "writing_boundary": "Do not write the Panel-B claim until full mode completes.",
                },
            ]
        )
        claim_gate.to_csv(
            out_dir / "11_claim_gate.csv",
            index=False,
            encoding="utf-8-sig",
        )
        manifest = {
            "status": "PASS_AUDIT",
            "step": "V7_06J_mcc5_thin_support_utilization_audit",
            "mode": "audit",
            "source_r20_06a": str(source_r20),
            "source_manifest": source_manifest,
            "deep_base_script": str(deep_script),
            "lightgbm_base_script": str(ladder_script),
            "feature_csv": str(feature_csv),
            "split_csv": str(split_csv),
            "tensor_bank_dir": str(tensor_dir),
            "budget": budget,
            "repeat_ids_available": repeat_ids_all,
            "repeat_ids_selected": repeat_ids,
            "n_val_files": len(deep_val_keys),
            "out_dir": str(out_dir),
            "next": "Run --mode smoke, then --mode full after smoke PASS.",
        }
        write_json(out_dir / "run_manifest.json", manifest)
        write_hashes(out_dir)
        print("status=PASS_AUDIT")
        print(f"out_dir={out_dir}")
        print(f"budget={budget} repeats_available={len(repeat_ids_all)}")
        print("next=run_smoke")
        return 0

    # Fixed C63 file embeddings.
    c63_emb = c63_file_embeddings(feat, feature_cols)
    c63_emb.to_csv(
        out_dir / "03B_c63_file_embeddings.csv",
        index=False,
        encoding="utf-8-sig",
    )

    deep_prob_frames = []
    deep_emb_frames = []
    deep_hist_frames = []
    deep_metric_rows = []
    deep_window_paths = []
    lgbm_prob_frames = []
    lgbm_metric_rows = []
    error_rows = []

    for repeat_id in repeat_ids:
        sub = selected[selected["repeat_id"] == repeat_id]
        seed_values = sorted(sub["seed"].unique())
        seed = int(seed_values[0])

        for protocol in LOCKED_PROTOCOLS:
            selected_files = sorted(
                sub.loc[sub["protocol"] == protocol, "file_key"].astype(str)
            )
            selected_hash = hash_string_list(selected_files)

            # LightGBM shard.
            lgbm_shard = (
                run_dir
                / "lightgbm"
                / protocol
                / f"repeat_{repeat_id:02d}"
            )
            lgbm_prob_path = lgbm_shard / "file_probabilities.csv"
            lgbm_metrics_path = lgbm_shard / "metrics.json"
            if (
                lgbm_prob_path.exists()
                and lgbm_metrics_path.exists()
                and not args.rerun_existing
            ):
                lp = read_csv_any(lgbm_prob_path)
                lm = read_json(lgbm_metrics_path)
            else:
                lgbm_shard.mkdir(parents=True, exist_ok=True)
                print(
                    f"[LGBM] repeat={repeat_id} protocol={protocol}",
                    flush=True,
                )
                lm, lp = run_lightgbm(
                    ladder_mod,
                    feat,
                    feature_cols,
                    selected_files,
                    label_to_id,
                    id_to_label,
                    seed,
                    args,
                )
                lp.to_csv(
                    lgbm_prob_path, index=False, encoding="utf-8-sig"
                )
                write_json(lgbm_metrics_path, lm)

            lp["model"] = "c63_lightgbm"
            lp["protocol"] = protocol
            lp["repeat_id"] = int(repeat_id)
            lp["seed"] = int(seed)
            lp["budget"] = budget
            lp["selected_files_hash"] = selected_hash
            lgbm_prob_frames.append(lp)
            lgbm_metric_rows.append(
                {
                    **lm,
                    "model": "c63_lightgbm",
                    "protocol": protocol,
                    "repeat_id": int(repeat_id),
                    "seed": int(seed),
                    "budget": budget,
                    "selected_files_hash": selected_hash,
                    "status": "PASS",
                }
            )

            # Deep shards.
            for arch in LOCKED_ARCHS:
                shard = (
                    run_dir
                    / arch
                    / protocol
                    / f"repeat_{repeat_id:02d}"
                )
                prob_path = shard / "file_probabilities.csv"
                emb_path = shard / "file_embeddings.csv"
                hist_path = shard / "training_history.csv"
                metrics_path = shard / "metrics.json"
                checkpoint_path = (
                    shard / "best_checkpoint.pt"
                    if args.save_checkpoints
                    else None
                )
                window_path = shard / "window_probabilities.csv"

                complete = (
                    prob_path.exists()
                    and emb_path.exists()
                    and hist_path.exists()
                    and metrics_path.exists()
                    and (
                        not args.save_checkpoints
                        or (
                            checkpoint_path is not None
                            and checkpoint_path.exists()
                        )
                    )
                    and (
                        not args.save_window_probabilities
                        or window_path.exists()
                    )
                )
                if complete and not args.rerun_existing:
                    fp = read_csv_any(prob_path)
                    fe = read_csv_any(emb_path)
                    fh = read_csv_any(hist_path)
                    fm = read_json(metrics_path)
                else:
                    shard.mkdir(parents=True, exist_ok=True)
                    print(
                        f"[DEEP] repeat={repeat_id} protocol={protocol} arch={arch}",
                        flush=True,
                    )
                    try:
                        fm, fp, fe, wp, fh = train_deep_run(
                            deep_mod,
                            X,
                            meta,
                            file_meta,
                            selected_files,
                            label_to_id,
                            id_to_label,
                            arch,
                            seed,
                            args,
                            checkpoint_path,
                        )
                        fp.to_csv(
                            prob_path, index=False, encoding="utf-8-sig"
                        )
                        fe.to_csv(
                            emb_path, index=False, encoding="utf-8-sig"
                        )
                        fh.to_csv(
                            hist_path, index=False, encoding="utf-8-sig"
                        )
                        if args.save_window_probabilities:
                            wp.to_csv(
                                window_path,
                                index=False,
                                encoding="utf-8-sig",
                            )
                            deep_window_paths.append(str(window_path))
                        write_json(metrics_path, fm)
                    except Exception as exc:
                        err = {
                            "repeat_id": repeat_id,
                            "seed": seed,
                            "protocol": protocol,
                            "architecture": arch,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        error_rows.append(err)
                        print(f"[FAIL] {err}", flush=True)
                        continue

                fp["model"] = arch
                fp["protocol"] = protocol
                fp["repeat_id"] = int(repeat_id)
                fp["seed"] = int(seed)
                fp["budget"] = budget
                fp["selected_files_hash"] = selected_hash
                deep_prob_frames.append(fp)

                fe["model"] = arch
                fe["protocol"] = protocol
                fe["repeat_id"] = int(repeat_id)
                fe["seed"] = int(seed)
                fe["budget"] = budget
                fe["selected_files_hash"] = selected_hash
                deep_emb_frames.append(fe)

                fh["model"] = arch
                fh["protocol"] = protocol
                fh["repeat_id"] = int(repeat_id)
                fh["seed"] = int(seed)
                deep_hist_frames.append(fh)

                deep_metric_rows.append(
                    {
                        **fm,
                        "model": arch,
                        "protocol": protocol,
                        "repeat_id": int(repeat_id),
                        "seed": int(seed),
                        "budget": budget,
                        "selected_files_hash": selected_hash,
                        "status": "PASS",
                        "checkpoint": str(checkpoint_path)
                        if checkpoint_path is not None
                        else "",
                        "checkpoint_sha256": sha256_file(checkpoint_path)
                        if checkpoint_path is not None
                        and checkpoint_path.exists()
                        else "",
                    }
                )

    deep_prob = (
        pd.concat(deep_prob_frames, ignore_index=True)
        if deep_prob_frames else pd.DataFrame()
    )
    deep_emb = (
        pd.concat(deep_emb_frames, ignore_index=True)
        if deep_emb_frames else pd.DataFrame()
    )
    deep_hist = (
        pd.concat(deep_hist_frames, ignore_index=True)
        if deep_hist_frames else pd.DataFrame()
    )
    lgbm_prob = (
        pd.concat(lgbm_prob_frames, ignore_index=True)
        if lgbm_prob_frames else pd.DataFrame()
    )
    all_prob = pd.concat(
        [lgbm_prob, deep_prob], ignore_index=True, sort=False
    )

    deep_prob.to_csv(
        out_dir / "02_deep_file_probabilities_by_run.csv",
        index=False,
        encoding="utf-8-sig",
    )
    deep_emb.to_csv(
        out_dir / "02B_deep_file_embeddings_by_run.csv",
        index=False,
        encoding="utf-8-sig",
    )
    deep_hist.to_csv(
        out_dir / "02C_deep_training_history_by_run.csv",
        index=False,
        encoding="utf-8-sig",
    )
    lgbm_prob.to_csv(
        out_dir / "03_lightgbm_file_probabilities_by_run.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(deep_metric_rows + lgbm_metric_rows).to_csv(
        out_dir / "run_metrics_all_models.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(error_rows).to_csv(
        out_dir / "error_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paired = pair_lu_cbi(all_prob, support_transition)
    paired.to_csv(
        out_dir / "05_paired_thin_support_response_long.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary, variability = response_summary(
        paired, int(args.bootstrap_reps), int(args.bootstrap_seed)
    )
    summary.to_csv(
        out_dir / "06_response_summary_by_model_transition.csv",
        index=False,
        encoding="utf-8-sig",
    )
    contrasts = cross_model_contrasts(
        paired, int(args.bootstrap_reps), int(args.bootstrap_seed)
    )
    contrasts.to_csv(
        out_dir / "07_cross_model_paired_contrasts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    variability.to_csv(
        out_dir / "08_repeat_variability_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    geometry = embedding_separability(
        deep_emb,
        c63_emb,
        support_transition,
        int(args.knn_k),
    )
    geometry.to_csv(
        out_dir / "09_embedding_separability_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Repeat-level source for plotting.
    repeat_source_rows = []
    for (model, transition, repeat_id), sub in paired.groupby(
        ["model", "transition_primary", "repeat_id"], sort=True
    ):
        repeat_source_rows.append(
            {
                "model": model,
                "transition_primary": transition,
                "repeat_id": int(repeat_id),
                "n_pairs": len(sub),
                "delta_p_true_mean": float(sub["delta_p_true"].mean()),
                "delta_p_true_standardized_mean": float(
                    sub["delta_p_true_standardized"].mean()
                ),
                "delta_nll_improvement_mean": float(
                    sub["delta_nll_improvement"].mean()
                ),
                "positive_response_rate": float(
                    sub["positive_probability_response"].mean()
                ),
                "net_correction_rate": float(sub["delta_correct"].mean()),
            }
        )
    plot_source = pd.DataFrame(repeat_source_rows)
    plot_source.to_csv(
        out_dir / "10_panelB_plot_source.csv",
        index=False,
        encoding="utf-8-sig",
    )
    make_panel_b_figure(plot_source, summary, out_dir)

    # Compare new rerun means against source R20 for LU/CBI, as a parity guard.
    source_sub = source_metrics[
        source_metrics["protocol"].astype(str).isin(LOCKED_PROTOCOLS)
        & source_metrics["architecture"].astype(str).isin(LOCKED_ARCHS)
        & source_metrics["repeat_id"].isin(repeat_ids)
        & (source_metrics["status"].astype(str) == "PASS")
    ].copy()
    new_deep_metrics = pd.DataFrame(deep_metric_rows)
    parity_rows = []
    metric_map = {
        "file_acc": "file_acc",
        "file_macro_f1": "file_macro_f1",
        "file_balanced_acc": "file_balanced_acc",
        "file_gmean": "file_gmean",
        "n_wrong_files": "n_wrong_files",
    }
    for arch in LOCKED_ARCHS:
        for protocol in LOCKED_PROTOCOLS:
            s = source_sub[
                (source_sub["architecture"] == arch)
                & (source_sub["protocol"] == protocol)
            ]
            n = new_deep_metrics[
                (new_deep_metrics["model"] == arch)
                & (new_deep_metrics["protocol"] == protocol)
            ]
            for new_col, source_col in metric_map.items():
                if source_col not in s.columns or new_col not in n.columns:
                    continue
                sv = float(pd.to_numeric(s[source_col], errors="coerce").mean())
                nv = float(pd.to_numeric(n[new_col], errors="coerce").mean())
                parity_rows.append(
                    {
                        "architecture": arch,
                        "protocol": protocol,
                        "metric": new_col,
                        "source_r20_mean": sv,
                        "rerun_06J_mean": nv,
                        "difference_06J_minus_source": nv - sv,
                        "absolute_difference": abs(nv - sv),
                        "status": "PASS"
                        if abs(nv - sv) <= 0.08
                        else "REVIEW",
                    }
                )
    parity = pd.DataFrame(parity_rows)
    parity.to_csv(
        out_dir / "12_source_r20_parity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    claim_gate = build_claim_gate(
        input_audit,
        selected_audit,
        all_prob,
        paired,
        summary,
        contrasts,
        expected_repeats,
    )
    if error_rows:
        claim_gate = pd.concat(
            [
                claim_gate,
                pd.DataFrame(
                    [
                        {
                            "claim": "All requested model runs completed.",
                            "status": "FAIL",
                            "evidence": f"n_error_rows={len(error_rows)}",
                            "writing_boundary": "Do not use incomplete outputs.",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    claim_gate.to_csv(
        out_dir / "11_claim_gate.csv",
        index=False,
        encoding="utf-8-sig",
    )

    status = (
        "PASS"
        if not error_rows
        and not (claim_gate["status"].astype(str) == "FAIL").any()
        else "REVIEW_OR_FAIL"
    )
    manifest = {
        "status": status,
        "step": "V7_06J_mcc5_thin_support_utilization_audit",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": args.mode,
        "purpose": "Support-conditioned representation-response audit for manuscript Panel B.",
        "source_r20_06a": str(source_r20),
        "source_r20_manifest": source_manifest,
        "source_r20_selected_sha256": sha256_file(
            source_r20 / "05_selected_files_by_protocol_seed.csv"
        ),
        "deep_base_script": str(deep_script),
        "deep_base_script_sha256": sha256_file(deep_script),
        "lightgbm_base_script": str(ladder_script),
        "lightgbm_base_script_sha256": sha256_file(ladder_script),
        "tensor_bank_dir": str(tensor_dir),
        "feature_csv": str(feature_csv),
        "split_csv": str(split_csv),
        "protocols": list(LOCKED_PROTOCOLS),
        "models": ["c63_lightgbm", *LOCKED_ARCHS],
        "repeat_ids": repeat_ids,
        "n_repeats": expected_repeats,
        "budget": budget,
        "n_val_files": len(deep_val_keys),
        "n_test_rows_used": 0,
        "deep_hyperparameters": {
            "epochs": args.epochs,
            "patience": args.patience,
            "early_metric": args.early_metric,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "base_channels": args.base_channels,
            "dropout": args.dropout,
        },
        "lightgbm_hyperparameters": {
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "num_leaves": args.num_leaves,
            "max_depth": args.max_depth,
            "subsample": args.subsample,
            "colsample_bytree": args.colsample_bytree,
            "reg_alpha": args.reg_alpha,
            "reg_lambda": args.reg_lambda,
        },
        "bootstrap_reps": args.bootstrap_reps,
        "save_checkpoints": bool(args.save_checkpoints),
        "save_window_probabilities": bool(args.save_window_probabilities),
        "n_error_rows": len(error_rows),
        "out_dir": str(out_dir),
        "interpretation_boundary": (
            "Panel B is a paired support-conditioned utilization audit. "
            "It is not an overall model benchmark and not a SOTA claim."
        ),
    }
    write_json(out_dir / "run_manifest.json", manifest)

    readme = f"""# V7_06J Thin-Support Utilization Audit

```text
status={status}
mode={args.mode}
source_r20_06a={source_r20}
repeats={expected_repeats}
budget={budget}
models=c63_lightgbm,tiny_cnn,tiny_resnet
protocols={PROTOCOL_LU},{PROTOCOL_CBI}
test_rows_used=0
```

## Main question

When LU has zero/thin same-concept support and CBI adds 1–2 real
training files, how much file-level true-class response is obtained by
C63+LightGBM, TinyCNN, and TinyResNet?

## Primary response

`delta_p_true = p_true_CBI - p_true_LU`

This is model-assigned true-class probability, not calibrated probability.

## Writing boundary

Use a strong deep-utilization claim only when the paired cross-model
claim gate is PASS. Otherwise write that utilization is architecture-
and class-dependent.

## Primary files

- `05_paired_thin_support_response_long.csv`
- `06_response_summary_by_model_transition.csv`
- `07_cross_model_paired_contrasts.csv`
- `08_repeat_variability_summary.csv`
- `10_panelB_plot_source.csv`
- `11_claim_gate.csv`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    write_hashes(out_dir)

    print(f"status={status}")
    print("step=V7_06J_mcc5_thin_support_utilization_audit")
    print(f"out_dir={out_dir}")
    print(f"claim_gate={out_dir / '11_claim_gate.csv'}")
    print(f"summary={out_dir / '06_response_summary_by_model_transition.csv'}")
    print(f"contrasts={out_dir / '07_cross_model_paired_contrasts.csv'}")
    print(f"plot_source={out_dir / '10_panelB_plot_source.csv'}")
    print(f"figure={out_dir / 'fig_panelB_thin_support_utilization.png'}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
