#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_04C_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D_mcc5_dynamic_file_class_anatomy"

FOCUS_TRANSITION = "label_uniform_to_cbi"
DYNAMIC_CLASSES = [
    "stable_rescued",
    "probabilistic_improved",
    "stable_persistent_wrong",
    "stable_regressed",
    "probabilistic_regressed",
    "stable_correct",
    "unstable_mixed",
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


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    return pd.read_csv(path)


def _detect_file_col(df: pd.DataFrame) -> str:
    for c in ["file_key", "file_name", "record_id", "relative_path", "source_relative_path", "filename"]:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["file", "record", "relative", "source"]) and df[c].nunique(dropna=False) > 1:
            return c
    raise ValueError(f"Cannot detect file-level id column. columns={list(df.columns[:80])}")


def _normalize_dynamic(df: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = df.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        file_col, "transition", "left_selector", "right_selector", "classifier", "fraction", "budget",
        "label_8class", "speed_condition", "load_condition",
        "p_rescued", "p_persistent_wrong", "p_regressed", "p_stable_correct", "mean_delta_correct",
        "same_concept_support_mean_left", "bsm0_mean_left", "lowcov_le1_mean_left", "lowcov_le2_mean_left",
        "density_risk_a1p0_mean_left", "support_bucket_mode_left", "dynamic_class",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"dynamic_file_classes missing columns: {missing}")

    out[file_col] = out[file_col].astype(str)
    for c in ["transition", "left_selector", "right_selector", "classifier", "label_8class", "speed_condition", "load_condition", "support_bucket_mode_left", "dynamic_class"]:
        out[c] = out[c].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    for c in [
        "p_rescued", "p_persistent_wrong", "p_regressed", "p_stable_correct", "mean_delta_correct",
        "same_concept_support_mean_left", "bsm0_mean_left", "lowcov_le1_mean_left", "lowcov_le2_mean_left",
        "density_risk_a1p0_mean_left",
    ]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["concept_lsl"] = out["label_8class"] + "|" + out["speed_condition"] + "|" + out["load_condition"]
    out["is_rescue_like"] = out["dynamic_class"].isin(["stable_rescued", "probabilistic_improved"]).astype(int)
    out["is_persistent_like"] = out["dynamic_class"].eq("stable_persistent_wrong").astype(int)
    out["is_regressed_like"] = out["dynamic_class"].isin(["stable_regressed", "probabilistic_regressed"]).astype(int)
    out["is_stable_correct"] = out["dynamic_class"].eq("stable_correct").astype(int)
    out["is_blind_or_thin_left"] = (
        (out["bsm0_mean_left"] > 0) |
        (out["lowcov_le1_mean_left"] > 0) |
        (out["support_bucket_mode_left"].isin(["support0", "support1", "support2"]))
    ).astype(int)
    out["is_covered_ge3_left"] = out["support_bucket_mode_left"].eq("support_ge3").astype(int)
    return out


def _dynamic_class_overview(dynamic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget"]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        base = dict(zip(group_cols, key))
        n_total = int(len(g))
        for cls in DYNAMIC_CLASSES:
            sub = g.loc[g["dynamic_class"].eq(cls)]
            row = base.copy()
            row["dynamic_class"] = cls
            row["n_files"] = int(len(sub))
            row["rate_files"] = float(len(sub) / n_total) if n_total else np.nan
            row["mean_delta_correct"] = float(sub["mean_delta_correct"].mean()) if len(sub) else np.nan
            row["mean_p_rescued"] = float(sub["p_rescued"].mean()) if len(sub) else np.nan
            row["mean_p_persistent_wrong"] = float(sub["p_persistent_wrong"].mean()) if len(sub) else np.nan
            row["mean_p_regressed"] = float(sub["p_regressed"].mean()) if len(sub) else np.nan
            row["blind_or_thin_left_rate"] = float(sub["is_blind_or_thin_left"].mean()) if len(sub) else np.nan
            row["covered_ge3_left_rate"] = float(sub["is_covered_ge3_left"].mean()) if len(sub) else np.nan
            row["mean_left_support"] = float(sub["same_concept_support_mean_left"].mean()) if len(sub) else np.nan
            row["mean_left_density_risk"] = float(sub["density_risk_a1p0_mean_left"].mean()) if len(sub) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _risk_profile_by_dynamic_class(dynamic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "dynamic_class", "fraction", "budget"]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows_classifier_files"] = int(len(g))
        row["n_unique_files"] = int(g[_detect_file_col(g)].nunique()) if len(g) else 0
        row["mean_delta_correct"] = float(g["mean_delta_correct"].mean())
        row["mean_p_rescued"] = float(g["p_rescued"].mean())
        row["mean_p_persistent_wrong"] = float(g["p_persistent_wrong"].mean())
        row["mean_p_regressed"] = float(g["p_regressed"].mean())
        row["blind_or_thin_left_rate"] = float(g["is_blind_or_thin_left"].mean())
        row["covered_ge3_left_rate"] = float(g["is_covered_ge3_left"].mean())
        row["mean_left_support"] = float(g["same_concept_support_mean_left"].mean())
        row["mean_left_density_risk"] = float(g["density_risk_a1p0_mean_left"].mean())
        row["mean_left_bsm0"] = float(g["bsm0_mean_left"].mean())
        row["mean_left_lowcov_le1"] = float(g["lowcov_le1_mean_left"].mean())
        row["mean_left_lowcov_le2"] = float(g["lowcov_le2_mean_left"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _lsl_dynamic_concentration(dynamic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "fraction", "budget", "label_8class", "speed_condition", "load_condition", "dynamic_class"]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["concept_lsl"] = row["label_8class"] + "|" + row["speed_condition"] + "|" + row["load_condition"]
        row["n_rows_classifier_files"] = int(len(g))
        row["n_classifiers"] = int(g["classifier"].nunique())
        row["n_unique_files"] = int(g[_detect_file_col(g)].nunique())
        row["mean_delta_correct"] = float(g["mean_delta_correct"].mean())
        row["mean_p_rescued"] = float(g["p_rescued"].mean())
        row["mean_p_persistent_wrong"] = float(g["p_persistent_wrong"].mean())
        row["mean_p_regressed"] = float(g["p_regressed"].mean())
        row["mean_left_support"] = float(g["same_concept_support_mean_left"].mean())
        row["mean_left_density_risk"] = float(g["density_risk_a1p0_mean_left"].mean())
        row["blind_or_thin_left_rate"] = float(g["is_blind_or_thin_left"].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["transition", "fraction", "budget", "dynamic_class", "mean_p_rescued"], ascending=[True, True, True, True, False])


def _classifier_consensus_by_file(dynamic: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "fraction", "budget", file_col]
    for key, g in dynamic.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        for c in ["label_8class", "speed_condition", "load_condition", "concept_lsl"]:
            row[c] = g[c].astype(str).iloc[0]
        row["n_classifiers"] = int(g["classifier"].nunique())
        row["mean_delta_correct_across_classifiers"] = float(g["mean_delta_correct"].mean())
        row["mean_p_rescued_across_classifiers"] = float(g["p_rescued"].mean())
        row["mean_p_persistent_wrong_across_classifiers"] = float(g["p_persistent_wrong"].mean())
        row["mean_p_regressed_across_classifiers"] = float(g["p_regressed"].mean())
        row["n_classifiers_rescue_like"] = int(g["is_rescue_like"].sum())
        row["n_classifiers_persistent_like"] = int(g["is_persistent_like"].sum())
        row["n_classifiers_regressed_like"] = int(g["is_regressed_like"].sum())
        row["n_classifiers_stable_correct"] = int(g["is_stable_correct"].sum())
        row["consensus_rescue_like_rate"] = float(g["is_rescue_like"].mean())
        row["consensus_persistent_like_rate"] = float(g["is_persistent_like"].mean())
        row["consensus_regressed_like_rate"] = float(g["is_regressed_like"].mean())
        row["mean_left_support"] = float(g["same_concept_support_mean_left"].mean())
        row["mean_left_density_risk"] = float(g["density_risk_a1p0_mean_left"].mean())
        row["blind_or_thin_left_any"] = int(g["is_blind_or_thin_left"].max())
        row["covered_ge3_left_all"] = int(g["is_covered_ge3_left"].min())
        # Assign file-level consensus class.
        candidates = {
            "consensus_rescue_like": row["consensus_rescue_like_rate"],
            "consensus_persistent_like": row["consensus_persistent_like_rate"],
            "consensus_regressed_like": row["consensus_regressed_like_rate"],
        }
        best = max(candidates, key=candidates.get)
        if candidates[best] >= 2 / 3:
            row["file_consensus_class"] = best
        elif row["mean_delta_correct_across_classifiers"] > 0.15:
            row["file_consensus_class"] = "mean_improved"
        elif row["mean_delta_correct_across_classifiers"] < -0.15:
            row["file_consensus_class"] = "mean_regressed"
        else:
            row["file_consensus_class"] = "mixed_or_stable"
        rows.append(row)
    return pd.DataFrame(rows)


def _budget_trajectory_by_file(consensus: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", file_col]
    for key, g in consensus.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        for c in ["label_8class", "speed_condition", "load_condition", "concept_lsl"]:
            row[c] = g[c].astype(str).iloc[0]
        for frac, gg in g.groupby("fraction"):
            prefix = f"budget_{int(round(float(frac)*100))}p"
            row[f"{prefix}_mean_delta_correct"] = float(gg["mean_delta_correct_across_classifiers"].mean())
            row[f"{prefix}_mean_p_rescued"] = float(gg["mean_p_rescued_across_classifiers"].mean())
            row[f"{prefix}_mean_p_persistent_wrong"] = float(gg["mean_p_persistent_wrong_across_classifiers"].mean())
            row[f"{prefix}_mean_p_regressed"] = float(gg["mean_p_regressed_across_classifiers"].mean())
            row[f"{prefix}_consensus_class_mode"] = gg["file_consensus_class"].mode().iloc[0] if len(gg["file_consensus_class"].mode()) else ""
        rows.append(row)
    out = pd.DataFrame(rows)
    # Add coarse trajectory labels for 20/40/60 if available.
    if all(c in out.columns for c in ["budget_20p_mean_delta_correct", "budget_40p_mean_delta_correct", "budget_60p_mean_delta_correct"]):
        def label(row: pd.Series) -> str:
            vals = [row["budget_20p_mean_delta_correct"], row["budget_40p_mean_delta_correct"], row["budget_60p_mean_delta_correct"]]
            if all(pd.notna(v) for v in vals):
                if vals[0] > vals[1] > vals[2]:
                    return "repair_effect_decays_with_budget"
                if vals[0] < vals[1] < vals[2]:
                    return "repair_effect_grows_with_budget"
                if max(vals) > 0.15 and vals[-1] > 0:
                    return "consistently_improved"
                if min(vals) < -0.15:
                    return "has_regression_budget"
            return "mixed_budget_response"
        out["budget_trajectory_class"] = out.apply(label, axis=1)
    return out


def _persistent_residual_audit(dynamic: pd.DataFrame) -> pd.DataFrame:
    sub = dynamic.loc[
        dynamic["transition"].eq(FOCUS_TRANSITION)
        & dynamic["dynamic_class"].eq("stable_persistent_wrong")
    ].copy()
    rows = []
    if sub.empty:
        return pd.DataFrame()
    group_cols = ["classifier", "fraction", "budget"]
    for key, g in sub.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g[_detect_file_col(g)].nunique())
        row["covered_ge3_left_rate"] = float(g["is_covered_ge3_left"].mean())
        row["blind_or_thin_left_rate"] = float(g["is_blind_or_thin_left"].mean())
        row["mean_left_support"] = float(g["same_concept_support_mean_left"].mean())
        row["mean_left_density_risk"] = float(g["density_risk_a1p0_mean_left"].mean())
        row["mean_p_persistent_wrong"] = float(g["p_persistent_wrong"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _regression_safety_audit(dynamic: pd.DataFrame) -> pd.DataFrame:
    sub = dynamic.loc[
        dynamic["transition"].eq(FOCUS_TRANSITION)
        & dynamic["dynamic_class"].isin(["stable_regressed", "probabilistic_regressed"])
    ].copy()
    rows = []
    group_cols = ["classifier", "fraction", "budget"]
    all_focus = dynamic.loc[dynamic["transition"].eq(FOCUS_TRANSITION)]
    for key, g_all in all_focus.groupby(group_cols, dropna=False, sort=True):
        g = sub.merge(g_all[group_cols].drop_duplicates(), on=group_cols, how="right")
        row = dict(zip(group_cols, key))
        actual = sub.loc[
            (sub["classifier"].eq(row["classifier"]))
            & (sub["fraction"].eq(row["fraction"]))
            & (sub["budget"].eq(row["budget"]))
        ]
        row["n_regressed_like_rows"] = int(len(actual))
        row["n_total_rows"] = int(len(g_all))
        row["regressed_like_rate"] = float(len(actual) / len(g_all)) if len(g_all) else np.nan
        if len(actual):
            row["mean_p_regressed"] = float(actual["p_regressed"].mean())
            row["blind_or_thin_left_rate"] = float(actual["is_blind_or_thin_left"].mean())
            row["mean_left_support"] = float(actual["same_concept_support_mean_left"].mean())
            row["mean_left_density_risk"] = float(actual["density_risk_a1p0_mean_left"].mean())
            row["labels"] = ";".join(sorted(actual["label_8class"].astype(str).unique().tolist()))
        else:
            row["mean_p_regressed"] = np.nan
            row["blind_or_thin_left_rate"] = np.nan
            row["mean_left_support"] = np.nan
            row["mean_left_density_risk"] = np.nan
            row["labels"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def _top_file_lists(dynamic: pd.DataFrame, consensus: pd.DataFrame, file_col: str, top_k: int) -> pd.DataFrame:
    focus = consensus.loc[consensus["transition"].eq(FOCUS_TRANSITION)].copy()
    rows = []
    categories = [
        ("top_rescued", "mean_p_rescued_across_classifiers", False),
        ("top_persistent_wrong", "mean_p_persistent_wrong_across_classifiers", False),
        ("top_regressed", "mean_p_regressed_across_classifiers", False),
        ("top_improved_delta", "mean_delta_correct_across_classifiers", False),
        ("top_negative_delta", "mean_delta_correct_across_classifiers", True),
    ]
    for category, sort_col, ascending in categories:
        if sort_col not in focus.columns:
            continue
        for _, r in focus.sort_values(sort_col, ascending=ascending).head(top_k).iterrows():
            rows.append({
                "category": category,
                "file_id": r[file_col],
                "fraction": r["fraction"],
                "budget": r["budget"],
                "label_8class": r["label_8class"],
                "speed_condition": r["speed_condition"],
                "load_condition": r["load_condition"],
                "concept_lsl": r["concept_lsl"],
                "file_consensus_class": r["file_consensus_class"],
                "mean_delta_correct": r["mean_delta_correct_across_classifiers"],
                "mean_p_rescued": r["mean_p_rescued_across_classifiers"],
                "mean_p_persistent_wrong": r["mean_p_persistent_wrong_across_classifiers"],
                "mean_p_regressed": r["mean_p_regressed_across_classifiers"],
                "mean_left_support": r["mean_left_support"],
                "mean_left_density_risk": r["mean_left_density_risk"],
                "blind_or_thin_left_any": r["blind_or_thin_left_any"],
                "covered_ge3_left_all": r["covered_ge3_left_all"],
            })
    return pd.DataFrame(rows)


def _make_claim_gate(
    overview: pd.DataFrame,
    risk_profile: pd.DataFrame,
    consensus: pd.DataFrame,
    persistent_audit: pd.DataFrame,
    safety_audit: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    focus = overview.loc[overview["transition"].eq(FOCUS_TRANSITION)].copy()
    if len(focus):
        n_rescue_like = float(focus.loc[focus["dynamic_class"].isin(["stable_rescued", "probabilistic_improved"]), "n_files"].sum())
        n_regressed_like = float(focus.loc[focus["dynamic_class"].isin(["stable_regressed", "probabilistic_regressed"]), "n_files"].sum())
        add(
            "Dynamic file classes are available for label-uniform to CBI",
            "PASS" if n_rescue_like > 0 else "FAIL",
            f"rescue-like rows={n_rescue_like:.0f}; regressed-like rows={n_regressed_like:.0f}",
            "Rows are classifier-budget-file class records, not unique physical files."
        )

    rp_focus = risk_profile.loc[risk_profile["transition"].eq(FOCUS_TRANSITION)].copy()
    if len(rp_focus):
        rescue_risk = rp_focus.loc[rp_focus["dynamic_class"].isin(["stable_rescued", "probabilistic_improved"])]
        stable_correct = rp_focus.loc[rp_focus["dynamic_class"].eq("stable_correct")]
        mean_rescue_thin = float(rescue_risk["blind_or_thin_left_rate"].mean()) if len(rescue_risk) else np.nan
        mean_stable_thin = float(stable_correct["blind_or_thin_left_rate"].mean()) if len(stable_correct) else np.nan
        add(
            "Rescue-like files are more associated with blind/thin left support than stable-correct files",
            "PASS" if pd.notna(mean_rescue_thin) and pd.notna(mean_stable_thin) and mean_rescue_thin > mean_stable_thin else "PARTIAL",
            f"blind/thin rate rescue-like={mean_rescue_thin:.3f}; stable-correct={mean_stable_thin:.3f}",
            "This supports risk-aligned rescue enrichment, not deterministic repair."
        )

    if len(persistent_audit):
        covered_rate = float(pd.to_numeric(persistent_audit["covered_ge3_left_rate"], errors="coerce").mean())
        thin_rate = float(pd.to_numeric(persistent_audit["blind_or_thin_left_rate"], errors="coerce").mean())
        add(
            "Persistent wrong files include covered-support residuals",
            "PASS" if covered_rate > 0.2 else "REVIEW",
            f"persistent covered_ge3 rate={covered_rate:.3f}; blind/thin rate={thin_rate:.3f}",
            "Covered persistent residuals motivate 04E feature-space support-gap audit."
        )
    else:
        add("Persistent wrong files include covered-support residuals", "REVIEW", "no stable_persistent_wrong rows", "")

    if len(safety_audit):
        reg_rate = float(pd.to_numeric(safety_audit["regressed_like_rate"], errors="coerce").mean())
        add(
            "Regressed-like cases are explicitly monitored and limited",
            "PASS" if reg_rate < 0.15 else "REVIEW",
            f"mean regressed-like rate={reg_rate:.4f}",
            "Even if limited, regressions should be reported separately."
        )

    if len(consensus):
        focus_c = consensus.loc[consensus["transition"].eq(FOCUS_TRANSITION)].copy()
        rescue_consensus_files = int((focus_c["consensus_rescue_like_rate"] >= 2/3).sum())
        persistent_consensus_files = int((focus_c["consensus_persistent_like_rate"] >= 2/3).sum())
        add(
            "Classifier-consensus anatomy is available",
            "PASS",
            f"files with ≥2/3 rescue-like classifier consensus={rescue_consensus_files}; persistent-like consensus={persistent_consensus_files}",
            "Consensus file counts aggregate over budgets; use detailed table for per-budget statements."
        )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, overview: pd.DataFrame, persistent_audit: pd.DataFrame) -> None:
    text = f"""# V7_04D MCC5 dynamic file-class anatomy

## Status

```text
V7_04D = DYNAMIC_FILE_CLASS_ANATOMY_READY
```

This step decomposes the multi-run transition probabilities from V7_04C into file classes:

```text
stable_rescued
probabilistic_improved
stable_persistent_wrong
stable_regressed
probabilistic_regressed
stable_correct
unstable_mixed
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## Dynamic class overview preview

{overview.head(40).to_markdown(index=False) if len(overview) else "_No overview rows._"}

## Persistent residual audit

{persistent_audit.to_markdown(index=False) if len(persistent_audit) else "_No persistent residual rows._"}

## Interpretation boundary

Allowed:

```text
Rescue-like files are enriched in blind/thin left-support regions.
Persistent wrong files include covered-support residuals, motivating feature-space support-gap audit.
Regressions are explicitly monitored as a safety counterweight.
```

Forbidden:

```text
CBI deterministically rescues specific files.
Persistent wrong files prove a physical mechanism.
Regressions can be ignored because the average improves.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04D_mcc5_dynamic_file_class_anatomy

## 做什么

读取 V7_04C 的 dynamic file classes，进一步解剖：

```text
rescued / persistent / regressed / stable correct / mixed
```

的 label-speed-load 分布、BSM 风险、support bucket、classifier consensus 和 budget trajectory。

## 输入

```text
dir_04c = {manifest.get("dir_04c")}
```

## 输出

```text
01_dynamic_class_overview.csv
02_risk_profile_by_dynamic_class.csv
03_lsl_dynamic_concentration.csv
04_classifier_consensus_by_file.csv
05_budget_trajectory_by_file.csv
06_persistent_residual_support_audit.csv
07_regression_safety_audit.csv
08_top_dynamic_file_lists.csv
09_dynamic_file_anatomy_claim_gate.csv
10_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04c", type=str, default=r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy")
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04c = _resolve(root, args.dir_04c)
    out_dir = _resolve(root, args.out_dir)

    if not dir_04c.exists():
        raise FileNotFoundError(f"04C output dir not found: {dir_04c}")
    if "kcte_rra_v7" not in str(dir_04c).lower():
        raise ValueError(f"04D must read current V7_04C outputs, got: {dir_04c}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    dynamic_path = dir_04c / "06_dynamic_file_classes.csv"
    dynamic_raw = _read_csv(dynamic_path, "04C dynamic file classes")
    file_col = _detect_file_col(dynamic_raw)
    dynamic = _normalize_dynamic(dynamic_raw, file_col=file_col)

    overview = _dynamic_class_overview(dynamic)
    risk_profile = _risk_profile_by_dynamic_class(dynamic)
    lsl_conc = _lsl_dynamic_concentration(dynamic)
    consensus = _classifier_consensus_by_file(dynamic, file_col=file_col)
    trajectory = _budget_trajectory_by_file(consensus, file_col=file_col)
    persistent_audit = _persistent_residual_audit(dynamic)
    safety_audit = _regression_safety_audit(dynamic)
    top_files = _top_file_lists(dynamic, consensus, file_col=file_col, top_k=int(args.top_k))
    claim_gate = _make_claim_gate(overview, risk_profile, consensus, persistent_audit, safety_audit)

    paths: Dict[str, Path] = {
        "dynamic_class_overview": out_dir / "01_dynamic_class_overview.csv",
        "risk_profile_by_dynamic_class": out_dir / "02_risk_profile_by_dynamic_class.csv",
        "lsl_dynamic_concentration": out_dir / "03_lsl_dynamic_concentration.csv",
        "classifier_consensus_by_file": out_dir / "04_classifier_consensus_by_file.csv",
        "budget_trajectory_by_file": out_dir / "05_budget_trajectory_by_file.csv",
        "persistent_residual_support_audit": out_dir / "06_persistent_residual_support_audit.csv",
        "regression_safety_audit": out_dir / "07_regression_safety_audit.csv",
        "top_dynamic_file_lists": out_dir / "08_top_dynamic_file_lists.csv",
        "dynamic_file_anatomy_claim_gate": out_dir / "09_dynamic_file_anatomy_claim_gate.csv",
        "key_claims": out_dir / "10_key_claims.md",
    }

    overview.to_csv(paths["dynamic_class_overview"], index=False, encoding="utf-8-sig")
    risk_profile.to_csv(paths["risk_profile_by_dynamic_class"], index=False, encoding="utf-8-sig")
    lsl_conc.to_csv(paths["lsl_dynamic_concentration"], index=False, encoding="utf-8-sig")
    consensus.to_csv(paths["classifier_consensus_by_file"], index=False, encoding="utf-8-sig")
    trajectory.to_csv(paths["budget_trajectory_by_file"], index=False, encoding="utf-8-sig")
    persistent_audit.to_csv(paths["persistent_residual_support_audit"], index=False, encoding="utf-8-sig")
    safety_audit.to_csv(paths["regression_safety_audit"], index=False, encoding="utf-8-sig")
    top_files.to_csv(paths["top_dynamic_file_lists"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["dynamic_file_anatomy_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, overview, persistent_audit)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04D_mcc5_dynamic_file_class_anatomy",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "dir_04c": dir_04c,
        "dynamic_path": dynamic_path,
        "dynamic_sha256": _sha256_file(dynamic_path),
        "out_dir": out_dir,
        "file_col": file_col,
        "n_dynamic_rows": int(len(dynamic)),
        "n_overview_rows": int(len(overview)),
        "n_consensus_rows": int(len(consensus)),
        "n_trajectory_rows": int(len(trajectory)),
        "n_top_file_rows": int(len(top_files)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "input_policy": "Reads only current V7_04C MCC5 outputs; no V5/V6 result outputs.",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "11_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04D MCC5 dynamic file-class anatomy completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}")
    print(f"n_dynamic_rows={len(dynamic)}")
    print(f"n_consensus_rows={len(consensus)}")
    print(f"n_trajectory_rows={len(trajectory)}")
    print(f"claim_gate={paths['dynamic_file_anatomy_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
