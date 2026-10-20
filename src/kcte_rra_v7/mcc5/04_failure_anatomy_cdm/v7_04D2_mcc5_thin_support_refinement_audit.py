#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd


DEFAULT_04D1_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D1_mcc5_right_support_residual_audit"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D2_mcc5_thin_support_refinement_audit"

FOCUS_TRANSITION = "label_uniform_to_cbi"
FOCUS_LEFT = "label_uniform_random"
FOCUS_RIGHT = "cbi_lucf_v1"
THIN_BUCKETS = {"support0", "support1", "support2"}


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


def _normalize_route(route: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = route.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        "transition", "left_selector", "right_selector", "classifier", "fraction", "budget", "repeat_id", "seed",
        file_col, "transition_state", "label_8class", "speed_condition", "load_condition", "concept_lsl",
        "left_support", "right_support", "left_density_risk", "right_density_risk",
        "left_support_bucket", "right_support_bucket", "left_thin_le2", "right_thin_le2",
        "left_covered_ge3", "right_covered_ge3", "support_delta_right_minus_left",
        "density_delta_right_minus_left", "route_class",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"left/right route bank missing columns: {missing}")

    out[file_col] = out[file_col].astype(str)
    for c in ["transition", "left_selector", "right_selector", "classifier", "transition_state", "label_8class", "speed_condition", "load_condition", "concept_lsl", "left_support_bucket", "right_support_bucket", "route_class"]:
        out[c] = out[c].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)

    for c in [
        "left_support", "right_support", "left_density_risk", "right_density_risk",
        "left_thin_le2", "right_thin_le2", "left_covered_ge3", "right_covered_ge3",
        "support_delta_right_minus_left", "density_delta_right_minus_left",
    ]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out["left_thin"] = out["left_support_bucket"].isin(THIN_BUCKETS).astype(int)
    out["right_thin"] = out["right_support_bucket"].isin(THIN_BUCKETS).astype(int)
    out["right_covered"] = out["right_support_bucket"].eq("support_ge3").astype(int)
    out["support_improved"] = (out["right_support"] > out["left_support"]).astype(int)
    out["support_equal"] = (out["right_support"] == out["left_support"]).astype(int)
    out["support_decreased"] = (out["right_support"] < out["left_support"]).astype(int)
    out["density_decreased"] = (out["right_density_risk"] < out["left_density_risk"]).astype(int)
    out["density_equal"] = np.isclose(out["right_density_risk"], out["left_density_risk"]).astype(int)
    out["density_increased"] = (out["right_density_risk"] > out["left_density_risk"]).astype(int)

    out["thin_internal_refined"] = (
        (out["left_thin"] == 1)
        & (out["right_thin"] == 1)
        & ((out["support_improved"] == 1) | (out["density_decreased"] == 1))
    ).astype(int)
    out["thin_to_covered"] = (
        (out["left_thin"] == 1)
        & (out["right_covered"] == 1)
    ).astype(int)
    out["thin_improved_any"] = (
        (out["left_thin"] == 1)
        & ((out["support_improved"] == 1) | (out["density_decreased"] == 1) | (out["thin_to_covered"] == 1))
    ).astype(int)
    out["thin_unresolved_no_improvement"] = (
        (out["left_thin"] == 1)
        & (out["right_thin"] == 1)
        & (out["support_improved"] == 0)
        & (out["density_decreased"] == 0)
    ).astype(int)

    def _step(row: pd.Series) -> str:
        l = int(row["left_support"])
        r = int(row["right_support"])
        if l >= 3 and r >= 3:
            return "covered_to_covered"
        if l >= 3 and r < 3:
            return "covered_to_thin"
        return f"support{l}_to_support{r if r < 3 else 'ge3'}"

    out["support_step"] = out.apply(_step, axis=1)
    return out


def _focus_route(route: pd.DataFrame) -> pd.DataFrame:
    return route.loc[
        route["transition"].eq(FOCUS_TRANSITION)
        & route["left_selector"].eq(FOCUS_LEFT)
        & route["right_selector"].eq(FOCUS_RIGHT)
    ].copy()


def _state_thin_refinement_summary(route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["classifier", "fraction", "budget", "transition_state"]
    for key, g in route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g[_detect_file_col(g)].nunique())
        row["left_thin_rate"] = float(g["left_thin"].mean())
        row["right_thin_rate"] = float(g["right_thin"].mean())
        row["right_covered_rate"] = float(g["right_covered"].mean())
        row["support_improved_rate"] = float(g["support_improved"].mean())
        row["support_decreased_rate"] = float(g["support_decreased"].mean())
        row["density_decreased_rate"] = float(g["density_decreased"].mean())
        row["thin_internal_refined_rate"] = float(g["thin_internal_refined"].mean())
        row["thin_to_covered_rate"] = float(g["thin_to_covered"].mean())
        row["thin_improved_any_rate"] = float(g["thin_improved_any"].mean())
        row["thin_unresolved_no_improvement_rate"] = float(g["thin_unresolved_no_improvement"].mean())
        row["mean_left_support"] = float(g["left_support"].mean())
        row["mean_right_support"] = float(g["right_support"].mean())
        row["mean_support_delta"] = float(g["support_delta_right_minus_left"].mean())
        row["mean_left_density_risk"] = float(g["left_density_risk"].mean())
        row["mean_right_density_risk"] = float(g["right_density_risk"].mean())
        row["mean_density_delta"] = float(g["density_delta_right_minus_left"].mean())

        for step, gg in g.groupby("support_step"):
            row[f"rate_{step}"] = float(len(gg) / len(g))
            row[f"n_{step}"] = int(len(gg))
        rows.append(row)
    return pd.DataFrame(rows)


def _support_step_distribution(route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["classifier", "fraction", "budget", "transition_state", "support_step"]
    total_cols = ["classifier", "fraction", "budget", "transition_state"]
    totals = route.groupby(total_cols, dropna=False).size().rename("n_total").reset_index()
    for key, g in route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g[_detect_file_col(g)].nunique())
        total = totals.merge(pd.DataFrame([dict(zip(total_cols, key[:-1]))]), on=total_cols, how="inner")["n_total"].iloc[0]
        row["rate_within_state"] = float(len(g) / total)
        row["mean_delta_correct"] = float(pd.to_numeric(g.get("delta_correct", pd.Series(dtype=float)), errors="coerce").mean())
        row["mean_support_delta"] = float(g["support_delta_right_minus_left"].mean())
        row["mean_density_delta"] = float(g["density_delta_right_minus_left"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _rescued_vs_persistent_comparison(state_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    id_cols = ["classifier", "fraction", "budget"]
    for key, g in state_summary.groupby(id_cols, dropna=False, sort=True):
        row = dict(zip(id_cols, key))
        res = g.loc[g["transition_state"].eq("rescued")]
        per = g.loc[g["transition_state"].eq("persistent_wrong")]
        reg = g.loc[g["transition_state"].eq("regressed")]
        for prefix, sub in [("rescued", res), ("persistent", per), ("regressed", reg)]:
            if len(sub):
                r = sub.iloc[0]
                for m in [
                    "n_rows", "support_improved_rate", "density_decreased_rate",
                    "thin_internal_refined_rate", "thin_to_covered_rate",
                    "thin_improved_any_rate", "thin_unresolved_no_improvement_rate",
                    "mean_support_delta", "mean_density_delta", "mean_right_support", "mean_right_density_risk"
                ]:
                    row[f"{prefix}_{m}"] = r.get(m, np.nan)
            else:
                for m in [
                    "n_rows", "support_improved_rate", "density_decreased_rate",
                    "thin_internal_refined_rate", "thin_to_covered_rate",
                    "thin_improved_any_rate", "thin_unresolved_no_improvement_rate",
                    "mean_support_delta", "mean_density_delta", "mean_right_support", "mean_right_density_risk"
                ]:
                    row[f"{prefix}_{m}"] = np.nan

        row["rescued_minus_persistent_support_improved_rate"] = row.get("rescued_support_improved_rate", np.nan) - row.get("persistent_support_improved_rate", np.nan)
        row["rescued_minus_persistent_thin_refined_rate"] = row.get("rescued_thin_internal_refined_rate", np.nan) - row.get("persistent_thin_internal_refined_rate", np.nan)
        row["rescued_minus_persistent_density_decreased_rate"] = row.get("rescued_density_decreased_rate", np.nan) - row.get("persistent_density_decreased_rate", np.nan)
        row["rescued_minus_persistent_support_delta"] = row.get("rescued_mean_support_delta", np.nan) - row.get("persistent_mean_support_delta", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def _dynamic_class_refinement_summary(dyn_route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "dynamic_class", "classifier", "fraction", "budget"]
    for key, g in dyn_route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_files"] = int(len(g))
        row["mean_delta_correct"] = float(pd.to_numeric(g.get("mean_delta_correct", pd.Series(dtype=float)), errors="coerce").mean())
        row["mean_p_rescued"] = float(pd.to_numeric(g.get("p_rescued", pd.Series(dtype=float)), errors="coerce").mean())
        row["mean_p_persistent_wrong"] = float(pd.to_numeric(g.get("p_persistent_wrong", pd.Series(dtype=float)), errors="coerce").mean())
        row["mean_p_regressed"] = float(pd.to_numeric(g.get("p_regressed", pd.Series(dtype=float)), errors="coerce").mean())
        row["mean_left_support"] = float(g["mean_left_support"].mean()) if "mean_left_support" in g.columns else np.nan
        row["mean_right_support"] = float(g["mean_right_support"].mean()) if "mean_right_support" in g.columns else np.nan
        row["mean_support_delta"] = float(g["mean_support_delta"].mean()) if "mean_support_delta" in g.columns else np.nan
        row["mean_left_density_risk"] = float(g["mean_left_density_risk"].mean()) if "mean_left_density_risk" in g.columns else np.nan
        row["mean_right_density_risk"] = float(g["mean_right_density_risk"].mean()) if "mean_right_density_risk" in g.columns else np.nan
        row["right_covered_ge3_rate"] = float(g["right_covered_ge3_rate"].mean()) if "right_covered_ge3_rate" in g.columns else np.nan
        row["left_thin_rate"] = float(g["left_thin_rate"].mean()) if "left_thin_rate" in g.columns else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _concept_refinement_map(route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["classifier", "fraction", "budget", "transition_state", "label_8class", "speed_condition", "load_condition", "concept_lsl"]
    for key, g in route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_unique_files"] = int(g[_detect_file_col(g)].nunique())
        row["support_improved_rate"] = float(g["support_improved"].mean())
        row["density_decreased_rate"] = float(g["density_decreased"].mean())
        row["thin_internal_refined_rate"] = float(g["thin_internal_refined"].mean())
        row["thin_to_covered_rate"] = float(g["thin_to_covered"].mean())
        row["thin_improved_any_rate"] = float(g["thin_improved_any"].mean())
        row["thin_unresolved_no_improvement_rate"] = float(g["thin_unresolved_no_improvement"].mean())
        row["mean_support_delta"] = float(g["support_delta_right_minus_left"].mean())
        row["mean_density_delta"] = float(g["density_delta_right_minus_left"].mean())
        row["mean_right_support"] = float(g["right_support"].mean())
        row["mean_right_density_risk"] = float(g["right_density_risk"].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["fraction", "budget", "transition_state", "thin_improved_any_rate", "n_rows"], ascending=[True, True, True, False, False])


def _file_refinement_summary(route: pd.DataFrame) -> pd.DataFrame:
    file_col = _detect_file_col(route)
    rows = []
    group_cols = ["classifier", "fraction", "budget", file_col]
    for key, g in route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        for c in ["label_8class", "speed_condition", "load_condition", "concept_lsl"]:
            row[c] = g[c].astype(str).iloc[0]
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for state in ["rescued", "persistent_wrong", "regressed", "stable_correct"]:
            sub = g.loc[g["transition_state"].eq(state)]
            row[f"p_{state}"] = float(len(sub) / len(g))
            row[f"{state}_thin_improved_any_rate"] = float(sub["thin_improved_any"].mean()) if len(sub) else np.nan
            row[f"{state}_support_improved_rate"] = float(sub["support_improved"].mean()) if len(sub) else np.nan
            row[f"{state}_density_decreased_rate"] = float(sub["density_decreased"].mean()) if len(sub) else np.nan
            row[f"{state}_mean_support_delta"] = float(sub["support_delta_right_minus_left"].mean()) if len(sub) else np.nan
        row["overall_thin_improved_any_rate"] = float(g["thin_improved_any"].mean())
        row["overall_support_improved_rate"] = float(g["support_improved"].mean())
        row["overall_density_decreased_rate"] = float(g["density_decreased"].mean())
        row["overall_mean_support_delta"] = float(g["support_delta_right_minus_left"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _make_claim_gate(
    state_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    route: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    focus = route.copy()
    add(
        "Thin-support refinement bank is available",
        "PASS" if len(focus) > 0 else "FAIL",
        f"n_focus_transition_rows={len(focus)}",
        "Rows are transition-repeat records for label_uniform→CBI."
    )

    rescued = state_summary.loc[state_summary["transition_state"].eq("rescued")].copy()
    persistent = state_summary.loc[state_summary["transition_state"].eq("persistent_wrong")].copy()

    if len(rescued):
        rescued_thin_to_covered = float(np.average(rescued["thin_to_covered_rate"], weights=rescued["n_rows"]))
        rescued_thin_internal = float(np.average(rescued["thin_internal_refined_rate"], weights=rescued["n_rows"]))
        rescued_any = float(np.average(rescued["thin_improved_any_rate"], weights=rescued["n_rows"]))
        add(
            "Rescued events are better described as thin-support refinement than full covered conversion",
            "PASS" if rescued_any > rescued_thin_to_covered and rescued_any > 0 else "REVIEW",
            f"rescued thin_improved_any={rescued_any:.4f}; thin_internal_refined={rescued_thin_internal:.4f}; thin_to_covered={rescued_thin_to_covered:.4f}",
            "This refines the 04D1 interpretation: not all repair reaches support_ge3."
        )

    if len(comparison):
        mean_delta = float(pd.to_numeric(comparison["rescued_minus_persistent_thin_refined_rate"], errors="coerce").mean())
        mean_support_delta = float(pd.to_numeric(comparison["rescued_minus_persistent_support_delta"], errors="coerce").mean())
        status = "PASS" if mean_delta > 0 or mean_support_delta > 0 else "PARTIAL"
        add(
            "Rescued events show stronger thin-refinement signal than persistent wrong events",
            status,
            f"mean rescued-persistent thin_refined_rate Δ={mean_delta:.4f}; support_delta Δ={mean_support_delta:.4f}",
            "If PARTIAL, rescue may be driven by selector composition rather than measurable support-thickness change."
        )

    if len(persistent):
        persistent_unresolved = float(np.average(persistent["thin_unresolved_no_improvement_rate"], weights=persistent["n_rows"]))
        persistent_right_support = float(np.average(persistent["mean_right_support"], weights=persistent["n_rows"]))
        add(
            "Persistent wrong remains dominated by unresolved thin-support deficit",
            "PASS" if persistent_unresolved > 0.5 or persistent_right_support < 3 else "REVIEW",
            f"persistent thin_unresolved_no_improvement={persistent_unresolved:.4f}; mean right support={persistent_right_support:.4f}",
            "This means 04E must be scoped cautiously and CDM should emphasize support thickening."
        )

    regressed = state_summary.loc[state_summary["transition_state"].eq("regressed")].copy()
    if len(regressed):
        reg_support_decrease = float(np.average(regressed["support_decreased_rate"], weights=regressed["n_rows"]))
        reg_rate = float(regressed["n_rows"].sum() / max(state_summary["n_rows"].sum(), 1))
        add(
            "Regressed events are monitored for support sacrifice",
            "PASS" if reg_rate < 0.15 else "REVIEW",
            f"regressed row share={reg_rate:.4f}; regressed support_decreased_rate={reg_support_decrease:.4f}",
            "Report as safety counterweight; do not hide trade-offs."
        )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, comparison: pd.DataFrame) -> None:
    text = f"""# V7_04D2 MCC5 thin-support refinement audit

## Status

```text
V7_04D2 = THIN_SUPPORT_REFINEMENT_AUDIT_READY
```

This step refines the 04D1 boundary result. Since persistent residuals remain mostly right-thin, the key question is whether CBI still improves the internal thin-support structure rather than converting most files to support_ge3.

## Claim gate

{claim_gate.to_markdown(index=False)}

## Rescued vs persistent comparison

{comparison.to_markdown(index=False) if len(comparison) else "_No comparison rows._"}

## Interpretation

Allowed:

```text
For MCC5, CBI mainly performs thin-support refinement rather than full covered-support conversion.
Persistent wrong remains dominated by unresolved support-thickness deficit.
CDM should therefore guide targeted support thickening before claiming feature-space residual dominance.
```

Forbidden:

```text
CBI fully solves coverage support for MCC5.
Persistent wrong is mainly feature-space residual.
Paderborn and MCC5 have the same post-intervention boundary.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04D2_mcc5_thin_support_refinement_audit

## 做什么

04D1 发现 MCC5 的 persistent wrong 主要仍是 right-thin。04D2 进一步检查 CBI 是否在 thin support 内部改善了 support structure：

```text
support0 -> support1/2
support1 -> support2
density-risk decrease
thin_internal_refinement
thin_to_covered conversion
```

## 输入

```text
dir_04d1 = {manifest.get("dir_04d1")}
```

## 输出

```text
01_thin_support_refinement_bank.csv
02_state_thin_refinement_summary.csv
03_support_step_distribution.csv
04_rescued_vs_persistent_comparison.csv
05_dynamic_class_thin_refinement_summary.csv
06_concept_thin_refinement_map.csv
07_file_thin_refinement_summary.csv
08_thin_refinement_claim_gate.csv
09_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04d1", type=str, default=DEFAULT_04D1_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04d1 = _resolve(root, args.dir_04d1)
    out_dir = _resolve(root, args.out_dir)

    if not dir_04d1.exists():
        raise FileNotFoundError(f"04D1 output dir not found: {dir_04d1}")
    if "kcte_rra_v7" not in str(dir_04d1).lower():
        raise ValueError(f"04D2 must read current V7_04D1 outputs, got: {dir_04d1}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    route_path = dir_04d1 / "01_transition_left_right_support_bank.csv"
    dyn_route_path = dir_04d1 / "07_dynamic_class_right_support_bank.csv"

    route_raw = _read_csv(route_path, "04D1 left/right support route bank")
    file_col = _detect_file_col(route_raw)
    route = _normalize_route(route_raw, file_col=file_col)
    focus = _focus_route(route)

    dyn_route = pd.DataFrame()
    dyn_summary = pd.DataFrame()
    if dyn_route_path.exists():
        dyn_route = _read_csv(dyn_route_path, "04D1 dynamic right-support bank")
        # 04D1 dynamic bank already has mean route fields; this summary is only descriptive.
        if file_col not in dyn_route.columns and "file_key" in dyn_route.columns:
            dyn_route = dyn_route.rename(columns={"file_key": file_col})
        dyn_summary = _dynamic_class_refinement_summary(dyn_route)

    state_summary = _state_thin_refinement_summary(focus)
    step_dist = _support_step_distribution(focus)
    comparison = _rescued_vs_persistent_comparison(state_summary)
    concept_map = _concept_refinement_map(focus)
    file_summary = _file_refinement_summary(focus)
    claim_gate = _make_claim_gate(state_summary, comparison, focus)

    paths: Dict[str, Path] = {
        "thin_support_refinement_bank": out_dir / "01_thin_support_refinement_bank.csv",
        "state_thin_refinement_summary": out_dir / "02_state_thin_refinement_summary.csv",
        "support_step_distribution": out_dir / "03_support_step_distribution.csv",
        "rescued_vs_persistent_comparison": out_dir / "04_rescued_vs_persistent_comparison.csv",
        "dynamic_class_thin_refinement_summary": out_dir / "05_dynamic_class_thin_refinement_summary.csv",
        "concept_thin_refinement_map": out_dir / "06_concept_thin_refinement_map.csv",
        "file_thin_refinement_summary": out_dir / "07_file_thin_refinement_summary.csv",
        "thin_refinement_claim_gate": out_dir / "08_thin_refinement_claim_gate.csv",
        "key_claims": out_dir / "09_key_claims.md",
    }

    focus.to_csv(paths["thin_support_refinement_bank"], index=False, encoding="utf-8-sig")
    state_summary.to_csv(paths["state_thin_refinement_summary"], index=False, encoding="utf-8-sig")
    step_dist.to_csv(paths["support_step_distribution"], index=False, encoding="utf-8-sig")
    comparison.to_csv(paths["rescued_vs_persistent_comparison"], index=False, encoding="utf-8-sig")
    dyn_summary.to_csv(paths["dynamic_class_thin_refinement_summary"], index=False, encoding="utf-8-sig")
    concept_map.to_csv(paths["concept_thin_refinement_map"], index=False, encoding="utf-8-sig")
    file_summary.to_csv(paths["file_thin_refinement_summary"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["thin_refinement_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, comparison)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04D2_mcc5_thin_support_refinement_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "dir_04d1": dir_04d1,
        "route_path": route_path,
        "route_sha256": _sha256_file(route_path),
        "dyn_route_path": dyn_route_path if dyn_route_path.exists() else "",
        "dyn_route_sha256": _sha256_file(dyn_route_path) if dyn_route_path.exists() else "",
        "out_dir": out_dir,
        "file_col": file_col,
        "n_focus_rows": int(len(focus)),
        "n_state_summary_rows": int(len(state_summary)),
        "n_step_distribution_rows": int(len(step_dist)),
        "n_comparison_rows": int(len(comparison)),
        "n_concept_rows": int(len(concept_map)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "input_policy": "Reads only current V7_04D1 MCC5 outputs; no V5/V6 result outputs.",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "10_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04D2 MCC5 thin-support refinement audit completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}")
    print(f"n_focus_rows={len(focus)}")
    print(f"n_state_summary_rows={len(state_summary)}")
    print(f"n_comparison_rows={len(comparison)}")
    print(f"claim_gate={paths['thin_refinement_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
