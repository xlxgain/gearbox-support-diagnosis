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


DEFAULT_04A_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank"
DEFAULT_04C_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy"
DEFAULT_04D_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D_mcc5_dynamic_file_class_anatomy"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D1_mcc5_right_support_residual_audit"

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
    for c in ["file_key", "file_name", "record_id", "relative_path", "source_relative_path", "filename"]:
        if c in df.columns:
            return c
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["file", "record", "relative", "source"]) and df[c].nunique(dropna=False) > 1:
            return c
    raise ValueError(f"Cannot detect file-level id column. columns={list(df.columns[:80])}")


def _normalize_support(support: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = support.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        "selector", "fraction", "budget", "repeat_id", "seed", file_col,
        "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2",
        "support_bucket", "density_risk_a1p0",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"support bank missing columns: {missing}")
    out["selector"] = out["selector"].astype(str)
    out[file_col] = out[file_col].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    for c in ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["support_bucket"] = out["support_bucket"].astype(str)
    return out.drop_duplicates(["selector", "fraction", "budget", "repeat_id", "seed", file_col])


def _normalize_transition_bank(tb: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = tb.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        "transition", "left_selector", "right_selector", "classifier", "fraction", "budget",
        "repeat_id", "seed", file_col, "transition_state", "delta_correct",
        "label_8class", "speed_condition", "load_condition",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"transition bank missing columns: {missing}")
    out[file_col] = out[file_col].astype(str)
    for c in ["transition", "left_selector", "right_selector", "classifier", "transition_state", "label_8class", "speed_condition", "load_condition"]:
        out[c] = out[c].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="raise").astype(int)
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    out["delta_correct"] = pd.to_numeric(out["delta_correct"], errors="coerce")
    out["concept_lsl"] = out["label_8class"] + "|" + out["speed_condition"] + "|" + out["load_condition"]
    return out


def _normalize_dynamic(dynamic: pd.DataFrame, file_col: str) -> pd.DataFrame:
    out = dynamic.copy()
    if file_col not in out.columns and "file_key" in out.columns:
        out = out.rename(columns={"file_key": file_col})
    required = [
        "transition", "classifier", "fraction", "budget", file_col, "dynamic_class",
        "p_rescued", "p_persistent_wrong", "p_regressed", "p_stable_correct", "mean_delta_correct",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"dynamic file classes missing columns: {missing}")
    out[file_col] = out[file_col].astype(str)
    for c in ["transition", "classifier", "dynamic_class"]:
        out[c] = out[c].astype(str)
    out["fraction"] = pd.to_numeric(out["fraction"], errors="raise").astype(float)
    out["budget"] = pd.to_numeric(out["budget"], errors="raise").astype(int)
    for c in ["p_rescued", "p_persistent_wrong", "p_regressed", "p_stable_correct", "mean_delta_correct"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _make_selector_support_view(support: pd.DataFrame, selector_col_name: str, suffix: str, file_col: str) -> pd.DataFrame:
    use = support.copy()
    use = use.rename(columns={"selector": selector_col_name})
    keep = [
        selector_col_name, "fraction", "budget", "repeat_id", "seed", file_col,
        "same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "support_bucket", "density_risk_a1p0",
    ]
    use = use[keep].copy()
    ren = {
        "same_concept_support": f"{suffix}_support",
        "bsm0": f"{suffix}_bsm0",
        "lowcov_le1": f"{suffix}_lowcov_le1",
        "lowcov_le2": f"{suffix}_lowcov_le2",
        "support_bucket": f"{suffix}_support_bucket",
        "density_risk_a1p0": f"{suffix}_density_risk",
    }
    return use.rename(columns=ren)


def _route_label(left_bucket: str, right_bucket: str) -> str:
    left_thin = str(left_bucket) in THIN_BUCKETS
    right_thin = str(right_bucket) in THIN_BUCKETS
    if left_thin and right_thin:
        return "left_thin_to_right_thin"
    if left_thin and not right_thin:
        return "left_thin_to_right_covered"
    if not left_thin and right_thin:
        return "left_covered_to_right_thin"
    return "left_covered_to_right_covered"


def _join_left_right_support(tb: pd.DataFrame, support: pd.DataFrame, file_col: str) -> pd.DataFrame:
    left = _make_selector_support_view(support, "left_selector", "left", file_col)
    right = _make_selector_support_view(support, "right_selector", "right", file_col)
    keys_left = ["left_selector", "fraction", "budget", "repeat_id", "seed", file_col]
    keys_right = ["right_selector", "fraction", "budget", "repeat_id", "seed", file_col]

    out = tb.merge(left, on=keys_left, how="left", validate="many_to_one")
    out = out.merge(right, on=keys_right, how="left", validate="many_to_one")

    missing_left = int(out["left_support"].isna().sum())
    missing_right = int(out["right_support"].isna().sum())
    if missing_left or missing_right:
        bad = out.loc[out["left_support"].isna() | out["right_support"].isna(), keys_left + ["right_selector"]].head(20).to_dict("records")
        raise ValueError(f"Missing left/right support join. missing_left={missing_left}, missing_right={missing_right}, examples={bad}")

    for side in ["left", "right"]:
        out[f"{side}_support"] = pd.to_numeric(out[f"{side}_support"], errors="coerce")
        out[f"{side}_bsm0"] = pd.to_numeric(out[f"{side}_bsm0"], errors="coerce")
        out[f"{side}_lowcov_le1"] = pd.to_numeric(out[f"{side}_lowcov_le1"], errors="coerce")
        out[f"{side}_lowcov_le2"] = pd.to_numeric(out[f"{side}_lowcov_le2"], errors="coerce")
        out[f"{side}_density_risk"] = pd.to_numeric(out[f"{side}_density_risk"], errors="coerce")
        out[f"{side}_support_bucket"] = out[f"{side}_support_bucket"].astype(str)
        out[f"{side}_thin_le2"] = out[f"{side}_support_bucket"].isin(THIN_BUCKETS).astype(int)
        out[f"{side}_covered_ge3"] = out[f"{side}_support_bucket"].eq("support_ge3").astype(int)

    out["support_delta_right_minus_left"] = out["right_support"] - out["left_support"]
    out["density_delta_right_minus_left"] = out["right_density_risk"] - out["left_density_risk"]
    out["route_class"] = [
        _route_label(lb, rb)
        for lb, rb in zip(out["left_support_bucket"].astype(str), out["right_support_bucket"].astype(str))
    ]
    out["support_repaired_to_covered"] = (
        out["route_class"].eq("left_thin_to_right_covered")
    ).astype(int)
    out["support_remained_thin"] = (
        out["route_class"].eq("left_thin_to_right_thin")
    ).astype(int)
    out["concept_lsl"] = out["label_8class"].astype(str) + "|" + out["speed_condition"].astype(str) + "|" + out["load_condition"].astype(str)
    return out


def _state_support_route_summary(route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget", "transition_state"]
    for key, g in route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_rows"] = int(len(g))
        row["n_files"] = int(g[_detect_file_col(g)].nunique())
        row["left_thin_rate"] = float(g["left_thin_le2"].mean())
        row["right_thin_rate"] = float(g["right_thin_le2"].mean())
        row["left_covered_ge3_rate"] = float(g["left_covered_ge3"].mean())
        row["right_covered_ge3_rate"] = float(g["right_covered_ge3"].mean())
        row["mean_left_support"] = float(g["left_support"].mean())
        row["mean_right_support"] = float(g["right_support"].mean())
        row["mean_support_delta"] = float(g["support_delta_right_minus_left"].mean())
        row["mean_left_density_risk"] = float(g["left_density_risk"].mean())
        row["mean_right_density_risk"] = float(g["right_density_risk"].mean())
        row["mean_density_delta"] = float(g["density_delta_right_minus_left"].mean())
        for route_class, gg in g.groupby("route_class"):
            row[f"rate_{route_class}"] = float(len(gg) / len(g))
            row[f"n_{route_class}"] = int(len(gg))
        for rc in ["left_thin_to_right_thin", "left_thin_to_right_covered", "left_covered_to_right_thin", "left_covered_to_right_covered"]:
            row.setdefault(f"rate_{rc}", 0.0)
            row.setdefault(f"n_{rc}", 0)
        rows.append(row)
    return pd.DataFrame(rows)


def _specific_state_audit(route_summary: pd.DataFrame, state: str) -> pd.DataFrame:
    sub = route_summary.loc[
        route_summary["transition"].eq(FOCUS_TRANSITION)
        & route_summary["left_selector"].eq(FOCUS_LEFT)
        & route_summary["right_selector"].eq(FOCUS_RIGHT)
        & route_summary["transition_state"].eq(state)
    ].copy()
    return sub.sort_values(["classifier", "fraction", "budget"])


def _file_level_route(route: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget", file_col]
    for key, g in route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        for c in ["label_8class", "speed_condition", "load_condition", "concept_lsl"]:
            row[c] = g[c].astype(str).iloc[0]
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for state in ["rescued", "persistent_wrong", "regressed", "stable_correct"]:
            state_g = g.loc[g["transition_state"].eq(state)]
            row[f"p_{state}"] = float(len(state_g) / len(g))
            row[f"{state}_right_covered_ge3_rate"] = float(state_g["right_covered_ge3"].mean()) if len(state_g) else np.nan
            row[f"{state}_right_thin_rate"] = float(state_g["right_thin_le2"].mean()) if len(state_g) else np.nan
            row[f"{state}_mean_right_support"] = float(state_g["right_support"].mean()) if len(state_g) else np.nan
            row[f"{state}_mean_support_delta"] = float(state_g["support_delta_right_minus_left"].mean()) if len(state_g) else np.nan
        row["mean_left_support"] = float(g["left_support"].mean())
        row["mean_right_support"] = float(g["right_support"].mean())
        row["mean_support_delta"] = float(g["support_delta_right_minus_left"].mean())
        row["mean_left_density_risk"] = float(g["left_density_risk"].mean())
        row["mean_right_density_risk"] = float(g["right_density_risk"].mean())
        row["left_thin_rate"] = float(g["left_thin_le2"].mean())
        row["right_covered_ge3_rate"] = float(g["right_covered_ge3"].mean())
        row["route_mode"] = g["route_class"].mode().iloc[0] if len(g["route_class"].mode()) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def _join_dynamic_with_route(dynamic: pd.DataFrame, file_route: pd.DataFrame, file_col: str) -> pd.DataFrame:
    keys = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget", file_col]
    keep = keys + [
        "mean_left_support", "mean_right_support", "mean_support_delta",
        "mean_left_density_risk", "mean_right_density_risk",
        "left_thin_rate", "right_covered_ge3_rate", "route_mode",
        "persistent_wrong_right_covered_ge3_rate", "persistent_wrong_right_thin_rate",
        "persistent_wrong_mean_right_support", "persistent_wrong_mean_support_delta",
        "rescued_right_covered_ge3_rate", "rescued_mean_right_support", "rescued_mean_support_delta",
        "regressed_right_covered_ge3_rate", "regressed_mean_right_support", "regressed_mean_support_delta",
    ]
    keep = [c for c in keep if c in file_route.columns]
    out = dynamic.merge(file_route[keep], on=keys, how="left", validate="one_to_one")
    missing = int(out["mean_right_support"].isna().sum()) if "mean_right_support" in out.columns else len(out)
    if missing:
        bad = out.loc[out["mean_right_support"].isna(), keys].head(20).to_dict("records")
        raise ValueError(f"Missing file-level route join into dynamic classes. n={missing}, examples={bad}")
    return out


def _dynamic_class_right_support_summary(dyn_route: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "dynamic_class", "classifier", "fraction", "budget"]
    for key, g in dyn_route.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_files"] = int(len(g))
        row["mean_delta_correct"] = float(pd.to_numeric(g["mean_delta_correct"], errors="coerce").mean())
        row["mean_p_rescued"] = float(pd.to_numeric(g["p_rescued"], errors="coerce").mean())
        row["mean_p_persistent_wrong"] = float(pd.to_numeric(g["p_persistent_wrong"], errors="coerce").mean())
        row["mean_p_regressed"] = float(pd.to_numeric(g["p_regressed"], errors="coerce").mean())
        row["mean_left_support"] = float(pd.to_numeric(g["mean_left_support"], errors="coerce").mean())
        row["mean_right_support"] = float(pd.to_numeric(g["mean_right_support"], errors="coerce").mean())
        row["mean_support_delta"] = float(pd.to_numeric(g["mean_support_delta"], errors="coerce").mean())
        row["right_covered_ge3_rate"] = float(pd.to_numeric(g["right_covered_ge3_rate"], errors="coerce").mean())
        row["left_thin_rate"] = float(pd.to_numeric(g["left_thin_rate"], errors="coerce").mean())
        row["mean_right_density_risk"] = float(pd.to_numeric(g["mean_right_density_risk"], errors="coerce").mean())
        # State-specific routes if relevant.
        for prefix in ["persistent_wrong", "rescued", "regressed"]:
            col = f"{prefix}_right_covered_ge3_rate"
            if col in g.columns:
                row[f"mean_{col}"] = float(pd.to_numeric(g[col], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _residual_route_decision_summary(route_summary: pd.DataFrame, dyn_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    focus = route_summary.loc[
        route_summary["transition"].eq(FOCUS_TRANSITION)
        & route_summary["transition_state"].eq("persistent_wrong")
    ].copy()
    if len(focus):
        for key, g in focus.groupby(["classifier", "fraction", "budget"], dropna=False, sort=True):
            row = dict(zip(["classifier", "fraction", "budget"], key))
            row["n_persistent_rows"] = int(g["n_rows"].sum())
            row["right_covered_ge3_rate_weighted"] = float(np.average(g["right_covered_ge3_rate"], weights=g["n_rows"]))
            row["right_thin_rate_weighted"] = float(np.average(g["right_thin_rate"], weights=g["n_rows"]))
            row["mean_support_delta_weighted"] = float(np.average(g["mean_support_delta"], weights=g["n_rows"]))
            row["rate_left_thin_to_right_covered_weighted"] = float(np.average(g["rate_left_thin_to_right_covered"], weights=g["n_rows"]))
            row["rate_left_thin_to_right_thin_weighted"] = float(np.average(g["rate_left_thin_to_right_thin"], weights=g["n_rows"]))
            if row["right_covered_ge3_rate_weighted"] >= 0.5:
                row["residual_route_interpretation"] = "covered_residual_dominant"
                row["recommended_next_step"] = "04E feature-space covered residual gap audit"
            elif row["right_covered_ge3_rate_weighted"] >= 0.2:
                row["residual_route_interpretation"] = "mixed_coverage_and_feature_residual"
                row["recommended_next_step"] = "04E mixed residual audit with coverage caveat"
            else:
                row["residual_route_interpretation"] = "unresolved_coverage_deficit_dominant"
                row["recommended_next_step"] = "04E should be scoped as limited feature audit; keep coverage deficit as main residual"
            rows.append(row)
    return pd.DataFrame(rows)


def _make_claim_gate(
    route: pd.DataFrame,
    route_summary: pd.DataFrame,
    persistent_audit: pd.DataFrame,
    dynamic_summary: pd.DataFrame,
    decision: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    missing_right = int(route["right_support"].isna().sum()) if "right_support" in route.columns else -1
    add(
        "Left/right support join is complete",
        "PASS" if missing_right == 0 and len(route) > 0 else "FAIL",
        f"n_route_rows={len(route)}; missing_right_support={missing_right}",
        "This fixes the 04D left-support-only limitation."
    )

    focus = route_summary.loc[route_summary["transition"].eq(FOCUS_TRANSITION)].copy()
    if len(focus):
        mean_delta = float(np.average(focus["mean_support_delta"], weights=focus["n_rows"]))
        add(
            "CBI changes right-side support relative to label-uniform",
            "PASS" if mean_delta > 0 else "REVIEW",
            f"weighted mean support delta right-left={mean_delta:.4f}",
            "Support increase is a structural audit, not a performance claim."
        )

    rescued = route_summary.loc[
        route_summary["transition"].eq(FOCUS_TRANSITION)
        & route_summary["transition_state"].eq("rescued")
    ].copy()
    if len(rescued):
        repaired_rate = float(np.average(rescued["rate_left_thin_to_right_covered"], weights=rescued["n_rows"]))
        remain_thin = float(np.average(rescued["rate_left_thin_to_right_thin"], weights=rescued["n_rows"]))
        add(
            "Rescued events include explicit left-thin to right-covered support repair",
            "PASS" if repaired_rate > 0 else "PARTIAL",
            f"rescued left_thin→right_covered rate={repaired_rate:.4f}; left_thin→right_thin rate={remain_thin:.4f}",
            "A rescued file can be rescued without becoming fully covered in every repeat."
        )

    if len(persistent_audit):
        covered = float(np.average(persistent_audit["right_covered_ge3_rate"], weights=persistent_audit["n_rows"]))
        thin = float(np.average(persistent_audit["right_thin_rate"], weights=persistent_audit["n_rows"]))
        status = "PASS" if covered >= 0.2 else "REVIEW"
        add(
            "Persistent wrong right-support route is quantified before 04E",
            status,
            f"persistent right_covered_ge3 weighted rate={covered:.4f}; right_thin weighted rate={thin:.4f}",
            "If REVIEW, 04E must not overclaim feature-space residuals."
        )

    if len(decision):
        covered_mean = float(pd.to_numeric(decision["right_covered_ge3_rate_weighted"], errors="coerce").mean())
        interp_counts = decision["residual_route_interpretation"].value_counts(dropna=False).to_dict()
        status = "PASS" if covered_mean >= 0.2 else "PARTIAL"
        add(
            "04E route decision is available",
            status,
            f"mean persistent right_covered_ge3={covered_mean:.4f}; interpretations={interp_counts}",
            "This determines whether 04E should be full feature residual audit or limited residual audit."
        )

    if len(dynamic_summary):
        persist_dyn = dynamic_summary.loc[
            dynamic_summary["transition"].eq(FOCUS_TRANSITION)
            & dynamic_summary["dynamic_class"].eq("stable_persistent_wrong")
        ].copy()
        if len(persist_dyn):
            dyn_right = float(pd.to_numeric(persist_dyn["right_covered_ge3_rate"], errors="coerce").mean())
            add(
                "Dynamic persistent class has right-support summary",
                "PASS",
                f"stable_persistent_wrong mean right_covered_ge3 rate={dyn_right:.4f}",
                "This is file-probability class summary; use route decision for 04E scope."
            )

    return pd.DataFrame(rows)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, decision: pd.DataFrame) -> None:
    text = f"""# V7_04D1 MCC5 right-support residual audit

## Status

```text
V7_04D1 = RIGHT_SUPPORT_RESIDUAL_ROUTE_AUDIT_READY
```

This step fixes the 04D limitation: 04D inspected persistent wrong files mainly under left-selector support. 04D1 joins both left-selector and right-selector support for each transition row and determines whether persistent wrong after CBI is already covered or still thin.

## Claim gate

{claim_gate.to_markdown(index=False)}

## 04E route decision

{decision.to_markdown(index=False) if len(decision) else "_No residual route decision rows._"}

## Interpretation

Allowed:

```text
Persistent wrong files are now separated by left/right support route.
04E scope depends on the right-support route of persistent wrong events.
```

Forbidden:

```text
Persistent wrong files are feature-space residuals without checking right support.
CBI solved coverage for all persistent errors.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04D1_mcc5_right_support_residual_audit

## 做什么

04D 主要看的是 left support。04D1 读取 04A 的 `03_val_file_support_bank.csv` 和 `07_transition_bank_primary.csv`，同时 join：

```text
left_selector support
right_selector support
```

用来判断 persistent wrong 在 CBI 后到底是：

```text
left_thin -> right_thin
left_thin -> right_covered
left_covered -> right_covered
left_covered -> right_thin
```

## 输入

```text
dir_04a = {manifest.get("dir_04a")}
dir_04c = {manifest.get("dir_04c")}
dir_04d = {manifest.get("dir_04d")}
```

## 输出

```text
01_transition_left_right_support_bank.csv
02_state_support_route_summary.csv
03_persistent_wrong_right_support_audit.csv
04_rescued_right_support_audit.csv
05_regressed_right_support_audit.csv
06_file_level_support_route_summary.csv
07_dynamic_class_right_support_bank.csv
08_dynamic_class_right_support_summary.csv
09_residual_route_decision_summary.csv
10_residual_route_claim_gate.csv
11_key_claims.md
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04a", type=str, default=DEFAULT_04A_DIR)
    parser.add_argument("--dir_04c", type=str, default=DEFAULT_04C_DIR)
    parser.add_argument("--dir_04d", type=str, default=DEFAULT_04D_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04a = _resolve(root, args.dir_04a)
    dir_04c = _resolve(root, args.dir_04c)
    dir_04d = _resolve(root, args.dir_04d)
    out_dir = _resolve(root, args.out_dir)

    for d, name in [(dir_04a, "04A"), (dir_04c, "04C"), (dir_04d, "04D")]:
        if not d.exists():
            raise FileNotFoundError(f"{name} output dir not found: {d}")
        if "kcte_rra_v7" not in str(d).lower():
            raise ValueError(f"{name} must be current V7 output, got: {d}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    support_path = dir_04a / "03_val_file_support_bank.csv"
    transition_path = dir_04a / "07_transition_bank_primary.csv"
    dynamic_path = dir_04c / "06_dynamic_file_classes.csv"

    tb_raw = _read_csv(transition_path, "04A transition bank")
    file_col = _detect_file_col(tb_raw)
    support = _normalize_support(_read_csv(support_path, "04A val support bank"), file_col=file_col)
    tb = _normalize_transition_bank(tb_raw, file_col=file_col)
    dynamic = _normalize_dynamic(_read_csv(dynamic_path, "04C dynamic file classes"), file_col=file_col)

    route = _join_left_right_support(tb, support, file_col=file_col)
    route_summary = _state_support_route_summary(route)

    persistent = _specific_state_audit(route_summary, "persistent_wrong")
    rescued = _specific_state_audit(route_summary, "rescued")
    regressed = _specific_state_audit(route_summary, "regressed")

    file_route = _file_level_route(route, file_col=file_col)
    dyn_route = _join_dynamic_with_route(dynamic, file_route, file_col=file_col)
    dyn_summary = _dynamic_class_right_support_summary(dyn_route)
    decision = _residual_route_decision_summary(route_summary, dyn_summary)
    claim_gate = _make_claim_gate(route, route_summary, persistent, dyn_summary, decision)

    paths: Dict[str, Path] = {
        "transition_left_right_support_bank": out_dir / "01_transition_left_right_support_bank.csv",
        "state_support_route_summary": out_dir / "02_state_support_route_summary.csv",
        "persistent_wrong_right_support_audit": out_dir / "03_persistent_wrong_right_support_audit.csv",
        "rescued_right_support_audit": out_dir / "04_rescued_right_support_audit.csv",
        "regressed_right_support_audit": out_dir / "05_regressed_right_support_audit.csv",
        "file_level_support_route_summary": out_dir / "06_file_level_support_route_summary.csv",
        "dynamic_class_right_support_bank": out_dir / "07_dynamic_class_right_support_bank.csv",
        "dynamic_class_right_support_summary": out_dir / "08_dynamic_class_right_support_summary.csv",
        "residual_route_decision_summary": out_dir / "09_residual_route_decision_summary.csv",
        "residual_route_claim_gate": out_dir / "10_residual_route_claim_gate.csv",
        "key_claims": out_dir / "11_key_claims.md",
    }

    route.to_csv(paths["transition_left_right_support_bank"], index=False, encoding="utf-8-sig")
    route_summary.to_csv(paths["state_support_route_summary"], index=False, encoding="utf-8-sig")
    persistent.to_csv(paths["persistent_wrong_right_support_audit"], index=False, encoding="utf-8-sig")
    rescued.to_csv(paths["rescued_right_support_audit"], index=False, encoding="utf-8-sig")
    regressed.to_csv(paths["regressed_right_support_audit"], index=False, encoding="utf-8-sig")
    file_route.to_csv(paths["file_level_support_route_summary"], index=False, encoding="utf-8-sig")
    dyn_route.to_csv(paths["dynamic_class_right_support_bank"], index=False, encoding="utf-8-sig")
    dyn_summary.to_csv(paths["dynamic_class_right_support_summary"], index=False, encoding="utf-8-sig")
    decision.to_csv(paths["residual_route_decision_summary"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["residual_route_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["key_claims"], claim_gate, decision)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04D1_mcc5_right_support_residual_audit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "dir_04a": dir_04a,
        "dir_04c": dir_04c,
        "dir_04d": dir_04d,
        "support_path": support_path,
        "support_sha256": _sha256_file(support_path),
        "transition_path": transition_path,
        "transition_sha256": _sha256_file(transition_path),
        "dynamic_path": dynamic_path,
        "dynamic_sha256": _sha256_file(dynamic_path),
        "out_dir": out_dir,
        "file_col": file_col,
        "n_route_rows": int(len(route)),
        "n_route_summary_rows": int(len(route_summary)),
        "n_persistent_rows": int(len(persistent)),
        "n_dynamic_route_rows": int(len(dyn_route)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "input_policy": "Reads only current V7_04A/04C/04D MCC5 outputs; no V5/V6 result outputs.",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "12_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04D1 MCC5 right-support residual audit completed.")
    print(f"out_dir={out_dir}")
    print(f"file_col={file_col}")
    print(f"n_route_rows={len(route)}")
    print(f"n_route_summary_rows={len(route_summary)}")
    print(f"n_dynamic_route_rows={len(dyn_route)}")
    print(f"claim_gate={paths['residual_route_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
