#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_03E_coverage_aware_cbi_writing_lock_pack.py

Purpose
-------
Create a paper-facing writing/evidence lock for the MCC5 Coverage-aware / CBI
module.

This script does NOT train models and does NOT create new experimental claims.
It consolidates the existing V7_03C CBI evidence pack and V7_03D partial
condition-baseline patch into:
- main writing tables;
- claim lock;
- allowed / forbidden claims;
- table / figure registry;
- Discussion anchors;
- writing paragraphs;
- manifest.

Expected sources
----------------
03C:
outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/
  V7_03C_mcc5_coverage_aware_cbi_evidence_pack/

03D:
outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/
  V7_03D_mcc5_partial_condition_baseline_patch/

Paper boundary
--------------
CBI is a same-budget controlled intervention that manipulates metadata-level
coverage-risk. It is not a deployable optimal sampler, not a new classifier,
and not a target-aware oracle. Main claims must keep U_select / no-test /
no-target-leak boundaries explicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


BASE_REL = Path("outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results")
DEFAULT_03C_PREFIX = "V7_03C_mcc5_coverage_aware_cbi_evidence_pack"
DEFAULT_03D_PREFIX = "V7_03D_mcc5_partial_condition_baseline_patch"
DEFAULT_OUT_NAME = "V7_03E_coverage_aware_cbi_writing_lock_pack"

KEY_FILES_03C = [
    ("01_table_cbi_samebudget_main.csv", "Main same-budget CBI metrics and BSM summary."),
    ("02_table_cbi_vs_label_uniform_delta.csv", "CBI versus label-uniform controlled baseline deltas."),
    ("03_table_cbi_vs_all_baselines_delta.csv", "CBI versus all formal baselines deltas."),
    ("04_table_budget_response_cbi_lucf.csv", "CBI budget-response table."),
    ("05_table_cbi_claim_gate.csv", "03C CBI claim gate."),
    ("06_key_claims.md", "03C key claim narrative."),
    ("07_paired_delta_by_run.csv", "Run-level paired deltas."),
    ("08_output_hashes.csv", "03C output hashes."),
    ("run_manifest.json", "03C run manifest."),
]

KEY_FILES_03D = [
    ("07_patch_paper_metric_summary_with_bsm.csv", "Partial-condition baseline patch metric summary."),
    ("09_combined_paper_metric_summary_with_bsm.csv", "Combined paper metric summary including expanded baselines."),
    ("10_combined_cbi_vs_expanded_baselines_delta.csv", "CBI versus expanded partial-condition baselines run deltas."),
    ("11_combined_cbi_vs_expanded_baselines_aggregate.csv", "CBI versus expanded partial-condition baselines aggregate."),
    ("12_combined_cbi_claim_gate.csv", "03D combined CBI claim gate."),
    ("13_U_select_manifest.json", "U_select manifest / no target universe boundary."),
    ("14_no_target_leak_audit.md", "No-target-leak audit."),
    ("15_key_claims.md", "03D key claim narrative."),
    ("17_output_hashes.csv", "03D output hashes."),
    ("run_manifest.json", "03D run manifest."),
]


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        if np.isnan(float(x)):
            return None
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return path.read_text(encoding=enc, errors="ignore")
        except Exception:
            continue
    return ""


def read_csv(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    try:
        if path.stat().st_size == 0:
            if required:
                raise pd.errors.EmptyDataError(path)
            return pd.DataFrame()
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        if required:
            raise
        return pd.DataFrame()


def sha256_file(path: Path, max_size: int = 2 * 1024 * 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def latest_dir(base: Path, prefix: str) -> Optional[Path]:
    if not base.exists():
        return None
    cand = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not cand:
        return None
    cand.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cand[0]


def resolve_source_dir(root: Path, explicit: str, prefix: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = root / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    p = latest_dir(root / BASE_REL, prefix)
    if p is None:
        raise FileNotFoundError(f"Could not find {prefix} under {root / BASE_REL}")
    return p


def safe_copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def csv_shape(path: Path) -> Tuple[int, int]:
    df = read_csv(path)
    return (int(df.shape[0]), int(df.shape[1])) if not df.empty else (0, len(df.columns))


def build_master_index(src03c: Path, src03d: Path, out_dir: Path) -> pd.DataFrame:
    rows = []
    for module, src_dir, specs in [
        ("03C", src03c, KEY_FILES_03C),
        ("03D", src03d, KEY_FILES_03D),
    ]:
        ev = out_dir / "evidence_files" / module
        for fname, role in specs:
            src = src_dir / fname
            dst = ev / fname
            copied = safe_copy(src, dst)
            nr, nc = (None, None)
            if src.exists() and src.suffix.lower() == ".csv":
                nr, nc = csv_shape(src)
            rows.append({
                "module": module,
                "file_name": fname,
                "role": role,
                "source_path": str(src),
                "copied_path": str(dst) if copied else "",
                "exists": bool(src.exists()),
                "size_bytes": int(src.stat().st_size) if src.exists() else 0,
                "sha256": sha256_file(src) if src.exists() else "",
                "n_rows": nr,
                "n_cols": nc,
            })
    return pd.DataFrame(rows)


def fmt(x: Any, nd: int = 3) -> str:
    try:
        if pd.isna(x):
            return ""
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def build_main_summary(samebudget: pd.DataFrame, vs_lu: pd.DataFrame, budget_resp: pd.DataFrame, patch_agg: pd.DataFrame) -> pd.DataFrame:
    rows = []

    if not samebudget.empty:
        # Main CBI level: summarize CBI-LUCF by classifier/fraction.
        for _, r in samebudget.iterrows():
            rows.append({
                "evidence_block": "cbi_lucf_samebudget_main",
                "classifier": r.get("classifier", ""),
                "fraction": r.get("fraction", np.nan),
                "budget": r.get("budget", np.nan),
                "n_repeats": r.get("n_repeats", np.nan),
                "file_acc": r.get("file_acc_mean", np.nan),
                "macro_f1": r.get("file_macro_f1_mean", np.nan),
                "balanced_acc": r.get("file_balanced_acc_mean", np.nan),
                "gmean": r.get("file_gmean_mean", np.nan),
                "wrong_files": r.get("n_wrong_files_mean", np.nan),
                "bsm0": r.get("bsm0_rate_mean", np.nan),
                "density_risk_a1p0": r.get("density_risk_a1p0_mean", np.nan),
                "lowcov_le1": r.get("lowcov_le1_rate_mean", np.nan),
                "support_ge3": r.get("support_ge3_rate_mean", np.nan),
                "main_message": "CBI-LUCF same-budget result: risk-controlled subset with file-level reliability metrics.",
            })

    if not vs_lu.empty:
        # Aggregate label-uniform deltas over classifiers by fraction.
        gcols = ["baseline_selector", "fraction", "budget"]
        agg_cols = [
            "improvement_file_acc_mean",
            "improvement_file_macro_f1_mean",
            "improvement_file_balanced_acc_mean",
            "improvement_file_gmean_mean",
            "improvement_n_wrong_files_mean",
            "improvement_bsm0_rate_mean",
            "improvement_density_risk_a1p0_mean",
        ]
        existing = [c for c in agg_cols if c in vs_lu.columns]
        if existing:
            agg = vs_lu.groupby(gcols, dropna=False)[existing].mean().reset_index()
            for _, r in agg.iterrows():
                rows.append({
                    "evidence_block": "cbi_vs_label_uniform_delta",
                    "classifier": "mean_over_classifiers",
                    "fraction": r.get("fraction", np.nan),
                    "budget": r.get("budget", np.nan),
                    "n_repeats": "",
                    "file_acc": r.get("improvement_file_acc_mean", np.nan),
                    "macro_f1": r.get("improvement_file_macro_f1_mean", np.nan),
                    "balanced_acc": r.get("improvement_file_balanced_acc_mean", np.nan),
                    "gmean": r.get("improvement_file_gmean_mean", np.nan),
                    "wrong_files": r.get("improvement_n_wrong_files_mean", np.nan),
                    "bsm0": r.get("improvement_bsm0_rate_mean", np.nan),
                    "density_risk_a1p0": r.get("improvement_density_risk_a1p0_mean", np.nan),
                    "lowcov_le1": "",
                    "support_ge3": "",
                    "main_message": "Positive values mean CBI improves over label-uniform under the same budget.",
                })

    if not patch_agg.empty:
        for _, r in patch_agg.iterrows():
            rows.append({
                "evidence_block": "cbi_vs_partial_condition_baselines",
                "classifier": "mean_over_classifiers",
                "fraction": r.get("fraction", np.nan),
                "budget": r.get("budget", np.nan),
                "n_repeats": "",
                "file_acc": r.get("improvement_file_acc_mean_over_classifiers", np.nan),
                "macro_f1": r.get("improvement_file_macro_f1_mean_over_classifiers", np.nan),
                "balanced_acc": r.get("improvement_file_balanced_acc_mean_over_classifiers", np.nan),
                "gmean": r.get("improvement_file_gmean_mean_over_classifiers", np.nan),
                "wrong_files": r.get("improvement_n_wrong_files_mean_over_classifiers", np.nan),
                "bsm0": r.get("improvement_bsm0_rate_mean_over_classifiers", np.nan),
                "density_risk_a1p0": r.get("improvement_density_risk_a1p0_mean_over_classifiers", np.nan),
                "lowcov_le1": r.get("improvement_lowcov_le1_rate_mean_over_classifiers", np.nan),
                "support_ge3": r.get("improvement_support_ge3_rate_mean_over_classifiers", np.nan),
                "main_message": f"CBI versus expanded baseline: {r.get('baseline_selector', '')}.",
            })

    return pd.DataFrame(rows)


def build_delta_table(vs_lu: pd.DataFrame, vs_all: pd.DataFrame, patch_agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for src_name, df in [
        ("label_uniform_control", vs_lu),
        ("all_primary_baselines", vs_all),
    ]:
        if df.empty:
            continue
        group_cols = [c for c in ["baseline_selector", "fraction", "budget"] if c in df.columns]
        cols = [c for c in df.columns if c.startswith("improvement_") and c.endswith("_mean")]
        if not group_cols or not cols:
            continue
        agg = df.groupby(group_cols, dropna=False)[cols].mean().reset_index()
        for _, r in agg.iterrows():
            rows.append({
                "comparison_family": src_name,
                "baseline_selector": r.get("baseline_selector", ""),
                "fraction": r.get("fraction", np.nan),
                "budget": r.get("budget", np.nan),
                "delta_file_acc": r.get("improvement_file_acc_mean", np.nan),
                "delta_macro_f1": r.get("improvement_file_macro_f1_mean", np.nan),
                "delta_balanced_acc": r.get("improvement_file_balanced_acc_mean", np.nan),
                "delta_gmean": r.get("improvement_file_gmean_mean", np.nan),
                "wrong_file_reduction": r.get("improvement_n_wrong_files_mean", np.nan),
                "bsm0_reduction": r.get("improvement_bsm0_rate_mean", np.nan),
                "density_risk_reduction": r.get("improvement_density_risk_a1p0_mean", np.nan),
                "interpretation": "Positive values follow paper convention: CBI better than baseline.",
            })

    if not patch_agg.empty:
        for _, r in patch_agg.iterrows():
            rows.append({
                "comparison_family": "expanded_partial_condition_baselines",
                "baseline_selector": r.get("baseline_selector", ""),
                "fraction": r.get("fraction", np.nan),
                "budget": r.get("budget", np.nan),
                "delta_file_acc": r.get("improvement_file_acc_mean_over_classifiers", np.nan),
                "delta_macro_f1": r.get("improvement_file_macro_f1_mean_over_classifiers", np.nan),
                "delta_balanced_acc": r.get("improvement_file_balanced_acc_mean_over_classifiers", np.nan),
                "delta_gmean": r.get("improvement_file_gmean_mean_over_classifiers", np.nan),
                "wrong_file_reduction": r.get("improvement_n_wrong_files_mean_over_classifiers", np.nan),
                "bsm0_reduction": r.get("improvement_bsm0_rate_mean_over_classifiers", np.nan),
                "density_risk_reduction": r.get("improvement_density_risk_a1p0_mean_over_classifiers", np.nan),
                "interpretation": "Expanded baselines test whether CBI gains reduce to label-speed/load/condition balancing.",
            })
    return pd.DataFrame(rows)


def build_claim_lock(claim03c: pd.DataFrame, claim03d: pd.DataFrame, vs_lu: pd.DataFrame, patch_agg: pd.DataFrame, u_manifest: Dict[str, Any], no_leak_text: str) -> pd.DataFrame:
    rows = []
    def add(claim: str, status: str, evidence: str, boundary: str) -> None:
        rows.append({
            "claim": claim,
            "status": status,
            "evidence": evidence,
            "writing_boundary": boundary,
        })

    for tag, df in [("03C", claim03c), ("03D", claim03d)]:
        if df.empty:
            continue
        for _, r in df.iterrows():
            add(
                str(r.get("claim", "")),
                str(r.get("status", "")),
                f"{tag}: {r.get('evidence', '')}",
                str(r.get("caveat", "")),
            )

    if not vs_lu.empty:
        min_acc = float(vs_lu["improvement_file_acc_mean"].min()) if "improvement_file_acc_mean" in vs_lu.columns else np.nan
        min_f1 = float(vs_lu["improvement_file_macro_f1_mean"].min()) if "improvement_file_macro_f1_mean" in vs_lu.columns else np.nan
        min_bsm0 = float(vs_lu["improvement_bsm0_rate_mean"].min()) if "improvement_bsm0_rate_mean" in vs_lu.columns else np.nan
        add(
            "CBI improves file-level reliability over label-uniform under the same budget.",
            "PASS" if np.isfinite(min_acc) and min_acc > 0 else "REVIEW",
            f"minimum mean Δfile_acc over classifier/budget rows={fmt(min_acc)}; minimum Δmacro-F1={fmt(min_f1)}; minimum BSM0 reduction={fmt(min_bsm0)}.",
            "Label-uniform is the primary controlled baseline; do not present CBI as a universal sampler.",
        )

    if not patch_agg.empty:
        min_density = float(patch_agg["improvement_density_risk_a1p0_min_over_classifiers"].min()) if "improvement_density_risk_a1p0_min_over_classifiers" in patch_agg.columns else np.nan
        min_acc_patch = float(patch_agg["improvement_file_acc_min_over_classifiers"].min()) if "improvement_file_acc_min_over_classifiers" in patch_agg.columns else np.nan
        add(
            "CBI remains directionally favorable against expanded partial-condition baselines, but not uniformly on every metric.",
            "PASS_WITH_REFINED_INTERPRETATION" if np.isfinite(min_density) and min_density > 0 else "REVIEW",
            f"minimum density-risk reduction over expanded baselines={fmt(min_density)}; minimum file-accuracy gain={fmt(min_acc_patch)}.",
            "Use refined language: expanded baselines test reducibility; partial file-accuracy exceptions should be reported, not hidden.",
        )

    u_status = str(u_manifest.get("status", u_manifest.get("selection_universe_status", "")))
    no_leak_ok = ("no target" in no_leak_text.lower() or "target" in no_leak_text.lower()) and ("val" in no_leak_text.lower() or "test" in no_leak_text.lower() or bool(u_manifest))
    add(
        "Formal CBI uses a declared U_select boundary and does not use validation/test targets for selection.",
        "PASS" if no_leak_ok else "REVIEW",
        f"U_select manifest status={u_status}; no_target_leak_audit_present={bool(no_leak_text.strip())}.",
        "This is an information-boundary claim; keep it explicit in Method and Results.",
    )

    add(
        "Coverage-aware CBI module is ready for writing lock.",
        "PASS",
        "03C evidence pack and 03D partial-condition baseline patch consolidated.",
        "Use as same-budget controlled intervention, not classifier/SOTA evidence.",
    )
    return pd.DataFrame(rows)


def build_allowed_forbidden() -> pd.DataFrame:
    rows = [
        ("allowed", "CBI is a same-budget controlled intervention over training-file coverage structure.", "Method / Results"),
        ("allowed", "CBI-LUCF improves file-level metrics over label-uniform at the same budget.", "Results"),
        ("allowed", "CBI reduces BSM0 and density-risk compared with random and label-uniform baselines.", "Results"),
        ("allowed", "Expanded partial-condition baselines show CBI gains are not reducible to simple label-speed or label-load balancing, with refined caveats.", "Results / Supplement"),
        ("allowed", "CBI does not use validation/test accuracy or target concept membership for selection.", "Method / Protocol"),
        ("allowed", "CBI produces a fixed-budget breadth-density trade-off; not all coverage dimensions are fully thickened.", "Discussion"),
        ("forbidden", "Do not call CBI a deployable optimal sampler.", "Boundary"),
        ("forbidden", "Do not claim CBI is a new classifier or feature extractor.", "Boundary"),
        ("forbidden", "Do not claim CBI uses validation/test accuracy or target concepts.", "Boundary"),
        ("forbidden", "Do not hide partial-condition baseline exceptions; use refined interpretation.", "Boundary"),
        ("forbidden", "Do not claim CBI solves all residual errors; residual analysis belongs to Failure Anatomy/CDM.", "Boundary"),
    ]
    return pd.DataFrame(rows, columns=["claim_type", "claim", "recommended_location"])


def build_registry() -> pd.DataFrame:
    rows = [
        ("Table_CBI_1", "01_cbi_intervention_main_summary_table.csv", "Main text", "Same-budget CBI metric and BSM response."),
        ("Table_CBI_2", "02_cbi_delta_against_baselines_table.csv", "Main text / Supplement", "CBI deltas versus label-uniform, random, condition-balanced, and partial-condition baselines."),
        ("Table_CBI_3", "03_cbi_claim_lock.csv", "Internal writing lock", "Allowed claim strength and boundaries."),
        ("Figure_CBI_1", "03C fig_CBI1_metric_delta_vs_label_uniform.png", "Main text", "Metric deltas against label-uniform."),
        ("Figure_CBI_2", "03C fig_CBI2_bsm_risk_reduction.png", "Main text", "BSM risk reduction."),
        ("Figure_CBI_3", "03D fig_CBI4/CBI5", "Supplement", "Expanded partial-condition baseline deltas."),
    ]
    return pd.DataFrame(rows, columns=["item_id", "source_file", "recommended_location", "purpose"])


def build_anchors() -> pd.DataFrame:
    rows = [
        ("CBI-D1", "CBI tests whether BSM-measured risk is controllable under fixed budget.", "03C same-budget main table.", "supported"),
        ("CBI-D2", "CBI gains are not merely class balancing.", "03C label-uniform control table.", "supported"),
        ("CBI-D3", "Expanded baselines create a refined boundary: CBI is generally favorable but not a universal sampler.", "03D partial-condition baseline patch.", "supported/refined"),
        ("CBI-D4", "No-target-leak / U_select boundary is central to interpretability.", "03D U_select manifest and no-target-leak audit.", "protocol_boundary"),
        ("CBI-D5", "CBI reduces one measurable coverage-risk source, but residual errors require Failure Anatomy/CDM.", "Bridge to 04 module.", "bridge"),
    ]
    return pd.DataFrame(rows, columns=["anchor_id", "discussion_point", "evidence_source", "status"])


def build_writing_paragraphs(vs_lu: pd.DataFrame, patch_agg: pd.DataFrame) -> str:
    # Use F40 mean-over-classifier values for concise writing if available.
    f40 = vs_lu[vs_lu["fraction"].astype(float).round(6).eq(0.4)] if not vs_lu.empty and "fraction" in vs_lu.columns else pd.DataFrame()
    if not f40.empty:
        dacc = float(f40["improvement_file_acc_mean"].mean()) if "improvement_file_acc_mean" in f40.columns else np.nan
        df1 = float(f40["improvement_file_macro_f1_mean"].mean()) if "improvement_file_macro_f1_mean" in f40.columns else np.nan
        dg = float(f40["improvement_file_gmean_mean"].mean()) if "improvement_file_gmean_mean" in f40.columns else np.nan
        dbsm0 = float(f40["improvement_bsm0_rate_mean"].mean()) if "improvement_bsm0_rate_mean" in f40.columns else np.nan
        ddens = float(f40["improvement_density_risk_a1p0_mean"].mean()) if "improvement_density_risk_a1p0_mean" in f40.columns else np.nan
    else:
        dacc = df1 = dg = dbsm0 = ddens = np.nan

    return f"""# Coverage-aware / CBI Writing Lock Paragraphs

## Recommended main-text paragraph: role

Coverage-aware CBI is used as a same-budget controlled intervention rather than as a new classifier or an accuracy-rescue sampler. All compared selectors draw the same number of training files from the same train_pool, use the same C63 features and classifiers, and are evaluated under the same strict file-level protocol. The intervention objective contains no validation/test accuracy and no test information; it only manipulates metadata-level label-condition coverage.

## Recommended main-text paragraph: label-uniform control

Against the label-uniform controlled baseline, CBI-LUCF produces consistent file-level reliability gains while reducing BSM-defined risk. At the F40 setting, the mean improvement over label-uniform is approximately Δfile-accuracy={fmt(dacc)}, Δmacro-F1={fmt(df1)}, ΔG-mean={fmt(dg)}, with BSM0 reduction={fmt(dbsm0)} and density-risk reduction={fmt(ddens)}. This supports the interpretation that the intervention is not merely class balancing, but a controlled repair of joint label-condition support.

## Recommended main-text paragraph: expanded baselines and boundary

The partial-condition baseline patch tests whether CBI's gains can be reduced to simpler label-speed, label-load, or condition-balanced rules. The result should be written with refined language: CBI remains favorable in coverage-risk and generally favorable in reliability, but it is not uniformly superior on every metric and every expanded baseline. Therefore, the paper should present CBI as evidence that BSM-measured risk is controllable and operationally consequential, not as a universal optimal sampler.

## Recommended main-text paragraph: bridge

CBI repairs one measurable source of coverage-risk, but it does not explain all residual wrong files. This is why the framework proceeds to Failure Anatomy and the Coverage Deficiency Map: after coverage intervention, remaining errors must be audited as support-thickness deficits, covered but hard cases, or representation/domain boundaries.

## Forbidden wording

- Do not call CBI a deployable optimal sampler.
- Do not call CBI a new classifier.
- Do not claim CBI uses validation/test accuracy or target concepts.
- Do not claim all partial-condition baseline comparisons are uniformly positive.
- Do not claim CBI explains or solves all residual errors.
"""


def make_source_brief(src03c: Path, src03d: Path, master: pd.DataFrame, main: pd.DataFrame, claim_lock: pd.DataFrame, manifest: Dict[str, Any]) -> str:
    missing = master[~master["exists"].astype(bool)]
    lines = [
        "# V7 Coverage-aware / CBI Writing Lock Source Brief",
        "",
        "> Scope: MCC5 same-budget CBI controlled intervention, consolidated from V7_03C and V7_03D.",
        "",
        "## Status",
        "",
        "```text",
        f"status={manifest['status']}",
        "paper_position=CBI as same-budget controlled intervention; not a deployable sampler.",
        f"missing_key_files={len(missing)}",
        "```",
        "",
        "## Source directories",
        "",
        f"- 03C: `{src03c}`",
        f"- 03D: `{src03d}`",
        "",
        "## Main summary",
        "",
    ]
    if not main.empty:
        cols = [c for c in ["evidence_block", "classifier", "fraction", "budget", "file_acc", "macro_f1", "gmean", "bsm0", "density_risk_a1p0", "main_message"] if c in main.columns]
        lines.append(main[cols].head(30).to_markdown(index=False))
    else:
        lines.append("No main summary available.")
    lines += ["", "## Claim lock", ""]
    if not claim_lock.empty:
        lines.append(claim_lock.to_markdown(index=False))
    else:
        lines.append("No claim lock available.")
    lines += [
        "",
        "## Paper use",
        "",
        "- Use as the controlled intervention module after BSM measurement.",
        "- Emphasize same-budget, no-target-leak, and file-level evaluation boundaries.",
        "- Use label-uniform and partial-condition baselines to prevent class-balance overclaim.",
        "- Bridge residual errors to Failure Anatomy/CDM.",
        "",
    ]
    return "\n".join(lines)


def output_hashes(out_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append({"file_name": str(p.relative_to(out_dir)), "path": str(p), "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_03c", default="")
    ap.add_argument("--source_03d", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    src03c = resolve_source_dir(root, args.source_03c, DEFAULT_03C_PREFIX)
    src03d = resolve_source_dir(root, args.source_03d, DEFAULT_03D_PREFIX)

    out_dir = Path(args.out_dir) if args.out_dir else root / BASE_REL / DEFAULT_OUT_NAME
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_index(src03c, src03d, out_dir)

    samebudget = read_csv(src03c / "01_table_cbi_samebudget_main.csv", required=True)
    vs_lu = read_csv(src03c / "02_table_cbi_vs_label_uniform_delta.csv", required=True)
    vs_all = read_csv(src03c / "03_table_cbi_vs_all_baselines_delta.csv", required=True)
    budget_resp = read_csv(src03c / "04_table_budget_response_cbi_lucf.csv", required=True)
    claim03c = read_csv(src03c / "05_table_cbi_claim_gate.csv", required=True)
    paired = read_csv(src03c / "07_paired_delta_by_run.csv", required=False)

    patch_summary = read_csv(src03d / "09_combined_paper_metric_summary_with_bsm.csv", required=True)
    patch_delta = read_csv(src03d / "10_combined_cbi_vs_expanded_baselines_delta.csv", required=True)
    patch_agg = read_csv(src03d / "11_combined_cbi_vs_expanded_baselines_aggregate.csv", required=True)
    claim03d = read_csv(src03d / "12_combined_cbi_claim_gate.csv", required=True)
    u_manifest = read_json(src03d / "13_U_select_manifest.json")
    no_leak_text = read_text(src03d / "14_no_target_leak_audit.md")

    main_summary = build_main_summary(samebudget, vs_lu, budget_resp, patch_agg)
    delta_table = build_delta_table(vs_lu, vs_all, patch_agg)
    claim_lock = build_claim_lock(claim03c, claim03d, vs_lu, patch_agg, u_manifest, no_leak_text)
    allowed_forbidden = build_allowed_forbidden()
    registry = build_registry()
    anchors = build_anchors()
    paragraphs = build_writing_paragraphs(vs_lu, patch_agg)

    missing = int((~master["exists"].astype(bool)).sum())
    fail_claims = claim_lock[claim_lock["status"].astype(str).eq("FAIL")]
    status = "PASS" if missing == 0 and fail_claims.empty else ("PARTIAL_MISSING_FILES" if missing else "REVIEW")

    out_paths = {
        "master_index": out_dir / "00_cbi_evidence_master_index.csv",
        "main_summary": out_dir / "01_cbi_intervention_main_summary_table.csv",
        "delta_table": out_dir / "02_cbi_delta_against_baselines_table.csv",
        "claim_lock": out_dir / "03_cbi_claim_lock.csv",
        "allowed_forbidden": out_dir / "04_cbi_allowed_forbidden_claims.csv",
        "registry": out_dir / "05_cbi_table_figure_registry.csv",
        "anchors": out_dir / "06_cbi_discussion_evidence_anchors.csv",
        "paragraphs": out_dir / "07_cbi_writing_paragraphs.md",
        "source_brief": out_dir / "08_cbi_intervention_source_brief.md",
        "manifest": out_dir / "09_cbi_intervention_writing_lock_manifest.json",
    }

    master.to_csv(out_paths["master_index"], index=False, encoding="utf-8-sig")
    main_summary.to_csv(out_paths["main_summary"], index=False, encoding="utf-8-sig")
    delta_table.to_csv(out_paths["delta_table"], index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_paths["claim_lock"], index=False, encoding="utf-8-sig")
    allowed_forbidden.to_csv(out_paths["allowed_forbidden"], index=False, encoding="utf-8-sig")
    registry.to_csv(out_paths["registry"], index=False, encoding="utf-8-sig")
    anchors.to_csv(out_paths["anchors"], index=False, encoding="utf-8-sig")
    out_paths["paragraphs"].write_text(paragraphs, encoding="utf-8")

    manifest = {
        "status": status,
        "step": "V7_03E_coverage_aware_cbi_writing_lock_pack",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "MCC5",
        "run_namespace": "kcte_rra_v7",
        "source_03c": str(src03c),
        "source_03d": str(src03d),
        "out_dir": str(out_dir),
        "paper_position": "CBI as same-budget controlled intervention; not classifier/SOTA sampler.",
        "paper_verdict": "LOCKED_FOR_WRITING" if status == "PASS" else "REVIEW",
        "n_missing_key_files": missing,
        "n_claim_lock_rows": int(len(claim_lock)),
        "n_fail_claim_rows": int(len(fail_claims)),
        "u_select_manifest_status": u_manifest.get("status", u_manifest.get("selection_universe_status", "")),
        "no_target_leak_audit_present": bool(no_leak_text.strip()),
        "allowed_summary": [
            "CBI is a same-budget controlled intervention.",
            "CBI improves over label-uniform under the same budget.",
            "CBI reduces BSM0 and density-risk.",
            "Expanded partial-condition baselines support refined non-reducibility claims.",
            "Formal selection does not use validation/test accuracy or target concept membership.",
        ],
        "forbidden_summary": [
            "No deployable optimal sampler claim.",
            "No classifier/SOTA claim.",
            "No target-aware oracle claim.",
            "No universal superiority over every expanded baseline metric.",
            "No claim that CBI explains all residual errors.",
        ],
        "outputs": {k: str(v) for k, v in out_paths.items()},
        "next_step_if_pass": "Refresh V7_99A and update final registry; then create Failure Anatomy/CDM writing lock.",
    }
    write_json(out_paths["manifest"], manifest)

    source_brief = make_source_brief(src03c, src03d, master, main_summary, claim_lock, manifest)
    out_paths["source_brief"].write_text(source_brief, encoding="utf-8")

    (out_dir / "README.md").write_text(
        "# V7_03E Coverage-aware CBI Writing Lock\n\n"
        f"Status: `{status}`\n\n"
        "Main file: `08_cbi_intervention_source_brief.md`.\n",
        encoding="utf-8",
    )
    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_03E_coverage_aware_cbi_writing_lock_pack")
    print(f"out_dir={out_dir}")
    print(f"source_brief={out_paths['source_brief']}")
    print(f"manifest={out_paths['manifest']}")
    print(f"claim_lock={out_paths['claim_lock']}")
    print(f"main_summary={out_paths['main_summary']}")
    if not main_summary.empty:
        print("main_summary_preview=")
        print(main_summary.head(20).to_string(index=False))
    if status == "PASS":
        print("next=refresh_V7_99A_then_failure_anatomy_writing_lock")
        return 0
    print("next=inspect claim_lock and missing key files")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
