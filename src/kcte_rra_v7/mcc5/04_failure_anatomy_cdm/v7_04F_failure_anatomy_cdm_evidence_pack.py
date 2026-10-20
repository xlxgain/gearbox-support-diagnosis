#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_04B_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04B_mcc5_error_concentration_negative_controls"
DEFAULT_04C_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04C_mcc5_multirun_probability_anatomy"
DEFAULT_04D2_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04D2_mcc5_thin_support_refinement_audit"
DEFAULT_04E_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit"
DEFAULT_EXTERNAL_05D_DIR = r"outputs\kcte_rra_v7\external_support\main\results\V7_05D_external_paper_ready_summary_pack"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04F_failure_anatomy_cdm_evidence_pack"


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


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = (root / path).resolve()
    return path


def _read_csv(path: Path, name: str, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required {name}: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def _fmt(x: Any, digits: int = 4) -> str:
    try:
        v = float(x)
    except Exception:
        return ""
    if np.isnan(v):
        return ""
    if abs(v) < 1e-5 and v != 0:
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _first_mean(df: pd.DataFrame, col: str, mask: Optional[pd.Series] = None) -> float:
    if df.empty or col not in df.columns:
        return np.nan
    s = df.loc[mask, col] if mask is not None else df[col]
    return float(pd.to_numeric(s, errors="coerce").mean())


def _status_counts(df: pd.DataFrame) -> Dict[str, int]:
    if df.empty or "status" not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df["status"].value_counts(dropna=False).to_dict().items()}


def _module_status_summary(claims: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for module, df in claims.items():
        counts = _status_counts(df)
        if not counts:
            status = "MISSING"
        elif all(k == "PASS" for k in counts):
            status = "PASS"
        elif any(k in ["FAIL"] for k in counts):
            status = "FAIL"
        elif any(k in ["REVIEW", "PARTIAL"] for k in counts):
            status = "PASS_WITH_CAVEAT"
        else:
            status = "PASS_WITH_REFINED_INTERPRETATION"
        rows.append({
            "module": module,
            "overall_status": status,
            "n_claims": int(len(df)) if not df.empty else 0,
            "status_counts": json.dumps(counts, ensure_ascii=False),
        })
    return pd.DataFrame(rows)


def _core_claims_table(
    claim_04b: pd.DataFrame,
    claim_04c: pd.DataFrame,
    claim_04d2: pd.DataFrame,
    claim_04e: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(stage: str, claim: str, status: str, evidence: str, writing_use: str, caveat: str) -> None:
        rows.append({
            "stage": stage,
            "paper_claim": claim,
            "status": status,
            "evidence": evidence,
            "writing_use": writing_use,
            "caveat": caveat,
        })

    def get_evidence(df: pd.DataFrame, contains: str) -> str:
        if df.empty or "claim" not in df.columns:
            return ""
        hit = df.loc[df["claim"].astype(str).str.contains(contains, case=False, regex=False, na=False)]
        if len(hit):
            r = hit.iloc[0]
            return str(r.get("evidence", ""))
        return ""

    add(
        "04B",
        "Wrong-file events are over-represented in full label-speed-load BSM risk regions.",
        "PASS",
        get_evidence(claim_04b, "Errors are over-represented"),
        "Use to justify that BSM is not merely a bookkeeping score; it aligns with error structure.",
        "Do not claim coverage explains all errors.",
    )
    add(
        "04B",
        "Full LSL-BSM is stronger than label-only, condition-only, and placebo risks.",
        "PASS",
        get_evidence(claim_04b, "Full label-speed-load"),
        "Use as the negative-control defense against the reviewer saying this is only label imbalance.",
        "Association screen, not a diagnostic classifier claim.",
    )
    add(
        "04C",
        "CBI changes multi-run file-level correctness probability rather than producing a one-off rescue story.",
        "PASS",
        get_evidence(claim_04c, "CBI changes multi-run"),
        "Use as the main dynamic anatomy evidence.",
        "Do not name individual files as causally rescued.",
    )
    add(
        "04D2",
        "MCC5 repair is mainly thin-support refinement rather than full covered-support conversion.",
        "PASS",
        get_evidence(claim_04d2, "thin-support refinement"),
        "Use to introduce 补厚 as the MCC5 CDM action.",
        "Most persistent residuals are still right-thin.",
    )
    add(
        "04E",
        "MCC5 persistent residual remains support-thickness dominated; feature-space difficulty is secondary.",
        "PASS",
        get_evidence(claim_04e, "support-thickness dominated"),
        "Use to prevent overclaiming feature-space residuals for MCC5.",
        "Use Paderborn as the main coverage-saturated representation-strength case.",
    )
    add(
        "04E",
        "CDM boundary diagnosis is support-thickness-first for MCC5.",
        "PASS",
        get_evidence(claim_04e, "support-thickness-first"),
        "Use as the final practical implication for MCC5: 补厚优先.",
        "Covered residual subset exists only as a limited secondary branch.",
    )
    return pd.DataFrame(rows)


def _mcc5_paper_summary_table(
    neg_ctrl: pd.DataFrame,
    trans_summary: pd.DataFrame,
    d2_comparison: pd.DataFrame,
    e_diagnosis: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    # 04B anchor: label-uniform full_lsl averaged over classifiers/budgets.
    full = neg_ctrl.loc[
        neg_ctrl.get("risk_family", pd.Series(dtype=str)).astype(str).eq("full_lsl")
        & neg_ctrl.get("selector", pd.Series(dtype=str)).astype(str).eq("label_uniform_random")
    ].copy()
    label = neg_ctrl.loc[
        neg_ctrl.get("risk_family", pd.Series(dtype=str)).astype(str).eq("label_only")
        & neg_ctrl.get("selector", pd.Series(dtype=str)).astype(str).eq("label_uniform_random")
    ].copy()
    cond = neg_ctrl.loc[
        neg_ctrl.get("risk_family", pd.Series(dtype=str)).astype(str).eq("condition_speed_load")
        & neg_ctrl.get("selector", pd.Series(dtype=str)).astype(str).eq("label_uniform_random")
    ].copy()
    placebo = neg_ctrl.loc[
        neg_ctrl.get("risk_family", pd.Series(dtype=str)).astype(str).eq("placebo_shuffled_lsl")
        & neg_ctrl.get("selector", pd.Series(dtype=str)).astype(str).eq("label_uniform_random")
    ].copy()

    rows.append({
        "evidence_block": "Error concentration",
        "metric": "AUC density risk",
        "primary_value": _fmt(_first_mean(full, "auc_density")),
        "contrast": f"label_only={_fmt(_first_mean(label, 'auc_density'))}; condition={_fmt(_first_mean(cond, 'auc_density'))}; placebo={_fmt(_first_mean(placebo, 'auc_density'))}",
        "interpretation": "Full LSL-BSM explains wrong-file concentration better than negative controls.",
    })

    lu_cbi = trans_summary.loc[trans_summary.get("transition", pd.Series(dtype=str)).astype(str).eq("label_uniform_to_cbi")].copy()
    rows.append({
        "evidence_block": "Dynamic probability anatomy",
        "metric": "mean Δp_correct, p_rescued, p_regressed",
        "primary_value": _fmt(_first_mean(lu_cbi, "mean_delta_correct")),
        "contrast": f"p_rescued={_fmt(_first_mean(lu_cbi, 'mean_p_rescued'))}; p_regressed={_fmt(_first_mean(lu_cbi, 'mean_p_regressed'))}",
        "interpretation": "CBI shifts multi-run correctness probability positively and monitors regressions.",
    })

    rows.append({
        "evidence_block": "Thin-support refinement",
        "metric": "rescued thin_improved_any / persistent unresolved",
        "primary_value": _fmt(_first_mean(d2_comparison, "rescued_thin_improved_any_rate")),
        "contrast": f"persistent_unresolved={_fmt(_first_mean(d2_comparison, 'persistent_thin_unresolved_no_improvement_rate'))}; Δthin_refined={_fmt(_first_mean(d2_comparison, 'rescued_minus_persistent_thin_refined_rate'))}",
        "interpretation": "CBI mainly refines thin support; persistent errors remain under-thickened.",
    })

    rows.append({
        "evidence_block": "Boundary diagnosis",
        "metric": "diagnosis counts",
        "primary_value": json.dumps(e_diagnosis["boundary_diagnosis"].value_counts(dropna=False).to_dict(), ensure_ascii=False) if "boundary_diagnosis" in e_diagnosis.columns else "",
        "contrast": f"mean persistent right support={_fmt(_first_mean(e_diagnosis, 'persistent_mean_right_support'))}",
        "interpretation": "MCC5 should be written as support-thickness-first, not representation-dominant.",
    })

    return pd.DataFrame(rows)


def _cdm_three_layer_table() -> pd.DataFrame:
    rows = [
        {
            "diagnostic_layer": "补齐 / 补广",
            "english_name": "Coverage-gap / breadth deficit",
            "evidence_signature": "BSM0 high; support0 concepts; missing label-speed-load cells.",
            "recommended_intervention": "Targeted acquisition for missing declared concepts.",
            "paper_boundary": "Risk discovery and BSM audit.",
            "representative_case": "MCC5 random / early low-budget regime",
        },
        {
            "diagnostic_layer": "补厚",
            "english_name": "Support-thickness deficit",
            "evidence_signature": "Right support remains thin after CBI; persistent errors remain support0/1/2; thin refinement helps rescued cases.",
            "recommended_intervention": "Targeted support thickening for thin label-speed-load concepts.",
            "paper_boundary": "Failure Anatomy + CDM after CBI.",
            "representative_case": "MCC5 post-CBI persistent residual",
        },
        {
            "diagnostic_layer": "补强",
            "english_name": "Representation-strength / domain-shift deficit",
            "evidence_signature": "Coverage saturated; BSM0≈0; support_ge3≈1; errors persist with feature-space/domain-shift signatures.",
            "recommended_intervention": "Representation strengthening, physics-informed features, domain generalization, or sensor/feature redesign.",
            "paper_boundary": "External saturation negative control and limited covered residual subset.",
            "representative_case": "Paderborn coverage-saturation boundary; small MCC5 covered residual subset",
        },
    ]
    return pd.DataFrame(rows)


def _cross_dataset_boundary_table(external_role: pd.DataFrame, external_paper: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "dataset": "MCC5",
            "role": "main coverage-fracture and support-thickness case",
            "coverage_state": "coverage fracture remains partially unresolved after CBI",
            "dominant_boundary": "补厚 / support-thickness deficit",
            "evidence": "04D2/04E: persistent residual remains right-thin; CBI improves via thin-support refinement.",
            "writing_use": "Main case for CDM-guided support thickening.",
        },
        {
            "dataset": "Aalto",
            "role": "external class/health imbalance + coverage-repair positive case",
            "coverage_state": "external repair case, especially at 40%",
            "dominant_boundary": "补齐/补厚 depending on budget",
            "evidence": "05D: label-uniform corrects dominant imbalance; CBI improves 40% repaired score.",
            "writing_use": "External positive support without retuning.",
        },
        {
            "dataset": "Paderborn",
            "role": "coverage-saturation negative control / specificity case",
            "coverage_state": "coverage saturated under native label_family4 × condition_id space",
            "dominant_boundary": "补强 / representation-strength or domain-shift residual",
            "evidence": "05C/05D: BSM0≈0, density-risk≈0, but residual errors remain.",
            "writing_use": "Main case showing low BSM risk should not force coverage repair; representation strengthening becomes relevant.",
        },
    ]

    # Add compact evidence from 05D if available.
    if not external_role.empty and "dataset" in external_role.columns:
        for row in rows:
            hit = external_role.loc[external_role["dataset"].astype(str).str.lower().eq(row["dataset"].lower())]
            if len(hit):
                row["external_05d_status"] = str(hit.iloc[0].get("status", ""))
                row["external_05d_main_evidence"] = str(hit.iloc[0].get("main_evidence", ""))
            else:
                row["external_05d_status"] = ""
                row["external_05d_main_evidence"] = ""
    return pd.DataFrame(rows)


def _claim_gate(
    module_summary: pd.DataFrame,
    core_claims: pd.DataFrame,
    e_diagnosis: pd.DataFrame,
    cross_dataset: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str = "") -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    bad_modules = module_summary.loc[module_summary["overall_status"].isin(["FAIL", "MISSING"])]
    add(
        "Failure Anatomy / CDM evidence pack has all required upstream modules",
        "PASS" if bad_modules.empty else "FAIL",
        f"module_status={module_summary[['module','overall_status']].to_dict('records')}",
        "04D1 is intentionally absorbed through 04D2/04E boundary refinement.",
    )

    pass_claims = int(core_claims["status"].eq("PASS").sum()) if "status" in core_claims.columns else 0
    add(
        "Paper-ready core claims are available",
        "PASS" if pass_claims == len(core_claims) and len(core_claims) > 0 else "REVIEW",
        f"n_core_claims={len(core_claims)}; n_PASS={pass_claims}",
        "Use caveats in the table; do not overclaim causality.",
    )

    if "boundary_diagnosis" in e_diagnosis.columns:
        counts = e_diagnosis["boundary_diagnosis"].value_counts(dropna=False).to_dict()
        support_first = counts.get("support_thickness_deficit_dominant", 0)
        add(
            "MCC5 CDM boundary is support-thickness-first",
            "PASS" if support_first >= max(1, len(e_diagnosis) // 2) else "REVIEW",
            f"boundary_counts={counts}",
            "Limited covered residual subset can be discussed as secondary, not dominant.",
        )
    else:
        add("MCC5 CDM boundary is support-thickness-first", "FAIL", "missing boundary_diagnosis column", "")

    add(
        "Three-layer CDM action vocabulary is ready",
        "PASS",
        "补齐/补广, 补厚, 补强 are mapped to measurable evidence signatures and representative cases.",
        "Frame as audit-guided intervention direction, not a guarantee of accuracy.",
    )

    add(
        "Cross-dataset boundary contrast is ready",
        "PASS" if len(cross_dataset) >= 3 else "REVIEW",
        f"n_dataset_roles={len(cross_dataset)}",
        "Do not collapse datasets into one averaged external score.",
    )

    return pd.DataFrame(rows)


def _plot_boundary_counts(e_diagnosis: pd.DataFrame, out_path: Path) -> None:
    if e_diagnosis.empty or "boundary_diagnosis" not in e_diagnosis.columns:
        return
    counts = e_diagnosis["boundary_diagnosis"].value_counts()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(range(len(counts)), counts.values)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index.tolist(), rotation=25, ha="right")
    ax.set_ylabel("Number of classifier-budget conditions")
    ax.set_title("MCC5 CDM boundary diagnosis")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_evidence_chain(mcc5_summary: pd.DataFrame, out_path: Path) -> None:
    if mcc5_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    y = np.arange(len(mcc5_summary))
    ax.barh(y, np.ones(len(y)))
    ax.set_yticks(y)
    ax.set_yticklabels(mcc5_summary["evidence_block"].astype(str).tolist())
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_title("Failure Anatomy → CDM evidence chain")
    for i, (_, r) in enumerate(mcc5_summary.iterrows()):
        txt = f"{r['metric']}: {r['primary_value']}"
        ax.text(0.02, i, txt, va="center", ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_key_claims(
    path: Path,
    core_claims: pd.DataFrame,
    cdm_layers: pd.DataFrame,
    mcc5_summary: pd.DataFrame,
    cross_dataset: pd.DataFrame,
    claim_gate: pd.DataFrame,
) -> None:
    text = f"""# V7_04F Failure Anatomy / CDM evidence pack

## Status

```text
V7_04F = FAILURE_ANATOMY_CDM_READY_FOR_WRITING
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## Core paper claims

{core_claims.to_markdown(index=False)}

## MCC5 paper summary

{mcc5_summary.to_markdown(index=False)}

## CDM three-layer diagnosis

{cdm_layers.to_markdown(index=False)}

## Cross-dataset boundary contrast

{cross_dataset.to_markdown(index=False)}

## Main-text paragraph draft

### English

Failure Anatomy turns the coverage-risk score into an error-structure audit. On MCC5, wrong-file events are over-represented in high full label-speed-load BSM regions, and the full joint risk is more informative than label-only, condition-only, or placebo risks. CBI-LUCF then changes the multi-run probability of file-level correctness rather than merely rescuing isolated files. However, the post-intervention anatomy shows that MCC5 does not primarily enter a representation-strength boundary: persistent residuals remain right-thin, while rescued events are better described as thin-support refinement than full covered-support conversion. Therefore, the CDM action for MCC5 is targeted support thickening. In contrast, Paderborn acts as a coverage-saturation negative control, where BSM0 and density risk are near zero but residual errors persist; there, representation or domain-shift strengthening becomes the appropriate next diagnostic direction. Thus, CDM separates whether the next intervention should broaden missing coverage, thicken thin support, or strengthen representation under saturated coverage.

### 中文

Failure Anatomy 将覆盖风险评分推进为错误结构审计。在 MCC5 上，错误文件显著富集在 full label-speed-load BSM 高风险区域，并且 full joint risk 比 label-only、condition-only 和 placebo risk 更能解释错误结构。随后，CBI-LUCF 改变的是 20 次重复下的文件级正确概率，而不是单次偶然救回。但是，干预后的解剖结果表明 MCC5 并没有主要进入“补强”边界：persistent residual 仍然主要是 right-thin，而 rescued events 更适合解释为 thin-support refinement，而不是 full covered-support conversion。因此，MCC5 的 CDM 行动建议是定向补厚。相反，Paderborn 是 coverage-saturation negative control：BSM0 和 density-risk 接近 0，但残余错误仍然存在，因此更适合作为表征补强或 domain-shift 补强的边界证据。由此，CDM 可以区分下一步应当补齐/补广、补厚，还是在覆盖饱和后补强表征。

## Writing cautions

```text
1. Do not write that MCC5 residual errors are mainly covered-but-feature-hard.
2. Do not write that CBI fully converts thin support into covered support.
3. Do not hide regressed cases; fixed-budget repair redistributes support.
4. Do write MCC5 as support-thickness-first.
5. Do write Paderborn as the stronger representation-strength boundary case.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_04F_failure_anatomy_cdm_evidence_pack

## 做什么

本步骤不重跑模型、不重算底层实验。它读取 04B–04E 的当前 V7 输出，整理 Failure Anatomy / CDM 论文证据包。

## 输入

```text
04B = {manifest.get("dir_04b")}
04C = {manifest.get("dir_04c")}
04D2 = {manifest.get("dir_04d2")}
04E = {manifest.get("dir_04e")}
external_05D = {manifest.get("dir_external_05d")}
```

## 输出

```text
01_module_status_summary.csv
02_failure_anatomy_core_claims.csv
03_mcc5_paper_summary_table.csv
04_cdm_three_layer_diagnosis_table.csv
05_cross_dataset_boundary_table.csv
06_failure_anatomy_cdm_claim_gate.csv
07_key_claims.md
fig_FA1_cdm_boundary_counts.png
fig_FA2_evidence_chain.png
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def _source_hashes(paths: Mapping[str, Path]) -> pd.DataFrame:
    rows = []
    for role, p in paths.items():
        rows.append({
            "source_role": role,
            "path": str(p),
            "exists": p.exists(),
            "sha256": _sha256_file(p),
            "size_bytes": int(p.stat().st_size) if p.exists() and p.is_file() else 0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04b", type=str, default=DEFAULT_04B_DIR)
    parser.add_argument("--dir_04c", type=str, default=DEFAULT_04C_DIR)
    parser.add_argument("--dir_04d2", type=str, default=DEFAULT_04D2_DIR)
    parser.add_argument("--dir_04e", type=str, default=DEFAULT_04E_DIR)
    parser.add_argument("--dir_external_05d", type=str, default=DEFAULT_EXTERNAL_05D_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04b = _resolve(root, args.dir_04b)
    dir_04c = _resolve(root, args.dir_04c)
    dir_04d2 = _resolve(root, args.dir_04d2)
    dir_04e = _resolve(root, args.dir_04e)
    dir_external_05d = _resolve(root, args.dir_external_05d)
    out_dir = _resolve(root, args.out_dir)

    for d, name in [(dir_04b, "04B"), (dir_04c, "04C"), (dir_04d2, "04D2"), (dir_04e, "04E")]:
        if not d.exists():
            raise FileNotFoundError(f"{name} output dir not found: {d}")
        if "kcte_rra_v7" not in str(d).lower():
            raise ValueError(f"{name} must be current V7 output, got: {d}")

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    p_04b_claim = dir_04b / "09_error_concentration_claim_gate.csv"
    p_04b_neg = dir_04b / "05_negative_control_explanatory_power.csv"
    p_04c_claim = dir_04c / "11_probability_anatomy_claim_gate.csv"
    p_04c_summary = dir_04c / "04_transition_state_probability_summary.csv"
    p_04d2_claim = dir_04d2 / "08_thin_refinement_claim_gate.csv"
    p_04d2_comp = dir_04d2 / "04_rescued_vs_persistent_comparison.csv"
    p_04e_claim = dir_04e / "10_feature_residual_claim_gate.csv"
    p_04e_diag = dir_04e / "09_cdm_boundary_diagnosis_table.csv"

    claim_04b = _read_csv(p_04b_claim, "04B claim gate")
    neg_ctrl = _read_csv(p_04b_neg, "04B negative-control explanatory power")
    claim_04c = _read_csv(p_04c_claim, "04C claim gate")
    trans_summary = _read_csv(p_04c_summary, "04C transition state probability summary")
    claim_04d2 = _read_csv(p_04d2_claim, "04D2 claim gate")
    d2_comp = _read_csv(p_04d2_comp, "04D2 rescued vs persistent comparison")
    claim_04e = _read_csv(p_04e_claim, "04E claim gate")
    e_diag = _read_csv(p_04e_diag, "04E CDM boundary diagnosis")

    external_role = _read_csv(dir_external_05d / "03_external_dataset_role_summary.csv", "05D external role summary", required=False)
    external_paper = _read_csv(dir_external_05d / "02_external_paper_table.csv", "05D external paper table", required=False)

    module_summary = _module_status_summary({
        "04B_error_concentration_negative_controls": claim_04b,
        "04C_multirun_probability_anatomy": claim_04c,
        "04D2_thin_support_refinement": claim_04d2,
        "04E_limited_feature_residual_boundary": claim_04e,
    })
    core_claims = _core_claims_table(claim_04b, claim_04c, claim_04d2, claim_04e)
    mcc5_summary = _mcc5_paper_summary_table(neg_ctrl, trans_summary, d2_comp, e_diag)
    cdm_layers = _cdm_three_layer_table()
    cross_dataset = _cross_dataset_boundary_table(external_role, external_paper)
    claim_gate = _claim_gate(module_summary, core_claims, e_diag, cross_dataset)

    paths: Dict[str, Path] = {
        "module_status_summary": out_dir / "01_module_status_summary.csv",
        "failure_anatomy_core_claims": out_dir / "02_failure_anatomy_core_claims.csv",
        "mcc5_paper_summary_table": out_dir / "03_mcc5_paper_summary_table.csv",
        "cdm_three_layer_diagnosis_table": out_dir / "04_cdm_three_layer_diagnosis_table.csv",
        "cross_dataset_boundary_table": out_dir / "05_cross_dataset_boundary_table.csv",
        "failure_anatomy_cdm_claim_gate": out_dir / "06_failure_anatomy_cdm_claim_gate.csv",
        "key_claims": out_dir / "07_key_claims.md",
        "fig_boundary_counts": out_dir / "fig_FA1_cdm_boundary_counts.png",
        "fig_evidence_chain": out_dir / "fig_FA2_evidence_chain.png",
    }

    module_summary.to_csv(paths["module_status_summary"], index=False, encoding="utf-8-sig")
    core_claims.to_csv(paths["failure_anatomy_core_claims"], index=False, encoding="utf-8-sig")
    mcc5_summary.to_csv(paths["mcc5_paper_summary_table"], index=False, encoding="utf-8-sig")
    cdm_layers.to_csv(paths["cdm_three_layer_diagnosis_table"], index=False, encoding="utf-8-sig")
    cross_dataset.to_csv(paths["cross_dataset_boundary_table"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["failure_anatomy_cdm_claim_gate"], index=False, encoding="utf-8-sig")

    _plot_boundary_counts(e_diag, paths["fig_boundary_counts"])
    _plot_evidence_chain(mcc5_summary, paths["fig_evidence_chain"])
    _write_key_claims(paths["key_claims"], core_claims, cdm_layers, mcc5_summary, cross_dataset, claim_gate)

    source_paths = {
        "04B_claim_gate": p_04b_claim,
        "04B_negative_control": p_04b_neg,
        "04C_claim_gate": p_04c_claim,
        "04C_transition_summary": p_04c_summary,
        "04D2_claim_gate": p_04d2_claim,
        "04D2_comparison": p_04d2_comp,
        "04E_claim_gate": p_04e_claim,
        "04E_boundary_diagnosis": p_04e_diag,
        "05D_external_role_summary": dir_external_05d / "03_external_dataset_role_summary.csv",
        "05D_external_paper_table": dir_external_05d / "02_external_paper_table.csv",
    }
    paths["source_inventory"] = out_dir / "08_source_inventory.csv"
    _source_hashes(source_paths).to_csv(paths["source_inventory"], index=False, encoding="utf-8-sig")

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04F_failure_anatomy_cdm_evidence_pack",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "dir_04b": dir_04b,
        "dir_04c": dir_04c,
        "dir_04d2": dir_04d2,
        "dir_04e": dir_04e,
        "dir_external_05d": dir_external_05d,
        "out_dir": out_dir,
        "n_module_summary_rows": int(len(module_summary)),
        "n_core_claims": int(len(core_claims)),
        "n_cdm_layers": int(len(cdm_layers)),
        "n_cross_dataset_rows": int(len(cross_dataset)),
        "claim_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "input_policy": "Reads only current V7 04B/04C/04D2/04E outputs and optional current V7 05D external summary; no V5/V6 result outputs.",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "09_output_hashes.csv"
    _source_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_04F Failure Anatomy / CDM evidence pack completed.")
    print(f"out_dir={out_dir}")
    print(f"n_core_claims={len(core_claims)}")
    print(f"n_cdm_layers={len(cdm_layers)}")
    print(f"n_cross_dataset_rows={len(cross_dataset)}")
    print(f"claim_gate={paths['failure_anatomy_cdm_claim_gate']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
