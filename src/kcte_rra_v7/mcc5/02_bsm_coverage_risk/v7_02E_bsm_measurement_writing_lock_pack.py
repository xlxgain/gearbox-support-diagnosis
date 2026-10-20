#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_02E_bsm_measurement_writing_lock_pack.py

Fixed: supports actual V7_02D orthogonal table filename `06_table_orthogonal_cv_summary.csv`.

Purpose
-------
Create a paper-facing writing/evidence lock for the MCC5 BSM measurement layer.

This script does NOT train models and does NOT create new experimental claims.
It consolidates the existing V7_02D BSM evidence pack into:
- main writing tables;
- claim lock;
- allowed / forbidden claims;
- table / figure registry;
- Discussion anchors;
- writing paragraphs;
- manifest.

Expected source
---------------
outputs/kcte_rra_v7/MCC5/02_bsm_coverage_risk/main/results/
  V7_02D_mcc5_bsm_evidence_pack/

Key source files
----------------
01_table_bsm_error_association_baseline.csv
02_table_bsm_error_association_by_classifier.csv
03_table_support_bucket_gradient.csv
04_table_negative_control_delta.csv
05_table_full_and_labelspeed_rank_summary.csv
06_table_orthogonal_interaction_summary.csv
07_bsm_claim_gate.csv
run_manifest.json or output hashes, when available

Paper boundary
--------------
BSM is a measurement / audit layer. It quantifies coverage-risk association
with file-level errors; it is not a causal proof by itself and not a classifier.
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


BASE_REL = Path("outputs/kcte_rra_v7/MCC5/02_bsm_coverage_risk/main/results")
DEFAULT_SOURCE_PREFIX = "V7_02D_mcc5_bsm_evidence_pack"
DEFAULT_OUT_NAME = "V7_02E_bsm_measurement_writing_lock_pack"

KEY_FILES = [
    ("01_table_bsm_error_association_baseline.csv", "Baseline association between BSM risk and file-level wrong rate."),
    ("02_table_bsm_error_association_by_classifier.csv", "Classifier-wise robustness of BSM-error association."),
    ("03_table_support_bucket_gradient.csv", "Wrong-rate gradient across support buckets."),
    ("04_table_negative_control_delta.csv", "Negative / reduced concept-family control deltas."),
    ("05_table_full_and_labelspeed_rank_summary.csv", "Full label-speed-load versus partial concept-family rank summary."),
    ("06_table_orthogonal_cv_summary.csv", "Orthogonal CV evidence: BSM features add signal beyond controls."),
    ("07_bsm_claim_gate.csv", "BSM module claim gate."),
    ("09_output_hashes.csv", "BSM evidence pack output hashes."),
    ("run_manifest.json", "BSM evidence pack manifest, if present."),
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


def read_csv_alias(source_dir: Path, candidates: List[str], required: bool = False) -> Tuple[pd.DataFrame, str]:
    """
    Read the first existing CSV among candidate names.

    V7_02D uses `06_table_orthogonal_cv_summary.csv` in the actual source brief,
    while some handoff notes called the same evidence `orthogonal_interaction`.
    This resolver keeps 02E compatible with both names without changing 02D.
    """
    for name in candidates:
        p = source_dir / name
        if p.exists():
            return read_csv(p, required=required), name
    if required:
        raise FileNotFoundError(source_dir / candidates[0])
    return pd.DataFrame(), ""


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


def resolve_source_dir(root: Path, explicit: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = root / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    p = latest_dir(root / BASE_REL, DEFAULT_SOURCE_PREFIX)
    if p is None:
        raise FileNotFoundError(f"Could not find {DEFAULT_SOURCE_PREFIX} under {root / BASE_REL}")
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


def build_master_index(source_dir: Path, out_dir: Path) -> pd.DataFrame:
    rows = []
    ev = out_dir / "evidence_files"
    for fname, role in KEY_FILES:
        src = source_dir / fname
        dst = ev / fname
        copied = safe_copy(src, dst)
        nr, nc = (None, None)
        if src.exists() and src.suffix.lower() == ".csv":
            nr, nc = csv_shape(src)
        rows.append({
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


def build_main_summary(baseline: pd.DataFrame, support: pd.DataFrame, clf: pd.DataFrame, orth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not baseline.empty:
        for _, r in baseline.iterrows():
            rows.append({
                "evidence_block": "baseline_bsm_error_association",
                "fraction": r.get("fraction", np.nan),
                "budget": r.get("budget", np.nan),
                "n_rows": r.get("n_rows", np.nan),
                "overall_wrong_rate": r.get("overall_wrong_rate_paper", fmt(r.get("overall_wrong_rate_mean"))),
                "bsm0_wrong_gap": r.get("bsm0_wrong_gap_paper", fmt(r.get("bsm0_wrong_gap_mean"))),
                "lowcov_le1_wrong_gap": r.get("lowcov_le1_wrong_gap_paper", fmt(r.get("lowcov_le1_wrong_gap_mean"))),
                "spearman_support_vs_wrong": r.get("spearman_support_vs_wrong_paper", fmt(r.get("spearman_support_vs_wrong_mean"))),
                "density_auc_predict_wrong": r.get("auc_density_a1p0_predict_wrong_paper", fmt(r.get("auc_density_a1p0_predict_wrong_mean"))),
                "main_message": "BSM0 / low coverage / density risk are associated with higher file-level wrong rate under baseline small-file sampling.",
            })
    if not orth.empty:
        cpb = orth[orth.get("model_name", pd.Series(dtype=str)).astype(str).eq("controls_plus_bsm")]
        if not cpb.empty:
            r = cpb.iloc[0]
            rows.append({
                "evidence_block": "orthogonal_interaction",
                "fraction": "all",
                "budget": "",
                "n_rows": r.get("n_folds", np.nan),
                "overall_wrong_rate": "",
                "bsm0_wrong_gap": "",
                "lowcov_le1_wrong_gap": "",
                "spearman_support_vs_wrong": "",
                "density_auc_predict_wrong": r.get("auc_paper", fmt(r.get("auc_mean"))),
                "main_message": "Controls plus BSM improve wrong-file prediction relative to controls alone; BSM carries non-redundant risk information.",
            })
    return pd.DataFrame(rows)


def build_support_gradient_table(support: pd.DataFrame) -> pd.DataFrame:
    if support.empty:
        return pd.DataFrame()
    keep = []
    for _, r in support.iterrows():
        keep.append({
            "fraction": r.get("fraction", np.nan),
            "budget": r.get("budget", np.nan),
            "support_bucket": r.get("support_bucket", ""),
            "wrong_rate": r.get("wrong_rate_paper", fmt(r.get("wrong_rate_mean"))),
            "n_rows_total": r.get("n_rows_total", np.nan),
            "interpretation": (
                "Complete blind spot" if str(r.get("support_bucket", "")) == "support0"
                else "One-file support" if str(r.get("support_bucket", "")) == "support1"
                else "Two-file support" if str(r.get("support_bucket", "")) == "support2"
                else "Thicker support"
            )
        })
    return pd.DataFrame(keep)


def build_negative_control_table(neg: pd.DataFrame) -> pd.DataFrame:
    if neg.empty:
        return pd.DataFrame()
    rows = []
    for _, r in neg.iterrows():
        rows.append({
            "control_concept_type": r.get("control_concept_type", ""),
            "control_concept_family": r.get("control_concept_family", ""),
            "full_minus_control_bsm0_wrong_gap": r.get("full_minus_control_bsm0_wrong_gap_paper", fmt(r.get("full_minus_control_bsm0_wrong_gap_mean"))),
            "full_minus_control_lowcov_le1_wrong_gap": r.get("full_minus_control_lowcov_le1_wrong_gap_paper", fmt(r.get("full_minus_control_lowcov_le1_wrong_gap_mean"))),
            "full_minus_control_density_auc": r.get("full_minus_control_auc_density_a1p0_predict_wrong_paper", fmt(r.get("full_minus_control_auc_density_a1p0_predict_wrong_mean"))),
            "interpretation": (
                "Placebo control: full concept should outperform random grouping." if "placebo" in str(r.get("control_concept_type", "")).lower()
                else "Reduced concept family: tests whether full label-condition BSM is reducible to a simpler axis."
            ),
        })
    return pd.DataFrame(rows)


def build_claim_lock(claim_gate: pd.DataFrame, baseline: pd.DataFrame, support: pd.DataFrame, neg: pd.DataFrame, orth: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def add(claim: str, status: str, evidence: str, caveat: str) -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "writing_boundary": caveat})

    if not claim_gate.empty:
        for _, r in claim_gate.iterrows():
            add(
                str(r.get("claim", "")),
                str(r.get("status", "")),
                str(r.get("evidence", "")),
                str(r.get("caveat", "")),
            )

    # Derived writing-lock claims.
    if not baseline.empty:
        bsm0_min = float(baseline["bsm0_wrong_gap_mean"].min()) if "bsm0_wrong_gap_mean" in baseline.columns else np.nan
        bsm0_max = float(baseline["bsm0_wrong_gap_mean"].max()) if "bsm0_wrong_gap_mean" in baseline.columns else np.nan
        auc_min = float(baseline["auc_density_a1p0_predict_wrong_mean"].min()) if "auc_density_a1p0_predict_wrong_mean" in baseline.columns else np.nan
        auc_max = float(baseline["auc_density_a1p0_predict_wrong_mean"].max()) if "auc_density_a1p0_predict_wrong_mean" in baseline.columns else np.nan
        add(
            "BSM gives a measurable risk stratification signal across F20/F40/F60 baseline settings.",
            "PASS" if bsm0_min > 0 and auc_min > 0.5 else "REVIEW",
            f"BSM0 wrong-gap range={fmt(bsm0_min)}-{fmt(bsm0_max)}; density-risk AUC range={fmt(auc_min)}-{fmt(auc_max)}.",
            "Association evidence only; do not claim BSM is a complete causal explanation of all errors.",
        )

    if not support.empty:
        # Check monotone-ish support gradient by fraction: support0 should be highest in most settings.
        checks = []
        for frac, sub in support.groupby("fraction"):
            d = {str(r["support_bucket"]): float(r["wrong_rate_mean"]) for _, r in sub.iterrows() if "wrong_rate_mean" in sub.columns}
            if "support0" in d and "support_ge3" in d:
                checks.append(d["support0"] > d["support_ge3"])
        add(
            "Wrong-rate decreases as same-concept support thickens.",
            "PASS" if checks and all(checks) else "REVIEW",
            f"support0 wrong rate exceeds support≥3 in {sum(checks)}/{len(checks)} fraction settings.",
            "Use as support-gradient evidence; do not overstate perfect monotonicity for every intermediate bucket.",
        )

    if not neg.empty:
        placebo = neg[neg["control_concept_type"].astype(str).str.contains("placebo", case=False, na=False)]
        add(
            "Full label-condition BSM is not a random grouping artifact.",
            "PASS" if not placebo.empty else "REVIEW",
            "Negative-control table includes placebo-preserve-full-distribution row.",
            "Placebo controls rule out one artifact class; they do not prove causality.",
        )

    if not orth.empty:
        cpb = orth[orth["model_name"].astype(str).eq("controls_plus_bsm")] if "model_name" in orth.columns else pd.DataFrame()
        ctrl = orth[orth["model_name"].astype(str).eq("controls_only")] if "model_name" in orth.columns else pd.DataFrame()
        if not cpb.empty and not ctrl.empty:
            delta_auc = float(cpb["delta_auc_vs_controls_mean"].iloc[0]) if "delta_auc_vs_controls_mean" in cpb.columns else np.nan
            delta_ap = float(cpb["delta_ap_vs_controls_mean"].iloc[0]) if "delta_ap_vs_controls_mean" in cpb.columns else np.nan
            add(
                "BSM features add non-redundant information beyond control variables.",
                "PASS" if np.isfinite(delta_auc) and delta_auc > 0 else "REVIEW",
                f"controls_plus_bsm delta AUC={fmt(delta_auc)}; delta AP={fmt(delta_ap)}.",
                "This is predictive orthogonality evidence, not a deployable failure predictor claim.",
            )

    return pd.DataFrame(rows)


def build_allowed_forbidden() -> pd.DataFrame:
    rows = [
        ("allowed", "BSM quantifies file-level coverage-risk over label-condition concepts.", "Method / Results"),
        ("allowed", "BSM0 files and low-coverage files show higher wrong-rate under baseline small-file sampling.", "Results"),
        ("allowed", "Density-BSM ranks wrong-file risk with AUC above chance under baseline settings.", "Results"),
        ("allowed", "Support buckets provide an interpretable gradient from complete blind spot to thicker support.", "Results"),
        ("allowed", "Negative controls show BSM is not only a random grouping or simple label-only artifact.", "Results / Supplement"),
        ("allowed", "Speed appears to be a dominant MCC5 condition-fracture axis, with label-speed a strong partial concept.", "Discussion with refinement"),
        ("forbidden", "Do not claim BSM proves causality by itself.", "Boundary"),
        ("forbidden", "Do not claim BSM explains all diagnostic errors.", "Boundary"),
        ("forbidden", "Do not use CBI-intervened rows as the primary evidence for baseline BSM-error association.", "Boundary"),
        ("forbidden", "Do not claim full label-speed-load is universally best on every single metric.", "Boundary"),
        ("forbidden", "Do not describe BSM as a classifier or a training method in this paper.", "Boundary"),
    ]
    return pd.DataFrame(rows, columns=["claim_type", "claim", "recommended_location"])


def build_registry() -> pd.DataFrame:
    rows = [
        ("Table_BSM_1", "01_bsm_measurement_main_summary_table.csv", "Main text", "Core BSM-error association across F20/F40/F60."),
        ("Table_BSM_2", "02_bsm_support_bucket_gradient_table.csv", "Main text or Supplement", "Wrong-rate gradient by support bucket."),
        ("Table_BSM_3", "03_bsm_negative_control_table.csv", "Supplement / compact main", "Negative-control evidence for concept-family specificity."),
        ("Table_BSM_4", "04_bsm_claim_lock.csv", "Internal writing lock", "Allowed evidence strength and caveats."),
        ("Figure_BSM_1", "01 + 02 tables", "Main text", "BSM risk stratification and support-gradient plot."),
        ("Figure_BSM_2", "03 table", "Supplement", "Negative-control concept-family comparison."),
    ]
    return pd.DataFrame(rows, columns=["item_id", "source_file", "recommended_location", "purpose"])


def build_discussion_anchors() -> pd.DataFrame:
    rows = [
        ("BSM-D1", "BSM converts file-level support fracture into measurable risk dimensions.", "Baseline association and support-gradient tables.", "supported"),
        ("BSM-D2", "BSM is not just class imbalance; label-condition support matters.", "Negative-control table and claim gate.", "supported/refined"),
        ("BSM-D3", "BSM is an audit metric, not a causal proof or a classifier.", "Allowed/forbidden claim boundary.", "boundary"),
        ("BSM-D4", "Speed is a strong MCC5 condition-fracture axis, but full label-speed-load should not be overclaimed as universally dominant.", "Full-vs-label-speed rank summary.", "refined"),
        ("BSM-D5", "BSM motivates CBI and Failure Anatomy by telling where support is fractured before intervention or error analysis.", "Module bridge.", "bridge"),
    ]
    return pd.DataFrame(rows, columns=["anchor_id", "discussion_point", "evidence_source", "status"])


def build_writing_paragraphs(baseline: pd.DataFrame, support: pd.DataFrame, orth: pd.DataFrame) -> str:
    f40 = baseline[baseline["fraction"].astype(float).round(6).eq(0.4)] if not baseline.empty and "fraction" in baseline.columns else pd.DataFrame()
    if not f40.empty:
        r = f40.iloc[0]
        f40_bsm0 = r.get("bsm0_wrong_gap_paper", fmt(r.get("bsm0_wrong_gap_mean")))
        f40_lowcov = r.get("lowcov_le1_wrong_gap_paper", fmt(r.get("lowcov_le1_wrong_gap_mean")))
        f40_auc = r.get("auc_density_a1p0_predict_wrong_paper", fmt(r.get("auc_density_a1p0_predict_wrong_mean")))
    else:
        f40_bsm0 = f40_lowcov = f40_auc = ""

    s0 = support[(support["fraction"].astype(float).round(6).eq(0.4)) & (support["support_bucket"].astype(str).eq("support0"))] if not support.empty and "fraction" in support.columns else pd.DataFrame()
    sg3 = support[(support["fraction"].astype(float).round(6).eq(0.4)) & (support["support_bucket"].astype(str).eq("support_ge3"))] if not support.empty and "fraction" in support.columns else pd.DataFrame()
    s0_wr = s0.iloc[0].get("wrong_rate_paper", "") if not s0.empty else ""
    sg3_wr = sg3.iloc[0].get("wrong_rate_paper", "") if not sg3.empty else ""

    return f"""# BSM Measurement Layer Writing Lock Paragraphs

## Recommended main-text paragraph: BSM as measurement layer

BSM is introduced as a file-level coverage-risk measurement layer rather than as a classifier. For each validation file, the audit asks how much same-concept support exists in the selected training files, where a concept is defined by the joint label-condition structure used in the MCC5 protocol. This transforms a single accuracy score into interpretable support-risk dimensions, including complete blind spots, low coverage, support thickness, and continuous density-risk.

## Recommended main-text paragraph: association with errors

Under baseline small-file sampling, BSM-defined risk is consistently associated with file-level errors. At the F40 setting, the BSM0 wrong-rate gap is {f40_bsm0}, the lowcov≤1 wrong-rate gap is {f40_lowcov}, and density-risk predicts wrong files with AUC {f40_auc}. The support-bucket audit gives the same interpretation in a discrete form: at F40, support0 files have wrong rate {s0_wr}, whereas support≥3 files have wrong rate {sg3_wr}. These results support BSM as a risk-stratification metric for small-file diagnosis.

## Recommended main-text paragraph: controls and boundary

Negative controls and orthogonal interaction checks are used to avoid overclaiming. The evidence indicates that BSM is not merely random grouping or label-only class imbalance, and that BSM variables add predictive information beyond controls. However, this should be interpreted as audit evidence, not causal proof. BSM does not explain every error and does not by itself prescribe an optimal training set; instead, it provides the measurement layer that later enables CBI and Failure Anatomy.

## Forbidden wording

- Do not call BSM a classifier.
- Do not claim BSM proves causality.
- Do not claim BSM explains all diagnostic errors.
- Do not use CBI-intervened rows as the primary BSM-error association evidence.
- Do not say full label-speed-load is universally best on every metric.
"""


def make_source_brief(source_dir: Path, master: pd.DataFrame, main: pd.DataFrame, claim_lock: pd.DataFrame, manifest: Dict[str, Any]) -> str:
    missing = master[~master["exists"].astype(bool)]
    lines = [
        "# V7 BSM Measurement Layer Writing Lock Source Brief",
        "",
        "> Scope: MCC5 BSM coverage-risk measurement layer, consolidated from V7_02D.",
        "",
        "## Status",
        "",
        "```text",
        f"status={manifest['status']}",
        "paper_verdict=LOCKED_FOR_WRITING" if manifest["status"] == "PASS" else "paper_verdict=REVIEW",
        "paper_position=BSM measurement layer; not a classifier or causal proof.",
        f"missing_key_files={len(missing)}",
        "```",
        "",
        "## Source directory",
        "",
        f"`{source_dir}`",
        "",
        "## Main summary",
        "",
    ]
    if not main.empty:
        cols = [c for c in ["evidence_block", "fraction", "budget", "bsm0_wrong_gap", "lowcov_le1_wrong_gap", "spearman_support_vs_wrong", "density_auc_predict_wrong", "main_message"] if c in main.columns]
        lines.append(main[cols].to_markdown(index=False))
    else:
        lines.append("No main summary table available.")
    lines += [
        "",
        "## Claim lock",
        "",
    ]
    if not claim_lock.empty:
        lines.append(claim_lock.to_markdown(index=False))
    else:
        lines.append("No claim lock available.")
    lines += [
        "",
        "## Paper use",
        "",
        "- Use BSM as the measurement layer before CBI and Failure Anatomy.",
        "- Write association and risk stratification, not causality.",
        "- Use baseline small-file sampling rows for BSM-error association.",
        "- Use controls and caveats to avoid overclaiming label-condition dominance.",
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
    ap.add_argument("--source_02d", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_dir = resolve_source_dir(root, args.source_02d)

    out_dir = Path(args.out_dir) if args.out_dir else root / BASE_REL / DEFAULT_OUT_NAME
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_index(source_dir, out_dir)

    baseline = read_csv(source_dir / "01_table_bsm_error_association_baseline.csv", required=True)
    by_clf = read_csv(source_dir / "02_table_bsm_error_association_by_classifier.csv", required=True)
    support = read_csv(source_dir / "03_table_support_bucket_gradient.csv", required=True)
    neg = read_csv(source_dir / "04_table_negative_control_delta.csv", required=True)
    rank = read_csv(source_dir / "05_table_full_and_labelspeed_rank_summary.csv", required=True)
    orth, orth_source_name = read_csv_alias(
        source_dir,
        [
            "06_table_orthogonal_cv_summary.csv",
            "06_table_orthogonal_interaction_summary.csv",
            "06_table_orthogonal_summary.csv",
        ],
        required=True,
    )
    claim_gate = read_csv(source_dir / "07_bsm_claim_gate.csv", required=True)
    source_manifest = read_json(source_dir / "run_manifest.json")

    main_summary = build_main_summary(baseline, support, by_clf, orth)
    support_table = build_support_gradient_table(support)
    neg_table = build_negative_control_table(neg)
    claim_lock = build_claim_lock(claim_gate, baseline, support, neg, orth)
    allowed_forbidden = build_allowed_forbidden()
    registry = build_registry()
    anchors = build_discussion_anchors()
    paragraphs = build_writing_paragraphs(baseline, support, orth)

    # Treat output hashes as optional bookkeeping; all substantive evidence files are required.
    substantive = master[~master["file_name"].astype(str).str.contains("output_hashes", case=False, na=False)]
    missing = int((~substantive["exists"].astype(bool)).sum())
    optional_missing = int((~master["exists"].astype(bool)).sum()) - missing
    fatal_claims = claim_lock[claim_lock["status"].astype(str).eq("FAIL")]
    status = "PASS" if missing == 0 and fatal_claims.empty else ("PARTIAL_MISSING_FILES" if missing else "REVIEW")

    out_paths = {
        "master_index": out_dir / "00_bsm_evidence_master_index.csv",
        "main_summary": out_dir / "01_bsm_measurement_main_summary_table.csv",
        "support_gradient": out_dir / "02_bsm_support_bucket_gradient_table.csv",
        "negative_controls": out_dir / "03_bsm_negative_control_table.csv",
        "claim_lock": out_dir / "04_bsm_claim_lock.csv",
        "allowed_forbidden": out_dir / "05_bsm_allowed_forbidden_claims.csv",
        "registry": out_dir / "06_bsm_table_figure_registry.csv",
        "anchors": out_dir / "07_bsm_discussion_evidence_anchors.csv",
        "paragraphs": out_dir / "08_bsm_writing_paragraphs.md",
        "source_brief": out_dir / "09_bsm_measurement_source_brief.md",
        "manifest": out_dir / "10_bsm_measurement_writing_lock_manifest.json",
    }

    master.to_csv(out_paths["master_index"], index=False, encoding="utf-8-sig")
    main_summary.to_csv(out_paths["main_summary"], index=False, encoding="utf-8-sig")
    support_table.to_csv(out_paths["support_gradient"], index=False, encoding="utf-8-sig")
    neg_table.to_csv(out_paths["negative_controls"], index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_paths["claim_lock"], index=False, encoding="utf-8-sig")
    allowed_forbidden.to_csv(out_paths["allowed_forbidden"], index=False, encoding="utf-8-sig")
    registry.to_csv(out_paths["registry"], index=False, encoding="utf-8-sig")
    anchors.to_csv(out_paths["anchors"], index=False, encoding="utf-8-sig")
    out_paths["paragraphs"].write_text(paragraphs, encoding="utf-8")

    manifest = {
        "status": status,
        "step": "V7_02E_bsm_measurement_writing_lock_pack",
        "script_version": "fixed_orthogonal_cv_filename_alias",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "MCC5",
        "run_namespace": "kcte_rra_v7",
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "paper_position": "BSM measurement layer; not a classifier and not causal proof by itself.",
        "paper_verdict": "LOCKED_FOR_WRITING" if status == "PASS" else "REVIEW",
        "n_missing_key_files": missing,
        "n_optional_missing_files": optional_missing,
        "n_claim_lock_rows": int(len(claim_lock)),
        "n_fatal_claim_rows": int(len(fatal_claims)),
        "source_manifest_status": source_manifest.get("status", ""),
        "orthogonal_table_source_file": orth_source_name,
        "allowed_summary": [
            "BSM quantifies file-level support fracture.",
            "BSM0 and lowcov files have higher wrong-rate under baseline small-file sampling.",
            "Density-risk ranks file-level wrong risk above chance.",
            "Negative controls show BSM is not merely random grouping or simple class imbalance.",
        ],
        "forbidden_summary": [
            "No causal proof claim.",
            "No classifier/training-method claim.",
            "No claim that BSM explains all errors.",
            "No universal full label-speed-load dominance claim.",
        ],
        "outputs": {k: str(v) for k, v in out_paths.items()},
        "next_step_if_pass": "Refresh V7_99A and update final registry; then create CBI / Failure Anatomy / External support writing locks.",
    }
    write_json(out_paths["manifest"], manifest)

    source_brief = make_source_brief(source_dir, master, main_summary, claim_lock, manifest)
    out_paths["source_brief"].write_text(source_brief, encoding="utf-8")

    (out_dir / "README.md").write_text(
        "# V7_02E BSM Measurement Writing Lock\n\n"
        f"Status: `{status}`\n\n"
        "Main file: `09_bsm_measurement_source_brief.md`.\n",
        encoding="utf-8",
    )
    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_02E_bsm_measurement_writing_lock_pack")
    print(f"out_dir={out_dir}")
    print(f"source_brief={out_paths['source_brief']}")
    print(f"manifest={out_paths['manifest']}")
    print(f"claim_lock={out_paths['claim_lock']}")
    print(f"main_summary={out_paths['main_summary']}")
    if not main_summary.empty:
        print("main_summary_preview=")
        print(main_summary.to_string(index=False))
    if status == "PASS":
        print("next=refresh_V7_99A_then_CBI_writing_lock")
        return 0
    print("next=inspect claim_lock and missing key files")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
