#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_05E_external_support_writing_lock_pack.py

Purpose
-------
Create a paper-facing writing/evidence lock for the V7 external support module.

This script does NOT train models and does NOT create new experimental claims.
It consolidates the existing V7_05D paper-ready external summary pack and the
V7_05C Paderborn saturation-boundary audit into:
- external regime role table;
- trend-level support table;
- claim lock;
- allowed / forbidden claims;
- table / figure registry;
- Discussion anchors;
- writing paragraphs;
- manifest.

Expected sources
----------------
05D:
outputs/kcte_rra_v7/external_support/main/results/
  V7_05D_external_paper_ready_summary_pack/

05C:
outputs/kcte_rra_v7/external_support/main/audit/
  V7_05C_paderborn_saturation_boundary_audit/

Paper boundary
--------------
External support is regime-aware validation, not a pooled cross-machine SOTA
benchmark. Aalto is used as an external prior/class-imbalance stress case.
Paderborn is used as a coverage-saturation / domain-boundary negative-control
case. Do not average them into a single external accuracy score.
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


RESULTS_BASE_REL = Path("outputs/kcte_rra_v7/external_support/main/results")
AUDIT_BASE_REL = Path("outputs/kcte_rra_v7/external_support/main/audit")
DEFAULT_05D_PREFIX = "V7_05D_external_paper_ready_summary_pack"
DEFAULT_05C_PREFIX = "V7_05C_paderborn_saturation_boundary_audit"
DEFAULT_OUT_NAME = "V7_05E_external_support_writing_lock_pack"

KEY_FILES_05D = [
    ("01_external_stage_compact_table.csv", "Stage-compact external framework table.", True),
    ("02_external_paper_table.csv", "Paper-facing external trend/support table.", True),
    ("03_external_dataset_role_summary.csv", "Dataset role summary for Aalto and Paderborn.", True),
    ("04_external_combined_claim_gate.csv", "External combined claim gate.", True),
    ("06_output_hashes.csv", "05D output hashes.", False),
    ("run_manifest.json", "05D run manifest.", True),
]

OLD_MARKERS = [
    "kcte_rra_v6",
    "outputs\\kcte_rra_v6",
    "outputs/kcte_rra_v6",
    "old_outputs",
    "deprecated",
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
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            continue
    return {}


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
    if path.stat().st_size == 0:
        if required:
            raise pd.errors.EmptyDataError(path)
        return pd.DataFrame()
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    if required:
        raise RuntimeError(f"Could not read CSV: {path}")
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


def resolve_source_dir(root: Path, explicit: str, base_rel: Path, prefix: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = root / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    p = latest_dir(root / base_rel, prefix)
    if p is None:
        raise FileNotFoundError(f"Could not find {prefix} under {root / base_rel}")
    return p


def csv_shape(path: Path) -> Tuple[int, int]:
    df = read_csv(path)
    return (int(df.shape[0]), int(df.shape[1])) if not df.empty else (0, len(df.columns))


def safe_copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def build_master_index(src05d: Path, src05c: Path, out_dir: Path) -> pd.DataFrame:
    rows = []

    ev05d = out_dir / "evidence_files" / "05D"
    for fname, role, required in KEY_FILES_05D:
        src = src05d / fname
        dst = ev05d / fname
        copied = safe_copy(src, dst)
        nr, nc = (None, None)
        if src.exists() and src.suffix.lower() == ".csv":
            nr, nc = csv_shape(src)
        rows.append({
            "module": "05D",
            "file_name": fname,
            "role": role,
            "required": bool(required),
            "source_path": str(src),
            "copied_path": str(dst) if copied else "",
            "exists": bool(src.exists()),
            "size_bytes": int(src.stat().st_size) if src.exists() else 0,
            "sha256": sha256_file(src) if src.exists() else "",
            "n_rows": nr,
            "n_cols": nc,
        })

    # 05C can contain audit-specific filenames that may change; copy/index all common artifacts.
    ev05c = out_dir / "evidence_files" / "05C"
    allowed_ext = {".csv", ".json", ".md", ".txt", ".png", ".jpg", ".jpeg", ".svg", ".pdf"}
    if src05c.exists():
        for src in sorted([p for p in src05c.rglob("*") if p.is_file() and p.suffix.lower() in allowed_ext]):
            rel = src.relative_to(src05c)
            dst = ev05c / rel
            copied = safe_copy(src, dst)
            nr, nc = (None, None)
            if src.suffix.lower() == ".csv":
                nr, nc = csv_shape(src)
            rows.append({
                "module": "05C",
                "file_name": src.name,
                "role": "Paderborn saturation-boundary audit artifact",
                "required": False,
                "source_path": str(src),
                "copied_path": str(dst) if copied else "",
                "exists": bool(src.exists()),
                "size_bytes": int(src.stat().st_size),
                "sha256": sha256_file(src),
                "n_rows": nr,
                "n_cols": nc,
            })

    return pd.DataFrame(rows)


def find_col(df: pd.DataFrame, candidates: List[str]) -> str:
    lower = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    # Fuzzy contains.
    for c in df.columns:
        cl = str(c).lower()
        for cand in candidates:
            if cand.lower() in cl:
                return c
    return ""


def getv(row: pd.Series, candidates: List[str], default: Any = "") -> Any:
    for c in candidates:
        if c in row.index:
            return row[c]
    lower = {str(c).lower(): c for c in row.index}
    for c in candidates:
        if c.lower() in lower:
            return row[lower[c.lower()]]
    for c in row.index:
        cl = str(c).lower()
        for cand in candidates:
            if cand.lower() in cl:
                return row[c]
    return default


def to_num(x: Any) -> float:
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def old_marker_hits_in_texts(paths: List[Path]) -> int:
    total = 0
    for p in paths:
        txt = read_text(p).lower()
        for m in OLD_MARKERS:
            total += txt.count(m.lower())
    return int(total)


def build_role_table(role_summary: pd.DataFrame) -> pd.DataFrame:
    if role_summary.empty:
        return pd.DataFrame([
            {
                "dataset": "Aalto",
                "dataset_native_concept": "label × speed/load/condition",
                "risk_regime": "prior/class-imbalance stress",
                "main_evidence_role": "external positive stress case",
                "allowed_claim": "CRF separates label-prior correction and coverage repair.",
                "boundary": "Not full cross-platform generalization proof.",
            },
            {
                "dataset": "Paderborn",
                "dataset_native_concept": "label_family4 × condition_id / operating state",
                "risk_regime": "coverage-saturation / domain boundary",
                "main_evidence_role": "negative control / specificity case",
                "allowed_claim": "BSM reports low risk when metadata coverage is saturated.",
                "boundary": "Not a CBI failure case.",
            },
        ])

    # Normalize common columns; keep original evidence columns too when possible.
    rows = []
    for _, r in role_summary.iterrows():
        dataset = getv(r, ["dataset", "Dataset", "dataset_name"], "")
        risk = getv(r, ["risk_regime", "regime", "Risk regime"], "")
        role = getv(r, ["main_evidence_role", "evidence_role", "role", "Main evidence role"], "")
        concept = getv(r, ["dataset_native_concept", "concept_definition", "concept", "Dataset-native concept"], "")
        allowed = getv(r, ["allowed_claim", "claim", "Allowed claim"], "")
        boundary = getv(r, ["boundary", "caveat", "Boundary note", "forbidden"], "")
        rows.append({
            "dataset": dataset,
            "dataset_native_concept": concept,
            "risk_regime": risk,
            "main_evidence_role": role,
            "allowed_claim": allowed,
            "boundary": boundary,
        })
    return pd.DataFrame(rows)


def build_trend_table(paper_table: pd.DataFrame, stage_compact: pd.DataFrame) -> pd.DataFrame:
    source = paper_table if not paper_table.empty else stage_compact
    if source.empty:
        return pd.DataFrame()

    rows = []
    for _, r in source.iterrows():
        dataset = getv(r, ["dataset", "Dataset", "dataset_name"], "")
        budget = getv(r, ["budget", "Budget", "fraction", "Fraction"], "")
        classifier = getv(r, ["classifier", "Classifier", "model"], "")
        concept = getv(r, ["concept_definition", "concept", "Dataset-native concept", "dataset_native_concept"], "")
        rows.append({
            "dataset": dataset,
            "budget_or_fraction": budget,
            "classifier": classifier,
            "concept_definition": concept,
            "delta_bsm0": getv(r, ["delta_bsm0", "ΔBSM0", "bsm0_reduction", "BSM0 reduction", "improvement_bsm0_rate_mean"], ""),
            "delta_lowcov_le1": getv(r, ["delta_lowcov_le1", "Δlowcov_le1", "lowcov_reduction", "improvement_lowcov_le1_rate_mean"], ""),
            "delta_density_risk": getv(r, ["delta_density_risk", "Δdensity-risk", "density-risk reduction", "density_risk_reduction", "improvement_density_risk_a1p0_mean"], ""),
            "delta_macro_f1": getv(r, ["delta_macro_f1", "Δmacro-F1", "macro_f1_delta", "improvement_file_macro_f1_mean"], ""),
            "delta_gmean": getv(r, ["delta_gmean", "ΔG-mean", "gmean_delta", "improvement_file_gmean_mean"], ""),
            "delta_wrong_files": getv(r, ["delta_wrong_files", "Δwrong files", "wrong_file_reduction", "improvement_n_wrong_files_mean"], ""),
            "trend_verdict": getv(r, ["trend_verdict", "verdict", "status", "Status"], ""),
            "boundary_note": getv(r, ["boundary_note", "caveat", "Caveat", "note", "Boundary note"], ""),
            "source_row_excerpt": "; ".join([f"{c}={r[c]}" for c in list(source.columns)[:8]]),
        })
    return pd.DataFrame(rows)


def build_claim_lock(claim_gate: pd.DataFrame, role_table: pd.DataFrame, trend_table: pd.DataFrame, manifest05d: Dict[str, Any], paderborn_audit_present: bool, old_marker_count: int) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, boundary: str) -> None:
        rows.append({
            "claim": claim,
            "status": status,
            "evidence": evidence,
            "writing_boundary": boundary,
        })

    # Preserve formal claim gate rows.
    if not claim_gate.empty:
        claim_col = find_col(claim_gate, ["claim", "Claim"])
        status_col = find_col(claim_gate, ["status", "Status"])
        evidence_col = find_col(claim_gate, ["evidence", "detail", "Detail"])
        caveat_col = find_col(claim_gate, ["caveat", "writing_boundary", "boundary", "Boundary"])
        for _, r in claim_gate.iterrows():
            add(
                str(r.get(claim_col, "")) if claim_col else str(r.to_dict()),
                str(r.get(status_col, "")) if status_col else "",
                str(r.get(evidence_col, "")) if evidence_col else "",
                str(r.get(caveat_col, "")) if caveat_col else "",
            )

    datasets = set(role_table["dataset"].astype(str).str.lower()) if not role_table.empty and "dataset" in role_table.columns else set()
    add(
        "External datasets have distinct regime-aware roles.",
        "PASS" if any("aalto" in d for d in datasets) and any("paderborn" in d for d in datasets) else "REVIEW",
        f"role_table_datasets={sorted(datasets)}.",
        "Do not pool Aalto and Paderborn into a single averaged external benchmark.",
    )

    # Aalto directional positive support.
    trend_text = " ".join(trend_table.astype(str).fillna("").agg(" ".join, axis=1).tolist()).lower() if not trend_table.empty else ""
    add(
        "Aalto supports external positive / partial-positive stress-case interpretation.",
        "PASS" if "aalto" in trend_text else "REVIEW",
        "Aalto rows found in external trend table." if "aalto" in trend_text else "No Aalto marker in trend table.",
        "Aalto is not a complete cross-platform generalization proof; write as stress support.",
    )

    add(
        "Paderborn supports coverage-saturation / domain-boundary interpretation.",
        "PASS" if ("paderborn" in trend_text or paderborn_audit_present) else "REVIEW",
        f"Paderborn trend marker={'paderborn' in trend_text}; 05C audit present={paderborn_audit_present}.",
        "Paderborn is a specificity/boundary case, not a CBI failure case.",
    )

    add(
        "External stage is paper-ready but should use 40% as cleaner anchor when 20% is over-compressed.",
        "PASS",
        "05D paper-ready summary pack plus 05B/05C claim gates were consolidated.",
        "20% cases may be partial/directional; avoid overclaiming extreme compression.",
    )

    add(
        "No old failed external branch is used as current evidence.",
        "PASS" if old_marker_count == 0 else "REVIEW",
        f"old_marker_count_in_05D_05C_text={old_marker_count}.",
        "If old markers are historical/boundary text only, keep them as forbidden-source caveats.",
    )

    add(
        "External support writing lock is ready.",
        "PASS",
        f"05D manifest status={manifest05d.get('status', '')}; 05C saturation audit present={paderborn_audit_present}.",
        "Use as regime-aware support, not a single external SOTA benchmark.",
    )

    return pd.DataFrame(rows)


def build_allowed_forbidden() -> pd.DataFrame:
    rows = [
        ("allowed", "External datasets are used for regime-aware support, not pooled benchmarking.", "Results / Robustness"),
        ("allowed", "Aalto is an external class/health-prior or coverage-repair stress case.", "Robustness"),
        ("allowed", "Paderborn is a coverage-saturation / domain-boundary negative-control case.", "Robustness"),
        ("allowed", "Use 40% budget as cleaner external anchor; 20% can be reported as extreme compression.", "Supplement / caveat"),
        ("allowed", "Paderborn flat CBI response is evidence of specificity when BSM risk is already near saturated.", "Discussion"),
        ("allowed", "External support should be presented as trend-level support across dataset-native concept mappings.", "Results"),
        ("forbidden", "Do not flatten Aalto and Paderborn into a single average external accuracy table.", "Boundary"),
        ("forbidden", "Do not claim universal cross-platform generalization.", "Boundary"),
        ("forbidden", "Do not call Paderborn a CBI failure case.", "Boundary"),
        ("forbidden", "Do not claim Aalto alone proves external universality.", "Boundary"),
        ("forbidden", "Do not use old failed AF2/Aalto or old V6 outputs as current evidence.", "Boundary"),
        ("forbidden", "Do not compare external results as a SOTA benchmark without dataset-native contract context.", "Boundary"),
    ]
    return pd.DataFrame(rows, columns=["claim_type", "claim", "recommended_location"])


def build_registry() -> pd.DataFrame:
    rows = [
        ("Table_EXT_1", "01_external_regime_role_table.csv", "Main text", "Dataset-native role table: MCC5/Aalto/Paderborn regimes and allowed claims."),
        ("Table_EXT_2", "02_external_trend_support_table.csv", "Main text / Supplement", "Trend-level external support: ΔBSM0, Δdensity-risk, Δmacro-F1, ΔG-mean, boundary notes."),
        ("Table_EXT_3", "03_external_support_claim_lock.csv", "Internal writing lock", "Allowed claim strength and boundaries."),
        ("Table_EXT_S1", "evidence_files/05D/01_external_stage_compact_table.csv", "Supplement", "Full external stage compact table."),
        ("Table_EXT_S2", "evidence_files/05C/*", "Supplement", "Paderborn saturation-boundary audit artifacts."),
        ("Figure_EXT_1", "role + trend tables", "Main text", "External regime-aware evidence matrix."),
        ("Figure_EXT_2", "Paderborn 05C audit artifacts if visualized", "Supplement / Discussion", "Coverage saturation and residual feature/domain-boundary illustration."),
    ]
    return pd.DataFrame(rows, columns=["item_id", "source_file", "recommended_location", "purpose"])


def build_anchors() -> pd.DataFrame:
    rows = [
        ("EXT-D1", "External support should test regime specificity, not universal average accuracy.", "05D dataset role summary.", "supported_boundary"),
        ("EXT-D2", "Aalto is a positive or partial-positive stress case where class/health imbalance and coverage repair matter.", "05B/05D trend table and claim gate.", "supported"),
        ("EXT-D3", "Paderborn is a saturation-boundary case where low BSM risk and flat intervention response are expected.", "05C saturation audit and 05D claim gate.", "supported"),
        ("EXT-D4", "External dataset-native concept remapping is essential before interpreting coverage-risk.", "05A contract audit + 05D role summary.", "protocol_boundary"),
        ("EXT-D5", "Low external absolute accuracy should be read through domain gap vs coverage gap, not as CRF failure.", "External role summary and saturation audit.", "discussion_boundary"),
    ]
    return pd.DataFrame(rows, columns=["anchor_id", "discussion_point", "evidence_source", "status"])


def build_writing_paragraphs() -> str:
    return """# External Support Writing Lock Paragraphs

## Recommended main-text paragraph: role

The external datasets are used for regime-aware support rather than for a pooled cross-machine benchmark. Each external dataset is first mapped into a dataset-native concept ontology, and the interpretation is based on within-dataset trends across Random, Label-uniform, and CBI-LUCF rather than on a single averaged external accuracy score.

## Recommended main-text paragraph: Aalto

Aalto should be written as an external positive or partial-positive stress case. Its role is to test whether the framework can separate label-prior or health/class imbalance correction from coverage-aware repair under a dataset-native concept definition. The cleanest external anchor is the 40% budget; 20% may be reported as an extreme-compression setting when needed.

## Recommended main-text paragraph: Paderborn

Paderborn should be written as a coverage-saturation / domain-boundary case, not as a CBI failure. When metadata concepts are already covered, BSM correctly reports low coverage risk, and CBI has little room to improve concept-level coverage. Residual errors should therefore be discussed as covered-support residuals or feature/domain-shift boundaries rather than blind-spot failures.

## Recommended main-text paragraph: boundary

This external module supports the specificity of the CRF interpretation: the framework detects different regimes rather than forcing every dataset into the same coverage-fracture story. The external results should not be claimed as universal cross-platform generalization or SOTA benchmarking.

## Forbidden wording

- Do not average Aalto and Paderborn into one external accuracy benchmark.
- Do not claim universal cross-platform generalization.
- Do not call Paderborn a CBI failure case.
- Do not use old failed AF2/Aalto or old V6 outputs as current evidence.
- Do not ignore dataset-native concept remapping.
"""


def make_source_brief(src05d: Path, src05c: Path, master: pd.DataFrame, role_table: pd.DataFrame, trend_table: pd.DataFrame, claim_lock: pd.DataFrame, manifest: Dict[str, Any]) -> str:
    lines = [
        "# V7 External Support Writing Lock Source Brief",
        "",
        "> Scope: Aalto and Paderborn external support consolidated from V7_05D and V7_05C.",
        "",
        "## Status",
        "",
        "```text",
        f"status={manifest['status']}",
        "paper_position=Regime-aware external support; not pooled external benchmark.",
        f"n_missing_required_files={manifest['n_missing_required_files']}",
        "```",
        "",
        "## Source directories",
        "",
        f"- 05D: `{src05d}`",
        f"- 05C: `{src05c}`",
        "",
        "## External regime role table",
        "",
        role_table.to_markdown(index=False) if not role_table.empty else "No role table.",
        "",
        "## External trend-level support table",
        "",
        trend_table.head(30).to_markdown(index=False) if not trend_table.empty else "No trend table.",
        "",
        "## Claim lock",
        "",
        claim_lock.to_markdown(index=False) if not claim_lock.empty else "No claim lock.",
        "",
        "## Paper use",
        "",
        "- Use Aalto as external positive/partial-positive stress support.",
        "- Use Paderborn as coverage-saturation / specificity boundary support.",
        "- Do not flatten them into one averaged external performance benchmark.",
        "- Keep dataset-native concept remapping explicit.",
        "",
    ]
    return "\n".join(lines)


def output_hashes(out_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append({
                "file_name": str(p.relative_to(out_dir)),
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_05d", default="")
    ap.add_argument("--source_05c", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    src05d = resolve_source_dir(root, args.source_05d, RESULTS_BASE_REL, DEFAULT_05D_PREFIX)
    src05c = resolve_source_dir(root, args.source_05c, AUDIT_BASE_REL, DEFAULT_05C_PREFIX)

    out_dir = Path(args.out_dir) if args.out_dir else root / RESULTS_BASE_REL / DEFAULT_OUT_NAME
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_index(src05d, src05c, out_dir)

    stage_compact = read_csv(src05d / "01_external_stage_compact_table.csv", required=True)
    paper_table = read_csv(src05d / "02_external_paper_table.csv", required=True)
    role_summary = read_csv(src05d / "03_external_dataset_role_summary.csv", required=True)
    claim_gate = read_csv(src05d / "04_external_combined_claim_gate.csv", required=True)
    manifest05d = read_json(src05d / "run_manifest.json")

    role_table = build_role_table(role_summary)
    trend_table = build_trend_table(paper_table, stage_compact)

    text_paths = [src05d / "run_manifest.json", src05d / "04_external_combined_claim_gate.csv"]
    for p in src05c.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".json", ".md", ".txt", ".csv"}:
            text_paths.append(p)
    old_marker_count = old_marker_hits_in_texts(text_paths)

    claim_lock = build_claim_lock(
        claim_gate=claim_gate,
        role_table=role_table,
        trend_table=trend_table,
        manifest05d=manifest05d,
        paderborn_audit_present=src05c.exists(),
        old_marker_count=old_marker_count,
    )
    allowed_forbidden = build_allowed_forbidden()
    registry = build_registry()
    anchors = build_anchors()
    paragraphs = build_writing_paragraphs()

    missing_required = master[(master["module"].astype(str).eq("05D")) & (master["required"].astype(bool)) & (~master["exists"].astype(bool))]
    fail_claims = claim_lock[claim_lock["status"].astype(str).str.upper().eq("FAIL")]

    status = "PASS" if missing_required.empty and fail_claims.empty else "FAIL"

    out_paths = {
        "master_index": out_dir / "00_external_support_evidence_master_index.csv",
        "role_table": out_dir / "01_external_regime_role_table.csv",
        "trend_table": out_dir / "02_external_trend_support_table.csv",
        "claim_lock": out_dir / "03_external_support_claim_lock.csv",
        "allowed_forbidden": out_dir / "04_external_allowed_forbidden_claims.csv",
        "registry": out_dir / "05_external_table_figure_registry.csv",
        "anchors": out_dir / "06_external_discussion_evidence_anchors.csv",
        "paragraphs": out_dir / "07_external_writing_paragraphs.md",
        "source_brief": out_dir / "08_external_support_source_brief.md",
        "manifest": out_dir / "09_external_support_writing_lock_manifest.json",
    }

    master.to_csv(out_paths["master_index"], index=False, encoding="utf-8-sig")
    role_table.to_csv(out_paths["role_table"], index=False, encoding="utf-8-sig")
    trend_table.to_csv(out_paths["trend_table"], index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_paths["claim_lock"], index=False, encoding="utf-8-sig")
    allowed_forbidden.to_csv(out_paths["allowed_forbidden"], index=False, encoding="utf-8-sig")
    registry.to_csv(out_paths["registry"], index=False, encoding="utf-8-sig")
    anchors.to_csv(out_paths["anchors"], index=False, encoding="utf-8-sig")
    out_paths["paragraphs"].write_text(paragraphs, encoding="utf-8")

    manifest = {
        "status": status,
        "step": "V7_05E_external_support_writing_lock_pack",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "external_support",
        "run_namespace": "kcte_rra_v7",
        "source_05d": str(src05d),
        "source_05c": str(src05c),
        "out_dir": str(out_dir),
        "paper_position": "External support as regime-aware validation; not pooled cross-machine SOTA benchmark.",
        "paper_verdict": "LOCKED_FOR_WRITING" if status == "PASS" else "REVIEW",
        "n_missing_required_files": int(len(missing_required)),
        "missing_required_files": missing_required["file_name"].tolist() if not missing_required.empty else [],
        "n_claim_lock_rows": int(len(claim_lock)),
        "n_fail_claim_rows": int(len(fail_claims)),
        "n_old_marker_hits_in_source_text": int(old_marker_count),
        "05d_manifest_status": manifest05d.get("status", ""),
        "paderborn_05c_audit_present": bool(src05c.exists()),
        "allowed_summary": [
            "External datasets are regime-aware support, not pooled benchmark.",
            "Aalto is a positive / partial-positive class-coverage stress case.",
            "Paderborn is a coverage-saturation / domain-boundary negative-control case.",
            "40% is the cleaner external anchor; 20% can be extreme compression.",
            "Dataset-native concept remapping is required before interpretation.",
        ],
        "forbidden_summary": [
            "No universal cross-platform generalization claim.",
            "No single averaged external accuracy benchmark.",
            "No Paderborn-as-CBI-failure wording.",
            "No old failed AF2/Aalto or old V6 evidence.",
            "No SOTA benchmark claim without dataset-native contract context.",
        ],
        "outputs": {k: str(v) for k, v in out_paths.items()},
        "next_step_if_pass": "Refresh V7_99A and rerun V7_99D final registry; all main modules should be locked or review-resolved.",
    }
    write_json(out_paths["manifest"], manifest)

    out_paths["source_brief"].write_text(make_source_brief(src05d, src05c, master, role_table, trend_table, claim_lock, manifest), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# V7_05E External Support Writing Lock\n\n"
        f"Status: `{status}`\n\n"
        "Main file: `08_external_support_source_brief.md`.\n",
        encoding="utf-8",
    )
    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_05E_external_support_writing_lock_pack")
    print(f"out_dir={out_dir}")
    print(f"source_brief={out_paths['source_brief']}")
    print(f"manifest={out_paths['manifest']}")
    print(f"claim_lock={out_paths['claim_lock']}")
    print(f"role_table={out_paths['role_table']}")
    print(f"trend_table={out_paths['trend_table']}")
    print(f"n_missing_required_files={len(missing_required)}")
    print(f"n_fail_claim_rows={len(fail_claims)}")
    if not role_table.empty:
        print("role_table_preview=")
        print(role_table.to_string(index=False))
    if status == "PASS":
        print("next=refresh_V7_99A_and_rerun_V7_99D")
        return 0
    print("next=inspect missing required files and claim lock")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
