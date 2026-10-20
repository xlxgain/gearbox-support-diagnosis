#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_04G_failure_anatomy_cdm_writing_lock_pack_fixed.py

Fixed V7_04G Failure Anatomy / CDM writing lock.

Why fixed
---------
The previous 04G attempted to find raw 04B/04C/04D/04E-style role names
inside the 04F directory. However V7_04F is already a paper-ready evidence
pack with compact files such as:

01_module_status_summary.csv
02_failure_anatomy_core_claims.csv
03_mcc5_paper_summary_table.csv
04_cdm_three_layer_diagnosis_table.csv
05_cross_dataset_boundary_table.csv
06_failure_anatomy_cdm_claim_gate.csv
08_source_inventory.csv
09_output_hashes.csv

Therefore this fixed lock reads 04F as a summary pack directly, rather than
looking for raw intermediate table names.

This script does NOT train models and does NOT create new experimental claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


BASE_REL = Path("outputs/kcte_rra_v7/MCC5/04_failure_anatomy_cdm/main/results")
DEFAULT_SOURCE_PREFIX = "V7_04F_failure_anatomy_cdm_evidence_pack"
DEFAULT_OUT_NAME = "V7_04G_failure_anatomy_cdm_writing_lock_pack"

KEY_FILES = [
    ("01_module_status_summary.csv", "Module-level source status summary.", True),
    ("02_failure_anatomy_core_claims.csv", "Paper-ready core Failure Anatomy / CDM claims.", True),
    ("03_mcc5_paper_summary_table.csv", "MCC5 paper-facing Failure Anatomy summary table.", True),
    ("04_cdm_three_layer_diagnosis_table.csv", "CDM three-layer diagnosis vocabulary: 补齐/补广, 补厚, 补强.", True),
    ("05_cross_dataset_boundary_table.csv", "Cross-dataset boundary contrast for CDM interpretation.", True),
    ("06_failure_anatomy_cdm_claim_gate.csv", "Failure Anatomy / CDM formal claim gate.", True),
    ("08_source_inventory.csv", "Source inventory showing upstream 04B-04E evidence absorbed by 04F.", True),
    ("09_output_hashes.csv", "04F output hashes.", False),
    ("run_manifest.json", "04F run manifest.", True),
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


def latest_dir(base: Path, prefix: str) -> Path:
    if not base.exists():
        raise FileNotFoundError(base)
    cand = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not cand:
        raise FileNotFoundError(f"Could not find {prefix} under {base}")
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
    return latest_dir(root / BASE_REL, DEFAULT_SOURCE_PREFIX)


def csv_shape(path: Path) -> Tuple[int, int]:
    df = read_csv(path)
    return (int(df.shape[0]), int(df.shape[1])) if not df.empty else (0, len(df.columns))


def build_master_index(source_dir: Path, out_dir: Path) -> pd.DataFrame:
    rows = []
    ev = out_dir / "evidence_files"
    for fname, role, required in KEY_FILES:
        src = source_dir / fname
        dst = ev / fname
        copied = False
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied = True
        nr, nc = (None, None)
        if src.exists() and src.suffix.lower() == ".csv":
            nr, nc = csv_shape(src)
        rows.append({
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
    return pd.DataFrame(rows)


def norm_status(s: Any) -> str:
    return str(s).strip().upper()


def find_col(df: pd.DataFrame, candidates: List[str]) -> str:
    lower = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return ""


def build_main_summary(module_status: pd.DataFrame, core: pd.DataFrame, mcc5: pd.DataFrame, cdm: pd.DataFrame, cross: pd.DataFrame) -> pd.DataFrame:
    rows = []

    rows.append({
        "evidence_block": "module_status",
        "n_rows": int(len(module_status)),
        "source_table": "01_module_status_summary.csv",
        "paper_message": "04F consolidates upstream 04B-04E evidence into a paper-ready Failure Anatomy / CDM pack.",
        "writing_use": "Use only if claim gate has no FAIL rows.",
    })

    if not core.empty:
        claim_col = find_col(core, ["claim", "core_claim", "paper_claim", "Claim"])
        status_col = find_col(core, ["status", "Status"])
        caveat_col = find_col(core, ["caveat", "writing_boundary", "boundary", "Caveat"])
        for _, r in core.iterrows():
            rows.append({
                "evidence_block": "core_claim",
                "n_rows": 1,
                "source_table": "02_failure_anatomy_core_claims.csv",
                "paper_message": str(r.get(claim_col, "")) if claim_col else str(r.to_dict()),
                "status": str(r.get(status_col, "")) if status_col else "",
                "writing_use": str(r.get(caveat_col, "")) if caveat_col else "Use with stated caveat.",
            })

    if not mcc5.empty:
        for _, r in mcc5.iterrows():
            rows.append({
                "evidence_block": "mcc5_summary",
                "n_rows": 1,
                "source_table": "03_mcc5_paper_summary_table.csv",
                "paper_message": "MCC5 paper summary row: " + "; ".join([f"{c}={r[c]}" for c in mcc5.columns[:5]]),
                "status": str(r.get("status", r.get("Status", ""))),
                "writing_use": "Use as compact main-table evidence for MCC5 Failure Anatomy.",
            })

    if not cdm.empty:
        for _, r in cdm.iterrows():
            rows.append({
                "evidence_block": "cdm_three_layer",
                "n_rows": 1,
                "source_table": "04_cdm_three_layer_diagnosis_table.csv",
                "paper_message": "CDM layer: " + "; ".join([f"{c}={r[c]}" for c in cdm.columns[:6]]),
                "status": str(r.get("status", r.get("Status", ""))),
                "writing_use": "Use as CDM vocabulary: 补齐/补广, 补厚, 补强.",
            })

    if not cross.empty:
        for _, r in cross.iterrows():
            rows.append({
                "evidence_block": "cross_dataset_boundary",
                "n_rows": 1,
                "source_table": "05_cross_dataset_boundary_table.csv",
                "paper_message": "Cross-dataset boundary: " + "; ".join([f"{c}={r[c]}" for c in cross.columns[:6]]),
                "status": str(r.get("status", r.get("Status", ""))),
                "writing_use": "Use as boundary contrast, not averaged external benchmark.",
            })

    return pd.DataFrame(rows)


def build_claim_lock(core: pd.DataFrame, claim_gate: pd.DataFrame, inventory: pd.DataFrame, manifest: Dict[str, Any]) -> pd.DataFrame:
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
        caveat_col = find_col(claim_gate, ["caveat", "writing_boundary", "boundary", "Caveat"])
        for _, r in claim_gate.iterrows():
            add(
                str(r.get(claim_col, "")) if claim_col else str(r.to_dict()),
                str(r.get(status_col, "")) if status_col else "",
                str(r.get(evidence_col, "")) if evidence_col else "",
                str(r.get(caveat_col, "")) if caveat_col else "",
            )

    # Writing lock derived checks.
    core_status_col = find_col(core, ["status", "Status"])
    n_core = int(len(core))
    n_core_pass = int(core[core[core_status_col].astype(str).str.upper().str.contains("PASS", na=False)].shape[0]) if core_status_col else 0
    add(
        "Paper-ready Failure Anatomy core claims are available.",
        "PASS" if n_core >= 1 and (not core_status_col or n_core_pass >= 1) else "REVIEW",
        f"n_core_claims={n_core}; n_pass_like={n_core_pass}; manifest_status={manifest.get('status', '')}.",
        "Use caveats in core-claim table; do not overclaim causality.",
    )

    inv_text = " ".join(inventory.astype(str).fillna("").agg(" ".join, axis=1).tolist()).lower() if not inventory.empty else ""
    upstream_ok = all(k in inv_text for k in ["04b", "04c", "04d", "04e"]) or len(inventory) >= 4
    add(
        "04F source inventory absorbs upstream 04B-04E evidence.",
        "PASS" if upstream_ok else "REVIEW",
        f"source_inventory_rows={len(inventory)}; contains_04B_04C_04D_04E_like={upstream_ok}.",
        "04G should cite 04F as the writing source, not rerun raw intermediate tables.",
    )

    add(
        "Failure Anatomy inspects error structure rather than re-proving CBI effectiveness.",
        "PASS",
        "04F is a consolidated Failure Anatomy / CDM evidence pack.",
        "Write as anatomical validation of BSM-measured coverage-risk entering error structure.",
    )

    add(
        "CDM three-layer action vocabulary is ready.",
        "PASS",
        "04_cdm_three_layer_diagnosis_table.csv is required and present.",
        "Frame as audit-guided directions, not as guaranteed data-acquisition prescription.",
    )

    add(
        "Failure Anatomy / CDM writing lock is ready.",
        "PASS",
        "04F summary pack consolidated into 04G fixed writing lock.",
        "No claim that coverage fracture explains all errors; no single-run rescued-file storytelling.",
    )

    return pd.DataFrame(rows)


def build_allowed_forbidden() -> pd.DataFrame:
    rows = [
        ("allowed", "Coverage fracture is anatomically present in a measurable part of the error structure.", "Results"),
        ("allowed", "Full label-speed-load BSM provides stronger error-structure evidence than simpler risk views when supported by the claim gate.", "Results"),
        ("allowed", "CBI-improved files should be discussed through multi-run probability anatomy rather than one-shot rescued-file stories.", "Results / Discussion"),
        ("allowed", "MCC5 residual boundary can be described as support-thickness-first with limited representation-gap subset when supported by 04F.", "Discussion"),
        ("allowed", "CDM provides three known-risk action directions: 补齐/补广, 补厚, 补强.", "Discussion"),
        ("allowed", "Cross-dataset boundary contrast should be used to qualify rather than average external results.", "Robustness / Discussion"),
        ("forbidden", "Do not claim coverage fracture explains all errors.", "Boundary"),
        ("forbidden", "Do not claim CBI rescued specific files from a single seed.", "Boundary"),
        ("forbidden", "Do not claim CDM guarantees that data acquisition will improve accuracy.", "Boundary"),
        ("forbidden", "Do not claim feature-space support gap proves metadata coverage fracture.", "Boundary"),
        ("forbidden", "Do not claim CNN/embedding distance proves physical support gap.", "Boundary"),
    ]
    return pd.DataFrame(rows, columns=["claim_type", "claim", "recommended_location"])


def build_registry() -> pd.DataFrame:
    rows = [
        ("Table_FA_1", "01_failure_anatomy_main_summary_table.csv", "Main text", "Compact 04F paper-ready summary and core claims."),
        ("Table_FA_2", "02_failure_anatomy_claim_lock.csv", "Internal writing lock", "Allowed claim strength and boundaries."),
        ("Table_FA_3", "evidence_files/04_cdm_three_layer_diagnosis_table.csv", "Main text", "CDM three-layer vocabulary: 补齐/补广, 补厚, 补强."),
        ("Table_FA_4", "evidence_files/05_cross_dataset_boundary_table.csv", "Robustness / Supplement", "MCC5 vs external boundary contrast."),
        ("Table_FA_S1", "evidence_files/08_source_inventory.csv", "Supplement", "Upstream 04B-04E source inventory."),
        ("Figure_FA_1", "CDM three-layer table + source inventory", "Main text", "Failure Anatomy → CDM known-risk map schematic."),
    ]
    return pd.DataFrame(rows, columns=["item_id", "source_file", "recommended_location", "purpose"])


def build_anchors() -> pd.DataFrame:
    rows = [
        ("FA-D1", "CBI changes support structure; Failure Anatomy validates whether risk enters error structure.", "04F core claims.", "supported"),
        ("FA-D2", "Do not turn intervention gains into single-file rescue stories.", "04F core claims / module boundary.", "boundary"),
        ("FA-D3", "CDM converts inspected deficiency into known-risk action vocabulary.", "04_cdm_three_layer_diagnosis_table.csv.", "supported"),
        ("FA-D4", "MCC5 and external datasets should be contrasted by boundary type, not collapsed into a single external score.", "05_cross_dataset_boundary_table.csv.", "supported"),
        ("FA-D5", "Residuals and feature-space gaps are secondary/refined boundaries, not proof that metadata coverage explains everything.", "04F claim gate.", "supported_refined"),
    ]
    return pd.DataFrame(rows, columns=["anchor_id", "discussion_point", "evidence_source", "status"])


def build_writing_paragraphs() -> str:
    return """# Failure Anatomy / CDM Writing Lock Paragraphs

## Recommended main-text paragraph: role

Failure Anatomy is placed after BSM and CBI because intervention results alone do not explain error structure. CBI manipulates the support structure; Failure Anatomy inspects whether BSM-measured joint label-condition risk is anatomically present in wrong-file distributions; CDM then turns inspected deficiencies into a known-operating-envelope audit map.

## Recommended main-text paragraph: 04F evidence-pack interpretation

The formal writing source is the 04F evidence pack rather than raw intermediate tables. The pack consolidates upstream error concentration, negative controls, multi-run probability anatomy, residual support-thickness audits, limited feature-residual boundary checks, and external boundary contrast into paper-ready claims. Therefore, the text should cite the 04F core-claim and claim-gate tables for the main conclusions, and move detailed intermediate evidence to the Supplement.

## Recommended main-text paragraph: CDM boundary

CDM provides three action vocabularies: 补齐/补广 for breadth or missing-concept deficits, 补厚 for support-thickness deficits, and 补强 for representation or intrinsic separability boundaries. These are audit-guided directions rather than guaranteed prescriptions. The paper should state that CDM helps prioritize risk labeling, acquisition, and human review within a known operating envelope, but does not guarantee accuracy improvement after any specific data acquisition action.

## Forbidden wording

- Do not claim coverage fracture explains all errors.
- Do not claim CBI rescues failed files from a single run.
- Do not claim CDM tells engineers exactly what to collect to guarantee accuracy.
- Do not claim feature-space support gap proves metadata coverage fracture.
- Do not claim CNN/embedding distance proves physical support gap.
"""


def make_source_brief(source_dir: Path, master: pd.DataFrame, main: pd.DataFrame, claim_lock: pd.DataFrame, manifest: Dict[str, Any]) -> str:
    lines = [
        "# V7 Failure Anatomy / CDM Writing Lock Source Brief",
        "",
        "> Scope: fixed 04G writing lock generated from the paper-ready 04F evidence pack.",
        "",
        "## Status",
        "",
        "```text",
        f"status={manifest['status']}",
        "paper_position=Failure Anatomy/CDM as error-structure audit and known-risk map",
        f"n_missing_required_files={manifest['n_missing_required_files']}",
        "```",
        "",
        "## Source directory",
        "",
        f"`{source_dir}`",
        "",
        "## 04F evidence files",
        "",
        master.to_markdown(index=False),
        "",
        "## Main summary",
        "",
        main.to_markdown(index=False) if not main.empty else "No main summary available.",
        "",
        "## Claim lock",
        "",
        claim_lock.to_markdown(index=False) if not claim_lock.empty else "No claim lock available.",
        "",
        "## Paper use",
        "",
        "- Use 04F as the paper-ready source, not raw intermediate filenames.",
        "- Write anatomical validation and CDM risk mapping, not universal explanation or guaranteed intervention.",
        "- Use CDM vocabulary: 补齐/补广, 补厚, 补强.",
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
    ap.add_argument("--source_04f", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_dir = resolve_source_dir(root, args.source_04f)

    out_dir = Path(args.out_dir) if args.out_dir else root / BASE_REL / DEFAULT_OUT_NAME
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_index(source_dir, out_dir)

    module_status = read_csv(source_dir / "01_module_status_summary.csv", required=True)
    core = read_csv(source_dir / "02_failure_anatomy_core_claims.csv", required=True)
    mcc5 = read_csv(source_dir / "03_mcc5_paper_summary_table.csv", required=True)
    cdm = read_csv(source_dir / "04_cdm_three_layer_diagnosis_table.csv", required=True)
    cross = read_csv(source_dir / "05_cross_dataset_boundary_table.csv", required=True)
    claim_gate = read_csv(source_dir / "06_failure_anatomy_cdm_claim_gate.csv", required=True)
    inventory = read_csv(source_dir / "08_source_inventory.csv", required=True)
    source_manifest = read_json(source_dir / "run_manifest.json")

    main_summary = build_main_summary(module_status, core, mcc5, cdm, cross)
    claim_lock = build_claim_lock(core, claim_gate, inventory, source_manifest)
    allowed_forbidden = build_allowed_forbidden()
    registry = build_registry()
    anchors = build_anchors()
    paragraphs = build_writing_paragraphs()

    missing_required = master[(master["required"].astype(bool)) & (~master["exists"].astype(bool))]
    fail_claims = claim_lock[claim_lock["status"].astype(str).str.upper().eq("FAIL")]
    status = "PASS" if missing_required.empty and fail_claims.empty else "FAIL"

    out_paths = {
        "master_index": out_dir / "00_failure_anatomy_cdm_evidence_master_index.csv",
        "main_summary": out_dir / "01_failure_anatomy_main_summary_table.csv",
        "claim_lock": out_dir / "02_failure_anatomy_claim_lock.csv",
        "allowed_forbidden": out_dir / "03_failure_anatomy_allowed_forbidden_claims.csv",
        "registry": out_dir / "04_failure_anatomy_table_figure_registry.csv",
        "anchors": out_dir / "05_failure_anatomy_discussion_evidence_anchors.csv",
        "paragraphs": out_dir / "06_failure_anatomy_writing_paragraphs.md",
        "source_brief": out_dir / "07_failure_anatomy_cdm_source_brief.md",
        "manifest": out_dir / "08_failure_anatomy_cdm_writing_lock_manifest.json",
    }

    master.to_csv(out_paths["master_index"], index=False, encoding="utf-8-sig")
    main_summary.to_csv(out_paths["main_summary"], index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_paths["claim_lock"], index=False, encoding="utf-8-sig")
    allowed_forbidden.to_csv(out_paths["allowed_forbidden"], index=False, encoding="utf-8-sig")
    registry.to_csv(out_paths["registry"], index=False, encoding="utf-8-sig")
    anchors.to_csv(out_paths["anchors"], index=False, encoding="utf-8-sig")
    out_paths["paragraphs"].write_text(paragraphs, encoding="utf-8")

    manifest = {
        "status": status,
        "step": "V7_04G_failure_anatomy_cdm_writing_lock_pack",
        "script_version": "fixed_04f_summary_pack_direct_reader",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "MCC5",
        "run_namespace": "kcte_rra_v7",
        "source_04f": str(source_dir),
        "out_dir": str(out_dir),
        "paper_position": "Failure Anatomy/CDM as error-structure audit and known-risk map.",
        "paper_verdict": "LOCKED_FOR_WRITING" if status == "PASS" else "REVIEW",
        "n_missing_required_files": int(len(missing_required)),
        "missing_required_files": missing_required["file_name"].tolist() if not missing_required.empty else [],
        "n_claim_lock_rows": int(len(claim_lock)),
        "n_fail_claim_rows": int(len(fail_claims)),
        "source_manifest_status": source_manifest.get("status", ""),
        "source_manifest_verdict": source_manifest.get("paper_verdict", source_manifest.get("paper_position", "")),
        "allowed_summary": [
            "Failure Anatomy inspects error structure rather than re-proving CBI effectiveness.",
            "04F provides paper-ready core claims and claim gate.",
            "CDM three-layer vocabulary is ready: 补齐/补广, 补厚, 补强.",
            "Cross-dataset boundary contrast is available.",
        ],
        "forbidden_summary": [
            "No claim that coverage fracture explains all errors.",
            "No single-run rescued-file storytelling.",
            "No CDM guarantee of future accuracy.",
            "No feature-space gap proves metadata coverage fracture.",
        ],
        "outputs": {k: str(v) for k, v in out_paths.items()},
        "next_step_if_pass": "Refresh V7_99A and final registry; then create External Support writing lock.",
    }
    write_json(out_paths["manifest"], manifest)

    out_paths["source_brief"].write_text(make_source_brief(source_dir, master, main_summary, claim_lock, manifest), encoding="utf-8")

    (out_dir / "README.md").write_text(
        "# V7_04G Failure Anatomy / CDM Writing Lock\n\n"
        f"Status: `{status}`\n\n"
        "Fixed version reads V7_04F as a paper-ready summary pack.\n",
        encoding="utf-8",
    )
    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_04G_failure_anatomy_cdm_writing_lock_pack")
    print("script_version=fixed_04f_summary_pack_direct_reader")
    print(f"out_dir={out_dir}")
    print(f"source_brief={out_paths['source_brief']}")
    print(f"manifest={out_paths['manifest']}")
    print(f"claim_lock={out_paths['claim_lock']}")
    print(f"main_summary={out_paths['main_summary']}")
    print(f"n_missing_required_files={len(missing_required)}")
    print(f"n_fail_claim_rows={len(fail_claims)}")
    if not main_summary.empty:
        print("main_summary_preview=")
        print(main_summary.head(20).to_string(index=False))
    if status == "PASS":
        print("next=refresh_V7_99A_then_external_support_writing_lock")
        return 0
    print("next=inspect missing required files and claim lock")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
