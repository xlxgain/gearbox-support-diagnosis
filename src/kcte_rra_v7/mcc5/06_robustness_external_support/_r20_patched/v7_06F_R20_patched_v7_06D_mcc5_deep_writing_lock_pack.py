#!/usr/bin/env python
# -*- coding: utf-8 -*-
# AUTO-GENERATED R20 PATCHED COPY from v7_06D_mcc5_deep_writing_lock_pack.py
# Generated at 2026-05-20 21:52:56
# Original scripts are not edited.

# -*- coding: utf-8 -*-
"""
V7_06D_R20_mcc5_deep_writing_lock_pack.py

Purpose
-------
Build a no-retrain writing-lock/evidence pack for the V7 MCC5 raw-signal deep stress-test chain.
It consolidates V7_06A, V7_06B and V7_06C outputs into paper-facing tables,
claim boundaries, Discussion anchors, and a reproducible manifest.

This script does NOT train models and does NOT create new scientific claims. It locks what can
and cannot be written from the existing deep stress-test evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


RESULTS_ROOT_REL = Path("outputs") / "kcte_rra_v7" / "MCC5" / "06_robustness_external_support" / "main" / "results"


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


def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    try:
        if path.stat().st_size == 0:
            if required:
                raise pd.errors.EmptyDataError(f"Required CSV is empty: {path}")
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
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_path(root: Path, p: str | Path | None) -> Optional[Path]:
    if p is None or str(p).strip() == "":
        return None
    q = Path(p)
    if not q.is_absolute():
        q = root / q
    return q.resolve()


def newest_matching_dir(base: Path, contains: str) -> Optional[Path]:
    if not base.exists():
        return None
    cands = [p for p in base.iterdir() if p.is_dir() and contains in p.name]
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def detect_sources(root: Path, source_06a: str, source_06b: str, source_06c: str) -> Dict[str, Path]:
    base = root / RESULTS_ROOT_REL
    src06a = normalize_path(root, source_06a) or newest_matching_dir(base, "V7_06A_mcc5_rawsignal_cnn_stress_test")
    src06b = normalize_path(root, source_06b) or newest_matching_dir(base, "V7_06B_R20_mcc5_deep_bsm_anatomy_pack")
    src06c = normalize_path(root, source_06c) or newest_matching_dir(base, "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit")
    missing = {k: v for k, v in {"06A": src06a, "06B": src06b, "06C": src06c}.items() if v is None or not v.exists()}
    if missing:
        raise FileNotFoundError(f"Could not detect required source dirs: {missing}. Pass --source_06a/--source_06b/--source_06c explicitly.")
    return {"06A": src06a, "06B": src06b, "06C": src06c}


def load_inputs(src: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    return {
        "metrics": read_csv(src["06A"] / "08_filelevel_metrics_by_run.csv"),
        "summary": read_csv(src["06A"] / "13_deep_bsm_reliability_summary.csv"),
        "claim_gate_06a": read_csv(src["06A"] / "16_deep_claim_gate.csv", required=False),
        "tradeoff": read_csv(src["06B"] / "03_deep_breadth_density_tradeoff.csv"),
        "zero_run": read_csv(src["06B"] / "04B_deep_zero_recall_run_summary.csv"),
        "arch_interaction": read_csv(src["06B"] / "05B_deep_architecture_interaction_summary.csv"),
        "claim_refinement": read_csv(src["06B"] / "07_deep_claim_refinement.csv"),
        "stress_map": read_csv(src["06C"] / "05_deep_stress_response_map.csv"),
        "discussion_anchors": read_csv(src["06C"] / "07_deep_discussion_evidence_anchors.csv"),
        "claim_boundary": read_csv(src["06C"] / "08_deep_claim_boundary_table.csv"),
    }


def fail_if_hard_gate_bad(dfs: Dict[str, pd.DataFrame]) -> List[str]:
    problems: List[str] = []
    metrics = dfs["metrics"]
    if metrics.empty:
        problems.append("08_filelevel_metrics_by_run.csv is empty")
    elif "status" in metrics.columns and (metrics["status"].astype(str) != "PASS").any():
        problems.append("Some 06A metric rows are not PASS")
    if "n_test_rows_used" in metrics.columns:
        max_test = pd.to_numeric(metrics["n_test_rows_used"], errors="coerce").fillna(0).max()
        if int(max_test) != 0:
            problems.append(f"n_test_rows_used max={max_test}, expected 0")
    claim_gate = dfs.get("claim_gate_06a", pd.DataFrame())
    if not claim_gate.empty and {"claim", "status"}.issubset(claim_gate.columns):
        hard_fail = claim_gate[(claim_gate["status"].astype(str) == "FAIL")]
        if len(hard_fail):
            problems.append(f"Inherited 06A claim gate has FAIL rows: {hard_fail['claim'].astype(str).tolist()}")
    boundary = dfs["claim_boundary"]
    if {"claim", "status"}.issubset(boundary.columns):
        hard_fail = boundary[(boundary["status"].astype(str) == "FAIL")]
        if len(hard_fail):
            problems.append(f"06C boundary table has FAIL rows: {hard_fail['claim'].astype(str).tolist()}")
    return problems


def build_main_table(summary: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "architecture", "protocol", "fraction", "budget", "n_repeats",
        "file_acc_mean", "file_acc_std", "file_macro_f1_mean", "file_macro_f1_std",
        "file_balanced_acc_mean", "file_gmean_mean", "file_min_recall_mean",
        "n_wrong_files_mean", "n_wrong_files_std",
        "bsm0_rate", "lowcov_le1_rate", "lowcov_le2_rate", "support_ge3_rate",
        "same_concept_support_mean", "density_bsm_alpha_1p0_mean",
        "metadata_support_saturation_t3_mean", "metadata_support_gap_to_t3_mean",
    ]
    out = summary[[c for c in keep if c in summary.columns]].copy()
    if out.empty:
        return out
    out["paper_role"] = out["protocol"].map({
        "random_budget": "natural small-file risk reference",
        "label_uniform_random": "class-balance control",
        "cbi_lucf_v1": "coverage-controlled probe",
    }).fillna("supporting protocol")
    out["interpretation_note"] = np.where(
        out["protocol"].astype(str).eq("cbi_lucf_v1"),
        "CBI row: use to show blind-spot removal/density-risk reduction and average reliability response; do not claim G-mean is solved.",
        "Baseline/control row: use as reference for coverage-risk and reliability deltas.",
    )
    return out.sort_values(["architecture", "protocol"]).reset_index(drop=True)


def build_claim_lock(dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    boundary = dfs["claim_boundary"].copy()
    refinement = dfs["claim_refinement"].copy()
    if not boundary.empty:
        for _, r in boundary.iterrows():
            rows.append({
                "claim_source": "06C_claim_boundary",
                "claim": r.get("claim", ""),
                "status": r.get("status", ""),
                "detail": r.get("detail", ""),
                "writing_action": _writing_action(str(r.get("status", "")), str(r.get("claim", ""))),
            })
    if not refinement.empty:
        for _, r in refinement.iterrows():
            rows.append({
                "claim_source": "06B_claim_refinement",
                "claim": r.get("claim", ""),
                "status": r.get("status", ""),
                "detail": r.get("detail", ""),
                "writing_action": _writing_action(str(r.get("status", "")), str(r.get("claim", ""))),
            })
    return pd.DataFrame(rows)


def _writing_action(status: str, claim: str) -> str:
    s = status.upper()
    c = claim.lower()
    if s == "PASS":
        return "allowed in main text with bounded wording"
    if s in {"OBSERVED", "REVIEW"}:
        return "allowed as anatomy/discussion observation; avoid method claim"
    if "paper_verdict" in c or "paper_position" in c:
        return "use as section-level positioning statement"
    return "do not use as strong claim"


def build_allowed_forbidden_claims() -> pd.DataFrame:
    rows = [
        {
            "category": "allowed",
            "claim": "The raw-signal CNN/TinyResNet experiment is an architecture-level stress test, not a neural-network benchmark.",
            "where_to_write": "Robustness 6.x method/setup paragraph",
            "evidence_anchor": "06A clean protocol gate; 06C paper_position",
        },
        {
            "category": "allowed",
            "claim": "CBI eliminates complete blind spots and reduces density-risk under raw-signal neural models.",
            "where_to_write": "Robustness 6.x result paragraph",
            "evidence_anchor": "06B tradeoff table; 06C D1",
        },
        {
            "category": "allowed",
            "claim": "Average file-level reliability improves under CBI for both TinyCNN and TinyResNet, especially macro-F1, balanced accuracy, and wrong-file count.",
            "where_to_write": "Robustness main result table text",
            "evidence_anchor": "06A summary; 06B tradeoff table",
        },
        {
            "category": "allowed",
            "claim": "Coverage indicators are not interchangeable: breadth repair can coexist with adverse thickness movement under fixed budget.",
            "where_to_write": "Robustness anatomy paragraph / Discussion",
            "evidence_anchor": "06B breadth-density tradeoff; 06C D2",
        },
        {
            "category": "allowed",
            "claim": "Average reliability improvement can coexist with persistent zero-recall label floors under small-file raw-signal neural learning.",
            "where_to_write": "Robustness anatomy paragraph / Discussion",
            "evidence_anchor": "06C stress response map; D3",
        },
        {
            "category": "allowed",
            "claim": "TinyResNet improves average metrics over TinyCNN but does not automatically remove tail-recall failures.",
            "where_to_write": "Robustness architecture interaction paragraph",
            "evidence_anchor": "06B/06C architecture interaction",
        },
        {
            "category": "outlook_only",
            "claim": "BSM may serve as a future navigation signal for group-robust losses, hard-concept thickening, and deficit-guided physical/generative supervision.",
            "where_to_write": "Discussion/Future outlook only",
            "evidence_anchor": "06C D5",
        },
        {
            "category": "forbidden",
            "claim": "The paper proposes a new deep-learning architecture or deep diagnostic method.",
            "where_to_write": "nowhere",
            "evidence_anchor": "not supported",
        },
        {
            "category": "forbidden",
            "claim": "CBI fully solves neural zero-recall/tail-class collapse.",
            "where_to_write": "nowhere",
            "evidence_anchor": "contradicted by 06B/06C zero-recall evidence",
        },
        {
            "category": "forbidden",
            "claim": "TinyResNet solves weak-class reliability failures.",
            "where_to_write": "nowhere",
            "evidence_anchor": "contradicted by architecture tail-floor evidence",
        },
        {
            "category": "forbidden",
            "claim": "BSM-guided GAN/PINN/group-DRO has been validated in this paper.",
            "where_to_write": "nowhere",
            "evidence_anchor": "outlook only; not implemented",
        },
        {
            "category": "forbidden",
            "claim": "The CNN experiment proves universal robustness or SOTA performance.",
            "where_to_write": "nowhere",
            "evidence_anchor": "not a benchmark; external scope limited",
        },
    ]
    return pd.DataFrame(rows)


def build_table_figure_registry() -> pd.DataFrame:
    rows = [
        {
            "item_id": "Table 6.x-Deep-1",
            "item_type": "main_table",
            "title": "Raw-signal CNN stress-test results under Random, Label-uniform, and CBI",
            "source_file": "01_deep_main_result_table.csv",
            "recommended_location": "Robustness and External Support",
            "main_message": "CBI reduces BSM0/density-risk and improves average file-level reliability for both TinyCNN and TinyResNet.",
            "keep_in_main": "YES",
        },
        {
            "item_id": "Table 6.x-Deep-2",
            "item_type": "main_or_supp_table",
            "title": "Breadth-density trade-off under raw-signal neural stress test",
            "source_file": "02_deep_breadth_density_tradeoff_table.csv",
            "recommended_location": "Robustness result/anatomy paragraph or Supplement",
            "main_message": "CBI blind-spot repair coexists with adverse thickness metrics under fixed budget.",
            "keep_in_main": "YES if space; otherwise Supplement with text summary",
        },
        {
            "item_id": "Figure 6.x-Deep-1",
            "item_type": "figure_plan",
            "title": "Deep stress-response map: coverage-risk, recall floor, and architecture interaction",
            "source_file": "03_deep_tail_floor_response_map.csv",
            "recommended_location": "Robustness or Supplement",
            "main_message": "Zero-recall tail floor persists mainly in health/miss_teeth despite average improvements.",
            "keep_in_main": "OPTIONAL",
        },
        {
            "item_id": "Table 7.x-Discussion-Anchor",
            "item_type": "discussion_anchor_table",
            "title": "Evidence anchors for deep-related discussion claims",
            "source_file": "05_deep_discussion_evidence_anchors.csv",
            "recommended_location": "Supplement / writing lock only",
            "main_message": "Discussion statements are evidence-anchored and bounded.",
            "keep_in_main": "NO; use for writing control",
        },
        {
            "item_id": "Table Sx-Deep-Claims",
            "item_type": "claim_boundary_table",
            "title": "Allowed and forbidden claims for the deep stress-test evidence",
            "source_file": "06_deep_allowed_forbidden_claims.csv",
            "recommended_location": "Internal writing lock / Supplement if needed",
            "main_message": "Deep evidence is partial-positive stress-test support, not a new method.",
            "keep_in_main": "NO",
        },
    ]
    return pd.DataFrame(rows)


def build_paragraphs_md(dfs: Dict[str, pd.DataFrame]) -> str:
    return """# Deep Stress-Test Writing Lock Paragraphs

## Recommended main-text paragraph: setup

The raw-signal neural experiment was used as an architecture-level stress test rather than as a neural-network benchmark. The same file-level split and the same selected-file protocols were reused for Random, Label-uniform, and CBI, and the formal evaluation was performed after file-level probability aggregation. This design tests whether the coverage-risk pattern remains observable when the classifier no longer relies on the handcrafted C63 feature representation.

## Recommended main-text paragraph: result

Under raw-signal TinyCNN and TinyResNet, CBI eliminated complete blind spots and reduced density-risk relative to Random and Label-uniform controls. This coverage-risk movement was accompanied by directionally consistent improvements in file accuracy, macro-F1, balanced accuracy, and wrong-file count. Therefore, the deep stress test provides partial-positive evidence that the coverage-risk phenomenon is not tied only to the C63 + LightGBM setting.

## Recommended main-text paragraph: anatomy and boundary

The improvement did not imply uniform repair of all reliability dimensions. CBI operated under a fixed-budget breadth-density trade-off: complete blind spots and density-risk decreased, whereas lowcov≤1 increased and support≥3 decreased. In addition, G-mean and minimum recall remained limited by persistent zero-recall labels, especially health and miss_teeth in the label-level stress-response map. TinyResNet improved average metrics over TinyCNN, but did not automatically remove tail-recall failures. The deep results are therefore interpreted as stress-test anatomy rather than a deep-learning method contribution.

## Recommended Discussion bridge

These observations suggest a nontrivial interaction between coverage repair and neural representation learning. Eliminating complete blind spots can improve average file-level reliability, but small-file raw-signal neural training may still leave weak-class reliability floors. This supports a broader implication of the BSM family: beyond serving as an audit metric, it may become a future navigation signal for coverage-risk-aware data selection, group-robust losses, hard-concept thickening, and deficit-guided physical or generative supervision. This latter role is an outlook only and is not validated as a method in the present paper.

## Forbidden wording

- Do not claim that the paper proposes a new CNN/ResNet model.
- Do not claim that CBI fully solves deep zero-recall or weak-class collapse.
- Do not claim that TinyResNet fixes the tail floor.
- Do not claim that BSM-guided GAN, PINN, group-DRO, or contrastive supervision has been validated here.
- Do not use the deep experiment as a SOTA benchmark.
"""


def build_readme(sources: Dict[str, Path]) -> str:
    return f"""# V7_06D MCC5 Deep Writing Lock Pack

## Purpose

This folder consolidates V7_06A, V7_06B, and V7_06C raw-signal deep stress-test evidence into a writing-lock pack. It does not train models and does not create new scientific claims.

## Source directories

```text
06A = {sources['06A']}
06B = {sources['06B']}
06C = {sources['06C']}
```

## Interpretation

Use this pack to write the raw-signal CNN/TinyResNet stress-test subsection and the deep-related Discussion bridge.

Allowed conclusion:

```text
The deep evidence is partial-positive stress-test support: coverage-risk patterns remain visible under raw-signal neural models, CBI removes complete blind spots and reduces density-risk, and average file-level metrics improve, while fixed-budget breadth-density trade-off and zero-recall tail floors remain.
```

Forbidden conclusion:

```text
The paper proposes or validates a new deep-learning method, fully solves neural tail collapse, or proves SOTA neural robustness.
```
"""


def copy_evidence_files(sources: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    evidence_dir = out_dir / "evidence_copies"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    files = [
        sources["06A"] / "08_filelevel_metrics_by_run.csv",
        sources["06A"] / "13_deep_bsm_reliability_summary.csv",
        sources["06A"] / "16_deep_claim_gate.csv",
        sources["06B"] / "03_deep_breadth_density_tradeoff.csv",
        sources["06B"] / "04B_deep_zero_recall_run_summary.csv",
        sources["06B"] / "05B_deep_architecture_interaction_summary.csv",
        sources["06B"] / "07_deep_claim_refinement.csv",
        sources["06C"] / "05_deep_stress_response_map.csv",
        sources["06C"] / "07_deep_discussion_evidence_anchors.csv",
        sources["06C"] / "08_deep_claim_boundary_table.csv",
    ]
    rows: List[Dict[str, Any]] = []
    for src in files:
        if src.exists():
            dst = evidence_dir / src.name
            shutil.copy2(src, dst)
            rows.append({
                "source_path": str(src),
                "copied_path": str(dst),
                "size_bytes": int(dst.stat().st_size),
                "sha256": sha256_file(dst),
            })
    return pd.DataFrame(rows)


def write_hashes(out_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            rows.append({
                "relative_path": str(p.relative_to(out_dir)),
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "10_output_hashes.csv", index=False, encoding="utf-8-sig")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_06a", default="")
    ap.add_argument("--source_06b", default="")
    ap.add_argument("--source_06c", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    sources = detect_sources(root, args.source_06a, args.source_06b, args.source_06c)
    default_out = root / RESULTS_ROOT_REL / "V7_06D_R20_mcc5_deep_writing_lock_pack"
    out_dir = normalize_path(root, args.out_dir) or default_out

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output dir already exists and is non-empty. Pass --overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = load_inputs(sources)
    problems = fail_if_hard_gate_bad(dfs)
    if problems:
        print("status=FAIL")
        for p in problems:
            print(f"- {p}")
        raise SystemExit(1)

    main_table = build_main_table(dfs["summary"])
    tradeoff = dfs["tradeoff"].copy()
    stress_map = dfs["stress_map"].copy()
    arch = dfs["arch_interaction"].copy()
    anchors = dfs["discussion_anchors"].copy()
    claim_lock = build_claim_lock(dfs)
    allowed = build_allowed_forbidden_claims()
    registry = build_table_figure_registry()

    main_table.to_csv(out_dir / "01_deep_main_result_table.csv", index=False, encoding="utf-8-sig")
    tradeoff.to_csv(out_dir / "02_deep_breadth_density_tradeoff_table.csv", index=False, encoding="utf-8-sig")
    stress_map.to_csv(out_dir / "03_deep_tail_floor_response_map.csv", index=False, encoding="utf-8-sig")
    arch.to_csv(out_dir / "04_deep_architecture_interaction_table.csv", index=False, encoding="utf-8-sig")
    anchors.to_csv(out_dir / "05_deep_discussion_evidence_anchors.csv", index=False, encoding="utf-8-sig")
    allowed.to_csv(out_dir / "06_deep_allowed_forbidden_claims.csv", index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_dir / "07_deep_claim_lock.csv", index=False, encoding="utf-8-sig")
    registry.to_csv(out_dir / "08_deep_table_figure_registry.csv", index=False, encoding="utf-8-sig")
    (out_dir / "09_deep_writing_paragraphs.md").write_text(build_paragraphs_md(dfs), encoding="utf-8")
    copy_df = copy_evidence_files(sources, out_dir)
    copy_df.to_csv(out_dir / "11_evidence_copy_hashes.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "status": "PASS",
        "step": "V7_06D_R20_mcc5_deep_writing_lock_pack",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "out_dir": str(out_dir),
        "source_dirs": {k: str(v) for k, v in sources.items()},
        "input_shapes": {k: list(v.shape) for k, v in dfs.items()},
        "paper_position": "Deep stress anatomy + Discussion evidence anchor; not a new deep method.",
        "paper_verdict": "PARTIAL_POSITIVE_STRESS_TEST_LOCKED_FOR_WRITING",
        "allowed_summary": [
            "CBI removes complete blind spots and reduces density-risk under raw-signal neural models.",
            "Average file-level metrics improve under CBI for TinyCNN and TinyResNet.",
            "Fixed-budget breadth-density trade-off remains visible.",
            "Zero-recall tail floors remain; G-mean/min-recall are not solved.",
            "BSM-guided supervision is an outlook only, not validated in this paper.",
        ],
        "forbidden_summary": [
            "No new deep-learning method claim.",
            "No SOTA neural benchmark claim.",
            "No claim that CBI fully solves zero-recall or tail-class collapse.",
            "No claim that BSM-guided GAN/PINN/group-DRO has been implemented or validated.",
        ],
    }
    write_json(out_dir / "12_deep_writing_lock_manifest.json", manifest)
    (out_dir / "README.md").write_text(build_readme(sources), encoding="utf-8")
    write_hashes(out_dir)

    print("status=PASS")
    print("step=V7_06D_R20_mcc5_deep_writing_lock_pack")
    print(f"out_dir={out_dir}")
    print(f"main_table={out_dir / '01_deep_main_result_table.csv'}")
    print(f"claim_lock={out_dir / '07_deep_claim_lock.csv'}")
    print(f"paragraphs={out_dir / '09_deep_writing_paragraphs.md'}")
    print(f"manifest={out_dir / '12_deep_writing_lock_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
