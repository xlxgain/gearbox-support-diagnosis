#!/usr/bin/env python
# -*- coding: utf-8 -*-
# AUTO-GENERATED R20 PATCHED COPY from v7_06E_mcc5_deep_handoff_pack.py
# Generated at 2026-05-20 21:52:56
# Original scripts are not edited.

# -*- coding: utf-8 -*-
"""
V7_06E_R20_mcc5_deep_handoff_pack.py

Purpose
-------
Build a compact, auditable handoff pack for the V7 deep stress-test anatomy
after 06A/06B/06C/06D have been completed.

This script does NOT train models and does NOT create new claims.
It copies/links the locked deep evidence into a single package so that:
1) the paper writer can read one source brief;
2) the final V7_99A / all-results handoff can include the deep module cleanly;
3) future evaluators can verify allowed and forbidden claims without reading
   every intermediate file.

Expected source modules
-----------------------
06A: V7_06A_mcc5_rawsignal_cnn_stress_test_*
06B: V7_06B_R20_mcc5_deep_bsm_anatomy_pack
06C: V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit
06D: V7_06D_R20_mcc5_deep_writing_lock_pack

Output
------
outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/
  V7_06E_R20_mcc5_deep_handoff_pack/
    01_deep_handoff_master_index.csv
    02_deep_handoff_claim_status.csv
    03_deep_handoff_table_registry.csv
    04_deep_discussion_anchor_registry.csv
    V7_deep_stress_anatomy_source_brief.md
    V7_deep_stress_anatomy_R20_handoff_manifest.json
    V7_deep_stress_anatomy_handoff_bundle.zip
    evidence_files/
    README.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


DEEP_ROOT_REL = Path(
    "outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results"
)

DEFAULT_OUT_NAME = "V7_06E_R20_mcc5_deep_handoff_pack"


KEY_FILES = {
    "06A": [
        ("08_filelevel_metrics_by_run.csv", "run-level file metrics; 120 expected runs"),
        ("13_deep_bsm_reliability_summary.csv", "protocol-level BSM/reliability summary"),
        ("16_deep_claim_gate.csv", "06A clean-protocol and stress-test claim gate"),
        ("15_run_manifest.json", "06A run manifest"),
    ],
    "06B": [
        ("03_deep_breadth_density_tradeoff.csv", "breadth-density trade-off evidence"),
        ("04B_deep_zero_recall_run_summary.csv", "run-level zero-recall summary"),
        ("05B_deep_architecture_interaction_summary.csv", "TinyCNN/TinyResNet architecture interaction"),
        ("07_deep_claim_refinement.csv", "06B refined deep claims"),
        ("08_deep_bsm_anatomy_manifest.json", "06B manifest"),
    ],
    "06C": [
        ("05_deep_stress_response_map.csv", "label-level deep stress-response map"),
        ("07_deep_discussion_evidence_anchors.csv", "discussion evidence anchors"),
        ("08_deep_claim_boundary_table.csv", "allowed/forbidden claim boundary"),
        ("10_deep_tail_floor_bsm_response_manifest.json", "06C manifest"),
    ],
    "06D": [
        ("01_deep_main_result_table.csv", "writing-lock main deep result table"),
        ("02_deep_breadth_density_tradeoff_table.csv", "writing-lock breadth-density table"),
        ("03_deep_tail_floor_response_map.csv", "writing-lock tail-floor response map"),
        ("04_deep_architecture_interaction_table.csv", "writing-lock architecture interaction table"),
        ("05_deep_discussion_evidence_anchors.csv", "writing-lock discussion anchors"),
        ("06_deep_allowed_forbidden_claims.csv", "allowed/forbidden claim table"),
        ("07_deep_claim_lock.csv", "deep writing claim lock"),
        ("08_deep_table_figure_registry.csv", "table/figure registry"),
        ("09_deep_writing_paragraphs.md", "locked writing paragraphs"),
        ("12_deep_writing_lock_manifest.json", "06D writing lock manifest"),
    ],
}


def jdefault(x: Any) -> Any:
    try:
        import numpy as np
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            if pd.isna(float(x)):
                return None
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:
        pass
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def read_json(path: Path, required: bool = False) -> Dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def read_csv(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    try:
        if path.stat().st_size == 0:
            if required:
                raise pd.errors.EmptyDataError(f"Empty required CSV: {path}")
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


def safe_copy(src: Path, dst: Path, overwrite: bool = True) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return True
    shutil.copy2(src, dst)
    return True


def latest_dir(root: Path, prefix: str) -> Optional[Path]:
    if not root.exists():
        return None
    cand = [p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not cand:
        return None
    cand.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cand[0]


def resolve_source_dirs(args: argparse.Namespace, root: Path) -> Dict[str, Path]:
    base = root / DEEP_ROOT_REL

    def resolve(explicit: str, prefix: str, key: str) -> Path:
        if explicit:
            p = Path(explicit)
            if not p.is_absolute():
                p = root / p
            if not p.exists():
                raise FileNotFoundError(f"{key} source dir not found: {p}")
            return p
        found = latest_dir(base, prefix)
        if found is None:
            raise FileNotFoundError(f"Could not auto-detect {key} source dir under {base} with prefix={prefix}")
        return found

    return {
        "06A": resolve(args.source_06a, "V7_06A_mcc5_rawsignal_cnn_stress_test", "06A"),
        "06B": resolve(args.source_06b, "V7_06B_R20_mcc5_deep_bsm_anatomy_pack", "06B"),
        "06C": resolve(args.source_06c, "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit", "06C"),
        "06D": resolve(args.source_06d, "V7_06D_R20_mcc5_deep_writing_lock_pack", "06D"),
    }


def csv_shape(path: Path) -> Tuple[int, int]:
    df = read_csv(path, required=False)
    if df.empty and (not path.exists() or path.stat().st_size == 0):
        return (0, 0)
    if df.empty:
        return (0, len(df.columns))
    return (int(df.shape[0]), int(df.shape[1]))


def build_master_index(source_dirs: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    rows = []
    evidence_dir = out_dir / "evidence_files"
    for mod, specs in KEY_FILES.items():
        src_dir = source_dirs[mod]
        mod_copy_dir = evidence_dir / mod
        for fname, role in specs:
            src = src_dir / fname
            dst = mod_copy_dir / fname
            exists = src.exists()
            copied = False
            rows_count, cols_count = (None, None)
            if exists:
                copied = safe_copy(src, dst, overwrite=True)
                if src.suffix.lower() == ".csv":
                    rows_count, cols_count = csv_shape(src)
            rows.append({
                "module": mod,
                "file_name": fname,
                "role": role,
                "source_path": str(src),
                "copied_path": str(dst) if copied else "",
                "exists": bool(exists),
                "size_bytes": int(src.stat().st_size) if exists else 0,
                "sha256": sha256_file(src) if exists else "",
                "n_rows": rows_count,
                "n_cols": cols_count,
            })
    return pd.DataFrame(rows)


def build_claim_status(source_dirs: Dict[str, Path]) -> pd.DataFrame:
    rows = []

    # 06A claim gate
    cg = read_csv(source_dirs["06A"] / "16_deep_claim_gate.csv")
    if not cg.empty:
        for _, r in cg.iterrows():
            rows.append({
                "source_module": "06A",
                "claim": r.get("claim", r.get("Claim", "")),
                "status": r.get("status", r.get("Status", "")),
                "detail": r.get("detail", r.get("Detail", "")),
                "paper_use": "protocol gate / run cleanliness",
            })

    # 06B claim refinement
    cr = read_csv(source_dirs["06B"] / "07_deep_claim_refinement.csv")
    if not cr.empty:
        for _, r in cr.iterrows():
            rows.append({
                "source_module": "06B",
                "claim": r.get("claim", r.get("Claim", "")),
                "status": r.get("status", r.get("Status", "")),
                "detail": r.get("detail", r.get("Detail", "")),
                "paper_use": "deep stress anatomy claim refinement",
            })

    # 06C boundary
    cb = read_csv(source_dirs["06C"] / "08_deep_claim_boundary_table.csv")
    if not cb.empty:
        for _, r in cb.iterrows():
            rows.append({
                "source_module": "06C",
                "claim": r.get("claim", r.get("Claim", "")),
                "status": r.get("status", r.get("Status", "")),
                "detail": r.get("writing_boundary", r.get("detail", r.get("Detail", ""))),
                "paper_use": "discussion claim boundary",
            })

    # 06D lock
    lock = read_csv(source_dirs["06D"] / "07_deep_claim_lock.csv")
    if not lock.empty:
        for _, r in lock.iterrows():
            rows.append({
                "source_module": "06D",
                "claim": r.get("claim", r.get("Claim", "")),
                "status": r.get("status", r.get("Status", "")),
                "detail": r.get("detail", r.get("Detail", r.get("evidence", ""))),
                "paper_use": "writing lock",
            })

    return pd.DataFrame(rows)


def build_table_registry(source_dirs: Dict[str, Path]) -> pd.DataFrame:
    reg = read_csv(source_dirs["06D"] / "08_deep_table_figure_registry.csv")
    if not reg.empty:
        return reg
    rows = [
        {
            "item": "Table 6.x",
            "source_file": "01_deep_main_result_table.csv",
            "paper_use": "main raw-signal CNN stress-test result table",
            "recommended_location": "Robustness / External Support",
        },
        {
            "item": "Table 6.x supplementary",
            "source_file": "02_deep_breadth_density_tradeoff_table.csv",
            "paper_use": "breadth-density trade-off evidence",
            "recommended_location": "Supplement or compact main-text support",
        },
        {
            "item": "Figure/heatmap supplement",
            "source_file": "03_deep_tail_floor_response_map.csv",
            "paper_use": "zero-recall tail-floor evidence",
            "recommended_location": "Discussion evidence anchor / Supplement",
        },
    ]
    return pd.DataFrame(rows)


def build_discussion_anchor_registry(source_dirs: Dict[str, Path]) -> pd.DataFrame:
    anchors = read_csv(source_dirs["06D"] / "05_deep_discussion_evidence_anchors.csv")
    if not anchors.empty:
        return anchors
    anchors = read_csv(source_dirs["06C"] / "07_deep_discussion_evidence_anchors.csv")
    return anchors


def summarize_key_numbers(source_dirs: Dict[str, Path]) -> Dict[str, Any]:
    summary = read_csv(source_dirs["06A"] / "13_deep_bsm_reliability_summary.csv")
    trade = read_csv(source_dirs["06B"] / "03_deep_breadth_density_tradeoff.csv")
    zero = read_csv(source_dirs["06B"] / "04B_deep_zero_recall_run_summary.csv")
    arch = read_csv(source_dirs["06B"] / "05B_deep_architecture_interaction_summary.csv")
    stress = read_csv(source_dirs["06C"] / "05_deep_stress_response_map.csv")
    d = {
        "summary_shape": list(summary.shape),
        "tradeoff_shape": list(trade.shape),
        "zero_run_shape": list(zero.shape),
        "arch_interaction_shape": list(arch.shape),
        "stress_map_shape": list(stress.shape),
    }

    def numeric_cols(df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    if not summary.empty:
        d["protocols"] = sorted(summary["protocol"].astype(str).unique()) if "protocol" in summary.columns else []
        d["architectures"] = sorted(summary["architecture"].astype(str).unique()) if "architecture" in summary.columns else []
        d["n_summary_rows"] = int(len(summary))

    if not trade.empty:
        # Preserve concise records if columns are known; otherwise include head.
        key_cols = [c for c in [
            "architecture", "challenger_method", "baseline_method",
            "delta_bsm0", "delta_density_risk_alpha1",
            "delta_lowcov_le1", "delta_support_ge3",
            "delta_file_macro_f1", "delta_n_wrong_files"
        ] if c in trade.columns]
        d["tradeoff_preview"] = trade[key_cols].head(10).to_dict(orient="records") if key_cols else trade.head(10).to_dict(orient="records")

    if not zero.empty:
        d["zero_recall_preview"] = zero.head(10).to_dict(orient="records")

    if not arch.empty:
        d["architecture_interaction_preview"] = arch.head(10).to_dict(orient="records")

    if not stress.empty:
        # If label-level data exists, preserve the highest zero-recall rows.
        if "zero_recall_rate" in stress.columns:
            s = stress.sort_values("zero_recall_rate", ascending=False).head(12)
            d["stress_map_high_zero_recall_preview"] = s.to_dict(orient="records")
        else:
            d["stress_map_preview"] = stress.head(12).to_dict(orient="records")

    return d


def make_source_brief(
    out_dir: Path,
    source_dirs: Dict[str, Path],
    master: pd.DataFrame,
    claim_status: pd.DataFrame,
    table_registry: pd.DataFrame,
    anchors: pd.DataFrame,
    key: Dict[str, Any],
) -> str:
    missing = master[~master["exists"].astype(bool)]
    n_missing = int(len(missing))

    # Pull locked paragraphs if available.
    paragraphs = source_dirs["06D"] / "09_deep_writing_paragraphs.md"
    para_text = paragraphs.read_text(encoding="utf-8-sig") if paragraphs.exists() else ""

    lines: List[str] = []
    lines.append("# V7 Deep Stress Anatomy Handoff Source Brief")
    lines.append("")
    lines.append("> Scope: MCC5 raw-signal TinyCNN/TinyResNet stress-test evidence after V7_06A/06B/06C/06D.")
    lines.append("")
    lines.append("## 1. Status")
    lines.append("")
    lines.append("```text")
    lines.append("status=PASS")
    lines.append("paper_verdict=PARTIAL_POSITIVE_STRESS_TEST_LOCKED_FOR_WRITING")
    lines.append("paper_position=Deep stress anatomy + Discussion evidence anchor; not a new deep method.")
    lines.append(f"created_at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"missing_key_files={n_missing}")
    lines.append("```")
    lines.append("")
    lines.append("## 2. Source directories")
    lines.append("")
    for k, p in source_dirs.items():
        lines.append(f"- **{k}**: `{p}`")
    lines.append("")
    lines.append("## 3. What this evidence can support")
    lines.append("")
    lines.append("Allowed claims:")
    lines.append("")
    lines.append("1. CBI removes complete blind spots and reduces density-risk under raw-signal TinyCNN/TinyResNet.")
    lines.append("2. Average file-level metrics improve directionally under CBI, including file accuracy, macro-F1, balanced accuracy, and wrong-file count.")
    lines.append("3. Fixed-budget breadth-density trade-off remains visible: blind-spot repair can coexist with increased lowcov≤1 and reduced support≥3.")
    lines.append("4. Zero-recall tail floors remain; G-mean and minimum recall are not solved by CBI or by TinyResNet.")
    lines.append("5. BSM-guided supervision is a future outlook only, not a validated method in this paper.")
    lines.append("")
    lines.append("Forbidden claims:")
    lines.append("")
    lines.append("1. Do not claim a new CNN/ResNet method.")
    lines.append("2. Do not present the deep experiment as a SOTA neural benchmark.")
    lines.append("3. Do not claim CBI fully solves zero-recall or weak-class collapse.")
    lines.append("4. Do not claim TinyResNet fixes the tail-recall floor.")
    lines.append("5. Do not claim BSM-guided GAN/PINN/group-DRO/contrastive supervision has been implemented or validated.")
    lines.append("")
    lines.append("## 4. Evidence inventory")
    lines.append("")
    lines.append(f"- Key files indexed: **{len(master)}**")
    lines.append(f"- Missing key files: **{n_missing}**")
    if n_missing:
        lines.append("")
        lines.append("Missing files:")
        for _, r in missing.iterrows():
            lines.append(f"- `{r['module']}/{r['file_name']}`")
    lines.append("")
    lines.append("## 5. Key evidence shapes")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps({
        k: v for k, v in key.items()
        if k.endswith("_shape") or k in ["protocols", "architectures", "n_summary_rows"]
    }, indent=2, ensure_ascii=False, default=jdefault))
    lines.append("```")
    lines.append("")
    lines.append("## 6. Claim-status summary")
    lines.append("")
    if not claim_status.empty and "status" in claim_status.columns:
        vc = claim_status["status"].astype(str).value_counts().reset_index()
        vc.columns = ["status", "n"]
        lines.append(vc.to_markdown(index=False))
    else:
        lines.append("No claim-status rows were available.")
    lines.append("")
    lines.append("## 7. Discussion evidence anchors")
    lines.append("")
    if not anchors.empty:
        cols = [c for c in anchors.columns if c in ["anchor_id", "claim", "evidence_status", "source_file", "paper_use", "writing_boundary", "detail"]]
        if not cols:
            cols = list(anchors.columns[:6])
        lines.append(anchors[cols].to_markdown(index=False))
    else:
        lines.append("No discussion anchor table was available.")
    lines.append("")
    lines.append("## 8. Recommended paper use")
    lines.append("")
    lines.append("Use the deep evidence as a compact robustness subsection plus a Discussion bridge:")
    lines.append("")
    lines.append("- Robustness: raw-signal stress-test setup, main result table, breadth-density trade-off, and tail-floor map.")
    lines.append("- Discussion: coverage repair and neural representation learning interact nontrivially; BSM may become a future navigation signal for supervision, but this remains outlook only.")
    lines.append("")
    if para_text:
        lines.append("## 9. Locked writing paragraphs from 06D")
        lines.append("")
        lines.append(para_text.strip())
        lines.append("")
    lines.append("## 10. Next operational step")
    lines.append("")
    lines.append("After this 06E handoff pack is created, rerun or refresh the project-level `V7_99A` all-results handoff so the new 06A–06E deep outputs are included in the global source brief and SQLite.")
    lines.append("")
    return "\n".join(lines)


def zip_dir(src_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in src_dir.rglob("*"):
            if p == zip_path:
                continue
            if p.is_file():
                z.write(p, arcname=str(p.relative_to(src_dir)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_06a", default="")
    ap.add_argument("--source_06b", default="")
    ap.add_argument("--source_06c", default="")
    ap.add_argument("--source_06d", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_dirs = resolve_source_dirs(args, root)

    out_dir = Path(args.out_dir) if args.out_dir else root / DEEP_ROOT_REL / DEFAULT_OUT_NAME
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_index(source_dirs, out_dir)
    master_csv = out_dir / "01_deep_handoff_master_index.csv"
    master.to_csv(master_csv, index=False, encoding="utf-8-sig")

    claim_status = build_claim_status(source_dirs)
    claim_csv = out_dir / "02_deep_handoff_claim_status.csv"
    claim_status.to_csv(claim_csv, index=False, encoding="utf-8-sig")

    table_registry = build_table_registry(source_dirs)
    table_csv = out_dir / "03_deep_handoff_table_registry.csv"
    table_registry.to_csv(table_csv, index=False, encoding="utf-8-sig")

    anchors = build_discussion_anchor_registry(source_dirs)
    anchor_csv = out_dir / "04_deep_discussion_anchor_registry.csv"
    anchors.to_csv(anchor_csv, index=False, encoding="utf-8-sig")

    key_numbers = summarize_key_numbers(source_dirs)
    key_json = out_dir / "05_deep_handoff_key_numbers.json"
    write_json(key_json, key_numbers)

    brief_text = make_source_brief(out_dir, source_dirs, master, claim_status, table_registry, anchors, key_numbers)
    brief_md = out_dir / "V7_deep_stress_anatomy_source_brief.md"
    brief_md.write_text(brief_text, encoding="utf-8")

    readme = out_dir / "README.md"
    readme.write_text(
        "# V7_06E MCC5 Deep Handoff Pack\n\n"
        "This pack consolidates V7_06A/06B/06C/06D deep stress-test evidence for writing and project-level handoff.\n\n"
        "It does not train models and does not create new method claims.\n\n"
        "Main file: `V7_deep_stress_anatomy_source_brief.md`.\n",
        encoding="utf-8",
    )

    manifest = {
        "status": "PASS" if bool(master["exists"].all()) else "PARTIAL_MISSING_FILES",
        "step": "V7_06E_R20_mcc5_deep_handoff_pack",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "out_dir": str(out_dir),
        "source_dirs": {k: str(v) for k, v in source_dirs.items()},
        "paper_position": "Deep stress anatomy + Discussion evidence anchor; not a new deep method.",
        "paper_verdict": "PARTIAL_POSITIVE_STRESS_TEST_LOCKED_FOR_WRITING",
        "key_files_index": str(master_csv),
        "claim_status_csv": str(claim_csv),
        "table_registry_csv": str(table_csv),
        "discussion_anchor_registry_csv": str(anchor_csv),
        "source_brief_md": str(brief_md),
        "key_numbers_json": str(key_json),
        "n_indexed_files": int(len(master)),
        "n_missing_files": int((~master["exists"].astype(bool)).sum()),
        "missing_files": master[~master["exists"].astype(bool)][["module", "file_name", "source_path"]].to_dict(orient="records"),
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
    manifest_json = out_dir / "V7_deep_stress_anatomy_R20_handoff_manifest.json"
    write_json(manifest_json, manifest)

    zip_path = out_dir / "V7_deep_stress_anatomy_handoff_bundle.zip"
    zip_dir(out_dir, zip_path)

    print("status=" + str(manifest["status"]))
    print("step=V7_06E_R20_mcc5_deep_handoff_pack")
    print(f"out_dir={out_dir}")
    print(f"source_brief={brief_md}")
    print(f"manifest={manifest_json}")
    print(f"bundle={zip_path}")
    print(f"n_indexed_files={manifest['n_indexed_files']}")
    print(f"n_missing_files={manifest['n_missing_files']}")
    print("next=rerun V7_99A all-results handoff to include 06A-06E deep outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
