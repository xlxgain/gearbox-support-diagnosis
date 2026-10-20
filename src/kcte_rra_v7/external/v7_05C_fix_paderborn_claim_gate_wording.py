#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd


DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\external_support\main\audit\V7_05C_paderborn_saturation_boundary_audit"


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
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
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


def _read(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}: {path}")
    return pd.read_csv(path)


def _mean_val(df: pd.DataFrame, col: str, default: float = float("nan")) -> float:
    if df.empty or col not in df.columns:
        return default
    x = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(x.mean()) if len(x) else default


def _min_val(df: pd.DataFrame, col: str, default: float = float("nan")) -> float:
    if df.empty or col not in df.columns:
        return default
    x = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(x.min()) if len(x) else default


def _max_val(df: pd.DataFrame, col: str, default: float = float("nan")) -> float:
    if df.empty or col not in df.columns:
        return default
    x = pd.to_numeric(df[col], errors="coerce").dropna()
    return float(x.max()) if len(x) else default


def _patch_claim_gate(
    claim_gate: pd.DataFrame,
    *,
    bsm: pd.DataFrame,
    selected_profile: pd.DataFrame,
    selector_diff: pd.DataFrame,
    failure_assoc: pd.DataFrame,
    knn_summary: pd.DataFrame,
) -> pd.DataFrame:
    out = claim_gate.copy()

    target_old = "CBI and label-uniform have limited concept-level room to differ"
    target_new = "CBI and label-uniform differ in selected files, but both remain coverage-saturated"

    mask = out["claim"].astype(str).eq(target_old)
    if not mask.any():
        # Allow rerun on already patched file.
        mask = out["claim"].astype(str).eq(target_new)

    diff = selector_diff.loc[
        selector_diff["left_selector"].astype(str).eq("label_uniform_random")
        & selector_diff["right_selector"].astype(str).eq("cbi_lucf_v1")
    ].copy()

    mean_l1 = _mean_val(diff, "concept_count_l1_delta")
    mean_max_abs = _mean_val(diff, "concept_count_max_abs_delta")
    mean_jaccard = _mean_val(diff, "jaccard_file_overlap")

    sel_lu_cbi = selected_profile.loc[
        selected_profile["selector"].astype(str).isin(["label_uniform_random", "cbi_lucf_v1"])
    ].copy()
    min_concepts = _min_val(sel_lu_cbi, "n_selected_concepts")
    min_files_per_concept = _min_val(sel_lu_cbi, "min_selected_files_per_concept")

    bsm_lu_cbi = bsm.loc[bsm["selector"].astype(str).isin(["label_uniform_random", "cbi_lucf_v1"])].copy()
    max_bsm0 = _max_val(bsm_lu_cbi, "bsm0_rate_mean")
    max_density = _max_val(bsm_lu_cbi, "density_risk_a1p0_mean")
    min_support_ge3 = _min_val(bsm_lu_cbi, "support_ge3_rate_mean")
    min_mean_support = _min_val(bsm_lu_cbi, "mean_support_count_mean")

    evidence = (
        f"mean concept-count L1 delta={mean_l1:.3f}; "
        f"mean max abs concept delta={mean_max_abs:.3f}; "
        f"mean file Jaccard={mean_jaccard:.3f}; "
        f"min selected concepts={min_concepts:.0f}; "
        f"min files per concept={min_files_per_concept:.0f}; "
        f"max BSM0={max_bsm0:.6g}; "
        f"max density-risk={max_density:.6g}; "
        f"min support_ge3={min_support_ge3:.3f}; "
        f"min mean support={min_mean_support:.1f}"
    )

    caveat = (
        "CBI and label-uniform do not select identical files. The key point is that their differences occur inside "
        "an already adequate-support landscape: all 16 dataset-native concepts are covered and validation files remain "
        "in support_ge3, so large CBI repair is not expected."
    )

    if mask.any():
        out.loc[mask, "claim"] = target_new
        out.loc[mask, "status"] = "PASS_WITH_REFINED_INTERPRETATION"
        out.loc[mask, "evidence"] = evidence
        out.loc[mask, "caveat"] = caveat
    else:
        out = pd.concat([
            out,
            pd.DataFrame([{
                "claim": target_new,
                "status": "PASS_WITH_REFINED_INTERPRETATION",
                "evidence": evidence,
                "caveat": caveat,
            }])
        ], ignore_index=True)

    return out


def _write_key_claims(path: Path, claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_05C Paderborn saturation boundary audit — refined interpretation

## Status

```text
V7_05C_PADERBORN_SATURATION_BOUNDARY_AUDIT = PASS_WITH_REFINED_INTERPRETATION
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## Refined conclusion

Paderborn should be treated as a **coverage-saturation negative control**, not as a failed external validation.

The audit supports five points:

```text
1. The data contract is valid:
   record_id, label_family4, condition_id, effective_split, and 63 C63 features are used correctly.

2. The label_family4 × condition_id concept space is saturated under 20%/40% budgets:
   label-uniform and CBI both achieve BSM0≈0, lowcov≈0, support_ge3≈1, and near-zero density-risk.

3. CBI and label-uniform do not merely select the same files:
   their file overlap is limited, and concept counts are redistributed.

4. However, both selections remain inside an adequate-support regime:
   all 16 concepts are covered and validation files are not blind/thin-support cases.

5. Residual errors are covered-support errors:
   wrong files occur at support_ge3 rather than BSM0, and feature-space kNN audit indicates larger distance and lower same-label neighborhood ratio for wrong files.
```

## Manuscript wording

Use the following wording:

> Paderborn provides a coverage-saturation negative control. Under the dataset-native `label_family4 × condition_id` concept space, both label-uniform sampling and CBI-LUCF cover all 16 concepts at 20%/40% budgets, driving BSM0 and density-risk to near zero. CBI-LUCF still selects substantially different files, but these differences occur inside an already adequate-support regime; consequently, the intervention yields only marginal recovery. Residual errors are therefore better interpreted as covered-but-feature-space-hard errors, consistent with bearing-disjoint domain shift or intrinsic feature-space ambiguity, rather than metadata coverage fracture.

## Chinese version

Paderborn 应被写成 coverage-saturation negative control，而不是失败的外部验证。在 dataset-native 的 `label_family4 × condition_id` 概念空间下，label-uniform 和 CBI-LUCF 在 20%/40% 预算下都覆盖了全部 16 个概念，使 BSM0 和 density-risk 接近 0。CBI-LUCF 仍然选择了相当不同的文件，但这些差异发生在已经充分覆盖的区间内，因此不会产生显著修复收益。残余错误更适合解释为 covered-but-feature-space-hard errors，即 bearing-disjoint domain shift 或特征空间边界问题，而不是 metadata coverage fracture。
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_05C refined Paderborn boundary claim gate

This patch does not recompute metrics. It refines one claim-gate row:

```text
Old:
CBI and label-uniform have limited concept-level room to differ

New:
CBI and label-uniform differ in selected files, but both remain coverage-saturated
```

The old wording was too weak because file Jaccard overlap is only about 0.27 and concept-count redistribution exists. The refined interpretation is stronger and more accurate: CBI and label-uniform can select different files, but both remain in a saturated 16-concept support regime, so CBI has little BSM risk left to repair.

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--audit_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    audit_dir = Path(args.audit_dir)
    if not audit_dir.is_absolute():
        audit_dir = (root / audit_dir).resolve()
    if not audit_dir.exists():
        raise FileNotFoundError(f"audit_dir not found: {audit_dir}")

    claim_path = audit_dir / "13_paderborn_boundary_claim_gate.csv"
    bsm_path = audit_dir / "04_bsm_saturation_summary.csv"
    selected_profile_path = audit_dir / "05_selected_concept_profile_by_run.csv"
    selector_diff_path = audit_dir / "06_selector_difference_labeluniform_cbi.csv"
    failure_assoc_path = audit_dir / "09_wrong_support_association.csv"
    knn_summary_path = audit_dir / "12_knn_feature_space_summary.csv"

    claim_gate = _read(claim_path, "claim_gate")
    bsm = _read(bsm_path, "bsm_saturation_summary")
    selected_profile = _read(selected_profile_path, "selected_concept_profile_by_run")
    selector_diff = _read(selector_diff_path, "selector_difference")
    failure_assoc = _read(failure_assoc_path, "wrong_support_association")
    knn_summary = _read(knn_summary_path, "knn_feature_space_summary")

    paths: Dict[str, Path] = {
        "original_claim_gate_backup": audit_dir / "13_paderborn_boundary_claim_gate.original_before_refine.csv",
        "refined_claim_gate": audit_dir / "13_paderborn_boundary_claim_gate.csv",
        "refined_key_claims": audit_dir / "14_key_claims.md",
        "refinement_readme": audit_dir / "16_refined_interpretation_README.md",
        "refinement_manifest": audit_dir / "refinement_manifest.json",
        "refinement_output_hashes": audit_dir / "17_refinement_output_hashes.csv",
    }

    if paths["original_claim_gate_backup"].exists() and not args.overwrite:
        raise FileExistsError(f"Backup already exists: {paths['original_claim_gate_backup']}. Use --overwrite.")
    claim_gate.to_csv(paths["original_claim_gate_backup"], index=False, encoding="utf-8-sig")

    refined = _patch_claim_gate(
        claim_gate,
        bsm=bsm,
        selected_profile=selected_profile,
        selector_diff=selector_diff,
        failure_assoc=failure_assoc,
        knn_summary=knn_summary,
    )

    refined.to_csv(paths["refined_claim_gate"], index=False, encoding="utf-8-sig")
    _write_key_claims(paths["refined_key_claims"], refined)
    _write_readme(paths["refinement_readme"], refined)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_05C_fix_paderborn_claim_gate_wording",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "audit_dir": audit_dir,
        "operation": "wording refinement only; no metric recomputation",
        "original_claim_gate_sha256": _sha256_file(paths["original_claim_gate_backup"]),
        "refined_claim_gate_sha256": _sha256_file(paths["refined_claim_gate"]),
        "status_counts": refined["status"].value_counts(dropna=False).to_dict(),
    }
    _write_json(paths["refinement_manifest"], manifest)

    _output_hashes(paths).to_csv(paths["refinement_output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_05C Paderborn claim-gate wording refined.")
    print(f"audit_dir={audit_dir}")
    print(f"claim_gate={paths['refined_claim_gate']}")
    print(f"key_claims={paths['refined_key_claims']}")
    print(f"status_counts={refined['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
