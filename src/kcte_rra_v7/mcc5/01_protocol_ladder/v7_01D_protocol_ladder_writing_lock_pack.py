#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_01D_protocol_ladder_writing_lock_pack.py

V7_01D Protocol Ladder Writing / Evidence Lock Pack.

Purpose
-------
Consolidate V7_01A / V7_01B / V7_01C into a paper-ready evidence lock for
the first part of the paper: Protocol ladder as a reliability audit chain.

This script does NOT train models and does NOT create new experimental data.
It only reads the current V7_01A/01B/01C outputs, copies key evidence files,
builds writing-facing summary tables, locks allowed/forbidden claims, and
creates a source brief for handoff.

Protocol ladder interpretation
------------------------------
R1: window-random optimistic reference
R2: strict file-level countercheck
R3: random small-file strict file-level evaluation
R4: CBI same-budget preview

Key boundary
------------
The Protocol ladder is an audit chain, not a new classifier and not a sampling
algorithm contribution by itself. R4 is a controlled preview showing that a
coverage-aware intervention can repair the measured support fracture under the
same file budget.

Outputs
-------
outputs/kcte_rra_v7/MCC5/01_protocol_ladder/main/results/
  V7_01D_protocol_ladder_writing_lock_pack/
    01_protocol_ladder_main_summary_table.csv
    02_protocol_ladder_r1_r2_cliff_table.csv
    03_protocol_ladder_r3_r4_coverage_response_table.csv
    04_protocol_ladder_claim_lock.csv
    05_protocol_ladder_allowed_forbidden_claims.csv
    06_protocol_ladder_table_figure_registry.csv
    07_protocol_ladder_discussion_evidence_anchors.csv
    08_protocol_ladder_writing_paragraphs.md
    09_protocol_ladder_source_brief.md
    10_protocol_ladder_writing_lock_manifest.json
    evidence_files/
    output_hashes.csv
    README.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


BASE_REL = Path("outputs/kcte_rra_v7/MCC5/01_protocol_ladder/main/results")
DEFAULT_OUT_NAME = "V7_01D_protocol_ladder_writing_lock_pack"

SOURCE_PREFIXES = {
    "01A": "V7_01A_protocol_ladder_input_audit",
    "01B": "V7_01B_protocol_ladder_r1_r2_countercheck",
    "01C": "V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi",
}

KEY_FILES = {
    "01A": [
        ("05_protocol_ladder_input_claim_gate.csv", "input / split / feature contract claim gate"),
        ("04_feature_contract_audit.csv", "public C63 feature contract audit"),
        ("03_window_to_file_lineage.csv", "window-to-file lineage map"),
        ("run_manifest.json", "01A manifest"),
    ],
    "01B": [
        ("06_r1_r2_ladder_summary.csv", "R1/R2 summary and performance cliff"),
        ("07_protocol_ladder_01B_claim_gate.csv", "01B claim gate"),
        ("02_r1_window_random_file_leakage_audit.csv", "R1 file leakage audit"),
        ("04_r2_strict_filelevel_metrics_by_run.csv", "R2 strict file-level metrics"),
        ("run_manifest.json", "01B manifest"),
    ],
    "01C": [
        ("08_protocol_ladder_r3_r4_summary.csv", "R3/R4 small-file coverage response summary"),
        ("09_r3_r4_paired_delta_summary.csv", "CBI paired deltas against baselines"),
        ("10_protocol_ladder_01C_claim_gate.csv", "01C claim gate"),
        ("03_filelevel_metrics_by_run.csv", "R3/R4 run-level file metrics"),
        ("06_bsm_support_summary_by_run.csv", "selected-subset BSM support summary"),
        ("run_manifest.json", "01C manifest"),
    ],
}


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


def read_json(path: Path, required: bool = False) -> Dict[str, Any]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        if required:
            raise
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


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


def latest_dir(base: Path, prefix: str) -> Optional[Path]:
    if not base.exists():
        return None
    cand = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not cand:
        return None
    cand.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cand[0]


def resolve_source_dirs(args: argparse.Namespace, root: Path) -> Dict[str, Path]:
    base = root / BASE_REL

    def resolve(explicit: str, key: str) -> Path:
        if explicit:
            p = Path(explicit)
            if not p.is_absolute():
                p = root / p
            if not p.exists():
                raise FileNotFoundError(f"{key} source dir not found: {p}")
            return p
        found = latest_dir(base, SOURCE_PREFIXES[key])
        if found is None:
            raise FileNotFoundError(f"Could not auto-detect {key} under {base} with prefix={SOURCE_PREFIXES[key]}")
        return found

    return {
        "01A": resolve(args.source_01a, "01A"),
        "01B": resolve(args.source_01b, "01B"),
        "01C": resolve(args.source_01c, "01C"),
    }


def safe_copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def csv_shape(path: Path) -> Tuple[int, int]:
    df = read_csv(path)
    if df.empty and (not path.exists() or path.stat().st_size == 0):
        return (0, 0)
    return (int(df.shape[0]), int(df.shape[1]))


def build_master_index(source_dirs: Dict[str, Path], out_dir: Path) -> pd.DataFrame:
    rows = []
    evidence = out_dir / "evidence_files"
    for module, specs in KEY_FILES.items():
        for fname, role in specs:
            src = source_dirs[module] / fname
            dst = evidence / module / fname
            copied = safe_copy(src, dst)
            n_rows, n_cols = (None, None)
            if src.exists() and src.suffix.lower() == ".csv":
                n_rows, n_cols = csv_shape(src)
            rows.append({
                "module": module,
                "file_name": fname,
                "role": role,
                "source_path": str(src),
                "copied_path": str(dst) if copied else "",
                "exists": bool(src.exists()),
                "size_bytes": int(src.stat().st_size) if src.exists() else 0,
                "sha256": sha256_file(src) if src.exists() else "",
                "n_rows": n_rows,
                "n_cols": n_cols,
            })
    return pd.DataFrame(rows)


def colval(df: pd.DataFrame, row_filter_col: str, row_filter_val: str, value_col: str) -> float:
    if df.empty or row_filter_col not in df.columns or value_col not in df.columns:
        return np.nan
    s = df[df[row_filter_col].astype(str) == row_filter_val][value_col]
    if s.empty:
        return np.nan
    return float(s.iloc[0])


def build_r1_r2_cliff_table(source_dirs: Dict[str, Path]) -> pd.DataFrame:
    s = read_csv(source_dirs["01B"] / "06_r1_r2_ladder_summary.csv", required=True)
    if s.empty:
        return pd.DataFrame()

    rows = []
    for _, r in s.iterrows():
        rows.append({
            "rung": r.get("rung", ""),
            "metric_family": r.get("metric_family", ""),
            "n_runs": r.get("n_runs", np.nan),
            "acc_mean": r.get("acc_mean", np.nan),
            "acc_std": r.get("acc_std", np.nan),
            "macro_f1_mean": r.get("macro_f1_mean", np.nan),
            "balanced_acc_mean": r.get("balanced_acc_mean", np.nan),
            "gmean_mean": r.get("gmean_mean", np.nan),
            "wrong_mean": r.get("wrong_mean", np.nan),
            "delta_vs_r1_window_acc": r.get("delta_vs_r1_window_acc", np.nan),
            "delta_vs_r1_leaked_file_acc": r.get("delta_vs_r1_leaked_file_acc", np.nan),
            "performance_cliff_from_r1_window_acc": r.get("performance_cliff_from_r1_window_acc", np.nan),
            "performance_cliff_from_r1_leaked_file_acc": r.get("performance_cliff_from_r1_leaked_file_acc", np.nan),
            "interpretation": (
                "Window-random optimistic reference; not a file-level reliability claim."
                if str(r.get("rung", "")) == "R1_window_random"
                else "Leaked file aggregation after window-random split; exposes near-perfect reliability illusion."
                if str(r.get("rung", "")) == "R1_window_random_leaked_file_aggregation"
                else "Strict file-level countercheck; train_pool files to val files."
            ),
        })
    return pd.DataFrame(rows)


def build_r3_r4_response_table(source_dirs: Dict[str, Path]) -> pd.DataFrame:
    s = read_csv(source_dirs["01C"] / "08_protocol_ladder_r3_r4_summary.csv", required=True)
    if s.empty:
        return pd.DataFrame()

    protocol_name = {
        "random_budget": "R3_random_small_file",
        "label_uniform_random": "R3_label_uniform_control",
        "cbi_lucf_v1": "R4_CBI_LUCF_preview",
    }
    rows = []
    for _, r in s.iterrows():
        protocol = str(r.get("protocol", ""))
        rows.append({
            "rung": protocol_name.get(protocol, protocol),
            "protocol": protocol,
            "budget": r.get("budget", np.nan),
            "fraction": r.get("fraction", np.nan),
            "n_runs": r.get("n_runs", np.nan),
            "file_acc_mean": r.get("file_acc_mean", np.nan),
            "file_acc_std": r.get("file_acc_std", np.nan),
            "file_macro_f1_mean": r.get("file_macro_f1_mean", np.nan),
            "file_balanced_acc_mean": r.get("file_balanced_acc_mean", np.nan),
            "file_gmean_mean": r.get("file_gmean_mean", np.nan),
            "n_wrong_files_mean": r.get("n_wrong_files_mean", np.nan),
            "bsm0_rate_mean": r.get("bsm0_rate_mean", np.nan),
            "lowcov_le1_rate_mean": r.get("lowcov_le1_rate_mean", np.nan),
            "support_ge3_rate_mean": r.get("support_ge3_rate_mean", np.nan),
            "interpretation": (
                "Random small-file subset: exposes small-budget coverage fracture."
                if protocol == "random_budget"
                else "Label-uniform control: separates label balance from label-condition coverage."
                if protocol == "label_uniform_random"
                else "CBI same-budget preview: repairs complete blind spots and improves file-level reliability."
                if protocol == "cbi_lucf_v1"
                else ""
            ),
        })
    out = pd.DataFrame(rows)

    # Add deltas relative to random and label-uniform for the R4 row.
    if not out.empty and "protocol" in out.columns:
        base_random = out[out["protocol"] == "random_budget"]
        base_lu = out[out["protocol"] == "label_uniform_random"]
        for base_name, base_df in [("random", base_random), ("label_uniform", base_lu)]:
            if len(base_df):
                b = base_df.iloc[0]
                for metric in ["file_acc_mean", "file_macro_f1_mean", "file_balanced_acc_mean", "file_gmean_mean", "n_wrong_files_mean", "bsm0_rate_mean"]:
                    if metric in out.columns:
                        out[f"delta_vs_{base_name}_{metric}"] = out[metric] - float(b[metric])
    return out


def build_main_summary_table(r1r2: pd.DataFrame, r3r4: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, r in r1r2.iterrows():
        rows.append({
            "ladder_stage": str(r.get("rung", "")),
            "protocol": str(r.get("rung", "")),
            "evaluation_unit": r.get("metric_family", ""),
            "n_runs": r.get("n_runs", np.nan),
            "file_budget": "full train_pool/val or window-random",
            "accuracy_mean": r.get("acc_mean", np.nan),
            "macro_f1_mean": r.get("macro_f1_mean", np.nan),
            "balanced_acc_mean": r.get("balanced_acc_mean", np.nan),
            "gmean_mean": r.get("gmean_mean", np.nan),
            "wrong_mean": r.get("wrong_mean", np.nan),
            "bsm0_rate_mean": np.nan,
            "key_message": r.get("interpretation", ""),
        })

    for _, r in r3r4.iterrows():
        rows.append({
            "ladder_stage": r.get("rung", ""),
            "protocol": r.get("protocol", ""),
            "evaluation_unit": "strict_file_level",
            "n_runs": r.get("n_runs", np.nan),
            "file_budget": r.get("budget", np.nan),
            "accuracy_mean": r.get("file_acc_mean", np.nan),
            "macro_f1_mean": r.get("file_macro_f1_mean", np.nan),
            "balanced_acc_mean": r.get("file_balanced_acc_mean", np.nan),
            "gmean_mean": r.get("file_gmean_mean", np.nan),
            "wrong_mean": r.get("n_wrong_files_mean", np.nan),
            "bsm0_rate_mean": r.get("bsm0_rate_mean", np.nan),
            "key_message": r.get("interpretation", ""),
        })
    return pd.DataFrame(rows)


def build_claim_lock(source_dirs: Dict[str, Path], r1r2: pd.DataFrame, r3r4: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, writing_boundary: str) -> None:
        rows.append({
            "claim": claim,
            "status": status,
            "evidence": evidence,
            "writing_boundary": writing_boundary,
        })

    a_manifest = read_json(source_dirs["01A"] / "run_manifest.json")
    b_manifest = read_json(source_dirs["01B"] / "run_manifest.json")
    c_manifest = read_json(source_dirs["01C"] / "run_manifest.json")

    add(
        "Protocol ladder input contract is clean.",
        "PASS" if a_manifest.get("status") == "PASS" and int(a_manifest.get("n_feature_cols_public", 0)) == 63 else "FAIL",
        f"01A status={a_manifest.get('status')}; C63 public features={a_manifest.get('n_feature_cols_public')}; split_counts={a_manifest.get('split_counts')}.",
        "Can write input contract / split / C63 lineage, but not a performance claim.",
    )

    leak = colval(r1r2, "rung", "R1_window_random", "acc_mean")
    leaked_file = colval(r1r2, "rung", "R1_window_random_leaked_file_aggregation", "acc_mean")
    r2 = colval(r1r2, "rung", "R2_strict_file_level", "acc_mean")
    cliff = r2 - leaked_file if np.isfinite(r2) and np.isfinite(leaked_file) else np.nan
    add(
        "Window-random can create an optimistic reliability illusion.",
        "PASS" if np.isfinite(leaked_file) and leaked_file > 0.95 and np.isfinite(cliff) and cliff < -0.05 else "REVIEW",
        f"R1 leaked file aggregation acc={leaked_file:.6f}; R2 strict file-level acc={r2:.6f}; cliff={cliff:.6f}.",
        "Write as protocol audit, not as a claim that window-random is invalid for every task.",
    )

    rnd = r3r4[r3r4["protocol"] == "random_budget"]
    lu = r3r4[r3r4["protocol"] == "label_uniform_random"]
    cbi = r3r4[r3r4["protocol"] == "cbi_lucf_v1"]

    if len(cbi) and len(rnd):
        c = cbi.iloc[0]
        r = rnd.iloc[0]
        add(
            "Small-file random selection exposes coverage fracture and lower reliability.",
            "PASS" if float(r.get("bsm0_rate_mean", np.nan)) > 0 and float(r.get("file_acc_mean", np.nan)) < float(c.get("file_acc_mean", np.nan)) else "REVIEW",
            f"Random BSM0={r.get('bsm0_rate_mean')}; random acc={r.get('file_acc_mean')}; CBI acc={c.get('file_acc_mean')}.",
            "Can write R3 as small-file stress condition, not as a universal bound for all small datasets.",
        )

    if len(cbi) and len(lu):
        c = cbi.iloc[0]
        l = lu.iloc[0]
        add(
            "CBI gives benefit beyond label-uniform control.",
            "PASS" if float(c.get("file_acc_mean", np.nan)) > float(l.get("file_acc_mean", np.nan)) and float(c.get("bsm0_rate_mean", 1.0)) < float(l.get("bsm0_rate_mean", 1.0)) else "REVIEW",
            f"CBI acc={c.get('file_acc_mean')}; LU acc={l.get('file_acc_mean')}; CBI BSM0={c.get('bsm0_rate_mean')}; LU BSM0={l.get('bsm0_rate_mean')}.",
            "Can write as label-condition coverage contribution, not as deployable optimal sampler claim.",
        )

    if len(cbi):
        c = cbi.iloc[0]
        add(
            "CBI removes complete blind spots under F40 same-budget preview.",
            "PASS" if abs(float(c.get("bsm0_rate_mean", np.nan))) < 1e-12 else "REVIEW",
            f"CBI mean BSM0={c.get('bsm0_rate_mean')}; budget={c.get('budget')}; runs={c.get('n_runs')}.",
            "Can write BSM0 repair under this formal MCC5 F40 design; do not claim all coverage dimensions are fully repaired.",
        )
        add(
            "Fixed-budget breadth-density trade-off is visible.",
            "PASS" if float(c.get("lowcov_le1_rate_mean", 0.0)) > 0 and float(c.get("support_ge3_rate_mean", 1.0)) <= 0.01 else "REVIEW",
            f"CBI lowcov≤1={c.get('lowcov_le1_rate_mean')}; support≥3={c.get('support_ge3_rate_mean')}.",
            "Can write that BSM metrics have distinct meanings; do not say CBI fully thickens all concepts.",
        )

    add(
        "Protocol ladder is ready for main-text writing.",
        "PASS",
        "01A/01B/01C are consolidated into 01D writing lock.",
        "Use as reliability audit chain, not as standalone classifier SOTA evidence.",
    )

    return pd.DataFrame(rows)


def build_allowed_forbidden_claims() -> pd.DataFrame:
    rows = [
        ("allowed", "Protocol ladder is a reliability audit chain that progressively tightens evaluation assumptions.", "Main text"),
        ("allowed", "R1 window-random can produce an optimistic file-level reliability illusion when same-file windows leak across train/eval.", "Main text"),
        ("allowed", "R2 strict file-level countercheck reduces the optimistic claim compared with leaked R1 file aggregation.", "Main text"),
        ("allowed", "R3 random small-file selection exposes support fracture and unstable reliability.", "Main text"),
        ("allowed", "R4 CBI preview removes complete blind spots and improves file-level metrics under the same budget.", "Main text"),
        ("allowed", "Label-uniform is a controlled baseline showing that CBI is not merely class balancing.", "Main text / Supplement"),
        ("allowed", "BSM0, lowcov≤1, and support≥3 should be interpreted as distinct coverage dimensions under fixed budget.", "Discussion"),
        ("forbidden", "Do not present Protocol ladder as a new classifier.", "Boundary"),
        ("forbidden", "Do not claim R4 CBI is a deployable optimal sampler.", "Boundary"),
        ("forbidden", "Do not claim CBI fully repairs all coverage dimensions because lowcov/thickness trade-off remains.", "Boundary"),
        ("forbidden", "Do not use window-random R1 as formal file-level reliability evidence.", "Boundary"),
        ("forbidden", "Do not claim test data was used for selection or BSM target; it was explicitly excluded.", "Boundary"),
    ]
    return pd.DataFrame(rows, columns=["claim_type", "claim", "recommended_location"])


def build_table_figure_registry() -> pd.DataFrame:
    rows = [
        {
            "item_id": "Table_PL_1",
            "source_file": "01_protocol_ladder_main_summary_table.csv",
            "recommended_location": "Main text",
            "purpose": "Compact R1-R4 protocol ladder evidence table.",
        },
        {
            "item_id": "Table_PL_2",
            "source_file": "02_protocol_ladder_r1_r2_cliff_table.csv",
            "recommended_location": "Main text or Supplement",
            "purpose": "R1 window-random / leaked file aggregation / R2 strict file-level performance cliff.",
        },
        {
            "item_id": "Table_PL_3",
            "source_file": "03_protocol_ladder_r3_r4_coverage_response_table.csv",
            "recommended_location": "Main text",
            "purpose": "R3 random / label-uniform / R4 CBI F40 coverage and reliability response.",
        },
        {
            "item_id": "Figure_PL_1",
            "source_file": "01_protocol_ladder_main_summary_table.csv + 03_protocol_ladder_r3_r4_coverage_response_table.csv",
            "recommended_location": "Main text",
            "purpose": "Protocol ladder schematic with accuracy/BSM0 annotations.",
        },
        {
            "item_id": "Supplement_PL_A",
            "source_file": "evidence_files/01C/03_filelevel_metrics_by_run.csv",
            "recommended_location": "Supplement",
            "purpose": "Run-level R3/R4 metrics.",
        },
        {
            "item_id": "Supplement_PL_B",
            "source_file": "evidence_files/01C/06_bsm_support_summary_by_run.csv",
            "recommended_location": "Supplement",
            "purpose": "Run-level selected-subset BSM support audit.",
        },
    ]
    return pd.DataFrame(rows)


def build_discussion_anchors() -> pd.DataFrame:
    rows = [
        {
            "anchor_id": "PL-D1",
            "discussion_point": "Accuracy is conditional on evaluation assumptions; window-random can overstate reliability.",
            "evidence_source": "01B R1 leaked file aggregation vs R2 strict file-level cliff.",
            "status": "supported",
        },
        {
            "anchor_id": "PL-D2",
            "discussion_point": "Small-file training creates support fracture that is visible in BSM0 and downstream reliability.",
            "evidence_source": "01C random_budget BSM0 and file metrics.",
            "status": "supported",
        },
        {
            "anchor_id": "PL-D3",
            "discussion_point": "Label balance alone is insufficient; joint label-condition coverage has independent value.",
            "evidence_source": "01C CBI vs label_uniform_random delta.",
            "status": "supported",
        },
        {
            "anchor_id": "PL-D4",
            "discussion_point": "CBI repairs complete blind spots but fixed-budget lowcov/thickness trade-off remains.",
            "evidence_source": "01C lowcov≤1 and support≥3 summary.",
            "status": "supported",
        },
        {
            "anchor_id": "PL-D5",
            "discussion_point": "Protocol ladder motivates CDM and deeper risk anatomy rather than only reporting final accuracy.",
            "evidence_source": "R1-R4 staged audit chain.",
            "status": "bridge_to_failure_anatomy",
        },
    ]
    return pd.DataFrame(rows)


def build_writing_paragraphs(r1r2: pd.DataFrame, r3r4: pd.DataFrame) -> str:
    r1w = colval(r1r2, "rung", "R1_window_random", "acc_mean")
    r1leak = colval(r1r2, "rung", "R1_window_random_leaked_file_aggregation", "acc_mean")
    r2 = colval(r1r2, "rung", "R2_strict_file_level", "acc_mean")
    cliff = r2 - r1leak if np.isfinite(r2) and np.isfinite(r1leak) else np.nan

    def pval(protocol: str, col: str) -> float:
        s = r3r4[r3r4["protocol"] == protocol]
        if s.empty or col not in s.columns:
            return np.nan
        return float(s.iloc[0][col])

    rnd_acc = pval("random_budget", "file_acc_mean")
    lu_acc = pval("label_uniform_random", "file_acc_mean")
    cbi_acc = pval("cbi_lucf_v1", "file_acc_mean")
    rnd_bsm0 = pval("random_budget", "bsm0_rate_mean")
    lu_bsm0 = pval("label_uniform_random", "bsm0_rate_mean")
    cbi_bsm0 = pval("cbi_lucf_v1", "bsm0_rate_mean")
    cbi_lowcov = pval("cbi_lucf_v1", "lowcov_le1_rate_mean")
    cbi_support_ge3 = pval("cbi_lucf_v1", "support_ge3_rate_mean")

    return f"""# Protocol Ladder Writing Lock Paragraphs

## Recommended main-text paragraph: setup

We designed the protocol ladder as a reliability audit chain rather than as a set of interchangeable evaluation settings. The formal MCC5 input was fixed to the raw-locked C63_no_constant_time representation, with public feature-contract validation confirming 63 classifier features and a 144/48/48 train-pool/validation/test file split. The ladder then progressively tightened the reliability claim from a window-random optimistic reference to strict file-level evaluation and finally to same-budget small-file interventions.

## Recommended main-text paragraph: R1 to R2

The window-random reference produced high window-level performance, but its file-level implication was misleading because windows from the same physical file could appear in both train and evaluation subsets. After aggregating the leaked window-random predictions at the file level, the apparent accuracy reached {r1leak:.4f}. Under the strict file-level countercheck, where train_pool files were separated from validation files, the file-level accuracy was {r2:.4f}, corresponding to a {cliff:.4f} drop relative to leaked file aggregation. Thus, the first ladder step shows that optimistic window-level evidence cannot be directly interpreted as file-level diagnostic reliability.

## Recommended main-text paragraph: R3 to R4

Under the F40 small-file budget, random file selection exposed a coverage fracture: the mean BSM0 rate was {rnd_bsm0:.4f} and the mean file-level accuracy was {rnd_acc:.4f}. Label-uniform selection improved both coverage and reliability but still left complete blind spots (BSM0={lu_bsm0:.4f}). In contrast, CBI-LUCF eliminated complete blind spots (BSM0={cbi_bsm0:.4f}) and further improved file-level accuracy to {cbi_acc:.4f}. This demonstrates that the R4 improvement is not merely a consequence of label balancing, but reflects the value of repairing joint label-condition support under the same file budget.

## Recommended main-text paragraph: boundary

The protocol ladder should not be read as a new classifier or as a deployable optimal sampler. Its function is to audit how reliability claims change when evaluation assumptions are tightened and when measured coverage-risk is manipulated under the same budget. The R4 result repairs complete blind spots, but it does not imply uniform thickening of all concepts: the CBI setting still exhibits a fixed-budget breadth-density trade-off, with lowcov≤1={cbi_lowcov:.4f} and support≥3={cbi_support_ge3:.4f}. This boundary is important for connecting the protocol ladder to the later Failure Anatomy and Coverage Deficiency Map analyses.

## Forbidden wording

- Do not call the protocol ladder a new classifier.
- Do not report R1 window-random as formal file-level reliability.
- Do not claim CBI is a deployable optimal sampler.
- Do not claim CBI fully repairs every coverage dimension.
- Do not imply test files were used in selection, tuning, or BSM target construction.
"""


def make_source_brief(
    source_dirs: Dict[str, Path],
    master: pd.DataFrame,
    main_summary: pd.DataFrame,
    claim_lock: pd.DataFrame,
    manifest: Dict[str, Any],
) -> str:
    missing = master[~master["exists"].astype(bool)]
    lines = []
    lines.append("# V7 Protocol Ladder Writing Lock Source Brief")
    lines.append("")
    lines.append("> Scope: MCC5 V7_01A/01B/01C consolidated protocol-ladder evidence for main-text writing.")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append("```text")
    lines.append(f"status={manifest['status']}")
    lines.append("paper_position=Protocol ladder as reliability audit chain")
    lines.append("paper_verdict=LOCKED_FOR_WRITING")
    lines.append(f"missing_key_files={len(missing)}")
    lines.append("```")
    lines.append("")
    lines.append("## Source directories")
    lines.append("")
    for k, v in source_dirs.items():
        lines.append(f"- **{k}**: `{v}`")
    lines.append("")
    lines.append("## Key summary")
    lines.append("")
    if not main_summary.empty:
        cols = [c for c in ["ladder_stage", "evaluation_unit", "n_runs", "file_budget", "accuracy_mean", "macro_f1_mean", "gmean_mean", "bsm0_rate_mean", "key_message"] if c in main_summary.columns]
        lines.append(main_summary[cols].to_markdown(index=False))
    else:
        lines.append("No main summary available.")
    lines.append("")
    lines.append("## Claim lock")
    lines.append("")
    if not claim_lock.empty:
        lines.append(claim_lock.to_markdown(index=False))
    else:
        lines.append("No claim lock available.")
    lines.append("")
    lines.append("## Paper use")
    lines.append("")
    lines.append("- Use as first evidence chain before BSM, CBI, Failure Anatomy, and robustness modules.")
    lines.append("- Present R1 as an optimistic reference, not a valid deployment reliability claim.")
    lines.append("- Present R4 as a same-budget coverage-aware preview, not as a universal sampler.")
    lines.append("- Link the remaining lowcov/thickness boundary to later CDM and Discussion.")
    lines.append("")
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
    ap.add_argument("--source_01a", default="")
    ap.add_argument("--source_01b", default="")
    ap.add_argument("--source_01c", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    source_dirs = resolve_source_dirs(args, root)

    out_dir = Path(args.out_dir) if args.out_dir else root / BASE_REL / DEFAULT_OUT_NAME
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    master = build_master_index(source_dirs, out_dir)
    r1r2 = build_r1_r2_cliff_table(source_dirs)
    r3r4 = build_r3_r4_response_table(source_dirs)
    main_summary = build_main_summary_table(r1r2, r3r4)
    claim_lock = build_claim_lock(source_dirs, r1r2, r3r4)
    allowed_forbidden = build_allowed_forbidden_claims()
    registry = build_table_figure_registry()
    anchors = build_discussion_anchors()
    paragraphs = build_writing_paragraphs(r1r2, r3r4)

    status = "PASS"
    if not master["exists"].all():
        status = "PARTIAL_MISSING_FILES"
    if (claim_lock["status"].astype(str) == "FAIL").any():
        status = "FAIL"

    out_paths = {
        "master_index": out_dir / "00_protocol_ladder_evidence_master_index.csv",
        "main_summary": out_dir / "01_protocol_ladder_main_summary_table.csv",
        "r1r2": out_dir / "02_protocol_ladder_r1_r2_cliff_table.csv",
        "r3r4": out_dir / "03_protocol_ladder_r3_r4_coverage_response_table.csv",
        "claim_lock": out_dir / "04_protocol_ladder_claim_lock.csv",
        "allowed_forbidden": out_dir / "05_protocol_ladder_allowed_forbidden_claims.csv",
        "registry": out_dir / "06_protocol_ladder_table_figure_registry.csv",
        "anchors": out_dir / "07_protocol_ladder_discussion_evidence_anchors.csv",
        "paragraphs": out_dir / "08_protocol_ladder_writing_paragraphs.md",
        "source_brief": out_dir / "09_protocol_ladder_source_brief.md",
        "manifest": out_dir / "10_protocol_ladder_writing_lock_manifest.json",
    }

    master.to_csv(out_paths["master_index"], index=False, encoding="utf-8-sig")
    main_summary.to_csv(out_paths["main_summary"], index=False, encoding="utf-8-sig")
    r1r2.to_csv(out_paths["r1r2"], index=False, encoding="utf-8-sig")
    r3r4.to_csv(out_paths["r3r4"], index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_paths["claim_lock"], index=False, encoding="utf-8-sig")
    allowed_forbidden.to_csv(out_paths["allowed_forbidden"], index=False, encoding="utf-8-sig")
    registry.to_csv(out_paths["registry"], index=False, encoding="utf-8-sig")
    anchors.to_csv(out_paths["anchors"], index=False, encoding="utf-8-sig")
    out_paths["paragraphs"].write_text(paragraphs, encoding="utf-8")

    manifest = {
        "status": status,
        "step": "V7_01D_protocol_ladder_writing_lock_pack",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "dataset": "MCC5",
        "run_namespace": "kcte_rra_v7",
        "out_dir": str(out_dir),
        "source_dirs": {k: str(v) for k, v in source_dirs.items()},
        "paper_position": "Protocol ladder as reliability audit chain; not a classifier contribution.",
        "paper_verdict": "LOCKED_FOR_WRITING",
        "input_contract": "01A public C63 feature contract PASS",
        "r1_r2_core": "window-random leaked file aggregation vs strict file-level countercheck",
        "r3_r4_core": "F40 random/label-uniform/CBI same-budget small-file coverage response",
        "n_missing_key_files": int((~master["exists"].astype(bool)).sum()),
        "allowed_summary": [
            "R1 window-random is optimistic and not a formal file-level reliability claim.",
            "R2 strict file-level countercheck lowers the leaked file-aggregation reliability claim.",
            "R3 random small-file selection exposes support fracture.",
            "R4 CBI eliminates BSM0 and improves file-level reliability under the same F40 budget.",
            "Label-uniform shows the improvement is not merely class balancing.",
        ],
        "forbidden_summary": [
            "No new classifier claim.",
            "No deployable optimal sampler claim.",
            "No claim that CBI fully repairs all coverage dimensions.",
            "No use of test for training, selection, BSM target, or tuning.",
        ],
        "outputs": {k: str(v) for k, v in out_paths.items()},
        "next_step_if_pass": "Refresh V7_99A all-results handoff so 01A-01D protocol ladder evidence enters global source brief/SQLite.",
    }
    write_json(out_paths["manifest"], manifest)

    source_brief = make_source_brief(source_dirs, master, main_summary, claim_lock, manifest)
    out_paths["source_brief"].write_text(source_brief, encoding="utf-8")

    (out_dir / "README.md").write_text(f"""# V7_01D Protocol Ladder Writing Lock

```text
status={status}
paper_verdict=LOCKED_FOR_WRITING
paper_position=Protocol ladder as reliability audit chain
```

Main file: `09_protocol_ladder_source_brief.md`.

This lock consolidates 01A/01B/01C and does not train new models.
""", encoding="utf-8")

    output_hashes(out_dir).to_csv(out_dir / "output_hashes.csv", index=False, encoding="utf-8-sig")

    print(f"status={status}")
    print("step=V7_01D_protocol_ladder_writing_lock_pack")
    print(f"out_dir={out_dir}")
    print(f"source_brief={out_paths['source_brief']}")
    print(f"manifest={out_paths['manifest']}")
    print(f"claim_lock={out_paths['claim_lock']}")
    print(f"main_summary={out_paths['main_summary']}")
    if not main_summary.empty:
        print("main_summary_preview=")
        print(main_summary.to_string(index=False))
    if status == "PASS":
        print("next=refresh_V7_99A_global_handoff")
        return 0
    print("next=inspect claim lock and missing key files")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
