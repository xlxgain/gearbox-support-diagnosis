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


DEFAULT_04A_DIR = r"outputs\kcte_rra_v7\MCC5\04_failure_anatomy_cdm\main\results\V7_04A_mcc5_failure_anatomy_file_state_bank"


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


def _detect_file_col(df: pd.DataFrame) -> str:
    candidates = ["file_key", "record_id", "relative_path", "source_relative_path", "filename", "file_name"]
    for c in candidates:
        if c in df.columns:
            return c
    # Fallback: any column that appears to be a file id and varies across rows.
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["file", "record", "relative_path", "source"]):
            if df[c].nunique(dropna=False) > 1:
                return c
    raise ValueError(f"Cannot detect file-level id column from columns={list(df.columns)}")


def _transition_summary(transition_bank: pd.DataFrame, file_col: str) -> pd.DataFrame:
    rows = []
    group_cols = ["transition", "left_selector", "right_selector", "classifier", "fraction", "budget"]
    required = group_cols + ["transition_state", "delta_correct", file_col]
    missing = [c for c in required if c not in transition_bank.columns]
    if missing:
        raise ValueError(f"transition_bank missing columns: {missing}")

    for key, g in transition_bank.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_pairs"] = int(len(g))
        row["n_val_files"] = int(g[file_col].nunique())
        row["n_repeats_estimated"] = int(round(len(g) / max(row["n_val_files"], 1)))

        for state, gg in g.groupby("transition_state"):
            row[f"n_{state}"] = int(len(gg))
            row[f"rate_{state}"] = float(len(gg) / len(g))

        # Ensure absent states are filled with zeros.
        for state in ["rescued", "persistent_wrong", "regressed", "stable_correct"]:
            row.setdefault(f"n_{state}", 0)
            row.setdefault(f"rate_{state}", 0.0)

        row["mean_delta_correct"] = float(pd.to_numeric(g["delta_correct"], errors="coerce").mean())

        for metric in ["same_concept_support", "bsm0", "lowcov_le1", "lowcov_le2", "density_risk_a1p0"]:
            if metric not in g.columns:
                continue
            for state in ["rescued", "persistent_wrong", "regressed", "stable_correct"]:
                sub = pd.to_numeric(g.loc[g["transition_state"].eq(state), metric], errors="coerce").dropna()
                row[f"{state}_{metric}_mean"] = float(sub.mean()) if len(sub) else np.nan
        rows.append(row)

    return pd.DataFrame(rows)


def _refresh_key_claims(path: Path, claim_gate: pd.DataFrame, transition_summary: pd.DataFrame) -> None:
    text = f"""# V7_04A MCC5 Failure Anatomy file-state bank

## Status

```text
V7_04A = FILE_STATE_BANK_READY
transition_summary_n_val_files = FIXED
```

This step does not retrain any model. It constructs a unified file-state bank for Failure Anatomy / CDM from current V7 MCC5 outputs and raw-locked feature/split metadata.

## Claim gate

{claim_gate.to_markdown(index=False)}

## Transition summary preview

{transition_summary.head(20).to_markdown(index=False) if len(transition_summary) else "_No transition summary generated._"}

## Interpretation boundary

```text
CBI manipulates the support structure.
Failure Anatomy inspects the error structure.
This file-state bank is the common source for all later error-state claims.
```
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--dir_04a", type=str, default=DEFAULT_04A_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dir_04a = Path(args.dir_04a)
    if not dir_04a.is_absolute():
        dir_04a = (root / dir_04a).resolve()
    if not dir_04a.exists():
        raise FileNotFoundError(f"04A output dir not found: {dir_04a}")

    transition_bank_path = dir_04a / "07_transition_bank_primary.csv"
    transition_summary_path = dir_04a / "08_transition_summary_primary.csv"
    claim_gate_path = dir_04a / "09_anatomy_ready_claim_gate.csv"
    key_claims_path = dir_04a / "10_key_claims.md"

    if not transition_bank_path.exists():
        raise FileNotFoundError(f"Missing transition bank: {transition_bank_path}")
    if not claim_gate_path.exists():
        raise FileNotFoundError(f"Missing claim gate: {claim_gate_path}")

    backup_path = dir_04a / "08_transition_summary_primary.before_nval_fix.csv"
    if backup_path.exists() and not args.overwrite:
        raise FileExistsError(f"Backup already exists: {backup_path}. Use --overwrite.")

    old_summary = pd.read_csv(transition_summary_path) if transition_summary_path.exists() else pd.DataFrame()
    old_summary.to_csv(backup_path, index=False, encoding="utf-8-sig")

    transition_bank = pd.read_csv(transition_bank_path)
    claim_gate = pd.read_csv(claim_gate_path)
    file_col = _detect_file_col(transition_bank)
    new_summary = _transition_summary(transition_bank, file_col=file_col)
    new_summary.to_csv(transition_summary_path, index=False, encoding="utf-8-sig")

    _refresh_key_claims(key_claims_path, claim_gate, new_summary)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_04A_fix_transition_summary_n_val_files",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "operation": "summary recomputation only; no training and no metric recomputation",
        "dir_04a": dir_04a,
        "transition_bank": transition_bank_path,
        "transition_bank_sha256": _sha256_file(transition_bank_path),
        "detected_file_col": file_col,
        "old_summary_backup": backup_path,
        "new_summary": transition_summary_path,
        "new_summary_sha256": _sha256_file(transition_summary_path),
        "n_summary_rows": int(len(new_summary)),
        "n_val_files_min": int(new_summary["n_val_files"].min()) if len(new_summary) else 0,
        "n_val_files_max": int(new_summary["n_val_files"].max()) if len(new_summary) else 0,
        "n_repeats_estimated_unique": sorted(new_summary["n_repeats_estimated"].dropna().astype(int).unique().tolist()) if len(new_summary) else [],
    }
    manifest_path = dir_04a / "04A_nval_fix_manifest.json"
    _write_json(manifest_path, manifest)

    paths = {
        "transition_bank": transition_bank_path,
        "old_summary_backup": backup_path,
        "fixed_transition_summary": transition_summary_path,
        "claim_gate": claim_gate_path,
        "key_claims": key_claims_path,
        "nval_fix_manifest": manifest_path,
    }
    hashes_path = dir_04a / "12_nval_fix_output_hashes.csv"
    _output_hashes(paths).to_csv(hashes_path, index=False, encoding="utf-8-sig")

    print("PASS: V7_04A transition summary n_val_files fixed.")
    print(f"dir_04a={dir_04a}")
    print(f"detected_file_col={file_col}")
    print(f"summary={transition_summary_path}")
    print(f"n_summary_rows={len(new_summary)}")
    print(f"n_val_files_range={new_summary['n_val_files'].min()} to {new_summary['n_val_files'].max()}")
    print(f"n_repeats_estimated_unique={sorted(new_summary['n_repeats_estimated'].dropna().astype(int).unique().tolist())}")


if __name__ == "__main__":
    main()
