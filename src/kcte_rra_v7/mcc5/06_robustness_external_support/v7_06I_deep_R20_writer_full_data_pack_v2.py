#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_06I_deep_R20_writer_full_data_pack_v2.py

Purpose
-------
Create a full, writer-facing R20 deep data pack from ACTUAL local V7 R20 outputs,
not from screenshots or manually typed values.

It collects and exports:
- R20 06A raw-signal full-run outputs
- R20 06B deep BSM anatomy outputs
- R20 06C tail-floor/BSM response audit outputs
- R20 06D deep writing-lock outputs
- R20 06E deep handoff outputs
- R20 06G consistency-audit outputs
- Optional R20 99F current paper-state source pack metadata

It produces:
- R20_deep_writer_full_source_brief.md
- R20_deep_writer_full_results.sqlite
- 00_source_file_inventory.csv
- 01_r20_06a_candidate_outputs.csv
- 02_r20_main_result_table.csv
- 03_r20_cbi_deltas.csv
- 04_r20_vs_r10_comparison.csv
- 05_r20_claim_audit.csv
- 06_r20_discussion_intro_anchor.csv
- 07_table_import_status.csv
- 08_forbidden_or_boundary_rows.csv
- 09_r20_deep_writer_update_instructions.md
- run_manifest.json
- R20_deep_writer_full_data_bundle.zip

No training. No modification of evidence outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sqlite3
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


BASE_RESULTS_REL = Path("outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results")
DEFAULT_OUT_REL = Path("outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06I_deep_R20_writer_full_data_pack_v2")
OPTIONAL_99F_R20_REL = Path("outputs/kcte_rra_v7/99_paper_feasibility_handoff/main/results/V7_99F_current_paper_state_source_pack_R20_deep")

REQ_06A_FILES = [
    "04_file_meta_used.csv",
    "05_selected_files_by_protocol_seed.csv",
    "06_bsm_by_protocol_seed.csv",
    "08_filelevel_metrics_by_run.csv",
    "10_file_predictions_by_run.csv",
    "13_deep_bsm_reliability_summary.csv",
    "16_deep_claim_gate.csv",
]

EXPECTED_PACKS = {
    "06B_R20_deep_bsm_anatomy": "V7_06B_R20_mcc5_deep_bsm_anatomy_pack",
    "06C_R20_tail_floor_audit": "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit",
    "06D_R20_writing_lock": "V7_06D_R20_mcc5_deep_writing_lock_pack",
    "06E_R20_handoff": "V7_06E_R20_mcc5_deep_handoff_pack",
    "06G_R20_consistency_audit": "V7_06G_deep_R20_consistency_audit",
}

ALLOWED_EXT = {".csv", ".json", ".md", ".txt", ".png", ".jpg", ".jpeg", ".svg", ".pdf", ".sqlite", ".db"}
CLAIM_PAT = re.compile(r"(claim|gate|forbidden|boundary|lock|audit|intro|discussion|brief)", re.IGNORECASE)


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        xf = float(x)
        if math.isnan(xf):
            return None
        return xf
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {}
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    return {}


def read_text(path: Path, max_chars: int = 2_000_000) -> str:
    if not path.exists() or not path.is_file():
        return ""
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return path.read_text(encoding=enc, errors="ignore")[:max_chars]
        except Exception:
            pass
    return ""


def read_csv_any(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    try:
        return pd.read_csv(path, engine="python", encoding_errors="ignore")
    except Exception:
        return pd.DataFrame()


def sha256_file(path: Path, max_bytes: int = 2 * 1024 * 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_bytes:
        return "SKIPPED_LARGE"
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rel_or_abs(root: Path, p: Path) -> str:
    try:
        return str(p.relative_to(root))
    except Exception:
        return str(p)


def resolve(root: Path, p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def has_required_06a_files(p: Path) -> bool:
    return p.is_dir() and all((p / f).exists() for f in REQ_06A_FILES)


def inspect_06a_dir(p: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "path": str(p),
        "name": p.name,
        "exists": p.exists(),
        "has_required_files": has_required_06a_files(p),
        "missing": [f for f in REQ_06A_FILES if not (p / f).exists()],
        "n_rows": 0,
        "n_repeats": 0,
        "min_repeat": None,
        "max_repeat": None,
        "n_arch": 0,
        "n_protocols": 0,
        "n_status_fail": None,
        "n_test_rows_used_max": None,
        "mtime": p.stat().st_mtime if p.exists() else 0,
    }
    metrics = p / "08_filelevel_metrics_by_run.csv"
    if metrics.exists():
        df = read_csv_any(metrics)
        out["n_rows"] = int(len(df))
        if "repeat_id" in df.columns:
            rep = pd.to_numeric(df["repeat_id"], errors="coerce").dropna()
            out["n_repeats"] = int(rep.nunique()) if len(rep) else 0
            out["min_repeat"] = int(rep.min()) if len(rep) else None
            out["max_repeat"] = int(rep.max()) if len(rep) else None
        if "architecture" in df.columns:
            out["n_arch"] = int(df["architecture"].astype(str).nunique())
        if "protocol" in df.columns:
            out["n_protocols"] = int(df["protocol"].astype(str).nunique())
        if "status" in df.columns:
            out["n_status_fail"] = int((df["status"].astype(str) != "PASS").sum())
        if "n_test_rows_used" in df.columns:
            out["n_test_rows_used_max"] = int(pd.to_numeric(df["n_test_rows_used"], errors="coerce").fillna(0).max())
    return out


def find_06a_candidates(base: Path) -> pd.DataFrame:
    rows = []
    if not base.exists():
        return pd.DataFrame()
    for p in base.iterdir():
        if p.is_dir():
            info = inspect_06a_dir(p)
            if info["has_required_files"]:
                rows.append(info)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["n_repeats", "n_rows", "mtime"], ascending=[False, False, False])
    return df


def pick_r20_06a(root: Path, base: Path, explicit: str = "") -> Tuple[Path, pd.DataFrame]:
    candidates = find_06a_candidates(base)
    if explicit:
        p = resolve(root, explicit).resolve()
        info = inspect_06a_dir(p)
        if not info["has_required_files"]:
            raise FileNotFoundError(f"explicit --source_06a_r20 invalid: {info}")
        if int(info["n_repeats"]) < 20 and int(info["n_rows"]) < 120:
            raise RuntimeError(f"explicit --source_06a_r20 is not R20-like: {info}")
        return p, candidates

    if candidates.empty:
        raise FileNotFoundError(f"No 06A candidate with required files under {base}")

    r20 = candidates[(candidates["n_repeats"].fillna(0).astype(int) >= 20) | (candidates["n_rows"].fillna(0).astype(int) >= 120)]
    if r20.empty:
        raise RuntimeError(f"No R20-like 06A candidate found. candidates={candidates.to_dict(orient='records')}")
    return Path(str(r20.iloc[0]["path"])), candidates


def require_dir(base: Path, name: str) -> Path:
    p = base / name
    if p.exists():
        return p
    # fallback newest prefix
    cand = [q for q in base.iterdir() if q.is_dir() and q.name.startswith(name)] if base.exists() else []
    if not cand:
        raise FileNotFoundError(f"missing required pack: {name}")
    cand.sort(key=lambda q: q.stat().st_mtime, reverse=True)
    return cand[0]


def classify_file(path: Path) -> str:
    n = path.name.lower()
    ext = path.suffix.lower()
    if ext == ".csv":
        if CLAIM_PAT.search(n):
            return "claim_or_audit_csv"
        if "summary" in n or "table" in n or "metrics" in n:
            return "summary_or_metrics_csv"
        if "prediction" in n or "selected" in n or "bsm" in n:
            return "data_csv"
        return "csv"
    if ext == ".json":
        return "manifest_json" if "manifest" in n else "json"
    if ext in {".md", ".txt"}:
        return "brief_or_text"
    if ext in {".png", ".jpg", ".jpeg", ".svg", ".pdf"}:
        return "figure_or_visual"
    if ext in {".sqlite", ".db"}:
        return "sqlite_db"
    return "other"


def scan_pack(root: Path, module_id: str, module_name: str, path: Path, max_copy_bytes: int) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for p in sorted(path.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in ALLOWED_EXT:
            continue
        rel = p.relative_to(path)
        size = p.stat().st_size
        rows.append({
            "module_id": module_id,
            "module_name": module_name,
            "pack_path": str(path),
            "source_path": str(p),
            "relative_path": str(rel),
            "file_name": p.name,
            "file_ext": p.suffix.lower(),
            "file_class": classify_file(p),
            "size_bytes": int(size),
            "copy_eligible": bool(size <= max_copy_bytes and p.suffix.lower() != ".zip"),
            "sha256": sha256_file(p),
        })
    return rows


def sanitize_table_name(module_id: str, rel: str, used: set[str]) -> str:
    base = f"{module_id}__{Path(rel).with_suffix('')}"
    base = re.sub(r"[^0-9A-Za-z_]+", "_", base)
    base = re.sub(r"_+", "_", base).strip("_").lower()[:120]
    if not base:
        base = f"{module_id.lower()}__table"
    name = base
    i = 2
    while name in used:
        suffix = f"_{i}"
        name = base[:120-len(suffix)] + suffix
        i += 1
    used.add(name)
    return name


def insert_meta_column(df: pd.DataFrame, loc: int, base_name: str, value: str) -> None:
    """
    Insert provenance metadata without failing when a CSV already contains
    __source_* columns from an upstream source pack.
    """
    name = base_name
    if name in df.columns:
        name = f"__pack_{base_name.lstrip('_')}"
    i = 2
    final_name = name
    while final_name in df.columns:
        final_name = f"{name}_{i}"
        i += 1
    df.insert(min(loc, len(df.columns)), final_name, value)


def import_csvs(inventory: pd.DataFrame, sqlite_path: Path, max_csv_bytes: int) -> pd.DataFrame:
    used: set[str] = set()
    rows = []
    conn = sqlite3.connect(str(sqlite_path))
    try:
        for _, r in inventory.iterrows():
            if str(r["file_ext"]).lower() != ".csv":
                continue
            src = Path(str(r["source_path"]))
            if not src.exists():
                rows.append({"module_id": r["module_id"], "relative_path": r["relative_path"], "table_name": "", "status": "MISSING", "n_rows": 0, "n_cols": 0})
                continue
            if int(r["size_bytes"]) > max_csv_bytes:
                rows.append({"module_id": r["module_id"], "relative_path": r["relative_path"], "table_name": "", "status": "SKIPPED_LARGE", "n_rows": 0, "n_cols": 0})
                continue
            df = read_csv_any(src)
            if df.empty and src.stat().st_size > 0 and len(df.columns) == 0:
                rows.append({"module_id": r["module_id"], "relative_path": r["relative_path"], "table_name": "", "status": "READ_EMPTY_OR_FAILED", "n_rows": 0, "n_cols": 0})
                continue
            table = sanitize_table_name(str(r["module_id"]), str(r["relative_path"]), used)
            insert_meta_column(df, 0, "__source_module_id", str(r["module_id"]))
            insert_meta_column(df, 1, "__source_relative_path", str(r["relative_path"]))
            insert_meta_column(df, 2, "__source_file_name", str(r["file_name"]))
            df.to_sql(table, conn, if_exists="replace", index=False)
            rows.append({"module_id": r["module_id"], "relative_path": r["relative_path"], "table_name": table, "status": "IMPORTED", "n_rows": int(df.shape[0]), "n_cols": int(df.shape[1])})
    finally:
        conn.close()
    return pd.DataFrame(rows)


def copy_inventory(inventory: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    copied = []
    for _, r in inventory.iterrows():
        src = Path(str(r["source_path"]))
        if not bool(r["copy_eligible"]) or not src.exists():
            copied.append("")
            continue
        dst = out_dir / "evidence_files" / str(r["module_id"]) / str(r["relative_path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(str(dst))
    out = inventory.copy()
    out["copied_path"] = copied
    return out


def find_col(df: pd.DataFrame, names: List[str]) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n in df.columns:
            return n
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def metric_cols(df: pd.DataFrame) -> Dict[str, str]:
    aliases = {
        "n_repeats": ["n_repeats", "n_runs"],
        "file_acc": ["file_acc_mean", "accuracy_mean", "file_acc"],
        "macro_f1": ["file_macro_f1_mean", "macro_f1_mean", "file_macro_f1"],
        "balanced_acc": ["file_balanced_acc_mean", "balanced_acc_mean", "file_balanced_acc"],
        "gmean": ["file_gmean_mean", "gmean_mean", "file_gmean"],
        "min_recall": ["file_min_recall_mean", "min_recall_mean", "file_min_recall"],
        "wrong_files": ["n_wrong_files_mean", "wrong_mean", "n_wrong_files"],
        "bsm0": ["bsm0_rate", "bsm0_rate_mean"],
        "lowcov_le1": ["lowcov_le1_rate", "lowcov_le1_rate_mean"],
        "support_ge3": ["support_ge3_rate", "support_ge3_rate_mean"],
        "density": ["density_bsm_alpha_1p0_mean", "density_risk_mean", "density_bsm_mean"],
    }
    out = {}
    for k, names in aliases.items():
        c = find_col(df, names)
        if c:
            out[k] = c
    return out


def make_main_display(main: pd.DataFrame) -> pd.DataFrame:
    cols = metric_cols(main)
    keep = ["architecture", "protocol"]
    rename = {}
    for k in ["n_repeats", "file_acc", "macro_f1", "balanced_acc", "gmean", "min_recall", "wrong_files", "bsm0", "lowcov_le1", "support_ge3", "density"]:
        if k in cols:
            keep.append(cols[k])
            rename[cols[k]] = k
    out = main[keep].copy().rename(columns=rename)
    for c in out.columns:
        if c not in {"architecture", "protocol"}:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def safe_value(df: pd.DataFrame, arch: str, protocol: str, col: str) -> float:
    if col not in df.columns:
        return np.nan
    sub = df[(df["architecture"].astype(str) == arch) & (df["protocol"].astype(str) == protocol)]
    if sub.empty:
        return np.nan
    return float(pd.to_numeric(pd.Series([sub.iloc[0][col]]), errors="coerce").iloc[0])


def compute_deltas(main_disp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [c for c in main_disp.columns if c not in {"architecture", "protocol", "n_repeats"}]
    for arch in sorted(main_disp["architecture"].astype(str).unique()):
        for base in ["random_budget", "label_uniform_random"]:
            for m in metrics:
                b = safe_value(main_disp, arch, base, m)
                c = safe_value(main_disp, arch, "cbi_lucf_v1", m)
                if pd.isna(b) or pd.isna(c):
                    continue
                desired = "down" if m in {"wrong_files", "bsm0", "lowcov_le1", "density"} else "up"
                delta = c - b
                status = "OK" if ((desired == "up" and delta > 0) or (desired == "down" and delta < 0)) else "REVIEW"
                rows.append({
                    "architecture": arch,
                    "baseline": base,
                    "metric": m,
                    "baseline_value": b,
                    "cbi_value": c,
                    "delta_cbi_minus_baseline": delta,
                    "desired_direction": desired,
                    "direction_status": status,
                })
    return pd.DataFrame(rows)


def make_brief(status: Dict[str, Any], main_disp: pd.DataFrame, deltas: pd.DataFrame, audit: pd.DataFrame, intro: pd.DataFrame, table_import: pd.DataFrame) -> str:
    lines = []
    lines.append("# R20 Deep Writer Full Data Pack")
    lines.append("")
    lines.append("## 1. Status")
    lines.append("")
    lines.append("```text")
    for k, v in status.items():
        if isinstance(v, (str, int, float, bool)):
            lines.append(f"{k}={v}")
    lines.append("```")
    lines.append("")
    lines.append("## 2. R20 main table")
    lines.append("")
    lines.append(main_disp.to_markdown(index=False))
    lines.append("")
    lines.append("## 3. CBI deltas")
    lines.append("")
    lines.append(deltas.to_markdown(index=False) if not deltas.empty else "_No delta table._")
    lines.append("")
    lines.append("## 4. Claim audit")
    lines.append("")
    lines.append(audit.to_markdown(index=False) if not audit.empty else "_No claim audit._")
    lines.append("")
    lines.append("## 5. Discussion intro anchor")
    lines.append("")
    if not intro.empty:
        show_cols = [c for c in ["anchor_id", "location", "status", "cn_text", "en_text"] if c in intro.columns]
        lines.append(intro[show_cols].to_markdown(index=False))
    else:
        lines.append("_No intro anchor table._")
    lines.append("")
    lines.append("## 6. Writer update mandate")
    lines.append("")
    lines.append("- Replace all deep-related `10 repeats` statements with `20 independent repeats`.")
    lines.append("- Use R20 actual tables, especially `02_r20_main_result_table.csv` and `03_r20_cbi_deltas.csv`.")
    lines.append("- Keep the module as `raw-signal neural stress test / Discussion anchor`.")
    lines.append("- Do not write a new deep-learning method, SOTA benchmark, solved weak-class tail-floor, or validated BSM-guided PINN/GAN/loss method.")
    lines.append("- Valid Discussion lead-in: coverage repair improves support exposure and average reliability, but weak-class/tail-floor remains; BSM/CDM may guide future targeted supervision only as outlook.")
    lines.append("")
    lines.append("## 7. SQLite import summary")
    lines.append("")
    if not table_import.empty:
        lines.append(table_import.groupby(["module_id", "status"], dropna=False).size().reset_index(name="n_tables").to_markdown(index=False))
    else:
        lines.append("_No table import._")
    lines.append("")
    return "\n".join(lines)


def zip_dir(src: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file() and p != zip_path:
                z.write(p, arcname=str(p.relative_to(src)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT_REL))
    ap.add_argument("--source_06a_r20", default="")
    ap.add_argument("--max_copy_mb", type=float, default=300.0)
    ap.add_argument("--max_csv_import_mb", type=float, default=300.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    base = root / BASE_RESULTS_REL
    out_dir = resolve(root, args.out_dir)
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_copy_bytes = int(args.max_copy_mb * 1024 * 1024)
    max_csv_bytes = int(args.max_csv_import_mb * 1024 * 1024)

    r20_06a, candidates = pick_r20_06a(root, base, args.source_06a_r20)
    r20_06a_info = inspect_06a_dir(r20_06a)

    pack_paths = {
        "06A_R20_full_run": r20_06a,
    }
    for module_id, dirname in EXPECTED_PACKS.items():
        pack_paths[module_id] = require_dir(base, dirname)

    optional_99f = root / OPTIONAL_99F_R20_REL
    if optional_99f.exists():
        pack_paths["99F_R20_current_paper_state_source_pack"] = optional_99f

    inventory_rows = []
    for module_id, p in pack_paths.items():
        inventory_rows.extend(scan_pack(root, module_id, module_id, p, max_copy_bytes))
    inventory = pd.DataFrame(inventory_rows)
    inventory = copy_inventory(inventory, out_dir) if not inventory.empty else inventory

    sqlite_path = out_dir / "R20_deep_writer_full_results.sqlite"
    table_import = import_csvs(inventory, sqlite_path, max_csv_bytes) if not inventory.empty else pd.DataFrame()

    # Extract important tables from actual files.
    main_candidates = [
        pack_paths["06G_R20_consistency_audit"] / "05_R20_deep_main_result_table.csv",
        pack_paths["06D_R20_writing_lock"] / "01_deep_main_result_table.csv",
    ]
    main_raw = pd.DataFrame()
    for p in main_candidates:
        main_raw = read_csv_any(p)
        if not main_raw.empty:
            break
    if main_raw.empty:
        raise FileNotFoundError("Could not find R20 main result table from 06G or 06D.")

    main_disp = make_main_display(main_raw)
    deltas = read_csv_any(pack_paths["06G_R20_consistency_audit"] / "02_R20_CBI_directional_deltas.csv")
    if deltas.empty:
        deltas = compute_deltas(main_disp)
    comparison = read_csv_any(pack_paths["06G_R20_consistency_audit"] / "01_R20_vs_R10_main_table_comparison.csv")
    audit = read_csv_any(pack_paths["06G_R20_consistency_audit"] / "03_R20_deep_claim_audit.csv")
    intro = read_csv_any(pack_paths["06G_R20_consistency_audit"] / "04_R20_deep_discussion_intro_anchor.csv")
    claim_lock = read_csv_any(pack_paths["06D_R20_writing_lock"] / "07_deep_claim_lock.csv")

    candidates.to_csv(out_dir / "01_r20_06a_candidate_outputs.csv", index=False, encoding="utf-8-sig")
    main_disp.to_csv(out_dir / "02_r20_main_result_table.csv", index=False, encoding="utf-8-sig")
    deltas.to_csv(out_dir / "03_r20_cbi_deltas.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(out_dir / "04_r20_vs_r10_comparison.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(out_dir / "05_r20_claim_audit.csv", index=False, encoding="utf-8-sig")
    intro.to_csv(out_dir / "06_r20_discussion_intro_anchor.csv", index=False, encoding="utf-8-sig")
    claim_lock.to_csv(out_dir / "08_r20_deep_claim_lock.csv", index=False, encoding="utf-8-sig")
    inventory.to_csv(out_dir / "00_source_file_inventory.csv", index=False, encoding="utf-8-sig")
    table_import.to_csv(out_dir / "07_table_import_status.csv", index=False, encoding="utf-8-sig")

    # Forbidden/boundary rows from text-like claim tables.
    boundary_frames = []
    for df, srcname in [(audit, "05_r20_claim_audit.csv"), (intro, "06_r20_discussion_intro_anchor.csv"), (claim_lock, "08_r20_deep_claim_lock.csv")]:
        if df.empty:
            continue
        text = df.fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        mask = text.str.contains("do not|不能|禁止|boundary|outlook|not validated|not a|不得|不要", regex=True, na=False)
        tmp = df[mask].copy()
        if not tmp.empty:
            tmp.insert(0, "__source_file", srcname)
            boundary_frames.append(tmp)
    boundary = pd.concat(boundary_frames, ignore_index=True, sort=False) if boundary_frames else pd.DataFrame()
    boundary.to_csv(out_dir / "09_forbidden_or_boundary_rows.csv", index=False, encoding="utf-8-sig")

    # Write instructions based on actual tables.
    instructions = f"""# R20 Deep Writer Update Instructions

## Mandatory update

Use this pack to update all deep-module writing from R10 to R20.

```text
deep_source=R20
rows={r20_06a_info.get('n_rows')}
repeats={r20_06a_info.get('n_repeats')}
architectures={r20_06a_info.get('n_arch')}
protocols={r20_06a_info.get('n_protocols')}
n_status_fail={r20_06a_info.get('n_status_fail')}
n_test_rows_used_max={r20_06a_info.get('n_test_rows_used_max')}
```

## Use these data files

- `02_r20_main_result_table.csv`: main numerical values.
- `03_r20_cbi_deltas.csv`: CBI deltas against random and label-uniform.
- `04_r20_vs_r10_comparison.csv`: R20 vs old R10 comparison.
- `05_r20_claim_audit.csv`: claim audit.
- `06_r20_discussion_intro_anchor.csv`: Discussion lead-in / outlook wording.
- `R20_deep_writer_full_results.sqlite`: all imported R20 deep tables.

## Correct claim

CBI improves support exposure and average file-level reliability in raw-signal neural models, but does not by itself eliminate weak-class/tail-floor failures.

## Do not claim

- A new deep-learning method.
- A SOTA neural benchmark.
- Solved G-mean or weak-class recall.
- Validated BSM-guided PINN/GAN/group-DRO/loss weighting.

BSM/CDM-guided supervision is only a Discussion outlook.
"""
    (out_dir / "10_r20_deep_writer_update_instructions.md").write_text(instructions, encoding="utf-8")

    status = {
        "status": "PASS",
        "step": "V7_06I_deep_R20_writer_full_data_pack_v2",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": str(out_dir),
        "source_06a_r20": str(r20_06a),
        "r20_rows": int(r20_06a_info.get("n_rows", 0)),
        "r20_repeats": int(r20_06a_info.get("n_repeats", 0)),
        "r20_architectures": int(r20_06a_info.get("n_arch", 0)),
        "r20_protocols": int(r20_06a_info.get("n_protocols", 0)),
        "n_status_fail": r20_06a_info.get("n_status_fail"),
        "n_test_rows_used_max": r20_06a_info.get("n_test_rows_used_max"),
        "n_packs_collected": len(pack_paths),
        "n_files_indexed": int(len(inventory)),
        "n_csv_imported": int((table_import["status"].astype(str).eq("IMPORTED")).sum()) if not table_import.empty else 0,
        "sqlite": str(sqlite_path),
        "source_brief": str(out_dir / "R20_deep_writer_full_source_brief.md"),
        "bundle": str(out_dir / "R20_deep_writer_full_data_bundle.zip"),
        "source_packs": {k: str(v) for k, v in pack_paths.items()},
    }

    if status["r20_rows"] < 120 or status["r20_repeats"] < 20 or status["r20_architectures"] < 2 or status["r20_protocols"] < 3:
        status["status"] = "FAIL_R20_MATRIX_INCOMPLETE"

    brief = make_brief(status, main_disp, deltas, audit, intro, table_import)
    (out_dir / "R20_deep_writer_full_source_brief.md").write_text(brief, encoding="utf-8")

    write_json(out_dir / "run_manifest.json", status)
    zip_dir(out_dir, out_dir / "R20_deep_writer_full_data_bundle.zip")

    print(f"status={status['status']}")
    print("step=V7_06I_deep_R20_writer_full_data_pack_v2")
    print(f"out_dir={out_dir}")
    print(f"source_brief={out_dir / 'R20_deep_writer_full_source_brief.md'}")
    print(f"sqlite={sqlite_path}")
    print(f"main_table={out_dir / '02_r20_main_result_table.csv'}")
    print(f"deltas={out_dir / '03_r20_cbi_deltas.csv'}")
    print(f"comparison={out_dir / '04_r20_vs_r10_comparison.csv'}")
    print(f"claim_audit={out_dir / '05_r20_claim_audit.csv'}")
    print(f"discussion_intro={out_dir / '06_r20_discussion_intro_anchor.csv'}")
    print(f"table_import_status={out_dir / '07_table_import_status.csv'}")
    print(f"instructions={out_dir / '10_r20_deep_writer_update_instructions.md'}")
    print(f"bundle={out_dir / 'R20_deep_writer_full_data_bundle.zip'}")
    print(f"r20_rows={status['r20_rows']} repeats={status['r20_repeats']} arch={status['r20_architectures']} protocols={status['r20_protocols']}")
    print(f"n_files_indexed={status['n_files_indexed']} n_csv_imported={status['n_csv_imported']}")
    if status["status"] == "PASS":
        print("next=upload_this_deep_R20_writer_full_data_pack_to_source")
        return 0
    print("next=inspect_run_manifest")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
