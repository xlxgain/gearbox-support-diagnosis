#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_06H_print_R20_deep_numbers.py

Print concrete R20 deep stress-test numbers for paper decision:
- 6-row main table: architecture x protocol
- CBI deltas vs random and label-uniform
- G-mean / min-recall judgment
- R20 vs R10 comparison if available
- short writing recommendation

No training. No modification to results.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np


DEFAULT_BASE = Path("outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06G_deep_R20_consistency_audit")


def read_csv(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(p, encoding=enc)
        except Exception:
            pass
    return pd.DataFrame()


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
        "bsm0": ["bsm0_rate", "bsm0_rate_mean", "bsm0_mean"],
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


def fmt(x, nd=4):
    try:
        if pd.isna(x):
            return ""
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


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
        if c not in ["architecture", "protocol"]:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def compute_cbi_deltas(main_disp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [c for c in main_disp.columns if c not in ["architecture", "protocol", "n_repeats"]]
    for arch in sorted(main_disp["architecture"].astype(str).unique()):
        sub = main_disp[main_disp["architecture"].astype(str).eq(arch)]
        cbi = sub[sub["protocol"].astype(str).eq("cbi_lucf_v1")]
        if cbi.empty:
            continue
        cbi = cbi.iloc[0]
        for baseline in ["random_budget", "label_uniform_random"]:
            b = sub[sub["protocol"].astype(str).eq(baseline)]
            if b.empty:
                continue
            b = b.iloc[0]
            for m in metrics:
                bv = pd.to_numeric(pd.Series([b[m]]), errors="coerce").iloc[0]
                cv = pd.to_numeric(pd.Series([cbi[m]]), errors="coerce").iloc[0]
                if pd.isna(bv) or pd.isna(cv):
                    continue
                desired = "down" if m in {"wrong_files", "bsm0", "lowcov_le1", "density"} else "up"
                delta = cv - bv
                status = "OK" if ((desired == "up" and delta > 0) or (desired == "down" and delta < 0)) else "REVIEW"
                rows.append({
                    "architecture": arch,
                    "baseline": baseline,
                    "metric": m,
                    "baseline": baseline,
                    "baseline_value": bv,
                    "cbi_value": cv,
                    "delta_cbi_minus_baseline": delta,
                    "desired": desired,
                    "status": status,
                })
    return pd.DataFrame(rows)


def print_md_table(df: pd.DataFrame, title: str, nd: int = 4):
    print(f"\n## {title}\n")
    if df.empty:
        print("_EMPTY_")
        return
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda x: fmt(x, nd))
    print(d.to_markdown(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--write_md", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    base = Path(args.base)
    if not base.is_absolute():
        base = root / base

    main_path = base / "05_R20_deep_main_result_table.csv"
    delta_path = base / "02_R20_CBI_directional_deltas.csv"
    comp_path = base / "01_R20_vs_R10_main_table_comparison.csv"
    audit_path = base / "03_R20_deep_claim_audit.csv"
    intro_path = base / "04_R20_deep_discussion_intro_anchor.csv"
    manifest_path = base / "V7_06G_deep_R20_consistency_audit_manifest.json"

    main_df = read_csv(main_path)
    if main_df.empty:
        raise FileNotFoundError(f"Cannot read main table: {main_path}")

    main_disp = make_main_display(main_df)
    deltas = read_csv(delta_path)
    if deltas.empty:
        deltas = compute_cbi_deltas(main_disp)
    comp = read_csv(comp_path)
    audit = read_csv(audit_path)

    print("# R20 Deep Stress-Test Numeric Check\n")
    print(f"base={base}")
    print(f"main_table={main_path}")
    print(f"delta_table={delta_path}")
    print(f"comparison_table={comp_path}")

    if manifest_path.exists():
        try:
            mj = json.loads(manifest_path.read_text(encoding="utf-8"))
            info = mj.get("r20_06a_info", {})
            print("\n```text")
            print(f"manifest_status={mj.get('status')}")
            print(f"r20_06a_rows={info.get('n_rows')} repeats={info.get('n_repeats')} arch={info.get('n_arch')} protocols={info.get('n_protocols')}")
            print(f"n_fail_items={mj.get('n_fail_items')} n_review_items={mj.get('n_review_items')}")
            print("```")
        except Exception:
            pass

    print_md_table(main_disp, "R20 main table", nd=4)

    # Focus deltas.
    focus_metrics = ["file_acc", "macro_f1", "balanced_acc", "gmean", "min_recall", "wrong_files", "bsm0", "density", "lowcov_le1", "support_ge3"]
    if not deltas.empty:
        # Normalize possible columns from existing 06G output.
        metric_col = find_col(deltas, ["metric"])
        if metric_col:
            d_focus = deltas[deltas[metric_col].astype(str).isin(focus_metrics)].copy()
        else:
            d_focus = deltas.copy()
        print_md_table(d_focus, "R20 CBI deltas vs baselines", nd=4)

    if not comp.empty:
        metric_col = find_col(comp, ["metric"])
        if metric_col:
            c_focus = comp[comp[metric_col].astype(str).isin(["gmean", "min_recall", "file_acc", "macro_f1", "balanced_acc", "wrong_files", "bsm0", "density"])].copy()
        else:
            c_focus = comp.copy()
        print_md_table(c_focus, "R20 minus R10 comparison", nd=4)

    if not audit.empty:
        print_md_table(audit, "R20 claim audit", nd=4)

    # Decision summary.
    gmean_col = "gmean" if "gmean" in main_disp.columns else None
    minrec_col = "min_recall" if "min_recall" in main_disp.columns else None
    print("\n## Decision notes\n")
    if gmean_col:
        for arch in sorted(main_disp["architecture"].astype(str).unique()):
            sub = main_disp[main_disp["architecture"].astype(str).eq(arch)]
            vals = {r["protocol"]: float(r[gmean_col]) for _, r in sub.iterrows() if pd.notna(r[gmean_col])}
            print(f"- {arch} G-mean: " + ", ".join([f"{k}={v:.4f}" for k, v in vals.items()]))
            if "cbi_lucf_v1" in vals:
                base_best = max([v for k, v in vals.items() if k != "cbi_lucf_v1"], default=np.nan)
                if pd.notna(base_best):
                    print(f"  CBI vs best baseline G-mean delta = {vals['cbi_lucf_v1'] - base_best:+.4f}")
    if minrec_col:
        for arch in sorted(main_disp["architecture"].astype(str).unique()):
            sub = main_disp[main_disp["architecture"].astype(str).eq(arch)]
            vals = {r["protocol"]: float(r[minrec_col]) for _, r in sub.iterrows() if pd.notna(r[minrec_col])}
            if vals:
                print(f"- {arch} min-recall: " + ", ".join([f"{k}={v:.4f}" for k, v in vals.items()]))

    print("\n写作判断：看 file_acc/macro-F1/balanced_acc/wrong_files 是否改善；G-mean/min-recall 若仍为 0 或很低，就写 tail-floor persists，不要写 deep tail problem solved。")

    if args.write_md:
        out_md = base / "09_R20_deep_numeric_decision_brief.md"
        # Simpler: rerun output capture is not implemented here; user can redirect stdout.
        print(f"\nTo save this report, rerun with PowerShell redirection:")
        print(f"python <this_script.py> --root . | Out-File -Encoding utf8 \"{out_md}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
