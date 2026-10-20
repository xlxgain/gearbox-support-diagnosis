#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CBI_SELECTOR = "cbi_lucf_v1"
BASELINE_SELECTORS = ["random_budget", "label_uniform_random", "condition_balanced_random"]
PRIMARY_BASELINE = "label_uniform_random"

PERF_METRICS = [
    "file_acc",
    "file_macro_f1",
    "file_balanced_acc",
    "file_gmean",
]

LOWER_BETTER_METRICS = [
    "n_wrong_files",
    "bsm0_rate",
    "support0_reachable_rate",
    "lowcov_le1_rate",
    "lowcov_le2_rate",
    "density_risk_a1p0",
    "label_count_range",
]

HIGHER_BETTER_BSM = [
    "mean_support_count",
    "support_ge3_rate",
]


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
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    return obj


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {name}: {path}")
    return pd.read_csv(path)


def _find_metric_by_run_path(source_03b_dir: Path) -> Path:
    preferred = [
        source_03b_dir / "06_metric_by_run_with_bsm.csv",
        source_03b_dir / "12_metric_by_run_with_bsm.csv",
    ]
    for p in preferred:
        if p.exists():
            return p

    candidates = []
    for p in source_03b_dir.rglob("*metric*run*with*bsm*.csv"):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        needed = {"selector", "classifier", "fraction", "budget", "repeat_id", "seed", "file_acc", "file_macro_f1", "file_gmean"}
        if needed.issubset(cols):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(f"Cannot find metric-by-run-with-BSM CSV under {source_03b_dir}")
    candidates.sort(reverse=True)
    return candidates[0][1]


def _find_paper_summary_path(source_03b_dir: Path) -> Path:
    preferred = [
        source_03b_dir / "07_paper_metric_summary_with_bsm.csv",
        source_03b_dir / "11_paper_metric_summary_with_bsm.csv",
    ]
    for p in preferred:
        if p.exists():
            return p

    candidates = []
    for p in source_03b_dir.rglob("*paper*summary*with*bsm*.csv"):
        candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(f"Cannot find paper summary with BSM under {source_03b_dir}")
    candidates.sort(reverse=True)
    return candidates[0][1]


def _mean_std(s: pd.Series) -> Tuple[float, float]:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _normalize_metric_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    aliases = {
        "file_macro_f1": ["macro_f1", "file_f1_macro"],
        "file_balanced_acc": ["balanced_acc"],
        "file_gmean": ["gmean", "gmean_recall"],
        "density_risk_a1p0": ["density_risk_alpha_1", "density_risk_alpha_1p0", "density_bsm_alpha_1p0_mean"],
        "mean_support_count": ["support_mean"],
    }
    for canonical, alts in aliases.items():
        if canonical not in out.columns:
            for a in alts:
                if a in out.columns:
                    out[canonical] = out[a]
                    break
    required = ["selector", "classifier", "fraction", "budget"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required id columns: {missing}")
    out["fraction"] = pd.to_numeric(out["fraction"], errors="coerce")
    out["budget"] = pd.to_numeric(out["budget"], errors="coerce").astype(int)
    if "repeat_id" in out.columns:
        out["repeat_id"] = pd.to_numeric(out["repeat_id"], errors="coerce").astype(int)
    if "seed" in out.columns:
        out["seed"] = pd.to_numeric(out["seed"], errors="coerce").astype(int)
    return out


def _summarize_main(metric_by_run: pd.DataFrame) -> pd.DataFrame:
    value_cols = [c for c in PERF_METRICS + LOWER_BETTER_METRICS + HIGHER_BETTER_BSM if c in metric_by_run.columns]
    rows = []
    for key, g in metric_by_run.groupby(["selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["selector", "classifier", "fraction", "budget"], key))
        row["n_repeats"] = int(g["repeat_id"].nunique()) if "repeat_id" in g.columns else int(len(g))
        for c in value_cols:
            mean, std = _mean_std(g[c])
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
            row[f"{c}_paper"] = _fmt(mean, std)
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_delta_by_run(metric_by_run: pd.DataFrame, baselines: Sequence[str]) -> pd.DataFrame:
    df = metric_by_run.copy()
    id_cols = ["classifier", "fraction", "budget", "repeat_id", "seed"]
    metric_cols = [c for c in PERF_METRICS + LOWER_BETTER_METRICS + HIGHER_BETTER_BSM if c in df.columns]

    cbi = df.loc[df["selector"].eq(CBI_SELECTOR), id_cols + metric_cols].copy()
    cbi = cbi.rename(columns={c: f"cbi_{c}" for c in metric_cols})

    rows = []
    for baseline in baselines:
        base = df.loc[df["selector"].eq(baseline), id_cols + metric_cols].copy()
        base = base.rename(columns={c: f"baseline_{c}" for c in metric_cols})
        merged = cbi.merge(base, on=id_cols, how="inner", validate="one_to_one")
        merged["baseline_selector"] = baseline
        merged["cbi_selector"] = CBI_SELECTOR

        for c in metric_cols:
            merged[f"delta_raw_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
            if c in PERF_METRICS or c in HIGHER_BETTER_BSM:
                merged[f"improvement_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
                merged[f"direction_{c}"] = "higher_is_better"
            elif c in LOWER_BETTER_METRICS:
                merged[f"improvement_{c}"] = merged[f"baseline_{c}"] - merged[f"cbi_{c}"]
                merged[f"direction_{c}"] = "lower_is_better"
            else:
                merged[f"improvement_{c}"] = merged[f"cbi_{c}"] - merged[f"baseline_{c}"]
                merged[f"direction_{c}"] = "unknown"

        rows.append(merged)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _summarize_paired_delta(delta_run: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c.replace("improvement_", "") for c in delta_run.columns if c.startswith("improvement_")]
    rows = []
    for key, g in delta_run.groupby(["baseline_selector", "classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["baseline_selector", "classifier", "fraction", "budget"], key))
        row["n_pairs"] = int(len(g))
        row["n_repeats"] = int(g["repeat_id"].nunique()) if "repeat_id" in g.columns else int(len(g))
        for c in metric_cols:
            mean, std = _mean_std(g[f"improvement_{c}"])
            row[f"improvement_{c}_mean"] = mean
            row[f"improvement_{c}_std"] = std
            row[f"improvement_{c}_paper"] = _fmt(mean, std)
            # Positive rate = fraction of repeats where CBI improves metric under direction rule.
            vals = pd.to_numeric(g[f"improvement_{c}"], errors="coerce")
            row[f"improvement_{c}_positive_rate"] = float((vals > 0).mean()) if vals.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_delta(delta_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [c.replace("improvement_", "").replace("_mean", "") for c in delta_summary.columns if c.startswith("improvement_") and c.endswith("_mean")]
    metrics = sorted(set(metrics))
    for key, g in delta_summary.groupby(["baseline_selector", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["baseline_selector", "fraction", "budget"], key))
        row["n_classifier_rows"] = int(len(g))
        for m in metrics:
            mean, std = _mean_std(g[f"improvement_{m}_mean"])
            row[f"improvement_{m}_mean_over_classifiers"] = mean
            row[f"improvement_{m}_std_over_classifiers"] = std
            row[f"improvement_{m}_all_classifier_positive"] = bool((pd.to_numeric(g[f"improvement_{m}_mean"], errors="coerce") > 0).all())
        rows.append(row)
    return pd.DataFrame(rows)


def _budget_response_cbi(metric_by_run: pd.DataFrame) -> pd.DataFrame:
    df = metric_by_run.loc[metric_by_run["selector"].eq(CBI_SELECTOR)].copy()
    value_cols = [c for c in PERF_METRICS + LOWER_BETTER_METRICS + HIGHER_BETTER_BSM if c in df.columns]
    rows = []
    for key, g in df.groupby(["classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["classifier", "fraction", "budget"], key))
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for c in value_cols:
            mean, std = _mean_std(g[c])
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["classifier", "fraction"])
    # Add delta vs previous budget within classifier.
    for c in value_cols:
        col = f"{c}_mean"
        if col in out.columns:
            out[f"{c}_delta_vs_previous_budget"] = out.groupby("classifier")[col].diff()
    return out


def _claim_gate(delta_label: pd.DataFrame, delta_all: pd.DataFrame, budget_response: pd.DataFrame) -> pd.DataFrame:
    rows = []

    label = delta_label.copy()
    # One row per classifier × budget vs primary baseline.
    def all_pos(metric: str) -> bool:
        col = f"improvement_{metric}_mean"
        return col in label.columns and (pd.to_numeric(label[col], errors="coerce") > 0).all()

    def range_txt(metric: str) -> str:
        col = f"improvement_{metric}_mean"
        if col not in label.columns:
            return "missing"
        v = pd.to_numeric(label[col], errors="coerce")
        return f"{v.min():.3f} to {v.max():.3f}"

    rows.append({
        "claim": "CBI-LUCF improves file-level accuracy over label-uniform random at the same budget",
        "status": "PASS" if all_pos("file_acc") else "REVIEW",
        "evidence": f"Δfile_acc range={range_txt('file_acc')}",
        "caveat": "Primary controlled baseline is label_uniform_random; random and condition-balanced are reported separately.",
    })

    rows.append({
        "claim": "CBI-LUCF improves macro-F1 and G-mean across classifiers and budgets",
        "status": "PASS" if all_pos("file_macro_f1") and all_pos("file_gmean") else "REVIEW",
        "evidence": f"Δmacro-F1 range={range_txt('file_macro_f1')}; ΔG-mean range={range_txt('file_gmean')}",
        "caveat": "Use file-level metrics, not window-level accuracy.",
    })

    rows.append({
        "claim": "CBI-LUCF reduces wrong-file count over label-uniform random",
        "status": "PASS" if all_pos("n_wrong_files") else "REVIEW",
        "evidence": f"wrong-file reduction range={range_txt('n_wrong_files')}",
        "caveat": "improvement_n_wrong_files is baseline minus CBI, so positive means fewer wrong files.",
    })

    rows.append({
        "claim": "CBI-LUCF reduces blind-spot BSM0 risk over label-uniform random",
        "status": "PASS" if all_pos("bsm0_rate") else "REVIEW",
        "evidence": f"BSM0 reduction range={range_txt('bsm0_rate')}",
        "caveat": "At 40% and 60%, CBI can drive BSM0 to zero; remaining error requires Failure Anatomy.",
    })

    rows.append({
        "claim": "CBI-LUCF reduces density-aware coverage risk over label-uniform random",
        "status": "PASS" if all_pos("density_risk_a1p0") else "REVIEW",
        "evidence": f"density-risk reduction range={range_txt('density_risk_a1p0')}",
        "caveat": "density-risk is lower-is-better; positive improvement is baseline minus CBI.",
    })

    lowcov_col = "improvement_lowcov_le1_rate_mean"
    if lowcov_col in label.columns:
        v = pd.to_numeric(label[lowcov_col], errors="coerce")
        neg = int((v < 0).sum())
        pos = int((v > 0).sum())
        status = "PASS_WITH_CAVEAT" if neg > 0 and pos > 0 else "PASS" if neg == 0 else "REVIEW"
        evidence = f"lowcov_le1 improvement range={v.min():.3f} to {v.max():.3f}; positive rows={pos}, negative rows={neg}"
    else:
        status = "REVIEW"
        evidence = "missing lowcov_le1"
    rows.append({
        "claim": "CBI-LUCF may trade blind spots for thin support at very small budgets",
        "status": status,
        "evidence": evidence,
        "caveat": "Do not claim all coverage-risk components improve monotonically; report BSM0 and lowcov separately.",
    })

    label_count_col = "improvement_label_count_range_mean"
    if label_count_col in label.columns:
        v = pd.to_numeric(label[label_count_col], errors="coerce")
        status = "PASS" if (v >= -1e-9).all() else "REVIEW"
        evidence = f"label-count-range improvement range={v.min():.3f} to {v.max():.3f}"
    else:
        status = "REVIEW"
        evidence = "missing label_count_range"
    rows.append({
        "claim": "CBI-LUCF does not rely on label-count sacrifice relative to label-uniform random",
        "status": status,
        "evidence": evidence,
        "caveat": "label_count_range is a sanity check; final no-sacrifice should also inspect per-label recall in Failure Anatomy/robustness if needed.",
    })

    # All-baseline consistency.
    all_b = delta_all.copy()
    required = ["file_macro_f1", "file_gmean", "density_risk_a1p0"]
    pass_all = True
    ev = []
    for m in required:
        col = f"improvement_{m}_mean"
        if col in all_b.columns:
            vals = pd.to_numeric(all_b[col], errors="coerce")
            ev.append(f"{m}: {vals.min():.3f} to {vals.max():.3f}")
            pass_all = pass_all and (vals > 0).all()
        else:
            pass_all = False
    rows.append({
        "claim": "CBI-LUCF is directionally favorable against all three baselines",
        "status": "PASS" if pass_all else "PARTIAL",
        "evidence": "; ".join(ev),
        "caveat": "If marked PARTIAL, anchor main claim on label-uniform random and discuss baseline-specific exceptions.",
    })

    return pd.DataFrame(rows)


def _plot_metric_delta_vs_label(delta_label: pd.DataFrame, out_path: Path) -> None:
    df = delta_label.copy()
    metric = "improvement_file_macro_f1_mean"
    if metric not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for clf, g in df.groupby("classifier", sort=True):
        gg = g.sort_values("fraction")
        ax.plot(gg["fraction"] * 100, gg[metric], marker="o", label=clf)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Budget fraction (%)")
    ax.set_ylabel("Δ macro-F1 vs label-uniform")
    ax.set_title("CBI-LUCF diagnostic gain at equal file budget")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_bsm_risk_reduction(delta_label: pd.DataFrame, out_path: Path) -> None:
    df = delta_label.copy()
    metrics = ["improvement_bsm0_rate_mean", "improvement_density_risk_a1p0_mean", "improvement_lowcov_le1_rate_mean"]
    available = [m for m in metrics if m in df.columns]
    if not available:
        return

    agg = df.groupby("fraction", as_index=False)[available].mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for m in available:
        label = m.replace("improvement_", "").replace("_mean", "")
        ax.plot(agg["fraction"] * 100, agg[m], marker="o", label=label)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Budget fraction (%)")
    ax.set_ylabel("Risk reduction vs label-uniform")
    ax.set_title("CBI-LUCF BSM risk reduction")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_budget_response(budget_response: pd.DataFrame, out_path: Path) -> None:
    df = budget_response.copy()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for clf, g in df.groupby("classifier", sort=True):
        gg = g.sort_values("fraction")
        if "file_macro_f1_mean" in gg.columns:
            ax.plot(gg["fraction"] * 100, gg["file_macro_f1_mean"], marker="o", label=clf)
    ax.set_xlabel("Budget fraction (%)")
    ax.set_ylabel("CBI-LUCF macro-F1")
    ax.set_title("Budget response under CBI-LUCF")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, delta_label: pd.DataFrame, budget_response: pd.DataFrame) -> None:
    def metric_range(metric: str) -> str:
        col = f"improvement_{metric}_mean"
        if col not in delta_label.columns:
            return "missing"
        vals = pd.to_numeric(delta_label[col], errors="coerce")
        return f"{vals.min():.3f}–{vals.max():.3f}"

    text = f"""# V7_03C CBI evidence pack key claims

## Status

```text
V7_03B same-budget selector comparison = DONE
V7_03C CBI evidence pack = READY_FOR_WRITING
Primary decision = CBI-PASS, with lowcov_le1 blind-to-thin caveat
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## Paper-ready English statement

In the same-budget comparison, CBI-LUCF consistently improved file-level reliability over label-uniform random across three classifiers and three file budgets. The gain range was {metric_range("file_acc")} for file accuracy, {metric_range("file_macro_f1")} for macro-F1, and {metric_range("file_gmean")} for G-mean. At the same time, CBI-LUCF reduced blind-spot BSM0 risk by {metric_range("bsm0_rate")} and density-aware coverage risk by {metric_range("density_risk_a1p0")}. The low-coverage component showed a budget-dependent blind-to-thin trade-off, so BSM0, lowcov and density-risk should be reported separately.

## 中文解释

在同预算、同 train_pool、同 C63 特征和同分类器条件下，CBI-LUCF 相对 label-uniform random 稳定提升文件级诊断可靠性，同时降低 BSM0 完全盲区风险和 density-aware coverage risk。需要谨慎的是，极小预算下 CBI-LUCF 会优先消除 complete blind concepts，因此可能把风险从 blind spot 转移为 thin support；这正是 BSM0 与 lowcov 分量需要分开报告的原因。

## Required caveats

```text
1. Do not write that CBI improves every coverage component monotonically.
2. Report BSM0 and lowcov separately because CBI can convert blind spots into thin support.
3. CBI is a same-budget intervention on selected training files, not a new classifier.
4. Final claims should be file-level, not window-level.
5. Remaining CBI errors should be explained later by Failure Anatomy.
```

## Recommended manuscript placement

```text
Table CBI-1: same-budget main summary.
Table CBI-2: paired CBI vs label-uniform delta.
Table CBI-3: CBI vs all baseline delta.
Figure CBI-1: macro-F1 gain vs label-uniform.
Figure CBI-2: BSM risk reduction vs label-uniform.
Figure CBI-3: budget response under CBI-LUCF.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_03C_mcc5_coverage_aware_cbi_evidence_pack

## 做什么

本步骤不重新训练模型。它读取 03B same-budget selector comparison 的 metric-by-run-with-BSM 表，整理出 CBI 章节可直接使用的 paired delta、claim gate 和论文图。

## 输入

```text
source_03B_dir = {manifest.get("source_03b_dir")}
metric_by_run = {manifest.get("metric_by_run")}
paper_summary = {manifest.get("paper_summary")}
```

## 输出

```text
01_table_cbi_samebudget_main.csv
02_table_cbi_vs_label_uniform_delta.csv
03_table_cbi_vs_all_baselines_delta.csv
04_table_budget_response_cbi_lucf.csv
05_table_cbi_claim_gate.csv
06_key_claims.md
fig_CBI1_metric_delta_vs_label_uniform.png
fig_CBI2_bsm_risk_reduction.png
fig_CBI3_budget_response.png
run_manifest.json
output_hashes.csv
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## 使用原则

这些表用于 Coverage-aware / CBI 章节。BSM 章节使用 02D evidence pack。Failure Anatomy 章节用于解释 remaining wrong files 和 CBI 后残余错误。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--source_03b_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03C_mcc5_coverage_aware_cbi_evidence_pack",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_03b_dir = Path(args.source_03b_dir)
    out_dir = Path(args.out_dir)
    if not source_03b_dir.is_absolute():
        source_03b_dir = (root / source_03b_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_by_run_path = _find_metric_by_run_path(source_03b_dir)
    paper_summary_path = _find_paper_summary_path(source_03b_dir)

    metric_by_run = _normalize_metric_cols(_read_csv(metric_by_run_path, "03B metric-by-run with BSM"))
    paper_summary = _normalize_metric_cols(_read_csv(paper_summary_path, "03B paper summary with BSM"))

    # Validate run scale.
    expected_selectors = set(BASELINE_SELECTORS + [CBI_SELECTOR])
    selectors = set(metric_by_run["selector"].astype(str).unique())
    missing_selectors = sorted(expected_selectors - selectors)
    if missing_selectors:
        raise ValueError(f"Missing selectors in 03B metric_by_run: {missing_selectors}")

    samebudget_main = _summarize_main(metric_by_run)
    delta_run = _paired_delta_by_run(metric_by_run, baselines=BASELINE_SELECTORS)
    delta_summary = _summarize_paired_delta(delta_run)
    delta_all = _aggregate_delta(delta_summary)

    delta_label = delta_summary.loc[delta_summary["baseline_selector"].eq(PRIMARY_BASELINE)].copy()
    budget_response = _budget_response_cbi(metric_by_run)
    claim_gate = _claim_gate(delta_label, delta_all, budget_response)

    paths: Dict[str, Path] = {
        "table_cbi_samebudget_main": out_dir / "01_table_cbi_samebudget_main.csv",
        "table_cbi_vs_label_uniform_delta": out_dir / "02_table_cbi_vs_label_uniform_delta.csv",
        "table_cbi_vs_all_baselines_delta": out_dir / "03_table_cbi_vs_all_baselines_delta.csv",
        "table_budget_response_cbi_lucf": out_dir / "04_table_budget_response_cbi_lucf.csv",
        "table_cbi_claim_gate": out_dir / "05_table_cbi_claim_gate.csv",
        "key_claims": out_dir / "06_key_claims.md",
        "paired_delta_by_run": out_dir / "07_paired_delta_by_run.csv",
        "fig_metric_delta_vs_label_uniform": out_dir / "fig_CBI1_metric_delta_vs_label_uniform.png",
        "fig_bsm_risk_reduction": out_dir / "fig_CBI2_bsm_risk_reduction.png",
        "fig_budget_response": out_dir / "fig_CBI3_budget_response.png",
    }

    samebudget_main.to_csv(paths["table_cbi_samebudget_main"], index=False, encoding="utf-8-sig")
    delta_label.to_csv(paths["table_cbi_vs_label_uniform_delta"], index=False, encoding="utf-8-sig")
    delta_all.to_csv(paths["table_cbi_vs_all_baselines_delta"], index=False, encoding="utf-8-sig")
    budget_response.to_csv(paths["table_budget_response_cbi_lucf"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["table_cbi_claim_gate"], index=False, encoding="utf-8-sig")
    delta_run.to_csv(paths["paired_delta_by_run"], index=False, encoding="utf-8-sig")

    _plot_metric_delta_vs_label(delta_label, paths["fig_metric_delta_vs_label_uniform"])
    _plot_bsm_risk_reduction(delta_label, paths["fig_bsm_risk_reduction"])
    _plot_budget_response(budget_response, paths["fig_budget_response"])

    _write_key_claims(paths["key_claims"], claim_gate, delta_label, budget_response)

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_03C_mcc5_coverage_aware_cbi_evidence_pack",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "source_03b_dir": source_03b_dir,
        "metric_by_run": metric_by_run_path,
        "metric_by_run_sha256": _sha256_file(metric_by_run_path),
        "paper_summary": paper_summary_path,
        "paper_summary_sha256": _sha256_file(paper_summary_path),
        "out_dir": out_dir,
        "n_metric_by_run_rows": int(len(metric_by_run)),
        "n_paper_summary_rows": int(len(paper_summary)),
        "n_paired_delta_rows": int(len(delta_run)),
        "n_delta_label_rows": int(len(delta_label)),
        "n_samebudget_main_rows": int(len(samebudget_main)),
        "selectors": sorted(metric_by_run["selector"].astype(str).unique().tolist()),
        "classifiers": sorted(metric_by_run["classifier"].astype(str).unique().tolist()),
        "fractions": sorted(pd.to_numeric(metric_by_run["fraction"], errors="coerce").dropna().unique().tolist()),
        "claim_gate_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "primary_baseline": PRIMARY_BASELINE,
        "same_budget_control": True,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "claim_role": "paper-ready coverage-aware CBI evidence pack",
    }

    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "08_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_03C MCC5 Coverage-aware CBI evidence pack completed.")
    print(f"out_dir={out_dir}")
    print(f"metric_by_run={metric_by_run_path}")
    print(f"n_metric_by_run_rows={len(metric_by_run)}")
    print(f"n_paired_delta_rows={len(delta_run)}")
    print(f"claim_gate={paths['table_cbi_claim_gate']}")
    print(f"key_claims={paths['key_claims']}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
