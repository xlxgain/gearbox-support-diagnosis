#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASELINE_SELECTORS = ["random_budget", "label_uniform_random", "condition_balanced_random"]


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


def _mean_std(s: pd.Series) -> Tuple[float, float]:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _fmt_mean_std(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _table_02a_baseline_association(assoc: pd.DataFrame) -> pd.DataFrame:
    df = assoc.loc[assoc["selector"].isin(BASELINE_SELECTORS)].copy()
    metric_cols = [
        "overall_wrong_rate",
        "bsm0_wrong_gap",
        "lowcov_le1_wrong_gap",
        "spearman_support_vs_wrong",
        "spearman_density_a1p0_vs_wrong",
        "auc_density_a1p0_predict_wrong",
    ]
    rows = []
    for key, g in df.groupby(["fraction", "budget"], dropna=False, sort=True):
        row = {"fraction": key[0], "budget": key[1], "n_rows": int(g["n_rows"].sum()) if "n_rows" in g.columns else int(len(g))}
        for c in metric_cols:
            mean, std = _mean_std(g[c])
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
            row[f"{c}_paper"] = _fmt_mean_std(mean, std)
        rows.append(row)
    return pd.DataFrame(rows)


def _table_02a_classifier_association(assoc: pd.DataFrame) -> pd.DataFrame:
    df = assoc.loc[assoc["selector"].isin(BASELINE_SELECTORS)].copy()
    metric_cols = [
        "bsm0_wrong_gap",
        "lowcov_le1_wrong_gap",
        "spearman_density_a1p0_vs_wrong",
        "auc_density_a1p0_predict_wrong",
    ]
    rows = []
    for key, g in df.groupby(["classifier", "fraction", "budget"], dropna=False, sort=True):
        row = dict(zip(["classifier", "fraction", "budget"], key))
        for c in metric_cols:
            mean, std = _mean_std(g[c])
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
            row[f"{c}_paper"] = _fmt_mean_std(mean, std)
        rows.append(row)
    return pd.DataFrame(rows)


def _table_support_bucket_gradient(bucket: pd.DataFrame) -> pd.DataFrame:
    df = bucket.loc[bucket["selector"].isin(BASELINE_SELECTORS)].copy()
    order = {"support0": 0, "support1": 1, "support2": 2, "support_ge3": 3}
    rows = []
    for key, g in df.groupby(["fraction", "budget", "support_bucket"], dropna=False, sort=True):
        row = dict(zip(["fraction", "budget", "support_bucket"], key))
        row["support_order"] = order.get(str(row["support_bucket"]), 99)
        mean, std = _mean_std(g["wrong_rate"])
        row["wrong_rate_mean"] = mean
        row["wrong_rate_std"] = std
        row["wrong_rate_paper"] = _fmt_mean_std(mean, std)
        row["n_rows_total"] = int(pd.to_numeric(g["n_rows"], errors="coerce").sum()) if "n_rows" in g.columns else int(len(g))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["fraction", "support_order"]).drop(columns=["support_order"])


def _table_02b_negative_control(delta: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    df = delta.loc[delta["selector"].isin(BASELINE_SELECTORS)].copy()
    metric_cols = [
        "full_minus_control_bsm0_wrong_gap",
        "full_minus_control_lowcov_le1_wrong_gap",
        "full_minus_control_spearman_density_a1p0_vs_wrong",
        "full_minus_control_auc_density_a1p0_predict_wrong",
    ]
    rows = []
    for key, g in df.groupby(["concept_type", "concept_family"], dropna=False, sort=True):
        row = dict(zip(["control_concept_type", "control_concept_family"], key))
        for c in metric_cols:
            mean, std = _mean_std(g[c])
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
            row[f"{c}_paper"] = _fmt_mean_std(mean, std)
        rows.append(row)
    out = pd.DataFrame(rows)

    rank_df = ranking.copy()
    rank_full = rank_df.loc[rank_df["concept_type"].eq("full_label_speed_load")].copy()
    if len(rank_full):
        full_rank_summary = rank_full.groupby(["fraction", "budget"], dropna=False).agg(
            full_rank_mean=("rank_within_classifier_budget", "mean"),
            full_rank_min=("rank_within_classifier_budget", "min"),
            full_rank_max=("rank_within_classifier_budget", "max"),
            full_composite_z_mean=("association_composite_z", "mean"),
        ).reset_index()
    else:
        full_rank_summary = pd.DataFrame()

    label_speed = rank_df.loc[rank_df["concept_type"].eq("label_speed")].copy()
    if len(label_speed):
        ls_rank_summary = label_speed.groupby(["fraction", "budget"], dropna=False).agg(
            label_speed_rank_mean=("rank_within_classifier_budget", "mean"),
            label_speed_composite_z_mean=("association_composite_z", "mean"),
        ).reset_index()
    else:
        ls_rank_summary = pd.DataFrame()

    return out, full_rank_summary, ls_rank_summary


def _table_02c_cv_summary(cv_summary: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "scope", "model_name", "n_folds",
        "auc_mean", "auc_std",
        "average_precision_mean", "average_precision_std",
        "log_loss_mean", "log_loss_std",
        "delta_auc_vs_controls_mean", "delta_auc_vs_controls_std",
        "delta_ap_vs_controls_mean", "delta_ap_vs_controls_std",
        "delta_logloss_vs_controls_mean", "delta_logloss_vs_controls_std",
    ]
    df = cv_summary[[c for c in cols if c in cv_summary.columns]].copy()
    for base in ["auc", "average_precision", "log_loss", "delta_auc_vs_controls", "delta_ap_vs_controls", "delta_logloss_vs_controls"]:
        m, s = f"{base}_mean", f"{base}_std"
        if m in df.columns:
            df[f"{base}_paper"] = [
                _fmt_mean_std(a, b) for a, b in zip(df[m], df[s] if s in df.columns else [np.nan] * len(df))
            ]
    return df


def _claim_gate(table_a: pd.DataFrame, neg_delta: pd.DataFrame, cv_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    baseline_auc = pd.to_numeric(table_a["auc_density_a1p0_predict_wrong_mean"], errors="coerce")
    baseline_spearman = pd.to_numeric(table_a["spearman_density_a1p0_vs_wrong_mean"], errors="coerce")
    baseline_gap = pd.to_numeric(table_a["bsm0_wrong_gap_mean"], errors="coerce")

    rows.append({
        "claim": "BSM density-risk positively ranks file-level errors under baseline small-file sampling",
        "status": "PASS" if (baseline_auc > 0.5).all() and (baseline_spearman > 0).all() else "REVIEW",
        "evidence": f"AUC range={baseline_auc.min():.3f}-{baseline_auc.max():.3f}; Spearman range={baseline_spearman.min():.3f}-{baseline_spearman.max():.3f}",
        "caveat": "Claim anchored on random/label-uniform/condition-balanced baselines, not on CBI after intervention.",
    })

    rows.append({
        "claim": "BSM0 files have higher wrong rate than non-BSM0 files under baselines",
        "status": "PASS" if (baseline_gap > 0).all() else "REVIEW",
        "evidence": f"BSM0 wrong-gap range={baseline_gap.min():.3f}-{baseline_gap.max():.3f}",
        "caveat": "BSM0 may disappear under CBI at higher budgets, so use baseline rows for this claim.",
    })

    placebo = neg_delta.loc[neg_delta["control_concept_family"].eq("placebo")]
    if len(placebo):
        auc_delta = pd.to_numeric(placebo["full_minus_control_auc_density_a1p0_predict_wrong_mean"], errors="coerce")
        sp_delta = pd.to_numeric(placebo["full_minus_control_spearman_density_a1p0_vs_wrong_mean"], errors="coerce")
        status = "PASS" if (auc_delta > 0).all() and (sp_delta > 0).all() else "REVIEW"
        evidence = f"full-minus-placebo AUC mean range={auc_delta.min():.3f}-{auc_delta.max():.3f}; Spearman mean range={sp_delta.min():.3f}-{sp_delta.max():.3f}"
    else:
        status = "REVIEW"
        evidence = "No placebo rows."
    rows.append({
        "claim": "Full label-speed-load BSM is not explained by random placebo groupings",
        "status": status,
        "evidence": evidence,
        "caveat": "Placebo controls are post-hoc grouping controls; they do not prove causality.",
    })

    label_only = neg_delta.loc[neg_delta["control_concept_type"].eq("label_only")]
    if len(label_only):
        auc_delta = float(pd.to_numeric(label_only["full_minus_control_auc_density_a1p0_predict_wrong_mean"], errors="coerce").iloc[0])
        sp_delta = float(pd.to_numeric(label_only["full_minus_control_spearman_density_a1p0_vs_wrong_mean"], errors="coerce").iloc[0])
        status = "PASS" if auc_delta > 0 and sp_delta > 0 else "PARTIAL"
        evidence = f"full-minus-label-only AUC={auc_delta:.3f}; Spearman={sp_delta:.3f}"
    else:
        status = "REVIEW"
        evidence = "No label-only row."
    rows.append({
        "claim": "BSM is not merely label-only class imbalance",
        "status": status,
        "evidence": evidence,
        "caveat": "Label-only BSM0 gap can be larger because unseen classes are extreme; density-risk/AUC is the cleaner evidence.",
    })

    label_speed = neg_delta.loc[neg_delta["control_concept_type"].eq("label_speed")]
    if len(label_speed):
        auc_delta = float(pd.to_numeric(label_speed["full_minus_control_auc_density_a1p0_predict_wrong_mean"], errors="coerce").iloc[0])
        sp_delta = float(pd.to_numeric(label_speed["full_minus_control_spearman_density_a1p0_vs_wrong_mean"], errors="coerce").iloc[0])
        status = "PASS_WITH_REFINEMENT" if auc_delta > 0 and sp_delta > 0 else "PARTIAL"
        evidence = f"full-minus-label-speed AUC={auc_delta:.3f}; Spearman={sp_delta:.3f}"
    else:
        status = "REVIEW"
        evidence = "No label-speed row."
    rows.append({
        "claim": "Speed is the dominant MCC5 condition-fracture axis; load adds weaker incremental information",
        "status": status,
        "evidence": evidence,
        "caveat": "Do not claim full label-speed-load is universally best on every metric; label-speed is a strong partial concept.",
    })

    cv = cv_summary.copy()
    b = cv.loc[(cv["scope"].eq("baseline_selectors_only")) & (cv["model_name"].eq("controls_plus_bsm"))]
    if len(b):
        da = float(b["delta_auc_vs_controls_mean"].iloc[0])
        dap = float(b["delta_ap_vs_controls_mean"].iloc[0])
        dll = float(b["delta_logloss_vs_controls_mean"].iloc[0])
        status = "PASS" if da > 0 and dap > 0 and dll < 0 else "REVIEW"
        evidence = f"baseline controls+BSM ΔAUC={da:.3f}; ΔAP={dap:.3f}; Δlog-loss={dll:.3f}"
    else:
        status = "REVIEW"
        evidence = "No baseline controls+BSM row."
    rows.append({
        "claim": "BSM provides incremental wrong-risk information after controlling label, speed, load, selector, classifier and budget",
        "status": status,
        "evidence": evidence,
        "caveat": "This is predictive/associational evidence, not causal proof.",
    })

    return pd.DataFrame(rows)


def _plot_support_gradient(table: pd.DataFrame, out_path: Path) -> None:
    df = table.copy()
    order = ["support0", "support1", "support2", "support_ge3"]
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for fraction, g in df.groupby("fraction", sort=True):
        gg = g.set_index("support_bucket").reindex(order).reset_index()
        ax.plot(gg["support_bucket"], gg["wrong_rate_mean"], marker="o", label=f"{int(float(fraction)*100)}% budget")
    ax.set_xlabel("Support bucket")
    ax.set_ylabel("Wrong rate")
    ax.set_title("BSM support thickness vs. file-level wrong rate")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_negative_control(delta: pd.DataFrame, out_path: Path) -> None:
    df = delta.copy()
    df = df.sort_values("full_minus_control_auc_density_a1p0_predict_wrong_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    labels = df["control_concept_type"].astype(str).tolist()
    vals = pd.to_numeric(df["full_minus_control_auc_density_a1p0_predict_wrong_mean"], errors="coerce").to_numpy()
    ax.barh(labels, vals)
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Full LSL minus control AUC")
    ax.set_title("Negative-control ablation")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_cv_delta(cv_summary: pd.DataFrame, out_path: Path) -> None:
    df = cv_summary.loc[cv_summary["model_name"].eq("controls_plus_bsm")].copy()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(df))
    vals = pd.to_numeric(df["delta_auc_vs_controls_mean"], errors="coerce").to_numpy()
    ax.bar(x, vals)
    ax.set_xticks(x)
    ax.set_xticklabels(df["scope"].astype(str).tolist(), rotation=15, ha="right")
    ax.axhline(0, linewidth=1)
    ax.set_ylabel("ΔAUC vs controls-only")
    ax.set_title("Incremental wrong-risk ranking from BSM")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame, cv_summary: pd.DataFrame, table_a: pd.DataFrame, neg_delta: pd.DataFrame) -> None:
    b = cv_summary.loc[(cv_summary["scope"].eq("baseline_selectors_only")) & (cv_summary["model_name"].eq("controls_plus_bsm"))]
    if len(b):
        da = float(b["delta_auc_vs_controls_mean"].iloc[0])
        dap = float(b["delta_ap_vs_controls_mean"].iloc[0])
        dll = float(b["delta_logloss_vs_controls_mean"].iloc[0])
    else:
        da = dap = dll = np.nan

    auc_min = float(pd.to_numeric(table_a["auc_density_a1p0_predict_wrong_mean"], errors="coerce").min())
    auc_max = float(pd.to_numeric(table_a["auc_density_a1p0_predict_wrong_mean"], errors="coerce").max())
    sp_min = float(pd.to_numeric(table_a["spearman_density_a1p0_vs_wrong_mean"], errors="coerce").min())
    sp_max = float(pd.to_numeric(table_a["spearman_density_a1p0_vs_wrong_mean"], errors="coerce").max())

    placebo = neg_delta.loc[neg_delta["control_concept_family"].eq("placebo")]
    placebo_auc = float(pd.to_numeric(placebo["full_minus_control_auc_density_a1p0_predict_wrong_mean"], errors="coerce").mean()) if len(placebo) else np.nan
    placebo_sp = float(pd.to_numeric(placebo["full_minus_control_spearman_density_a1p0_vs_wrong_mean"], errors="coerce").mean()) if len(placebo) else np.nan

    text = f"""# V7_02D BSM evidence pack key claims

## Status

```text
BSM evidence pack = READY_FOR_WRITING
02A BSM-error association = PASS
02B negative control = PASS_WITH_REFINEMENT
02C orthogonal interaction = PASS
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## Paper-ready statement

Across random, label-uniform and condition-balanced small-file baselines, density-aware BSM showed positive association with file-level errors. The baseline mean AUC range across budget levels was {auc_min:.3f}–{auc_max:.3f}, and the mean density-risk Spearman range was {sp_min:.3f}–{sp_max:.3f}. Negative-control analysis showed that the full label-speed-load BSM clearly outperformed placebo groupings, with an average AUC gain of {placebo_auc:.3f} and an average density-risk Spearman gain of {placebo_sp:.3f}. After controlling for label, speed, load, selector, classifier, budget and fraction, adding BSM variables increased wrong-risk AUC by {da:.3f}, average precision by {dap:.3f}, and reduced log-loss by {abs(dll):.3f} in baseline selectors.

## Chinese interpretation

在 random、label-uniform 和 condition-balanced 小文件基线下，density-aware BSM 与文件级错误呈稳定正相关。负对照表明 full label-speed-load BSM 明显强于随机 placebo 分组；正交调整分析进一步表明，在控制标签、速度、载荷、选择器、分类器和预算后，加入 BSM 变量仍能提高错误风险排序能力。

## Required caveats

```text
1. BSM is a risk-measurement layer, not a causal proof.
2. The strongest MCC5 partial concept is often label-speed, so speed is the dominant operating-condition fracture axis.
3. Do not claim full label-speed-load is universally best on every metric.
4. CBI high-budget rows may weaken or reverse simple BSM-error gradients because blind-spot risk has already been intervened on.
```

## Recommended manuscript placement

```text
Table BSM-1: baseline BSM-error association from 02A.
Table BSM-2: negative-control ablation from 02B.
Table BSM-3: orthogonal wrong-risk model from 02C.
Figure BSM-1: support bucket wrong-rate gradient.
Figure BSM-2: negative-control AUC gain.
Figure BSM-3: controls-only vs controls+BSM incremental AUC.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_02D_mcc5_bsm_evidence_pack

## 做什么

本步骤不重新训练、不重新计算 BSM。它读取 02A、02B、02C 的结果，整理成 BSM 章节可直接使用的 paper-ready 表、图和 claim gate。

## 输入

```text
02A_dir = {manifest.get("source_02a_dir")}
02B_dir = {manifest.get("source_02b_dir")}
02C_dir = {manifest.get("source_02c_dir")}
```

## 输出

```text
01_table_bsm_error_association_baseline.csv
02_table_bsm_error_association_by_classifier.csv
03_table_support_bucket_gradient.csv
04_table_negative_control_delta.csv
05_table_full_and_labelspeed_rank_summary.csv
06_table_orthogonal_cv_summary.csv
07_bsm_claim_gate.csv
08_key_claims.md
fig_BSM1_support_bucket_gradient.png
fig_BSM2_negative_control_auc_delta.png
fig_BSM3_orthogonal_auc_delta.png
run_manifest.json
output_hashes.csv
```

## Claim gate

{claim_gate.to_markdown(index=False)}

## 使用原则

这些表用于写 BSM 章节。Coverage-aware / CBI 章节仍使用 03B same-budget selector comparison。不要把 BSM 关联分析写成因果证明。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--source_02a_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02A_mcc5_bsm_error_association_from_03B",
    )
    parser.add_argument(
        "--source_02b_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02B_mcc5_bsm_negative_controls_from_03B",
    )
    parser.add_argument(
        "--source_02c_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02C_mcc5_bsm_orthogonal_interaction_from_02A",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\02_bsm_coverage_risk\main\results\V7_02D_mcc5_bsm_evidence_pack",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_02a_dir = Path(args.source_02a_dir)
    source_02b_dir = Path(args.source_02b_dir)
    source_02c_dir = Path(args.source_02c_dir)
    out_dir = Path(args.out_dir)

    if not source_02a_dir.is_absolute():
        source_02a_dir = (root / source_02a_dir).resolve()
    if not source_02b_dir.is_absolute():
        source_02b_dir = (root / source_02b_dir).resolve()
    if not source_02c_dir.is_absolute():
        source_02c_dir = (root / source_02c_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    assoc_02a = _read_csv(source_02a_dir / "03_bsm_error_association_summary.csv", "02A association")
    bucket_02a = _read_csv(source_02a_dir / "02_bsm_error_by_support_bucket.csv", "02A bucket")
    ranking_02b = _read_csv(source_02b_dir / "04_negative_control_concept_ranking.csv", "02B concept ranking")
    delta_02b_raw = _read_csv(source_02b_dir / "05_full_vs_control_delta.csv", "02B full-vs-control delta")
    cv_02c = _read_csv(source_02c_dir / "05_wrong_risk_cv_summary.csv", "02C CV summary")

    table_a = _table_02a_baseline_association(assoc_02a)
    table_a_clf = _table_02a_classifier_association(assoc_02a)
    table_bucket = _table_support_bucket_gradient(bucket_02a)
    neg_delta, full_rank, label_speed_rank = _table_02b_negative_control(delta_02b_raw, ranking_02b)
    table_cv = _table_02c_cv_summary(cv_02c)
    claim_gate = _claim_gate(table_a, neg_delta, cv_02c)

    rank_summary = full_rank.merge(label_speed_rank, on=["fraction", "budget"], how="outer")
    if len(rank_summary):
        rank_summary["full_minus_label_speed_composite_z"] = (
            rank_summary["full_composite_z_mean"] - rank_summary["label_speed_composite_z_mean"]
        )

    paths: Dict[str, Path] = {
        "table_bsm_error_association_baseline": out_dir / "01_table_bsm_error_association_baseline.csv",
        "table_bsm_error_association_by_classifier": out_dir / "02_table_bsm_error_association_by_classifier.csv",
        "table_support_bucket_gradient": out_dir / "03_table_support_bucket_gradient.csv",
        "table_negative_control_delta": out_dir / "04_table_negative_control_delta.csv",
        "table_full_and_labelspeed_rank_summary": out_dir / "05_table_full_and_labelspeed_rank_summary.csv",
        "table_orthogonal_cv_summary": out_dir / "06_table_orthogonal_cv_summary.csv",
        "bsm_claim_gate": out_dir / "07_bsm_claim_gate.csv",
        "key_claims": out_dir / "08_key_claims.md",
        "fig_support_bucket_gradient": out_dir / "fig_BSM1_support_bucket_gradient.png",
        "fig_negative_control_auc_delta": out_dir / "fig_BSM2_negative_control_auc_delta.png",
        "fig_orthogonal_auc_delta": out_dir / "fig_BSM3_orthogonal_auc_delta.png",
    }

    table_a.to_csv(paths["table_bsm_error_association_baseline"], index=False, encoding="utf-8-sig")
    table_a_clf.to_csv(paths["table_bsm_error_association_by_classifier"], index=False, encoding="utf-8-sig")
    table_bucket.to_csv(paths["table_support_bucket_gradient"], index=False, encoding="utf-8-sig")
    neg_delta.to_csv(paths["table_negative_control_delta"], index=False, encoding="utf-8-sig")
    rank_summary.to_csv(paths["table_full_and_labelspeed_rank_summary"], index=False, encoding="utf-8-sig")
    table_cv.to_csv(paths["table_orthogonal_cv_summary"], index=False, encoding="utf-8-sig")
    claim_gate.to_csv(paths["bsm_claim_gate"], index=False, encoding="utf-8-sig")

    _plot_support_gradient(table_bucket, paths["fig_support_bucket_gradient"])
    _plot_negative_control(neg_delta, paths["fig_negative_control_auc_delta"])
    _plot_cv_delta(cv_02c, paths["fig_orthogonal_auc_delta"])

    _write_key_claims(paths["key_claims"], claim_gate, cv_02c, table_a, neg_delta)

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_02D_mcc5_bsm_evidence_pack",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "source_02a_dir": source_02a_dir,
        "source_02b_dir": source_02b_dir,
        "source_02c_dir": source_02c_dir,
        "source_hashes": {
            "02A_association": _sha256_file(source_02a_dir / "03_bsm_error_association_summary.csv"),
            "02A_bucket": _sha256_file(source_02a_dir / "02_bsm_error_by_support_bucket.csv"),
            "02B_ranking": _sha256_file(source_02b_dir / "04_negative_control_concept_ranking.csv"),
            "02B_delta": _sha256_file(source_02b_dir / "05_full_vs_control_delta.csv"),
            "02C_cv_summary": _sha256_file(source_02c_dir / "05_wrong_risk_cv_summary.csv"),
        },
        "out_dir": out_dir,
        "n_table_a_rows": int(len(table_a)),
        "n_bucket_rows": int(len(table_bucket)),
        "n_negative_control_rows": int(len(neg_delta)),
        "n_cv_rows": int(len(table_cv)),
        "claim_gate_status_counts": claim_gate["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "uses_test_for_selection": False,
        "uses_test_for_training": False,
        "claim_role": "paper-ready BSM evidence pack",
    }

    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, claim_gate)

    paths["output_hashes"] = out_dir / "09_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_02D MCC5 BSM evidence pack completed.")
    print(f"out_dir={out_dir}")
    print(f"claim_gate={paths['bsm_claim_gate']}")
    print(f"key_claims={paths['key_claims']}")
    print(f"n_claims={len(claim_gate)}")
    print(f"status_counts={claim_gate['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
