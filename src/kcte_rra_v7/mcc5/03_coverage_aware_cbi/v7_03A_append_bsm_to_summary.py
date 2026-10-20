#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if np.isnan(obj):
            return None
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    return obj


def _sha256_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(_safe_json(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def _find_metrics_by_run(out_dir: Path) -> Path:
    candidates = []
    for p in out_dir.rglob("*.csv"):
        name = p.name.lower()
        if "metric" not in name and "metrics" not in name:
            continue
        try:
            cols = pd.read_csv(p, nrows=1).columns.tolist()
        except Exception:
            continue
        required = {"file_acc", "file_macro_f1", "classifier", "fraction", "budget"}
        if required.issubset(set(cols)):
            candidates.append((p.stat().st_size, p))
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find metrics-by-run CSV under {out_dir}. "
            "Expected columns: file_acc, file_macro_f1, classifier, fraction, budget."
        )
    candidates.sort(reverse=True)
    return candidates[0][1]


def _normalize_bsm_columns(support_summary: pd.DataFrame) -> pd.DataFrame:
    df = support_summary.copy()

    if "selector" not in df.columns and "selector_name" in df.columns:
        df["selector"] = df["selector_name"]

    if "support0_rate" in df.columns and "bsm0_rate" not in df.columns:
        df["bsm0_rate"] = df["support0_rate"]

    density_candidates = [
        "density_risk_alpha_1",
        "density_risk_alpha_1.0",
        "density_risk_alpha_1p0",
        "density_bsm_alpha_1p0_mean",
    ]
    if "density_risk_a1p0" not in df.columns:
        for c in density_candidates:
            if c in df.columns:
                df["density_risk_a1p0"] = df[c]
                break

    if "mean_support_count" not in df.columns:
        for c in ["support_mean", "same_concept_support_mean", "mean_support_count"]:
            if c in df.columns:
                df["mean_support_count"] = df[c]
                break

    defaults = {
        "bsm0_rate": np.nan,
        "support0_reachable_rate": np.nan,
        "support1_rate": np.nan,
        "support2_rate": np.nan,
        "support_ge3_rate": np.nan,
        "lowcov_le1_rate": np.nan,
        "lowcov_le2_rate": np.nan,
        "mean_support_count": np.nan,
        "density_risk_a1p0": np.nan,
        "label_count_range": np.nan,
    }
    for c, v in defaults.items():
        if c not in df.columns:
            df[c] = v

    required_id = ["selector", "fraction", "budget", "repeat_id", "seed"]
    missing = [c for c in required_id if c not in df.columns]
    if missing:
        raise ValueError(f"support summary missing required id columns: {missing}")

    keep = required_id + list(defaults.keys())
    return df[keep].drop_duplicates(required_id).copy()


def _mean_std(g: pd.DataFrame, col: str) -> tuple[float, float]:
    vals = pd.to_numeric(g[col], errors="coerce")
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def _summarize_bsm(bsm_by_run: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["selector", "fraction", "budget"]
    bsm_cols = [
        "bsm0_rate",
        "support0_reachable_rate",
        "support1_rate",
        "support2_rate",
        "support_ge3_rate",
        "lowcov_le1_rate",
        "lowcov_le2_rate",
        "mean_support_count",
        "density_risk_a1p0",
        "label_count_range",
    ]
    rows = []
    for key, g in bsm_by_run.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for c in bsm_cols:
            mean, std = _mean_std(g, c)
            row[f"{c}_mean"] = mean
            row[f"{c}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_metrics_with_bsm(metrics: pd.DataFrame, bsm_by_run: pd.DataFrame) -> pd.DataFrame:
    metrics = metrics.copy()
    if "selector" not in metrics.columns and "protocol" in metrics.columns:
        metrics["selector"] = metrics["protocol"]

    merge_cols = ["selector", "fraction", "budget", "repeat_id", "seed"]
    present = [c for c in merge_cols if c in metrics.columns and c in bsm_by_run.columns]
    missing = [c for c in merge_cols if c not in present]
    if missing:
        raise ValueError(f"Cannot join metrics and BSM by run; missing common columns: {missing}")

    merged = metrics.merge(
        bsm_by_run,
        on=present,
        how="left",
        validate="many_to_one",
        suffixes=("", "_bsm"),
    )

    if merged["bsm0_rate"].isna().all():
        raise ValueError("Joined BSM columns are all NaN. Check selector/fraction/budget/repeat_id/seed consistency.")

    group_cols = ["selector", "classifier", "fraction", "budget"]
    if "classifier" not in merged.columns and "model" in merged.columns:
        merged["classifier"] = merged["model"]

    perf_cols = ["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]
    bsm_cols = [
        "bsm0_rate",
        "support0_reachable_rate",
        "support1_rate",
        "support2_rate",
        "support_ge3_rate",
        "lowcov_le1_rate",
        "lowcov_le2_rate",
        "mean_support_count",
        "density_risk_a1p0",
        "label_count_range",
    ]

    rows = []
    for key, g in merged.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        row["n_repeats"] = int(g["repeat_id"].nunique())
        for c in perf_cols + bsm_cols:
            if c in g.columns:
                mean, std = _mean_std(g, c)
                row[f"{c}_mean"] = mean
                row[f"{c}_std"] = std
        row["bsm_note"] = (
            "lower-is-better: bsm0_rate, support0_reachable_rate, lowcov_le1_rate, "
            "lowcov_le2_rate, density_risk_a1p0, label_count_range; "
            "higher-is-better: mean_support_count, support_ge3_rate"
        )
        rows.append(row)

    return pd.DataFrame(rows), merged


def _write_readme(path: Path, out_dir: Path, metrics_path: Path, support_path: Path, summary: pd.DataFrame) -> None:
    text = f"""# V7 03A BSM append summary

## 做什么

本步骤不重新训练模型，只读取已经完成的 20 repeats 结果，把 CBI selector 的 BSM / coverage-risk 指标合并到 classifier file-level metrics 中。

## 输入

```text
metrics_by_run = {metrics_path}
support_summary = {support_path}
```

## 输出

```text
09_bsm_by_run.csv
10_bsm_summary.csv
11_paper_metric_summary_with_bsm.csv
12_metric_by_run_with_bsm.csv
13_bsm_append_manifest.json
14_bsm_append_output_hashes.csv
```

## 诊断分方向

```text
file_acc / file_macro_f1 / file_balanced_acc / file_gmean：越大越好
n_wrong_files：越小越好
```

## BSM 指标方向

```text
bsm0_rate：越小越好
support0_reachable_rate：越小越好
lowcov_le1_rate：越小越好
lowcov_le2_rate：越小越好
density_risk_a1p0：越小越好
mean_support_count：越大越好
support_ge3_rate：越大越好
label_count_range：越小越好
```

## 摘要预览

{summary.to_markdown(index=False) if len(summary) else "_No summary generated._"}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=r"outputs\kcte_rra_v7\MCC5\03_coverage_aware_cbi\main\results\V7_03A_mcc5_cbi_lucf_3clf_3budget",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if not out_dir.exists():
        raise FileNotFoundError(f"out_dir not found: {out_dir}")

    support_path = out_dir / "02_cbi_lucf_support_summary.csv"
    if not support_path.exists():
        # newer/raw fallback
        support_path = out_dir / "02_cbi_lucf_support_summary_raw.csv"
    if not support_path.exists():
        raise FileNotFoundError(f"Cannot find CBI support summary in {out_dir}")

    metrics_path = _find_metrics_by_run(out_dir)

    support = pd.read_csv(support_path)
    metrics = pd.read_csv(metrics_path)

    bsm_by_run = _normalize_bsm_columns(support)
    bsm_summary = _summarize_bsm(bsm_by_run)
    paper_summary, metric_by_run_with_bsm = _summarize_metrics_with_bsm(metrics, bsm_by_run)

    paths = {
        "bsm_by_run": out_dir / "09_bsm_by_run.csv",
        "bsm_summary": out_dir / "10_bsm_summary.csv",
        "paper_metric_summary_with_bsm": out_dir / "11_paper_metric_summary_with_bsm.csv",
        "metric_by_run_with_bsm": out_dir / "12_metric_by_run_with_bsm.csv",
        "manifest": out_dir / "13_bsm_append_manifest.json",
        "readme": out_dir / "README_BSM_APPEND.md",
        "output_hashes": out_dir / "14_bsm_append_output_hashes.csv",
    }

    blockers = [p for p in paths.values() if p.exists()]
    if blockers and not args.overwrite:
        raise FileExistsError(f"Output files already exist: {blockers[:3]}. Use --overwrite.")

    bsm_by_run.to_csv(paths["bsm_by_run"], index=False, encoding="utf-8-sig")
    bsm_summary.to_csv(paths["bsm_summary"], index=False, encoding="utf-8-sig")
    paper_summary.to_csv(paths["paper_metric_summary_with_bsm"], index=False, encoding="utf-8-sig")
    metric_by_run_with_bsm.to_csv(paths["metric_by_run_with_bsm"], index=False, encoding="utf-8-sig")

    manifest = {
        "project": "kcte_rra_v7",
        "dataset": "MCC5",
        "step": "V7_03A_append_bsm_to_3clf_3budget_summary",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "out_dir": str(out_dir),
        "metrics_by_run": str(metrics_path),
        "metrics_by_run_sha256": _sha256_file(metrics_path),
        "support_summary": str(support_path),
        "support_summary_sha256": _sha256_file(support_path),
        "n_metric_rows": int(len(metrics)),
        "n_bsm_rows": int(len(bsm_by_run)),
        "n_paper_summary_rows": int(len(paper_summary)),
        "bsm_metrics_added": [
            "bsm0_rate",
            "support0_reachable_rate",
            "support1_rate",
            "support2_rate",
            "support_ge3_rate",
            "lowcov_le1_rate",
            "lowcov_le2_rate",
            "mean_support_count",
            "density_risk_a1p0",
            "label_count_range",
        ],
        "n_test_rows_used": 0,
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
    }
    _write_json(paths["manifest"], manifest)
    _write_readme(paths["readme"], out_dir, metrics_path, support_path, paper_summary)

    hash_rows = []
    for name, path in paths.items():
        hash_rows.append({
            "name": name,
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": int(path.stat().st_size) if path.exists() else 0,
            "sha256": _sha256_file(path),
        })
    pd.DataFrame(hash_rows).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: BSM metrics appended to classifier summary.")
    print(f"out_dir={out_dir}")
    print(f"metrics_by_run={metrics_path}")
    print(f"support_summary={support_path}")
    print(f"paper_summary_with_bsm={paths['paper_metric_summary_with_bsm']}")
    print(f"n_paper_summary_rows={len(paper_summary)}")


if __name__ == "__main__":
    main()
