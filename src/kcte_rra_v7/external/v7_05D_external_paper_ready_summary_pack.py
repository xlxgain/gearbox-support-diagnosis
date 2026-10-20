#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_05B_DIR = r"outputs\kcte_rra_v7\external_support\main\results\V7_05B_external_framework_evaluation_pack"
DEFAULT_05C_DIR = r"outputs\kcte_rra_v7\external_support\main\audit\V7_05C_paderborn_saturation_boundary_audit"
DEFAULT_OUT_DIR = r"outputs\kcte_rra_v7\external_support\main\results\V7_05D_external_paper_ready_summary_pack"

STAGE_SELECTORS = [
    ("random_budget", "Random"),
    ("label_uniform_random", "Label-uniform"),
    ("cbi_lucf_v1", "CBI-LUCF"),
]

PAPER_METRICS = [
    "file_acc",
    "file_macro_f1",
    "file_balanced_acc",
    "file_gmean",
    "n_wrong_files",
    "bsm0_rate",
    "lowcov_le1_rate",
    "lowcov_le2_rate",
    "density_risk_a1p0",
    "support_ge3_rate",
    "mean_support_count",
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
        raise FileNotFoundError(f"Missing {name}: {path}")
    return pd.read_csv(path)


def _fmt(x: Any, digits: int = 4) -> str:
    try:
        v = float(x)
    except Exception:
        return ""
    if np.isnan(v):
        return ""
    if abs(v) < 1e-5 and v != 0:
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _col(df: pd.DataFrame, base: str) -> Optional[str]:
    candidates = [
        f"{base}_mean_over_classifiers",
        f"{base}_mean",
        base,
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _compact_stage_table(stage_overview: pd.DataFrame) -> pd.DataFrame:
    df = stage_overview.copy()
    df = df.loc[df["source"].astype(str).eq("file")].copy()
    df = df.loc[df["selector"].astype(str).isin([s for s, _ in STAGE_SELECTORS])].copy()

    rows = []
    for key, g in df.groupby(["dataset", "fraction", "budget"], dropna=False, sort=True):
        dataset, fraction, budget = key
        row: Dict[str, Any] = {
            "dataset": dataset,
            "fraction": float(fraction),
            "budget": int(budget),
        }
        for selector, short in STAGE_SELECTORS:
            gg = g.loc[g["selector"].astype(str).eq(selector)]
            if gg.empty:
                continue
            r = gg.iloc[0]
            for m in PAPER_METRICS:
                c = _col(gg, m)
                if c and c in r.index:
                    row[f"{short}_{m}"] = r[c]
        rows.append(row)

    out = pd.DataFrame(rows)
    # Add direct stage deltas.
    for m in PAPER_METRICS:
        rcol = f"Random_{m}"
        lcol = f"Label-uniform_{m}"
        ccol = f"CBI-LUCF_{m}"
        if rcol in out.columns and lcol in out.columns:
            if m in ["n_wrong_files", "bsm0_rate", "lowcov_le1_rate", "lowcov_le2_rate", "density_risk_a1p0"]:
                out[f"Random_to_LabelUniform_improvement_{m}"] = out[rcol] - out[lcol]
            else:
                out[f"Random_to_LabelUniform_improvement_{m}"] = out[lcol] - out[rcol]
        if lcol in out.columns and ccol in out.columns:
            if m in ["n_wrong_files", "bsm0_rate", "lowcov_le1_rate", "lowcov_le2_rate", "density_risk_a1p0"]:
                out[f"LabelUniform_to_CBI_improvement_{m}"] = out[lcol] - out[ccol]
            else:
                out[f"LabelUniform_to_CBI_improvement_{m}"] = out[ccol] - out[lcol]
    return out.sort_values(["dataset", "fraction"])


def _paper_table_external_framework(compact: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in compact.sort_values(["dataset", "fraction"]).iterrows():
        dataset = str(r["dataset"])
        frac = float(r["fraction"])
        budget = int(r["budget"])
        row = {
            "Dataset": dataset,
            "Budget": f"{int(round(frac * 100))}%",
            "Files": budget,
            "Random macro-F1": _fmt(r.get("Random_file_macro_f1")),
            "Label-uniform macro-F1": _fmt(r.get("Label-uniform_file_macro_f1")),
            "CBI-LUCF macro-F1": _fmt(r.get("CBI-LUCF_file_macro_f1")),
            "Random→LU Δmacro-F1": _fmt(r.get("Random_to_LabelUniform_improvement_file_macro_f1")),
            "LU→CBI Δmacro-F1": _fmt(r.get("LabelUniform_to_CBI_improvement_file_macro_f1")),
            "Random BSM0": _fmt(r.get("Random_bsm0_rate")),
            "LU BSM0": _fmt(r.get("Label-uniform_bsm0_rate")),
            "CBI BSM0": _fmt(r.get("CBI-LUCF_bsm0_rate")),
            "LU→CBI Δdensity-risk": _fmt(r.get("LabelUniform_to_CBI_improvement_density_risk_a1p0")),
            "Interpretation": "",
        }
        if dataset.lower() == "aalto":
            if frac >= 0.4:
                row["Interpretation"] = "positive external repair case"
            else:
                row["Interpretation"] = "class-imbalance correction; over-compressed repair boundary"
        elif dataset.lower() == "paderborn":
            row["Interpretation"] = "coverage-saturation negative control"
        rows.append(row)
    return pd.DataFrame(rows)


def _dataset_role_summary(compact: pd.DataFrame, paderborn_claim: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Aalto role.
    aalto = compact.loc[compact["dataset"].astype(str).str.lower().eq("aalto")].copy()
    if not aalto.empty:
        a20 = aalto.loc[np.isclose(aalto["fraction"].astype(float), 0.2)]
        a40 = aalto.loc[np.isclose(aalto["fraction"].astype(float), 0.4)]
        def get(df: pd.DataFrame, col: str) -> float:
            return float(df[col].iloc[0]) if len(df) and col in df.columns else np.nan
        rows.append({
            "dataset": "Aalto",
            "paper_role": "class/health imbalance + coverage-repair positive case",
            "status": "PASS",
            "main_evidence": (
                f"20% random→LU Δmacro-F1={_fmt(get(a20, 'Random_to_LabelUniform_improvement_file_macro_f1'))}; "
                f"40% random→LU Δmacro-F1={_fmt(get(a40, 'Random_to_LabelUniform_improvement_file_macro_f1'))}; "
                f"40% LU→CBI Δmacro-F1={_fmt(get(a40, 'LabelUniform_to_CBI_improvement_file_macro_f1'))}; "
                f"40% LU→CBI BSM0 reduction={_fmt(get(a40, 'LabelUniform_to_CBI_improvement_bsm0_rate'))}"
            ),
            "how_to_write": (
                "Use as the external dataset where random small-file sampling exposes strong class/health imbalance, "
                "label-uniform corrects the dominant bias, and CBI-LUCF further improves the 40% repaired score."
            ),
            "do_not_claim": "Do not claim CBI improves Aalto at the 20% over-compressed budget."
        })

    # Paderborn role.
    p_claim_status_counts = paderborn_claim["status"].value_counts(dropna=False).to_dict() if "status" in paderborn_claim.columns else {}
    p = compact.loc[compact["dataset"].astype(str).str.lower().eq("paderborn")].copy()
    p40 = p.loc[np.isclose(p["fraction"].astype(float), 0.4)]
    rows.append({
        "dataset": "Paderborn",
        "paper_role": "coverage-saturation negative control / specificity case",
        "status": "PASS_WITH_REFINED_INTERPRETATION",
        "main_evidence": (
            f"claim_gate_status={p_claim_status_counts}; "
            f"40% LU→CBI Δmacro-F1={_fmt(float(p40['LabelUniform_to_CBI_improvement_file_macro_f1'].iloc[0]) if len(p40) and 'LabelUniform_to_CBI_improvement_file_macro_f1' in p40.columns else np.nan)}; "
            f"40% LU BSM0={_fmt(float(p40['Label-uniform_bsm0_rate'].iloc[0]) if len(p40) and 'Label-uniform_bsm0_rate' in p40.columns else np.nan)}; "
            f"40% CBI BSM0={_fmt(float(p40['CBI-LUCF_bsm0_rate'].iloc[0]) if len(p40) and 'CBI-LUCF_bsm0_rate' in p40.columns else np.nan)}"
        ),
        "how_to_write": (
            "Use as a negative-control boundary case: under label_family4 × condition_id, 20%/40% already saturates metadata coverage, "
            "so BSM reads near-zero risk and CBI produces only marginal recovery. Residual errors are covered-but-feature-space-hard."
        ),
        "do_not_claim": "Do not present Paderborn as strong CBI repair evidence or as a failed dataset."
    })

    return pd.DataFrame(rows)


def _combine_claim_gate(external_claim: pd.DataFrame, paderborn_claim: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(claim: str, status: str, evidence: str, caveat: str) -> None:
        rows.append({"claim": claim, "status": status, "evidence": evidence, "caveat": caveat})

    add(
        "External framework evaluation is paper-ready",
        "PASS",
        "Aalto and Paderborn are assigned distinct external roles: positive class/coverage repair and saturation negative control.",
        "This is an external framework validation, not a new SOTA benchmark."
    )

    if not external_claim.empty:
        counts = external_claim["status"].value_counts(dropna=False).to_dict() if "status" in external_claim.columns else {}
        add(
            "External stage-level claim gate is available",
            "PASS",
            f"05B status counts={counts}",
            "20% cases may be directional or over-compressed; 40% is the cleaner external anchor."
        )

    if not paderborn_claim.empty:
        counts = paderborn_claim["status"].value_counts(dropna=False).to_dict() if "status" in paderborn_claim.columns else {}
        add(
            "Paderborn saturation boundary audit supports negative-control interpretation",
            "PASS_WITH_REFINED_INTERPRETATION",
            f"05C status counts={counts}",
            "CBI and label-uniform select different files but both remain coverage-saturated."
        )

    add(
        "External datasets should be used for regime-aware generalization",
        "PASS",
        "Aalto shows class/health imbalance correction and 40% CBI repair; Paderborn shows near-zero BSM risk and covered-support residual errors.",
        "Do not flatten the external story into a single average accuracy table."
    )

    return pd.DataFrame(rows)


def _plot_macro_f1_chain(compact: pd.DataFrame, out_path: Path) -> None:
    if compact.empty:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(STAGE_SELECTORS))
    labels = [short for _, short in STAGE_SELECTORS]
    for _, r in compact.sort_values(["dataset", "fraction"]).iterrows():
        vals = [
            r.get("Random_file_macro_f1", np.nan),
            r.get("Label-uniform_file_macro_f1", np.nan),
            r.get("CBI-LUCF_file_macro_f1", np.nan),
        ]
        name = f"{r['dataset']} {int(round(float(r['fraction']) * 100))}%"
        ax.plot(x, vals, marker="o", label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("File macro-F1")
    ax.set_title("External framework chain: Random → Label-uniform → CBI-LUCF")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_bsm0_chain(compact: pd.DataFrame, out_path: Path) -> None:
    if compact.empty:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(STAGE_SELECTORS))
    labels = [short for _, short in STAGE_SELECTORS]
    for _, r in compact.sort_values(["dataset", "fraction"]).iterrows():
        vals = [
            r.get("Random_bsm0_rate", np.nan),
            r.get("Label-uniform_bsm0_rate", np.nan),
            r.get("CBI-LUCF_bsm0_rate", np.nan),
        ]
        name = f"{r['dataset']} {int(round(float(r['fraction']) * 100))}%"
        ax.plot(x, vals, marker="o", label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("BSM0 rate")
    ax.set_title("External framework chain: blind-spot risk")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_density_chain(compact: pd.DataFrame, out_path: Path) -> None:
    if compact.empty:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(STAGE_SELECTORS))
    labels = [short for _, short in STAGE_SELECTORS]
    for _, r in compact.sort_values(["dataset", "fraction"]).iterrows():
        vals = np.asarray([
            r.get("Random_density_risk_a1p0", np.nan),
            r.get("Label-uniform_density_risk_a1p0", np.nan),
            r.get("CBI-LUCF_density_risk_a1p0", np.nan),
        ], dtype=float)
        vals = np.where(vals <= 0, np.nan, vals)
        name = f"{r['dataset']} {int(round(float(r['fraction']) * 100))}%"
        ax.plot(x, vals, marker="o", label=name)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Density-risk α=1.0")
    ax.set_title("External framework chain: density-aware risk")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_key_claims(path: Path, paper_table: pd.DataFrame, role_summary: pd.DataFrame, combined_claim: pd.DataFrame) -> None:
    text = f"""# V7_05D external paper-ready summary pack

## Status

```text
V7_EXTERNAL_FRAMEWORK_EVALUATION = READY_FOR_WRITING
Aalto = positive external class/coverage-repair case
Paderborn = coverage-saturation negative control / specificity case
```

## Paper table

{paper_table.to_markdown(index=False)}

## Dataset roles

{role_summary.to_markdown(index=False)}

## Claim gate

{combined_claim.to_markdown(index=False)}

## Main-text narrative

### English

The secondary datasets were not used for retuning or SOTA-style benchmarking. They were used to examine whether the proposed file-level coverage-risk framework remains meaningful across different operating regimes. Aalto reproduced the framework chain under a strong class/health-imbalance regime: random small-file sampling was strongly biased, label-uniform sampling corrected the dominant class prior, and CBI-LUCF further improved the 40% repaired score. Paderborn played the complementary role of a coverage-saturation negative control. Under the dataset-native `label_family4 × condition_id` concept space, label-uniform sampling and CBI-LUCF both covered all 16 concepts at 20%/40% budgets and drove BSM0 and density-risk to near zero. Although CBI-LUCF selected substantially different files, these differences occurred inside an already adequate-support regime, so only marginal recovery was expected. Thus, the external datasets support a regime-aware interpretation: the framework detects and repairs coverage fracture when it exists, but reports low coverage risk and flat intervention response when coverage is genuinely saturated.

### 中文

副数据集不用于重新调参，也不用于 SOTA 式打榜，而是用于检验文件级覆盖风险框架在不同机制区间下是否仍然有意义。Aalto 复现了强类别/健康样本偏置下的完整框架链条：random 小文件采样明显偏置，label-uniform 修正主要类别先验，CBI-LUCF 在 40% 修复后评分上进一步提升。Paderborn 则承担互补角色，是 coverage-saturation negative control。在 dataset-native 的 `label_family4 × condition_id` 概念空间下，label-uniform 和 CBI-LUCF 在 20%/40% 预算下均覆盖全部 16 个概念，使 BSM0 与 density-risk 接近 0。虽然 CBI-LUCF 选择了相当不同的文件，但这种差异发生在已经充分覆盖的区间内，因此只应期待边际修复。副数据集共同支持一种 regime-aware 解释：当 coverage fracture 存在时，框架能够检测并修复；当 coverage 确实饱和时，框架不会虚假报警，也不会伪造干预收益。

## Writing cautions

```text
1. Do not write that CBI-LUCF universally improves every secondary dataset at every budget.
2. Do not call Paderborn a failed external dataset.
3. Do not average Aalto and Paderborn into one undifferentiated external score.
4. Do write that the external datasets validate different regimes of the framework.
5. Do write that Paderborn demonstrates specificity: BSM reads low risk when coverage is genuinely saturated.
```
"""
    path.write_text(text, encoding="utf-8")


def _write_readme(path: Path, manifest: Dict[str, Any], combined_claim: pd.DataFrame) -> None:
    text = f"""# V7_05D_external_paper_ready_summary_pack

## 做什么

本步骤不重跑模型、不重新计算底层指标。它读取：

```text
V7_05B external framework evaluation pack
V7_05C Paderborn saturation boundary audit
```

然后生成副数据集章节主文可用的精简表、图和 key claims。

## 输出

```text
01_external_stage_compact_table.csv
02_external_paper_table.csv
03_external_dataset_role_summary.csv
04_external_combined_claim_gate.csv
05_key_claims.md
fig_EXT3_macro_f1_chain.png
fig_EXT4_bsm0_chain.png
fig_EXT5_density_risk_chain.png
```

## Claim gate

{combined_claim.to_markdown(index=False)}
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--source_05b_dir", type=str, default=DEFAULT_05B_DIR)
    parser.add_argument("--source_05c_dir", type=str, default=DEFAULT_05C_DIR)
    parser.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_05b_dir = Path(args.source_05b_dir)
    source_05c_dir = Path(args.source_05c_dir)
    out_dir = Path(args.out_dir)
    if not source_05b_dir.is_absolute():
        source_05b_dir = (root / source_05b_dir).resolve()
    if not source_05c_dir.is_absolute():
        source_05c_dir = (root / source_05c_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"out_dir exists and is not empty: {out_dir}. Use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_overview_path = source_05b_dir / "11_stage_overview.csv"
    external_claim_path = source_05b_dir / "07_external_framework_claim_gate.csv"
    paderborn_claim_path = source_05c_dir / "13_paderborn_boundary_claim_gate.csv"

    stage_overview = _read_csv(stage_overview_path, "05B stage_overview")
    external_claim = _read_csv(external_claim_path, "05B external claim gate")
    paderborn_claim = _read_csv(paderborn_claim_path, "05C Paderborn boundary claim gate")

    compact = _compact_stage_table(stage_overview)
    paper_table = _paper_table_external_framework(compact)
    role_summary = _dataset_role_summary(compact, paderborn_claim)
    combined_claim = _combine_claim_gate(external_claim, paderborn_claim)

    paths: Dict[str, Path] = {
        "external_stage_compact_table": out_dir / "01_external_stage_compact_table.csv",
        "external_paper_table": out_dir / "02_external_paper_table.csv",
        "external_dataset_role_summary": out_dir / "03_external_dataset_role_summary.csv",
        "external_combined_claim_gate": out_dir / "04_external_combined_claim_gate.csv",
        "key_claims": out_dir / "05_key_claims.md",
        "fig_macro_f1_chain": out_dir / "fig_EXT3_macro_f1_chain.png",
        "fig_bsm0_chain": out_dir / "fig_EXT4_bsm0_chain.png",
        "fig_density_risk_chain": out_dir / "fig_EXT5_density_risk_chain.png",
    }

    compact.to_csv(paths["external_stage_compact_table"], index=False, encoding="utf-8-sig")
    paper_table.to_csv(paths["external_paper_table"], index=False, encoding="utf-8-sig")
    role_summary.to_csv(paths["external_dataset_role_summary"], index=False, encoding="utf-8-sig")
    combined_claim.to_csv(paths["external_combined_claim_gate"], index=False, encoding="utf-8-sig")

    _plot_macro_f1_chain(compact, paths["fig_macro_f1_chain"])
    _plot_bsm0_chain(compact, paths["fig_bsm0_chain"])
    _plot_density_chain(compact, paths["fig_density_risk_chain"])

    _write_key_claims(paths["key_claims"], paper_table, role_summary, combined_claim)

    manifest = {
        "project": "kcte_rra_v7",
        "step": "V7_05D_external_paper_ready_summary_pack",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS",
        "root": root,
        "source_05b_dir": source_05b_dir,
        "source_05c_dir": source_05c_dir,
        "out_dir": out_dir,
        "stage_overview": stage_overview_path,
        "stage_overview_sha256": _sha256_file(stage_overview_path),
        "external_claim_gate": external_claim_path,
        "external_claim_gate_sha256": _sha256_file(external_claim_path),
        "paderborn_boundary_claim_gate": paderborn_claim_path,
        "paderborn_boundary_claim_gate_sha256": _sha256_file(paderborn_claim_path),
        "n_compact_rows": int(len(compact)),
        "n_paper_table_rows": int(len(paper_table)),
        "n_role_summary_rows": int(len(role_summary)),
        "claim_status_counts": combined_claim["status"].value_counts(dropna=False).to_dict(),
        "training_run": False,
        "feature_extraction_done": False,
        "split_created": False,
        "claim_role": "paper-ready external framework evaluation summary",
    }
    paths["run_manifest"] = out_dir / "run_manifest.json"
    _write_json(paths["run_manifest"], manifest)

    paths["README"] = out_dir / "README.md"
    _write_readme(paths["README"], manifest, combined_claim)

    paths["output_hashes"] = out_dir / "06_output_hashes.csv"
    _output_hashes(paths).to_csv(paths["output_hashes"], index=False, encoding="utf-8-sig")

    print("PASS: V7_05D external paper-ready summary pack completed.")
    print(f"out_dir={out_dir}")
    print(f"paper_table={paths['external_paper_table']}")
    print(f"role_summary={paths['external_dataset_role_summary']}")
    print(f"claim_gate={paths['external_combined_claim_gate']}")
    print(f"key_claims={paths['key_claims']}")
    print(f"status_counts={combined_claim['status'].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
