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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PRIMARY_SELECTORS = ['random_budget', 'label_uniform_random', 'cbi_lucf_v1']
DIAG_METRICS_FILE = ['file_acc', 'file_macro_f1', 'file_balanced_acc', 'file_gmean']
DIAG_METRICS_WINDOW = ['window_acc', 'window_macro_f1', 'window_balanced_acc', 'window_gmean']
RISK_METRICS = ['bsm0_rate', 'lowcov_le1_rate', 'lowcov_le2_rate', 'density_risk_a1p0', 'support0_reachable_rate', 'label_count_range']
SUPPORT_METRICS = ['mean_support_count', 'support_ge3_rate']
LOWER_BETTER = set(RISK_METRICS + ['n_wrong_files'])
HIGHER_BETTER = set(DIAG_METRICS_FILE + DIAG_METRICS_WINDOW + SUPPORT_METRICS)


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ''
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(block_size), b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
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
    path.write_text(json.dumps(_safe_json(obj), ensure_ascii=False, indent=2), encoding='utf-8')


def _output_hashes(paths: Mapping[str, Path]) -> pd.DataFrame:
    rows = []
    for name, path in paths.items():
        rows.append({
            'name': name,
            'path': str(path),
            'exists': path.exists(),
            'size_bytes': int(path.stat().st_size) if path.exists() and path.is_file() else 0,
            'sha256': _sha256_file(path),
        })
    return pd.DataFrame(rows)


def _read_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Missing required {name}: {path}')
    return pd.read_csv(path)


def _find_dataset_dirs(source_dir: Path, datasets: Sequence[str]) -> List[Tuple[str, Path]]:
    out = []
    for d in datasets:
        p = source_dir / d
        if not p.exists():
            raise FileNotFoundError(f'Dataset result dir not found for {d}: {p}')
        out.append((d, p))
    return out


def _gmean_from_true_pred(y_true: pd.Series, y_pred: pd.Series) -> float:
    labels = sorted(pd.Series(y_true).astype(str).unique().tolist())
    rec = recall_score(pd.Series(y_true).astype(str), pd.Series(y_pred).astype(str), labels=labels, average=None, zero_division=0)
    if len(rec) == 0:
        return np.nan
    rec = np.clip(np.asarray(rec, dtype=float), 0.0, 1.0)
    return float(np.prod(rec) ** (1.0 / len(rec)))


def _compute_window_level_metrics(pred_bank: pd.DataFrame) -> pd.DataFrame:
    df = pred_bank.copy()
    if 'dataset' not in df.columns:
        df['dataset'] = 'UNKNOWN'
    required = ['dataset', 'selector', 'classifier', 'fraction', 'budget', 'repeat_id', 'seed', 'y_true', 'y_pred']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'prediction bank missing columns for window metrics: {missing}')
    rows = []
    group_cols = ['dataset', 'selector', 'classifier', 'fraction', 'budget', 'repeat_id', 'seed']
    for key, g in df.groupby(group_cols, dropna=False, sort=True):
        row = dict(zip(group_cols, key))
        y_true = g['y_true'].astype(str)
        y_pred = g['y_pred'].astype(str)
        labels = sorted(y_true.unique().tolist())
        row['n_windows'] = int(len(g))
        row['window_acc'] = float(accuracy_score(y_true, y_pred))
        row['window_macro_f1'] = float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0))
        row['window_balanced_acc'] = float(balanced_accuracy_score(y_true, y_pred))
        row['window_gmean'] = _gmean_from_true_pred(y_true, y_pred)
        row['n_wrong_windows'] = int((y_true != y_pred).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _mean_std(g: pd.DataFrame, col: str) -> Tuple[float, float]:
    vals = pd.to_numeric(g[col], errors='coerce').dropna()
    if len(vals) == 0:
        return np.nan, np.nan
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def _summarize_by_group(df: pd.DataFrame, group_cols: Sequence[str], value_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(group_cols), dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        if 'repeat_id' in g.columns:
            row['n_repeats'] = int(g['repeat_id'].nunique())
        else:
            row['n_rows'] = int(len(g))
        for c in value_cols:
            if c in g.columns:
                mean, std = _mean_std(g, c)
                row[f'{c}_mean'] = mean
                row[f'{c}_std'] = std
        rows.append(row)
    return pd.DataFrame(rows)


def _normalize_metric_by_run(metric: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = metric.copy()
    if 'dataset' not in out.columns:
        out['dataset'] = dataset
    aliases = {
        'file_macro_f1': ['macro_f1', 'file_f1_macro'],
        'file_balanced_acc': ['balanced_acc'],
        'file_gmean': ['gmean', 'gmean_recall'],
        'density_risk_a1p0': ['density_risk_alpha_1', 'density_risk_alpha_1p0', 'density_bsm_alpha_1p0_mean'],
        'mean_support_count': ['support_mean', 'same_concept_support_mean'],
    }
    for canonical, alts in aliases.items():
        if canonical not in out.columns:
            for a in alts:
                if a in out.columns:
                    out[canonical] = out[a]
                    break
    for c in ['fraction', 'budget', 'repeat_id', 'seed']:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce')
    if 'budget' in out.columns:
        out['budget'] = out['budget'].astype(int)
    if 'repeat_id' in out.columns:
        out['repeat_id'] = out['repeat_id'].astype(int)
    if 'seed' in out.columns:
        out['seed'] = out['seed'].astype(int)
    return out


def _paired_delta(df: pd.DataFrame, *, left_selector: str, right_selector: str, metric_cols: Sequence[str], prefix: str) -> pd.DataFrame:
    id_cols = ['dataset', 'classifier', 'fraction', 'budget', 'repeat_id', 'seed']
    available = [c for c in metric_cols if c in df.columns]
    left = df.loc[df['selector'].astype(str).eq(left_selector), id_cols + available].copy()
    right = df.loc[df['selector'].astype(str).eq(right_selector), id_cols + available].copy()
    left = left.rename(columns={c: f'left_{c}' for c in available})
    right = right.rename(columns={c: f'right_{c}' for c in available})
    merged = left.merge(right, on=id_cols, how='inner', validate='one_to_one')
    merged['left_selector'] = left_selector
    merged['right_selector'] = right_selector
    merged['comparison'] = prefix
    for c in available:
        lc, rc = f'left_{c}', f'right_{c}'
        merged[f'delta_raw_{c}'] = merged[rc] - merged[lc]
        if c in LOWER_BETTER:
            merged[f'improvement_{c}'] = merged[lc] - merged[rc]
            merged[f'improvement_direction_{c}'] = 'lower_is_better'
        else:
            merged[f'improvement_{c}'] = merged[rc] - merged[lc]
            merged[f'improvement_direction_{c}'] = 'higher_is_better'
    return merged


def _summarize_delta(delta: pd.DataFrame) -> pd.DataFrame:
    if delta.empty:
        return pd.DataFrame()
    metric_cols = sorted(set(c.replace('improvement_', '') for c in delta.columns if c.startswith('improvement_')))
    rows = []
    for key, g in delta.groupby(['dataset', 'comparison', 'left_selector', 'right_selector', 'classifier', 'fraction', 'budget'], dropna=False, sort=True):
        row = dict(zip(['dataset', 'comparison', 'left_selector', 'right_selector', 'classifier', 'fraction', 'budget'], key))
        row['n_pairs'] = int(len(g))
        row['n_repeats'] = int(g['repeat_id'].nunique()) if 'repeat_id' in g.columns else int(len(g))
        for c in metric_cols:
            col = f'improvement_{c}'
            vals = pd.to_numeric(g[col], errors='coerce').dropna()
            row[f'{col}_mean'] = float(vals.mean()) if len(vals) else np.nan
            row[f'{col}_std'] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f'{col}_positive_rate'] = float((vals > 0).mean()) if len(vals) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _stage_summary(window_summary: pd.DataFrame, file_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def append_stage(stage: str, selector: str, source: str, df: pd.DataFrame) -> None:
        sub = df.loc[df['selector'].astype(str).eq(selector)].copy()
        if sub.empty:
            return
        for key, g in sub.groupby(['dataset', 'classifier', 'fraction', 'budget'], dropna=False, sort=True):
            row = dict(zip(['dataset', 'classifier', 'fraction', 'budget'], key))
            row['stage'] = stage
            row['selector'] = selector
            row['source'] = source
            row['n_repeats'] = int(g['n_repeats'].iloc[0]) if 'n_repeats' in g.columns and len(g) else np.nan
            if source == 'window':
                for m in DIAG_METRICS_WINDOW:
                    c = f'{m}_mean'
                    if c in g.columns:
                        row[m] = float(g[c].iloc[0])
            else:
                for m in DIAG_METRICS_FILE + ['n_wrong_files'] + RISK_METRICS + SUPPORT_METRICS:
                    c = f'{m}_mean'
                    if c in g.columns:
                        row[m] = float(g[c].iloc[0])
            rows.append(row)

    for selector in PRIMARY_SELECTORS:
        append_stage('R1_window_level', selector, 'window', window_summary)
        append_stage('R2_file_level', selector, 'file', file_summary)
    append_stage('R3_small_sample_random', 'random_budget', 'file', file_summary)
    append_stage('R3_small_sample_label_uniform', 'label_uniform_random', 'file', file_summary)
    append_stage('R4_repaired_cbi_lucf', 'cbi_lucf_v1', 'file', file_summary)
    out = pd.DataFrame(rows)
    order = {'R1_window_level': 1, 'R2_file_level': 2, 'R3_small_sample_random': 3, 'R3_small_sample_label_uniform': 4, 'R4_repaired_cbi_lucf': 5}
    if not out.empty:
        out['stage_order'] = out['stage'].map(order).fillna(99)
        out = out.sort_values(['dataset', 'fraction', 'classifier', 'stage_order', 'selector']).drop(columns=['stage_order'])
    return out


def _dataset_budget_overview(stage_df: pd.DataFrame, delta_summary: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for key, g in stage_df.groupby(['dataset', 'fraction', 'budget', 'stage', 'selector', 'source'], dropna=False, sort=True):
        row = dict(zip(['dataset', 'fraction', 'budget', 'stage', 'selector', 'source'], key))
        row['n_classifier_rows'] = int(g['classifier'].nunique()) if 'classifier' in g.columns else int(len(g))
        for c in DIAG_METRICS_WINDOW + DIAG_METRICS_FILE + ['n_wrong_files'] + RISK_METRICS + SUPPORT_METRICS:
            if c in g.columns:
                row[f'{c}_mean_over_classifiers'] = float(pd.to_numeric(g[c], errors='coerce').mean())
        rows.append(row)
    overview = pd.DataFrame(rows)

    delta_rows = []
    if not delta_summary.empty:
        metric_cols = [c for c in delta_summary.columns if c.startswith('improvement_') and c.endswith('_mean')]
        for key, g in delta_summary.groupby(['dataset', 'comparison', 'fraction', 'budget'], dropna=False, sort=True):
            row = dict(zip(['dataset', 'comparison', 'fraction', 'budget'], key))
            row['n_classifier_rows'] = int(g['classifier'].nunique())
            for c in metric_cols:
                row[f'{c}_over_classifiers'] = float(pd.to_numeric(g[c], errors='coerce').mean())
            delta_rows.append(row)
    return overview, pd.DataFrame(delta_rows)


def _claim_gate(delta_overview: pd.DataFrame, stage_overview: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in sorted(stage_overview['dataset'].dropna().unique().tolist()):
        fractions = sorted(stage_overview.loc[stage_overview['dataset'].eq(dataset), 'fraction'].dropna().unique().tolist())
        for fraction in fractions:
            sub = delta_overview.loc[(delta_overview['dataset'].eq(dataset)) & (delta_overview['fraction'].eq(fraction))].copy()
            def metric_mean(comparison: str, metric: str) -> float:
                col = f'improvement_{metric}_mean_over_classifiers'
                gg = sub.loc[sub['comparison'].eq(comparison)]
                if gg.empty or col not in gg.columns:
                    return np.nan
                return float(pd.to_numeric(gg[col], errors='coerce').mean())
            lf1 = metric_mean('random_to_label_uniform', 'file_macro_f1')
            lg = metric_mean('random_to_label_uniform', 'file_gmean')
            lbsm = metric_mean('random_to_label_uniform', 'bsm0_rate')
            ldr = metric_mean('random_to_label_uniform', 'density_risk_a1p0')
            rows.append({
                'dataset': dataset,
                'fraction': float(fraction),
                'claim': 'R3 label-uniform correction over random small-sample',
                'status': 'PASS' if (pd.notna(lf1) and pd.notna(lg) and (lf1 > 0 or lg > 0)) else 'REVIEW',
                'evidence': f'Δmacro-F1={lf1:.4f}; ΔG-mean={lg:.4f}; BSM0 reduction={lbsm:.4f}; density-risk reduction={ldr:.4g}',
                'caveat': 'This stage is especially important for Aalto where health/class imbalance can dominate random small-sample behavior.',
            })
            cf1 = metric_mean('label_uniform_to_cbi', 'file_macro_f1')
            cg = metric_mean('label_uniform_to_cbi', 'file_gmean')
            cbsm = metric_mean('label_uniform_to_cbi', 'bsm0_rate')
            cdr = metric_mean('label_uniform_to_cbi', 'density_risk_a1p0')
            rows.append({
                'dataset': dataset,
                'fraction': float(fraction),
                'claim': 'R4 CBI repair over label-uniform small-sample',
                'status': 'PASS' if (pd.notna(cf1) and pd.notna(cg) and cf1 > 0 and cg > 0) else 'PARTIAL',
                'evidence': f'Δmacro-F1={cf1:.4f}; ΔG-mean={cg:.4f}; BSM0 reduction={cbsm:.4f}; density-risk reduction={cdr:.4g}',
                'caveat': 'External data are used for framework universality; 20% can be an over-compressed setting.',
            })
            rows.append({
                'dataset': dataset,
                'fraction': float(fraction),
                'claim': 'External framework stage is usable for manuscript',
                'status': 'PASS' if fraction >= 0.4 and pd.notna(cf1) and cf1 > 0 else 'DIRECTIONAL' if pd.notna(cf1) else 'REVIEW',
                'evidence': f'At budget={fraction:.1%}, repaired macro-F1 delta={cf1:.4f}; repaired G-mean delta={cg:.4f}',
                'caveat': 'Use 40% as the cleaner external universality anchor; report 20% as extreme compression if needed.',
            })
    return pd.DataFrame(rows)


def _plot_stage_metrics(stage_overview: pd.DataFrame, out_path: Path) -> None:
    df = stage_overview.loc[stage_overview['source'].eq('file')].copy()
    col = 'file_macro_f1_mean_over_classifiers'
    if col not in df.columns:
        return
    keep = ['R3_small_sample_random', 'R3_small_sample_label_uniform', 'R4_repaired_cbi_lucf']
    df = df.loc[df['stage'].isin(keep)].copy()
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    labels, vals = [], []
    for _, r in df.sort_values(['dataset', 'fraction', 'stage']).iterrows():
        labels.append(f"{r['dataset']}\n{int(float(r['fraction'])*100)}%\n{str(r['stage']).replace('R3_small_sample_', '').replace('R4_repaired_', '')}")
        vals.append(r[col])
    ax.bar(range(len(vals)), vals)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('File macro-F1')
    ax.set_title('External framework stages: small-sample to repaired')
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_delta(delta_overview: pd.DataFrame, out_path: Path) -> None:
    col = 'improvement_file_macro_f1_mean_over_classifiers'
    if col not in delta_overview.columns:
        return
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for (dataset, comparison), g in delta_overview.groupby(['dataset', 'comparison'], sort=True):
        gg = g.sort_values('fraction')
        ax.plot(gg['fraction'] * 100, gg[col], marker='o', label=f'{dataset} | {comparison}')
    ax.axhline(0, linewidth=1)
    ax.set_xlabel('Budget fraction (%)')
    ax.set_ylabel('Δ file macro-F1')
    ax.set_title('External framework deltas')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_key_claims(path: Path, claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_05B external framework evaluation pack

## What this pack corrects

V7_05A was an external CBI paired-intervention experiment. V7_05B reorganizes the same results into the framework-level evaluation requested for the secondary datasets:

```text
R1 window-level evaluation
R2 file-level evaluation
R3 small-sample scoring
R4 repaired scoring
```

The external datasets are not used to retune the framework. They are used to test whether the MCC5-locked evaluation logic transfers to other platforms.

## Claim gate

{claim_gate.to_markdown(index=False)}

## Interpretation rule

```text
random_budget -> label_uniform_random:
  tests whether ordinary label/class imbalance correction is necessary.

label_uniform_random -> cbi_lucf_v1:
  tests whether coverage-aware repair adds value beyond label balancing.

20%:
  treated as extreme small-file compression.

40%:
  treated as the cleaner external universality anchor.
```

## Manuscript guidance

Use the secondary datasets as a compact external validation chapter. Do not overload the main text with all classifiers and repeats. Put detailed tables in supplementary material; keep the main text focused on dataset-level stage patterns and the 40% repaired-score behavior.
"""
    path.write_text(text, encoding='utf-8')


def _write_readme(path: Path, manifest: Dict[str, Any], claim_gate: pd.DataFrame) -> None:
    text = f"""# V7_05B_external_framework_evaluation_pack

## 做什么

读取 V7_05A 外部实验结果，把外部数据集重新整理成完整框架评价：

```text
R1 窗口级评价
R2 文件级评价
R3 小样本评分：random_budget / label_uniform_random
R4 修复后评分：cbi_lucf_v1
```

## 输入

```text
source_05A_dir = {manifest.get('source_05a_dir')}
datasets = {manifest.get('datasets')}
```

## 输出

```text
01_window_level_score_by_selector.csv
02_file_level_score_by_selector.csv
03_framework_stage_score.csv
04_random_to_labeluniform_delta_summary.csv
05_labeluniform_to_cbi_repair_delta_summary.csv
06_framework_delta_overview.csv
07_external_framework_claim_gate.csv
08_key_claims.md
fig_EXT1_stage_macro_f1.png
fig_EXT2_framework_delta_macro_f1.png
```

## Claim gate

{claim_gate.to_markdown(index=False)}
"""
    path.write_text(text, encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='.')
    parser.add_argument('--source_05a_dir', type=str, default=r'outputs\kcte_rra_v7\external_support\main\results\V7_05A_external_crossplatform_cbi_2budget_3clf')
    parser.add_argument('--out_dir', type=str, default=r'outputs\kcte_rra_v7\external_support\main\results\V7_05B_external_framework_evaluation_pack')
    parser.add_argument('--datasets', type=str, nargs='+', default=['Aalto', 'Paderborn'])
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_05a_dir = Path(args.source_05a_dir)
    out_dir = Path(args.out_dir)
    if not source_05a_dir.is_absolute():
        source_05a_dir = (root / source_05a_dir).resolve()
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f'out_dir exists and is not empty: {out_dir}. Use --overwrite.')
    out_dir.mkdir(parents=True, exist_ok=True)

    window_run_parts, file_run_parts = [], []
    source_hashes = {}
    for dataset, ddir in _find_dataset_dirs(source_05a_dir, args.datasets):
        pred_path = ddir / '05_window_prediction_bank.csv'
        metric_path = ddir / '06_metric_by_run_with_bsm.csv'
        pred = _read_csv(pred_path, f'{dataset} window prediction bank')
        metric = _normalize_metric_by_run(_read_csv(metric_path, f'{dataset} metric_by_run_with_bsm'), dataset)
        window_run_parts.append(_compute_window_level_metrics(pred))
        file_run_parts.append(metric)
        source_hashes[f'{dataset}_window_prediction_bank'] = _sha256_file(pred_path)
        source_hashes[f'{dataset}_metric_by_run_with_bsm'] = _sha256_file(metric_path)

    window_run_all = pd.concat(window_run_parts, ignore_index=True, sort=False)
    file_run_all = pd.concat(file_run_parts, ignore_index=True, sort=False)

    window_summary = _summarize_by_group(window_run_all, ['dataset', 'selector', 'classifier', 'fraction', 'budget'], DIAG_METRICS_WINDOW + ['n_wrong_windows'])
    file_summary = _summarize_by_group(file_run_all, ['dataset', 'selector', 'classifier', 'fraction', 'budget'], DIAG_METRICS_FILE + ['n_wrong_files'] + RISK_METRICS + SUPPORT_METRICS)

    delta_metrics = DIAG_METRICS_FILE + ['n_wrong_files'] + RISK_METRICS + SUPPORT_METRICS
    random_to_label = _paired_delta(file_run_all, left_selector='random_budget', right_selector='label_uniform_random', metric_cols=delta_metrics, prefix='random_to_label_uniform')
    label_to_cbi = _paired_delta(file_run_all, left_selector='label_uniform_random', right_selector='cbi_lucf_v1', metric_cols=delta_metrics, prefix='label_uniform_to_cbi')
    random_to_label_summary = _summarize_delta(random_to_label)
    label_to_cbi_summary = _summarize_delta(label_to_cbi)
    delta_summary_all = pd.concat([random_to_label_summary, label_to_cbi_summary], ignore_index=True, sort=False)

    stage_score = _stage_summary(window_summary, file_summary)
    stage_overview, delta_overview = _dataset_budget_overview(stage_score, delta_summary_all)
    claim_gate = _claim_gate(delta_overview, stage_overview)

    paths: Dict[str, Path] = {
        'window_level_score_by_selector': out_dir / '01_window_level_score_by_selector.csv',
        'file_level_score_by_selector': out_dir / '02_file_level_score_by_selector.csv',
        'framework_stage_score': out_dir / '03_framework_stage_score.csv',
        'random_to_labeluniform_delta_summary': out_dir / '04_random_to_labeluniform_delta_summary.csv',
        'labeluniform_to_cbi_repair_delta_summary': out_dir / '05_labeluniform_to_cbi_repair_delta_summary.csv',
        'framework_delta_overview': out_dir / '06_framework_delta_overview.csv',
        'external_framework_claim_gate': out_dir / '07_external_framework_claim_gate.csv',
        'key_claims': out_dir / '08_key_claims.md',
        'window_metric_by_run': out_dir / '09_window_metric_by_run.csv',
        'file_metric_by_run_with_bsm': out_dir / '10_file_metric_by_run_with_bsm.csv',
        'stage_overview': out_dir / '11_stage_overview.csv',
        'fig_stage_macro_f1': out_dir / 'fig_EXT1_stage_macro_f1.png',
        'fig_delta_macro_f1': out_dir / 'fig_EXT2_framework_delta_macro_f1.png',
    }

    window_summary.to_csv(paths['window_level_score_by_selector'], index=False, encoding='utf-8-sig')
    file_summary.to_csv(paths['file_level_score_by_selector'], index=False, encoding='utf-8-sig')
    stage_score.to_csv(paths['framework_stage_score'], index=False, encoding='utf-8-sig')
    random_to_label_summary.to_csv(paths['random_to_labeluniform_delta_summary'], index=False, encoding='utf-8-sig')
    label_to_cbi_summary.to_csv(paths['labeluniform_to_cbi_repair_delta_summary'], index=False, encoding='utf-8-sig')
    delta_overview.to_csv(paths['framework_delta_overview'], index=False, encoding='utf-8-sig')
    claim_gate.to_csv(paths['external_framework_claim_gate'], index=False, encoding='utf-8-sig')
    window_run_all.to_csv(paths['window_metric_by_run'], index=False, encoding='utf-8-sig')
    file_run_all.to_csv(paths['file_metric_by_run_with_bsm'], index=False, encoding='utf-8-sig')
    stage_overview.to_csv(paths['stage_overview'], index=False, encoding='utf-8-sig')

    _plot_stage_metrics(stage_overview, paths['fig_stage_macro_f1'])
    _plot_delta(delta_overview, paths['fig_delta_macro_f1'])
    _write_key_claims(paths['key_claims'], claim_gate)

    manifest = {
        'project': 'kcte_rra_v7',
        'step': 'V7_05B_external_framework_evaluation_pack',
        'created_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'status': 'PASS',
        'root': root,
        'source_05a_dir': source_05a_dir,
        'out_dir': out_dir,
        'datasets': list(args.datasets),
        'source_hashes': source_hashes,
        'n_window_run_rows': int(len(window_run_all)),
        'n_file_run_rows': int(len(file_run_all)),
        'n_stage_rows': int(len(stage_score)),
        'n_delta_rows': int(len(delta_summary_all)),
        'claim_gate_status_counts': claim_gate['status'].value_counts(dropna=False).to_dict(),
        'role': 'external framework-level evaluation pack: window/file/small-sample/repaired scoring',
        'training_run': False,
        'feature_extraction_done': False,
        'split_created': False,
        'uses_test_for_selection': False,
        'uses_test_for_training': False,
    }
    paths['run_manifest'] = out_dir / 'run_manifest.json'
    _write_json(paths['run_manifest'], manifest)
    paths['README'] = out_dir / 'README.md'
    _write_readme(paths['README'], manifest, claim_gate)
    paths['output_hashes'] = out_dir / '12_output_hashes.csv'
    _output_hashes(paths).to_csv(paths['output_hashes'], index=False, encoding='utf-8-sig')

    print('PASS: V7_05B external framework evaluation pack completed.')
    print(f'out_dir={out_dir}')
    print(f'n_window_run_rows={len(window_run_all)}')
    print(f'n_file_run_rows={len(file_run_all)}')
    print(f'n_stage_rows={len(stage_score)}')
    print(f'claim_gate={paths["external_framework_claim_gate"]}')
    print(f'status_counts={claim_gate["status"].value_counts(dropna=False).to_dict()}')


if __name__ == '__main__':
    main()
