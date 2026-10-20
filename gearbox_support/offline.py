"""Independent arithmetic checks of saved file-level results; never trains."""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from .paths import ROOT, sha256

CLASSIC = Path('outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel')
EXTERNAL = Path('outputs/kcte_rra_v7/external_support/main/results/V7_05A_external_crossplatform_cbi_2budget_3clf')
DEEP = Path('outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934')
ANATOMY = Path('outputs/kcte_rra_v7/MCC5/04_failure_anatomy_cdm/main/results/V7_04A_mcc5_failure_anatomy_file_state_bank')
METRICS = ['file_acc', 'file_macro_f1', 'file_balanced_acc', 'file_gmean']


def read(relative):
    return pd.read_csv(ROOT / relative)


def metrics_by_file(frame, keys, true, pred):
    rows = []
    labels = sorted(frame[true].astype(str).unique())
    for values, part in frame.groupby(keys, sort=True):
        yt, yp = part[true].astype(str), part[pred].astype(str)
        recalls = recall_score(yt, yp, labels=labels, average=None, zero_division=0)
        row = dict(zip(keys, values))
        row.update(file_acc=accuracy_score(yt, yp), file_macro_f1=f1_score(yt, yp, labels=labels, average='macro', zero_division=0),
                   file_balanced_acc=float(recalls.mean()),
                   file_min_recall=float(recalls.min()),
                   file_gmean=float(np.exp(np.log(recalls).mean())) if (recalls > 0).all() else 0.,
                   n_wrong_files=int((yt != yp).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def compare(actual, expected, keys, columns, name, tolerance=1e-11):
    if actual.duplicated(keys).any() or expected.duplicated(keys).any():
        raise ValueError(f'{name}: duplicate grouping keys')
    joined = actual.merge(expected, on=keys, how='outer', suffixes=('_new', '_old'), indicator=True, validate='one_to_one')
    matched = joined['_merge'].eq('both').all()
    max_error = 0.
    for col in columns:
        left, right = joined[col + '_new'].to_numpy(float), joined[col + '_old'].to_numpy(float)
        mask = np.isfinite(left) & np.isfinite(right)
        same_nan = np.array_equal(np.isnan(left), np.isnan(right))
        error = float(np.max(np.abs(left[mask]-right[mask]))) if mask.any() else 0.
        max_error = max(max_error, error)
        matched = bool(matched and same_nan and np.allclose(left, right, rtol=0, atol=tolerance, equal_nan=True))
    return {'check': name, 'status': 'PASS' if matched else 'FAIL', 'groups': len(joined),
            'columns': columns, 'max_absolute_error': max_error, 'tolerance': tolerance}


def summarize(frame, keys):
    grouped = frame.groupby(keys)[METRICS].agg(['mean', 'std']).reset_index()
    grouped.columns = [('_'.join(x).rstrip('_') if isinstance(x, tuple) else x) for x in grouped.columns]
    grouped['n_repeats'] = frame.groupby(keys).size().to_numpy()
    return grouped


def rebuild(out: Path):
    out = out.resolve()
    if ROOT not in out.parents or 'runs' not in out.relative_to(ROOT).parts:
        raise ValueError('Offline outputs must be under this candidate/runs directory')
    out.mkdir(parents=True, exist_ok=False)
    checks, sources = [], []
    for row in json.loads((ROOT / 'provenance/derived_evidence.json').read_text()):
        if sha256(ROOT / row['candidate_relative']) != row['candidate_sha256']:
            raise ValueError('Derived evidence hash mismatch')
    classic = read('results/evidence/mcc5_03B_file_predictions.csv.gz')
    keys = ['selector', 'classifier', 'fraction', 'budget', 'repeat_id', 'seed']
    if classic.duplicated(keys + ['file_key']).any():
        raise ValueError('Repeated file within run')
    recalculated = metrics_by_file(classic, keys, 'y_true_eval', 'y_pred_eval')
    checks.append(compare(recalculated, read(CLASSIC / '06_metric_by_run_with_bsm.csv'), keys, METRICS, 'MCC5 file predictions -> 720 run metrics'))
    recalculated.to_csv(out / 'mcc5_metrics_recomputed.csv', index=False)
    groupkeys = ['selector', 'classifier', 'fraction', 'budget']
    summary = summarize(recalculated, groupkeys)
    checks.append(compare(summary, read(CLASSIC / '07_paper_metric_summary_with_bsm.csv'), groupkeys,
                          [m + '_' + s for m in METRICS for s in ['mean', 'std']], 'MCC5 20-repeat means and sample SD'))
    summary.to_csv(out / 'mcc5_summary_recomputed.csv', index=False)
    for dataset in ['Aalto', 'Paderborn']:
        metrics = read(EXTERNAL / dataset / '06_metric_by_run_with_bsm.csv')
        aggregate = summarize(metrics, groupkeys)
        checks.append(compare(aggregate, read(EXTERNAL / dataset / '07_paper_metric_summary_with_bsm.csv'), groupkeys,
                              [m + '_' + s for m in METRICS for s in ['mean', 'std']], dataset + ' saved run metrics -> 20-repeat summary (not prediction re-evaluation)'))
        aggregate.to_csv(out / (dataset.lower() + '_summary_recomputed.csv'), index=False)
    deep = read(DEEP / '10_file_predictions_by_run.csv')
    deep_keys = ['architecture', 'protocol', 'repeat_id', 'seed', 'fraction', 'budget']
    deep_metrics = metrics_by_file(deep, deep_keys, 'true_label', 'pred_label')
    checks.append(compare(deep_metrics, read(DEEP / '08_filelevel_metrics_by_run.csv'), deep_keys, METRICS + ['file_min_recall'], 'R20 FULL file predictions -> 120 run metrics'))
    deep_summary = summarize(deep_metrics, ['architecture', 'protocol', 'fraction', 'budget'])
    deep_summary['file_min_recall_mean'] = deep_metrics.groupby(['architecture', 'protocol', 'fraction', 'budget']).file_min_recall.mean().to_numpy()
    # Original R20 summary only records SD for accuracy and macro-F1.
    cols = [m + '_mean' for m in METRICS] + ['file_acc_std', 'file_macro_f1_std', 'file_min_recall_mean']
    checks.append(compare(deep_summary, read(DEEP / '13_deep_bsm_reliability_summary.csv'), ['architecture', 'protocol', 'fraction', 'budget'], cols, 'R20 FULL means and recorded sample SD'))
    deep_metrics.to_csv(out / 'r20_metrics_recomputed.csv', index=False)
    deep_summary.to_csv(out / 'r20_summary_recomputed.csv', index=False)
    pairkeys = ['classifier', 'fraction', 'budget', 'repeat_id', 'seed', 'file_key']
    lu = classic[classic.selector.eq('label_uniform_random')]
    cbi = classic[classic.selector.eq('cbi_lucf_v1')]
    paired = lu.merge(cbi, on=pairkeys, suffixes=('_lu', '_cbi'), validate='one_to_one')
    if not paired.y_true_eval_lu.equals(paired.y_true_eval_cbi):
        raise ValueError('Paired ground truths differ')
    left = paired.y_true_eval_lu.eq(paired.y_pred_eval_lu)
    right = paired.y_true_eval_cbi.eq(paired.y_pred_eval_cbi)
    paired['state'] = np.select([~left & ~right, left & ~right, ~left & right, left & right],
                                ['persistent_wrong', 'regressed', 'rescued', 'stable_correct'], default='INVALID')
    counts = paired.groupby(['classifier', 'fraction', 'budget', 'state']).size().unstack(fill_value=0).reset_index()
    counts['n_pairs'] = counts[['persistent_wrong', 'regressed', 'rescued', 'stable_correct']].sum(axis=1)
    for state in ['persistent_wrong', 'regressed', 'rescued', 'stable_correct']:
        counts['n_' + state] = counts[state]
        counts['rate_' + state] = counts[state] / counts.n_pairs
    reference = read(ANATOMY / '08_transition_summary_primary.csv')
    reference = reference[reference.transition.eq('label_uniform_to_cbi')]
    checks.append(compare(counts, reference, ['classifier', 'fraction', 'budget'],
        ['n_pairs'] + ['n_' + s for s in ['persistent_wrong', 'regressed', 'rescued', 'stable_correct']], 'Paired error states: nine groups of 960 file-run observations'))
    counts.to_csv(out / 'paired_error_states_recomputed.csv', index=False)
    support = read('results/evidence/mcc5_paired_support.csv.gz')
    risk_error = max(np.max(np.abs(np.exp(-support.left_support)-support.left_density_risk)),
                     np.max(np.abs(np.exp(-support.right_support)-support.right_density_risk)))
    checks.append({'check': '8640 paired support observations -> exp(-support) density risk',
                   'status': 'PASS' if risk_error < 1e-12 else 'FAIL', 'max_absolute_error': float(risk_error)})
    # Join original file-level BSM metadata (not features) to check selected-reference counts.
    meta = read(DEEP / '04_file_meta_used.csv')
    selected = read(DEEP / '05_selected_files_by_protocol_seed.csv')
    bsm_rows = []
    val = meta[meta.effective_split.eq('val')]
    for (protocol, repeat_id, seed), files in selected.groupby(['protocol', 'repeat_id', 'seed']):
        ref = meta[meta.file_key.isin(files.file_key)]
        if not ref.effective_split.eq('train_pool').all() or len(ref) != 58:
            raise ValueError('Invalid deep training selection')
        concepts = ['label_8class', 'speed_condition', 'load_condition']
        frequency = ref.groupby(concepts).size()
        n = val.set_index(concepts).index.map(frequency).fillna(0).to_numpy(float)
        bsm_rows.append({'protocol': protocol, 'repeat_id': repeat_id, 'seed': seed,
                         'bsm0_rate': float((n==0).mean()), 'mean_support_count': float(n.mean()),
                         'density_bsm_alpha_1p0_mean': float(np.exp(-n).mean())})
    bsm = pd.DataFrame(bsm_rows)
    checks.append(compare(bsm, read(DEEP / '06_bsm_by_protocol_seed.csv'), ['protocol', 'repeat_id', 'seed'],
                          ['bsm0_rate', 'mean_support_count', 'density_bsm_alpha_1p0_mean'], 'R20 selected files + metadata -> BSM (60 selections)'))
    bsm.to_csv(out / 'r20_bsm_recomputed.csv', index=False)
    # Review plots: scientific PDFs, newly rendered; no claim of original paper layout.
    os.environ.setdefault('MPLCONFIGDIR', str(out / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, data, category in [('classical_macro_f1', summary, 'selector'), ('r20_macro_f1', deep_summary, 'protocol')]:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        if name.startswith('classical'):
            for selector, part in data.groupby(category):
                line = part.groupby('fraction').file_macro_f1_mean.mean()
                ax.plot(line.index*100, line.values, marker='o', label=selector)
            ax.set_xlabel('Training-file budget (%)')
        else:
            plot = data.pivot(index='architecture', columns='protocol', values='file_macro_f1_mean')
            plot.plot.bar(ax=ax, rot=0)
        ax.set_ylabel('File macro-F1'); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(out / (name + '.pdf')); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    counts.groupby('fraction')[['rate_persistent_wrong', 'rate_regressed', 'rate_rescued', 'rate_stable_correct']].mean().plot.bar(stacked=True, ax=ax, rot=0)
    ax.set_ylabel('Fraction of paired observations'); ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(out / 'paired_error_states.pdf'); plt.close(fig)
    for path in ['results/evidence/mcc5_03B_file_predictions.csv.gz', 'results/evidence/mcc5_paired_support.csv.gz',
                 (CLASSIC / '06_metric_by_run_with_bsm.csv').as_posix(), (DEEP / '08_filelevel_metrics_by_run.csv').as_posix()]:
        sources.append({'path': path, 'sha256': sha256(ROOT / path)})
    result = {'status': 'PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL', 'checks': checks,
              'sources': sources, 'training_executed': False,
              'limits': ['Aalto/Paderborn checks start from saved run metrics, not full file/window predictions.',
                         'New plots are review plots, not verified replicas of numbered paper figures.',
                         '04E/06J/Aalto sensor selection remain unresolved.']}
    (out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result
