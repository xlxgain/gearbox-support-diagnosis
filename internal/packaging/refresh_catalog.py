"""Create phase-one catalogs from copied manifests; no original project access."""
from __future__ import annotations
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8-sig'))


def write(relative, value):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    (ROOT / 'reports').mkdir(exist_ok=True)
    coverage = 'outputs/kcte_rra_v7/MCC5/03_coverage_aware_cbi/main/results/V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel'
    ext = 'outputs/kcte_rra_v7/external_support/main/results/V7_05A_external_crossplatform_cbi_2budget_3clf'
    deep = 'outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934'
    a, m, p = load(ext + '/Aalto/12_U_select_manifest.json'), load(coverage + '/run_manifest.json'), load(ext + '/Paderborn/12_U_select_manifest.json')
    features = {
        'MCC5': ('data/kcte_rra_v5/MCC5/05_feature_sets/main_gearbox_xyz/C63_no_constant_time.csv', m['feature_csv_sha256'], coverage + '/run_manifest.json'),
        'Aalto': ('data/kcte_rra_v5/Aalto/05_feature_sets/main_acc_top3_v5_00M/C63_no_constant_time.csv', a['feature_csv_sha256'], ext + '/Aalto/12_U_select_manifest.json'),
        'Paderborn': ('data/kcte_rra_v5/Paderborn/04_features/paderborn_C63_native_time_wpt_w8192_s8192.csv', p['feature_csv_sha256'], ext + '/Paderborn/12_U_select_manifest.json'),
    }
    inputs = [{'id': k + '_C63', 'candidate_expected_path': v[0], 'historical_sha256': v[1],
               'hash_source': v[2], 'copied': False, 'reason': 'Large feature CSV intentionally external',
               'required_for': 'Classical training; never needed just to inspect existing summaries'} for k, v in features.items()]
    for name in ['X_raw_windows_float32.npy', 'tensor_bank_index.csv', 'y_label_id_int64.npy']:
        inputs.append({'id': 'MCC5_tensor_' + name, 'candidate_expected_path': 'data/kcte_rra_v5/MCC5/07_deep_tensors/V5_06B_deep_raw_window_tensor_bank/' + name,
                       'historical_sha256': None, 'hash_source': 'R20 15_run_manifest records paths; not asserting an unrecorded full-file hash',
                       'copied': False, 'reason': 'External tensor bank/index; no new tensor generation in phase one',
                       'required_for': 'R20 deep training (y_label_id file belongs to upstream bank; R20 may derive labels from index)'})
    for dataset, path in [
        ('MCC5', 'data/kcte_rra_v5/MCC5/03_windows/window_index.csv'),
        ('Aalto', 'data/kcte_rra_v5/Aalto/03_window_index/window_index.csv'),
        ('Paderborn', 'data/kcte_rra_v5/Paderborn/03_windows/paderborn_window_index_paderborn_hf3_C63_native_w8192_s8192_SIGNAL_OK.csv'),
    ]:
        inputs.append({'id': dataset + '_window_index', 'candidate_expected_path': path, 'historical_sha256': None,
                       'copied': False, 'reason': 'Window-level index intentionally external; file-level fixed splits retained',
                       'required_for': 'Upstream feature/tensor generation; rebuild and relocate paths only after validation'})
    write('configs/external_inputs.json', {'schema_version': 1, 'inputs': inputs,
          'warning': 'Historical hashes are evidence for optional future input attachment, not proof that these inputs were revalidated here.'})
    entries = [
        {'id': 'mcc5_03B', 'script': 'src/kcte_rra_v7/mcc5/03_coverage_aware_cbi/v7_03B_mcc5_samebudget_selector_3clf_3budget_parallel.py',
         'role': 'Primary same-budget classical experiment', 'manifest': coverage + '/run_manifest.json',
         'parameters': {k: m[k] for k in ['fractions', 'selectors', 'classifiers', 'repeats', 'seed_base', 'parallel_jobs', 'inner_n_jobs', 'backend']},
         'state': 'source/imports present; external MCC5 C63 missing; training not verified'},
        {'id': 'external_05A', 'script': 'src/kcte_rra_v7/external/v7_05A_external_crossplatform_cbi_2budget_3clf.py',
         'role': 'Aalto and Paderborn external support; Aalto old sensor baseline preserved', 'manifest': ext + '/run_manifest.json',
         'parameters': {k: load(ext + '/run_manifest.json')[k] for k in ['fractions', 'classifiers', 'selector_mode', 'repeats', 'seed_base', 'parallel_jobs', 'inner_n_jobs']},
         'state': 'source/imports present; external C63 inputs missing; Aalto issue paused'},
        {'id': 'mcc5_R20_FULL', 'script': 'src/kcte_rra_v7/mcc5/06_robustness_external_support/_r20_patched/v7_06F_R20_patched_v7_06A_mcc5_rawsignal_deep_stress.py',
         'role': 'Actually executed R20 FULL source, not unpatched 06A or SMOKE', 'manifest': deep + '/15_run_manifest.json',
         'parameters': {k: load(deep + '/15_run_manifest.json')[k] for k in ['mode', 'protocols', 'architectures', 'fraction', 'budget', 'repeats', 'epochs', 'patience', 'early_metric', 'max_windows_per_file']},
         'state': 'source/imports present; raw tensor bank and index missing; no training run'},
        {'id': 'mcc5_R20_orchestration', 'script': 'src/kcte_rra_v7/mcc5/06_robustness_external_support/v7_06F_deep_R20_full_then_downstream_v4.py',
         'role': 'Successful historical FULL then patched downstream chain',
         'manifest': 'outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06F_deep_R20_full_then_downstream_v4/V7_06F_deep_R20_full_then_downstream_v4_manifest.json',
         'state': 'historical command evidence only; do not execute phase one'},
        {'id': 'mcc5_04E', 'script': 'src/kcte_rra_v7/mcc5/04_failure_anatomy_cdm/v7_04E_mcc5_limited_feature_residual_thickness_boundary_audit.py',
         'role': 'Preserved residual/nearest-neighbor audit; pending standardization issue', 'state': 'quarantined by documentation; no correction claimed'},
        {'id': 'mcc5_06J', 'script': 'src/kcte_rra_v7/mcc5/06_robustness_external_support/v7_06J_mcc5_thin_support_utilization_audit_v3.py',
         'role': 'Independent utilization audit, not interchangeable with R20 original training', 'state': 'pending settings and FULL separability provenance; no training authorized'},
    ]
    write('configs/entrypoints.json', {'phase': 'candidate only; metadata catalog, NOT an executable launcher', 'entries': entries})
    write('configs/baseline_results.json', {'scope': 'Historical V7 results, copied without recalculation', 'tables': [
        {'id': 'mcc5_03B_summary', 'path': coverage + '/05_paper_metric_summary_with_bsm.csv'},
        {'id': 'aalto_05A_summary', 'path': ext + '/Aalto/07_paper_metric_summary_with_bsm.csv'},
        {'id': 'paderborn_05A_summary', 'path': ext + '/Paderborn/07_paper_metric_summary_with_bsm.csv'},
    ]})
    # Discover the MCC5 summary filename from existing lightweight artifacts, without inventing a filename.
    config = load('configs/baseline_results.json')
    matches = list((ROOT / coverage).glob('*paper_metric_summary_with_bsm.csv'))
    if len(matches) != 1:
        raise RuntimeError('Cannot uniquely identify formal MCC5 summary')
    config['tables'][0]['path'] = matches[0].relative_to(ROOT).as_posix()
    write('configs/baseline_results.json', config)
    with (ROOT / 'provenance/source_mapping_sha256.csv').open(encoding='utf-8') as stream:
        mappings = list(csv.DictReader(stream))
    with (ROOT / 'reports/result_catalog.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['candidate_relative', 'size_bytes', 'candidate_sha256', 'role']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(r for r in mappings if r['candidate_relative'].startswith('outputs/'))
    print(json.dumps({'entrypoints': len(entries), 'external_inputs': len(inputs), 'copied_output_files': sum(r['candidate_relative'].startswith('outputs/') for r in mappings)}, indent=2))


if __name__ == '__main__':
    main()
