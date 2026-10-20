"""One-time allowlist exporter. Reads source; writes only this candidate root.

This is packaging infrastructure, not a replacement experiment implementation.
The candidate must not already contain any allowlisted destination file.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CANDIDATE = Path(__file__).resolve().parents[2]
MAX_LIGHT_BYTES = 2 * 1024 * 1024
TEXT_EXTENSIONS = {'.csv', '.json', '.md', '.txt', '.yaml', '.yml', '.toml'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    args = ap.parse_args()
    source = args.source.resolve(strict=True)
    if source == CANDIDATE or source in CANDIDATE.parents or CANDIDATE in source.parents:
        raise SystemExit('Source and candidate must be independent sibling directory trees.')
    chosen = {}
    omitted = []

    def add(path, role):
        path = Path(path)
        original = (source / path).resolve(strict=True)
        if source not in original.parents or original.is_symlink():
            raise ValueError(f'Invalid source path: {path}')
        if not original.is_file():
            raise ValueError(f'Not a file: {path}')
        chosen[path.as_posix()] = role

    def python_dir(relative, role, exclude=()):
        for p in sorted((source / relative).rglob('*.py')):
            if '__pycache__' not in p.parts and p.name not in exclude:
                add(p.relative_to(source), role)

    # Preserve formal V7 implementations and shared APIs, including executed patches.
    for folder in ['common', 'external', 'external_support', 'mcc5']:
        python_dir('src/kcte_rra_v7/' + folder, 'v7_formal_or_support_source', exclude=(
            'v7_06F_deep_R20_downstream_runner.py',
            'v7_06F_deep_R20_downstream_runner_v2.py',
            'v7_06F_deep_R20_downstream_runner_v3.py',
        ))
    add('src/kcte_rra_v7/__init__.py', 'package_marker')

    # Select data-preparation programs by their actual role, never version suffix.
    v5 = {
        '00_data_contract': [
            'v5_00B_build_mcc5_raw_manifest.py', 'v5_00C_build_mcc5_metadata.py',
            'v5_00D_build_mcc5_splits.py', 'v5_00E_build_mcc5_window_index.py',
            'v5_00F_trainval_only_sensor_selection.py',
            'v5_00L_main_sensor_contract_and_branch_cleanup.py',
            'v5_00M_main_gearbox_xyz_f75_feature_sets.py',
        ],
        '06_deep_support': ['v5_06A_deep_support_contract_audit.py', 'v5_06B_deep_raw_window_tensor_bank.py'],
        '08_external_replication': [
            'v5_08A0_aalto_restart_raw_inventory.py', 'v5_08A1_aalto_detail_label_parser_audit.py',
            'v5_08A3R_aalto_trainval_only_sensor_reselection.py',
            'v5_08A4R_aalto_formal_sensor_contract_lock.py', 'v5_08A5R_aalto_formal_window_contract_lock.py',
            'v5_08B_aalto_formal_metadata_split_window_index.py',
            'v5_08C_aalto_v5_00M_derived_feature_sets.py',
            'v5_08D_aalto_main_external_feature_contract_lock.py', 'v5_08E_aalto_protocol_input_audit.py',
        ],
        '09_paderborn_replication': [
            'v5_09A_paderborn_contract_audit.py', 'v5_09B_paderborn_label_condition_contract_lock.py',
            'v5_09C_paderborn_signal_contract_audit.py', 'v5_09C2_paderborn_signal_contract_audit_normalized.py',
            'v5_09D_paderborn_signal_window_contract_lock.py', 'v5_09D2_paderborn_bad_record_exception_lock.py',
            'v5_09E_paderborn_c63_native_time_wpt_feature_extraction.py',
            'v5_09F_paderborn_feature_contract_audit.py', 'v5_09G_paderborn_fixed_split_contract.py',
            'v5_09H_paderborn_protocol_input_audit_and_budget_scout.py',
        ],
    }
    for folder, names in v5.items():
        for name in names:
            add(f'src/kcte_rra_v5/{folder}/{name}', 'v5_data_preparation_or_contract_lineage')
        marker = source / f'src/kcte_rra_v5/{folder}/__init__.py'
        if marker.exists():
            add(marker.relative_to(source), 'package_marker')
    for name in ['src/kcte_rra_v5/__init__.py', 'src/kcte_rra_v5/common/__init__.py']:
        if (source / name).exists():
            add(name, 'package_marker')

    # Exact file-level metadata and immutable split contracts; no signal/window arrays.
    metadata = [
        'MCC5/00_raw/raw_manifest.csv', 'MCC5/00_raw/run_manifest.json',
        'MCC5/01_metadata/metadata.csv', 'MCC5/01_metadata/run_manifest.json',
        'MCC5/02_splits/fixed_split_assignments.csv', 'MCC5/02_splits/run_manifest.json',
        'MCC5/03_windows/run_manifest.json', 'MCC5/03_windows/window_file_audit.csv',
        'MCC5/07_deep_tensors/V5_06B_deep_raw_window_tensor_bank/label_map.json',
        'Aalto/00_raw_manifest/raw_manifest.csv', 'Aalto/01_metadata/metadata.csv',
        'Aalto/02_splits/fixed_split_assignments.csv',
        'Paderborn/01_metadata/paderborn_metadata_contract.csv',
        'Paderborn/01_metadata/paderborn_metadata_contract_filtered_signal_ok.csv',
        'Paderborn/02_splits/paderborn_fixed_split_assignments.csv',
    ]
    for path in metadata:
        add('data/kcte_rra_v5/' + path, 'fixed_split_or_file_metadata')
    for dataset in ['MCC5', 'Aalto', 'Paderborn']:
        for folder in ['04_features', '05_feature_sets', '06_locks']:
            directory = source / 'data/kcte_rra_v5' / dataset / folder
            for p in sorted(directory.rglob('*.json')):
                if p.stat().st_size <= MAX_LIGHT_BYTES:
                    add(p.relative_to(source), 'feature_names_or_historical_contract')
    # V6 metadata promotion is a documented historical bridge, not a selector replacement.
    for p in sorted((source / 'data/kcte_rra_v6/MCC5/01d_metadata_contract').glob('*.csv')):
        add(p.relative_to(source), 'v6_metadata_bridge')
    for filename in ['v6_mcc5_metadata_contract_smoke.py', 'v6_mcc5_metadata_contract_promote.py']:
        add('scripts/kcte_rra_v6/01_data_contract/' + filename, 'v6_metadata_bridge_source')
    for relative in ['src/kcte_rra_v6/__init__.py', 'src/kcte_rra_v6/common/__init__.py',
                     'src/kcte_rra_v6/common/v5_common_signal_feature_contract.py']:
        add(relative, 'v6_metadata_bridge_import_dependency')

    # Whitelist output STEPS, then admit only lightweight text files at bounded depth.
    output_steps = []
    modules = {
        '01_protocol_ladder': ['V7_01A_protocol_ladder_input_audit', 'V7_01B_protocol_ladder_r1_r2_countercheck',
            'V7_01C_protocol_ladder_r3_r4_smallfile_random_vs_cbi', 'V7_01D_protocol_ladder_writing_lock_pack'],
        '02_bsm_coverage_risk': ['V7_02A_mcc5_bsm_error_association_from_03B', 'V7_02B_mcc5_bsm_negative_controls_from_03B',
            'V7_02C_mcc5_bsm_orthogonal_interaction_from_02A', 'V7_02D_mcc5_bsm_evidence_pack', 'V7_02E_bsm_measurement_writing_lock_pack'],
        '03_coverage_aware_cbi': ['V7_03A_mcc5_cbi_lucf_3clf_3budget',
            'V7_03B_mcc5_samebudget_selector_3clf_3budget', 'V7_03B_mcc5_samebudget_selector_3clf_3budget_parallel',
            'V7_03C_mcc5_coverage_aware_cbi_evidence_pack', 'V7_03D_mcc5_partial_condition_baseline_patch',
            'V7_03E_coverage_aware_cbi_writing_lock_pack'],
        '04_failure_anatomy_cdm': ['V7_04A_mcc5_failure_anatomy_file_state_bank',
            'V7_04B_mcc5_error_concentration_negative_controls', 'V7_04C_mcc5_multirun_probability_anatomy',
            'V7_04D_mcc5_dynamic_file_class_anatomy', 'V7_04D1_mcc5_right_support_residual_audit',
            'V7_04D2_mcc5_thin_support_refinement_audit', 'V7_04E_mcc5_limited_feature_residual_thickness_boundary_audit',
            'V7_04F_failure_anatomy_cdm_evidence_pack', 'V7_04G_failure_anatomy_cdm_writing_lock_pack'],
        '06_robustness_external_support': [
            'V7_06A_mcc5_rawsignal_cnn_stress_test_full_F40_R20_20260520_220934',
            'V7_06B_R20_mcc5_deep_bsm_anatomy_pack', 'V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit',
            'V7_06D_R20_mcc5_deep_writing_lock_pack', 'V7_06E_R20_mcc5_deep_handoff_pack',
            'V7_06F_deep_R20_full_then_downstream_v4', 'V7_06G_deep_R20_consistency_audit',
            'V7_06I_deep_R20_writer_full_data_pack_v2',
            'V7_06J_mcc5_thin_support_utilization_audit_R20_FULL',
            'V7_06J_mcc5_thin_support_utilization_audit_R20_AUDIT',
        ],
    }
    for module, steps in modules.items():
        output_steps.extend('outputs/kcte_rra_v7/MCC5/' + module + '/main/results/' + s for s in steps)
    for step in ['V7_05A_external_crossplatform_cbi_2budget_3clf', 'V7_05B_external_framework_evaluation_pack',
                 'V7_05D_external_paper_ready_summary_pack', 'V7_05E_external_support_writing_lock_pack']:
        output_steps.append('outputs/kcte_rra_v7/external_support/main/results/' + step)
    for step in ['V7_05A_external_dataset_contract_audit', 'V7_05C_paderborn_saturation_boundary_audit']:
        output_steps.append('outputs/kcte_rra_v7/external_support/main/audit/' + step)
    for dataset, module, prefixes in [
        ('MCC5', '00_data_contract', ('V5_00B_', 'V5_00C_', 'V5_00D_', 'V5_00E_', 'V5_00F_trainval_', 'V5_00L_', 'V5_00M_')),
        ('MCC5', '06_deep_support', ('V5_06A_', 'V5_06B_')),
        ('Aalto', '08_external_replication', ('V5_08A0_', 'V5_08A1_', 'V5_08A3R_', 'V5_08A4R_', 'V5_08A5R_', 'V5_08B_', 'V5_08C_', 'V5_08D_', 'V5_08E_')),
        ('Paderborn', '09_paderborn_replication', ('V5_09A_', 'V5_09B_', 'V5_09C_', 'V5_09C2_', 'V5_09D_', 'V5_09D2_', 'V5_09E_', 'V5_09F_', 'V5_09G_', 'V5_09H_')),
    ]:
        for lane in ['results', 'tables']:
            parent = source / f'outputs/kcte_rra_v5/{dataset}/{module}/main/{lane}'
            if parent.exists():
                output_steps.extend(p.relative_to(source).as_posix() for p in sorted(parent.iterdir())
                                    if p.is_dir() and p.name.startswith(prefixes))
    blocked_parts = {'evidence_files', 'run_shards', 'models', 'features', 'feature_sets', 'feature_names',
                     'checkpoints', '_temp_raw_parts', 'logs'}
    blocked_names = ('window_prediction_bank', 'window_predictions', 'tensor_bank_index',
                     'file_embeddings', 'checkpoint', 'model_weights')
    for relative in output_steps:
        step = source / relative
        if not step.is_dir():
            raise FileNotFoundError(step)
        candidates = [p for p in step.iterdir() if p.is_file()]
        for child in step.iterdir():
            if child.is_dir() and child.name in {'Aalto', 'Paderborn', 'filelevel_eval'}:
                candidates.extend(p for p in child.iterdir() if p.is_file())
                if child.name in {'Aalto', 'Paderborn'} and (child / 'filelevel_eval').is_dir():
                    candidates.extend(p for p in (child / 'filelevel_eval').iterdir() if p.is_file())
        for p in sorted(candidates):
            rel = p.relative_to(source)
            reason = ''
            if p.suffix.lower() not in TEXT_EXTENSIONS:
                reason = 'not_lightweight_text'
            elif any(token in p.name.lower() for token in blocked_names):
                reason = 'excluded_prediction_bank_or_embedding'
            elif p.stat().st_size > MAX_LIGHT_BYTES:
                reason = 'over_2_MiB_light_result_limit'
            if reason:
                omitted.append({'source_relative': rel.as_posix(), 'size_bytes': p.stat().st_size, 'reason': reason})
            else:
                add(rel, 'historical_light_result_or_run_manifest')
    # Preserve the successful orchestration command evidence, not large training logs.
    logbase = 'outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06F_deep_R20_full_then_downstream_v4/logs'
    for name in ['06A_help.log', '06B.log', '06C.log', '06D.log', '06E.log']:
        add(logbase + '/' + name, 'successful_r20_orchestration_log')

    # Snapshot all source code identities (including excluded historical Python).
    guard = {}
    for base in ['src', 'scripts', 'experiments']:
        for p in (source / base).rglob('*.py'):
            if '__pycache__' not in p.parts:
                guard[p.relative_to(source).as_posix()] = digest(p)
    for p in source.glob('*.py'):
        guard[p.name] = digest(p)
    for rel in chosen:
        guard.setdefault(rel, digest(source / rel))
    save_csv(CANDIDATE / 'provenance/copy_whitelist.csv',
             [{'source_relative': k, 'candidate_relative': k, 'role': v} for k, v in sorted(chosen.items())],
             ['source_relative', 'candidate_relative', 'role'])
    save_json(CANDIDATE / 'provenance/selection_policy.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'max_light_result_bytes': MAX_LIGHT_BYTES,
        'output_step_whitelist': output_steps, 'blocked_nested_directories': sorted(blocked_parts),
        'excluded_entire_roots': ['.venv', 'MCC5-THU gearbox fault diagnosis datasets',
            'Aalto Gear Failure Dataset 3012Hz', 'Paderborn', 'experiments', 'outputs/kcte_rra_v7/99_paper_feasibility_handoff'],
        'baseline': 'Existing V7 outputs; Aalto acc3,acc4,acc1; unresolved issues stay open',
        'source_bytes_changed': False, 'no_algorithm_rewrite': True,
    })
    # Validate every destination BEFORE the first source copy.
    for rel in chosen:
        dst = CANDIDATE / rel
        if dst.exists():
            raise FileExistsError(f'Refusing overwrite: {dst}')
    mappings = []
    for rel, role in sorted(chosen.items()):
        src, dst = source / rel, CANDIDATE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        actual = digest(dst)
        if actual != guard[rel]:
            raise RuntimeError(f'Copy mismatch: {rel}')
        mappings.append({'source_relative': rel, 'candidate_relative': rel, 'role': role,
                         'size_bytes': src.stat().st_size, 'source_sha256': guard[rel],
                         'candidate_sha256': actual, 'byte_identical': True})
    save_csv(CANDIDATE / 'provenance/source_mapping_sha256.csv', mappings,
             ['source_relative', 'candidate_relative', 'role', 'size_bytes', 'source_sha256', 'candidate_sha256', 'byte_identical'])
    save_csv(CANDIDATE / 'provenance/omitted_light_result_candidates.csv', omitted,
             ['source_relative', 'size_bytes', 'reason'])
    after = [{'source_relative': rel, 'before_sha256': before, 'after_sha256': digest(source / rel)}
             for rel, before in sorted(guard.items())]
    for row in after:
        row['unchanged'] = row['before_sha256'] == row['after_sha256']
    save_csv(CANDIDATE / 'provenance/original_integrity.csv', after,
             ['source_relative', 'before_sha256', 'after_sha256', 'unchanged'])
    if not all(row['unchanged'] for row in after):
        raise RuntimeError('An original source identity changed during export.')
    packages = ['numpy', 'pandas', 'scipy', 'PyWavelets', 'scikit-learn', 'lightgbm',
                'matplotlib', 'joblib', 'torch']
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    save_json(CANDIDATE / 'provenance/environment_observed.json', {
        'scope': 'Environment inspected at candidate export; NOT proof of exact historical training environment',
        'python': sys.version, 'platform': platform.platform(), 'packages': versions,
    })
    save_json(CANDIDATE / 'internal/export_local_context.json', {
        'source_root': str(source), 'candidate_root': str(CANDIDATE),
        'note': 'Machine-local provenance only; do not reuse old absolute paths as execution roots.',
    })
    save_json(CANDIDATE / 'provenance/export_summary.json', {
        'copied_files': len(mappings), 'copied_bytes': sum(x['size_bytes'] for x in mappings),
        'roles': dict(Counter(chosen.values())), 'original_files_hash_checked': len(after),
        'all_original_checked_files_unchanged': True, 'all_copies_byte_identical': True,
        'training_executed': False, 'feature_generation_executed': False,
        'git_push_executed': False, 'historical_artifact_paths_rewritten': False,
    })
    print(json.dumps(json.loads((CANDIDATE / 'provenance/export_summary.json').read_text()), indent=2))


if __name__ == '__main__':
    main()
