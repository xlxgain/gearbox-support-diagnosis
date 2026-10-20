"""Isolated legacy execution with logged, path-only AST adaptations.

Every statement/number outside filesystem string constants is retained. Original
candidate sources and historical outputs are never execution workspaces.
"""
from __future__ import annotations
import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from .paths import ROOT, configuration, external, new_run, portable, sha256, verified_feature

SCRIPTS = {
    'mcc5': 'src/kcte_rra_v7/mcc5/03_coverage_aware_cbi/v7_03B_mcc5_samebudget_selector_3clf_3budget_parallel.py',
    'external': 'src/kcte_rra_v7/external/v7_05A_external_crossplatform_cbi_2budget_3clf.py',
    'deep': 'src/kcte_rra_v7/mcc5/06_robustness_external_support/_r20_patched/v7_06F_R20_patched_v7_06A_mcc5_rawsignal_deep_stress.py',
}


class PathStrings(ast.NodeTransformer):
    def __init__(self, overrides=None):
        self.overrides, self.changes = overrides or {}, []

    def visit_Constant(self, node):
        value = node.value
        if isinstance(value, str) and '\n' not in value:
            norm = portable(value)
            if value.startswith(('data/', 'data\\', 'outputs/', 'outputs\\', 'src/', 'src\\', 'ledger/', 'ledger\\')):
                replacement = self.overrides.get(norm, norm)
                if replacement != value:
                    self.changes.append({'line': node.lineno, 'old': value, 'new': replacement})
                    return ast.copy_location(ast.Constant(replacement), node)
        return node


def stage_code(workspace, overrides=None):
    changes = []
    for folder in ['src', 'scripts']:
        for source in (ROOT / folder).rglob('*.py'):
            relative = source.relative_to(ROOT)
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            tree = ast.parse(source.read_text(encoding='utf-8-sig'))
            transform = PathStrings(overrides)
            tree = transform.visit(tree)
            ast.fix_missing_locations(tree)
            if transform.changes:
                target.write_text(ast.unparse(tree) + '\n', encoding='utf-8')
            else:
                shutil.copyfile(source, target)
            changes.append({'source_relative': relative.as_posix(), 'source_sha256': sha256(source),
                            'run_sha256': sha256(target), 'path_changes': transform.changes})
    return changes


def execute(entry, config_path, tag, mode='smoke', dataset='Aalto', execute=False, verify=False, smoke_selectors=None):
    config = configuration(config_path)
    if entry not in SCRIPTS:
        raise ValueError(entry)
    if dataset not in {'Aalto', 'Paderborn'}:
        raise ValueError(dataset)
    if mode not in {'smoke', 'full'}:
        raise ValueError('Only declared smoke/full modes are supported')
    if smoke_selectors and (entry != 'mcc5' or mode != 'smoke' or not set(smoke_selectors) <=
                            {'random_budget', 'label_uniform_random', 'condition_balanced_random', 'cbi_lucf_v1'}):
        raise ValueError('Selector override is restricted to explicit MCC5 smoke settings')
    needed = ['MCC5'] if entry == 'mcc5' else [dataset] if entry == 'external' else []
    inputs, overrides = [], {}
    for name in needed:
        path = external(config['external_feature_csv'][name], config)
        if verify or execute:
            path, detail = verified_feature(name, config)
        else:
            detail = {'dataset': name, 'hash_verified': False}
        detail['path'] = str(path)
        inputs.append(detail)
        contracts = json.loads((ROOT / 'configs/external_inputs.json').read_text())
        relative = next(r['candidate_expected_path'] for r in contracts['inputs'] if r['id'] == name + '_C63')
        overrides[relative] = str(path)
    bank = None
    if entry == 'deep':
        bank = external(config['external_mcc5_tensor_bank'], config)
        for name in ['X_raw_windows_float32.npy', 'tensor_bank_index.csv']:
            path = bank / name
            if not path.is_file():
                raise FileNotFoundError(path)
            inputs.append({'name': name, 'path': str(path), 'sha256': sha256(path) if verify or execute else None,
                           'baseline_hash_available': False})
    plan = {'entry': entry, 'mode': mode, 'dataset': dataset if entry == 'external' else 'MCC5',
            'script': SCRIPTS[entry], 'inputs': inputs, 'execution_requested': execute,
            'historical_outputs_overwritten': False, 'full_training_executed_by_repository_validation': False}
    if not execute:
        return plan
    workspace = new_run(tag)
    # Copy metadata, never mount/write into an external data directory.
    shutil.copytree(ROOT / 'data', workspace / 'data')
    changes = stage_code(workspace, overrides)
    args = ['--root', str(workspace)]
    if entry == 'mcc5':
        args += ['--feature_csv', inputs[0]['path'], '--parallel_jobs', '1', '--inner_n_jobs', '1']
        if smoke_selectors:
            if mode != 'smoke' or not set(smoke_selectors) <= {'random_budget', 'label_uniform_random', 'condition_balanced_random', 'cbi_lucf_v1'}:
                raise ValueError('Explicit selector override is allowed only for declared smoke selectors')
            args += ['--selectors', *smoke_selectors]
    elif entry == 'external':
        args += ['--datasets', dataset, '--parallel_jobs', '1', '--inner_n_jobs', '1']
    if entry in {'mcc5', 'external'}:
        if mode == 'smoke':
            args += ['--smoke']
        else:
            args += ['--repeats', '20', '--seed', '20260514']
    else:
        args += ['--tensor_bank_dir', str(bank), '--mode', mode, '--tag', tag]
        if mode == 'full':
            args += ['--repeats', '20', '--epochs', '8', '--max_windows_per_file', '0']
    command = [sys.executable, '-B', str(workspace / SCRIPTS[entry]), *args]
    plan.update(command=command, workspace=str(workspace),
                note='Jobs/threads for classic execution set to one for predictable local resource use; model/selector parameters unchanged.')
    (workspace / 'execution_plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    (workspace / 'path_adaptations.json').write_text(json.dumps(changes, indent=2), encoding='utf-8')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(workspace),
               MPLCONFIGDIR=str(workspace / '.matplotlib'))
    with (workspace / 'execution.log').open('w', encoding='utf-8') as log:
        process = subprocess.run(command, cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT)
    plan['return_code'] = process.returncode
    (workspace / 'execution_plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    return plan
