"""Read-only candidate validation; optional report writes stay inside candidate.

Never imports experiment entrypoints or starts training/feature generation.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs/.cache/matplotlib'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def local_module(name):
    parts = name.split('.')
    bases = [ROOT] if parts[0] == 'src' else [ROOT / 'src', ROOT]
    for base in bases:
        path = base.joinpath(*parts)
        if path.with_suffix('.py').exists() or path.is_dir():
            return path.relative_to(ROOT).as_posix()
    return ''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report', action='store_true')
    parser.add_argument('--verify-originals', type=Path, default=None)
    args = parser.parse_args()
    mapped = read_csv(ROOT / 'provenance/source_mapping_sha256.csv')
    mismatch = [r['candidate_relative'] for r in mapped
                if not (ROOT / r['candidate_relative']).is_file()
                or sha(ROOT / r['candidate_relative']) != r['candidate_sha256']]
    syntax_errors, imports, dynamic_refs, path_issues = [], [], [], []
    modules = set()
    code_files = sorted([*ROOT.joinpath('src').rglob('*.py'), *ROOT.joinpath('scripts').rglob('*.py'),
                         *ROOT.joinpath('tools').glob('*.py'), *ROOT.joinpath('gearbox_support').glob('*.py'),
                         *ROOT.joinpath('tests').glob('*.py')])
    for path in code_files:
        rel = path.relative_to(ROOT).as_posix()
        content = path.read_text(encoding='utf-8-sig')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', SyntaxWarning)
                tree = ast.parse(content, filename=rel)
                compile(tree, rel, 'exec')
        except Exception as exc:
            syntax_errors.append({'path': rel, 'error': str(exc)})
            continue
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [x.name for x in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                name = n.module
                if n.level:
                    package = path.parent.relative_to(ROOT).parts
                    name = '.'.join((*package[:len(package) - n.level + 1], n.module))
                names = [name]
            for name in names:
                top = name.split('.')[0]
                modules.add(top)
                resolved = local_module(name)
                imports.append({'path': rel, 'line': n.lineno, 'module': name,
                                'local_resolution': resolved,
                                'kind': 'local' if resolved else 'stdlib_or_external_or_fallback'})
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                val = n.value
                if val.startswith(('src.kcte_rra_', 'kcte_rra_')) and '\n' not in val and len(val) < 200:
                    dynamic_refs.append({'path': rel, 'line': n.lineno, 'module': val,
                                         'exists': bool(local_module(val)),
                                         'note': 'Candidate list may include fallback names; not all must exist.'})
        for i, line in enumerate(content.splitlines(), 1):
            if not rel.startswith(('src/', 'scripts/')):
                continue
            if 'D:\\' in line or 'D:/' in line or 'd:\\' in line:
                path_issues.append({'path': rel, 'line': i, 'kind': 'historical_absolute_path', 'text': line.strip()[:220]})
            if ('src/kcte_rra_v7/MCC5' in line or 'src\\kcte_rra_v7\\MCC5' in line):
                path_issues.append({'path': rel, 'line': i, 'kind': 'source_MCC5_case_differs_from_directory_mcc5', 'text': line.strip()[:220]})
    stdlib = sys.stdlib_module_names | {'__future__'}
    local_aliases = {'src', 'kcte_rra_v7', 'kcte_rra_v6', 'kcte_rra_v5', 'gearbox_support', 'bsm_metrics', 'bsm_metrics_v7_fixed'}
    package_map = {'sklearn': 'scikit-learn', 'pywt': 'PyWavelets'}
    modules.add('tabulate')  # pandas.to_markdown dependency of original statistics scripts
    dependencies = []
    for name in sorted(modules - stdlib - local_aliases):
        pkg = package_map.get(name, name)
        try:
            version = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            version = None
        dependencies.append({'import': name, 'distribution': pkg, 'installed_version': version,
                             'import_spec_available': importlib.util.find_spec(name) is not None})
    smoke = []
    smoke_names = ['src.kcte_rra_v7.common.' + name for name in
                   ['bsm_metrics', 'v5_common_cbi_selectors', 'v5_common_filelevel_eval', 'v5_common_signal_feature_contract']]
    smoke_names.append('src.kcte_rra_v6.common.v5_common_signal_feature_contract')
    for full in smoke_names:
        try:
            mod = importlib.import_module(full)
            location = Path(mod.__file__).resolve()
            if ROOT not in location.parents:
                raise RuntimeError(f'Import escaped candidate: {location}')
            smoke.append({'module': full, 'ok': True, 'loaded_from': location.relative_to(ROOT).as_posix()})
        except Exception as exc:
            smoke.append({'module': full, 'ok': False, 'error': repr(exc)})
    contract_checks = []
    if all(x['ok'] for x in smoke):
        signal = importlib.import_module('src.kcte_rra_v7.common.v5_common_signal_feature_contract')
        for dataset in ['MCC5', 'Aalto', 'Paderborn']:
            contract = signal.build_dataset_contract(dataset)
            sensors = contract.sensor_names()
            features = signal.feature_names_for_sensors(sensors, 'C63_no_constant_time')
            contract_checks.append({'dataset': dataset, 'sensors': sensors, 'n_features': len(features)})
    splits = {}
    for dataset, rel, split_col, id_col in [
        ('MCC5', 'MCC5/02_splits/fixed_split_assignments.csv', 'fixed_split', 'relative_path'),
        ('Aalto', 'Aalto/02_splits/fixed_split_assignments.csv', 'fixed_split', 'relative_path'),
        ('Paderborn', 'Paderborn/02_splits/paderborn_fixed_split_assignments.csv', 'effective_split', 'relative_path'),
    ]:
        rows = read_csv(ROOT / 'data/kcte_rra_v5' / rel)
        result = {'rows': len(rows), 'unique_records': len({r[id_col] for r in rows}),
                  'split_counts': dict(Counter(r[split_col] for r in rows))}
        if dataset == 'Paderborn':
            sets = {s: {r['bearing_code'] for r in rows if r[split_col] == s} for s in result['split_counts']}
            result['bearing_code_pairwise_disjoint'] = all(not sets[a] & sets[b]
                for a in sets for b in sets if a < b)
        splits[dataset] = result
    external = json.loads((ROOT / 'configs/external_inputs.json').read_text(encoding='utf-8'))
    for row in external['inputs']:
        row['present_in_candidate'] = (ROOT / row['candidate_expected_path']).exists()
    originals = None
    if args.verify_originals is not None:
        src = args.verify_originals.resolve(strict=True)
        if src == ROOT or ROOT in src.parents or src in ROOT.parents:
            raise ValueError('Original verification requires a separate source tree.')
        guards = read_csv(ROOT / 'provenance/original_integrity.csv')
        bad = [r['source_relative'] for r in guards
               if not (src / r['source_relative']).is_file()
               or sha(src / r['source_relative']) != r['before_sha256']]
        originals = {'checked': len(guards), 'changed_or_missing': bad}
    excluded_suffixes = {'.npy', '.npz', '.pt', '.pth', '.pkl', '.pickle', '.joblib', '.mat', '.zip', '.pyc'}
    forbidden = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*')
                 if p.is_file() and p.relative_to(ROOT).parts[0] not in {'.git', '.local', 'runs', '.venv'}
                 and p.suffix.lower() in excluded_suffixes]
    unresolved_local = [r for r in imports if r['module'].startswith(('src.', 'kcte_rra_')) and not r['local_resolution']]
    expected_splits = {'MCC5': {'train_pool': 144, 'val': 48, 'test': 48},
                       'Aalto': {'train_pool': 250, 'val': 157, 'test': 18},
                       'Paderborn': {'train_pool': 1600, 'val': 480, 'test': 479}}
    split_errors = [dataset for dataset in splits if splits[dataset]['split_counts'] != expected_splits[dataset]
                    or splits[dataset]['unique_records'] != splits[dataset]['rows']]
    if not splits['Paderborn']['bearing_code_pairwise_disjoint']:
        split_errors.append('Paderborn_bearing_overlap')
    current = {
        'status': 'PASS_PACKAGING_CHECKS_NOT_FULL_REPRODUCTION',
        'copied_files_checked': len(mapped), 'copy_hash_mismatches': mismatch,
        'python_files_parsed_and_compiled_in_memory': len(code_files), 'syntax_errors': syntax_errors,
        'dependencies_observed': dependencies, 'common_import_smoke': smoke, 'signal_contract_checks': contract_checks,
        'fixed_splits': splits, 'external_inputs': external['inputs'],
        'fixed_split_errors': split_errors, 'unresolved_explicit_local_imports': unresolved_local,
        'optional_dynamic_module_names_not_present': [x for x in dynamic_refs if not x['exists']],
        'path_portability_findings_count': len(path_issues), 'forbidden_binary_files': forbidden,
        'original_verification': originals, 'training_executed': False,
        'limits': ['No experiment entrypoint imported or executed.', 'Imports use the observed existing environment, not a fresh installation.',
                   'No full raw signals, feature CSVs, tensors, weights, or large prediction banks read.',
                   'Missing legacy fallbacks are reported separately from the working V7 primary imports.'],
    }
    if mismatch or syntax_errors or forbidden or split_errors or unresolved_local or not all(x['ok'] for x in smoke) or (originals and originals['changed_or_missing']):
        current['status'] = 'FAIL_PACKAGING_CHECKS'
    if args.write_report:
        out = ROOT / 'reports'
        out.mkdir(exist_ok=True)
        (out / 'candidate_checks.json').write_text(json.dumps(current, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name, rows, fields in [
            ('import_relations.csv', imports, ['path', 'line', 'module', 'local_resolution', 'kind']),
            ('dynamic_import_candidates.csv', dynamic_refs, ['path', 'line', 'module', 'exists', 'note']),
            ('path_portability_findings.csv', path_issues, ['path', 'line', 'kind', 'text']),
        ]:
            with (out / name).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps({k: v for k, v in current.items() if k not in {'optional_dynamic_module_names_not_present', 'external_inputs'}},
                     ensure_ascii=False, indent=2))
    return 0 if current['status'].startswith('PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())
