"""Inspect configured inputs for a named entrypoint; never execute it."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path, default=ROOT / 'configs/paths.example.json')
    parser.add_argument('--entry', choices=['mcc5_03B', 'external_05A', 'mcc5_R20_FULL'], required=True)
    args = parser.parse_args()
    config = json.loads(args.paths.read_text(encoding='utf-8'))
    configured_root = Path(config['candidate_root'])
    if not configured_root.is_absolute():
        configured_root = ROOT / configured_root
    if configured_root.resolve() != ROOT:
        raise SystemExit('candidate_root must resolve to this candidate directory, never the original project.')
    required = []
    if args.entry == 'mcc5_03B':
        required = [('MCC5_C63', config['external_feature_csv']['MCC5'])]
    elif args.entry == 'external_05A':
        required = [(d + '_C63', config['external_feature_csv'][d]) for d in ['Aalto', 'Paderborn']]
    else:
        bank = config['external_mcc5_tensor_bank']
        required = [(name, str(Path(bank) / name) if bank else None)
                    for name in ['X_raw_windows_float32.npy', 'tensor_bank_index.csv']]
    checks = []
    for label, value in required:
        path = Path(value) if value else None
        if path is not None and not path.is_absolute():
            path = ROOT / path
        checks.append({'input': label, 'configured_path': str(path) if path else None,
                       'file_exists': bool(path and path.is_file()),
                       'content_or_hash_checked': False})
    metadata = json.loads((ROOT / 'configs/entrypoints.json').read_text(encoding='utf-8'))
    entry = next(e for e in metadata['entries'] if e['id'] == args.entry)
    print(json.dumps({'entry': entry, 'input_checks': checks,
                      'input_paths_present': all(c['file_exists'] for c in checks),
                      'execution_enabled': False,
                      'next_stage': 'Validate hashes, adapt legacy CLI/input paths and isolate outputs before any execution.',
                      'training_executed': False}, ensure_ascii=False, indent=2))
    return 0 if all(c['file_exists'] for c in checks) else 2


if __name__ == '__main__':
    raise SystemExit(main())
