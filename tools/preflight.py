"""Inspect configured inputs for a named entrypoint; never execute it."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gearbox_support.paths import configuration, external


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path, default=ROOT / 'configs/paths.example.json')
    parser.add_argument('--entry', choices=['mcc5_03B', 'external_05A', 'mcc5_R20_FULL'], required=True)
    args = parser.parse_args()
    config = configuration(args.paths)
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
        reason = None
        try:
            path = external(value, config)
        except (ValueError, FileNotFoundError) as exc:
            path = None
            reason = str(exc)
        checks.append({'input': label, 'configured_path': str(path) if path else None,
                       'file_exists': bool(path and path.is_file()),
                       'reason': reason,
                       'content_or_hash_checked': False})
    metadata = json.loads((ROOT / 'configs/entrypoints.json').read_text(encoding='utf-8'))
    entry = next(e for e in metadata['entries'] if e['id'] == args.entry)
    print(json.dumps({'entry': entry, 'input_checks': checks,
                      'input_paths_present': all(c['file_exists'] for c in checks),
                      'execution_enabled': False,
                      'next_stage': 'Use tools/run_experiment.py --verify-inputs for content checks; preflight checks presence only.',
                      'training_executed': False}, ensure_ascii=False, indent=2))
    return 0 if all(c['file_exists'] for c in checks) else 2


if __name__ == '__main__':
    raise SystemExit(main())
