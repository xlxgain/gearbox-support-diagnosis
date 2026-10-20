"""Plan or explicitly execute an isolated baseline experiment.

Default: plan only. --execute is opt-in; --mode full is never used by tests.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gearbox_support.runtime import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', choices=['mcc5', 'external', 'deep'])
    parser.add_argument('--paths', type=Path)
    parser.add_argument('--dataset', choices=['Aalto', 'Paderborn'], default='Aalto')
    parser.add_argument('--tag', default='local-smoke')
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--verify-inputs', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--smoke-selectors', nargs='+', help='Explicit MCC5 smoke subset; no full-run override')
    args = parser.parse_args()
    try:
        result = execute(args.entry, args.paths, args.tag, args.mode, args.dataset, args.execute, args.verify_inputs, args.smoke_selectors)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as exc:
        print(json.dumps({'status': 'INPUT_OR_OUTPUT_BLOCKED', 'reason': str(exc), 'training_executed': False}, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return result.get('return_code', 0)


if __name__ == '__main__':
    raise SystemExit(main())
