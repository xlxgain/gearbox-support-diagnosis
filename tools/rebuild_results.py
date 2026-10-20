"""Rebuild statistics and review figures in a new candidate/runs subdirectory."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gearbox_support.paths import ROOT
from gearbox_support.offline import rebuild


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag', default='offline-rebuild')
    args = ap.parse_args()
    if not args.tag.replace('-', '').replace('_', '').isalnum():
        ap.error('Use a simple new run tag')
    result = rebuild(ROOT / 'runs' / args.tag)
    print(json.dumps(result, indent=2))
    return 0 if result['status']=='PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
