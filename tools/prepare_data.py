"""Run a raw inventory in a fresh workspace; feature/tensor stages stay explicit.

This first preparation entry does not regenerate fixed splits or select sensors.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gearbox_support.paths import ROOT, configuration, external, new_run
from gearbox_support.runtime import stage_code

SCRIPTS = {
    'MCC5': 'src/kcte_rra_v5/00_data_contract/v5_00B_build_mcc5_raw_manifest.py',
    'Aalto': 'src/kcte_rra_v5/08_external_replication/v5_08A0_aalto_restart_raw_inventory.py',
    'Paderborn': 'src/kcte_rra_v5/09_paderborn_replication/v5_09A_paderborn_contract_audit.py',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=list(SCRIPTS), required=True)
    parser.add_argument('--paths', type=Path)
    parser.add_argument('--tag', default='raw-inventory')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    try:
        config = configuration(args.paths)
        raw = external(config['external_raw_data'][args.dataset], config)
        if not raw.is_dir():
            raise ValueError('Raw input must be a directory')
        plan = {'dataset': args.dataset, 'script': SCRIPTS[args.dataset], 'raw_directory': str(raw),
                'stage': 'raw_inventory_only', 'sensor_selection': False, 'fixed_split_generation': False,
                'feature_or_tensor_generation': False, 'execute': args.execute}
        if args.execute:
            workspace = new_run(args.tag)
            shutil.copytree(ROOT / 'data', workspace / 'data')
            changes = stage_code(workspace)
            command = [sys.executable, '-B', str(workspace / SCRIPTS[args.dataset]),
                       '--root', str(workspace), '--raw_dir', str(raw)]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(workspace))
            (workspace / 'path_adaptations.json').write_text(json.dumps(changes, indent=2), encoding='utf-8')
            with (workspace / 'execution.log').open('w', encoding='utf-8') as log:
                run = subprocess.run(command, cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT)
            plan.update(return_code=run.returncode, workspace=str(workspace))
            (workspace / 'execution_plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        print(json.dumps(plan, indent=2))
        return plan.get('return_code', 0)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(json.dumps({'status': 'BLOCKED', 'reason': str(exc)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
