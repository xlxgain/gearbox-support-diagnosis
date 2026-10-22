"""Presence checks must resolve inputs exactly as the execution wrapper does."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from gearbox_support.paths import ROOT


class PreflightTests(unittest.TestCase):
    def check_entry(self, entry, tensor=False, missing=False):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            config = json.loads((ROOT / 'configs/paths.example.json').read_text())
            if tensor:
                bank = parent / 'bank'
                bank.mkdir()
                for name in ['X_raw_windows_float32.npy', 'tensor_bank_index.csv']:
                    (bank / name).touch()
                config['external_mcc5_tensor_bank'] = 'bank'
            else:
                config['external_feature_csv']['MCC5'] = 'features.csv'
                if not missing:
                    (parent / 'features.csv').touch()
            path = parent / 'paths.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'tools/preflight.py'),
                 '--entry', entry, '--paths', str(path)],
                cwd=ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2 if missing else 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['input_paths_present'], not missing)
            self.assertFalse(report['training_executed'])
            self.assertFalse(report['execution_enabled'])
            for row in report['input_checks']:
                self.assertFalse(row['content_or_hash_checked'])
                if not missing:
                    self.assertEqual(Path(row['configured_path']).parent,
                                     parent / 'bank' if tensor else parent)

    def test_features_relative_to_configuration_directory(self):
        self.check_entry('mcc5_03B')

    def test_tensor_bank_relative_to_configuration_directory(self):
        self.check_entry('mcc5_R20_FULL', tensor=True)

    def test_missing_input_has_machine_readable_failure(self):
        self.check_entry('mcc5_03B', missing=True)
