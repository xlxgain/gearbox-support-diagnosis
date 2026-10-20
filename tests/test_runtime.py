import ast
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from gearbox_support.paths import ROOT, new_run, portable, configuration
from gearbox_support.runtime import PathStrings, execute


class RuntimeTests(unittest.TestCase):
    def test_path_transform_leaves_numeric_algorithm_untouched(self):
        source = 'path = r"src\\kcte_rra_v7\\MCC5\\file.py"\nalpha = .5\nseed = 20260514\npattern = r"\\d+"\n'
        tree = ast.parse(source); transformer = PathStrings(); result = transformer.visit(tree)
        namespace = {}; exec(compile(ast.fix_missing_locations(result), '<test>', 'exec'), namespace)
        self.assertEqual(namespace['path'], 'src/kcte_rra_v7/mcc5/file.py')
        self.assertEqual(namespace['alpha'], .5)
        self.assertEqual(namespace['seed'], 20260514)
        self.assertEqual(namespace['pattern'], r'\d+')
        self.assertEqual(len(transformer.changes), 1)

    def test_no_default_training_without_inputs(self):
        with self.assertRaises(ValueError):
            execute('mcc5', None, 'must-not-exist')

    def test_output_escape_and_reuse_rejected(self):
        (ROOT / 'runs').mkdir(exist_ok=True)
        for tag in ['../escape', '/tmp/escape', 'a/b', '..']:
            with self.assertRaises(ValueError):new_run(tag)
        with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as d:
            with self.assertRaises(FileExistsError):new_run(Path(d).name)

    def test_windows_and_posix_paths(self):
        self.assertEqual(portable(r'data\x\y.csv'), 'data/x/y.csv')
        self.assertEqual(portable('data/x/y.csv'), 'data/x/y.csv')

    def test_symlink_run_root_rejected_before_creation(self):
        with patch.object(Path, 'is_symlink', return_value=True):
            with self.assertRaises(ValueError):new_run('blocked-symlink-case')

    def test_full_selector_override_is_rejected_before_input_read(self):
        with self.assertRaises(ValueError):
            execute('mcc5', None, 'blocked-full', mode='full', smoke_selectors=['cbi_lucf_v1'])
