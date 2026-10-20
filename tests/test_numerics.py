"""Small hand-computable cases, using the preserved historical APIs."""
import math
import unittest
import numpy as np
import pandas as pd
from src.kcte_rra_v7.common.bsm_metrics import BSMConfig, compute_bsm_audit_from_reference
from src.kcte_rra_v7.common.v5_common_cbi_selectors import (
    CBIConfig, select_cbi_lucf, select_label_uniform_random, select_random_budget)
from src.kcte_rra_v7.common.v5_common_filelevel_eval import (
    EvalConfig, aggregate_window_to_file_prediction, compute_file_level_metrics)


def pool():
    return pd.DataFrame([{'relative_path': f'{label}/{condition}/capture_{i}.csv', 'label': label,
                          'condition': condition, 'effective_split': 'train_pool'}
                         for label in ['A', 'B', 'C'] for condition in ['slow', 'fast'] for i in range(3)])


def cbi_config():
    return CBIConfig(dataset='Aalto_synthetic', file_col='relative_path', label_col='label',
                     concept_cols=('label', 'condition'), speed_col=None, load_col=None)


class SupportTests(unittest.TestCase):
    def test_counts_are_independent_files_not_windows(self):
        reference = pd.DataFrame({'relative_path': ['a', 'b', 'c'], 'label': ['A']*3, 'condition': ['x', 'x', 'y']})
        target = pd.DataFrame({'relative_path': ['t1', 't2', 't3'], 'label': ['A']*3, 'condition': ['x', 'y', 'z']})
        cfg = BSMConfig(dataset='synthetic', file_col='relative_path', label_col='label', concept_cols=['label', 'condition'])
        result = compute_bsm_audit_from_reference(reference, target, cfg)
        np.testing.assert_array_equal(result.file_bsm.same_concept_support, [2, 1, 0])
        self.assertAlmostEqual(result.file_bsm.bsm0.mean(), 1/3)
        self.assertAlmostEqual(result.file_bsm.density_bsm_alpha_1p0.mean(), (math.exp(-2)+math.exp(-1)+1)/3)
        duplicated = pd.concat([reference]*7, ignore_index=True)
        again = compute_bsm_audit_from_reference(duplicated, target, cfg)
        np.testing.assert_array_equal(again.file_bsm.same_concept_support, [2, 1, 0])

    def test_selected_reference_not_full_pool(self):
        data = pool(); cfg = BSMConfig(dataset='Aalto', file_col='relative_path', label_col='label', concept_cols=['label', 'condition'])
        target = data.iloc[[0, 3]].assign(relative_path=['target/x', 'target/y'])
        result = compute_bsm_audit_from_reference(data.iloc[[0]], target, cfg)
        self.assertEqual(result.file_bsm.same_concept_support.tolist(), [1, 0])


class SelectionTests(unittest.TestCase):
    def test_budget_quotas_and_determinism(self):
        for selector in [select_cbi_lucf, select_label_uniform_random, select_random_budget]:
            with self.subTest(selector=selector.__name__):
                result = selector(pool(), 7, cbi_config(), seed=31)
                self.assertEqual(len(result.selected), 7)
                self.assertEqual(result.selected.relative_path.nunique(), 7)
                self.assertTrue(set(result.selected.relative_path) <= set(pool().relative_path))
                self.assertEqual(result.selected.effective_split.unique().tolist(), ['train_pool'])
                other = selector(pool(), 7, cbi_config(), seed=31)
                self.assertEqual(result.selected.relative_path.tolist(), other.selected.relative_path.tolist())
                if selector != select_random_budget:
                    counts = result.selected.label.value_counts()
                    self.assertLessEqual(counts.max()-counts.min(), 1)

    def test_cbi_covers_six_reachable_concepts(self):
        result = select_cbi_lucf(pool(), 6, cbi_config(), seed=7)
        self.assertEqual(len(result.selected[['label', 'condition']].drop_duplicates()), 6)

    def test_val_test_and_missing_split_rejected(self):
        for role in ['val', 'test']:
            mixed = pool(); mixed.loc[0, 'effective_split'] = role
            with self.assertRaises(ValueError):
                select_cbi_lucf(mixed, 6, cbi_config())
        with self.assertRaises(ValueError):
            select_label_uniform_random(pool().drop(columns='effective_split'), 6, cbi_config())

    def test_oracle_source_and_basename_rejected(self):
        with self.assertRaises(ValueError):
            select_cbi_lucf(pool(), 6, cbi_config(), u_source='val')
        cfg = CBIConfig(dataset='Aalto', file_col='file_name', label_col='label', concept_cols=('label', 'condition'))
        with self.assertRaises(ValueError):
            select_cbi_lucf(pool().rename(columns={'relative_path': 'file_name'}), 6, cfg)

    def test_impossible_budget_rejected(self):
        with self.assertRaises(ValueError):
            select_cbi_lucf(pool(), 99, cbi_config())


class FileEvaluationTests(unittest.TestCase):
    def test_probability_mean_uses_file_unit(self):
        # A has three windows, B has one: each record must still count once.
        windows = pd.DataFrame({'relative_path': ['a']*3+['b'], 'y_true': ['A']*3+['B'],
            'effective_split': ['val']*4, 'prob__A': [.8, .8, .2, .9], 'prob__B': [.2, .2, .8, .1]})
        cfg = EvalConfig(dataset='synthetic', file_col='relative_path', run_cols=(), average_labels=('A', 'B'))
        files = aggregate_window_to_file_prediction(windows, cfg)
        metrics, _, _ = compute_file_level_metrics(files, cfg)
        self.assertEqual(len(files), 2)
        self.assertAlmostEqual(metrics['file_acc'], .5)
        self.assertAlmostEqual(metrics['macro_f1'], 1/3)
        self.assertAlmostEqual(metrics['balanced_acc'], .5)
        self.assertEqual(metrics['gmean_recall'], 0)

    def test_label_inconsistency_rejected(self):
        windows = pd.DataFrame({'relative_path': ['a', 'a'], 'y_true': ['A', 'B'], 'prob__A': [.9,.1], 'prob__B': [.1,.9]})
        with self.assertRaises(ValueError):
            aggregate_window_to_file_prediction(windows, EvalConfig(dataset='synthetic', file_col='relative_path'))
