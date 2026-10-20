import csv
import unittest
from gearbox_support.paths import ROOT


class SplitTests(unittest.TestCase):
    def test_file_splits_disjoint_and_counts(self):
        for dataset, filename, role, expected in [
            ('MCC5', 'fixed_split_assignments.csv', 'fixed_split', [144,48,48]),
            ('Aalto', 'fixed_split_assignments.csv', 'fixed_split', [250,157,18]),
            ('Paderborn', 'paderborn_fixed_split_assignments.csv', 'effective_split', [1600,480,479]),
        ]:
            with self.subTest(dataset=dataset):
                with (ROOT / 'data/kcte_rra_v5' / dataset / '02_splits' / filename).open(encoding='utf-8-sig') as f:
                    rows = list(csv.DictReader(f))
                partitions = [{r['relative_path'] for r in rows if r[role]==s} for s in ['train_pool','val','test']]
                self.assertEqual(list(map(len, partitions)), expected)
                self.assertEqual(len(rows), sum(expected))
                self.assertFalse(partitions[0]&partitions[1] or partitions[0]&partitions[2] or partitions[1]&partitions[2])
                if dataset=='Paderborn':
                    bearings=[{r['bearing_code'] for r in rows if r[role]==s} for s in ['train_pool','val','test']]
                    self.assertFalse(bearings[0]&bearings[1] or bearings[0]&bearings[2] or bearings[1]&bearings[2])

    def test_aalto_contract_remains_original(self):
        import json
        j=json.loads((ROOT/'data/kcte_rra_v5/Aalto/05_feature_sets/main_sensor_contract.json').read_text())
        self.assertEqual(j['main_sensors'], ['acc3','acc4','acc1'])
