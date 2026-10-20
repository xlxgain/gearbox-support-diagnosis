import json
import unittest
from gearbox_support.paths import ROOT, sha256


class EvidenceTests(unittest.TestCase):
    def test_compact_evidence_identity(self):
        for row in json.loads((ROOT/'provenance/derived_evidence.json').read_text()):
            self.assertEqual(sha256(ROOT/row['candidate_relative']), row['candidate_sha256'])

    def test_r20_is_full_and_twenty_repeats(self):
        from gearbox_support.offline import DEEP
        j=json.loads((ROOT/DEEP/'15_run_manifest.json').read_text())
        self.assertEqual(j['mode'], 'full');self.assertEqual(j['repeats'],20)
        self.assertIn('patched',j['script'])
