"""Small checks for directional documents and the fixed comparison population."""
import unittest
import pandas as pd
from block2.experiment import documents, load_split


class DesignTests(unittest.TestCase):
    def test_role_reversal_changes_document(self):
        frame = pd.DataFrame({'premise_clean': ['A dog is running.'], 'hypothesis_clean': ['An animal is moving.']})
        swapped = frame.rename(columns={'premise_clean': 'hypothesis_clean', 'hypothesis_clean': 'premise_clean'})
        self.assertNotEqual(documents(frame), documents(swapped))
        self.assertTrue(documents(frame)[0].startswith('Premise: A dog'))

    def test_original_population_and_no_premise_overlap(self):
        tr, va, _ = load_split()
        self.assertEqual((len(tr), len(va)), (9667, 2453))
        self.assertFalse(set(tr.premise_group) & set(va.premise_group))
        self.assertEqual(set(tr.label), {0, 1, 2})
        self.assertEqual(set(va.label), {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
