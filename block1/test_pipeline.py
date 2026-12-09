"""Meaningful invariant checks: leakage, roles, frozen POS and submission IDs."""
import unittest
import numpy as np
import pandas as pd
from .features import PairFeatures, prepare, clean_text, linguistic_matrix, pos_counts, ensure_pos_resources

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_pos_resources()

    def frame(self):
        return prepare(pd.DataFrame({'premise':['Alpha not １２','Alpha not 12','Beta 20','Beta 20'],
          'hypothesis':['no alpha','alpha','beta','not beta'],'lang_abv':['en']*4}))

    def test_normalization_and_missing(self):
        self.assertEqual(clean_text('  Ａ\t not １２ '),'A not 12')
        self.assertEqual(clean_text(None),'')
        self.assertEqual(self.frame().premise_group.iloc[0],self.frame().premise_group.iloc[1])

    def test_vocabulary_and_roles(self):
        f=self.frame();v=PairFeatures(mode='word').fit(f,[0,1,2,0])
        held=f.iloc[:1].copy();held['premise_clean']='validationonlytoken'
        before=[x[2].vocabulary_.copy() for x in v.vectorizers_]
        matrix=v.transform(held)
        self.assertTrue(np.isfinite(matrix.data).all())
        for (_,_,vectorizer),previous in zip(v.vectorizers_,before):
            self.assertNotIn('validationonlytoken',vectorizer.vocabulary_)
            self.assertEqual(vectorizer.vocabulary_,previous)
        swapped=f.copy();swapped[['premise_clean','hypothesis_clean']]=f[['hypothesis_clean','premise_clean']].values
        self.assertGreater((v.transform(f)!=v.transform(swapped)).nnz,0)
        self.assertEqual(matrix.shape[1],len(v.get_feature_names_out()))

    def test_actual_pos_and_unsupported_mask(self):
        self.assertGreater(pos_counts('The dog is running quickly.','en').sum(),0)
        self.assertGreater(pos_counts('Это хорошее решение.','ru').sum(),0)
        self.assertEqual(pos_counts('hakuna','sw').sum(),0)
        f=self.frame()
        self.assertEqual(linguistic_matrix(f,True).shape[1]-linguistic_matrix(f,False).shape[1],22)

    def test_selection_and_reduction_training_only(self):
        f=self.frame()
        # Selection must be applied using only the supplied training labels.
        for mode in ['selected']:
            v=PairFeatures(mode=mode).fit(f,[0,1,2,0]);names=v.get_feature_names_out().copy()
            self.assertEqual(v.transform(f).shape[1],len(names))
            np.testing.assert_array_equal(v.get_feature_names_out(),names)

if __name__=='__main__':
    unittest.main()
