import unittest
import numpy as np
import pandas as pd
from block1.features import prepare,ensure_pos_resources
from block1.refinement_features import InteractionFeatures

class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):ensure_pos_resources()

    def frame(self):
        return prepare(pd.DataFrame({'premise':['Alpha not 12','Alpha 12','Beta 20','Beta not 20'],
            'hypothesis':['no alpha','alpha','beta','not beta'],'lang_abv':['en']*4}))

    def test_training_only_vocabulary(self):
        f=InteractionFeatures(k=25).fit(self.frame(),[0,1,2,0])
        vocabulary=f.word_.vocabulary_.copy();held=self.frame().iloc[:1].copy()
        held['premise_clean']='validationonlytoken'
        f.transform(held)
        self.assertEqual(vocabulary,f.word_.vocabulary_)
        self.assertNotIn('validationonlytoken',f.word_.vocabulary_)

    def test_direction_and_feature_names(self):
        x=self.frame();f=InteractionFeatures(k=1000).fit(x,[0,1,2,0]);a=f.transform(x)
        swapped=x.copy();swapped[['premise_clean','hypothesis_clean']]=x[['hypothesis_clean','premise_clean']].values
        self.assertGreater((a!=f.transform(swapped)).nnz,0)
        self.assertEqual(a.shape[1],len(f.names_))
        self.assertTrue(np.isfinite(a.data).all())
        self.assertTrue(any(n.startswith('difference_word__') for n in f.names_))
        self.assertTrue(any(n.startswith('product_word__') for n in f.names_))

    def test_identical_pair_has_unit_cosine_and_no_new_mass(self):
        x=self.frame();f=InteractionFeatures(k=25).fit(x,[0,1,2,0])
        same=x.iloc[:1].copy();same['hypothesis_clean']=same.premise_clean
        values=f.transform(same).toarray()[0,-4:]
        np.testing.assert_allclose(values,[1,1,0,0],atol=2e-6)

if __name__=='__main__':unittest.main()
