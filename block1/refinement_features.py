"""Additional NLI pair representation; legacy feature source stays unchanged."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import OneHotEncoder
from block1.features import PairFeatures, linguistic_matrix, PAIR_NAMES, FAMILIES

class InteractionFeatures(PairFeatures):
    """Shared training-only vocabulary, directional roles, differences/products.

    A shared vocabulary makes coordinate-wise comparison meaningful. Raw roles
    remain separate. Chi-square selection never removes the POS/pair block.
    """
    def __init__(self, k=5000, word_max=7000, char_max=10000):
        self.k=k;self.word_max=word_max;self.char_max=char_max

    def text_blocks(self,X):
        wp=self.word_.transform(X.premise_clean);wh=self.word_.transform(X.hypothesis_clean)
        cp=self.char_.transform(X.premise_clean);ch=self.char_.transform(X.hypothesis_clean)
        return wp,wh,cp,ch

    def fit(self,X,y=None):
        corpus=np.concatenate([X.premise_clean.to_numpy(),X.hypothesis_clean.to_numpy()])
        common=dict(min_df=2,sublinear_tf=True,dtype=np.float32,lowercase=True)
        self.word_=TfidfVectorizer(analyzer='word',ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',max_features=self.word_max,**common).fit(corpus)
        self.char_=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=self.char_max,**common).fit(corpus)
        wp,wh,cp,ch=self.text_blocks(X)
        text=sparse.hstack([wp,wh,abs(wp-wh),wp.multiply(wh),cp,ch],format='csr')
        names=[]
        for role in ['premise','hypothesis','difference','product']:
            names.extend(f'{role}_word__{n}' for n in self.word_.get_feature_names_out())
        for role in ['premise','hypothesis']:
            names.extend(f'{role}_char__{n}' for n in self.char_.get_feature_names_out())
        self.selector_=SelectKBest(chi2,k=min(self.k,text.shape[1])).fit(text,y)
        names=np.asarray(names,dtype=object)[self.selector_.get_support()].tolist()
        self.language_=OneHotEncoder(handle_unknown='ignore',dtype=np.float32).fit(X[['lang_abv']])
        names += ['pair__'+n for n in PAIR_NAMES]
        names += [f'pos_{role}__{f}' for role in ['premise','hypothesis','difference'] for f in FAMILIES]+['pos__supported']
        names += self.language_.get_feature_names_out().tolist()
        names += ['pair_tfidf__word_cosine','pair_tfidf__char_cosine','pair_tfidf__new_hypothesis_word_mass','pair_tfidf__new_premise_word_mass']
        self.names_=np.asarray(names,dtype=object)
        return self

    def transform(self,X):
        wp,wh,cp,ch=self.text_blocks(X)
        text=self.selector_.transform(sparse.hstack([wp,wh,abs(wp-wh),wp.multiply(wh),cp,ch],format='csr'))
        # All rows are L2-normalized per vectorizer. These are bounded lexical
        # diagnostics, not semantic entailment scores.
        shared=wp.sign().multiply(wh.sign())
        numeric=np.column_stack([
            np.asarray(wp.multiply(wh).sum(axis=1)).ravel(),
            np.asarray(cp.multiply(ch).sum(axis=1)).ravel(),
            np.asarray((wh-wh.multiply(shared)).sum(axis=1)).ravel(),
            np.asarray((wp-wp.multiply(shared)).sum(axis=1)).ravel()])
        return sparse.hstack([text,linguistic_matrix(X,True),self.language_.transform(X[['lang_abv']]),sparse.csr_matrix(numeric)],format='csr',dtype=np.float32)
