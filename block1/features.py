"""Conservative pair features extending Ayça's EDA and Hamdi's preprocessing.

Frozen external POS taggers are feature extractors, never fitted on NLI labels.
English and Russian are supported explicitly; all other languages are masked.
"""
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder

SEED = 42
FAMILIES = ['noun', 'verb', 'adjective', 'adverb', 'pronoun', 'number', 'other']
# Reused from Ayça's exploratory lexicon. These are cues, not logical rules.
NEGATION = {
 'en': 'not no never nobody nothing none neither nor cannot without nowhere',
 'fr': 'ne n pas jamais rien aucun aucune sans ni',
 'es': 'no nunca jamás nada nadie ningún ninguno ninguna sin tampoco ni',
 'de': 'nicht kein keine keinen keinem keiner nie niemals nichts niemand ohne weder',
 'ru': 'не нет никогда ничего никто ни без',
 'bg': 'не няма никога нищо никой без',
 'el': 'δεν μην μη ποτέ τίποτα κανένας κανείς καμία χωρίς',
 'tr': 'değil yok hiç hiçbir asla', 'ar': 'لا لم لن ليس ليست غير بدون أبدا',
 'hi': 'नहीं न मत बिना', 'ur': 'نہیں نہ مت بغیر',
 'sw': 'si sio siyo hakuna bila hapana', 'vi': 'không chẳng chưa đừng chả',
 'zh': '不 没 沒 无 無 未 别 別', 'th': 'ไม่',
}
PAIR_NAMES = ['premise_chars_log', 'hypothesis_chars_log', 'length_difference_log',
 'length_ratio', 'premise_units_log', 'hypothesis_units_log', 'jaccard',
 'hypothesis_coverage', 'hypothesis_new_units_log', 'premise_negation',
 'hypothesis_negation', 'negation_mismatch', 'hypothesis_only_negation',
 'premise_number_count', 'hypothesis_number_count', 'new_number_count',
 'number_mismatch', 'identical_text', 'premise_missing', 'hypothesis_missing']

def clean_text(value):
    return '' if pd.isna(value) else ' '.join(unicodedata.normalize('NFKC', str(value)).split())

def prepare(frame):
    result = frame.copy()
    for role in ('premise', 'hypothesis'):
        result[role + '_clean'] = result[role].map(clean_text)
        result[role + '_missing'] = result[role].isna() | result[role + '_clean'].eq('')
    result['premise_group'] = result.premise_clean.str.casefold()
    return result

def units(text, lang):
    # Keep combining marks in Indic and Arabic scripts. Remove punctuation only
    # in this auxiliary overlap view; the model's TF-IDF text stays intact.
    text = ''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in text.casefold())
    return set(text.replace(' ', '')) if lang in {'zh', 'th'} else set(text.split())

def negation(text, lang):
    cues = set(NEGATION.get(lang, '').split())
    if lang in {'zh', 'th'}:
        return any(c in text for c in cues)
    return bool(units(text, lang) & cues) or bool(lang == 'en' and re.search(r"n['’]t\b", text.casefold()))

def numbers(text):
    # Canonicalize Unicode digits without changing the saved sentence.
    return set(re.findall(r'\d+(?:[.,]\d+)?', ''.join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)))

@lru_cache(maxsize=2)
def tagger(lang):
    from nltk.tag import PerceptronTagger
    return PerceptronTagger(lang={'en': 'eng', 'ru': 'rus'}[lang])

@lru_cache(maxsize=60000)
def pos_counts(text, lang):
    counts = np.zeros(7, dtype=np.float32)
    if lang not in {'en', 'ru'} or not text:
        return counts
    # Treebank tokenization preserves English contractions and punctuation;
    # WordPunct is used for Russian, without downloading sentence tokenizers.
    from nltk.tokenize import TreebankWordTokenizer, WordPunctTokenizer
    tokens = (TreebankWordTokenizer() if lang == 'en' else WordPunctTokenizer()).tokenize(text)
    for _, tag in tagger(lang).tag(tokens):
        if lang == 'en':
            family = next((i for i, prefix in enumerate(['NN', 'VB', 'JJ', 'RB', 'PRP', 'CD']) if tag.startswith(prefix)), 6)
        else:
            # NLTK Russian RNC tags: S, V, A, ADV, S-PRO, NUM, etc.
            base = tag.split('=')[0].split(',')[0]
            family = 4 if 'PRO' in base else {'S': 0, 'V': 1, 'A': 2, 'ADV': 3, 'NUM': 5}.get(base, 6)
        counts[family] += 1
    return counts / max(len(tokens), 1)

def ensure_pos_resources():
    import nltk
    for language in ('eng', 'rus'):
        resource = f'averaged_perceptron_tagger_{language}'
        try:
            nltk.data.find('taggers/' + resource)
        except LookupError:
            nltk.download(resource, quiet=True, raise_on_error=True)
    for lang in ('en', 'ru'):
        tagger(lang)

def linguistic_matrix(frame, include_pos=True):
    rows = []
    for row in frame.itertuples(index=False):
        p, h, lang = row.premise_clean, row.hypothesis_clean, row.lang_abv
        pu, hu = units(p, lang), units(h, lang)
        pn, hn = numbers(p), numbers(h)
        pneg, hneg = negation(p, lang), negation(h, lang)
        v = [np.log1p(len(p)), np.log1p(len(h)), np.log1p(abs(len(p)-len(h))),
             len(h)/max(len(p),1), np.log1p(len(pu)), np.log1p(len(hu)),
             len(pu & hu)/max(len(pu | hu),1), len(pu & hu)/max(len(hu),1),
             np.log1p(len(hu-pu)), pneg, hneg, pneg != hneg, hneg and not pneg,
             len(pn), len(hn), len(hn-pn), pn != hn, p.casefold() == h.casefold(),
             row.premise_missing, row.hypothesis_missing]
        if include_pos:
            pp, hp = pos_counts(p, lang), pos_counts(h, lang)
            v.extend(np.concatenate([pp, hp, np.abs(pp-hp), [lang in {'en','ru'}]]))
        rows.append(v)
    return sparse.csr_matrix(np.asarray(rows, dtype=np.float32))

class PairFeatures(BaseEstimator, TransformerMixin):
    """Fit each role's vocabulary on training rows only; append pair and POS.

    mode: word, char, combined, selected, svd or numeric. Only text undergoes
    chi-square selection/SVD; interpretably named linguistic features survive.
    """
    def __init__(self, mode='combined', include_pos=True, word_max=7000, char_max=10000):
        self.mode = mode
        self.include_pos = include_pos
        self.word_max = word_max
        self.char_max = char_max

    def fit(self, X, y=None):
        self.vectorizers_ = []
        matrices, names = [], []
        kinds = [] if self.mode == 'numeric' else (['word'] if self.mode == 'word' else ['char'] if self.mode == 'char' else ['word','char'])
        for role in ('premise', 'hypothesis'):
            for kind in kinds:
                kwargs = dict(min_df=2, sublinear_tf=True, dtype=np.float32, lowercase=True, strip_accents=None)
                if kind == 'word':
                    kwargs.update(analyzer='word', ngram_range=(1,2), token_pattern=r'(?u)\b\w+\b', max_features=self.word_max)
                else:
                    kwargs.update(analyzer='char', ngram_range=(3,5), max_features=self.char_max)
                vectorizer = TfidfVectorizer(**kwargs)
                matrices.append(vectorizer.fit_transform(X[role+'_clean']))
                self.vectorizers_.append((role,kind,vectorizer))
                names.extend(f'{role}_{kind}__{n}' for n in vectorizer.get_feature_names_out())
        self.reducer_ = None
        if matrices:
            text = sparse.hstack(matrices, format='csr')
            if self.mode == 'selected':
                self.reducer_ = SelectKBest(chi2, k=min(2500, text.shape[1]))
                self.reducer_.fit(text, y)
                names = np.asarray(names)[self.reducer_.get_support()].tolist()
            elif self.mode == 'svd':
                self.reducer_ = TruncatedSVD(n_components=64, n_iter=5, random_state=SEED)
                self.reducer_.fit(text)
                names = [f'text_svd__{i}' for i in range(64)]
        self.language_ = OneHotEncoder(handle_unknown='ignore', dtype=np.float32).fit(X[['lang_abv']])
        names += ['pair__'+n for n in PAIR_NAMES]
        if self.include_pos:
            names += [f'pos_{role}__{f}' for role in ['premise','hypothesis','difference'] for f in FAMILIES] + ['pos__supported']
        self.names_ = np.asarray(names + self.language_.get_feature_names_out().tolist(), dtype=object)
        return self

    def transform(self, X):
        blocks = []
        if self.vectorizers_:
            text = sparse.hstack([v.transform(X[r+'_clean']) for r,_,v in self.vectorizers_],format='csr')
            if self.reducer_ is not None:
                text = self.reducer_.transform(text)
            blocks.append(sparse.csr_matrix(text))
        blocks += [linguistic_matrix(X,self.include_pos), self.language_.transform(X[['lang_abv']])]
        return sparse.hstack(blocks, format='csr', dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return self.names_
