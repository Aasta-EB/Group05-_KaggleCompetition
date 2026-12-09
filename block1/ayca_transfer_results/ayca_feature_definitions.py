# Feature definitions by Ayça Görgülü, Kaggle version 379906921.
def normalize(text):
    text = unicodedata.normalize('NFKC', str(text)).lower()
    text = ''.join((' ' if unicodedata.category(ch)[0] in 'PS' else ch for ch in text))
    return ' '.join(text.split())
NO_SPACE_LANGS = {'zh', 'th'}

def units(text, lang):
    norm = normalize(text)
    if lang in NO_SPACE_LANGS:
        return set(norm.replace(' ', ''))
    return set(norm.split())
NEGATION = {'en': {'not', 'no', 'never', 'nobody', 'nothing', 'none', 'neither', 'nor', 'cannot', 'without', 'nowhere'}, 'fr': {'ne', 'n', 'pas', 'jamais', 'rien', 'aucun', 'aucune', 'sans', 'ni'}, 'es': {'no', 'nunca', 'jamás', 'nada', 'nadie', 'ningún', 'ninguno', 'ninguna', 'sin', 'tampoco', 'ni'}, 'de': {'nicht', 'kein', 'keine', 'keinen', 'keinem', 'keiner', 'nie', 'niemals', 'nichts', 'niemand', 'ohne', 'weder'}, 'ru': {'не', 'нет', 'никогда', 'ничего', 'никто', 'ни', 'без'}, 'bg': {'не', 'няма', 'никога', 'нищо', 'никой', 'без'}, 'el': {'δεν', 'μην', 'μη', 'ποτέ', 'τίποτα', 'κανένας', 'κανείς', 'καμία', 'χωρίς'}, 'tr': {'değil', 'yok', 'hiç', 'hiçbir', 'asla'}, 'ar': {'لا', 'لم', 'لن', 'ليس', 'ليست', 'غير', 'بدون', 'أبدا'}, 'hi': {'नहीं', 'न', 'मत', 'बिना'}, 'ur': {'نہیں', 'نہ', 'مت', 'بغیر'}, 'sw': {'si', 'sio', 'siyo', 'hakuna', 'bila', 'hapana', 'hamna', 'kamwe', 'wala'}, 'vi': {'không', 'chẳng', 'chưa', 'đừng', 'chả'}, 'zh': {'不', '没', '沒', '无', '無'}, 'th': {'ไม่'}}

def has_negation(text, lang):
    norm = normalize(text)
    if lang in NO_SPACE_LANGS:
        return any((cue in norm for cue in NEGATION[lang]))
    if lang == 'en' and re.search("n['’]t\\b", str(text).lower()):
        return True
    return bool(set(norm.split()) & NEGATION.get(lang, set()))

def numbers(text):
    return set(re.findall('\\d+(?:[.,]\\d+)?', str(text)))

def clean_text(text):
    text = html.unescape(str(text))
    text = unicodedata.normalize('NFKC', text)
    return ' '.join(text.split())

def premise_group_key(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).split()).casefold()
UPOS = ['ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN', 'NUM', 'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X']
CONTENT_POS = {'NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'NUM'}
NEW_POS = {'new_nouns': {'NOUN', 'PROPN'}, 'new_verbs': {'VERB'}, 'new_adjs': {'ADJ'}, 'new_nums': {'NUM'}}

def unit_count(text, lang):
    norm = normalize(text)
    return len(norm.replace(' ', '')) if lang in NO_SPACE_LANGS else len(norm.split())

def pair_row(p, h, lang):
    pu, hu = (units(p, lang), units(h, lang))
    shared, union = (len(pu & hu), len(pu | hu))
    p_neg, h_neg = (has_negation(p, lang), has_negation(h, lang))
    p_num, h_num = (numbers(p), numbers(h))
    p_len, h_len = (unit_count(p, lang), unit_count(h, lang))
    feats = {'jaccard': shared / union if union else 0.0, 'hyp_coverage': shared / len(hu) if hu else 0.0, 'hyp_new_units': len(hu - pu), 'hyp_new_share': len(hu - pu) / len(hu) if hu else 0.0, 'prem_neg': p_neg, 'hyp_neg': h_neg, 'neg_only_in_hyp': h_neg and (not p_neg), 'neg_only_in_prem': p_neg and (not h_neg), 'hyp_has_number': bool(h_num), 'hyp_new_number': bool(h_num - p_num), 'prem_len_log': np.log1p(p_len), 'hyp_len_log': np.log1p(h_len), 'len_ratio': h_len / max(p_len, 1)}
    tp, th = (pos_cache.get((lang, p)), pos_cache.get((lang, h)))
    feats['pos_available'] = tp is not None and th is not None
    if feats['pos_available']:
        (p_upos, p_lem), (h_upos, h_lem) = (tp, th)
        p_share = Counter(p_upos)
        h_share = Counter(h_upos)
        for tag_ in UPOS:
            hs, ps = (h_share[tag_] / max(len(h_upos), 1), p_share[tag_] / max(len(p_upos), 1))
            feats[f'hyp_{tag_}'], feats[f'diff_{tag_}'] = (hs, hs - ps)
        p_lemmas = set(p_lem)
        h_content = {l for u, l in zip(h_upos, h_lem) if u in CONTENT_POS}
        feats['content_coverage'] = len(h_content & p_lemmas) / len(h_content) if h_content else 0.0
        feats['content_new'] = len(h_content - p_lemmas)
        for name, tags in NEW_POS.items():
            feats[name] = len({l for u, l in zip(h_upos, h_lem) if u in tags} - p_lemmas)
    return feats

def pair_features(df):
    out = pd.DataFrame([pair_row(p, h, l) for p, h, l in zip(df['premise_clean'], df['hypothesis_clean'], df['lang_abv'])], index=df.index)
    return out.fillna(0.0).astype(float)

class LabsePairFeatures(BaseEstimator, TransformerMixin):
    """Looks up frozen LaBSE vectors u (premise) and v (hypothesis) and returns [u, v, |u-v|, u*v, cos].
    Nothing is learned here: fit() does nothing, so it cannot leak information."""

    def __init__(self, store='labse'):
        self.store = store

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        emb, index = EMB_STORE[self.store]
        u = emb[[index[t] for t in X['premise_clean']]]
        v = emb[[index[t] for t in X['hypothesis_clean']]]
        cos = (u * v).sum(axis=1, keepdims=True)
        return np.hstack([u, v, np.abs(u - v), u * v, cos]).astype(np.float32)

def tfidf_word(max_features):
    return TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=max_features, min_df=2, sublinear_tf=True, token_pattern='(?u)\\b\\w+\\b', dtype=np.float32)

def tfidf_char(max_features):
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=max_features, min_df=2, sublinear_tf=True, dtype=np.float32)

def labse_block(*steps):
    return Pipeline([('lookup', LabsePairFeatures())] + list(steps))

def mlp_features(with_labse):
    m = MLP_TFIDF_MAX
    blocks = [('premise_word', tfidf_word(m), 'premise_clean'), ('hypothesis_word', tfidf_word(m), 'hypothesis_clean'), ('premise_char', tfidf_char(m), 'premise_clean'), ('hypothesis_char', tfidf_char(m), 'hypothesis_clean'), ('pair', StandardScaler(), NUM_COLS), ('lang', OneHotEncoder(handle_unknown='ignore'), ['lang_abv'])]
    if with_labse:
        blocks.append(('labse', mlp_labse_block(), TEXT_COLS))
    return ColumnTransformer(blocks, sparse_threshold=1.0)

def mlp_labse_block():
    return labse_block(('scale', StandardScaler()), ('pca', PCA(n_components=256, whiten=True, random_state=SEED)))
