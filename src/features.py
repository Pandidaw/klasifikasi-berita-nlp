"""
features.py -- pembangun fitur TF-IDF yang menerima JUDUL MENTAH (dipakai identik di tahap offline dan online).
use_char=False : TF-IDF kata 1-2 gram (setara representasi UTS)
use_char=True  : kata 1-2 gram + n-gram karakter (2-5) -> lebih tahan salah ketik dan kata baru
Fit hanya pada train; transform untuk data lain dan input baru.
"""
import os, sys
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import preprocess, mask_pii, normalize_unicode  # noqa: E402


def _clean(raw):
    return preprocess(raw)[1]


def _masked_lower(raw):
    return mask_pii(normalize_unicode(raw if isinstance(raw, str) else "")).lower()


class FeatureBuilder:
    def __init__(self, use_char=False):
        self.use_char = use_char
        self.word = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                    ngram_range=(1, 2), min_df=3, sublinear_tf=True, norm="l2")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                    lowercase=False, norm="l2") if use_char else None

    def fit(self, raws):
        self.word.fit([_clean(r) for r in raws])
        if self.char is not None:
            self.char.fit([_masked_lower(r) for r in raws])
        return self

    def transform(self, raws):
        parts = [self.word.transform([_clean(r) for r in raws])]
        if self.char is not None:
            parts.append(self.char.transform([_masked_lower(r) for r in raws]))
        return sp.hstack(parts).tocsr() if len(parts) > 1 else parts[0].tocsr()

    def fit_transform(self, raws):
        return self.fit(raws).transform(raws)

    def feature_names_out(self):
        names = ["w:" + f for f in self.word.get_feature_names_out()]
        if self.char is not None:
            names += ["c:" + f for f in self.char.get_feature_names_out()]
        return np.array(names)

    @property
    def n_word_features(self):
        return len(self.word.vocabulary_)
