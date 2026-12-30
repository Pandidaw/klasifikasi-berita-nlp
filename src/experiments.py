"""
experiments.py -- ablasi pada VALIDATION (LinearSVC C=0.5 balanced) dan uji pembagian berdasarkan waktu.
Semua vectorizer di-fit hanya pada train. Test UTS tidak dipakai di sini.
"""
import re, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score

SEED = 42
df = pd.read_csv("data/corpus_processed.csv", keep_default_na=False)
tr, va = df[df.split == "train"], df[df.split == "val"]

def word_vec(ng=(1, 2), min_df=3):
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=ng, min_df=min_df, sublinear_tf=True)
def char_vec():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, lowercase=False)

def run(name, col, vec_factory, tr_text=None, va_text=None, df_tr=tr, df_va=va):
    t = time.time()
    a = df_tr[col] if tr_text is None else tr_text; b = df_va[col] if va_text is None else va_text
    vs = vec_factory() if not isinstance(vec_factory, list) else None
    if vs is not None:
        Xa = vs.fit_transform(a); Xb = vs.transform(b); nf = Xa.shape[1]
    else:
        vlist = [f() for f in vec_factory]
        Xa = sp.hstack([v.fit_transform(a) for v in vlist]).tocsr(); Xb = sp.hstack([v.transform(b) for v in vlist]).tocsr(); nf = Xa.shape[1]
    m = LinearSVC(C=0.5, class_weight="balanced", random_state=SEED).fit(Xa, df_tr["label"])
    p = m.predict(Xb)
    return {"varian": name, "n_fitur": nf, "val_macro_f1": round(f1_score(df_va["label"], p, average="macro"), 4),
            "val_accuracy": round(accuracy_score(df_va["label"], p), 4), "detik": round(time.time() - t, 1)}

noang = lambda s: " ".join(w for w in s.split() if w != "_angka_")
rows = [
    run("A. Default UTS (kata 1-2 gram, tanpa stemming)", "text_clean", word_vec),
    run("B. Dengan stemming Sastrawi", "text_stem", word_vec),
    run("C. Unigram saja", "text_clean", lambda: word_vec(ng=(1, 1))),
    run("D. Tanpa token _angka_", "text_clean", word_vec, tr["text_clean"].map(noang), va["text_clean"].map(noang)),
    run("E. N-gram karakter saja (2-5)", "title_raw", char_vec, tr["title_raw"].str.lower(), va["title_raw"].str.lower()),
]
# F: gabungan kata + karakter (dua vectorizer pada kolom berbeda)
t = time.time()
wv, cv = word_vec(), char_vec()
Xa = sp.hstack([wv.fit_transform(tr["text_clean"]), cv.fit_transform(tr["title_raw"].str.lower())]).tocsr()
Xb = sp.hstack([wv.transform(va["text_clean"]), cv.transform(va["title_raw"].str.lower())]).tocsr()
p = LinearSVC(C=0.5, class_weight="balanced", random_state=SEED).fit(Xa, tr["label"]).predict(Xb)
rows.append({"varian": "F. Gabungan kata (1-2) + karakter (2-5)", "n_fitur": Xa.shape[1], "val_macro_f1": round(f1_score(va["label"], p, average="macro"), 4),
             "val_accuracy": round(accuracy_score(va["label"], p), 4), "detik": round(time.time() - t, 1)})
ab = pd.DataFrame(rows); ab.to_csv("results/ablation_validation.csv", index=False); print(ab.to_string(index=False), flush=True)

# ---- uji pembagian berdasarkan waktu: latih Jan-Apr, uji Mei-Jun (vectorizer di-fit ulang hanya pada data latih waktu)
d = pd.to_datetime(df["date"], format="%m/%d/%Y")
a, b = df[d <= "2020-04-30"], df[d >= "2020-05-01"]
r1 = run("Pembagian waktu: latih Jan-Apr, uji Mei-Jun (kata 1-2)", "text_clean", word_vec, df_tr=a, df_va=b)
r2 = run("Pembagian acak (pembanding): latih/uji dari data yang sama ukurannya", "text_clean", word_vec,
         df_tr=df.sample(len(a), random_state=SEED), df_va=df.drop(df.sample(len(a), random_state=SEED).index).sample(len(b), random_state=SEED))
r1["n_latih"], r1["n_uji"] = len(a), len(b); r2["n_latih"], r2["n_uji"] = len(a), len(b)
ts = pd.DataFrame([r1, r2]); ts.to_csv("results/time_split.csv", index=False); print(ts.to_string(index=False))
