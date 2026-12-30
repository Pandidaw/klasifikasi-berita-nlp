"""
train.py -- UAS pipeline offline: baseline + pembanding, konfigurasi dipilih HANYA lewat validation.
Memakai ulang data, split, dan representasi TF-IDF dari UTS (artifacts/). Test tidak disentuh di sini.
Jalankan setelah pipeline.py:  python src/train.py
"""
import json, os, time
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score, accuracy_score

SEED = 42
ART, RES = "artifacts", "results"
os.makedirs(RES, exist_ok=True)

Xtr, Xva = sp.load_npz(f"{ART}/X_train_tfidf.npz"), sp.load_npz(f"{ART}/X_val_tfidf.npz")
ytr, yva = np.load(f"{ART}/y_train.npy"), np.load(f"{ART}/y_val.npy")

def make(name, **kw):
    if name == "logreg":
        return LogisticRegression(C=kw["C"], class_weight=kw["cw"], max_iter=1000, random_state=SEED)
    if name == "linsvm":
        return LinearSVC(C=kw["C"], class_weight=kw["cw"], random_state=SEED)
    if name == "cnb":
        return ComplementNB(alpha=kw["alpha"])

GRID = (
    [("logreg", {"C": C, "cw": cw}) for C in (1, 10, 30, 100) for cw in (None, "balanced")]
    + [("linsvm", {"C": C, "cw": cw}) for C in (0.1, 0.3, 0.5, 1.0) for cw in (None, "balanced")]
    + [("cnb", {"alpha": a}) for a in (0.1, 0.3, 1.0)]
)
rows = []
for name, kw in GRID:
    t = time.time()
    m = make(name, **kw).fit(Xtr, ytr)
    p = m.predict(Xva)
    rows.append({"model": name, **{k: (str(v) if v is not None else "None") for k, v in kw.items()},
                 "val_macro_f1": round(f1_score(yva, p, average="macro"), 4),
                 "val_accuracy": round(accuracy_score(yva, p), 4), "fit_seconds": round(time.time() - t, 1)})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(f"{RES}/validation_search.csv", index=False)
print(df.sort_values("val_macro_f1", ascending=False).head(8).to_string())
