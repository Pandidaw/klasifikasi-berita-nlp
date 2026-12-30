"""
train_v1.py -- melatih baseline (Logistic Regression) dan pembanding (Linear SVM terkalibrasi) dengan konfigurasi terbaik
hasil validation_search.csv, lalu menyimpan ARTEFAK versi v1 (model, vectorizer, label_map, config).
"""
import json, os, platform, hashlib, sys
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from features import FeatureBuilder

SEED = 42
VER = "v1"
OUT = f"models/{VER}"
os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("data/corpus_processed.csv", keep_default_na=False)
tr, va = df[df.split == "train"], df[df.split == "val"]
label_map = json.load(open("artifacts/label2id.json"))
ytr = tr["label"].map(label_map).values; yva = va["label"].map(label_map).values

fb = FeatureBuilder(use_char=False).fit(tr["title_raw"])
# konsistensi dengan representasi UTS: FeatureBuilder (kata saja) harus menghasilkan matriks yang sama dengan artefak UTS
import scipy.sparse as sp
Xtr_fb = fb.transform(tr["title_raw"])
Xtr, Xva = sp.load_npz("artifacts/X_train_tfidf.npz"), sp.load_npz("artifacts/X_val_tfidf.npz")   # fitur UTS dipakai untuk melatih
print("FeatureBuilder identik dengan matriks UTS:", Xtr_fb.shape == Xtr.shape and abs(Xtr_fb - Xtr).sum() < 1e-9)

s = pd.read_csv("results/validation_search.csv", keep_default_na=False)
best_lr = s[s.model == "logreg"].sort_values("val_macro_f1", ascending=False).iloc[0]
best_sv = s[s.model == "linsvm"].sort_values("val_macro_f1", ascending=False).iloc[0]
cw = lambda v: None if v == "None" else v
baseline = LogisticRegression(C=float(best_lr.C), class_weight=cw(best_lr.cw), max_iter=1000, random_state=SEED).fit(Xtr, ytr)
svm = LinearSVC(C=float(best_sv.C), class_weight=cw(best_sv.cw), random_state=SEED)
comparator = CalibratedClassifierCV(svm, method="sigmoid", cv=5).fit(Xtr, ytr)   # proba untuk aplikasi online

res = {}
for name, m in [("baseline_logreg", baseline), ("pembanding_linsvm_kalibrasi", comparator)]:
    p = m.predict(Xva)
    res[name] = {"val_macro_f1": round(f1_score(yva, p, average="macro"), 4), "val_accuracy": round(accuracy_score(yva, p), 4)}
    print(name, res[name])
deployed = max(res, key=lambda k: res[k]["val_macro_f1"])
model = {"baseline_logreg": baseline, "pembanding_linsvm_kalibrasi": comparator}[deployed]

joblib.dump(fb, f"{OUT}/tfidf.joblib")
joblib.dump(baseline, f"{OUT}/baseline_logreg.joblib")
joblib.dump(model, f"{OUT}/model.joblib")
json.dump(label_map, open(f"{OUT}/label_map.json", "w"), indent=2)
cfg = {"version": VER, "seed": SEED, "task": "klasifikasi kategori judul berita (9 kelas)",
       "representation": "TF-IDF kata 1-2 gram, min_df=3, sublinear_tf, L2, tanpa stemming (setara UTS)",
       "baseline": {"model": "LogisticRegression", "C": float(best_lr.C), "class_weight": cw(best_lr.cw), "max_iter": 1000},
       "pembanding": {"model": "LinearSVC + CalibratedClassifierCV(sigmoid, cv=5)", "C": float(best_sv.C), "class_weight": cw(best_sv.cw)},
       "deployed_model": deployed, "selection_rule": "macro-F1 tertinggi pada validation", "validation": res,
       "abstain_threshold": 0.0, "preprocessing": "src/preprocess.py (mask_pii, normalisasi, _angka_, stopword kecuali negasi dan kata tanya)",
       "data_source": {"repo": "ibamibrahim/dataset-judul-berita-indonesia", "commit": "ec18e5eba504dee934687a85951edc1acae97b92",
                       "sha256": "cf2d5ca4bff1d552ea0edba5119b73d6205b2846bf1f5fed4bbb4385f0352f84"},
       "split": "data/split_indices.csv (seed 42; 72.079/9.011/9.011)",
       "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=2, ensure_ascii=False)
open("models/current.txt", "w").write(VER)
print("model terpasang:", deployed)
