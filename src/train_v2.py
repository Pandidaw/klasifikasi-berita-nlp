"""
train_v2.py -- tahap offline putaran perbaikan (v2). Perubahan dari v1, semuanya beralasan:
  1. fitur: tambah TF-IDF n-gram karakter (2-5)           -> ablasi validation: macro-F1 0,8487 -> 0,8582
  2. data : tambahkan koreksi umpan balik dari logs/log_demo.csv (event=feedback, corrected_label terisi)
  3. aplikasi: ambang 'tidak yakin' dipilih di validation (akurasi >= 0,90 pada jawaban yang diberikan)
Model v2 dipasang online (models/current.txt) hanya jika macro-F1 validation tidak lebih rendah dari v1.
"""
import json, os, platform, sys
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
from features import FeatureBuilder

SEED, VER, PREV = 42, "v2", "v1"
OUT = f"models/{VER}"; os.makedirs(OUT, exist_ok=True)
df = pd.read_csv("data/corpus_processed.csv", keep_default_na=False)
tr, va = df[df.split == "train"], df[df.split == "val"]
lm = json.load(open("artifacts/label2id.json"))

fbk = pd.DataFrame(columns=["input_masked", "corrected_label"])
if os.path.exists("logs/log_demo.csv"):
    lg = pd.read_csv("logs/log_demo.csv", keep_default_na=False)
    fbk = lg[(lg.event == "feedback") & (lg.corrected_label != "")][["input_masked", "corrected_label"]].drop_duplicates()
fbk = fbk[fbk.corrected_label.isin(lm)]
print("koreksi umpan balik yang dipakai:", len(fbk))

texts = list(tr["title_raw"]) + list(fbk["input_masked"])
y = np.array(list(tr["label"].map(lm)) + list(fbk["corrected_label"].map(lm)))
fb = FeatureBuilder(use_char=True).fit(texts)
X, Xva = fb.transform(texts), fb.transform(va["title_raw"]); yva = va["label"].map(lm).values
model = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=SEED), method="sigmoid", cv=5, ensemble=False).fit(X, y)
P = model.predict_proba(Xva); p = P.argmax(1)
mf1, acc = round(f1_score(yva, p, average="macro"), 4), round(accuracy_score(yva, p), 4)
print("v2 validation:", mf1, acc)

conf = P.max(1); rc = []
for t in np.arange(0.30, 0.96, 0.05):
    m = conf >= t
    rc.append({"threshold": round(t, 2), "coverage": round(m.mean(), 4), "accuracy_answered": round((p[m] == yva[m]).mean(), 4) if m.any() else None})
rc = pd.DataFrame(rc); rc.to_csv("results/risk_coverage_v2.csv", index=False); print(rc.to_string(index=False))
ok = rc[rc.accuracy_answered >= 0.90]
tau = float(ok.threshold.iloc[0]) if len(ok) else 0.0
print("ambang tidak yakin dipilih:", tau)

prev = json.load(open(f"models/{PREV}/config.json"))
prev_val = prev["validation"][prev["deployed_model"]]["val_macro_f1"]
joblib.dump(fb, f"{OUT}/tfidf.joblib"); joblib.dump(model, f"{OUT}/model.joblib")
json.dump(lm, open(f"{OUT}/label_map.json", "w"), indent=2)
cfg = {"version": VER, "seed": SEED, "task": prev["task"],
       "representation": "TF-IDF kata 1-2 gram + n-gram karakter 2-5 (char_wb), min_df=3, sublinear_tf, L2",
       "pembanding": {"model": "LinearSVC + CalibratedClassifierCV(sigmoid, cv=5, ensemble=False)", "C": 0.5, "class_weight": "balanced"},
       "deployed_model": "pembanding_linsvm_kalibrasi", "selection_rule": "macro-F1 validation >= v1",
       "validation": {"pembanding_linsvm_kalibrasi": {"val_macro_f1": mf1, "val_accuracy": acc}},
       "abstain_threshold": tau, "abstain_rule": "akurasi >= 0,90 pada jawaban yang diberikan (validation)",
       "feedback_samples_used": int(len(fbk)), "preprocessing": prev["preprocessing"], "data_source": prev["data_source"], "split": prev["split"],
       "changelog_from_v1": ["tambah fitur n-gram karakter", f"tambah {len(fbk)} koreksi umpan balik ke data latih", f"ambang tidak yakin = {tau}"],
       "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=2, ensure_ascii=False)
if mf1 >= prev_val:
    open("models/current.txt", "w").write(VER); print(f"v2 dipasang (val {mf1} >= v1 {prev_val})")
else:
    print(f"v2 TIDAK dipasang (val {mf1} < v1 {prev_val})")
