"""
evaluate.py -- evaluasi model terpilih pada TEST (dipakai untuk versi yang sedang dievaluasi), confusion matrix,
per-kelas, bootstrap, dan daftar kesalahan.  Pemakaian:  python src/evaluate.py v1
"""
import json, os, sys
import joblib, numpy as np, pandas as pd, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
import features  # noqa

VER = sys.argv[1] if len(sys.argv) > 1 else "v1"
MD = f"models/{VER}"
RES = "results"; FIG = f"{RES}/figures"
os.makedirs(FIG, exist_ok=True)
df = pd.read_csv("data/corpus_processed.csv", keep_default_na=False)
te, va = df[df.split == "test"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
lm = json.load(open(f"{MD}/label_map.json")); labels = sorted(lm, key=lm.get); id2 = {v: k for k, v in lm.items()}
fb = joblib.load(f"{MD}/tfidf.joblib")
Xte, Xva = fb.transform(te["title_raw"]), fb.transform(va["title_raw"])
yte, yva = te["label"].map(lm).values, va["label"].map(lm).values

models = {"baseline_logreg": joblib.load(f"{MD}/baseline_logreg.joblib") if os.path.exists(f"{MD}/baseline_logreg.joblib") else None,
          "pembanding_linsvm": joblib.load(f"{MD}/model.joblib")}
models = {k: v for k, v in models.items() if v is not None}
rows, preds = [], {}
rng = np.random.default_rng(42)
idx_boot = rng.integers(0, len(yte), size=(1000, len(yte)))
for name, m in models.items():
    for split, X, y in (("validation", Xva, yva), ("test", Xte, yte)):
        p = m.predict(X)
        if split == "test":
            preds[name] = p
        rows.append({"versi": VER, "model": name, "split": split, "macro_f1": round(f1_score(y, p, average="macro"), 4),
                     "accuracy": round(accuracy_score(y, p), 4), "weighted_f1": round(f1_score(y, p, average="weighted"), 4)})
boot = {n: np.array([f1_score(yte[ix], p[ix], average="macro") for ix in idx_boot]) for n, p in preds.items()}
for r in rows:
    if r["split"] == "test":
        lo, hi = np.percentile(boot[r["model"]], [2.5, 97.5]); r["macro_f1_ci95"] = f"{lo:.4f}-{hi:.4f}"
if len(boot) == 2:
    a, b = list(boot)
    d = boot[b] - boot[a]; rows.append({"versi": VER, "model": f"selisih ({b} - {a})", "split": "test", "macro_f1": round(float(d.mean()), 4),
                                         "macro_f1_ci95": f"{np.percentile(d, 2.5):.4f}-{np.percentile(d, 97.5):.4f}"})
pd.DataFrame(rows).to_csv(f"{RES}/hasil_evaluasi_{VER}.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

# model terpilih (yang dipasang online)
dep = json.load(open(f"{MD}/config.json"))["deployed_model"]
mdl = joblib.load(f"{MD}/model.joblib"); P = mdl.predict_proba(Xte); p = P.argmax(1)
rep = pd.DataFrame(classification_report(yte, p, target_names=labels, output_dict=True)).T.round(4)
rep.to_csv(f"{RES}/per_kelas_{VER}.csv"); print(rep.to_string())
cm = confusion_matrix(yte, p); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.4)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xlabel("prediksi"); ax.set_ylabel("sebenarnya"); ax.set_title(f"Confusion matrix test ({VER}), % per baris")
plt.colorbar(im, fraction=0.04); plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix_{VER}.png", dpi=200); plt.close()
pd.DataFrame(cm, index=labels, columns=labels).to_csv(f"{RES}/confusion_matrix_{VER}.csv")

err = te.assign(pred=[id2[i] for i in p], conf=P.max(1).round(3), true_conf=P[np.arange(len(p)), yte].round(3))
err = err[err.pred != err.label][["row_id", "label", "pred", "conf", "true_conf", "title_raw"]].sort_values("conf", ascending=False)
err.to_csv(f"{RES}/kesalahan_test_{VER}.csv", index=False)
pairs = err.groupby(["label", "pred"]).size().sort_values(ascending=False)
print("jumlah salah:", len(err), "dari", len(te)); print(pairs.head(12).to_string())
print(err.head(25).to_string(index=False))
