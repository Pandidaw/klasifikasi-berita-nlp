"""
inspect_results.py -- contoh sebelum/sesudah, contoh representasi TF-IDF, term teratas per kelas,
cek kemiripan antar split (near-duplicate), sampel pemeriksaan manual label, dan gambar.
Jalankan setelah pipeline.py:  python src/inspect_results.py
"""
import json, os
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ART, FIG = "artifacts", "artifacts/figures"
os.makedirs(FIG, exist_ok=True)
df = pd.read_csv("data/corpus_processed.csv", keep_default_na=False)
vec = joblib.load(f"{ART}/tfidf_vectorizer.joblib")
l2i = json.load(open(f"{ART}/label2id.json"))
i2l = {v: k for k, v in l2i.items()}
stats = json.load(open(f"{ART}/report_stats.json"))

# ---- contoh sebelum/sesudah (row_id tetap; kasus sulit)
CASES = {
    20: "negasi 'tak' menjadi 'tidak'",
    36: "negasi + angka tahun + singkatan (APBN)",
    25: "nominal rupiah, kata tanya 'apa', stopword",
    7: "singkatan (DPR, BUMN) dan nama tokoh",
    388: "campuran bahasa (lockdown) + singkatan RI",
    18487: "COVID-19 (tanda hubung + angka) + negasi",
    5989: "URL pada judul disamarkan",
    27: "tanda kutip + stemming merusak kata (beberkan)",
    9: "negasi 'bukan' + nama tokoh + singkatan",
}
ex = df.set_index("row_id").loc[list(CASES)].reset_index()
ex["kasus"] = ex["row_id"].map(CASES)
ex[["row_id", "split", "label", "kasus", "title_raw", "text_masked", "text_clean", "text_stem"]].to_csv(f"{ART}/examples_before_after.csv", index=False)

# ---- contoh representasi TF-IDF
feats = vec.get_feature_names_out()
uni = {f for f in feats if " " not in f}
def tfidf_example(row_id):
    r = df[df["row_id"] == row_id].iloc[0]
    x = vec.transform([r["text_clean"]])
    nz = x.nonzero()[1]
    items = sorted([(feats[j], round(float(x[0, j]), 3)) for j in nz], key=lambda t: -t[1])
    return {"row_id": int(row_id), "split": r["split"], "label": r["label"], "title_raw": r["title_raw"], "text_clean": r["text_clean"],
            "n_nonzero": len(items), "features": items, "oov_unigrams": [t for t in r["text_clean"].split() if t not in uni]}
te_pick = df[(df.split == "test") & (df.n_tokens.between(7, 8))].iloc[0]["row_id"]
va_pick = df[(df.split == "val") & (df.n_tokens.between(7, 8))].iloc[0]["row_id"]
reps = [tfidf_example(i) for i in (20, 18487, int(te_pick), int(va_pick))]
json.dump(reps, open(f"{ART}/examples_tfidf.json", "w"), indent=2, ensure_ascii=False)

# ---- term teratas per kelas
X = sp.load_npz(f"{ART}/X_train_tfidf.npz"); y = np.load(f"{ART}/y_train.npy")
rows = []
for c in sorted(i2l):
    m = np.asarray(X[y == c].mean(axis=0)).ravel()
    rows.append({"label": i2l[c], "top_terms": ", ".join(feats[np.argsort(-m)[:7]])})
pd.DataFrame(rows).to_csv(f"{ART}/top_terms_per_class.csv", index=False)

# ---- kemiripan judul val/test terhadap train (kemungkinan near-duplicate lintas split)
Xtr = sp.load_npz(f"{ART}/X_train_tfidf.npz").tocsr()
ytr = np.load(f"{ART}/y_train.npy")
near = {}
for name in ["val", "test"]:
    Xe = sp.load_npz(f"{ART}/X_{name}_tfidf.npz").tocsr(); ye = np.load(f"{ART}/y_{name}.npy")
    mx, same = [], []
    for s in range(0, Xe.shape[0], 1000):
        S = (Xe[s:s + 1000] @ Xtr.T).tocsr()
        am = np.asarray(S.argmax(axis=1)).ravel()
        mx.append(np.asarray(S.max(axis=1).todense()).ravel())
        same.append(ytr[am] == ye[s:s + 1000])
    mx, same = np.concatenate(mx), np.concatenate(same)
    near[name] = {f">={t}": round(float((mx >= t).mean()), 4) for t in (0.9, 0.8, 0.7)}
    near[name]["label_same_if_>=0.8"] = round(float(same[mx >= 0.8].mean()), 3) if (mx >= 0.8).any() else None
    near[name]["median_max_cosine"] = round(float(np.median(mx)), 3)
stats["near_duplicate_check"] = near
json.dump(stats, open(f"{ART}/report_stats.json", "w"), indent=2, ensure_ascii=False)

# ---- sampel untuk pemeriksaan manual kualitas label (20 per kelas)
smp = pd.concat([g.sample(20, random_state=42) for _, g in df.groupby("label")])
smp = smp[["row_id", "label", "title_raw"]].assign(sesuai_topik="")
smp.sort_values(["label", "row_id"]).to_csv(f"{ART}/sample_for_manual_label_check.csv", index=False)

# ---- gambar
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
ct = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]].sort_values("train")
ax = ct.plot(kind="barh", stacked=True, figsize=(6.2, 3.4), color=["#3b6ea5", "#e0a030", "#6a9f58"])
ax.set_xlabel("jumlah judul"); ax.set_ylabel(""); ax.set_title("Distribusi label pada tiap split")
plt.tight_layout(); plt.savefig(f"{FIG}/label_distribution.png", dpi=200); plt.close()

raw = pd.read_csv("data/raw/detik_news_title.csv", keep_default_na=False)
rw = raw["title"].str.split().str.len()
fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.hist(rw, bins=range(0, 22), alpha=0.65, label="mentah (kata)", color="#3b6ea5")
ax.hist(df["n_tokens"], bins=range(0, 22), alpha=0.65, label="setelah preprocessing (token)", color="#e0a030")
ax.set_xlabel("panjang judul"); ax.set_ylabel("jumlah judul"); ax.legend(); ax.set_title("Panjang judul sebelum dan sesudah preprocessing")
plt.tight_layout(); plt.savefig(f"{FIG}/title_length.png", dpi=200); plt.close()

cv = pd.Series(stats["raw"]["covid_related_share_by_label"]).sort_values() * 100
fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.barh(cv.index, cv.values, color="#a5523b"); ax.set_xlabel("% judul terkait pandemi (corona, covid, PSBB, dll.)")
ax.set_title("Muatan topik pandemi per kategori (Jan-Jun 2020)")
plt.tight_layout(); plt.savefig(f"{FIG}/covid_share.png", dpi=200); plt.close()

print(ex[["row_id", "kasus"]].to_string())
print(json.dumps(reps, indent=1, ensure_ascii=False)[:2200])
print(pd.DataFrame(rows).to_string())
print(json.dumps(near, indent=1))
