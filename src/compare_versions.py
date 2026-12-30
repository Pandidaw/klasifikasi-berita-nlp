"""
compare_versions.py -- hasil sebelum-sesudah perbaikan (v1 vs v2), lima kasus kesalahan, dan waktu respons.
Tidak ada pelatihan di sini. Test UTS dipakai hanya untuk membaca skor yang sudah dihitung evaluate.py.
"""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import predictor as P

df = pd.read_csv("data/corpus_processed.csv", keep_default_na=False)
te = df[df.split == "test"]
nb = pd.read_csv("data_baru/judul_baru.csv", keep_default_na=False)
c1, c2 = P.NewsClassifier("v1"), P.NewsClassifier("v2")

def ev(c, items):
    out = [c.predict(t, explain=0) for t in items]
    return out

rows = []
# -- uji baru (33 judul)
ub = nb[nb.subset == "uji_baru"]
for c in (c1, c2):
    rs = ev(c, ub.judul)
    pred = [r["label"] for r in rs]; st = [r["status"] for r in rs]
    ans = [s == "yakin" for s in st]
    corr = [p == g for p, g in zip(pred, ub.label_harapan)]
    rows.append({"versi": c.version, "himpunan": "uji_baru (33)", "n": len(ub), "benar_semua": int(sum(corr)), "akurasi_semua": round(np.mean(corr), 4),
                 "dijawab": int(sum(ans)), "benar_dari_dijawab": int(sum(a and k for a, k in zip(ans, corr))),
                 "salah_dijawab_yakin": int(sum(a and not k for a, k in zip(ans, corr))), "tidak_yakin": int(len(ans) - sum(ans))})
res = pd.DataFrame(rows); res.to_csv("results/sebelum_sesudah_uji_baru.csv", index=False); print(res.to_string(index=False))
det = ub.assign(**{f"pred_{c.version}": [r["label"] for r in ev(c, ub.judul)] for c in (c1, c2)},
                **{f"conf_{c.version}": [r["confidence"] for r in ev(c, ub.judul)] for c in (c1, c2)})
det.to_csv("results/uji_baru_detail.csv", index=False)
print(det[(det.pred_v1 != det.label_harapan) | (det.pred_v2 != det.label_harapan)][["judul", "label_harapan", "pred_v1", "conf_v1", "pred_v2", "conf_v2"]].to_string(index=False))

# -- lima kasus kesalahan offline (test) + empat kegagalan demo
err = pd.read_csv("results/kesalahan_test_v1.csv")
pick = [77958, 42387, 9947, 23236, 18052]
cases = []
for rid in pick:
    r = err[err.row_id == rid].iloc[0]
    a, b = c1.predict(r.title_raw, explain=0), c2.predict(r.title_raw, explain=0)
    cases.append({"sumber": "test", "judul": r.title_raw, "label": r.label, "pred_v1": a["label"], "conf_v1": a["confidence"],
                  "pred_v2": b["label"], "conf_v2": b["confidence"], "status_v2": b["status"]})
fbk = nb[nb.subset == "umpan_balik"]
for _, r in fbk.iterrows():
    a, b = c1.predict(r.judul, explain=0), c2.predict(r.judul, explain=0)
    if a["label"] != r.label_harapan:
        cases.append({"sumber": "umpan_balik", "judul": r.judul, "label": r.label_harapan, "pred_v1": a["label"], "conf_v1": a["confidence"],
                      "pred_v2": b["label"], "conf_v2": b["confidence"], "status_v2": b["status"]})
cs = pd.DataFrame(cases); cs.to_csv("results/kasus_gagal_sebelum_sesudah.csv", index=False); print(cs.to_string(index=False))

# -- waktu respons (satu input per panggilan; termasuk preprocessing, transform, prediksi, penjelasan)
samp = te.sample(300, random_state=42)["title_raw"].tolist()
lat = []
for c in (c1, c2):
    for t in samp[:20]:
        c.predict(t)                                   # pemanasan
    ms = np.array([c.predict(t)["latency_ms"] for t in samp])
    t0 = time.perf_counter(); P.NewsClassifier(c.version); load_s = time.perf_counter() - t0
    lat.append({"versi": c.version, "n_panggilan": len(ms), "rata2_ms": round(ms.mean(), 2), "median_ms": round(np.median(ms), 2),
                "p95_ms": round(np.percentile(ms, 95), 2), "maks_ms": round(ms.max(), 2), "waktu_muat_model_s": round(load_s, 2)})
lat = pd.DataFrame(lat); lat.to_csv("results/waktu_respons.csv", index=False); print(lat.to_string(index=False))

# -- selisih macro-F1 v2 - v1 pada test (bootstrap berpasangan, 1000 resampel)
from sklearn.metrics import f1_score
lm = json.load(open("models/v2/label_map.json")); y = te["label"].map(lm).values
p1 = c1.model.predict(c1.fb.transform(te["title_raw"])); p2 = c2.model.predict(c2.fb.transform(te["title_raw"]))
rng = np.random.default_rng(42); ix = rng.integers(0, len(y), size=(1000, len(y)))
d = np.array([f1_score(y[i], p2[i], average="macro") - f1_score(y[i], p1[i], average="macro") for i in ix])
out = {"macro_f1_v1": round(f1_score(y, p1, average="macro"), 4), "macro_f1_v2": round(f1_score(y, p2, average="macro"), 4),
       "selisih_v2_minus_v1": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
json.dump(out, open("results/selisih_v2_v1_test.json", "w"), indent=2); print(out)

# -- cold start sebenarnya: proses Python baru (model aktif), panggilan pertama dan total waktu proses
import subprocess, re, sys as _sys
cold = []
for _ in range(3):
    t0 = time.perf_counter()
    out = subprocess.run([_sys.executable, "src/predict_cli.py", samp[0]], capture_output=True, text=True).stdout
    wall = time.perf_counter() - t0
    cold.append({"panggilan_pertama_ms": float(re.search(r"\| ([\d.]+) ms", out).group(1)), "total_proses_s": round(wall, 2)})
pd.DataFrame(cold).to_csv("results/cold_start.csv", index=False); print(pd.DataFrame(cold).to_string(index=False))
