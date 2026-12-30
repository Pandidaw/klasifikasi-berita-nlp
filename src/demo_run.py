"""
demo_run.py -- simulasi sesi online: 3 input baru (termasuk satu kasus sulit), input kosong, dan seluruh subset 'umpan_balik'
dari data_baru/judul_baru.csv. Setiap prediksi dicatat ke logs/log_demo.csv. Prediksi yang salah diberi umpan balik koreksi
(dalam skrip ini koreksi berasal dari label_harapan penulis, BUKAN pengguna sungguhan).
"""
import os, sys, json
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import predictor as P

VER = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
APPEND = "--append" in sys.argv   # sesi sesudah perbaikan: tambahkan ke log yang ada, hanya prediksi pada subset uji_baru
clf = P.NewsClassifier(version=VER)
if os.path.exists(P.LOG_PATH) and not APPEND:
    os.remove(P.LOG_PATH)

demo_inputs = [("Harga Emas Antam Turun Rp 5.000 per Gram Hari Ini", "finance"),
               ("Timnas Indonesia Menang 2-0 atas Vietnam di Laga Kualifikasi", "sport"),
               ("Tidak Benar Vaksin Menyebabkan Kemandulan, Ini Kata Ahli", "health"),
               ("", None), ("   ", None), ("12345 !!!", None)]
res_rows = []
for text, gold in demo_inputs:
    res = clf.predict(text); P.log_prediction(res)
    res_rows.append({"input": text, "harapan": gold, "ok": res["ok"], "pred": res.get("label", ""), "conf": res.get("confidence", ""),
                     "status": res.get("status", res.get("error", "")), "ms": res["latency_ms"]})
pd.DataFrame(res_rows).to_csv(f"results/demo_input_{clf.version}.csv", index=False)
print(pd.DataFrame(res_rows).to_string(index=False))

# subset umpan balik: prediksi, lalu koreksi bila salah
fb = pd.read_csv("data_baru/judul_baru.csv", keep_default_na=False)
fb = fb[fb.subset == ("uji_baru" if APPEND else "umpan_balik")]
n_wrong = 0
for _, r in fb.iterrows():
    res = clf.predict(r.judul); P.log_prediction(res)
    if res["ok"] and not APPEND:
        correct = res["label"] == r.label_harapan
        P.log_feedback(res, correct, "" if correct else r.label_harapan)
        n_wrong += (not correct)
print(f"{len(fb)} judul diproses" + ("" if APPEND else f", {n_wrong} salah diprediksi dan dikoreksi") + f"; log -> {P.LOG_PATH}")
