"""predict_cli.py -- prediksi satu judul dari terminal (tanpa pelatihan ulang).
Contoh:  python src/predict_cli.py "Harga Emas Antam Turun Rp 5.000 per Gram Hari Ini"
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predictor as P

if __name__ == "__main__":
    text = " ".join(sys.argv[1:])
    clf = P.NewsClassifier()
    res = clf.predict(text)
    if not res["ok"]:
        print("ERROR:", res["error"]); sys.exit(1)
    print(f"model {res['model_version']} | kategori: {res['label']} | keyakinan: {res['confidence']:.2f} | status: {res['status']} | {res['latency_ms']:.1f} ms")
    print("top-3:", res["top"]); print("kata pendukung:", res["terms"])
