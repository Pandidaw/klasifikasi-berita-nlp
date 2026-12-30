"""
predictor.py -- pipeline ONLINE: muat model hasil offline, validasi input, preprocessing yang sama, inferensi, log, umpan balik.
Tidak ada proses fit pada input pengguna.
"""
import csv, json, os, re, sys, time
from datetime import datetime, timezone

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from preprocess import preprocess, mask_pii, normalize_unicode  # noqa: E402
import features  # noqa: E402,F401  (diperlukan agar joblib dapat memuat FeatureBuilder)

LOG_PATH = os.path.join(ROOT, "logs", "log_demo.csv")
LOG_COLS = ["ts_utc", "event", "model_version", "input_masked", "pred", "confidence", "status", "latency_ms", "feedback_correct", "corrected_label"]
MAX_CHARS = 300


def active_version(models_dir=None):
    models_dir = models_dir or os.path.join(ROOT, "models")
    return open(os.path.join(models_dir, "current.txt")).read().strip()


class NewsClassifier:
    def __init__(self, version=None, models_dir=None):
        models_dir = models_dir or os.path.join(ROOT, "models")
        self.version = version or active_version(models_dir)
        d = os.path.join(models_dir, self.version)
        self.config = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        self.label_map = json.load(open(os.path.join(d, "label_map.json"), encoding="utf-8"))
        self.id2label = {v: k for k, v in self.label_map.items()}
        self.fb = joblib.load(os.path.join(d, "tfidf.joblib"))
        self.model = joblib.load(os.path.join(d, "model.joblib"))
        self.threshold = float(self.config.get("abstain_threshold", 0.0))
        self._coef = self._mean_coef()
        self._word_vocab = set(self.fb.word.vocabulary_)
        self._names = self.fb.feature_names_out()

    def _mean_coef(self):
        try:
            return np.mean([cc.estimator.coef_ for cc in self.model.calibrated_classifiers_], axis=0)  # ensemble atau tunggal
        except Exception:
            return getattr(self.model, "coef_", None)

    # ---------------------------------------------------------------- validasi
    def validate(self, text):
        if not isinstance(text, str):
            return False, "Input harus berupa teks."
        t = text.strip()
        if not t:
            return False, "Judul kosong. Ketik judul berita terlebih dahulu."
        if len(t) > MAX_CHARS:
            return False, f"Judul terlalu panjang ({len(t)} karakter; maksimum {MAX_CHARS})."
        if not re.search(r"[A-Za-z]", t):
            return False, "Teks tidak mengandung huruf. Masukkan judul berita berbahasa Indonesia."
        n_tok = len(preprocess(t)[2])
        if n_tok < 2:
            return False, "Judul terlalu pendek untuk diklasifikasikan (minimal dua kata bermakna)."
        return True, ""

    # ---------------------------------------------------------------- inferensi
    def predict(self, text, topk=3, explain=5):
        t0 = time.perf_counter()
        ok, msg = self.validate(text)
        if not ok:
            return {"ok": False, "error": msg, "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "model_version": self.version}
        text = text.strip()
        masked, clean, toks = preprocess(text)
        X = self.fb.transform([text])
        proba = self.model.predict_proba(X)[0]
        order = np.argsort(-proba)
        top = [(self.id2label[int(i)], round(float(proba[i]), 4)) for i in order[:topk]]
        label, conf = top[0]
        status = "tidak_yakin" if conf < self.threshold else "yakin"
        known = [w for w in toks if w in self._word_vocab]
        warn = ""
        if toks and len(known) / len(toks) < 0.5:
            warn = "Banyak kata tidak dikenal model; hasil kurang dapat diandalkan."
        terms = []
        if self._coef is not None and explain:
            row = X.getrow(0); contrib = row.data * self._coef[order[0]][row.indices]
            for j in np.argsort(-contrib)[:explain]:
                name = self._names[row.indices[j]]
                if contrib[j] > 0 and name.startswith("w:"):
                    terms.append((name[2:], round(float(contrib[j]), 3)))
        return {"ok": True, "label": label, "confidence": conf, "status": status, "top": top, "terms": terms, "warning": warn,
                "masked_input": masked, "clean_text": clean, "model_version": self.version,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


# -------------------------------------------------------------------- log anonim dan umpan balik
def _append(row, path=LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in LOG_COLS})


def log_prediction(res, path=LOG_PATH):
    _append({"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": "predict" if res.get("ok") else "invalid",
             "model_version": res.get("model_version", ""), "input_masked": res.get("masked_input", ""), "pred": res.get("label", ""),
             "confidence": res.get("confidence", ""), "status": res.get("status", res.get("error", "")), "latency_ms": res.get("latency_ms", "")}, path)


def log_feedback(res, correct, corrected_label="", path=LOG_PATH):
    _append({"ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": "feedback", "model_version": res.get("model_version", ""),
             "input_masked": res.get("masked_input", ""), "pred": res.get("label", ""), "confidence": res.get("confidence", ""),
             "feedback_correct": "ya" if correct else "tidak", "corrected_label": corrected_label}, path)
