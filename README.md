# Klasifikasi Kategori Judul Berita Berbahasa Indonesia (UTS dan UAS NLP)

Project individu mata kuliah Pemrosesan Bahasa Alami (MKP04), Informatika, UHN I Gusti Bagus Sugriwa Denpasar.
Input: satu judul berita. Output: salah satu dari 9 kategori kanal (`finance, food, health, hot, inet, news, oto, sport, travel`).
UTS: persiapan data dan TF-IDF. UAS: pelatihan, evaluasi, aplikasi online, log, umpan balik, dan perbaikan model.

## Ringkasan hasil (test UTS, 9.011 judul)
| Model | macro-F1 | accuracy |
|---|---|---|
| v1 baseline: TF-IDF kata + Logistic Regression | 0,8273 | 0,8567 |
| v1 pembanding: TF-IDF kata + Linear SVM terkalibrasi | 0,8379 | 0,8684 |
| **v2 (aktif)**: kata + karakter n-gram + Linear SVM terkalibrasi | **0,8528** | **0,8816** |

Catatan: label adalah kanal tempat berita terbit, sehingga sebagian kesalahan adalah noise label (lihat laporan).

## Pasang dependensi
Python 3.11+ (diuji 3.12.3).
```bash
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Memuat model dan memprediksi (tanpa pelatihan ulang)
Model sudah ada di folder `models/` (ukuran kecil, tidak perlu Git LFS). Versi aktif tertulis di `models/current.txt`.
```bash
python src/predict_cli.py "Harga Emas Antam Turun Rp 5.000 per Gram Hari Ini"
```
Contoh keluaran:
```
model v2 | kategori: finance | keyakinan: 0.93 | status: yakin | 2.1 ms
top-3: [('finance', 0.9275), ('news', 0.0455), ('food', 0.0122)]
kata pendukung: [('harga emas', 0.247), ('antam', 0.18), ('harga', 0.16), ('turun rp', 0.157)]
```
Pada proses Python yang baru, panggilan pertama lebih lambat (12-19 ms) dan seluruh proses CLI memakan sekitar 1,4 detik karena impor library dan pemuatan model; panggilan berikutnya sekitar 2 ms (lihat `results/waktu_respons.csv` dan `results/cold_start.csv`). Pada eksekusi pertama dengan cache disk dingin, waktunya bisa lebih lama.

Dari Python:
```python
import sys; sys.path.insert(0, "src")
import predictor as P
clf = P.NewsClassifier()                    # memuat models/<versi aktif>
print(clf.predict("Timnas Indonesia Menang 2-0 atas Vietnam di Laga Kualifikasi")["label"])   # sport
print(clf.predict("")["error"])             # input kosong ditolak
```

## Menjalankan aplikasi (pipeline online)
```bash
streamlit run src/app.py
```
Aplikasi memvalidasi input (kosong, tanpa huruf, terlalu panjang, terlalu pendek), memakai preprocessing yang sama dengan tahap offline,
menampilkan kategori, tiga kandidat, kata pendukung, waktu respons, status "tidak yakin" bila keyakinan di bawah ambang,
mencatat log anonim ke `logs/log_demo.csv`, dan menerima umpan balik (benar atau koreksi kategori).
Alternatif tanpa web: `notebooks/UAS_online.ipynb`.

## Pipeline offline (membangun ulang model)
Data mentah tidak disertakan (lihat bagian Data dan izin). Urutan:
```bash
python src/download_data.py      # unduh dataset (commit dikunci) + verifikasi sha256
python src/pipeline.py           # UTS: audit, preprocessing, split (seed 42), TF-IDF -> data/ dan artifacts/
python src/train.py              # pencarian konfigurasi (validation saja) -> results/validation_search.csv
python src/experiments.py        # ablasi (validation) dan uji pembagian berdasarkan waktu
python src/train_v1.py           # baseline dan pembanding -> models/v1
python src/evaluate.py v1        # evaluasi test v1, confusion matrix, kesalahan
python src/demo_run.py v1        # sesi online v1: log dan umpan balik (korpus: data_baru/judul_baru.csv)
python src/train_v2.py           # perbaikan: fitur karakter + koreksi umpan balik + ambang -> models/v2
python src/evaluate.py v2
python src/demo_run.py v2 --append
python src/compare_versions.py   # sebelum-sesudah, kasus gagal, waktu respons
```
Uji unit: `python -m unittest discover -s tests`. Notebook ringkasan hasil: `notebooks/UAS_offline.ipynb`.

## Fungsi tiap berkas
| Berkas | Fungsi |
|---|---|
| `models/v1/`, `models/v2/` | `model.joblib` model terlatih; `tfidf.joblib` pembangun fitur (fit pada train); `label_map.json` pemetaan label; `config.json` parameter, seed, versi, ambang; `baseline_logreg.joblib` (hanya v1) |
| `models/current.txt` | versi model yang dimuat tahap online |
| `src/preprocess.py` | aturan preprocessing (penyamaran email/URL, normalisasi, `_angka_`, stopword kecuali negasi dan kata tanya) |
| `src/features.py` | `FeatureBuilder`: TF-IDF kata (dan karakter) dari judul mentah, dipakai identik offline dan online |
| `src/predictor.py` | kelas `NewsClassifier` (validasi, inferensi, penjelasan) dan fungsi log/umpan balik |
| `src/app.py`, `src/predict_cli.py` | aplikasi Streamlit dan prediksi lewat terminal |
| `src/pipeline.py`, `src/download_data.py` | tahap UTS (data dan representasi) |
| `src/train.py`, `src/train_v1.py`, `src/train_v2.py` | pencarian konfigurasi, model v1, model v2 |
| `src/experiments.py`, `src/evaluate.py`, `src/compare_versions.py` | ablasi, evaluasi, perbandingan |
| `data/split_indices.csv` | indeks split (row_id, group_id, label, split; seed 42) |
| `data_baru/judul_baru.csv` | 66 judul uji baru buatan penulis (subset `umpan_balik` dan `uji_baru`) |
| `logs/log_demo.csv` | log anonim prediksi, waktu respons, dan umpan balik |
| `results/` | skor, ablasi, confusion matrix, kesalahan, waktu respons (`hasil_evaluasi_v1.csv`, `hasil_evaluasi_v2.csv`, dll.) |
| `artifacts/` | keluaran UTS: label, statistik, vectorizer UTS, contoh, sampel pemeriksaan label |
| `notebooks/` | `UTS_NLP_Persiapan_Data.ipynb`, `UAS_offline.ipynb`, `UAS_online.ipynb` |

## Versi model
| Versi | Perubahan |
|---|---|
| `v1` | TF-IDF kata 1-2 gram; baseline Logistic Regression (C=10, class_weight balanced) dan pembanding Linear SVM (C=0,5, balanced, kalibrasi sigmoid); terpasang: Linear SVM |
| `v2` (aktif) | tambah TF-IDF n-gram karakter 2-5; tambah 4 koreksi umpan balik ke data latih; ambang "tidak yakin" 0,50 dari validation |

Gunakan tag Git `model-v1` dan `model-v2` (atau commit yang sesuai) untuk menandai versi yang dipakai pada demo.

## Data dan izin
Dataset: *Indonesian News Title Dataset* (Ibam Ibrahim), https://github.com/ibamibrahim/dataset-judul-berita-indonesia, commit
`ec18e5eba504dee934687a85951edc1acae97b92`, sha256 diverifikasi oleh `src/download_data.py`. Repositori sumber tidak mencantumkan lisensi dan
isi judul milik detik.com, sehingga data mentah dan korpus olahan (`corpus_processed.csv`, matriks TF-IDF) **tidak diunggah**; keduanya dibuat ulang
oleh `src/pipeline.py`. Data hanya untuk pembelajaran non-komersial.

## Sumber dan lisensi komponen
Model dilatih sendiri (scikit-learn, BSD-3-Clause); stemmer ablasi PySastrawi (MIT); aplikasi Streamlit (Apache-2.0).
Model tidak berasal dari model pihak ketiga yang sudah dilatih. Log tidak berisi kredensial atau identitas pengguna.

## Bantuan AI
Claude (Anthropic) membantu merancang eksperimen, menulis kode, dan menyusun draf laporan; seluruh angka dihasilkan dari kode di repositori ini
dan dapat dijalankan ulang. Umpan balik pada `logs/log_demo.csv` untuk sesi v1 disimulasikan oleh penulis dengan label harapan dari
`data_baru/judul_baru.csv`, bukan dari pengguna sungguhan.
