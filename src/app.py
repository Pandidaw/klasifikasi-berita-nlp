"""
app.py -- pipeline ONLINE (aplikasi Streamlit). Jalankan:  streamlit run src/app.py
Memuat model hasil tahap offline (models/current.txt), memvalidasi input, memakai preprocessing yang sama, menampilkan hasil,
mencatat log anonim, dan menerima umpan balik pengguna. Tidak ada fit pada input pengguna.
"""
import os, sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predictor as P

st.set_page_config(page_title="Klasifikasi Kategori Judul Berita", page_icon="📰", layout="centered")


@st.cache_resource
def load(version):
    return P.NewsClassifier(version)


clf = load(P.active_version())
LABELS = sorted(clf.label_map)
DESC = {"finance": "ekonomi dan bisnis", "food": "kuliner", "health": "kesehatan", "hot": "hiburan dan selebritas", "inet": "teknologi dan internet",
        "news": "berita umum", "oto": "otomotif", "sport": "olahraga", "travel": "wisata"}
EXAMPLES = ["Harga Emas Antam Turun Rp 5.000 per Gram Hari Ini", "Timnas Indonesia Menang 2-0 atas Vietnam di Laga Kualifikasi",
            "Tidak Benar Vaksin Menyebabkan Kemandulan, Ini Kata Ahli"]

st.title("📰 Klasifikasi Kategori Judul Berita")
st.caption("Project UAS NLP. Masukkan judul berita berbahasa Indonesia; aplikasi menebak kanal beritanya. "
           f"Model {clf.version}, ambang tidak yakin {clf.threshold:.2f}.")

if "text" not in st.session_state:
    st.session_state["text"] = ""
cols = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(f"Contoh {i + 1}", key=f"ex{i}", help=ex):
        st.session_state["text"] = ex

text = st.text_area("Judul berita", key="text", height=90, placeholder="Contoh: Harga Emas Antam Turun Rp 5.000 per Gram Hari Ini")
if st.button("Klasifikasikan", type="primary"):
    res = clf.predict(text)
    P.log_prediction(res)
    st.session_state["res"] = res
    st.session_state["fb_done"] = False

res = st.session_state.get("res")
if res:
    if not res["ok"]:
        st.error(res["error"])
    else:
        if res["status"] == "tidak_yakin":
            st.warning(f"Model tidak yakin (keyakinan {res['confidence']*100:.0f}% < ambang {clf.threshold*100:.0f}%). "
                       f"Tebakan terbaik: **{res['label']}** ({DESC.get(res['label'], '')}). Periksa kembali atau beri koreksi.")
        else:
            st.success(f"Kategori: **{res['label']}** ({DESC.get(res['label'], '')}) dengan keyakinan {res['confidence']*100:.0f}%")
        if res["warning"]:
            st.info(res["warning"])
        st.write("**Tiga kandidat teratas**")
        st.bar_chart(pd.DataFrame({"keyakinan": [c for _, c in res["top"]]}, index=[l for l, _ in res["top"]]), horizontal=True, height=140)
        if res["terms"]:
            st.write("**Kata yang paling mendukung prediksi:** " + ", ".join(f"`{t}`" for t, _ in res["terms"]))
        st.caption(f"Waktu respons {res['latency_ms']:.1f} ms | teks setelah preprocessing: `{res['clean_text']}`")

        st.divider()
        st.write("**Apakah prediksi ini benar?**")
        if st.session_state.get("fb_done"):
            st.success("Terima kasih, umpan balik tercatat.")
        else:
            c1, c2 = st.columns(2)
            if c1.button("✅ Benar"):
                P.log_feedback(res, True); st.session_state["fb_done"] = True; st.rerun()
            fix = c2.selectbox("Jika salah, pilih kategori yang benar", [""] + LABELS, key="fix", label_visibility="visible")
            if c2.button("❌ Kirim koreksi", disabled=not fix):
                P.log_feedback(res, False, fix); st.session_state["fb_done"] = True; st.rerun()

with st.sidebar:
    st.header("Tentang")
    st.write(f"Model: **{clf.version}**")
    st.write("Kategori: " + ", ".join(LABELS))
    st.write("Log dicatat anonim (tanpa identitas pengguna) di `logs/log_demo.csv`.")
    st.write("Aplikasi ini hanya menebak kanal berita berdasarkan judul; hasilnya dapat keliru pada judul yang topiknya tumpang tindih.")
