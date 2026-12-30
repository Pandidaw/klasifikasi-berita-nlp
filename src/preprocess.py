"""
preprocess.py -- preprocessing judul berita bahasa Indonesia untuk klasifikasi kategori.

Urutan langkah:
 1. normalisasi unicode dan tanda kutip
 2. mask_pii       : email dan URL -> _email_, _url_  (nama tokoh publik pada berita TIDAK disamarkan)
 3. lowercase
 4. angka -> _angka_ (nominal, tahun, skor); 'rp' dipertahankan
 5. normalisasi singkatan/bentuk tidak baku (tak/nggak/gak -> tidak, yg -> yang, dst.)
 6. buang tanda baca, tokenisasi spasi
 7. buang stopword, KECUALI negasi dan kata tanya
 8. stemming Sastrawi hanya untuk kolom ablasi (text_stem); kolom utama TIDAK di-stem
"""
import re
import unicodedata
from functools import lru_cache

RE_EMAIL = re.compile(r"[\w\.\-+]+@[\w\-]+(?:\.[\w\-]+)+")
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
RE_NUM = re.compile(r"^\d+(?:[.,]\d+)*$")
RE_PUNCT = re.compile(r"[^a-z0-9_\s]")

SLANG_MAP = {
    "tak": "tidak", "nggak": "tidak", "ga": "tidak", "gak": "tidak", "tdk": "tidak", "enggak": "tidak",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "krn": "karena", "jgn": "jangan",
    "blm": "belum", "udah": "sudah", "udh": "sudah", "sdh": "sudah", "bgt": "banget", "gegara": "gara",
}
NEG = {"tidak", "belum", "bukan", "tanpa", "jangan"}
QUESTION = {"kapan", "dimana", "bagaimana", "berapa", "siapa", "apa", "kenapa", "mengapa", "mana"}
STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "atau", "itu", "ini", "untuk", "dengan", "pada", "adalah", "akan",
    "juga", "saja", "sudah", "telah", "ada", "oleh", "dalam", "agar", "sebagai", "para", "karena", "jadi",
    "sampai", "bisa", "dapat", "lagi", "pun", "lah", "kah", "nya", "sih", "dong", "deh", "nih", "kok",
    "bagi", "hingga", "serta", "namun", "tapi", "pernah", "sedang", "masih", "harus", "boleh", "lebih",
    "sangat", "yaitu", "yakni", "tersebut", "sebuah", "suatu", "mereka", "kami", "kita", "dia", "ia",
    "saya", "anda", "kamu", "se", "ya", "bakal", "usai", "saat", "ketika", "soal", "buat", "bareng",
}
STOPWORDS -= NEG | QUESTION


def mask_pii(text: str) -> str:
    t = RE_EMAIL.sub(" _email_ ", text)
    t = RE_URL.sub(" _url_ ", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_unicode(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    return t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


def tokenize_clean(masked: str):
    t = masked.lower().replace("-", " ").replace("'", "")
    t = RE_PUNCT.sub(lambda m: " " if m.group(0) not in ".," else m.group(0), t)
    toks = []
    for w in t.split():
        w = w.strip(".,")
        if not w:
            continue
        if RE_NUM.match(w):
            w = "_angka_"
        w = SLANG_MAP.get(w, w)
        toks.append(w)
    toks = [w for w in toks if w in NEG or w in QUESTION or w.startswith("_") or w not in STOPWORDS]
    return toks


@lru_cache(maxsize=None)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=None)
def stem_word(w: str) -> str:
    if w.startswith("_") or w.isdigit() or any(ch.isdigit() for ch in w):
        return w
    return _stemmer().stem(w)


def preprocess(text: str):
    """Mengembalikan (teks_tersamarkan, teks_bersih, daftar_token). Tanpa stemming."""
    masked = mask_pii(normalize_unicode(text if isinstance(text, str) else ""))
    toks = tokenize_clean(masked)
    return masked, " ".join(toks), toks


if __name__ == "__main__":
    for s in ["Pajak Barang Impor Online Rp 45.000 Berlaku Akhir Januari",
              "Tak Cuma di RI, Juventus Disebut Tidak Akan Lepas CR7",
              "Positif Corona, Andrea Dian Berbagi Cara Biar Tak Panik",
              "Hubungi redaksi@detik.com atau https://detik.com/x"]:
        print(s, "\n  ->", preprocess(s)[1])
