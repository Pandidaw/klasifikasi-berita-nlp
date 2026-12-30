"""
download_data.py -- mengunduh dataset mentah (versi dikunci pada satu commit) dan memverifikasi sha256.

Sumber : https://github.com/ibamibrahim/dataset-judul-berita-indonesia  (Indonesian News Title Dataset, Ibam Ibrahim)
Commit : ec18e5eba504dee934687a85951edc1acae97b92
Isi    : judul berita detik.com (Januari - Juni 2020) + kategori kanal (finance, food, health, hot, inet, news, oto, sport, travel)
Catatan: repositori tidak menyertakan berkas lisensi; konten judul adalah milik detik.com. Dipakai hanya untuk tujuan pendidikan.
"""
import hashlib
import os
import urllib.request

COMMIT = "ec18e5eba504dee934687a85951edc1acae97b92"
URL = f"https://raw.githubusercontent.com/ibamibrahim/dataset-judul-berita-indonesia/{COMMIT}/detik_news_title.csv"
SHA256 = "cf2d5ca4bff1d552ea0edba5119b73d6205b2846bf1f5fed4bbb4385f0352f84"
DEST = "data/raw/detik_news_title.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if not os.path.exists(DEST):
        print("Mengunduh", URL)
        urllib.request.urlretrieve(URL, DEST)
    got = sha256(DEST)
    assert got == SHA256, f"sha256 tidak cocok: {got}"
    print("OK, sha256 cocok:", got)


if __name__ == "__main__":
    main()
