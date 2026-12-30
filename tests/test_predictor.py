"""Uji dasar pipeline online:  python -m unittest discover -s tests"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import predictor as P


class TestPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = P.NewsClassifier()

    def test_input_kosong_ditolak(self):
        for t in ["", "   ", "\n"]:
            self.assertFalse(self.clf.predict(t)["ok"])

    def test_input_tidak_sesuai_ditolak(self):
        self.assertFalse(self.clf.predict("12345 !!!")["ok"])
        self.assertFalse(self.clf.predict(None)["ok"])
        self.assertFalse(self.clf.predict("a" * 400)["ok"])

    def test_prediksi_normal(self):
        r = self.clf.predict("Timnas Indonesia Menang 2-0 atas Vietnam di Laga Kualifikasi")
        self.assertTrue(r["ok"]); self.assertEqual(r["label"], "sport")
        self.assertAlmostEqual(sum(c for _, c in self.clf.predict("Harga Emas Antam Turun", topk=9)["top"]), 1.0, places=2)

    def test_pii_disamarkan_pada_log(self):
        r = self.clf.predict("Hubungi redaksi@detik.com soal Harga Emas Antam Turun Hari Ini")
        self.assertNotIn("@", r["masked_input"])

    def test_label_map_lengkap(self):
        self.assertEqual(set(self.clf.label_map), {"finance", "food", "health", "hot", "inet", "news", "oto", "sport", "travel"})


if __name__ == "__main__":
    unittest.main()
