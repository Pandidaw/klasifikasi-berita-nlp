"""
pipeline.py -- Tahap UTS: audit -> pembersihan -> preprocessing -> split tanpa kebocoran -> TF-IDF -> artefak.
Jalankan dari root proyek:  python src/download_data.py && python src/pipeline.py
"""
import json
import os
import random
import sys

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import preprocess, stem_word  # noqa: E402

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
RAW = "data/raw/detik_news_title.csv"
OUT_PROC = "data/corpus_processed.csv"
ART = "artifacts"
os.makedirs(ART, exist_ok=True)
COVID = r"corona|covid|pandemi|psbb|lockdown|karantina"


def audit(df: pd.DataFrame) -> dict:
    t = df["title"].fillna("").astype(str).str.strip()
    words = t.str.split().str.len()
    chars = t.str.len()
    vc = df["category"].value_counts()
    return {
        "n_rows": int(len(df)),
        "n_blank_title": int((t == "").sum()),
        "n_exact_duplicates_title_category": int(df.assign(_t=t.str.lower()).duplicated(["_t", "category"]).sum()),
        "n_unique_titles": int(t.str.lower().nunique()),
        "n_placeholder_url": int((df["url"] == "#").sum()),
        "label_counts": vc.to_dict(),
        "imbalance_ratio_max_min": round(float(vc.max() / vc.min()), 2),
        "date_min": str(pd.to_datetime(df["date"], format="%m/%d/%Y").min().date()),
        "date_max": str(pd.to_datetime(df["date"], format="%m/%d/%Y").max().date()),
        "words": {k: float(v) for k, v in words.describe().round(2).to_dict().items()},
        "chars": {k: float(v) for k, v in chars.describe().round(2).to_dict().items()},
        "pii_in_titles": {"email": int(t.str.contains(r"[\w.\-+]+@[\w\-]+\.[\w.]+").sum()),
                          "url": int(t.str.contains(r"https?://|www\.").sum()),
                          "phone_08": int(t.str.contains(r"(?<!\d)08\d{8,12}(?!\d)").sum()),
                          "digits_16_nik": int(t.str.contains(r"(?<!\d)\d{16}(?!\d)").sum())},
        "covid_related_share_by_label": {c: round(float(g["title"].str.lower().str.contains(COVID).mean()), 3)
                                         for c, g in df.groupby("category")},
        "covid_related_share_all": round(float(df["title"].str.lower().str.contains(COVID).mean()), 3),
    }


def main(verbose=True):
    raw = pd.read_csv(RAW, keep_default_na=False)
    raw["row_id"] = np.arange(len(raw))
    report = {"raw": audit(raw)}

    df = raw.rename(columns={"category": "label", "title": "title_raw"}).copy()
    df["title_raw"] = df["title_raw"].astype(str)
    steps = {}

    blank = df["title_raw"].str.strip() == ""
    steps["drop_blank_title"] = int(blank.sum())
    df = df[~blank]

    df["_key"] = df["title_raw"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    dup = df.duplicated(["_key", "label"], keep="first")
    steps["drop_exact_duplicates_same_label"] = int(dup.sum())
    df = df[~dup]

    nlab = df.groupby("_key")["label"].nunique()
    conflict_keys = set(nlab[nlab > 1].index)
    steps["titles_with_conflicting_labels"] = len(conflict_keys)
    steps["drop_rows_conflicting_labels"] = int(df["_key"].isin(conflict_keys).sum())
    steps["examples_conflicting"] = df[df["_key"].isin(conflict_keys)].sort_values("_key").head(6)[["title_raw", "label"]].values.tolist()
    df = df[~df["_key"].isin(conflict_keys)]

    res = df["title_raw"].map(preprocess)
    df["text_masked"] = res.map(lambda r: r[0])
    df["text_clean"] = res.map(lambda r: r[1])
    df["n_tokens"] = res.map(lambda r: len(r[2]))
    short = df["n_tokens"] < 2
    steps["drop_lt2_tokens_after_cleaning"] = int(short.sum())
    steps["examples_dropped_short"] = df.loc[short, "title_raw"].head(8).tolist()
    df = df[~short]

    same_clean = df.duplicated(["text_clean", "label"], keep="first")
    steps["drop_same_clean_text_same_label"] = int(same_clean.sum())
    df = df[~same_clean]
    nlab2 = df.groupby("text_clean")["label"].nunique()
    bad2 = set(nlab2[nlab2 > 1].index)
    steps["clean_texts_with_conflicting_labels"] = len(bad2)
    steps["drop_rows_clean_conflict"] = int(df["text_clean"].isin(bad2).sum())
    df = df[~df["text_clean"].isin(bad2)].reset_index(drop=True)

    # ablasi stemming (tidak dipakai pada representasi utama)
    df["text_stem"] = df["text_clean"].map(lambda s: " ".join(stem_word(w) for w in s.split()))

    report["cleaning_steps"] = steps
    report["after_cleaning"] = {"n_rows": int(len(df)), "label_counts": df["label"].value_counts().to_dict(),
                                "imbalance_ratio_max_min": round(float(df["label"].value_counts().max() / df["label"].value_counts().min()), 2),
                                "n_unique_clean_texts": int(df["text_clean"].nunique())}

    # ------------------------------------------------ split 80/10/10, grup = teks bersih identik
    df["group_id"] = df["text_clean"].astype("category").cat.codes
    y, groups = df["label"].values, df["group_id"].values
    idx = np.arange(len(df))
    outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    rest_idx, test_idx = next(outer.split(idx, y, groups))
    inner = StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=SEED)
    tr_rel, va_rel = next(inner.split(rest_idx, y[rest_idx], groups[rest_idx]))
    df["split"] = ""
    df.loc[rest_idx[tr_rel], "split"] = "train"
    df.loc[rest_idx[va_rel], "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    gs = {s: set(df.loc[df.split == s, "group_id"]) for s in ["train", "val", "test"]}
    leak = {"train&val": len(gs["train"] & gs["val"]), "train&test": len(gs["train"] & gs["test"]), "val&test": len(gs["val"] & gs["test"])}
    assert sum(leak.values()) == 0, "Kebocoran grup antar split!"
    month = pd.to_datetime(df["date"], format="%m/%d/%Y").dt.to_period("M").astype(str)
    report["split"] = {
        "seed": SEED, "method": "StratifiedGroupKFold(10) lalu StratifiedGroupKFold(9); grup = teks bersih identik",
        "n_groups": int(df["group_id"].nunique()),
        "sizes": df["split"].value_counts().to_dict(),
        "label_dist": pd.crosstab(df["label"], df["split"]).to_dict(),
        "label_share_pct": {s: (df[df.split == s]["label"].value_counts(normalize=True) * 100).round(2).to_dict() for s in ["train", "val", "test"]},
        "month_dist": pd.crosstab(month, df["split"]).to_dict(),
        "group_overlap": leak,
    }
    keep = ["row_id", "date", "label", "title_raw", "text_masked", "text_clean", "text_stem", "n_tokens", "group_id", "split"]
    df[keep].to_csv(OUT_PROC, index=False)
    df[["row_id", "group_id", "label", "split"]].to_csv("data/split_indices.csv", index=False)

    # ------------------------------------------------ TF-IDF (fit hanya pada train)
    labels = sorted(df["label"].unique())
    l2i = {l: i for i, l in enumerate(labels)}
    json.dump(l2i, open(f"{ART}/label2id.json", "w"), indent=2)
    tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), min_df=3, sublinear_tf=True, norm="l2")
    X_tr = vec.fit_transform(tr["text_clean"])
    X_va = vec.transform(va["text_clean"])
    X_te = vec.transform(te["text_clean"])
    ys = {n: np.array([l2i[l] for l in d["label"]]) for n, d in [("train", tr), ("val", va), ("test", te)]}
    for n, X in [("train", X_tr), ("val", X_va), ("test", X_te)]:
        sp.save_npz(f"{ART}/X_{n}_tfidf.npz", X)
        np.save(f"{ART}/y_{n}.npy", ys[n])
    joblib.dump(vec, f"{ART}/tfidf_vectorizer.joblib")
    vocab = vec.get_feature_names_out()
    pd.DataFrame({"term": vocab, "idf": vec.idf_}).sort_values("idf").to_csv(f"{ART}/vocabulary.csv", index=False)
    uni = {f for f in vocab if " " not in f}

    def oov(d):
        toks = [t for s in d["text_clean"] for t in s.split()]
        return float(np.mean([t not in uni for t in toks]))

    report["representation"] = {
        "type": "TF-IDF",
        "params": {"ngram_range": [1, 2], "min_df": 3, "sublinear_tf": True, "norm": "l2", "tokenizer": "split spasi pada text_clean (tanpa stemming)"},
        "vocab_size": int(len(vocab)), "n_unigrams": int(len(uni)), "n_bigrams": int(len(vocab) - len(uni)),
        "shapes": {"train": list(X_tr.shape), "val": list(X_va.shape), "test": list(X_te.shape)},
        "nnz_per_row_train": float(X_tr.getnnz(axis=1).mean()),
        "sparsity_train": float(1 - X_tr.nnz / (X_tr.shape[0] * X_tr.shape[1])),
        "oov_unigram_rate": {"val": oov(va), "test": oov(te)},
        "rows_with_zero_features": {n: int((X.getnnz(axis=1) == 0).sum()) for n, X in [("train", X_tr), ("val", X_va), ("test", X_te)]},
    }
    train_terms = {t for s in tr["text_clean"] for t in s.split()}
    only_eval = sorted({t for s in pd.concat([va, te])["text_clean"] for t in s.split()} - train_terms)
    report["leakage_check"] = {"n_terms_only_in_val_or_test": len(only_eval), "examples": only_eval[:10],
                               "any_in_vocab": bool(any(t in set(vocab) for t in only_eval))}
    report["token_stats"] = {"mean": float(df["n_tokens"].mean()), "max": int(df["n_tokens"].max()),
                             "stem_changes_vocab": int(sum(1 for w in {t for s in df["text_clean"] for t in s.split()} if stem_word(w) != w)),
                             "unique_clean_tokens": int(len({t for s in df["text_clean"] for t in s.split()}))}
    json.dump(report, open(f"{ART}/report_stats.json", "w"), indent=2, ensure_ascii=False)
    if verbose:
        print(json.dumps(report, indent=1, ensure_ascii=False)[:7000])
    return report


if __name__ == "__main__":
    main()
