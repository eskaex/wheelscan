from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import build_feature_table, load_manifest
from features import feature_group, feature_names

DESC = {
    "warna_hist": "Proporsi piksel pada satu bin histogram HSV (H=warna, S=kepekatan, V=kecerahan)",
    "warna_": "Momen warna kanal HSV: rata-rata, simpangan baku, kemiringan",
    "tekstur_glcm": "Properti GLCM (pola pasangan piksel bertetangga) pada satu arah",
    "tekstur_lbp": "Proporsi pola Local Binary Pattern uniform",
    "bentuk_hog": "Histogram arah gradien (HOG) pada satu sel/blok",
    "tepi_kepadatan": "Proporsi piksel yang merupakan tepi (Canny)",
    "bentuk_hu": "Hu moment invarian dari peta tepi (log)",
}


def describe(name):
    for k, v in DESC.items():
        if name.startswith(k):
            return v
    return ""


def main():
    Path("results").mkdir(exist_ok=True)
    man = load_manifest()
    X = build_feature_table(man)
    names = feature_names()
    assert X.shape[1] == len(names), (X.shape, len(names))

    df = pd.DataFrame(X, columns=names)
    df.insert(0, "label", man["label"].to_numpy())
    df.insert(1, "split", man["split"].to_numpy())
    df.insert(2, "dataset", man["dataset"].to_numpy())
    sample = df.groupby("label", group_keys=False).apply(lambda g: g.head(20))
    sample.to_csv("results/tabel_fitur_contoh.csv", index=False)

    pd.DataFrame({"kolom": names, "kelompok": [feature_group(n) for n in names],
                  "penjelasan": [describe(n) for n in names]}).to_csv("results/kamus_fitur.csv", index=False)

    groups = pd.Series([feature_group(n) for n in names]).value_counts()
    print(f"Tabel fitur: {X.shape[0]} baris x {X.shape[1]} kolom fitur + 1 kolom label")
    print("Kolom per kelompok:", groups.to_dict())
    print("Nilai hilang (NaN):", int(np.isnan(X).sum()), "| Nilai tak hingga:", int(np.isinf(X).sum()))


if __name__ == "__main__":
    main()
