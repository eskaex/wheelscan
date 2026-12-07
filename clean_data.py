"""
Langkah 2: pembersihan data (preprocessing tingkat foto).

Pemeriksaan pada setiap foto di data/manifest.csv:
  1. Foto rusak / tidak bisa dibuka       -> dibuang
  2. Label di luar 8 kelas / kosong        -> dibuang (setara "missing label")
  3. Foto kosong (hampir satu warna, simpangan baku abu-abu < 3) -> dibuang (outlier foto)
  4. Duplikat persis (hash piksel 128x128 sama):
       - dalam satu split: sisakan satu
       - lintas split: sisakan yang di data latih, buang dari validasi/uji
         (mencegah kebocoran data: foto uji yang sama persis dengan foto latih)

Hasil:
  data/manifest_clean.csv
  results/preprocessing/cleaning.json   (jumlah yang dibuang per alasan)
  results/preprocessing/cleaning.md     (tabel ringkas untuk laporan)
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from features import CLASSES, preprocess

OUT = Path("results/preprocessing")
BLANK_STD = 3.0
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def inspect(path):
    try:
        with Image.open(path) as im:
            im.verify()
        arr = preprocess(Image.open(path))
    except Exception as e:
        return {"ok": False, "error": repr(e)[:120]}
    gray = arr.mean(axis=2)
    return {"ok": True, "hash": hashlib.md5(arr.tobytes()).hexdigest(), "gray_std": float(gray.std())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv("data/manifest.csv")
    if "split" in man and man["split"].isna().any():
        man.loc[man["split"].isna() & (man["dataset"] == "d2"), "split"] = "test"
    n0 = len(man)
    print(f"Memeriksa {n0} foto...")
    info = Parallel(n_jobs=-1, batch_size=128)(delayed(inspect)(p) for p in man["path"])
    man["ok"] = [i["ok"] for i in info]
    man["hash"] = [i.get("hash") for i in info]
    man["gray_std"] = [i.get("gray_std", np.nan) for i in info]

    removed = {}
    reasons = pd.Series("", index=man.index)

    bad = ~man["ok"]
    reasons[bad] = "rusak"
    missing_label = man["label"].isna() | ~man["label"].isin(CLASSES)
    reasons[missing_label & (reasons == "")] = "label tidak valid"
    blank = (man["gray_std"] < BLANK_STD) & (reasons == "")
    reasons[blank] = "foto kosong"

    # duplikat: urutkan supaya baris yang dipertahankan = latih dulu, lalu D1 dulu
    cand = man[reasons == ""].copy()
    cand["_prio"] = cand["split"].map(SPLIT_PRIORITY).fillna(3) * 10 + (cand["dataset"] != "d1")
    cand = cand.sort_values(["hash", "_prio"])
    dup = cand.duplicated("hash", keep="first")
    first_split = cand.groupby("hash")["split"].transform("first")
    cross = dup & (cand["split"] != first_split)
    reasons[cand.index[dup & ~cross]] = "duplikat (split sama)"
    reasons[cand.index[cross]] = "duplikat lintas split (bocor)"

    for r in reasons[reasons != ""].unique():
        removed[r] = int((reasons == r).sum())
    clean = man[reasons == ""].drop(columns=["ok", "hash"]).reset_index(drop=True)
    clean.to_csv("data/manifest_clean.csv", index=False)

    summary = {
        "jumlah_awal": n0,
        "jumlah_akhir": len(clean),
        "dibuang": removed,
        "ambang_foto_kosong_std": BLANK_STD,
        "per_split_akhir": {f"{d}/{s}": int(n) for (d, s), n in clean.groupby(["dataset", "split"]).size().items()},
    }
    (OUT / "cleaning.json").write_text(json.dumps(summary, indent=2))
    lines = ["| Pemeriksaan | Jumlah dibuang |", "|---|---|"]
    for r in ["rusak", "label tidak valid", "foto kosong", "duplikat (split sama)", "duplikat lintas split (bocor)"]:
        lines.append(f"| {r} | {removed.get(r, 0)} |")
    lines.append(f"| **Total** | **{n0 - len(clean)}** dari {n0} |")
    (OUT / "cleaning.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nTersisa {len(clean)} foto -> data/manifest_clean.csv")


if __name__ == "__main__":
    main()
