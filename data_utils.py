"""Fungsi bersama: membaca manifest, pembagian data, dan tabel fitur (dengan cache)."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from features import FEATURE_VERSION, extract_features, preprocess

SPLIT_NAMES = {
    "train": "Latih (D1 + D2)",
    "val": "Validasi (D1 + D2)",
    "test": "Uji Dataset 1",
    "d2": "Uji Dataset 2",
}


def load_manifest():
    """Manifest bersih (hasil clean_data.py); kalau belum ada, manifest mentah."""
    p = Path("data/manifest_clean.csv")
    if not p.exists():
        print("PERINGATAN: data/manifest_clean.csv belum ada, memakai manifest mentah. "
              "Jalankan clean_data.py dulu.")
        p = Path("data/manifest.csv")
    man = pd.read_csv(p)
    if "split" in man and man["split"].isna().any():  # versi lama: Dataset 2 tanpa split
        man.loc[man["split"].isna() & (man["dataset"] == "d2"), "split"] = "test"
    return man


def split_masks(man):
    """Latih/validasi gabungan D1+D2; uji dilaporkan terpisah per dataset."""
    ds, sp = man["dataset"].to_numpy(), man["split"].to_numpy()
    return {
        "train": sp == "train",
        "val": sp == "val",
        "test": (ds == "d1") & (sp == "test"),
        "d2": (ds == "d2") & (sp == "test"),
    }


def _feat(path):
    return extract_features(preprocess(Image.open(path)))


def build_feature_table(man, cache="data/features.npz"):
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if (list(z["paths"]) == list(man["path"])
                and int(z.get("version", -1)) == FEATURE_VERSION):
            print("Memakai tabel fitur tersimpan:", cache)
            return z["X"]
    print(f"Menghitung fitur untuk {len(man)} foto...")
    t = time.time()
    X = Parallel(n_jobs=-1, batch_size=64, verbose=2)(delayed(_feat)(p) for p in man["path"])
    X = np.vstack(X).astype(np.float32)
    print(f"Selesai dalam {(time.time()-t)/60:.1f} menit. Ukuran tabel: {X.shape}")
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, X=X, paths=np.array(man["path"]), version=FEATURE_VERSION)
    return X
