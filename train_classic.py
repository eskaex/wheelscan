import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from data_utils import build_feature_table, load_manifest, split_masks
from evaluation import evaluate_split, save_confusion
from features import CLASSES, QuantileClipper, extract_features, feature_group, feature_names, preprocess
from plotstyle import setup

RESULTS = Path("results")
MODELS = Path("models")
PRE = RESULTS / "preprocessing"


def make_pipeline(clf, k):
    return Pipeline([
        ("imputasi", SimpleImputer(strategy="median")),
        ("outlier", QuantileClipper(0.01, 0.99)),
        ("varian", VarianceThreshold(0.0)),
        ("skala", StandardScaler()),
        ("seleksi", SelectKBest(f_classif, k=k)),
        ("clf", clf),
    ])


def model_specs(svm_kind, ks, n_classes):
    uniform = np.full(n_classes, 1.0 / n_classes)
    if svm_kind == "linear":
        svm = (LinearSVC(class_weight="balanced", dual="auto", max_iter=5000),
               {"clf__C": [0.01, 0.1, 1]},
               lambda p: CalibratedClassifierCV(
                   LinearSVC(class_weight="balanced", dual="auto", max_iter=5000, C=p["clf__C"]), cv=3))
    else:
        svm = (SVC(kernel="rbf", class_weight="balanced"),
               {"clf__C": [1, 10, 30], "clf__gamma": ["scale", 0.0005, 0.001]},
               lambda p: CalibratedClassifierCV(
                   SVC(kernel="rbf", class_weight="balanced", C=p["clf__C"], gamma=p["clf__gamma"]),
                   method="sigmoid", ensemble=False, cv=3))
    specs = {
        "SVM": svm + ("svm",),
        "kNN": (KNeighborsClassifier(),
                {"clf__n_neighbors": [3, 5, 7, 9, 15], "clf__weights": ["uniform", "distance"]},
                lambda p: KNeighborsClassifier(n_neighbors=p["clf__n_neighbors"], weights=p["clf__weights"],
                                               n_jobs=-1),
                "knn"),
        "Naive Bayes": (GaussianNB(),
                        {"clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1], "clf__priors": [None, uniform]},
                        lambda p: GaussianNB(var_smoothing=p["clf__var_smoothing"], priors=p["clf__priors"]),
                        "nb"),
    }
    for v in specs.values():
        v[1]["seleksi__k"] = ks
    return specs


def proba_in_class_order(model, X):
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(CLASSES)))
    for i, c in enumerate(model.classes_):
        out[:, CLASSES.index(c)] = p[:, i]
    return out


def param_str(p):
    out = {}
    for k, v in p.items():
        out[k] = "seragam" if isinstance(v, np.ndarray) else str(v)
    return out


def preprocessing_report(model, Xtr, names, tag):
    """Bukti hasil preprocessing dari pipeline yang sudah di-fit."""
    PRE.mkdir(parents=True, exist_ok=True)
    steps = model.named_steps
    X1 = steps["imputasi"].transform(Xtr)
    frac_out = steps["outlier"].outlier_fraction(X1)
    X2 = steps["outlier"].transform(X1)
    var_keep = steps["varian"].get_support()
    X3 = X2[:, var_keep]
    X4 = steps["skala"].transform(X3)
    sel = steps["seleksi"].get_support()
    names_v = np.array(names)[var_keep]
    chosen = names_v[sel]
    groups = pd.Series([feature_group(n) for n in chosen]).value_counts().to_dict()
    groups_all = pd.Series([feature_group(n) for n in names]).value_counts().to_dict()
    rep = {
        "model": tag,
        "baris_latih": int(len(Xtr)),
        "kolom_awal": int(Xtr.shape[1]),
        "nilai_hilang_diimputasi": int(np.isnan(Xtr).sum()),
        "persen_nilai_dipotong_outlier": round(100 * frac_out, 3),
        "fitur_konstan_dibuang": int((~var_keep).sum()),
        "kolom_setelah_varian": int(var_keep.sum()),
        "k_terpilih": int(sel.sum()),
        "fitur_terpilih_per_kelompok": {g: int(groups.get(g, 0)) for g in ("warna", "tekstur", "bentuk/tepi")},
        "fitur_awal_per_kelompok": {g: int(groups_all.get(g, 0)) for g in ("warna", "tekstur", "bentuk/tepi")},
        "setelah_standardisasi": {"mean_rata2": float(X4.mean(0).mean()), "std_rata2": float(X4.std(0).mean())},
        "contoh_fitur_terpilih": [str(c) for c in chosen[:15]],
    }
    (PRE / f"pipeline_{tag}.json").write_text(json.dumps(rep, indent=2))

    show = [n for n in ("warna_V_mean", "tekstur_glcm_contrast_0", "bentuk_hu_1") if n in names_v]
    idx_v = {n: i for i, n in enumerate(names_v)}
    idx_a = {n: i for i, n in enumerate(names)}
    fig, axes = plt.subplots(2, len(show), figsize=(4.2 * len(show), 5.2))
    axes = np.atleast_2d(axes)
    for j, n in enumerate(show):
        axes[0, j].hist(Xtr[:, idx_a[n]], bins=50, color="#6b6b6b", alpha=0.85)
        axes[0, j].set_title(f"{n}\nsebelum", fontsize=9)
        axes[1, j].hist(X4[:, idx_v[n]], bins=50, color="#257de0", alpha=0.85)
        axes[1, j].set_title("sesudah: outlier dipotong + standardisasi", fontsize=9)
    fig.suptitle("Efek preprocessing pada fitur (data latih)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(PRE / "sebelum_sesudah_preprocessing.png")
    plt.close(fig)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-grid", default="300,600,1000", help="kandidat k SelectKBest, dipisah koma")
    ap.add_argument("--tune-subset", type=int, default=4000, help="ukuran subset untuk GridSearchCV")
    ap.add_argument("--svm", choices=["rbf", "linear"], default="rbf")
    a = ap.parse_args()

    setup()
    for d in (RESULTS, MODELS, PRE, RESULTS / "tuning", RESULTS / "preds"):
        d.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    X = build_feature_table(man)
    y = man["label"].to_numpy()
    names = feature_names()
    S = split_masks(man)
    Xtr, ytr = X[S["train"]], y[S["train"]]
    print("Jumlah baris:", {k: int(v.sum()) for k, v in S.items()})

    n_var = int((np.nan_to_num(Xtr).std(0) > 0).sum())
    ks = sorted({min(int(k), n_var) for k in a.k_grid.split(",")})
    print("Kandidat k:", ks)

    if len(ytr) > a.tune_subset:
        Xs, _, ys, _ = train_test_split(Xtr, ytr, train_size=a.tune_subset, stratify=ytr, random_state=42)
    else:
        Xs, ys = Xtr, ytr

    n_classes = len(np.unique(ys))
    for name, (tune_clf, grid, final_fn, tag) in model_specs(a.svm, ks, n_classes).items():
        print(f"\n=== {name} ===")
        gs = GridSearchCV(make_pipeline(tune_clf, ks[0]), grid, scoring="f1_macro",
                          cv=StratifiedKFold(3, shuffle=True, random_state=42), n_jobs=-1,
                          return_train_score=True)
        t = time.time()
        gs.fit(Xs, ys)
        tune_time = time.time() - t
        bp = gs.best_params_
        print(f"Tuning {tune_time:.0f} dtk | terbaik: {param_str(bp)} | macro-F1 CV: {gs.best_score_:.3f}")
        cv = pd.DataFrame(gs.cv_results_)
        cols = [c for c in cv.columns if c.startswith("param_")] + [
            "mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time", "rank_test_score"]
        cv = cv[cols].sort_values("rank_test_score")
        for c in cv.columns:
            if c.startswith("param_"):
                cv[c] = cv[c].map(lambda v: "seragam" if isinstance(v, np.ndarray) else v)
        cv.to_csv(RESULTS / "tuning" / f"{tag}_cv.csv", index=False)

        model = make_pipeline(final_fn(bp), bp["seleksi__k"])
        t = time.time()
        model.fit(Xtr, ytr)
        train_time = time.time() - t
        print(f"Latih ulang pada {len(ytr)} baris: {train_time:.1f} dtk")

        res = {"model": name, "type": "klasik", "best_params": param_str(bp),
               "cv_macro_f1_subset": round(float(gs.best_score_), 4),
               "cv_macro_f1_std": round(float(gs.cv_results_["std_test_score"][gs.best_index_]), 4),
               "tune_time_s": round(tune_time, 1), "n_grid": int(len(cv)),
               "train_time_s": round(train_time, 2), "n_train": int(len(ytr)),
               "k_best": int(bp["seleksi__k"])}
        preds = {}
        for sp in ("train", "val", "test", "d2"):
            if S[sp].sum() == 0:
                continue
            proba = proba_in_class_order(model, X[S[sp]])
            pred = np.array(CLASSES)[proba.argmax(1)]
            preds[f"{sp}_proba"] = proba
            preds[f"{sp}_y"] = y[S[sp]]
            preds[f"{sp}_path"] = man["path"].to_numpy()[S[sp]]
            if sp == "train":
                res["train"] = {"macro_f1": round(float(f1_score(y[S[sp]], pred, average="macro")), 4)}
                continue
            res[sp] = evaluate_split(y[S[sp]], pred, proba)
            if sp == "test":
                paths = man["path"].to_numpy()[S[sp]][:200]
                t_feat = t_all = 0.0
                for p in paths:
                    t0 = time.time()
                    f = extract_features(preprocess(Image.open(p)))
                    t1 = time.time()
                    model.predict_proba(f[None])
                    t_feat += t1 - t0
                    t_all += time.time() - t0
                res["predict_ms_per_image"] = round(1000 * t_all / len(paths), 3)
                res["feature_ms_per_image"] = round(1000 * t_feat / len(paths), 3)
                save_confusion(y[S[sp]], pred, f"{name} - uji Dataset 1", RESULTS / f"cm_{tag}_test.png")
            if sp == "d2":
                save_confusion(y[S[sp]], pred, f"{name} - uji Dataset 2", RESULTS / f"cm_{tag}_d2.png")
            print(f"  {sp:5s} acc {res[sp]['accuracy']:.3f} | macro-F1 {res[sp]['macro_f1']:.3f}")
        res["preprocessing"] = preprocessing_report(model, Xtr, names, tag)
        np.savez_compressed(RESULTS / "preds" / f"{tag}.npz", **preds)
        joblib.dump(model, MODELS / f"{tag}.joblib", compress=3)
        (RESULTS / f"{tag}.json").write_text(json.dumps(res, indent=2))

    print("\nSelesai. Model di models/, hasil di results/.")


if __name__ == "__main__":
    main()
