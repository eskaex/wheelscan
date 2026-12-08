import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

from features import CLASSES, DISPLAY_EN, DISPLAY_ID
from plotstyle import CLASS_COLOR, MODEL_COLOR, MUTED, setup

RES = Path("results")
OUT = RES / "analysis"
ORDER = ["SVM", "kNN", "Naive Bayes", "CNN"]
TAG = {"SVM": "svm", "kNN": "knn", "Naive Bayes": "nb", "CNN": "cnn"}
SPL = {"val": "Validasi", "test": "Uji Dataset 1", "d2": "Uji Dataset 2"}


def pct(x):
    return f"{100 * x:.1f}%"


def load():
    res, preds = {}, {}
    for m in ORDER:
        j = RES / f"{TAG[m]}.json"
        p = RES / "preds" / f"{TAG[m]}.npz"
        if j.exists():
            res[m] = json.loads(j.read_text())
            if p.exists():
                preds[m] = dict(np.load(p, allow_pickle=True))
    return res, preds


def bootstrap_ci(y, pred, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    present = [c for c in CLASSES if c in set(y)]
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[i], pred[i], labels=present, average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y, pa, pb):
    a_ok, b_ok = pa == y, pb == y
    b01, b10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    if b01 + b10 == 0:
        return b01, b10, 1.0
    return b01, b10, float(binomtest(b01, b01 + b10, 0.5).pvalue)


def pred_of(pr, sp):
    return np.array(CLASSES)[pr[f"{sp}_proba"].argmax(1)]


SIZE_BINS = [(0, 64, "< 64 px"), (64, 128, "64–127 px"), (128, 256, "128–255 px"), (256, np.inf, "≥ 256 px")]
ROAD = {"car", "truck", "bus"}


def object_sizes():
    p = Path("data/manifest_clean.csv")
    if not p.exists():
        p = Path("data/manifest.csv")
    if not p.exists():
        return {}
    man = pd.read_csv(p)
    if not {"orig_w", "orig_h"} <= set(man.columns):
        return {}
    s = np.sqrt(pd.to_numeric(man["orig_w"], errors="coerce") * pd.to_numeric(man["orig_h"], errors="coerce"))
    return dict(zip(man["path"].astype(str), s))


def error_causes(models, preds, best):
    size_of = object_sizes()
    size_err, src_err = {}, {}
    for m in models:
        if m not in preds:
            continue
        pr = preds[m]
        wrong = pred_of(pr, "test") != pr["test_y"]
        sizes = np.array([size_of.get(str(p), np.nan) for p in pr["test_path"]], dtype=float)
        rows = {}
        for lo, hi, name in SIZE_BINS:
            sel = (sizes >= lo) & (sizes < hi)
            if sel.sum() >= 10:
                rows[name] = {"n": int(sel.sum()), "error": float(wrong[sel].mean())}
        if rows:
            size_err[m] = rows
        src_err[m] = {"Uji Dataset 1 (foto jalanan)": float(wrong.mean())}
        if "d2_y" in pr:
            src_err[m]["Uji Dataset 2 (foto satu kendaraan)"] = float((pred_of(pr, "d2") != pr["d2_y"]).mean())
    out = {"size_error": size_err, "source_error": src_err}
    if best in preds:
        y = preds[best]["test_y"]
        p = pred_of(preds[best], "test")
        wrong = p != y
        if wrong.any():
            within = np.array([a in ROAD and b in ROAD for a, b in zip(y[wrong], p[wrong])])
            out["n_wrong"] = int(wrong.sum())
            out["similar_share"] = float(within.mean())

    if not size_err and not src_err:
        return out
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ms = [m for m in models if m in src_err]
    w = 0.8 / max(1, len(ms))
    names = [b[2] for b in SIZE_BINS if any(b[2] in size_err.get(m, {}) for m in ms)]
    for i, m in enumerate(ms):
        xs = np.arange(len(names)) + (i - (len(ms) - 1) / 2) * w
        ys = [size_err.get(m, {}).get(n, {}).get("error", np.nan) for n in names]
        axes[0].bar(xs, ys, w * 0.88, color=MODEL_COLOR[m], label=m)
    if names:
        ns = [max(size_err[m][n]["n"] for m in ms if n in size_err.get(m, {})) for n in names]
        axes[0].set_xticks(range(len(names)), [f"{n}\n(n={k})" for n, k in zip(names, ns)])
    axes[0].set_ylabel("Tingkat kesalahan")
    axes[0].set_title("Kesalahan per ukuran kotak asli (uji Dataset 1)")
    axes[0].legend(fontsize=8)
    srcs = list(dict.fromkeys(s for m in ms for s in src_err[m]))
    for i, m in enumerate(ms):
        xs = np.arange(len(srcs)) + (i - (len(ms) - 1) / 2) * w
        axes[1].bar(xs, [src_err[m].get(s, np.nan) for s in srcs], w * 0.88, color=MODEL_COLOR[m], label=m)
    axes[1].set_xticks(range(len(srcs)), [s.replace(" (", "\n(") for s in srcs])
    axes[1].set_ylabel("Tingkat kesalahan")
    axes[1].set_title("Kesalahan per sumber foto (latar berbeda)")
    fig.tight_layout()
    fig.savefig(OUT / "08_penyebab_kesalahan.png")
    plt.close(fig)
    return out


def main():
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    res, preds = load()
    models = [m for m in ORDER if m in res]
    if not models:
        raise SystemExit("Belum ada hasil training.")
    classic = [m for m in models if m != "CNN"]
    if not classic:
        raise SystemExit("Belum ada hasil model klasik. Jalankan train_classic.py dulu.")
    best = max(classic, key=lambda m: res[m]["val"]["macro_f1"])
    best_overall = max(models, key=lambda m: res[m]["val"]["macro_f1"])
    A = {"best": best, "best_overall": best_overall, "models": models}

    # tabel metrik lengkap
    rows = []
    ci = {}
    for m in models:
        r = res[m]
        for sp in ("val", "test", "d2"):
            if sp not in r:
                continue
            row = {"Model": m, "Data": SPL[sp], "n": r[sp]["n"], "Accuracy": r[sp]["accuracy"],
                   "Balanced acc": r[sp].get("balanced_accuracy"), "Macro precision": r[sp].get("macro_precision"),
                   "Macro recall": r[sp].get("macro_recall"), "Macro-F1": r[sp]["macro_f1"],
                   "ROC-AUC (OvR)": r[sp].get("roc_auc_ovr")}
            if m in preds and f"{sp}_y" in preds[m]:
                lo, hi = bootstrap_ci(preds[m][f"{sp}_y"], pred_of(preds[m], sp))
                ci[(m, sp)] = (lo, hi)
                row["Macro-F1 CI95%"] = f"{lo:.3f}–{hi:.3f}"
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "tabel_metrik.csv", index=False)
    (OUT / "tabel_metrik.md").write_text(tab.to_markdown(index=False, floatfmt=".4f"))

    # metrik utama
    splits = [sp for sp in ("val", "test", "d2") if any(sp in res[m] for m in models)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        xs, ys, err = [], [], []
        for j, sp in enumerate(splits):
            if sp in res[m]:
                v = res[m][sp]["macro_f1"]
                xs.append(j + (i - (len(models) - 1) / 2) * w)
                ys.append(v)
                lo, hi = ci.get((m, sp), (v, v))
                err.append([v - lo, hi - v])
        ax.bar(xs, ys, w * 0.88, color=MODEL_COLOR[m],
               label=m + (" (aplikasi)" if m == best else " (pembanding)" if m == "CNN" else ""))
        ax.errorbar(xs, ys, yerr=np.array(err).T, fmt="none", ecolor="#1f1f1f", elinewidth=1, capsize=3)
        for x, v, e in zip(xs, ys, err):
            ax.text(x, v + e[1] + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(splits)), [SPL[s] for s in splits])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Perbandingan model (garis = interval kepercayaan 95% bootstrap)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(OUT / "01_metrik_utama.png")
    plt.close(fig)

    # F1 per kelas
    fig, ax = plt.subplots(figsize=(11, 4.2))
    per_class = {}
    for i, m in enumerate(models):
        rep = res[m]["test"]["report"]
        f = [rep.get(c, {}).get("f1-score", np.nan) for c in CLASSES]
        per_class[m] = dict(zip(CLASSES, f))
        ax.bar(np.arange(len(CLASSES)) + (i - (len(models) - 1) / 2) * w, f, w * 0.88,
               color=MODEL_COLOR[m], label=m)
    ax.set_xticks(range(len(CLASSES)), [f"{DISPLAY_EN[c]}\n{DISPLAY_ID[c]}" for c in CLASSES])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("F1 per kelas pada uji Dataset 1")
    ax.legend(ncol=4)
    fig.savefig(OUT / "02_f1_per_kelas.png")
    plt.close(fig)
    bc = per_class[best]
    A["best_class_easiest"] = max(bc, key=lambda c: -1 if np.isnan(bc[c]) else bc[c])
    A["best_class_hardest"] = min(bc, key=lambda c: 2 if np.isnan(bc[c]) else bc[c])
    A["per_class_f1"] = per_class

    # overfitting
    fig, ax = plt.subplots(figsize=(7, 3.8))
    gap = {}
    for i, m in enumerate(models):
        tr = res[m].get("train", {}).get("macro_f1")
        va = res[m]["val"]["macro_f1"]
        if tr is None:
            continue
        gap[m] = tr - va
        ax.bar([i - 0.18], [tr], 0.34, color=MODEL_COLOR[m], alpha=0.45)
        ax.bar([i + 0.18], [va], 0.34, color=MODEL_COLOR[m])
        ax.text(i - 0.18, tr + 0.01, f"{tr:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.18, va + 0.01, f"{va:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(models)), models)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Latih (pudar) vs validasi (penuh): selisih besar = overfitting")
    fig.savefig(OUT / "03_overfitting.png")
    plt.close(fig)
    A["overfit_gap"] = gap

    # kurva CNN
    if "CNN" in res and res["CNN"].get("history"):
        h = pd.DataFrame(res["CNN"]["history"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        axes[0].plot(h.epoch, h.loss, color=MODEL_COLOR["CNN"])
        axes[0].set_title("Loss latih CNN")
        axes[0].set_xlabel("Epoch")
        if "train_macro_f1" in h:
            axes[1].plot(h.epoch, h.train_macro_f1, color=MODEL_COLOR["CNN"], alpha=0.45, label="Latih")
        axes[1].plot(h.epoch, h.val_macro_f1, color=MODEL_COLOR["CNN"], label="Validasi")
        be = res["CNN"].get("best_epoch")
        if be:
            axes[1].axvline(be, color=MUTED, ls="--", lw=1)
            axes[1].text(be, axes[1].get_ylim()[0], f" epoch terbaik {be}", fontsize=8, va="bottom")
        axes[1].set_title("Macro-F1 CNN per epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(OUT / "04_kurva_cnn.png")
        plt.close(fig)
        A["cnn_best_epoch"] = be
        A["cnn_epochs"] = int(h.epoch.max())

    # tuning
    tun = {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, m in zip(axes, ["SVM", "kNN", "Naive Bayes"]):
        p = RES / "tuning" / f"{TAG[m]}_cv.csv"
        if not p.exists():
            ax.axis("off")
            continue
        cv = pd.read_csv(p)
        tun[m] = {"n_kombinasi": len(cv), "min": float(cv.mean_test_score.min()),
                  "max": float(cv.mean_test_score.max())}
        if "param_seleksi__k" in cv:
            kcol = ["#257de0", "#f47230", "#00b894", "#f2a600"]
            for (k, g), kc in zip(cv.groupby("param_seleksi__k"), kcol):
                g = g.sort_values("mean_test_score", ascending=False).reset_index(drop=True)
                ax.plot(range(1, len(g) + 1), g.mean_test_score, marker="o", ms=4, lw=1.5, color=kc, label=f"k = {k}")
            tun[m]["k_terbaik"] = int(cv.iloc[0]["param_seleksi__k"])
            byk = cv.groupby("param_seleksi__k").mean_test_score.max()
            tun[m]["f1_per_k"] = {int(k): float(v) for k, v in byk.items()}
        ax.set_title(f"{m}: {len(cv)} kombinasi")
        ax.set_xlabel("Peringkat kombinasi parameter lain")
        ax.set_ylabel("Macro-F1 CV")
        ax.legend(fontsize=8)
    fig.suptitle("Hasil GridSearchCV per nilai k (jumlah fitur terpilih)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "05_tuning.png")
    plt.close(fig)
    A["tuning"] = tun

    # salah prediksi + pasangan tertukar
    confused = {}
    if best in preds:
        pr = preds[best]
        y = pr["test_y"]
        pd_ = pred_of(pr, "test")
        conf = pr["test_proba"].max(1)
        wrong = np.where(pd_ != y)[0]
        wrong = wrong[np.argsort(-conf[wrong])][:12]
        if len(wrong):
            cols = 6
            rows_ = int(np.ceil(len(wrong) / cols))
            fig, axes = plt.subplots(rows_, cols, figsize=(2.2 * cols, 2.6 * rows_))
            for ax in np.atleast_1d(axes).ravel():
                ax.axis("off")
            for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
                ax.imshow(Image.open(pr["test_path"][i]))
                ax.set_title(f"asli: {DISPLAY_EN[y[i]]}\ntebak: {DISPLAY_EN[pd_[i]]} {conf[i]:.0%}",
                             fontsize=8, fontweight="normal")
            fig.suptitle(f"Kesalahan {best} dengan keyakinan tertinggi (uji Dataset 1)", fontweight="bold")
            fig.tight_layout()
            fig.savefig(OUT / "06_salah_prediksi.png")
            plt.close(fig)
    for m in models:
        if m not in preds:
            continue
        y = preds[m]["test_y"]
        p = pred_of(preds[m], "test")
        cm = confusion_matrix(y, p, labels=CLASSES)
        np.fill_diagonal(cm, 0)
        flat = [(CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(8) for j in range(8) if cm[i, j]]
        flat.sort(key=lambda t: -t[2])
        confused[m] = flat[:3]
    A["confused"] = confused

    # penyebab kesalahan: ukuran objek, sumber foto, kelas mirip
    A["causes"] = error_causes(models, preds, best)

    # kalibrasi keyakinan
    calib = {}
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    bins = np.linspace(0, 1, 11)
    for m in models:
        if m not in preds:
            continue
        pr = preds[m]
        conf = pr["test_proba"].max(1)
        ok = pred_of(pr, "test") == pr["test_y"]
        xs, ys_ = [], []
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (conf > lo) & (conf <= hi)
            if sel.sum() >= 5:
                xs.append(conf[sel].mean())
                ys_.append(ok[sel].mean())
            if sel.any():
                ece += sel.mean() * abs(conf[sel].mean() - ok[sel].mean())
        calib[m] = {"ece": float(ece), "mean_conf": float(conf.mean()), "acc": float(ok.mean())}
        ax.plot(xs, ys_, marker="o", ms=4, color=MODEL_COLOR[m], label=f"{m} (ECE {ece:.2f})")
    ax.set_xlabel("Keyakinan model")
    ax.set_ylabel("Akurasi sebenarnya")
    ax.set_title("Kalibrasi keyakinan (uji Dataset 1)")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "07_keyakinan.png")
    plt.close(fig)
    A["calibration"] = calib

    # uji signifikansi
    sig = {}
    if best in preds:
        for m in models:
            if m == best or m not in preds:
                continue
            y = preds[best]["test_y"]
            b01, b10, p = mcnemar(y, pred_of(preds[best], "test"), pred_of(preds[m], "test"))
            sig[m] = {"best_benar_lain_salah": b01, "best_salah_lain_benar": b10, "p_value": p}
    A["mcnemar"] = sig
    A["ci"] = {f"{m}|{sp}": v for (m, sp), v in ci.items()}
    A["results"] = {m: {sp: res[m][sp]["macro_f1"] for sp in ("val", "test", "d2") if sp in res[m]}
                    for m in models}
    A["time"] = {m: {"latih_s": res[m]["train_time_s"], "prediksi_ms": res[m].get("predict_ms_per_image"),
                     "ekstraksi_ms": res[m].get("feature_ms_per_image"),
                     "tuning_s": res[m].get("tune_time_s")} for m in models}
    A["params"] = {m: res[m].get("best_params") for m in models}
    write_md(A, tab)
    (OUT / "analysis.json").write_text(json.dumps(A, indent=2, default=str))
    print((OUT / "analysis.md").read_text())


def write_md(A, tab):
    L = []
    a = L.append
    R = A["results"]
    best = A["best"]
    a("# Analisis hasil WheelScan\n")
    a("Semua angka dihitung otomatis oleh `analyze.py` dari hasil training.\n")
    a("## Tabel metrik\n")
    a((OUT / "tabel_metrik.md").read_text())
    a("\n## Model terbaik\n")
    a(f"- Sesuai proposal, model aplikasi dipilih dari model ML klasik (SVM, kNN, Naive Bayes) berdasarkan "
      f"macro-F1 validasi; CNN hanya pembanding. **{best}** memiliki macro-F1 validasi tertinggi di antara "
      f"model klasik ({R[best]['val']:.3f}) sehingga dipasang di aplikasi. Pada uji Dataset 1 nilainya "
      f"{R[best]['test']:.3f}" + (f" dan pada uji Dataset 2 {R[best]['d2']:.3f}." if "d2" in R[best] else "."))
    bo = A.get("best_overall")
    if bo and bo != best:
        a(f"- Secara keseluruhan, {bo} memiliki macro-F1 validasi lebih tinggi ({R[bo]['val']:.3f}), tetapi "
          "tidak dipakai di aplikasi karena perannya sebagai pembanding; hasilnya tetap ditampilkan di "
          "tabel perbandingan aplikasi.")
    ranking = sorted(A["models"], key=lambda m: -R[m]["test"])
    a("- Peringkat macro-F1 uji Dataset 1: " + " > ".join(f"{m} ({R[m]['test']:.3f})" for m in ranking) + ".")
    for m, s in A["mcnemar"].items():
        verdict = "berbeda signifikan" if s["p_value"] < 0.05 else "tidak berbeda signifikan"
        a(f"- Uji McNemar {best} vs {m}: {best} benar saat {m} salah pada {s['best_benar_lain_salah']} foto, "
          f"sebaliknya {s['best_salah_lain_benar']} foto; p = {s['p_value']:.2g}, jadi **{verdict}** (α = 0.05).")
    a("\n## Analisis per model\n")
    cls = [m for m in A["models"] if m != "CNN"]
    if cls:
        bc = max(cls, key=lambda m: R[m]["test"])
        a(f"- Di antara model klasik, **{bc}** terbaik. SVM RBF memisahkan kelas secara non-linear dan "
          "memakai bobot kelas seimbang; kNN sensitif terhadap dimensi tinggi (jarak menjadi kurang bermakna "
          "di ratusan fitur); Naive Bayes mengasumsikan fitur saling independen, padahal EDA menunjukkan "
          "banyak fitur berkorelasi tinggi.")
    if "CNN" in R and cls:
        diff = R["CNN"]["test"] - max(R[m]["test"] for m in cls)
        a(f"- CNN {'unggul' if diff > 0 else 'tertinggal'} {abs(diff):.3f} poin macro-F1 dibanding model klasik "
          "terbaik pada uji Dataset 1. CNN mempelajari fiturnya sendiri dari piksel, sedangkan model klasik "
          "bergantung pada fitur warna/tekstur/bentuk yang dirancang manual.")
    if A.get("cnn_best_epoch"):
        a(f"- CNN mencapai macro-F1 validasi terbaik pada epoch {A['cnn_best_epoch']} dari {A['cnn_epochs']}; "
          "bobot dari epoch itu yang disimpan (training tetap berjalan sampai epoch terakhir). "
          + ("Nilai terbaik muncul menjelang akhir training, jadi epoch yang lebih banyak mungkin masih "
             "menaikkan hasil." if A["cnn_best_epoch"] >= A["cnn_epochs"] - 2 else ""))
    a("\n## Overfitting\n")
    for m, g in A["overfit_gap"].items():
        note = ("wajar untuk kNN dengan bobot jarak (setiap foto latih adalah tetangganya sendiri)"
                if m == "kNN" and g > 0.2 else
                "indikasi overfitting" if g > 0.15 else "masih wajar")
        a(f"- {m}: selisih macro-F1 latih − validasi = {g:.3f} ({note}).")
    a("\n## Tuning hyperparameter\n")
    for m, t in A["tuning"].items():
        s = f"- {m}: {t['n_kombinasi']} kombinasi diuji, macro-F1 CV {t['min']:.3f} sampai {t['max']:.3f}"
        if "f1_per_k" in t:
            s += "; terbaik per k: " + ", ".join(f"k={k}: {v:.3f}" for k, v in t["f1_per_k"].items())
        a(s + f". Parameter terpilih: `{A['params'].get(m)}`.")
    a("\n## Kesalahan yang sering terjadi\n")
    for m, pairs in A["confused"].items():
        if pairs:
            a(f"- {m}: " + "; ".join(f"{DISPLAY_EN[t]} → {DISPLAY_EN[p]} ({n}×)" for t, p, n in pairs) + ".")
    a(f"- Untuk {best}, kelas termudah adalah {DISPLAY_EN[A['best_class_easiest']]} dan tersulit "
      f"{DISPLAY_EN[A['best_class_hardest']]} (`02_f1_per_kelas.png`)."
      + (f" Pasangan yang paling sering tertukar: "
         + ", ".join(f"{DISPLAY_EN[t]} → {DISPLAY_EN[p]}" for t, p, _ in A["confused"].get(best, [])[:2])
         + ". Contoh fotonya ada di `06_salah_prediksi.png`." if A["confused"].get(best) else ""))
    C = A.get("causes", {})
    a("\n### Kemungkinan penyebab kesalahan (`08_penyebab_kesalahan.png`)\n")
    if "similar_share" in C:
        a(f"- **Kelas yang mirip:** {pct(C['similar_share'])} dari {C['n_wrong']} kesalahan {best} pada uji "
          "Dataset 1 terjadi di antara Car, Truck, dan Bus, yang bentuknya sama-sama kotak beroda di jalan.")
    se = C.get("size_error", {}).get(best)
    if se:
        small, big = next(iter(se)), list(se)[-1]
        higher = se[small]["error"] > se[big]["error"]
        a(f"- **Ukuran objek:** kesalahan {best} pada kotak asli {small} adalah {pct(se[small]['error'])} "
          f"(n={se[small]['n']}), sedangkan pada {big} {pct(se[big]['error'])} (n={se[big]['n']}). "
          + ("Objek kecil lebih sering salah karena diperbesar ke 128×128 sehingga buram dan detail bentuknya hilang."
             if higher else "Ukuran objek bukan penyebab utama kesalahan pada model ini."))
    sr = C.get("source_error", {}).get(best)
    if sr and len(sr) > 1:
        (n1, e1), (n2, e2) = list(sr.items())[:2]
        a(f"- **Latar foto:** kesalahan {best} pada {n1} {pct(e1)} dan pada {n2} {pct(e2)}. "
          + ("Tingkat kesalahannya hampir sama, jadi sumber foto (jalanan atau satu kendaraan) bukan pembeda utama "
             "kesalahan model ini. " if abs(e1 - e2) < 0.02 else
             "Potongan foto jalanan memuat latar ramai dan kendaraan yang sering terhalang, sedangkan Dataset 2 "
             "berlatar lebih bersih, sehingga lebih mudah dikenali. " if e1 > e2 else
             "Foto satu kendaraan berlatar bersih ternyata lebih sering salah ditebak model ini. ")
          + "Catatan: Dataset 2 tidak memuat kelas pesawat dan kereta, jadi perbandingan ini tidak sepenuhnya setara.")
    if any("d2" in R[m] for m in A["models"]):
        a("\n## Generalisasi ke sumber data lain\n")
        for m in A["models"]:
            if "d2" in R[m]:
                a(f"- {m}: uji Dataset 1 {R[m]['test']:.3f} vs uji Dataset 2 {R[m]['d2']:.3f} "
                  f"(selisih {R[m]['d2'] - R[m]['test']:+.3f}).")
        a("- Dataset 2 berisi foto satu kendaraan yang lebih jelas. Karena 40% Dataset 2 ikut dilatih, "
          "model sudah mengenal jenis foto ini; 50% sisanya tetap tidak pernah dilihat saat latih.")
    a("\n## Kalibrasi keyakinan\n")
    for m, c in A["calibration"].items():
        a(f"- {m}: rata-rata keyakinan {pct(c['mean_conf'])} vs akurasi {pct(c['acc'])}, ECE {c['ece']:.3f}.")
    a("- ECE (expected calibration error) kecil berarti angka keyakinan di aplikasi bisa dipercaya.")
    if A["calibration"]:
        worst = max(A["calibration"], key=lambda m: A["calibration"][m]["ece"])
        c = A["calibration"][worst]
        kind = "terlalu yakin" if c["mean_conf"] > c["acc"] else "kurang yakin"
        why = (" karena mengasumsikan fitur saling independen, padahal banyak fitur berkorelasi tinggi"
               if worst == "Naive Bayes" and kind == "terlalu yakin" else "")
        a(f"- Kalibrasi terburuk: **{worst}** (ECE {c['ece']:.3f}), {kind}{why}.")
    a("\n## Efisiensi\n")
    for m, t in A["time"].items():
        a(f"- {m}: latih {t['latih_s']} detik"
          + (f", tuning {t['tuning_s']} detik" if t.get("tuning_s") else "")
          + (f", prediksi {t['prediksi_ms']} ms/foto (CPU)" if t.get("prediksi_ms") else "")
          + (f", termasuk ekstraksi fitur {t['ekstraksi_ms']} ms" if t.get("ekstraksi_ms") else "") + ".")
    a("- Waktu prediksi diukur dari file foto sampai probabilitas keluar, satu foto sekali jalan di CPU, "
      "sama seperti di aplikasi. Waktu latih model klasik tidak termasuk ekstraksi fitur tabel latih "
      "(dihitung sekali di `build_features.py`).")
    (OUT / "analysis.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
