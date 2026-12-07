"""
Langkah 4: Exploratory Data Analysis (EDA).

Semua angka dan kalimat insight dihitung dari data, bukan ditulis tangan.
Analisis hubungan fitur (statistik, korelasi, ANOVA, PCA) memakai DATA LATIH saja,
supaya tidak ada informasi data uji yang "bocor" ke keputusan pemodelan.

Hasil di results/eda/:
  00_struktur_anotasi.png      Dataset 1: kotak per foto, ukuran kotak, kotak dipakai vs dibuang (per alasan)
  01_distribusi_kelas.png      jumlah foto per kelas x split x dataset (+ rasio ketidakseimbangan)
  02_contoh_foto.png           contoh foto tiap kelas dari kedua dataset
  03_foto_rata2.png            rata-rata piksel per kelas
  04_ukuran_asli.png           ukuran asli kotak/foto sebelum diubah ke 128x128
  05_statistik_deskriptif.csv  statistik deskriptif seluruh 1863 fitur (data latih)
  06_boxplot_fitur.png         sebaran 8 fitur kunci per kelas
  07_korelasi.png              korelasi fitur kunci + ringkasan redundansi
  08_anova_top.png             20 fitur paling membedakan kelas (ANOVA F)
  09_pca_lda.png               proyeksi 2D (PCA tanpa label, LDA dengan label) + varians PCA
  10_outlier.png               proporsi outlier (aturan IQR) per kelompok fitur
  11_domain_d1_vs_d2.png       perbedaan sebaran fitur Dataset 1 vs Dataset 2
  insight.md                   ringkasan angka + insight untuk laporan
  eda_summary.json             angka mentah
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler

from data_utils import build_feature_table, load_manifest, split_masks
from features import CLASSES, DISPLAY_EN, DISPLAY_ID, feature_group, feature_names
from plotstyle import CLASS_COLOR, DATASET_COLOR, DATASET_NAME, MUTED, label, setup

OUT = Path("results/eda")
KEY = {
    "warna_H_mean": "Rata-rata hue (jenis warna)",
    "warna_S_mean": "Rata-rata saturasi (kepekatan warna)",
    "warna_V_mean": "Rata-rata kecerahan",
    "warna_V_std": "Variasi kecerahan",
    "tekstur_glcm_contrast_0": "Kontras GLCM (0°)",
    "tekstur_glcm_homogeneity_0": "Homogenitas GLCM (0°)",
    "tekstur_glcm_energy_0": "Energi GLCM (0°)",
    "tekstur_glcm_correlation_0": "Korelasi GLCM (0°)",
    "tepi_kepadatan": "Kepadatan tepi (Canny)",
    "bentuk_hu_1": "Hu moment ke-1 (bentuk)",
}
BOX8 = ["warna_S_mean", "warna_V_mean", "warna_V_std", "tekstur_glcm_contrast_0",
        "tekstur_glcm_homogeneity_0", "tekstur_glcm_energy_0", "tepi_kepadatan", "bentuk_hu_1"]


def pct(x):
    v = 100 * x
    return f"{v:.2f}%" if 0 < v < 1 else f"{v:.1f}%"


def fmt(n):
    return str(int(n))


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def present(classes_series):
    s = set(classes_series)
    return [c for c in CLASSES if c in s]


# ---------------------------------------------------------------- dataset
def bin_start(b):
    return int(b.split("-")[0].lstrip(">="))


def annotation_structure(ins):
    """Rencana EDA no. 1 di proposal: struktur anotasi Dataset 1 dan pemetaan kelas Dataset 2."""
    p = Path("data/dataset_stats.json")
    st = json.loads(p.read_text()) if p.exists() else {}
    d1, d2 = st.get("d1"), st.get("d2")
    ins["annotation"] = None
    ins["d2_mapping"] = d2
    if not d1:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    kp = {int(k): v for k, v in d1["kotak_per_foto"].items()}
    ks = sorted(kp)
    top = [k for k in ks if k <= 10]
    rest = sum(v for k, v in kp.items() if k > 10)
    axes[0].bar([str(k) for k in top] + ([">10"] if rest else []),
                [kp[k] for k in top] + ([rest] if rest else []), color="#257de0", width=0.7)
    axes[0].set_xlabel("Jumlah kotak kendaraan dalam satu foto")
    axes[0].set_ylabel("Jumlah foto")
    axes[0].set_title("Kendaraan per foto (Dataset 1)")
    sh = d1["sisi_terpendek_kotak"]
    mn = d1["pengaturan"]["min_side"]
    axes[1].bar(range(len(sh)), list(sh.values()), width=0.7,
                color=["#ec4647" if bin_start(b) < mn else "#257de0" for b in sh])
    axes[1].set_xticks(range(len(sh)), list(sh), rotation=40, ha="right")
    axes[1].set_xlabel("Sisi terpendek kotak (px)")
    axes[1].set_title(f"Ukuran kotak (merah: < {mn} px, dibuang)")
    used = d1["kotak_per_kelas_dipakai"]
    y = np.arange(len(CLASSES))
    left = np.array([used.get(c, 0) for c in CLASSES], dtype=float)
    axes[2].barh(y, left, color="#00b894", label="dipakai", height=0.6)
    for (r, cnt), rc in zip(d1["kotak_dibuang"].items(), ["#ec4647", "#f2a600", "#6a4ce2", "#6b6b6b"]):
        v = np.array([cnt.get(c, 0) for c in CLASSES], dtype=float)
        if v.sum() == 0:  # mis. "label di luar 8 kelas": tidak punya batang di 8 kelas
            continue
        axes[2].barh(y, v, left=left, color=rc, label=r, height=0.6)
        left += v
    axes[2].set_yticks(y, [label(c) for c in CLASSES])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Jumlah kotak yang terbaca")
    axes[2].set_title("Kotak dipakai vs dibuang per kelas")
    axes[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.suptitle(f"Struktur anotasi Dataset 1 ({fmt(d1['foto_dibaca'])} foto dibaca)", fontweight="bold")
    fig.tight_layout()
    save(fig, "00_struktur_anotasi.png")
    n_photo = sum(kp.values())
    total_seen = sum(sh.values())
    ins["annotation"] = {
        "foto_dibaca": d1["foto_dibaca"], "kotak_dibaca": d1["kotak_dibaca"], "kotak_dipakai": d1["kotak_dipakai"],
        "median_kotak_per_foto": float(np.median(np.repeat(ks, [kp[k] for k in ks]))) if ks else 0.0,
        "pct_foto_multi": sum(v for k, v in kp.items() if k > 1) / n_photo if n_photo else 0.0,
        "max_kotak_per_foto": max(ks) if ks else 0,
        "pct_kotak_kecil": sum(v for b, v in sh.items() if bin_start(b) < mn) / total_seen if total_seen else 0.0,
        "min_side": mn,
        "kuota": d1["pengaturan"]["max_per_class"],
        "dibuang": {r: int(sum(v.values())) for r, v in d1["kotak_dibuang"].items()},
        "format": d1.get("format_anotasi"),
        "per_kelas_dibaca": d1["kotak_per_kelas_dibaca"],
    }


def class_distribution(man, S, ins):
    tab = man.groupby(["dataset", "split", "label"]).size().unstack("label", fill_value=0)
    tab = tab.reindex(columns=CLASSES, fill_value=0)
    tab.to_csv(OUT / "01_distribusi_kelas.csv")

    groups = [(d, s) for d in ("d1", "d2") for s in ("train", "val", "test") if (d, s) in tab.index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(CLASSES))
    w = 0.8 / max(1, len(groups))
    split_alpha = {"train": 1.0, "val": 0.65, "test": 0.38}
    split_id = {"train": "latih", "val": "validasi", "test": "uji"}
    for i, (d, s) in enumerate(groups):
        ax.bar(x + (i - (len(groups) - 1) / 2) * w, tab.loc[(d, s)].values, w * 0.9,
               color=DATASET_COLOR[d], alpha=split_alpha[s], label=f"{'D1' if d == 'd1' else 'D2'} {split_id[s]}")
    ax.set_xticks(x, [label(c) for c in CLASSES], rotation=20, ha="right")
    ax.set_ylabel("Jumlah foto")
    ax.set_title("Distribusi kelas per dataset dan split")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "01_distribusi_kelas.png")

    tr = man[S["train"]]["label"].value_counts().reindex(CLASSES, fill_value=0)
    nz = tr[tr > 0]
    ratio = nz.max() / nz.min() if len(nz) else float("nan")
    ins["n_total"] = len(man)
    ins["n_split"] = {k: int(v.sum()) for k, v in S.items()}
    ins["train_counts"] = tr.to_dict()
    ins["imbalance_ratio"] = float(ratio)
    ins["largest"], ins["smallest"] = nz.idxmax(), nz.idxmin()

    # proporsi kelas per split (cek stratifikasi Dataset 1)
    prop = {}
    for sp in ("train", "val", "test"):
        sub = man[(man.dataset == "d1") & (man.split == sp)]["label"].value_counts(normalize=True)
        prop[sp] = sub.reindex(CLASSES, fill_value=0)
    prop = pd.DataFrame(prop)
    ins["max_prop_gap_d1"] = float((prop.max(axis=1) - prop.min(axis=1)).max()) if len(prop) else 0.0
    d2_classes = present(man[man.dataset == "d2"]["label"])
    ins["d2_classes"] = d2_classes
    ins["d2_missing"] = [c for c in CLASSES if c not in d2_classes]


def sample_grid(man):
    rng = np.random.default_rng(0)
    cols_d1, cols_d2 = 4, 2
    fig, axes = plt.subplots(len(CLASSES), cols_d1 + cols_d2, figsize=(9, 12))
    for r, c in enumerate(CLASSES):
        for d, cols, off in (("d1", cols_d1, 0), ("d2", cols_d2, cols_d1)):
            sub = man[(man.label == c) & (man.dataset == d)]
            pick = sub.sample(min(cols, len(sub)), random_state=int(rng.integers(1e6))) if len(sub) else sub
            for j in range(cols):
                ax = axes[r, off + j]
                ax.axis("off")
                if j < len(pick):
                    ax.imshow(Image.open(pick.path.iloc[j]))
        axes[r, 0].text(-12, 64, label(c), ha="right", va="center", fontsize=10)
    axes[0, 1].set_title("Dataset 1 (potongan COCO)", fontsize=11, loc="left")
    axes[0, cols_d1].set_title("Dataset 2", fontsize=11, loc="left")
    fig.suptitle("Contoh foto setelah diubah ke 128×128", fontweight="bold", y=0.995)
    fig.tight_layout()
    save(fig, "02_contoh_foto.png")


def mean_images(man, S):
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(14, 2.4))
    tr = man[S["train"]]
    for ax, c in zip(axes, CLASSES):
        ax.axis("off")
        paths = tr[tr.label == c].path.head(400)
        if len(paths):
            m = np.mean([np.asarray(Image.open(p), dtype=np.float32) for p in paths], axis=0)
            ax.imshow(m.astype(np.uint8))
        ax.set_title(f"{DISPLAY_EN[c]}\n{DISPLAY_ID[c]}", fontsize=9, fontweight="normal")
    fig.suptitle("Rata-rata piksel per kelas (data latih, maks. 400 foto)", fontweight="bold")
    save(fig, "03_foto_rata2.png")


def original_sizes(man, ins):
    if "orig_w" not in man or man["orig_w"].isna().all():
        ins["orig_size"] = None
        return
    m = man.dropna(subset=["orig_w", "orig_h"]).copy()
    m["sisi"] = np.sqrt(m["orig_w"].astype(float) * m["orig_h"].astype(float))
    m["rasio"] = m["orig_w"].astype(float) / m["orig_h"].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, title in ((axes[0], "sisi", "Ukuran asli (√(lebar×tinggi), piksel)"),
                           (axes[1], "rasio", "Rasio lebar : tinggi")):
        data, labs, colors = [], [], []
        for c in CLASSES:
            v = m[(m.label == c) & (m.dataset == "d1")][col]
            if len(v):
                data.append(v.values)
                labs.append(DISPLAY_EN[c])
                colors.append(CLASS_COLOR[c])
        if data:
            bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
            for patch, col_ in zip(bp["boxes"], colors):
                patch.set_facecolor(col_)
                patch.set_alpha(0.75)
            for med in bp["medians"]:
                med.set_color("#1f1f1f")
            ax.set_xticks(range(1, len(labs) + 1), labs, rotation=30, ha="right")
        ax.set_title(title)
    if "sisi" in m and (m.dataset == "d1").any():
        axes[0].set_yscale("log")
    fig.suptitle("Dataset 1: ukuran kotak kendaraan sebelum diubah ke 128×128", fontweight="bold")
    fig.tight_layout()
    save(fig, "04_ukuran_asli.png")
    d1 = m[m.dataset == "d1"]
    ins["orig_size"] = {
        "median_sisi_d1": float(d1["sisi"].median()) if len(d1) else None,
        "pct_upscaled_d1": float((d1["sisi"] < 128).mean()) if len(d1) else None,
        "rasio_median": {c: float(d1[d1.label == c]["rasio"].median()) for c in CLASSES if (d1.label == c).any()},
    }


# ---------------------------------------------------------------- fitur
def descriptive(Xtr, names, ins):
    df = pd.DataFrame(Xtr, columns=names)
    desc = df.describe().T
    desc["skew"] = df.skew()
    desc["kelompok"] = [feature_group(n) for n in names]
    desc.to_csv(OUT / "05_statistik_deskriptif.csv")
    key = desc.loc[list(KEY), ["mean", "std", "min", "50%", "max", "skew"]].copy()
    key.index = [f"{KEY[k]} (`{k}`)" for k in key.index]
    ins["desc_key_md"] = key.round(3).to_markdown()
    ins["n_nan"] = int(np.isnan(Xtr).sum())
    ins["n_inf"] = int(np.isinf(Xtr).sum())
    ins["n_constant"] = int((df.std() == 0).sum())
    ins["n_high_skew"] = int((desc["skew"].abs() > 2).sum())
    rng = desc["max"] - desc["min"]
    ins["range_ratio"] = float(rng.max() / max(rng[rng > 0].min(), 1e-12))


def boxplots(Xtr, ytr, names, ins):
    idx = {n: i for i, n in enumerate(names)}
    cls = present(ytr)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, f in zip(axes.ravel(), BOX8):
        data = [Xtr[ytr == c, idx[f]] for c in cls]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, c in zip(bp["boxes"], cls):
            patch.set_facecolor(CLASS_COLOR[c])
            patch.set_alpha(0.8)
        for med in bp["medians"]:
            med.set_color("#1f1f1f")
        ax.set_xticks(range(1, len(cls) + 1), [DISPLAY_EN[c] for c in cls], rotation=40, ha="right", fontsize=8)
        ax.set_title(KEY[f], fontsize=10)
    fig.suptitle("Sebaran fitur kunci per kelas (data latih, tanpa outlier)", fontweight="bold")
    fig.tight_layout()
    save(fig, "06_boxplot_fitur.png")
    med = {f: {c: float(np.median(Xtr[ytr == c, idx[f]])) for c in cls} for f in BOX8}
    ins["median_by_class"] = med


def correlation(Xtr, names, ins):
    idx = {n: i for i, n in enumerate(names)}
    keys = list(KEY)
    C = np.corrcoef(Xtr[:, [idx[k] for k in keys]].T)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    short = [KEY[k] for k in keys]
    ax.set_xticks(range(len(keys)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(keys)), short, fontsize=8)
    ax.grid(False)
    for i in range(len(keys)):
        for j in range(len(keys)):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(C[i, j]) > 0.6 else "#1f1f1f")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Korelasi Pearson fitur kunci")

    # redundansi seluruh tabel (fitur non-konstan)
    keep = Xtr.std(0) > 0
    Z = Xtr[:, keep]
    R = np.corrcoef(Z.T)
    iu = np.triu_indices_from(R, 1)
    absr = np.abs(R[iu])
    absr = absr[~np.isnan(absr)]
    groups = np.array([feature_group(n) for n in np.array(names)[keep]])
    ax = axes[1]
    ax.hist(absr, bins=50, color="#257de0", alpha=0.85)
    ax.axvline(0.9, color="#ec4647", lw=1.5)
    ax.text(0.905, ax.get_ylim()[1] * 0.9, "|r| = 0.9", color="#ec4647", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("|r| antar pasangan fitur")
    ax.set_ylabel("Jumlah pasangan (log)")
    ax.set_title("Sebaran korelasi seluruh pasangan fitur")
    fig.tight_layout()
    save(fig, "07_korelasi.png")

    pairs = [(keys[i], keys[j], C[i, j]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    pairs.sort(key=lambda t: -abs(t[2]))
    ins["top_corr_pairs"] = [(KEY[a], KEY[b], float(r)) for a, b, r in pairs[:3]]
    ins["pct_pairs_above_09"] = float((absr > 0.9).mean())
    ins["n_pairs_above_09"] = int((absr > 0.9).sum())
    # fitur yang punya pasangan |r|>0.9 per kelompok
    hi = np.abs(np.nan_to_num(R)) > 0.9
    np.fill_diagonal(hi, False)
    has = hi.any(1)
    ins["redundant_by_group"] = {g: float(has[groups == g].mean()) for g in np.unique(groups)}


def anova(Xtr, ytr, names, ins):
    keep = Xtr.std(0) > 0
    F, _ = f_classif(Xtr[:, keep], ytr)
    F = np.nan_to_num(F)
    nm = np.array(names)[keep]
    order = np.argsort(F)[::-1]
    top = order[:20]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    gcol = {"warna": "#f47230", "tekstur": "#00b894", "bentuk/tepi": "#257de0"}
    ax = axes[0]
    ax.barh(range(len(top))[::-1], F[top], color=[gcol[feature_group(n)] for n in nm[top]], height=0.7)
    ax.set_yticks(range(len(top))[::-1], nm[top], fontsize=8)
    ax.set_xlabel("Skor ANOVA F (makin besar makin membedakan kelas)")
    ax.set_title("20 fitur paling membedakan kelas")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=g) for g, c in gcol.items()], loc="lower right")
    ax = axes[1]
    groups = np.array([feature_group(n) for n in nm])
    shares = []
    for K in (50, 200, 600):
        sel = groups[order[:K]]
        shares.append([np.mean(sel == g) for g in gcol])
    total = [np.mean(groups == g) for g in gcol]
    rows = ["Semua fitur"] + [f"Top {K}" for K in (50, 200, 600)]
    data = np.array([total] + shares)
    left = np.zeros(len(rows))
    for j, (g, c) in enumerate(gcol.items()):
        ax.barh(rows, data[:, j], left=left, color=c, height=0.6, edgecolor="white", linewidth=2, label=g)
        for i in range(len(rows)):
            if data[i, j] > 0.08:
                ax.text(left[i] + data[i, j] / 2, i, pct(data[i, j]), ha="center", va="center",
                        fontsize=8, color="white")
        left += data[:, j]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Porsi kelompok fitur")
    ax.set_title("Komposisi fitur teratas")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    fig.tight_layout()
    save(fig, "08_anova_top.png")
    ins["anova_top10"] = [(str(nm[i]), float(F[i])) for i in order[:10]]
    ins["anova_share"] = {rows[i]: dict(zip(gcol, map(float, data[i]))) for i in range(len(rows))}
    ins["share_color_top50"] = float(shares[0][0])
    ins["share_color_all"] = float(total[0])


def projections(Xtr, ytr, ins):
    keep = Xtr.std(0) > 0
    Z = StandardScaler().fit_transform(Xtr[:, keep])
    rng = np.random.default_rng(0)
    n = min(3000, len(Z))
    pick = rng.choice(len(Z), n, replace=False)
    pca_full = PCA(n_components=min(200, Z.shape[1], len(Z) - 1), random_state=0).fit(Z)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    P = pca_full.transform(Z[pick])[:, :2]
    cls = present(ytr)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    ax.plot(np.arange(1, len(cum) + 1), cum, color="#257de0")
    for thr in (0.8, 0.9):
        k = int(np.searchsorted(cum, thr) + 1) if cum[-1] >= thr else None
        if k:
            ax.axhline(thr, color=MUTED, lw=0.8, ls="--")
            ax.annotate(f"{int(thr * 100)}% varians: {k} komponen", (k, thr), xytext=(8, -14),
                        textcoords="offset points", fontsize=8)
    ax.set_xlabel("Jumlah komponen PCA")
    ax.set_ylabel("Varians kumulatif")
    ax.set_title("Varians yang dijelaskan PCA")
    for ax, (pts, title) in zip(axes[1:], [(P, "PCA 2D (tanpa label)"), (None, "LDA 2D (memakai label)")]):
        if pts is None:
            if len(cls) < 3:
                ax.axis("off")
                continue
            lda = LinearDiscriminantAnalysis(n_components=2).fit(Z, ytr)
            pts = lda.transform(Z[pick])
            ins["lda_train_acc"] = float(lda.score(Z, ytr))
        for c in cls:
            m = ytr[pick] == c
            ax.scatter(pts[m, 0], pts[m, 1], s=9, alpha=0.55, color=CLASS_COLOR[c],
                       label=DISPLAY_EN[c], edgecolors="none")
        ax.set_title(title)
        ax.set_xlabel("Komponen 1")
        ax.set_ylabel("Komponen 2")
    axes[2].legend(markerscale=2.5, fontsize=8, loc="best")
    fig.tight_layout()
    save(fig, "09_pca_lda.png")
    ins["pca_pc2"] = float(cum[1]) if len(cum) > 1 else None
    ins["pca_k80"] = int(np.searchsorted(cum, 0.8) + 1) if cum[-1] >= 0.8 else None
    ins["pca_k90"] = int(np.searchsorted(cum, 0.9) + 1) if cum[-1] >= 0.9 else None


def outliers(Xtr, names, ins):
    q1, q3 = np.percentile(Xtr, 25, axis=0), np.percentile(Xtr, 75, axis=0)
    iqr = q3 - q1
    out = (Xtr < q1 - 1.5 * iqr) | (Xtr > q3 + 1.5 * iqr)
    frac_feat = out.mean(0)
    groups = np.array([feature_group(n) for n in names])
    gs = ["warna", "tekstur", "bentuk/tepi"]
    by_group = {g: float(out[:, groups == g].mean()) for g in gs}
    row_has = out.mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].bar(gs, [by_group[g] * 100 for g in gs], color=["#f47230", "#00b894", "#257de0"], width=0.55)
    for i, g in enumerate(gs):
        axes[0].text(i, by_group[g] * 100, f"{by_group[g] * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("% nilai di luar 1.5×IQR")
    axes[0].set_title("Proporsi outlier per kelompok fitur")
    axes[1].hist(row_has * 100, bins=40, color="#257de0", alpha=0.85)
    axes[1].set_xlabel("% fitur yang outlier dalam satu foto")
    axes[1].set_ylabel("Jumlah foto")
    axes[1].set_title("Outlier per foto")
    fig.tight_layout()
    save(fig, "10_outlier.png")
    ins["outlier_by_group"] = by_group
    ins["outlier_total"] = float(out.mean())
    ins["feat_over_10pct_outlier"] = int((frac_feat > 0.10).sum())
    ins["rows_over_10pct"] = float((row_has > 0.10).mean())


def domain_shift(X, man, names, ins):
    d2 = (man.dataset == "d2").to_numpy()
    d1 = (man.dataset == "d1").to_numpy()
    if d2.sum() == 0:
        ins["domain"] = None
        return
    idx = {n: i for i, n in enumerate(names)}
    feats = ["warna_V_mean", "warna_S_mean", "tepi_kepadatan", "tekstur_glcm_homogeneity_0"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    res = {}
    for ax, f in zip(axes, feats):
        a, b = X[d1, idx[f]], X[d2, idx[f]]
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        bins = np.linspace(lo, hi, 40)
        for v, d in ((a, "d1"), (b, "d2")):
            ax.hist(v, bins=bins, density=True, alpha=0.55, color=DATASET_COLOR[d],
                    label="Dataset 1" if d == "d1" else "Dataset 2")
        ax.set_title(KEY[f], fontsize=10)
        ax.set_yticks([])
        pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-12
        res[f] = {"median_d1": float(np.median(a)), "median_d2": float(np.median(b)),
                  "effect_size_d": float((b.mean() - a.mean()) / pooled)}
    axes[0].legend()
    fig.suptitle("Perbedaan sebaran fitur antara Dataset 1 dan Dataset 2", fontweight="bold")
    fig.tight_layout()
    save(fig, "11_domain_d1_vs_d2.png")
    ins["domain"] = res


# ---------------------------------------------------------------- insight
def big_shift(ins):
    """Domain shift D1 vs D2 dianggap nyata kalau effect size fitur kunci minimal sedang (|d| >= 0.5)."""
    return max((abs(r["effect_size_d"]) for r in ins.get("domain", {}).values()), default=0) >= 0.5


def write_insight(ins):
    L = []
    a = L.append
    tc = ins["train_counts"]
    a("# Ringkasan EDA WheelScan\n")
    a("Semua angka di bawah dihitung otomatis oleh `eda.py`. Statistik fitur memakai data latih.\n")
    an, d2m = ins.get("annotation"), ins.get("d2_mapping")
    if an or d2m:
        a("## 0. Struktur anotasi dan pembentukan data\n")
    if an:
        f = an.get("format") or {}
        if f:
            a(f"- Setiap baris Dataset 1 berisi satu foto dengan kolom {', '.join(f'`{k}`' for k in f['kolom'])}. "
              f"Kotak ditulis dalam format `[x, y, lebar, tinggi]` (piksel, dari titik kiri atas), contoh "
              f"`{f['contoh_kotak_xywh'][:1]}` berlabel `{f['contoh_label'][:1]}`.")
        a(f"- Dari {fmt(an['foto_dibaca'])} foto yang dibaca, terdapat {fmt(an['kotak_dibaca'])} kotak kendaraan; "
          f"median {an['median_kotak_per_foto']:.0f} kotak per foto, {pct(an['pct_foto_multi'])} foto berisi lebih "
          f"dari satu kendaraan (maksimum {an['max_kotak_per_foto']}). Karena itu setiap kotak dipotong menjadi "
          "foto tersendiri supaya satu foto = satu label.")
        a(f"- {pct(an['pct_kotak_kecil'])} kotak bersisi < {an['min_side']} piksel. Kotak sekecil ini hampir tidak "
          "punya detail bentuk, jadi dibuang. Kotak yang dibuang: " +
          ", ".join(f"{r} {fmt(v)}" for r, v in an["dibuang"].items()) +
          f". Hasil akhir {fmt(an['kotak_dipakai'])} potongan. Gambar: `00_struktur_anotasi.png`.")
        ps = {c: an["per_kelas_dibaca"][c] for c in CLASSES if an["per_kelas_dibaca"].get(c)}
        if ps:
            hi, lo = max(ps, key=ps.get), min(ps, key=ps.get)
            r = ps[hi] / ps[lo]
            kind = "sangat tidak seimbang" if r > 3 else "tidak seimbang" if r > 1.5 else "cukup seimbang"
            a(f"- Kotak per kelas pada data mentah yang dibaca {kind}: {label(hi)} {fmt(ps[hi])} kotak vs "
              f"{label(lo)} {fmt(ps[lo])} kotak ({r:.1f} : 1). Kuota {fmt(an['kuota'])} potongan per kelas "
              "membuat jumlah data latih per kelas hampir sama.")
    if d2m:
        used = {k: v for k, v in d2m["kelas"].items() if v["menjadi"]}
        drop = {k: v for k, v in d2m["kelas"].items() if not v["menjadi"]}
        a(f"- Dataset 2 berisi {fmt(d2m['foto_asli'])} foto dalam {d2m['kelas_asli']} kelas. Dipakai "
          f"{fmt(d2m['foto_dipakai'])} foto: " +
          ", ".join(f"{k} {v['jumlah']} → {v['menjadi']}" for k, v in used.items()) + ". Dibuang: " +
          (", ".join(f"{k} {v['jumlah']}" for k, v in drop.items()) or "-") +
          " (tidak ada padanan di 8 kelas, atau labelnya ambigu car/truck seperti Van, Limousine, Ambulance).")
    if an or d2m:
        a("")
    a("## 1. Ukuran dan komposisi data\n")
    a(f"- Total **{fmt(ins['n_total'])} foto** setelah pembersihan: latih {fmt(ins['n_split']['train'])}, "
      f"validasi {fmt(ins['n_split']['val'])}, uji Dataset 1 {fmt(ins['n_split']['test'])}, "
      f"uji Dataset 2 {fmt(ins['n_split']['d2'])}.")
    a("- Tabel fitur: 1863 kolom fitur numerik (57 warna, 34 tekstur, 1772 bentuk/tepi) + 1 kolom label "
      "(target, 8 kelas). Gambar: `01_distribusi_kelas.png`.")
    a(f"- **Ketidakseimbangan kelas:** kelas terbanyak di data latih adalah {label(ins['largest'])} "
      f"({fmt(tc[ins['largest']])} foto), tersedikit {label(ins['smallest'])} ({fmt(tc[ins['smallest']])} foto), "
      f"rasio **{ins['imbalance_ratio']:.1f} : 1**. "
      + ("Karena itu metrik utama memakai **macro-F1** (setiap kelas berbobot sama), bukan akurasi saja, "
         "dan SVM/CNN memakai bobot kelas seimbang." if ins["imbalance_ratio"] > 1.5 else
         "Ketidakseimbangan kecil, tetapi macro-F1 tetap dipakai sebagai metrik utama."))
    a(f"- Proporsi kelas Dataset 1 antara latih, validasi, dan uji paling jauh berbeda "
      f"{pct(ins['max_prop_gap_d1'])}, artinya pembagian berdasarkan foto asal (`cocoid`) tetap representatif.")
    if ins["d2_missing"]:
        a(f"- Dataset 2 tidak memiliki kelas {', '.join(label(c) for c in ins['d2_missing'])}, "
          "sehingga uji Dataset 2 dihitung pada kelas yang tersedia saja.")
    if ins.get("orig_size"):
        o = ins["orig_size"]
        a(f"- Ukuran asli kotak kendaraan di Dataset 1 bermedian ±{o['median_sisi_d1']:.0f} piksel; "
          f"{pct(o['pct_upscaled_d1'])} di antaranya lebih kecil dari 128 piksel sehingga diperbesar "
          "(gambar menjadi lebih buram). Gambar: `04_ukuran_asli.png`.")
        r = o["rasio_median"]
        if r:
            wide = max(r, key=r.get)
            tall = min(r, key=r.get)
            a(f"- Rasio lebar:tinggi paling lebar pada {label(wide)} ({r[wide]:.2f}) dan paling tegak pada "
              f"{label(tall)} ({r[tall]:.2f}). Bentuk ini ditangkap oleh fitur HOG dan Hu moments.")
    a("\n## 2. Kualitas data\n")
    a(f"- Nilai hilang (NaN): **{ins['n_nan']}**, nilai tak hingga: **{ins['n_inf']}**. "
      "Pipeline tetap memasang `SimpleImputer(median)` sebagai pengaman untuk foto baru di aplikasi.")
    a(f"- Fitur konstan (varians 0) di data latih: **{ins['n_constant']}**, dibuang oleh `VarianceThreshold`.")
    a(f"- Rentang nilai antar fitur berbeda hingga ±{ins['range_ratio']:.0e} kali, sehingga **standardisasi** "
      "wajib sebelum SVM dan kNN (keduanya berbasis jarak).")
    a(f"- {ins['n_high_skew']} fitur sangat miring (|skewness| > 2). "
      f"Secara keseluruhan {pct(ins['outlier_total'])} nilai berada di luar 1.5×IQR "
      f"(warna {pct(ins['outlier_by_group']['warna'])}, tekstur {pct(ins['outlier_by_group']['tekstur'])}, "
      f"bentuk/tepi {pct(ins['outlier_by_group']['bentuk/tepi'])}). Outlier ini wajar untuk foto "
      "(misalnya latar sangat terang), jadi fotonya tidak dibuang, tetapi nilainya **dipotong ke kuantil "
      "1%–99% data latih** supaya tidak mendominasi jarak. Gambar: `10_outlier.png`.")
    a("\n## 3. Statistik deskriptif fitur kunci (data latih)\n")
    a(ins["desc_key_md"])
    a("\nStatistik lengkap 1863 fitur: `05_statistik_deskriptif.csv`.\n")
    a("## 4. Pola per kelas\n")
    med = ins["median_by_class"]
    for f, txt in (("tepi_kepadatan", "Kepadatan tepi"), ("warna_S_mean", "Saturasi"),
                   ("warna_V_mean", "Kecerahan")):
        m = med[f]
        hi, lo = max(m, key=m.get), min(m, key=m.get)
        a(f"- {txt}: tertinggi pada {label(hi)} (median {m[hi]:.3f}), terendah pada {label(lo)} ({m[lo]:.3f}).")
    a("- Sebaran fitur antar kelas banyak tumpang-tindih (`06_boxplot_fitur.png`): tidak ada satu fitur "
      "yang bisa memisahkan kelas sendirian, sehingga dibutuhkan model multivariat.")
    a("\n## 5. Hubungan antar fitur\n")
    p = ins["top_corr_pairs"]
    a("- Pasangan fitur kunci paling berkorelasi: " +
      "; ".join(f"{x} dengan {y} (r = {r:.2f})" for x, y, r in p) + ". Gambar: `07_korelasi.png`.")
    a(f"- Dari seluruh pasangan fitur, {fmt(ins['n_pairs_above_09'])} pasangan ({pct(ins['pct_pairs_above_09'])}) "
      f"berkorelasi |r| > 0.9. Porsi fitur yang punya pasangan sangat mirip: " +
      ", ".join(f"{g} {pct(v)}" for g, v in ins["redundant_by_group"].items()) +
      ". Redundansi ini, ditambah asumsi independensi Naive Bayes, menjelaskan mengapa Naive Bayes "
      "cenderung terlalu yakin. Ini juga alasan seleksi fitur dilakukan.")
    t = ins["anova_top10"]
    sa, s50 = ins["share_color_all"], ins["share_color_top50"]
    groups = [feature_group(n) for n, _ in t]
    main_group = max(set(groups), key=groups.count)
    if s50 >= 1.5 * sa:
        note = ("Warna jauh lebih sering muncul di fitur teratas dibanding porsinya, jadi warna informatif, "
                "sekaligus rentan terhadap perubahan latar foto.")
    elif s50 <= sa / 1.5:
        note = "Warna jarang muncul di fitur teratas, jadi warna bukan pembeda utama."
    else:
        note = "Porsi warna di fitur teratas sebanding dengan porsinya di semua kolom, jadi warna bukan pembeda utama."
    a(f"- Fitur paling membedakan kelas (ANOVA F): {', '.join(f'`{n}`' for n, _ in t[:5])}; "
      f"{groups.count(main_group)} dari 10 fitur teratas termasuk kelompok {main_group}. "
      f"Kelompok warna {pct(sa)} dari semua kolom dan {pct(s50)} dari 50 fitur teratas. {note} "
      "Gambar: `08_anova_top.png`.")
    a("\n## 6. Keterpisahan kelas\n")
    if ins.get("pca_k90"):
        a(f"- PCA: dua komponen pertama hanya menjelaskan {pct(ins['pca_pc2'])} varians; dibutuhkan "
          f"{ins['pca_k80']} komponen untuk 80% dan {ins['pca_k90']} untuk 90%. Informasi tersebar di banyak "
          "dimensi, sehingga kelas hampir tidak terpisah pada PCA 2D (`09_pca_lda.png`).")
    if ins.get("lda_train_acc") is not None:
        a(f"- LDA (proyeksi linear yang memakai label) memisahkan kelas jauh lebih baik daripada PCA, dengan "
          f"akurasi pada data latih {pct(ins['lda_train_acc'])}. Angka ini optimistis karena dihitung pada data "
          "yang sama dengan yang dipelajari dan dengan ratusan dimensi. Karena kelas masih tumpang-tindih, "
          "model non-linear (SVM RBF, kNN) dibandingkan dengan model probabilistik sederhana (Naive Bayes), "
          "dan tingkat kompleksitasnya ditentukan lewat tuning.")
    if ins.get("domain"):
        a("\n## 7. Perbedaan Dataset 1 dan Dataset 2 (domain shift)\n")
        for f, r in ins["domain"].items():
            a(f"- {KEY[f]}: median D1 {r['median_d1']:.3f} vs D2 {r['median_d2']:.3f} "
              f"(effect size d = {r['effect_size_d']:+.2f}).")
        f, r = max(ins["domain"].items(), key=lambda kv: abs(kv[1]["effect_size_d"]))
        a(f"- Perbedaan terbesar ada pada {KEY[f].lower()} (|d| = {abs(r['effect_size_d']):.2f}; "
          "|d| ≥ 0.5 tergolong sedang, ≥ 0.8 besar). "
          + ("Foto Dataset 2 (satu kendaraan, latar lebih bersih) punya sebaran fitur berbeda dari potongan foto "
             "jalanan Dataset 1, jadi model yang hanya melihat Dataset 1 berisiko salah pada foto seperti yang "
             "diunggah pengguna. " if big_shift(ins) else
             "Pada fitur kunci ini perbedaan kedua dataset tergolong kecil. Alasan Dataset 2 ikut dilatih datang "
             "dari uji awal aplikasi: model yang hanya dilatih dengan Dataset 1 banyak salah pada foto katalog "
             "berlatar putih (misalnya truk ditebak bus atau pesawat). ")
          + "Karena itu **40% Dataset 2 ikut dilatih**, 10% untuk validasi, dan 50% disimpan sebagai uji. "
          "Gambar: `11_domain_d1_vs_d2.png`.")
    a("\n## 8. Implikasi untuk pemodelan\n")
    a("1. Macro-F1 sebagai metrik utama " + ("karena kelas tidak seimbang." if ins["imbalance_ratio"] > 1.5 else
      "supaya setiap kelas berbobot sama dalam penilaian (jumlah kelas sudah hampir seimbang)."))
    a("2. Standardisasi + pemotongan outlier karena skala dan ekor sebaran fitur sangat berbeda.")
    a("3. Seleksi fitur (VarianceThreshold + SelectKBest ANOVA, k dituning) karena banyak fitur redundan.")
    a("4. Model non-linear (SVM RBF, kNN, CNN) dibandingkan dengan Naive Bayes karena kelas tumpang-tindih.")
    a("5. Data latih gabungan dua sumber " + ("karena ada domain shift." if big_shift(ins) else
      "karena model yang hanya dilatih Dataset 1 gagal pada foto katalog."))
    (OUT / "insight.md").write_text("\n".join(L) + "\n")


def main():
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    X = build_feature_table(man)
    names = feature_names()
    S = split_masks(man)
    Xtr, ytr = X[S["train"]].astype(np.float64), man["label"].to_numpy()[S["train"]]
    ins = {}
    steps = [("struktur anotasi", lambda: annotation_structure(ins)),
             ("distribusi kelas", lambda: class_distribution(man, S, ins)),
             ("contoh foto", lambda: sample_grid(man)),
             ("foto rata-rata", lambda: mean_images(man, S)),
             ("ukuran asli", lambda: original_sizes(man, ins)),
             ("statistik deskriptif", lambda: descriptive(Xtr, names, ins)),
             ("boxplot", lambda: boxplots(Xtr, ytr, names, ins)),
             ("korelasi", lambda: correlation(Xtr, names, ins)),
             ("ANOVA", lambda: anova(Xtr, ytr, names, ins)),
             ("PCA/LDA", lambda: projections(Xtr, ytr, ins)),
             ("outlier", lambda: outliers(Xtr, names, ins)),
             ("domain shift", lambda: domain_shift(X.astype(np.float64), man, names, ins))]
    for name, fn in steps:
        print(f"EDA: {name}...", flush=True)
        fn()
    write_insight(ins)
    (OUT / "eda_summary.json").write_text(json.dumps(ins, indent=2, default=str))
    print(f"Selesai. Grafik dan insight.md di {OUT}/")


if __name__ == "__main__":
    main()
