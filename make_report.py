import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from features import CLASSES, DISPLAY_EN, DISPLAY_ID

R = Path("results")
OUT = Path("laporan")
PLATFORM = "Kaggle" if Path("/kaggle/working").exists() else "Google Colab"
ANGGOTA = "71241080-Grace Violin;71241085-Samuel Kristos Xavier"
PERAN = ("Dataset dan pembersihan data (prepare_data.py, clean_data.py), EDA (eda.py), "
         "CNN pembanding (train_cnn.py), laporan bab 1-3",
         "Ekstraksi fitur dan preprocessing (features.py, build_features.py), model klasik dan tuning "
         "(train_classic.py), analisis dan deployment (analyze.py, compare.py, app.py), laporan bab 4-9")


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else {}


def demote(md, by=1):
    lines = md.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(("#" * by + l) if re.match(r"^#{1,5} ", l) else l for l in lines)


def fig(path, caption):
    p = Path(path)
    if not p.exists():
        return f"*[Gambar belum tersedia: `{path}`]*\n"
    return f"![{caption}](../{p.as_posix()})\n\n*{caption}*\n"


def fmt(n):
    return str(int(n))


TAGS = {"svm": "SVM", "knn": "kNN", "nb": "Naive Bayes"}
PARAM_NAME = {"seleksi__k": "k fitur", "clf__n_neighbors": "jumlah tetangga", "clf__weights": "bobot",
              "clf__C": "C", "clf__gamma": "gamma", "clf__var_smoothing": "var_smoothing", "clf__priors": "prior"}


def tuning_notes():
    edge, ties = [], []
    for t, m in TAGS.items():
        p = R / "tuning" / f"{t}_cv.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        top = df[df.rank_test_score == df.rank_test_score.min()]
        for c in [c for c in df.columns if c.startswith("param_")]:
            name = PARAM_NAME.get(c[6:], c[6:])
            vals, tv = pd.to_numeric(df[c], errors="coerce"), pd.to_numeric(top[c], errors="coerce")
            if vals.notna().all() and vals.nunique() > 2:
                if (tv == vals.max()).all():
                    edge.append(f"{m}: {name} = {top[c].iloc[0]}, batas atas")
                elif (tv == vals.min()).all():
                    edge.append(f"{m}: {name} = {top[c].iloc[0]}, batas bawah")
            if top[c].astype(str).nunique() > 1:
                ties.append(f"{m}: {name} " + ", ".join(dict.fromkeys(top[c].astype(str))))
    return edge, ties


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judul", default="WheelScan: Klasifikasi Jenis Kendaraan dari Foto dengan "
                                        "Perbandingan SVM, kNN, Naive Bayes, dan CNN")
    ap.add_argument("--anggota", default=ANGGOTA, help='format "NIM-Nama;NIM-Nama"')
    ap.add_argument("--peran", default=";".join(PERAN), help="peran tiap anggota, dipisah ';' (urutan = --anggota)")
    ap.add_argument("--link", default="", help="link aplikasi Streamlit Community Cloud")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    eda = jload(R / "eda" / "eda_summary.json")
    an = jload(R / "analysis" / "analysis.json")
    clean = jload(R / "preprocessing" / "cleaning.json")
    dstat = jload("data/dataset_stats.json")
    pipe = {t: jload(R / "preprocessing" / f"pipeline_{t}.json") for t in ("svm", "knn", "nb")}
    cnn = jload(R / "cnn.json")
    if not an:
        raise SystemExit("results/analysis/analysis.json belum ada. Jalankan analyze.py dulu.")

    members = [m.strip() for m in a.anggota.split(";") if m.strip()] or ["[[ISI: NIM - Nama]]"] * 2
    roles = [r.strip() for r in a.peran.split(";") if r.strip()]
    best = an["best"] 
    Rz = an["results"]
    ns = eda.get("n_split", {})
    link = a.link or "[[ISI: link aplikasi Streamlit]]"
    models = an["models"]
    classic = [m for m in models if m != "CNN"]
    cnn_diff = (Rz["CNN"]["test"] - Rz[best]["test"]) if "CNN" in Rz else None
    imb = eda.get("imbalance_ratio", 0)
    params = {m: p for m, p in an.get("params", {}).items() if p}
    ks = {m: pipe[t].get("k_terpilih") for t, m in TAGS.items() if pipe[t]}
    if len(set(ks.values())) == 1:
        k_reason = ("Jumlah fitur terbaik belum diketahui sebelumnya, jadi ikut dicari GridSearchCV; hasilnya "
                    f"k = {next(iter(ks.values()))} untuk ketiga model")
    else:
        k_reason = ("Jumlah fitur terbaik bisa berbeda per algoritma; hasilnya " +
                    ", ".join(f"{m} k = {k}" for m, k in ks.items()))

    L = []
    w = L.append
    w(f"# {a.judul}\n")
    w("**Final Project Machine Learning**\n")
    w("| No | NIM - Nama |\n|---|---|")
    for i, m in enumerate(members, 1):
        w(f"| {i} | {m} |")
    w("")

    w("## Abstrak\n")
    abs_ = (f"Proyek ini membangun WheelScan, aplikasi web yang menebak jenis kendaraan (8 kelas) dari foto. "
            f"Foto diubah menjadi tabel 1863 fitur warna, tekstur (GLCM, LBP), dan bentuk/tepi (HOG, Canny, "
            f"Hu moments), lalu tiga algoritma klasik (SVM, kNN, Naive Bayes) dibandingkan, dengan CNN buatan "
            f"sendiri sebagai pembanding akhir. Data berasal dari dua dataset Hugging Face "
            f"({fmt(eda.get('n_total', 0))} foto setelah pembersihan). Model klasik terbaik berdasarkan "
            f"macro-F1 validasi adalah **{best}**, dengan macro-F1 {Rz[best]['test']:.3f} pada uji Dataset 1")
    if "d2" in Rz[best]:
        abs_ += f" dan {Rz[best]['d2']:.3f} pada uji Dataset 2"
    if cnn_diff is not None:
        abs_ += (f"; CNN pembanding mencapai {Rz['CNN']['test']:.3f} pada uji Dataset 1 "
                 f"({'unggul' if cnn_diff > 0 else 'tertinggal'} {abs(cnn_diff):.3f})")
    w(abs_ + f". Sesuai proposal, {best} dipasang sebagai aplikasi web Streamlit di Streamlit Community Cloud ({link}), "
      "sedangkan CNN hanya pembanding.\n")

    w("## 1. Pendahuluan\n")
    w("### 1.1 Latar belakang\n")
    w("Pengenalan jenis kendaraan dari foto berguna untuk pemantauan lalu lintas, parkir, dan pendataan "
      "transportasi. Pendekatan utama proyek ini adalah machine learning pada data tabel: foto tidak "
      "dimasukkan mentah ke model, melainkan diolah dulu menjadi tabel angka (satu baris = satu kendaraan, "
      "kolom = fitur warna, tekstur, dan bentuk/tepi, ditambah kolom label). Tiga algoritma klasifikasi "
      "dilatih pada tabel itu lalu dibandingkan, dan CNN yang belajar langsung dari piksel dipakai sebagai "
      "pembanding akhir.\n")
    w("### 1.2 Rumusan masalah\n")
    w("1. Bagaimana mengubah foto kendaraan menjadi data tabel yang dapat dipelajari algoritma klasik?")
    w("2. Algoritma mana (SVM, kNN, Naive Bayes) yang paling akurat pada tabel fitur tersebut, dan "
      "bagaimana perbandingannya dengan CNN?")
    w("3. Seberapa baik model bertahan pada foto dari sumber yang berbeda?\n")
    w("### 1.3 Tujuan\n")
    w("1. Menyusun pipeline ekstraksi 1863 fitur warna, tekstur, dan bentuk/tepi.")
    w("2. Melakukan EDA dan preprocessing yang sesuai karakteristik data.")
    w("3. Melatih dan membandingkan SVM, kNN, dan Naive Bayes pada tabel fitur, dengan CNN sebagai pembanding.")
    w("4. Memasang model ML klasik terbaik sebagai aplikasi web.\n")
    w("### 1.4 Perubahan dari proposal\n")
    w("Yang tetap sama: 8 kelas, dua dataset Hugging Face, fitur warna/tekstur/bentuk, tiga algoritma klasik "
      "(SVM, kNN, Naive Bayes), CNN from scratch sebagai pembanding, aplikasi web Streamlit, dan model aplikasi dipilih dari "
      "model klasik dengan macro-F1 validasi tertinggi"
      + (", serta platform latih Kaggle (GPU T4)" if PLATFORM == "Kaggle" else "") + ". Perubahannya:\n")
    w("| Aspek | Proposal | Pelaksanaan | Alasan |\n|---|---|---|---|")
    for row in [
        ("Pembagian Dataset 2", "60% latih, 40% uji", "40% latih, 10% validasi, 50% uji (bertingkat per kelas)",
         "Validasi juga perlu berisi foto satu kendaraan seperti unggahan pengguna, supaya pemilihan model "
         "tidak hanya berdasarkan potongan foto jalanan; porsi uji diperbesar agar hasil uji Dataset 2 lebih stabil"),
        ("Data validasi", "Hanya Dataset 1", "Dataset 1 + 10% Dataset 2", "Sama dengan baris di atas"),
        ("Pembersihan data", "Tidak dirinci", "Buang foto rusak, label tidak valid, foto kosong, duplikat",
         "Duplikat lintas split membuat nilai uji terlalu optimis (kebocoran data)"),
        ("Nilai hilang dan outlier", "Tidak dirinci", "SimpleImputer(median) dan pemotongan kuantil 1%-99%",
         "EDA menemukan banyak fitur miring dengan nilai ekstrem; imputasi menjaga aplikasi tetap jalan"),
        ("Seleksi fitur", "SelectKBest", "SelectKBest dengan k dituning {300, 600, 1000}", k_reason),
        ("Ruang tuning kNN dan Naive Bayes", "kNN: jumlah tetangga; Naive Bayes: var_smoothing",
         "kNN: + bobot tetangga (seragam/jarak); Naive Bayes: + prior (data/seragam)",
         "Dua opsi ini murah dicoba dan bisa menaikkan macro-F1; terpilih: kNN bobot "
         f"`{params.get('kNN', {}).get('clf__weights', '-')}`, Naive Bayes prior "
         f"`{params.get('Naive Bayes', {}).get('clf__priors', '-')}`"),
        ("Keyakinan SVM", "Tidak dirinci", "CalibratedClassifierCV (Platt scaling)",
         "Menurut dokumentasi scikit-learn, probabilitas SVC(probability=True) bisa tidak konsisten dengan "
         "hasil predict; CalibratedClassifierCV membuat kalibrasinya eksplisit"),
        ("Metrik", "Accuracy, precision, recall, F1, confusion matrix, waktu",
         "Ditambah balanced accuracy, ROC-AUC, CI 95%, uji McNemar, ECE",
         "Menguji apakah selisih antar model bermakna dan apakah angka keyakinan bisa dipercaya"),
    ] + ([("Platform latih", "Kaggle (CNN dilatih dengan GPU Kaggle)", "Google Colab (GPU T4)",
            "Satu notebook untuk seluruh alur")] if PLATFORM != "Kaggle" else []):
        w("| " + " | ".join(row) + " |")
    w("")

    w("## 2. Dataset\n")
    w("### 2.1 Sumber\n")
    w("| | Dataset 1 | Dataset 2 |\n|---|---|---|")
    w("| Nama | `nirmalendu01/vehicle_dataset` (subset `images`) | `aryadytm/vehicle-classification-512x512` |")
    w("| Tautan | https://huggingface.co/datasets/nirmalendu01/vehicle_dataset | "
      "https://huggingface.co/datasets/aryadytm/vehicle-classification-512x512 |")
    w("| Isi | Foto jalanan COCO dengan kotak (bounding box) dan label kendaraan | Foto satu kendaraan 512×512, "
      "label dari nama folder |")
    d2s = dstat.get("d2", {})
    d2sp = d2s.get("foto_per_split_asli") or {"train": 2413, "validation": 320}
    w("| Ukuran asli | ±27.4 ribu foto (±13.5 GB); kotak per kelas: car 43867, boat 10759, truck 9973, "
      "motorcycle 8725, bicycle 7113, bus 6069, airplane 5135, train 4571 | "
      f"{fmt(d2s.get('foto_asli', 2733))} foto, {d2s.get('kelas_asli', 16)} kelas, semuanya 512×512 "
      f"(split bawaan {', '.join(f'{k} {fmt(v)}' for k, v in d2sp.items())}) |")
    w("| Lisensi/catatan | Turunan COCO (lisensi COCO, hanya untuk akademik); tanpa dokumentasi | "
      "Tanpa dataset card; kualitas label diperiksa saat EDA |")
    w("| Peran | Latih, validasi, uji | 40% latih, 10% validasi, 50% uji |")
    w(f"| Kelas | 8 kelas | {', '.join(DISPLAY_EN[c] for c in eda.get('d2_classes', []))} "
      f"(tanpa {', '.join(DISPLAY_EN[c] for c in eda.get('d2_missing', [])) or '-'}) |\n")
    w("### 2.2 Proses pembentukan data\n")
    w("1. Setiap kotak kendaraan di Dataset 1 dipotong (dengan tambahan tepi 8%) menjadi satu foto dengan "
      "satu label. Kotak dengan sisi < 48 piksel dibuang karena terlalu kecil untuk dikenali; maksimal "
      "2 potongan per kelas per foto dan 2500 potongan per kelas, supaya data tidak didominasi mobil.")
    w("2. Dataset 1 dibagi 70/15/15 berdasarkan `cocoid` (ID foto asal), sehingga potongan dari foto yang "
      "sama tidak pernah berada di data latih dan data uji sekaligus (mencegah kebocoran data).")
    w("3. Dataset 2: Taxi digabung ke Car; kelas di luar 8 jenis (mis. Ambulance, Van) dibuang. Dataset 2 "
      "dibagi bertingkat per kelas: 40% latih, 10% validasi, 50% uji.")
    w("4. Semua foto diubah ke 128×128 piksel RGB.\n")
    d1s = dstat.get("d1")
    if d1s:
        w(f"Karena Dataset 1 berukuran 13.5 GB, data dibaca secara streaming sampai kuota tiap kelas terpenuhi: "
          f"{fmt(d1s['foto_dibaca'])} foto dibaca, berisi {fmt(d1s['kotak_dibaca'])} kotak kendaraan, dan "
          f"{fmt(d1s['kotak_dipakai'])} potongan dipakai. Alasan kotak dibuang:\n")
        w("| Alasan | Jumlah kotak |\n|---|---|")
        for r, v in d1s["kotak_dibuang"].items():
            w(f"| {r} | {fmt(sum(v.values()))} |")
        w("")
    if d2s.get("kelas"):
        w("Pemetaan kelas Dataset 2:\n")
        w("| Kelas asli | Jumlah foto | Dipakai sebagai |\n|---|---|---|")
        for k, v in d2s["kelas"].items():
            w(f"| {k} | {fmt(v['jumlah'])} | {v['menjadi'] or 'dibuang'} |")
        w("")
    w(fig("results/eda/00_struktur_anotasi.png", "Gambar 1. Struktur anotasi Dataset 1"))
    w("### 2.3 Ukuran data\n")
    if ns:
        w("| Bagian | Jumlah foto |\n|---|---|")
        names = {"train": "Latih (D1 + D2)", "val": "Validasi (D1 + D2)", "test": "Uji Dataset 1",
                 "d2": "Uji Dataset 2"}
        for k in ("train", "val", "test", "d2"):
            w(f"| {names[k]} | {fmt(ns.get(k, 0))} |")
        w(f"| **Total** | **{fmt(eda.get('n_total', 0))}** |\n")
    w("### 2.4 Atribut dan target\n")
    w("| Kelompok | Kolom | Jumlah | Penjelasan |\n|---|---|---|---|")
    w("| Warna | `warna_hist_{H,S,V}_00..15` | 48 | Histogram 16 bin tiap kanal HSV (proporsi piksel) |")
    w("| Warna | `warna_{H,S,V}_{mean,std,skew}` | 9 | Momen warna: rata-rata, simpangan baku, kemiringan |")
    w("| Tekstur | `tekstur_glcm_<properti>_<arah>` | 24 | GLCM 32 level, jarak 1, arah 0°/45°/90°/135°; "
      "properti contrast, dissimilarity, homogeneity, energy, correlation, ASM |")
    w("| Tekstur | `tekstur_lbp_0..9` | 10 | Histogram Local Binary Pattern uniform (P=8, R=1) |")
    w("| Bentuk/tepi | `bentuk_hog_0000..1763` | 1764 | Histogram of Oriented Gradients (9 arah, sel 16 px, blok 2×2) |")
    w("| Bentuk/tepi | `tepi_kepadatan` | 1 | Proporsi piksel tepi hasil Canny (σ = 1.5) |")
    w("| Bentuk/tepi | `bentuk_hu_1..7` | 7 | Hu moments invarian dari peta tepi (skala log) |")
    w("| **Target** | `label` | 1 | 8 kelas: " + ", ".join(f"{c} ({DISPLAY_ID[c]})" for c in CLASSES) + " |\n")
    w("Kamus lengkap 1863 kolom: `results/kamus_fitur.csv`. Contoh tabel: `results/tabel_fitur_contoh.csv`.\n")
    w(fig("results/eda/02_contoh_foto.png", "Gambar 2. Contoh foto tiap kelas dari kedua dataset"))

    w("## 3. Exploratory Data Analysis\n")
    if (R / "eda" / "insight.md").exists():
        w(demote((R / "eda" / "insight.md").read_text(), 1))
    for f, c in [("01_distribusi_kelas", "Distribusi kelas per dataset dan split"),
                 ("03_foto_rata2", "Rata-rata piksel per kelas"),
                 ("04_ukuran_asli", "Ukuran asli kotak kendaraan"),
                 ("06_boxplot_fitur", "Sebaran fitur kunci per kelas"),
                 ("07_korelasi", "Korelasi antar fitur"),
                 ("08_anova_top", "Fitur paling membedakan kelas (ANOVA F)"),
                 ("09_pca_lda", "Proyeksi PCA dan LDA"),
                 ("10_outlier", "Proporsi outlier"),
                 ("11_domain_d1_vs_d2", "Perbedaan sebaran fitur Dataset 1 vs Dataset 2")]:
        w(fig(f"results/eda/{f}.png", f"Gambar EDA: {c}"))

    w("## 4. Preprocessing\n")
    w("### 4.1 Tahap dan alasannya\n")
    w("| Tahap | Cara | Alasan (dari karakteristik data) |\n|---|---|---|")
    w("| Pembersihan foto | Buang foto rusak, label tidak valid, foto kosong (std abu-abu < 3), duplikat | "
      "Foto rusak/kosong tidak membawa informasi; duplikat lintas split membuat nilai uji terlalu optimis |")
    w("| Resize | 128×128 bilinear, RGB | Ukuran asli sangat bervariasi; fitur HOG butuh ukuran tetap |")
    w("| Ekstraksi fitur | 1863 fitur warna/tekstur/bentuk | Mengubah foto menjadi data tabel |")
    w("| Missing value | `SimpleImputer(median)` | Data latih tidak punya NaN (EDA), tetapi foto baru di aplikasi "
      "bisa menghasilkan nilai tak terdefinisi; median tahan outlier |")
    w("| Outlier | Potong ke kuantil 1%–99% data latih (`QuantileClipper`) | EDA: banyak fitur miring dengan "
      "nilai ekstrem yang wajar (latar sangat terang), jadi foto dipertahankan dan hanya nilainya dibatasi |")
    w("| Fitur konstan | `VarianceThreshold(0)` | Fitur tanpa variasi tidak membedakan kelas |")
    w("| Scaling | `StandardScaler` | Rentang fitur sangat berbeda; SVM dan kNN berbasis jarak |")
    w("| Seleksi fitur | `SelectKBest(ANOVA F)`, k ∈ {300, 600, 1000} dituning | Banyak fitur redundan "
      "(korelasi tinggi), mengurangi dimensi untuk kNN/NB |")
    w("| Encoding label | Teks kelas → indeks 0–7 (urutan tetap) | Classifier butuh target numerik |")
    w("| Ketidakseimbangan | `class_weight='balanced'` (SVM), bobot kelas di loss CNN, opsi prior seragam "
      "(NB), macro-F1 | Jumlah foto per kelas tidak sama |")
    w("| Pembagian data | Berdasarkan foto asal (D1) dan bertingkat per kelas (D2) | Mencegah kebocoran dan "
      "menjaga proporsi kelas |")
    w("| CNN | Normalisasi mean/std per kanal, augmentasi flip/geser/kecerahan | Menstabilkan training dan "
      "menambah variasi |\n")
    w("Semua langkah tabel dibungkus dalam satu `Pipeline` scikit-learn yang di-*fit* hanya pada data latih "
      "(juga di setiap fold GridSearchCV), sehingga tidak ada informasi data validasi/uji yang bocor.\n")
    w("### 4.2 Hasil preprocessing\n")
    if clean:
        w((R / "preprocessing" / "cleaning.md").read_text())
    p = pipe.get("svm") or next((v for v in pipe.values() if v), {})
    if p:
        w(f"\nPada pipeline {p['model'].upper()}: {fmt(p['kolom_awal'])} kolom awal → "
          f"{p['fitur_konstan_dibuang']} fitur konstan dibuang → {fmt(p['kolom_setelah_varian'])} kolom → "
          f"{p['k_terpilih']} fitur terpilih (warna {p['fitur_terpilih_per_kelompok']['warna']}, tekstur "
          f"{p['fitur_terpilih_per_kelompok']['tekstur']}, bentuk/tepi {p['fitur_terpilih_per_kelompok']['bentuk/tepi']}). "
          f"Nilai yang dipotong sebagai outlier: {p['persen_nilai_dipotong_outlier']:.2f}%. Setelah standardisasi, "
          f"rata-rata fitur {p['setelah_standardisasi']['mean_rata2']:.3f} dan simpangan baku "
          f"{p['setelah_standardisasi']['std_rata2']:.3f}.\n")
        w("| Model | k terpilih | Warna | Tekstur | Bentuk/tepi |\n|---|---|---|---|---|")
        for t, v in pipe.items():
            if v:
                g = v["fitur_terpilih_per_kelompok"]
                w(f"| {t.upper()} | {v['k_terpilih']} | {g['warna']} | {g['tekstur']} | {g['bentuk/tepi']} |")
        w("")
    w(fig("results/preprocessing/sebelum_sesudah_preprocessing.png", "Gambar 3. Fitur sebelum dan sesudah preprocessing"))

    w("## 5. Metodologi pemodelan\n")
    w("### 5.1 Algoritma\n")
    w("| Model | Alasan pemilihan | Ruang tuning |\n|---|---|---|")
    w("| SVM (RBF) | Efektif di dimensi tinggi, batas keputusan non-linear (EDA: kelas tumpang-tindih) | "
      "C ∈ {1, 10, 30}, γ ∈ {scale, 0.0005, 0.001}, k |")
    w("| kNN | Sederhana, non-parametrik, menjadi pembanding berbasis kemiripan | k tetangga ∈ {3, 5, 7, 9, 15}, "
      "bobot ∈ {seragam, jarak}, k fitur |")
    w("| Gaussian Naive Bayes | Model probabilistik cepat, baseline | var_smoothing ∈ {1e-9 … 1e-1}, prior ∈ "
      "{data, seragam}, k fitur |")
    w(f"| CNN (from scratch) | Pembanding: belajar fitur langsung dari piksel | 4 blok konvolusi (32–256 kanal), "
      f"AdamW + OneCycle, {cnn.get('epochs', 25)} epoch, simpan epoch dengan val macro-F1 terbaik |\n")
    w("Keyakinan SVM dihitung dengan Platt scaling (`CalibratedClassifierCV`), bukan `SVC(probability=True)` "
      "yang menurut dokumentasi scikit-learn probabilitasnya bisa tidak konsisten dengan hasil `predict`.\n")
    w("### 5.2 Pembagian data dan tuning\n")
    w("- Latih: D1 latih + 40% D2. Validasi: D1 validasi + 10% D2 (untuk memilih model). "
      "Uji: D1 uji dan 50% D2, dilaporkan terpisah dan tidak pernah dipakai saat latih/tuning.")
    w("- Tuning: GridSearchCV 3-fold bertingkat, skor macro-F1, pada subset 4000 baris data latih; "
      "model akhir dilatih ulang pada seluruh data latih.\n")
    w("### 5.3 Metrik\n")
    w("- **Macro-F1 (utama):** rata-rata F1 semua kelas dengan bobot sama, "
      + ("cocok karena kelas tidak seimbang." if imb > 1.5 else
         "sehingga kelas yang sulit (misalnya truk) tidak tertutupi kelas yang mudah."))
    w("- Accuracy, balanced accuracy, macro precision, macro recall, ROC-AUC one-vs-rest.")
    w("- Confusion matrix, F1 per kelas, interval kepercayaan 95% (bootstrap 1000×), uji McNemar, "
      "kalibrasi keyakinan (ECE), waktu latih dan waktu prediksi per foto.")
    w("- Pemilihan model aplikasi: model klasik (SVM, kNN, Naive Bayes) dengan macro-F1 validasi tertinggi, "
      "sesuai proposal. CNN hanya pembanding dan tidak dipasang sebagai model aplikasi.\n")

    w("## 6. Hasil dan analisis\n")
    if (R / "analysis" / "analysis.md").exists():
        w(demote((R / "analysis" / "analysis.md").read_text(), 1))
    for f, c in [("01_metrik_utama", "Perbandingan macro-F1 dengan interval kepercayaan 95%"),
                 ("02_f1_per_kelas", "F1 per kelas"),
                 ("03_overfitting", "Macro-F1 latih vs validasi"),
                 ("04_kurva_cnn", "Kurva belajar CNN"),
                 ("05_tuning", "Hasil GridSearchCV"),
                 ("06_salah_prediksi", "Contoh kesalahan model aplikasi"),
                 ("08_penyebab_kesalahan", "Kesalahan per ukuran objek dan sumber foto"),
                 ("07_keyakinan", "Kalibrasi keyakinan")]:
        w(fig(f"results/analysis/{f}.png", f"Gambar hasil: {c}"))
    for m in models:
        w(fig(f"results/cm_{ {'SVM': 'svm', 'kNN': 'knn', 'Naive Bayes': 'nb', 'CNN': 'cnn'}[m] }_test.png",
              f"Confusion matrix {m} (uji Dataset 1)"))

    w("## 7. Deployment\n")
    w(f"- Aplikasi: **{link}** (Streamlit di Streamlit Community Cloud, gratis, kode dari repo GitHub).")
    w(f"- Model yang dipakai: **{best}** (model klasik dengan macro-F1 validasi tertinggi, sesuai proposal). "
      "Aplikasi juga menampilkan tebakan keempat model, termasuk CNN pembanding.")
    w("- Alur: unggah foto → resize 128×128 → ekstraksi 1863 fitur (kode yang sama dengan training) → "
      "prediksi → tampilkan kelas, keyakinan, tiga kemungkinan teratas model terpilih, dan tabel perbandingan "
      "model. Tiga kemungkinan teratas kNN atau Naive Bayes bisa ditampilkan lewat pilihan model.")
    w("- Versi library di `requirements.txt` dikunci sama dengan saat training agar model joblib bisa dimuat. "
      "Versi Python di Streamlit Community Cloud juga harus sama dengan saat training.")
    w("- File model lebih dari 45 MB (SVM dan kNN menyimpan banyak vektor data latih) dipecah menjadi beberapa "
      "bagian karena batas ukuran file GitHub, lalu disambung lagi saat aplikasi dibuka; isinya identik.")
    w("- CNN pembanding di aplikasi dijalankan dengan NumPy: bobotnya diekspor dari PyTorch (BatchNorm dilebur ke "
      "konvolusi) supaya server gratis tidak perlu memasang PyTorch. Perhitungannya sama dengan model asli.")
    w("- [[ISI: tempel screenshot aplikasi untuk 2–3 foto, termasuk satu foto katalog dan satu foto jalanan]]\n")

    w("## 8. Kesimpulan\n")
    w(f"1. Foto kendaraan berhasil diubah menjadi tabel 1863 fitur; EDA menunjukkan kelas "
      f"{'tidak seimbang' if imb > 1.5 else 'hampir seimbang'} (rasio {imb:.1f}:1), "
      f"{100 * eda.get('pct_pairs_above_09', 0):.1f}% pasangan fitur berkorelasi |r| > 0.9, dan kelas saling "
      "tumpang-tindih, sehingga dipakai macro-F1, seleksi fitur, dan model non-linear.")
    w(f"2. Di antara algoritma klasik, **{best}** memiliki macro-F1 validasi tertinggi ({Rz[best]['val']:.3f}) "
      "dan dipasang di aplikasi. Urutan macro-F1 uji Dataset 1: " +
      " > ".join(f"{m} ({Rz[m]['test']:.3f})" for m in sorted(classic, key=lambda m: -Rz[m]['test'])) + ".")
    if cnn_diff is not None:
        tm = an.get("time", {})
        t_cnn, t_best = tm.get("CNN", {}).get("latih_s"), tm.get(best, {}).get("latih_s")
        w(f"3. CNN pembanding mencapai macro-F1 uji Dataset 1 {Rz['CNN']['test']:.3f}, "
          f"{'unggul' if cnn_diff > 0 else 'tertinggal'} {abs(cnn_diff):.3f} dari {best}"
          + (f", dengan waktu latih {t_cnn} detik (GPU) dibanding {t_best} detik (CPU)" if t_cnn and t_best else "")
          + ". " + ("Fitur yang dipelajari langsung dari piksel lebih kuat daripada fitur buatan tangan. "
                    "Sesuai proposal, CNN tetap hanya pembanding." if cnn_diff > 0 else
                    "Fitur buatan tangan sudah cukup kuat untuk data ini."))
    if "d2" in Rz[best]:
        gap = Rz[best]["d2"] - Rz[best]["test"]
        w(f"4. Pada 50% Dataset 2 yang tidak pernah dilatih, {best} mencapai macro-F1 {Rz[best]['d2']:.3f} "
          f"(uji Dataset 1: {Rz[best]['test']:.3f}). "
          + ("Jadi model juga bekerja pada foto satu kendaraan seperti unggahan pengguna, bukan hanya pada "
             "potongan foto jalanan." if gap >= -0.05 else
             f"Nilainya turun {abs(gap):.3f}, jadi perbedaan gaya foto (domain shift) masih berpengaruh "
             "walaupun sebagian Dataset 2 sudah ikut dilatih."))
    w("")

    w("## 9. Keterbatasan dan saran\n")
    w("- Hanya 8 jenis kendaraan; foto berisi beberapa kendaraan akan ditebak sebagai satu kelas.")
    w("- Fitur buatan tangan (warna, tekstur, bentuk) dihitung dari seluruh foto termasuk latarnya, sehingga "
      "latar dan pencahayaan ikut memengaruhi tebakan.")
    edge, ties = tuning_notes()
    if edge:
        w("- Beberapa parameter terpilih berada di batas rentang yang dicoba (" + "; ".join(edge) +
          "), sehingga nilai terbaiknya mungkin di luar rentang itu dan belum diuji.")
    if ties:
        w("- Beberapa kombinasi tuning memberi skor CV yang sama persis (" + "; ".join(ties) +
          "); GridSearchCV mengambil yang pertama dalam urutan grid, jadi pada rentang itu parameter tersebut "
          "tidak memengaruhi hasil.")
    w("- Dataset 2 tidak memiliki kelas pesawat dan kereta, sehingga uji pada sumber kedua tidak mencakup semua kelas.")
    w("- Banyak potongan Dataset 1 berukuran kecil sehingga buram setelah diperbesar.")
    w("- Pengaruh ikut melatih Dataset 2 tidak diuji terpisah (tidak ada model pembanding yang hanya dilatih "
      "dengan Dataset 1), sehingga besar manfaatnya belum diukur.")
    w("- Saran: deteksi objek sebelum klasifikasi, segmentasi latar, data dari lebih banyak sumber, atau "
      "model pretrained (transfer learning) sebagai pengembangan.\n")

    w("## 10. Pembagian peran\n")
    w("| Anggota | Tanggung jawab | Bukti kontribusi |\n|---|---|---|")
    for i, m in enumerate(members):
        w(f"| {m} | {roles[i] if i < len(roles) else '[[ISI]]'} | [[ISI: file/bagian yang dikerjakan]] |")
    w("\nSemua anggota memahami seluruh alur dan menjawab pertanyaan tentang bagian mana pun.\n")

    w("## Daftar pustaka\n")
    for ref in [
        "nirmalendu01. *vehicle_dataset*. Hugging Face Datasets. https://huggingface.co/datasets/nirmalendu01/vehicle_dataset",
        "aryadytm. *vehicle-classification-512x512*. Hugging Face Datasets. https://huggingface.co/datasets/aryadytm/vehicle-classification-512x512",
        "Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV.",
        "Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural Features for Image Classification. "
        "IEEE Trans. Systems, Man, and Cybernetics, 3(6), 610–621.",
        "Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution Gray-Scale and Rotation Invariant "
        "Texture Classification with Local Binary Patterns. IEEE TPAMI, 24(7), 971–987.",
        "Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR.",
        "Hu, M.-K. (1962). Visual Pattern Recognition by Moment Invariants. IRE Trans. Information Theory, 8(2), 179–187.",
        "Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. Machine Learning, 20, 273–297.",
        "Platt, J. (1999). Probabilistic Outputs for Support Vector Machines. Advances in Large Margin Classifiers.",
        "McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions. "
        "Psychometrika, 12(2), 153–157.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
        "van der Walt, S. et al. (2014). scikit-image: Image Processing in Python. PeerJ, 2, e453.",
    ]:
        w(f"- {ref}")

    md = OUT / "Laporan_WheelScan.md"
    md.write_text("\n".join(L) + "\n")
    print("Tersimpan:", md)

    if shutil.which("pandoc"):
        try:
            subprocess.run(["pandoc", md.name, "-o", "Laporan_WheelScan.docx", "--toc",
                            "--resource-path=.:.."], cwd=OUT, check=True)
            print("Tersimpan:", OUT / "Laporan_WheelScan.docx")
        except subprocess.CalledProcessError as e:
            print("pandoc gagal membuat .docx:", e)
    else:
        print("pandoc tidak ada; .docx dilewati (di Colab/Kaggle: !apt-get install -y pandoc)")

    slides(a, eda, an, clean, pipe, members, link)


def slides(a, eda, an, clean, pipe, members, link):
    Rz, best, models = an["results"], an["best"], an["models"]
    owner = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0]
    sp = [members[k % len(members)] for k in owner]
    imb = eda.get("imbalance_ratio", 0)
    max_d = max((abs(r["effect_size_d"]) for r in eda.get("domain", {}).values()), default=0)
    sa, s50 = eda.get("share_color_all", 0), eda.get("share_color_top50", 0)
    top = [n.split("_")[0] for n, _ in eda.get("anova_top10", [])]
    top = ["bentuk/tepi" if g in ("bentuk", "tepi") else g for g in top]
    main_group = max(set(top), key=top.count) if top else "-"
    color_note = ("Warna informatif tetapi sensitif latar" if s50 >= 1.5 * sa else
                  f"Pembeda utama: {main_group} ({top.count(main_group)} dari 10 fitur ANOVA teratas), bukan warna")
    domain_bullets = (["Sebaran fitur D1 dan D2 berbeda", "Alasan D2 ikut dilatih"] if max_d >= 0.5 else
                      [f"Perbedaan sebaran fitur D1 vs D2 kecil (|d| maks. {max_d:.2f})",
                       "D2 ikut dilatih karena model yang hanya dilatih D1 gagal pada foto katalog"])
    ks = sorted({p.get("k_terpilih") for p in pipe.values() if p})
    S = []
    w = S.append
    w(f"# Kerangka presentasi: {a.judul}\n")
    w("Durasi saran 12–15 menit + demo 3 menit. Pembicara dibagi rata supaya semua anggota terlihat menguasai.\n")
    items = [
        ("Judul dan anggota", ["Judul, nama dan NIM semua anggota"], None),
        ("Masalah dan tujuan", ["Mengenali 8 jenis kendaraan dari foto",
                                "Fokus: ML klasik pada data tabel, CNN sebagai pembanding",
                                "Output: aplikasi web WheelScan"], None),
        ("Dataset", [f"2 sumber Hugging Face, total {fmt(eda.get('n_total', 0))} foto bersih",
                     "D1: potongan kotak dari foto jalanan COCO; D2: foto satu kendaraan",
                     "Split berdasarkan foto asal (anti-bocor); D2 40/10/50",
                     "Target: 8 kelas; atribut: 1863 fitur"], "results/eda/02_contoh_foto.png"),
        ("EDA 1: distribusi dan kualitas", [f"Rasio ketidakseimbangan {eda.get('imbalance_ratio', 0):.1f}:1 → macro-F1",
                                            f"NaN {eda.get('n_nan', 0)}, fitur konstan {eda.get('n_constant', 0)}",
                                            f"Outlier {100 * eda.get('outlier_total', 0):.1f}% nilai (1.5×IQR)"],
         "results/eda/01_distribusi_kelas.png"),
        ("EDA 2: pola fitur", [f"{100 * eda.get('pct_pairs_above_09', 0):.1f}% pasangan fitur |r|>0.9 → seleksi fitur",
                               color_note,
                               "Kelas tumpang-tindih di PCA → model non-linear dibandingkan"],
         "results/eda/08_anova_top.png"),
        ("EDA 3: domain shift", domain_bullets,
         "results/eda/11_domain_d1_vs_d2.png"),
        ("Preprocessing", ["Pembersihan foto: " + (", ".join(f"{k} {v}" for k, v in clean.get("dibuang", {}).items())
                                                   or "tidak ada yang dibuang"),
                           "Imputasi median → potong outlier 1–99% → VarianceThreshold → StandardScaler → SelectKBest",
                           "Semua di-fit pada data latih saja (Pipeline)"],
         "results/preprocessing/sebelum_sesudah_preprocessing.png"),
        ("Model dan tuning", ["SVM RBF, kNN, Gaussian NB + CNN from scratch",
                              "GridSearchCV 3-fold, macro-F1, k fitur ikut dituning",
                              "Parameter terpilih: " + "; ".join(f"{m}: {an['params'].get(m)}" for m in models
                                                                 if m != "CNN")],
         "results/analysis/05_tuning.png"),
        ("Hasil", ["Macro-F1 uji D1: " + ", ".join(f"{m} {Rz[m]['test']:.3f}" for m in models),
                   f"Model aplikasi: {best} (klasik terbaik di validasi); CNN pembanding",
                   "Uji McNemar: " + "; ".join(f"vs {m} p={v['p_value']:.2g}" for m, v in an.get("mcnemar", {}).items())],
         "results/analysis/01_metrik_utama.png"),
        ("Analisis kesalahan", [f"Kelas tersulit: {DISPLAY_EN[an['best_class_hardest']]}",
                                "Pasangan sering tertukar: " + "; ".join(
                                    f"{DISPLAY_EN[t]}→{DISPLAY_EN[p]}" for t, p, _ in an["confused"].get(best, [])),
                                "Kalibrasi terburuk: " + (lambda c: f"{max(c, key=lambda m: c[m]['ece'])} "
                                    f"(ECE {max(v['ece'] for v in c.values()):.2f})" if c else "-")(
                                    an.get("calibration", {}))],
         "results/analysis/06_salah_prediksi.png"),
        ("Demo aplikasi", [f"Link: {link}", "Unggah 1 foto katalog (latar putih) dan 1 foto jalanan",
                           "Tunjukkan kelas, keyakinan, dan tabel perbandingan 4 model",
                           "Siapkan cadangan: screenshot hasil kalau internet bermasalah"], None),
        ("Kesimpulan dan keterbatasan", ["Jawab 3 rumusan masalah dengan angka di atas",
                                         "Keterbatasan: 8 kelas, sensitif latar, D2 tanpa pesawat/kereta",
                                         "Saran: deteksi objek, transfer learning"], None),
    ]
    for i, (title, bullets, figure) in enumerate(items, 1):
        w(f"## Slide {i}: {title}\n")
        w(f"Pembicara: **{sp[i - 1] if i > 1 else 'semua'}**\n")
        for b in bullets:
            w(f"- {b}")
        if figure:
            w(f"\nGambar: `{figure}`")
        w("")
    w("## Pertanyaan yang mungkin diajukan dosen\n")
    for q, ans in [
        ("Kenapa macro-F1, bukan akurasi?",
         "Kelas tidak seimbang; akurasi bisa tinggi hanya karena kelas mobil banyak." if imb > 1.5 else
         f"Kelas sudah hampir seimbang (rasio {imb:.1f}:1) berkat kuota per kelas; macro-F1 memberi bobot sama "
         "ke setiap kelas, jadi kelas yang sulit (misalnya truk) tetap terlihat, dan Dataset 2 hanya punya 6 kelas."),
        ("Bagaimana mencegah kebocoran data?", "Split per foto asal (cocoid), hapus duplikat lintas split, "
                                               "semua preprocessing di dalam Pipeline yang di-fit pada data latih."),
        ("Kenapa Naive Bayes keyakinannya 100% padahal salah?", "Asumsi independensi dilanggar oleh fitur yang "
                                                                "sangat berkorelasi; terlihat di ECE."),
        ("Kenapa Dataset 2 ikut dilatih?",
         ("EDA menunjukkan domain shift; tanpa itu model gagal pada foto katalog. " if max_d >= 0.5 else
          "Uji awal aplikasi: model yang hanya dilatih Dataset 1 banyak salah pada foto katalog berlatar putih. ")
         + "50% D2 tetap dijadikan uji yang tidak pernah dilihat."),
        (f"Kenapa k = {'/'.join(map(str, ks)) or '…'}?",
         "Dipilih GridSearchCV dari {300, 600, 1000} berdasarkan macro-F1 CV"
         + (f"; {ks[0]} adalah batas atas, jadi k lebih besar belum diuji." if ks == [1000] else ".")),
        ("Kenapa aplikasi tidak memakai CNN kalau CNN lebih bagus?",
         "Sesuai proposal yang disetujui: fokus proyek adalah ML klasik pada data tabel, CNN hanya pembanding. "
         "Tebakan CNN tetap ditampilkan di tabel perbandingan aplikasi."),
        ("Bagaimana CNN bisa jalan di aplikasi tanpa PyTorch?",
         "Bobotnya diekspor ke NumPy dan BatchNorm dilebur ke konvolusi; hasil tebakannya sama dengan model PyTorch."),
    ]:
        w(f"- **{q}** {ans}")
    (OUT / "Kerangka_Presentasi.md").write_text("\n".join(S) + "\n")
    print("Tersimpan:", OUT / "Kerangka_Presentasi.md")


if __name__ == "__main__":
    main()
