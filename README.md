# WheelScan

Klasifikasi jenis kendaraan dari foto: mobil, motor, bus, truk, sepeda, kereta, kapal, dan pesawat.
Setiap foto diubah menjadi tabel 1863 fitur (warna, tekstur, bentuk/tepi), lalu SVM, kNN, dan Naive Bayes
dibandingkan. CNN sederhana yang dilatih dari nol dipakai sebagai pembanding. Model klasik terbaik (SVM)
dipasang di aplikasi web Streamlit.

Final Project Machine Learning, Program Studi Informatika, Universitas Kristen Duta Wacana.

| NIM | Nama | Bagian |
|---|---|---|
| 71241080 | Grace Violin | Dataset, pembersihan data, EDA, CNN pembanding, laporan akhir |
| 71241085 | Samuel Kristos Xavier | Ekstraksi fitur, model klasik dan tuning, analisis hasil, aplikasi, notebook |

- Aplikasi: https://wheelscan.streamlit.app
- Repo aplikasi (yang dipakai Streamlit Community Cloud): https://github.com/eskaex/wheelscan-app

## Hasil singkat

| Model | Macro-F1 validasi | Macro-F1 uji Dataset 1 | Macro-F1 uji Dataset 2 |
|---|---|---|---|
| **SVM (dipakai di aplikasi)** | **0.657** | **0.634** | **0.633** |
| kNN | 0.518 | 0.495 | 0.533 |
| Naive Bayes | 0.472 | 0.457 | 0.497 |
| CNN (pembanding) | 0.824 | 0.798 | 0.826 |

Model aplikasi dipilih dari model klasik dengan macro-F1 validasi tertinggi. CNN hanya menjadi pembanding,
sesuai proposal.

## Isi repo

| Folder / file | Isi |
|---|---|
| `prepare_data.py` | Mengambil kedua dataset dari Hugging Face, memotong kendaraan, membagi data latih/validasi/uji |
| `clean_data.py` | Membuang foto rusak, label tidak valid, foto kosong, dan duplikat |
| `build_features.py`, `features.py` | Mengubah foto menjadi tabel 1863 fitur |
| `eda.py` | Grafik dan ringkasan EDA |
| `train_classic.py` | Pipeline preprocessing + SVM, kNN, Naive Bayes dengan GridSearchCV |
| `train_cnn.py`, `cnn.py` | CNN pembanding (PyTorch) |
| `analyze.py`, `evaluation.py` | Metrik, CI 95%, uji McNemar, analisis kesalahan |
| `compare.py`, `app.py`, `cnn_infer.py` | Memilih model aplikasi, menyiapkan folder aplikasi Streamlit |
| `make_report.py` | Membuat laporan dan kerangka presentasi dari angka hasil |
| `data_utils.py`, `plotstyle.py` | Fungsi bantu (manifest, pembagian data, warna grafik) |
| `notebook/WheelScan_Final.ipynb` | Notebook Kaggle lengkap dengan hasilnya |
| `results/` | Semua angka, tabel, dan grafik hasil training |
| `laporan/` | Laporan akhir dan kerangka presentasi |

Folder `data/` dan `models/` tidak diunggah karena ukurannya besar (dataset 13.5 GB, model lebih dari 200 MB).
Model yang dipakai aplikasi ada di repo `wheelscan-app`.

