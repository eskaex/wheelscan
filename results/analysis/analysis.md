# Analisis hasil WheelScan

Semua angka dihitung otomatis oleh `analyze.py` dari hasil training.

## Tabel metrik

| Model       | Data          |    n |   Accuracy |   Balanced acc |   Macro precision |   Macro recall |   Macro-F1 |   ROC-AUC (OvR) | Macro-F1 CI95%   |
|:------------|:--------------|-----:|-----------:|---------------:|------------------:|---------------:|-----------:|----------------:|:-----------------|
| SVM         | Validasi      | 3112 |     0.6552 |         0.6614 |            0.6551 |         0.6614 |     0.6568 |          0.9017 | 0.640–0.673      |
| SVM         | Uji Dataset 1 | 2983 |     0.6359 |         0.6377 |            0.6333 |         0.6377 |     0.6337 |          0.8943 | 0.616–0.650      |
| SVM         | Uji Dataset 2 |  700 |     0.6343 |         0.6167 |            0.6567 |         0.6167 |     0.6334 |          0.8865 | 0.594–0.668      |
| kNN         | Validasi      | 3112 |     0.5202 |         0.5241 |            0.5593 |         0.5241 |     0.5185 |          0.8587 | 0.501–0.535      |
| kNN         | Uji Dataset 1 | 2983 |     0.4988 |         0.5057 |            0.5339 |         0.5057 |     0.4953 |          0.8538 | 0.478–0.511      |
| kNN         | Uji Dataset 2 |  700 |     0.5314 |         0.5283 |            0.5746 |         0.5283 |     0.5327 |          0.8829 | 0.496–0.567      |
| Naive Bayes | Validasi      | 3112 |     0.4814 |         0.4902 |            0.4779 |         0.4902 |     0.4721 |          0.8355 | 0.455–0.488      |
| Naive Bayes | Uji Dataset 1 | 2983 |     0.4693 |         0.4702 |            0.4645 |         0.4702 |     0.4572 |          0.8255 | 0.440–0.473      |
| Naive Bayes | Uji Dataset 2 |  700 |     0.5000 |         0.4858 |            0.5359 |         0.4858 |     0.4967 |        nan      | 0.456–0.533      |
| CNN         | Validasi      | 3112 |     0.8210 |         0.8260 |            0.8234 |         0.8260 |     0.8242 |          0.9770 | 0.811–0.837      |
| CNN         | Uji Dataset 1 | 2983 |     0.7975 |         0.8004 |            0.7981 |         0.8004 |     0.7985 |          0.9705 | 0.784–0.813      |
| CNN         | Uji Dataset 2 |  700 |     0.8114 |         0.8192 |            0.8382 |         0.8192 |     0.8258 |          0.9747 | 0.797–0.852      |

## Model terbaik

- Sesuai proposal, model aplikasi dipilih dari model ML klasik (SVM, kNN, Naive Bayes) berdasarkan macro-F1 validasi; CNN hanya pembanding. **SVM** memiliki macro-F1 validasi tertinggi di antara model klasik (0.657) sehingga dipasang di aplikasi. Pada uji Dataset 1 nilainya 0.634 dan pada uji Dataset 2 0.633.
- Secara keseluruhan, CNN memiliki macro-F1 validasi lebih tinggi (0.824), tetapi tidak dipakai di aplikasi karena perannya sebagai pembanding; hasilnya tetap ditampilkan di tabel perbandingan aplikasi.
- Peringkat macro-F1 uji Dataset 1: CNN (0.798) > SVM (0.634) > kNN (0.495) > Naive Bayes (0.457).
- Uji McNemar SVM vs kNN: SVM benar saat kNN salah pada 652 foto, sebaliknya 243 foto; p = 7e-44, jadi **berbeda signifikan** (α = 0.05).
- Uji McNemar SVM vs Naive Bayes: SVM benar saat Naive Bayes salah pada 712 foto, sebaliknya 215 foto; p = 8.6e-63, jadi **berbeda signifikan** (α = 0.05).
- Uji McNemar SVM vs CNN: SVM benar saat CNN salah pada 155 foto, sebaliknya 637 foto; p = 4.1e-70, jadi **berbeda signifikan** (α = 0.05).

## Analisis per model

- Di antara model klasik, **SVM** terbaik. SVM RBF memisahkan kelas secara non-linear dan memakai bobot kelas seimbang; kNN sensitif terhadap dimensi tinggi (jarak menjadi kurang bermakna di ratusan fitur); Naive Bayes mengasumsikan fitur saling independen, padahal EDA menunjukkan banyak fitur berkorelasi tinggi.
- CNN unggul 0.165 poin macro-F1 dibanding model klasik terbaik pada uji Dataset 1. CNN mempelajari fiturnya sendiri dari piksel, sedangkan model klasik bergantung pada fitur warna/tekstur/bentuk yang dirancang manual.
- CNN mencapai macro-F1 validasi terbaik pada epoch 24 dari 25; bobot dari epoch itu yang disimpan (training tetap berjalan sampai epoch terakhir). Nilai terbaik muncul menjelang akhir training, jadi epoch yang lebih banyak mungkin masih menaikkan hasil.

## Overfitting

- SVM: selisih macro-F1 latih − validasi = 0.332 (indikasi overfitting).
- kNN: selisih macro-F1 latih − validasi = 0.482 (wajar untuk kNN dengan bobot jarak (setiap foto latih adalah tetangganya sendiri)).
- Naive Bayes: selisih macro-F1 latih − validasi = 0.005 (masih wajar).
- CNN: selisih macro-F1 latih − validasi = 0.082 (masih wajar).

## Tuning hyperparameter

- SVM: 27 kombinasi diuji, macro-F1 CV 0.483 sampai 0.573; terbaik per k: k=300: 0.516, k=600: 0.554, k=1000: 0.573. Parameter terpilih: `{'clf__C': '10', 'clf__gamma': 'scale', 'seleksi__k': '1000'}`.
- kNN: 30 kombinasi diuji, macro-F1 CV 0.391 sampai 0.461; terbaik per k: k=300: 0.435, k=600: 0.448, k=1000: 0.461. Parameter terpilih: `{'clf__n_neighbors': '15', 'clf__weights': 'distance', 'seleksi__k': '1000'}`.
- Naive Bayes: 30 kombinasi diuji, macro-F1 CV 0.432 sampai 0.462; terbaik per k: k=300: 0.436, k=600: 0.448, k=1000: 0.462. Parameter terpilih: `{'clf__priors': 'seragam', 'clf__var_smoothing': '1e-09', 'seleksi__k': '1000'}`.

## Kesalahan yang sering terjadi

- SVM: Truck → Car (79×); Bus → Truck (59×); Truck → Bus (54×).
- kNN: Truck → Bus (144×); Airplane → Boat (96×); Bicycle → Motorcycle (83×).
- Naive Bayes: Bicycle → Motorcycle (102×); Truck → Bus (95×); Truck → Car (86×).
- CNN: Truck → Car (63×); Car → Truck (48×); Bus → Truck (33×).
- Untuk SVM, kelas termudah adalah Airplane dan tersulit Truck (`02_f1_per_kelas.png`). Pasangan yang paling sering tertukar: Truck → Car, Bus → Truck. Contoh fotonya ada di `06_salah_prediksi.png`.

### Kemungkinan penyebab kesalahan (`08_penyebab_kesalahan.png`)

- **Kelas yang mirip:** 25.0% dari 1086 kesalahan SVM pada uji Dataset 1 terjadi di antara Car, Truck, dan Bus, yang bentuknya sama-sama kotak beroda di jalan.
- **Ukuran objek:** kesalahan SVM pada kotak asli < 64 px adalah 44.2% (n=165), sedangkan pada ≥ 256 px 34.2% (n=974). Objek kecil lebih sering salah karena diperbesar ke 128×128 sehingga buram dan detail bentuknya hilang.
- **Latar foto:** kesalahan SVM pada Uji Dataset 1 (foto jalanan) 36.4% dan pada Uji Dataset 2 (foto satu kendaraan) 36.6%. Tingkat kesalahannya hampir sama, jadi sumber foto (jalanan atau satu kendaraan) bukan pembeda utama kesalahan model ini. Catatan: Dataset 2 tidak memuat kelas pesawat dan kereta, jadi perbandingan ini tidak sepenuhnya setara.

## Generalisasi ke sumber data lain

- SVM: uji Dataset 1 0.634 vs uji Dataset 2 0.633 (selisih -0.000).
- kNN: uji Dataset 1 0.495 vs uji Dataset 2 0.533 (selisih +0.037).
- Naive Bayes: uji Dataset 1 0.457 vs uji Dataset 2 0.497 (selisih +0.039).
- CNN: uji Dataset 1 0.798 vs uji Dataset 2 0.826 (selisih +0.027).
- Dataset 2 berisi foto satu kendaraan yang lebih jelas. Karena 40% Dataset 2 ikut dilatih, model sudah mengenal jenis foto ini; 50% sisanya tetap tidak pernah dilihat saat latih.

## Kalibrasi keyakinan

- SVM: rata-rata keyakinan 52.8% vs akurasi 63.6%, ECE 0.109.
- kNN: rata-rata keyakinan 50.1% vs akurasi 49.9%, ECE 0.038.
- Naive Bayes: rata-rata keyakinan 97.9% vs akurasi 46.9%, ECE 0.510.
- CNN: rata-rata keyakinan 71.4% vs akurasi 79.8%, ECE 0.084.
- ECE (expected calibration error) kecil berarti angka keyakinan di aplikasi bisa dipercaya.
- Kalibrasi terburuk: **Naive Bayes** (ECE 0.510), terlalu yakin karena mengasumsikan fitur saling independen, padahal banyak fitur berkorelasi tinggi.

## Efisiensi

- SVM: latih 387.63 detik, tuning 356.4 detik, prediksi 34.804 ms/foto (CPU), termasuk ekstraksi fitur 18.956 ms.
- kNN: latih 5.33 detik, tuning 69.5 detik, prediksi 30.689 ms/foto (CPU), termasuk ekstraksi fitur 19.286 ms.
- Naive Bayes: latih 5.66 detik, tuning 57.4 detik, prediksi 21.096 ms/foto (CPU), termasuk ekstraksi fitur 19.156 ms.
- CNN: latih 1033.53 detik, prediksi 11.717 ms/foto (CPU).
- Waktu prediksi diukur dari file foto sampai probabilitas keluar, satu foto sekali jalan di CPU, sama seperti di aplikasi. Waktu latih model klasik tidak termasuk ekstraksi fitur tabel latih (dihitung sekali di `build_features.py`).
