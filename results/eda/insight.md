# Ringkasan EDA WheelScan

Semua angka di bawah dihitung otomatis oleh `eda.py`. Statistik fitur memakai data latih.

## 0. Struktur anotasi dan pembentukan data

- Setiap baris Dataset 1 berisi satu foto dengan kolom `captions`, `coco_url`, `cocoid`, `file_name`, `flickr_url`, `height`, `vehicle_bbox_labels`, `vehicle_bboxes_xywh`, `vehicle_labels`, `width`. Kotak ditulis dalam format `[x, y, lebar, tinggi]` (piksel, dari titik kiri atas), contoh `[[52.36000061035156, 387.7699890136719, 176.36000061035156, 157.6199951171875]]` berlabel `['car']`.
- Dari 25195 foto yang dibaca, terdapat 88129 kotak kendaraan; median 2 kotak per foto, 59.5% foto berisi lebih dari satu kendaraan (maksimum 40). Karena itu setiap kotak dipotong menjadi foto tersendiri supaya satu foto = satu label.
- 56.8% kotak bersisi < 48 piksel. Kotak sekecil ini hampir tidak punya detail bentuk, jadi dibuang. Kotak yang dibuang: terlalu kecil (sisi < 48 px) 50098, maks. 2 per kelas per foto 3727, kuota kelas penuh (2500) 14304. Hasil akhir 20000 potongan. Gambar: `00_struktur_anotasi.png`.
- Kotak per kelas pada data mentah yang dibaca sangat tidak seimbang: Car (mobil) 40141 kotak vs Train (kereta) 4212 kotak (9.5 : 1). Kuota 2500 potongan per kelas membuat jumlah data latih per kelas hampir sama.
- Dataset 2 berisi 2733 foto dalam 16 kelas. Dipakai 1400 foto: Bicycle 200 → bicycle, Boat 200 → boat, Bus 200 → bus, Car 200 → car, Motorcycle 200 → motorcycle, Taxi 200 → car, Truck 200 → truck. Dibuang: Ambulance 132, Barge 200, Cart 51, Helicopter 200, Limousine 74, Segway 153, Snowmobile 123, Tank 200, Van 200 (tidak ada padanan di 8 kelas, atau labelnya ambigu car/truck seperti Van, Limousine, Ambulance).

## 1. Ukuran dan komposisi data

- Total **21395 foto** setelah pembersihan: latih 14600, validasi 3112, uji Dataset 1 2983, uji Dataset 2 700.
- Tabel fitur: 1863 kolom fitur numerik (57 warna, 34 tekstur, 1772 bentuk/tepi) + 1 kolom label (target, 8 kelas). Gambar: `01_distribusi_kelas.png`.
- **Ketidakseimbangan kelas:** kelas terbanyak di data latih adalah Motorcycle (motor) (1885 foto), tersedikit Train (kereta) (1759 foto), rasio **1.1 : 1**. Ketidakseimbangan kecil, tetapi macro-F1 tetap dipakai sebagai metrik utama.
- Proporsi kelas Dataset 1 antara latih, validasi, dan uji paling jauh berbeda 2.3%, artinya pembagian berdasarkan foto asal (`cocoid`) tetap representatif.
- Dataset 2 tidak memiliki kelas Airplane (pesawat), Train (kereta), sehingga uji Dataset 2 dihitung pada kelas yang tersedia saja.
- Ukuran asli kotak kendaraan di Dataset 1 bermedian ±180 piksel; 34.2% di antaranya lebih kecil dari 128 piksel sehingga diperbesar (gambar menjadi lebih buram). Gambar: `04_ukuran_asli.png`.
- Rasio lebar:tinggi paling lebar pada Airplane (pesawat) (2.55) dan paling tegak pada Bicycle (sepeda) (1.08). Bentuk ini ditangkap oleh fitur HOG dan Hu moments.

## 2. Kualitas data

- Nilai hilang (NaN): **0**, nilai tak hingga: **0**. Pipeline tetap memasang `SimpleImputer(median)` sebagai pengaman untuk foto baru di aplikasi.
- Fitur konstan (varians 0) di data latih: **0**, dibuang oleh `VarianceThreshold`.
- Rentang nilai antar fitur berbeda hingga ±7e+02 kali, sehingga **standardisasi** wajib sebelum SVM dan kNN (keduanya berbasis jarak).
- 49 fitur sangat miring (|skewness| > 2). Secara keseluruhan 0.88% nilai berada di luar 1.5×IQR (warna 5.5%, tekstur 4.2%, bentuk/tepi 0.67%). Outlier ini wajar untuk foto (misalnya latar sangat terang), jadi fotonya tidak dibuang, tetapi nilainya **dipotong ke kuantil 1%–99% data latih** supaya tidak mendominasi jarak. Gambar: `10_outlier.png`.

## 3. Statistik deskriptif fitur kunci (data latih)

|                                                       |   mean |   std |    min |    50% |    max |   skew |
|:------------------------------------------------------|-------:|------:|-------:|-------:|-------:|-------:|
| Rata-rata hue (jenis warna) (`warna_H_mean`)          |  0.376 | 0.158 |  0     |  0.391 |  0.924 | -0.352 |
| Rata-rata saturasi (kepekatan warna) (`warna_S_mean`) |  0.267 | 0.141 |  0     |  0.248 |  0.992 |  0.869 |
| Rata-rata kecerahan (`warna_V_mean`)                  |  0.456 | 0.133 |  0.035 |  0.453 |  0.962 |  0.169 |
| Variasi kecerahan (`warna_V_std`)                     |  0.232 | 0.052 |  0.035 |  0.233 |  0.42  | -0.17  |
| Kontras GLCM (0°) (`tekstur_glcm_contrast_0`)         |  6.31  | 3.883 |  0.107 |  5.629 | 38.113 |  1.239 |
| Homogenitas GLCM (0°) (`tekstur_glcm_homogeneity_0`)  |  0.632 | 0.104 |  0.254 |  0.628 |  0.949 |  0.115 |
| Energi GLCM (0°) (`tekstur_glcm_energy_0`)            |  0.161 | 0.087 |  0.051 |  0.135 |  0.821 |  2.756 |
| Korelasi GLCM (0°) (`tekstur_glcm_correlation_0`)     |  0.935 | 0.038 |  0.67  |  0.942 |  0.998 | -1.378 |
| Kepadatan tepi (Canny) (`tepi_kepadatan`)             |  0.128 | 0.035 |  0     |  0.132 |  0.252 | -0.402 |
| Hu moment ke-1 (bentuk) (`bentuk_hu_1`)               | -0.073 | 0.127 | -1.648 | -0.049 |  0.268 | -1.816 |

Statistik lengkap 1863 fitur: `05_statistik_deskriptif.csv`.

## 4. Pola per kelas

- Kepadatan tepi: tertinggi pada Motorcycle (motor) (median 0.146), terendah pada Airplane (pesawat) (0.095).
- Saturasi: tertinggi pada Bus (bus) (median 0.282), terendah pada Airplane (pesawat) (0.216).
- Kecerahan: tertinggi pada Airplane (pesawat) (median 0.575), terendah pada Motorcycle (motor) (0.407).
- Sebaran fitur antar kelas banyak tumpang-tindih (`06_boxplot_fitur.png`): tidak ada satu fitur yang bisa memisahkan kelas sendirian, sehingga dibutuhkan model multivariat.

## 5. Hubungan antar fitur

- Pasangan fitur kunci paling berkorelasi: Homogenitas GLCM (0°) dengan Kepadatan tepi (Canny) (r = -0.88); Kepadatan tepi (Canny) dengan Hu moment ke-1 (bentuk) (r = 0.87); Kontras GLCM (0°) dengan Homogenitas GLCM (0°) (r = -0.78). Gambar: `07_korelasi.png`.
- Dari seluruh pasangan fitur, 1226 pasangan (0.07%) berkorelasi |r| > 0.9. Porsi fitur yang punya pasangan sangat mirip: bentuk/tepi 88.8%, tekstur 70.6%, warna 0.0%. Redundansi ini, ditambah asumsi independensi Naive Bayes, menjelaskan mengapa Naive Bayes cenderung terlalu yakin. Ini juga alasan seleksi fitur dilakukan.
- Fitur paling membedakan kelas (ANOVA F): `tekstur_glcm_homogeneity_45`, `tekstur_glcm_homogeneity_135`, `tekstur_lbp_2`, `tekstur_glcm_homogeneity_90`, `tepi_kepadatan`; 9 dari 10 fitur teratas termasuk kelompok tekstur. Kelompok warna 3.1% dari semua kolom dan 4.0% dari 50 fitur teratas. Porsi warna di fitur teratas sebanding dengan porsinya di semua kolom, jadi warna bukan pembeda utama. Gambar: `08_anova_top.png`.

## 6. Keterpisahan kelas

- LDA (proyeksi linear yang memakai label) memisahkan kelas jauh lebih baik daripada PCA, dengan akurasi pada data latih 75.3%. Angka ini optimistis karena dihitung pada data yang sama dengan yang dipelajari dan dengan ratusan dimensi. Karena kelas masih tumpang-tindih, model non-linear (SVM RBF, kNN) dibandingkan dengan model probabilistik sederhana (Naive Bayes), dan tingkat kompleksitasnya ditentukan lewat tuning.

## 7. Perbedaan Dataset 1 dan Dataset 2 (domain shift)

- Rata-rata kecerahan: median D1 0.453 vs D2 0.455 (effect size d = +0.01).
- Rata-rata saturasi (kepekatan warna): median D1 0.248 vs D2 0.292 (effect size d = +0.33).
- Kepadatan tepi (Canny): median D1 0.131 vs D2 0.132 (effect size d = -0.02).
- Homogenitas GLCM (0°): median D1 0.629 vs D2 0.639 (effect size d = +0.11).
- Perbedaan terbesar ada pada rata-rata saturasi (kepekatan warna) (|d| = 0.33; |d| ≥ 0.5 tergolong sedang, ≥ 0.8 besar). Pada fitur kunci ini perbedaan kedua dataset tergolong kecil. Alasan Dataset 2 ikut dilatih datang dari uji awal aplikasi: model yang hanya dilatih dengan Dataset 1 banyak salah pada foto katalog berlatar putih (misalnya truk ditebak bus atau pesawat). Karena itu **40% Dataset 2 ikut dilatih**, 10% untuk validasi, dan 50% disimpan sebagai uji. Gambar: `11_domain_d1_vs_d2.png`.

## 8. Implikasi untuk pemodelan

1. Macro-F1 sebagai metrik utama supaya setiap kelas berbobot sama dalam penilaian (jumlah kelas sudah hampir seimbang).
2. Standardisasi + pemotongan outlier karena skala dan ekor sebaran fitur sangat berbeda.
3. Seleksi fitur (VarianceThreshold + SelectKBest ANOVA, k dituning) karena banyak fitur redundan.
4. Model non-linear (SVM RBF, kNN, CNN) dibandingkan dengan Naive Bayes karena kelas tumpang-tindih.
5. Data latih gabungan dua sumber karena model yang hanya dilatih Dataset 1 gagal pada foto katalog.
