# WheelScan: Klasifikasi Jenis Kendaraan dari Foto dengan Perbandingan SVM, kNN, Naive Bayes, dan CNN

**Final Project Machine Learning**

| No | NIM - Nama |
|---|---|
| 1 | 71241080-Grace Violin |
| 2 | 71241085-Samuel Kristos Xavier |

## Abstrak

Proyek ini membangun WheelScan, aplikasi web yang menebak jenis kendaraan (8 kelas) dari foto. Foto diubah menjadi tabel 1863 fitur warna, tekstur (GLCM, LBP), dan bentuk/tepi (HOG, Canny, Hu moments), lalu tiga algoritma klasik (SVM, kNN, Naive Bayes) dibandingkan, dengan CNN buatan sendiri sebagai pembanding akhir. Data berasal dari dua dataset Hugging Face (21395 foto setelah pembersihan). Model klasik terbaik berdasarkan macro-F1 validasi adalah **SVM**, dengan macro-F1 0.634 pada uji Dataset 1 dan 0.633 pada uji Dataset 2; CNN pembanding mencapai 0.798 pada uji Dataset 1 (unggul 0.165). Sesuai proposal, SVM dipasang sebagai aplikasi web Streamlit di Streamlit Community Cloud (https://wheelscan.streamlit.app), sedangkan CNN hanya pembanding.

## 1. Pendahuluan

### 1.1 Latar belakang

Pengenalan jenis kendaraan dari foto berguna untuk pemantauan lalu lintas, parkir, dan pendataan transportasi. Pendekatan utama proyek ini adalah machine learning pada data tabel: foto tidak dimasukkan mentah ke model, melainkan diolah dulu menjadi tabel angka (satu baris = satu kendaraan, kolom = fitur warna, tekstur, dan bentuk/tepi, ditambah kolom label). Tiga algoritma klasifikasi dilatih pada tabel itu lalu dibandingkan, dan CNN yang belajar langsung dari piksel dipakai sebagai pembanding akhir.

### 1.2 Rumusan masalah

1. Bagaimana mengubah foto kendaraan menjadi data tabel yang dapat dipelajari algoritma klasik?
2. Algoritma mana (SVM, kNN, Naive Bayes) yang paling akurat pada tabel fitur tersebut, dan bagaimana perbandingannya dengan CNN?
3. Seberapa baik model bertahan pada foto dari sumber yang berbeda?

### 1.3 Tujuan

1. Menyusun pipeline ekstraksi 1863 fitur warna, tekstur, dan bentuk/tepi.
2. Melakukan EDA dan preprocessing yang sesuai karakteristik data.
3. Melatih dan membandingkan SVM, kNN, dan Naive Bayes pada tabel fitur, dengan CNN sebagai pembanding.
4. Memasang model ML klasik terbaik sebagai aplikasi web.

### 1.4 Perubahan dari proposal

Yang tetap sama: 8 kelas, dua dataset Hugging Face, fitur warna/tekstur/bentuk, tiga algoritma klasik (SVM, kNN, Naive Bayes), CNN from scratch sebagai pembanding, aplikasi web Streamlit, dan model aplikasi dipilih dari model klasik dengan macro-F1 validasi tertinggi, serta platform latih Kaggle (GPU T4). Perubahannya:

| Aspek | Proposal | Pelaksanaan | Alasan |
|---|---|---|---|
| Pembagian Dataset 2 | 60% latih, 40% uji | 40% latih, 10% validasi, 50% uji (bertingkat per kelas) | Validasi juga perlu berisi foto satu kendaraan seperti unggahan pengguna, supaya pemilihan model tidak hanya berdasarkan potongan foto jalanan; porsi uji diperbesar agar hasil uji Dataset 2 lebih stabil |
| Data validasi | Hanya Dataset 1 | Dataset 1 + 10% Dataset 2 | Sama dengan baris di atas |
| Pembersihan data | Tidak dirinci | Buang foto rusak, label tidak valid, foto kosong, duplikat | Duplikat lintas split membuat nilai uji terlalu optimis (kebocoran data) |
| Nilai hilang dan outlier | Tidak dirinci | SimpleImputer(median) dan pemotongan kuantil 1%-99% | EDA menemukan banyak fitur miring dengan nilai ekstrem; imputasi menjaga aplikasi tetap jalan |
| Seleksi fitur | SelectKBest | SelectKBest dengan k dituning {300, 600, 1000} | Jumlah fitur terbaik belum diketahui sebelumnya, jadi ikut dicari GridSearchCV; hasilnya k = 1000 untuk ketiga model |
| Ruang tuning kNN dan Naive Bayes | kNN: jumlah tetangga; Naive Bayes: var_smoothing | kNN: + bobot tetangga (seragam/jarak); Naive Bayes: + prior (data/seragam) | Dua opsi ini murah dicoba dan bisa menaikkan macro-F1; terpilih: kNN bobot `distance`, Naive Bayes prior `seragam` |
| Keyakinan SVM | Tidak dirinci | CalibratedClassifierCV (Platt scaling) | Menurut dokumentasi scikit-learn, probabilitas SVC(probability=True) bisa tidak konsisten dengan hasil predict; CalibratedClassifierCV membuat kalibrasinya eksplisit |
| Metrik | Accuracy, precision, recall, F1, confusion matrix, waktu | Ditambah balanced accuracy, ROC-AUC, CI 95%, uji McNemar, ECE | Menguji apakah selisih antar model bermakna dan apakah angka keyakinan bisa dipercaya |

## 2. Dataset

### 2.1 Sumber

| | Dataset 1 | Dataset 2 |
|---|---|---|
| Nama | `nirmalendu01/vehicle_dataset` (subset `images`) | `aryadytm/vehicle-classification-512x512` |
| Tautan | https://huggingface.co/datasets/nirmalendu01/vehicle_dataset | https://huggingface.co/datasets/aryadytm/vehicle-classification-512x512 |
| Isi | Foto jalanan COCO dengan kotak (bounding box) dan label kendaraan | Foto satu kendaraan 512×512, label dari nama folder |
| Ukuran asli | ±27.4 ribu foto (±13.5 GB); kotak per kelas: car 43867, boat 10759, truck 9973, motorcycle 8725, bicycle 7113, bus 6069, airplane 5135, train 4571 | 2733 foto, 16 kelas, semuanya 512×512 (split bawaan train 2413, validation 320) |
| Lisensi/catatan | Turunan COCO (lisensi COCO, hanya untuk akademik); tanpa dokumentasi | Tanpa dataset card; kualitas label diperiksa saat EDA |
| Peran | Latih, validasi, uji | 40% latih, 10% validasi, 50% uji |
| Kelas | 8 kelas | Bicycle, Boat, Bus, Car, Motorcycle, Truck (tanpa Airplane, Train) |

### 2.2 Proses pembentukan data

1. Setiap kotak kendaraan di Dataset 1 dipotong (dengan tambahan tepi 8%) menjadi satu foto dengan satu label. Kotak dengan sisi < 48 piksel dibuang karena terlalu kecil untuk dikenali; maksimal 2 potongan per kelas per foto dan 2500 potongan per kelas, supaya data tidak didominasi mobil.
2. Dataset 1 dibagi 70/15/15 berdasarkan `cocoid` (ID foto asal), sehingga potongan dari foto yang sama tidak pernah berada di data latih dan data uji sekaligus (mencegah kebocoran data).
3. Dataset 2: Taxi digabung ke Car; kelas di luar 8 jenis (mis. Ambulance, Van) dibuang. Dataset 2 dibagi bertingkat per kelas: 40% latih, 10% validasi, 50% uji.
4. Semua foto diubah ke 128×128 piksel RGB.

Karena Dataset 1 berukuran 13.5 GB, data dibaca secara streaming sampai kuota tiap kelas terpenuhi: 25195 foto dibaca, berisi 88129 kotak kendaraan, dan 20000 potongan dipakai. Alasan kotak dibuang:

| Alasan | Jumlah kotak |
|---|---|
| terlalu kecil (sisi < 48 px) | 50098 |
| maks. 2 per kelas per foto | 3727 |
| kuota kelas penuh (2500) | 14304 |

Pemetaan kelas Dataset 2:

| Kelas asli | Jumlah foto | Dipakai sebagai |
|---|---|---|
| Ambulance | 132 | dibuang |
| Barge | 200 | dibuang |
| Bicycle | 200 | bicycle |
| Boat | 200 | boat |
| Bus | 200 | bus |
| Car | 200 | car |
| Cart | 51 | dibuang |
| Helicopter | 200 | dibuang |
| Limousine | 74 | dibuang |
| Motorcycle | 200 | motorcycle |
| Segway | 153 | dibuang |
| Snowmobile | 123 | dibuang |
| Tank | 200 | dibuang |
| Taxi | 200 | car |
| Truck | 200 | truck |
| Van | 200 | dibuang |

![Gambar 1. Struktur anotasi Dataset 1](../results/eda/00_struktur_anotasi.png)

*Gambar 1. Struktur anotasi Dataset 1*

### 2.3 Ukuran data

| Bagian | Jumlah foto |
|---|---|
| Latih (D1 + D2) | 14600 |
| Validasi (D1 + D2) | 3112 |
| Uji Dataset 1 | 2983 |
| Uji Dataset 2 | 700 |
| **Total** | **21395** |

### 2.4 Atribut dan target

| Kelompok | Kolom | Jumlah | Penjelasan |
|---|---|---|---|
| Warna | `warna_hist_{H,S,V}_00..15` | 48 | Histogram 16 bin tiap kanal HSV (proporsi piksel) |
| Warna | `warna_{H,S,V}_{mean,std,skew}` | 9 | Momen warna: rata-rata, simpangan baku, kemiringan |
| Tekstur | `tekstur_glcm_<properti>_<arah>` | 24 | GLCM 32 level, jarak 1, arah 0°/45°/90°/135°; properti contrast, dissimilarity, homogeneity, energy, correlation, ASM |
| Tekstur | `tekstur_lbp_0..9` | 10 | Histogram Local Binary Pattern uniform (P=8, R=1) |
| Bentuk/tepi | `bentuk_hog_0000..1763` | 1764 | Histogram of Oriented Gradients (9 arah, sel 16 px, blok 2×2) |
| Bentuk/tepi | `tepi_kepadatan` | 1 | Proporsi piksel tepi hasil Canny (σ = 1.5) |
| Bentuk/tepi | `bentuk_hu_1..7` | 7 | Hu moments invarian dari peta tepi (skala log) |
| **Target** | `label` | 1 | 8 kelas: airplane (pesawat), bicycle (sepeda), boat (kapal), bus (bus), car (mobil), motorcycle (motor), train (kereta), truck (truk) |

Kamus lengkap 1863 kolom: `results/kamus_fitur.csv`. Contoh tabel: `results/tabel_fitur_contoh.csv`.

![Gambar 2. Contoh foto tiap kelas dari kedua dataset](../results/eda/02_contoh_foto.png)

*Gambar 2. Contoh foto tiap kelas dari kedua dataset*

## 3. Exploratory Data Analysis


Semua angka di bawah dihitung otomatis oleh `eda.py`. Statistik fitur memakai data latih.

### 0. Struktur anotasi dan pembentukan data

- Setiap baris Dataset 1 berisi satu foto dengan kolom `captions`, `coco_url`, `cocoid`, `file_name`, `flickr_url`, `height`, `vehicle_bbox_labels`, `vehicle_bboxes_xywh`, `vehicle_labels`, `width`. Kotak ditulis dalam format `[x, y, lebar, tinggi]` (piksel, dari titik kiri atas), contoh `[[52.36000061035156, 387.7699890136719, 176.36000061035156, 157.6199951171875]]` berlabel `['car']`.
- Dari 25195 foto yang dibaca, terdapat 88129 kotak kendaraan; median 2 kotak per foto, 59.5% foto berisi lebih dari satu kendaraan (maksimum 40). Karena itu setiap kotak dipotong menjadi foto tersendiri supaya satu foto = satu label.
- 56.8% kotak bersisi < 48 piksel. Kotak sekecil ini hampir tidak punya detail bentuk, jadi dibuang. Kotak yang dibuang: terlalu kecil (sisi < 48 px) 50098, maks. 2 per kelas per foto 3727, kuota kelas penuh (2500) 14304. Hasil akhir 20000 potongan. Gambar: `00_struktur_anotasi.png`.
- Kotak per kelas pada data mentah yang dibaca sangat tidak seimbang: Car (mobil) 40141 kotak vs Train (kereta) 4212 kotak (9.5 : 1). Kuota 2500 potongan per kelas membuat jumlah data latih per kelas hampir sama.
- Dataset 2 berisi 2733 foto dalam 16 kelas. Dipakai 1400 foto: Bicycle 200 → bicycle, Boat 200 → boat, Bus 200 → bus, Car 200 → car, Motorcycle 200 → motorcycle, Taxi 200 → car, Truck 200 → truck. Dibuang: Ambulance 132, Barge 200, Cart 51, Helicopter 200, Limousine 74, Segway 153, Snowmobile 123, Tank 200, Van 200 (tidak ada padanan di 8 kelas, atau labelnya ambigu car/truck seperti Van, Limousine, Ambulance).

### 1. Ukuran dan komposisi data

- Total **21395 foto** setelah pembersihan: latih 14600, validasi 3112, uji Dataset 1 2983, uji Dataset 2 700.
- Tabel fitur: 1863 kolom fitur numerik (57 warna, 34 tekstur, 1772 bentuk/tepi) + 1 kolom label (target, 8 kelas). Gambar: `01_distribusi_kelas.png`.
- **Ketidakseimbangan kelas:** kelas terbanyak di data latih adalah Motorcycle (motor) (1885 foto), tersedikit Train (kereta) (1759 foto), rasio **1.1 : 1**. Ketidakseimbangan kecil, tetapi macro-F1 tetap dipakai sebagai metrik utama.
- Proporsi kelas Dataset 1 antara latih, validasi, dan uji paling jauh berbeda 2.3%, artinya pembagian berdasarkan foto asal (`cocoid`) tetap representatif.
- Dataset 2 tidak memiliki kelas Airplane (pesawat), Train (kereta), sehingga uji Dataset 2 dihitung pada kelas yang tersedia saja.
- Ukuran asli kotak kendaraan di Dataset 1 bermedian ±180 piksel; 34.2% di antaranya lebih kecil dari 128 piksel sehingga diperbesar (gambar menjadi lebih buram). Gambar: `04_ukuran_asli.png`.
- Rasio lebar:tinggi paling lebar pada Airplane (pesawat) (2.55) dan paling tegak pada Bicycle (sepeda) (1.08). Bentuk ini ditangkap oleh fitur HOG dan Hu moments.

### 2. Kualitas data

- Nilai hilang (NaN): **0**, nilai tak hingga: **0**. Pipeline tetap memasang `SimpleImputer(median)` sebagai pengaman untuk foto baru di aplikasi.
- Fitur konstan (varians 0) di data latih: **0**, dibuang oleh `VarianceThreshold`.
- Rentang nilai antar fitur berbeda hingga ±7e+02 kali, sehingga **standardisasi** wajib sebelum SVM dan kNN (keduanya berbasis jarak).
- 49 fitur sangat miring (|skewness| > 2). Secara keseluruhan 0.88% nilai berada di luar 1.5×IQR (warna 5.5%, tekstur 4.2%, bentuk/tepi 0.67%). Outlier ini wajar untuk foto (misalnya latar sangat terang), jadi fotonya tidak dibuang, tetapi nilainya **dipotong ke kuantil 1%–99% data latih** supaya tidak mendominasi jarak. Gambar: `10_outlier.png`.

### 3. Statistik deskriptif fitur kunci (data latih)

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

### 4. Pola per kelas

- Kepadatan tepi: tertinggi pada Motorcycle (motor) (median 0.146), terendah pada Airplane (pesawat) (0.095).
- Saturasi: tertinggi pada Bus (bus) (median 0.282), terendah pada Airplane (pesawat) (0.216).
- Kecerahan: tertinggi pada Airplane (pesawat) (median 0.575), terendah pada Motorcycle (motor) (0.407).
- Sebaran fitur antar kelas banyak tumpang-tindih (`06_boxplot_fitur.png`): tidak ada satu fitur yang bisa memisahkan kelas sendirian, sehingga dibutuhkan model multivariat.

### 5. Hubungan antar fitur

- Pasangan fitur kunci paling berkorelasi: Homogenitas GLCM (0°) dengan Kepadatan tepi (Canny) (r = -0.88); Kepadatan tepi (Canny) dengan Hu moment ke-1 (bentuk) (r = 0.87); Kontras GLCM (0°) dengan Homogenitas GLCM (0°) (r = -0.78). Gambar: `07_korelasi.png`.
- Dari seluruh pasangan fitur, 1226 pasangan (0.07%) berkorelasi |r| > 0.9. Porsi fitur yang punya pasangan sangat mirip: bentuk/tepi 88.8%, tekstur 70.6%, warna 0.0%. Redundansi ini, ditambah asumsi independensi Naive Bayes, menjelaskan mengapa Naive Bayes cenderung terlalu yakin. Ini juga alasan seleksi fitur dilakukan.
- Fitur paling membedakan kelas (ANOVA F): `tekstur_glcm_homogeneity_45`, `tekstur_glcm_homogeneity_135`, `tekstur_lbp_2`, `tekstur_glcm_homogeneity_90`, `tepi_kepadatan`; 9 dari 10 fitur teratas termasuk kelompok tekstur. Kelompok warna 3.1% dari semua kolom dan 4.0% dari 50 fitur teratas. Porsi warna di fitur teratas sebanding dengan porsinya di semua kolom, jadi warna bukan pembeda utama. Gambar: `08_anova_top.png`.

### 6. Keterpisahan kelas

- LDA (proyeksi linear yang memakai label) memisahkan kelas jauh lebih baik daripada PCA, dengan akurasi pada data latih 75.3%. Angka ini optimistis karena dihitung pada data yang sama dengan yang dipelajari dan dengan ratusan dimensi. Karena kelas masih tumpang-tindih, model non-linear (SVM RBF, kNN) dibandingkan dengan model probabilistik sederhana (Naive Bayes), dan tingkat kompleksitasnya ditentukan lewat tuning.

### 7. Perbedaan Dataset 1 dan Dataset 2 (domain shift)

- Rata-rata kecerahan: median D1 0.453 vs D2 0.455 (effect size d = +0.01).
- Rata-rata saturasi (kepekatan warna): median D1 0.248 vs D2 0.292 (effect size d = +0.33).
- Kepadatan tepi (Canny): median D1 0.131 vs D2 0.132 (effect size d = -0.02).
- Homogenitas GLCM (0°): median D1 0.629 vs D2 0.639 (effect size d = +0.11).
- Perbedaan terbesar ada pada rata-rata saturasi (kepekatan warna) (|d| = 0.33; |d| ≥ 0.5 tergolong sedang, ≥ 0.8 besar). Pada fitur kunci ini perbedaan kedua dataset tergolong kecil. Alasan Dataset 2 ikut dilatih datang dari uji awal aplikasi: model yang hanya dilatih dengan Dataset 1 banyak salah pada foto katalog berlatar putih (misalnya truk ditebak bus atau pesawat). Karena itu **40% Dataset 2 ikut dilatih**, 10% untuk validasi, dan 50% disimpan sebagai uji. Gambar: `11_domain_d1_vs_d2.png`.

### 8. Implikasi untuk pemodelan

1. Macro-F1 sebagai metrik utama supaya setiap kelas berbobot sama dalam penilaian (jumlah kelas sudah hampir seimbang).
2. Standardisasi + pemotongan outlier karena skala dan ekor sebaran fitur sangat berbeda.
3. Seleksi fitur (VarianceThreshold + SelectKBest ANOVA, k dituning) karena banyak fitur redundan.
4. Model non-linear (SVM RBF, kNN, CNN) dibandingkan dengan Naive Bayes karena kelas tumpang-tindih.
5. Data latih gabungan dua sumber karena model yang hanya dilatih Dataset 1 gagal pada foto katalog.
![Gambar EDA: Distribusi kelas per dataset dan split](../results/eda/01_distribusi_kelas.png)

*Gambar EDA: Distribusi kelas per dataset dan split*

![Gambar EDA: Rata-rata piksel per kelas](../results/eda/03_foto_rata2.png)

*Gambar EDA: Rata-rata piksel per kelas*

![Gambar EDA: Ukuran asli kotak kendaraan](../results/eda/04_ukuran_asli.png)

*Gambar EDA: Ukuran asli kotak kendaraan*

![Gambar EDA: Sebaran fitur kunci per kelas](../results/eda/06_boxplot_fitur.png)

*Gambar EDA: Sebaran fitur kunci per kelas*

![Gambar EDA: Korelasi antar fitur](../results/eda/07_korelasi.png)

*Gambar EDA: Korelasi antar fitur*

![Gambar EDA: Fitur paling membedakan kelas (ANOVA F)](../results/eda/08_anova_top.png)

*Gambar EDA: Fitur paling membedakan kelas (ANOVA F)*

![Gambar EDA: Proyeksi PCA dan LDA](../results/eda/09_pca_lda.png)

*Gambar EDA: Proyeksi PCA dan LDA*

![Gambar EDA: Proporsi outlier](../results/eda/10_outlier.png)

*Gambar EDA: Proporsi outlier*

![Gambar EDA: Perbedaan sebaran fitur Dataset 1 vs Dataset 2](../results/eda/11_domain_d1_vs_d2.png)

*Gambar EDA: Perbedaan sebaran fitur Dataset 1 vs Dataset 2*

## 4. Preprocessing

### 4.1 Tahap dan alasannya

| Tahap | Cara | Alasan (dari karakteristik data) |
|---|---|---|
| Pembersihan foto | Buang foto rusak, label tidak valid, foto kosong (std abu-abu < 3), duplikat | Foto rusak/kosong tidak membawa informasi; duplikat lintas split membuat nilai uji terlalu optimis |
| Resize | 128×128 bilinear, RGB | Ukuran asli sangat bervariasi; fitur HOG butuh ukuran tetap |
| Ekstraksi fitur | 1863 fitur warna/tekstur/bentuk | Mengubah foto menjadi data tabel |
| Missing value | `SimpleImputer(median)` | Data latih tidak punya NaN (EDA), tetapi foto baru di aplikasi bisa menghasilkan nilai tak terdefinisi; median tahan outlier |
| Outlier | Potong ke kuantil 1%–99% data latih (`QuantileClipper`) | EDA: banyak fitur miring dengan nilai ekstrem yang wajar (latar sangat terang), jadi foto dipertahankan dan hanya nilainya dibatasi |
| Fitur konstan | `VarianceThreshold(0)` | Fitur tanpa variasi tidak membedakan kelas |
| Scaling | `StandardScaler` | Rentang fitur sangat berbeda; SVM dan kNN berbasis jarak |
| Seleksi fitur | `SelectKBest(ANOVA F)`, k ∈ {300, 600, 1000} dituning | Banyak fitur redundan (korelasi tinggi), mengurangi dimensi untuk kNN/NB |
| Encoding label | Teks kelas → indeks 0–7 (urutan tetap) | Classifier butuh target numerik |
| Ketidakseimbangan | `class_weight='balanced'` (SVM), bobot kelas di loss CNN, opsi prior seragam (NB), macro-F1 | Jumlah foto per kelas tidak sama |
| Pembagian data | Berdasarkan foto asal (D1) dan bertingkat per kelas (D2) | Mencegah kebocoran dan menjaga proporsi kelas |
| CNN | Normalisasi mean/std per kanal, augmentasi flip/geser/kecerahan | Menstabilkan training dan menambah variasi |

Semua langkah tabel dibungkus dalam satu `Pipeline` scikit-learn yang di-*fit* hanya pada data latih (juga di setiap fold GridSearchCV), sehingga tidak ada informasi data validasi/uji yang bocor.

### 4.2 Hasil preprocessing

| Pemeriksaan | Jumlah dibuang |
|---|---|
| rusak | 0 |
| label tidak valid | 0 |
| foto kosong | 0 |
| duplikat (split sama) | 5 |
| duplikat lintas split (bocor) | 0 |
| **Total** | **5** dari 21400 |


Pada pipeline SVM: 1863 kolom awal → 0 fitur konstan dibuang → 1863 kolom → 1000 fitur terpilih (warna 24, tekstur 34, bentuk/tepi 942). Nilai yang dipotong sebagai outlier: 1.94%. Setelah standardisasi, rata-rata fitur 0.000 dan simpangan baku 1.000.

| Model | k terpilih | Warna | Tekstur | Bentuk/tepi |
|---|---|---|---|---|
| SVM | 1000 | 24 | 34 | 942 |
| KNN | 1000 | 24 | 34 | 942 |
| NB | 1000 | 24 | 34 | 942 |

![Gambar 3. Fitur sebelum dan sesudah preprocessing](../results/preprocessing/sebelum_sesudah_preprocessing.png)

*Gambar 3. Fitur sebelum dan sesudah preprocessing*

## 5. Metodologi pemodelan

### 5.1 Algoritma

| Model | Alasan pemilihan | Ruang tuning |
|---|---|---|
| SVM (RBF) | Efektif di dimensi tinggi, batas keputusan non-linear (EDA: kelas tumpang-tindih) | C ∈ {1, 10, 30}, γ ∈ {scale, 0.0005, 0.001}, k |
| kNN | Sederhana, non-parametrik, menjadi pembanding berbasis kemiripan | k tetangga ∈ {3, 5, 7, 9, 15}, bobot ∈ {seragam, jarak}, k fitur |
| Gaussian Naive Bayes | Model probabilistik cepat, baseline | var_smoothing ∈ {1e-9 … 1e-1}, prior ∈ {data, seragam}, k fitur |
| CNN (from scratch) | Pembanding: belajar fitur langsung dari piksel | 4 blok konvolusi (32–256 kanal), AdamW + OneCycle, 25 epoch, simpan epoch dengan val macro-F1 terbaik |

Keyakinan SVM dihitung dengan Platt scaling (`CalibratedClassifierCV`), bukan `SVC(probability=True)` yang menurut dokumentasi scikit-learn probabilitasnya bisa tidak konsisten dengan hasil `predict`.

### 5.2 Pembagian data dan tuning

- Latih: D1 latih + 40% D2. Validasi: D1 validasi + 10% D2 (untuk memilih model). Uji: D1 uji dan 50% D2, dilaporkan terpisah dan tidak pernah dipakai saat latih/tuning.
- Tuning: GridSearchCV 3-fold bertingkat, skor macro-F1, pada subset 4000 baris data latih; model akhir dilatih ulang pada seluruh data latih.

### 5.3 Metrik

- **Macro-F1 (utama):** rata-rata F1 semua kelas dengan bobot sama, sehingga kelas yang sulit (misalnya truk) tidak tertutupi kelas yang mudah.
- Accuracy, balanced accuracy, macro precision, macro recall, ROC-AUC one-vs-rest.
- Confusion matrix, F1 per kelas, interval kepercayaan 95% (bootstrap 1000×), uji McNemar, kalibrasi keyakinan (ECE), waktu latih dan waktu prediksi per foto.
- Pemilihan model aplikasi: model klasik (SVM, kNN, Naive Bayes) dengan macro-F1 validasi tertinggi, sesuai proposal. CNN hanya pembanding dan tidak dipasang sebagai model aplikasi.

## 6. Hasil dan analisis


Semua angka dihitung otomatis oleh `analyze.py` dari hasil training.

### Tabel metrik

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

### Model terbaik

- Sesuai proposal, model aplikasi dipilih dari model ML klasik (SVM, kNN, Naive Bayes) berdasarkan macro-F1 validasi; CNN hanya pembanding. **SVM** memiliki macro-F1 validasi tertinggi di antara model klasik (0.657) sehingga dipasang di aplikasi. Pada uji Dataset 1 nilainya 0.634 dan pada uji Dataset 2 0.633.
- Secara keseluruhan, CNN memiliki macro-F1 validasi lebih tinggi (0.824), tetapi tidak dipakai di aplikasi karena perannya sebagai pembanding; hasilnya tetap ditampilkan di tabel perbandingan aplikasi.
- Peringkat macro-F1 uji Dataset 1: CNN (0.798) > SVM (0.634) > kNN (0.495) > Naive Bayes (0.457).
- Uji McNemar SVM vs kNN: SVM benar saat kNN salah pada 652 foto, sebaliknya 243 foto; p = 7e-44, jadi **berbeda signifikan** (α = 0.05).
- Uji McNemar SVM vs Naive Bayes: SVM benar saat Naive Bayes salah pada 712 foto, sebaliknya 215 foto; p = 8.6e-63, jadi **berbeda signifikan** (α = 0.05).
- Uji McNemar SVM vs CNN: SVM benar saat CNN salah pada 155 foto, sebaliknya 637 foto; p = 4.1e-70, jadi **berbeda signifikan** (α = 0.05).

### Analisis per model

- Di antara model klasik, **SVM** terbaik. SVM RBF memisahkan kelas secara non-linear dan memakai bobot kelas seimbang; kNN sensitif terhadap dimensi tinggi (jarak menjadi kurang bermakna di ratusan fitur); Naive Bayes mengasumsikan fitur saling independen, padahal EDA menunjukkan banyak fitur berkorelasi tinggi.
- CNN unggul 0.165 poin macro-F1 dibanding model klasik terbaik pada uji Dataset 1. CNN mempelajari fiturnya sendiri dari piksel, sedangkan model klasik bergantung pada fitur warna/tekstur/bentuk yang dirancang manual.
- CNN mencapai macro-F1 validasi terbaik pada epoch 24 dari 25; bobot dari epoch itu yang disimpan (training tetap berjalan sampai epoch terakhir). Nilai terbaik muncul menjelang akhir training, jadi epoch yang lebih banyak mungkin masih menaikkan hasil.

### Overfitting

- SVM: selisih macro-F1 latih − validasi = 0.332 (indikasi overfitting).
- kNN: selisih macro-F1 latih − validasi = 0.482 (wajar untuk kNN dengan bobot jarak (setiap foto latih adalah tetangganya sendiri)).
- Naive Bayes: selisih macro-F1 latih − validasi = 0.005 (masih wajar).
- CNN: selisih macro-F1 latih − validasi = 0.082 (masih wajar).

### Tuning hyperparameter

- SVM: 27 kombinasi diuji, macro-F1 CV 0.483 sampai 0.573; terbaik per k: k=300: 0.516, k=600: 0.554, k=1000: 0.573. Parameter terpilih: `{'clf__C': '10', 'clf__gamma': 'scale', 'seleksi__k': '1000'}`.
- kNN: 30 kombinasi diuji, macro-F1 CV 0.391 sampai 0.461; terbaik per k: k=300: 0.435, k=600: 0.448, k=1000: 0.461. Parameter terpilih: `{'clf__n_neighbors': '15', 'clf__weights': 'distance', 'seleksi__k': '1000'}`.
- Naive Bayes: 30 kombinasi diuji, macro-F1 CV 0.432 sampai 0.462; terbaik per k: k=300: 0.436, k=600: 0.448, k=1000: 0.462. Parameter terpilih: `{'clf__priors': 'seragam', 'clf__var_smoothing': '1e-09', 'seleksi__k': '1000'}`.

### Kesalahan yang sering terjadi

- SVM: Truck → Car (79×); Bus → Truck (59×); Truck → Bus (54×).
- kNN: Truck → Bus (144×); Airplane → Boat (96×); Bicycle → Motorcycle (83×).
- Naive Bayes: Bicycle → Motorcycle (102×); Truck → Bus (95×); Truck → Car (86×).
- CNN: Truck → Car (63×); Car → Truck (48×); Bus → Truck (33×).
- Untuk SVM, kelas termudah adalah Airplane dan tersulit Truck (`02_f1_per_kelas.png`). Pasangan yang paling sering tertukar: Truck → Car, Bus → Truck. Contoh fotonya ada di `06_salah_prediksi.png`.

#### Kemungkinan penyebab kesalahan (`08_penyebab_kesalahan.png`)

- **Kelas yang mirip:** 25.0% dari 1086 kesalahan SVM pada uji Dataset 1 terjadi di antara Car, Truck, dan Bus, yang bentuknya sama-sama kotak beroda di jalan.
- **Ukuran objek:** kesalahan SVM pada kotak asli < 64 px adalah 44.2% (n=165), sedangkan pada ≥ 256 px 34.2% (n=974). Objek kecil lebih sering salah karena diperbesar ke 128×128 sehingga buram dan detail bentuknya hilang.
- **Latar foto:** kesalahan SVM pada Uji Dataset 1 (foto jalanan) 36.4% dan pada Uji Dataset 2 (foto satu kendaraan) 36.6%. Tingkat kesalahannya hampir sama, jadi sumber foto (jalanan atau satu kendaraan) bukan pembeda utama kesalahan model ini. Catatan: Dataset 2 tidak memuat kelas pesawat dan kereta, jadi perbandingan ini tidak sepenuhnya setara.

### Generalisasi ke sumber data lain

- SVM: uji Dataset 1 0.634 vs uji Dataset 2 0.633 (selisih -0.000).
- kNN: uji Dataset 1 0.495 vs uji Dataset 2 0.533 (selisih +0.037).
- Naive Bayes: uji Dataset 1 0.457 vs uji Dataset 2 0.497 (selisih +0.039).
- CNN: uji Dataset 1 0.798 vs uji Dataset 2 0.826 (selisih +0.027).
- Dataset 2 berisi foto satu kendaraan yang lebih jelas. Karena 40% Dataset 2 ikut dilatih, model sudah mengenal jenis foto ini; 50% sisanya tetap tidak pernah dilihat saat latih.

### Kalibrasi keyakinan

- SVM: rata-rata keyakinan 52.8% vs akurasi 63.6%, ECE 0.109.
- kNN: rata-rata keyakinan 50.1% vs akurasi 49.9%, ECE 0.038.
- Naive Bayes: rata-rata keyakinan 97.9% vs akurasi 46.9%, ECE 0.510.
- CNN: rata-rata keyakinan 71.4% vs akurasi 79.8%, ECE 0.084.
- ECE (expected calibration error) kecil berarti angka keyakinan di aplikasi bisa dipercaya.
- Kalibrasi terburuk: **Naive Bayes** (ECE 0.510), terlalu yakin karena mengasumsikan fitur saling independen, padahal banyak fitur berkorelasi tinggi.

### Efisiensi

- SVM: latih 387.63 detik, tuning 356.4 detik, prediksi 34.804 ms/foto (CPU), termasuk ekstraksi fitur 18.956 ms.
- kNN: latih 5.33 detik, tuning 69.5 detik, prediksi 30.689 ms/foto (CPU), termasuk ekstraksi fitur 19.286 ms.
- Naive Bayes: latih 5.66 detik, tuning 57.4 detik, prediksi 21.096 ms/foto (CPU), termasuk ekstraksi fitur 19.156 ms.
- CNN: latih 1033.53 detik, prediksi 11.717 ms/foto (CPU).
- Waktu prediksi diukur dari file foto sampai probabilitas keluar, satu foto sekali jalan di CPU, sama seperti di aplikasi. Waktu latih model klasik tidak termasuk ekstraksi fitur tabel latih (dihitung sekali di `build_features.py`).
![Gambar hasil: Perbandingan macro-F1 dengan interval kepercayaan 95%](../results/analysis/01_metrik_utama.png)

*Gambar hasil: Perbandingan macro-F1 dengan interval kepercayaan 95%*

![Gambar hasil: F1 per kelas](../results/analysis/02_f1_per_kelas.png)

*Gambar hasil: F1 per kelas*

![Gambar hasil: Macro-F1 latih vs validasi](../results/analysis/03_overfitting.png)

*Gambar hasil: Macro-F1 latih vs validasi*

![Gambar hasil: Kurva belajar CNN](../results/analysis/04_kurva_cnn.png)

*Gambar hasil: Kurva belajar CNN*

![Gambar hasil: Hasil GridSearchCV](../results/analysis/05_tuning.png)

*Gambar hasil: Hasil GridSearchCV*

![Gambar hasil: Contoh kesalahan model aplikasi](../results/analysis/06_salah_prediksi.png)

*Gambar hasil: Contoh kesalahan model aplikasi*

![Gambar hasil: Kesalahan per ukuran objek dan sumber foto](../results/analysis/08_penyebab_kesalahan.png)

*Gambar hasil: Kesalahan per ukuran objek dan sumber foto*

![Gambar hasil: Kalibrasi keyakinan](../results/analysis/07_keyakinan.png)

*Gambar hasil: Kalibrasi keyakinan*

![Confusion matrix SVM (uji Dataset 1)](../results/cm_svm_test.png)

*Confusion matrix SVM (uji Dataset 1)*

![Confusion matrix kNN (uji Dataset 1)](../results/cm_knn_test.png)

*Confusion matrix kNN (uji Dataset 1)*

![Confusion matrix Naive Bayes (uji Dataset 1)](../results/cm_nb_test.png)

*Confusion matrix Naive Bayes (uji Dataset 1)*

![Confusion matrix CNN (uji Dataset 1)](../results/cm_cnn_test.png)

*Confusion matrix CNN (uji Dataset 1)*

## 7. Deployment

- Aplikasi: **https://wheelscan.streamlit.app** (Streamlit di Streamlit Community Cloud, gratis, kode dari repo GitHub).
- Model yang dipakai: **SVM** (model klasik dengan macro-F1 validasi tertinggi, sesuai proposal). Aplikasi juga menampilkan tebakan keempat model, termasuk CNN pembanding.
- Alur: unggah foto → resize 128×128 → ekstraksi 1863 fitur (kode yang sama dengan training) → prediksi → tampilkan kelas, keyakinan, tiga kemungkinan teratas model terpilih, dan tabel perbandingan model. Tiga kemungkinan teratas kNN atau Naive Bayes bisa ditampilkan lewat pilihan model.
- Versi library di `requirements.txt` dikunci sama dengan saat training agar model joblib bisa dimuat. Versi Python di Streamlit Community Cloud juga harus sama dengan saat training.
- File model lebih dari 45 MB (SVM dan kNN menyimpan banyak vektor data latih) dipecah menjadi beberapa bagian karena batas ukuran file GitHub, lalu disambung lagi saat aplikasi dibuka; isinya identik.
- CNN pembanding di aplikasi dijalankan dengan NumPy: bobotnya diekspor dari PyTorch (BatchNorm dilebur ke konvolusi) supaya server gratis tidak perlu memasang PyTorch. Perhitungannya sama dengan model asli.
- Screenshot aplikasi ada di laporan akhir (`Laporan_Akhir_WheelScan.pdf`, bagian 4.2.5 Hasil Aplikasi).

## 8. Kesimpulan

1. Foto kendaraan berhasil diubah menjadi tabel 1863 fitur; EDA menunjukkan kelas hampir seimbang (rasio 1.1:1), 0.1% pasangan fitur berkorelasi |r| > 0.9, dan kelas saling tumpang-tindih, sehingga dipakai macro-F1, seleksi fitur, dan model non-linear.
2. Di antara algoritma klasik, **SVM** memiliki macro-F1 validasi tertinggi (0.657) dan dipasang di aplikasi. Urutan macro-F1 uji Dataset 1: SVM (0.634) > kNN (0.495) > Naive Bayes (0.457).
3. CNN pembanding mencapai macro-F1 uji Dataset 1 0.798, unggul 0.165 dari SVM, dengan waktu latih 1033.53 detik (GPU) dibanding 387.63 detik (CPU). Fitur yang dipelajari langsung dari piksel lebih kuat daripada fitur buatan tangan. Sesuai proposal, CNN tetap hanya pembanding.
4. Pada 50% Dataset 2 yang tidak pernah dilatih, SVM mencapai macro-F1 0.633 (uji Dataset 1: 0.634). Jadi model juga bekerja pada foto satu kendaraan seperti unggahan pengguna, bukan hanya pada potongan foto jalanan.

## 9. Keterbatasan dan saran

- Hanya 8 jenis kendaraan; foto berisi beberapa kendaraan akan ditebak sebagai satu kelas.
- Fitur buatan tangan (warna, tekstur, bentuk) dihitung dari seluruh foto termasuk latarnya, sehingga latar dan pencahayaan ikut memengaruhi tebakan.
- Beberapa parameter terpilih berada di batas rentang yang dicoba (SVM: k fitur = 1000, batas atas; kNN: jumlah tetangga = 15, batas atas; kNN: k fitur = 1000, batas atas; Naive Bayes: k fitur = 1000, batas atas), sehingga nilai terbaiknya mungkin di luar rentang itu dan belum diuji.
- Beberapa kombinasi tuning memberi skor CV yang sama persis (SVM: gamma scale, 0.001; Naive Bayes: var_smoothing 1e-07, 1e-05, 1e-09); GridSearchCV mengambil yang pertama dalam urutan grid, jadi pada rentang itu parameter tersebut tidak memengaruhi hasil.
- Dataset 2 tidak memiliki kelas pesawat dan kereta, sehingga uji pada sumber kedua tidak mencakup semua kelas.
- Banyak potongan Dataset 1 berukuran kecil sehingga buram setelah diperbesar.
- Pengaruh ikut melatih Dataset 2 tidak diuji terpisah (tidak ada model pembanding yang hanya dilatih dengan Dataset 1), sehingga besar manfaatnya belum diukur.
- Saran: deteksi objek sebelum klasifikasi, segmentasi latar, data dari lebih banyak sumber, atau model pretrained (transfer learning) sebagai pengembangan.

## 10. Pembagian peran

| Anggota | Tanggung jawab | Bukti kontribusi |
|---|---|---|
| 71241080-Grace Violin | Dataset dan pembersihan data (prepare_data.py, clean_data.py), EDA (eda.py), CNN pembanding (train_cnn.py), laporan bab 1-3 | Branch `grace`: prepare_data.py, data_utils.py, clean_data.py, eda.py, plotstyle.py, cnn.py, train_cnn.py, cnn_infer.py, Laporan_Akhir_WheelScan |
| 71241085-Samuel Kristos Xavier | Ekstraksi fitur dan preprocessing (features.py, build_features.py), model klasik dan tuning (train_classic.py), analisis dan deployment (analyze.py, compare.py, app.py), laporan bab 4-9 | Branch `samuel`: features.py, build_features.py, evaluation.py, train_classic.py, analyze.py, compare.py, app.py, make_report.py, notebook |

Semua anggota memahami seluruh alur dan menjawab pertanyaan tentang bagian mana pun.

## Daftar pustaka

- nirmalendu01. *vehicle_dataset*. Hugging Face Datasets. https://huggingface.co/datasets/nirmalendu01/vehicle_dataset
- aryadytm. *vehicle-classification-512x512*. Hugging Face Datasets. https://huggingface.co/datasets/aryadytm/vehicle-classification-512x512
- Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV.
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural Features for Image Classification. IEEE Trans. Systems, Man, and Cybernetics, 3(6), 610–621.
- Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. IEEE TPAMI, 24(7), 971–987.
- Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. CVPR.
- Hu, M.-K. (1962). Visual Pattern Recognition by Moment Invariants. IRE Trans. Information Theory, 8(2), 179–187.
- Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. Machine Learning, 20, 273–297.
- Platt, J. (1999). Probabilistic Outputs for Support Vector Machines. Advances in Large Margin Classifiers.
- McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions. Psychometrika, 12(2), 153–157.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.
- van der Walt, S. et al. (2014). scikit-image: Image Processing in Python. PeerJ, 2, e453.
