# Kerangka presentasi: WheelScan: Klasifikasi Jenis Kendaraan dari Foto dengan Perbandingan SVM, kNN, Naive Bayes, dan CNN

Durasi saran 12–15 menit + demo 3 menit. Pembicara dibagi rata supaya semua anggota terlihat menguasai.

## Slide 1: Judul dan anggota

Pembicara: **semua**

- Judul, nama dan NIM semua anggota

## Slide 2: Masalah dan tujuan

Pembicara: **71241080-Grace Violin**

- Mengenali 8 jenis kendaraan dari foto
- Fokus: ML klasik pada data tabel, CNN sebagai pembanding
- Output: aplikasi web WheelScan

## Slide 3: Dataset

Pembicara: **71241080-Grace Violin**

- 2 sumber Hugging Face, total 21395 foto bersih
- D1: potongan kotak dari foto jalanan COCO; D2: foto satu kendaraan
- Split berdasarkan foto asal (anti-bocor); D2 40/10/50
- Target: 8 kelas; atribut: 1863 fitur

Gambar: `results/eda/02_contoh_foto.png`

## Slide 4: EDA 1: distribusi dan kualitas

Pembicara: **71241080-Grace Violin**

- Rasio ketidakseimbangan 1.1:1 → macro-F1
- NaN 0, fitur konstan 0
- Outlier 0.9% nilai (1.5×IQR)

Gambar: `results/eda/01_distribusi_kelas.png`

## Slide 5: EDA 2: pola fitur

Pembicara: **71241080-Grace Violin**

- 0.1% pasangan fitur |r|>0.9 → seleksi fitur
- Pembeda utama: tekstur (9 dari 10 fitur ANOVA teratas), bukan warna
- Kelas tumpang-tindih di PCA → model non-linear dibandingkan

Gambar: `results/eda/08_anova_top.png`

## Slide 6: EDA 3: domain shift

Pembicara: **71241080-Grace Violin**

- Perbedaan sebaran fitur D1 vs D2 kecil (|d| maks. 0.33)
- D2 ikut dilatih karena model yang hanya dilatih D1 gagal pada foto katalog

Gambar: `results/eda/11_domain_d1_vs_d2.png`

## Slide 7: Preprocessing

Pembicara: **71241085-Samuel Kristos Xavier**

- Pembersihan foto: duplikat (split sama) 5
- Imputasi median → potong outlier 1–99% → VarianceThreshold → StandardScaler → SelectKBest
- Semua di-fit pada data latih saja (Pipeline)

Gambar: `results/preprocessing/sebelum_sesudah_preprocessing.png`

## Slide 8: Model dan tuning

Pembicara: **71241085-Samuel Kristos Xavier**

- SVM RBF, kNN, Gaussian NB + CNN from scratch
- GridSearchCV 3-fold, macro-F1, k fitur ikut dituning
- Parameter terpilih: SVM: {'clf__C': '10', 'clf__gamma': 'scale', 'seleksi__k': '1000'}; kNN: {'clf__n_neighbors': '15', 'clf__weights': 'distance', 'seleksi__k': '1000'}; Naive Bayes: {'clf__priors': 'seragam', 'clf__var_smoothing': '1e-09', 'seleksi__k': '1000'}

Gambar: `results/analysis/05_tuning.png`

## Slide 9: Hasil

Pembicara: **71241085-Samuel Kristos Xavier**

- Macro-F1 uji D1: SVM 0.634, kNN 0.495, Naive Bayes 0.457, CNN 0.798
- Model aplikasi: SVM (klasik terbaik di validasi); CNN pembanding
- Uji McNemar: vs kNN p=7e-44; vs Naive Bayes p=8.6e-63; vs CNN p=4.1e-70

Gambar: `results/analysis/01_metrik_utama.png`

## Slide 10: Analisis kesalahan

Pembicara: **71241085-Samuel Kristos Xavier**

- Kelas tersulit: Truck
- Pasangan sering tertukar: Truck→Car; Bus→Truck; Truck→Bus
- Kalibrasi terburuk: Naive Bayes (ECE 0.51)

Gambar: `results/analysis/06_salah_prediksi.png`

## Slide 11: Demo aplikasi

Pembicara: **71241085-Samuel Kristos Xavier**

- Link: https://wheelscan.streamlit.app
- Unggah 1 foto katalog (latar putih) dan 1 foto jalanan
- Tunjukkan kelas, keyakinan, dan tabel perbandingan 4 model
- Siapkan cadangan: screenshot hasil kalau internet bermasalah

## Slide 12: Kesimpulan dan keterbatasan

Pembicara: **71241080-Grace Violin**

- Jawab 3 rumusan masalah dengan angka di atas
- Keterbatasan: 8 kelas, sensitif latar, D2 tanpa pesawat/kereta
- Saran: deteksi objek, transfer learning

## Pertanyaan yang mungkin diajukan dosen

- **Kenapa macro-F1, bukan akurasi?** Kelas sudah hampir seimbang (rasio 1.1:1) berkat kuota per kelas; macro-F1 memberi bobot sama ke setiap kelas, jadi kelas yang sulit (misalnya truk) tetap terlihat, dan Dataset 2 hanya punya 6 kelas.
- **Bagaimana mencegah kebocoran data?** Split per foto asal (cocoid), hapus duplikat lintas split, semua preprocessing di dalam Pipeline yang di-fit pada data latih.
- **Kenapa Naive Bayes keyakinannya 100% padahal salah?** Asumsi independensi dilanggar oleh fitur yang sangat berkorelasi; terlihat di ECE.
- **Kenapa Dataset 2 ikut dilatih?** Uji awal aplikasi: model yang hanya dilatih Dataset 1 banyak salah pada foto katalog berlatar putih. 50% D2 tetap dijadikan uji yang tidak pernah dilihat.
- **Kenapa k = 1000?** Dipilih GridSearchCV dari {300, 600, 1000} berdasarkan macro-F1 CV; 1000 adalah batas atas, jadi k lebih besar belum diuji.
- **Kenapa aplikasi tidak memakai CNN kalau CNN lebih bagus?** Sesuai proposal yang disetujui: fokus proyek adalah ML klasik pada data tabel, CNN hanya pembanding. Tebakan CNN tetap ditampilkan di tabel perbandingan aplikasi.
- **Bagaimana CNN bisa jalan di aplikasi tanpa PyTorch?** Bobotnya diekspor ke NumPy dan BatchNorm dilebur ke konvolusi; hasil tebakannya sama dengan model PyTorch.
