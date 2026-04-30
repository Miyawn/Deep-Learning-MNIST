# LAPORAN PROGRESS 1
## TUGAS BESAR DEEP LEARNING

**Judul Proyek:** Implementasi Convolutional Neural Network (CNN) untuk Restorasi Citra Wajah pada Dataset CelebA  
**Topik:** Deep Learning

## Identitas Kelompok
- Kelompok: Kelompok 1
- Anggota 1: Tengku Rayhan Saputra - 11221044
- Anggota 2: Muhammad Shadam Bastian - 11221042
- Anggota 3: Muhammad Sheva Mantovany - 11221060
- Anggota 4: Syahrubi Alam Bahari - 11221068
- Anggota 5: Tatak Adi Subagyo - 11221073
- Tautan Repositori GitHub: https://github.com/TatakAdi/DeepLearning_Group1

## 1. PENDAHULUAN & TUJUAN EKSPERIMEN AWAL
Pengenalan aksi manusia dalam video merupakan permasalahan penting di bidang computer vision karena memanfaatkan informasi spasial dan temporal secara bersamaan. Salah satu pendekatan yang efektif adalah *two-stream convolutional networks* yang diperkenalkan oleh Karen Simonyan dan Andrew Zisserman. Pendekatan ini memisahkan pemrosesan *appearance* dari frame statis dan *motion* melalui *optical flow*.

Tujuan eksperimen awal (*baseline*) ini adalah membangun model *two-stream CNN* standar untuk pengenalan aksi sebagai fondasi sistem. Masalah utama yang ingin diselesaikan adalah keterbatasan model dalam mengenali aksi tanpa mempertimbangkan identitas individu. Oleh karena itu, hasil eksperimen ini dijadikan acuan untuk pengembangan model *identity-aware action recognition*, agar sistem dapat memahami tidak hanya jenis aksi, tetapi juga siapa pelakunya.

## 2. METODOLOGI DATA (DATA PIPELINE)
### a. Deskripsi Dataset
- Sumber data: CelebA
- Jumlah data total: 2000 gambar wajah
- Pembagian data: 80% training, 20% validation
- Jenis data: Citra RGB wajah
- Ukuran setelah preprocessing: 128 x 128 piksel
- Input model: Low Quality (LQ) image
- Target model: High Quality (HQ) image
- Jumlah training data: 1600 gambar
- Jumlah validation data: 400 gambar
- Distribusi kelas: Tidak menggunakan kelas karena tugas berupa *image restoration*, bukan klasifikasi

### b. Pra-pemrosesan Data (Preprocessing & Augmentasi)
Tahap preprocessing dilakukan menggunakan `torchvision.transforms`. Setiap gambar dibaca dengan PIL, dikonversi ke RGB, lalu diproses melalui `CenterCrop`, `Resize`, dan `ToTensor`. Setelah citra HQ diperoleh, citra LQ dibuat melalui proses *degradation*.

| Tahap | Proses | Tujuan |
|---|---|---|
| CenterCrop | Crop tengah dengan ukuran 178 piksel | Mengambil area wajah yang lebih konsisten |
| Resize | Mengubah citra menjadi 128 x 128 piksel | Menyeragamkan ukuran input dan mengurangi beban komputasi |
| ToTensor | Mengubah gambar PIL menjadi tensor PyTorch | Menyiapkan data untuk model deep learning |
| Downscale | Resize gambar ke 64 x 64 piksel | Membuat efek low-resolution/blur |
| Upscale | Resize kembali ke 128 x 128 piksel | Membuat citra LQ dengan detail berkurang |
| Noise | Menambahkan noise ringan sebesar `0.02 * torch.rand_like(img)` | Mensimulasikan degradasi kualitas gambar |
| Clamp | Membatasi nilai pixel pada rentang 0 sampai 1 | Menjaga nilai pixel tetap valid |

Pada Progress 1, augmentasi seperti `random flip`, `rotation`, `color jitter`, atau `random crop` belum digunakan. Fokus eksperimen masih pada validasi pipeline dasar dan baseline CNN sederhana. Augmentasi direncanakan ditambahkan pada Progress 2 untuk meningkatkan generalisasi model.

**Gambar 2.1** Visualisasi pasangan data LQ dan HQ dari pipeline CelebA.

## 3. ARSITEKTUR BASELINE MODEL
Model baseline pada notebook adalah `SimpleRestorationCNN`. Arsitektur ini menggunakan beberapa layer konvolusi dengan aktivasi ReLU dan layer output Sigmoid. Model menerima input citra RGB berukuran 128 x 128 piksel dan menghasilkan output citra RGB dengan ukuran yang sama. Jumlah parameter model sekitar 0,04 juta, sehingga model tergolong ringan dan sesuai untuk baseline awal.

| Bagian Arsitektur | Spesifikasi |
|---|---|
| Jenis arsitektur | CNN sederhana untuk image restoration |
| Input | Tensor citra LQ dengan bentuk `batch_size x 3 x 128 x 128` |
| Conv layer 1 | `Conv2d(3 -> 32, kernel=3, padding=1)` |
| Activation 1 | `ReLU(inplace=True)` |
| Conv layer 2 | `Conv2d(32 -> 64, kernel=3, padding=1)` |
| Activation 2 | `ReLU(inplace=True)` |
| Conv layer 3 | `Conv2d(64 -> 32, kernel=3, padding=1)` |
| Activation 3 | `ReLU(inplace=True)` |
| Output layer | `Conv2d(32 -> 3, kernel=3, padding=1)` |
| Output activation | `Sigmoid` (rentang nilai pixel 0 sampai 1) |
| Output shape uji | `torch.Size([1, 3, 128, 128])` |
| Jumlah parameter | Sekitar 0,04 juta parameter |

Pemilihan CNN sederhana di tahap awal bertujuan memperoleh baseline yang mudah dipahami dan dijalankan. Model ini belum menggunakan *skip connection*, *residual block*, *attention mechanism*, maupun komponen diffusion.

## 4. HASIL EKSPERIMEN TRAINING
### a. Konfigurasi Hyperparameter (Baseline)
- Epochs: 2
- Batch size: 6
- Learning rate: 0.001
- Optimizer: Adam
- Loss function: MSELoss

### b. Hasil Evaluasi Awal
- Training loss epoch 1: 0.0596
- Training loss epoch 2: 0.0296
- Validation loss epoch 1: 0.0337
- Validation loss epoch 2: 0.0294

## 5. ANALISIS HASIL & KENDALA TEKNIS
### c. Analisis Singkat
Berdasarkan hasil eksperimen awal, model baseline menunjukkan indikasi belajar karena training loss dan validation loss sama-sama menurun. Penurunan training loss cukup signifikan dari epoch pertama ke epoch kedua, sementara validation loss juga menurun meskipun tidak sebesar training loss. Ini menunjukkan model mulai menangkap pola dasar untuk memetakan citra LQ menjadi lebih mendekati citra HQ.

Namun, eksperimen masih terbatas pada 2 epoch sehingga belum cukup untuk menyimpulkan performa model secara menyeluruh. Model masih berpotensi *underfitting* karena arsitektur yang digunakan sangat sederhana dan belum memanfaatkan teknik lanjutan seperti residual learning, skip connection, perceptual loss, atau adversarial loss. Selain itu, resolusi gambar 128 x 128 piksel juga membatasi detail yang dapat dipelajari model.

Dari sisi gap training-validation, belum terlihat indikasi *overfitting* yang kuat karena validation loss tetap menurun. Meski demikian, jika training dilanjutkan ke jumlah epoch yang lebih banyak, perlu dipantau apakah validation loss tetap turun atau justru meningkat.

### d. Kendala yang Dihadapi (Troubleshooting)
Salah satu kendala utama adalah keterbatasan implementasi pada repository resmi OSDFace. Repository yang tersedia berfokus pada tahap inference dan tidak menyediakan pipeline training secara lengkap. Hal ini menyulitkan pemahaman alur pelatihan secara menyeluruh dan membatasi ruang eksplorasi peningkatan performa atau modifikasi arsitektur.

Dampaknya, proses eksperimen menjadi kurang fleksibel karena tidak ada acuan langsung untuk training sesuai metode pada paper. Selain itu, beberapa dependensi dan komponen penting tidak terdokumentasi secara jelas, sehingga implementasi ulang menjadi lebih kompleks dan membutuhkan waktu tambahan.

Untuk mengatasi kendala tersebut, dilakukan pendekatan dengan mempelajari bagian inti repository yang tersedia (khususnya mekanisme inference), lalu menggabungkannya dengan referensi paper dan sumber relevan lain. Pipeline training kemudian dibangun secara mandiri dengan menyesuaikan konsep yang mendekati OSDFace.

## 6. RENCANA LANJUTAN (PROGRESS 2)
Rencana lanjutan pada Progress 2 adalah melakukan pengembangan bertahap dari model baseline CNN yang telah dibuat pada Progress 1. Fokus utama tahap berikutnya adalah meningkatkan kualitas restorasi citra wajah dan mulai mengarahkan model ke konsep *identity-aware face restoration*.

Rencana pengembangan:
- Melanjutkan training dengan jumlah epoch lebih banyak untuk memantau tren training loss dan validation loss.
- Menambahkan evaluasi visual dengan membandingkan citra LQ, hasil restorasi model, dan citra HQ.
- Mulai menguji pendekatan identity-aware secara sederhana, misalnya membandingkan kemiripan wajah sebelum dan sesudah restorasi menggunakan fitur wajah.

Dengan rencana tersebut, Progress 2 difokuskan pada peningkatan model secara bertahap tanpa langsung mengubah seluruh arsitektur. Pendekatan ini memudahkan analisis dampak setiap perubahan terhadap baseline Progress 1.
