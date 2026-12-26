# 🌿 Klasifikasi Penyakit Daun Tanaman Menggunakan Deep Learning

Proyek ini merupakan implementasi **Pembelajaran Mesin (Machine Learning)** untuk melakukan klasifikasi penyakit tanaman berdasarkan citra daun menggunakan pendekatan **Deep Learning**. Proyek dikembangkan dengan membandingkan dua arsitektur, yaitu **Custom Convolutional Neural Network (CNN)** dan **MobileNetV2 dengan Transfer Learning**.

Hasil kedua model diintegrasikan ke dalam aplikasi berbasis **Streamlit** sehingga pengguna dapat mengunggah gambar daun, memperoleh hasil prediksi, serta melihat perbandingan performa model.

---

## 📌 Daftar Isi

1. [Deskripsi Proyek](#-deskripsi-proyek)
2. [Tujuan Proyek](#-tujuan-proyek)
3. [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
4. [Dataset](#-dataset)
5. [Pemeriksaan dan Integritas Dataset](#-pemeriksaan-dan-integritas-dataset)
6. [Preprocessing dan Augmentasi Data](#-preprocessing-dan-augmentasi-data)
7. [Pembagian Dataset](#-pembagian-dataset)
8. [Pengembangan Model](#-pengembangan-model)
9. [Hasil Pelatihan dan Evaluasi](#-hasil-pelatihan-dan-evaluasi)
10. [Aplikasi Streamlit](#-aplikasi-streamlit)
11. [Struktur Proyek](#-struktur-proyek)
12. [Instalasi dan Penggunaan](#-instalasi-dan-penggunaan)
13. [Keterbatasan Proyek](#-keterbatasan-proyek)
14. [Referensi](#-referensi)

---

## 📖 Deskripsi Proyek

Penyakit tanaman dapat memengaruhi kualitas dan produktivitas hasil pertanian. Salah satu cara untuk membantu mengenali penyakit tanaman adalah melalui pengamatan visual terhadap kondisi daun.

Proyek ini memanfaatkan teknologi Deep Learning untuk mempelajari karakteristik visual daun, kemudian mengklasifikasikannya ke dalam kategori tanaman sehat maupun tanaman yang terindikasi mengalami penyakit.

Dua pendekatan digunakan dalam eksperimen ini:

- **Custom CNN:** Model Convolutional Neural Network yang dibangun dan dilatih dari awal (_training from scratch_).
- **MobileNetV2:** Model Deep Learning yang menggunakan pendekatan Transfer Learning dengan bobot pretrained ImageNet.

Kedua model dilatih dan dievaluasi menggunakan pembagian dataset yang sama agar hasil perbandingannya lebih konsisten.

## 🎯 Tujuan Proyek

1. Menerapkan konsep klasifikasi citra menggunakan Deep Learning.
2. Melakukan preprocessing dan augmentasi pada dataset citra tanaman.
3. Membangun model Custom CNN untuk klasifikasi penyakit daun.
4. Menerapkan Transfer Learning menggunakan arsitektur MobileNetV2.
5. Membandingkan performa kedua model berdasarkan metrik evaluasi.
6. Mengintegrasikan model ke dalam aplikasi berbasis Streamlit.
7. Menyediakan antarmuka untuk melakukan klasifikasi citra daun secara interaktif.

## 🛠 Teknologi yang Digunakan

| Teknologi       | Kegunaan                                 |
| --------------- | ---------------------------------------- |
| Python 3.12     | Bahasa pemrograman utama                 |
| TensorFlow 2.22 | Pengembangan dan pelatihan model         |
| Keras           | Pembangunan arsitektur Deep Learning     |
| MobileNetV2     | Arsitektur Transfer Learning             |
| NumPy           | Pengolahan data numerik                  |
| Pandas          | Pengolahan dan analisis data             |
| Matplotlib      | Visualisasi hasil eksperimen             |
| Scikit-learn    | Evaluasi dan perhitungan metrik          |
| Streamlit       | Pengembangan aplikasi web                |
| Pillow          | Membaca dan memproses citra              |
| Git dan GitHub  | Pengelolaan versi dan penyimpanan proyek |

Pengembangan dan pelatihan model dilakukan menggunakan Python pada lingkungan Windows dengan pemrosesan CPU.

## 🌱 Dataset

Dataset yang digunakan adalah **PlantVillage**, yaitu dataset citra daun tanaman yang memiliki berbagai kategori tanaman sehat dan tanaman dengan penyakit.

**Sumber dataset:**
[PlantVillage - Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage)

Dataset menggunakan konfigurasi `color` yang berisi citra berwarna RGB.

### Informasi Dataset

| Informasi              | Keterangan       |
| ---------------------- | ---------------- |
| Nama dataset           | PlantVillage     |
| Konfigurasi            | Color (RGB)      |
| Jumlah gambar          | 54.305           |
| Jumlah kelas           | 38               |
| Jumlah spesies tanaman | 14               |
| Format gambar          | JPEG dan PNG     |
| Resolusi gambar        | 256 × 256 piksel |
| Jumlah gambar JPEG     | 54.304           |
| Jumlah gambar PNG      | 1                |

### Distribusi Kelas

Dataset memiliki distribusi jumlah gambar yang tidak merata pada setiap kelas. Beberapa kelas memiliki jumlah gambar jauh lebih banyak dibandingkan kelas lainnya.

| No. | Kelas                                        |     Jumlah |
| --: | -------------------------------------------- | ---------: |
|   1 | Orange - Haunglongbing                       |      5.507 |
|   2 | Tomato - Tomato Yellow Leaf Curl Virus       |      5.357 |
|   3 | Soybean - Healthy                            |      5.090 |
|   4 | Peach - Bacterial Spot                       |      2.297 |
|   5 | Tomato - Bacterial Spot                      |      2.127 |
|   6 | Tomato - Late Blight                         |      1.909 |
|   7 | Squash - Powdery Mildew                      |      1.835 |
|   8 | Tomato - Septoria Leaf Spot                  |      1.771 |
|   9 | Tomato - Spider Mites                        |      1.676 |
|  10 | Apple - Healthy                              |      1.645 |
|  11 | Tomato - Healthy                             |      1.591 |
|  12 | Blueberry - Healthy                          |      1.502 |
|  13 | Pepper, Bell - Healthy                       |      1.478 |
|  14 | Tomato - Target Spot                         |      1.404 |
|  15 | Grape - Esca (Black Measles)                 |      1.383 |
|  16 | Corn - Common Rust                           |      1.192 |
|  17 | Grape - Black Rot                            |      1.180 |
|  18 | Corn - Healthy                               |      1.162 |
|  19 | Strawberry - Leaf Scorch                     |      1.109 |
|  20 | Grape - Leaf Blight                          |      1.076 |
|  21 | Cherry - Powdery Mildew                      |      1.052 |
|  22 | Potato - Late Blight                         |      1.000 |
|  23 | Potato - Early Blight                        |      1.000 |
|  24 | Tomato - Early Blight                        |      1.000 |
|  25 | Pepper, Bell - Bacterial Spot                |        997 |
|  26 | Corn - Northern Leaf Blight                  |        985 |
|  27 | Tomato - Leaf Mold                           |        952 |
|  28 | Cherry - Healthy                             |        854 |
|  29 | Apple - Apple Scab                           |        630 |
|  30 | Apple - Black Rot                            |        621 |
|  31 | Corn - Cercospora Leaf Spot / Gray Leaf Spot |        513 |
|  32 | Strawberry - Healthy                         |        456 |
|  33 | Grape - Healthy                              |        423 |
|  34 | Tomato - Tomato Mosaic Virus                 |        373 |
|  35 | Raspberry - Healthy                          |        371 |
|  36 | Peach - Healthy                              |        360 |
|  37 | Apple - Cedar Apple Rust                     |        275 |
|  38 | Potato - Healthy                             |        152 |
|     | **Total**                                    | **54.305** |

_Catatan: Nama kelas dipertahankan berdasarkan label dataset yang digunakan dalam proyek._

## 🔍 Pemeriksaan dan Integritas Dataset

Sebelum digunakan dalam pelatihan, dataset diperiksa untuk memastikan kualitas dan konsistensi data.

Pemeriksaan dilakukan menggunakan beberapa skrip:

- `src/inspect_dataset.py`: memeriksa struktur dan informasi dataset.
- `validate_images.py`: memeriksa apakah citra dapat dibaca oleh Python.
- `visualize_samples.py`: menampilkan beberapa contoh gambar dari dataset.

### Hasil Validasi Citra

| Pemeriksaan            |            Hasil |
| ---------------------- | ---------------: |
| Total gambar diperiksa |           54.305 |
| Gambar valid           |           54.305 |
| Gambar tidak valid     |                0 |
| Gambar JPEG            |           54.304 |
| Gambar PNG             |                1 |
| Resolusi               | 256 × 256 piksel |

Seluruh gambar berhasil dibaca dan tidak ditemukan file gambar yang rusak.

### Pemeriksaan Duplikasi Data

Pemeriksaan integritas tambahan dilakukan menggunakan algoritma SHA-256 untuk mengidentifikasi gambar yang memiliki isi biner identik pada pembagian data training dan testing.

Hasil pemeriksaan menemukan **5 pasang gambar identik** yang berada pada kedua pembagian tersebut.

Jumlah tersebut setara dengan sekitar 0,0092% dari keseluruhan dataset.

Karena jumlahnya relatif kecil, pembagian resmi dataset tetap dipertahankan tanpa perubahan. Namun, temuan ini dicatat sebagai potensi kebocoran data (_data leakage_) dalam evaluasi. Oleh karena itu, hasil pengujian perlu diinterpretasikan dengan mempertimbangkan keterbatasan tersebut.

Pemeriksaan `leaf-map.json` juga menemukan bahwa tidak terdapat tumpang tindih pada identitas daun asli yang berhasil diverifikasi. Kelompok yang terbentuk dari nama fallback tidak dianggap sebagai identitas daun yang telah terkonfirmasi.

## ⚙️ Preprocessing dan Augmentasi Data

Preprocessing dilakukan untuk menyiapkan gambar agar memiliki format yang konsisten sebelum diberikan kepada model.

### Tahapan Preprocessing

1. Membaca citra dari dataset PlantVillage.
2. Menggunakan citra berwarna dengan format RGB.
3. Mengubah ukuran gambar menjadi **224 × 224 piksel**.
4. Mengubah nilai piksel ke rentang **0–1**.
5. Mengelompokkan gambar berdasarkan label kelas.
6. Membentuk dataset dalam format batch untuk proses pelatihan.

### Data Augmentation

Untuk meningkatkan variasi data pelatihan dan membantu mengurangi risiko overfitting, digunakan teknik augmentasi data:

| Teknik          | Pengaturan |
| --------------- | ---------- |
| Random Flip     | Horizontal |
| Random Rotation | 0,08       |
| Random Zoom     | 0,1        |
| Random Contrast | 0,1        |

Augmentasi diterapkan secara dinamis selama proses pelatihan melalui layer model. Dengan demikian, gambar asli tidak perlu digandakan secara permanen.

Augmentasi hanya aktif ketika model berada dalam mode training dan tidak diterapkan pada data validasi maupun data pengujian.

## 📊 Pembagian Dataset

Pembagian data menggunakan konfigurasi resmi PlantVillage untuk data training dan testing. Sebagian data training kemudian dipisahkan kembali secara stratified untuk membentuk validation set.

| Pembagian  | Jumlah Gambar |
| ---------- | ------------: |
| Training   |        39.236 |
| Validation |         4.360 |
| Testing    |        10.709 |
| **Total**  |    **54.305** |

Keterangan:

- Training digunakan untuk melatih parameter model.
- Validation digunakan untuk memantau performa model selama pelatihan dan membantu menentukan checkpoint terbaik.
- Testing digunakan untuk mengevaluasi kemampuan generalisasi model terhadap data yang tidak digunakan dalam proses pelatihan maupun validasi.

Pembagian dilakukan dengan mempertahankan proporsi kelas (_stratified split_). Seluruh 38 kelas terdapat pada masing-masing pembagian data dan tidak ditemukan tumpang tindih path antara training, validation, dan testing.

## 🧠 Pengembangan Model

Dalam proyek ini, dua model dikembangkan untuk membandingkan pendekatan pelatihan dari awal dengan pendekatan Transfer Learning.

### 1. Custom CNN

Custom CNN merupakan model Convolutional Neural Network yang dibangun dari awal tanpa menggunakan bobot pretrained.

**Arsitektur model:**

| Lapisan            | Konfigurasi                           |
| ------------------ | ------------------------------------- |
| Input              | 224 × 224 × 3                         |
| Data Augmentation  | Random Flip, Rotation, Zoom, Contrast |
| Conv2D Block 1     | 32 filter                             |
| Conv2D Block 2     | 64 filter                             |
| Conv2D Block 3     | 128 filter                            |
| Conv2D Block 4     | 256 filter                            |
| Normalization      | Batch Normalization                   |
| Activation         | ReLU                                  |
| Pooling            | MaxPooling2D                          |
| Feature Extraction | GlobalAveragePooling2D                |
| Dense              | 256 neuron, ReLU                      |
| Dropout            | 0,5                                   |
| Output             | 38 neuron, Softmax                    |

**Konfigurasi pelatihan:**

| Parameter         | Nilai                           |
| ----------------- | ------------------------------- |
| Optimizer         | Adam                            |
| Learning Rate     | 0,001                           |
| Loss Function     | Sparse Categorical Crossentropy |
| Batch Size        | 16                              |
| Maksimum Epoch    | 30                              |
| Early Stopping    | Patience 5                      |
| ReduceLROnPlateau | Patience 3                      |
| Checkpoint        | Berdasarkan `val_loss`          |

Model memiliki total **465.414 parameter**, dengan 464.454 parameter yang dapat dilatih.

Pelatihan berhenti secara otomatis setelah 11 epoch berdasarkan mekanisme Early Stopping. Model terbaik disimpan berdasarkan nilai validation loss.

### 2. MobileNetV2 - Transfer Learning

MobileNetV2 merupakan arsitektur Convolutional Neural Network yang digunakan dengan pendekatan Transfer Learning.

Model menggunakan bobot pretrained dari ImageNet. Lapisan dasar MobileNetV2 dibekukan (_frozen_) selama proses pelatihan, sedangkan bagian classifier disesuaikan dengan 38 kelas PlantVillage.

**Arsitektur model:**

| Lapisan             | Konfigurasi                           |
| ------------------- | ------------------------------------- |
| Input               | 224 × 224 × 3                         |
| Data Augmentation   | Random Flip, Rotation, Zoom, Contrast |
| Rescaling           | 255                                   |
| Preprocessing       | MobileNetV2 `preprocess_input`        |
| Base Model          | MobileNetV2 ImageNet                  |
| Base Model Training | Frozen                                |
| Feature Extraction  | GlobalAveragePooling2D                |
| Dense               | 256 neuron, ReLU                      |
| Dropout             | 0,4                                   |
| Output              | 38 neuron, Softmax                    |

**Konfigurasi pelatihan:**

| Parameter         | Nilai                           |
| ----------------- | ------------------------------- |
| Optimizer         | Adam                            |
| Learning Rate     | 0,001                           |
| Loss Function     | Sparse Categorical Crossentropy |
| Batch Size        | 16                              |
| Maksimum Epoch    | 20                              |
| Early Stopping    | Patience 5                      |
| ReduceLROnPlateau | Patience 3                      |
| Checkpoint        | Berdasarkan `val_loss`          |

Model memiliki total **2.595.686 parameter**, dengan 337.702 parameter yang dapat dilatih.

Pelatihan menyelesaikan seluruh 20 epoch. Checkpoint terbaik dipilih berdasarkan nilai validation loss.

## 📈 Hasil Pelatihan dan Evaluasi

Kedua model dievaluasi menggunakan test set yang sama, yaitu sebanyak 10.709 gambar dari 38 kelas.

Metrik yang digunakan meliputi:

- **Accuracy:** Mengukur proporsi prediksi yang benar dari seluruh data pengujian.
- **Precision:** Mengukur ketepatan prediksi positif model.
- **Recall:** Mengukur kemampuan model menemukan data dari kelas yang sebenarnya.
- **F1-Score:** Menggabungkan precision dan recall melalui rata-rata harmonik.

Precision, recall, dan F1-Score pada tabel perbandingan menggunakan nilai _weighted average_.

### Hasil Evaluasi Custom CNN

| Metrik             |  Hasil |
| ------------------ | -----: |
| Accuracy           | 90,73% |
| Weighted Precision | 91,38% |
| Weighted Recall    | 90,73% |
| Weighted F1-Score  | 90,55% |

### Hasil Evaluasi MobileNetV2

| Metrik             |  Hasil |
| ------------------ | -----: |
| Accuracy           | 96,20% |
| Weighted Precision | 96,25% |
| Weighted Recall    | 96,20% |
| Weighted F1-Score  | 96,17% |

### Perbandingan Kedua Model

| Metrik             | Custom CNN | MobileNetV2 |
| ------------------ | ---------: | ----------: |
| Accuracy           |     90,73% |  **96,20%** |
| Weighted Precision |     91,38% |  **96,25%** |
| Weighted Recall    |     90,73% |  **96,20%** |
| Weighted F1-Score  |     90,55% |  **96,17%** |

\<details> \<summary>\<strong>Analisis hasil perbandingan\</strong>\</summary>

Berdasarkan hasil evaluasi, MobileNetV2 memperoleh performa lebih tinggi dibandingkan Custom CNN pada seluruh metrik yang digunakan.

Perbedaan accuracy kedua model adalah **5,47 poin persentase**.

Hasil ini menunjukkan bahwa dalam eksperimen menggunakan konfigurasi dan dataset tersebut, pendekatan Transfer Learning dengan MobileNetV2 memberikan hasil klasifikasi yang lebih baik dibandingkan Custom CNN yang dilatih dari awal.

MobileNetV2 kemudian digunakan sebagai model utama dalam aplikasi, sedangkan Custom CNN tetap disediakan sebagai model pembanding.

\</details>

### Hasil Evaluasi Per Kelas

Evaluasi tambahan dilakukan menggunakan classification report untuk melihat performa model pada setiap kelas.

Hasil evaluasi Custom CNN menunjukkan bahwa beberapa kelas masih memiliki nilai F1-Score yang relatif rendah, antara lain:

- Potato - Healthy: 62,50%
- Tomato - Spider Mites: 65,40%
- Tomato - Early Blight: 68,11%
- Pepper, Bell - Bacterial Spot: 72,03%
- Corn - Cercospora Leaf Spot / Gray Leaf Spot: 75,79%
- Tomato - Leaf Mold: 77,51%

Hasil tersebut menunjukkan bahwa performa model tidak selalu merata pada seluruh kelas. Perbedaan jumlah gambar dan karakteristik visual antarkelas dapat menjadi salah satu aspek yang perlu diperhatikan dalam pengembangan selanjutnya.

### Artefak Hasil Eksperimen

Beberapa hasil pelatihan dan evaluasi disimpan dalam direktori `results/` dan `models/`.

| Lokasi             | Keterangan                                         |
| ------------------ | -------------------------------------------------- |
| `results/metrics/` | Hasil perhitungan metrik dan classification report |
| `results/plots/`   | Grafik distribusi data dan visualisasi evaluasi    |
| `models/`          | Model hasil pelatihan dalam format Keras           |

## 🖥️ Aplikasi Streamlit

Kedua model diintegrasikan ke dalam aplikasi berbasis Streamlit untuk menyediakan antarmuka klasifikasi citra yang interaktif.

Aplikasi menyediakan lima halaman utama:

### 1. Dashboard

Menampilkan ringkasan proyek, informasi dataset, jumlah kelas, jumlah gambar, dan informasi model yang digunakan.

### 2. Disease Classification

Pengguna dapat mengunggah gambar daun tanaman untuk mendapatkan hasil klasifikasi.

Fitur ini menggunakan model yang telah dilatih untuk menghasilkan prediksi berdasarkan gambar yang diberikan.

### 3. Model Comparison

Menampilkan perbandingan performa Custom CNN dan MobileNetV2, termasuk visualisasi metrik evaluasi serta grafik riwayat pelatihan.

### 4. Model Evaluation

Menyediakan informasi hasil evaluasi model, termasuk confusion matrix dan classification report.

### 5. About Me

Menampilkan informasi pengembang dan keterangan proyek.

## 📁 Struktur Proyek

Berikut struktur direktori utama proyek:

```text
UAP/
│
├── .venv/
│
├── app/
│   └── app.py
│
├── models/
│   ├── custom_cnn_best.keras
│   └── mobilenetv2_best.keras
│
├── notebooks/
│
├── PlantVillage/
│   ├── leaf_grouping/
│   │   └── leaf-map.json
│   │
│   ├── raw/
│   │   └── color/
│   │
│   └── splits/
│       ├── color_train.txt
│       └── color_test.txt
│
├── results/
│   ├── metrics/
│   └── plots/
│
├── src/
│   ├── __init__.py
│   ├── checks/
│   ├── cnn/
│   ├── data/
│   ├── evaluation/
│   ├── mobilenet/
│   ├── tests/
│   └── visualization/
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── README.md
└── requirements.txt
```

**Keterangan direktori:**

| Direktori            | Fungsi                               |
| -------------------- | ------------------------------------ |
| `app/`               | Source code aplikasi Streamlit       |
| `models/`            | Menyimpan model hasil pelatihan      |
| `notebooks/`         | Notebook untuk eksperimen            |
| `PlantVillage/`      | Dataset dan informasi pembagian data |
| `results/metrics/`   | Hasil evaluasi dalam format tabel    |
| `results/plots/`     | Grafik dan visualisasi               |
| `src/checks/`        | Pemeriksaan dataset                  |
| `src/cnn/`           | Implementasi Custom CNN              |
| `src/data/`          | Preprocessing dan augmentasi data    |
| `src/evaluation/`    | Evaluasi model                       |
| `src/mobilenet/`     | Implementasi MobileNetV2             |
| `src/tests/`         | Pengujian komponen proyek            |
| `src/visualization/` | Visualisasi hasil eksperimen         |
| `.streamlit/`        | Konfigurasi tampilan aplikasi        |

## 🚀 Instalasi dan Penggunaan

### Persyaratan

- Python 3.12
- Git
- pip
- Koneksi internet untuk instalasi dependency

### 1. Clone Repository

```bash
git clone https://github.com/V1ole23/PlantVillage-AI.git
```

Masuk ke direktori proyek:

```bash
cd PlantVillage-AI
```

### 2. Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment pada Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Instalasi Dependency

Perbarui pip:

```bash
python -m pip install --upgrade pip
```

Instal seluruh library yang diperlukan:

```bash
python -m pip install -r requirements.txt
```

### 4. Menjalankan Aplikasi

Pastikan kedua file model tersedia di dalam direktori `models/`.

Jalankan aplikasi dengan perintah:

```bash
python -m streamlit run app/app.py
```

Setelah berhasil dijalankan, aplikasi dapat diakses melalui alamat lokal yang ditampilkan pada terminal, biasanya:

```text
http://localhost:8501
```

## ⚠️ Keterbatasan Proyek

Beberapa keterbatasan yang perlu diperhatikan:

1. Dataset PlantVillage memiliki distribusi kelas yang tidak seimbang.
2. Ditemukan lima pasang gambar identik pada pembagian resmi training dan testing. Pembagian dataset dipertahankan, sehingga temuan tersebut perlu dipertimbangkan ketika menginterpretasikan hasil evaluasi.
3. Hasil klasifikasi bergantung pada kualitas, pencahayaan, sudut pengambilan, dan karakteristik gambar yang diunggah.
4. Dataset yang digunakan memiliki karakteristik tertentu dan belum tentu merepresentasikan seluruh kondisi daun tanaman di lingkungan pertanian nyata.
5. Hasil prediksi merupakan keluaran model klasifikasi dan tidak menggantikan pemeriksaan langsung oleh ahli pertanian atau tenaga profesional terkait.
6. Pelatihan dilakukan menggunakan CPU sehingga waktu pelatihan dapat lebih lama dibandingkan penggunaan GPU.

## 📚 Referensi

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). _Using Deep Learning for Image-Based Plant Disease Detection_. Frontiers in Plant Science, 7, 1419.
   [https://doi.org/10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419)

2. Hugging Face. _PlantVillage Dataset_.
   [https://huggingface.co/datasets/mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)

3. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). _MobileNetV2: Inverted Residuals and Linear Bottlenecks_. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

4. TensorFlow. _TensorFlow Documentation_.
   [https://www.tensorflow.org/](https://www.tensorflow.org/)

5. Streamlit. _Streamlit Documentation_.
   [https://docs.streamlit.io/](https://docs.streamlit.io/)

---

## 👨‍💻 Informasi Pengembang

**Muhammad Qhoirul**
NIM: 202510370110245

Program Studi Informatika
Universitas Muhammadiyah Malang

Mata Kuliah: Pembelajaran Mesin
Proyek: Ujian Akhir Praktikum (UAP)

---

\<p align="center">
&#x20; \<strong>PlantVillage - Klasifikasi Penyakit Daun Tanaman Menggunakan Deep Learning\</strong>\<br>
&#x20; Dibangun sebagai implementasi pembelajaran Deep Learning untuk klasifikasi citra.
\</p>
