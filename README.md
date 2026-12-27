# 🌿 PlantVillage-AI

### Klasifikasi Penyakit Daun Tanaman Menggunakan Deep Learning

<p align="center">
  <strong>PlantVillage-AI</strong> merupakan aplikasi berbasis Machine Learning untuk mengklasifikasikan penyakit tanaman berdasarkan gambar daun menggunakan arsitektur Custom CNN dan MobileNetV2.
</p>

<p align="center">
  <a href="https://plantvillage-ai.streamlit.app/"><strong>🌐 Live Demo</strong></a>
  &nbsp; | &nbsp;
  <a href="https://github.com/V1ole23/PlantVillage-AI"><strong>📂 GitHub Repository</strong></a>
</p>

---

## 📌 Deskripsi Proyek

PlantVillage-AI merupakan proyek akhir mata kuliah Pembelajaran Mesin yang berfokus pada penerapan Deep Learning untuk klasifikasi penyakit tanaman berdasarkan citra daun.

Proyek ini menggunakan dataset PlantVillage yang terdiri dari 54.305 gambar dengan 38 kelas. Dua pendekatan model dikembangkan dan dibandingkan, yaitu Custom Convolutional Neural Network (CNN) yang dibangun dari awal dan MobileNetV2 menggunakan pendekatan transfer learning.

Kedua model diintegrasikan ke dalam aplikasi web menggunakan Streamlit. Pengguna dapat mengunggah gambar daun, memperoleh hasil prediksi, serta melihat perbandingan dan evaluasi performa model.

## 🎯 Tujuan Proyek

1. Menerapkan konsep Deep Learning untuk klasifikasi citra tanaman.
2. Melakukan eksplorasi dan validasi dataset PlantVillage.
3. Membangun model Custom CNN untuk klasifikasi penyakit daun.
4. Menerapkan transfer learning menggunakan MobileNetV2.
5. Mengevaluasi dan membandingkan performa kedua model.
6. Mengimplementasikan model ke dalam aplikasi web interaktif menggunakan Streamlit.

## 🌐 Live Demo

Aplikasi PlantVillage-AI telah di-deploy menggunakan Streamlit Community Cloud dan dapat diakses melalui tautan berikut:

**[Buka Aplikasi PlantVillage-AI](https://plantvillage-ai.streamlit.app/)**

Pengguna dapat mencoba fitur klasifikasi penyakit daun, membandingkan performa model, serta melihat hasil evaluasi tanpa harus melakukan instalasi aplikasi secara lokal.

### Informasi Deployment

| Keterangan | Detail                                                                  |
| ---------- | ----------------------------------------------------------------------- |
| Platform   | Streamlit Community Cloud                                               |
| Repository | [V1ole23/PlantVillage-AI](https://github.com/V1ole23/PlantVillage-AI)   |
| Branch     | `main`                                                                  |
| Main file  | `app/app.py`                                                            |
| Live Demo  | [plantvillage-ai.streamlit.app](https://plantvillage-ai.streamlit.app/) |

---

## 📊 Dataset

### PlantVillage Dataset

Dataset yang digunakan adalah **PlantVillage**, yaitu dataset citra daun tanaman yang digunakan untuk penelitian klasifikasi penyakit tanaman.

Sumber : https://huggingface.co/datasets/mohanty/PlantVillage

| Informasi              |           Detail |
| ---------------------- | ---------------: |
| Nama Dataset           |     PlantVillage |
| Jumlah Gambar          |           54.305 |
| Jumlah Kelas           |               38 |
| Jumlah Spesies Tanaman |               14 |
| Resolusi Gambar        | 256 × 256 piksel |
| Format Gambar          |     JPEG dan PNG |

Dataset terdiri dari gambar daun tanaman sehat maupun daun yang terindikasi memiliki penyakit.

### Distribusi Dataset

Dataset dibagi menjadi tiga bagian:

| Pembagian  | Jumlah Gambar |
| ---------- | ------------: |
| Training   |        39.236 |
| Validation |         4.360 |
| Testing    |        10.709 |
| **Total**  |    **54.305** |

Pembagian data dilakukan dengan mempertahankan distribusi kelas agar data training, validation, dan testing dapat merepresentasikan kelas-kelas dalam dataset.

### Validasi Dataset

Sebelum digunakan dalam pelatihan model, dataset melalui proses pemeriksaan untuk memastikan kualitas dan konsistensi data.

Hasil pemeriksaan:

- Total gambar yang diperiksa: 54.305.
- Gambar valid: 54.305.
- Gambar tidak valid: 0.
- Format JPEG: 54.304.
- Format PNG: 1.
- Resolusi gambar: 256 × 256 piksel.

Pemeriksaan juga mencakup struktur direktori, distribusi kelas, konsistensi pembagian dataset, serta pemeriksaan identitas dan duplikasi gambar.

Dalam pemeriksaan identitas gambar ditemukan sejumlah kecil pasangan gambar identik dan beberapa ID yang menggunakan mekanisme fallback. Oleh karena itu, potensi duplikasi atau kebocoran informasi berdasarkan identitas daun tetap menjadi salah satu keterbatasan yang perlu diperhatikan.

### Distribusi Kelas

Dataset memiliki 38 kelas yang mencakup 14 spesies tanaman.

Beberapa kelas dengan jumlah gambar terbanyak adalah:

| Kelas                              | Jumlah Gambar |
| ---------------------------------- | ------------: |
| Orange\_\_\_Haunglongbing          |         5.507 |
| Tomato\_\_\_Yellow_Leaf_Curl_Virus |         5.357 |
| Soybean\_\_\_healthy               |         5.090 |

Visualisasi distribusi kelas dapat dilihat pada:

`results/plots/class_distribution.png`

---

## ⚙️ Metodologi

Tahapan pengembangan proyek meliputi:

1. Pengumpulan dan eksplorasi dataset.
2. Validasi gambar dan struktur dataset.
3. Pemeriksaan identitas daun dan duplikasi gambar.
4. Pembagian dataset menjadi training, validation, dan testing.
5. Pra-pemrosesan gambar.
6. Pengembangan model Custom CNN.
7. Pengembangan model MobileNetV2.
8. Pelatihan dan pemilihan model terbaik.
9. Evaluasi performa model.
10. Implementasi model ke dalam aplikasi Streamlit.

### 1. Pra-pemrosesan Data

Pra-pemrosesan dilakukan untuk menyiapkan gambar sebelum digunakan dalam proses pelatihan.

Tahapan yang digunakan mencakup:

- Membaca gambar dari dataset.
- Mengubah ukuran gambar menjadi 224 × 224 piksel.
- Menyesuaikan representasi nilai piksel sesuai kebutuhan masing-masing model.
- Menyiapkan data training, validation, dan testing.
- Melakukan augmentasi data pada proses pelatihan untuk membantu model mempelajari variasi citra.

Augmentasi data digunakan untuk meningkatkan variasi data training dan membantu mengurangi risiko overfitting.

---

## 🧠 Model yang Digunakan

Dua model dikembangkan untuk dibandingkan berdasarkan performa klasifikasinya.

### 1. Custom CNN

Custom CNN merupakan model Convolutional Neural Network yang dibangun dari awal menggunakan TensorFlow dan Keras.

Arsitektur ini dirancang untuk mempelajari fitur visual gambar daun melalui beberapa lapisan konvolusi dan pooling.

Karakteristik model:

- Menggunakan beberapa lapisan Conv2D.
- Menggunakan filter bertingkat: 32, 64, 128, dan 256.
- Menggunakan pooling untuk mengurangi dimensi fitur.
- Menggunakan Dropout untuk membantu mengurangi overfitting.
- Menggunakan data augmentation.
- Menggunakan EarlyStopping untuk menghentikan pelatihan ketika performa validasi tidak membaik.
- Menggunakan ReduceLROnPlateau untuk menyesuaikan learning rate.

**Jumlah parameter:**

| Parameter            |  Jumlah |
| -------------------- | ------: |
| Total Parameters     | 465.414 |
| Trainable Parameters | 464.454 |

Pelatihan berlangsung selama 11 epoch dengan pemilihan checkpoint terbaik berdasarkan `val_loss`.

### 2. MobileNetV2

MobileNetV2 merupakan arsitektur CNN yang digunakan melalui pendekatan transfer learning.

Model ini memanfaatkan arsitektur yang telah dilatih sebelumnya untuk membantu proses ekstraksi fitur gambar, kemudian disesuaikan untuk tugas klasifikasi 38 kelas pada dataset PlantVillage.

Karakteristik model:

- Menggunakan arsitektur MobileNetV2.
- Menggunakan pendekatan transfer learning.
- Memiliki lapisan klasifikasi yang disesuaikan dengan 38 kelas.
- Menggunakan data augmentation.
- Menggunakan EarlyStopping.
- Menggunakan ReduceLROnPlateau.
- Menggunakan checkpoint berdasarkan performa validasi.

**Jumlah parameter:**

| Parameter            |    Jumlah |
| -------------------- | --------: |
| Total Parameters     | 2.595.686 |
| Trainable Parameters |   337.702 |

Pelatihan berlangsung selama 20 epoch dengan pemilihan checkpoint terbaik berdasarkan `val_loss`.

---

## 📈 Hasil dan Evaluasi Model

Kedua model dievaluasi menggunakan data testing yang sama, yaitu sebanyak 10.709 gambar dari 38 kelas.

Metrik evaluasi yang digunakan:

- Accuracy
- Precision
- Recall
- F1-Score

### Perbandingan Performa

| Metrik             | Custom CNN | MobileNetV2 |
| ------------------ | ---------: | ----------: |
| Accuracy           |     90,73% |      96,20% |
| Weighted Precision |     91,38% |      96,25% |
| Weighted Recall    |     90,73% |      96,20% |
| Weighted F1-Score  |     90,55% |      96,17% |
| Total Parameters   |    465.414 |   2.595.686 |

### Analisis Hasil

Berdasarkan hasil evaluasi, MobileNetV2 memperoleh performa lebih tinggi dibandingkan Custom CNN pada seluruh metrik yang digunakan.

Perbedaan akurasi kedua model adalah **5,47 poin persentase**, dengan MobileNetV2 memperoleh akurasi sebesar 96,20%, sedangkan Custom CNN memperoleh 90,73%.

Hasil tersebut menunjukkan bahwa MobileNetV2 memberikan performa klasifikasi yang lebih baik pada dataset pengujian proyek ini.

Meskipun demikian, MobileNetV2 memiliki jumlah parameter yang lebih besar dibandingkan Custom CNN. Hal ini menjadi salah satu aspek yang perlu dipertimbangkan ketika membandingkan kompleksitas model dan kebutuhan komputasi.

### Visualisasi Evaluasi

Hasil evaluasi model disimpan dalam direktori:

**`results/metrics/`**

Berisi:

- Distribusi kelas dataset.
- Laporan klasifikasi Custom CNN.
- Metrik pengujian Custom CNN.
- Riwayat pelatihan Custom CNN.
- Validasi gambar.
- Daftar gambar tidak valid.
- Laporan klasifikasi MobileNetV2.
- Metrik pengujian MobileNetV2.
- Riwayat pelatihan MobileNetV2.

**`results/plots/`**

Berisi:

- `class_distribution.png` — visualisasi distribusi kelas.
- `cnn_confusion_matrix.png` — confusion matrix Custom CNN.
- `mobilenetv2_confusion_matrix.png` — confusion matrix MobileNetV2.
- `sample_images.png` — contoh gambar dari dataset.

---

## 🖥️ Fitur Aplikasi

Aplikasi PlantVillage-AI dibangun menggunakan Streamlit dengan beberapa halaman utama.

### 1. Dashboard

Menampilkan informasi umum proyek, ringkasan dataset, dan model yang digunakan.

### 2. Disease Classification

Memungkinkan pengguna mengunggah gambar daun tanaman untuk mendapatkan hasil klasifikasi menggunakan model yang tersedia.

### 3. Model Comparison

Menampilkan perbandingan performa Custom CNN dan MobileNetV2 berdasarkan metrik evaluasi.

### 4. Model Evaluation

Menampilkan hasil evaluasi model untuk membantu memahami performa klasifikasi.

### 5. About Me

Menampilkan informasi mengenai pengembang dan proyek.

---

## 🗂️ Struktur Proyek

Berikut merupakan struktur direktori repository PlantVillage-AI di GitHub:

```text
PlantVillage-AI/
│
├── .streamlit/
│   └── config.toml
│
├── PlantVillage/
│   ├── leaf_grouping/
│   │   └── leaf-map.json
│   │
│   ├── splits/
│   │   ├── color_test.txt
│   │   ├── color_train.txt
│   │   ├── grayscale_test.txt
│   │   ├── grayscale_train.txt
│   │   ├── segmented_test.txt
│   │   └── segmented_train.txt
│   │
│   ├── .gitattributes
│   ├── README.md
│   └── plant_village.py
│
├── app/
│   └── app.py
│
├── models/
│   ├── custom_cnn_best.keras
│   └── mobilenetv2_best.keras
│
├── results/
│   ├── metrics/
│   │   ├── class_distribution.csv
│   │   ├── cnn_classification_report.csv
│   │   ├── cnn_test_metrics.csv
│   │   ├── cnn_training_history.csv
│   │   ├── image_validation.csv
│   │   ├── invalid_images.csv
│   │   ├── mobilenetv2_classification_report.csv
│   │   ├── mobilenetv2_test_metrics.csv
│   │   └── mobilenetv2_training_history.csv
│   │
│   └── plots/
│       ├── class_distribution.png
│       ├── cnn_confusion_matrix.png
│       ├── mobilenetv2_confusion_matrix.png
│       └── sample_images.png
│
├── src/
│   ├── checks/
│   │   ├── __init__.py
│   │   ├── check_fallback_pairs.py
│   │   ├── check_image_duplicates.py
│   │   ├── inspect_dataset.py
│   │   ├── inspect_leaf_map.py
│   │   ├── inspect_leaf_matching.py
│   │   ├── inspect_splits.py
│   │   └── validate_images.py
│   │
│   ├── cnn/
│   │   ├── __init__.py
│   │   └── train_cnn.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── augmentation.py
│   │   └── preprocessing.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluate.py
│   │
│   ├── mobilenet/
│   │   ├── __init__.py
│   │   └── train_mobilenet.py
│   │
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_augmentation.py
│   │   ├── test_data_split.py
│   │   └── test_preprocessing.py
│   │
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── visualize_samples.py
│   │
│   └── __init__.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Penjelasan Direktori

| Direktori/File                  | Keterangan                                                               |
| ------------------------------- | ------------------------------------------------------------------------ |
| `.streamlit/`                   | Konfigurasi aplikasi Streamlit.                                          |
| `PlantVillage/leaf_grouping/`   | Menyimpan metadata pengelompokan identitas daun.                         |
| `PlantVillage/splits/`          | Menyimpan file pembagian dataset berdasarkan jenis citra.                |
| `PlantVillage/plant_village.py` | File terkait pengelolaan dataset PlantVillage.                           |
| `app/`                          | Berisi aplikasi web Streamlit.                                           |
| `models/`                       | Menyimpan model Custom CNN dan MobileNetV2 yang telah dilatih.           |
| `results/metrics/`              | Menyimpan hasil evaluasi, laporan klasifikasi, dan riwayat pelatihan.    |
| `results/plots/`                | Menyimpan visualisasi dataset dan hasil evaluasi.                        |
| `src/checks/`                   | Berisi script pemeriksaan dataset, identitas daun, dan duplikasi gambar. |
| `src/cnn/`                      | Berisi script pelatihan Custom CNN.                                      |
| `src/data/`                     | Berisi modul pra-pemrosesan dan augmentasi data.                         |
| `src/evaluation/`               | Berisi script evaluasi model.                                            |
| `src/mobilenet/`                | Berisi script pelatihan MobileNetV2.                                     |
| `src/tests/`                    | Berisi script pengujian preprocessing, augmentasi, dan pembagian data.   |
| `src/visualization/`            | Berisi script visualisasi contoh gambar.                                 |
| `requirements.txt`              | Daftar dependensi Python yang diperlukan.                                |
| `.gitignore`                    | Mengatur file dan direktori yang tidak disertakan dalam Git.             |

**Catatan dataset:** Folder gambar mentah `PlantVillage/raw/` dan arsip dataset tidak disertakan dalam repository GitHub karena ukuran dataset yang besar. File metadata pembagian dataset dan informasi pengelompokan daun tetap disertakan. Aplikasi menggunakan file `color_train.txt` untuk memperoleh daftar nama kelas tanpa harus membaca folder gambar mentah.

---

## 💻 Teknologi yang Digunakan

| Teknologi    | Kegunaan                                   |
| ------------ | ------------------------------------------ |
| Python       | Bahasa pemrograman utama                   |
| TensorFlow   | Framework Deep Learning                    |
| Keras        | Pengembangan dan pelatihan model           |
| NumPy        | Pengolahan data numerik                    |
| Pandas       | Pengolahan data                            |
| Matplotlib   | Visualisasi data                           |
| Seaborn      | Visualisasi statistik                      |
| Scikit-learn | Evaluasi model dan metrik klasifikasi      |
| Pillow       | Pemrosesan gambar                          |
| Streamlit    | Pengembangan aplikasi web                  |
| Git & GitHub | Version control dan penyimpanan repository |

---

## 🚀 Instalasi dan Menjalankan Proyek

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

Aktifkan virtual environment pada Windows:

```bash
.venv\Scripts\activate
```

### 3. Instalasi Dependencies

```bash
pip install -r requirements.txt
```

### 4. Menjalankan Aplikasi

Jalankan perintah berikut dari direktori utama proyek:

```bash
streamlit run app/app.py
```

Aplikasi kemudian dapat diakses melalui alamat lokal yang ditampilkan oleh Streamlit.

**Catatan:** Untuk menjalankan pelatihan ulang model, diperlukan dataset PlantVillage yang disimpan secara lokal sesuai struktur direktori yang digunakan oleh source code. File gambar mentah tidak disertakan dalam repository GitHub.

---

## 📦 Model Terlatih

Model terbaik yang telah disimpan:

| Model       | File                            |
| ----------- | ------------------------------- |
| Custom CNN  | `models/custom_cnn_best.keras`  |
| MobileNetV2 | `models/mobilenetv2_best.keras` |

Kedua model digunakan oleh aplikasi untuk melakukan klasifikasi gambar.

---

## ⚠️ Batasan Proyek

Beberapa batasan yang perlu diperhatikan:

1. Model dilatih dan dievaluasi menggunakan dataset PlantVillage, sehingga hasil pada gambar dari lingkungan nyata dapat berbeda.
2. Kondisi pencahayaan, latar belakang, kualitas gambar, dan sudut pengambilan gambar dapat memengaruhi hasil prediksi.
3. Hasil klasifikasi merupakan prediksi model, bukan diagnosis profesional terhadap kondisi tanaman.
4. Potensi duplikasi gambar atau kemiripan identitas daun dalam dataset perlu menjadi pertimbangan ketika menginterpretasikan hasil evaluasi.
5. Aplikasi hanya mengklasifikasikan gambar ke dalam 38 kelas yang dipelajari selama pelatihan. Gambar di luar kelas tersebut belum tentu dapat dikenali dengan benar.

---

## 🔮 Pengembangan Selanjutnya

Beberapa pengembangan yang dapat dilakukan:

- Menguji model menggunakan gambar daun dari lingkungan nyata.
- Meningkatkan generalisasi model terhadap variasi pencahayaan dan latar belakang.
- Melakukan evaluasi lebih lanjut terhadap potensi data leakage.
- Mengoptimalkan ukuran model dan waktu inferensi.
- Menambahkan informasi penanganan atau pencegahan penyakit berdasarkan kelas prediksi.

---

## 👨‍💻 Pengembang

Proyek ini dikembangkan sebagai bagian dari tugas akhir mata kuliah **Pembelajaran Mesin**.

**GitHub Repository:** [V1ole23/PlantVillage-AI](https://github.com/V1ole23/PlantVillage-AI)

**Live Application:** [plantvillage-ai.streamlit.app](https://plantvillage-ai.streamlit.app/)

---

## 📚 Referensi

1. Hughes, D. P., & Salathé, M. (2015). _An open access repository of images on plant health to enable the development of mobile disease diagnostics_. arXiv preprint arXiv:1511.08060.
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). _MobileNetV2: Inverted Residuals and Linear Bottlenecks_. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
3. TensorFlow Documentation: https://www.tensorflow.org/
4. Streamlit Documentation: https://docs.streamlit.io/
5. Scikit-learn Documentation: https://scikit-learn.org/stable/

---

<p align="center">
  <strong>PlantVillage-AI</strong><br>
  Machine Learning Final Project
</p>
