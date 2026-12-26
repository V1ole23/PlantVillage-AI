
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image


# 1. KONFIGURASI APLIKASI

st.set_page_config(
    page_title="PlantVillage AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"
METRIC_DIR = RESULT_DIR / "metrics"
PLOT_DIR = RESULT_DIR / "plots"

CLASS_FILE = PROJECT_ROOT / "PlantVillage" / "splits" / "color_train.txt"

MODEL_PATHS = {
    "Custom CNN": MODEL_DIR / "custom_cnn_best.keras",
    "MobileNetV2": MODEL_DIR / "mobilenetv2_best.keras",
}


# 2. CSS

st.markdown(
    """
    <style>
        .main {
            background-color: #f7faf7;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        h1, h2, h3 {
            color: #245c3a;
        }

        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #e2ebe3;
            padding: 16px;
            border-radius: 12px;
        }

        .app-description {
            color: #52665a;
            font-size: 16px;
        }

        .success-box {
            padding: 16px;
            background-color: #eaf6ed;
            border-radius: 10px;
            border-left: 5px solid #398653;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# 3. DATA DAN MODEL

@st.cache_data
def get_class_names():
    """
    Membaca nama kelas dari file split training.

    Tidak membutuhkan folder PlantVillage/raw/color.
    Nama kelas diurutkan secara alfabetis agar konsisten
    dengan pemetaan kelas yang dibuat saat training.
    """

    if not CLASS_FILE.exists():
        return []

    class_names = set()

    try:
        with open(CLASS_FILE, "r", encoding="utf-8") as file:
            for line in file:
                relative_path = line.strip()

                if not relative_path:
                    continue

                class_name = Path(relative_path).parent.name

                if class_name:
                    class_names.add(class_name)

        return sorted(class_names)

    except Exception as error:
        st.error(f"Gagal membaca daftar kelas: {error}")
        return []


@st.cache_resource
def load_model(model_name):
    """
    Memuat model TensorFlow/Keras dan menyimpannya dalam cache.
    """

    model_path = MODEL_PATHS.get(model_name)

    if model_path is None:
        raise ValueError("Nama model tidak dikenal.")

    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path}"
        )

    return tf.keras.models.load_model(model_path)


def predict_image(model, image, class_names):
    """
    Melakukan preprocessing dan prediksi gambar.
    """

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    if len(predictions) != len(class_names):
        raise ValueError(
            "Jumlah output model tidak sama dengan jumlah kelas. "
            "Periksa urutan dan daftar kelas."
        )

    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index])

    top_indices = np.argsort(predictions)[::-1][:5]

    top_predictions = [
        {
            "Kelas": class_names[index],
            "Confidence": float(predictions[index])
        }
        for index in top_indices
    ]

    return predicted_class, confidence, top_predictions


# 4. FUNGSI TAMPILAN

def show_header():
    st.title("🌿 PlantVillage AI")
    st.markdown(
        """
        <p class="app-description">
            Sistem klasifikasi penyakit tanaman menggunakan
            Deep Learning dengan dataset PlantVillage.
        </p>
        """,
        unsafe_allow_html=True
    )


def show_metric_card(label, value, help_text=None):
    st.metric(
        label=label,
        value=value,
        help=help_text
    )


# 5. SIDEBAR DAN NAVIGASI

with st.sidebar:
    st.title("🌿 PlantVillage AI")
    st.caption("Plant Disease Classification System")

    st.divider()

    selected_page = st.radio(
        "Navigasi",
        [
            "Dashboard",
            "Disease Classification",
            "Model Comparison",
            "Model Evaluation",
            "About Me"
        ]
    )

    st.divider()

    st.caption("UAP Pembelajaran Mesin")
    st.caption("PlantVillage Dataset")


# 6. DASHBOARD

if selected_page == "Dashboard":

    show_header()

    st.subheader("Dashboard")

    st.write(
        """
        Aplikasi ini digunakan untuk mengklasifikasikan penyakit
        tanaman berdasarkan gambar daun menggunakan dua model
        Deep Learning, yaitu Custom CNN dan MobileNetV2.
        """
    )

    st.markdown("### Informasi Dataset")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric_card("Total Gambar", "54.305")

    with col2:
        show_metric_card("Jumlah Kelas", "38")

    with col3:
        show_metric_card("Jenis Tanaman", "14")

    with col4:
        show_metric_card("Ukuran Gambar", "256 × 256")

    st.divider()

    st.markdown("### Model yang Digunakan")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Custom CNN")
        st.write(
            """
            Model Convolutional Neural Network yang dibangun
            secara khusus untuk melakukan klasifikasi penyakit
            tanaman.
            """
        )
        st.metric("Test Accuracy", "90,73%")

    with col2:
        st.markdown("#### MobileNetV2")
        st.write(
            """
            Model berbasis arsitektur MobileNetV2 yang digunakan
            sebagai model pembanding.
            """
        )
        st.metric("Test Accuracy", "96,20%")

    st.divider()

    st.markdown("### Fitur Aplikasi")

    st.markdown(
        """
        - **Disease Classification:** memprediksi kelas penyakit
          berdasarkan gambar daun.
        - **Model Comparison:** membandingkan performa Custom CNN
          dan MobileNetV2.
        - **Model Evaluation:** menampilkan hasil evaluasi model.
        - **About Me:** informasi mengenai proyek.
        """
    )


# 7. DISEASE CLASSIFICATION

elif selected_page == "Disease Classification":

    show_header()

    st.subheader("Disease Classification")

    st.write(
        """
        Unggah gambar daun tanaman untuk mendapatkan prediksi
        kelas penyakit menggunakan model Deep Learning.
        """
    )

    class_names = get_class_names()

    st.caption(
        f"Input 224 × 224 piksel, {len(class_names)} kelas"
    )

    uploaded_file = st.file_uploader(
        "Upload gambar daun",
        type=["jpg", "jpeg", "png"],
        help="Format gambar yang didukung: JPG, JPEG, dan PNG."
    )

    model_choice = st.selectbox(
        "Pilih Model",
        ["Custom CNN", "MobileNetV2"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### Gambar yang Diunggah")
            st.image(
                image,
                caption="Gambar input",
                use_container_width=True
            )

        with col2:
            st.markdown("### Informasi Gambar")
            st.write(f"Nama file: {uploaded_file.name}")
            st.write(f"Format: {image.format}")
            st.write(f"Ukuran: {image.size[0]} × {image.size[1]} piksel")

        st.divider()

        if st.button(
            "Classify Image",
            type="primary",
            use_container_width=True
        ):

            if not class_names:
                st.error(
                    "Daftar kelas tidak ditemukan. "
                    "Pastikan file PlantVillage/splits/color_train.txt "
                    "tersedia di repository."
                )

            else:
                try:
                    with st.spinner("Model sedang melakukan prediksi..."):

                        model = load_model(model_choice)

                        predicted_class, confidence, top_predictions = (
                            predict_image(
                                model,
                                image,
                                class_names
                            )
                        )

                    st.success("Prediksi berhasil dilakukan!")

                    st.markdown("### Hasil Prediksi")

                    st.markdown(
                        f"""
                        <div class="success-box">
                            <h3>{predicted_class}</h3>
                            <p>
                                Confidence:
                                <b>{confidence * 100:.2f}%</b>
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown("### Top 5 Prediksi")

                    prediction_df = pd.DataFrame(top_predictions)
                    prediction_df["Confidence"] = (
                        prediction_df["Confidence"] * 100
                    )

                    prediction_df["Confidence"] = (
                        prediction_df["Confidence"].map(
                            lambda value: f"{value:.2f}%"
                        )
                    )

                    st.dataframe(
                        prediction_df,
                        use_container_width=True,
                        hide_index=True
                    )

                except Exception as error:
                    st.error(f"Terjadi kesalahan saat prediksi: {error}")


# 8. MODEL COMPARISON

elif selected_page == "Model Comparison":

    show_header()

    st.subheader("Model Comparison")

    st.write(
        """
        Perbandingan performa dua model berdasarkan hasil
        pengujian pada data test.
        """
    )

    comparison_data = pd.DataFrame(
        {
            "Model": [
                "Custom CNN",
                "MobileNetV2"
            ],
            "Accuracy": [
                90.73,
                96.20
            ],
            "Precision": [
                91.38,
                96.25
            ],
            "Recall": [
                90.73,
                96.20
            ],
            "F1-Score": [
                90.55,
                96.17
            ]
        }
    )

    st.markdown("### Tabel Perbandingan")

    st.dataframe(
        comparison_data.style.format(
            {
                "Accuracy": "{:.2f}%",
                "Precision": "{:.2f}%",
                "Recall": "{:.2f}%",
                "F1-Score": "{:.2f}%"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Visualisasi Perbandingan")

    metric_choice = st.selectbox(
        "Pilih metrik",
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        comparison_data["Model"],
        comparison_data[metric_choice]
    )

    ax.set_title(f"Perbandingan {metric_choice}")
    ax.set_ylabel("Nilai (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for index, value in enumerate(comparison_data[metric_choice]):
        ax.text(
            index,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.markdown("### Kesimpulan")

    st.write(
        """
        Berdasarkan hasil evaluasi, MobileNetV2 memperoleh
        accuracy sebesar 96,20%, sedangkan Custom CNN memperoleh
        accuracy sebesar 90,73%.

        Pada pengujian ini, MobileNetV2 memiliki nilai accuracy,
        precision, recall, dan F1-score yang lebih tinggi
        dibandingkan Custom CNN.
        """
    )


# 9. MODEL EVALUATION

elif selected_page == "Model Evaluation":

    show_header()

    st.subheader("Model Evaluation")

    st.write(
        """
        Halaman ini menampilkan hasil evaluasi model berdasarkan
        metrik klasifikasi dan file hasil evaluasi yang tersedia.
        """
    )

    evaluation_data = pd.DataFrame(
        {
            "Metrik": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score"
            ],
            "Custom CNN": [
                90.73,
                91.38,
                90.73,
                90.55
            ],
            "MobileNetV2": [
                96.20,
                96.25,
                96.20,
                96.17
            ]
        }
    )

    st.markdown("### Ringkasan Hasil Evaluasi")

    st.dataframe(
        evaluation_data.style.format(
            {
                "Custom CNN": "{:.2f}%",
                "MobileNetV2": "{:.2f}%"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("### Classification Report")

    report_files = (
        list(METRIC_DIR.glob("*classification_report*.csv"))
        if METRIC_DIR.exists()
        else []
    )

    if report_files:

        report_options = {
            file.stem: file for file in report_files
        }

        selected_report = st.selectbox(
            "Pilih file classification report",
            list(report_options.keys())
        )

        try:
            report_df = pd.read_csv(
                report_options[selected_report]
            )

            st.dataframe(
                report_df,
                use_container_width=True
            )

        except Exception as error:
            st.error(
                f"Gagal membaca classification report: {error}"
            )

    else:
        st.info(
            "File classification report belum ditemukan "
            "di folder results/metrics."
        )

    st.divider()

    st.markdown("### Confusion Matrix")

    confusion_files = (
        list(PLOT_DIR.glob("*confusion*"))
        if PLOT_DIR.exists()
        else []
    )

    image_files = [
        file for file in confusion_files
        if file.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ]

    if image_files:

        for image_file in image_files:
            st.markdown(f"#### {image_file.stem}")
            st.image(
                str(image_file),
                use_container_width=True
            )

    else:
        st.info(
            "Gambar confusion matrix belum ditemukan "
            "di folder results/plots."
        )


# 10. ABOUT ME

elif selected_page == "About Me":

    show_header()

    st.subheader("About This Project")

    st.write(
        """
        **PlantVillage AI** merupakan proyek klasifikasi penyakit
        tanaman menggunakan pendekatan Deep Learning.

        Proyek ini menggunakan dataset PlantVillage dan
        membandingkan dua arsitektur model, yaitu Custom CNN
        dan MobileNetV2.
        """
    )

    st.markdown("### Tujuan Proyek")

    st.write(
        """
        1. Mengembangkan model untuk klasifikasi penyakit tanaman.
        2. Menerapkan arsitektur Custom CNN.
        3. Menerapkan arsitektur MobileNetV2.
        4. Mengevaluasi dan membandingkan performa kedua model.
        5. Mengimplementasikan model ke dalam aplikasi berbasis web.
        """
    )

    st.divider()

    st.markdown("### Teknologi yang Digunakan")

    st.markdown(
        """
        - Python
        - TensorFlow / Keras
        - Streamlit
        - NumPy
        - Pandas
        - Matplotlib
        - Pillow
        """
    )

    st.divider()

    st.markdown("### Dataset")

    st.write(
        """
        Dataset yang digunakan adalah PlantVillage dengan
        54.305 gambar, 38 kelas, dan 14 jenis tanaman.
        """
    )

    st.divider()

    st.markdown("### Model")

    st.write(
        """
        - Custom CNN
        - MobileNetV2
        """ 
    )

    st.caption(
        "Aplikasi ini dikembangkan sebagai bagian dari "
        "proyek akhir mata kuliah Pembelajaran Mesin."
    )


# 11. FOOTER

st.divider()

st.caption(
    "PlantVillage AI | Plant Disease Classification "
    "using Deep Learning"
)