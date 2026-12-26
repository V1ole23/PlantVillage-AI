from pathlib import Path
import inspect

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.models import load_model


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="Plant Leaf Disease Classification Using Deep Learning",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="auto"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULT_DIR / "metrics"
PLOTS_DIR = RESULT_DIR / "plots"
IMAGE_DIR = PROJECT_ROOT / "PlantVillage" / "raw" / "color"

MODEL_PATHS = {
    "Custom CNN": MODEL_DIR / "custom_cnn_best.keras",
    "MobileNetV2": MODEL_DIR / "mobilenetv2_best.keras"
}
PREFIX = {"Custom CNN": "cnn", "MobileNetV2": "mobilenetv2"}
METRIC_PATHS = {m: METRICS_DIR / f"{p}_test_metrics.csv" for m, p in PREFIX.items()}
REPORT_PATHS = {m: METRICS_DIR / f"{p}_classification_report.csv" for m, p in PREFIX.items()}
CONFUSION_PATHS = {m: PLOTS_DIR / f"{p}_confusion_matrix.png" for m, p in PREFIX.items()}
HISTORY_PATHS = {m: METRICS_DIR / f"{p}_training_history.csv" for m, p in PREFIX.items()}

TOTAL_IMAGES = 54305
TRAIN_IMAGES = 39236
VALIDATION_IMAGES = 4360
TEST_IMAGES = 10709
TOTAL_CLASSES = 38


st.markdown("""
<style>
:root {
    --indigo: #3A405A;
    --blue: #AEC5EB;
    --petal: #F9DEC9;
    --blush: #E9AFA3;
    --brown: #685044;
}

@import url('https://fonts.googleapis.com/css2?family=Chela+One&display=swap');

h1, h2, h3 {
    font-family: 'Chela One', cursive !important;
}

/* Halaman utama */
.stApp { background: var(--petal); color: var(--indigo); }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1100px; padding-top: 3rem; }
h1, h2, h3, h4 { color: var(--indigo) !important; }
h1 { font-size: 2.1rem !important; }
h3 { font-size: 1.3rem !important; margin-top: 1rem; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--indigo); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] h2 { color: var(--petal) !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    width: 100%; padding: 10px 12px; border-radius: 8px;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: var(--blue); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: var(--indigo) !important; font-weight: 600; }
[data-testid="stSidebar"] hr { border-color: var(--blue); opacity: .35; }

/* Kartu */
[data-testid="stMetric"], .card {
    background: #fff8f2;
    border: 1px solid var(--blush);
    border-radius: 12px;
    padding: 18px 20px;
}
[data-testid="stMetric"] * { color: var(--indigo); }
.card { height: 100%; margin-bottom: 8px; }
.card h4 { margin: 0 0 6px; padding: 0; }
.card p { margin: 0; color: var(--brown); line-height: 1.6; }

/* Label teknologi */
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chips span {
    background: var(--blue); color: var(--indigo);
    border-radius: 999px; padding: 6px 16px; font-weight: 600;
}

/* Tombol */
.stButton > button {
    background: var(--indigo); color: var(--petal);
    border: none; border-radius: 8px; padding: .6rem 1.2rem;
}
.stButton > button p { color: var(--petal); }
.stButton > button:hover { background: var(--brown); color: var(--petal); }

.footer {
    text-align: center; color: var(--brown); font-size: 12px;
    border-top: 1px solid var(--blush); margin-top: 2.5rem; padding-top: 1rem;
}

/* Sembunyikan ikon tautan di judul */
[data-testid="stHeaderActionElements"], h1 a, h2 a, h3 a, h4 a { display: none !important; }

/* Dropdown hanya untuk memilih, tidak bisa diketik */
[data-testid="stSelectbox"] input { caret-color: transparent; cursor: pointer; }
[data-testid="stSelectbox"] div { cursor: pointer; }

/* Tabel */
[data-testid="stDataFrame"] {
    border: 1px solid var(--indigo); border-radius: 10px; overflow: hidden;
}

.stApp, .stApp * {
    font-weight: 400 !important;
    font-synthesis: none;
}
</style>
""", unsafe_allow_html=True)


def card(title, text):
    st.markdown(
        f'<div class="card"><h4>{title}</h4><p>{text}</p></div>',
        unsafe_allow_html=True
    )


def show_table(df, formats=None):
    style = df.style.set_properties(
        **{"background-color": "#FFFFFF", "color": "#3A405A"}
    )
    if formats:
        style = style.format(formats)
    st.dataframe(style, use_container_width=True, hide_index=True)


def dropdown(label, options):
    extra = {}
    # Streamlit versi baru: matikan fitur ketik untuk mencari
    if "filter_mode" in inspect.signature(st.selectbox).parameters:
        extra["filter_mode"] = None
    return st.selectbox(label, options, **extra)


def model_cards():
    col1, col2 = st.columns(2)
    with col1:
        card("Custom CNN", "Model Convolutional Neural Network yang dibangun "
             "dari awal untuk mempelajari fitur visual gambar daun.")
    with col2:
        card("MobileNetV2", "Model Transfer Learning yang menggunakan "
             "MobileNetV2 pretrained sebagai feature extractor.")


# ============================================================
# 3. FUNGSI DATA, METRIK, DAN PREDIKSI
# ============================================================

@st.cache_data
def get_class_names():
    if not IMAGE_DIR.exists():
        return []
    return sorted(f.name for f in IMAGE_DIR.iterdir() if f.is_dir())


@st.cache_data
def read_csv_file(path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_resource
def get_model(model_path):
    if not Path(model_path).exists():
        return None
    return load_model(model_path, compile=False)


def get_model_metrics(model_name):
    df = read_csv_file(METRIC_PATHS[model_name])
    columns = {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted"
    }
    if df is None or df.empty or not set(columns.values()) <= set(df.columns):
        return None
    return {key: float(df.iloc[0][col]) for key, col in columns.items()}


def get_comparison_dataframe():
    records = []
    for model_name in MODEL_PATHS:
        m = get_model_metrics(model_name)
        if m is not None:
            records.append({
                "Model": model_name,
                "Accuracy": m["accuracy"] * 100,
                "Precision": m["precision"] * 100,
                "Recall": m["recall"] * 100,
                "F1-Score": m["f1"] * 100
            })
    return pd.DataFrame(records)


def predict_image(model, image, class_names):
    image = image.convert("RGB").resize((224, 224))
    array = np.array(image).astype("float32") / 255.0
    predictions = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
    best = int(np.argmax(predictions))
    top = [
        {"Class": class_names[i], "Confidence": float(predictions[i]) * 100}
        for i in np.argsort(predictions)[::-1][:5]
    ]
    return class_names[best], float(predictions[best]), top


with st.sidebar:

    st.markdown("## 🌿 Plant Leaf Disease Classification Using Deep Learning")
    st.markdown("Klasifikasi penyakit daun tanaman")
    st.divider()

    page = st.radio(
        "Navigasi",
        [
            "Dashboard",
            "Disease Classification",
            "Model Comparison",
            "Model Evaluation",
            "About Me"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown(
        "**Developed by**  \nMuhammad Qhoirul  \n"
        "202510370110245  \nMachine Learning - UAP"
    )


# ============================================================
# 7. HALAMAN DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🌿 Plant Leaf Disease Classification Using Deep Learning")
    st.write(
        "Klasifikasi penyakit daun tanaman dengan Deep Learning, "
        "membandingkan Custom CNN dan MobileNetV2."
    )

    st.subheader("Dataset Overview")

    stats = [
        ("Total Images", TOTAL_IMAGES),
        ("Total Classes", TOTAL_CLASSES),
        ("Training Images", TRAIN_IMAGES),
        ("Testing Images", TEST_IMAGES)
    ]

    for column, (label, value) in zip(st.columns(4), stats):
        column.metric(label, f"{value:,}")

    st.subheader("Model Performance")

    comparison_df = get_comparison_dataframe()

    if comparison_df.empty:

        st.warning("File hasil evaluasi model belum ditemukan.")

    else:

        for _, row in comparison_df.iterrows():
            st.markdown(f"**{row['Model']}**")
            names = ["Accuracy", "Precision", "Recall", "F1-Score"]
            for column, name in zip(st.columns(4), names):
                column.metric(name, f"{row[name]:.2f}%")

    st.subheader("Project Overview")
    model_cards()
    st.write("")
    st.info(
        "Buka menu Disease Classification untuk mencoba "
        "klasifikasi gambar daun."
    )


# ============================================================
# 8. HALAMAN DISEASE CLASSIFICATION
# ============================================================

elif page == "Disease Classification":

    st.title("🔬 Disease Classification")

    class_names = get_class_names()
    input_col, result_col = st.columns(2, gap="large")

    with input_col:

        st.subheader("Gambar Daun")

        selected_model = dropdown("Pilih Model", list(MODEL_PATHS))

        uploaded_file = st.file_uploader(
            "Upload Image",
            type=["jpg", "jpeg", "png"]
        )

        classify = False

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(image, caption="Input Image", use_container_width=True)
            st.caption(
                f"Input 224 × 224 piksel, {len(class_names)} kelas"
            )

            classify = st.button(
                "Classify Image",
                use_container_width=True
            )

    with result_col:

        st.subheader("Hasil Prediksi")

        if not classify:

            st.info("Unggah gambar daun, lalu klik Classify Image.")

        elif not class_names:

            st.error("Folder dataset atau daftar kelas tidak ditemukan.")

        else:

            with st.spinner("Loading model and classifying image..."):
                model = get_model(str(MODEL_PATHS[selected_model]))

            if model is None:

                st.error(f"Model {selected_model} tidak ditemukan.")

            else:

                predicted_class, confidence, top_predictions = (
                    predict_image(model, image, class_names)
                )

                card("Predicted Class", predicted_class)
                st.metric("Confidence", f"{confidence * 100:.2f}%")
                st.progress(min(max(confidence, 0.0), 1.0))

                st.markdown("**Top 5 Predictions**")

                top_df = pd.DataFrame(top_predictions)

                show_table(top_df, {"Confidence": "{:.2f}%"})


# ============================================================
# 9. HALAMAN MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.title("📊 Model Comparison")
    st.write("Perbandingan performa kedua model pada data testing.")

    comparison_df = get_comparison_dataframe()

    if comparison_df.empty:

        st.warning("Data evaluasi belum tersedia. Periksa file CSV di results/metrics.")

    else:

        st.subheader("Performance Metrics")
        chart_df = comparison_df.set_index("Model")
        show_table(comparison_df, {name: "{:.2f}%" for name in chart_df.columns})

        st.subheader("Performance Visualization")

        fig, ax = plt.subplots(figsize=(10, 4))
        chart_df.T.plot.bar(
            ax=ax, rot=0, width=0.7,
            color=["#3A405A", "#E9AFA3"]
        )
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 110)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.1f", fontsize=8)
        ax.legend(ncol=2, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        st.subheader("Training History")

        selected = dropdown("Select Model History", list(MODEL_PATHS))
        history_df = read_csv_file(HISTORY_PATHS[selected])
        needed = {"accuracy", "val_accuracy", "loss", "val_loss"}

        if history_df is None:
            st.warning("File training history tidak ditemukan.")
        elif not needed <= set(history_df.columns):
            st.warning("Kolom training history tidak sesuai.")
        else:
            epochs = np.arange(1, len(history_df) + 1)
            for column, key, title in zip(
                st.columns(2), ["accuracy", "loss"], ["Accuracy", "Loss"]
            ):
                with column:
                    fig, ax = plt.subplots(figsize=(7, 4))
                    ax.plot(epochs, history_df[key], label="Training")
                    ax.plot(epochs, history_df[f"val_{key}"], label="Validation")
                    ax.set_xlabel("Epoch")
                    ax.set_title(title)
                    ax.legend()
                    ax.grid(alpha=0.3)
                    st.pyplot(fig)
                    plt.close(fig)

        if len(comparison_df) >= 2:
            st.subheader("Comparison Summary")
            for column, name in zip(st.columns(2), ["Accuracy", "F1-Score"]):
                best = comparison_df.loc[comparison_df[name].idxmax()]
                column.success(
                    f"{name} tertinggi: **{best['Model']}** ({best[name]:.2f}%)"
                )


elif page == "Model Evaluation":

    st.title("📈 Model Evaluation")
    st.write("Metrik, confusion matrix, dan classification report.")

    selected_model = dropdown("Pilih Model untuk Evaluasi", list(MODEL_PATHS))
    metrics = get_model_metrics(selected_model)

    if metrics is not None:
        for column, (key, label) in zip(st.columns(4), [
            ("accuracy", "Accuracy"), ("precision", "Precision"),
            ("recall", "Recall"), ("f1", "F1-Score")
        ]):
            column.metric(label, f"{metrics[key] * 100:.2f}%")

    matrix_tab, report_tab = st.tabs(["Confusion Matrix", "Classification Report"])

    with matrix_tab:
        path = CONFUSION_PATHS[selected_model]
        if path.exists():
            st.image(str(path), use_container_width=True)
        else:
            st.warning("Confusion matrix tidak ditemukan.")

    with report_tab:
        report_df = read_csv_file(REPORT_PATHS[selected_model])
        if report_df is None:
            st.warning("Classification report tidak ditemukan.")
        else:
            if report_df.columns[0].startswith("Unnamed"):
                report_df = report_df.rename(columns={report_df.columns[0]: "Class"})
            show_table(report_df, {c: "{:.4f}" for c in report_df.select_dtypes("number").columns})


elif page == "About Me":

    st.title("👨‍💻 About Me")

    col1, col2 = st.columns([1, 2], gap="large")

    with col1:
        card("Muhammad Qhoirul", "Informatics Student")

    with col2:
        show_table(pd.DataFrame({
            "Information": ["Name", "Student ID", "Course", "Project", "Project Name"],
            "Details": ["Muhammad Qhoirul", "202510370110245",
                        "Machine Learning", "UAP", "Plant Leaf Disease Classification Using Deep Learning"]
        }))

    st.subheader("About This Project")
    st.write(
        "Plant Leaf Disease Classification Using Deep Learning dikembangkan sebagai proyek Ujian Akhir Praktikum "
        "(UAP) Machine Learning. Aplikasi ini memakai dataset PlantVillage "
        "(54.305 gambar, 38 kelas) untuk memprediksi kelas tanaman dari "
        "pola visual daun."
    )

    st.subheader("Machine Learning Models")
    model_cards()

    st.subheader("Technology Stack")
    technologies = [
        "Python", "TensorFlow / Keras", "Streamlit", "NumPy",
        "Pandas", "Matplotlib", "Pillow", "Scikit-learn"
    ]
    st.markdown(
        '<div class="chips">'
        + "".join(f"<span>{name}</span>" for name in technologies)
        + "</div>",
        unsafe_allow_html=True
    )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown(
    '<div class="footer">Plant Leaf Disease Classification Using Deep Learning @2026 · Developed by Muhammad Qhoirul<br>'
'Machine Learning - UAP</div>',
    unsafe_allow_html=True
)