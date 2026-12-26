import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data.preprocessing import (
    TEST_FILE,
    load_split,
    get_class_names,
    create_dataset
)


# ==========================================
# KONFIGURASI
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_best.keras"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# MEMUAT DATA TESTING
# ==========================================

def prepare_test_data():

    test_paths, test_labels = load_split(TEST_FILE)
    class_names = get_class_names()

    test_dataset = create_dataset(
        test_paths,
        test_labels,
        class_names,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=False
    )

    print("\n===== INFORMASI DATA TESTING =====")
    print("Jumlah data :", len(test_paths))
    print("Jumlah kelas:", len(class_names))

    return test_dataset, test_labels, class_names


# ==========================================
# EVALUASI MODEL
# ==========================================

def evaluate_model():

    print("\n===== MEMUAT MODEL =====")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model berhasil dimuat:", model.name)

    test_dataset, true_labels, class_names = prepare_test_data()

    print("\n===== PREDIKSI DATA TESTING =====")

    predictions = model.predict(test_dataset, verbose=1)

    predicted_labels = np.argmax(predictions, axis=1)

    # Mengubah label asli dari string menjadi indeks numerik
    class_to_index = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }

    true_labels = np.array([
        class_to_index[label]
        for label in true_labels
    ])

    # ======================================
    # METRIK EVALUASI
    # ======================================

    accuracy = accuracy_score(true_labels, predicted_labels)

    precision = precision_score(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )

    print("\n===== HASIL EVALUASI MOBILENETV2 =====")
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")

    # ======================================
    # CLASSIFICATION REPORT
    # ======================================

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = METRICS_DIR / "mobilenetv2_classification_report.csv"
    report_df.to_csv(report_path)

    print("\nClassification report disimpan:", report_path)

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(24, 20))

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("Confusion Matrix - MobileNetV2")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()

    confusion_path = PLOTS_DIR / "mobilenetv2_confusion_matrix.png"
    plt.savefig(confusion_path, dpi=300)
    plt.close()

    print("Confusion matrix disimpan:", confusion_path)

    # ======================================
    # MENYIMPAN METRIK UTAMA
    # ======================================

    metrics = pd.DataFrame([{
    "model": "MobileNetV2",
    "accuracy": accuracy,
    "precision_weighted": precision,
    "recall_weighted": recall,
    "f1_weighted": f1
    }])

    metrics_path = METRICS_DIR / "mobilenetv2_test_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    print("Metrik utama disimpan:", metrics_path)

    print("\n===== EVALUASI SELESAI =====")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    evaluate_model()