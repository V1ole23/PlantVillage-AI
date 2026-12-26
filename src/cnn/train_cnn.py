import tensorflow as tf
from pathlib import Path

from src.data.augmentation import build_augmentation

from src.data.preprocessing import (
    TRAIN_FILE,
    load_split,
    get_class_names,
    split_train_validation,
    create_dataset
)

# 1. KONFIGURASI

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 38
BATCH_SIZE = 16
EPOCHS = 30

# False = Full Training
# True  = Smoke Test
SMOKE_TEST = False

# Konfigurasi direktori
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# 2. MEMBANGUN ARSITEKTUR CNN

def build_cnn_model(num_classes=NUM_CLASSES):

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image"
    )

    # Data augmentation
    x = build_augmentation()(inputs)

    # Convolutional blocks
    for filters in [32, 64, 128, 256]:

        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)

        x = tf.keras.layers.Activation("relu")(x)

        x = tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        )(x)

    # Feature extraction
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # Fully connected layer
    x = tf.keras.layers.Dense(
        256,
        activation="relu"
    )(x)

    # Dropout
    x = tf.keras.layers.Dropout(0.5)(x)

    # Classification output
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="classification_output"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="PlantVillage_Custom_CNN"
    )

    return model

# 3. MENYIAPKAN DATASET

def prepare_data():

    # Membaca data training
    train_paths, train_labels = load_split(TRAIN_FILE)

    # Membagi training menjadi training dan validation
    (
        train_paths,
        train_labels,
        val_paths,
        val_labels
    ) = split_train_validation(
        train_paths,
        train_labels,
        validation_size=0.1,
        random_state=42
    )

    # Mengambil nama kelas
    class_names = get_class_names()

    # Dataset training
    train_dataset = create_dataset(
        train_paths,
        train_labels,
        class_names,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=True
    )

    # Dataset validation
    val_dataset = create_dataset(
        val_paths,
        val_labels,
        class_names,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=False
    )

    print("\n===== INFORMASI DATASET =====")
    print("Training   :", len(train_paths))
    print("Validation :", len(val_paths))
    print("Jumlah kelas:", len(class_names))

    return train_dataset, val_dataset

# 4. CALLBACKS

def build_callbacks():

    callbacks = [

        # Menyimpan model dengan validation loss terbaik
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                MODEL_DIR / "custom_cnn_best.keras"
            ),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        # Menghentikan training jika tidak ada peningkatan
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        # Menurunkan learning rate ketika validasi stagnan
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=3,
            factor=0.2,
            min_lr=1e-6,
            verbose=1
        ),

        # Menyimpan riwayat training
        tf.keras.callbacks.CSVLogger(
            filename=str(
                METRICS_DIR / "cnn_training_history.csv"
            )
        )
    ]

    return callbacks

# 5. TRAINING MODEL

def train_model():

    print("===== MENYIAPKAN DATASET =====")

    train_dataset, val_dataset = prepare_data()

    # Membangun model
    model = build_cnn_model()

    # Kompilasi model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Menyiapkan callbacks
    callbacks = build_callbacks()

    # Informasi model
    print("\n===== INFORMASI MODEL =====")
    print("Nama model :", model.name)
    print("Input      :", model.input_shape)
    print("Output     :", model.output_shape)
    print("Parameter  :", model.count_params())

    print("\n===== MEMULAI TRAINING =====")

    # ======================================
    # SMOKE TEST
    # ======================================

    if SMOKE_TEST:

        print("\nMODE: SMOKE TEST")
        print("Training   : 20 batch")
        print("Validation : 5 batch")
        print("Epoch      : 1")

        history = model.fit(
            train_dataset.take(20),
            validation_data=val_dataset.take(5),
            epochs=1,
            verbose=1,
            shuffle=False
        )

    # ======================================
    # FULL TRAINING
    # ======================================

    else:

        print("\nMODE: FULL TRAINING")
        print("Maksimal epoch:", EPOCHS)
        print("Batch size    :", BATCH_SIZE)

        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1,
            shuffle=False
        )

    print("\n===== TRAINING SELESAI =====")

    return model, history

# 6. PROGRAM UTAMA

if __name__ == "__main__":

    model, history = train_model()

    print("\n===== HASIL AKHIR =====")

    print(
        "Training Accuracy :",
        round(history.history["accuracy"][-1] * 100, 2),
        "%"
    )

    print(
        "Validation Accuracy :",
        round(history.history["val_accuracy"][-1] * 100, 2),
        "%"
    )

    print("\nModel terbaik tersimpan di:")
    print(MODEL_DIR / "custom_cnn_best.keras")

    print("\nRiwayat training tersimpan di:")
    print(METRICS_DIR / "cnn_training_history.csv")
