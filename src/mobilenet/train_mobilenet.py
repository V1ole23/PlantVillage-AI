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

# KONFIGURASI

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 38
BATCH_SIZE = 16
EPOCHS = 20

# test // python -m src.mobilenet.train_mobilenet
SMOKE_TEST = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# MEMBANGUN MODEL MOBILENETV2

def build_mobilenet_model(num_classes=NUM_CLASSES):

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image"
    )

    # Data augmentation
    x = build_augmentation()(inputs)

    # Data dari preprocessing.py berada pada rentang 0-1.
    # MobileNetV2 membutuhkan preprocessing dari 0-255.
    x = tf.keras.layers.Rescaling(
        scale=255.0,
        name="rescale_to_255"
    )(x)

    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # Load MobileNetV2 pretrained ImageNet
    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )

    # Bekukan seluruh base model
    base_model.trainable = False

    # Feature extraction
    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # Classifier baru
    x = tf.keras.layers.Dense(
        256,
        activation="relu"
    )(x)

    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="classification_output"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="PlantVillage_MobileNetV2"
    )

    return model


# MENYIAPKAN DATASET

def prepare_data():

    train_paths, train_labels = load_split(TRAIN_FILE)

    train_paths, train_labels, val_paths, val_labels = (
        split_train_validation(
            train_paths,
            train_labels,
            validation_size=0.1,
            random_state=42
        )
    )

    class_names = get_class_names()

    train_dataset = create_dataset(
        train_paths,
        train_labels,
        class_names,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=True
    )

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


# CALLBACKS

def build_callbacks():

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                MODEL_DIR / "mobilenetv2_best.keras"
            ),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=3,
            factor=0.2,
            min_lr=1e-6,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            filename=str(
                METRICS_DIR / "mobilenetv2_training_history.csv"
            )
        )
    ]

    return callbacks


# TRAINING

def train_model():

    print("===== MENYIAPKAN DATASET =====")

    train_dataset, val_dataset = prepare_data()

    print("\n===== MEMBANGUN MOBILENETV2 =====")

    model = build_mobilenet_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\n===== INFORMASI MODEL =====")
    print("Nama model :", model.name)
    print("Input      :", model.input_shape)
    print("Output     :", model.output_shape)
    print("Parameter  :", model.count_params())
    print(
        "Trainable parameters:",
        sum(
            tf.keras.backend.count_params(w)
            for w in model.trainable_weights
        )
    )

    callbacks = build_callbacks()

    print("\n===== MEMULAI TRAINING =====")

    if SMOKE_TEST:

        print("\nMODE: SMOKE TEST")
        print("Training   : 10 batch")
        print("Validation : 3 batch")
        print("Epoch      : 1")

        history = model.fit(
            train_dataset.take(10),
            validation_data=val_dataset.take(3),
            epochs=1,
            verbose=1,
            shuffle=False
        )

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


# MAIN

if __name__ == "__main__":

    model, history = train_model()

    print("\n===== HASIL AKHIR =====")

    print(
        "Training Accuracy:",
        round(history.history["accuracy"][-1] * 100, 2),
        "%"
    )

    print(
        "Validation Accuracy:",
        round(history.history["val_accuracy"][-1] * 100, 2),
        "%"
    )

    print("\nModel tersimpan:")
    print(MODEL_DIR / "mobilenetv2_best.keras")

    print("\nRiwayat training tersimpan:")
    print(METRICS_DIR / "mobilenetv2_training_history.csv")
