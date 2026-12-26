from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# KONFIGURASI CPU TENSORFLOW
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

# KONFIGURASI DATASET

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "PlantVillage"
IMAGE_DIR = DATASET_DIR / "raw" / "color"
SPLIT_DIR = DATASET_DIR / "splits"

TRAIN_FILE = SPLIT_DIR / "color_train.txt"
TEST_FILE = SPLIT_DIR / "color_test.txt"


# MEMBACA DAFTAR DATASET

def load_split(file_path):
    """
    Membaca daftar path gambar dari file split.
    """
    image_paths = []
    labels = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            relative_path = line.strip()

            if not relative_path:
                continue

            image_path = DATASET_DIR / relative_path

            # Nama kelas diambil dari nama folder gambar.
            label = Path(relative_path).parent.name

            image_paths.append(str(image_path))
            labels.append(label)

    return image_paths, labels


# MEMBUAT DAFTAR KELAS
def get_class_names():
    """
    Mengambil seluruh nama kelas dari folder dataset.
    """
    class_names = sorted(
        folder.name
        for folder in IMAGE_DIR.iterdir()
        if folder.is_dir()
    )

    return class_names


# PREPROCESSING GAMBAR

def preprocess_image(image, label, image_size=(224, 224)):
    """
    Mengubah ukuran gambar dan mengubah nilainya
    menjadi rentang 0 sampai 1.
    """
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# MEMBANGUN DATASET TENSORFLOW

def create_dataset(
    image_paths,
    labels,
    class_names,
    batch_size=32,
    image_size=(224, 224),
    shuffle=False
):
    """
    Membuat TensorFlow Dataset dari path gambar
    dan label kelas.
    """

    class_to_index = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }

    numeric_labels = [
        class_to_index[label]
        for label in labels
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, numeric_labels)
    )

    def load_image(image_path, label):
        image = tf.io.read_file(image_path)

        image = tf.image.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image, label = preprocess_image(
            image,
            label,
            image_size
        )

        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(len(image_paths), 10000),
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# MEMBAGI TRAINING DAN VALIDATION

def split_train_validation(
    train_paths,
    train_labels,
    validation_size=0.1,
    random_state=42
):
    """
    Membagi data training menjadi training set
    dan validation set dengan stratifikasi kelas.
    """

    (
        train_paths_final,
        validation_paths,
        train_labels_final,
        validation_labels
    ) = train_test_split(
        train_paths,
        train_labels,
        test_size=validation_size,
        random_state=random_state,
        stratify=train_labels
    )

    return (
        train_paths_final,
        train_labels_final,
        validation_paths,
        validation_labels
    )
