import tensorflow as tf
from src.data.augmentation import build_augmentation

# Membuat data augmentation
augmentation = build_augmentation()

# Membuat gambar dummy berukuran 224x224 RGB
dummy_image = tf.random.uniform(
    shape=(1, 224, 224, 3),
    minval=0,
    maxval=1
)

# Menerapkan augmentasi
augmented_image = augmentation(
    dummy_image,
    training=True
)

print("===== HASIL PENGUJIAN AUGMENTATION =====")
print("Bentuk gambar asli    :", dummy_image.shape)
print("Bentuk gambar augment :", augmented_image.shape)
print("Tipe data             :", augmented_image.dtype)
