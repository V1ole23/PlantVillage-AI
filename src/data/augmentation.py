import tensorflow as tf
from tensorflow.keras import layers


def build_augmentation():

    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),

            layers.RandomRotation(
                factor=0.08
            ),

            layers.RandomZoom(
                height_factor=0.1,
                width_factor=0.1
            ),

            layers.RandomContrast(
                factor=0.1
            ),
        ],
        name="data_augmentation"
    )

    return augmentation
