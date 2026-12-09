"""MobileNetV2 transfer-learning model definition for PlantVillage classification."""

import os
from typing import Tuple

from src.config import IMAGE_SIZE, MODELS_DIR, NUM_CLASSES

# Keep Keras weights cache inside gitignored models/.keras so sandboxed runs stay writable.
os.environ.setdefault("KERAS_HOME", str(MODELS_DIR / ".keras"))

import tensorflow as tf


def build_model(
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Build and compile a frozen-backbone MobileNetV2 classifier.

    Expects RGB inputs normalized to [0, 1] from src/data_pipeline.py and one-hot
    categorical labels of shape (batch_size, num_classes).
    """
    input_shape: Tuple[int, int, int] = (image_size, image_size, 3)
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Map [0, 1] pipeline images to [-1, 1] expected by MobileNetV2 ImageNet weights.
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="rescale_to_mobilenet")(inputs)

    local_weights = (
        MODELS_DIR
        / ".keras"
        / "models"
        / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
    )
    weights_source = str(local_weights) if local_weights.exists() else "imagenet"

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights_source,
    )
    base_model.trainable = False
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_plant_disease")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def count_parameters(model: tf.keras.Model) -> Tuple[int, int, int]:
    """Return (total_params, trainable_params, non_trainable_params)."""
    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    non_trainable = sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    return trainable + non_trainable, trainable, non_trainable


if __name__ == "__main__":
    model = build_model()
    model.summary()
    total_params, trainable_params, non_trainable_params = count_parameters(model)
    print(f"Total params:         {total_params:,}")
    print(f"Trainable params:     {trainable_params:,}")
    print(f"Non-trainable params: {non_trainable_params:,}")
