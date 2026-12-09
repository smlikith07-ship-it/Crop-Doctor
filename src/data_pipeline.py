"""tf.data input pipeline, augmentation, and human-readable class mapping."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    CLASSES_JSON_PATH,
    IMAGE_SIZE,
    NOTEBOOKS_DIR,
    NUM_CLASSES,
    SEED,
    TRAIN_DIR,
    VAL_DIR,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Explicit overrides where raw folder names contain awkward punctuation or typos.
HUMAN_NAME_OVERRIDES: Dict[str, str] = {
    "Cherry_(including_sour)___Powdery_mildew": "Cherry (Including Sour) - Powdery Mildew",
    "Cherry_(including_sour)___healthy": "Cherry (Including Sour) - Healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn (Maize) - Cercospora Leaf Spot (Gray Leaf Spot)",
    "Corn_(maize)___Common_rust_": "Corn (Maize) - Common Rust",
    "Corn_(maize)___Northern_Leaf_Blight": "Corn (Maize) - Northern Leaf Blight",
    "Corn_(maize)___healthy": "Corn (Maize) - Healthy",
    "Grape___Esca_(Black_Measles)": "Grape - Esca (Black Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape - Leaf Blight (Isariopsis Leaf Spot)",
    "Orange___Haunglongbing_(Citrus_greening)": "Orange - Huanglongbing (Citrus Greening)",
    "Pepper,_bell___Bacterial_spot": "Bell Pepper - Bacterial Spot",
    "Pepper,_bell___healthy": "Bell Pepper - Healthy",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato - Spider Mites (Two-Spotted Spider Mite)",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato - Yellow Leaf Curl Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato - Mosaic Virus",
}


def format_class_name(folder_name: str) -> str:
    """Convert a PlantVillage folder code into a clean human-readable label."""
    if folder_name in HUMAN_NAME_OVERRIDES:
        return HUMAN_NAME_OVERRIDES[folder_name]

    if "___" in folder_name:
        crop_raw, condition_raw = folder_name.split("___", maxsplit=1)
    else:
        crop_raw, condition_raw = folder_name, "Unknown"

    crop = " ".join(crop_raw.replace("_", " ").split()).title()
    condition = " ".join(condition_raw.replace("_", " ").split()).title()
    return f"{crop} - {condition}"


def collect_split_samples(
    split_dir: Path,
    class_names: List[str] | None = None,
) -> Tuple[List[str], List[int], List[str]]:
    """Collect sorted image file paths and integer class indices from a split directory."""
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    discovered = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
    ordered_classes = class_names if class_names is not None else discovered

    if len(ordered_classes) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes in {split_dir}, found {len(ordered_classes)}.")

    file_paths: List[str] = []
    label_indices: List[int] = []
    for idx, cls_name in enumerate(ordered_classes):
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                file_paths.append(str(img_path))
                label_indices.append(idx)

    return file_paths, label_indices, ordered_classes


def emit_classes_json(
    folder_class_names: List[str],
    output_path: Path = CLASSES_JSON_PATH,
) -> Dict[str, str]:
    """Write classes.json mapping each string index to a clean human-readable name."""
    mapping = {
        str(idx): format_class_name(folder_name)
        for idx, folder_name in enumerate(folder_class_names)
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def build_augmentation_layer(seed: int = SEED) -> tf.keras.Sequential:
    """Create training-only augmentation layer (horizontal flip, rotation 0.1, zoom 0.1)."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.1, seed=seed),
            tf.keras.layers.RandomZoom(0.1, seed=seed),
        ],
        name="train_augmentation",
    )


def _read_image_bytes(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    raw_bytes = tf.io.read_file(path)
    return raw_bytes, label


def _decode_resize_normalize(
    raw_bytes: tf.Tensor,
    label: tf.Tensor,
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
) -> Tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [image_size, image_size], method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.clip_by_value(image, 0.0, 1.0)
    one_hot = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
    return image, one_hot


def build_dataset(
    split_dir: Path,
    class_names: List[str] | None = None,
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    training: bool = False,
    cache: bool = True,
    seed: int = SEED,
) -> Tuple[tf.data.Dataset, List[str]]:
    """Build a cached, prefetched tf.data.Dataset for train or validation."""
    file_paths, label_indices, ordered_classes = collect_split_samples(
        split_dir=split_dir,
        class_names=class_names,
    )

    if training:
        paired = list(zip(file_paths, label_indices))
        random.Random(seed).shuffle(paired)
        file_paths, label_indices = map(list, zip(*paired))

    autotune = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((file_paths, label_indices))
    ds = ds.map(_read_image_bytes, num_parallel_calls=autotune)

    # Cache compressed JPEG bytes (~850 MB total) to avoid multi-GB decoded float32 RAM usage.
    if cache:
        ds = ds.cache()

    if training:
        ds = ds.shuffle(
            buffer_size=min(len(file_paths), 4096),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(
        lambda b, y: _decode_resize_normalize(b, y, image_size=image_size, num_classes=num_classes),
        num_parallel_calls=autotune,
    )
    ds = ds.batch(batch_size)

    if training:
        aug_layer = build_augmentation_layer(seed=seed)
        ds = ds.map(
            lambda x, y: (tf.clip_by_value(aug_layer(x, training=True), 0.0, 1.0), y),
            num_parallel_calls=autotune,
        )

    ds = ds.prefetch(autotune)
    return ds, ordered_classes


def create_datasets(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    classes_json_path: Path = CLASSES_JSON_PATH,
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    cache: bool = True,
    seed: int = SEED,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, Dict[str, str]]:
    """Build train & val tf.data pipelines and emit classes.json."""
    train_ds, ordered_classes = build_dataset(
        split_dir=train_dir,
        batch_size=batch_size,
        image_size=image_size,
        training=True,
        cache=cache,
        seed=seed,
    )
    val_ds, _ = build_dataset(
        split_dir=val_dir,
        class_names=ordered_classes,
        batch_size=batch_size,
        image_size=image_size,
        training=False,
        cache=cache,
        seed=seed,
    )
    class_mapping = emit_classes_json(ordered_classes, output_path=classes_json_path)
    return train_ds, val_ds, class_mapping


def save_sample_batch_grid(
    images: tf.Tensor,
    labels: tf.Tensor,
    class_mapping: Dict[str, str],
    output_path: Path,
    max_items: int = 16,
) -> None:
    """Save a 4x4 grid of augmented images and human-readable titles."""
    imgs_np = np.clip(images.numpy(), 0.0, 1.0)
    labels_idx = np.argmax(labels.numpy(), axis=1)

    count = min(max_items, len(imgs_np))
    cols = 4
    rows = int(np.ceil(count / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for i, ax in enumerate(axes_flat):
        ax.axis("off")
        if i < count:
            ax.imshow(imgs_np[i])
            title = class_mapping.get(str(int(labels_idx[i])), str(labels_idx[i]))
            ax.set_title(title, fontsize=9)

    fig.suptitle("Augmented Training Batch Sample (224x224 RGB, [0, 1])", fontsize=12)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_sanity_check(sample_out: Path = NOTEBOOKS_DIR / "sample_batch.png") -> None:
    """Emit classes.json, draw one augmented training batch, save grid, and print shapes."""
    train_ds, val_ds, class_mapping = create_datasets()

    train_images, train_labels = next(iter(train_ds))
    val_images, val_labels = next(iter(val_ds))

    print(f"Emitted classes.json ({len(class_mapping)} classes) to: {CLASSES_JSON_PATH}")
    print(f"Train batch images shape: {train_images.shape}, dtype: {train_images.dtype}, "
          f"range: [{float(tf.reduce_min(train_images)):.4f}, {float(tf.reduce_max(train_images)):.4f}]")
    print(f"Train batch labels shape: {train_labels.shape}, dtype: {train_labels.dtype}, "
          f"row sum sample: {float(tf.reduce_sum(train_labels[0])):.1f}")
    print(f"Val batch images shape:   {val_images.shape}, dtype: {val_images.dtype}, "
          f"range: [{float(tf.reduce_min(val_images)):.4f}, {float(tf.reduce_max(val_images)):.4f}]")
    print(f"Val batch labels shape:   {val_labels.shape}, dtype: {val_labels.dtype}")

    save_sample_batch_grid(train_images, train_labels, class_mapping, sample_out)
    print(f"Saved augmented sample batch grid to: {sample_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PlantVillage tf.data pipeline and run sanity check.")
    parser.add_argument(
        "--sample-out",
        type=Path,
        default=NOTEBOOKS_DIR / "sample_batch.png",
        help="Path to save the augmented sample batch grid image.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_sanity_check(sample_out=args.sample_out)
