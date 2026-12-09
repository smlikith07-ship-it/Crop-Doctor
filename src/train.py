"""Train the MobileNetV2 PlantVillage classifier on train/val splits."""

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    BATCH_SIZE,
    CLASSES_JSON_PATH,
    IMAGE_SIZE,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    SEED,
    TRAIN_DIR,
    VAL_DIR,
)

os.environ.setdefault("KERAS_HOME", str(MODELS_DIR / ".keras"))

import tensorflow as tf

from src.data_pipeline import create_datasets
from src.model import build_model


def save_training_curves(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Save accuracy and loss curves to PNG."""
    hist = history.history
    epochs = range(1, len(hist.get("loss", [])) + 1)
    if not epochs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, hist.get("accuracy", []), label="Train Acc")
    ax1.plot(epochs, hist.get("val_accuracy", []), label="Val Acc")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, hist.get("loss", []), label="Train Loss")
    ax2.plot(epochs, hist.get("val_loss", []), label="Val Loss")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    """Run MobileNetV2 transfer-learning training and save best checkpoint."""
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} | GPUs detected: {len(gpus)}")

    train_ds, val_ds, class_mapping = create_datasets(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        classes_json_path=args.classes_json,
        batch_size=args.batch_size,
        image_size=IMAGE_SIZE,
        cache=not args.no_cache,
        seed=SEED,
    )
    print(f"Loaded datasets for {len(class_mapping)} classes.")

    model = build_model(
        image_size=IMAGE_SIZE,
        num_classes=len(class_mapping),
        learning_rate=args.learning_rate,
    )

    args.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.checkpoint_out),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(MODELS_DIR / "training_history.csv")),
    ]

    print(f"Starting Phase 1 (frozen MobileNetV2 backbone) for up to {args.epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    if args.fine_tune_epochs > 0:
        print(f"Starting Phase 2 (fine-tuning top 30 layers) for up to {args.fine_tune_epochs} epochs...")
        backbone = model.get_layer("mobilenetv2_1.00_224")
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
        )

    save_training_curves(history, NOTEBOOKS_DIR / "training_curves.png")
    print(f"Training complete. Best checkpoint saved to: {args.checkpoint_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on PlantVillage splits.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--val-dir", type=Path, default=VAL_DIR)
    parser.add_argument("--classes-json", type=Path, default=CLASSES_JSON_PATH)
    parser.add_argument("--checkpoint-out", type=Path, default=MODELS_DIR / "best_model.keras")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-cache", action="store_true", help="Disable tf.data RAM caching.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
