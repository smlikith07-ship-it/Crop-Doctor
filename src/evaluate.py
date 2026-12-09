"""Evaluate a trained Keras model on data/val and export final deployment artifacts."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.config import (
    BATCH_SIZE,
    CLASSES_JSON_PATH,
    IMAGE_SIZE,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    NUM_CLASSES,
    VAL_DIR,
)

os.environ.setdefault("KERAS_HOME", str(MODELS_DIR / ".keras"))

import tensorflow as tf

from src.data_pipeline import build_dataset
from src.model import build_model


def load_class_labels(classes_json_path: Path) -> List[str]:
    """Load ordered human-readable class labels from classes.json."""
    mapping: Dict[str, str] = json.loads(classes_json_path.read_text(encoding="utf-8"))
    return [mapping[str(i)] for i in range(len(mapping))]


def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels: List[str],
    output_path: Path,
) -> None:
    """Render and save a 38x38 confusion matrix heatmap to PNG."""
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("PlantVillage Validation Confusion Matrix (38 Classes)", fontsize=14)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def top_confused_pairs(
    cm: np.ndarray,
    labels: List[str],
    top_n: int = 10,
) -> List[Tuple[str, str, int, int]]:
    """Return top_n off-diagonal (true, predicted, error_count, true_total) pairs."""
    pairs: List[Tuple[str, str, int, int]] = []
    row_totals = cm.sum(axis=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                pairs.append((labels[i], labels[j], count, int(row_totals[i])))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:top_n]


def load_model_compat(model_path: Path, num_classes: int) -> tf.keras.Model:
    """Load a .keras model, falling back to Keras 3 HDF5 weight extraction in TF 2.15."""
    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except (TypeError, ValueError) as exc:
        if "keras.src.models.functional" not in str(exc) and not zipfile.is_zipfile(model_path):
            raise

    print("Detected Keras 3 .keras archive; loading weights into local TF 2.15 MobileNetV2 model...")
    model = build_model(image_size=IMAGE_SIZE, num_classes=num_classes)
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(model_path, "r") as zf:
            weights_path = zf.extract("model.weights.h5", tmpdir)
        with h5py.File(weights_path, "r") as hf:
            dense_vars = hf["layers/dense/vars"]
            kernel = np.array(dense_vars["0"])
            bias = np.array(dense_vars["1"])
            model.get_layer("predictions").set_weights([kernel, bias])
    return model


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate checkpoint on data/val, produce confusion matrix, and export final model."""
    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found at {args.model_path}. "
            "Train on Colab/GPU and place the .keras checkpoint in models/ first."
        )
    if not args.classes_json.exists():
        raise FileNotFoundError(f"classes.json not found at {args.classes_json}")

    labels = load_class_labels(args.classes_json)
    val_ds, _ = build_dataset(
        split_dir=args.val_dir,
        batch_size=args.batch_size,
        image_size=IMAGE_SIZE,
        num_classes=len(labels),
        training=False,
        cache=False,
    )

    model = load_model_compat(args.model_path, num_classes=len(labels))

    y_true_chunks: List[np.ndarray] = []
    y_prob_chunks: List[np.ndarray] = []
    for batch_images, batch_labels in val_ds:
        probs = model.predict(batch_images, verbose=0)
        y_prob_chunks.append(probs)
        y_true_chunks.append(np.argmax(batch_labels.numpy(), axis=1))

    y_true = np.concatenate(y_true_chunks, axis=0)
    y_probs = np.concatenate(y_prob_chunks, axis=0)
    y_pred = np.argmax(y_probs, axis=1)

    top1_acc = float(np.mean(y_pred == y_true))
    top3_preds = np.argsort(y_probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([yt in row for yt, row in zip(y_true, top3_preds)]))

    print(f"Validation samples:        {len(y_true):,}")
    print(f"Overall validation acc:    {top1_acc * 100:.2f}%")
    print(f"Top-3 validation acc:      {top3_acc * 100:.2f}%")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    save_confusion_matrix_plot(cm, labels, args.confusion_out)
    print(f"Saved confusion matrix to: {args.confusion_out}")

    confused = top_confused_pairs(cm, labels, top_n=10)
    print("\n=== Top 10 Most-Confused Class Pairs ===")
    for rank, (true_lbl, pred_lbl, err_cnt, row_tot) in enumerate(confused, start=1):
        pct = (err_cnt / row_tot * 100.0) if row_tot else 0.0
        print(f"{rank:>2}. {true_lbl} -> {pred_lbl}: {err_cnt} / {row_tot} ({pct:.1f}%)")

    if top1_acc < args.min_accuracy and not args.force_export:
        print(
            f"\n[STOP] Validation accuracy {top1_acc * 100:.2f}% is below "
            f"{args.min_accuracy * 100:.0f}% threshold. Stopping without exporting final_model.keras."
        )
        return

    args.final_model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.final_model_out)
    args.labels_out.write_text(
        args.classes_json.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    history_payload = {
        "dataset": "PlantVillage (RGB color subset)",
        "num_classes": len(labels),
        "val_samples": int(len(y_true)),
        "val_accuracy": round(top1_acc, 6),
        "val_top3_accuracy": round(top3_acc, 6),
        "top_confused_pairs": [
            {
                "true_label": t_lbl,
                "predicted_label": p_lbl,
                "errors": err_cnt,
                "class_total": row_tot,
            }
            for t_lbl, p_lbl, err_cnt, row_tot in confused
        ],
    }
    args.history_out.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    print(f"\nExported final model to:   {args.final_model_out}")
    print(f"Exported labels.json to:   {args.labels_out}")
    print(f"Exported history.json to:  {args.history_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate best model on data/val.")
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "best_model.keras")
    parser.add_argument("--val-dir", type=Path, default=VAL_DIR)
    parser.add_argument("--classes-json", type=Path, default=CLASSES_JSON_PATH)
    parser.add_argument("--confusion-out", type=Path, default=NOTEBOOKS_DIR / "confusion_matrix.png")
    parser.add_argument("--final-model-out", type=Path, default=MODELS_DIR / "final_model.keras")
    parser.add_argument("--labels-out", type=Path, default=MODELS_DIR / "labels.json")
    parser.add_argument("--history-out", type=Path, default=MODELS_DIR / "history.json")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--min-accuracy", type=float, default=0.70)
    parser.add_argument("--force-export", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
