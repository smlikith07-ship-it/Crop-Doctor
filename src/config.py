"""Shared configuration constants for the plant disease recognition project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "data" / "PlantVillage"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 38
