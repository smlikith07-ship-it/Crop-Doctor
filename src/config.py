"""Shared configuration constants for the plant disease recognition project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
MODELS_DIR = ROOT_DIR / "models"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

DATASET_PATH = RAW_DIR / "plantvillage dataset" / "color"
CLASSES_JSON_PATH = MODELS_DIR / "classes.json"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 38
SEED = 42
