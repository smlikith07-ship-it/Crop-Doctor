"""Crop Doctor — Plant leaf disease recognition and IPM advisor web app."""

import html
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_DIR, IMAGE_SIZE, MODELS_DIR, NUM_CLASSES

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(MODELS_DIR / ".keras"))

# Strictly reject truncated image bitstreams so corrupt files fail gracefully.
ImageFile.LOAD_TRUNCATED_IMAGES = False

FINAL_MODEL_PATH = MODELS_DIR / "final_model.keras"
LABELS_PATH = MODELS_DIR / "labels.json"
HISTORY_PATH = MODELS_DIR / "history.json"
MEASURES_PATH = DATA_DIR / "disease_measures.json"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png"]
NON_LEAF_THRESHOLD = 0.40
CONFIDENCE_THRESHOLD = 0.60

SAMPLE_DISPLAY_NAMES = {
    "apple_healthy.jpg": "Apple — Healthy",
    "corn_common_rust.jpg": "Corn — Common Rust",
    "tomato_late_blight.jpg": "Tomato — Late Blight",
}

SVG_LEAF_LOGO = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="32" height="32" rx="10" fill="#C8F169"/>'
    '<path d="M23.5 8.5C15.5 8.5 9.5 13.5 9.5 22.5C18.5 22.5 23.5 16.5 23.5 8.5Z" fill="#0F3B24"/>'
    '<path d="M9 23C12 18.5 15.5 15 20.5 11.5" stroke="#C8F169" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)

SVG_HERO_LEAVES = (
    '<svg class="cd-hero-leaf cd-hero-leaf-right" viewBox="0 0 260 260" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M240 20C120 20 35 100 35 235C160 235 240 145 240 20Z" fill="#C8F169" fill-opacity="0.16"/>'
    '<path d="M35 235C95 165 155 105 225 38" stroke="#C8F169" stroke-opacity="0.28" stroke-width="5" stroke-linecap="round"/>'
    '<path d="M100 175C120 140 155 125 190 120" stroke="#C8F169" stroke-opacity="0.20" stroke-width="4" stroke-linecap="round"/>'
    '<path d="M135 135C148 105 170 85 205 78" stroke="#C8F169" stroke-opacity="0.20" stroke-width="4" stroke-linecap="round"/>'
    '</svg>'
    '<svg class="cd-hero-leaf cd-hero-leaf-left" viewBox="0 0 180 180" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M15 20C15 110 75 165 160 165C160 75 105 20 15 20Z" fill="#FFFFFF" fill-opacity="0.08"/>'
    '<path d="M160 165C110 120 65 75 25 30" stroke="#FFFFFF" stroke-opacity="0.16" stroke-width="4" stroke-linecap="round"/>'
    '</svg>'
)

SVG_ICON_WARN = (
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M12 3L2 20H22L12 3Z" fill="#E8A317" fill-opacity="0.2" stroke="#E8A317" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M12 9V13.5" stroke="#8F5B00" stroke-width="2" stroke-linecap="round"/>'
    '<circle cx="12" cy="17" r="1.2" fill="#8F5B00"/>'
    '</svg>'
)

SVG_ICON_RED_ALERT = (
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9.5" fill="#C0392B" fill-opacity="0.15" stroke="#C0392B" stroke-width="2"/>'
    '<path d="M9 9L15 15M15 9L9 15" stroke="#C0392B" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)

SVG_ICON_LEAF_SCAN = (
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<path d="M19 5C11 5 6 9.5 6 18C14.5 18 19 13 19 5Z" fill="#C0392B" fill-opacity="0.14" stroke="#C0392B" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M4 20L20 4" stroke="#C0392B" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)

SVG_ICON_MODEL = (
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="4" y="4" width="16" height="16" rx="4" fill="#E8A317" fill-opacity="0.18" stroke="#E8A317" stroke-width="2"/>'
    '<path d="M9 9H15V15H9V9Z" stroke="#8F5B00" stroke-width="2"/>'
    '</svg>'
)


def inject_custom_css() -> None:
    """Inject modern plant-shop landing page styles and 390px responsive rules."""
    st.markdown(
        """
        <style>
        html, body, .stApp {
            background-color: #F6F4EC !important;
            color: #14281D !important;
            font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-size: 16px;
            overflow-x: hidden !important;
            scroll-behavior: smooth;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
        }
        [data-testid="stToolbar"], #MainMenu, [data-testid="stFooter"] {
            display: none !important;
        }
        .block-container {
            max-width: 1120px !important;
            padding: 0 1.25rem 3rem 1.25rem !important;
            margin: 0 auto !important;
        }

        /* Top bar */
        .cd-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 1rem 1.5rem;
            background: #0F3B24;
            color: #FFFFFF;
            margin-top: 0;
        }
        .cd-brand, .cd-brand:visited, .cd-brand span {
            display: inline-flex;
            align-items: center;
            gap: 0.65rem;
            font-size: 1.25rem;
            font-weight: 800;
            letter-spacing: -0.01em;
            color: #FFFFFF !important;
            text-decoration: none !important;
        }
        .cd-nav {
            display: inline-flex;
            align-items: center;
            gap: 1.5rem;
        }
        .cd-nav a {
            color: rgba(255, 255, 255, 0.92) !important;
            text-decoration: none !important;
            font-size: 1rem;
            font-weight: 600;
        }
        .cd-nav a:hover {
            color: #C8F169 !important;
        }

        /* Hero */
        .cd-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #0F3B24 0%, #1F6B3A 100%);
            color: #FFFFFF;
            padding: 2.75rem 2.25rem 5.75rem 2.25rem;
            margin-bottom: -48px;
            border-radius: 0 0 28px 28px;
            box-shadow: 0 16px 36px rgba(15, 59, 36, 0.16);
        }
        .cd-hero-inner {
            position: relative;
            z-index: 2;
            max-width: 680px;
        }
        .cd-hero h1 {
            margin: 0 0 0.85rem 0;
            font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, sans-serif;
            font-size: clamp(2.0rem, 4.4vw, 3.25rem);
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.01em;
            word-spacing: 0.04em;
            color: #FFFFFF;
        }
        .cd-hero p {
            margin: 0 0 1.65rem 0;
            font-size: 1.08rem;
            line-height: 1.55;
            color: rgba(255, 255, 255, 0.9);
        }
        .cd-hero-ctas {
            display: flex;
            flex-wrap: wrap;
            gap: 0.85rem;
            align-items: center;
        }
        .cd-btn-lime {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-height: 48px;
            padding: 0 1.6rem;
            border-radius: 999px;
            background-color: #C8F169;
            color: #0F3B24 !important;
            font-size: 16px;
            font-weight: 700;
            text-decoration: none !important;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
        }
        .cd-btn-lime:hover {
            background-color: #D6F786;
        }
        .cd-btn-outline {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-height: 48px;
            padding: 0 1.5rem;
            border-radius: 999px;
            border: 1.5px solid rgba(255, 255, 255, 0.65);
            background-color: rgba(255, 255, 255, 0.08);
            color: #FFFFFF !important;
            font-size: 16px;
            font-weight: 700;
            text-decoration: none !important;
        }
        .cd-btn-outline:hover {
            background-color: rgba(255, 255, 255, 0.18);
        }
        .cd-hero-leaf {
            position: absolute;
            pointer-events: none;
            z-index: 1;
        }
        .cd-hero-leaf-right {
            right: -18px;
            bottom: -18px;
            width: 260px;
            height: 260px;
        }
        .cd-hero-leaf-left {
            left: -30px;
            top: -30px;
            width: 170px;
            height: 170px;
        }

        /* Rounded white cards via Streamlit bordered containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            position: relative !important;
            z-index: 3 !important;
            background-color: #FFFFFF !important;
            border-radius: 20px !important;
            border: 1px solid rgba(15, 59, 36, 0.08) !important;
            box-shadow: 0 12px 32px rgba(15, 59, 36, 0.08) !important;
            padding: 1.35rem 1.4rem !important;
        }

        /* Streamlit native buttons styled as >=48px lime pills */
        .stButton > button,
        [data-testid="stCameraInput"] button,
        [data-testid="stFileUploader"] button {
            min-height: 48px !important;
            border-radius: 999px !important;
            font-size: 16px !important;
            font-weight: 700 !important;
        }
        .stButton > button {
            background-color: #C8F169 !important;
            color: #0F3B24 !important;
            border: none !important;
            padding: 0.6rem 1.4rem !important;
            box-shadow: 0 4px 14px rgba(15, 59, 36, 0.12) !important;
        }
        .stButton > button:hover {
            background-color: #B8E552 !important;
            color: #0F3B24 !important;
        }
        .stButton > button p {
            font-size: 16px !important;
            font-weight: 700 !important;
            color: #0F3B24 !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            position: relative;
            z-index: 4;
            gap: 0.5rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid rgba(15, 59, 36, 0.12);
        }
        .stTabs [data-baseweb="tab"] {
            min-height: 44px;
            font-size: 16px !important;
            font-weight: 700 !important;
            color: #4A5D52 !important;
            border-radius: 12px 12px 0 0;
            padding: 0.5rem 1.1rem;
        }
        .stTabs [aria-selected="true"] {
            color: #0F3B24 !important;
            background-color: #F6F4EC !important;
        }
        [data-testid="stCameraInput"] {
            max-width: 480px;
        }

        /* Typography & components */
        .stMarkdown p, .stMarkdown li, .cd-footer, .cd-footer p, .cd-state-body {
            font-size: 16px !important;
            line-height: 1.55;
        }
        .cd-tips-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.35rem 0 0.85rem 0;
        }
        .cd-tip-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            background-color: #F6F4EC;
            color: #1F6B3A;
            font-size: 0.92rem;
            font-weight: 600;
        }
        .cd-section-title {
            font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
            font-size: 1.5rem;
            font-weight: 800;
            color: #0F3B24;
            margin: 1.5rem 0 0.75rem 0;
            letter-spacing: -0.015em;
        }
        .cd-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.75rem 0 1rem 0;
        }
        .cd-chip {
            display: inline-flex;
            align-items: center;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-size: 0.94rem;
            font-weight: 700;
        }
        .cd-chip-lime {
            background-color: #C8F169;
            color: #0F3B24;
        }
        .cd-chip-green {
            background-color: #E3F5E8;
            color: #1F6B3A;
            border: 1px solid #A9DFB8;
        }
        .cd-chip-amber {
            background-color: #FFF5DB;
            color: #8F5B00;
            border: 1px solid #E8A317;
        }
        .cd-chip-red {
            background-color: #FDECEC;
            color: #922B21;
            border: 1px solid #C0392B;
        }
        .cd-chip-neutral {
            background-color: #F6F4EC;
            color: #14281D;
            border: 1px solid rgba(15, 59, 36, 0.16);
        }
        .cd-crop-label {
            font-size: 0.88rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #4A5D52;
            margin-bottom: 0.2rem;
        }
        .cd-disease-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F3B24;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .cd-state-card {
            display: flex;
            gap: 0.9rem;
            align-items: flex-start;
            padding: 1.15rem 1.25rem;
            border-radius: 16px;
            margin: 0.5rem 0;
        }
        .cd-state-amber {
            background-color: #FFF5DB;
            border: 1.5px solid #E8A317;
            color: #5C3A00;
        }
        .cd-state-red {
            background-color: #FDECEC;
            border: 1.5px solid #C0392B;
            color: #6E1E16;
        }
        .cd-state-title {
            font-size: 1.08rem;
            font-weight: 800;
            margin-bottom: 0.3rem;
        }
        .cd-state-body {
            font-size: 1rem;
            line-height: 1.5;
        }
        .cd-state-body ul {
            margin: 0.5rem 0 0 1.2rem;
            padding: 0;
        }
        .cd-sample-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F3B24;
            margin: 0.5rem 0 0.35rem 0;
        }
        .cd-footer {
            margin-top: 2.25rem;
            padding: 1.5rem 1.75rem;
            background-color: #FFFFFF;
            border-radius: 20px;
            border: 1px solid rgba(15, 59, 36, 0.08);
            box-shadow: 0 12px 32px rgba(15, 59, 36, 0.06);
        }
        .cd-footer-warn {
            margin-top: 0.85rem;
            padding: 0.75rem 1rem;
            border-radius: 12px;
            background-color: #FFF5DB;
            border-left: 4px solid #E8A317;
            color: #5C3A00;
            font-weight: 600;
        }
        [data-testid="stImage"], [data-testid="stImage"] > div, [data-testid="stImage"] img {
            max-width: 100% !important;
            height: auto !important;
        }
        img {
            border-radius: 14px;
        }

        /* Responsive mobile layout (390px) */
        @media (max-width: 768px) {
            .block-container {
                padding: 0 0.75rem 2.25rem 0.75rem !important;
            }
            .cd-topbar {
                flex-wrap: wrap;
                gap: 0.65rem;
                padding: 0.85rem 1rem;
            }
            .cd-nav {
                gap: 1rem;
            }
            .cd-hero {
                padding: 1.85rem 1.25rem 4.75rem 1.25rem;
                margin-bottom: -36px;
                border-radius: 0 0 22px 22px;
            }
            .cd-hero-leaf-right {
                width: 150px;
                height: 150px;
            }
            .cd-hero-leaf-left {
                display: none;
            }
            .cd-hero-ctas {
                flex-direction: column;
                align-items: stretch;
            }
            .cd-btn-lime, .cd-btn-outline {
                width: 100%;
                box-sizing: border-box;
            }
            [data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                gap: 0.9rem !important;
            }
            [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def check_model_artifact(model_path: Path) -> Tuple[str, str]:
    """Fast pre-flight check of the model file without importing TensorFlow."""
    if not model_path.exists():
        return (
            "missing",
            f"Model file not found at models/{model_path.name}. Training may still be running.",
        )
    try:
        if model_path.stat().st_size == 0:
            return ("corrupt", f"Model file models/{model_path.name} is empty (0 bytes).")
        if model_path.suffix == ".keras":
            if not zipfile.is_zipfile(model_path):
                return (
                    "corrupt",
                    f"Model file models/{model_path.name} is not a valid .keras archive.",
                )
            with zipfile.ZipFile(model_path, "r") as zf:
                if "config.json" not in set(zf.namelist()):
                    return (
                        "corrupt",
                        f"Model archive models/{model_path.name} is missing config.json.",
                    )
    except OSError as exc:
        return ("corrupt", f"Unable to read model file models/{model_path.name}: {exc}")
    return ("ready", f"Ready ({model_path.name})")


@st.cache_resource(show_spinner="Loading MobileNetV2 model (first scan only)...")
def load_model_lazily(model_path: str) -> Tuple[Optional[Any], Optional[str]]:
    """Lazily load the Keras model inside try/except; never crash the app."""
    path = Path(model_path)
    status, detail = check_model_artifact(path)
    if status != "ready":
        return None, detail

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(path, compile=False)
        return model, None
    except Exception as exc:
        return (
            None,
            f"Failed to load model from models/{path.name} ({type(exc).__name__}). "
            "Verify the exported Keras model file.",
        )


@st.cache_data
def load_labels(labels_path: str) -> Dict[str, str]:
    """Load index-to-class-name mapping from models/labels.json."""
    path = Path(labels_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data
def load_disease_measures(measures_path: str) -> Dict[str, Any]:
    """Load 38-class IPM guidance from data/disease_measures.json."""
    path = Path(measures_path)
    if not path.exists():
        return {"reviewed": False, "classes": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"reviewed": False, "classes": {}}


@st.cache_data
def load_model_history(history_path: str) -> Dict[str, Any]:
    """Load real validation metrics from models/history.json if present."""
    path = Path(history_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def decode_image_bytes(raw_bytes: bytes) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Decode and validate uploaded image bytes into an upright RGB PIL Image."""
    if not raw_bytes:
        return None, "Uploaded file is empty. Please choose a valid JPG or PNG leaf photo."

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        img = ImageOps.exif_transpose(img).convert("RGB")
        if img.width <= 0 or img.height <= 0:
            return None, "Decoded image has invalid zero dimensions."
        return img, None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return (
            None,
            "Could not read this image file. It may be corrupted, truncated, or not a valid "
            "JPG/PNG image. Please re-export or upload another photo.",
        )
    except Exception:
        return (
            None,
            "An unexpected issue occurred while decoding this image. Please try another JPG or PNG file.",
        )


def preprocess_for_inference(image: Image.Image) -> np.ndarray:
    """Preprocess PIL RGB image identically to src/data_pipeline.py (224x224, [0,1])."""
    import tensorflow as tf

    rgb_array = np.asarray(image, dtype=np.float32)
    tensor = tf.convert_to_tensor(rgb_array, dtype=tf.float32)
    resized = tf.image.resize(
        tensor,
        [IMAGE_SIZE, IMAGE_SIZE],
        method=tf.image.ResizeMethod.BILINEAR,
    )
    normalized = tf.clip_by_value(resized / 255.0, 0.0, 1.0)
    return tf.expand_dims(normalized, axis=0).numpy()


@st.cache_data(show_spinner=False)
def predict_cached(
    file_bytes: bytes,
    model_cache_key: str,
    _model: Any,
    _labels: Dict[str, str],
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """Run inference and cache top-k predictions keyed by exact file bytes."""
    _ = model_cache_key
    image, decode_err = decode_image_bytes(file_bytes)
    if image is None:
        raise ValueError(decode_err or "Invalid image bytes.")

    batch = preprocess_for_inference(image)
    probs = np.asarray(_model.predict(batch, verbose=0)[0], dtype=np.float32)
    k = min(top_k, len(probs))
    top_indices = np.argsort(probs)[::-1][:k]
    return [
        (_labels.get(str(int(idx)), f"Class {int(idx)}"), float(probs[int(idx)]))
        for idx in top_indices
    ]


def list_bundled_samples() -> List[Path]:
    """Return up to 3 bundled sample leaf images from app/samples/."""
    if not SAMPLES_DIR.is_dir():
        return []
    files = [
        p for p in sorted(SAMPLES_DIR.iterdir())
        if p.is_file() and p.suffix.lstrip(".").lower() in ALLOWED_IMAGE_TYPES
    ]
    return files[:3]


def render_state_card(variant: str, icon_svg: str, title: str, body_html: str) -> None:
    """Render a styled amber or red state card with inline SVG icon."""
    cls = "cd-state-amber" if variant == "amber" else "cd-state-red"
    st.markdown(
        f'<div class="cd-state-card {cls}">'
        f'<div style="flex-shrink:0;margin-top:2px;">{icon_svg}</div>'
        f'<div><div class="cd-state-title">{html.escape(title)}</div>'
        f'<div class="cd-state-body">{body_html}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_top_bar_and_hero() -> None:
    """Render top navigation bar and dark forest-green botanical hero."""
    st.markdown(
        f"""
        <div class="cd-topbar">
            <a href="#top" class="cd-brand">{SVG_LEAF_LOGO}<span>Crop Doctor</span></a>
            <nav class="cd-nav" aria-label="Primary navigation">
                <a href="#scan">Scan</a>
                <a href="#samples">Samples</a>
                <a href="#how-it-works">How it works</a>
            </nav>
        </div>
        <section class="cd-hero" id="top">
            {SVG_HERO_LEAVES}
            <div class="cd-hero-inner">
                <h1>Healthy Crops, Diagnosed in Seconds</h1>
                <p>Snap or upload a single leaf photo to screen 38 plant diseases and get immediate field guidance.</p>
                <div class="cd-hero-ctas">
                    <a href="#scan" class="cd-btn-lime">Scan a Leaf</a>
                    <a href="#samples" class="cd-btn-outline">Try a Sample</a>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_diagnosis_and_action_cards(
    preview_image: Image.Image,
    active_name: str,
    predictions: List[Tuple[str, float]],
    measures_payload: Dict[str, Any],
    elapsed_ms: float,
) -> None:
    """Render Result card + two side-by-side action cards, or <40% / <60% state cards."""
    top_class, top_confidence = predictions[0]
    pct = top_confidence * 100.0

    if top_confidence < NON_LEAF_THRESHOLD:
        with st.container(border=True):
            render_state_card(
                variant="red",
                icon_svg=SVG_ICON_LEAF_SCAN,
                title=f"Not a recognizable leaf photo ({pct:.1f}% confidence)",
                body_html=(
                    "This image does not clearly match any supported plant leaf class."
                    "<ul>"
                    "<li>Place <strong>one single leaf</strong> centered so it fills most of the frame.</li>"
                    "<li>Shoot in <strong>even, bright daylight</strong> without harsh shadows.</li>"
                    "<li>Use a <strong>plain contrasting background</strong> and hold steady for sharp focus.</li>"
                    "</ul>"
                ),
            )
        return

    if top_confidence < CONFIDENCE_THRESHOLD:
        with st.container(border=True):
            render_state_card(
                variant="amber",
                icon_svg=SVG_ICON_WARN,
                title=f"Low confidence ({pct:.1f}% — under 60%)",
                body_html=(
                    "We are not certain enough to recommend treatment steps yet. "
                    "Please <strong>re-shoot the affected leaf in even light</strong> against a plain "
                    "background, and <strong>consult a local agri-expert before spending money on treatment</strong>."
                ),
            )
        return

    entry = measures_payload.get("classes", {}).get(top_class)
    if entry is None:
        with st.container(border=True):
            render_state_card(
                variant="amber",
                icon_svg=SVG_ICON_WARN,
                title="Guidance entry unavailable",
                body_html=f"Predicted <strong>{html.escape(top_class)}</strong> ({pct:.1f}%), "
                "but no matching entry was found in <code>data/disease_measures.json</code>.",
            )
        return

    severity = str(entry.get("severity", "medium")).lower()
    sev_cls = {"low": "cd-chip-green", "medium": "cd-chip-amber", "high": "cd-chip-red"}.get(
        severity, "cd-chip-amber"
    )
    pathogen = str(entry.get("pathogen_type", "unknown")).title()
    crop_safe = html.escape(str(entry.get("crop", "")))
    disease_safe = html.escape(str(entry.get("disease_name", top_class)))

    # 4. Result card: photo on the left, diagnosis chips & top-3 on the right.
    st.markdown('<div class="cd-section-title">Diagnosis Result</div>', unsafe_allow_html=True)
    with st.container(border=True):
        photo_col, info_col = st.columns([1, 1.35], gap="large")
        with photo_col:
            st.image(preview_image, caption=active_name, use_column_width=True)
        with info_col:
            st.markdown(
                f'<div class="cd-crop-label">Crop: {crop_safe}</div>'
                f'<div class="cd-disease-title">{disease_safe}</div>'
                f'<div class="cd-chip-row">'
                f'<span class="cd-chip cd-chip-lime">{pct:.1f}% confidence</span>'
                f'<span class="cd-chip {sev_cls}">Severity: {severity.title()}</span>'
                f'<span class="cd-chip cd-chip-neutral">Pathogen: {html.escape(pathogen)}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Top-3 matches · {elapsed_ms:.0f} ms (cached by file bytes)")
            for rank, (cls_name, conf) in enumerate(predictions, start=1):
                st.markdown(f"**{rank}. {cls_name}** — `{conf * 100.0:.1f}%`")
                st.progress(min(max(conf, 0.0), 1.0))

    # 5. Two cards side by side: "Do this week" and "Prevent next season".
    week_col, season_col = st.columns(2, gap="medium")
    with week_col:
        with st.container(border=True):
            st.markdown("#### Do this week")
            steps_md = "\n".join(
                f"{idx}. {step}" for idx, step in enumerate(entry["immediate_measures"], start=1)
            )
            st.markdown(steps_md)
    with season_col:
        with st.container(border=True):
            st.markdown("#### Prevent next season")
            prev_md = "\n".join(f"- {step}" for step in entry["prevention_measures"])
            st.markdown(prev_md)


def render_samples_section(
    samples: List[Path],
    sample_conf_cache: Dict[str, float],
) -> None:
    """Render 3 product-style sample cards with thumbnail, disease name, chip, and Scan button."""
    st.markdown('<div id="samples"></div>', unsafe_allow_html=True)
    st.markdown('<div class="cd-section-title">Try a sample</div>', unsafe_allow_html=True)

    cols = st.columns(len(samples), gap="medium")
    for col, sample_path in zip(cols, samples):
        with col:
            with st.container(border=True):
                st.image(str(sample_path), use_column_width=True)
                display_name = SAMPLE_DISPLAY_NAMES.get(sample_path.name, sample_path.stem)
                cached_conf = sample_conf_cache.get(sample_path.name)
                chip_text = (
                    f"{cached_conf * 100.0:.1f}% confidence"
                    if cached_conf is not None
                    else "Sample leaf"
                )
                st.markdown(
                    f'<div class="cd-sample-title">{html.escape(display_name)}</div>'
                    f'<div style="margin-bottom:0.75rem;">'
                    f'<span class="cd-chip cd-chip-lime">{chip_text}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if st.button("Scan", key=f"scan_{sample_path.name}", use_container_width=True):
                    st.session_state["selected_sample_path"] = str(sample_path)
                    st.session_state["active_mode"] = "sample"
                    st.rerun()


def render_footer(model_status: str, model_detail: str, history: Dict[str, Any], reviewed: bool) -> None:
    """Render footer with How it works, model/dataset metadata, and review disclaimer."""
    val_acc = history.get("val_accuracy")
    top3_acc = history.get("val_top3_accuracy")
    metrics_str = (
        f"Validation accuracy: <strong>{val_acc * 100:.2f}%</strong> "
        f"(Top-3: <strong>{top3_acc * 100:.2f}%</strong>)"
        if isinstance(val_acc, (int, float)) and isinstance(top3_acc, (int, float))
        else "Validation metrics loaded from <code>models/history.json</code> when available"
    )
    review_note = (
        '<div class="cd-footer-warn">Advice is not yet expert-reviewed — consult a local '
        "agronomist or extension office before applying chemical treatments.</div>"
        if not reviewed
        else ""
    )
    st.markdown(
        f"""
        <section class="cd-footer" id="how-it-works">
            <strong style="font-size:1.1rem;color:#0F3B24;">How it works</strong>
            <p style="margin:0.45rem 0 0.65rem 0;color:#4A5D52;line-height:1.55;">
                Crop Doctor resizes each RGB leaf photo to 224&times;224, runs a frozen ImageNet
                <strong>MobileNetV2</strong> transfer-learning classifier trained on the
                <strong>PlantVillage</strong> dataset (<strong>{NUM_CLASSES} classes</strong> across 14 crops),
                and maps high-confidence results to practical IPM actions.
            </p>
            <div style="color:#14281D;font-size:0.95rem;">
                <strong>Model status:</strong> {html.escape(model_detail)} &nbsp;&bull;&nbsp;
                {metrics_str}
            </div>
            {review_note}
        </section>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Crop Doctor",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    inject_custom_css()

    model_status, model_detail = check_model_artifact(FINAL_MODEL_PATH)
    labels = load_labels(str(LABELS_PATH))
    measures_payload = load_disease_measures(str(MEASURES_PATH))
    history = load_model_history(str(HISTORY_PATH))
    sample_conf_cache: Dict[str, float] = st.session_state.setdefault("sample_conf_cache", {})

    # 1. Top bar + 2. Hero
    render_top_bar_and_hero()

    if model_status != "ready":
        render_state_card(
            variant="amber" if model_status == "missing" else "red",
            icon_svg=SVG_ICON_MODEL,
            title="Model status",
            body_html=html.escape(model_detail),
        )

    # 3. Scan card overlapping the hero's bottom edge
    st.markdown('<div id="scan" class="cd-scan-overlap"></div>', unsafe_allow_html=True)

    active_bytes: Optional[bytes] = None
    active_name: Optional[str] = None

    with st.container(border=True):
        st.markdown(
            '<div class="cd-tips-row">'
            '<span class="cd-tip-pill">One leaf</span>'
            '<span class="cd-tip-pill">Good light</span>'
            '<span class="cd-tip-pill">Hold steady</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        tab_photo, tab_upload = st.tabs(["Take Photo", "Upload"])
        with tab_photo:
            camera_file = st.camera_input("Take a photo of a single plant leaf")
        with tab_upload:
            uploaded_file = st.file_uploader(
                "Upload a leaf photo (JPG or PNG, up to 200 MB)",
                type=ALLOWED_IMAGE_TYPES,
                accept_multiple_files=False,
            )

        if camera_file is not None:
            cam_bytes = camera_file.getvalue()
            cam_sig = f"{camera_file.name}:{len(cam_bytes)}"
            if st.session_state.get("last_camera_sig") != cam_sig:
                st.session_state["last_camera_sig"] = cam_sig
                st.session_state["active_mode"] = "camera"
                st.session_state["selected_sample_path"] = None
        elif st.session_state.get("active_mode") == "camera":
            st.session_state["last_camera_sig"] = None
            st.session_state["active_mode"] = None

        if uploaded_file is not None:
            up_bytes = uploaded_file.getvalue()
            up_sig = f"{uploaded_file.name}:{len(up_bytes)}"
            if st.session_state.get("last_upload_sig") != up_sig:
                st.session_state["last_upload_sig"] = up_sig
                st.session_state["active_mode"] = "upload"
                st.session_state["selected_sample_path"] = None
        elif st.session_state.get("active_mode") == "upload":
            st.session_state["last_upload_sig"] = None
            st.session_state["active_mode"] = None

        active_mode = st.session_state.get("active_mode")
        if active_mode == "camera" and camera_file is not None:
            active_bytes = camera_file.getvalue()
            active_name = "Camera photo"
        elif active_mode == "upload" and uploaded_file is not None:
            active_bytes = uploaded_file.getvalue()
            active_name = uploaded_file.name
        elif active_mode == "sample" and st.session_state.get("selected_sample_path"):
            sp = Path(st.session_state["selected_sample_path"])
            if sp.exists():
                active_bytes = sp.read_bytes()
                active_name = SAMPLE_DISPLAY_NAMES.get(sp.name, sp.name)

        preview_image: Optional[Image.Image] = None
        decode_error: Optional[str] = None

        if active_bytes is not None:
            preview_image, decode_error = decode_image_bytes(active_bytes)
            if preview_image is not None:
                st.image(preview_image, caption=f"Leaf preview: {active_name}", width=320)
            else:
                render_state_card(
                    variant="red",
                    icon_svg=SVG_ICON_RED_ALERT,
                    title="Unreadable or corrupt file",
                    body_html=html.escape(decode_error or "Please upload a valid JPG or PNG leaf photo."),
                )

    # 4 & 5. Result card + side-by-side action cards (or state card)
    if active_bytes is not None and decode_error is None:
        if model_status != "ready":
            with st.container(border=True):
                render_state_card(
                    variant="amber" if model_status == "missing" else "red",
                    icon_svg=SVG_ICON_MODEL,
                    title="Model unavailable",
                    body_html=html.escape(model_detail),
                )
        elif not labels:
            with st.container(border=True):
                render_state_card(
                    variant="red",
                    icon_svg=SVG_ICON_RED_ALERT,
                    title="Class labels missing",
                    body_html="Could not load class names from <code>models/labels.json</code>.",
                )
        else:
            model, load_error = load_model_lazily(str(FINAL_MODEL_PATH))
            if model is None:
                with st.container(border=True):
                    render_state_card(
                        variant="red",
                        icon_svg=SVG_ICON_MODEL,
                        title="Model loading failed",
                        body_html=html.escape(load_error or "Could not load MobileNetV2 model."),
                    )
            else:
                try:
                    t0 = time.perf_counter()
                    model_mtime = str(FINAL_MODEL_PATH.stat().st_mtime)
                    with st.spinner("Analyzing leaf photo..."):
                        predictions = predict_cached(
                            file_bytes=active_bytes,
                            model_cache_key=f"{FINAL_MODEL_PATH}:{model_mtime}",
                            _model=model,
                            _labels=labels,
                            top_k=3,
                        )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if active_mode == "sample" and st.session_state.get("selected_sample_path"):
                        sample_filename = Path(st.session_state["selected_sample_path"]).name
                        sample_conf_cache[sample_filename] = predictions[0][1]

                    render_diagnosis_and_action_cards(
                        preview_image=preview_image,
                        active_name=active_name or "Uploaded leaf",
                        predictions=predictions,
                        measures_payload=measures_payload,
                        elapsed_ms=elapsed_ms,
                    )
                except Exception:
                    with st.container(border=True):
                        render_state_card(
                            variant="red",
                            icon_svg=SVG_ICON_RED_ALERT,
                            title="Prediction failed",
                            body_html="Could not process this image. Please try another JPG or PNG leaf photo.",
                        )

    # 6. "Try a sample" row of 3 product-style cards
    samples = list_bundled_samples()
    if samples:
        render_samples_section(samples, sample_conf_cache)

    # 7. Footer
    render_footer(
        model_status=model_status,
        model_detail=model_detail,
        history=history,
        reviewed=bool(measures_payload.get("reviewed", False)),
    )


if __name__ == "__main__":
    main()
