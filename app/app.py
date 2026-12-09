"""Hardened Streamlit web app for plant leaf disease recognition and IPM guidance."""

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
MEASURES_PATH = DATA_DIR / "disease_measures.json"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png"]
NON_LEAF_THRESHOLD = 0.40
CONFIDENCE_THRESHOLD = 0.60

SAMPLE_DISPLAY_NAMES = {
    "apple_healthy.jpg": "Apple — Healthy",
    "tomato_late_blight.jpg": "Tomato — Late Blight",
    "corn_common_rust.jpg": "Corn — Common Rust",
}

PATHOGEN_BADGE_COLORS = {
    "fungal": ("#FFF3E0", "#E65100"),
    "bacterial": ("#FCE4EC", "#AD1457"),
    "viral": ("#F3E5F5", "#6A1B9A"),
    "pest": ("#FFF8E1", "#F57F17"),
    "healthy": ("#E8F5E9", "#2E7D32"),
}

SEVERITY_BADGE_COLORS = {
    "low": ("#E8F5E9", "#2E7D32"),
    "medium": ("#FFF8E1", "#EF6C00"),
    "high": ("#FFEBEE", "#C62828"),
}


def check_model_artifact(model_path: Path) -> Tuple[str, str]:
    """Fast pre-flight check of the model file without importing TensorFlow.

    Returns (status, detail) where status is 'ready', 'missing', or 'corrupt'.
    """
    if not model_path.exists():
        return (
            "missing",
            f"Model file not found at `models/{model_path.name}`. Training may still be running.",
        )
    try:
        if model_path.stat().st_size == 0:
            return ("corrupt", f"Model file `models/{model_path.name}` is empty (0 bytes).")
        if model_path.suffix == ".keras":
            if not zipfile.is_zipfile(model_path):
                return (
                    "corrupt",
                    f"Model file `models/{model_path.name}` is not a valid `.keras` archive.",
                )
            with zipfile.ZipFile(model_path, "r") as zf:
                names = set(zf.namelist())
                if "config.json" not in names:
                    return (
                        "corrupt",
                        f"Model archive `models/{model_path.name}` is missing `config.json`.",
                    )
    except OSError as exc:
        return ("corrupt", f"Unable to read model file `models/{model_path.name}`: {exc}")
    return ("ready", f"Ready (`{model_path.name}`)")


@st.cache_resource(show_spinner="Loading MobileNetV2 model (first inference only)...")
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
            f"Failed to load model from `models/{path.name}` ({type(exc).__name__}). "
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


def decode_image_bytes(raw_bytes: bytes) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Decode and fully validate uploaded image bytes into an upright RGB PIL Image."""
    if not raw_bytes:
        return None, "Uploaded file is empty. Please choose a valid JPG or PNG leaf photo."

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        # Force full bitstream decoding so truncated files fail immediately here.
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
    _ = model_cache_key  # Included in cache key so updated model files invalidate stale predictions.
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


def _badge_html(label: str, value: str, colors: Dict[str, Tuple[str, str]]) -> str:
    bg, fg = colors.get(value.lower(), ("#ECEFF1", "#37474F"))
    return (
        f'<span style="display:inline-block;padding:0.2rem 0.65rem;border-radius:999px;'
        f'background-color:{bg};color:{fg};font-weight:600;font-size:0.85rem;">'
        f"{label}: {value.title()}</span>"
    )


def list_bundled_samples() -> List[Path]:
    """Return up to 3 bundled sample leaf images from app/samples/."""
    if not SAMPLES_DIR.is_dir():
        return []
    files = [
        p for p in sorted(SAMPLES_DIR.iterdir())
        if p.is_file() and p.suffix.lstrip(".").lower() in ALLOWED_IMAGE_TYPES
    ]
    return files[:3]


def render_sidebar(model_status: str, model_detail: str) -> None:
    """Render sidebar metadata with project title, dataset info, and model status."""
    with st.sidebar:
        st.title("🌿 Plant Disease Detector")
        st.caption("MobileNetV2 Transfer Learning")
        st.divider()

        st.subheader("Dataset Info")
        st.markdown(
            f"- **Dataset:** PlantVillage (RGB)\n"
            f"- **Classes:** {NUM_CLASSES} across 14 crops"
        )
        st.divider()

        st.subheader("Model Status")
        if model_status == "ready":
            st.success(model_detail)
        elif model_status == "missing":
            st.warning(model_detail)
        else:
            st.error(model_detail)


def render_top_predictions(predictions: List[Tuple[str, float]], elapsed_ms: float) -> None:
    """Render top-3 predictions with horizontal confidence bars."""
    st.subheader("Prediction Result (Top 3)")
    with st.container(border=True):
        for rank, (class_name, confidence) in enumerate(predictions, start=1):
            pct = confidence * 100.0
            prefix = "🥇" if rank == 1 else ("🥈" if rank == 2 else "🥉")
            st.markdown(f"{prefix} **{rank}. {class_name}** — `{pct:.1f}%`")
            st.progress(min(max(confidence, 0.0), 1.0))
        st.caption(f"Response time: {elapsed_ms:.0f} ms (re-uploads served from byte cache)")


def render_measures_or_advisory(
    top_class: str,
    top_confidence: float,
    measures_payload: Dict[str, Any],
) -> None:
    """Render non-leaf card (<40%), low-confidence advisory (<60%), or IPM measures (>=60%)."""
    st.subheader("Treatment & Prevention Measures")

    if top_confidence < NON_LEAF_THRESHOLD:
        with st.container(border=True):
            st.error(
                f"**Not a Recognizable Leaf Photo** (top confidence: `{top_confidence * 100:.1f}%` < 40.0%)\n\n"
                "This image does not resemble any supported plant leaf class closely enough to diagnose."
            )
            st.markdown(
                "**Shooting Tips for Accurate Detection:**\n"
                "- Place **one single leaf** flat and centered so it fills most of the frame.\n"
                "- Shoot in **even, bright natural daylight** without harsh shadows or glare.\n"
                "- Use a **plain, contrasting background** (paper, cloth, or clean surface).\n"
                "- Hold the camera steady so spots and leaf veins stay in sharp focus."
            )
        return

    if top_confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            f"**Low Confidence ({top_confidence * 100:.1f}% < 60.0%)**\n\n"
            "The model is not confident enough to recommend specific disease actions. "
            "Please try **re-shooting the affected leaf in even light** against a plain "
            "background, and **consult a local agri-expert before spending money on treatment**."
        )
        return

    entry = measures_payload.get("classes", {}).get(top_class)
    if entry is None:
        st.warning(f"No guidance entry found in `data/disease_measures.json` for `{top_class}`.")
        return

    with st.container(border=True):
        st.markdown(f"### {entry['disease_name']}")
        st.markdown(f"**Crop:** {entry['crop']}")

        badges = (
            _badge_html("Pathogen", entry["pathogen_type"], PATHOGEN_BADGE_COLORS)
            + "&nbsp;&nbsp;"
            + _badge_html("Severity", entry["severity"], SEVERITY_BADGE_COLORS)
        )
        st.markdown(badges, unsafe_allow_html=True)
        st.divider()

        st.markdown("**Immediate Measures (This Week)**")
        immediate_md = "\n".join(
            f"{idx}. {step}" for idx, step in enumerate(entry["immediate_measures"], start=1)
        )
        st.markdown(immediate_md)

        st.markdown("**Prevention Measures (Next Season)**")
        prevention_md = "\n".join(f"- {step}" for step in entry["prevention_measures"])
        st.markdown(prevention_md)

        if measures_payload.get("reviewed") is False:
            st.caption("Note: Agronomy guidance is pending human expert review (`reviewed: false`).")


def main() -> None:
    st.set_page_config(
        page_title="Plant Disease Recognition",
        page_icon="🌿",
        layout="wide",
    )

    # Fast pre-flight artifact check (<1 ms) keeps cold-start well under 15 seconds.
    model_status, model_detail = check_model_artifact(FINAL_MODEL_PATH)
    labels = load_labels(str(LABELS_PATH))
    measures_payload = load_disease_measures(str(MEASURES_PATH))

    render_sidebar(model_status=model_status, model_detail=model_detail)

    st.title("🌿 Plant Leaf Disease Recognition")
    st.write(
        "Upload a photo of a plant leaf to identify potential diseases across 38 PlantVillage "
        "classes and view immediate treatment and prevention guidance."
    )

    if model_status == "missing":
        st.warning(
            f"Trained model file not found at `models/{FINAL_MODEL_PATH.name}`. "
            "Training is still running or pending—the app is running safely without crashing."
        )
    elif model_status == "corrupt":
        st.error(model_detail)

    upload_col, result_col = st.columns([1, 1.3], gap="large")

    active_bytes: Optional[bytes] = None
    active_name: Optional[str] = None

    with upload_col:
        st.subheader("Upload Leaf Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf photo (JPG or PNG, up to 200 MB)",
            type=ALLOWED_IMAGE_TYPES,
            accept_multiple_files=False,
        )

        if uploaded_file is not None:
            upload_bytes = uploaded_file.getvalue()
            upload_sig = f"{uploaded_file.name}:{len(upload_bytes)}"
            if st.session_state.get("last_upload_sig") != upload_sig:
                st.session_state["last_upload_sig"] = upload_sig
                st.session_state["active_mode"] = "upload"
                st.session_state["selected_sample_path"] = None
        elif st.session_state.get("active_mode") == "upload":
            st.session_state["last_upload_sig"] = None
            st.session_state["active_mode"] = None

        samples = list_bundled_samples()
        if samples:
            with st.expander("Try a sample", expanded=False):
                for sample_path in samples:
                    label = SAMPLE_DISPLAY_NAMES.get(sample_path.name, sample_path.stem)
                    thumb_col, action_col = st.columns([1, 2.2])
                    with thumb_col:
                        st.image(str(sample_path), use_column_width=True)
                    with action_col:
                        st.markdown(f"**{label}**")
                        if st.button("Use sample", key=f"use_{sample_path.name}"):
                            st.session_state["selected_sample_path"] = str(sample_path)
                            st.session_state["active_mode"] = "sample"

        active_mode = st.session_state.get("active_mode")
        if active_mode == "upload" and uploaded_file is not None:
            active_bytes = uploaded_file.getvalue()
            active_name = uploaded_file.name
        elif active_mode == "sample" and st.session_state.get("selected_sample_path"):
            sample_path = Path(st.session_state["selected_sample_path"])
            if sample_path.exists():
                active_bytes = sample_path.read_bytes()
                active_name = f"Sample: {SAMPLE_DISPLAY_NAMES.get(sample_path.name, sample_path.name)}"

        preview_image: Optional[Image.Image] = None
        decode_error: Optional[str] = None

        if active_bytes is not None:
            preview_image, decode_error = decode_image_bytes(active_bytes)
            if preview_image is not None:
                st.image(
                    preview_image,
                    caption=f"Uploaded Preview: {active_name}",
                    use_column_width=True,
                )
            else:
                st.error(f"**Corrupt or Unreadable Image**\n\n{decode_error}")
        else:
            st.info("Upload a JPG/PNG leaf image or open **Try a sample** above.")

    with result_col:
        if active_bytes is None:
            st.subheader("Prediction Result")
            with st.container(border=True):
                st.caption("Top-3 predictions and confidence bars will appear here after upload.")
            st.subheader("Treatment & Prevention Measures")
            with st.container(border=True):
                st.caption(
                    "Disease details, immediate measures, and next-season prevention steps "
                    "will appear here after prediction."
                )
        elif decode_error is not None:
            st.subheader("Prediction Result")
            with st.container(border=True):
                st.warning("Prediction skipped because the uploaded file could not be decoded as an image.")
        elif model_status != "ready":
            st.subheader("Prediction Result")
            with st.container(border=True):
                st.warning(model_detail)
        elif not labels:
            st.subheader("Prediction Result")
            with st.container(border=True):
                st.error("Class labels file (`models/labels.json`) is missing or invalid.")
        else:
            model, load_error = load_model_lazily(str(FINAL_MODEL_PATH))
            if model is None:
                st.subheader("Prediction Result")
                with st.container(border=True):
                    st.error(load_error or "Model could not be loaded.")
            else:
                try:
                    t0 = time.perf_counter()
                    model_mtime = str(FINAL_MODEL_PATH.stat().st_mtime)
                    with st.spinner("Running MobileNetV2 inference..."):
                        top_predictions = predict_cached(
                            file_bytes=active_bytes,
                            model_cache_key=f"{FINAL_MODEL_PATH}:{model_mtime}",
                            _model=model,
                            _labels=labels,
                            top_k=3,
                        )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    render_top_predictions(top_predictions, elapsed_ms=elapsed_ms)
                    top_class, top_confidence = top_predictions[0]
                    render_measures_or_advisory(top_class, top_confidence, measures_payload)
                except Exception:
                    st.subheader("Prediction Result")
                    with st.container(border=True):
                        st.error(
                            "Prediction failed while processing this image. Please try another "
                            "valid JPG or PNG leaf photo."
                        )


if __name__ == "__main__":
    main()
