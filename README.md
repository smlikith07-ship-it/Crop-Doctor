# Plant Leaf Disease Recognition & Action Advisor

Crop disease destroys yields within days when growers cannot tell early fungal blights from bacterial spots or nutrient stress in time. This web app lets anyone upload a smartphone photo of a plant leaf, identifies the likely condition across **38 PlantVillage classes (14 crops)** in milliseconds using a **MobileNetV2** transfer-learning model (`95.45%` validation accuracy, `99.45%` top-3 accuracy), and surfaces immediate this-week treatment steps alongside next-season prevention habits—with built-in confidence guardrails so uncertain or non-leaf photos never trigger misleading advice.

![Measures Card Screenshot](notebooks/measures_card.png)

---

## Architecture

1. **Upload & Validation (`app/app.py`):** Accepts JPG/PNG photos (up to 200 MB) or 1-click bundled samples (`app/samples/`), enforces strict full-bitstream decoding (`ImageFile.LOAD_TRUNCATED_IMAGES = False`) with EXIF orientation correction, and converts images to RGB.
2. **Preprocess (`src/data_pipeline.py` / `app/app.py`):** Resizes each image to `224×224` (`BILINEAR`) and normalizes pixels to `[0, 1]` (`float32`, no augmentation at inference).
3. **MobileNetV2 Transfer Learning (`src/model.py`):** Maps `[0, 1]` inputs to `[-1, 1]` via an embedded `Rescaling(2.0, offset=-1.0)` layer, extracts features using a frozen ImageNet `MobileNetV2` backbone (`2,257,984` non-trainable params), and classifies through `GlobalAveragePooling2D → Dropout(0.3) → Dense(38, softmax)` (`48,678` trainable params). Model loading is deferred until the first inference and cached via `@st.cache_resource`; predictions are cached via `@st.cache_data` keyed on raw file bytes.
4. **Measures Card & Guardrails (`data/disease_measures.json`):** Maps the top-1 class index via `models/labels.json`:
   - `< 40%` confidence: displays a **Not a Recognizable Leaf Photo** card with shooting tips.
   - `40%–60%` confidence: displays a yellow **Low Confidence Advisory** recommending re-shooting in even light and consulting a local agri-expert.
   - `≥ 60%` confidence: displays the IPM **Measures Card** (disease name, crop, pathogen badge, severity tag, 3 numbered immediate measures, and 2 prevention measures).

---

## Setup and Run (Python 3.10)

```bash
python3.10 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

*(On Linux/macOS, replace `venv\Scripts\activate` with `source venv/bin/activate`.)*

> **Netlify deployment note:** Netlify builds the separate Vite frontend in `web/` with Node.js 22 and `npm run build`, then publishes `web/dist/`. The frontend bundles `web/crop-doctor.onnx` and runs it in the browser; the deployment does not need Python. The Streamlit command above is for running the Python app locally.

After replacing `models/final_model.keras`, regenerate the bundled model from the repository root in a separate Linux Python 3.11 environment:

```bash
python -m pip install tensorflow-cpu==2.15.1 h5py==3.16.0 onnx==1.17.0 tf2onnx==1.17.0
python web/export-model.py
```

---

## Model Card

Metrics below are read directly from [`models/history.json`](models/history.json) on the held-out validation split (`data/val`):

| Metric / Attribute | Value |
| :--- | :--- |
| **Backbone** | MobileNetV2 (`weights="imagenet"`, frozen backbone) |
| **Input Resolution** | `224 × 224 × 3` RGB |
| **Dataset Source** | Kaggle PlantVillage (`abdallahalidev/plantvillage-dataset`, RGB `color` subset: 54,305 images, stratified 80/20 split `seed=42`) |
| **Classes** | `38` classes across `14` crops |
| **Validation Samples** | `10,861` |
| **Validation Accuracy (Top-1)** | **`95.45%`** (`0.954516`) |
| **Validation Accuracy (Top-3)** | **`99.45%`** (`0.994476`) |

---

## Known Limitations

- **Lab-Condition Dataset:** PlantVillage images were captured as single detached leaves on uniform studio backgrounds; real-world field photos with cluttered backgrounds, shadows, or multiple overlapping leaves can experience domain-shift accuracy drops.
- **Confidence Thresholds:** By design, predictions under `40%` are rejected as unrecognizable leaf photos and predictions under `60%` withhold specific treatments behind an advisory warning; borderline early-stage lesions on the same crop (e.g., Tomato *Early Blight* vs. *Target Spot*) can still overlap.
- **Agronomy Content Needs Expert Review (`"reviewed": false`):**

> **WARNING — UNREVIEWED AGRONOMY CONTENT (`"reviewed": false`):**  
> All treatment and prevention entries in [`data/disease_measures.json`](data/disease_measures.json) carry the top-level flag `"reviewed": false`. This content is derived from general university extension IPM practices for hackathon demonstration only and **must be reviewed, localized, and approved by a qualified human agronomist or agricultural extension specialist before any public or farmer-facing use.**

---

## Roadmap

1. **Real Field Photos:** Fine-tune on in-field leaf datasets (e.g., PlantDoc) with background-robust augmentation to close the lab-to-field domain gap.
2. **Local-Language Voice Output:** Translate `data/disease_measures.json` and add text-to-speech audio playback so growers can hear immediate field steps in their native language.
3. **Offline TFLite Export:** Quantize `models/final_model.keras` to TensorFlow Lite for instant, zero-connectivity smartphone inference in rural areas.
