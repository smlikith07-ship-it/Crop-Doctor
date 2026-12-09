# 3-Minute Hackathon Demo Script

**Live App URL:** `http://localhost:8501`  
**Pre-Demo Checklist:** Open `http://localhost:8501`, click **Use sample** on `Tomato — Late Blight` once backstage so TensorFlow (`final_model.keras`) is warm in memory, then clear/reset or have `app/samples/tomato_late_blight.jpg` (and `non_leaf.png` if showing guardrails) ready.

---

## Timed Beats (3:00 Total)

### 0:00 – 0:20 | Problem: Crop Losses & Late Diagnosis
- **Action:** Stay on the landing screen (`Plant Leaf Disease Recognition`) with the sidebar visible (`PlantVillage (RGB)`, `38 across 14 crops`, `Ready (final_model.keras)`).
- **Say:**  
  > "Smallholder farmers lose huge shares of their harvest every season simply because fungal, bacterial, and viral leaf diseases look nearly identical in their early stages—and by the time an agronomist visits, late blight can wipe out a tomato field in days. We built an instant leaf triage tool that turns a phone photo into both a diagnosis and a concrete this-week action plan."

### 0:20 – 0:50 | Live Upload of a Diseased Leaf
- **Action:** Upload `app/samples/tomato_late_blight.jpg` via **Browse files** (or click **Use sample → Tomato — Late Blight** inside **Try a sample**). Point to the preview and the **Prediction Result (Top 3)** bars.
- **Say:**  
  > "Let's test a real diseased tomato leaf. As soon as I upload the photo, the app validates the image, resizes it to `224×224` RGB, runs MobileNetV2 inference, and returns the top-3 confidence bars in under a second: **Tomato – Late Blight at 95.8%**, followed by Early Blight at 2.2% and Leaf Mold at 1.5%. And because predictions are cached by file bytes, re-uploads return in ~3 milliseconds."

### 0:50 – 1:30 | Walkthrough of the Measures Card (This Week & Next Season)
- **Action:** Scroll/point directly to the **Treatment & Prevention Measures** card below the predictions.
- **Say:**  
  > "A label alone doesn't save a crop, so below the prediction we render an Integrated Pest Management card from `data/disease_measures.json`. At the top, the farmer immediately sees the crop (**Tomato**), a **Pathogen: Fungal** badge, and **Severity: High**—signaling urgency. Then we separate **Immediate Measures (This Week)**—three concrete steps like bagging infected stems, applying an extension-recommended protectant fungicide, and halting overhead watering—from **Prevention Measures (Next Season)** like planting resistant cultivars such as Mountain Magic or Defiant."

### 1:30 – 2:10 | How It Works: Transfer Learning, 38 Classes & Validation Accuracy
- **Action:** Briefly gesture to the sidebar (`38 across 14 crops`) or show `notebooks/confusion_matrix.png` / README Model Card if open in another tab.
- **Say:**  
  > "Under the hood, we split the **54,305-image PlantVillage RGB dataset** across **38 classes and 14 crops** into a stratified 80/20 split (`43,444` train, `10,861` validation, fixed seed 42). We used **MobileNetV2** pretrained on ImageNet as a frozen feature extractor—`2.26M` frozen weights—and trained a lightweight `48,678`-parameter classification head (`GlobalAveragePooling2D → Dropout 0.3 → Dense 38 softmax`). On all `10,861` held-out validation images, the model hits **95.45% top-1 accuracy** and **99.45% top-3 accuracy**."

### 2:10 – 2:40 | What We Handled: Thresholds, Non-Leaf Images & Review Flag
- **Action:** Optionally upload a non-leaf photo (or point to the card footer / guardrail logic) to highlight the safety layers.
- **Say:**  
  > "Because wrong agricultural advice costs farmers money, we hardened three failure paths so the app never crashes or hallucinates certainty:
  > 1. Below **40%** confidence, we reject non-leaf images with a **Not a Recognizable Leaf Photo** card and shooting tips.
  > 2. Between **40% and 60%**, we withhold treatment steps and show a yellow advisory asking the user to re-shoot in even light and consult a local agri-expert before spending money.
  > 3. Corrupt or truncated uploads fail gracefully with zero tracebacks—and all 38 IPM entries carry a `reviewed: false` flag reminding users that human agronomist sign-off is required before public deployment."

### 2:40 – 3:00 | Roadmap
- **Action:** Return to the clean app view for closing.
- **Say:**  
  > "Next after this 6-hour sprint, we have three clear priorities: fine-tuning on real-world field photos like PlantDoc to handle cluttered backgrounds, adding local-language voice output so non-readers can hear the action steps, and exporting `final_model.keras` to quantized TFLite for completely offline mobile diagnosis in rural areas. Thank you—happy to take your questions."

---

## Expected Judge Questions & Crisp Answers

### 1. Why did you choose MobileNetV2?
- **Crisp Answer:**  
  > "For a 6-hour hackathon targeting rural accessibility, MobileNetV2 gives us the best accuracy-to-footprint ratio. Keeping the ImageNet backbone frozen left only **48,678 trainable parameters** (`~9.7 MB` saved `.keras` model), which converged to **95.45% validation accuracy** quickly, runs inference in under a second on a standard laptop CPU, and exports cleanly to **TensorFlow Lite** for offline smartphones later."

### 2. What happens when someone uploads real field photos instead of lab photos?
- **Crisp Answer:**  
  > "PlantVillage is shot on uniform studio backgrounds, so messy field backgrounds, shadows, or multiple leaves cause domain shift and drop model confidence. Instead of blindly prescribing chemicals on a noisy photo, our UI gates predictions: under **40%** confidence triggers a **Not a Recognizable Leaf Photo** card with framing/lighting tips, and **40%–60%** triggers a yellow advisory to re-shoot and consult a local agri-expert. Fine-tuning on in-field datasets like PlantDoc is #1 on our roadmap."

### 3. How do you know the treatment measures are right?
- **Crisp Answer:**  
  > "Every entry in `data/disease_measures.json` is grounded in standard university extension Integrated Pest Management (IPM) practices—focusing on safe cultural actions like pruning, sanitation, crop rotation, and extension-approved protectants rather than risky dosage prescriptions. Equally important, we explicitly tagged the dataset **`"reviewed": false`** in the JSON, the UI card footer, and our README so it's transparent that a qualified human agronomist must review and localize the guidance before farmer-facing rollout."
