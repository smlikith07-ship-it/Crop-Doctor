# Plant Disease Recognition Web App

A Streamlit + TensorFlow/Keras (MobileNetV2) web application for identifying plant leaf diseases across 38 PlantVillage classes with treatment and prevention guidance.

## Setup (Python 3.10)

1. Create and activate a Python 3.10 virtual environment:
   ```bash
   python -m venv venv
   # Windows PowerShell:
   venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source venv/bin/activate
   ```

2. Install pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Verify the environment:
   ```bash
   python -c "import sys, tensorflow as tf; print(sys.version); print(tf.__version__)"
   ```
