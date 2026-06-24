# Lung Cancer Detection

AI-powered lung CT cancer classification built in the same structure as the shared brain-tumor FastAPI project, but converted for the IQ-OTH/NCCD lung cancer dataset.

The app predicts **Benign**, **Malignant**, or **Normal** from a lung CT image and provides explainable AI outputs:

- Grad-CAM heatmap
- Grad-CAM overlay
- Enhanced lung-window view
- Pseudo-histology color view (derived visualization only, not biopsy histology)
- Edge / contour view
- Probability breakdown and confidence badge
- PDF report download
- Unknown/non-CT image rejection

> Medical disclaimer: this project is for education/research only and is not a substitute for professional diagnosis.

---

## Dataset

Kaggle dataset used:

https://www.kaggle.com/datasets/adityamahimkar/iqothnccd-lung-cancer-dataset

Expected local structure:

```text
data/
├── Test cases/
└── The IQ-OTHNCCD lung cancer dataset/
    └── The IQ-OTHNCCD lung cancer dataset/
        ├── Bengin cases/
        ├── Malignant cases/
        └── Normal cases/
```

The training script automatically handles the original dataset spelling **Bengin cases** and maps it to **Benign**.

If you want to download with Kaggle API:

```bash
python downloaddata.py
```

---

## Project Structure

```text
├── app.py                         # Run this file: python app.py
├── train_model.py                 # Trains lung CT EfficientNet model
├── downloaddata.py                # Optional Kaggle downloader
├── app/
│   ├── main.py                    # FastAPI routes
│   ├── predictor.py               # EfficientNet inference + Grad-CAM + unknown rejection
│   ├── report.py                  # PDF report generator
│   ├── static/
│   │   ├── css/style.css
│   │   ├── js/main.js
│   │   └── uploads/
│   └── templates/index.html
├── ml_model/
│   └── lung_cancer_efficientnet.pth   # Created after training
├── data/                          # Your dataset folder
└── requirements.txt
```

---

## Local Setup

### 1. Create virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 2. Install requirements

```bash
pip install -r requirements.txt
```

### 3. Train the model

Make sure the Kaggle dataset is inside `data/`, then run:

```bash
python train_model.py --epochs 12 --batch-size 16
```

For faster testing on CPU you can start with fewer epochs:

```bash
python train_model.py --epochs 3 --batch-size 8
```

The trained model is saved to:

```text
ml_model/lung_cancer_efficientnet.pth
```

### 4. Run the app

```bash
python app.py
```

Open:

```text
http://localhost:8000
```

---

## Unknown Image Warning

If someone uploads a random photo, screenshot, drawing, or image that does not match the trained CT-scan dataset type, the app returns:

```text
Unknown image not accepted
```

The rejection uses:

1. CT/grayscale image pre-checks
2. Confidence and entropy checks
3. Optional feature-centroid distance saved during training

This helps prevent the model from forcing a lung-cancer prediction on unrelated images.

---

## Model

- Backbone: EfficientNet-B0
- Classes: Benign, Malignant, Normal
- Loss: CrossEntropyLoss with label smoothing
- Optimizer: AdamW
- Sampling: WeightedRandomSampler for class imbalance
- Explainability: custom Grad-CAM implementation
- OOD/unknown detection: CT heuristics + feature centroid distance

---

## Notes About the Extra Views

The **pseudo-histology color view** and **edge/contour view** are generated from the uploaded CT image. They are intended to make CT regions easier to inspect visually. They are **not** true histopathology and cannot replace biopsy or pathology results.
