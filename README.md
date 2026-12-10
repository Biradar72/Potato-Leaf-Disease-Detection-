# 🥔 PotatoScan — Potato Leaf Disease Detection

A deep learning pipeline to detect potato leaf diseases from images using PyTorch transfer learning, with a Streamlit web app for real-time diagnosis.

---

## Detected Diseases

| Class | Disease | Pathogen | Severity |
|---|---|---|---|
| 🟡 | Early Blight | *Alternaria solani* | Moderate |
| 🔴 | Late Blight | *Phytophthora infestans* | Critical |
| 🌿 | Healthy | — | None |

---

## Project Structure

```
potato_disease/
├── app.py                  # Streamlit web app
├── train.py                # Training script
├── evaluate.py             # Evaluation + confusion matrix
├── requirements.txt        # Python dependencies
│
├── models/
│   ├── model.py            # EfficientNet / ResNet / MobileNet backbones
│   ├── best_model.pth      # Saved after training
│   └── training_history.csv
│
├── utils/
│   ├── dataset.py          # Dataset, augmentation, DataLoaders
│   └── predict.py          # Inference + Grad-CAM
│
└── data/
    ├── train/
    │   ├── Potato___Early_blight/
    │   ├── Potato___Late_blight/
    │   └── Potato___healthy/
    └── val/
        ├── Potato___Early_blight/
        ├── Potato___Late_blight/
        └── Potato___healthy/
```

---

## Setup

### 1. Clone / download this project

```bash
cd potato_disease
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Get the **PlantVillage Dataset** from Kaggle:
👉 https://www.kaggle.com/datasets/emmarex/plantdisease

Extract and organise it as shown in the folder structure above. Only the three potato classes are needed.

**Tip:** Use an 80/20 train/val split.

---

## Training

```bash
# Default: EfficientNet-B3, 30 epochs
python train.py

# Full options:
python train.py \
  --backbone efficientnet_b3 \   # or resnet50 / mobilenet_v3
  --epochs 30 \
  --batch_size 32 \
  --lr 3e-4 \
  --patience 7 \
  --data_dir data

# Fine-tune head only (faster, less data required):
python train.py --freeze_backbone

# Resume from checkpoint:
python train.py --resume models/last_model.pth
```

Training saves:
- `models/best_model.pth` — best validation accuracy checkpoint
- `models/last_model.pth` — final epoch checkpoint
- `models/training_history.csv` — loss/accuracy per epoch

---

## Evaluation

```bash
python evaluate.py --checkpoint models/best_model.pth
```

Prints precision, recall, F1 per class and saves `models/confusion_matrix.png`.

---

## Streamlit App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

**App features:**
- 🔍 **Diagnose** — Upload any leaf photo → instant prediction + confidence bar + disease info
- 📊 **Dashboard** — Interactive training history charts (accuracy, loss, LR)
- 🔬 **Grad-CAM** — Visual heatmap showing which leaf regions influenced the prediction
- ℹ️ **About** — Architecture and usage details

---

## Expected Performance (PlantVillage)

| Backbone | Val Accuracy | Params |
|---|---|---|
| EfficientNet-B3 | ~98–99% | 12M |
| ResNet-50 | ~97–98% | 25M |
| MobileNetV3-Large | ~96–97% | 5M |

Results may vary depending on dataset split and augmentation settings.

---

## Tech Stack

- **PyTorch** — model training and inference
- **TorchVision** — pretrained backbones
- **Albumentations** — image augmentation
- **Streamlit** — web interface
- **Plotly** — interactive charts
- **OpenCV** — Grad-CAM overlay rendering
- **scikit-learn** — evaluation metrics

---

> Always verify AI diagnoses with a qualified agronomist before applying treatments.
