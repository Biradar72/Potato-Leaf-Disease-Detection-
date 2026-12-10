# PotatoScan — Potato Leaf Disease Detection

## Overview

Potato crops are vulnerable to foliar diseases—most notably **Early Blight** and **Late Blight**—which can significantly reduce tuber yield and quality if not identified early. Manual visual inspection across large fields is time-consuming and prone to misdiagnosis between visually similar leaf lesions.

**PotatoScan** is an applied computer vision project that classifies potato leaf photographs into three categories (**Early Blight**, **Late Blight**, and **Healthy**) and provides visual interpretability through **Grad-CAM** attention maps.

---

## Target Classes

| Class | Causal Pathogen | Characteristics |
| --- | --- | --- |
| **Early Blight** | *Alternaria solani* (fungus) | Dark brown concentric ring lesions on older leaves, often surrounded by a yellow chlorotic halo. |
| **Late Blight** | *Phytophthora infestans* (oomycete) | Water-soaked pale-to-dark lesions capable of rapid tissue collapse under humid conditions. |
| **Healthy** | None | Uniform green foliage without necrotic or blight lesions. |

---

## Theoretical Methodology

### 1. Image Preprocessing & Data Augmentation
Input images from the potato foliage subset of the **PlantVillage** dataset (1,721 training images and 431 validation images) are converted to RGB, resized to **224 × 224** pixels, and normalized using ImageNet channel means and standard deviations. During training, geometric and photometric augmentations (random resized cropping, horizontal/vertical flips, rotation, color jitter, Gaussian blur, noise, and coarse dropout) expose the classifier to varied leaf orientations and lighting conditions.

### 2. Transfer Learning with Convolutional Neural Networks
Instead of training deep convolutional layers from scratch on a relatively small agricultural dataset, PotatoScan applies **transfer learning** from a pretrained **MobileNetV3-Large** convolutional backbone. Pretrained early and intermediate layers act as general edge, texture, and shape extractors, while a custom classification head (Dropout + Linear + ReLU + Dropout + Linear) maps extracted visual features to the three target classes.

### 3. Handling Class Imbalance
Because healthy leaf samples are underrepresented compared to blight samples (121 healthy vs. 800 Early Blight and 800 Late Blight training images), training uses **inverse-frequency class weights** inside Cross-Entropy Loss with label smoothing (`0.1`). This penalizes minority-class misclassifications proportionally higher and prevents the model from biasing toward majority classes.

### 4. Visual Explainability via Grad-CAM
To make predictions interpretable rather than opaque, **Gradient-weighted Class Activation Mapping (Grad-CAM)** captures forward feature activations and backward class gradients at the final convolutional layer. Global average pooling of the gradients weights each feature map to highlight the exact leaf regions (such as lesion borders) that drove the predicted class.

---

## Validation Performance

Evaluated on 431 held-out validation images:
- **Overall Accuracy:** 99.30%
- **Weighted F1-Score:** 0.9932
- **Per-Class F1:** Early Blight `1.0000` · Late Blight `0.9924` · Healthy `0.9538`

---

## Disclaimer

PotatoScan is an educational machine learning and computer vision project trained on controlled dataset imagery. Always verify automated predictions with a qualified agronomist before making crop treatment decisions.
