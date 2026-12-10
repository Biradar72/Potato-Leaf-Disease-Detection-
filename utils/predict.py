"""
Inference utilities — single image prediction with Grad-CAM visualisation.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.dataset import (
    CLASS_NAMES, DISPLAY_NAMES, NUM_CLASSES, get_inference_transforms
)
from models.model import build_model, load_checkpoint


# ── Disease metadata shown in the Streamlit UI ────────────────────────────────
DISEASE_INFO = {
    "Potato___Early_blight": {
        "display":     "Early Blight",
        "pathogen":    "Alternaria solani (fungus)",
        "severity":    "Moderate",
        "urgency":     "medium",
        "color":       "#D4A017",
        "emoji":       "🟡",
        "symptoms": [
            "Dark brown concentric ring lesions on older leaves",
            "Yellow halo (chlorosis) surrounding lesions",
            "Lesions may merge, causing leaf blight",
            "Premature defoliation in severe cases",
        ],
        "treatment": [
            "Apply fungicide (chlorothalonil or mancozeb) every 7–10 days",
            "Remove and destroy infected plant debris",
            "Improve air circulation by spacing plants properly",
            "Avoid overhead irrigation — use drip instead",
        ],
        "prevention": [
            "Use certified disease-free seed potatoes",
            "Rotate crops — avoid planting potatoes in same field for 2+ years",
            "Apply preventive fungicide at first signs of disease pressure",
        ],
        "natural_precautions": [
            "Prune affected lower leaves early and dispose of them away from the field (do not compost)",
            "Spread dry straw or organic mulch around plant bases to stop soil spores splashing onto leaves",
            "Mist foliage in early morning or evening with cold-pressed neem oil or potassium/sodium bicarbonate solution",
            "Use bio-control agents like Trichoderma viride or Bacillus subtilis to suppress fungal spread naturally",
            "Water at the root zone in the morning only so leaves stay dry throughout the day",
        ],
    },
    "Potato___Late_blight": {
        "display":     "Late Blight",
        "pathogen":    "Phytophthora infestans (oomycete)",
        "severity":    "Severe",
        "urgency":     "critical",
        "color":       "#C04A2B",
        "emoji":       "🔴",
        "symptoms": [
            "Water-soaked, pale green lesions that turn brown/black",
            "White fungal growth on underside of leaves in humid conditions",
            "Rapid tissue collapse and dark rotting",
            "Distinctive musty odour from infected tissue",
        ],
        "treatment": [
            "Apply systemic fungicide (metalaxyl, cymoxanil) immediately",
            "Remove and dispose of heavily infected plants away from field",
            "Increase plant spacing to reduce humidity around foliage",
            "Monitor weather — apply protectants before humid/wet periods",
        ],
        "prevention": [
            "Plant resistant varieties (e.g., Sarpo Mira, Defender)",
            "Use copper-based fungicide as protective spray",
            "Ensure good field drainage to prevent waterlogging",
            "Scout fields regularly, especially during wet weather",
        ],
        "natural_precautions": [
            "Immediately remove and destroy heavily blighted leaves or plants away from healthy rows (never compost)",
            "Avoid touching or pruning wet foliage; clean shears and hands between plants to stop spore transfer",
            "Stop overhead watering and improve drainage and spacing so humidity drops around the canopy",
            "Apply preventive botanical neem-garlic spray or organic-approved bio-fungicides on nearby healthy plants",
            "If tubers are mature, clear infected tops before harvesting so spores do not wash onto potatoes",
        ],
    },
    "Potato___healthy": {
        "display":     "Healthy Leaf",
        "pathogen":    "None detected",
        "severity":    "None",
        "urgency":     "low",
        "color":       "#4E8B3F",
        "emoji":       "🌿",
        "symptoms":    ["No disease symptoms detected"],
        "treatment":   ["No treatment required"],
        "prevention": [
            "Continue regular scouting every 5–7 days",
            "Maintain balanced fertilisation and proper irrigation",
            "Keep records for field history and rotation planning",
        ],
        "natural_precautions": [
            "Keep watering at the soil level in the morning rather than wetting foliage",
            "Maintain organic straw mulch to shield lower leaves from rain-splashed soil",
            "Strengthen natural plant resilience with well-aged compost and balanced potassium nutrition",
            "Inspect the undersides of lower leaves weekly after humid or rainy days",
        ],
    },
}


def build_ai_guidance(pred_class: str, confidence: float, probs_map: dict) -> dict:
    """Generate confidence-aware natural precaution guidance from prediction outputs."""
    info = DISEASE_INFO[pred_class]
    sorted_probs = sorted(probs_map.items(), key=lambda x: x[1], reverse=True)
    second_label, second_prob = sorted_probs[1] if len(sorted_probs) > 1 else ("", 0.0)
    margin = confidence - second_prob

    if confidence >= 0.90 and margin >= 0.30:
        tier = "High Confidence"
        conf_note = f"Strong visual match ({confidence * 100:.1f}%) for {info['display']}."
    elif confidence >= 0.70:
        tier = "Moderate Confidence"
        conf_note = (
            f"Likely {info['display']} ({confidence * 100:.1f}%), with some visual overlap "
            f"with {second_label} ({second_prob * 100:.1f}%)."
        )
    else:
        tier = "Uncertain — Inspect Closely"
        conf_note = (
            f"Borderline prediction ({confidence * 100:.1f}% {info['display']} vs. "
            f"{second_prob * 100:.1f}% {second_label}). Retake a clear close-up in even daylight."
        )

    if pred_class == "Potato___Late_blight":
        summary = (
            f"{conf_note} Late Blight spreads rapidly in cool, damp weather—act promptly with "
            "natural isolation, dry-canopy airflow, and protective sanitation."
        )
    elif pred_class == "Potato___Early_blight":
        summary = (
            f"{conf_note} Focus on pruning affected lower foliage, mulching soil to block spore splash, "
            "and applying organic neem or bio-control sprays."
        )
    else:
        summary = (
            f"{conf_note} Your leaf appears healthy—continue preventive natural care, morning root "
            "watering, and weekly underside inspections."
        )

    return {
        "confidence_tier": tier,
        "summary": summary,
        "natural_precautions": info["natural_precautions"],
    }


# ── Grad-CAM implementation ────────────────────────────────────────────────────
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Highlights which regions of the image the model focused on.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.gradients    = None
        self.activations  = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)
        output[0, class_idx].backward()

        pooled_grads = self.gradients.mean(dim=[0, 2, 3])  # (C,)
        cam = (self.activations[0] * pooled_grads[:, None, None]).sum(0)
        cam = F.relu(cam)

        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def get_gradcam_layer(model, backbone: str):
    """Return the last conv layer suitable for Grad-CAM."""
    b = backbone.lower()
    if b == "efficientnet_b3":
        return model.features[-1][0]
    elif b == "resnet50":
        return model.layer4[-1].conv3
    elif b == "mobilenet_v3":
        return model.features[-1][0]
    return None


# ── Predictor class ────────────────────────────────────────────────────────────
class Predictor:
    def __init__(self, checkpoint_path: str, backbone: str = "efficientnet_b3",
                 device: torch.device = None):
        self.device  = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.backbone = backbone
        self.transform = get_inference_transforms()

        self.model = build_model(backbone=backbone, pretrained=False).to(self.device)
        ckpt = load_checkpoint(self.model, checkpoint_path, self.device)
        saved_backbone = ckpt.get("backbone")
        if saved_backbone and saved_backbone.lower() != backbone.lower():
            self.backbone = saved_backbone
            self.model = build_model(backbone=saved_backbone, pretrained=False).to(self.device)
            load_checkpoint(self.model, checkpoint_path, self.device)
        self.model.eval()

        layer = get_gradcam_layer(self.model, self.backbone)
        self.gradcam = GradCAM(self.model, layer) if layer else None

    @torch.no_grad()
    def predict(self, pil_image: Image.Image) -> dict:
        """
        Run inference on a PIL image.
        Returns a dict with class, confidence, all probabilities, and info.
        """
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx   = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        probs_map = {
            DISPLAY_NAMES[CLASS_NAMES[i]]: float(probs[i])
            for i in range(NUM_CLASSES)
        }
        return {
            "class":         pred_class,
            "display":       DISPLAY_NAMES[pred_class],
            "confidence":    confidence,
            "probabilities": probs_map,
            "info":          DISEASE_INFO[pred_class],
            "ai_guidance":   build_ai_guidance(pred_class, confidence, probs_map),
        }

    def get_gradcam(self, pil_image: Image.Image, class_idx: int = None) -> np.ndarray:
        """Return Grad-CAM heatmap (H×W float array in [0,1])."""
        if self.gradcam is None:
            return None
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)
        logits = self.model(tensor)
        idx    = class_idx if class_idx is not None else int(logits.argmax(1))
        return self.gradcam.generate(tensor, idx)
