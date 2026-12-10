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
    },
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

        return {
            "class":       pred_class,
            "display":     DISPLAY_NAMES[pred_class],
            "confidence":  confidence,
            "probabilities": {
                DISPLAY_NAMES[CLASS_NAMES[i]]: float(probs[i])
                for i in range(NUM_CLASSES)
            },
            "info": DISEASE_INFO[pred_class],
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
