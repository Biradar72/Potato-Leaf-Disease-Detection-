"""
PotatoScan — Flask Web Application
==================================
Run locally:
    python app.py

Run in production:
    gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
"""

import base64
import io
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

from utils.predict import Predictor

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_CHECKPOINT = MODELS_DIR / "best_model.pth"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_predictor = None
_predictor_backbone = None


def get_predictor() -> Predictor | None:
    """Lazy-load and cache the PyTorch model checkpoint once per worker."""
    global _predictor, _predictor_backbone
    if _predictor is not None:
        return _predictor

    ckpt_path = DEFAULT_CHECKPOINT
    if not ckpt_path.exists():
        pths = sorted(MODELS_DIR.glob("*.pth")) if MODELS_DIR.exists() else []
        if not pths:
            return None
        ckpt_path = pths[0]

    backbone = "mobilenet_v3"
    try:
        meta = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(meta, dict) and meta.get("backbone"):
            backbone = meta["backbone"]
    except Exception:
        pass

    _predictor_backbone = backbone
    _predictor = Predictor(checkpoint_path=str(ckpt_path), backbone=backbone)
    return _predictor


def pil_to_base64_png(pil_img: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URL."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_gradcam_overlay(pil_img: Image.Image, cam: np.ndarray) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap onto the 224x224 RGB leaf image."""
    img_rgb = np.array(pil_img.convert("RGB").resize((224, 224)))
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.55, heatmap, 0.45, 0)
    return Image.fromarray(overlay)


@app.route("/")
def index():
    predictor = get_predictor()
    return render_template(
        "index.html",
        model_ready=(predictor is not None),
    )


@app.route("/health")
def health():
    predictor = get_predictor()
    return jsonify({
        "status": "ok",
        "model_loaded": predictor is not None,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    predictor = get_predictor()
    if predictor is None:
        return jsonify({
            "error": "No trained checkpoint (.pth) found in models/. Run train.py first."
        }), 503

    if "file" not in request.files:
        return jsonify({"error": "Please upload a leaf image file."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": "Unsupported file type. Please upload a JPG, PNG, or WEBP image."
        }), 400

    try:
        pil_image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Could not decode image. Please try another file."}), 400

    result = predictor.predict(pil_image)

    include_gradcam = request.form.get("gradcam", "true").lower() == "true"
    original_resized = pil_image.resize((224, 224))
    gradcam_data_url = None

    if include_gradcam:
        cam = predictor.get_gradcam(pil_image)
        if cam is not None:
            overlay = build_gradcam_overlay(pil_image, cam)
            gradcam_data_url = pil_to_base64_png(overlay)

    return jsonify({
        "class": result["class"],
        "display": result["display"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "info": result["info"],
        "ai_guidance": result["ai_guidance"],
        "original_image": pil_to_base64_png(original_resized),
        "gradcam_image": gradcam_data_url,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
