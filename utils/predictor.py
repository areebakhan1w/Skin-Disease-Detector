"""
=============================================================================
  DermAI — Prediction Utilities
=============================================================================
"""

import os
import json
import numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE  = 224
MODEL_DIR = "models"

# ─── Disease metadata ────────────────────────────────────────────────────────
DISEASE_INFO = {
    "Acne": {
        "description": "Acne is a common skin condition caused by clogged hair follicles "
                        "under the skin, leading to pimples, blackheads, and whiteheads.",
        "severity": "Mild to Moderate",
        "recommendation": "Use gentle cleansers and over-the-counter benzoyl peroxide products. "
                          "Consult a dermatologist if severe or if over-the-counter treatments fail.",
        "urgency": "low",
        "icon": "🔴",
    },
    "Eczema": {
        "description": "Eczema (atopic dermatitis) is a chronic inflammatory skin condition "
                        "causing dry, itchy, inflamed patches.",
        "severity": "Moderate",
        "recommendation": "Keep skin moisturized, avoid triggers. Consult a dermatologist "
                          "for prescription creams or antihistamines.",
        "urgency": "medium",
        "icon": "🟠",
    },
    "Psoriasis": {
        "description": "Psoriasis is an autoimmune condition causing rapid skin cell buildup, "
                        "resulting in scaly, itchy patches.",
        "severity": "Moderate to Severe",
        "recommendation": "Consult a dermatologist promptly. Topical treatments, light therapy, "
                          "and systemic medications are available.",
        "urgency": "medium",
        "icon": "🟡",
    },
    "Ringworm": {
        "description": "Ringworm (Tinea) is a contagious fungal infection causing ring-shaped "
                        "rashes on the skin.",
        "severity": "Mild",
        "recommendation": "Apply antifungal cream (clotrimazole/miconazole) for 2–4 weeks. "
                          "Keep the area clean and dry. See a doctor if it does not improve.",
        "urgency": "low",
        "icon": "🟢",
    },
    "Melanoma": {
        "description": "Melanoma is the most serious form of skin cancer, developing in the "
                        "cells that produce melanin (skin pigment).",
        "severity": "Critical — Potential Skin Cancer",
        "recommendation": "⚠️ SEEK IMMEDIATE MEDICAL ATTENTION. Schedule an urgent appointment "
                          "with a dermatologist or oncologist. Early diagnosis is critical.",
        "urgency": "critical",
        "icon": "🔴",
    },
    "Vitiligo": {
        "description": "Vitiligo is a condition where the skin loses its pigment cells, "
                        "causing white patches to appear.",
        "severity": "Mild (Cosmetic)",
        "recommendation": "Consult a dermatologist for treatment options including topical "
                          "corticosteroids, phototherapy, and depigmentation therapy.",
        "urgency": "low",
        "icon": "⚪",
    },
    "Dermatitis": {
        "description": "Dermatitis is inflammation of the skin, often caused by contact with "
                        "allergens or irritants.",
        "severity": "Mild to Moderate",
        "recommendation": "Identify and avoid triggers. Use corticosteroid creams for flare-ups. "
                          "Consult a dermatologist if symptoms persist.",
        "urgency": "medium",
        "icon": "🟤",
    },
}


def load_model_and_classes(model_dir: str = MODEL_DIR):
    """Load the trained Keras model and class index mapping."""
    model_path  = os.path.join(model_dir, "skin_disease_model.h5")
    idx_path    = os.path.join(model_dir, "class_indices.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Please run train_model.py first."
        )
    if not os.path.exists(idx_path):
        raise FileNotFoundError(
            f"Class indices not found at '{idx_path}'."
        )

    model = tf.keras.models.load_model(model_path)
    with open(idx_path) as f:
        class_indices = json.load(f)

    idx_to_class = {int(v): k for k, v in class_indices.items()}
    return model, idx_to_class


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocess a PIL Image for MobileNetV2 inference.
    Steps:
      1. Convert to RGB
      2. Resize to 224×224
      3. Normalize to [0, 1]
      4. Add batch dimension
    """
    img = image.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(model, idx_to_class: dict, image: Image.Image) -> dict:
    """
    Run inference on a PIL Image.

    Returns:
        {
          "predicted_class"  : str,
          "confidence"       : float (0–100),
          "probabilities"    : {class_name: probability, ...},
          "disease_info"     : dict,
          "top3"             : [(class, prob), ...]
        }
    """
    arr   = preprocess_image(image)
    probs = model.predict(arr, verbose=0)[0]

    pred_idx   = int(np.argmax(probs))
    pred_class = idx_to_class[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0

    # Map all probabilities
    prob_dict = {
        idx_to_class[i]: float(probs[i]) * 100.0
        for i in range(len(probs))
        if i in idx_to_class
    }

    # Top-3 predictions
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [(idx_to_class[i], float(probs[i]) * 100.0) for i in top3_idx if i in idx_to_class]

    info = DISEASE_INFO.get(pred_class, {
        "description": "Information not available.",
        "severity": "Unknown",
        "recommendation": "Please consult a dermatologist.",
        "urgency": "medium",
        "icon": "❓",
    })

    return {
        "predicted_class": pred_class,
        "confidence":      round(confidence, 2),
        "probabilities":   {k: round(v, 2) for k, v in prob_dict.items()},
        "disease_info":    info,
        "top3":            [(c, round(p, 2)) for c, p in top3],
    }


def get_metrics(model_dir: str = MODEL_DIR) -> dict:
    """Load saved evaluation metrics."""
    path = os.path.join(model_dir, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}
