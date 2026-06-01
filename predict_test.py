"""
=============================================================================
  DermAI — Quick Prediction Test Script
  Usage:  python predict_test.py --image path/to/skin_image.jpg
=============================================================================
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))

from utils.predictor import load_model_and_classes, predict


def test_single_image(image_path: str):
    print("\n" + "═" * 55)
    print("  DermAI — Single Image Prediction Test")
    print("═" * 55)

    if not os.path.exists(image_path):
        print(f"[!] Image not found: {image_path}")
        sys.exit(1)

    print(f"\n  Image: {image_path}")

    # Load
    print("\n  Loading model …")
    model, idx_to_class = load_model_and_classes()
    print(f"  Classes: {list(idx_to_class.values())}")

    # Predict
    print("\n  Running prediction …")
    img    = Image.open(image_path)
    result = predict(model, idx_to_class, img)

    # Output
    print("\n" + "─" * 55)
    print(f"  🔬 Predicted Disease : {result['predicted_class']}")
    print(f"  📊 Confidence        : {result['confidence']:.2f}%")
    print(f"  ⚠️  Severity          : {result['disease_info'].get('severity','N/A')}")
    print(f"\n  💊 Recommendation:")
    print(f"     {result['disease_info'].get('recommendation','N/A')}")

    print("\n  📈 Top-3 Predictions:")
    for i, (cls, prob) in enumerate(result["top3"], 1):
        bar = "█" * int(prob / 5) + "░" * (20 - int(prob / 5))
        print(f"     #{i}  {cls:15s} [{bar}] {prob:.2f}%")

    print("\n  📉 Full Probability Distribution:")
    for cls, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob / 5) + "░" * (20 - int(prob / 5))
        print(f"     {cls:15s} [{bar}] {prob:.2f}%")

    print("\n" + "═" * 55)
    return result


def run_batch_test(image_folder: str):
    """Test all images in a folder."""
    from pathlib import Path
    images = list(Path(image_folder).glob("**/*.jpg")) + \
             list(Path(image_folder).glob("**/*.png"))

    if not images:
        print(f"[!] No images found in: {image_folder}")
        return

    print(f"\n  Batch testing {len(images)} images …")
    model, idx_to_class = load_model_and_classes()

    results = []
    for img_path in images:
        img    = Image.open(str(img_path))
        result = predict(model, idx_to_class, img)
        results.append({
            "image"     : img_path.name,
            "prediction": result["predicted_class"],
            "confidence": result["confidence"],
        })
        print(f"  {img_path.name:40s} → {result['predicted_class']:15s} ({result['confidence']:.1f}%)")

    # Summary
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv("batch_predictions.csv", index=False)
    print(f"\n  Results saved to: batch_predictions.csv")
    print(f"  Avg confidence : {df['confidence'].mean():.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DermAI Prediction Test")
    parser.add_argument("--image",  type=str, help="Path to single image")
    parser.add_argument("--folder", type=str, help="Path to folder of images (batch)")
    args = parser.parse_args()

    if args.image:
        test_single_image(args.image)
    elif args.folder:
        run_batch_test(args.folder)
    else:
        print("Usage:")
        print("  python predict_test.py --image   path/to/image.jpg")
        print("  python predict_test.py --folder  path/to/images/")
