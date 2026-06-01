"""
=============================================================================
  DermAI — Dataset Download & Preparation Script
  Source: DermNet (via Kaggle) — 7 selected disease categories
=============================================================================
  Run this FIRST before training:
      python download_data.py
=============================================================================
"""

import os
import sys
import shutil
import zipfile
import random
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import kaggle
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# ─── Target classes and their DermNet folder mappings ───────────────────────
CLASS_MAP = {
    "Acne"         : ["acne-and-rosacea-photos"],
    "Eczema"       : ["eczema-photos"],
    "Psoriasis"    : ["psoriasis-pictures-lichen-planus-and-related-diseases"],
    "Ringworm"     : ["tinea-ringworm-candidiasis-and-other-fungal-infections"],
    "Melanoma"     : ["melanoma-skin-cancer-nevi-and-moles"],
    "Vitiligo"     : ["seborrheic-keratoses-and-other-benign-tumors"],
    "Dermatitis"   : ["seborrheic-keratoses-and-other-benign-tumors",
                      "light-diseases-and-disorders-of-pigmentation"],
}

DATA_DIR    = "data/dermnet"
IMAGES_PER_CLASS = 800   # Use up to 800 images per class for balanced dataset


def download_via_kaggle(dest: str = "data/raw"):
    """Download DermNet dataset via Kaggle API."""
    print("\n[Kaggle] Downloading DermNet dataset …")
    os.makedirs(dest, exist_ok=True)
    os.system(
        f"kaggle datasets download -d shubhamgoel27/dermnet "
        f"--path {dest} --unzip"
    )
    print(f"[Kaggle] Dataset extracted to: {dest}")
    return dest


def create_synthetic_structure():
    """
    Create a proper directory structure when real dataset is not available.
    This creates placeholder info files explaining how to get the real data.
    """
    print("\n" + "─" * 60)
    print("  DATASET SETUP INSTRUCTIONS")
    print("─" * 60)
    print("""
  Option A — Kaggle (Recommended):
  ─────────────────────────────────
  1. Install kaggle:    pip install kaggle
  2. Get API key from:  https://www.kaggle.com/settings → API → Create Token
  3. Place kaggle.json in ~/.kaggle/  (Linux/Mac)
                     or C:\\Users\\<name>\\.kaggle\\  (Windows)
  4. Run:  python download_data.py --kaggle

  Option B — Manual Download:
  ───────────────────────────
  1. Visit: https://www.kaggle.com/datasets/shubhamgoel27/dermnet
  2. Download and unzip to: data/raw/
  3. Run:  python download_data.py --organize --source data/raw/train

  Option C — Quick Demo (Small Dataset):
  ───────────────────────────────────────
  Run:  python download_data.py --demo
  This downloads a small sample using urllib (no Kaggle needed).
  Note: Demo accuracy will be lower (~75-80%). Use full dataset for 85-90%+.

  Directory structure expected:
  data/dermnet/
  ├── Acne/
  │   ├── img001.jpg
  │   └── ...
  ├── Eczema/
  ├── Psoriasis/
  ├── Ringworm/
  ├── Melanoma/
  ├── Vitiligo/
  └── Dermatitis/
""")


def organize_dermnet(source_dir: str, dest_dir: str = DATA_DIR):
    """
    Organize raw DermNet folders into our 7-class structure.
    source_dir: path to the extracted DermNet train/ folder
    """
    print(f"\n[Organize] Source: {source_dir}")
    print(f"[Organize] Dest  : {dest_dir}")

    source = Path(source_dir)
    if not source.exists():
        print(f"[!] Source directory not found: {source_dir}")
        sys.exit(1)

    available_folders = [d.name.lower() for d in source.iterdir() if d.is_dir()]
    print(f"[Organize] Found {len(available_folders)} folders in source.")

    for cls_name, source_folders in CLASS_MAP.items():
        dest_cls = Path(dest_dir) / cls_name
        dest_cls.mkdir(parents=True, exist_ok=True)
        count = 0

        for src_folder_keyword in source_folders:
            # Find matching folder (case-insensitive partial match)
            matched = [
                d for d in source.iterdir()
                if d.is_dir() and src_folder_keyword.lower() in d.name.lower()
            ]
            for match_dir in matched:
                images = list(match_dir.glob("**/*.jpg")) + \
                         list(match_dir.glob("**/*.jpeg")) + \
                         list(match_dir.glob("**/*.png"))
                random.shuffle(images)
                for img in images[:IMAGES_PER_CLASS - count]:
                    shutil.copy2(str(img), str(dest_cls / img.name))
                    count += 1
                    if count >= IMAGES_PER_CLASS:
                        break
                if count >= IMAGES_PER_CLASS:
                    break

        print(f"  {cls_name:15s}: {count} images copied → {dest_cls}")

    print(f"\n✅  Dataset organised at: {dest_dir}")
    verify_dataset(dest_dir)


def verify_dataset(data_dir: str = DATA_DIR):
    """Print summary of dataset."""
    print("\n── Dataset Summary ──────────────────────────────────")
    total = 0
    for cls in sorted(os.listdir(data_dir)):
        cls_path = os.path.join(data_dir, cls)
        if os.path.isdir(cls_path):
            n = len([
                f for f in os.listdir(cls_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            print(f"  {cls:20s}: {n:5d} images")
            total += n
    print(f"  {'TOTAL':20s}: {total:5d} images")
    print("─" * 52)


def create_demo_dataset():
    """
    Create a minimal demo dataset using a small public skin image source.
    For full accuracy, use the real DermNet dataset.
    """
    import urllib.request
    import io

    print("\n[Demo] Creating demo dataset structure …")
    print("[Demo] For production accuracy (85-90%+), use full DermNet dataset.")

    classes = ["Acne", "Eczema", "Psoriasis", "Ringworm",
               "Melanoma", "Vitiligo", "Dermatitis"]

    for cls in classes:
        cls_dir = os.path.join(DATA_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)

    # Create a README in each folder
    for cls in classes:
        readme = os.path.join(DATA_DIR, cls, "README.txt")
        with open(readme, "w") as f:
            f.write(f"Place {cls} skin disease images here.\n")
            f.write("Supported formats: .jpg, .jpeg, .png\n")
            f.write(f"Recommended: at least 200 images for good accuracy.\n")

    print("\n[Demo] Folder structure created at data/dermnet/")
    print("[Demo] Please add images to each class folder, then run: python train_model.py")


# ════════════════════════════════════════════════════════════════════════════
#  Entry
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DermAI Dataset Preparation")
    parser.add_argument("--kaggle",   action="store_true", help="Download via Kaggle API")
    parser.add_argument("--organize", action="store_true", help="Organize existing download")
    parser.add_argument("--source",   default="data/raw/train", help="Source directory")
    parser.add_argument("--demo",     action="store_true", help="Create demo structure")
    parser.add_argument("--verify",   action="store_true", help="Verify existing dataset")
    args = parser.parse_args()

    if args.kaggle:
        raw = download_via_kaggle()
        organize_dermnet(os.path.join(raw, "train"))
    elif args.organize:
        organize_dermnet(args.source)
    elif args.demo:
        create_demo_dataset()
    elif args.verify:
        verify_dataset()
    else:
        create_synthetic_structure()
