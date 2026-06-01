"""
=============================================================================
  DermAI - Skin Disease Classification System
  Training Script: MobileNetV2 Transfer Learning
  Dataset: DermNet (7 Disease Classes)
=============================================================================
  ML Technique: Convolutional Neural Network (Transfer Learning)
  Model: MobileNetV2 (pretrained on ImageNet)
  Classes: Acne, Eczema, Psoriasis, Ringworm, Melanoma, Vitiligo, Dermatitis
=============================================================================
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")

# ─── Deep Learning ─────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.optimizers import Adam

# ─── Scikit-learn ──────────────────────────────────────────────────────────
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score
)

# ─── Config ────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS_FREEZE = 15       # Train only top layers
EPOCHS_FINE   = 25       # Fine-tune last N layers
LEARNING_RATE = 1e-3
FINE_LR       = 1e-5
DATA_DIR      = "data/dermnet"
MODEL_DIR     = "models"
SEED          = 42

CLASSES = [
    "Acne",
    "Eczema",
    "Psoriasis",
    "Ringworm",
    "Melanoma",
    "Vitiligo",
    "Dermatitis"
]

os.makedirs(MODEL_DIR, exist_ok=True)
tf.random.set_seed(SEED)
np.random.seed(SEED)


# ════════════════════════════════════════════════════════════════════════════
#  1. DATA PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def build_data_generators(data_dir: str):
    """
    Build augmented training & validation generators.
    Heavy augmentation → better generalisation → higher test accuracy.
    """
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.20,
        rotation_range=30,
        width_shift_range=0.20,
        height_shift_range=0.20,
        shear_range=0.15,
        zoom_range=0.25,
        horizontal_flip=True,
        vertical_flip=False,
        brightness_range=[0.8, 1.2],
        channel_shift_range=20.0,
        fill_mode="nearest",
    )

    val_aug = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.20,
    )

    train_gen = train_aug.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=SEED,
    )

    val_gen = val_aug.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=SEED,
    )

    return train_gen, val_gen


# ════════════════════════════════════════════════════════════════════════════
#  2. MODEL ARCHITECTURE  (MobileNetV2 + Custom Head)
# ════════════════════════════════════════════════════════════════════════════

def build_model(num_classes: int) -> Model:
    """
    Transfer Learning architecture:
      Backbone : MobileNetV2 (pretrained ImageNet, frozen initially)
      Head     : GlobalAveragePooling → BN → Dense(512) → Dropout → Dense(256) → Output
    """
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False          # Freeze backbone

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="DermAI_MobileNetV2")
    return model, base


def unfreeze_top_layers(base_model: Model, num_layers: int = 50):
    """Unfreeze last N layers of backbone for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    print(f"  Fine-tuning: last {num_layers} layers of backbone unfrozen.")


# ════════════════════════════════════════════════════════════════════════════
#  3. TRAINING LOOP
# ════════════════════════════════════════════════════════════════════════════

def train(data_dir: str = DATA_DIR):
    print("\n" + "═" * 65)
    print("  DermAI — Skin Disease Classifier  |  Training Pipeline")
    print("═" * 65)

    # ── Data ──────────────────────────────────────────────────────────────
    if not os.path.isdir(data_dir):
        print(f"\n[!] Data directory '{data_dir}' not found.")
        print("    Please run:  python download_data.py  first.\n")
        sys.exit(1)

    print("\n[1/5] Building data generators …")
    train_gen, val_gen = build_data_generators(data_dir)
    class_indices = train_gen.class_indices
    print(f"      Classes found : {list(class_indices.keys())}")
    print(f"      Train samples : {train_gen.samples}")
    print(f"      Val   samples : {val_gen.samples}")

    # Save class map
    with open(os.path.join(MODEL_DIR, "class_indices.json"), "w") as f:
        json.dump(class_indices, f, indent=2)

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n[2/5] Building MobileNetV2 model …")
    num_classes = len(class_indices)
    model, base_model = build_model(num_classes)
    model.compile(
        optimizer=Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )
    model.summary()

    # ── Phase 1: Train Head ────────────────────────────────────────────────
    print("\n[3/5] Phase 1 — Training classification head …")
    callbacks_phase1 = [
        ModelCheckpoint(
            os.path.join(MODEL_DIR, "best_phase1.h5"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        CSVLogger(os.path.join(MODEL_DIR, "phase1_log.csv")),
    ]

    hist1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FREEZE,
        callbacks=callbacks_phase1,
        verbose=1,
    )

    # ── Phase 2: Fine-tune ─────────────────────────────────────────────────
    print("\n[4/5] Phase 2 — Fine-tuning backbone …")
    unfreeze_top_layers(base_model, num_layers=50)
    model.compile(
        optimizer=Adam(FINE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc")],
    )

    callbacks_phase2 = [
        ModelCheckpoint(
            os.path.join(MODEL_DIR, "skin_disease_model.h5"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=5, min_lr=1e-7),
        CSVLogger(os.path.join(MODEL_DIR, "phase2_log.csv")),
    ]

    hist2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINE,
        callbacks=callbacks_phase2,
        verbose=1,
    )

    # ── Evaluation ─────────────────────────────────────────────────────────
    print("\n[5/5] Evaluating model …")
    evaluate_model(model, val_gen, class_indices, hist1, hist2)

    print("\n✅  Training complete!  Model saved to:", MODEL_DIR)
    return model


# ════════════════════════════════════════════════════════════════════════════
#  4. EVALUATION & VISUALISATIONS
# ════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, val_gen, class_indices, hist1, hist2):
    """Generate classification report, confusion matrix, training curves."""

    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    idx_to_class = {v: k for k, v in class_indices.items()}
    class_names  = [idx_to_class[i] for i in range(len(class_indices))]

    acc = accuracy_score(y_true, y_pred)
    print(f"\n  Validation Accuracy : {acc * 100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Save metrics JSON
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    metrics = {
        "validation_accuracy": round(acc * 100, 2),
        "classification_report": report,
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Confusion Matrix ──────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title("Confusion Matrix — DermAI Classifier", fontsize=14, fontweight="bold")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print("  Confusion matrix saved.")

    # ── Training Curves ───────────────────────────────────────────────────
    # Merge histories
    acc_all  = hist1.history["accuracy"]  + hist2.history["accuracy"]
    val_acc  = hist1.history["val_accuracy"] + hist2.history["val_accuracy"]
    loss_all = hist1.history["loss"]      + hist2.history["loss"]
    val_loss = hist1.history["val_loss"]  + hist2.history["val_loss"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(acc_all,  label="Train Accuracy",  color="#2196F3", linewidth=2)
    axes[0].plot(val_acc,  label="Val Accuracy",    color="#4CAF50", linewidth=2)
    axes[0].axvline(len(hist1.history["accuracy"]), color="red", linestyle="--",
                    alpha=0.6, label="Fine-tune starts")
    axes[0].set_title("Model Accuracy", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(loss_all, label="Train Loss", color="#FF5722", linewidth=2)
    axes[1].plot(val_loss, label="Val Loss",   color="#9C27B0", linewidth=2)
    axes[1].axvline(len(hist1.history["loss"]), color="red", linestyle="--",
                    alpha=0.6, label="Fine-tune starts")
    axes[1].set_title("Model Loss", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("DermAI — Training History (Phase 1 + Phase 2)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "training_curves.png"), dpi=150)
    plt.close()
    print("  Training curves saved.")


# ════════════════════════════════════════════════════════════════════════════
#  Entry
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_DIR, help="Path to dataset root")
    args = parser.parse_args()
    train(args.data)
