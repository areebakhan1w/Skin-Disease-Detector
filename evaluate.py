"""
=============================================================================
  DermAI — Model Evaluation & Performance Analysis
  Run after training:  python evaluate.py
=============================================================================
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

MODEL_DIR = "models"
DATA_DIR  = "data/dermnet"
IMG_SIZE  = 224
BATCH     = 32


def load_model_and_indices():
    model_path = os.path.join(MODEL_DIR, "skin_disease_model.h5")
    idx_path   = os.path.join(MODEL_DIR, "class_indices.json")
    if not os.path.exists(model_path):
        print("[!] Model not found. Run train_model.py first.")
        sys.exit(1)
    model = tf.keras.models.load_model(model_path)
    with open(idx_path) as f:
        class_indices = json.load(f)
    idx_to_class = {int(v): k for k, v in class_indices.items()}
    return model, class_indices, idx_to_class


def get_val_generator(data_dir, class_indices):
    gen = ImageDataGenerator(rescale=1.0/255.0, validation_split=0.20)
    val_gen = gen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        classes=list(class_indices.keys()),
    )
    return val_gen


def full_evaluation():
    print("\n" + "═" * 60)
    print("  DermAI — Full Evaluation Report")
    print("═" * 60)

    model, class_indices, idx_to_class = load_model_and_indices()
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    # Data
    val_gen = get_val_generator(DATA_DIR, class_indices)
    val_gen.reset()
    y_probs = model.predict(val_gen, verbose=1)
    y_pred  = np.argmax(y_probs, axis=1)
    y_true  = val_gen.classes

    # ── Accuracy Metrics ─────────────────────────────────────────────────
    acc = accuracy_score(y_true, y_pred)
    top3_acc = top_k_accuracy(y_true, y_probs, k=3)

    print(f"\n  Overall Accuracy  : {acc * 100:.2f}%")
    print(f"  Top-3 Accuracy    : {top3_acc * 100:.2f}%")

    print("\n  Per-Class Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # ── Confusion Matrix ──────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names)

    # ── Per-class accuracy ────────────────────────────────────────────────
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    print("\n  Per-Class Accuracy:")
    for cls, acc_c in zip(class_names, per_class_acc):
        bar = "█" * int(acc_c * 20) + "░" * (20 - int(acc_c * 20))
        print(f"    {cls:15s} [{bar}] {acc_c*100:.1f}%")

    # ── ROC Curves ───────────────────────────────────────────────────────
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    plot_roc_curves(y_bin, y_probs, class_names)

    # ── Save summary ─────────────────────────────────────────────────────
    summary = {
        "overall_accuracy"  : round(acc * 100, 2),
        "top3_accuracy"     : round(top3_acc * 100, 2),
        "per_class_accuracy": {
            cls: round(float(a) * 100, 2)
            for cls, a in zip(class_names, per_class_acc)
        },
    }
    with open(os.path.join(MODEL_DIR, "evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n✅  Evaluation complete. Reports saved to: {MODEL_DIR}/")
    return summary


def top_k_accuracy(y_true, y_probs, k=3):
    top_k = np.argsort(y_probs, axis=1)[:, -k:]
    correct = sum(t in row for t, row in zip(y_true, top_k))
    return correct / len(y_true)


def plot_confusion_matrix(cm, class_names):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor("#0f172a")

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title("Confusion Matrix (Counts)", color="#f1f5f9",
                       fontsize=13, fontweight="bold", pad=12)
    axes[0].set_facecolor("#1e293b")
    axes[0].tick_params(colors="#94a3b8")
    axes[0].set_xlabel("Predicted", color="#94a3b8")
    axes[0].set_ylabel("True", color="#94a3b8")

    # Normalised
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], linewidths=0.5, vmin=0, vmax=1)
    axes[1].set_title("Confusion Matrix (Normalised)", color="#f1f5f9",
                       fontsize=13, fontweight="bold", pad=12)
    axes[1].set_facecolor("#1e293b")
    axes[1].tick_params(colors="#94a3b8")
    axes[1].set_xlabel("Predicted", color="#94a3b8")
    axes[1].set_ylabel("True", color="#94a3b8")

    plt.tight_layout()
    path = os.path.join(MODEL_DIR, "confusion_matrix_full.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_roc_curves(y_bin, y_probs, class_names):
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    colors = ["#3b82f6","#06b6d4","#10b981","#f59e0b",
              "#ef4444","#8b5cf6","#ec4899"]

    for i, (cls, col) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc_val  = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=2,
                label=f"{cls} (AUC = {roc_auc_val:.3f})")

    ax.plot([0,1],[0,1], "k--", lw=1, alpha=0.4)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", color="#94a3b8", fontsize=11)
    ax.set_ylabel("True Positive Rate", color="#94a3b8", fontsize=11)
    ax.set_title("ROC Curves — DermAI Classifier",
                 color="#f1f5f9", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(alpha=0.15, color="#334155")
    legend = ax.legend(loc="lower right", fontsize=9, framealpha=0.3)
    for text in legend.get_texts():
        text.set_color("#94a3b8")

    plt.tight_layout()
    path = os.path.join(MODEL_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


if __name__ == "__main__":
    full_evaluation()
