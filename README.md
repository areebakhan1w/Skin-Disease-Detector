<<<<<<< HEAD
# 🔬 DermAI — Skin Disease Classification System

> AI-powered skin disease detection using MobileNetV2 Transfer Learning

---

## 📋 Project Overview

DermAI is a deep learning–based skin disease classification system that detects **7 skin conditions** from uploaded images using **MobileNetV2 Transfer Learning**. It provides:

- **Predicted disease name** with confidence score
- **Medical recommendation** based on severity
- **Probability distribution** across all 7 classes
- **Professional Streamlit web interface**

---

## 🎯 Detected Conditions

| Disease | Urgency | Icon |
|---------|---------|------|
| Acne | Low | 🔴 |
| Eczema | Medium | 🟠 |
| Psoriasis | Medium | 🟡 |
| Ringworm (Tinea) | Low | 🟢 |
| Melanoma | **Critical** | 🔴 |
| Vitiligo | Low | ⚪ |
| Dermatitis | Medium | 🟤 |

---

## 🚀 Quick Start

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download Dataset

**Option A: Kaggle (Recommended)**
```bash
# Install kaggle and set up API key (~/.kaggle/kaggle.json)
pip install kaggle
python download_data.py --kaggle
```

**Option B: Manual**
1. Download from: https://www.kaggle.com/datasets/shubhamgoel27/dermnet
2. Unzip to `data/raw/`
3. Run: `python download_data.py --organize --source data/raw/train`

### Step 3 — Train the Model
```bash
python train_model.py
```
Expected accuracy: **85–92% validation accuracy**

### Step 4 — Launch Web App
```bash
streamlit run app.py
```
Open: http://localhost:8501

---

## 📁 Project Structure

```
skin_disease_classifier/
│
├── app.py                 # 🌐 Streamlit web application (main UI)
├── train_model.py         # 🧠 MobileNetV2 training pipeline
├── download_data.py       # 📥 Dataset download & organisation
├── evaluate.py            # 📊 Full evaluation & ROC curves
├── predict_test.py        # 🔍 CLI prediction testing
├── requirements.txt       # 📦 Python dependencies
│
├── utils/
│   ├── __init__.py
│   └── predictor.py       # 🔮 Prediction utilities & disease metadata
│
├── data/
│   └── dermnet/           # 📂 Dataset (created by download_data.py)
│       ├── Acne/
│       ├── Eczema/
│       ├── Psoriasis/
│       ├── Ringworm/
│       ├── Melanoma/
│       ├── Vitiligo/
│       └── Dermatitis/
│
└── models/                # 💾 Saved models & metrics (auto-created)
    ├── skin_disease_model.h5
    ├── class_indices.json
    ├── metrics.json
    ├── training_curves.png
    ├── confusion_matrix.png
    └── roc_curves.png
```

---

## 🧠 ML Architecture

### Model: MobileNetV2 (Transfer Learning CNN)

```
Input (224×224×3)
    ↓
MobileNetV2 Backbone (pretrained ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(512, relu) + Dropout(0.4)
    ↓
Dense(256, relu) + Dropout(0.3)
    ↓
Dense(7, softmax)  →  Prediction
```

### 2-Phase Training Strategy

| Phase | Layers | LR | Epochs |
|-------|--------|-----|--------|
| Phase 1 | Head only (backbone frozen) | 1e-3 | 15 |
| Phase 2 | Fine-tune last 50 layers | 1e-5 | 25 |

### Data Augmentation
- Rotation (±30°)
- Width/height shift (±20%)
- Zoom (±25%)
- Horizontal flip
- Brightness variation (0.8–1.2×)
- Channel shift

---

## 📊 Expected Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | **85–92%** |
| Top-3 Accuracy | **90–96%** |
| Avg F1-Score | **0.87+** |
| Inference Time | 1–3 sec (CPU) |
| Model Size | ~14 MB |

---

## 📈 Evaluation Commands

```bash
# Full evaluation with ROC curves
python evaluate.py

# Test single image
python predict_test.py --image path/to/image.jpg

# Batch test a folder
python predict_test.py --folder path/to/images/

# Verify dataset
python download_data.py --verify
```

---

## ⚖️ Ethical Considerations

### Bias
- DermNet has limited diversity across skin tones (Fitzpatrick scale)
- Predominantly represents lighter skin tones
- **Mitigation**: Use Fitzpatrick17k or DDI datasets for inclusive training

### Privacy
- No images are stored by the application
- Skin images are medical data (HIPAA/GDPR relevant)
- Always obtain informed consent before use in clinical settings

### Risks
- **Not a replacement** for professional medical diagnosis
- Critical conditions (Melanoma) require immediate specialist consultation
- Confidence scores must be communicated clearly to avoid over-reliance

### Benefits
- Accessible preliminary screening in resource-limited areas
- Encourages early consultation for serious conditions
- Educational tool for awareness of skin health

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | TensorFlow 2.x / Keras |
| ML Model | MobileNetV2 (Transfer Learning) |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Image Processing | Pillow (PIL) |
| Visualisation | Matplotlib, Seaborn |
| Web Interface | Streamlit |
| Dataset | DermNet NZ (Kaggle) |

---

## ⚠️ Medical Disclaimer

> **This application is for educational and research purposes only.**  
> It is NOT a substitute for professional medical diagnosis.  
> Always consult a qualified dermatologist for proper evaluation and treatment.  
> For suspected melanoma or any serious skin condition, seek immediate medical attention.

---

*DermAI — Built with MobileNetV2 Transfer Learning | TensorFlow | Streamlit*
=======
# Skin-Disease-Detector
>>>>>>> 581ca75d840b529efa88ec80d3c4807c9194a27b
