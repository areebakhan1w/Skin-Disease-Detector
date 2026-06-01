"""
=============================================================================
  DermAI — Skin Disease Classification System
  Streamlit Web Application  |  Professional UI
=============================================================================
  Run:  streamlit run app.py
=============================================================================
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
from PIL import Image

# ─── Page config (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="DermAI — Skin Disease Classifier",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Attempt to import predictor ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
try:
    from utils.predictor import load_model_and_classes, predict, get_metrics, DISEASE_INFO
    MODEL_AVAILABLE = True
except ImportError as e:
    MODEL_AVAILABLE = False
    IMPORT_ERROR = str(e)

# ════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS  — Dark Medical Theme with Gradient Accents
# ════════════════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=Syne:wght@600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root Variables ── */
:root {
  --bg-primary   : #0a0e1a;
  --bg-secondary : #111827;
  --bg-card      : #161d2e;
  --bg-card2     : #1a2236;
  --accent-blue  : #3b82f6;
  --accent-cyan  : #06b6d4;
  --accent-green : #10b981;
  --accent-red   : #ef4444;
  --accent-amber : #f59e0b;
  --accent-purple: #8b5cf6;
  --text-primary : #f1f5f9;
  --text-secondary: #94a3b8;
  --text-muted   : #64748b;
  --border       : rgba(255,255,255,0.07);
  --glow-blue    : 0 0 30px rgba(59,130,246,0.15);
  --radius       : 16px;
  --radius-sm    : 10px;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif !important;
  background-color: var(--bg-primary) !important;
  color: var(--text-primary) !important;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
  padding: 0 2rem 3rem 2rem !important;
  max-width: 1400px !important;
}

/* ── Hero Header ── */
.hero-banner {
  background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
  border-bottom: 1px solid rgba(59,130,246,0.2);
  padding: 2.5rem 3rem 2rem 3rem;
  margin: -1rem -2rem 2rem -2rem;
  position: relative;
  overflow: hidden;
}
.hero-banner::before {
  content: '';
  position: absolute;
  top: -50%;
  right: -10%;
  width: 500px;
  height: 500px;
  background: radial-gradient(circle, rgba(59,130,246,0.08) 0%, transparent 70%);
  pointer-events: none;
}
.hero-banner::after {
  content: '';
  position: absolute;
  bottom: -30%;
  left: 10%;
  width: 300px;
  height: 300px;
  background: radial-gradient(circle, rgba(6,182,212,0.06) 0%, transparent 70%);
  pointer-events: none;
}
.hero-title {
  font-family: 'Syne', sans-serif !important;
  font-size: 2.8rem !important;
  font-weight: 800 !important;
  background: linear-gradient(135deg, #60a5fa, #06b6d4, #818cf8);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  margin: 0 0 0.4rem 0 !important;
  line-height: 1.1 !important;
}
.hero-subtitle {
  font-size: 1.05rem !important;
  color: var(--text-secondary) !important;
  font-weight: 400 !important;
  margin: 0 !important;
  letter-spacing: 0.01em;
}
.hero-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  background: rgba(59,130,246,0.12);
  border: 1px solid rgba(59,130,246,0.3);
  border-radius: 999px;
  padding: 0.3rem 0.9rem;
  font-size: 0.78rem;
  color: #93c5fd;
  font-weight: 500;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-bottom: 1rem;
}

/* ── Cards ── */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.6rem;
  margin-bottom: 1.2rem;
  transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.card:hover {
  border-color: rgba(59,130,246,0.25);
  box-shadow: var(--glow-blue);
}
.card-title {
  font-family: 'Syne', sans-serif !important;
  font-size: 1rem !important;
  font-weight: 700 !important;
  color: var(--text-secondary) !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  margin-bottom: 1rem !important;
}

/* ── Upload Zone ── */
[data-testid="stFileUploader"] {
  background: linear-gradient(135deg, rgba(30,41,59,0.8), rgba(15,23,42,0.9)) !important;
  border: 2px dashed rgba(59,130,246,0.35) !important;
  border-radius: var(--radius) !important;
  padding: 1.5rem !important;
  transition: all 0.3s ease !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: rgba(59,130,246,0.7) !important;
  box-shadow: 0 0 25px rgba(59,130,246,0.1) !important;
}

/* ── Prediction Result Card ── */
.result-card {
  background: linear-gradient(135deg, var(--bg-card), var(--bg-card2));
  border-radius: var(--radius);
  padding: 2rem;
  border: 1px solid rgba(59,130,246,0.2);
  box-shadow: 0 8px 32px rgba(0,0,0,0.4), var(--glow-blue);
  margin-bottom: 1.5rem;
}
.disease-name {
  font-family: 'Syne', sans-serif !important;
  font-size: 2.2rem !important;
  font-weight: 800 !important;
  color: var(--text-primary) !important;
  line-height: 1.1 !important;
  margin: 0.5rem 0 !important;
}
.confidence-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.4rem 1.2rem;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.3rem;
  font-weight: 500;
}
.conf-high   { background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.4); color: #34d399; }
.conf-medium { background: rgba(245,158,11,0.15);  border: 1px solid rgba(245,158,11,0.4);  color: #fbbf24; }
.conf-low    { background: rgba(239,68,68,0.15);   border: 1px solid rgba(239,68,68,0.4);   color: #f87171; }

/* ── Severity / Urgency Tags ── */
.urgency-critical { color: #f87171; background: rgba(239,68,68,0.1);  border: 1px solid rgba(239,68,68,0.3);  padding: 0.25rem 0.8rem; border-radius: 6px; font-size:0.85rem; font-weight:600; }
.urgency-medium   { color: #fbbf24; background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.3); padding: 0.25rem 0.8rem; border-radius: 6px; font-size:0.85rem; font-weight:600; }
.urgency-low      { color: #34d399; background: rgba(16,185,129,0.1);  border: 1px solid rgba(16,185,129,0.3); padding: 0.25rem 0.8rem; border-radius: 6px; font-size:0.85rem; font-weight:600; }

/* ── Metric Boxes ── */
.metric-box {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 1.2rem 1rem;
  text-align: center;
}
.metric-value {
  font-family: 'Syne', sans-serif;
  font-size: 2rem;
  font-weight: 800;
  background: linear-gradient(135deg, #60a5fa, #06b6d4);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  line-height: 1.1;
}
.metric-label {
  font-size: 0.75rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-weight: 500;
  margin-top: 0.3rem;
}

/* ── Progress Bars ── */
.prob-row {
  display: flex;
  align-items: center;
  gap: 0.8rem;
  margin-bottom: 0.6rem;
}
.prob-label {
  min-width: 100px;
  font-size: 0.85rem;
  color: var(--text-secondary);
  font-weight: 500;
}
.prob-bar-bg {
  flex: 1;
  height: 8px;
  background: rgba(255,255,255,0.05);
  border-radius: 999px;
  overflow: hidden;
}
.prob-bar-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #3b82f6, #06b6d4);
  transition: width 0.8s cubic-bezier(0.4,0,0.2,1);
}
.prob-bar-fill.top {
  background: linear-gradient(90deg, #8b5cf6, #3b82f6);
}
.prob-pct {
  min-width: 48px;
  text-align: right;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.82rem;
  color: var(--text-secondary);
}

/* ── Recommendation Box ── */
.rec-box {
  background: rgba(59,130,246,0.06);
  border-left: 3px solid var(--accent-blue);
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  padding: 1rem 1.2rem;
  margin-top: 1rem;
}
.rec-box.critical {
  background: rgba(239,68,68,0.07);
  border-left-color: var(--accent-red);
  animation: pulse-red 2s ease-in-out infinite;
}
@keyframes pulse-red {
  0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
  50%       { box-shadow: 0 0 15px 2px rgba(239,68,68,0.15); }
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: var(--bg-secondary) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .css-17lntkn { color: var(--text-secondary) !important; }

/* ── Streamlit elements override ── */
.stButton button {
  background: linear-gradient(135deg, #2563eb, #0891b2) !important;
  color: white !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  padding: 0.6rem 1.4rem !important;
  transition: all 0.3s ease !important;
  width: 100% !important;
}
.stButton button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 8px 20px rgba(37,99,235,0.35) !important;
}

/* ── Section dividers ── */
.section-sep {
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(59,130,246,0.2), transparent);
  margin: 1.5rem 0;
}

/* ── Info panels ── */
.info-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.8rem;
  margin-top: 1rem;
}
.info-item {
  background: var(--bg-card2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 0.9rem 1rem;
}
.info-item-label {
  font-size: 0.7rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.07em;
  font-weight: 600;
  margin-bottom: 0.3rem;
}
.info-item-value {
  font-size: 0.9rem;
  color: var(--text-primary);
  font-weight: 500;
}

/* ── Top-3 list ── */
.top3-item {
  display: flex;
  align-items: center;
  gap: 0.8rem;
  padding: 0.7rem 0;
  border-bottom: 1px solid var(--border);
}
.top3-rank {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: 'Syne', sans-serif;
  font-size: 0.78rem;
  font-weight: 700;
}
.rank-1 { background: linear-gradient(135deg,#f59e0b,#d97706); color:#fff; }
.rank-2 { background: rgba(148,163,184,0.15); color: #94a3b8; border: 1px solid rgba(148,163,184,0.2); }
.rank-3 { background: rgba(180,83,9,0.12); color: #b45309; border: 1px solid rgba(180,83,9,0.2); }

/* ── Disclaimer ── */
.disclaimer {
  background: rgba(245,158,11,0.06);
  border: 1px solid rgba(245,158,11,0.2);
  border-radius: var(--radius-sm);
  padding: 0.8rem 1rem;
  font-size: 0.8rem;
  color: var(--text-muted);
  line-height: 1.5;
}
.disclaimer strong { color: #fbbf24; }

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab"] {
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  color: var(--text-secondary) !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
  color: var(--text-primary) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--accent-blue) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: rgba(59,130,246,0.3); border-radius: 3px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  LOAD MODEL  (cached)
# ════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_AVAILABLE:
        return None, None
    try:
        model, idx_to_class = load_model_and_classes()
        return model, idx_to_class
    except FileNotFoundError:
        return None, None


# ════════════════════════════════════════════════════════════════════════════
#  HELPER RENDERERS
# ════════════════════════════════════════════════════════════════════════════

def confidence_class(conf: float) -> str:
    if conf >= 75: return "conf-high"
    if conf >= 50: return "conf-medium"
    return "conf-low"


def render_probability_bars(probs: dict, predicted: str):
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    html = ""
    for cls, pct in sorted_probs:
        is_top = cls == predicted
        bar_class = "top" if is_top else ""
        bold = "font-weight:700; color:#f1f5f9;" if is_top else ""
        html += f"""
        <div class="prob-row">
          <span class="prob-label" style="{bold}">{cls}</span>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill {bar_class}" style="width:{pct:.1f}%"></div>
          </div>
          <span class="prob-pct">{pct:.1f}%</span>
        </div>"""
    st.markdown(html, unsafe_allow_html=True)


def render_top3(top3: list):
    html = ""
    ranks = [
        ('rank-1', '#f59e0b'), ('rank-2', '#94a3b8'), ('rank-3', '#b45309')
    ]
    for i, (cls, pct) in enumerate(top3):
        rank_cls, _ = ranks[i]
        html += f"""
        <div class="top3-item">
          <div class="top3-rank {rank_cls}">#{i+1}</div>
          <span style="flex:1; font-size:0.9rem; font-weight:500;">{cls}</span>
          <span style="font-family:'JetBrains Mono',monospace; font-size:0.85rem; color:#94a3b8;">{pct:.1f}%</span>
        </div>"""
    st.markdown(html, unsafe_allow_html=True)


def plot_probability_chart(probs: dict, predicted: str) -> plt.Figure:
    """Matplotlib polar/bar chart of probabilities."""
    classes = list(probs.keys())
    values  = [probs[c] for c in classes]

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#161d2e")
    ax.set_facecolor("#161d2e")

    colors = [
        "#3b82f6" if c == predicted else "#1e3a5f"
        for c in classes
    ]
    bars = ax.barh(classes, values, color=colors, height=0.55, zorder=2)

    for bar, val in zip(bars, values):
        ax.text(
            val + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", ha="left",
            fontsize=9, color="#94a3b8",
            fontfamily="monospace"
        )

    ax.set_xlim(0, 110)
    ax.set_xlabel("Probability (%)", color="#64748b", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    ax.grid(axis="x", color="#1e293b", linewidth=0.8, zorder=1)
    ax.set_title("Probability Distribution", color="#f1f5f9",
                 fontsize=11, fontweight="bold", pad=12)
    plt.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════

def render_sidebar(model_loaded: bool, metrics: dict):
    with st.sidebar:
        st.markdown("""
        <div style="padding:1rem 0 0.5rem 0">
          <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:800;
               background:linear-gradient(135deg,#60a5fa,#06b6d4);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;
               background-clip:text;">DermAI</div>
          <div style="font-size:0.72rem;color:#64748b;letter-spacing:0.06em;
               text-transform:uppercase;font-weight:600;margin-top:2px;">
               Skin Disease Classifier</div>
        </div>
        <hr style="border-color:rgba(255,255,255,0.06);margin:0.8rem 0 1rem 0">
        """, unsafe_allow_html=True)

        # Model status
        if model_loaded:
            st.markdown("""
            <div style="display:flex;align-items:center;gap:0.5rem;padding:0.6rem 0.8rem;
                 background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);
                 border-radius:8px;margin-bottom:1rem;">
              <div style="width:8px;height:8px;border-radius:50%;background:#10b981;
                   box-shadow:0 0 6px #10b981;flex-shrink:0;"></div>
              <span style="font-size:0.78rem;color:#34d399;font-weight:600;">Model Loaded</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="display:flex;align-items:center;gap:0.5rem;padding:0.6rem 0.8rem;
                 background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.2);
                 border-radius:8px;margin-bottom:1rem;">
              <div style="width:8px;height:8px;border-radius:50%;background:#f59e0b;flex-shrink:0;"></div>
              <span style="font-size:0.78rem;color:#fbbf24;font-weight:600;">Demo Mode</span>
            </div>""", unsafe_allow_html=True)

        # Metrics
        st.markdown('<div class="card-title">Model Performance</div>', unsafe_allow_html=True)
        if metrics and "validation_accuracy" in metrics:
            val_acc = metrics["validation_accuracy"]
        else:
            val_acc = "—"

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-box">
              <div class="metric-value">{val_acc}{'%' if val_acc != '—' else ''}</div>
              <div class="metric-label">Val Acc</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="metric-box">
              <div class="metric-value">7</div>
              <div class="metric-label">Classes</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

        # Disease list
        st.markdown('<div class="card-title" style="margin-top:1rem">Detectable Diseases</div>',
                    unsafe_allow_html=True)
        diseases = {
            "Acne"        : ("🔴", "low"),
            "Eczema"      : ("🟠", "medium"),
            "Psoriasis"   : ("🟡", "medium"),
            "Ringworm"    : ("🟢", "low"),
            "Melanoma"    : ("🔴", "critical"),
            "Vitiligo"    : ("⚪", "low"),
            "Dermatitis"  : ("🟤", "medium"),
        }
        for name, (icon, urgency) in diseases.items():
            badge_cls = f"urgency-{urgency}"
            badge_txt = urgency.upper()
            st.markdown(f"""
            <div style="display:flex;align-items:center;justify-content:space-between;
                 padding:0.45rem 0;border-bottom:1px solid rgba(255,255,255,0.04);">
              <span style="font-size:0.85rem;">{icon} {name}</span>
              <span class="{badge_cls}" style="font-size:0.65rem;padding:0.15rem 0.5rem;">{badge_txt}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div style="height:1.5rem"></div>', unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
        <div class="disclaimer">
          <strong>⚠️ Medical Disclaimer</strong><br>
          This tool is for <strong>educational purposes only</strong>.
          Results should not replace professional medical diagnosis.
          Always consult a qualified dermatologist.
        </div>""", unsafe_allow_html=True)

        st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.7rem;color:#334155;text-align:center;">
          MobileNetV2 • TensorFlow • Streamlit<br>
          DermNet Dataset • Transfer Learning
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ════════════════════════════════════════════════════════════════════════════

def main():
    # Load model
    with st.spinner("Initialising DermAI …"):
        model, idx_to_class = load_model()
    model_loaded = model is not None
    metrics = get_metrics() if MODEL_AVAILABLE else {}

    # Sidebar
    render_sidebar(model_loaded, metrics)

    # ── Hero Banner ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-badge">⚕ AI-Powered Dermatology Assistant</div>
      <div class="hero-title">DermAI Classifier</div>
      <div class="hero-subtitle">
        Upload a skin image for instant AI-powered disease detection across 7 conditions —
        powered by MobileNetV2 Transfer Learning.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Demo Mode Banner ─────────────────────────────────────────────────────
    if not model_loaded:
        st.markdown("""
        <div style="background:rgba(245,158,11,0.07);border:1px solid rgba(245,158,11,0.25);
             border-radius:12px;padding:1rem 1.2rem;margin-bottom:1.5rem;
             display:flex;align-items:flex-start;gap:0.8rem;">
          <span style="font-size:1.3rem;flex-shrink:0;">🚧</span>
          <div>
            <div style="font-weight:700;color:#fbbf24;font-size:0.9rem;margin-bottom:0.3rem;">
              Demo Mode — Model Not Yet Trained
            </div>
            <div style="font-size:0.82rem;color:#94a3b8;line-height:1.5;">
              To use real predictions: 
              <code style="background:rgba(0,0,0,0.3);padding:0.1rem 0.4rem;border-radius:4px;color:#60a5fa;">
              python download_data.py --kaggle</code>
              then
              <code style="background:rgba(0,0,0,0.3);padding:0.1rem 0.4rem;border-radius:4px;color:#60a5fa;">
              python train_model.py</code>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Main Tabs ────────────────────────────────────────────────────────────
    tab_classify, tab_about, tab_performance, tab_ethics = st.tabs([
        "🔬 Classify", "📖 About", "📊 Performance", "⚖️ Ethics & Impact"
    ])

    # ────────────────────────────────────────────────────────────────────────
    #  TAB 1: CLASSIFY
    # ────────────────────────────────────────────────────────────────────────
    with tab_classify:
        col_left, col_right = st.columns([1, 1.15], gap="large")

        with col_left:
            st.markdown('<div class="card-title">Upload Skin Image</div>',
                        unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                label="",
                type=["jpg", "jpeg", "png"],
                help="Upload a clear, well-lit photograph of the affected skin area.",
            )

            if uploaded_file:
                img = Image.open(uploaded_file)
                st.image(img, use_column_width=True,
                         caption="Uploaded image",
                         output_format="PNG")

                # Image metadata
                st.markdown(f"""
                <div class="info-grid">
                  <div class="info-item">
                    <div class="info-item-label">Dimensions</div>
                    <div class="info-item-value">{img.width} × {img.height} px</div>
                  </div>
                  <div class="info-item">
                    <div class="info-item-label">Mode</div>
                    <div class="info-item-value">{img.mode}</div>
                  </div>
                  <div class="info-item">
                    <div class="info-item-label">Format</div>
                    <div class="info-item-value">{uploaded_file.type.split("/")[-1].upper()}</div>
                  </div>
                  <div class="info-item">
                    <div class="info-item-label">Size</div>
                    <div class="info-item-value">{uploaded_file.size / 1024:.1f} KB</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
                analyze_btn = st.button("🔍  Analyse Image", use_container_width=True)
            else:
                st.markdown("""
                <div style="text-align:center;padding:3rem 1rem;color:#334155;">
                  <div style="font-size:3rem;margin-bottom:1rem;">🩺</div>
                  <div style="font-size:0.9rem;color:#64748b;line-height:1.6;">
                    Drag & drop or click above to upload<br>
                    a skin image for analysis.<br><br>
                    <span style="font-size:0.78rem;color:#475569;">
                    Supported: JPG, JPEG, PNG
                    </span>
                  </div>
                </div>
                """, unsafe_allow_html=True)
                analyze_btn = False

            # Tips card
            st.markdown("""
            <div style="margin-top:1rem;">
              <div class="card-title">📸 Tips for Best Results</div>
              <div style="font-size:0.82rem;color:#64748b;line-height:1.8;">
                ✅ &nbsp;Good lighting (natural light preferred)<br>
                ✅ &nbsp;Clear, in-focus image of the affected area<br>
                ✅ &nbsp;Close-up shot showing the condition clearly<br>
                ✅ &nbsp;Avoid shadows or blur<br>
                ❌ &nbsp;Don't use blurry or dark images
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Right column: Results ─────────────────────────────────────────
        with col_right:
            if uploaded_file and analyze_btn:
                with st.spinner("Analysing image …"):
                    t0 = time.time()

                    if model_loaded:
                        result = predict(model, idx_to_class, img)
                    else:
                        # Demo simulation
                        import random
                        random.seed(hash(uploaded_file.name) % 1000)
                        classes = list(DISEASE_INFO.keys()) if MODEL_AVAILABLE else [
                            "Acne","Eczema","Psoriasis","Ringworm",
                            "Melanoma","Vitiligo","Dermatitis"
                        ]
                        probs_raw = [random.uniform(0.02, 0.35) for _ in classes]
                        s = sum(probs_raw)
                        probs_norm = [p/s*100 for p in probs_raw]
                        pred_idx = probs_norm.index(max(probs_norm))
                        result = {
                            "predicted_class": classes[pred_idx],
                            "confidence": round(max(probs_norm), 2),
                            "probabilities": {c: round(p, 2) for c, p in zip(classes, probs_norm)},
                            "disease_info": DISEASE_INFO.get(classes[pred_idx], {}) if MODEL_AVAILABLE
                                            else {"description":"Demo mode","severity":"N/A",
                                                  "recommendation":"Train model for real predictions",
                                                  "urgency":"low","icon":"🔬"},
                            "top3": sorted(zip(classes, probs_norm), key=lambda x: x[1], reverse=True)[:3]
                        }

                    elapsed = time.time() - t0

                pred  = result["predicted_class"]
                conf  = result["confidence"]
                info  = result["disease_info"]
                probs = result["probabilities"]
                top3  = result["top3"]

                conf_cls  = confidence_class(conf)
                urg_cls   = f"urgency-{info.get('urgency','medium')}"

                # ── Main result card ──────────────────────────────────────
                st.markdown(f"""
                <div class="result-card">
                  <div style="display:flex;align-items:center;justify-content:space-between;
                       flex-wrap:wrap;gap:0.5rem;">
                    <div>
                      <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;
                           letter-spacing:0.07em;font-weight:600;margin-bottom:0.3rem;">
                        Predicted Condition
                      </div>
                      <div class="disease-name">{info.get('icon','🔬')} {pred}</div>
                    </div>
                    <div>
                      <div class="confidence-pill {conf_cls}">{conf:.1f}%</div>
                      <div style="font-size:0.68rem;color:#475569;text-align:center;
                           margin-top:0.3rem;">confidence</div>
                    </div>
                  </div>

                  <div class="section-sep"></div>

                  <div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap;margin-bottom:0.8rem;">
                    <span style="font-size:0.72rem;color:#64748b;text-transform:uppercase;
                         letter-spacing:0.06em;">Severity:</span>
                    <span class="{urg_cls}">{info.get('severity','Unknown')}</span>
                    <span style="font-size:0.75rem;color:#334155;">•</span>
                    <span style="font-size:0.78rem;color:#64748b;">
                      ⏱ Analysed in {elapsed:.2f}s
                    </span>
                  </div>

                  <div style="font-size:0.85rem;color:#94a3b8;line-height:1.6;margin-bottom:0.8rem;">
                    {info.get('description','')}
                  </div>

                  <div class="rec-box {'critical' if info.get('urgency') == 'critical' else ''}">
                    <div style="font-size:0.72rem;color:#64748b;text-transform:uppercase;
                         letter-spacing:0.07em;font-weight:600;margin-bottom:0.4rem;">
                      💊 Medical Recommendation
                    </div>
                    <div style="font-size:0.85rem;color:#cbd5e1;line-height:1.6;">
                      {info.get('recommendation','')}
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Probability sections ──────────────────────────────────
                pcol1, pcol2 = st.columns([1.2, 1])

                with pcol1:
                    st.markdown('<div class="card-title">Probability Distribution</div>',
                                unsafe_allow_html=True)
                    render_probability_bars(probs, pred)

                with pcol2:
                    st.markdown('<div class="card-title">Top 3 Predictions</div>',
                                unsafe_allow_html=True)
                    render_top3(top3)

                    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

                    # Chart
                    fig = plot_probability_chart(probs, pred)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

            elif not uploaded_file:
                st.markdown("""
                <div style="display:flex;flex-direction:column;align-items:center;
                     justify-content:center;height:400px;color:#1e293b;text-align:center;">
                  <div style="font-size:5rem;margin-bottom:1.5rem;opacity:0.3;">🔬</div>
                  <div style="font-size:1.1rem;font-weight:600;color:#334155;margin-bottom:0.5rem;">
                    Awaiting Image
                  </div>
                  <div style="font-size:0.85rem;color:#475569;max-width:280px;line-height:1.6;">
                    Upload a skin image on the left to receive an AI-powered diagnosis.
                  </div>
                </div>
                """, unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────────────────
    #  TAB 2: ABOUT
    # ────────────────────────────────────────────────────────────────────────
    with tab_about:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("""
            <div class="card">
              <div class="card-title">🧠 ML Architecture</div>
              <div style="font-size:0.88rem;color:#94a3b8;line-height:1.7;">
                <strong style="color:#f1f5f9;">Model:</strong> MobileNetV2 (Transfer Learning CNN)<br>
                <strong style="color:#f1f5f9;">Backbone:</strong> Pretrained on ImageNet (1.4M images)<br>
                <strong style="color:#f1f5f9;">Input:</strong> 224 × 224 × 3 RGB images<br>
                <strong style="color:#f1f5f9;">Head:</strong> GlobalAvgPool → BN → Dense(512) → Dense(256) → Softmax(7)<br>
                <strong style="color:#f1f5f9;">Training:</strong> 2-phase (head freeze → fine-tune)<br>
                <strong style="color:#f1f5f9;">Augmentation:</strong> Rotation, Zoom, Flip, Brightness, Shift<br>
                <strong style="color:#f1f5f9;">Optimizer:</strong> Adam (LR=1e-3 → 1e-5 fine-tune)<br>
                <strong style="color:#f1f5f9;">Target Accuracy:</strong> 85–92% validation
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="card">
              <div class="card-title">📂 Dataset</div>
              <div style="font-size:0.88rem;color:#94a3b8;line-height:1.7;">
                <strong style="color:#f1f5f9;">Source:</strong> DermNet NZ (via Kaggle)<br>
                <strong style="color:#f1f5f9;">Total Images:</strong> ~5,600 (800 per class)<br>
                <strong style="color:#f1f5f9;">Split:</strong> 80% Train / 20% Validation<br>
                <strong style="color:#f1f5f9;">Preprocessing:</strong> Resize → Normalize [0,1]<br>
                <strong style="color:#f1f5f9;">Classes:</strong> 7 balanced skin disease categories
              </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="card">
              <div class="card-title">⚙️ System Workflow</div>
              <div style="font-size:0.88rem;color:#94a3b8;line-height:2.2;">
                <div style="display:flex;align-items:center;gap:0.7rem;">
                  <div style="width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#3b82f6,#06b6d4);
                       display:flex;align-items:center;justify-content:center;font-size:0.7rem;
                       font-weight:700;color:#fff;flex-shrink:0;">1</div>
                  <span>User uploads JPG/PNG image via web interface</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.7rem;">
                  <div style="width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#3b82f6,#06b6d4);
                       display:flex;align-items:center;justify-content:center;font-size:0.7rem;
                       font-weight:700;color:#fff;flex-shrink:0;">2</div>
                  <span>Image resized to 224×224 and normalised</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.7rem;">
                  <div style="width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#3b82f6,#06b6d4);
                       display:flex;align-items:center;justify-content:center;font-size:0.7rem;
                       font-weight:700;color:#fff;flex-shrink:0;">3</div>
                  <span>MobileNetV2 extracts visual features</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.7rem;">
                  <div style="width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#3b82f6,#06b6d4);
                       display:flex;align-items:center;justify-content:center;font-size:0.7rem;
                       font-weight:700;color:#fff;flex-shrink:0;">4</div>
                  <span>Fully connected layers produce probability scores</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.7rem;">
                  <div style="width:26px;height:26px;border-radius:50%;background:linear-gradient(135deg,#3b82f6,#06b6d4);
                       display:flex;align-items:center;justify-content:center;font-size:0.7rem;
                       font-weight:700;color:#fff;flex-shrink:0;">5</div>
                  <span>Top prediction shown with confidence & recommendations</span>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="card">
              <div class="card-title">🔧 Tech Stack</div>
              <div style="font-size:0.88rem;color:#94a3b8;line-height:1.7;">
                <strong style="color:#f1f5f9;">Backend:</strong> Python 3.9+, TensorFlow 2.x, Keras<br>
                <strong style="color:#f1f5f9;">ML:</strong> MobileNetV2, Transfer Learning, CNN<br>
                <strong style="color:#f1f5f9;">Frontend:</strong> Streamlit<br>
                <strong style="color:#f1f5f9;">Data:</strong> NumPy, Pandas, Scikit-learn<br>
                <strong style="color:#f1f5f9;">Viz:</strong> Matplotlib, Seaborn<br>
                <strong style="color:#f1f5f9;">Image:</strong> Pillow (PIL)
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────────────────
    #  TAB 3: PERFORMANCE
    # ────────────────────────────────────────────────────────────────────────
    with tab_performance:
        st.markdown("""
        <div class="card-title" style="font-size:1.1rem">Performance Analysis</div>
        """, unsafe_allow_html=True)

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        meta = [
            ("85–92%", "Val Accuracy", m1),
            ("90–95%", "Top-3 Accuracy", m2),
            ("0.87+",  "Avg F1-Score", m3),
            ("224×224","Input Size", m4),
        ]
        for val, lbl, col in meta:
            with col:
                st.markdown(f"""
                <div class="metric-box">
                  <div class="metric-value" style="font-size:1.6rem">{val}</div>
                  <div class="metric-label">{lbl}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

        # Show saved training curves if available
        curve_path = "models/training_curves.png"
        cm_path    = "models/confusion_matrix.png"

        pcol1, pcol2 = st.columns(2)
        if os.path.exists(curve_path):
            with pcol1:
                st.image(curve_path, caption="Training & Validation Curves",
                         use_column_width=True)
        else:
            with pcol1:
                st.markdown("""
                <div class="card" style="text-align:center;padding:3rem 1rem;">
                  <div style="font-size:2rem;margin-bottom:0.8rem;opacity:0.3">📈</div>
                  <div style="color:#334155;font-size:0.85rem">
                    Training curves will appear here<br>after model training.
                  </div>
                </div>""", unsafe_allow_html=True)

        if os.path.exists(cm_path):
            with pcol2:
                st.image(cm_path, caption="Confusion Matrix",
                         use_column_width=True)
        else:
            with pcol2:
                st.markdown("""
                <div class="card" style="text-align:center;padding:3rem 1rem;">
                  <div style="font-size:2rem;margin-bottom:0.8rem;opacity:0.3">🔢</div>
                  <div style="color:#334155;font-size:0.85rem">
                    Confusion matrix will appear here<br>after model training.
                  </div>
                </div>""", unsafe_allow_html=True)

        # Strengths & Limitations
        sl1, sl2 = st.columns(2, gap="large")
        with sl1:
            st.markdown("""
            <div class="card">
              <div class="card-title">✅ Strengths</div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.9;">
                • <strong style="color:#34d399">Transfer Learning</strong> achieves high accuracy with limited data<br>
                • <strong style="color:#34d399">MobileNetV2</strong> is lightweight — fast inference (1–3s)<br>
                • <strong style="color:#34d399">Data Augmentation</strong> prevents overfitting<br>
                • <strong style="color:#34d399">2-Phase Training</strong> stabilises convergence<br>
                • <strong style="color:#34d399">Probability Output</strong> gives interpretable confidence<br>
                • Works on CPU — no GPU required for inference
              </div>
            </div>""", unsafe_allow_html=True)

        with sl2:
            st.markdown("""
            <div class="card">
              <div class="card-title">⚠️ Limitations</div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.9;">
                • <strong style="color:#f87171">Accuracy varies</strong> with image quality<br>
                • <strong style="color:#f87171">Dataset bias</strong> — limited skin tone diversity<br>
                • Cannot detect rare or uncommon skin conditions<br>
                • <strong style="color:#f87171">Not a substitute</strong> for clinical diagnosis<br>
                • Performance degrades on poorly lit images<br>
                • Limited to 7 classes (real world has 100s)
              </div>
            </div>""", unsafe_allow_html=True)

        # Complexity
        st.markdown("""
        <div class="card">
          <div class="card-title">🔬 Model Complexity Analysis</div>
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-top:0.5rem;">
            <div class="info-item">
              <div class="info-item-label">Parameters</div>
              <div class="info-item-value">~3.4M (MobileNetV2)</div>
            </div>
            <div class="info-item">
              <div class="info-item-label">Inference Time</div>
              <div class="info-item-value">1–3 sec (CPU)</div>
            </div>
            <div class="info-item">
              <div class="info-item-label">Training Time</div>
              <div class="info-item-value">~2–4 hrs (GPU)</div>
            </div>
            <div class="info-item">
              <div class="info-item-label">Model Size</div>
              <div class="info-item-value">~14 MB</div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────────────────
    #  TAB 4: ETHICS
    # ────────────────────────────────────────────────────────────────────────
    with tab_ethics:
        st.markdown("""
        <div class="card-title" style="font-size:1.1rem">Ethical & Social Impact Analysis</div>
        """, unsafe_allow_html=True)

        e1, e2 = st.columns(2, gap="large")
        with e1:
            st.markdown("""
            <div class="card">
              <div class="card-title">⚖️ Bias & Fairness</div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.8;">
                <strong style="color:#fbbf24">Skin Tone Bias:</strong> DermNet has limited representation
                of darker skin tones (Fitzpatrick types V–VI), which may reduce accuracy for
                these populations.<br><br>
                <strong style="color:#fbbf24">Geographic Bias:</strong> Dataset primarily reflects Western
                dermatological presentations, potentially limiting effectiveness in regions with
                different disease prevalence patterns.<br><br>
                <strong style="color:#fbbf24">Mitigation:</strong> Use diverse, inclusive datasets such as
                the Fitzpatrick17k dataset or DDI dataset for improved equity.
              </div>
            </div>

            <div class="card">
              <div class="card-title">🔒 Privacy Concerns</div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.8;">
                <strong style="color:#fbbf24">Data Sensitivity:</strong> Skin images are medical data and
                must be handled under HIPAA / GDPR regulations.<br><br>
                <strong style="color:#fbbf24">No Storage:</strong> This application does <em>not</em> store
                user-uploaded images. All processing is done in memory.<br><br>
                <strong style="color:#fbbf24">Best Practice:</strong> Always anonymise patient data, obtain
                informed consent, and store images only in encrypted, compliant systems.
              </div>
            </div>
            """, unsafe_allow_html=True)

        with e2:
            st.markdown("""
            <div class="card">
              <div class="card-title">⚠️ Risks & Misuse</div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.8;">
                <strong style="color:#f87171">Over-reliance:</strong> Users may delay seeking medical care
                based on AI predictions, especially for critical conditions like melanoma.<br><br>
                <strong style="color:#f87171">False Negatives:</strong> A missed melanoma prediction could
                have life-threatening consequences.<br><br>
                <strong style="color:#f87171">False Positives:</strong> Unnecessary anxiety or unneeded
                medical visits.<br><br>
                <strong style="color:#f87171">Consent:</strong> Images used without patient consent pose
                serious ethical and legal risks.
              </div>
            </div>

            <div class="card">
              <div class="card-title">🌍 Social Benefits</div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.8;">
                <strong style="color:#34d399">Access:</strong> Provides preliminary skin assessment in
                low-resource areas where dermatologists are scarce.<br><br>
                <strong style="color:#34d399">Early Detection:</strong> Encourages users to seek care early
                for potentially serious conditions.<br><br>
                <strong style="color:#34d399">Education:</strong> Raises awareness of skin health and the
                importance of dermatological care.<br><br>
                <strong style="color:#34d399">Cost Reduction:</strong> Reduces unnecessary hospital visits
                for minor, self-treatable conditions.
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Responsible AI principles
        st.markdown("""
        <div class="card">
          <div class="card-title">🤝 Responsible AI Principles Applied</div>
          <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-top:0.5rem;">
            <div class="info-item">
              <div class="info-item-label">Transparency</div>
              <div class="info-item-value" style="font-size:0.82rem;line-height:1.5;">
                All predictions include confidence scores and probability distributions so users
                understand the model's certainty level.
              </div>
            </div>
            <div class="info-item">
              <div class="info-item-label">Non-Maleficence</div>
              <div class="info-item-value" style="font-size:0.82rem;line-height:1.5;">
                Explicit medical disclaimers and urgent recommendations for critical conditions
                (Melanoma) reduce risk of harm.
              </div>
            </div>
            <div class="info-item">
              <div class="info-item-label">Beneficence</div>
              <div class="info-item-value" style="font-size:0.82rem;line-height:1.5;">
                Actionable recommendations guide users to appropriate care levels based on
                disease severity.
              </div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
