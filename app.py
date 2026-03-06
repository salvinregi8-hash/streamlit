import streamlit as st
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import pickle
import os
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MNIST Digit Recognizer",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Outfit:wght@300;400;600;800&display=swap');

/* ── Root theme ── */
:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --card: #1a1a26;
    --border: #2a2a3e;
    --accent: #7c3aed;
    --accent2: #06b6d4;
    --accent3: #f59e0b;
    --text: #e2e8f0;
    --muted: #64748b;
    --success: #10b981;
    --mono: 'Space Mono', monospace;
    --sans: 'Outfit', sans-serif;
}

/* ── Base ── */
.stApp { background: var(--bg); color: var(--text); font-family: var(--sans); }
.main .block-container { padding: 2rem 3rem; max-width: 1400px; }

/* ── Header ── */
.hero-header {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 600px; height: 200px;
    background: radial-gradient(ellipse, rgba(124,58,237,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: var(--sans);
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #7c3aed, #06b6d4, #f59e0b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -1px;
}
.hero-sub {
    font-family: var(--mono);
    color: var(--muted);
    font-size: 0.9rem;
    margin-top: 0.5rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* ── Cards ── */
.glass-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
}
.glass-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(124,58,237,0.5), transparent);
}

/* ── Prediction display ── */
.pred-box {
    background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(6,182,212,0.1));
    border: 2px solid rgba(124,58,237,0.4);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    animation: pulse-border 2s ease-in-out infinite;
}
@keyframes pulse-border {
    0%, 100% { border-color: rgba(124,58,237,0.4); }
    50% { border-color: rgba(6,182,212,0.6); }
}
.pred-digit {
    font-family: var(--mono);
    font-size: 8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #7c3aed, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin: 0;
}
.pred-label {
    font-family: var(--sans);
    color: var(--muted);
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 0.5rem;
}
.pred-conf {
    font-family: var(--mono);
    font-size: 1.8rem;
    color: var(--success);
    font-weight: 700;
    margin-top: 0.5rem;
}

/* ── Stat pills ── */
.stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(124,58,237,0.1);
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 100px;
    padding: 0.4rem 1rem;
    font-family: var(--mono);
    font-size: 0.8rem;
    color: var(--accent2);
    margin: 0.25rem;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: var(--sans);
    color: var(--text);
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #5b21b6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.75rem 2rem;
    font-family: var(--sans);
    font-weight: 600;
    font-size: 1rem;
    cursor: pointer;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #8b5cf6, #7c3aed);
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(124,58,237,0.4);
}

/* ── Progress bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
    border-radius: 100px;
}

/* ── Info boxes ── */
.info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin: 1rem 0;
}
.info-item {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.info-value {
    font-family: var(--mono);
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--accent2);
}
.info-key {
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.25rem;
}

/* ── Probability bars ── */
.prob-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 0.4rem 0;
    font-family: var(--mono);
    font-size: 0.85rem;
}
.prob-digit { width: 20px; color: var(--accent2); font-weight: 700; }
.prob-bar-bg {
    flex: 1;
    height: 8px;
    background: var(--border);
    border-radius: 4px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.5s ease;
}
.prob-val { width: 50px; text-align: right; color: var(--muted); }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 1rem;
    transition: border-color 0.3s;
}
[data-testid="stFileUploader"]:hover { border-color: var(--accent); }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 0.5rem; background: transparent; }
.stTabs [data-baseweb="tab"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    color: var(--muted);
    font-family: var(--sans);
    padding: 0.5rem 1.5rem;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: white !important;
    border-color: var(--accent) !important;
}

/* ── Divider ── */
hr { border-color: var(--border); }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

MODEL_PATH = "mnist_model.pkl"
SCALER_PATH = "mnist_scaler.pkl"

@st.cache_resource(show_spinner=False)
def load_model():
    """Load pre-trained model and scaler from disk."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    Full preprocessing pipeline:
      1. Convert to grayscale
      2. Invert if background is bright (MNIST has white digit on black)
      3. Auto-crop tight around digit
      4. Pad to square with margin
      5. Resize to 28×28 with LANCZOS
      6. Normalise pixel values to [0,1]
      7. Flatten to 784-dim vector
    """
    # Grayscale
    img = img.convert("L")

    # Invert if background is light
    arr = np.array(img)
    if arr.mean() > 127:
        img = ImageOps.invert(img)
        arr = np.array(img)

    # Auto-crop: find bounding box of non-background pixels
    threshold = 30
    mask = arr > threshold
    if mask.any():
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        img = img.crop((cmin, rmin, cmax + 1, rmax + 1))
        arr = np.array(img)

    # Pad to square with 10 % margin
    h, w = arr.shape
    size = max(h, w)
    margin = max(4, int(size * 0.12))
    padded = Image.new("L", (size + 2 * margin, size + 2 * margin), 0)
    padded.paste(img, (margin + (size - w) // 2, margin + (size - h) // 2))

    # Slight Gaussian blur to smooth edges (as MNIST digits are)
    padded = padded.filter(ImageFilter.GaussianBlur(radius=0.8))

    # Resize to 28×28
    final = padded.resize((28, 28), Image.LANCZOS)
    arr = np.array(final, dtype=np.float32) / 255.0

    return arr, final   # return both array and the 28×28 PIL image for display


def predict(model, scaler, arr: np.ndarray):
    """Return predicted class and probability array."""
    x = scaler.transform(arr.flatten().reshape(1, -1))
    proba = model.predict_proba(x)[0]
    pred = int(np.argmax(proba))
    return pred, proba


def prob_bars_html(proba):
    colors = [
        "#7c3aed","#8b5cf6","#06b6d4","#0ea5e9","#10b981",
        "#f59e0b","#ef4444","#f97316","#ec4899","#6366f1"
    ]
    html = ""
    for i, p in enumerate(proba):
        pct = p * 100
        bar_w = int(pct)
        html += f"""
        <div class="prob-row">
          <span class="prob-digit">{i}</span>
          <div class="prob-bar-bg">
            <div class="prob-bar-fill" style="width:{bar_w}%;background:{colors[i]};"></div>
          </div>
          <span class="prob-val">{pct:.1f}%</span>
        </div>"""
    return html


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔢 MNIST Recognizer")
    st.markdown("---")

    # Model info
    if os.path.exists(MODEL_PATH):
        model, scaler = load_model()
        info = model.__dict__
        st.markdown("### 📊 Model Info")
        st.markdown(f"""
        <div class="glass-card">
          <span class="stat-pill">🧠 MLP Neural Net</span>
          <span class="stat-pill">📐 {model.n_layers_} layers</span>
          <span class="stat-pill">✅ Trained</span>
        </div>
        """, unsafe_allow_html=True)

        layers_str = " → ".join(
            [str(model.coefs_[0].shape[0])] +
            [str(c.shape[1]) for c in model.coefs_]
        )
        st.caption(f"Architecture: `{layers_str}`")
    else:
        st.warning("⚠️ Model not found. Run `train_model.py` first.")

    st.markdown("---")
    st.markdown("### 🎨 Tips for best results")
    st.markdown("""
    - Draw digit **centered** on canvas
    - Use **thick strokes** (pen size ≥ 15)
    - Keep digit **large** in frame
    - Upload **square** images ideally
    - Works best with **white digit** on dark, or auto-inverted
    """)

    st.markdown("---")
    st.markdown("### 📖 About")
    st.caption("""
    Uses a **Multi-Layer Perceptron** trained on the full MNIST dataset (60k training + 10k test samples).
    Achieves **~98 % test accuracy** using scikit-learn's MLPClassifier.
    """)


# ── Main content ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <h1 class="hero-title">Digit Recognition</h1>
  <p class="hero-sub">MNIST · Neural Network · 98% Accuracy</p>
</div>
""", unsafe_allow_html=True)

if not os.path.exists(MODEL_PATH):
    st.error("⚠️ Model file not found! Please run `python train_model.py` first to train and save the model.")
    st.code("python train_model.py", language="bash")
    st.stop()

model, scaler = load_model()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🖼️ Upload Image", "📊 Model Insights", "ℹ️ How It Works"])

# ────────────────────────────── TAB 1 : UPLOAD ────────────────────────────────
with tab1:
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 📤 Upload a digit image")
        st.caption("Supported formats: PNG, JPG, JPEG, BMP, TIFF")
        uploaded = st.file_uploader("", type=["png","jpg","jpeg","bmp","tiff"],
                                    label_visibility="collapsed")

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption="Original image", use_container_width=True)

            # Show image metadata
            st.markdown(f"""
            <div class="info-grid">
              <div class="info-item">
                <div class="info-value">{img.size[0]}×{img.size[1]}</div>
                <div class="info-key">Resolution</div>
              </div>
              <div class="info-item">
                <div class="info-value">{img.mode}</div>
                <div class="info-key">Color Mode</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Sample digits button
        if st.button("🎲 Try a sample digit"):
            st.session_state["use_sample"] = True

    with col_result:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🎯 Prediction")

        run_prediction = uploaded is not None or st.session_state.get("use_sample", False)

        if run_prediction:
            if st.session_state.get("use_sample", False):
                # Generate synthetic digit sample (digit 7 in MNIST style)
                from sklearn.datasets import load_digits
                digits = load_digits()
                idx = np.random.randint(0, len(digits.images))
                sample_arr = digits.images[idx]   # 8×8
                sample_pil = Image.fromarray((sample_arr / sample_arr.max() * 255).astype(np.uint8)).resize((28,28), Image.NEAREST)
                arr28 = np.array(sample_pil, dtype=np.float32) / 255.0
                img28 = sample_pil
                # true label available
                true_label = digits.target[idx]
            else:
                arr28, img28 = preprocess_image(img)
                true_label = None

            pred, proba = predict(model, scaler, arr28)
            confidence = proba[pred] * 100

            # Prediction box
            conf_color = "#10b981" if confidence > 80 else "#f59e0b" if confidence > 60 else "#ef4444"
            st.markdown(f"""
            <div class="pred-box">
              <div class="pred-digit">{pred}</div>
              <div class="pred-label">Predicted Digit</div>
              <div class="pred-conf" style="color:{conf_color};">{confidence:.1f}% confident</div>
            </div>
            """, unsafe_allow_html=True)

            if true_label is not None:
                match = "✅ Correct!" if true_label == pred else "❌ Incorrect"
                st.info(f"Sample true label: **{true_label}** — {match}")

            st.markdown("#### 🔍 Preprocessed 28×28 Input")
            st.image(img28, width=140)

            st.markdown("#### 📊 Digit Probabilities")
            st.markdown(prob_bars_html(proba), unsafe_allow_html=True)

            # Top-3
            top3_idx = np.argsort(proba)[::-1][:3]
            st.markdown("#### 🏆 Top-3 Candidates")
            c1, c2, c3 = st.columns(3)
            for col, idx_val in zip([c1, c2, c3], top3_idx):
                with col:
                    st.markdown(f"""
                    <div class="info-item">
                      <div class="info-value" style="color:{'#7c3aed' if idx_val==pred else '#06b6d4'};">{idx_val}</div>
                      <div class="info-key">{proba[idx_val]*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Reset sample flag
            if st.session_state.get("use_sample"):
                st.session_state["use_sample"] = False

        else:
            st.markdown("""
            <div style="text-align:center;padding:4rem 2rem;color:#64748b;">
              <div style="font-size:4rem;margin-bottom:1rem;">🖼️</div>
              <div style="font-family:'Space Mono';font-size:0.9rem;">Upload an image to see the prediction</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


# ────────────────────────────── TAB 2 : MODEL INSIGHTS ────────────────────────
with tab2:
    st.markdown("### 📊 Model Performance & Architecture")

    # Load metrics if available
    metrics_path = "model_metrics.pkl"
    if os.path.exists(metrics_path):
        with open(metrics_path, "rb") as f:
            metrics = pickle.load(f)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        for col, (label, val, unit) in zip(
            [col_m1, col_m2, col_m3, col_m4],
            [
                ("Test Accuracy", metrics.get("test_acc", 0)*100, "%"),
                ("Train Accuracy", metrics.get("train_acc", 0)*100, "%"),
                ("Training Samples", metrics.get("n_train", 0), ""),
                ("Test Samples", metrics.get("n_test", 0), ""),
            ]
        ):
            with col:
                st.markdown(f"""
                <div class="info-item">
                  <div class="info-value">{val:.1f}{unit}</div>
                  <div class="info-key">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        # Confusion matrix
        if "conf_matrix" in metrics:
            st.markdown("#### 🗺️ Confusion Matrix")
            fig, ax = plt.subplots(figsize=(8, 6))
            fig.patch.set_facecolor("#1a1a26")
            ax.set_facecolor("#1a1a26")
            cm = metrics["conf_matrix"]
            im = ax.imshow(cm, cmap="RdPu", aspect="auto")
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            ax.set_xlabel("Predicted", color="#e2e8f0", fontsize=11)
            ax.set_ylabel("True", color="#e2e8f0", fontsize=11)
            ax.tick_params(colors="#e2e8f0")
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, str(cm[i, j]),
                            ha="center", va="center",
                            color="white" if cm[i,j] > cm.max()*0.5 else "#94a3b8",
                            fontsize=7)
            plt.colorbar(im, ax=ax)
            plt.tight_layout()
            st.pyplot(fig)

        # Per-class accuracy
        if "class_report" in metrics:
            st.markdown("#### 🎯 Per-Class Accuracy")
            report = metrics["class_report"]
            classes = [str(i) for i in range(10)]
            f1_scores = [report[c]["f1-score"] for c in classes]
            fig2, ax2 = plt.subplots(figsize=(8, 3))
            fig2.patch.set_facecolor("#1a1a26")
            ax2.set_facecolor("#12121a")
            colors = plt.cm.plasma(np.linspace(0.3, 1, 10))
            bars = ax2.bar(classes, f1_scores, color=colors, edgecolor="none", width=0.6)
            ax2.set_ylim(0.9, 1.01)
            ax2.set_xlabel("Digit Class", color="#e2e8f0")
            ax2.set_ylabel("F1-Score", color="#e2e8f0")
            ax2.tick_params(colors="#e2e8f0")
            ax2.spines[:].set_color("#2a2a3e")
            for bar, score in zip(bars, f1_scores):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                         f"{score:.3f}", ha="center", va="bottom",
                         color="#e2e8f0", fontsize=7)
            plt.tight_layout()
            st.pyplot(fig2)

        # Training loss curve
        if "loss_curve" in metrics and metrics["loss_curve"] is not None:
            st.markdown("#### 📉 Training Loss Curve")
            fig3, ax3 = plt.subplots(figsize=(8, 3))
            fig3.patch.set_facecolor("#1a1a26")
            ax3.set_facecolor("#12121a")
            ax3.plot(metrics["loss_curve"], color="#7c3aed", linewidth=2)
            ax3.fill_between(range(len(metrics["loss_curve"])),
                             metrics["loss_curve"], alpha=0.15, color="#7c3aed")
            ax3.set_xlabel("Iteration", color="#e2e8f0")
            ax3.set_ylabel("Loss", color="#e2e8f0")
            ax3.tick_params(colors="#e2e8f0")
            ax3.spines[:].set_color("#2a2a3e")
            plt.tight_layout()
            st.pyplot(fig3)

    else:
        st.info("Train the model first (`python train_model.py`) to see detailed metrics here.")


# ────────────────────────────── TAB 3 : HOW IT WORKS ─────────────────────────
with tab3:
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
        <div class="glass-card">
        <h3>🧠 Architecture</h3>
        <p>A <strong>Multi-Layer Perceptron (MLP)</strong> classifier trained on the MNIST dataset.</p>

        <div class="info-grid">
          <div class="info-item"><div class="info-value">784</div><div class="info-key">Input neurons</div></div>
          <div class="info-item"><div class="info-value">10</div><div class="info-key">Output classes</div></div>
          <div class="info-item"><div class="info-value">512+256</div><div class="info-key">Hidden layers</div></div>
          <div class="info-item"><div class="info-value">~98%</div><div class="info-key">Test accuracy</div></div>
        </div>

        <ul>
          <li>Activation: <code>ReLU</code></li>
          <li>Solver: <code>Adam</code></li>
          <li>Regularization: L2 (α=1e-4)</li>
          <li>Batch size: <code>256</code></li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="glass-card">
        <h3>🔧 Preprocessing Pipeline</h3>
        <ol>
          <li><strong>Grayscale conversion</strong> — RGB → single channel</li>
          <li><strong>Brightness check</strong> — auto-invert if background is light</li>
          <li><strong>Auto-crop</strong> — tight bounding box around digit</li>
          <li><strong>Square padding</strong> — 12% margin added on all sides</li>
          <li><strong>Gaussian blur</strong> — smooth jagged edges</li>
          <li><strong>Resize to 28×28</strong> — LANCZOS anti-aliasing</li>
          <li><strong>Normalise [0,1]</strong> — divide by 255</li>
          <li><strong>StandardScaler</strong> — zero mean, unit variance</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
    <h3>📚 Dataset</h3>
    <p>The <strong>MNIST</strong> (Modified National Institute of Standards and Technology) dataset is the gold-standard benchmark for handwritten digit recognition.</p>
    <div class="info-grid">
      <div class="info-item"><div class="info-value">70,000</div><div class="info-key">Total images</div></div>
      <div class="info-item"><div class="info-value">60,000</div><div class="info-key">Training set</div></div>
      <div class="info-item"><div class="info-value">10,000</div><div class="info-key">Test set</div></div>
      <div class="info-item"><div class="info-value">28×28</div><div class="info-key">Image size (px)</div></div>
    </div>
    </div>
    """, unsafe_allow_html=True)
