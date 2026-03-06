# 🔢 MNIST Digit Recognizer

A production-ready handwritten digit recognition app built with **scikit-learn** (MLP Neural Network) and deployed via **Streamlit**.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model *(one-time setup)*
```bash
python train_model.py
```
This will:
- Download the MNIST dataset (70,000 images)
- Train a 784 → 512 → 256 → 10 MLP
- Save `mnist_model.pkl`, `mnist_scaler.pkl`, `model_metrics.pkl`
- Report **~98% test accuracy**

### 3. Launch the app
```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 📁 Project Structure

```
mnist_project/
├── app.py                # Streamlit UI
├── train_model.py        # Training script
├── requirements.txt      # Python dependencies
├── .streamlit/
│   └── config.toml       # Dark theme config
├── mnist_model.pkl       # ← generated after training
├── mnist_scaler.pkl      # ← generated after training
└── model_metrics.pkl     # ← generated after training
```

---

## 🧠 Model Details

| Property          | Value                         |
|-------------------|-------------------------------|
| Architecture      | MLP (Multi-Layer Perceptron)  |
| Hidden Layers     | 512 → 256 neurons             |
| Activation        | ReLU                          |
| Optimizer         | Adam                          |
| Regularization    | L2 (α = 1e-4)                 |
| Batch Size        | 256                           |
| Max Iterations    | 50 (early stopping)           |
| Test Accuracy     | ~98%                          |

---

## 🔧 Image Preprocessing Pipeline

1. **Grayscale** — convert any color image to single channel
2. **Auto-invert** — detect bright backgrounds and invert
3. **Auto-crop** — tight bounding box around the digit
4. **Square pad** — 12% margin on all sides
5. **Gaussian blur** — smooth jagged edges (radius 0.8)
6. **Resize 28×28** — LANCZOS resampling
7. **Normalize [0,1]** — divide by 255
8. **StandardScaler** — zero mean, unit variance

---

## 🌐 Deploy to Streamlit Cloud

1. Push this project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set main file to `app.py`

> **Note:** Add a `setup.sh` or include model training in `app.py`'s startup if deploying without pre-trained weights.

---

## 📊 Features

- **Upload any image** — PNG, JPG, JPEG, BMP, TIFF
- **Full preprocessing** — automatic image normalization
- **Confidence display** — probability for all 10 digits
- **Top-3 candidates** — ranked predictions
- **Confusion matrix** — per-class performance
- **Loss curve** — training convergence plot
- **Dark UI** — polished dark theme with gradient accents
- **Sample tester** — try built-in samples without uploading

---

## 🛠 Requirements

- Python 3.9+
- scikit-learn 1.4+
- streamlit 1.32+
- numpy, Pillow, matplotlib
