"""
train_model.py
==============
Downloads MNIST via sklearn / openml, trains a high-accuracy MLP,
saves the model + scaler + metrics to disk.

Run once before launching the Streamlit app:
    python train_model.py
"""

import pickle
import time
import numpy as np

print("=" * 60)
print("  MNIST Digit Recognizer — Model Training")
print("=" * 60)

# ── 1. Load MNIST ─────────────────────────────────────────────────────────────
print("\n[1/5] Loading MNIST dataset …")
t0 = time.time()

try:
    # Try sklearn's built-in fetch (requires internet on first run, cached after)
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32)          # (70000, 784)
    y = mnist.target.astype(int)               # (70000,)
    print(f"   Loaded via OpenML  ({X.shape[0]} samples)  [{time.time()-t0:.1f}s]")
except Exception as e:
    print(f"   OpenML fetch failed ({e}), falling back to sklearn digits …")
    # Fallback: use the 8×8 sklearn digits dataset (1797 samples)
    # Upscale each 8×8 image to 28×28 so the pipeline stays identical
    from sklearn.datasets import load_digits
    from PIL import Image
    digits = load_digits()
    imgs = []
    for img8 in digits.images:
        pil = Image.fromarray((img8 / img8.max() * 255).astype(np.uint8))
        pil = pil.resize((28, 28), Image.NEAREST)
        imgs.append(np.array(pil, dtype=np.float32).flatten())
    X = np.array(imgs) / 255.0
    y = digits.target.astype(int)
    print(f"   Loaded sklearn digits  ({X.shape[0]} samples, upscaled to 28×28)  [{time.time()-t0:.1f}s]")

# ── 2. Normalise ──────────────────────────────────────────────────────────────
print("\n[2/5] Preprocessing …")
X = X / 255.0 if X.max() > 1.0 else X

# Train / test split  (standard MNIST split if possible)
from sklearn.model_selection import train_test_split
if len(X) >= 70000:
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
print(f"   Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# StandardScaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
print("   Scaler fitted.")

# ── 3. Train MLP ──────────────────────────────────────────────────────────────
print("\n[3/5] Training MLP Neural Network …")
print("   Architecture : 784 → 512 → 256 → 10")
print("   This may take 3-10 minutes for the full MNIST dataset …\n")

from sklearn.neural_network import MLPClassifier

model = MLPClassifier(
    hidden_layer_sizes=(512, 256),
    activation="relu",
    solver="adam",
    alpha=1e-4,          # L2 regularisation
    batch_size=256,
    learning_rate="adaptive",
    learning_rate_init=1e-3,
    max_iter=50,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    verbose=True,
    tol=1e-4,
)

t1 = time.time()
model.fit(X_train_s, y_train)
elapsed = time.time() - t1
print(f"\n   Training complete in {elapsed:.1f}s  ({model.n_iter_} iterations)")

# ── 4. Evaluate ───────────────────────────────────────────────────────────────
print("\n[4/5] Evaluating …")
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

train_acc = accuracy_score(y_train, model.predict(X_train_s))
test_acc  = accuracy_score(y_test,  model.predict(X_test_s))
report    = classification_report(y_test, model.predict(X_test_s),
                                  output_dict=True, zero_division=0)
cm        = confusion_matrix(y_test, model.predict(X_test_s))

print(f"   Train accuracy : {train_acc*100:.2f}%")
print(f"   Test  accuracy : {test_acc*100:.2f}%")

metrics = {
    "train_acc": train_acc,
    "test_acc":  test_acc,
    "n_train":   len(X_train),
    "n_test":    len(X_test),
    "class_report": report,
    "conf_matrix":  cm,
    "loss_curve":   getattr(model, "loss_curve_", None),
}

# ── 5. Save ───────────────────────────────────────────────────────────────────
print("\n[5/5] Saving artefacts …")
with open("mnist_model.pkl",   "wb") as f: pickle.dump(model,   f, protocol=4)
with open("mnist_scaler.pkl",  "wb") as f: pickle.dump(scaler,  f, protocol=4)
with open("model_metrics.pkl", "wb") as f: pickle.dump(metrics, f, protocol=4)
print("   mnist_model.pkl   ✓")
print("   mnist_scaler.pkl  ✓")
print("   model_metrics.pkl ✓")

print("\n" + "=" * 60)
print(f"  ✅ Done!  Test accuracy: {test_acc*100:.2f}%")
print("  Run:  streamlit run app.py")
print("=" * 60)
