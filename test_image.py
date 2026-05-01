import numpy as np
from PIL import Image
# ─── Load trained weights
─────────────────────────────────────────────────────
data = np.load("model_params.npz")
W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]
# ─── Activation
────────────────────────────────────────────────────────────────
def sigmoid(z): return 1 / (1 + np.exp(-z))
# ─── Predict
──────────────────────────────────────────────────────────────────
def predict(features: np.ndarray) -> int:
# forward pass
A1 = sigmoid(features.dot(W1) + b1)
A2 = sigmoid(A1.dot(W2) + b2)
return int((A2 > 0.5).flatten()[0])
# ─── Main: load image, extract feature, classify
─────────────────────────────
if __name__ == "__main__":
# Load your 2×2 PNG
img = Image.open("test.png").convert("RGB")
# Take the first pixel (0,0) as our feature
r, g, _ = img.getpixel((0, 0))
# Normalize to [0,1]
x_feat = r / 255.0
y_feat = g / 255.0
label = predict(np.array([[x_feat, y_feat]]))
print("Prediction:", "Red" if label == 1 else "Blue")