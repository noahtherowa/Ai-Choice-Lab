import numpy as np
import matplotlib.pyplot as plt

from typing import Tuple
# ─── Data Creation
────────────────────────────────────────────────────────────
def create_dataset(n_points: int = 100) -> Tuple[np.ndarray,
np.ndarray]:
"""
Generate random 2D points X and labels Y (1 if x > y else 0).
"""
np.random.seed(0)
X = np.random.rand(n_points, 2)
Y = (X[:, 0] > X[:, 1]).astype(int).reshape(-1, 1)
return X, Y
# ─── Initialization
───────────────────────────────────────────────────────────
def init_params(input_size: int, hidden_size: int, output_size: int):
"""
Initialize weights and biases for a 1-hidden-layer NN.
"""
W1 = np.random.randn(input_size, hidden_size)
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size)
b2 = np.zeros((1, output_size))
return W1, b1, W2, b2
# ─── Activation
────────────────────────────────────────────────────────────────
def sigmoid(z: np.ndarray) -> np.ndarray:
return 1 / (1 + np.exp(-z))
def sigmoid_deriv(z: np.ndarray) -> np.ndarray:
s = sigmoid(z)
return s * (1 - s)
# ─── Forward & Backward Pass
─────────────────────────────────────────────────
def forward(X, W1, b1, W2, b2):

created & modified with ChatGPT

Z1 = X.dot(W1) + b1
A1 = sigmoid(Z1)
Z2 = A1.dot(W2) + b2
A2 = sigmoid(Z2)
return Z1, A1, Z2, A2
def backward(X, Y, Z1, A1, Z2, A2, W2):
m = X.shape[0]
# output layer gradients
dZ2 = (A2 - Y) * sigmoid_deriv(Z2)
dW2 = A1.T.dot(dZ2) / m
db2 = np.sum(dZ2, axis=0, keepdims=True) / m
# hidden layer gradients
dZ1 = dZ2.dot(W2.T) * sigmoid_deriv(Z1)
dW1 = X.T.dot(dZ1) / m
db1 = np.sum(dZ1, axis=0, keepdims=True) / m
return dW1, db1, dW2, db2
# ─── Training Loop
────────────────────────────────────────────────────────────
def train(X, Y, hidden_size=3, epochs=1000, lr=0.1):
input_size = X.shape[1]
W1, b1, W2, b2 = init_params(input_size, hidden_size, 1)
for epoch in range(1, epochs+1):
Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)
dW1, db1, dW2, db2 = backward(X, Y, Z1, A1, Z2, A2, W2)
# update
W1 -= lr * dW1
b1 -= lr * db1
W2 -= lr * dW2
b2 -= lr * db2
if epoch % 100 == 0:
loss = np.mean(np.abs(A2 - Y))
print(f"[Epoch {epoch}] Loss={loss:.4f}")

return W1, b1, W2, b2
# ─── Plotting
─────────────────────────────────────────────────────────────────

created & modified with ChatGPT

def plot_decision_boundary(X, Y, W1, b1, W2, b2):
# grid
xx, yy = np.meshgrid(np.linspace(0,1,200), np.linspace(0,1,200))
grid = np.c_[xx.ravel(), yy.ravel()]
# predict on grid
_, A1g, _, A2g = forward(grid, W1, b1, W2, b2)
Z = A2g.reshape(xx.shape)
plt.contourf(xx, yy, Z, levels=[0,0.5,1], alpha=0.5)
plt.scatter(X[:,0], X[:,1], c=Y.flatten(), cmap='bwr',
edgecolor='k')
plt.title("Decision Boundary")
plt.show()
if __name__ == "__main__":
X, Y = create_dataset()
W1, b1, W2, b2 = train(X, Y)
plot_decision_boundary(X, Y, W1, b1, W2, b2)
# Save parameters for later testing
np.savez("model_params.npz", W1=W1, b1=b1, W2=W2, b2=b2)