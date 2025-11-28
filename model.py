import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Prepare results folder
os.makedirs("results", exist_ok=True)

# Load proxy image dataset
digits = load_digits()
X = digits.images
y = digits.target

# Flatten images for MLP
X = X.reshape((len(X), -1))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300)
clf.fit(X_train, y_train)

# Prediction
y_pred = clf.predict(X_test)

# Metrics
acc = accuracy_score(y_test, y_pred)

with open("results/mlp_metrics.txt", "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix (Proxy Image Classification)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.close()

print("Results saved in results/ folder.")
