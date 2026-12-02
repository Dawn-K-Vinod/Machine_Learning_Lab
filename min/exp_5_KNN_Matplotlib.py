"""Experiment 5 — KNN Image Classification on Fashion-MNIST.

The supplied notebook has no Matplotlib visualization. This minimal version adds
one useful summary plot: test accuracy versus K, using the results already computed.
"""

import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------
# 1. Load and prepare Fashion-MNIST
# ---------------------------------------------------------------------
fashion_mnist = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
X, y = fashion_mnist.data, fashion_mnist.target.astype(int)

X_subset, _, y_subset, _ = train_test_split(
    X, y, train_size=12000, stratify=y, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X_subset, y_subset, test_size=2000, stratify=y_subset, random_state=42
)
X_train = X_train / 255.0
X_test = X_test / 255.0

# ---------------------------------------------------------------------
# 2. Train KNN models for different K values
# ---------------------------------------------------------------------
k_values = [1, 3, 5, 7, 9, 15]
results = {}

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean", n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[k] = (accuracy_score(y_test, y_pred), y_pred)
    print(f"K={k}: accuracy={results[k][0]:.4f}")

best_k = max(results, key=lambda k: results[k][0])
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
print(f"\nBest K: {best_k} (accuracy={results[best_k][0]:.4f})")
print(classification_report(y_test, results[best_k][1], target_names=class_names))

# ---------------------------------------------------------------------
# 3. Visualization — Test accuracy for each K
# ---------------------------------------------------------------------
accuracies = [results[k][0] for k in k_values]

plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker="o", linewidth=2)
plt.scatter(best_k, results[best_k][0], s=90, zorder=3, label=f"Best K = {best_k}")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Test Accuracy")
plt.title("KNN Accuracy vs Number of Neighbors")
plt.xticks(k_values)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()
