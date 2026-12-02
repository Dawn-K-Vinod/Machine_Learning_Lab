"""Experiment 7 — Support Vector Machine on the Iris Dataset.

Includes the original notebook's binary linear-SVM decision-boundary plot,
with the support vectors highlighted.
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------
# 1. Load the Iris dataset
# ---------------------------------------------------------------------
iris = load_iris()
X = iris.data
y = iris.target

print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("Dataset shape:", X.shape)

# ---------------------------------------------------------------------
# 2. Binary classification: Setosa vs Non-Setosa
# ---------------------------------------------------------------------
y_binary = (y != 0).astype(int)
X_two = X[:, [2, 3]]  # Petal length and petal width

X_train, X_test, y_train, y_test = train_test_split(
    X_two, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------------------------------------------
# 3. Train and evaluate the binary linear SVM
# ---------------------------------------------------------------------
linear_svm = SVC(kernel="linear", C=1.0)
linear_svm.fit(X_train, y_train)
y_pred = linear_svm.predict(X_test)

print("\nBinary Linear SVM")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Support vectors:", linear_svm.n_support_)
print(classification_report(y_test, y_pred, target_names=["Setosa", "Non-Setosa"]))

# ---------------------------------------------------------------------
# 4. Visualization — Decision boundary and support vectors
# ---------------------------------------------------------------------
# Plot the standardized training samples used to fit the binary SVM.
plt.figure(figsize=(10, 7))
plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    c=y_train,
    s=60,
    cmap="coolwarm",
    edgecolors="k",
)

ax = plt.gca()
x_min, x_max = ax.get_xlim()
y_min, y_max = ax.get_ylim()
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200),
)

grid = np.c_[xx.ravel(), yy.ravel()]
Z = linear_svm.decision_function(grid).reshape(xx.shape)

# 0 is the decision boundary; -1 and +1 are the margin boundaries.
ax.contour(
    xx,
    yy,
    Z,
    levels=[-1, 0, 1],
    linestyles=["--", "-", "--"],
)

ax.scatter(
    linear_svm.support_vectors_[:, 0],
    linear_svm.support_vectors_[:, 1],
    s=180,
    facecolors="none",
    edgecolors="black",
    linewidth=2,
    label="Support Vectors",
)

plt.xlabel("Petal Length (Standardized)")
plt.ylabel("Petal Width (Standardized)")
plt.title("Linear SVM: Setosa vs Non-Setosa")
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 5. Compare SVM kernels using all four Iris features
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "Linear": SVC(kernel="linear", C=1.0),
    "Polynomial": SVC(kernel="poly", degree=3, C=1.0),
    "RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name} Kernel")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
