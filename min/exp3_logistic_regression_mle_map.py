"""Experiment 3 — Logistic Regression: MLE vs MAP (L1 and L2)."""

# --- Part 1: Imports ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
)

# --- Part 2: Load and prepare the dataset ---
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data,
    data.target,
    test_size=0.2,
    random_state=42,
    stratify=data.target,
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Part 3: Define the three Logistic Regression models ---
models = {
    "MLE": LogisticRegression(
        C=np.inf,
        max_iter=5000,
        random_state=42,
    ),
    "MAP (L2)": LogisticRegression(
        C=1.0,
        l1_ratio=0.0,
        max_iter=5000,
        random_state=42,
    ),
    "MAP (L1)": LogisticRegression(
        C=1.0,
        l1_ratio=1.0,
        solver="liblinear",
        max_iter=5000,
        random_state=42,
    ),
}

# --- Part 4: Train, predict, and evaluate the models ---
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Zero coefficients:", np.sum(model.coef_ == 0))

    results.append([name, accuracy, precision, recall, f1])

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"],
)

# --- Part 5: Performance comparison bar chart ---
ax = results_df.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6),
)

plt.title("Performance Comparison: MLE vs MAP-L2 vs MAP-L1")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0.85, 1.02)
plt.xticks(rotation=0)
plt.legend(title="Metric")
plt.grid(axis="y", alpha=0.3)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=-2)

plt.tight_layout()
plt.show()

# --- Part 6: ROC curves (full view) ---
plt.figure(figsize=(9, 7))

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={roc_auc:.3f})",
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier",
)
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve: MLE vs MAP L2 vs MAP L1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Part 7: ROC curves (zoomed view) ---
plt.figure(figsize=(9, 7))

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={roc_auc:.3f})",
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier",
)
plt.xlim(0, 0.15)
plt.ylim(0.75, 1.01)
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("ROC Curve: MLE vs MAP L2 vs MAP L1 (Zoomed)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
