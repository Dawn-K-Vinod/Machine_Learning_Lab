"""Experiment 1 — Linear Regression with Gradient Descent and Normal Equation.

Includes the two visualizations used in the original lab notebook:
1. Actual test data and the Normal Equation regression line.
2. Gradient Descent cost convergence over training iterations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------------------------
# 1. Load and prepare the California Housing dataset
# ---------------------------------------------------------------------
housing = fetch_california_housing()
data = pd.DataFrame(housing.data, columns=housing.feature_names)
data["Price"] = housing.target

X = data[["AveRooms"]].values
y = data["Price"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize the feature for Gradient Descent.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------
# 2. Linear Regression using Gradient Descent
# ---------------------------------------------------------------------
w = 0
b = 0
learning_rate = 0.01
epochs = 1000
n = len(y_train)
x = X_train_scaled.flatten()

# Store one cost value per epoch so we can plot convergence later.
cost_history = []

for i in range(epochs):
    y_pred = w * x + b

    dw = (1 / n) * np.sum((y_pred - y_train) * x)
    db = (1 / n) * np.sum(y_pred - y_train)

    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Same cost calculation used in the original notebook.
    cost = (1 / (2 * n)) * np.sum((y_pred - y_train) ** 2)
    cost_history.append(cost)

y_pred_gd = w * X_test_scaled.flatten() + b

print("Gradient Descent")
print("Weight:", w, "Bias:", b)
print("MSE:", mean_squared_error(y_test, y_pred_gd))
print("R2:", r2_score(y_test, y_pred_gd))

# ---------------------------------------------------------------------
# 3. Linear Regression using the Normal Equation
# ---------------------------------------------------------------------
X_train_ne = np.c_[np.ones((len(X_train), 1)), X_train]
X_test_ne = np.c_[np.ones((len(X_test), 1)), X_test]

theta = np.linalg.inv(X_train_ne.T @ X_train_ne) @ X_train_ne.T @ y_train
y_pred_ne = X_test_ne @ theta

print("\nNormal Equation")
print("Intercept:", theta[0], "Slope:", theta[1])
print("MSE:", mean_squared_error(y_test, y_pred_ne))
print("R2:", r2_score(y_test, y_pred_ne))

# ---------------------------------------------------------------------
# 4. Visualization 1 — Actual data and regression line
# ---------------------------------------------------------------------
# Sort X_test and reorder predictions with the same indices.
# This makes the connected regression line progress from left to right.
index = np.argsort(X_test.flatten())

plt.figure(figsize=(8, 5))

plt.scatter(
    X_test,
    y_test,
    color="blue",
    label="Actual Data"
)

plt.plot(
    X_test.flatten()[index],
    y_pred_ne[index],
    color="red",
    linewidth=1,
    label="Regression line"
)

plt.title("Linear Regression")
plt.xlabel("Average rooms")
plt.ylabel("Median House Value")
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------------------------------------------------
# 5. Visualization 2 — Gradient Descent cost convergence
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))

plt.plot(
    cost_history,
    color="navy",
    linewidth=2
)

plt.title("Gradient Descent Cost Convergence Curve")
plt.xlabel("Iterations")
plt.ylabel("Cost J(θ)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
