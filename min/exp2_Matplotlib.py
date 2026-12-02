"""Experiment 2 — Linear and Polynomial Regression on Auto MPG.

Includes the Matplotlib visualizations from the original lab notebook:
1. Engine displacement vs MPG scatter plot.
2. Linear and polynomial regression curves (degrees 1–5).
3. Mean Squared Error comparison by degree.
4. R-squared comparison by degree.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------------------------
# 1. Load and prepare the Auto MPG dataset
# ---------------------------------------------------------------------
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
df = pd.read_csv(url)

data = df[["displacement", "mpg"]].dropna()
X = data[["displacement"]]
y = data["mpg"]

# Visualization 1 — Explore the relationship between displacement and MPG.
plt.figure(figsize=(8, 5))
plt.scatter(X, y)
plt.xlabel("Engine Displacement")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Engine Displacement vs MPG")
plt.grid(True)
plt.show()

# ---------------------------------------------------------------------
# 2. Split the dataset
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ---------------------------------------------------------------------
# 3. Train linear and polynomial regression models (degrees 1–5)
# ---------------------------------------------------------------------
results = []
models = {}

for degree in range(1, 6):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    y_pred = model.predict(X_test_poly)

    results.append([
        "Linear" if degree == 1 else "Polynomial",
        degree,
        mean_squared_error(y_test, y_pred),
        r2_score(y_test, y_pred)
    ])

    # Keep the fitted transformer and model for drawing the curves later.
    models[degree] = {"poly": poly, "model": model}

# Keep results_df as a DataFrame; convert it to text only when printing.
results_df = pd.DataFrame(
    results, columns=["Model", "Degree", "MSE", "R2-Score"]
)
print("\nRegression Results")
print(results_df.to_string(index=False))

# ---------------------------------------------------------------------
# 4. Visualization 2 — Plot the fitted regression curves
# ---------------------------------------------------------------------
X_plot = pd.DataFrame({
    "displacement": np.linspace(
        X["displacement"].min(), X["displacement"].max(), 300
    )
})

plt.figure(figsize=(10, 6))
plt.scatter(X["displacement"], y, label="Actual Data")

for degree in range(1, 6):
    poly = models[degree]["poly"]
    model = models[degree]["model"]
    X_plot_poly = poly.transform(X_plot)
    y_plot = model.predict(X_plot_poly)

    label = "Linear Regression" if degree == 1 else f"Polynomial Degree {degree}"
    plt.plot(X_plot["displacement"], y_plot, label=label)

plt.xlabel("Engine Displacement")
plt.ylabel("Miles Per Gallon (MPG)")
plt.title("Linear and Polynomial Regression: Displacement vs MPG")
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------------------------------------------------
# 5. Visualization 3 — Compare Mean Squared Error
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))
bars = plt.bar(results_df["Degree"].astype(str), results_df["MSE"])
plt.bar_label(bars, fmt="%.2f", padding=3)
plt.xlabel("Polynomial Degree")
plt.ylabel("Mean Squared Error")
plt.title("Comparison of MSE")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.show()

# ---------------------------------------------------------------------
# 6. Visualization 4 — Compare R-squared scores
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(results_df["Degree"], results_df["R2-Score"], marker="o")
plt.xlabel("Polynomial Degree")
plt.ylabel("R-squared")
plt.title("Comparison of R-squared")
plt.grid(True)
plt.show()
