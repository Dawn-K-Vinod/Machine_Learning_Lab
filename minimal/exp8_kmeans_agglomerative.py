"""Experiment 8 — K-Means and Agglomerative Clustering."""

# --- Part 1: Load and inspect the data ---
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

DATA_FILE = "Mall_Customers.csv"

if not Path(DATA_FILE).is_file():
    raise FileNotFoundError(
        f"'{DATA_FILE}' was not found. Place Mall_Customers.csv in the "
        "current working directory or change DATA_FILE in this script."
    )

df = pd.read_csv(DATA_FILE)
print("First five rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# --- Part 2: Select and scale the clustering features ---
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Part 3: Elbow method (numerical values instead of a plot) ---
inertias = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

print("\nElbow Method")
print(pd.DataFrame({"K": range(1, 11), "Inertia": inertias}).to_string(index=False))

# --- Part 4: K-Means and Agglomerative clustering ---
k = 5  # The value used in the original experiment

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

hierarchical = AgglomerativeClustering(n_clusters=k, linkage="ward")
hierarchical_labels = hierarchical.fit_predict(X_scaled)

# Agglomerative clustering has no built-in inertia attribute.
def calculate_inertia(X, labels):
    total = 0.0
    for cluster in np.unique(labels):
        points = X[labels == cluster]
        centroid = points.mean(axis=0)
        total += np.sum((points - centroid) ** 2)
    return total

# --- Part 5: Evaluate and compare the two algorithms ---
results = pd.DataFrame({
    "Algorithm": ["K-Means", "Agglomerative"],
    "Inertia": [
        kmeans.inertia_,
        calculate_inertia(X_scaled, hierarchical_labels),
    ],
    "Silhouette Score": [
        silhouette_score(X_scaled, kmeans_labels),
        silhouette_score(X_scaled, hierarchical_labels),
    ],
})

print(f"\nClustering results (K={k})")
print(results.to_string(index=False))
print("\nCluster sizes:")
print("K-Means:", np.bincount(kmeans_labels))
print("Agglomerative:", np.bincount(hierarchical_labels))
