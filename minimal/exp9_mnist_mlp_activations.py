"""Experiment 9 — MNIST Neural Network with Different Activation Functions."""

# --- Part 1: Import libraries and load MNIST ---
import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

print("Loading MNIST dataset...")
X, y = fetch_openml(
    "mnist_784", version=1, return_X_y=True, as_frame=False
)
X = X.astype("float32")
y = y.astype("int")
print("Dataset loaded:", X.shape)

# --- Part 2: Preprocess and create a smaller subset ---
X = X[:20000] / 255.0
y = y[:20000]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# --- Part 3: Train and compare activation functions ---
activations = ["logistic", "relu", "tanh"]
results = []

for activation in activations:
    model = MLPClassifier(
        hidden_layer_sizes=(128,),
        activation=activation,
        solver="adam",
        max_iter=100,
        batch_size=128,
        random_state=42,
        verbose=False,
    )

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results.append([activation, training_time, model.n_iter_, accuracy * 100])

    print(f"\nActivation: {activation}")
    print(f"Training time: {training_time:.2f} seconds")
    print("Iterations:", model.n_iter_)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

# --- Part 4: Display the comparison ---
comparison = pd.DataFrame(
    results,
    columns=["Activation", "Training Time (seconds)", "Iterations", "Accuracy (%)"],
)
print("\nActivation Function Comparison")
print(comparison.round(2).to_string(index=False))
