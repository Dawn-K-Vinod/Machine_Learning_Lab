"""Experiment 4 — Naive Bayes Text Classification on 20 Newsgroups.

Includes the original notebook's grouped performance-comparison bar chart.
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------------------------------------------------------------
# 1. Load the 20 Newsgroups train and test data
# ---------------------------------------------------------------------
train_data = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes"),
)
test_data = fetch_20newsgroups(
    subset="test",
    remove=("headers", "footers", "quotes"),
)

X_train_text, y_train = train_data.data, train_data.target
X_test_text, y_test = test_data.data, test_data.target

# ---------------------------------------------------------------------
# 2. Create word-count and binary word-presence feature matrices
# ---------------------------------------------------------------------
vectorizer = CountVectorizer(stop_words="english", min_df=2)
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

binary_vectorizer = CountVectorizer(
    stop_words="english",
    min_df=2,
    binary=True,
)
X_train_binary = binary_vectorizer.fit_transform(X_train_text)
X_test_binary = binary_vectorizer.transform(X_test_text)

# ---------------------------------------------------------------------
# 3. Train and evaluate both Naive Bayes models
# ---------------------------------------------------------------------
models = [
    ("Multinomial NB", MultinomialNB(), X_train, X_test),
    ("Bernoulli NB", BernoulliNB(), X_train_binary, X_test_binary),
]

results = []

for name, model, Xtr, Xte in models:
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro")
    recall = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print("Precision (macro):", precision)
    print("Recall (macro):", recall)
    print("F1 (macro):", f1)

    # Store the same evaluation metrics so they can be plotted afterward.
    results.append([name, accuracy, precision, recall, f1])

# ---------------------------------------------------------------------
# 4. Visualization — Performance comparison (original notebook plot)
# ---------------------------------------------------------------------
results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score"],
)

ax = results_df.set_index("Model").plot(kind="bar", figsize=(11, 6))
plt.title("Performance Comparison: Multinomial NB vs Bernoulli NB")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0, 1.02)
plt.xticks(rotation=0)
plt.legend(title="Metric")
plt.grid(axis="y", alpha=0.3)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=2)

plt.tight_layout()
plt.show()
