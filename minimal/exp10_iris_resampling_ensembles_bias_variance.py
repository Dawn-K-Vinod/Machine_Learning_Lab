"""Experiment 10 — Resampling, Ensembles, and Bias-Variance on Iris."""

# --- Part 1: Import libraries and load the Iris dataset ---
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

SEED = 42
iris = load_iris()
X = iris.data
y = iris.target

print("Dataset shape:", X.shape)
print("Missing values:", np.isnan(X).sum())
print("Classes:", iris.target_names)

# Keep a final test set separate from model selection.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
print("\nTraining/validation samples:", len(X_train))
print("Final test samples:", len(X_test))


def evaluate_predictions(actual, predicted):
    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual, predicted, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    return accuracy, macro_f1


# --- Part 2: Demonstrate one bootstrap sample and its OOB observations ---
rng = np.random.default_rng(SEED)
number_of_flowers = len(X_train)
all_indices = np.arange(number_of_flowers)

sample_indices = rng.choice(
    all_indices, size=number_of_flowers, replace=True
)
unique_indices = np.unique(sample_indices)
oob_indices = np.setdiff1d(all_indices, unique_indices)

print("\nOne Bootstrap Sample")
print("First 20 sampled row numbers:", sample_indices[:20])
print("Total draws:", len(sample_indices))
print("Different flowers selected:", len(unique_indices))
print("Flowers left for OOB evaluation:", len(oob_indices))

# --- Part 3: Bootstrap OOB evaluation (100 repetitions) ---
rng = np.random.default_rng(SEED)
bootstrap_accuracy = []
bootstrap_f1 = []

for _ in range(100):
    sample_indices = rng.choice(
        all_indices, size=number_of_flowers, replace=True
    )
    oob_indices = np.setdiff1d(all_indices, np.unique(sample_indices))

    if len(oob_indices) == 0:
        continue

    model = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    model.fit(X_train[sample_indices], y_train[sample_indices])
    predictions = model.predict(X_train[oob_indices])
    accuracy, macro_f1 = evaluate_predictions(y_train[oob_indices], predictions)
    bootstrap_accuracy.append(accuracy)
    bootstrap_f1.append(macro_f1)

print("\nBootstrap OOB repetitions evaluated:", len(bootstrap_accuracy))
print("Mean accuracy:", round(np.mean(bootstrap_accuracy), 4))
print("Mean macro F1:", round(np.mean(bootstrap_f1), 4))

# --- Part 4: Five-fold stratified cross-validation ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_accuracy = []
cv_f1 = []

for fold, (fit_indices, validation_indices) in enumerate(
    cv.split(X_train, y_train), start=1
):
    model = DecisionTreeClassifier(max_depth=3, random_state=SEED)
    model.fit(X_train[fit_indices], y_train[fit_indices])
    predictions = model.predict(X_train[validation_indices])
    accuracy, macro_f1 = evaluate_predictions(
        y_train[validation_indices], predictions
    )
    cv_accuracy.append(accuracy)
    cv_f1.append(macro_f1)
    print(f"Fold {fold}: accuracy={accuracy:.4f}, macro F1={macro_f1:.4f}")

# --- Part 5: Compare bootstrap and cross-validation ---
resampling_table = pd.DataFrame({
    "Method": ["Bootstrap OOB", "5-fold cross-validation"],
    "Mean accuracy": [np.mean(bootstrap_accuracy), np.mean(cv_accuracy)],
    "Accuracy SD": [
        np.std(bootstrap_accuracy, ddof=1), np.std(cv_accuracy, ddof=1)
    ],
    "Mean macro F1": [np.mean(bootstrap_f1), np.mean(cv_f1)],
    "Macro F1 SD": [
        np.std(bootstrap_f1, ddof=1), np.std(cv_f1, ddof=1)
    ],
})
print("\nResampling Comparison")
print(resampling_table.round(4).to_string(index=False))

# --- Part 6: Select tree depth using cross-validation ---
depths = list(range(1, 11))
training_errors = []
validation_errors = []

for depth in depths:
    fold_training_errors = []
    fold_validation_errors = []

    for fit_indices, validation_indices in cv.split(X_train, y_train):
        model = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        model.fit(X_train[fit_indices], y_train[fit_indices])

        train_predictions = model.predict(X_train[fit_indices])
        validation_predictions = model.predict(X_train[validation_indices])
        fold_training_errors.append(
            1 - accuracy_score(y_train[fit_indices], train_predictions)
        )
        fold_validation_errors.append(
            1 - accuracy_score(y_train[validation_indices], validation_predictions)
        )

    training_errors.append(np.mean(fold_training_errors))
    validation_errors.append(np.mean(fold_validation_errors))

best_depth = depths[int(np.argmin(validation_errors))]
depth_table = pd.DataFrame({
    "Depth": depths,
    "Training error": training_errors,
    "Validation error": validation_errors,
})
print("\nTree Depth Selection")
print("Selected maximum depth:", best_depth)
print(depth_table.round(4).to_string(index=False))

# --- Part 7: Train a single tree, bagging, AdaBoost, and selected tree ---
single_tree = DecisionTreeClassifier(random_state=SEED)
bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=SEED),
    n_estimators=100,
    random_state=SEED,
)
boosting = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
    n_estimators=100,
    learning_rate=0.5,
    random_state=SEED,
)
selected_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=SEED)

models = {
    "Single tree": single_tree,
    "Bagging": bagging,
    "AdaBoost": boosting,
    "CV-selected tree": selected_tree,
}

for model in models.values():
    model.fit(X_train, y_train)

# --- Part 8: Final evaluation on the reserved test set ---
results = []
for name, model in models.items():
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_test, predictions, labels=[0, 1, 2],
        average="macro", zero_division=0
    )
    results.append([name, accuracy, precision, recall, macro_f1])

test_table = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1"
])
print("\nFinal Test-Set Comparison")
print(test_table.round(4).to_string(index=False))
