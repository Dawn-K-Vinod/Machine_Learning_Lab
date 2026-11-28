"""Experiment 7 — Support Vector Machine on the Iris Dataset."""

# --- Part 1: Load and prepare the data ---
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X = iris.data
y = iris.target

print("Features:", iris.feature_names)
print("Classes:", iris.target_names)
print("Dataset shape:", X.shape)

# --- Part 2: Binary classification (Setosa vs Non-Setosa) ---
y_binary = (y != 0).astype(int)
X_two = X[:, [2, 3]]  # Petal length and petal width

X_train, X_test, y_train, y_test = train_test_split(
    X_two, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Part 3: Train and evaluate a linear SVM ---
linear_svm = SVC(kernel="linear", C=1.0)
linear_svm.fit(X_train, y_train)
y_pred = linear_svm.predict(X_test)

print("\nBinary Linear SVM")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Support vectors:", linear_svm.n_support_)
print(classification_report(
    y_test, y_pred, target_names=["Setosa", "Non-Setosa"]
))

# --- Part 4: Compare SVM kernels on all four features ---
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
    print(classification_report(
        y_test, y_pred, target_names=iris.target_names
    ))
