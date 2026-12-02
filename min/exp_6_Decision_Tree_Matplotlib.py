"""Experiment 6 — Customer Segmentation using an ID3-style Decision Tree.

Includes the original notebook's decision-tree diagram and feature-importance chart.
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------------------
# 1. Load and clean the Online Retail dataset
# ---------------------------------------------------------------------
df = pd.read_excel("Online Retail.xlsx")
df = df.dropna(subset=["CustomerID"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

# ---------------------------------------------------------------------
# 2. Aggregate transactions into customer-level features and labels
# ---------------------------------------------------------------------
customers = df.groupby("CustomerID").agg(
    TotalSpend=("TotalAmount", "sum"),
    TotalQuantity=("Quantity", "sum"),
    NumberOfTransactions=("InvoiceNo", "nunique"),
    NumberOfProducts=("StockCode", "nunique"),
    AverageOrderValue=("TotalAmount", "mean"),
).reset_index()

customers["Segment"] = pd.qcut(
    customers["TotalSpend"],
    q=3,
    labels=["Low Value", "Medium Value", "High Value"],
)

# ---------------------------------------------------------------------
# 3. Split the data and train the entropy-based decision tree
# ---------------------------------------------------------------------
features = [
    "TotalQuantity",
    "NumberOfTransactions",
    "NumberOfProducts",
    "AverageOrderValue",
]
X = customers[features]
y = customers["Segment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------------------------------------------------------------------
# 4. Visualization 1 — Decision-tree diagram (original notebook plot)
# ---------------------------------------------------------------------
# A smaller canvas than the notebook's 70 x 50 inches keeps the figure practical.
plt.figure(figsize=(18, 10))
plot_tree(
    model,
    feature_names=features,
    class_names=[str(class_name) for class_name in model.classes_],
    filled=True,
    rounded=True,
    proportion=False,
    fontsize=8,
)
plt.title("Customer Segmentation using ID3 Decision Tree")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 5. Visualization 2 — Feature importance (original notebook plot)
# ---------------------------------------------------------------------
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_,
})
importance_sorted = importance.sort_values("Importance", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(importance_sorted["Feature"], importance_sorted["Importance"])
plt.xlabel("Information-based importance")
plt.ylabel("Customer Behavior Feature")
plt.title("Feature Importance in Customer Segmentation")
plt.tight_layout()
plt.show()
