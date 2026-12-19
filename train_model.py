from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)

BASE = Path(__file__).parent
df = pd.read_csv(BASE / "data" / "customer_churn.csv")
X, y = df.drop(columns="churn"), df["churn"]
numeric = ["tenure_months", "monthly_charges"]
categorical = ["contract", "tech_support"]
preprocess = ColumnTransformer([
    ("numeric", StandardScaler(), numeric),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]
metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred, zero_division=0)),
    "recall": float(recall_score(y_test, pred, zero_division=0)),
    "f1": float(f1_score(y_test, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, prob)),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "test_rows": int(len(y_test)),
    "train_rows": int(len(y_train))
}
joblib.dump(model, BASE / "churn_model.joblib")
with open(BASE / "model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
print("Model training complete.")
for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
    print(f"{key.title()}: {metrics[key]:.3f}")
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))
print("Saved churn_model.joblib and model_metrics.json")
