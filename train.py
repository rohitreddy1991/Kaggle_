import os, joblib, mlflow, mlflow.sklearn
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Load data from the local data/ folder
df = pd.read_csv("data/train.csv").drop(columns=["id"], errors="ignore")
X = df.drop(columns=["Target"]).astype(float)
y = df["Target"]

# 2. Preprocessing + model in ONE pipeline
cat_cols = ["Course"]
num_cols = [c for c in X.columns if c not in cat_cols]
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols),
])
params = {"n_estimators": 200, "max_depth": 20}
pipe = Pipeline([
    ("pre", pre),
    ("model", RandomForestClassifier(**params, class_weight="balanced",
                                     random_state=42, n_jobs=-1)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Train + track with MLflow
mlflow.set_experiment("Student_Risk_Prediction")
with mlflow.start_run():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    mlflow.log_params(params)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(
        pipe,
        name="model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

print("Accuracy:", acc)
print(classification_report(y_test, y_pred))

# 4. Save report artifacts + model
os.makedirs("plots", exist_ok=True)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.savefig("plots/results.png", bbox_inches="tight")
with open("metrics.txt", "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n\n{classification_report(y_test, y_pred)}")
joblib.dump(pipe, "model.pkl")