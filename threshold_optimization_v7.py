
import pandas as pd
import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

print("=" * 60)
print("DECISION THRESHOLD OPTIMIZATION V7")
print("=" * 60)

# Load training and validation data
X_train = joblib.load("models/X_train_v2.pkl")
X_val = joblib.load("models/X_validation_v2.pkl")

y_train = pd.read_csv("data/y_train_v2.csv").squeeze()
y_val = pd.read_csv("data/y_validation_v2.csv").squeeze()

# Train selected model
print("\nTraining Logistic Regression...")

model = LogisticRegression(
    C=0.2,
    class_weight="balanced",
    max_iter=1000,
    solver="lbfgs"
)

model.fit(X_train, y_train)

# Get probabilities
probabilities = model.predict_proba(X_val)

classes = list(model.classes_)
neutral_index = classes.index("Neutral")

# Default predictions
default_predictions = model.predict(X_val)

results = []

# Test Neutral probability thresholds
thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]

for threshold in thresholds:

    predictions = default_predictions.copy()

    # Predict Neutral when its probability reaches threshold
    neutral_mask = (
        probabilities[:, neutral_index] >= threshold
    )

    predictions[neutral_mask] = "Neutral"

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    neutral_f1 = f1_score(
        y_val,
        predictions,
        labels=["Neutral"],
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_val,
        predictions,
        labels=["Neutral"],
        output_dict=True,
        zero_division=0
    )

    neutral_precision = report["Neutral"]["precision"]
    neutral_recall = report["Neutral"]["recall"]

    print("\nThreshold:", threshold)
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Neutral F1:", round(neutral_f1, 4))
    print("Neutral Precision:", round(neutral_precision, 4))
    print("Neutral Recall:", round(neutral_recall, 4))

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Neutral_F1": neutral_f1,
        "Neutral_Precision": neutral_precision,
        "Neutral_Recall": neutral_recall
    })

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/threshold_results_v7.csv",
    index=False
)

print("\n" + "=" * 60)
print("THRESHOLD COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nSaved: data/threshold_results_v7.csv")
print("\nV7 COMPLETED!")
