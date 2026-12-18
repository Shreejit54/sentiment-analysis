
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 60)
print("FINAL MODEL EVALUATION V8")
print("=" * 60)

# 1. Load datasets
print("\nLoading datasets...")

X_train = joblib.load("models/X_train_v2.pkl")
X_test = joblib.load("models/X_test_v2.pkl")

y_train = pd.read_csv("data/y_train_v2.csv").squeeze()
y_test = pd.read_csv("data/y_test_v2.csv").squeeze()

print("Training records:", len(y_train))
print("Testing records:", len(y_test))

# 2. Train selected model
print("\nTraining selected Logistic Regression model...")

model = LogisticRegression(
    C=0.2,
    class_weight="balanced",
    max_iter=1000,
    solver="lbfgs"
)

model.fit(X_train, y_train)

# 3. Predict probabilities
print("\nGenerating test predictions...")

probabilities = model.predict_proba(X_test)

classes = list(model.classes_)
neutral_index = classes.index("Neutral")

# 4. Apply selected threshold
threshold = 0.35

predictions = model.predict(X_test).astype(object)

neutral_mask = probabilities[:, neutral_index] >= threshold

predictions[neutral_mask] = "Neutral"

# 5. Evaluate model
accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test, predictions, average="macro"
)

neutral_f1 = f1_score(
    y_test,
    predictions,
    labels=["Neutral"],
    average="macro",
    zero_division=0
)

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

print("Neutral threshold:", threshold)
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Neutral F1:", round(neutral_f1, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=["Negative", "Neutral", "Positive"],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    predictions,
    labels=["Negative", "Neutral", "Positive"]
))

# 6. Save final model and configuration
print("\nSaving final model...")

vectorizer = joblib.load("models/tfidf_vectorizer_v2.pkl")

joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer,
        "neutral_threshold": threshold
    },
    "models/final_sentiment_model_v8.pkl"
)

print("Saved: models/final_sentiment_model_v8.pkl")

print("\nFINAL EVALUATION V8 COMPLETED!")
