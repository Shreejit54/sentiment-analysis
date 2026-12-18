
import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
models_folder = project_folder / "models"

print("=" * 55)
print("TWITTER SENTIMENT ANALYSIS - LOGISTIC REGRESSION")
print("=" * 55)


# ==========================================
# 2. LOAD TF-IDF FEATURES AND LABELS
# ==========================================

print("\nLoading TF-IDF data...")

X_train = joblib.load(models_folder / "X_train_tfidf.pkl")
X_test = joblib.load(models_folder / "X_test_tfidf.pkl")

y_train = pd.read_csv(data_folder / "y_train.csv")["sentiment"]
y_test = pd.read_csv(data_folder / "y_test.csv")["sentiment"]

print("Data loaded successfully!")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training labels:", len(y_train))
print("Testing labels:", len(y_test))


# ==========================================
# 3. CREATE LOGISTIC REGRESSION MODEL
# ==========================================

print("\nCreating Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    solver="lbfgs"
)


# ==========================================
# 4. TRAIN THE MODEL
# ==========================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

print("\nMaking predictions...")

y_pred = model.predict(X_test)

print("Predictions completed!")


# ==========================================
# 6. MODEL ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 55)
print("MODEL EVALUATION RESULTS")
print("=" * 55)

print("\nAccuracy:", round(accuracy * 100, 2), "%")


# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

labels = ["Negative", "Neutral", "Positive"]

print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=labels,
    digits=4,
    zero_division=0
)

print(report)


# ==========================================
# 8. COMPLETE CONFUSION MATRIX
# ==========================================

print("\nCOMPLETE CONFUSION MATRIX")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {x}" for x in labels],
    columns=[f"Predicted {x}" for x in labels]
)

print(cm_df.to_string())


# ==========================================
# 9. SAVE INCORRECT PREDICTIONS
# ==========================================

print("\nSaving incorrect predictions...")

test_df = pd.read_csv(data_folder / "test_data.csv")

error_df = pd.DataFrame({
    "tweet": test_df["cleaned_content"],
    "actual_sentiment": y_test,
    "predicted_sentiment": y_pred
})

incorrect_predictions = error_df[
    error_df["actual_sentiment"] !=
    error_df["predicted_sentiment"]
]

error_path = data_folder / "incorrect_predictions.csv"

incorrect_predictions.to_csv(
    error_path,
    index=False
)

print("Incorrect predictions:", len(incorrect_predictions))
print("Error analysis file:", error_path)


# ==========================================
# 10. SAVE TRAINED MODEL
# ==========================================

model_path = models_folder / "sentiment_model.pkl"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Model location:", model_path)


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("TRAINING SUMMARY")
print("=" * 55)

print("Algorithm: Logistic Regression")
print("Training records:", len(y_train))
print("Testing records:", len(y_test))
print("Vocabulary features:", X_train.shape[1])
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Incorrect predictions:", len(incorrect_predictions))

print("\nMODEL TRAINING COMPLETED!")
print("=" * 55)
