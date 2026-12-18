
import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# ==========================================
# 1. PATHS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
models_folder = project_folder / "models"

print("=" * 55)
print("BEST SENTIMENT MODEL V3")
print("=" * 55)


# ==========================================
# 2. LOAD DATA
# ==========================================

X_train = joblib.load(
    models_folder / "X_train_v2.pkl"
)

X_validation = joblib.load(
    models_folder / "X_validation_v2.pkl"
)

y_train = pd.read_csv(
    data_folder / "y_train_v2.csv"
)["sentiment"]

y_validation = pd.read_csv(
    data_folder / "y_validation_v2.csv"
)["sentiment"]

validation_df = pd.read_csv(
    data_folder / "validation_data.csv"
)


# ==========================================
# 3. TRAIN BEST MODEL
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    C=0.1,
    solver="lbfgs",
    class_weight="balanced"
)

print("\nTraining best model...")

model.fit(X_train, y_train)

print("Training completed!")


# ==========================================
# 4. VALIDATION PREDICTIONS
# ==========================================

predictions = model.predict(X_validation)

print("\nACCURACY:",
      round(accuracy_score(y_validation, predictions) * 100, 2),
      "%")

print("MACRO F1:",
      round(f1_score(y_validation, predictions, average="macro"), 4))

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_validation,
        predictions,
        zero_division=0
    )
)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

labels = ["Negative", "Neutral", "Positive"]

print("\nCONFUSION MATRIX")

print(
    confusion_matrix(
        y_validation,
        predictions,
        labels=labels
    )
)


# ==========================================
# 6. SAVE BEST MODEL
# ==========================================

joblib.dump(
    model,
    models_folder / "best_sentiment_model_v3.pkl"
)

print("\nBest model saved successfully!")


# ==========================================
# 7. ERROR ANALYSIS DATASET
# ==========================================

error_df = validation_df.copy()

error_df["predicted_sentiment"] = predictions

error_df["correct_prediction"] = (
    error_df["sentiment"] ==
    error_df["predicted_sentiment"]
)

incorrect_df = error_df[
    error_df["correct_prediction"] == False
].copy()

incorrect_df.to_csv(
    data_folder / "validation_errors_v3.csv",
    index=False
)

print("\nTOTAL VALIDATION RECORDS:", len(error_df))

print("CORRECT PREDICTIONS:",
      error_df["correct_prediction"].sum())

print("INCORRECT PREDICTIONS:",
      len(incorrect_df))

print("\nERROR DISTRIBUTION")

print(
    incorrect_df.groupby(
        ["sentiment", "predicted_sentiment"]
    ).size().sort_values(ascending=False)
)

print("\nERROR FILE SAVED:")
print(data_folder / "validation_errors_v3.csv")

print("\nBEST MODEL V3 COMPLETED!")
