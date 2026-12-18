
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
# 1. PROJECT PATHS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
models_folder = project_folder / "models"

print("=" * 55)
print("LOGISTIC REGRESSION MODEL COMPARISON")
print("=" * 55)


# ==========================================
# 2. LOAD TF-IDF MATRICES
# ==========================================

print("\nLoading TF-IDF matrices...")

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

print("Matrices loaded successfully!")


# ==========================================
# 3. DEFINE MODELS
# ==========================================

models = {
    "Model A - Standard": LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs"
    ),

    "Model B - Balanced": LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        class_weight="balanced"
    )
}


# ==========================================
# 4. TRAIN AND EVALUATE
# ==========================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print(model_name)
    print("=" * 55)

    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed!")

    # Predictions on validation data
    predictions = model.predict(X_validation)

    # Metrics
    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_validation,
        predictions,
        average="weighted"
    )

    print("\nACCURACY:", round(accuracy * 100, 2), "%")

    print("MACRO F1:", round(macro_f1, 4))

    print("WEIGHTED F1:", round(weighted_f1, 4))

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_validation,
            predictions,
            zero_division=0
        )
    )

    print("CONFUSION MATRIX")

    labels = ["Negative", "Neutral", "Positive"]

    print(
        confusion_matrix(
            y_validation,
            predictions,
            labels=labels
        )
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    # Save each trained model
    filename = (
        "logistic_regression_standard_v2.pkl"
        if model_name == "Model A - Standard"
        else "logistic_regression_balanced_v2.pkl"
    )

    joblib.dump(
        model,
        models_folder / filename
    )

    print("\nModel saved:", filename)


# ==========================================
# 5. COMPARE BOTH MODELS
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nMODEL TRAINING AND COMPARISON COMPLETED!")
