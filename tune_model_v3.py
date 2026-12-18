
import pandas as pd
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
models_folder = project_folder / "models"

# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading training and validation data...")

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

print("Data loaded successfully!")


# ==========================================
# 3. DEFINE EXPERIMENTS
# ==========================================

C_values = [0.1, 0.5, 1.0, 2.0]

class_weights = [
    None,
    "balanced"
]

results = []


# ==========================================
# 4. TRAIN MODELS
# ==========================================

experiment_number = 1

for weight in class_weights:

    for c_value in C_values:

        print("\n" + "=" * 55)

        print("EXPERIMENT:", experiment_number)
        print("C VALUE:", c_value)
        print("CLASS WEIGHT:", weight)

        model = LogisticRegression(
            max_iter=1000,
            C=c_value,
            solver="lbfgs",
            class_weight=weight
        )

        print("\nTraining model...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        # Calculate metrics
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

        # Get Neutral F1
        report = classification_report(
            y_validation,
            predictions,
            output_dict=True,
            zero_division=0
        )

        neutral_f1 = report["Neutral"]["f1-score"]

        neutral_recall = report["Neutral"]["recall"]

        print("\nAccuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Weighted F1:", round(weighted_f1, 4))
        print("Neutral F1:", round(neutral_f1, 4))
        print("Neutral Recall:", round(neutral_recall, 4))

        results.append({
            "C": c_value,
            "Class Weight": str(weight),
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
            "Weighted F1": weighted_f1,
            "Neutral F1": neutral_f1,
            "Neutral Recall": neutral_recall
        })

        experiment_number += 1


# ==========================================
# 5. COMPARE EXPERIMENTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n" + "=" * 70)
print("FINAL HYPERPARAMETER COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ==========================================
# 6. SAVE RESULTS
# ==========================================

results_df.to_csv(
    data_folder / "tuning_results_v3.csv",
    index=False
)

print("\nResults saved to data/tuning_results_v3.csv")

print("\nTUNING COMPLETED!")
