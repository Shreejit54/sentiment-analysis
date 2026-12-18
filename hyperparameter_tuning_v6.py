
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

print("=" * 60)
print("HYPERPARAMETER TUNING V6")
print("=" * 60)

# Load existing TF-IDF matrices
print("\nLoading TF-IDF matrices...")

X_train = joblib.load("models/X_train_v2.pkl")
X_val = joblib.load("models/X_validation_v2.pkl")

y_train = pd.read_csv("data/y_train_v2.csv").squeeze()
y_val = pd.read_csv("data/y_validation_v2.csv").squeeze()

# Experiments
experiments = [
    (0.05, "balanced"),
    (0.10, "balanced"),
    (0.20, "balanced"),
    (0.50, "balanced"),
    (0.10, None),
    (0.20, None),
    (0.50, None)
]

results = []

for C, weight in experiments:

    print("\n" + "=" * 60)
    print(f"Testing C={C}, class_weight={weight}")
    print("=" * 60)

    model = LogisticRegression(
        C=C,
        class_weight=weight,
        max_iter=1000,
        solver="lbfgs"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val, predictions, average="macro"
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

    neutral_recall = report["Neutral"]["recall"]

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Neutral F1:", round(neutral_f1, 4))
    print("Neutral Recall:", round(neutral_recall, 4))

    results.append({
        "C": C,
        "Class_Weight": str(weight),
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Neutral_F1": neutral_f1,
        "Neutral_Recall": neutral_recall
    })

# Save results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

results_df.to_csv(
    "data/hyperparameter_results_v6.csv",
    index=False
)

print("\nFINAL RESULTS")
print(results_df.to_string(index=False))

print("\nSaved: data/hyperparameter_results_v6.csv")
print("\nV6 COMPLETED!")
