
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

print("=" * 60)
print("TF-IDF FEATURE ENGINEERING - V4")
print("=" * 60)

# 1. Load training and validation datasets
print("\nLoading datasets...")

train_df = pd.read_csv("data/model_train_data.csv")
val_df = pd.read_csv("data/validation_data.csv")

X_train = train_df["cleaned_content"].fillna("")
y_train = train_df["sentiment"]

X_val = val_df["cleaned_content"].fillna("")
y_val = val_df["sentiment"]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))

# 2. Define TF-IDF experiments
experiments = [
    {
        "name": "Baseline",
        "max_features": 50000,
        "ngram_range": (1, 2),
        "min_df": 2
    },
    {
        "name": "Word Trigrams",
        "max_features": 50000,
        "ngram_range": (1, 3),
        "min_df": 2
    },
    {
        "name": "More Features",
        "max_features": 75000,
        "ngram_range": (1, 2),
        "min_df": 2
    },
    {
        "name": "Higher Minimum Frequency",
        "max_features": 50000,
        "ngram_range": (1, 2),
        "min_df": 3
    }
]

results = []

# 3. Run experiments
for experiment in experiments:

    print("\n" + "=" * 60)
    print("Experiment:", experiment["name"])
    print("=" * 60)

    vectorizer = TfidfVectorizer(
        max_features=experiment["max_features"],
        ngram_range=experiment["ngram_range"],
        min_df=experiment["min_df"],
        sublinear_tf=True
    )

    print("\nCreating TF-IDF features...")

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    print("Training matrix:", X_train_tfidf.shape)
    print("Validation matrix:", X_val_tfidf.shape)
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    # 4. Train Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        C=0.1,
        class_weight="balanced",
        solver="lbfgs"
    )

    print("\nTraining model...")
    model.fit(X_train_tfidf, y_train)

    # 5. Evaluate on validation data
    predictions = model.predict(X_val_tfidf)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val, predictions, average="macro"
    )

    report = classification_report(
        y_val,
        predictions,
        output_dict=True,
        zero_division=0
    )

    neutral_f1 = report["Neutral"]["f1-score"]
    neutral_recall = report["Neutral"]["recall"]

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Neutral F1:", round(neutral_f1, 4))
    print("Neutral Recall:", round(neutral_recall, 4))

    results.append({
        "Experiment": experiment["name"],
        "Vocabulary": len(vectorizer.vocabulary_),
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Neutral_F1": neutral_f1,
        "Neutral_Recall": neutral_recall
    })

# 6. Compare all experiments
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

print("\n" + "=" * 60)
print("V4 EXPERIMENT RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))

# 7. Save results
results_df.to_csv(
    "data/tfidf_experiments_v4.csv",
    index=False
)

print("\nResults saved successfully!")
print("File: data/tfidf_experiments_v4.csv")
