
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

print("=" * 60)
print("MODEL COMPARISON V5")
print("=" * 60)

# 1. Load datasets
print("\nLoading datasets...")

train_df = pd.read_csv("data/model_train_data.csv")
val_df = pd.read_csv("data/validation_data.csv")

X_train = train_df["cleaned_content"].fillna("")
y_train = train_df["sentiment"]

X_val = val_df["cleaned_content"].fillna("")
y_val = val_df["sentiment"]

# 2. Create word and trigram TF-IDF features
print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 3),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("Training matrix:", X_train_tfidf.shape)
print("Validation matrix:", X_val_tfidf.shape)

# 3. Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        C=0.1,
        class_weight="balanced"
    ),

    "Linear SVM": LinearSVC(
        C=0.1,
        class_weight="balanced"
    ),

    "Naive Bayes": MultinomialNB(
        alpha=0.5
    )
}

results = []

# 4. Train and evaluate
for name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_val_tfidf)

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

    neutral_recall = classification_report(
        y_val,
        predictions,
        labels=["Neutral"],
        output_dict=True,
        zero_division=0
    )["Neutral"]["recall"]

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Neutral F1:", round(neutral_f1, 4))
    print("Neutral Recall:", round(neutral_recall, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_val, predictions,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Neutral_F1": neutral_f1,
        "Neutral_Recall": neutral_recall
    })

# 5. Save results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

results_df.to_csv(
    "data/model_comparison_v5.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved to data/model_comparison_v5.csv")
print("\nMODEL COMPARISON V5 COMPLETED!")
