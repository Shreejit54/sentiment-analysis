
import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
models_folder = project_folder / "models"

models_folder.mkdir(exist_ok=True)

print("=" * 55)
print("TF-IDF VECTORIZATION V2")
print("=" * 55)


# ==========================================
# 2. LOAD THREE DATASETS
# ==========================================

print("\nLoading datasets...")

train_df = pd.read_csv(
    data_folder / "model_train_data.csv"
)

validation_df = pd.read_csv(
    data_folder / "validation_data.csv"
)

test_df = pd.read_csv(
    data_folder / "test_data.csv"
)

print("All datasets loaded successfully!")

print("Training:", train_df.shape)
print("Validation:", validation_df.shape)
print("Testing:", test_df.shape)


# ==========================================
# 3. SELECT TEXT AND LABELS
# ==========================================

X_train = train_df["cleaned_content"].fillna("")
X_validation = validation_df["cleaned_content"].fillna("")
X_test = test_df["cleaned_content"].fillna("")

y_train = train_df["sentiment"]
y_validation = validation_df["sentiment"]
y_test = test_df["sentiment"]


# ==========================================
# 4. CREATE TF-IDF VECTORIZER
# ==========================================

print("\nCreating TF-IDF vectorizer...")

tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)


# ==========================================
# 5. FIT ONLY ON TRAINING DATA
# ==========================================

print("\nFitting TF-IDF on training data...")

X_train_tfidf = tfidf.fit_transform(X_train)

print("Training vectorization completed!")


# ==========================================
# 6. TRANSFORM VALIDATION DATA
# ==========================================

print("\nTransforming validation data...")

X_validation_tfidf = tfidf.transform(X_validation)

print("Validation vectorization completed!")


# ==========================================
# 7. TRANSFORM TEST DATA
# ==========================================

print("\nTransforming testing data...")

X_test_tfidf = tfidf.transform(X_test)

print("Testing vectorization completed!")


# ==========================================
# 8. DISPLAY MATRIX SHAPES
# ==========================================

print("\nTF-IDF RESULTS")

print("Training:", X_train_tfidf.shape)
print("Validation:", X_validation_tfidf.shape)
print("Testing:", X_test_tfidf.shape)

print("Vocabulary size:", len(tfidf.vocabulary_))


# ==========================================
# 9. SAVE TF-IDF MATRICES
# ==========================================

print("\nSaving TF-IDF files...")

joblib.dump(
    tfidf,
    models_folder / "tfidf_vectorizer_v2.pkl"
)

joblib.dump(
    X_train_tfidf,
    models_folder / "X_train_v2.pkl"
)

joblib.dump(
    X_validation_tfidf,
    models_folder / "X_validation_v2.pkl"
)

joblib.dump(
    X_test_tfidf,
    models_folder / "X_test_v2.pkl"
)


# ==========================================
# 10. SAVE LABELS
# ==========================================

y_train.to_csv(
    data_folder / "y_train_v2.csv",
    index=False
)

y_validation.to_csv(
    data_folder / "y_validation_v2.csv",
    index=False
)

y_test.to_csv(
    data_folder / "y_test_v2.csv",
    index=False
)


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("TF-IDF V2 COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("Training records:", len(y_train))
print("Validation records:", len(y_validation))
print("Testing records:", len(y_test))

print("Vocabulary features:", X_train_tfidf.shape[1])

print("\nAll files saved successfully!")
