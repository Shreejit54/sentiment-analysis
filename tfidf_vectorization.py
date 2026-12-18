
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# 1. PROJECT PATH
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

# 2. LOAD TRAINING AND TESTING DATA
train_df = pd.read_csv(data_folder / "train_data.csv")
test_df = pd.read_csv(data_folder / "test_data.csv")

print("Datasets loaded successfully!")
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# 3. SELECT TEXT DATA
X_train = train_df["cleaned_content"].fillna("")
X_test = test_df["cleaned_content"].fillna("")

y_train = train_df["sentiment"]
y_test = test_df["sentiment"]

# 4. CREATE TF-IDF VECTORIZER
tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

# 5. FIT ON TRAINING DATA
X_train_tfidf = tfidf.fit_transform(X_train)

# 6. TRANSFORM TESTING DATA
X_test_tfidf = tfidf.transform(X_test)

# 7. DISPLAY RESULTS
print("\nTF-IDF VECTORIZATION COMPLETED!")

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

print("Number of vocabulary words:", len(tfidf.vocabulary_))

# 8. SAVE VECTORIZER AND DATA
models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)

joblib.dump(tfidf, models_folder / "tfidf_vectorizer.pkl")
joblib.dump(X_train_tfidf, models_folder / "X_train_tfidf.pkl")
joblib.dump(X_test_tfidf, models_folder / "X_test_tfidf.pkl")

# Save labels separately
y_train.to_csv(data_folder / "y_train.csv", index=False)
y_test.to_csv(data_folder / "y_test.csv", index=False)

print("\nFiles saved successfully!")
print("TF-IDF vectorizer and feature matrices saved in models/")
print("Training and testing labels saved in data/")

print("\n" + "=" * 45)
print("TF-IDF STAGE COMPLETED!")
print("=" * 45)
