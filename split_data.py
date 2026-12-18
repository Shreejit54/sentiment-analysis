
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

# ==========================================
# 1. LOAD PROCESSED DATASET
# ==========================================

project_folder = Path(__file__).resolve().parent

file_path = project_folder / "data" / "processed_tweets.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

X = df["cleaned_content"]

y = df["sentiment"]

groups = df["id"]

print("\nFeatures selected: cleaned_content")
print("Target selected: sentiment")
print("Grouping column: id")


# ==========================================
# 3. CREATE TRAIN-TEST SPLIT
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

train_df = df.iloc[train_index].copy()

test_df = df.iloc[test_index].copy()


# ==========================================
# 4. CHECK DATASET SIZES
# ==========================================

print("\nTRAIN-TEST SPLIT RESULTS")

print("Training records:", len(train_df))

print("Testing records:", len(test_df))

print(
    "Training percentage:",
    round(len(train_df) / len(df) * 100, 2)
)

print(
    "Testing percentage:",
    round(len(test_df) / len(df) * 100, 2)
)


# ==========================================
# 5. CHECK SENTIMENT DISTRIBUTION
# ==========================================

print("\nTRAINING SENTIMENT DISTRIBUTION")

print(
    train_df["sentiment"].value_counts(normalize=True)
    .mul(100).round(2)
)

print("\nTESTING SENTIMENT DISTRIBUTION")

print(
    test_df["sentiment"].value_counts(normalize=True)
    .mul(100).round(2)
)


# ==========================================
# 6. CHECK ID LEAKAGE
# ==========================================

train_ids = set(train_df["id"])

test_ids = set(test_df["id"])

common_ids = train_ids.intersection(test_ids)

print("\nID LEAKAGE CHECK")

print("Common IDs:", len(common_ids))

if len(common_ids) == 0:
    print("SUCCESS: No ID leakage detected!")
else:
    print("WARNING: Common IDs detected!")


# ==========================================
# 7. SAVE TRAINING AND TESTING DATA
# ==========================================

train_path = project_folder / "data" / "train_data.csv"

test_path = project_folder / "data" / "test_data.csv"

train_df.to_csv(train_path, index=False)

test_df.to_csv(test_path, index=False)

print("\nDatasets saved successfully!")

print("Training file:", train_path)

print("Testing file:", test_path)


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 45)

print("TRAIN-TEST SPLITTING COMPLETED!")

print("=" * 45)
