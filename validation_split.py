
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

# ==========================================
# 1. LOAD EXISTING TRAINING DATA
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

df = pd.read_csv(data_folder / "train_data.csv")

print("Training dataset loaded!")
print("Dataset shape:", df.shape)

# ==========================================
# 2. SELECT TARGET AND GROUPS
# ==========================================

X = df["cleaned_content"]
y = df["sentiment"]
groups = df["id"]

# ==========================================
# 3. CREATE TRAIN-VALIDATION SPLIT
# ==========================================

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model_train_index, validation_index = next(
    splitter.split(X, y, groups)
)

model_train_df = df.iloc[model_train_index].copy()
validation_df = df.iloc[validation_index].copy()

# ==========================================
# 4. DISPLAY DATASET SIZES
# ==========================================

print("\nTRAIN-VALIDATION RESULTS")

print("Model training records:", len(model_train_df))
print("Validation records:", len(validation_df))

print(
    "Model training percentage:",
    round(len(model_train_df) / len(df) * 100, 2)
)

print(
    "Validation percentage:",
    round(len(validation_df) / len(df) * 100, 2)
)

# ==========================================
# 5. CHECK SENTIMENT DISTRIBUTION
# ==========================================

print("\nMODEL TRAINING DISTRIBUTION")

print(
    model_train_df["sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nVALIDATION DISTRIBUTION")

print(
    validation_df["sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# ==========================================
# 6. CHECK ID LEAKAGE
# ==========================================

model_train_ids = set(model_train_df["id"])
validation_ids = set(validation_df["id"])

common_ids = model_train_ids.intersection(validation_ids)

print("\nID LEAKAGE CHECK")
print("Common IDs:", len(common_ids))

if len(common_ids) == 0:
    print("SUCCESS: No ID leakage!")

# ==========================================
# 7. SAVE DATASETS
# ==========================================

model_train_df.to_csv(
    data_folder / "model_train_data.csv",
    index=False
)

validation_df.to_csv(
    data_folder / "validation_data.csv",
    index=False
)

print("\nDatasets saved successfully!")

print("Model training data:", data_folder / "model_train_data.csv")
print("Validation data:", data_folder / "validation_data.csv")

print("\nVALIDATION SPLITTING COMPLETED!")
