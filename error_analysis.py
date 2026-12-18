
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD INCORRECT PREDICTIONS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

file_path = data_folder / "incorrect_predictions.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("SENTIMENT ANALYSIS - ERROR ANALYSIS")
print("=" * 60)

print("\nTotal incorrect predictions:", len(df))


# ==========================================
# 2. ANALYSE ERROR COMBINATIONS
# ==========================================

print("\nERROR DISTRIBUTION")

error_counts = df.groupby(
    ["actual_sentiment", "predicted_sentiment"]
).size().reset_index(name="count")

error_counts = error_counts.sort_values(
    by="count",
    ascending=False
)

error_counts["percentage"] = (
    error_counts["count"] / len(df) * 100
).round(2)

print(error_counts.to_string(index=False))


# ==========================================
# 3. FIND MOST COMMON ERROR
# ==========================================

print("\nMOST COMMON ERROR")

most_common = error_counts.iloc[0]

print("Actual sentiment:", most_common["actual_sentiment"])
print("Predicted sentiment:", most_common["predicted_sentiment"])
print("Number of errors:", most_common["count"])
print("Percentage:", most_common["percentage"], "%")


# ==========================================
# 4. DISPLAY NEUTRAL CLASS ERRORS
# ==========================================

print("\nNEUTRAL TWEETS CLASSIFIED INCORRECTLY")

neutral_errors = df[
    df["actual_sentiment"] == "Neutral"
]

print("Total neutral errors:", len(neutral_errors))

print("\nExamples:")

for index, row in neutral_errors.head(10).iterrows():

    print("\nTweet:", str(row["tweet"])[:300])
    print("Actual:", row["actual_sentiment"])
    print("Predicted:", row["predicted_sentiment"])


# ==========================================
# 5. COMPARE NEUTRAL ERROR TYPES
# ==========================================

print("\nNEUTRAL ERROR BREAKDOWN")

print(
    neutral_errors["predicted_sentiment"]
    .value_counts()
    .to_string()
)


# ==========================================
# 6. DISPLAY RANDOM ERROR EXAMPLES
# ==========================================

print("\nRANDOM INCORRECT PREDICTIONS")

sample_size = min(10, len(df))

sample = df.sample(
    n=sample_size,
    random_state=42
)

for index, row in sample.iterrows():

    print("\nTweet:", str(row["tweet"])[:300])
    print("Actual:", row["actual_sentiment"])
    print("Predicted:", row["predicted_sentiment"])


# ==========================================
# 7. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("ERROR ANALYSIS COMPLETED")
print("=" * 60)
