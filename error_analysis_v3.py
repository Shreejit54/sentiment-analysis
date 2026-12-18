
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD INCORRECT PREDICTIONS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

df = pd.read_csv(
    data_folder / "validation_errors_v3.csv"
)

print("=" * 60)
print("VALIDATION ERROR ANALYSIS V3")
print("=" * 60)

print("\nTotal incorrect predictions:", len(df))


# ==========================================
# 2. ERROR DISTRIBUTION
# ==========================================

print("\nERROR DISTRIBUTION")

error_counts = (
    df.groupby(
        ["sentiment", "predicted_sentiment"]
    )
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

error_counts["percentage"] = (
    error_counts["count"] / len(df) * 100
)

print(error_counts.to_string(index=False))


# ==========================================
# 3. NEUTRAL CLASS ERRORS
# ==========================================

print("\n" + "=" * 60)
print("NEUTRAL CLASS ERRORS")
print("=" * 60)

neutral_errors = df[
    df["sentiment"] == "Neutral"
]

print("Total Neutral errors:", len(neutral_errors))

print("\nNeutral predicted as Negative:",
      (neutral_errors["predicted_sentiment"] == "Negative").sum())

print("Neutral predicted as Positive:",
      (neutral_errors["predicted_sentiment"] == "Positive").sum())


# ==========================================
# 4. DISPLAY RANDOM EXAMPLES
# ==========================================

print("\n" + "=" * 60)
print("20 RANDOM NEUTRAL ERROR EXAMPLES")
print("=" * 60)

sample = neutral_errors.sample(
    n=min(20, len(neutral_errors)),
    random_state=42
)

for index, row in sample.iterrows():

    print("\nActual sentiment:",
          row["sentiment"])

    print("Predicted sentiment:",
          row["predicted_sentiment"])

    print("Tweet:")

    print(str(row["cleaned_content"])[:500])

    print("-" * 60)


# ==========================================
# 5. DISPLAY POSITIVE-NEGATIVE CONFUSION
# ==========================================

print("\n" + "=" * 60)
print("POSITIVE PREDICTED AS NEGATIVE")
print("=" * 60)

positive_negative = df[
    (df["sentiment"] == "Positive") &
    (df["predicted_sentiment"] == "Negative")
]

sample_pn = positive_negative.sample(
    n=min(10, len(positive_negative)),
    random_state=42
)

for _, row in sample_pn.iterrows():

    print("\nTweet:", row["cleaned_content"][:500])

    print("Actual: Positive | Predicted: Negative")

    print("-" * 60)


# ==========================================
# 6. SAVE AUDIT DATASETS
# ==========================================

neutral_errors.to_csv(
    data_folder / "neutral_errors_v3.csv",
    index=False
)

positive_negative.to_csv(
    data_folder / "positive_negative_errors_v3.csv",
    index=False
)

print("\nAudit datasets saved successfully!")

print("\nERROR ANALYSIS V3 COMPLETED!")
