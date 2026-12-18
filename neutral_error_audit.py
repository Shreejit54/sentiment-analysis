
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD INCORRECT PREDICTIONS
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

df = pd.read_csv(
    data_folder / "incorrect_predictions.csv"
)

# ==========================================
# 2. FILTER NEUTRAL ERRORS
# ==========================================

neutral_errors = df[
    df["actual_sentiment"] == "Neutral"
].copy()

print("Total Neutral errors:", len(neutral_errors))

# ==========================================
# 3. GROUP BY PREDICTED SENTIMENT
# ==========================================

print("\nNeutral error distribution:")

print(
    neutral_errors["predicted_sentiment"]
    .value_counts()
)

# ==========================================
# 4. SAVE NEUTRAL ERROR DATA
# ==========================================

output_path = data_folder / "neutral_error_audit.csv"

neutral_errors.to_csv(
    output_path,
    index=False
)

print("\nNeutral error audit saved!")
print("Location:", output_path)

# ==========================================
# 5. DISPLAY RANDOM EXAMPLES
# ==========================================

print("\nRANDOM NEUTRAL ERROR EXAMPLES")

sample = neutral_errors.sample(
    n=min(30, len(neutral_errors)),
    random_state=42
)

for _, row in sample.iterrows():

    print("\nTweet:", row["tweet"])
    print("Actual:", row["actual_sentiment"])
    print("Predicted:", row["predicted_sentiment"])

print("\nAUDIT COMPLETED!")
