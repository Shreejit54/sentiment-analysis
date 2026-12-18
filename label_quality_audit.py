
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD VALIDATION DATA
# ==========================================

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

df = pd.read_csv(
    data_folder / "validation_data.csv"
)

print("=" * 60)
print("SENTIMENT LABEL QUALITY AUDIT")
print("=" * 60)

# ==========================================
# 2. SELECT NEUTRAL TWEETS
# ==========================================

neutral_df = df[
    df["sentiment"] == "Neutral"
].copy()

print("\nTotal Neutral tweets:", len(neutral_df))

# ==========================================
# 3. RANDOM SAMPLE OF 100
# ==========================================

sample_size = min(100, len(neutral_df))

audit_sample = neutral_df.sample(
    n=sample_size,
    random_state=42
).copy()

# ==========================================
# 4. CREATE MANUAL REVIEW COLUMNS
# ==========================================

audit_sample["reviewed_label"] = ""
audit_sample["review_reason"] = ""

# ==========================================
# 5. SAVE AUDIT FILE
# ==========================================

audit_file = data_folder / "neutral_label_audit.csv"

audit_sample[
    [
        "id",
        "cleaned_content",
        "sentiment",
        "reviewed_label",
        "review_reason"
    ]
].to_csv(
    audit_file,
    index=False
)

print("\nAudit sample created!")
print("Sample size:", sample_size)
print("Saved to:", audit_file)

# ==========================================
# 6. DISPLAY FIRST 10 EXAMPLES
# ==========================================

print("\nFIRST 10 TWEETS FOR REVIEW")

for i, (_, row) in enumerate(audit_sample.head(10).iterrows(), 1):

    print("\n", i)
    print("Tweet:", row["cleaned_content"])
    print("Original label:", row["sentiment"])

print("\nLABEL QUALITY AUDIT FILE CREATED!")
