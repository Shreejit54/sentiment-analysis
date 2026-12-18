import pandas as pd
from pathlib import Path

# Dataset file path
file_path = Path(
    r"C:\Users\SHREEJIT\OneDrive\Desktop\sentiment_analysis\data\final_training_data.csv.csv"
)

# Check whether the file exists
if not file_path.exists():
    raise FileNotFoundError(f"Dataset not found at: {file_path}")

# Load dataset
df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst five records:")
print(df.head())

# ==========================================
# EXPLORATORY DATA ANALYSIS
# ==========================================

# 1. Dataset information
print("\n1. DATASET INFORMATION")
print(df.info())

# 2. Check missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Check duplicate records
print("\n3. DUPLICATE RECORDS")
print("Exact duplicate rows:", df.duplicated().sum())
print("Duplicate tweet content:", df["content"].duplicated().sum())

# 4. Sentiment distribution
print("\n4. SENTIMENT DISTRIBUTION")

sentiment_counts = df["sentiment"].value_counts()
print(sentiment_counts)

print("\nSentiment percentages:")
print((df["sentiment"].value_counts(normalize=True) * 100).round(2))

# 5. ID analysis
print("\n5. ID ANALYSIS")
print("Total unique IDs:", df["id"].nunique())
print("Total records:", len(df))

print("\nTop 10 most frequent IDs:")
print(df["id"].value_counts().head(10))

# 6. Tweet length analysis
df["text_length"] = df["content"].astype(str).apply(len)

print("\n6. TWEET LENGTH ANALYSIS")
print(df["text_length"].describe())

# 7. Visualize sentiment distribution
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

sentiment_counts.reindex(
    ["Negative", "Neutral", "Positive"]
).plot(kind="bar")

plt.title("Twitter Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("sentiment_distribution.png")
plt.show()

# 8. Visualize tweet length
plt.figure(figsize=(8, 5))

plt.hist(df["text_length"], bins=50)

plt.title("Tweet Length Distribution")
plt.xlabel("Tweet Length (Characters)")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.savefig("tweet_length_distribution.png")
plt.show()

# 9. Average tweet length by sentiment
print("\n7. AVERAGE TWEET LENGTH BY SENTIMENT")

print(
    df.groupby("sentiment")["text_length"]
    .mean()
    .round(2)
)

print("\nEDA COMPLETED SUCCESSFULLY!")

# ==========================================
# REPEATED ID INVESTIGATION
# ==========================================

print("\n8. REPEATED ID INVESTIGATION")

# Count records and unique sentiments for each ID
id_summary = df.groupby("id").agg(
    record_count=("id", "size"),
    sentiment_count=("sentiment", "nunique")
)

print("\nID summary:")
print(id_summary.describe())

# IDs containing more than one sentiment
mixed_ids = id_summary[id_summary["sentiment_count"] > 1]

print("\nIDs with multiple sentiments:", len(mixed_ids))

# IDs containing multiple records
repeated_ids = id_summary[id_summary["record_count"] > 1]

print("IDs with multiple records:", len(repeated_ids))

# Display examples of IDs with multiple sentiments
if len(mixed_ids) > 0:
    print("\nExamples of IDs with different sentiments:")

    sample_ids = mixed_ids.index[:5]

    print(
        df[df["id"].isin(sample_ids)]
        [["id", "sentiment", "content"]]
        .sort_values("id")
        .to_string(index=False)
    )
else:
    print("\nNo IDs with multiple sentiments found.")
