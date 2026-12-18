
import pandas as pd
import re
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

project_folder = Path(__file__).resolve().parent

file_path = (
    project_folder / "data" / "final_training_data.csv.csv"
)

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)


# ==========================================
# 2. CREATE TEXT CLEANING FUNCTION
# ==========================================

def clean_tweet(text):

    # Convert text to string
    text = str(text)

    # Convert uppercase letters to lowercase
    text = text.lower()

    # Remove unknown token
    text = re.sub(r"<unk>", " ", text)

    # Replace URLs with URL
    text = re.sub(
        r"http\S+|www\.\S+",
        " url ",
        text
    )

    # Replace usernames with USER
    # Handles both @amazon and @ amazon
    text = re.sub(
        r"@\s*\w+",
        " user ",
        text
    )

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # Remove spaces from beginning and end
    text = text.strip()

    return text


# ==========================================
# 3. APPLY TEXT PREPROCESSING
# ==========================================

df["cleaned_content"] = df["content"].apply(clean_tweet)

print("\nText preprocessing completed!")


# ==========================================
# 4. DISPLAY ORIGINAL AND CLEANED TWEETS
# ==========================================

print("\nORIGINAL VS CLEANED TWEETS")

for i in range(10):

    print("\nOriginal:", df["content"].iloc[i])

    print("Cleaned :", df["cleaned_content"].iloc[i])


# ==========================================
# 5. CHECK EMPTY TEXT
# ==========================================

empty_text = (df["cleaned_content"] == "").sum()

print("\nEmpty tweets after cleaning:", empty_text)


# ==========================================
# 6. REMOVE EMPTY TEXT RECORDS
# ==========================================

df = df[df["cleaned_content"] != ""].copy()

print(
    "Dataset shape after removing empty tweets:",
    df.shape
)


# ==========================================
# 7. CHECK SENTIMENT DISTRIBUTION
# ==========================================

print("\nSENTIMENT DISTRIBUTION AFTER CLEANING")

print(df["sentiment"].value_counts())


# ==========================================
# 8. SAVE PROCESSED DATASET
# ==========================================

output_path = (
    project_folder / "data" / "processed_tweets.csv"
)

df.to_csv(output_path, index=False)

print("\nPreprocessed dataset saved successfully!")

print("Saved location:", output_path)


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 45)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 45)

print("Total records:", len(df))
print("Total columns:", df.shape[1])
print("Empty tweets:", empty_text)
print("Sentiment classes:", df["sentiment"].nunique())
