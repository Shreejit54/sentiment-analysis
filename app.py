
import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
)

@st.cache_resource
def load_model():
    saved = joblib.load("models/final_sentiment_model_v8.pkl")
    return saved["model"], saved["vectorizer"], saved["neutral_threshold"]

model, vectorizer, neutral_threshold = load_model()


def clean_tweet(text):
    text = str(text).lower()
    text = re.sub(r"<unk>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"@\s*\w+", " user ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def analyze_sentiment(statement):
    cleaned_text = clean_tweet(statement)

    features = vectorizer.transform([cleaned_text])

    probabilities = model.predict_proba(features)[0]

    classes = list(model.classes_)
    neutral_index = classes.index("Neutral")

    prediction = model.predict(features)[0]

    if probabilities[neutral_index] >= neutral_threshold:
        prediction = "Neutral"

    return prediction, probabilities


st.title("💬 AI Sentiment Analyzer")

st.write(
    "Analyze one or multiple statements using Machine Learning."
)

st.divider()

st.subheader("Enter your statements")

st.write(
    "Enter each statement on a separate line."
)

user_input = st.text_area(
    "Your statements:",
    placeholder="I love this product!\nThe service is terrible.\nThe experience was average.",
    height=200
)

if st.button("Analyze Sentiment", type="primary"):

    statements = [
        line.strip()
        for line in user_input.split("\n")
        if line.strip()
    ]

    if not statements:
        st.warning("Please enter at least one statement.")

    else:
        results = []

        for statement in statements:
            prediction, probabilities = analyze_sentiment(statement)

            results.append({
                "statement": statement,
                "sentiment": prediction,
                "probabilities": probabilities
            })

        # Individual statement results
        st.divider()
        st.header("Individual Sentiment Analysis")

        for i, result in enumerate(results, start=1):

            st.subheader(f"Statement {i}")

            st.write(result["statement"])

            sentiment = result["sentiment"]

            if sentiment == "Positive":
                st.success("😊 Positive Sentiment")

            elif sentiment == "Negative":
                st.error("😞 Negative Sentiment")

            else:
                st.info("😐 Neutral Sentiment")

        # Calculate combined sentiment
        total = len(results)

        positive_count = sum(
            r["sentiment"] == "Positive" for r in results
        )

        negative_count = sum(
            r["sentiment"] == "Negative" for r in results
        )

        neutral_count = sum(
            r["sentiment"] == "Neutral" for r in results
        )

        positive_percentage = (positive_count / total) * 100
        negative_percentage = (negative_count / total) * 100
        neutral_percentage = (neutral_count / total) * 100

        if positive_percentage > 70:
            combined_sentiment = "Positive"

        elif negative_percentage > 70:
            combined_sentiment = "Negative"

        else:
            combined_sentiment = "Neutral / Mixed"

        # Combined summary
        st.divider()
        st.header("📊 Combined Sentiment Summary")

        if combined_sentiment == "Positive":
            st.success("😊 Overall Sentiment: Positive")

        elif combined_sentiment == "Negative":
            st.error("😞 Overall Sentiment: Negative")

        else:
            st.info("😐 Overall Sentiment: Neutral / Mixed")

        st.write(f"Total Statements: **{total}**")

        st.write(f"Positive: **{positive_count} ({positive_percentage:.1f}%)**")
        st.progress(positive_percentage / 100)

        st.write(f"Negative: **{negative_count} ({negative_percentage:.1f}%)**")
        st.progress(negative_percentage / 100)

        st.write(f"Neutral: **{neutral_count} ({neutral_percentage:.1f}%)**")
        st.progress(neutral_percentage / 100)

        st.caption(
            "Combined sentiment is calculated from individual "
            "statement predictions. Model predictions are not guaranteed."
        )

st.divider()

st.caption(
    "Powered by TF-IDF and Logistic Regression | "
    "Twitter Sentiment Analysis Project"
)
