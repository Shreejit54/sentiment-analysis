\# Twitter Sentiment Analysis using Machine Learning



An end-to-end NLP project that classifies text into Positive, Negative, and Neutral sentiments using Machine Learning.



The project includes a Streamlit web application for analyzing individual and multiple statements.



\## Features



\- Text preprocessing and cleaning

\- Exploratory Data Analysis (EDA)

\- TF-IDF feature extraction

\- Logistic Regression classification

\- Model comparison and hyperparameter tuning

\- Individual sentiment prediction

\- Multiple-statement sentiment analysis

\- Combined sentiment summary



\## Technologies Used



\- Python

\- SQL and Google BigQuery

\- Pandas and NumPy

\- Scikit-learn

\- TF-IDF

\- Logistic Regression

\- Matplotlib

\- Streamlit



\## Dataset



The cleaned dataset contains 56,636 records with three sentiment classes:

\- Negative

\- Neutral

\- Positive



Dataset files are excluded from this repository.



\## Model Performance



| Metric | Score |

|---|---:|

| Accuracy | 63.40% |

| Macro F1-score | 0.6308 |

| Neutral F1-score | 0.58 |



Note: The holdout data was inspected during earlier error analysis, so this is not a completely untouched independent test evaluation.



\## Installation and Usage



Clone the repository:



```bash

git clone https://github.com/Shreejit54/sentiment-analysis.git

cd sentiment-analysis

pip install -r requirements.txt

streamlit run app.py

