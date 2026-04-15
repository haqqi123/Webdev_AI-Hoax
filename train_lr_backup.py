import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os

# Load dataset
df = pd.read_csv("predictions.csv")
df = df[['news', 'labels']].dropna()
df.rename(columns={'news': 'text', 'labels': 'label'}, inplace=True)

print(f"Training on {len(df)} samples...")

# Vectorizer (consistent with the 5000 features found in the provided joblib)
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['text'])
y = df['label']

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save both
joblib.dump(model, 'tuned_logistic_regression_model.joblib')
joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')

print("DONE: tuned_logistic_regression_model.joblib and tfidf_vectorizer.joblib have been created/updated.")
