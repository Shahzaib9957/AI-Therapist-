import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
import joblib

# Load data
def load_dataset(path):
    df = pd.read_csv(path, sep=';', names=["text", "label"])
    return df

train_df = load_dataset("data/train.txt")
test_df = load_dataset("data/test.txt")

# Check unique labels
print("Labels:", train_df.label.unique())

# Create pipeline: TF-IDF + Logistic Regression
model = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])

# Train
model.fit(train_df.text, train_df.label)

# Evaluate
preds = model.predict(test_df.text)
print("\nModel Evaluation:\n")
print(classification_report(test_df.label, preds))

# Save model
joblib.dump(model, "emotion_model.pkl")
print("\nModel saved as emotion_model.pkl")
