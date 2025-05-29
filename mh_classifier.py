import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

# Load new dataset
df = pd.read_csv('mental_health_survey.csv')

# Encode target
le = LabelEncoder()
df['condition_encoded'] = le.fit_transform(df['Label'])

# Features and target
X = df[['Q1', 'Q2', 'Q3', 'Q4', 'Q5']]
y = df['condition_encoded']

# Train model
clf = LogisticRegression(max_iter=1000)
clf.fit(X, y)

# Save model and encoder
joblib.dump(clf, 'mh_model.pkl')
joblib.dump(le, 'label_encoder.pkl')

print("✅ Model trained and saved successfully.")
print("🧠 Detected classes:", le.classes_)
