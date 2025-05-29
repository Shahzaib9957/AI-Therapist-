import pandas as pd
import joblib

# Load model and encoder
model = joblib.load('mh_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Recommendations per condition
recommendations = {
    "Healthy": "You're doing great! Keep maintaining your mental wellbeing.",
    "Moderate Anxiety": "Practice deep breathing, stay active, and talk to someone you trust.",
    "Mild Depression": "Stay socially connected, exercise, and avoid isolation.",
    "High Stress": "Manage time wisely, take breaks, and prioritize self-care.",
    "Severe Depression": "Seek professional help, you're not alone — things can get better with support."
}

def classify_mental_health(answers):
    df = pd.DataFrame([answers], columns=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    prediction = model.predict(df)[0]
    condition = label_encoder.inverse_transform([prediction])[0]
    return condition, recommendations.get(condition, "Take care of your mental health.")
