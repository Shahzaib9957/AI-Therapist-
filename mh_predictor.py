import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained model and label encoder
model = joblib.load('mh_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Load training data (for evaluation)
df = pd.read_csv("mental_health_survey.csv")
X = df[['Q1', 'Q2', 'Q3', 'Q4', 'Q5']]
y = label_encoder.transform(df['Label'])

# Predict using model
y_pred = model.predict(X)

# Confusion matrix
cm = confusion_matrix(y, y_pred)
labels = label_encoder.classes_

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Mental Health Classifier")
plt.tight_layout()
plt.savefig("mh_confusion_matrix.png")
plt.show()

# Classification report
print("\n📊 Classification Report:")
print(classification_report(y, y_pred, target_names=labels))

# Recommendations per condition
recommendations = {
    "Severe Depression": "Please seek help from a mental health professional. Your wellbeing matters.",
    "Mild Depression": "Try to maintain a routine, stay active, and talk to someone you trust.",
    "Moderate Anxiety": "Practice deep breathing, reduce caffeine, and consider mindfulness meditation.",
    "High Stress": "Take regular breaks, stay organized, and get adequate sleep.",
    "Healthy": "You're doing great! Keep maintaining your mental wellbeing."
}

# Runtime classification function
def classify_mental_health(answers):
    """
    Predict user's mental health condition based on 5 responses.
    :param answers: list of 5 integers [Q1, Q2, Q3, Q4, Q5]
    :return: (condition, recommendation)
    """
    df = pd.DataFrame([answers], columns=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    encoded_prediction = model.predict(df)[0]
    condition = label_encoder.inverse_transform([encoded_prediction])[0]
    return condition, recommendations.get(condition, "Keep taking care of yourself!")
