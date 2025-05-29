import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("mental_health_survey.csv")

# Load model and label encoder
model = joblib.load("mh_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Encode labels
y_true = label_encoder.transform(df["Label"])
X = df[["Q1", "Q2", "Q3", "Q4", "Q5"]]
y_pred = model.predict(X)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
labels = label_encoder.classes_

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix – Mental Health Survey Classifier")
plt.tight_layout()
plt.savefig("mh_confusion_matrix.png")
plt.show()

# Print classification report
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=labels))
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("mental_health_survey.csv")

# Load model and label encoder
model = joblib.load("mh_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Encode labels
y_true = label_encoder.transform(df["Label"])
X = df[["Q1", "Q2", "Q3", "Q4", "Q5"]]
y_pred = model.predict(X)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
labels = label_encoder.classes_

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix – Mental Health Survey Classifier")
plt.tight_layout()
plt.savefig("mh_confusion_matrix.png")
plt.show()

# Print classification report
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=labels))
