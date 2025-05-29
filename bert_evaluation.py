import pandas as pd
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Load label classes
with open("label_classes.txt", "r") as f:
    label_classes = [line.strip() for line in f]

# Load model & tokenizer
model = DistilBertForSequenceClassification.from_pretrained("bert_emotion_model")
tokenizer = DistilBertTokenizerFast.from_pretrained("bert_emotion_model")
model.eval()

# Load test data
df = pd.read_csv("data/test.txt", sep=";", names=["text", "label"])

# Encode labels
le = LabelEncoder()
df["label_encoded"] = le.fit_transform(df["label"])

# Tokenize
inputs = tokenizer(list(df["text"]), padding=True, truncation=True, return_tensors="pt")

# Predict
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=1).numpy()

# Ground truth
true_labels = df["label_encoded"]

# Confusion Matrix
cm = confusion_matrix(true_labels, predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=label_classes, yticklabels=label_classes, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Emotion Classifier")
plt.tight_layout()
plt.savefig("bert_confusion_matrix.png")
plt.show()

# Classification Report
print("📊 Classification Report:")
print(classification_report(true_labels, predictions, target_names=label_classes))
