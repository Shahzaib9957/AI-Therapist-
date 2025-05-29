from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch

# Load tokenizer and model
tokenizer = DistilBertTokenizerFast.from_pretrained("bert_emotion_model")
model = DistilBertForSequenceClassification.from_pretrained("bert_emotion_model")

# Load label classes
with open("label_classes.txt", "r") as f:
    label_classes = [line.strip() for line in f]

# Motivational responses
responses = {
    "joy": "That's wonderful! Keep embracing the joy and positivity in your life. 😊",
    "sadness": "I'm sorry you're feeling sad. You're not alone, and brighter days are ahead. 💙",
    "anger": "I can sense your frustration. It's okay to feel angry. Let's talk through it together. 🤝",
    "fear": "It's okay to feel afraid. You're strong, and you’re not alone. 💪",
    "love": "Love is beautiful. Spread it and cherish it. ❤️",
    "surprise": "Unexpected moments are part of life — embrace them! ✨"
}

def get_emotion_and_response(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        predicted_class = torch.argmax(logits, dim=1).item()

    emotion = label_classes[predicted_class]
    return emotion, responses.get(emotion, "Tell me more about how you're feeling.")
