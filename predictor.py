from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import os

# Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# Load your fine-tuned model
try:
    model = DistilBertForSequenceClassification.from_pretrained("./fine_tuned_model")
    print("✅ Loaded fine-tuned model successfully!")
except:
    try:
        model = DistilBertForSequenceClassification.from_pretrained("./bert_emotion_model")
        print("✅ Loaded emotion model successfully!")
    except:
        try:
            model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=6)
            model.load_state_dict(torch.load("model.pth", map_location=torch.device('cpu')))
            print("✅ Loaded model from .pth file!")
        except:
            print("❌ Could not load fine-tuned model! Using base model as fallback.")
            model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased")

# Load label classes
try:
    with open("label_classes.txt", "r") as f:
        label_classes = [line.strip() for line in f]
    print(f"📋 Loaded emotion classes: {label_classes}")
except:
    print("⚠️ Could not load label_classes.txt, using default emotions")
    label_classes = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# Emotion response templates
responses = {
    "joy": "That's wonderful! Keep embracing the joy and positivity in your life. 😊",
    "sadness": "I'm sorry you're feeling sad. Remember, it's okay to feel this way - you're not alone, and brighter days are ahead. 💙",
    "anger": "I can sense your frustration. Take a deep breath - it's okay to feel angry. Let's work through these feelings together. 🤝",
    "fear": "Fear is a natural emotion, and it's valid. You're stronger than you know, and you can overcome what you're facing. 💪",
    "love": "Love is such a beautiful emotion! Cherish these feelings and spread that positive energy. ❤️",
    "surprise": "Life is full of unexpected moments! Embrace the surprises with confidence and curiosity. ✨",
    "disgust": "I understand something is really bothering you. Let's talk through what's making you feel this way. 🤗",
    "neutral": "I hear you. Sometimes we need someone to just listen. Tell me more about what's on your mind. 👂",
    "confidence": "It's great to feel confident! Use that energy to move forward and make a positive impact. 💫"
}

# Emotion opposites for negation
reverse_emotion = {
    "joy": "sadness",
    "sadness": "joy",
    "love": "anger",
    "anger": "love",
    "surprise": "neutral",
    "fear": "confidence"
}

# Main detection function
def get_emotion_and_response(text):
    print(f"🔍 Processing text: '{text}'")
    is_negated = "not" in text.lower() or "n't" in text.lower()

    # Detect if model is base (only 2 labels)
    if hasattr(model, 'config') and model.config.num_labels == 2:
        print("⚠️ WARNING: Using base model (2 labels). Switching to fallback emotion detection.")
        return get_fallback_emotion(text)

    try:
        # Tokenize input
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)

        # Get prediction
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

            print(f"🔢 Raw logits: {logits}")
            print(f"📊 Model expects {model.config.num_labels} labels, we have {len(label_classes)} classes")

            # Get softmax probabilities
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            predicted_index = torch.argmax(logits, dim=1).item()
            confidence = probabilities[0][predicted_index].item()

            print(f"📈 All probabilities: {probabilities}")
            print(f"🎯 Predicted index: {predicted_index}")

        # Validate index
        if predicted_index >= len(label_classes):
            print(f"❌ Invalid prediction index {predicted_index}, using fallback")
            return get_fallback_emotion(text)

        # Get emotion and apply negation logic
        predicted_emotion = label_classes[predicted_index]
        original_emotion = predicted_emotion

        if is_negated and predicted_emotion in reverse_emotion:
            predicted_emotion = reverse_emotion[predicted_emotion]
            print(f"🌀 Emotion flipped due to negation → {predicted_emotion}")

        response = responses.get(predicted_emotion, "I'm here for you. Tell me more about how you're feeling.")

        print(f"🎯 Predicted emotion: {original_emotion} (confidence: {confidence:.2f})")
        print(f"💬 Final emotion: {predicted_emotion} → {response}")

        # If confidence is too low, fallback
        if confidence < 0.3:
            print(f"⚠️ Low confidence ({confidence:.2f}), using fallback detection")
            return get_fallback_emotion(text)

        return predicted_emotion, response

    except Exception as e:
        print(f"❌ Error in emotion detection: {str(e)}")
        return get_fallback_emotion(text)

# Fallback rule-based detection
def get_fallback_emotion(text):
    text_lower = text.lower()

    if any(word in text_lower for word in ['happy', 'joy', 'excited', 'great', 'amazing', 'wonderful', 'fantastic']):
        return 'joy', responses['joy']
    elif any(word in text_lower for word in ['sad', 'depressed', 'down', 'unhappy', 'terrible', 'awful']):
        return 'sadness', responses['sadness']
    elif any(word in text_lower for word in ['angry', 'mad', 'furious', 'annoyed', 'frustrated', 'pissed']):
        return 'anger', responses['anger']
    elif any(word in text_lower for word in ['scared', 'afraid', 'anxious', 'worried', 'fear', 'nervous', 'terrified']):
        return 'fear', responses['fear']
    elif any(word in text_lower for word in ['love', 'adore', 'cherish', 'affection']):
        return 'love', responses['love']
    elif any(word in text_lower for word in ['surprised', 'shocked', 'amazed', 'unexpected', 'wow']):
        return 'surprise', responses['surprise']
    else:
        return 'neutral', responses['neutral']
