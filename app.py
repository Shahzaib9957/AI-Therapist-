from flask import Flask, request, jsonify
from flask_cors import CORS
from predictor import get_emotion_and_response
from mh_predictor import classify_mental_health

app = Flask(__name__)
CORS(app)

# Emotion prediction route
@app.route('/predict', methods=['POST'])
def predict_emotion():
    data = request.get_json()
    user_input = data.get("message")

    if not user_input:
        return jsonify({"error": "No input provided"}), 400

    emotion, response = get_emotion_and_response(user_input)

    return jsonify({
        "emotion": emotion,
        "response": response
    })

# Mental health Q&A survey
@app.route('/survey-qna', methods=['POST'])
def mental_health_qna():
    data = request.get_json()
    answers = data.get("answers")  # Expecting list of 5 ints

    if not answers or len(answers) != 5:
        return jsonify({"error": "Incomplete answers"}), 400

    condition, recommendation = classify_mental_health(answers)

    return jsonify({
        "condition": condition,
        "recommendation": recommendation
    })

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0")
