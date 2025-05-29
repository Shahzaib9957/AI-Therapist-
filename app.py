from flask import Flask, request, jsonify
from flask_cors import CORS
from predictor import get_emotion_and_response
from mh_predictor import classify_mental_health

app = Flask(__name__)
CORS(app)

@app.route('/predict', methods=['POST'])
def predict_emotion():
    data = request.get_json()
    user_input = data.get("message", "").strip()

    if not user_input:
        return jsonify({"error": "No input provided"}), 400

    emotion, response = get_emotion_and_response(user_input)
    return jsonify({
        "emotion": emotion,
        "response": response
    })

@app.route('/survey-qna', methods=['POST'])
def mental_health_survey():
    data = request.get_json()
    answers = data.get("answers", [])

    if not isinstance(answers, list) or len(answers) != 5:
        return jsonify({"error": "Invalid survey answers."}), 400

    try:
        answers = list(map(int, answers))
        condition, recommendation = classify_mental_health(answers)
        return jsonify({
            "condition": condition,
            "recommendation": recommendation
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "Backend is running!"})

if __name__ == '__main__':
    print("✅ Starting AI Therapist Backend...")
    app.run(debug=True, host="0.0.0.0", port=5000)
