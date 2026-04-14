# AI Therapist App

A simple full‑stack project that pairs a React frontend with a Flask backend to:

- Detect an **emotion** from free‑text input using a fine‑tuned **DistilBERT** model.
- Provide a short supportive response based on the predicted emotion.
- Run a small **5‑question mental health survey** and return a condition + recommendation from a saved ML model.

## Tech stack

- **Frontend**: React (Create React App), Axios
- **Backend**: Python, Flask, Flask‑CORS
- **ML / AI**:
  - Hugging Face Transformers (DistilBERT)
  - PyTorch (inference)
  - pandas + joblib (survey classifier artifacts)

## Project structure

- `ai-therapist-frontend/`: React app
- `app.py`: Flask API server
- `predictor.py`: Emotion model inference (DistilBERT)
- `mh_predictor.py`: Survey classifier inference

## API endpoints

- `GET /health` — health check
- `POST /predict` — `{ "message": "..." }` → `{ "emotion": "...", "response": "..." }`
- `POST /survey-qna` — `{ "answers": [1,2,3,4,5] }` → `{ "condition": "...", "recommendation": "..." }`

## Run locally

### Backend (Flask)

Create and activate a virtual environment, then install dependencies (your environment may vary):

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install flask flask-cors transformers torch pandas joblib
python app.py
```

Backend starts on `http://localhost:5000`.

### Frontend (React)

```bash
cd ai-therapist-frontend
npm install
npm start
```

## Notes about model files (important)

To keep the repository pushable to GitHub and suitable for a portfolio, **large model artifacts are not committed** (GitHub blocks files over 100 MB).

If you want the endpoints to run locally, you’ll need to provide:

- `bert_emotion_model/` directory (the fine‑tuned DistilBERT files)
- `mh_model.pkl` and `label_encoder.pkl` (survey classifier artifacts)

You can either generate them yourself (training) or place them in the expected paths.

