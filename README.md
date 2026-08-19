# Email Scam Detector

A full-stack tool that classifies pasted email/message text as **scam** or **legitimate**,
using a Python/scikit-learn model behind a Flask API, with a React front end.

```
React (chat-style UI, :5173)
   │  POST /predict  { "text": "..." }
   ▼
Flask API (:5000)
   │  loads trained TF-IDF vectorizer + Linear SVM model
   ▼
scikit-learn model (trained offline via train_model.py)
```

## Project layout

```
email-scam-detector/
├── backend/
│   ├── data/spam.tsv        labeled dataset (5,574 messages: ham/spam)
│   ├── train_model.py       trains + evaluates 3 models, saves the best one
│   ├── model/                saved vectorizer.pkl, model.pkl, metrics.json
│   ├── app.py                 Flask API: /health, /predict, /metrics
│   └── requirements.txt
└── frontend/
    ├── src/App.jsx            "Scam Scope" UI — paste text, get a verdict
    └── src/App.css
```

## Run it (2 terminals)

### 1. Backend (Python)

```
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train_model.py     # trains the model, only needs to run once (already done — model/ is included)
python app.py
```

Check: `curl http://localhost:5000/health`

### 2. Frontend (React)

```
cd frontend
npm install
cp .env.example .env
npm run dev
```

Open http://localhost:5173

## API

`POST /predict`

```json
{ "text": "Congratulations! You've won a $1000 gift card, click here to claim..." }
```

→

```json
{ "label": "scam", "is_scam": true, "confidence": 0.96 }
```

## Model

- **Dataset:** 5,574 labeled SMS/email-style messages (4,827 legitimate, 747 scam)
- **Pipeline:** TF-IDF (unigrams + bigrams, 5000 features, English stopwords removed) → classifier
- **Models compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM — `train_model.py` trains all three and automatically keeps the one with the best F1 score
- **Selected model:** Linear SVM — **98.4% accuracy**, 95.8% precision, 92.0% recall on held-out test data

## Notes for interviews / demos

- The app is a good live demo: paste a real scam email you've received and show the verdict + confidence live.
- `train_model.py` prints a full classification report and confusion matrix for each candidate model — useful if asked "why this model?"
- Next steps if extending further: add a feedback loop (let users mark false positives/negatives to retrain), or swap TF-IDF for embeddings.
