"""
train_model.py
Trains a scam/spam email classifier and saves the fitted vectorizer + model
to disk so the Flask API can load them instantly at request time.

Run:
    python train_model.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "spam.tsv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"])
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
    }
    print(f"\n--- {name} ---")
    print(classification_report(y_test, preds, target_names=["legitimate", "scam"]))
    print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, preds))
    return metrics


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced"),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train_vec, y_train)
        results[name] = evaluate(name, model, X_test_vec, y_test)
        fitted[name] = model

    # Pick the best model by F1 (good balance for an imbalanced spam/ham dataset)
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = fitted[best_name]
    print(f"\nSelected best model: {best_name} -> {results[best_name]}")

    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))
    joblib.dump(best_model, os.path.join(MODEL_DIR, "model.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(
            {"selected_model": best_name, "all_results": results},
            f,
            indent=2,
        )

    print(f"\nSaved vectorizer + model to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
