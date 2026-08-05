# ──────────────────────────────────────────────────────────────────────────────
# sentiment.py — VADER baseline + optional TF-IDF / Logistic Regression
# ──────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import (
    VADER_POSITIVE_THRESHOLD,
    VADER_NEGATIVE_THRESHOLD,
    RATING_SENTIMENT_MAP,
)

# ── VADER sentiment ──────────────────────────────────────────────────────────

_sia = SentimentIntensityAnalyzer()


def vader_sentiment(text: str) -> dict:
    """
    Classify a single text using VADER.

    Returns
    -------
    dict with keys: 'sentiment' (str), 'compound' (float)
    """
    scores = _sia.polarity_scores(str(text))
    compound = scores["compound"]
    if compound >= VADER_POSITIVE_THRESHOLD:
        label = "positive"
    elif compound <= VADER_NEGATIVE_THRESHOLD:
        label = "negative"
    else:
        label = "neutral"
    return {"sentiment": label, "compound": compound}


def apply_vader(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply VADER sentiment to every row in df.
    Uses the original 'review_text' column (VADER handles punctuation/case well).
    Adds 'sentiment' and 'sentiment_score' columns.
    """
    df = df.copy()
    results = df["review_text"].astype(str).apply(vader_sentiment)
    df["sentiment"] = results.apply(lambda r: r["sentiment"])
    df["sentiment_score"] = results.apply(lambda r: r["compound"])
    return df


# ── Rating-based ground truth ────────────────────────────────────────────────

def derive_rating_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    If 'rating' column exists and has values 1-5, map to sentiment labels
    for use as ground truth in classifier training / evaluation.
    """
    df = df.copy()
    if "rating" not in df.columns:
        return df
    df["rating_sentiment"] = df["rating"].map(RATING_SENTIMENT_MAP)
    return df


# ── Trained classifier (TF-IDF + Logistic Regression) ───────────────────────

def train_classifier(df: pd.DataFrame) -> dict:
    """
    Train a TF-IDF + Logistic Regression classifier using rating-derived
    sentiment as labels.

    Parameters
    ----------
    df : pd.DataFrame
        Must have 'cleaned_text' and 'rating' columns.

    Returns
    -------
    dict with keys: 'vectorizer', 'model', 'accuracy', 'report', 'confusion_matrix',
                    'test_size', 'train_size'
    Returns None if training is not possible (missing columns / insufficient data).
    """
    if "cleaned_text" not in df.columns or "rating" not in df.columns:
        return None

    df = derive_rating_sentiment(df)
    df_train = df.dropna(subset=["rating_sentiment", "cleaned_text"])

    if len(df_train) < 50:
        return None

    X = df_train["cleaned_text"]
    y = df_train["rating_sentiment"]

    # Need at least 2 classes
    if y.nunique() < 2:
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=["positive", "neutral", "negative"])

    return {
        "vectorizer": vectorizer,
        "model": model,
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def evaluate_vader_vs_ratings(df: pd.DataFrame) -> dict:
    """
    Compare VADER predictions against rating-derived ground truth.

    Returns dict with accuracy, report, confusion_matrix — or None if
    rating column is unavailable.
    """
    if "rating" not in df.columns or "sentiment" not in df.columns:
        return None

    df = derive_rating_sentiment(df)
    df_eval = df.dropna(subset=["rating_sentiment", "sentiment"])

    if len(df_eval) < 10:
        return None

    y_true = df_eval["rating_sentiment"]
    y_pred = df_eval["sentiment"]
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=["positive", "neutral", "negative"])

    return {
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm,
        "sample_size": len(df_eval),
    }
