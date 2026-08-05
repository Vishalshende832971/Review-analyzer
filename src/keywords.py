# ──────────────────────────────────────────────────────────────────────────────
# keywords.py — TF-IDF keyword / theme extraction
# ──────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import TFIDF_MAX_FEATURES, TFIDF_TOP_N_KEYWORDS, TFIDF_NGRAM_RANGE


def extract_keywords_by_sentiment(
    df: pd.DataFrame,
    n: int = TFIDF_TOP_N_KEYWORDS,
) -> dict:
    """
    Extract top-N TF-IDF keywords for each sentiment class.

    Parameters
    ----------
    df : pd.DataFrame
        Must have 'cleaned_text' and 'sentiment' columns.
    n : int
        Number of top keywords to return per sentiment.

    Returns
    -------
    dict: {
        'positive': [('keyword', score), ...],
        'negative': [('keyword', score), ...],
        'neutral':  [('keyword', score), ...],
    }
    """
    if "cleaned_text" not in df.columns or "sentiment" not in df.columns:
        return {}

    result = {}
    for sentiment in ["positive", "negative", "neutral"]:
        subset = df[df["sentiment"] == sentiment]["cleaned_text"]
        if len(subset) < 3:
            result[sentiment] = []
            continue

        vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=TFIDF_NGRAM_RANGE,
            stop_words="english",
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(subset)
        except ValueError:
            result[sentiment] = []
            continue

        # Average TF-IDF score across all documents
        avg_scores = tfidf_matrix.mean(axis=0).A1
        feature_names = vectorizer.get_feature_names_out()

        # Sort by score descending
        top_indices = avg_scores.argsort()[::-1][:n]
        keywords = [
            (feature_names[i], round(float(avg_scores[i]), 4))
            for i in top_indices
            if avg_scores[i] > 0
        ]
        result[sentiment] = keywords

    return result


def extract_overall_keywords(
    df: pd.DataFrame,
    n: int = 20,
) -> list:
    """
    Extract top-N TF-IDF keywords across all reviews.

    Returns
    -------
    list of (keyword, score) tuples sorted by score descending.
    """
    if "cleaned_text" not in df.columns or len(df) < 3:
        return []

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words="english",
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(df["cleaned_text"])
    except ValueError:
        return []

    avg_scores = tfidf_matrix.mean(axis=0).A1
    feature_names = vectorizer.get_feature_names_out()
    top_indices = avg_scores.argsort()[::-1][:n]

    return [
        (feature_names[i], round(float(avg_scores[i]), 4))
        for i in top_indices
        if avg_scores[i] > 0
    ]


def generate_wordcloud_data(
    df: pd.DataFrame,
    sentiment: str | None = None,
) -> dict:
    """
    Generate word-frequency dict suitable for word cloud rendering.

    Parameters
    ----------
    sentiment : str or None
        If provided, filter to that sentiment class.

    Returns
    -------
    dict: {'word': frequency_count, ...}
    """
    if "cleaned_text" not in df.columns:
        return {}

    subset = df
    if sentiment and "sentiment" in df.columns:
        subset = df[df["sentiment"] == sentiment]

    if len(subset) == 0:
        return {}

    # Simple word frequency
    all_text = " ".join(subset["cleaned_text"].tolist())
    words = all_text.split()
    freq: dict = {}
    for w in words:
        if len(w) > 2:
            freq[w] = freq.get(w, 0) + 1

    # Return top 100 words
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:100]
    return dict(sorted_words)
