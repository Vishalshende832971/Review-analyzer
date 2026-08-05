# ──────────────────────────────────────────────────────────────────────────────
# trends.py — Monthly sentiment trends, % change, anomaly flags
# ──────────────────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np

from src.config import ANOMALY_THRESHOLD, MIN_REVIEWS_FOR_TREND


def compute_monthly_sentiment(df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Group reviews by month (and optionally category), compute sentiment
    distribution as percentages.

    Returns
    -------
    DataFrame with columns: month_str, [category], positive_pct, negative_pct,
    neutral_pct, total_reviews.  Returns None if date column is missing.
    """
    if "month_str" not in df.columns or "sentiment" not in df.columns:
        return None

    has_category = "category" in df.columns
    group_cols = ["month_str", "category"] if has_category else ["month_str"]

    # Count sentiments per group
    counts = (
        df.groupby(group_cols + ["sentiment"])
        .size()
        .unstack(fill_value=0)
    )

    # Ensure all sentiment columns exist
    for s in ["positive", "negative", "neutral"]:
        if s not in counts.columns:
            counts[s] = 0

    total = counts.sum(axis=1)
    pcts = counts.div(total, axis=0) * 100

    result = pcts.reset_index()
    result = result.rename(columns={
        "positive": "positive_pct",
        "negative": "negative_pct",
        "neutral": "neutral_pct",
    })
    result["total_reviews"] = total.values

    # Filter out months with too few reviews
    result = result[result["total_reviews"] >= MIN_REVIEWS_FOR_TREND]

    return result.sort_values("month_str").reset_index(drop=True)


def compute_mom_change(monthly_df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Compute month-over-month percentage-point change in sentiment percentages.

    Parameters
    ----------
    monthly_df : output of compute_monthly_sentiment()

    Returns
    -------
    DataFrame with _change columns appended, or None if input is None.
    """
    if monthly_df is None or monthly_df.empty:
        return None

    df = monthly_df.copy()
    has_category = "category" in df.columns

    pct_cols = ["positive_pct", "negative_pct", "neutral_pct"]

    if has_category:
        for col in pct_cols:
            df[f"{col}_change"] = df.groupby("category")[col].diff()
    else:
        for col in pct_cols:
            df[f"{col}_change"] = df[col].diff()

    return df


def flag_anomalies(
    change_df: pd.DataFrame,
    threshold: float = ANOMALY_THRESHOLD,
) -> pd.DataFrame | None:
    """
    Flag rows where any sentiment percentage change exceeds the threshold.

    Returns
    -------
    DataFrame subset containing only anomalous rows, with an 'anomaly_reason'
    column.  Returns None if no anomalies or input is None.
    """
    if change_df is None or change_df.empty:
        return None

    change_cols = [c for c in change_df.columns if c.endswith("_change")]
    if not change_cols:
        return None

    # Threshold is in 0-1 range in config, but pcts are 0-100
    threshold_pct = threshold * 100

    mask = change_df[change_cols].abs().max(axis=1) > threshold_pct
    anomalies = change_df[mask].copy()

    if anomalies.empty:
        return None

    # Build human-readable reason
    reasons = []
    for _, row in anomalies.iterrows():
        parts = []
        for col in change_cols:
            if abs(row[col]) > threshold_pct:
                direction = "↑" if row[col] > 0 else "↓"
                sentiment_name = col.replace("_pct_change", "")
                parts.append(f"{sentiment_name} {direction}{abs(row[col]):.1f}pp")
        reasons.append("; ".join(parts))
    anomalies["anomaly_reason"] = reasons

    return anomalies.reset_index(drop=True)


def compute_category_breakdown(df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Aggregate sentiment by category.

    Returns
    -------
    DataFrame with columns: category, positive_pct, negative_pct,
    neutral_pct, total_reviews, avg_sentiment_score.
    Returns None if category column is missing.
    """
    if "category" not in df.columns or "sentiment" not in df.columns:
        return None

    counts = (
        df.groupby(["category", "sentiment"])
        .size()
        .unstack(fill_value=0)
    )

    for s in ["positive", "negative", "neutral"]:
        if s not in counts.columns:
            counts[s] = 0

    total = counts.sum(axis=1)
    pcts = counts.div(total, axis=0) * 100

    result = pcts.reset_index()
    result = result.rename(columns={
        "positive": "positive_pct",
        "negative": "negative_pct",
        "neutral": "neutral_pct",
    })
    result["total_reviews"] = total.values

    # Average sentiment score per category
    if "sentiment_score" in df.columns:
        avg_scores = df.groupby("category")["sentiment_score"].mean()
        result = result.merge(
            avg_scores.rename("avg_sentiment_score").reset_index(),
            on="category",
            how="left",
        )

    return result.sort_values("negative_pct", ascending=False).reset_index(drop=True)


def get_summary_stats(df: pd.DataFrame) -> dict:
    """
    Compute high-level summary statistics for the dataset.

    Returns
    -------
    dict with keys: total_reviews, date_range, sentiment_distribution,
    top_category, bottom_category, avg_rating, etc.
    """
    stats = {
        "total_reviews": len(df),
    }

    # Sentiment distribution
    if "sentiment" in df.columns:
        dist = df["sentiment"].value_counts(normalize=True) * 100
        stats["sentiment_distribution"] = dist.to_dict()
        stats["positive_pct"] = dist.get("positive", 0)
        stats["negative_pct"] = dist.get("negative", 0)
        stats["neutral_pct"] = dist.get("neutral", 0)

    # Date range
    if "date" in df.columns:
        stats["date_min"] = df["date"].min().strftime("%Y-%m-%d")
        stats["date_max"] = df["date"].max().strftime("%Y-%m-%d")
        stats["date_range"] = f"{stats['date_min']} to {stats['date_max']}"
        stats["num_months"] = df["month_str"].nunique()

    # Category info
    if "category" in df.columns:
        cat_counts = df["category"].value_counts()
        stats["num_categories"] = len(cat_counts)
        stats["top_category"] = cat_counts.index[0] if len(cat_counts) > 0 else None
        stats["categories"] = cat_counts.to_dict()

    # Rating
    if "rating" in df.columns:
        valid_ratings = df["rating"].dropna()
        if len(valid_ratings) > 0:
            stats["avg_rating"] = round(valid_ratings.mean(), 2)
            stats["rating_distribution"] = valid_ratings.value_counts().sort_index().to_dict()

    # Average sentiment score
    if "sentiment_score" in df.columns:
        stats["avg_sentiment_score"] = round(df["sentiment_score"].mean(), 3)

    return stats
