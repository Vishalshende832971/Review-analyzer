# ──────────────────────────────────────────────────────────────────────────────
# genai.py — Hugging Face Inference API integration & prompt construction
# ──────────────────────────────────────────────────────────────────────────────
#
# DESIGN PRINCIPLE: The LLM never invents numbers. All statistics are
# pre-computed in Python and injected into the prompt. The model's only job
# is to phrase those pre-verified numbers into readable text.
# ──────────────────────────────────────────────────────────────────────────────

import time
import requests
import pandas as pd

from src.config import (
    HF_MODEL_SUMMARIZATION,
    HF_API_URL,
    HF_SUMMARY_MAX_LENGTH,
    HF_SUMMARY_MIN_LENGTH,
    HF_REQUEST_TIMEOUT,
    SUMMARY_PROMPT_TEMPLATES,
    RECOMMENDATION_PROMPT_TEMPLATES,
)


# ── Prompt construction ──────────────────────────────────────────────────────

def _format_stats_block(stats: dict) -> str:
    """Convert computed stats dict into a readable text block for the prompt."""
    lines = []
    lines.append(f"Total reviews analyzed: {stats.get('total_reviews', 'N/A')}")

    if "date_range" in stats:
        lines.append(f"Date range: {stats['date_range']}")

    if "sentiment_distribution" in stats:
        dist = stats["sentiment_distribution"]
        lines.append(
            f"Sentiment breakdown: "
            f"{dist.get('positive', 0):.1f}% positive, "
            f"{dist.get('neutral', 0):.1f}% neutral, "
            f"{dist.get('negative', 0):.1f}% negative"
        )

    if "avg_rating" in stats:
        lines.append(f"Average rating: {stats['avg_rating']}/5")

    if "avg_sentiment_score" in stats:
        lines.append(f"Average sentiment score: {stats['avg_sentiment_score']}")

    if "num_categories" in stats:
        lines.append(f"Number of categories: {stats['num_categories']}")

    return "\n".join(lines)


def _format_anomalies_block(anomalies_df) -> str:
    """Convert anomaly DataFrame into a text block."""
    if anomalies_df is None or anomalies_df.empty:
        return "No significant month-over-month anomalies detected."

    lines = ["Notable month-over-month changes (>15% threshold):"]
    for _, row in anomalies_df.head(10).iterrows():
        month = row.get("month_str", "Unknown")
        category = row.get("category", "")
        reason = row.get("anomaly_reason", "")
        cat_str = f" [{category}]" if category else ""
        lines.append(f"  - {month}{cat_str}: {reason}")
    return "\n".join(lines)


def _format_category_block(category_df) -> str:
    """Convert category breakdown into a text block."""
    if category_df is None or category_df.empty:
        return ""

    lines = ["Category performance:"]
    for _, row in category_df.head(8).iterrows():
        lines.append(
            f"  - {row['category']}: "
            f"{row['positive_pct']:.1f}% positive, "
            f"{row['negative_pct']:.1f}% negative "
            f"({int(row['total_reviews'])} reviews)"
        )
    return "\n".join(lines)


def _format_keywords_block(keywords: dict) -> str:
    """Convert keywords dict into a text block."""
    lines = []
    for sentiment, kw_list in keywords.items():
        if kw_list:
            top_words = [kw[0] for kw in kw_list[:8]]
            lines.append(f"Top {sentiment} keywords: {', '.join(top_words)}")
    return "\n".join(lines)


def _get_sample_reviews(df: pd.DataFrame, n: int = 3) -> str:
    """Get representative sample reviews for each sentiment."""
    lines = ["Sample reviews:"]
    for sentiment in ["positive", "negative"]:
        subset = df[df["sentiment"] == sentiment] if "sentiment" in df.columns else df
        samples = subset.head(n)
        for _, row in samples.iterrows():
            text = str(row.get("review_text", ""))[:200]
            lines.append(f"  [{sentiment}] \"{text}\"")
    return "\n".join(lines)


def build_summary_prompt(
    stats: dict,
    keywords: dict,
    category_df,
    anomalies_df,
    df: pd.DataFrame,
    domain: str,
) -> str:
    """
    Build a structured prompt for the summarization model.
    All data is pre-computed — the model only phrases it.
    """
    template = SUMMARY_PROMPT_TEMPLATES.get(domain, SUMMARY_PROMPT_TEMPLATES["Other"])

    data_block = "\n\n".join(filter(None, [
        _format_stats_block(stats),
        _format_category_block(category_df),
        _format_keywords_block(keywords),
        _format_anomalies_block(anomalies_df),
        _get_sample_reviews(df, n=2),
    ]))

    prompt = f"{template}DATA:\n{data_block}"

    # Truncate to stay within BART's token limit (~1024 tokens ≈ ~4000 chars)
    if len(prompt) > 3800:
        prompt = prompt[:3800] + "\n[...truncated for model context limit]"

    return prompt


def build_recommendation_prompt(
    stats: dict,
    keywords: dict,
    category_df,
    anomalies_df,
    domain: str,
) -> str:
    """
    Build a structured prompt for recommendation generation.
    """
    template = RECOMMENDATION_PROMPT_TEMPLATES.get(
        domain, RECOMMENDATION_PROMPT_TEMPLATES["Other"]
    )

    data_block = "\n\n".join(filter(None, [
        _format_stats_block(stats),
        _format_category_block(category_df),
        _format_keywords_block(keywords),
        _format_anomalies_block(anomalies_df),
    ]))

    prompt = f"{template}DATA:\n{data_block}"

    if len(prompt) > 3800:
        prompt = prompt[:3800] + "\n[...truncated for model context limit]"

    return prompt


# ── Hugging Face API ─────────────────────────────────────────────────────────

def call_huggingface_api(
    prompt: str,
    api_key: str,
    model_id: str = HF_MODEL_SUMMARIZATION,
    max_retries: int = 3,
) -> str:
    """
    Send a prompt to the Hugging Face Inference API.

    Handles cold starts (model loading) with retries.

    Returns
    -------
    str : generated text, or an error message starting with 'ERROR:'
    """
    url = f"{HF_API_URL}{model_id}"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_length": HF_SUMMARY_MAX_LENGTH,
            "min_length": HF_SUMMARY_MIN_LENGTH,
            "do_sample": False,
        },
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(
                url, headers=headers, json=payload, timeout=HF_REQUEST_TIMEOUT
            )

            if resp.status_code == 200:
                result = resp.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("summary_text", result[0].get("generated_text", str(result[0])))
                return str(result)

            elif resp.status_code == 503:
                # Model is loading — wait and retry
                wait_time = resp.json().get("estimated_time", 20)
                time.sleep(min(wait_time, 30))
                continue

            elif resp.status_code == 401:
                return "ERROR: Invalid Hugging Face API key. Please check your token."

            elif resp.status_code == 429:
                time.sleep(10)
                continue

            else:
                return f"ERROR: API returned status {resp.status_code}: {resp.text[:200]}"

        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                time.sleep(5)
                continue
            return "ERROR: Request timed out. The model may be loading — please try again."

        except requests.exceptions.ConnectionError:
            return "ERROR: Could not connect to Hugging Face API. Check your internet connection."

    return "ERROR: Max retries exceeded. The model may be unavailable — please try again later."


# ── Orchestration ────────────────────────────────────────────────────────────

def generate_insights(
    stats: dict,
    keywords: dict,
    category_df,
    anomalies_df,
    df: pd.DataFrame,
    domain: str,
    api_key: str,
) -> dict:
    """
    Generate both summary and recommendations.

    Returns
    -------
    dict with keys: 'summary', 'recommendations', 'summary_prompt',
    'recommendation_prompt', 'error' (if any).
    """
    result = {
        "summary": None,
        "recommendations": None,
        "summary_prompt": None,
        "recommendation_prompt": None,
        "error": None,
    }

    # Build prompts
    summary_prompt = build_summary_prompt(
        stats, keywords, category_df, anomalies_df, df, domain
    )
    rec_prompt = build_recommendation_prompt(
        stats, keywords, category_df, anomalies_df, domain
    )
    result["summary_prompt"] = summary_prompt
    result["recommendation_prompt"] = rec_prompt

    # Call API for summary
    summary = call_huggingface_api(summary_prompt, api_key)
    if summary.startswith("ERROR:"):
        result["error"] = summary
        # Use fallback
        result["summary"] = fallback_summary(stats, domain)
        result["recommendations"] = fallback_recommendations(stats, keywords, category_df, domain)
        return result
    result["summary"] = summary

    # Call API for recommendations
    rec = call_huggingface_api(rec_prompt, api_key)
    if rec.startswith("ERROR:"):
        result["recommendations"] = fallback_recommendations(stats, keywords, category_df, domain)
    else:
        result["recommendations"] = rec

    return result


# ── Fallback (template-based, no LLM) ───────────────────────────────────────

def fallback_summary(stats: dict, domain: str) -> str:
    """Generate a template-based summary when the API is unavailable."""
    total = stats.get("total_reviews", 0)
    pos = stats.get("positive_pct", 0)
    neg = stats.get("negative_pct", 0)
    neu = stats.get("neutral_pct", 0)

    summary = (
        f"Analysis of {total} reviews shows an overall sentiment distribution of "
        f"{pos:.1f}% positive, {neu:.1f}% neutral, and {neg:.1f}% negative. "
    )

    if "avg_rating" in stats:
        summary += f"The average rating is {stats['avg_rating']}/5. "

    if "date_range" in stats:
        summary += f"Reviews span from {stats['date_range']}. "

    if neg > 30:
        summary += (
            "The relatively high proportion of negative reviews suggests "
            "significant areas for improvement. "
        )
    elif pos > 70:
        summary += (
            "The high proportion of positive reviews indicates strong overall "
            "satisfaction. "
        )

    return summary.strip()


def fallback_recommendations(
    stats: dict,
    keywords: dict,
    category_df,
    domain: str,
) -> str:
    """Generate template-based recommendations when the API is unavailable."""
    recs = []

    # Recommendation based on negative sentiment
    neg = stats.get("negative_pct", 0)
    if neg > 20:
        neg_kws = keywords.get("negative", [])
        kw_str = ", ".join([kw[0] for kw in neg_kws[:3]]) if neg_kws else "various issues"
        recs.append(
            f"1. **Address top complaints:** {neg:.1f}% of reviews are negative, "
            f"with key themes around '{kw_str}'. Prioritize resolving these issues."
        )

    # Recommendation based on category performance
    if category_df is not None and not category_df.empty:
        worst = category_df.iloc[0]
        recs.append(
            f"2. **Focus on '{worst['category']}':** This category has the highest "
            f"negative sentiment at {worst['negative_pct']:.1f}% and warrants "
            f"immediate attention."
        )

    # Recommendation based on positive feedback
    pos = stats.get("positive_pct", 0)
    if pos > 50:
        pos_kws = keywords.get("positive", [])
        kw_str = ", ".join([kw[0] for kw in pos_kws[:3]]) if pos_kws else "quality"
        recs.append(
            f"3. **Leverage strengths:** {pos:.1f}% of reviews are positive, "
            f"highlighting '{kw_str}'. Consider amplifying these in marketing."
        )

    if not recs:
        recs.append(
            "1. Continue monitoring review sentiment trends for emerging patterns."
        )
        recs.append(
            "2. Collect more structured feedback to enable deeper analysis."
        )

    return "\n\n".join(recs)
