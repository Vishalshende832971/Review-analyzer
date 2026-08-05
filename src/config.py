# ──────────────────────────────────────────────────────────────────────────────
# config.py — Central configuration for the CX Intelligence Platform
# ──────────────────────────────────────────────────────────────────────────────

# ── Sentiment thresholds (VADER compound score) ──────────────────────────────
VADER_POSITIVE_THRESHOLD = 0.05
VADER_NEGATIVE_THRESHOLD = -0.05

# ── Rating-to-sentiment mapping (for ground-truth labels) ───────────────────
RATING_SENTIMENT_MAP = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}

# ── Trend / anomaly detection ────────────────────────────────────────────────
ANOMALY_THRESHOLD = 0.15          # 15 % month-over-month change flagged
MIN_REVIEWS_FOR_TREND = 5         # ignore months with fewer reviews

# ── TF-IDF keyword extraction ───────────────────────────────────────────────
TFIDF_MAX_FEATURES = 5000
TFIDF_TOP_N_KEYWORDS = 15
TFIDF_NGRAM_RANGE = (1, 2)        # unigrams + bigrams

# ── Hugging Face Inference API ───────────────────────────────────────────────
HF_MODEL_SUMMARIZATION = "facebook/bart-large-cnn"
HF_API_URL = "https://api-inference.huggingface.co/models/"
HF_MAX_INPUT_TOKENS = 1024        # BART context window
HF_SUMMARY_MAX_LENGTH = 200
HF_SUMMARY_MIN_LENGTH = 60
HF_REQUEST_TIMEOUT = 60           # seconds

# ── Domain options & prompt templates ────────────────────────────────────────
DOMAIN_OPTIONS = [
    "Product / E-commerce",
    "Movies / Entertainment",
    "Restaurant / Hospitality",
    "App / Software",
    "Other",
]

SUMMARY_PROMPT_TEMPLATES = {
    "Product / E-commerce": (
        "You are a business analyst. Summarize the following customer review "
        "statistics for a product/e-commerce manager. Focus on overall sentiment, "
        "key complaint areas, and product categories that need attention. "
        "Use ONLY the numbers provided — do not invent statistics.\n\n"
    ),
    "Movies / Entertainment": (
        "You are an entertainment industry analyst. Summarize the following "
        "audience review statistics for a movie studio executive. Focus on "
        "audience reception trends, genre performance, and critical themes. "
        "Use ONLY the numbers provided — do not invent statistics.\n\n"
    ),
    "Restaurant / Hospitality": (
        "You are a hospitality consultant. Summarize the following customer "
        "feedback statistics for a restaurant/hotel manager. Focus on service "
        "quality trends, top complaints, and areas of excellence. "
        "Use ONLY the numbers provided — do not invent statistics.\n\n"
    ),
    "App / Software": (
        "You are a product manager. Summarize the following user feedback "
        "statistics for a software development team. Focus on usability issues, "
        "feature satisfaction, and user retention signals. "
        "Use ONLY the numbers provided — do not invent statistics.\n\n"
    ),
    "Other": (
        "You are a data analyst. Summarize the following review statistics "
        "for a decision-maker. Focus on overall sentiment patterns, key issues, "
        "and notable trends. "
        "Use ONLY the numbers provided — do not invent statistics.\n\n"
    ),
}

RECOMMENDATION_PROMPT_TEMPLATES = {
    "Product / E-commerce": (
        "Based ONLY on the data below, write 2-3 concise, actionable business "
        "recommendations to reduce customer complaints and improve product "
        "quality. Each recommendation must reference a specific statistic from "
        "the data.\n\n"
    ),
    "Movies / Entertainment": (
        "Based ONLY on the data below, write 2-3 concise insights about "
        "audience reception that would be useful for a studio's editorial or "
        "marketing decisions. Each insight must reference a specific statistic "
        "from the data.\n\n"
    ),
    "Restaurant / Hospitality": (
        "Based ONLY on the data below, write 2-3 concise, actionable "
        "recommendations to improve customer experience and service quality. "
        "Each recommendation must reference a specific statistic from the "
        "data.\n\n"
    ),
    "App / Software": (
        "Based ONLY on the data below, write 2-3 concise, actionable "
        "recommendations to improve usability and reduce user churn. "
        "Each recommendation must reference a specific statistic from the "
        "data.\n\n"
    ),
    "Other": (
        "Based ONLY on the data below, write 2-3 concise, actionable insights. "
        "Each insight must reference a specific statistic from the data.\n\n"
    ),
}

# ── Column auto-detection aliases ────────────────────────────────────────────
# Maps logical field → list of common column-name substrings (lowercase)
COLUMN_ALIASES = {
    "review_text": [
        "review", "text", "comment", "feedback", "description", "body",
        "content", "message", "opinion", "summary",
    ],
    "date": [
        "date", "time", "timestamp", "created", "posted", "published",
        "reviewed", "datetime",
    ],
    "category": [
        "category", "genre", "type", "product", "class", "department",
        "group", "topic", "label", "cuisine",
    ],
    "rating": [
        "rating", "score", "star", "stars", "overall", "grade", "rank",
    ],
}

# ── Plotly chart styling ─────────────────────────────────────────────────────
CHART_COLORS = {
    "positive": "#10B981",     # emerald-500
    "neutral":  "#F59E0B",     # amber-500
    "negative": "#EF4444",     # red-500
}

PLOTLY_TEMPLATE = "plotly_dark"

PLOTLY_LAYOUT_DEFAULTS = dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
)

# ── PDF report settings ─────────────────────────────────────────────────────
PDF_TITLE = "Customer Experience Intelligence Report"
PDF_FONT_FAMILY = "Helvetica"
PDF_MARGIN = 15
