# ──────────────────────────────────────────────────────────────────────────────
# preprocessing.py — Data loading, cleaning, column mapping
# ──────────────────────────────────────────────────────────────────────────────

import re
import string

import nltk
import pandas as pd

from src.config import COLUMN_ALIASES

# Ensure required NLTK data is available
_NLTK_RESOURCES = ["vader_lexicon", "stopwords", "punkt", "punkt_tab"]

def ensure_nltk_data():
    """Download NLTK resources if not already present."""
    for resource in _NLTK_RESOURCES:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}" if resource == "stopwords" else f"sentiment/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

ensure_nltk_data()

from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


# ── Data loading ─────────────────────────────────────────────────────────────

def load_data(file, file_type: str = "csv") -> pd.DataFrame:
    """
    Read an uploaded file (CSV or Excel) into a pandas DataFrame.

    Parameters
    ----------
    file : UploadedFile or str
        Streamlit UploadedFile object, or a file path string.
    file_type : str
        One of 'csv' or 'excel'.

    Returns
    -------
    pd.DataFrame
    """
    if file_type == "excel":
        return pd.read_excel(file, engine="openpyxl")

    # Try multiple encodings to handle non-UTF-8 files
    encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]
    for encoding in encodings:
        try:
            # Reset file pointer for UploadedFile objects
            if hasattr(file, "seek"):
                file.seek(0)
            return pd.read_csv(file, encoding=encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue

    # Final fallback: read with errors='replace' to avoid crashing
    if hasattr(file, "seek"):
        file.seek(0)
    return pd.read_csv(file, encoding="utf-8", encoding_errors="replace")


# ── Column auto-suggestion ───────────────────────────────────────────────────

def auto_suggest_columns(df: pd.DataFrame) -> dict:
    """
    Fuzzy-match DataFrame column names to logical fields using
    substring matching against known aliases.

    Returns a dict like:
        {"review_text": "reviewText", "date": "datePosted", ...}
    Only includes fields where a match was found.
    """
    suggestions: dict = {}
    columns_lower = {col: col.lower().replace("_", " ") for col in df.columns}

    for logical_field, aliases in COLUMN_ALIASES.items():
        best_match = None
        best_score = 0
        for col, col_lower in columns_lower.items():
            for alias in aliases:
                # Exact match gets highest priority
                if col_lower == alias:
                    best_match = col
                    best_score = 100
                    break
                # Substring match
                elif alias in col_lower and len(alias) > best_score:
                    best_match = col
                    best_score = len(alias)
            if best_score == 100:
                break
        if best_match:
            suggestions[logical_field] = best_match

    return suggestions


# ── Column mapping application ───────────────────────────────────────────────

def apply_column_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """
    Rename user-selected columns to standardized logical names.

    Parameters
    ----------
    mapping : dict
        Keys are logical field names ('review_text', 'date', 'category', 'rating').
        Values are actual column names in df. May contain None for optional fields.

    Returns
    -------
    pd.DataFrame with renamed columns (only mapped ones are renamed).
    """
    df = df.copy()
    rename_map = {}
    for logical, actual in mapping.items():
        if actual and actual in df.columns and actual != logical:
            rename_map[actual] = logical
    df = df.rename(columns=rename_map)
    return df


# ── Text cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean a single review string:
      1. Lowercase
      2. Remove URLs
      3. Remove HTML tags
      4. Remove punctuation
      5. Remove digits
      6. Remove stopwords
      7. Collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)         # URLs
    text = re.sub(r"<[^>]+>", "", text)                   # HTML
    text = text.translate(str.maketrans("", "", string.punctuation))  # punctuation
    text = re.sub(r"\d+", "", text)                       # digits
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


# ── Full DataFrame preprocessing ─────────────────────────────────────────────

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    End-to-end preprocessing:
      1. Drop rows where review_text is null or empty
      2. Drop duplicate review texts
      3. Parse date column (if present) and extract month
      4. Clean review text → new 'cleaned_text' column
      5. Coerce rating to numeric (if present)

    Returns the cleaned DataFrame.
    """
    df = df.copy()

    # ── 1. Null / empty handling ──
    if "review_text" in df.columns:
        df = df.dropna(subset=["review_text"])
        df = df[df["review_text"].astype(str).str.strip().str.len() > 0]
    else:
        raise ValueError("Column 'review_text' not found. Please map your text column.")

    # ── 2. De-duplication ──
    df = df.drop_duplicates(subset=["review_text"], keep="first")

    # ── 3. Date parsing ──
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
        df = df.dropna(subset=["date"])
        df["month"] = df["date"].dt.to_period("M")
        df["month_str"] = df["date"].dt.strftime("%Y-%m")
    
    # ── 4. Text cleaning ──
    df["cleaned_text"] = df["review_text"].astype(str).apply(clean_text)
    # If cleaned_text is empty, fall back to a basic lowercase version
    # of the original text so sentiment analysis still works
    empty_mask = df["cleaned_text"].str.strip().str.len() == 0
    if empty_mask.any():
        df.loc[empty_mask, "cleaned_text"] = (
            df.loc[empty_mask, "review_text"]
            .astype(str)
            .str.lower()
            .str.strip()
        )
    # Only remove rows where even the original text is empty/whitespace
    df = df[df["cleaned_text"].str.strip().str.len() > 0]

    # ── 5. Rating coercion ──
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    df = df.reset_index(drop=True)
    return df
