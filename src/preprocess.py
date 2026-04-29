"""
preprocess.py
-------------
Twitter Sentiment Analysis — Text Cleaning & Preprocessing Pipeline

Handles:
    - Loading raw CSV data
    - Missing value treatment
    - Duplicate removal
    - URL, mention, hashtag, punctuation removal
    - Lowercasing, tokenization
    - Stopword removal
    - Lemmatization
    - Saving cleaned dataset
"""

import re
import os
import logging
import pandas as pd
import numpy as np
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Download required NLTK resources (safe to call multiple times)
# ---------------------------------------------------------------------------
def download_nltk_resources() -> None:
    """Download all NLTK resources needed for this pipeline."""
    resources = [
        ("tokenizers/punkt",          "punkt"),
        ("tokenizers/punkt_tab",      "punkt_tab"),
        ("corpora/stopwords",         "stopwords"),
        ("corpora/wordnet",           "wordnet"),
        ("corpora/omw-1.4",           "omw-1.4"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info("Downloading NLTK package: %s", pkg)
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VALID_SENTIMENTS = {"positive", "negative", "neutral"}

EXTRA_STOPWORDS = {
    "rt", "via", "amp", "gt", "lt",   # Twitter artefacts
    "u", "ur", "r", "im", "ive",       # common abbreviations
    "dont", "cant", "wont", "didnt",   # contraction remnants
    "http", "https", "www",            # URL fragments
}


# ---------------------------------------------------------------------------
# Individual cleaning helpers
# ---------------------------------------------------------------------------

def remove_urls(text: str) -> str:
    """Strip http/https URLs and bare www.* links."""
    text = re.sub(r"http\S+|https\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    return text


def remove_mentions(text: str) -> str:
    """Remove @username mentions."""
    return re.sub(r"@\w+", " ", text)


def remove_hashtags(text: str) -> str:
    """Remove the # symbol but keep the word (useful signal)."""
    return re.sub(r"#(\w+)", r"\1", text)


def remove_emojis(text: str) -> str:
    """Remove Unicode emoji characters."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002500-\U00002BEF"  # CJK / misc symbols
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001f926-\U0001f937"
        "\U00010000-\U0010ffff"
        "\u2640-\u2642"
        "\u2600-\u2B55"
        "\u200d"
        "\u23cf"
        "\u23e9"
        "\u231a"
        "\ufe0f"
        "\u3030"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(" ", text)


def remove_punctuation(text: str) -> str:
    """Remove all punctuation, keeping alphanumeric and whitespace."""
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines into a single space."""
    return re.sub(r"\s+", " ", text).strip()


def to_lowercase(text: str) -> str:
    return text.lower()


def tokenize(text: str) -> list[str]:
    return word_tokenize(text)


def remove_stopwords(tokens: list[str], stop_words: set) -> list[str]:
    return [t for t in tokens if t not in stop_words and len(t) > 2]


def lemmatize(tokens: list[str], lemmatizer: WordNetLemmatizer) -> list[str]:
    return [lemmatizer.lemmatize(t) for t in tokens]


# ---------------------------------------------------------------------------
# Master cleaning function  (applied row-by-row)
# ---------------------------------------------------------------------------

def clean_text(
    text: str,
    stop_words: set,
    lemmatizer: WordNetLemmatizer,
) -> str:
    """
    Full sequential cleaning pipeline for a single tweet string.

    Steps
    -----
    1. Coerce to str & handle NaN
    2. Lowercase
    3. Remove URLs
    4. Remove @mentions
    5. Expand #hashtags (strip symbol, keep word)
    6. Remove emojis
    7. Remove punctuation / special characters
    8. Normalize whitespace
    9. Tokenize
    10. Remove stopwords (NLTK + custom Twitter stopwords)
    11. Lemmatize
    12. Rejoin tokens into cleaned string
    """
    if not isinstance(text, str):
        text = str(text) if pd.notna(text) else ""

    text = to_lowercase(text)
    text = remove_urls(text)
    text = remove_mentions(text)
    text = remove_hashtags(text)
    text = remove_emojis(text)
    text = remove_punctuation(text)
    text = normalize_whitespace(text)

    tokens = tokenize(text)
    tokens = remove_stopwords(tokens, stop_words)
    tokens = lemmatize(tokens, lemmatizer)

    # Drop single-character tokens that survive
    tokens = [t for t in tokens if len(t) > 1]

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load tweets CSV.  Accepts standard Sentiment140 column layout OR
    the project's own 3-column format (tweet_id, text, sentiment).
    """
    logger.info("Loading data from: %s", filepath)

    df = pd.read_csv(filepath, encoding="utf-8", low_memory=False)
    logger.info("Raw shape: %s", df.shape)

    # ---- Rename columns to standard names --------------------------------
    col_lower = {c: c.lower().strip() for c in df.columns}
    df.rename(columns=col_lower, inplace=True)

    # Sentiment140 has 6 columns; map them to our standard names
    if "target" in df.columns and "text" not in df.columns:
        df.rename(columns={"target": "sentiment"}, inplace=True)

    # Map numeric sentiment values (Sentiment140: 0=neg, 2=neutral, 4=pos)
    if df["sentiment"].dtype in [int, float, "int64", "float64"]:
        sentiment_map = {0: "negative", 2: "neutral", 4: "positive"}
        df["sentiment"] = df["sentiment"].map(sentiment_map)

    logger.info("Columns detected: %s", df.columns.tolist())
    return df


# ---------------------------------------------------------------------------
# Cleaning orchestration
# ---------------------------------------------------------------------------

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline applied to a DataFrame.

    Steps
    -----
    1. Keep only required columns
    2. Drop rows with missing text or sentiment
    3. Remove duplicates
    4. Filter to valid sentiment labels
    5. Apply text cleaning
    6. Drop rows where cleaning produced empty strings
    7. Add token-count feature
    """
    logger.info("--- Starting preprocessing pipeline ---")

    # 1. Keep essential columns
    cols_needed = ["tweet_id", "text", "sentiment"] if "tweet_id" in df.columns else ["text", "sentiment"]
    df = df[cols_needed].copy()

    # 2. Missing values
    before = len(df)
    df.dropna(subset=["text", "sentiment"], inplace=True)
    logger.info("Dropped %d rows with missing text/sentiment", before - len(df))

    # 3. Duplicates
    before = len(df)
    df.drop_duplicates(subset=["text"], inplace=True)
    logger.info("Dropped %d duplicate tweets", before - len(df))

    # 4. Filter valid sentiments
    df["sentiment"] = df["sentiment"].str.lower().str.strip()
    before = len(df)
    df = df[df["sentiment"].isin(VALID_SENTIMENTS)]
    logger.info("Dropped %d rows with invalid sentiment labels", before - len(df))

    # 5. Build NLP tools
    download_nltk_resources()
    stop_words = set(stopwords.words("english")) | EXTRA_STOPWORDS
    lemmatizer = WordNetLemmatizer()

    # 6. Clean text
    logger.info("Cleaning %d tweets — this may take a moment...", len(df))
    df["cleaned_text"] = df["text"].apply(
        lambda t: clean_text(t, stop_words, lemmatizer)
    )

    # 7. Drop rows where cleaning emptied the text
    before = len(df)
    df = df[df["cleaned_text"].str.strip().str.len() > 0]
    logger.info("Dropped %d rows that became empty after cleaning", before - len(df))

    # 8. Feature: token count of cleaned text
    df["token_count"] = df["cleaned_text"].apply(lambda t: len(t.split()))

    # 9. Feature: original tweet length
    df["tweet_length"] = df["text"].apply(len)

    logger.info("Preprocessing complete. Final shape: %s", df.shape)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Save output
# ---------------------------------------------------------------------------

def save_cleaned_data(df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Cleaned dataset saved to: %s", output_path)


# ---------------------------------------------------------------------------
# Quick summary helper
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 55)
    print("  PREPROCESSING SUMMARY")
    print("=" * 55)
    print(f"  Total tweets      : {len(df):,}")
    print(f"  Columns           : {df.columns.tolist()}")
    print()
    print("  Sentiment distribution:")
    for label, count in df["sentiment"].value_counts().items():
        pct = count / len(df) * 100
        print(f"    {label:<12} {count:>5,}  ({pct:.1f}%)")
    print()
    print(f"  Avg token count   : {df['token_count'].mean():.1f}")
    print(f"  Avg tweet length  : {df['tweet_length'].mean():.1f} chars")
    print()
    print("  Sample cleaned tweets:")
    for _, row in df.sample(3, random_state=42).iterrows():
        print(f"    [{row['sentiment']}] {row['cleaned_text'][:80]}")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# Entry point — run as a standalone script
# ---------------------------------------------------------------------------

def main():
    RAW_DATA_PATH     = os.path.join("data", "raw", "tweets.csv")
    CLEANED_DATA_PATH = os.path.join("data", "processed", "cleaned_tweets.csv")

    # Load
    df = load_data(RAW_DATA_PATH)

    # Preprocess
    df_clean = preprocess_dataframe(df)

    # Summary
    print_summary(df_clean)

    # Save
    save_cleaned_data(df_clean, CLEANED_DATA_PATH)


if __name__ == "__main__":
    main()
