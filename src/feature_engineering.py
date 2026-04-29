"""
feature_engineering.py
-----------------------
Twitter Sentiment Analysis — Feature Engineering Module

Handles:
    - TF-IDF Vectorization (with tunable parameters)
    - Label encoding of sentiment classes
    - Stratified train / validation / test split
    - Saving vectorizer and splits for reproducibility
    - Feature importance extraction helper
"""

import os
import logging
import pickle

import numpy as np
import pandas as pd
from scipy.sparse import save_npz, load_npz

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR    = "models"
PROCESSED_DIR = os.path.join("data", "processed")

# ---------------------------------------------------------------------------
# Label mapping  (consistent across the entire project)
# ---------------------------------------------------------------------------
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}   # 0→negative, etc.


# ---------------------------------------------------------------------------
# TF-IDF Vectorization
# ---------------------------------------------------------------------------

def build_tfidf_vectorizer(
    max_features: int = 15_000,
    ngram_range: tuple  = (1, 2),
    min_df: int         = 2,
    max_df: float       = 0.95,
    sublinear_tf: bool  = True,
) -> TfidfVectorizer:
    """
    Instantiate a TfidfVectorizer with project-tuned defaults.

    Parameters
    ----------
    max_features : int
        Vocabulary cap.  15 k gives strong coverage without noise.
    ngram_range : tuple
        (1,2) captures unigrams + bigrams — important for phrases like
        "not good" or "very happy".
    min_df : int
        Ignore terms appearing in fewer than `min_df` documents.
    max_df : float
        Ignore terms appearing in more than `max_df` fraction of docs
        (filters corpus-wide stopwords that survived preprocessing).
    sublinear_tf : bool
        Apply 1 + log(tf) scaling — reduces impact of very frequent terms.
    """
    vectorizer = TfidfVectorizer(
        max_features  = max_features,
        ngram_range   = ngram_range,
        min_df        = min_df,
        max_df        = max_df,
        sublinear_tf  = sublinear_tf,
        strip_accents = "unicode",
        analyzer      = "word",
        token_pattern = r"\b[a-zA-Z]{2,}\b",  # skip single-char tokens
    )
    logger.info(
        "TfidfVectorizer configured | max_features=%d | ngram_range=%s | "
        "min_df=%d | max_df=%.2f | sublinear_tf=%s",
        max_features, ngram_range, min_df, max_df, sublinear_tf,
    )
    return vectorizer


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------

def encode_labels(sentiment_series: pd.Series) -> np.ndarray:
    """
    Map sentiment strings to integers using the global LABEL_MAP.

    negative → 0 | neutral → 1 | positive → 2
    """
    encoded = sentiment_series.map(LABEL_MAP)
    if encoded.isna().any():
        unknown = sentiment_series[encoded.isna()].unique().tolist()
        raise ValueError(f"Unknown sentiment labels found: {unknown}")
    logger.info("Labels encoded: %s", dict(sentiment_series.value_counts()))
    return encoded.values.astype(int)


# ---------------------------------------------------------------------------
# Train / Validation / Test split
# ---------------------------------------------------------------------------

def split_data(
    X,
    y: np.ndarray,
    test_size:  float = 0.20,
    val_size:   float = 0.10,
    random_state: int = 42,
) -> dict:
    """
    Stratified split into train / validation / test sets.

    Default proportions:  70% train | 10% validation | 20% test

    Parameters
    ----------
    X          : sparse matrix or array — feature matrix
    y          : 1-D array of encoded labels
    test_size  : fraction of total data held out for final test
    val_size   : fraction of *remaining* data held out for validation
    random_state : seed for reproducibility

    Returns
    -------
    dict with keys: X_train, X_val, X_test, y_train, y_val, y_test
    """
    # First split off the test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size    = test_size,
        stratify     = y,
        random_state = random_state,
    )

    # Split remaining into train + validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size    = val_size / (1 - test_size),
        stratify     = y_trainval,
        random_state = random_state,
    )

    splits = {
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
    }

    logger.info(
        "Data split complete | Train: %d | Val: %d | Test: %d",
        len(y_train), len(y_val), len(y_test),
    )

    # Log class balance per split
    for name in ["y_train", "y_val", "y_test"]:
        arr = splits[name]
        unique, counts = np.unique(arr, return_counts=True)
        dist = {INV_LABEL_MAP[k]: int(v) for k, v in zip(unique, counts)}
        logger.info("  %s distribution: %s", name, dist)

    return splits


# ---------------------------------------------------------------------------
# Save / Load helpers
# ---------------------------------------------------------------------------

def save_vectorizer(vectorizer: TfidfVectorizer, path: str = None) -> None:
    if path is None:
        path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    logger.info("TF-IDF vectorizer saved to: %s", path)


def load_vectorizer(path: str = None) -> TfidfVectorizer:
    if path is None:
        path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    with open(path, "rb") as f:
        vectorizer = pickle.load(f)
    logger.info("TF-IDF vectorizer loaded from: %s", path)
    return vectorizer


def save_splits(splits: dict, output_dir: str = None) -> None:
    """Persist train/val/test splits to disk (sparse matrices + numpy arrays)."""
    if output_dir is None:
        output_dir = os.path.join(PROCESSED_DIR, "splits")
    os.makedirs(output_dir, exist_ok=True)

    for key, data in splits.items():
        path = os.path.join(output_dir, key)
        if key.startswith("X_"):
            save_npz(path + ".npz", data)
        else:
            np.save(path + ".npy", data)
    logger.info("Splits saved to: %s", output_dir)


def load_splits(output_dir: str = None) -> dict:
    """Load train/val/test splits from disk."""
    if output_dir is None:
        output_dir = os.path.join(PROCESSED_DIR, "splits")

    splits = {}
    for key in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        path = os.path.join(output_dir, key)
        if key.startswith("X_"):
            splits[key] = load_npz(path + ".npz")
        else:
            splits[key] = np.load(path + ".npy")
    logger.info("Splits loaded from: %s", output_dir)
    return splits


# ---------------------------------------------------------------------------
# Feature importance helper
# ---------------------------------------------------------------------------

def get_top_tfidf_features(
    vectorizer: TfidfVectorizer,
    n: int = 20,
) -> pd.DataFrame:
    """
    Return a DataFrame of the top-n features by their global IDF weight.

    Useful for sanity-checking that the vocabulary looks sensible
    before passing it to a model.
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    idf_scores    = vectorizer.idf_

    top_idx   = np.argsort(idf_scores)[::-1][:n]
    top_words = feature_names[top_idx]
    top_idf   = idf_scores[top_idx]

    df = pd.DataFrame({"feature": top_words, "idf_score": top_idf})
    return df


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

def run_feature_engineering(
    df: pd.DataFrame,
    text_col: str   = "cleaned_text",
    label_col: str  = "sentiment",
    max_features: int = 15_000,
    ngram_range: tuple = (1, 2),
    test_size: float   = 0.20,
    val_size: float    = 0.10,
    random_state: int  = 42,
    save_artifacts: bool = True,
) -> dict:
    """
    End-to-end feature engineering pipeline.

    Steps
    -----
    1. Drop rows missing cleaned text
    2. TF-IDF vectorization (fit on train, transform all)
    3. Label encoding
    4. Stratified train / val / test split
    5. Save vectorizer and splits (optional)

    Returns
    -------
    dict with keys:
        vectorizer, splits (X_train/val/test, y_train/val/test), label_map
    """
    logger.info("=== Feature Engineering Pipeline ===")

    # 1. Validate input
    df = df.dropna(subset=[text_col, label_col]).copy()
    logger.info("Using %d samples for feature engineering", len(df))

    # 2. Encode labels BEFORE split so we can stratify
    y = encode_labels(df[label_col])
    texts = df[text_col].values

    # 3. Preliminary split (text level) to prevent data leakage —
    #    vectorizer is fit ONLY on training texts
    indices = np.arange(len(texts))
    train_idx, test_idx = train_test_split(
        indices,
        test_size    = test_size,
        stratify     = y,
        random_state = random_state,
    )
    train_idx, val_idx = train_test_split(
        train_idx,
        test_size    = val_size / (1 - test_size),
        stratify     = y[train_idx],
        random_state = random_state,
    )

    # 4. Build and fit vectorizer on TRAINING data only
    vectorizer = build_tfidf_vectorizer(
        max_features = max_features,
        ngram_range  = ngram_range,
    )
    X_train = vectorizer.fit_transform(texts[train_idx])
    X_val   = vectorizer.transform(texts[val_idx])
    X_test  = vectorizer.transform(texts[test_idx])

    logger.info(
        "TF-IDF matrix shapes | Train: %s | Val: %s | Test: %s",
        X_train.shape, X_val.shape, X_test.shape,
    )
    logger.info("Vocabulary size: %d", len(vectorizer.vocabulary_))

    splits = {
        "X_train": X_train, "y_train": y[train_idx],
        "X_val":   X_val,   "y_val":   y[val_idx],
        "X_test":  X_test,  "y_test":  y[test_idx],
    }

    # Log class distribution
    for split_name in ["y_train", "y_val", "y_test"]:
        arr = splits[split_name]
        unique, counts = np.unique(arr, return_counts=True)
        dist = {INV_LABEL_MAP[k]: int(v) for k, v in zip(unique, counts)}
        logger.info("  %s: %s", split_name, dist)

    # 5. Save artifacts
    if save_artifacts:
        save_vectorizer(vectorizer)
        save_splits(splits)

    # 6. Quick sanity check — top features
    top_features = get_top_tfidf_features(vectorizer, n=10)
    logger.info("Top TF-IDF features by IDF weight:\n%s", top_features.to_string(index=False))

    return {
        "vectorizer": vectorizer,
        "splits":     splits,
        "label_map":  LABEL_MAP,
        "inv_label_map": INV_LABEL_MAP,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    CLEANED_PATH = os.path.join("data", "processed", "cleaned_tweets.csv")

    if not os.path.exists(CLEANED_PATH):
        logger.error("Cleaned data not found. Run preprocess.py first.")
        return

    df = pd.read_csv(CLEANED_PATH)
    logger.info("Loaded: %d rows", len(df))

    result = run_feature_engineering(df, save_artifacts=True)

    print("\n" + "=" * 55)
    print("  FEATURE ENGINEERING COMPLETE")
    print("=" * 55)
    print(f"  Vocabulary size : {len(result['vectorizer'].vocabulary_):,}")
    print(f"  Train samples   : {result['splits']['X_train'].shape[0]:,}")
    print(f"  Val samples     : {result['splits']['X_val'].shape[0]:,}")
    print(f"  Test samples    : {result['splits']['X_test'].shape[0]:,}")
    print(f"  Feature dims    : {result['splits']['X_train'].shape[1]:,}")
    print(f"  Label map       : {result['label_map']}")
    print("=" * 55)


if __name__ == "__main__":
    main()
