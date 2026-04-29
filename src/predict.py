"""
predict.py
----------
Twitter Sentiment Analysis — Prediction Module

Features:
    - Load saved TF-IDF vectorizer + trained models
    - Clean a raw input tweet using the same pipeline as training
    - Predict sentiment: Positive / Negative / Neutral
    - Return confidence scores for all three classes
    - Batch prediction support (list of tweets)
    - VADER comparison on the same input
    - CLI mode: python predict.py "Your tweet here"
    - Importable as a module for Streamlit app
"""

import os
import re
import pickle
import logging
import warnings
from typing import Union

import numpy as np
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")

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
MODELS_DIR = "models"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
LR_MODEL_PATH   = os.path.join(MODELS_DIR, "logistic_regression.pkl")
NB_MODEL_PATH   = os.path.join(MODELS_DIR, "naive_bayes.pkl")

# ---------------------------------------------------------------------------
# Label map
# ---------------------------------------------------------------------------
INV_LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

SENTIMENT_EMOJI = {
    "positive": "😊",
    "negative": "😠",
    "neutral":  "😐",
}

SENTIMENT_COLOR = {
    "positive": "\033[92m",   # green
    "negative": "\033[91m",   # red
    "neutral":  "\033[94m",   # blue
}
RESET = "\033[0m"

# ---------------------------------------------------------------------------
# Extra Twitter stopwords (must match preprocess.py)
# ---------------------------------------------------------------------------
EXTRA_STOPWORDS = {
    "rt", "via", "amp", "gt", "lt",
    "u", "ur", "r", "im", "ive",
    "dont", "cant", "wont", "didnt",
    "http", "https", "www",
}


# ---------------------------------------------------------------------------
# NLTK resource bootstrapper
# ---------------------------------------------------------------------------

def _ensure_nltk() -> None:
    resources = [
        ("tokenizers/punkt",      "punkt"),
        ("tokenizers/punkt_tab",  "punkt_tab"),
        ("corpora/stopwords",     "stopwords"),
        ("corpora/wordnet",       "wordnet"),
        ("sentiment/vader_lexicon.zip", "vader_lexicon"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


# ---------------------------------------------------------------------------
# Text cleaning (mirrors preprocess.py exactly)
# ---------------------------------------------------------------------------

def _clean_tweet(
    text: str,
    stop_words: set,
    lemmatizer: WordNetLemmatizer,
) -> str:
    """
    Apply the same cleaning pipeline used during training so that
    inference features match the TF-IDF vocabulary exactly.
    """
    if not isinstance(text, str):
        text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|https\S+|www\.\S+", " ", text)

    # Remove mentions
    text = re.sub(r"@\w+", " ", text)

    # Expand hashtags (keep word, remove #)
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove emojis
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002500-\U00002BEF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001f926-\U0001f937"
        "\U00010000-\U0010ffff"
        "\u2640-\u2642\u2600-\u2B55"
        "\u200d\u23cf\u23e9\u231a\ufe0f\u3030"
        "]+",
        flags=re.UNICODE,
    )
    text = emoji_pattern.sub(" ", text)

    # Remove punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords + short tokens
    tokens = [
        t for t in tokens
        if t not in stop_words and len(t) > 1
    ]

    # Lemmatize
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Model loader (singleton pattern — load once, reuse)
# ---------------------------------------------------------------------------

class SentimentPredictor:
    """
    Encapsulates the full prediction pipeline.

    Usage
    -----
    predictor = SentimentPredictor()
    result    = predictor.predict("I love this so much!")
    batch     = predictor.predict_batch(["Great!", "Terrible day.", "Meh."])
    """

    _instance = None   # for optional singleton reuse

    def __init__(
        self,
        vectorizer_path: str = VECTORIZER_PATH,
        lr_path:  str = LR_MODEL_PATH,
        nb_path:  str = NB_MODEL_PATH,
        model:    str = "lr",          # "lr" | "nb"
    ):
        """
        Parameters
        ----------
        vectorizer_path : path to saved TF-IDF vectorizer
        lr_path         : path to saved Logistic Regression model
        nb_path         : path to saved Naive Bayes model
        model           : which model to use for prediction ("lr" or "nb")
        """
        _ensure_nltk()

        self.stop_words  = set(stopwords.words("english")) | EXTRA_STOPWORDS
        self.lemmatizer  = WordNetLemmatizer()
        self.sid         = SentimentIntensityAnalyzer()
        self.active_model_key = model.lower()

        # Load artifacts
        self.vectorizer  = self._load_pickle(vectorizer_path, "TF-IDF Vectorizer")
        self.lr_model    = self._load_pickle(lr_path,  "Logistic Regression") if os.path.exists(lr_path)  else None
        self.nb_model    = self._load_pickle(nb_path,  "Naive Bayes")         if os.path.exists(nb_path)  else None

        # Select active model
        if self.active_model_key == "lr" and self.lr_model:
            self.active_model = self.lr_model
            self.active_model_name = "Logistic Regression"
        elif self.nb_model:
            self.active_model = self.nb_model
            self.active_model_name = "Multinomial Naive Bayes"
        else:
            raise FileNotFoundError(
                "No trained model found. Run train.py to generate model files."
            )

        logger.info("SentimentPredictor ready | Active model: %s", self.active_model_name)

    @staticmethod
    def _load_pickle(path: str, label: str):
        if not os.path.exists(path):
            logger.warning("%s not found at: %s", label, path)
            return None
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("%s loaded from: %s", label, path)
        return obj

    # ------------------------------------------------------------------
    # Single tweet prediction
    # ------------------------------------------------------------------

    def predict(self, tweet: str, include_vader: bool = True) -> dict:
        """
        Predict sentiment for a single raw tweet string.

        Parameters
        ----------
        tweet         : raw tweet text (not pre-cleaned)
        include_vader : also run VADER and include its prediction

        Returns
        -------
        dict with:
            tweet_raw       : original input
            cleaned_text    : after preprocessing
            prediction      : "positive" | "negative" | "neutral"
            confidence      : float 0-1 (max class probability)
            probabilities   : {"negative": p, "neutral": p, "positive": p}
            model_used      : name of the active model
            vader_prediction: (optional) VADER label
            vader_scores    : (optional) VADER neg/neu/pos/compound scores
        """
        if not tweet or not tweet.strip():
            return {"error": "Empty tweet input."}

        # Clean
        cleaned = _clean_tweet(tweet, self.stop_words, self.lemmatizer)

        if not cleaned.strip():
            cleaned = tweet.lower()   # fallback: use raw lowercase if cleaning empties

        # Vectorize
        X = self.vectorizer.transform([cleaned])

        # Predict
        y_pred_int  = self.active_model.predict(X)[0]
        y_prob      = self.active_model.predict_proba(X)[0]   # shape (3,)
        prediction  = INV_LABEL_MAP[y_pred_int]
        confidence  = float(y_prob.max())

        probabilities = {
            "negative": round(float(y_prob[0]), 4),
            "neutral":  round(float(y_prob[1]), 4),
            "positive": round(float(y_prob[2]), 4),
        }

        result = {
            "tweet_raw":    tweet,
            "cleaned_text": cleaned,
            "prediction":   prediction,
            "confidence":   round(confidence, 4),
            "probabilities": probabilities,
            "model_used":   self.active_model_name,
        }

        # VADER comparison
        if include_vader:
            vader_scores = self.sid.polarity_scores(tweet)
            compound     = vader_scores["compound"]
            if compound >= 0.05:
                vader_label = "positive"
            elif compound <= -0.05:
                vader_label = "negative"
            else:
                vader_label = "neutral"

            result["vader_prediction"] = vader_label
            result["vader_scores"]     = {k: round(v, 4) for k, v in vader_scores.items()}

        return result

    # ------------------------------------------------------------------
    # Batch prediction
    # ------------------------------------------------------------------

    def predict_batch(
        self,
        tweets: list[str],
        include_vader: bool = True,
    ) -> pd.DataFrame:
        """
        Predict sentiment for a list of tweets.

        Returns
        -------
        DataFrame with columns:
            tweet_raw, cleaned_text, prediction, confidence,
            prob_negative, prob_neutral, prob_positive,
            [vader_prediction, vader_compound]
        """
        rows = []
        for tweet in tweets:
            r = self.predict(tweet, include_vader=include_vader)
            if "error" in r:
                continue
            row = {
                "tweet_raw":      r["tweet_raw"],
                "cleaned_text":   r["cleaned_text"],
                "prediction":     r["prediction"],
                "confidence":     r["confidence"],
                "prob_negative":  r["probabilities"]["negative"],
                "prob_neutral":   r["probabilities"]["neutral"],
                "prob_positive":  r["probabilities"]["positive"],
            }
            if include_vader:
                row["vader_prediction"] = r.get("vader_prediction", "")
                row["vader_compound"]   = r.get("vader_scores", {}).get("compound", 0.0)
            rows.append(row)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Pretty print helper
    # ------------------------------------------------------------------

    def print_result(self, result: dict) -> None:
        """Formatted CLI output for a single prediction result."""
        if "error" in result:
            print(f"\n  Error: {result['error']}")
            return

        sentiment = result["prediction"]
        color     = SENTIMENT_COLOR.get(sentiment, "")
        emoji     = SENTIMENT_EMOJI.get(sentiment, "")

        print("\n" + "─" * 55)
        print(f"  Tweet      : {result['tweet_raw'][:80]}")
        print(f"  Cleaned    : {result['cleaned_text'][:80]}")
        print("─" * 55)
        print(f"  Model      : {result['model_used']}")
        print(f"  Prediction : {color}{sentiment.upper()} {emoji}{RESET}")
        print(f"  Confidence : {result['confidence']*100:.1f}%")
        print()
        print("  Class Probabilities:")
        for label, prob in sorted(result["probabilities"].items(),
                                  key=lambda x: x[1], reverse=True):
            bar_len = int(prob * 30)
            bar     = "█" * bar_len + "░" * (30 - bar_len)
            c       = SENTIMENT_COLOR.get(label, "")
            print(f"    {label:<10} {c}{bar}{RESET} {prob*100:5.1f}%")

        if "vader_prediction" in result:
            vader_sent  = result["vader_prediction"]
            vader_color = SENTIMENT_COLOR.get(vader_sent, "")
            compound    = result["vader_scores"]["compound"]
            match       = "✓ Agree" if vader_sent == sentiment else "✗ Disagree"
            print()
            print(f"  VADER      : {vader_color}{vader_sent.upper()}{RESET} "
                  f"(compound={compound:+.3f})  [{match}]")

        print("─" * 55 + "\n")


# ---------------------------------------------------------------------------
# Quick-access functional API (for Streamlit / notebook use)
# ---------------------------------------------------------------------------

_predictor_cache: dict = {}


def get_predictor(model: str = "lr") -> SentimentPredictor:
    """
    Return a cached SentimentPredictor instance.
    Avoids re-loading model files on every Streamlit rerun.
    """
    if model not in _predictor_cache:
        _predictor_cache[model] = SentimentPredictor(model=model)
    return _predictor_cache[model]


def predict_tweet(tweet: str, model: str = "lr") -> dict:
    """One-line convenience function for single tweet prediction."""
    predictor = get_predictor(model)
    return predictor.predict(tweet)


def predict_tweets(tweets: list[str], model: str = "lr") -> pd.DataFrame:
    """One-line convenience function for batch prediction."""
    predictor = get_predictor(model)
    return predictor.predict_batch(tweets)


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

def _run_demo(predictor: SentimentPredictor) -> None:
    demo_tweets = [
        "Just got promoted at work! This is the best day ever! 🎉 #blessed",
        "The service was absolutely terrible. Never coming back. Total waste of money 😡",
        "Heading to the grocery store. Might pick up some coffee on the way.",
        "Can't believe how bad this product is. So disappointed after all the hype.",
        "Had an amazing time with family today. So grateful for moments like these ❤️",
        "The weather is okay I guess. Nothing special happening today.",
        "This is NOT good at all. Everything went wrong today.",
        "Feeling so proud of my team! We crushed the presentation 💪 #winning",
    ]

    print("\n" + "=" * 55)
    print("  SENTIMENT ANALYSIS — DEMO PREDICTIONS")
    print("=" * 55)

    for tweet in demo_tweets:
        result = predictor.predict(tweet)
        predictor.print_result(result)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import sys

    predictor = SentimentPredictor(model="lr")

    if len(sys.argv) > 1:
        # User passed a tweet as CLI argument
        tweet  = " ".join(sys.argv[1:])
        result = predictor.predict(tweet)
        predictor.print_result(result)
    else:
        # Run built-in demo
        _run_demo(predictor)


if __name__ == "__main__":
    main()
